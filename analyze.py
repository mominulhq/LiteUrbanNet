"""Aggregate finished runs into the paper's tables. Reads only result files; never edits them.

    python analyze.py --bench t4            # uses <out>/outputs/benchmark_t4.json for speed columns

Writes to <out>/outputs/tables/:
  runs.csv              one row per run (every metric, per-class IoU, timing)
  summary.csv/.tex      mean +- SD over seeds, 95 % bootstrap CI of mIoU, per configuration
  comparisons.csv       paired tile-bootstrap: LiteUrbanNet vs every other core model + SegFormer-B2 (Holm-adjusted p)
  comparisons_extra.csv paired tile-bootstrap, mIoU and mBIoU: RQ1 (mBIoU), RQ2 scale pairs, loss ablation,
                        RQ3 TTA methods vs un-adapted; Holm within each (analysis, dataset, metric) family
  tradeoff.csv/.tex/.md RQ1 / reviewer comment 1: accuracy vs params, GFLOPs, latency, FPS, memory
  tradeoff_statements.md  generated sentences ("loses X pt [CI], runs Y x faster ..."), filled from data only
  scale.csv/.tex        RQ2: model x input scale -> mIoU, boundary IoU, latency
  shift.csv/.tex        RQ3: in-domain vs cross-domain mIoU, AdaBN, TENT (LoveDA)
  ablations.csv/.tex    scSE and loss-term ablations
  checks.txt            sanity checks (missing seeds, test-set sizes, best epoch at the boundary ...)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from lun.experiments import CORE, EPOCHS, SEEDS
from lun.models import MODELS
from lun.runner import load_meta, out_root
from lun.stats import bootstrap_ci, holm, mbiou_stat, miou_stat, paired_bootstrap, paired_bootstrap_stat
from lun.utils import read_json

REF_LIGHT, REF_HEAVY = "liteurbannet", "unet_r50"
N_TEST = {"deepglobe": 81, "loveda": 1669}


def base_name(model, scale=512, loss="hybrid", domain="all", crop=512, epochs=None, steps=None):
    parts = [model, f"x{scale}"]
    if crop < scale:
        parts.append(f"c{crop}")
    parts += [loss, domain]
    if epochs is not None:
        parts.append(f"ep{epochs}")
    if steps is not None:
        parts.append(f"st{steps}")
    return "__".join(parts)


# ----------------------------------------------------------------------------- loading
def collect(out: Path) -> pd.DataFrame:
    rows = []
    for f in sorted((out / "runs").glob("*/*/seed*/test_metrics.json")):
        r = read_json(f)
        job = r.get("job", {})
        row = {"dataset": job.get("dataset", f.parts[-4]), "run": f.parts[-3], "seed": job.get("seed"),
               "model": job.get("model"), "scale": job.get("scale"), "crop": job.get("crop"),
               "loss": job.get("loss"), "domain": job.get("domain"), "epochs": job.get("epochs"),
               "steps": job.get("steps"), "path": str(f.parent), "smoke": bool(r.get("smoke", False))}
        for k in ("mIoU", "OA", "mean_F1", "kappa", "FWIoU", "mBIoU", "ECE", "params", "best_epoch",
                  "val_mIoU", "train_seconds", "mean_epoch_seconds", "n_tiles"):
            row[k] = r.get(k)
        for c, v in zip(r["classes"], r["iou"]):
            row[f"iou_{c}"] = v
        for d, s in (r.get("by_domain") or {}).items():
            row[f"mIoU_{d}"] = s["mIoU"]
        for tta in sorted((f.parent / "tta").glob("*.json")) if (f.parent / "tta").exists() else []:
            t = read_json(tta)
            for k in ("mIoU", "ECE", "mBIoU"):
                if k in t:
                    row[f"{k}_{t['method']}_{t['target_domain']}"] = t[k]
            if "temperature" in t:
                row[f"T_{t['target_domain']}"] = t["temperature"]
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        df["label"] = df["model"].map(lambda m: MODELS[m].label if m in MODELS else m)
        df["family"] = df["model"].map(lambda m: MODELS[m].family if m in MODELS else "")
    return df


def tile_cms(run_path: str, fname: str = "test_tiles.npz", ids: list | None = None):
    z = np.load(Path(run_path) / fname)
    tid, cms = list(z["tile_ids"]), z["tile_cms"]
    order = np.argsort(tid)
    tid, cms = [tid[i] for i in order], cms[order]
    if ids is not None and tid != ids:
        raise ValueError(f"tile set differs in {run_path}")
    return tid, cms


def load_bench(out: Path, tag: str | None) -> pd.DataFrame:
    if not tag:
        return pd.DataFrame()
    p = out / "outputs" / f"benchmark_{tag}.json"
    if not p.exists():
        print(f"[warn] {p} not found - speed columns left empty")
        return pd.DataFrame()
    rows = []
    for r in read_json(p)["rows"]:
        row = {"model": r["model"], "scale": r["scale"], "params_b": r["params"], "gflops": r.get("gflops")}
        for k in ("cuda_fp32", "cuda_fp16", "cuda_fp32_e2e", "cuda_fp16_e2e", "cpu_fp32", "cpu_fp32_e2e"):
            v = r.get(k) or {}
            row[f"{k}_ms"] = v.get("median_ms")
            row[f"{k}_fps"] = v.get("fps")
            row[f"{k}_mem"] = v.get("peak_mem_mb")
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- helpers
def fmt(m, s, d=2, scale=100.0):
    if pd.isna(m):
        return "--"
    return f"{m * scale:.{d}f}" + ("" if pd.isna(s) else f" $\\pm$ {s * scale:.{d}f}")


def to_latex(df: pd.DataFrame, path: Path, caption: str):
    cols = "l" * len(df.columns)
    lines = [f"% {caption}", "\\begin{tabular}{" + cols + "}", "\\toprule",
             " & ".join(str(c).replace("_", "\\_") for c in df.columns) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join(str(v).replace("_", "\\_") if not str(v).startswith("$") else str(v)
                                for v in r.values) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def seeds_of(df, dataset, run):
    sub = df[(df.dataset == dataset) & (df.run == run)].sort_values("seed")
    return sub


def paired(df, dataset, run_a, run_b, n_boot, fname="test_tiles.npz", seed_pairs=True):
    a, b = seeds_of(df, dataset, run_a), seeds_of(df, dataset, run_b)
    common = sorted(set(a.seed) & set(b.seed)) if seed_pairs else None
    if not common:
        return None
    ids, cms_a, cms_b = None, [], []
    for s in common:
        ids, ca = tile_cms(a[a.seed == s].path.iloc[0], fname, ids)
        _, cb = tile_cms(b[b.seed == s].path.iloc[0], fname, ids)
        cms_a.append(ca)
        cms_b.append(cb)
    return cms_a, cms_b


def tile_arrays(path: Path, ids: list | None, kind: str):
    """Per-tile additive counts, sorted by tile id: kind 'cm' -> (N, C*C), 'biou' -> (N, 2A)."""
    z = np.load(path)
    tid = list(z["tile_ids"])
    order = np.argsort(tid)
    tid = [tid[i] for i in order]
    if ids is not None and tid != ids:
        raise ValueError(f"tile set differs in {path}")
    if kind == "cm":
        x = z["tile_cms"].reshape(len(tid), -1)
    else:
        if z["b_inter"].size == 0:
            raise ValueError(f"no boundary counts in {path}")
        x = np.concatenate([z["b_inter"], z["b_union"]], 1)
    return tid, x[order]


def paired_arrays(df, dataset, run_a, run_b, kind, fa="test_tiles.npz", fb="test_tiles.npz"):
    """Seed-paired per-tile arrays for runs A and B (A and B may be the same run with different files)."""
    a, b = seeds_of(df, dataset, run_a), seeds_of(df, dataset, run_b)
    common = sorted(set(a.seed) & set(b.seed))
    if not common:
        return None
    ids, xa, xb = None, [], []
    for sd in common:
        pa, pb = Path(a[a.seed == sd].path.iloc[0]) / fa, Path(b[b.seed == sd].path.iloc[0]) / fb
        if not (pa.exists() and pb.exists()):
            return None
        ids, x1 = tile_arrays(pa, ids, kind)
        _, x2 = tile_arrays(pb, ids, kind)
        xa.append(x1)
        xb.append(x2)
    return xa, xb


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--bench", default="t4", help="benchmark tag for speed columns")
    ap.add_argument("--precision", default="cuda_fp16", choices=["cuda_fp16", "cuda_fp32", "cpu_fp32"])
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args()
    out = out_root(a.out)
    dst = out / "outputs" / "tables"
    dst.mkdir(parents=True, exist_ok=True)
    df = collect(out)
    if df.empty:
        raise SystemExit("no finished runs found")
    df.to_csv(dst / "runs.csv", index=False)
    bench = load_bench(out, a.bench)
    checks = []

    # ------------------------------------------------------------- summary per configuration
    metrics = ["mIoU", "OA", "mean_F1", "kappa", "mBIoU", "ECE"]
    g = df.groupby(["dataset", "run", "model", "label", "family", "scale", "loss", "domain"], dropna=False)
    summ = g[metrics + ["best_epoch"]].agg(["mean", "std"])
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    summ["n_seeds"] = g.size()
    summ = summ.reset_index()
    cis = []
    for _, r in summ.iterrows():
        try:
            sub = seeds_of(df, r.dataset, r.run)
            ids, cms = None, []
            for p in sub.path:
                ids, c = tile_cms(p, ids=ids)
                cms.append(c)
            meta = load_meta(r.dataset, out)
            ci = bootstrap_ci(cms, meta["active"], a.n_boot)["ci95"]
        except (FileNotFoundError, ValueError) as e:
            ci = [np.nan, np.nan]
            checks.append(f"CI unavailable for {r.dataset}/{r.run}: {e}")
        cis.append(ci)
    summ["mIoU_ci_lo"], summ["mIoU_ci_hi"] = [c[0] for c in cis], [c[1] for c in cis]
    summ.to_csv(dst / "summary.csv", index=False)

    # ------------------------------------------------------------- checks
    if df.smoke.any():
        checks.insert(0, f"WARNING: {int(df.smoke.sum())} SMOKE-TEST runs (no pretraining / shortened). "
                         "Their numbers are meaningless and must never be reported.")
    for (d, run), sub in df.groupby(["dataset", "run"]):
        if sub.domain.iloc[0] == "all" and (sub.n_tiles != N_TEST[d]).any():
            checks.append(f"{d}/{run}: n_test {sorted(set(sub.n_tiles))} != {N_TEST[d]}")
        ep = EPOCHS[d] if pd.isna(sub.epochs.iloc[0]) else sub.epochs.iloc[0]
        if pd.isna(sub.steps.iloc[0]) and ((sub.best_epoch <= 1) | (sub.best_epoch >= ep)).any():
            checks.append(f"{d}/{run}: best epoch at a boundary {sorted(sub.best_epoch)} (schedule length?)")
        missing = set(SEEDS) - set(sub.seed)
        if missing:
            checks.append(f"{d}/{run}: missing seeds {sorted(missing)}")
        if len(sub) > 1 and sub.mIoU.std() > 0.02:
            checks.append(f"{d}/{run}: seed SD {sub.mIoU.std():.3f} > 2 pt - inspect train_log.csv")

    # ------------------------------------------------------------- RQ1 comparisons (paired bootstrap)
    comp = []
    for d in ("deepglobe", "loveda"):
        meta = None
        for m in CORE + ["segformer_b2"]:
            if m == REF_LIGHT:
                continue
            pr = paired(df, d, base_name(REF_LIGHT), base_name(m), a.n_boot)
            if pr is None:
                continue
            meta = meta or load_meta(d, out)
            r = paired_bootstrap(*pr, meta["active"], n_boot=a.n_boot)
            comp.append({"dataset": d, "A": REF_LIGHT, "B": m, **r})
    comp = pd.DataFrame(comp)
    if len(comp):
        for d in comp.dataset.unique():
            sel = comp.dataset == d
            adj = holm(dict(zip(comp[sel].B, comp[sel].p_boot)))
            comp.loc[sel, "p_holm"] = comp[sel].B.map(adj)
        comp.to_csv(dst / "comparisons.csv", index=False)


    # ------------------------------------------------------------- extra paired comparisons (mIoU and mBIoU)
    ext = []

    def add(analysis, d, label_a, label_b, run_a, run_b, fa="test_tiles.npz", fb="test_tiles.npz", metrics=("mIoU", "mBIoU")):
        meta = load_meta(d, out)
        for met in metrics:
            try:
                pr = paired_arrays(df, d, run_a, run_b, "cm" if met == "mIoU" else "biou", fa, fb)
            except ValueError as e:
                checks.append(f"{analysis} {d} {label_a} vs {label_b} {met}: {e}")
                continue
            if pr is None:
                continue
            stat = (miou_stat(meta["active"], meta["num_classes"]) if met == "mIoU"
                    else mbiou_stat(len(meta["active"])))
            r = paired_bootstrap_stat(*pr, stat, n_boot=a.n_boot)
            ext.append({"analysis": analysis, "dataset": d, "metric": met, "A": label_a, "B": label_b, **r})

    for d in ("deepglobe", "loveda"):
        # RQ1: boundary accuracy of LiteUrbanNet vs every other network (mIoU is in comparisons.csv)
        for m in CORE + ["segformer_b2"]:
            if m != REF_LIGHT:
                add("rq1", d, REF_LIGHT, m, base_name(REF_LIGHT), base_name(m), metrics=("mBIoU",))
        # RQ2: every (light scale, heavy scale) pair, plus each model against itself across scales
        scales = (512, 1024, 2048) if d == "deepglobe" else (512, 1024)
        for s1 in scales:
            for s2 in scales:
                add("rq2_cross", d, f"{REF_LIGHT}@{s1}", f"{REF_HEAVY}@{s2}",
                    base_name(REF_LIGHT, scale=s1), base_name(REF_HEAVY, scale=s2))
        for m in (REF_LIGHT, REF_HEAVY):
            for s1 in scales[1:]:
                add("rq2_within", d, f"{m}@{s1}", f"{m}@512", base_name(m, scale=s1), base_name(m))
    # loss ablation (DeepGlobe)
    for loss in ("ce", "dice"):
        add("ablation_loss", "deepglobe", "hybrid", loss, base_name(REF_LIGHT), base_name(REF_LIGHT, loss=loss))
    # RQ3: each post-hoc method vs the un-adapted model, per run and target domain (LoveDA)
    # (temperature scaling leaves the arg-max unchanged, so it is not compared here; its effect is on ECE)
    lv = df[df.dataset == "loveda"]
    lv_runs = sorted({r for r, pth in zip(lv.run, lv.path) if (Path(pth) / "tta").is_dir()})
    for run in lv_runs:
        for tgt in ("urban", "rural"):
            for k in ("adabn", "tent", "tent_r"):
                add(f"rq3_tta:{run}:{tgt}", "loveda", k, "none", run, run,
                    fa=f"tta/{k}_{tgt}.npz", fb=f"tta/none_{tgt}.npz")
    ext = pd.DataFrame(ext)
    if len(ext):
        ext["family"] = ext.analysis.str.replace(r":.*", "", regex=True)
        for (fam, d, met), sub in ext.groupby(["family", "dataset", "metric"]):
            keys = [f"{i}" for i in sub.index]
            adj = holm(dict(zip(keys, sub.p_boot)))
            ext.loc[sub.index, "p_holm"] = [adj[k] for k in keys]
        ext.to_csv(dst / "comparisons_extra.csv", index=False)

    # ------------------------------------------------------------- RQ1 trade-off table
    trows, statements = [], []
    for m in CORE + ["segformer_b2"]:
        row = {"model": m, "label": MODELS[m].label, "family": MODELS[m].family}
        b = bench[(bench.model == m) & (bench.scale == 512)] if len(bench) else pd.DataFrame()
        if len(b):
            b = b.iloc[0]
            row.update(params_M=b.params_b / 1e6, GFLOPs=b.gflops, latency_ms=b[f"{a.precision}_ms"],
                       FPS=b[f"{a.precision}_fps"], peak_mem_MB=b[f"{a.precision}_mem"],
                       cpu_latency_ms=b.get("cpu_fp32_ms"))
        for d in ("deepglobe", "loveda"):
            s = summ[(summ.dataset == d) & (summ.run == base_name(m))]
            if len(s):
                row[f"mIoU_{d}"] = s.mIoU_mean.iloc[0]
                row[f"mIoU_sd_{d}"] = s.mIoU_std.iloc[0]
            c = comp[(comp.dataset == d) & (comp.B == m)] if len(comp) else pd.DataFrame()
            if len(c):   # report as (model - LiteUrbanNet)
                row[f"delta_vs_lite_{d}"] = -c.delta.iloc[0]
                row[f"delta_ci_{d}"] = [-c.ci95.iloc[0][1], -c.ci95.iloc[0][0]]
        trows.append(row)
    trade = pd.DataFrame(trows)
    if len(trade):
        trade.to_csv(dst / "tradeoff.csv", index=False)
        lite = trade[trade.model == REF_LIGHT]
        if len(lite):
            lite = lite.iloc[0]
            for _, h in trade[trade.family == "heavy"].iterrows():
                for d in ("deepglobe", "loveda"):
                    c = comp[(comp.dataset == d) & (comp.B == h.model)] if len(comp) else pd.DataFrame()
                    if not len(c) or "latency_ms" not in trade or pd.isna(h.get("latency_ms")):
                        continue
                    c = c.iloc[0]
                    sp = h.latency_ms / lite.latency_ms
                    pr = 100 * (1 - lite.params_M / h.params_M)
                    fr = 100 * (1 - lite.GFLOPs / h.GFLOPs)
                    verb = "gains" if c.delta > 0 else "loses"
                    p_txt = f"= {c.p_holm:.3g}" if c.p_holm > 0 else f"< {2 / c.n_boot:.1g}"   # bootstrap resolution
                    seeds = f"{c.n_seeds} seed" + ("s" if c.n_seeds != 1 else "")
                    statements.append(
                        f"- **{d}**: compared with {h.label}, LiteUrbanNet {verb} {abs(c.delta) * 100:.2f} mIoU points "
                        f"(95 % CI {c.ci95[0] * 100:+.2f} to {c.ci95[1] * 100:+.2f}; {seeds}, "
                        f"{c.n_tiles} test tiles; Holm-adjusted bootstrap p {p_txt}) while using {pr:.0f} % fewer parameters, "
                        f"{fr:.0f} % fewer GFLOPs and running {sp:.2f}x faster "
                        f"({lite.latency_ms:.1f} vs {h.latency_ms:.1f} ms per 512 px tile, {a.precision}, batch 1, "
                        f"{a.bench}).")
        (dst / "tradeoff_statements.md").write_text(
            "# Trade-off statements (generated from result files; do not edit numbers by hand)\n\n"
            + ("\n".join(statements) if statements else "_needs both the core runs and benchmark_<tag>.json_") + "\n")
        tex = pd.DataFrame({
            "Model": trade.label,
            "Params (M)": trade.get("params_M", pd.Series(dtype=float)).map(lambda v: f"{v:.2f}" if pd.notna(v) else "--"),
            "GFLOPs": trade.get("GFLOPs", pd.Series(dtype=float)).map(lambda v: f"{v:.1f}" if pd.notna(v) else "--"),
            "Latency (ms)": trade.get("latency_ms", pd.Series(dtype=float)).map(lambda v: f"{v:.1f}" if pd.notna(v) else "--"),
            "DeepGlobe mIoU": [fmt(r.get("mIoU_deepglobe"), r.get("mIoU_sd_deepglobe")) for _, r in trade.iterrows()],
            "LoveDA mIoU": [fmt(r.get("mIoU_loveda"), r.get("mIoU_sd_loveda")) for _, r in trade.iterrows()],
        })
        to_latex(tex, dst / "tradeoff.tex", "RQ1 accuracy-efficiency trade-off (512 px input)")
        try:
            md = tex.to_markdown(index=False)
        except ImportError:                                  # 'tabulate' not installed
            md = tex.to_string(index=False)
        (dst / "tradeoff.md").write_text(md + "\n")

    # ------------------------------------------------------------- RQ2 scale
    sc = summ[(summ.loss == "hybrid") & (summ.domain == "all") & summ.model.isin([REF_LIGHT, REF_HEAVY])].copy()
    sc = sc[~sc.run.str.contains("__ep|__st")]              # exclude epoch/step-budget variants
    if len(bench):
        cols = [c for c in ("gflops", f"{a.precision}_ms", f"{a.precision}_e2e_ms", f"{a.precision}_mem")
                if c in bench]
        sc = sc.merge(bench[["model", "scale", *cols]], on=["model", "scale"], how="left")
    sc.to_csv(dst / "scale.csv", index=False)

    # ------------------------------------------------------------- RQ3 shift (+ TTA)
    lv = df[(df.dataset == "loveda") & (df.loss == "hybrid") & (df.scale == 512)]
    shift_rows = []
    for (run, model, dom), sub in lv.groupby(["run", "model", "domain"]):
        for tgt in ("urban", "rural"):
            r = {"run": run, "model": model, "source": dom, "target": tgt, "n_seeds": len(sub)}
            for k in ("none", "temp", "adabn", "tent", "tent_r"):
                for met in ("mIoU", "ECE", "mBIoU"):
                    col = f"{met}_{k}_{tgt}"
                    if k == "none" and met == "mIoU" and col not in sub:
                        col = f"mIoU_{tgt}"                    # fallback: by_domain from test_metrics.json
                    if col in sub and sub[col].notna().any():
                        pre = k if met == "mIoU" else f"{met}_{k}"   # mIoU columns keep their old names
                        r[f"{pre}_mean"], r[f"{pre}_sd"] = sub[col].mean(), sub[col].std()
            if f"mIoU_none_{tgt}" in sub and f"mIoU_{tgt}" in sub:
                diff = (sub[f"mIoU_none_{tgt}"] - sub[f"mIoU_{tgt}"]).abs().max()
                if pd.notna(diff) and diff > 1e-6:
                    checks.append(f"loveda/{run}: per-domain re-score differs from test_metrics by {diff:.2e} ({tgt})")
            if f"T_{tgt}" in sub:
                r["temperature_mean"] = sub[f"T_{tgt}"].mean()
            shift_rows.append(r)
    shift = pd.DataFrame(shift_rows)
    shift.to_csv(dst / "shift.csv", index=False)

    # ------------------------------------------------------------- ablations
    abl = []
    for d in ("deepglobe", "loveda"):
        for run, what in ((base_name("liteurbannet"), "full (scSE, Dice + weighted CE)"),
                          (base_name("unet_mnv2"), "without scSE"),
                          (base_name("liteurbannet", loss="ce"), "weighted CE only"),
                          (base_name("liteurbannet", loss="dice"), "Dice only")):
            s = summ[(summ.dataset == d) & (summ.run == run)]
            if len(s):
                abl.append({"dataset": d, "variant": what, "mIoU": fmt(s.mIoU_mean.iloc[0], s.mIoU_std.iloc[0]),
                            "mBIoU": fmt(s.mBIoU_mean.iloc[0], s.mBIoU_std.iloc[0]), "seeds": int(s.n_seeds.iloc[0])})
    if abl:
        abl = pd.DataFrame(abl)
        abl.to_csv(dst / "ablations.csv", index=False)
        to_latex(abl, dst / "ablations.tex", "Ablations (LiteUrbanNet)")

    (dst / "checks.txt").write_text("\n".join(checks) + "\n" if checks else "all checks passed\n")
    print(f"{len(df)} runs -> {dst}")
    print("\n".join(checks) if checks else "all checks passed")


if __name__ == "__main__":
    main()
