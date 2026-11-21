"""All result figures, drawn from the result files.

    python make_figures.py --bench t4

Output: <out>/outputs/figures/<name>.pdf (vector) and .png (600 dpi).

Legibility rules applied to every figure:
  * drawn at final print size (single column 8.5 cm, double column 17.5 cm), so
    9 pt text stays 9 pt in the paper; tick labels >= 8 pt;
  * one y-axis per panel; recessive grid; no 3-D, no shadows;
  * colour encodes ROLE, with at most three hues (LiteUrbanNet, other lightweight,
    heavyweight) taken from a colour-vision-deficiency-validated palette; every
    role also has its own marker shape and points are labelled directly, so the
    figures survive greyscale printing;
  * error bars = SD over seeds; confidence intervals = paired tile bootstrap (95 %).
Figures whose inputs do not exist yet are skipped with a message.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402

from lun.models import MODELS  # noqa: E402
from lun.runner import load_meta, out_root  # noqa: E402
from lun.utils import read_json  # noqa: E402

CM = 1 / 2.54
W1, W2 = 8.5 * CM, 17.5 * CM
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
C_LITE, C_HEAVY, C_LIGHT = "#2a78d6", "#eb6834", "#1baf7a"      # reference palette slots 1-3
BLUES = LinearSegmentedColormap.from_list(
    "seq", ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
DS_LABEL = {"deepglobe": "DeepGlobe", "loveda": "LoveDA"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "figure.constrained_layout.use": True,          # keeps panel labels from colliding
})


def role(model):
    if model == "liteurbannet":
        return C_LITE, "*", 11
    if MODELS.get(model) and MODELS[model].family == "heavy":
        return C_HEAVY, "s", 6
    return C_LIGHT, "o", 6


def label(model):
    return MODELS[model].label if model in MODELS else model


FORMATS = ["pdf", "png"]


def save(fig, dst: Path, name: str):
    dst.mkdir(parents=True, exist_ok=True)
    for ext in FORMATS:
        fig.savefig(dst / f"{name}.{ext}", **({"dpi": 600} if ext == "png" else {}))
    plt.close(fig)
    print("  wrote", name)


def plain_log_x(ax):
    """Log x-axis with plain millisecond tick labels (e.g. 20, 50, 100) instead of 2x10^1."""
    from matplotlib.ticker import FuncFormatter, LogLocator
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))


def role_legend(ax, loc="lower right"):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, marker=m, ls="", ms=s if m != "*" else 9, label=t)
         for c, m, s, t in ((C_LITE, "*", 9, "LiteUrbanNet"), (C_LIGHT, "o", 6, "other lightweight"),
                            (C_HEAVY, "s", 6, "heavyweight"))]
    ax.legend(handles=h, loc=loc, frameon=False, handletextpad=0.3, borderaxespad=0.2)


# ------------------------------------------------------------------------- figures
def fig_tradeoff(tab: Path, dst: Path):
    """RQ1: mIoU vs measured latency, both datasets, Pareto front."""
    f = tab / "tradeoff.csv"
    if not f.exists():
        return print("  skip tradeoff (tables/tradeoff.csv missing)")
    t = pd.read_csv(f)
    if "latency_ms" not in t or t.latency_ms.isna().all():
        return print("  skip tradeoff (no benchmark latency)")
    fig, axes = plt.subplots(1, 2, figsize=(W2, 7.0 * CM))
    for ax, d in zip(axes, ("deepglobe", "loveda")):
        sub = t.dropna(subset=["latency_ms", f"mIoU_{d}"])
        if sub.empty:
            ax.set_visible(False)
            continue
        x, y = sub.latency_ms.values, 100 * sub[f"mIoU_{d}"].values
        e = 100 * sub[f"mIoU_sd_{d}"].fillna(0).values
        order = np.argsort(x)
        best, fx, fy = -np.inf, [], []
        for i in order:                                       # Pareto front (lower latency, higher mIoU)
            if y[i] > best:
                best = y[i]
                fx.append(x[i])
                fy.append(y[i])
        ax.step(fx, fy, where="post", color=MUTED, lw=1.0, ls="--", zorder=1, label="Pareto front")
        for xi, yi, ei, m in zip(x, y, e, sub.model):
            c, mk, ms = role(m)
            ax.errorbar(xi, yi, yerr=ei, fmt=mk, color=c, ms=ms, mec="white", mew=0.6, elinewidth=1.0,
                        capsize=2, zorder=3)
            ax.annotate(label(m), (xi, yi), xytext=(4, 3), textcoords="offset points", fontsize=7.5, color=INK2)
        plain_log_x(ax)
        ax.set_xlabel("Latency per 512 px tile (ms, log scale)")
        ax.set_ylabel("Test mIoU (%)")
        ax.set_title(DS_LABEL[d], loc="left", color=INK)
    role_legend(axes[0])
    save(fig, dst, "fig_tradeoff_latency_miou")


def fig_delta(tab: Path, dst: Path):
    """RQ1: paired difference of every model from LiteUrbanNet, 95 % bootstrap CI."""
    f = tab / "comparisons.csv"
    if not f.exists():
        return print("  skip delta (tables/comparisons.csv missing)")
    c = pd.read_csv(f)
    c["lo"] = c.ci95.map(lambda s: -100 * json.loads(s)[1])  # (B - Lite) in points
    c["hi"] = c.ci95.map(lambda s: -100 * json.loads(s)[0])
    c["d"] = -100 * c.delta
    ds = [d for d in ("deepglobe", "loveda") if d in set(c.dataset)]
    fig, axes = plt.subplots(1, len(ds), figsize=(W2 if len(ds) > 1 else W1, 6.5 * CM), sharey=True, squeeze=False)
    models = list(dict.fromkeys(c.sort_values("d").B))
    for ax, d in zip(axes[0], ds):
        sub = c[c.dataset == d].set_index("B").reindex(models)
        yy = np.arange(len(models))
        for yi, m in zip(yy, models):
            if pd.isna(sub.loc[m, "d"]):
                continue
            col, mk, ms = role(m)
            ax.plot([sub.loc[m, "lo"], sub.loc[m, "hi"]], [yi, yi], color=col, lw=2, solid_capstyle="round")
            ax.plot(sub.loc[m, "d"], yi, mk, color=col, ms=ms, mec="white", mew=0.6)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_yticks(yy, [label(m) for m in models])
        ax.set_xlabel("mIoU difference vs LiteUrbanNet (points)")
        ax.set_title(DS_LABEL[d], loc="left")
        ax.grid(axis="y", visible=False)
    save(fig, dst, "fig_delta_vs_liteurbannet")


def fig_per_class(tab: Path, out: Path, dst: Path):
    f = tab / "runs.csv"
    if not f.exists():
        return print("  skip per-class (runs.csv missing)")
    r = pd.read_csv(f)
    r = r[r.run.str.endswith("__x512__hybrid__all")]
    for d in ("deepglobe", "loveda"):
        sub = r[r.dataset == d]
        if sub.empty:
            continue
        cls = [c for c in sub.columns if c.startswith("iou_") and sub[c].notna().any()]
        mat = sub.groupby("model")[cls].mean() * 100
        mat = mat.loc[sorted(mat.index, key=lambda m: (MODELS[m].family == "heavy", m != "liteurbannet", m))]
        fig, ax = plt.subplots(figsize=(W2, (1.6 + 0.55 * len(mat)) * CM))
        im = ax.imshow(mat.values, cmap=BLUES, vmin=0, vmax=100, aspect="auto")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat.values[i, j]
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.5, color="white" if v > 60 else INK)
        ax.set_xticks(range(len(cls)), [c[4:].replace("_", " ") for c in cls], rotation=0)
        ax.set_yticks(range(len(mat)), [label(m) for m in mat.index])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
        cb.set_label("IoU (%)")
        cb.outline.set_visible(False)
        ax.set_title(f"{DS_LABEL[d]}: per-class IoU, mean of seeds", loc="left")
        save(fig, dst, f"fig_per_class_iou_{d}")


def fig_scale(tab: Path, dst: Path):
    """RQ2: accuracy vs latency across input scales."""
    f = tab / "scale.csv"
    if not f.exists():
        return print("  skip scale (scale.csv missing)")
    s = pd.read_csv(f)
    lat = [c for c in s.columns if c.endswith("_ms") and "e2e" not in c]
    if not lat or s[lat[0]].isna().all():
        return print("  skip scale (no benchmark latency per scale)")
    lat = lat[0]
    ds = [d for d in ("deepglobe", "loveda") if d in set(s.dataset)]
    fig, axes = plt.subplots(2, len(ds), figsize=(W2 if len(ds) > 1 else W1, 11 * CM), squeeze=False, sharex="col")
    for j, d in enumerate(ds):
        sub = s[s.dataset == d].sort_values("scale")
        for m, g in sub.groupby("model"):
            c, mk, ms = role(m)
            for i, (col, ylab) in enumerate((("mIoU", "Test mIoU (%)"), ("mBIoU", "Boundary IoU (%)"))):
                ax = axes[i, j]
                if f"{col}_mean" not in g or g[f"{col}_mean"].isna().all():
                    continue
                ax.errorbar(g[lat], 100 * g[f"{col}_mean"], yerr=100 * g[f"{col}_std"].fillna(0), fmt=f"-{mk}",
                            color=c, ms=ms, mec="white", mew=0.6, capsize=2, label=label(m))
                for _, p in g.iterrows():
                    ax.annotate(f"{int(p.scale)} px", (p[lat], 100 * p[f"{col}_mean"]), xytext=(4, -9),
                                textcoords="offset points", fontsize=7.5, color=INK2)
                ax.set_ylabel(ylab)
        axes[0, j].set_title(DS_LABEL[d], loc="left")
        axes[1, j].set_xlabel("Latency per tile (ms, log scale)")
        plain_log_x(axes[1, j])
        axes[0, j].legend(frameon=False, loc="lower right")
    save(fig, dst, "fig_scale_vs_capacity")


def fig_shift(tab: Path, dst: Path):
    """RQ3: in-domain vs cross-domain mIoU and test-time adaptation."""
    f = tab / "shift.csv"
    if not f.exists():
        return print("  skip shift (shift.csv missing)")
    s = pd.read_csv(f)
    s = s[s.source.isin(["urban", "rural"])]
    if s.empty:
        return print("  skip shift (no single-domain runs yet)")
    fig, axes = plt.subplots(1, 2, figsize=(W2, 7 * CM), sharey=True)
    methods = (("none", "no adaptation", MUTED, "o"), ("adabn", "AdaBN", C_LITE, "D"), ("tent", "TENT", C_HEAVY, "^"),
               ("tent_r", "TENT-R (reliable pixels)", C_LIGHT, "s"))
    for ax, src in zip(axes, ("urban", "rural")):
        sub = s[s.source == src]
        models = list(dict.fromkeys(sub.model))
        for k, m in enumerate(models):
            for tgt, off in ((src, -0.18), ("rural" if src == "urban" else "urban", 0.18)):
                row = sub[(sub.model == m) & (sub.target == tgt)]
                if row.empty:
                    continue
                row = row.iloc[0]
                for key, lab, col, mk in methods:
                    if key == "none" or tgt != src:
                        v = row.get(f"{key}_mean")
                        if pd.notna(v):
                            sd = row.get(f"{key}_sd")
                            ax.errorbar(k + off, 100 * v, yerr=0 if pd.isna(sd) else 100 * sd, fmt=mk, color=col,
                                        ms=5, mec="white", mew=0.5, capsize=2, label=lab if k == 0 else None)
        # left point of each pair = in-domain test, right point = cross-domain test (state in the caption)
        ax.set_xticks(range(len(models)), [f"{label(m)}\nin | cross" for m in models])
        ax.set_title(f"trained on {src.capitalize()}", loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Test mIoU (%)")
    h, lab = axes[0].get_legend_handles_labels()
    uniq = dict(zip(lab, h))
    axes[1].legend(uniq.values(), uniq.keys(), frameon=False, loc="lower right")
    save(fig, dst, "fig_domain_shift_tta")


def fig_shift_calibration(tab: Path, dst: Path):
    """RQ3: expected calibration error on the CROSS-domain test set, per model and method."""
    f = tab / "shift.csv"
    if not f.exists():
        return print("  skip shift calibration (shift.csv missing)")
    s = pd.read_csv(f)
    s = s[s.source.isin(["urban", "rural"]) & (s.source != s.target)]
    if s.empty or not any(c.startswith("ECE_") for c in s.columns):
        return print("  skip shift calibration (no per-domain ECE yet; run run_tta.py)")
    methods = (("none", "no adaptation", MUTED, "o"), ("temp", "temperature scaling (source val)", INK2, "v"),
               ("adabn", "AdaBN", C_LITE, "D"), ("tent", "TENT", C_HEAVY, "^"),
               ("tent_r", "TENT-R (reliable pixels)", C_LIGHT, "s"))
    fig, axes = plt.subplots(1, 2, figsize=(W2, 7 * CM), sharey=True)
    offs = np.linspace(-0.28, 0.28, len(methods))
    for ax, src in zip(axes, ("urban", "rural")):
        sub = s[s.source == src]
        models = list(dict.fromkeys(sub.model))
        for k, m in enumerate(models):
            row = sub[sub.model == m].iloc[0]
            for (key, lab, col, mk), off in zip(methods, offs):
                v, sd = row.get(f"ECE_{key}_mean"), row.get(f"ECE_{key}_sd")
                if pd.notna(v):
                    ax.errorbar(k + off, 100 * v, yerr=0 if pd.isna(sd) else 100 * sd, fmt=mk, color=col, ms=5,
                                mec="white", mew=0.5, capsize=2, label=lab if k == 0 else None)
        ax.set_xticks(range(len(models)), [label(m) for m in models])
        tgt = "rural" if src == "urban" else "urban"
        ax.set_title(f"{src.capitalize()} → {tgt.capitalize()}", loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Cross-domain ECE (%)  ↓ better")
    h, lab = axes[0].get_legend_handles_labels()
    uniq = dict(zip(lab, h))
    fig.legend(uniq.values(), uniq.keys(), frameon=False, loc="outside lower center", ncol=3)
    save(fig, dst, "fig_domain_shift_calibration")


def fig_confusion(out: Path, dst: Path):
    for d in ("deepglobe", "loveda"):
        try:
            meta = load_meta(d, out)
        except SystemExit:
            continue
        mats = {}
        for m in ("liteurbannet", "unet_r50"):
            fs = sorted((out / "runs" / d / f"{m}__x512__hybrid__all").glob("seed*/test_metrics.json"))
            if fs:
                mats[m] = np.sum([np.array(read_json(f)["confusion_active"]) for f in fs], 0)
        if len(mats) < 2:
            continue
        names = [meta["class_names"][c].replace("_land", "").replace("_", " ") for c in meta["active"]]
        fig, axes = plt.subplots(1, 2, figsize=(W2, 8.2 * CM))
        for ax, (m, cm) in zip(axes, mats.items()):
            p = 100 * cm / np.maximum(cm.sum(1, keepdims=True), 1)
            ax.imshow(p, cmap=BLUES, vmin=0, vmax=100)
            for i in range(len(p)):
                for j in range(len(p)):
                    ax.text(j, i, f"{p[i, j]:.0f}", ha="center", va="center", fontsize=7.5,
                            color="white" if p[i, j] > 60 else INK)
            ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
            ax.set_yticks(range(len(names)), names)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Ground truth")
            ax.set_title(f"{label(m)} (row %)", loc="left")
            ax.grid(False)
        save(fig, dst, f"fig_confusion_{d}")


def fig_curves(out: Path, dst: Path):
    fig, axes = plt.subplots(1, 2, figsize=(W2, 6.5 * CM))
    drew = False
    for ax, d in zip(axes, ("deepglobe", "loveda")):
        for m in ("liteurbannet", "unet_r50"):
            logs = sorted((out / "runs" / d / f"{m}__x512__hybrid__all").glob("seed*/train_log.csv"))
            if not logs:
                continue
            curves = [pd.read_csv(f).set_index("epoch").val_mIoU for f in logs]
            df = pd.concat(curves, axis=1)
            c, mk, _ = role(m)
            ax.plot(df.index, 100 * df.mean(axis=1), color=c, label=label(m))
            ax.fill_between(df.index, 100 * df.min(axis=1), 100 * df.max(axis=1), color=c, alpha=0.15, lw=0)
            drew = True
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation mIoU (%)")
        ax.set_title(DS_LABEL[d], loc="left")
    if not drew:
        plt.close(fig)
        return print("  skip curves (no train logs)")
    axes[0].legend(frameon=False, loc="lower right")
    save(fig, dst, "fig_validation_curves")


def fig_qualitative(out: Path, dst: Path):
    """Uses <out>/outputs/qualitative_<dataset>.npz from predict_tiles.py."""
    for d in ("deepglobe", "loveda"):
        f = out / "outputs" / f"qualitative_{d}.npz"
        if not f.exists():
            print(f"  skip qualitative {d} (run predict_tiles.py)")
            continue
        z = np.load(f, allow_pickle=True)
        meta = load_meta(d, out)
        colors = np.array(meta["class_colors"] + [[0, 0, 0]] * (256 - len(meta["class_colors"])), np.uint8)
        colors[meta["ignore_index"]] = [0, 0, 0]
        models = list(z["models"])
        cols = ["Image", "Ground truth", *[label(m) for m in models], f"Errors: {label(models[0])}"]
        n = len(z["tile_ids"])
        fig, axes = plt.subplots(n, len(cols), figsize=(W2, W2 / len(cols) * n * 1.02))
        axes = np.atleast_2d(axes)
        err_cmap = ListedColormap(["#ffffff", C_HEAVY, "#d9d9d6"])   # correct, wrong, ignored
        for i in range(n):
            gt = z["gt"][i]
            panels = [z["image"][i], colors[gt]] + [colors[z[f"pred_{m}"][i]] for m in models]
            wrong = (z[f"pred_{models[0]}"][i] != gt).astype(int)
            wrong[gt == meta["ignore_index"]] = 2
            for j, p in enumerate(panels):
                axes[i, j].imshow(p, interpolation="nearest")
            axes[i, -1].imshow(wrong, cmap=err_cmap, vmin=0, vmax=2, interpolation="nearest")
            axes[i, 0].set_ylabel(f"{z['rule'][i]}", fontsize=7.5)
            for ax in axes[i]:
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
                for s in ax.spines.values():
                    s.set_visible(False)
        for j, c in enumerate(cols):
            axes[0, j].set_title(c, fontsize=8)
        from matplotlib.patches import Patch
        names = [meta["class_names"][c].replace("_land", "").replace("_", " ") for c in meta["active"]]
        edge = {"edgecolor": AXIS, "linewidth": 0.6}                  # white classes stay visible
        fig.legend(handles=[Patch(facecolor=colors[c] / 255, label=nm, **edge) for c, nm in zip(meta["active"], names)]
                   + [Patch(facecolor=C_HEAVY, label="error", **edge),
                      Patch(facecolor="#d9d9d6", label="not labelled", **edge)],
                   loc="outside lower center", ncol=min(9, len(names) + 2), frameon=False)
        save(fig, dst, f"fig_qualitative_{d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--formats", nargs="+", default=["pdf", "png"], choices=["pdf", "png", "svg"],
                    help="png only if a local policy blocks matplotlib's PDF font subsetting")
    a = ap.parse_args()
    FORMATS[:] = a.formats
    out = out_root(a.out)
    tab, dst = out / "outputs" / "tables", out / "outputs" / "figures"
    fig_tradeoff(tab, dst)
    fig_delta(tab, dst)
    fig_per_class(tab, out, dst)
    fig_scale(tab, dst)
    fig_shift(tab, dst)
    fig_shift_calibration(tab, dst)
    fig_confusion(out, dst)
    fig_curves(out, dst)
    fig_qualitative(out, dst)


if __name__ == "__main__":
    main()
