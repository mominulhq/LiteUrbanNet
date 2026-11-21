"""RQ3: test-time adaptation on LoveDA, per target domain, for finished runs.

For every selected LoveDA run and every test domain (urban, rural) this script:
  1. reloads best.pt (fresh copy per method and domain, so adaptations never leak);
  2. adapts with AdaBN, TENT or TENT-R on the UNLABELLED test images of that domain,
     or applies temperature scaling fitted on the run's own SOURCE-domain validation split;
  3. evaluates on the same tiles (test labels used only for scoring).
'none' re-scores the un-adapted model per domain (its mIoU must equal test_metrics.json 'by_domain';
analyze.py checks this) so that ECE and Boundary IoU per domain exist for the baseline too.

    python run_tta.py                         # all LoveDA runs of groups 'shift' and 'core'
    python run_tta.py --models liteurbannet unet_r50 segformer_b0
"""
import argparse
import time

from lun.evaluation import evaluate, make_logit_fn
from lun.experiments import TTA
from lun.runner import device, eval_loader, load_meta, load_trained, out_root
from lun.data import filter_domain
from lun.tta import Tent, adabn, fit_temperature, guard_hits
from lun.utils import write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", help="restrict to these model keys")
    ap.add_argument("--exclude", nargs="*", default=[], help="skip run dirs whose name contains any of these")
    ap.add_argument("--methods", nargs="+", default=["none", "temp", "adabn", "tent", "tent_r"],
                    choices=["none", "temp", "adabn", "tent", "tent_r"])
    ap.add_argument("--out")
    ap.add_argument("--data-root")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out = out_root(a.out)
    dev = device()
    meta = load_meta("loveda", out)
    runs = sorted(p.parent for p in (out / "runs" / "loveda").glob("*/seed*/test_metrics.json"))
    for run in runs:
        model_key = run.parent.name.split("__")[0]
        if a.models and model_key not in a.models:
            continue
        if any(s in run.parent.name for s in a.exclude):
            continue
        for dom in ("urban", "rural"):
            ids = [t for t in meta["test"] if meta["tiles"][t]["domain"] == dom]
            for method in a.methods:
                dst = run / "tta" / f"{method}_{dom}.json"
                if dst.exists() and not a.force:
                    continue
                model, cfg = load_trained(run, dev)
                window = cfg["window"] if cfg["scale"] > cfg["window"] else None
                loader = eval_loader(meta, ids, "loveda", cfg["scale"], TTA["eval_batch"], a.workers,
                                     a.data_root or cfg.get("data_root"))
                t0 = time.time()
                if method == "none":                                   # un-adapted, per domain (ECE/BIoU baseline)
                    res = evaluate(make_logit_fn(model, cfg["amp"], window), loader, dev, meta, per_tile=True,
                                   boundary_frac=cfg["boundary_frac"], ece_pixels=cfg["ece_pixels"],
                                   ece_seed=cfg["seed"])
                    info = {}
                elif method == "adabn":
                    n_bn = adabn(model, loader, dev, cfg["amp"], window)
                    res = evaluate(make_logit_fn(model, cfg["amp"], window), loader, dev, meta, per_tile=True,
                                   boundary_frac=cfg["boundary_frac"], ece_pixels=cfg["ece_pixels"],
                                   ece_seed=cfg["seed"])
                    info = {"n_bn_layers": n_bn, "bn_single_value_fallbacks": guard_hits(model)}
                elif method == "temp":
                    base = make_logit_fn(model, cfg["amp"], window)
                    va_ids = filter_domain(meta, meta["val"], cfg["domain"])   # source domain, as in training
                    va_loader = eval_loader(meta, va_ids, "loveda", cfg["scale"], TTA["eval_batch"], a.workers,
                                            a.data_root or cfg.get("data_root"))
                    T, n_pix = fit_temperature(base, va_loader, dev, meta, TTA["ts_pixels_per_tile"], cfg["seed"])
                    res = evaluate(lambda x, base=base, T=T: base(x) / T, loader, dev, meta, per_tile=True,
                                   boundary_frac=cfg["boundary_frac"], ece_pixels=cfg["ece_pixels"],
                                   ece_seed=cfg["seed"])
                    info = {"temperature": T, "ts_pixels": n_pix, "ts_val_tiles": len(va_ids)}
                else:
                    e0 = TTA["tent_r_e0_frac"] if method == "tent_r" else None
                    tent = Tent(model, meta["active"], lr=TTA["tent_lr"], window=window, e0_frac=e0)
                    res = evaluate(tent, loader, dev, meta, per_tile=True, boundary_frac=cfg["boundary_frac"],
                                   ece_pixels=cfg["ece_pixels"], ece_seed=cfg["seed"], grad_mode=True)
                    info = {"n_bn_layers": tent.n_bn, "n_adapted_params": tent.n_params, "lr": TTA["tent_lr"],
                            "e0": tent.e0, "pixels_used_frac": tent.kept / max(tent.total, 1),
                            "steps_skipped": tent.skipped, "bn_single_value_fallbacks": guard_hits(model)}
                summ = res.summary()
                summ.update(method=method, target_domain=dom, source_domain=cfg["domain"], model=model_key,
                            seed=cfg["seed"], seconds=time.time() - t0, batch=TTA["eval_batch"], **info)
                dst.parent.mkdir(exist_ok=True)
                res.save_tiles(dst.with_suffix(".npz"))
                write_json(dst, summ)
                print(f"{run.parent.name} s{cfg['seed']} {method:5s} -> {dom}: mIoU {summ['mIoU']:.4f}", flush=True)
                del model


if __name__ == "__main__":
    main()
