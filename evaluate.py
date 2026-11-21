"""Re-evaluate finished runs on the test set from best.pt (for example after a metric
change), without retraining. Selection is untouched: best.pt was chosen on validation.

    python evaluate.py --runs work/runs/deepglobe/liteurbannet__x512__hybrid__all/seed42
    python evaluate.py --all --dataset deepglobe          # every finished run of a dataset
"""
import argparse
import time

from lun.evaluation import evaluate, make_logit_fn
from lun.runner import device, eval_loader, load_meta, load_trained, out_root
from lun.utils import read_json, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--dataset", choices=["deepglobe", "loveda"])
    ap.add_argument("--out")
    ap.add_argument("--data-root")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--suffix", default="", help="write test_metrics<suffix>.json instead of overwriting")
    a = ap.parse_args()
    out = out_root(a.out)
    from pathlib import Path
    runs = [Path(r) for r in a.runs]
    if a.all:
        runs += sorted(p.parent for p in (out / "runs" / a.dataset).glob("*/seed*/best.pt"))
    dev = device()
    for run in runs:
        model, cfg = load_trained(run, dev)
        meta = load_meta(cfg["dataset"], out)
        ids = meta["test"][:cfg["max_eval"]] if cfg.get("max_eval") else meta["test"]
        loader = eval_loader(meta, ids, cfg["dataset"], cfg["scale"], cfg["eval_batch"], a.workers,
                             a.data_root or cfg.get("data_root"), None)
        window = cfg["window"] if cfg["scale"] > cfg["window"] else None
        t0 = time.time()
        res = evaluate(make_logit_fn(model, cfg["amp"], window), loader, dev, meta, per_tile=True,
                       boundary_frac=cfg["boundary_frac"], ece_pixels=cfg["ece_pixels"], ece_seed=cfg["seed"])
        summ = res.summary()
        old = read_json(run / "test_metrics.json") if (run / "test_metrics.json").exists() else {}
        for k in ("job", "smoke", "best_epoch", "val_mIoU", "params", "train_seconds", "mean_epoch_seconds"):
            if k in old:
                summ[k] = old[k]
        summ["test_eval_seconds"] = time.time() - t0
        res.save_tiles(run / f"test_tiles{a.suffix}.npz")
        write_json(run / f"test_metrics{a.suffix}.json", summ)
        print(f"{run}: mIoU {summ['mIoU']:.4f}")


if __name__ == "__main__":
    main()
