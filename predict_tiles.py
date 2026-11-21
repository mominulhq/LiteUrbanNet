"""Predictions on a few test tiles for the qualitative figure.

Tile-selection rule (fixed in advance, so examples are not cherry-picked): the test
tiles at the 10th, 50th and 90th percentile of LiteUrbanNet's per-tile pixel
accuracy (seed 42, 512 px run). The same tiles are shown for every model.

    python predict_tiles.py --dataset deepglobe
    python predict_tiles.py --dataset loveda --models liteurbannet unet_r50 segformer_b0

Writes <out>/outputs/qualitative_<dataset>.npz (images and label maps downsampled to
--display px for the figure; predictions are made exactly as in evaluation).
"""
import argparse

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from lun.data import SegTiles, resolve_root
from lun.models import main_output
from lun.runner import device, load_meta, load_trained, out_root, run_dir

PERCENTILES = (10, 50, 90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["deepglobe", "loveda"])
    ap.add_argument("--models", nargs="+", default=["liteurbannet", "unet_r50"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--display", type=int, default=512)
    ap.add_argument("--out")
    ap.add_argument("--data-root")
    a = ap.parse_args()
    out = out_root(a.out)
    meta = load_meta(a.dataset, out)
    act, ign = meta["active"], meta["ignore_index"]

    ref = run_dir(out, a.dataset, f"{a.models[0]}__x512__hybrid__all", a.seed)
    z = np.load(ref / "test_tiles.npz")
    cms = z["tile_cms"][:, act][:, :, act]
    acc = np.trace(cms, axis1=1, axis2=2) / np.maximum(cms.sum((1, 2)), 1)
    order = np.argsort(acc)
    picks = list(dict.fromkeys(int(order[min(len(order) - 1, int(round(p / 100 * (len(order) - 1))))])
                               for p in PERCENTILES))         # no duplicates when the test set is tiny
    tids = [str(z["tile_ids"][i]) for i in picks]
    pct = {int(order[min(len(order) - 1, int(round(p / 100 * (len(order) - 1))))]): p for p in reversed(PERCENTILES)}
    rules = [f"P{pct[i]} ({100 * acc[i]:.0f} % acc.)" for i in picks]
    print("selected tiles:", dict(zip(tids, rules)))

    dev = device()
    S = a.display
    root = resolve_root(a.dataset, a.data_root)
    raw = SegTiles(meta, tids, root, S, train=False)
    images = [cv2.resize(np.asarray(cv2.cvtColor(cv2.imread(str(root / meta["tiles"][t]["img"])),
                                                 cv2.COLOR_BGR2RGB)), (S, S), interpolation=cv2.INTER_AREA)
              for t in tids]
    gts = [cv2.resize(raw[i][1].numpy(), (S, S), interpolation=cv2.INTER_NEAREST) for i in range(len(tids))]
    res = {"tile_ids": np.array(tids), "rule": np.array(rules), "models": np.array(a.models),
           "image": np.stack(images), "gt": np.stack(gts)}
    for m in a.models:
        model, cfg = load_trained(run_dir(out, a.dataset, f"{m}__x512__hybrid__all", a.seed), dev)
        ds = SegTiles(meta, tids, root, cfg["scale"], train=False)
        preds = []
        with torch.no_grad():
            for i in range(len(tids)):
                x, y, _ = ds[i]
                lo = main_output(model(x[None].to(dev))).float()
                lo = F.interpolate(lo, size=tuple(y.shape), mode="bilinear", align_corners=False)[0, act]
                p = np.asarray(act)[lo.argmax(0).cpu().numpy()].astype(np.uint8)
                preds.append(cv2.resize(p, (S, S), interpolation=cv2.INTER_NEAREST))
        res[f"pred_{m}"] = np.stack(preds)
    dst = out / "outputs" / f"qualitative_{a.dataset}.npz"
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, **res)
    print("wrote", dst, "| ignore index", ign)


if __name__ == "__main__":
    main()
