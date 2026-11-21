"""Index a dataset, validate every tile, count native class pixels, write the fixed split.

    python prepare_splits.py --dataset deepglobe --data-root /path/to/deepglobe
    python prepare_splits.py --dataset loveda    --data-root /path/to/LoveDA

Output: <out>/splits/<dataset>.json (relative file paths, so the same split works
on Kaggle and locally) and <out>/splits/<dataset>_class_stats.csv.
The split algorithm and its seed are fixed, so the split is reproducible.
"""
import argparse

import numpy as np

from lun.data import DATASETS, build_index, class_weights, resolve_root
from lun.runner import out_root, split_path
from lun.utils import write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--data-root")
    ap.add_argument("--out")
    ap.add_argument("--split-seed", type=int, default=42)
    a = ap.parse_args()
    root = resolve_root(a.dataset, a.data_root)
    meta = build_index(a.dataset, root, a.split_seed)
    out = split_path(a.dataset, out_root(a.out))
    write_json(out, meta)

    C = meta["num_classes"]
    lines = ["subset,class,pixels,fraction_pct"]
    for subset in ("train", "val", "test"):
        cnt = np.sum([meta["tiles"][t]["counts"] for t in meta[subset]], axis=0)
        for c in range(C):
            lines.append(f"{subset},{meta['class_names'][c]},{int(cnt[c])},{100 * cnt[c] / max(cnt.sum(), 1):.3f}")
    out.with_name(f"{a.dataset}_class_stats.csv").write_text("\n".join(lines) + "\n")

    print(f"{meta['split_method']}")
    print(f"train/val/test = {len(meta['train'])}/{len(meta['val'])}/{len(meta['test'])}; "
          f"skipped {meta['n_missing']} unreadable/mismatched tiles {meta['missing'][:5]}")
    if a.dataset == "loveda":
        for s in ("train", "val", "test"):
            doms = [meta["tiles"][t]["domain"] for t in meta[s]]
            print(f"  {s}: urban {doms.count('urban')}, rural {doms.count('rural')}")
    w = class_weights(meta, meta["train"])
    print("class weights (train tiles):", {n: round(x, 3) for n, x in zip(meta["class_names"], w)})
    print("wrote", out)


if __name__ == "__main__":
    main()
