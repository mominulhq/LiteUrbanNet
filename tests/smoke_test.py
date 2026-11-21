"""End-to-end smoke test on tiny SYNTHETIC data (CPU, no downloads, no real results).

    python tests/smoke_test.py --work <empty temp folder>

Builds DeepGlobe-like and LoveDA-like folders with random block-structured tiles,
then runs every script of the pipeline with short settings and checks that the
expected files appear: prepare_splits, train (incl. pause/resume via --deadline,
sliding-window inference, single-domain LoveDA training), evaluate, run_tta,
benchmark, analyze, predict_tiles, make_figures.
Numbers produced here are meaningless and must never be reported.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1]
DG_CLASSES = [("urban_land", 0, 255, 255), ("agriculture_land", 255, 255, 0), ("rangeland", 255, 0, 255),
              ("forest_land", 0, 255, 0), ("water", 0, 0, 255), ("barren_land", 255, 255, 255),
              ("unknown", 0, 0, 0)]


def blocks(rng, size, n_classes, cell=60):
    g = rng.integers(0, n_classes, size=(size // cell + 1, size // cell + 1))
    return np.kron(g, np.ones((cell, cell), np.int64))[:size, :size]


def image_from(lbl, rng, palette):
    img = palette[lbl].astype(np.float32) * 0.6 + rng.normal(0, 25, lbl.shape + (3,))
    return np.clip(img, 0, 255).astype(np.uint8)


def make_deepglobe(root: Path, n=20, size=600, seed=0):
    rng = np.random.default_rng(seed)
    tr = root / "train"
    tr.mkdir(parents=True, exist_ok=True)
    (root / "class_dict.csv").write_text("name,r,g,b\n" + "".join(f"{n},{r},{g},{b}\n" for n, r, g, b in DG_CLASSES))
    rgb = np.array([[r, g, b] for _, r, g, b in DG_CLASSES], np.uint8)
    for i in range(n):
        lbl = blocks(rng, size, 7)
        cv2.imwrite(str(tr / f"{1000 + i}_sat.jpg"), cv2.cvtColor(image_from(lbl, rng, rgb), cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(tr / f"{1000 + i}_mask.png"), cv2.cvtColor(rgb[lbl], cv2.COLOR_RGB2BGR))


def make_loveda(root: Path, size=512, seed=1):
    rng = np.random.default_rng(seed)
    pal = rng.integers(0, 255, size=(8, 3))
    k = 0
    for split, n in (("Train", 10), ("Val", 5)):
        for dom in ("Urban", "Rural"):
            ip, mp = root / split / dom / "images_png", root / split / dom / "masks_png"
            ip.mkdir(parents=True, exist_ok=True)
            mp.mkdir(parents=True, exist_ok=True)
            for _ in range(n):
                lbl = blocks(rng, size, 8, cell=50)             # 0 = no-data, 1..7 classes
                cv2.imwrite(str(ip / f"{k}.png"), cv2.cvtColor(image_from(lbl, rng, pal), cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(mp / f"{k}.png"), lbl.astype(np.uint8))
                k += 1


def run(cmd, env, ok=(0,)):
    t = time.time()
    print("$", " ".join(cmd[1:]), flush=True)
    r = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
    if r.returncode not in ok:
        print(r.stdout[-3000:], r.stderr[-6000:])
        raise SystemExit(f"FAILED (exit {r.returncode}): {' '.join(cmd[1:])}")
    print(f"  ok ({time.time() - t:.0f}s, exit {r.returncode})")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    work = Path(a.work)
    dg, lv, out = work / "deepglobe", work / "loveda", work / "out"
    if not dg.exists():
        make_deepglobe(dg)
    if not lv.exists():
        make_loveda(lv)
    env = {**os.environ, "LUN_OUT": str(out), "DG_DATA": str(dg), "LOVEDA_DATA": str(lv),
           "CUDA_VISIBLE_DEVICES": "-1", "PYTHONUNBUFFERED": "1"}
    py = sys.executable
    common = ["--smoke-epochs", "2", "--batch-size", "2", "--workers", "0", "--no-pretrained", "--eval-batch", "2",
              "--ece-pixels", "500"]

    run([py, "prepare_splits.py", "--dataset", "deepglobe"], env)
    run([py, "prepare_splits.py", "--dataset", "loveda"], env)

    # every model of the zoo builds, trains and tests (DeepGlobe, 512 px)
    for m in ("liteurbannet", "unet_mnv2", "deeplabv3plus_mnv2", "lraspp_mnv3", "segformer_b0", "unetformer_r18",
              "unet_r50", "deeplabv3plus_r50"):
        run([py, "train.py", "--dataset", "deepglobe", "--model", m, "--seed", "42", *common], env)
    # second seed for the paired bootstrap, with pause/resume: deadline forces a pause after epoch 1
    for m in ("liteurbannet", "unet_r50"):
        run([py, "train.py", "--dataset", "deepglobe", "--model", m, "--seed", "43", *common,
             "--deadline", str(time.time() + 1)], env, ok=(3,))
        run([py, "train.py", "--dataset", "deepglobe", "--model", m, "--seed", "43", *common], env)
    # sliding-window inference (scale > window) and the crop path
    run([py, "train.py", "--dataset", "deepglobe", "--model", "liteurbannet", "--seed", "42", "--scale", "1024",
         "--crop", "256", "--window", "512", *common], env)
    # LoveDA: all domains and single-domain (step budget)
    for m in ("liteurbannet", "unet_r50"):
        run([py, "train.py", "--dataset", "loveda", "--model", m, "--seed", "42", *common], env)
        run([py, "train.py", "--dataset", "loveda", "--model", m, "--seed", "42", "--domain", "urban",
             "--steps", "6", *common[2:]], env)

    run([py, "evaluate.py", "--all", "--dataset", "deepglobe", "--workers", "0", "--suffix", "_re"], env)
    run([py, "run_tta.py", "--models", "liteurbannet", "--workers", "0"], env)
    run([py, "benchmark.py", "--tag", "smoke", "--models", "liteurbannet", "unet_r50", "unetformer_r18",
         "--scales", "256", "512", "--iters", "2", "--warmup", "1", "--cpu", "--cpu-scales", "256", "512",
         "--cpu-iters", "2"], env)
    run([py, "analyze.py", "--bench", "smoke", "--precision", "cuda_fp32", "--n-boot", "200"], env)
    run([py, "predict_tiles.py", "--dataset", "deepglobe", "--display", "128"], env)
    run([py, "make_figures.py", "--formats", "png"], env)   # PDF is tested on Kaggle (local DLL policy)
    run([py, "run_grid.py", "--list"], env)
    run([py, "run_grid.py", "--groups", "core", "--dry-run"], env)

    expect = ["splits/deepglobe.json", "splits/loveda.json",
              "runs/deepglobe/liteurbannet__x512__hybrid__all/seed43/test_tiles.npz",
              "runs/deepglobe/liteurbannet__x1024__c256__hybrid__all/seed42/test_metrics.json",
              "runs/loveda/liteurbannet__x512__hybrid__urban__st6/seed42/tta/adabn_rural.json",
              "runs/loveda/liteurbannet__x512__hybrid__urban__st6/seed42/tta/tent_rural.json",
              "runs/loveda/liteurbannet__x512__hybrid__urban__st6/seed42/tta/tent_r_rural.json",
              "runs/loveda/liteurbannet__x512__hybrid__urban__st6/seed42/tta/temp_rural.json",
              "runs/loveda/liteurbannet__x512__hybrid__urban__st6/seed42/tta/none_urban.json",
              "outputs/figures/fig_domain_shift_calibration.png",
              "outputs/benchmark_smoke.json", "outputs/tables/summary.csv", "outputs/tables/comparisons.csv",
              "outputs/tables/shift.csv", "outputs/qualitative_deepglobe.npz",
              "outputs/figures/fig_delta_vs_liteurbannet.png", "outputs/figures/fig_per_class_iou_deepglobe.png",
              "outputs/figures/fig_confusion_deepglobe.png", "outputs/figures/fig_qualitative_deepglobe.png",
              "outputs/figures/fig_domain_shift_tta.png", "outputs/figures/fig_validation_curves.png"]
    missing = [e for e in expect if not (out / e).exists()]
    if missing:
        raise SystemExit("MISSING:\n  " + "\n  ".join(missing))
    print("\nSMOKE TEST PASSED (synthetic data; numbers are meaningless)")


if __name__ == "__main__":
    main()
