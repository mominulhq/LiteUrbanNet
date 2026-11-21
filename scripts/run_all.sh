#!/usr/bin/env bash
# Reproduce every experiment of the paper on one GPU, then the analysis and figures.
# Resumable: finished runs and finished test-time-adaptation outputs are skipped on a re-run.
#
#   export DG_DATA=/path/to/DeepGlobe       # folder containing train/*_sat.jpg and class_dict.csv
#   export LOVEDA_DATA=/path/to/LoveDA      # folder containing Train/ and Val/
#   bash scripts/run_all.sh                 # optional: PYTHON=/path/to/python WORKERS=6
#
# Expect roughly 130-140 GPU-hours on a laptop RTX-class GPU with 8 GB (96 training runs).
set -u
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
W=${WORKERS:-6}
export PYTHONUNBUFFERED=1
mkdir -p work/logs

# 1. Data splits (the paper's splits are already in work/splits/; this only re-creates missing ones)
for d in deepglobe loveda; do
  [ -f "work/splits/$d.json" ] || $PY prepare_splits.py --dataset "$d"
done

# 2. Training grid: 96 runs (RQ1 core + SegFormer-B2, RQ2 scale, RQ3 single-domain, loss ablation)
$PY run_grid.py --groups core scale shift loss heavy_plus --gpus 0 --budget-h 1000 --reserve-min 5 \
    -- --workers "$W" --cache-dir work/cache

# 3. Latency, FLOPs and memory (random weights; close other GPU programs first)
$PY benchmark.py --tag gpu --cpu --cpu-scales 512
$PY benchmark.py --tag gpu_loveda --native 1024 --scales 512 1024 --models liteurbannet unet_r50 segformer_b0

# 4. Test-time adaptation and calibration on LoveDA (no target labels are used for adaptation).
#    TENT/TENT-R are skipped at 1024 px: their fp32 backward pass needs more than 8 GB.
$PY run_tta.py --workers "$W" --exclude x1024
$PY run_tta.py --workers "$W" --exclude x512 --methods none temp adabn

# 5. Qualitative predictions, statistics, tables and figures
$PY predict_tiles.py --dataset deepglobe
$PY predict_tiles.py --dataset loveda
$PY analyze.py --bench gpu
$PY make_figures.py --bench gpu --formats pdf png
echo "done: tables in work/outputs/tables, figures in work/outputs/figures"
