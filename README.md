# LiteUrbanNet

**Lightweight land-cover segmentation, evaluated under latency constraints and urban–rural domain shift**

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)

This repository contains the code for LiteUrbanNet, an attention-guided lightweight network for land-cover segmentation of very-high-resolution satellite imagery. It also contains the full protocol used to compare LiteUrbanNet with lightweight and heavyweight networks on accuracy, latency, input resolution and geographic robustness.

The protocol measures the following, along one shared inference path:

- region accuracy and boundary accuracy;
- calibration;
- GPU and CPU latency, FLOPs and peak memory.

Every comparison uses paired bootstrap tests corrected for multiple comparisons. LoveDA's urban and rural domains are used to test robustness to geographic shift, both without adaptation and with label-free test-time adaptation.

<p align="center">
  <img src="docs/liteurbannet_architecture.png" width="95%" alt="LiteUrbanNet architecture">
</p>

## Model

LiteUrbanNet is a U-Net with three components:

- an ImageNet-pretrained **MobileNetV2** encoder;
- **concurrent spatial and channel squeeze-and-excitation (scSE)** attention in every decoder block, applied both to the concatenated skip and decoder features and to the block output;
- a **Dice + class-weighted cross-entropy** training loss.

| Parameters | GFLOPs (512 × 512) | GPU latency, fp16 | CPU latency, fp32 |
|---:|---:|---:|---:|
| 6.90 M | 27.3 | 9.3 ms | 72.0 ms |

Latency is the median forward pass of one 512 × 512 tile at batch size 1. GPU timings are on an NVIDIA RTX 5060 Laptop GPU (8 GB); CPU timings are on an Intel Core Ultra 7 255H.

```python
from lun.models import build_model
model = build_model("liteurbannet", num_classes=7)   # U-Net + MobileNetV2 + scSE
```

## What the code covers

| Research question | Experiments | Entry points |
|---|---|---|
| **RQ1:** accuracy–efficiency trade-off | Nine networks (six lightweight, three heavyweight) × two datasets × three seeds | `run_grid.py --groups core heavy_plus`, `benchmark.py` |
| **RQ2:** input resolution vs model capacity | LiteUrbanNet and U-Net ResNet-50 at 512 / 1024 / 2048 px, compared at matched latency | `run_grid.py --groups scale` |
| **RQ3:** urban–rural shift and test-time adaptation | Single-domain training on LoveDA; AdaBN, TENT, TENT-R and temperature scaling | `run_grid.py --groups shift`, `run_tta.py` |
| Ablations | scSE (LiteUrbanNet vs U-Net MobileNetV2); loss terms | `run_grid.py --groups loss` |

**Compared networks:**
- *Lightweight:* LiteUrbanNet, U-Net MobileNetV2, DeepLabV3+ MobileNetV2, LR-ASPP MobileNetV3-Large, SegFormer-B0 and UNetFormer-R18.
- *Heavyweight:* U-Net ResNet-50, DeepLabV3+ ResNet-50 and SegFormer-B2.

**Protocol:**
- One training recipe for every network: AdamW, learning rate 2e-4, batch size 8, 100 epochs, cosine schedule, mixed precision, and flip and rot90 augmentation.
- The checkpoint is selected on **validation** mIoU, and the test set is scored once at **native label resolution**.
- Metrics: mIoU, Boundary IoU and expected calibration error (ECE).
- Statistics: paired tile-level bootstrap with 10,000 resamples and Holm correction.

## Installation

```bash
git clone https://github.com/mominulhq/LiteUrbanNet.git
cd LiteUrbanNet
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
# install PyTorch for your CUDA version first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

## Data

Both datasets are public and must be downloaded from their providers.

| Dataset | Source | Expected layout |
|---|---|---|
| DeepGlobe Land Cover 2018 | [DeepGlobe challenge](http://deepglobe.org/) (also mirrored on Kaggle) | `train/<id>_sat.jpg`, `train/<id>_mask.png`, `class_dict.csv` |
| LoveDA | [Wang et al., 2021](https://github.com/Junjue-Wang/LoveDA) | `Train/{Urban,Rural}/{images_png,masks_png}/`, `Val/{Urban,Rural}/...` |

Point the code to the data with environment variables, or place the folders in `./data/deepglobe` and `./data/loveda`:

```bash
export DG_DATA=/path/to/DeepGlobe
export LOVEDA_DATA=/path/to/LoveDA
```

The splits used in the paper are in [`work/splits/`](work/splits):

- **DeepGlobe:** 803 labelled tiles split 642 / 80 / 81 (train / val / test).
- **LoveDA:** the official Train set is split 2,270 / 252 (train / val), and the official Val set (1,669 tiles: 677 urban, 992 rural) serves as the test set, because the official Test labels are not public.

`prepare_splits.py` re-creates the splits deterministically.

## Usage

**Train and evaluate one model.** The checkpoint is selected on validation and the test set is scored once:

```bash
python train.py --dataset deepglobe --model liteurbannet --seed 42
python train.py --dataset loveda    --model liteurbannet --seed 42
python train.py --dataset deepglobe --model liteurbannet --seed 42 --scale 1024 --crop 512   # RQ2
python train.py --dataset loveda    --model liteurbannet --seed 42 --domain urban --steps 28300  # RQ3
```

Each run writes `work/runs/<dataset>/<run>/seed<k>/`, which contains:

- `config.json`, with the software environment;
- `train_log.csv`;
- `best.pt`;
- `test_metrics.json`;
- the per-tile confusion matrices.

Runs are resumable.

**Reproduce the paper.** All runs, benchmarks, test-time adaptation, statistics, tables and figures:

```bash
bash scripts/run_all.sh
```

This takes roughly 130–140 GPU-hours on one 8 GB laptop GPU. The individual stages are:

| Script | Purpose |
|---|---|
| `run_grid.py` | Resumable queue over the experiment grid (`--list` shows the groups and their sizes) |
| `benchmark.py` | Latency (fp32/fp16, forward and end-to-end), FLOPs and peak memory on GPU and CPU |
| `run_tta.py` | AdaBN, TENT, TENT-R and temperature scaling on the LoveDA urban/rural test domains |
| `evaluate.py` | Re-scores finished runs from `best.pt` without retraining |
| `analyze.py` | Summary tables, paired bootstrap comparisons with Holm correction, Pareto fronts |
| `make_figures.py`, `predict_tiles.py` | All result figures and the qualitative examples |

**Smoke test.** A CPU-only test on synthetic data that runs the whole pipeline in a few minutes. Its numbers are meaningless:

```bash
python tests/smoke_test.py --work /tmp/lun_smoke
```

## Repository layout

```
lun/                 core package
  data.py            dataset indexing, splits, class weights, tile dataset
  models.py          model registry (shared by training, evaluation and benchmarking)
  losses.py          Dice + class-weighted cross-entropy
  metrics.py         confusion matrices, IoU, Boundary IoU, ECE
  evaluation.py      native-resolution inference and scoring
  tta.py             AdaBN, TENT, TENT-R, temperature scaling
  stats.py           paired bootstrap, Holm correction, Pareto front
  experiments.py     the experiment grid
third_party/         UNetFormer reference implementation (GeoSeg, GPL-3.0)
scripts/run_all.sh   end-to-end reproduction
work/splits/         data splits and class statistics used in the paper
docs/                figures for this README
```

## Citation

The paper describing this work is in preparation. Citation details will be added here on publication. Until then, please cite the repository (see [`CITATION.cff`](CITATION.cff)).

## License

This project is released under the [GNU General Public License v3.0](LICENSE).

- `third_party/unetformer.py` is adapted from [GeoSeg](https://github.com/WangLibo1995/GeoSeg) (GPL-3.0); its header lists the changes.
- Pretrained encoder weights are downloaded by `segmentation-models-pytorch` and `timm` under their own licences.
- The datasets are subject to their providers' terms.

## Acknowledgements

This work builds on [segmentation-models-pytorch](https://github.com/qubvel-org/segmentation_models.pytorch), [timm](https://github.com/huggingface/pytorch-image-models), [GeoSeg](https://github.com/WangLibo1995/GeoSeg), the [DeepGlobe](http://deepglobe.org/) Land Cover challenge and the [LoveDA](https://github.com/Junjue-Wang/LoveDA) benchmark.
