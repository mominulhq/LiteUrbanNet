"""Helpers shared by train.py, evaluate.py, run_tta.py and analysis scripts."""
from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import SegTiles, resolve_root
from .utils import read_json

ROOT = Path(__file__).resolve().parents[1]


def out_root(arg: str | None = None) -> Path:
    """Where runs/, splits/ and outputs/ live. Kaggle: /kaggle/working/lun_out (set LUN_OUT)."""
    return Path(arg or os.environ.get("LUN_OUT") or ROOT / "work")


def split_path(dataset: str, out: Path) -> Path:
    return out / "splits" / f"{dataset}.json"


def load_meta(dataset: str, out: Path) -> dict:
    p = split_path(dataset, out)
    if not p.exists():
        raise SystemExit(f"{p} not found - run: python prepare_splits.py --dataset {dataset}")
    return read_json(p)


def run_dir(out: Path, dataset: str, name: str, seed: int) -> Path:
    return out / "runs" / dataset / name / f"seed{seed}"


def eval_loader(meta: dict, ids, dataset: str, scale: int, batch: int, workers: int,
                data_root: str | None = None, cache_dir: Path | None = None) -> DataLoader:
    ds = SegTiles(meta, ids, resolve_root(dataset, data_root), scale, train=False, cache_dir=cache_dir)
    return DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers,
                      pin_memory=device().type == "cuda", persistent_workers=workers > 0)


def device() -> torch.device:
    """CUDA if available. GPU memory is capped (env LUN_MEM_FRAC, default 0.94) so that a
    job that does not fit raises OOM instead of spilling into shared system memory
    (Windows/WDDM), which is slow and unstable."""
    import os
    from .utils import has_cuda
    if has_cuda():
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get("LUN_MEM_FRAC", "0.94")))
        return torch.device("cuda")
    return torch.device("cpu")


def load_trained(run: Path, dev: torch.device):
    """Rebuild a finished run's model from its config.json and best.pt."""
    from .models import build_model
    cfg = read_json(run / "config.json")
    model = build_model(cfg["model"], cfg["num_classes"], pretrained=False)
    state = torch.load(run / "best.pt", map_location=dev, weights_only=True)
    model.load_state_dict(state)
    return model.to(dev).eval(), cfg
