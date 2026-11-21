"""Seeding, environment capture and small I/O helpers."""
from __future__ import annotations

import json
import os
import platform
import random
import subprocess
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed python, numpy and torch. `deterministic=True` additionally forces
    deterministic cuDNN/cuBLAS kernels (slower; bilinear-upsampling backward has
    no deterministic CUDA kernel, so torch only warns for it)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id: int) -> None:
    """DataLoader worker_init_fn: derive numpy/python seeds from torch's per-worker seed."""
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def cpu_name() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def has_cuda() -> bool:
    """True only if a CUDA device is actually usable (is_available() can be True with 0 visible devices)."""
    return torch.cuda.is_available() and torch.cuda.device_count() > 0


def env_info() -> dict:
    """Software/hardware fingerprint stored with every run and benchmark."""
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if has_cuda() else None,
        "gpu": torch.cuda.get_device_name(0) if has_cuda() else None,
        "cpu": cpu_name(),
        "cpu_threads": torch.get_num_threads(),
    }
    for mod in ("segmentation_models_pytorch", "timm", "torchvision", "numpy", "cv2"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001 - optional packages
            info[mod] = None
    try:
        info["nvidia_driver"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL, timeout=10).strip()
    except Exception:  # noqa: BLE001
        info["nvidia_driver"] = None
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    except ImportError:
        info["ram_gb"] = None
    return info


def write_json(path: Path, obj) -> None:
    """Write JSON atomically (temp file + rename) so an interrupted Kaggle
    session never leaves a truncated results file behind."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def read_json(path: Path):
    return json.loads(Path(path).read_text())
