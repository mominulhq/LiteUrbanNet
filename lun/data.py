"""Dataset index, splits, class weights and the tile dataset.

Design decisions:

* No pre-resized cache. Images are read from the original files and resized on
  the fly, so any input scale (512, 1024, 2048 ...) can be trained and evaluated
  from the same split file.
* Evaluation is always done against the NATIVE-resolution label (2448 x 2448 for
  DeepGlobe, 1024 x 1024 for LoveDA). Predictions made at a reduced input scale
  are upsampled to native resolution before scoring. Scoring against downsampled
  labels would reward low input scales because nearest-neighbour downsampling
  removes small objects and boundary pixels from the ground truth.
* The tile split is deterministic (fixed ordering and seed); the split files used
  in the paper are provided in work/splits/.
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import torch

DATASETS = ("deepglobe", "loveda")
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

LOVEDA_NAMES = ["background", "building", "road", "water", "barren", "forest", "agriculture"]
# display colours for figures only (LoveDA ships class-id masks, not colour masks)
LOVEDA_COLORS = [[255, 255, 255], [255, 0, 0], [255, 255, 0], [0, 0, 255],
                 [159, 129, 183], [0, 255, 0], [255, 195, 128]]
ENV_VARS = {"deepglobe": "DG_DATA", "loveda": "LOVEDA_DATA"}


# --------------------------------------------------------------------------- roots
def resolve_root(dataset: str, data_root: str | os.PathLike | None = None) -> Path:
    """Dataset root: explicit argument > environment variable > <name> (any case) inside
    ./data in the repository root."""
    if data_root:
        return Path(data_root)
    if os.environ.get(ENV_VARS[dataset]):
        return Path(os.environ[ENV_VARS[dataset]])
    here = Path(__file__).resolve().parents[1]
    for base in (here / "data",):
        if base.is_dir():
            for p in base.iterdir():
                if p.is_dir() and p.name.lower() == dataset:
                    return p
    return here / "data" / dataset


def find_deepglobe(root: Path) -> tuple[Path | None, Path | None]:
    """Locate (train_dir, class_dict.csv) anywhere below root (Kaggle zips add wrapper folders)."""
    cands = [d for d in [root, *[p for p in root.rglob("*") if p.is_dir()]]
             if d.name.lower() == "train" and any(d.glob("*_sat.*"))]
    cd = next(iter(sorted(root.rglob("class_dict.csv"))), None)
    return (sorted(cands)[0] if cands else None), cd


# --------------------------------------------------------------------------- I/O
def read_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"unreadable image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_label(meta: dict, path: Path) -> np.ndarray:
    """Return an HxW uint8 class-id map (ignore pixels = meta['ignore_index'])."""
    if meta["dataset"] == "deepglobe":
        m = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if m is None:
            raise FileNotFoundError(f"unreadable mask: {path}")
        m = cv2.cvtColor(m, cv2.COLOR_BGR2RGB)
        lut = np.asarray(meta["rgb_lut"], dtype=np.uint8)
        code = ((m[..., 0] > 128).astype(np.uint8) << 2) | ((m[..., 1] > 128).astype(np.uint8) << 1) \
            | (m[..., 2] > 128).astype(np.uint8)
        return lut[code]
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(f"unreadable mask: {path}")
    if m.ndim == 3:
        m = m[..., 0]
    # LoveDA: 0 = no-data -> ignore (255); 1..7 -> 0..6
    return np.where(m == 0, 255, m.astype(np.int16) - 1).astype(np.uint8)


def scaled_hw(h: int, w: int, scale: int, multiple: int = 32) -> tuple[int, int]:
    """Resize so the longer side equals `scale`, keeping aspect, rounded to `multiple`."""
    f = scale / max(h, w)
    return (max(multiple, int(round(h * f / multiple)) * multiple),
            max(multiple, int(round(w * f / multiple)) * multiple))


def resize_image(img: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    h, w = hw
    if (h, w) == img.shape[:2]:
        return img
    # area interpolation when shrinking (anti-aliased), bilinear when enlarging
    interp = cv2.INTER_AREA if h < img.shape[0] else cv2.INTER_LINEAR
    return cv2.resize(img, (w, h), interpolation=interp)


# --------------------------------------------------------------------------- index
def _deepglobe_items(root: Path):
    train_dir, cd = find_deepglobe(root)
    if cd is None or train_dir is None:
        raise SystemExit(f"DeepGlobe: no 'train' folder with *_sat.* images and class_dict.csv below {root}")
    import pandas as pd
    cls = pd.read_csv(cd)
    cls.columns = [c.strip().lower() for c in cls.columns]
    names = cls["name"].str.strip().tolist()
    colors = cls[["r", "g", "b"]].values.astype(int).tolist()
    ignore = names.index("unknown") if "unknown" in names else len(names) - 1
    lut = [ignore] * 8
    for i, (r, g, b) in enumerate(colors):
        lut[(int(r > 128) << 2) | (int(g > 128) << 1) | int(b > 128)] = i
    items = []
    for p in sorted(train_dir.iterdir()):                      # fixed order
        if "_sat" in p.name and p.suffix.lower() in (".jpg", ".png"):
            tid = p.name.split("_sat")[0]
            items.append((tid, p, train_dir / f"{tid}_mask.png", "train", None))
    meta = {"class_names": names, "class_colors": colors, "num_classes": len(names),
            "ignore_index": ignore, "active": [c for c in range(len(names)) if c != ignore], "rgb_lut": lut}
    return items, meta


def _loveda_items(root: Path):
    items = []
    for ip in sorted(root.rglob("images_png/*.png")):         # fixed order
        parts = [x.lower() for x in ip.relative_to(root).parts[:-1]]
        split = "train" if "train" in parts else "val" if "val" in parts else None
        if split is None:                                      # official Test has no public labels
            continue
        dom = ip.parent.parent.name                            # 'Urban' | 'Rural'
        items.append((f"{split}_{dom}_{ip.stem}", ip, ip.parent.parent / "masks_png" / ip.name,
                      "train" if split == "train" else "test", dom.lower()))
    if not items:
        raise SystemExit(f"LoveDA: expected .../Train|Val/(Urban|Rural)/images_png/*.png below {root}")
    meta = {"class_names": LOVEDA_NAMES, "class_colors": LOVEDA_COLORS, "num_classes": 7,
            "ignore_index": 255, "active": list(range(7))}
    return items, meta


def build_index(dataset: str, root: Path, split_seed: int = 42,
                fractions=(0.8, 0.1, 0.1), val_fraction: float = 0.1, progress: bool = True) -> dict:
    """Scan the dataset, validate every tile, count native-resolution class pixels
    per tile and build the fixed split. Returns a JSON-serialisable dict."""
    items, meta = _deepglobe_items(root) if dataset == "deepglobe" else _loveda_items(root)
    meta["dataset"] = dataset
    C, ign = meta["num_classes"], meta["ignore_index"]
    it = items
    if progress:
        try:
            from tqdm import tqdm
            it = tqdm(items, desc=f"indexing {dataset}")
        except ImportError:
            pass
    tiles, ids, origin, missing = {}, [], [], []
    for tid, ip, mp, org, dom in it:
        if not mp.exists():
            missing.append(tid)
            continue
        try:
            lbl = read_label(meta, mp)
            hw_img = cv2.imread(str(ip), cv2.IMREAD_UNCHANGED).shape[:2]
        except (FileNotFoundError, AttributeError):
            missing.append(tid)
            continue
        if tuple(hw_img) != lbl.shape:
            missing.append(tid)
            continue
        cnt = np.bincount(lbl[lbl != ign].ravel(), minlength=C)[:C]
        tiles[tid] = {"img": ip.relative_to(root).as_posix(), "mask": mp.relative_to(root).as_posix(),
                      "hw": list(lbl.shape), "domain": dom, "counts": cnt.astype(np.int64).tolist()}
        ids.append(tid)
        origin.append(org)

    rng = np.random.default_rng(split_seed)
    if dataset == "deepglobe":
        perm = rng.permutation(len(ids))
        n_tr, n_va = int(fractions[0] * len(ids)), int(fractions[1] * len(ids))
        split = {"train": [ids[i] for i in perm[:n_tr]], "val": [ids[i] for i in perm[n_tr:n_tr + n_va]],
                 "test": [ids[i] for i in perm[n_tr + n_va:]]}
        method = "uniform random tile permutation 80/10/10 (not stratified); identical to v2"
    else:
        pool = [i for i, o in zip(ids, origin) if o == "train"]
        perm = rng.permutation(len(pool))
        n_va = int(val_fraction * len(pool))
        split = {"val": [pool[i] for i in perm[:n_va]], "train": [pool[i] for i in perm[n_va:]],
                 "test": [i for i, o in zip(ids, origin) if o == "test"]}
        method = ("official Train -> train/val (random 90/10 over tiles); official Val = held-out TEST "
                  "(official Test labels are not public); identical to v2")
    return {**meta, "split_seed": split_seed, "split_method": method, "n_missing": len(missing),
            "missing": missing, "tiles": tiles, **split}


def filter_domain(meta: dict, ids: list[str], domain: str | None) -> list[str]:
    if domain in (None, "all"):
        return list(ids)
    return [t for t in ids if meta["tiles"][t]["domain"] == domain]


def class_weights(meta: dict, ids: list[str], lo: float = 0.5, hi: float = 5.0) -> list[float]:
    """Inverse-frequency weights from the TRAINING tiles only, divided by the
    median over active classes and clipped to [lo, hi] (same rule as v2)."""
    C, act = meta["num_classes"], meta["active"]
    cnt = np.sum([meta["tiles"][t]["counts"] for t in ids], axis=0).astype(np.float64)
    freq = cnt / max(cnt.sum(), 1.0)
    inv = 1.0 / np.clip(freq, 1e-4, None)
    w = np.clip(inv / np.median(inv[act]), lo, hi)
    w[[c for c in range(C) if c not in act]] = 0.0
    return w.tolist()


# --------------------------------------------------------------------------- dataset
class SegTiles(torch.utils.data.Dataset):
    """Tiles read from the original files.

    train=True : image and label resized to `scale`; optional random `crop`;
                 h-flip, v-flip, rot90 (each p=0.5). Returns (x, y_scaled, id).
    train=False: image resized to `scale`; label kept at NATIVE resolution.
                 Returns (x, y_native_uint8, id).
    All randomness uses the torch RNG so DataLoader workers are seeded by the loader generator.

    cache_dir: optional folder for decoded/resized arrays (.npy). The first epoch
    fills it; later epochs skip JPEG/PNG decoding and resizing. Contents are a pure
    function of (tile, size), so the cache never changes results.
    """

    def __init__(self, meta: dict, ids, root: Path, scale: int, train: bool, crop: int | None = None,
                 cache_dir: Path | None = None):
        self.meta, self.ids, self.root = meta, list(ids), Path(root)
        self.scale, self.train = int(scale), train
        self.crop = int(crop) if (train and crop and crop < scale) else None
        self.cache = Path(cache_dir) / meta["dataset"] if cache_dir else None
        if self.cache:
            self.cache.mkdir(parents=True, exist_ok=True)

    def _cached(self, key: str, make):
        if self.cache is None:
            return make()
        p = self.cache / f"{key}.npy"
        if p.exists():
            try:
                return np.load(p)
            except (ValueError, OSError):       # truncated by an interrupted session: rebuild
                pass
        arr = make()
        tmp = self.cache / f"{key}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            np.save(f, arr)
        os.replace(tmp, p)
        return arr

    def __len__(self) -> int:
        return len(self.ids)

    @staticmethod
    def normalise(img: np.ndarray) -> torch.Tensor:
        x = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))

    def __getitem__(self, i):
        tid = self.ids[i]
        t = self.meta["tiles"][tid]
        hw = scaled_hw(*t["hw"], self.scale)
        tag = f"{hw[0]}x{hw[1]}"
        img = self._cached(f"{tid}_img_{tag}", lambda: resize_image(read_image(self.root / t["img"]), hw))
        if not self.train:
            lbl = self._cached(f"{tid}_lbl_native", lambda: read_label(self.meta, self.root / t["mask"]))
            return self.normalise(img), torch.from_numpy(np.ascontiguousarray(lbl)), tid

        def scaled_label():
            lb = read_label(self.meta, self.root / t["mask"])
            return lb if hw == lb.shape else cv2.resize(lb, (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST)
        lbl = self._cached(f"{tid}_lbl_{tag}", scaled_label)
        if self.crop:
            y0 = int(torch.randint(0, hw[0] - self.crop + 1, (1,)))
            x0 = int(torch.randint(0, hw[1] - self.crop + 1, (1,)))
            img = img[y0:y0 + self.crop, x0:x0 + self.crop]
            lbl = lbl[y0:y0 + self.crop, x0:x0 + self.crop]
        if torch.rand(1) < 0.5:
            img, lbl = img[:, ::-1], lbl[:, ::-1]
        if torch.rand(1) < 0.5:
            img, lbl = img[::-1], lbl[::-1]
        if torch.rand(1) < 0.5:
            k = int(torch.randint(1, 4, (1,)))
            img, lbl = np.rot90(img, k), np.rot90(lbl, k)
        return self.normalise(img), torch.from_numpy(np.ascontiguousarray(lbl)).long(), tid
