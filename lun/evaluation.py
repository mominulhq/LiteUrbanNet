"""Native-resolution inference and the evaluation loop.

Inference at input scale s:
  1. the image is resized to s (done by the dataset);
  2. logits are computed on the whole image, or with overlapping sliding windows
     only when s exceeds `window` (default 2048, so never used in the paper);
  3. logits are upsampled bilinearly to the native label size;
  4. argmax over the ACTIVE classes only (DeepGlobe's 'unknown' logit is excluded).
The same path is used for validation-based model selection and for testing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from .metrics import (N_ECE_BINS, boundary_counts, boundary_d, calibration_hist, confusion, ece_from_hist,
                      scores_from_cm)
from .models import main_output

LogitFn = Callable[[torch.Tensor], torch.Tensor]


def make_logit_fn(model: torch.nn.Module, amp: bool, window: int | None = None, overlap: float = 0.25) -> LogitFn:
    """Return f(x) -> logits at the input resolution (float32)."""

    def full(x):
        with torch.autocast(x.device.type, enabled=amp and x.device.type == "cuda"):
            return main_output(model(x)).float()

    if not window:
        return full

    def sliding(x):
        B, _, H, W = x.shape
        if H <= window and W <= window:
            return full(x)
        stride = max(32, int(window * (1 - overlap)) // 32 * 32)
        ys = list(range(0, max(H - window, 0) + 1, stride))
        xs = list(range(0, max(W - window, 0) + 1, stride))
        if ys[-1] + window < H:
            ys.append(H - window)
        if xs[-1] + window < W:
            xs.append(W - window)
        out, cnt = None, torch.zeros(1, 1, H, W, device=x.device)
        for y0 in ys:
            for x0 in xs:
                lo = full(x[:, :, y0:y0 + window, x0:x0 + window])
                if out is None:
                    out = torch.zeros(B, lo.shape[1], H, W, device=x.device)
                out[:, :, y0:y0 + window, x0:x0 + window] += lo
                cnt[:, :, y0:y0 + window, x0:x0 + window] += 1
        return out / cnt

    return sliding


@dataclass
class EvalResult:
    meta: dict
    cm: np.ndarray                                   # (C, C) summed over tiles
    tile_ids: list = field(default_factory=list)
    tile_cms: list = field(default_factory=list)     # per tile (C, C)
    b_inter: list = field(default_factory=list)      # per tile (A,)  boundary band intersection
    b_union: list = field(default_factory=list)      # per tile (A,)
    calib: np.ndarray | None = None                  # (bins, 3)
    boundary_frac: float = 0.0

    def summary(self) -> dict:
        res = scores_from_cm(self.cm, self.meta)
        if self.b_inter:
            bi, bu = np.sum(self.b_inter, 0), np.sum(self.b_union, 0)
            biou = bi / np.maximum(bu, 1)
            res.update(boundary_iou=biou.tolist(), mBIoU=float(biou.mean()), boundary_frac=self.boundary_frac)
        if self.calib is not None:
            res.update(ECE=ece_from_hist(self.calib), calibration_hist=self.calib.tolist())
        doms = {self.meta["tiles"][t]["domain"] for t in self.tile_ids} - {None}
        if len(doms) > 1 and self.tile_cms:
            res["by_domain"] = {}
            for d in sorted(doms):
                sel = [i for i, t in enumerate(self.tile_ids) if self.meta["tiles"][t]["domain"] == d]
                s = scores_from_cm(np.sum([self.tile_cms[i] for i in sel], 0), self.meta)
                res["by_domain"][d] = {"n_tiles": len(sel), "mIoU": s["mIoU"], "OA": s["OA"], "iou": s["iou"]}
        res["n_tiles"] = len(self.tile_ids)
        return res

    def save_tiles(self, path) -> None:
        """Per-tile statistics, needed for paired bootstrap confidence intervals."""
        np.savez_compressed(path, tile_ids=np.array(self.tile_ids), tile_cms=np.stack(self.tile_cms).astype(np.int64),
                            b_inter=np.stack(self.b_inter) if self.b_inter else np.zeros(0),
                            b_union=np.stack(self.b_union) if self.b_union else np.zeros(0))


def evaluate(logit_fn: LogitFn, loader, device: torch.device, meta: dict, *,
             per_tile: bool = True, boundary_frac: float = 0.0, ece_pixels: int = 0,
             ece_seed: int = 0, grad_mode: bool = False) -> EvalResult:
    """Run `logit_fn` over `loader` (eval-mode SegTiles: x at scale s, y at native res).

    boundary_frac > 0 : also compute Boundary IoU with d = frac x native diagonal.
    ece_pixels > 0    : also compute calibration on that many random valid pixels per tile.
    grad_mode=True    : leave autograd on (needed by TENT, whose logit_fn takes an optimiser step).
    """
    C, ign = meta["num_classes"], meta["ignore_index"]
    active = torch.tensor(meta["active"], device=device)
    res = EvalResult(meta=meta, cm=np.zeros((C, C), np.int64), boundary_frac=boundary_frac)
    calib = np.zeros((N_ECE_BINS, 3)) if ece_pixels else None
    gen = torch.Generator(device="cpu").manual_seed(ece_seed)
    with torch.set_grad_enabled(grad_mode):
        for x, y, ids in loader:
            x = x.to(device, non_blocking=True)
            logits = logit_fn(x)
            for b, tid in enumerate(ids):
                gt = y[b].to(device, non_blocking=True)
                lo = F.interpolate(logits[b:b + 1].detach(), size=gt.shape, mode="bilinear", align_corners=False)[0]
                lo = lo[active]
                pred = active[lo.argmax(0)]
                cm = confusion(pred, gt, C, ign)
                res.cm += cm.cpu().numpy()
                if per_tile:
                    res.tile_ids.append(tid)
                    res.tile_cms.append(cm.cpu().numpy())
                if boundary_frac > 0:
                    d = boundary_d(tuple(gt.shape), boundary_frac)
                    bi, bu = boundary_counts(pred.cpu().numpy(), gt.cpu().numpy(), meta, d)
                    res.b_inter.append(bi)
                    res.b_union.append(bu)
                if ece_pixels:
                    valid = (gt != ign).flatten().nonzero().squeeze(1).cpu()
                    if valid.numel():
                        sel = valid[torch.randperm(valid.numel(), generator=gen)[:ece_pixels]].to(device)
                        p = torch.softmax(lo.flatten(1)[:, sel], 0)
                        conf, arg = p.max(0)
                        calib += calibration_hist(conf, active[arg] == gt.flatten()[sel])
    res.calib = calib
    return res
