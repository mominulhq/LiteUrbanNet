"""Metrics computed from confusion matrices, plus Boundary IoU and calibration.

* Region metrics (IoU, mIoU, OA, F1, kappa, FWIoU) over the ACTIVE classes, from
  a confusion matrix accumulated over all valid test pixels (dataset-level, the
  standard definition; not an average of per-tile mIoUs).
* Boundary IoU (Cheng et al., CVPR 2021): IoU restricted to the band of pixels
  within distance d of each class contour, inside the mask. Distance is
  Chebyshev (square structuring element) for speed. Reported because input
  down-scaling mainly costs boundary accuracy, which region IoU under-weights.
* Expected calibration error (15 equal-width bins of max softmax probability
  over active classes) on a fixed random subsample of valid pixels per tile.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

N_ECE_BINS = 15


def confusion(pred: torch.Tensor, gt: torch.Tensor, num_classes: int, ignore_index: int) -> torch.Tensor:
    """pred, gt: integer tensors of equal shape. Returns (C, C) int64, rows = ground truth."""
    valid = gt != ignore_index
    idx = gt[valid].long() * num_classes + pred[valid].long()
    return torch.bincount(idx, minlength=num_classes * num_classes).view(num_classes, num_classes)


def scores_from_cm(cm: np.ndarray, meta: dict) -> dict:
    act = meta["active"]
    m = np.asarray(cm, dtype=np.float64)[np.ix_(act, act)]
    tp = np.diag(m)
    fp, fn = m.sum(0) - tp, m.sum(1) - tp
    iou = tp / np.maximum(tp + fp + fn, 1)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / np.maximum(tp + fn, 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    n = max(m.sum(), 1.0)
    po = tp.sum() / n
    pe = (m.sum(0) * m.sum(1)).sum() / n ** 2
    freq = m.sum(1) / n
    return {
        "classes": [meta["class_names"][c] for c in act],
        "iou": iou.tolist(), "precision": prec.tolist(), "recall": rec.tolist(), "f1": f1.tolist(),
        "mIoU": float(iou.mean()), "OA": float(po), "mean_F1": float(f1.mean()),
        "FWIoU": float((freq * iou).sum()), "kappa": float((po - pe) / max(1 - pe, 1e-12)),
        "confusion_active": m.astype(np.int64).tolist(),
    }


def miou_from_cm_stack(cms: np.ndarray, active: list[int]) -> np.ndarray:
    """Vectorised mIoU for a stack of confusion matrices (..., C, C)."""
    m = cms[..., active, :][..., :, active].astype(np.float64)
    tp = np.diagonal(m, axis1=-2, axis2=-1)
    union = m.sum(-1) + m.sum(-2) - tp
    return (tp / np.maximum(union, 1)).mean(-1)


# ------------------------------------------------------------------- boundary IoU
def _inner_band(mask: np.ndarray, d: int) -> np.ndarray:
    """Pixels of `mask` within Chebyshev distance d of its contour. Pixels outside the
    image count as inside the mask, so the image border is not a contour."""
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * d + 1, 2 * d + 1))
    er = cv2.erode(mask.astype(np.uint8), k, borderType=cv2.BORDER_CONSTANT, borderValue=1)
    return mask & ~er.astype(bool)


def boundary_counts(pred: np.ndarray, gt: np.ndarray, meta: dict, d: int) -> tuple[np.ndarray, np.ndarray]:
    """Per active class: (intersection, union) pixel counts of the boundary bands."""
    act, ign = meta["active"], meta["ignore_index"]
    valid = gt != ign
    inter = np.zeros(len(act), np.int64)
    union = np.zeros(len(act), np.int64)
    for j, c in enumerate(act):
        g, p = gt == c, pred == c
        if not g.any() and not p.any():
            continue
        bg, bp = _inner_band(g, d) & valid, _inner_band(p, d) & valid
        inter[j] = np.count_nonzero(bg & bp)
        union[j] = np.count_nonzero(bg | bp)
    return inter, union


def boundary_d(hw: tuple[int, int], frac: float) -> int:
    """Band width in pixels = frac x image diagonal (Cheng et al. use a fraction of the diagonal)."""
    return max(1, int(round(frac * float(np.hypot(*hw)))))


# ------------------------------------------------------------------- calibration
def calibration_hist(prob_max: torch.Tensor, correct: torch.Tensor) -> np.ndarray:
    """Return (N_ECE_BINS, 3) array: [count, sum_confidence, sum_correct]."""
    b = torch.clamp((prob_max * N_ECE_BINS).long(), max=N_ECE_BINS - 1)
    out = torch.zeros(N_ECE_BINS, 3, dtype=torch.float64, device=prob_max.device)
    out[:, 0].index_add_(0, b, torch.ones_like(prob_max, dtype=torch.float64))
    out[:, 1].index_add_(0, b, prob_max.double())
    out[:, 2].index_add_(0, b, correct.double())
    return out.cpu().numpy()


def ece_from_hist(h: np.ndarray) -> float:
    n = h[:, 0].sum()
    if n == 0:
        return float("nan")
    nz = h[:, 0] > 0
    acc = h[nz, 2] / h[nz, 0]
    conf = h[nz, 1] / h[nz, 0]
    return float((h[nz, 0] / n * np.abs(acc - conf)).sum())
