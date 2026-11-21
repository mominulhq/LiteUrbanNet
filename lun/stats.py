"""Statistics: paired tile-level bootstrap for mIoU differences, Pareto frontier.

Paired bootstrap (used for every "model A vs model B" claim in the paper):
  * test tiles are the resampling unit (pixels within a tile are not independent);
  * the SAME resampled tile set is applied to both models and to every seed, so the
    comparison is paired;
  * for each resample, mIoU is recomputed from the summed confusion matrices (the
    dataset-level definition), the A-B difference is taken per seed and averaged
    over seeds;
  * optionally seeds are also resampled with replacement (two-level bootstrap),
    which widens the interval to include training-run variability.
Reported: point estimate, percentile 95 % CI, and a two-sided bootstrap p-value
(2 x the smaller tail mass at 0). With 3 seeds, the seed SD is reported alongside.
"""
from __future__ import annotations

import numpy as np

from .metrics import miou_from_cm_stack


def _boot_cms(cms: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """cms (N, C, C), weights (B, N) tile multiplicities -> (B, C, C)."""
    N, C, _ = cms.shape
    return (weights @ cms.reshape(N, C * C).astype(np.float64)).reshape(-1, C, C)


def tile_weights(n_tiles: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    idx = rng.integers(0, n_tiles, size=(n_boot, n_tiles))
    w = np.zeros((n_boot, n_tiles), np.float64)
    np.add.at(w, (np.repeat(np.arange(n_boot), n_tiles), idx.ravel()), 1.0)
    return w


def paired_bootstrap(cms_a: list[np.ndarray], cms_b: list[np.ndarray], active: list[int], n_boot: int = 10000,
                     seed: int = 0, resample_seeds: bool = False, chunk: int = 500) -> dict:
    """cms_a[s], cms_b[s]: (N, C, C) per-tile confusion matrices for paired seed s, same tile order."""
    S = len(cms_a)
    assert S == len(cms_b) and S > 0, "need the same number of (paired) seeds for A and B"
    N = cms_a[0].shape[0]
    assert all(c.shape[0] == N for c in [*cms_a, *cms_b]), "tile sets differ"
    rng = np.random.default_rng(seed)
    per_seed = np.array([miou_from_cm_stack(a.sum(0), active) - miou_from_cm_stack(b.sum(0), active)
                         for a, b in zip(cms_a, cms_b)])
    deltas = []
    for start in range(0, n_boot, chunk):
        nb = min(chunk, n_boot - start)
        w = tile_weights(N, nb, rng)
        d = np.stack([miou_from_cm_stack(_boot_cms(a, w), active) - miou_from_cm_stack(_boot_cms(b, w), active)
                      for a, b in zip(cms_a, cms_b)], 1)                    # (nb, S)
        if resample_seeds and S > 1:
            pick = rng.integers(0, S, size=(nb, S))
            d = np.take_along_axis(d, pick, 1)
        deltas.append(d.mean(1))
    deltas = np.concatenate(deltas)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p = 2 * min((deltas <= 0).mean(), (deltas >= 0).mean())
    return {"delta": float(per_seed.mean()), "ci95": [float(lo), float(hi)], "p_boot": float(min(p, 1.0)),
            "per_seed": per_seed.tolist(), "seed_sd": float(per_seed.std(ddof=1)) if S > 1 else None,
            "n_tiles": int(N), "n_seeds": int(S), "n_boot": int(n_boot), "resample_seeds": bool(resample_seeds)}


def bootstrap_ci(cms: list[np.ndarray], active: list[int], n_boot: int = 10000, seed: int = 0) -> dict:
    """CI of the seed-averaged mIoU of a single configuration."""
    rng = np.random.default_rng(seed)
    N = cms[0].shape[0]
    vals = []
    for start in range(0, n_boot, 500):
        w = tile_weights(N, min(500, n_boot - start), rng)
        vals.append(np.mean([miou_from_cm_stack(_boot_cms(c, w), active) for c in cms], 0))
    vals = np.concatenate(vals)
    point = float(np.mean([miou_from_cm_stack(c.sum(0), active) for c in cms]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"mIoU": point, "ci95": [float(lo), float(hi)]}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values for a family of comparisons."""
    keys = sorted(pvals, key=pvals.get)
    m, out, running = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out


def pareto_front(cost: np.ndarray, acc: np.ndarray) -> np.ndarray:
    """Indices of points not dominated (lower cost and higher accuracy is better)."""
    order = np.lexsort((-acc, cost))
    front, best = [], -np.inf
    for i in order:
        if acc[i] > best:
            front.append(i)
            best = acc[i]
    return np.array(front, dtype=int)


# ------------------------------------------------------------------- generic paired bootstrap
def miou_stat(active: list[int], C: int):
    """Statistic on summed per-tile confusion matrices flattened to (C*C,)."""
    def f(x: np.ndarray) -> np.ndarray:                       # x (..., C*C)
        return miou_from_cm_stack(x.reshape(*x.shape[:-1], C, C), active)
    return f


def mbiou_stat(n_classes: int):
    """Statistic on summed per-tile boundary counts [inter (A), union (A)] -> mean Boundary IoU."""
    def f(x: np.ndarray) -> np.ndarray:                       # x (..., 2A)
        inter, union = x[..., :n_classes], x[..., n_classes:]
        return (inter / np.maximum(union, 1)).mean(-1)
    return f


def paired_bootstrap_stat(xa: list[np.ndarray], xb: list[np.ndarray], stat, n_boot: int = 10000,
                          seed: int = 0, chunk: int = 500) -> dict:
    """Paired tile bootstrap of stat(A) - stat(B) for any statistic of tile-summed counts.

    xa[s], xb[s]: (N, K) per-tile additive counts for paired seed s (same tile order);
    stat maps summed counts (..., K) -> (...,). Same resampling scheme as paired_bootstrap:
    one tile resample shared by A, B and all seeds; difference averaged over seeds."""
    S = len(xa)
    assert S == len(xb) and S > 0, "need the same number of (paired) seeds for A and B"
    N = xa[0].shape[0]
    assert all(x.shape[0] == N for x in [*xa, *xb]), "tile sets differ"
    rng = np.random.default_rng(seed)
    per_seed = np.array([stat(a.sum(0).astype(np.float64)) - stat(b.sum(0).astype(np.float64))
                         for a, b in zip(xa, xb)])
    deltas = []
    for start in range(0, n_boot, chunk):
        nb = min(chunk, n_boot - start)
        w = tile_weights(N, nb, rng)
        d = np.stack([stat(w @ a.astype(np.float64)) - stat(w @ b.astype(np.float64)) for a, b in zip(xa, xb)], 1)
        deltas.append(d.mean(1))
    deltas = np.concatenate(deltas)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p = 2 * min((deltas <= 0).mean(), (deltas >= 0).mean())
    return {"delta": float(per_seed.mean()), "ci95": [float(lo), float(hi)], "p_boot": float(min(p, 1.0)),
            "per_seed": per_seed.tolist(), "seed_sd": float(per_seed.std(ddof=1)) if S > 1 else None,
            "n_tiles": int(N), "n_seeds": int(S), "n_boot": int(n_boot)}
