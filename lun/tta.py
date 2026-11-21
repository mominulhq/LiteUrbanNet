"""Test-time adaptation for the geographic-shift study (no labels, no retraining).

AdaBN (Li et al., 2018, Pattern Recognition 80:109-117): re-estimate every
BatchNorm layer's running mean/variance on the unlabelled target-domain images,
then predict with the frozen network. One extra forward pass over the target set.

TENT (Wang et al., ICLR 2021): online entropy minimisation; only the BatchNorm
affine parameters are updated and BatchNorm uses the current batch statistics.
Predictions for a batch are taken from the forward pass made before that batch's
update (the original TENT protocol).

TENT-R (reliable-pixel TENT): TENT whose entropy loss is restricted to pixels
with entropy below E0 = 0.4 ln C, the reliable-sample criterion of EATA (Niu et al.,
ICML 2022, Eq. 6 and its default E0). Only that criterion is used (no Fisher
regulariser, no redundancy filter); it is the standard guard against TENT's
error accumulation on noisy, low-confidence pixels.

Temperature scaling (Guo et al., ICML 2017): a single scalar T fitted by NLL on the
SOURCE-domain validation split (labels of the validation split only), applied
unchanged to the target domain. It changes calibration, never the arg-max
(mIoU is identical by construction), and is the reference for "does calibration
survive the shift?".

AdaBN and TENT(-R) are TRANSDUCTIVE with respect to the target images (never their labels),
and their hyper-parameters are fixed a priori in experiments.py; they must not
be tuned on test labels. Models normalised mainly with LayerNorm (SegFormer's
MiT encoder) only adapt the BatchNorm layers they have; the count is reported.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import torch.nn as nn

from .evaluation import make_logit_fn

_BN = nn.modules.batchnorm._BatchNorm


def bn_layers(model: nn.Module) -> list[_BN]:
    return [m for m in model.modules() if isinstance(m, _BN)]


def _guard_single_value(m: _BN, stats) -> None:
    """Batch statistics are undefined when a BN layer receives ONE value per channel (a batch of 1
    through a 1x1 map, e.g. the image-pooling branch of DeepLabV3+'s ASPP on the last, single-tile
    batch of a domain: 677 urban tiles = 169 x 4 + 1). For that case only, normalise with stored
    statistics `stats()` -> (mean, var) instead of raising; every other batch is unchanged.
    m.guard_hits counts how often the fallback is used."""
    orig = m.forward
    m.guard_hits = 0

    def forward(x):
        if x.shape[0] * x[0, 0].numel() > 1:
            return orig(x)
        m.guard_hits += 1
        mean, var = stats()
        return F.batch_norm(x, mean, var, m.weight, m.bias, False, 0.0, m.eps)
    m.forward = forward


def guard_hits(model: nn.Module) -> int:
    return sum(getattr(m, "guard_hits", 0) for m in bn_layers(model))


@torch.no_grad()
def adabn(model: nn.Module, loader, device: torch.device, amp: bool, window: int | None = None) -> int:
    """Replace BN running statistics with cumulative statistics of the target images."""
    bns = bn_layers(model)
    model.eval()
    for m in bns:
        m.reset_running_stats()
        m.momentum = None          # cumulative moving average over all target batches
        m.train()
        # single-value batch: use the target statistics accumulated so far (that batch is not added)
        _guard_single_value(m, lambda m=m: (m.running_mean, m.running_var))
    fn = make_logit_fn(model, amp, window)
    for x, _, _ in loader:
        fn(x.to(device, non_blocking=True))
    model.eval()
    return len(bns)


class Tent:
    """Callable logit function that adapts the model online (use with evaluate(..., grad_mode=True))."""

    def __init__(self, model: nn.Module, active: list[int], lr: float = 1e-4, window: int | None = None,
                 e0_frac: float | None = None):
        self.model, self.active = model, torch.tensor(active)
        # EATA reliable-pixel threshold E0 = e0_frac * ln(C_active); None = plain TENT (all pixels)
        self.e0 = None if e0_frac is None else e0_frac * math.log(len(active))
        self.kept, self.total, self.skipped = 0, 0, 0
        model.eval()
        params = []
        for m in bn_layers(model):
            # single-value batch: fall back to the SOURCE statistics for that layer and batch only
            src = (m.running_mean.clone(), m.running_var.clone())
            _guard_single_value(m, lambda src=src: src)
            m.train()
            m.track_running_stats = False
            m.running_mean, m.running_var = None, None
            if m.affine:
                params += [m.weight, m.bias]
        for p in model.parameters():
            p.requires_grad_(False)
        for p in params:
            p.requires_grad_(True)
        self.n_bn = len(bn_layers(model))
        self.n_params = sum(p.numel() for p in params)
        self.opt = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999)) if params else None
        self.fn = make_logit_fn(model, amp=False, window=window)   # fp32: no grad scaler needed

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.fn(x)
        if self.opt is not None:
            lo = logits[:, self.active.to(logits.device)]
            ent = -(lo.softmax(1) * lo.log_softmax(1)).sum(1)          # per-pixel entropy, B x H x W
            self.total += ent.numel()
            if self.e0 is not None:
                keep = ent.detach() < self.e0
                n = int(keep.sum())
                self.kept += n
                if n == 0:                                             # nothing reliable: no update
                    self.skipped += 1
                    return logits.detach()
                loss = ent[keep].mean()
            else:
                self.kept += ent.numel()
                loss = ent.mean()
            loss.backward()
            self.opt.step()
            self.opt.zero_grad(set_to_none=True)
        return logits.detach()


def fit_temperature(logit_fn, loader, device: torch.device, meta: dict, pixels_per_tile: int = 2000,
                    seed: int = 0) -> tuple[float, int]:
    """Fit one temperature T > 0 by NLL on random valid pixels of `loader` (validation split).

    Pixels are taken at native label resolution through the same upsampling as evaluate().
    Returns (T, number of pixels used).
    """
    active = torch.tensor(meta["active"], device=device)
    lut = torch.full((meta["num_classes"],), -1, dtype=torch.long, device=device)
    lut[active] = torch.arange(len(active), device=device)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    zs, ts = [], []
    with torch.no_grad():
        for x, y, _ in loader:
            logits = logit_fn(x.to(device, non_blocking=True))
            for b in range(len(y)):
                gt = y[b].to(device).flatten().long()
                ign = (gt == meta["ignore_index"]) | (gt < 0) | (gt >= meta["num_classes"])
                tgt = lut[torch.where(ign, torch.zeros_like(gt), gt)]
                tgt[ign] = -1                                       # ignore and inactive classes excluded
                valid = (tgt >= 0).nonzero().squeeze(1).cpu()
                if not valid.numel():
                    continue
                sel = valid[torch.randperm(valid.numel(), generator=gen)[:pixels_per_tile]].to(device)
                lo = F.interpolate(logits[b:b + 1], size=y[b].shape, mode="bilinear", align_corners=False)[0]
                zs.append(lo[active].flatten(1)[:, sel].T.float())
                ts.append(tgt[sel])
    z, t = torch.cat(zs), torch.cat(ts)
    log_t = torch.zeros(1, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z / log_t.exp(), t)
        loss.backward()
        return loss
    opt.step(closure)
    return float(log_t.detach().exp()), int(t.numel())
