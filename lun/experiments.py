"""The experiment grid of the paper.

Research questions:
  RQ1  accuracy-efficiency trade-off of LiteUrbanNet against lightweight and
       heavyweight networks, with measured latency                -> groups 'core', 'heavy_plus'
  RQ2  input resolution versus model capacity at matched latency  -> group 'scale'
  RQ3  robustness to geographic shift (LoveDA urban <-> rural) and
       label-free test-time adaptation                            -> group 'shift' + run_tta.py
  Ablations: scSE (unet_mnv2 in 'core'), loss terms ('loss').

Schedule: 100 epochs on both datasets at batch size 8, i.e. ~8.0k optimiser steps on
DeepGlobe and ~28.3k on LoveDA (~226k training crops, close to the 240k crops of the
LoveDA benchmark protocol: 15k iterations at batch size 16). The single-domain LoveDA
runs ('shift') use the same step budget as the full LoveDA runs.

Every job uses the same recipe unless a field below says otherwise.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

SEEDS = (42, 43, 44)
EPOCHS = {"deepglobe": 100, "loveda": 100}         # = ~8.0k and ~28.3k optimiser steps at batch 8
LOVEDA_CORE_STEPS = EPOCHS["loveda"] * (2270 // 8)  # step budget reused by the single-domain runs (28,300)

LIGHT = ["liteurbannet", "unet_mnv2", "deeplabv3plus_mnv2", "lraspp_mnv3", "segformer_b0", "unetformer_r18"]
HEAVY = ["unet_r50", "deeplabv3plus_r50"]
CORE = LIGHT + HEAVY
INITIAL_EXTRA = ["unet_r34", "linknet_r34", "fpn_r50", "pspnet_r50"]
BENCHMARK_MODELS = CORE + ["segformer_b2"] + INITIAL_EXTRA

# Fixed test-time-adaptation settings (not tuned on test labels).
TTA = {"tent_lr": 1e-4, "eval_batch": 4,
       "tent_r_e0_frac": 0.4,      # EATA default E0 = 0.4 ln C
       "ts_pixels_per_tile": 2000}  # temperature scaling: pixels sampled per validation tile


@dataclass(frozen=True)
class Job:
    dataset: str
    model: str
    seed: int
    scale: int = 512                 # longer image side fed to the network
    crop: int = 512                  # training crop taken from the scaled image (= scale -> whole image)
    loss: str = "hybrid"
    domain: str = "all"              # LoveDA training domain: all | urban | rural
    epochs: int | None = None        # None -> EPOCHS[dataset]
    steps: int | None = None         # if set, epochs = ceil(steps / steps_per_epoch)

    @property
    def name(self) -> str:
        parts = [self.model, f"x{self.scale}"]
        if self.crop < self.scale:
            parts.append(f"c{self.crop}")
        parts += [self.loss, self.domain]
        if self.epochs is not None:
            parts.append(f"ep{self.epochs}")
        if self.steps is not None:
            parts.append(f"st{self.steps}")
        return "__".join(parts)

    def as_args(self) -> list[str]:
        a = ["--dataset", self.dataset, "--model", self.model, "--seed", str(self.seed),
             "--scale", str(self.scale), "--crop", str(self.crop), "--loss", self.loss, "--domain", self.domain]
        if self.epochs is not None:
            a += ["--epochs", str(self.epochs)]
        if self.steps is not None:
            a += ["--steps", str(self.steps)]
        return a

    def to_dict(self) -> dict:
        return {**asdict(self), "name": self.name}


def _grid(datasets, models, seeds=SEEDS, **kw):
    # seed-major order: a complete seed of every model is finished before the next seed starts,
    # so a partially completed grid is still a balanced comparison.
    return [Job(d, m, s, **kw) for d in datasets for s in seeds for m in models]


GROUPS: dict[str, list[Job]] = {
    # ---------------- P0
    "core": _grid(["deepglobe", "loveda"], CORE),
    # kept for command-line compatibility: 100 epochs is the default LoveDA schedule
    "epochs_check": [],
    # ---------------- P1
    "scale": (_grid(["deepglobe"], ["liteurbannet", "unet_r50"], scale=1024)
              + _grid(["deepglobe"], ["liteurbannet", "unet_r50"], scale=2048)
              + _grid(["loveda"], ["liteurbannet", "unet_r50"], scale=1024)),
    "shift": [Job("loveda", m, s, domain=dom, steps=LOVEDA_CORE_STEPS)
              for dom in ("urban", "rural") for s in SEEDS for m in ("liteurbannet", "unet_r50", "segformer_b0")],
    "loss": _grid(["deepglobe"], ["liteurbannet"], loss="ce") + _grid(["deepglobe"], ["liteurbannet"], loss="dice"),
    # ---------------- P2 (optional)
    "heavy_plus": _grid(["deepglobe", "loveda"], ["segformer_b2"]),
    "initial_extra": _grid(["deepglobe", "loveda"], INITIAL_EXTRA),
}
PRIORITY = ["core", "epochs_check", "scale", "shift", "loss", "heavy_plus", "initial_extra"]

# Rough GPU hours per run, for planning only (DeepGlobe ~0.85 h on a T4; LoveDA ~2.0 h
# on an RTX 5060 Laptop GPU).
EST_HOURS = {"deepglobe": 0.85, "loveda": 2.0}


def estimate_hours(jobs) -> float:
    h = 0.0
    for j in jobs:
        base = EST_HOURS[j.dataset]
        if j.epochs:
            base *= j.epochs / EPOCHS[j.dataset]
        if j.scale > 1024:
            base *= 1.4          # validation at 2048 px with sliding windows (guess)
        h += base
    return h


def all_jobs(groups=None) -> list[Job]:
    seen, out = set(), []
    for g in groups or PRIORITY:
        for j in GROUPS[g]:
            if j not in seen:
                seen.add(j)
                out.append(j)
    return out
