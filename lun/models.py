"""Model zoo. One registry is used by training, evaluation and benchmarking, so the
compared networks are identical across all three by construction.

Every model receives ImageNet-pretrained encoder weights and the same training
recipe. `family` is a label for tables and figures only:
'light' = designed for efficiency (< ~15 M parameters), 'heavy' = ResNet-50 /
MiT-B2-class reference models.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn

_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ModelSpec:
    label: str            # display name used in tables and figures
    family: str           # 'light' | 'heavy'
    build: Callable[[int, bool], nn.Module]
    note: str = ""


def _smp(arch: str, encoder: str, **kw):
    def make(n: int, pretrained: bool) -> nn.Module:
        import segmentation_models_pytorch as smp
        return getattr(smp, arch)(encoder, encoder_weights="imagenet" if pretrained else None, classes=n, **kw)
    return make


class _TorchvisionSeg(nn.Module):
    """torchvision segmentation models return {'out': ...}; unwrap it."""

    def __init__(self, m: nn.Module):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x)["out"]


def _lraspp(n: int, pretrained: bool) -> nn.Module:
    import torchvision
    from torchvision.models import MobileNet_V3_Large_Weights
    return _TorchvisionSeg(torchvision.models.segmentation.lraspp_mobilenet_v3_large(
        weights=None, weights_backbone=MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None,
        num_classes=n))


def _unetformer(n: int, pretrained: bool) -> nn.Module:
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    from third_party.unetformer import UNetFormer
    # 'swsl_resnet18' in GeoSeg = this checkpoint under timm >= 0.9 naming
    return UNetFormer(num_classes=n, pretrained=pretrained, backbone_name="resnet18.fb_swsl_ig1b_ft_in1k")


MODELS: dict[str, ModelSpec] = {
    # --- the model under study and its scSE ablation
    "liteurbannet": ModelSpec("LiteUrbanNet", "light",
                              _smp("Unet", "mobilenet_v2", decoder_attention_type="scse"),
                              "U-Net, MobileNetV2 encoder, scSE in every decoder block"),
    "unet_mnv2": ModelSpec("U-Net MNv2", "light", _smp("Unet", "mobilenet_v2"),
                           "identical to LiteUrbanNet without scSE (ablation)"),
    # --- lightweight baselines
    "deeplabv3plus_mnv2": ModelSpec("DeepLabV3+ MNv2", "light", _smp("DeepLabV3Plus", "mobilenet_v2")),
    "lraspp_mnv3": ModelSpec("LR-ASPP MNv3-L", "light", _lraspp),
    "segformer_b0": ModelSpec("SegFormer-B0", "light", _smp("Segformer", "mit_b0")),
    "unetformer_r18": ModelSpec("UNetFormer-R18", "light", _unetformer,
                                "remote-sensing-specific efficient model (GeoSeg, GPL-3.0)"),
    # --- heavyweight references
    "unet_r50": ModelSpec("U-Net R50", "heavy", _smp("Unet", "resnet50")),
    "deeplabv3plus_r50": ModelSpec("DeepLabV3+ R50", "heavy", _smp("DeepLabV3Plus", "resnet50")),
    "segformer_b2": ModelSpec("SegFormer-B2", "heavy", _smp("Segformer", "mit_b2")),
    # --- further networks (benchmarked for latency only, not trained in the paper);
    #     group 'initial_extra' in experiments.py (optional, lowest priority)
    "unet_r34": ModelSpec("U-Net R34", "heavy", _smp("Unet", "resnet34")),
    "linknet_r34": ModelSpec("LinkNet R34", "light", _smp("Linknet", "resnet34")),
    "fpn_r50": ModelSpec("FPN R50", "heavy", _smp("FPN", "resnet50")),
    "pspnet_r50": ModelSpec("PSPNet R50", "heavy", _smp("PSPNet", "resnet50")),
}


def build_model(key: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if key not in MODELS:
        raise KeyError(f"unknown model '{key}'. Choose from: {', '.join(MODELS)}")
    return MODELS[key].build(num_classes, pretrained)


def main_output(out) -> torch.Tensor:
    """Models with deep supervision (UNetFormer, train mode) return (main, aux)."""
    return out[0] if isinstance(out, (tuple, list)) else out


def count_params(model: nn.Module) -> int:
    """Parameters used at inference. UNetFormer builds an auxiliary head that is
    only used during training; it is excluded so counts reflect the deployed model."""
    aux = {id(p) for n, p in model.named_parameters() if ".aux_head." in f".{n}"}
    return sum(p.numel() for p in model.parameters() if id(p) not in aux)
