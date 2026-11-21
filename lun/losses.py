"""Training loss: Dice + class-weighted cross-entropy (the conference loss), with
ablation variants and optional deep supervision for models that return an
auxiliary output (UNetFormer)."""
from __future__ import annotations

import torch
import torch.nn as nn

LOSSES = ("hybrid", "ce", "dice")


class SegLoss(nn.Module):
    """kind='hybrid': Dice + weighted CE;  'ce': weighted CE only;  'dice': Dice only.

    The auxiliary output, when present, gets `aux_weight` x weighted CE
    (UNetFormer's own recipe uses 0.4 x CE on the auxiliary head)."""

    def __init__(self, class_weights: torch.Tensor, ignore_index: int, kind: str = "hybrid",
                 aux_weight: float = 0.4):
        super().__init__()
        import segmentation_models_pytorch as smp
        if kind not in LOSSES:
            raise ValueError(kind)
        self.kind, self.aux_weight = kind, aux_weight
        self.ce = nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index)
        self.dice = smp.losses.DiceLoss(mode="multiclass", ignore_index=ignore_index)

    def _main(self, logits, y):
        if self.kind == "ce":
            return self.ce(logits, y)
        if self.kind == "dice":
            return self.dice(logits, y)
        return self.dice(logits, y) + self.ce(logits, y)

    def forward(self, out, y):
        if isinstance(out, (tuple, list)):
            main, aux = out
            return self._main(main.float(), y) + self.aux_weight * self.ce(aux.float(), y)
        return self._main(out.float(), y)
