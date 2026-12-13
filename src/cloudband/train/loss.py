"""Segmentation losses of the comparison.

Every architecture trains with cross entropy by default, as OmniCloudMask does. The
Focal Tversky loss is the alternative the loss experiment swaps in, everything else in
the protocol unchanged (`TrainProtocol.loss`).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from fastai.losses import CrossEntropyLossFlat
from torch import nn

from cloudband.datasets.cloudsen12 import NODATA_VALUE

CLASS_AXIS = 1

CROSS_ENTROPY = "cross_entropy"
FOCAL_TVERSKY = "focal_tversky"
LOSSES = (CROSS_ENTROPY, FOCAL_TVERSKY)

# The parameters of the U-Net + RegNetZ-D8 of the earlier repository (DIVERGENCES D19),
# so the loss is the one whose effect is being measured. beta > alpha weighs a missed
# pixel of a class more than a false alarm, which favours recall.
FOCAL_TVERSKY_ALPHA = 0.3
FOCAL_TVERSKY_BETA = 0.7
FOCAL_TVERSKY_GAMMA = 0.75
FOCAL_TVERSKY_SMOOTH = 1e-5


class FocalTverskyLossFlat(nn.Module):
    """Focal Tversky loss over the class axis, no-data pixels excluded.

    For each class c, over every valid pixel of the batch, with p the softmax
    probability of c and g one where the label is c:

        TI_c = (TP + s) / (TP + alpha FP + beta FN + s),  TP = sum p g,
               FP = sum p (1 - g),  FN = sum (1 - p) g

    and the loss is the mean over classes of (1 - TI_c) ** gamma (Abraham and Khan,
    2019). It is the formula of the earlier repository, with one change: pixels labelled
    no-data are left out of the sums, as cross entropy leaves them out through
    ignore_index. That repository counted its padding as clear sky.

    The sums run over the micro-batch the loss is called with, as there; gradient
    accumulation then averages the micro-batches.
    """

    def __init__(
        self,
        alpha: float = FOCAL_TVERSKY_ALPHA,
        beta: float = FOCAL_TVERSKY_BETA,
        gamma: float = FOCAL_TVERSKY_GAMMA,
        smooth: float = FOCAL_TVERSKY_SMOOTH,
        ignore_index: int = NODATA_VALUE,
    ) -> None:
        super().__init__()
        self.alpha, self.beta, self.gamma, self.smooth = alpha, beta, gamma, smooth
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if targets.dim() == logits.dim():
            targets = targets.squeeze(CLASS_AXIS)
        targets = targets.long()
        num_classes = logits.shape[CLASS_AXIS]
        valid = (targets != self.ignore_index).unsqueeze(CLASS_AXIS).float()
        # softmax in float32: under mixed precision the logits arrive in float16
        probs = F.softmax(logits.float(), dim=CLASS_AXIS) * valid
        labels = torch.where(targets == self.ignore_index, torch.zeros_like(targets), targets)
        onehot = F.one_hot(labels, num_classes).permute(0, 3, 1, 2).float() * valid
        dims = (0, 2, 3)
        tp = (probs * onehot).sum(dims)
        fp = (probs * (valid - onehot)).sum(dims)
        fn = ((valid - probs) * onehot).sum(dims)
        tversky = (tp + self.smooth) / (
            tp + self.alpha * fp + self.beta * fn + self.smooth
        )
        return ((1.0 - tversky).clamp(min=0.0) ** self.gamma).mean()

    def activation(self, logits: torch.Tensor) -> torch.Tensor:
        return F.softmax(logits, dim=CLASS_AXIS)

    def decodes(self, logits: torch.Tensor) -> torch.Tensor:
        return logits.argmax(dim=CLASS_AXIS)


def build_loss(name: str = CROSS_ENTROPY, ignore_index: int = NODATA_VALUE) -> nn.Module:
    """The loss a protocol names, no-data pixels excluded."""
    if name == CROSS_ENTROPY:
        return CrossEntropyLossFlat(axis=CLASS_AXIS, ignore_index=ignore_index)
    if name == FOCAL_TVERSKY:
        return FocalTverskyLossFlat(ignore_index=ignore_index)
    raise ValueError(f"unknown loss {name!r}; known: {LOSSES}")
