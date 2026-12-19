"""Distillation and semantic alignment losses for adapter training."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class SigLIPPairwiseSigmoidLoss(nn.Module):
    """All pairs with the same ImageNet class are positives."""

    def __init__(self):
        super().__init__()
        self.t_prime = nn.Parameter(torch.tensor(math.log(10.0)))
        self.b = nn.Parameter(torch.tensor(-10.0))

    def forward(self, image, text, labels):
        logits = (image @ text.T) * self.t_prime.exp() + self.b
        positive = labels[:, None] == labels[None, :]
        signs = 2.0 * positive.to(logits.dtype) - 1.0
        # Preserve the original checkpoint recipe, including its unnormalized sum.
        return -F.logsigmoid(signs * logits).sum()


def ramp(epoch, start, end):
    return min(1.0, max(0.0, (epoch - start) / (end - start)))


def adapter_loss(
    boundary,
    target,
    pooled,
    text_table,
    labels,
    siglip,
    epoch,
    *,
    bridge=False,
    before_merger=None,
    teacher_before_merger=None,
):
    if boundary.shape != target.shape:
        raise ValueError("Teacher and student token shapes must match")
    distill = F.mse_loss(boundary, target)
    image = F.normalize(pooled, dim=-1)
    if bridge:
        alignment = F.cross_entropy(image.to(text_table.dtype) @ text_table, labels)
    else:
        text = text_table.T[labels].to(image.dtype)
        alignment = siglip(image, text, labels)

    # The historical CE code accumulated its float32 term in a bfloat16 loss.
    loss = (distill + 1e-3 * ramp(epoch, 3, 10) * alignment).to(distill.dtype)
    values = {"distill": distill, "alignment": alignment}
    if before_merger is not None:
        # Only the ELIC recipe adds a second distillation target.
        extra = F.mse_loss(before_merger, teacher_before_merger)
        loss = loss + 1e-4 * ramp(epoch, 40, 50) * extra
        values["pre_merger"] = extra
    return {"loss": loss, **values}
