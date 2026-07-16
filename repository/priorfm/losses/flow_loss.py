"""Flow loss scaffold for PriorFM."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class FlowMatchingLoss(nn.Module):
    """Default velocity regression loss for the straight-line prior-to-target path."""

    def forward(
        self,
        velocity_pred: torch.Tensor,
        velocity_target: torch.Tensor,
        *,
        reduction: str = "mean",
    ) -> torch.Tensor:
        loss = F.mse_loss(velocity_pred, velocity_target, reduction="none")
        per_sample = loss.flatten(start_dim=1).mean(dim=1)
        if reduction == "none":
            return per_sample
        if reduction == "mean":
            return per_sample.mean()
        if reduction == "sum":
            return per_sample.sum()
        raise ValueError(f"Unsupported reduction={reduction!r}.")
