"""Reconstruction loss scaffold for PriorFM."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class ReconstructionLoss(nn.Module):
    """Simple reconstruction loss placeholder for coarse-prior supervision."""

    def __init__(self, mode: str = "l1") -> None:
        super().__init__()
        self.mode = mode.lower()

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        *,
        reduction: str = "mean",
    ) -> torch.Tensor:
        if self.mode == "l1":
            loss = F.l1_loss(prediction, target, reduction="none")
        elif self.mode == "mse":
            loss = F.mse_loss(prediction, target, reduction="none")
        else:
            raise ValueError(f"Unsupported reconstruction mode: {self.mode}")

        per_sample = loss.flatten(start_dim=1).mean(dim=1)
        if reduction == "none":
            return per_sample
        if reduction == "mean":
            return per_sample.mean()
        if reduction == "sum":
            return per_sample.sum()
        raise ValueError(f"Unsupported reduction={reduction!r}.")
