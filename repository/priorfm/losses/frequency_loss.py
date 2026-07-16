"""Wavelet-based frequency reconstruction loss for PriorFM Stage D."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from ..models.frequency_adapter import HaarDWT2D


class WaveletLoss(nn.Module):
    """
    L1 reconstruction loss in the Haar wavelet domain.

    Combines:
      - global low/high frequency supervision
      - optional ROI-weighted frequency supervision for lesion/organ details
    """

    def __init__(self, beta: float = 0.5, gamma: float = 1.0) -> None:
        super().__init__()
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.dwt = HaarDWT2D()

    @staticmethod
    def _reduce_per_sample(loss: torch.Tensor, reduction: str) -> torch.Tensor:
        if reduction == "none":
            return loss
        if reduction == "mean":
            return loss.mean()
        if reduction == "sum":
            return loss.sum()
        raise ValueError(f"Unsupported reduction={reduction!r}.")

    @staticmethod
    def _l1_per_sample(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.abs(pred - target).flatten(start_dim=1).mean(dim=1)

    def _compute_dwt_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute weighted low-band and high-band Haar reconstruction loss."""
        pred = pred.float()
        target = target.float()
        pred_low, pred_high = self.dwt(pred)
        target_low, target_high = self.dwt(target)
        loss_low = self._l1_per_sample(pred_low, target_low)
        loss_high = self._l1_per_sample(pred_high, target_high)
        return loss_low + self.beta * loss_high

    @staticmethod
    def _prepare_roi_mask(roi_mask: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
        if roi_mask.ndim == 3:
            roi_mask = roi_mask.unsqueeze(1)
        if roi_mask.ndim != 4:
            raise ValueError(
                f"roi_mask must have shape [B, H, W] or [B, 1/C, H, W], got {tuple(roi_mask.shape)}."
            )
        if roi_mask.shape[0] != pred.shape[0]:
            raise ValueError(
                f"Batch mismatch: roi_mask {roi_mask.shape[0]} vs pred {pred.shape[0]}."
            )

        roi_mask = roi_mask.to(device=pred.device, dtype=pred.dtype)
        if roi_mask.shape[-2:] != pred.shape[-2:]:
            roi_mask = F.interpolate(roi_mask, size=pred.shape[-2:], mode="nearest")

        if roi_mask.shape[1] == 1 and pred.shape[1] > 1:
            roi_mask = roi_mask.expand(-1, pred.shape[1], -1, -1)
        elif roi_mask.shape[1] != pred.shape[1]:
            raise ValueError(
                f"Channel mismatch: roi_mask {roi_mask.shape[1]} vs pred {pred.shape[1]}."
            )

        return roi_mask.clamp(0.0, 1.0)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        roi_mask: torch.Tensor | None = None,
        *,
        reduction: str = "mean",
    ) -> torch.Tensor:
        """
        Args:
            pred: generated reconstruction [B, C, H, W]
            target: ground-truth image [B, C, H, W]
            roi_mask: optional dilated lesion/organ mask
        Returns:
            scalar frequency loss
        """
        if pred.shape != target.shape:
            raise ValueError(f"Shape mismatch: pred {tuple(pred.shape)} vs target {tuple(target.shape)}.")
        if pred.ndim != 4:
            raise ValueError(
                f"pred and target must have shape [B, C, H, W], got {tuple(pred.shape)}."
            )

        pred = pred.float()
        target = target.float()

        loss_global = self._compute_dwt_loss(pred, target)
        if self.gamma <= 0 or roi_mask is None:
            return self._reduce_per_sample(loss_global, reduction)

        prepared_roi = self._prepare_roi_mask(roi_mask, pred)
        if torch.count_nonzero(prepared_roi).item() == 0:
            return self._reduce_per_sample(loss_global, reduction)

        pred_roi = pred * prepared_roi
        target_roi = target * prepared_roi
        loss_roi = self._compute_dwt_loss(pred_roi, target_roi)
        total = loss_global + self.gamma * loss_roi
        return self._reduce_per_sample(total, reduction)


class FrequencyConsistencyLoss(WaveletLoss):
    """Backward-compatible alias for the original PriorFM scaffold name."""
