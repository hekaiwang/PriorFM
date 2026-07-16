"""Anatomy loss (Dice) for segmentation-guided generation."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class AnatomyDiceLoss(nn.Module):
    """
    Soft Dice loss between frozen-teacher segmentation logits and ground-truth masks.

    Supports:
      - binary foreground guidance
      - multiclass one-hot Dice
      - teacher outputs in either sigmoid-style or softmax-style form
    """

    def __init__(
        self,
        num_classes: int = 1,
        smooth: float = 1e-5,
        apply_sigmoid: bool = True,
        label_values: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError(f"num_classes must be positive, got {num_classes}.")
        self.num_classes = int(num_classes)
        self.smooth = float(smooth)
        self.apply_sigmoid = bool(apply_sigmoid)
        self.label_values = (
            tuple(int(value) for value in label_values) if label_values is not None else None
        )
        if self.label_values is not None and len(self.label_values) != self.num_classes:
            raise ValueError(
                "label_values length must match num_classes. "
                f"Got len(label_values)={len(self.label_values)} and num_classes={self.num_classes}."
            )

    def _remap_sparse_labels(self, targets: torch.Tensor) -> torch.Tensor:
        """Remap sparse dataset labels (e.g. BraTS 0/1/2/4) into contiguous channel ids."""
        if self.label_values is None:
            return targets

        remapped = torch.full_like(targets, fill_value=-1)
        for channel_idx, label_value in enumerate(self.label_values):
            remapped = torch.where(
                targets == label_value,
                torch.full_like(remapped, fill_value=channel_idx),
                remapped,
            )

        if torch.any(remapped < 0):
            unknown = torch.unique(targets[remapped < 0]).tolist()
            raise ValueError(
                f"Targets contain labels not covered by label_values={self.label_values}: {unknown}"
            )
        return remapped

    def _prepare_targets(self, targets: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        """Convert target masks into the same channel layout as `logits`."""
        if targets.ndim == 3:
            targets = targets.unsqueeze(1)
        if targets.ndim != 4:
            raise ValueError(
                f"targets must have shape [B, H, W] or [B, 1, H, W], got {tuple(targets.shape)}."
            )

        if targets.shape[0] != logits.shape[0]:
            raise ValueError(
                f"Batch size mismatch: logits {logits.shape[0]} vs targets {targets.shape[0]}."
            )

        if logits.shape[-2:] != targets.shape[-2:]:
            raise ValueError(
                f"Spatial mismatch: logits {tuple(logits.shape[-2:])} vs targets {tuple(targets.shape[-2:])}."
            )

        if self.num_classes == 1:
            return (targets > 0).to(dtype=logits.dtype)

        targets_long = targets.long()
        if targets_long.shape[1] != 1:
            raise ValueError(
                "For multiclass dice, targets are expected as label maps with shape [B, 1, H, W]."
            )
        targets_long = self._remap_sparse_labels(targets_long)

        min_label = int(targets_long.min().item())
        max_label = int(targets_long.max().item())
        if min_label < 0 or max_label >= self.num_classes:
            raise ValueError(
                f"Target labels out of range for num_classes={self.num_classes}: "
                f"min={min_label}, max={max_label}. "
                "If your dataset uses sparse labels (e.g. BraTS 0/1/2/4), pass "
                "`label_values=(0, 1, 2, 4)`."
            )

        one_hot = F.one_hot(targets_long.squeeze(1), num_classes=self.num_classes)
        return one_hot.permute(0, 3, 1, 2).to(dtype=logits.dtype)

    def _activate_logits(self, logits: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 4:
            raise ValueError(f"logits must have shape [B, C, H, W], got {tuple(logits.shape)}.")

        if self.num_classes == 1:
            if logits.shape[1] != 1:
                raise ValueError(
                    f"Binary anatomy loss expects teacher logits with one channel, got {logits.shape[1]}."
                )
            return torch.sigmoid(logits)

        if logits.shape[1] != self.num_classes:
            raise ValueError(
                f"Expected logits with {self.num_classes} channels, got {logits.shape[1]}."
            )

        if self.apply_sigmoid:
            return torch.sigmoid(logits)
        return F.softmax(logits, dim=1)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        *,
        reduction: str = "mean",
    ) -> torch.Tensor:
        """
        Args:
            logits: teacher output logits with shape [B, C, H, W]
            targets: segmentation label maps with shape [B, H, W] or [B, 1, H, W]
        Returns:
            Scalar dice loss.
        """
        probs = self._activate_logits(logits)
        targets_prepared = self._prepare_targets(targets, logits)

        probs_flat = probs.flatten(start_dim=2)
        targets_flat = targets_prepared.flatten(start_dim=2)

        intersection = torch.sum(probs_flat * targets_flat, dim=2)
        cardinality = torch.sum(probs_flat + targets_flat, dim=2)
        dice_score = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        per_sample = 1.0 - dice_score.mean(dim=1)
        if reduction == "none":
            return per_sample
        if reduction == "mean":
            return per_sample.mean()
        if reduction == "sum":
            return per_sample.sum()
        raise ValueError(f"Unsupported reduction={reduction!r}.")


class AnatomyConsistencyLoss(AnatomyDiceLoss):
    """Backward-compatible alias for the original PriorFM scaffold name."""
