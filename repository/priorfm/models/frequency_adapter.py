"""Frequency adapter and Haar DWT utilities for PriorFM Stage D."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def _resolve_group_norm_groups(num_channels: int, preferred_groups: int = 8) -> int:
    """Choose the largest valid group count that divides `num_channels`."""
    for groups in range(min(preferred_groups, num_channels), 0, -1):
        if num_channels % groups == 0:
            return groups
    return 1


class HaarDWT2D(nn.Module):
    """
    One-level 2D Haar DWT implemented with fixed depthwise convolutions.

    Notes:
      - no external wavelet dependency
      - fully differentiable
      - supports multi-channel inputs
      - pads odd spatial sizes to even sizes using edge replication
    """

    def __init__(self) -> None:
        super().__init__()
        ll = torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=torch.float32) / 2.0
        lh = torch.tensor([[-1.0, -1.0], [1.0, 1.0]], dtype=torch.float32) / 2.0
        hl = torch.tensor([[-1.0, 1.0], [-1.0, 1.0]], dtype=torch.float32) / 2.0
        hh = torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=torch.float32) / 2.0
        filters = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)  # [4, 1, 2, 2]
        self.register_buffer("filters", filters, persistent=False)

    @staticmethod
    def _pad_to_even(x: torch.Tensor) -> torch.Tensor:
        pad_h = x.shape[-2] % 2
        pad_w = x.shape[-1] % 2
        if pad_h == 0 and pad_w == 0:
            return x
        return F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [B, C, H, W]
        Returns:
            low: [B, C, H/2, W/2]
            high: [B, 3*C, H/2, W/2]
        """
        if x.ndim != 4:
            raise ValueError(f"Expected 4D input [B, C, H, W], got shape {tuple(x.shape)}.")

        x = self._pad_to_even(x)
        batch_size, channels, height, width = x.shape
        filters = self.filters.to(device=x.device, dtype=x.dtype).repeat(channels, 1, 1, 1)

        # Grouped convolution applies the 4 Haar filters independently to each input channel.
        coeffs = F.conv2d(x, filters, stride=2, groups=channels)  # [B, 4*C, H/2, W/2]
        coeffs = coeffs.view(batch_size, channels, 4, height // 2, width // 2)

        low = coeffs[:, :, 0, :, :]
        high = coeffs[:, :, 1:, :, :].reshape(batch_size, channels * 3, height // 2, width // 2)
        return low.contiguous(), high.contiguous()


class ConvNormAct(nn.Sequential):
    """Small utility block for the frequency adapter branches."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(_resolve_group_norm_groups(out_channels), out_channels),
            nn.SiLU(),
        )


class FrequencyAdapter(nn.Module):
    """
    Extracts low- and high-frequency priors from `p0` and maps them into bottleneck context features.

    Output features are designed to be passed directly into `FlowUNet(..., q_low, q_high)`.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_dim: int = 512,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.dwt = HaarDWT2D()

        self.low_branch = nn.Sequential(
            ConvNormAct(in_channels, hidden_dim, stride=2),
            ConvNormAct(hidden_dim, out_dim, stride=2),
        )
        self.high_branch = nn.Sequential(
            ConvNormAct(in_channels * 3, hidden_dim, stride=2),
            ConvNormAct(hidden_dim, out_dim, stride=2),
        )

    def forward(self, p0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            p0: coarse prior image [B, C, H, W]
        Returns:
            q_low: [B, out_dim, H_token, W_token]
            q_high: [B, out_dim, H_token, W_token]
        """
        if p0.ndim != 4:
            raise ValueError(f"Expected p0 with shape [B, C, H, W], got {tuple(p0.shape)}.")

        low, high = self.dwt(p0)
        q_low = self.low_branch(low)
        q_high = self.high_branch(high)
        return q_low, q_high
