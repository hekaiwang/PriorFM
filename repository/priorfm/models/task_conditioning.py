"""Shared task-conditioning utilities for unified PriorFM."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


def resolve_group_norm_groups(num_channels: int, preferred_groups: int = 8) -> int:
    """Choose the largest valid group count that divides ``num_channels``."""
    for groups in range(min(preferred_groups, num_channels), 0, -1):
        if num_channels % groups == 0:
            return groups
    return 1


def ensure_target_ids(
    target_mod_id: int | torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Normalize target ids into a ``[B]`` long tensor."""
    if isinstance(target_mod_id, int):
        return torch.full((batch_size,), target_mod_id, dtype=torch.long, device=device)

    target_tensor = target_mod_id.to(device=device, dtype=torch.long)
    if target_tensor.ndim == 0:
        return target_tensor.repeat(batch_size)
    if target_tensor.ndim == 1 and target_tensor.shape[0] == batch_size:
        return target_tensor
    raise ValueError(
        "target_mod_id must be an int, a scalar tensor, or a [B] long tensor."
    )


@dataclass(slots=True)
class TaskConditioningOutput:
    """Structured task conditioning used across the PriorFM pipeline."""

    task_embedding: torch.Tensor
    target_embedding: torch.Tensor
    source_mask: torch.Tensor
    available_mask: torch.Tensor
    source_count: torch.Tensor
    available_count: torch.Tensor
    max_source_count: torch.Tensor
    source_ratio: torch.Tensor
    difficulty: torch.Tensor
    target_ids: torch.Tensor


class TaskConditionEncoder(nn.Module):
    """
    Compose a task embedding from:
      - source presence mask
      - target modality id
      - source-count / difficulty scalars
    """

    def __init__(
        self,
        *,
        num_modalities: int,
        embed_dim: int,
        hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.num_modalities = int(num_modalities)
        self.embed_dim = int(embed_dim)
        hidden = int(hidden_dim or max(self.embed_dim, self.num_modalities * 8))

        self.target_embed = nn.Embedding(self.num_modalities, self.embed_dim)
        self.source_mask_mlp = nn.Sequential(
            nn.Linear(self.num_modalities, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.embed_dim),
        )
        self.available_mask_mlp = nn.Sequential(
            nn.Linear(self.num_modalities, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.embed_dim),
        )
        self.source_count_embed = nn.Embedding(self.num_modalities + 1, self.embed_dim)
        self.source_capacity_embed = nn.Embedding(self.num_modalities + 1, self.embed_dim)
        self.scalar_mlp = nn.Sequential(
            nn.Linear(4, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.embed_dim),
        )
        self.fuse = nn.Sequential(
            nn.LayerNorm(self.embed_dim * 6),
            nn.Linear(self.embed_dim * 6, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.embed_dim),
        )

    def forward(
        self,
        *,
        avail_mask: torch.Tensor,
        target_mod_id: int | torch.Tensor,
        task_available_mask: torch.Tensor | None = None,
    ) -> TaskConditioningOutput:
        if avail_mask.ndim == 1:
            avail_mask = avail_mask.unsqueeze(0)
        if avail_mask.ndim != 2:
            raise ValueError(
                f"avail_mask must have shape [B, M], got {tuple(avail_mask.shape)}."
            )
        if avail_mask.shape[1] != self.num_modalities:
            raise ValueError(
                f"avail_mask width must match num_modalities={self.num_modalities}, "
                f"got {avail_mask.shape[1]}."
            )

        device = avail_mask.device
        batch_size = int(avail_mask.shape[0])
        source_mask = avail_mask.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
        target_ids = ensure_target_ids(
            target_mod_id,
            batch_size=batch_size,
            device=device,
        )
        target_embedding = self.target_embed(target_ids)

        if task_available_mask is None:
            available_mask = source_mask
        else:
            available_mask = task_available_mask.to(device=device, dtype=torch.float32)
            if available_mask.ndim == 1:
                available_mask = available_mask.unsqueeze(0)
            if available_mask.shape[0] == 1 and batch_size > 1:
                available_mask = available_mask.expand(batch_size, -1)
            if available_mask.shape != source_mask.shape:
                raise ValueError(
                    "task_available_mask must match avail_mask shape "
                    f"{tuple(source_mask.shape)}, got {tuple(available_mask.shape)}."
                )
        available_mask = torch.maximum(available_mask.clamp(0.0, 1.0), source_mask)
        available_mask = available_mask.clone()
        available_mask.scatter_(1, target_ids.unsqueeze(1), 1.0)

        source_count = source_mask.sum(dim=1).round().long().clamp(0, self.num_modalities)
        available_count = available_mask.sum(dim=1).round().long().clamp(0, self.num_modalities)
        target_available = available_mask.gather(1, target_ids.unsqueeze(1)).squeeze(1) > 0.5
        max_source_count = (available_count - target_available.long()).clamp(1, self.num_modalities)
        source_ratio = source_count.float().unsqueeze(1) / max_source_count.float().unsqueeze(1)
        difficulty = 1.0 - source_ratio
        scalar_inputs = torch.cat(
            [
                source_count.float().unsqueeze(1) / float(max(1, self.num_modalities)),
                available_count.float().unsqueeze(1) / float(max(1, self.num_modalities)),
                source_ratio,
                difficulty,
            ],
            dim=1,
        )

        mask_embedding = self.source_mask_mlp(source_mask)
        available_mask_embedding = self.available_mask_mlp(available_mask)
        count_embedding = self.source_count_embed(source_count)
        capacity_embedding = self.source_capacity_embed(max_source_count)
        scalar_embedding = self.scalar_mlp(scalar_inputs)
        task_embedding = self.fuse(
            torch.cat(
                [
                    target_embedding,
                    mask_embedding,
                    available_mask_embedding,
                    count_embedding,
                    capacity_embedding,
                    scalar_embedding,
                ],
                dim=1,
            )
        )
        task_embedding = task_embedding + target_embedding + mask_embedding + available_mask_embedding
        return TaskConditioningOutput(
            task_embedding=task_embedding,
            target_embedding=target_embedding,
            source_mask=source_mask,
            available_mask=available_mask,
            source_count=source_count,
            available_count=available_count,
            max_source_count=max_source_count,
            source_ratio=source_ratio,
            difficulty=difficulty,
            target_ids=target_ids,
        )


class AdaptiveGroupNorm2d(nn.Module):
    """GroupNorm whose affine parameters are predicted from a task embedding."""

    def __init__(
        self,
        num_channels: int,
        condition_dim: int,
        *,
        preferred_groups: int = 8,
    ) -> None:
        super().__init__()
        self.num_channels = int(num_channels)
        self.norm = nn.GroupNorm(
            resolve_group_norm_groups(self.num_channels, preferred_groups),
            self.num_channels,
            affine=False,
        )
        self.modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(int(condition_dim), self.num_channels * 2),
        )

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        scale, shift = self.modulation(condition).chunk(2, dim=1)
        normalized = self.norm(x)
        return normalized * (1.0 + scale.unsqueeze(-1).unsqueeze(-1)) + shift.unsqueeze(-1).unsqueeze(-1)


class TaskRoutedAdapter(nn.Module):
    """A small routed adapter used to add sparse task-specific capacity."""

    def __init__(
        self,
        channels: int,
        condition_dim: int,
        *,
        hidden_ratio: float = 0.25,
        num_experts: int = 4,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.num_experts = max(1, int(num_experts))
        hidden = max(8, int(round(self.channels * float(hidden_ratio))))

        self.router = nn.Linear(int(condition_dim), self.num_experts)
        self.scale = nn.Linear(int(condition_dim), self.channels)
        self.experts = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(self.channels, hidden, kernel_size=1, bias=False),
                nn.SiLU(),
                nn.Conv2d(hidden, self.channels, kernel_size=1, bias=False),
            )
            for _ in range(self.num_experts)
        )
        for expert in self.experts:
            final_conv = expert[-1]
            nn.init.zeros_(final_conv.weight)
        nn.init.zeros_(self.scale.weight)
        nn.init.zeros_(self.scale.bias)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        route = F.softmax(self.router(condition), dim=-1)
        mixed = torch.zeros_like(x)
        for expert_idx, expert in enumerate(self.experts):
            mixed = mixed + expert(x) * route[:, expert_idx].view(-1, 1, 1, 1)
        scale = torch.tanh(self.scale(condition)).unsqueeze(-1).unsqueeze(-1)
        return x + mixed * scale


class TaskConditionedResBlock(nn.Module):
    """Residual block with task-conditioned adaptive normalization."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        condition_dim: int,
        *,
        use_adapter: bool = False,
        adapter_hidden_ratio: float = 0.25,
        num_adapter_experts: int = 4,
    ) -> None:
        super().__init__()
        self.norm1 = AdaptiveGroupNorm2d(in_channels, condition_dim)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = AdaptiveGroupNorm2d(out_channels, condition_dim)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.act = nn.SiLU()
        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        )
        self.adapter = (
            TaskRoutedAdapter(
                out_channels,
                condition_dim,
                hidden_ratio=adapter_hidden_ratio,
                num_experts=num_adapter_experts,
            )
            if use_adapter
            else None
        )

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        h = self.conv1(self.act(self.norm1(x, condition)))
        h = self.conv2(self.act(self.norm2(h, condition)))
        h = h + residual
        if self.adapter is not None:
            h = self.adapter(h, condition)
        return self.act(h)
