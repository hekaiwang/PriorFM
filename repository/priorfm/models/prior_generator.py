"""Task-aware coarse prior generator for unified PriorFM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .task_conditioning import TaskConditionedResBlock


@dataclass(slots=True)
class PriorGeneratorOutput:
    """Structured output from the coarse prior branch."""

    coarse_prior: torch.Tensor
    condition_pyramid: tuple[torch.Tensor, ...]
    global_token: torch.Tensor


class PriorGenerator(nn.Module):
    """
    Task-aware decoder with AdaGN-conditioned residual blocks.

    The prior branch is intentionally the heavier branch:
      - it consumes the shared set-encoded fused pyramid
      - it decodes a task-aware coarse target hypothesis
      - it exports multi-scale context features for the refinement flow
    """

    def __init__(
        self,
        *,
        base_dim: int = 64,
        task_embed_dim: int = 512,
        out_channels: int = 1,
        use_skip_connections: bool = True,
    ) -> None:
        super().__init__()
        self.base_dim = int(base_dim)
        self.task_embed_dim = int(task_embed_dim)
        self.use_skip_connections = bool(use_skip_connections)
        dims = [self.base_dim, self.base_dim * 2, self.base_dim * 4, self.base_dim * 8]
        self.level_dims = dims

        self.bridge = TaskConditionedResBlock(
            dims[3],
            dims[3],
            self.task_embed_dim,
            use_adapter=True,
            num_adapter_experts=4,
        )

        self.up3 = nn.ConvTranspose2d(dims[3], dims[2], kernel_size=2, stride=2)
        self.dec3a = TaskConditionedResBlock(
            dims[2] * 2 if self.use_skip_connections else dims[2],
            dims[2],
            self.task_embed_dim,
        )
        self.dec3b = TaskConditionedResBlock(dims[2], dims[2], self.task_embed_dim)

        self.up2 = nn.ConvTranspose2d(dims[2], dims[1], kernel_size=2, stride=2)
        self.dec2a = TaskConditionedResBlock(
            dims[1] * 2 if self.use_skip_connections else dims[1],
            dims[1],
            self.task_embed_dim,
        )
        self.dec2b = TaskConditionedResBlock(dims[1], dims[1], self.task_embed_dim)

        self.up1 = nn.ConvTranspose2d(dims[1], dims[0], kernel_size=2, stride=2)
        self.dec1a = TaskConditionedResBlock(
            dims[0] * 2 if self.use_skip_connections else dims[0],
            dims[0],
            self.task_embed_dim,
        )
        self.dec1b = TaskConditionedResBlock(
            dims[0],
            dims[0],
            self.task_embed_dim,
            use_adapter=True,
            num_adapter_experts=4,
        )

        self.final_refine = TaskConditionedResBlock(dims[0], dims[0], self.task_embed_dim)
        self.final_conv = nn.Conv2d(dims[0], out_channels, kernel_size=3, padding=1)
        self.global_token_proj = nn.Linear(sum(dims) + self.task_embed_dim, self.task_embed_dim)
        # The flow branch consumes this token through a detached path, so the
        # projection is intentionally frozen to keep DDP from waiting on grads
        # that never participate in the prior loss.
        self.global_token_proj.requires_grad_(False)

    @staticmethod
    def _match_spatial(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != ref.shape[-2:]:
            x = F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        return x

    def forward(
        self,
        fused_pyramid: Sequence[torch.Tensor],
        task_embedding: torch.Tensor,
    ) -> PriorGeneratorOutput:
        if len(fused_pyramid) != 4:
            raise ValueError(
                f"Expected 4-level fused_pyramid, got {len(fused_pyramid)} levels."
            )

        h1, h2, h3, h4 = fused_pyramid
        deep = self.bridge(h4, task_embedding)

        x = self.up3(deep)
        x = self._match_spatial(x, h3)
        if self.use_skip_connections:
            x = torch.cat([x, h3], dim=1)
        x = self.dec3a(x, task_embedding)
        c3 = self.dec3b(x, task_embedding)

        x = self.up2(c3)
        x = self._match_spatial(x, h2)
        if self.use_skip_connections:
            x = torch.cat([x, h2], dim=1)
        x = self.dec2a(x, task_embedding)
        c2 = self.dec2b(x, task_embedding)

        x = self.up1(c2)
        x = self._match_spatial(x, h1)
        if self.use_skip_connections:
            x = torch.cat([x, h1], dim=1)
        x = self.dec1a(x, task_embedding)
        c1 = self.dec1b(x, task_embedding)

        refined = self.final_refine(c1, task_embedding)
        coarse_prior = self.final_conv(refined)
        condition_pyramid = (refined, c2, c3, deep)
        pooled = [
            F.adaptive_avg_pool2d(feature, output_size=1).flatten(1)
            for feature in condition_pyramid
        ]
        global_token = self.global_token_proj(torch.cat([task_embedding, *pooled], dim=1))
        return PriorGeneratorOutput(
            coarse_prior=coarse_prior,
            condition_pyramid=condition_pyramid,
            global_token=global_token,
        )


class CoarsePriorGenerator(PriorGenerator):
    """Compatibility alias for the project naming used elsewhere."""
