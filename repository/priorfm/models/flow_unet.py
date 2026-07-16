"""Task-conditioned Flow UNet for unified PriorFM."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .task_conditioning import AdaptiveGroupNorm2d, TaskConditionedResBlock


class SinusoidalPositionEmbedding(nn.Module):
    """Standard sinusoidal time embedding."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}.")
        self.dim = int(dim)

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        if time.ndim == 0:
            time = time.unsqueeze(0)
        time = time.view(-1).float()
        device = time.device

        half_dim = self.dim // 2
        if half_dim == 0:
            return time.unsqueeze(1)

        frequency_factor = math.log(10000) / max(half_dim - 1, 1)
        frequencies = torch.exp(
            torch.arange(half_dim, device=device, dtype=time.dtype) * -frequency_factor
        )
        angles = time[:, None] * frequencies[None, :]
        embeddings = torch.cat((angles.sin(), angles.cos()), dim=-1)
        if self.dim % 2 == 1:
            embeddings = F.pad(embeddings, (0, 1))
        return embeddings


class DownsampleBlock(nn.Module):
    """Strided downsample followed by task-conditioned refinement."""

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        condition_dim: int,
        use_adapter: bool = False,
        num_adapter_experts: int = 4,
    ) -> None:
        super().__init__()
        self.downsample = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=4,
            stride=2,
            padding=1,
        )
        self.block = TaskConditionedResBlock(
            out_channels,
            out_channels,
            condition_dim,
            use_adapter=use_adapter,
            num_adapter_experts=num_adapter_experts,
        )

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return self.block(self.downsample(x), condition)


class UpsampleBlock(nn.Module):
    """Upsample plus skip fusion and task-conditioned refinement."""

    def __init__(
        self,
        *,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        condition_dim: int,
        use_adapter: bool = False,
        num_adapter_experts: int = 4,
    ) -> None:
        super().__init__()
        self.upsample = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2,
        )
        self.block = TaskConditionedResBlock(
            out_channels + skip_channels,
            out_channels,
            condition_dim,
            use_adapter=use_adapter,
            num_adapter_experts=num_adapter_experts,
        )

    @staticmethod
    def _resize_like(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != ref.shape[-2:]:
            x = F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        return x

    def forward(self, x: torch.Tensor, skip: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        x = self._resize_like(x, skip)
        x = torch.cat([x, skip], dim=1)
        return self.block(x, condition)


class CrossAttentionBlock(nn.Module):
    """Cross attention used at the bottleneck over task/prior/frequency tokens."""

    def __init__(self, dim: int, context_dim: int, num_heads: int = 4) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}.")
        self.dim = int(dim)
        self.context_dim = int(context_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads

        self.norm = nn.GroupNorm(8 if dim % 8 == 0 else 1, dim)
        self.context_norm = nn.LayerNorm(self.context_dim)
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(self.context_dim, dim, bias=False)
        self.to_v = nn.Linear(self.context_dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        x_norm = self.norm(x).flatten(2).transpose(1, 2)
        context = self.context_norm(context)

        q = self.to_q(x_norm)
        k = self.to_k(context)
        v = self.to_v(context)

        q = q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(batch_size, -1, channels)
        out = self.to_out(attn)
        out = out.transpose(1, 2).reshape(batch_size, channels, height, width)
        return x + out


class FlowUNet(nn.Module):
    """Deeply task-conditioned UNet for FM vector-field regression."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_dim: int = 64,
        time_dim: int = 256,
        task_embed_dim: Optional[int] = None,
        num_heads: int = 4,
        context_dim: Optional[int] = None,
        frequency_pool_size: int = 4,
        num_task_experts: int = 4,
    ) -> None:
        super().__init__()
        self.base_dim = int(base_dim)
        self.time_dim = int(time_dim)
        self.task_embed_dim = int(task_embed_dim or (self.base_dim * 8))
        self.context_dim = int(context_dim or self.task_embed_dim)
        self.frequency_pool_size = int(frequency_pool_size)

        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbedding(self.base_dim),
            nn.Linear(self.base_dim, self.time_dim),
            nn.SiLU(),
            nn.Linear(self.time_dim, self.time_dim),
        )
        self.condition_mlp = nn.Sequential(
            nn.Linear(self.time_dim + self.task_embed_dim, self.time_dim),
            nn.SiLU(),
            nn.Linear(self.time_dim, self.time_dim),
        )

        self.task_token_proj = nn.Linear(self.task_embed_dim, self.context_dim)
        self.h_token_proj = nn.LazyLinear(self.context_dim)
        self.prior_token_proj = nn.LazyLinear(self.context_dim)
        self.q_low_proj = nn.LazyLinear(self.context_dim)
        self.q_high_proj = nn.LazyLinear(self.context_dim)

        self.init_conv = nn.Conv2d(in_channels, self.base_dim, kernel_size=3, padding=1)
        self.ctx1_proj = nn.Conv2d(self.base_dim, self.base_dim, kernel_size=1, bias=False)
        self.ctx2_proj = nn.Conv2d(self.base_dim * 2, self.base_dim * 2, kernel_size=1, bias=False)
        self.ctx3_proj = nn.Conv2d(self.base_dim * 4, self.base_dim * 4, kernel_size=1, bias=False)
        self.ctx4_proj = nn.Conv2d(self.base_dim * 8, self.base_dim * 8, kernel_size=1, bias=False)

        self.down1 = TaskConditionedResBlock(self.base_dim, self.base_dim, self.time_dim)
        self.down2 = DownsampleBlock(
            in_channels=self.base_dim,
            out_channels=self.base_dim * 2,
            condition_dim=self.time_dim,
        )
        self.down3 = DownsampleBlock(
            in_channels=self.base_dim * 2,
            out_channels=self.base_dim * 4,
            condition_dim=self.time_dim,
            use_adapter=True,
            num_adapter_experts=num_task_experts,
        )
        self.down4 = DownsampleBlock(
            in_channels=self.base_dim * 4,
            out_channels=self.base_dim * 8,
            condition_dim=self.time_dim,
            use_adapter=True,
            num_adapter_experts=num_task_experts,
        )

        self.mid1 = TaskConditionedResBlock(
            self.base_dim * 8,
            self.base_dim * 8,
            self.time_dim,
            use_adapter=True,
            num_adapter_experts=num_task_experts,
        )
        self.mid_attn = CrossAttentionBlock(
            dim=self.base_dim * 8,
            context_dim=self.context_dim,
            num_heads=num_heads,
        )
        self.mid2 = TaskConditionedResBlock(
            self.base_dim * 8,
            self.base_dim * 8,
            self.time_dim,
            use_adapter=True,
            num_adapter_experts=num_task_experts,
        )

        self.up1 = UpsampleBlock(
            in_channels=self.base_dim * 8,
            skip_channels=self.base_dim * 4,
            out_channels=self.base_dim * 4,
            condition_dim=self.time_dim,
            use_adapter=True,
            num_adapter_experts=num_task_experts,
        )
        self.up2 = UpsampleBlock(
            in_channels=self.base_dim * 4,
            skip_channels=self.base_dim * 2,
            out_channels=self.base_dim * 2,
            condition_dim=self.time_dim,
            use_adapter=True,
            num_adapter_experts=num_task_experts,
        )
        self.up3 = UpsampleBlock(
            in_channels=self.base_dim * 2,
            skip_channels=self.base_dim,
            out_channels=self.base_dim,
            condition_dim=self.time_dim,
            use_adapter=True,
            num_adapter_experts=num_task_experts,
        )

        self.final_norm = AdaptiveGroupNorm2d(self.base_dim, self.time_dim)
        self.final_conv = nn.Conv2d(self.base_dim, out_channels, kernel_size=3, padding=1)

    @staticmethod
    def _resize_like(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != ref.shape[-2:]:
            x = F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        return x

    def _build_condition(self, t: torch.Tensor, task_embedding: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(t.view(-1).float())
        return self.condition_mlp(torch.cat([t_emb, task_embedding], dim=1))

    def _prepare_context_from_feature(
        self,
        feature: Optional[torch.Tensor],
        projector: nn.Module,
    ) -> Optional[torch.Tensor]:
        if feature is None:
            return None
        if feature.ndim == 2:
            tokens = feature.unsqueeze(1)
        elif feature.ndim == 3:
            tokens = feature
        elif feature.ndim == 4:
            pooled = F.adaptive_avg_pool2d(
                feature,
                output_size=(self.frequency_pool_size, self.frequency_pool_size),
            )
            tokens = pooled.flatten(2).transpose(1, 2)
        else:
            raise ValueError(
                f"Unsupported context feature shape {tuple(feature.shape)}. "
                "Expected [B, C], [B, N, C], or [B, C, H, W]."
            )
        return projector(tokens)

    def _build_context(
        self,
        *,
        task_embedding: torch.Tensor,
        h_tokens: Optional[torch.Tensor],
        prior_global_token: Optional[torch.Tensor],
        q_low: Optional[torch.Tensor] = None,
        q_high: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        context_tokens = [self.task_token_proj(task_embedding).unsqueeze(1)]
        h_token_context = self._prepare_context_from_feature(h_tokens, self.h_token_proj)
        prior_token_context = self._prepare_context_from_feature(prior_global_token, self.prior_token_proj)
        low_tokens = self._prepare_context_from_feature(q_low, self.q_low_proj)
        high_tokens = self._prepare_context_from_feature(q_high, self.q_high_proj)

        if h_token_context is not None:
            context_tokens.append(h_token_context)
        if prior_token_context is not None:
            context_tokens.append(prior_token_context)
        if low_tokens is not None:
            context_tokens.append(low_tokens)
        if high_tokens is not None:
            context_tokens.append(high_tokens)
        return torch.cat(context_tokens, dim=1)

    def _inject_context(
        self,
        x: torch.Tensor,
        context_feature: Optional[torch.Tensor],
        projector: nn.Module,
    ) -> torch.Tensor:
        if context_feature is None:
            return x
        projected = projector(context_feature)
        projected = self._resize_like(projected, x)
        return x + projected

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        task_embedding: torch.Tensor,
        h_tokens: Optional[torch.Tensor] = None,
        prior_context_pyramid: Optional[Sequence[torch.Tensor]] = None,
        prior_global_token: Optional[torch.Tensor] = None,
        q_low: Optional[torch.Tensor] = None,
        q_high: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size = int(x_t.shape[0])
        if t.view(-1).shape[0] != batch_size:
            raise ValueError(f"Expected t to have shape [B], got {tuple(t.shape)} for B={batch_size}.")
        if task_embedding.shape[0] != batch_size:
            raise ValueError(
                f"task_embedding batch mismatch: expected {batch_size}, got {task_embedding.shape[0]}."
            )

        ctx1 = ctx2 = ctx3 = ctx4 = None
        if prior_context_pyramid is not None:
            if len(prior_context_pyramid) != 4:
                raise ValueError(
                    "prior_context_pyramid must contain 4 feature maps in low->high order."
                )
            ctx1, ctx2, ctx3, ctx4 = prior_context_pyramid

        condition = self._build_condition(t, task_embedding)
        context_tokens = self._build_context(
            task_embedding=task_embedding,
            h_tokens=h_tokens,
            prior_global_token=prior_global_token,
            q_low=q_low,
            q_high=q_high,
        )

        x0 = self.init_conv(x_t)
        x0 = self._inject_context(x0, ctx1, self.ctx1_proj)
        d1 = self.down1(x0, condition)

        d2_in = self._inject_context(d1, ctx1, self.ctx1_proj)
        d2 = self.down2(d2_in, condition)
        d2 = self._inject_context(d2, ctx2, self.ctx2_proj)

        d3 = self.down3(d2, condition)
        d3 = self._inject_context(d3, ctx3, self.ctx3_proj)

        d4 = self.down4(d3, condition)
        d4 = self._inject_context(d4, ctx4, self.ctx4_proj)

        mid = self.mid1(d4, condition)
        mid = self.mid_attn(mid, context_tokens)
        mid = self.mid2(mid, condition)

        skip3 = self._inject_context(d3, ctx3, self.ctx3_proj)
        u1 = self.up1(mid, skip3, condition)
        u1 = self._inject_context(u1, ctx3, self.ctx3_proj)

        skip2 = self._inject_context(d2, ctx2, self.ctx2_proj)
        u2 = self.up2(u1, skip2, condition)
        u2 = self._inject_context(u2, ctx2, self.ctx2_proj)

        skip1 = self._inject_context(d1, ctx1, self.ctx1_proj)
        u3 = self.up3(u2, skip1, condition)
        u3 = self._inject_context(u3, ctx1, self.ctx1_proj)
        out = self.final_conv(F.silu(self.final_norm(u3, condition)))
        return out
