"""Task-aware multimodal fusion encoder for PriorFM."""

from __future__ import annotations

from dataclasses import dataclass

from typing import Mapping, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .task_conditioning import (
    TaskConditionEncoder,
    TaskConditioningOutput,
    TaskConditionedResBlock,
    ensure_target_ids,
)


class ResBlock(nn.Module):
    """Residual block with instance normalization for medical image inputs."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.norm1 = nn.InstanceNorm2d(out_channels, affine=True)
        self.act = nn.SiLU()
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.norm2 = nn.InstanceNorm2d(out_channels, affine=True)

        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.InstanceNorm2d(out_channels, affine=True),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        out = out + residual
        return self.act(out)


class SharedEncoder(nn.Module):
    """Shared 4-level convolutional encoder returning a feature pyramid."""

    def __init__(self, in_channels: int = 3, base_dim: int = 64) -> None:
        super().__init__()
        self.init_conv = nn.Sequential(
            nn.Conv2d(in_channels, base_dim, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(base_dim, affine=True),
            nn.SiLU(),
        )
        self.level1 = nn.Sequential(
            ResBlock(base_dim, base_dim),
            ResBlock(base_dim, base_dim),
        )
        self.level2 = nn.Sequential(
            ResBlock(base_dim, base_dim * 2, stride=2),
            ResBlock(base_dim * 2, base_dim * 2),
        )
        self.level3 = nn.Sequential(
            ResBlock(base_dim * 2, base_dim * 4, stride=2),
            ResBlock(base_dim * 4, base_dim * 4),
        )
        self.level4 = nn.Sequential(
            ResBlock(base_dim * 4, base_dim * 8, stride=2),
            ResBlock(base_dim * 8, base_dim * 8),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x0 = self.init_conv(x)
        f1 = self.level1(x0)
        f2 = self.level2(f1)
        f3 = self.level3(f2)
        f4 = self.level4(f3)
        return f1, f2, f3, f4


class _FusionLevel(nn.Module):
    """One set-attention fusion stage for a specific pyramid resolution."""

    def __init__(
        self,
        *,
        dim: int,
        num_modalities: int,
        condition_dim: int,
        num_heads: int = 4,
        gate_hidden_ratio: float = 0.5,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_modalities = int(num_modalities)
        hidden_dim = max(16, int(round(self.dim * float(gate_hidden_ratio))))
        attn_heads = max(1, min(int(num_heads), self.dim))
        while self.dim % attn_heads != 0 and attn_heads > 1:
            attn_heads -= 1

        self.mod_embedding = nn.Embedding(self.num_modalities, self.dim)
        self.task_projection = nn.Linear(condition_dim, self.dim)
        self.token_norm = nn.LayerNorm(self.dim)
        self.token_attn = nn.MultiheadAttention(
            self.dim,
            attn_heads,
            batch_first=True,
        )
        self.gate = nn.Sequential(
            nn.Linear(self.dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.token_to_feature = nn.Linear(self.dim, self.dim)
        self.refine = TaskConditionedResBlock(
            self.dim,
            self.dim,
            condition_dim,
        )

    def forward(
        self,
        *,
        level_features: list[torch.Tensor],
        ordered_modality_ids: Sequence[int],
        level_mask: torch.Tensor,
        task_embedding: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = int(level_features[0].shape[0])
        device = level_features[0].device

        token_list = []
        feature_list = []
        for feature, mod_id in zip(level_features, ordered_modality_ids):
            modality_ids = torch.full((batch_size,), int(mod_id), dtype=torch.long, device=device)
            mod_embedding = self.mod_embedding(modality_ids)
            enriched_feature = feature + mod_embedding.unsqueeze(-1).unsqueeze(-1)
            feature_list.append(enriched_feature)
            token = F.adaptive_avg_pool2d(enriched_feature, output_size=1).flatten(1)
            token_list.append(token)

        tokens = torch.stack(token_list, dim=1)
        task_token = self.task_projection(task_embedding).unsqueeze(1)
        tokens = tokens + task_token
        normalized_tokens = self.token_norm(tokens)
        attn_out, _ = self.token_attn(
            normalized_tokens,
            normalized_tokens,
            normalized_tokens,
            key_padding_mask=level_mask <= 0,
            need_weights=False,
        )
        tokens = tokens + attn_out

        repeated_task = task_token.expand(-1, tokens.shape[1], -1)
        logits = self.gate(torch.cat([tokens, repeated_task], dim=-1)).squeeze(-1)
        safe_mask = level_mask
        missing_all = safe_mask.sum(dim=1, keepdim=True) <= 0
        if torch.any(missing_all):
            safe_mask = torch.where(missing_all, torch.ones_like(safe_mask), safe_mask)

        masked_logits = logits.masked_fill(safe_mask <= 0, torch.finfo(logits.dtype).min)
        weights = F.softmax(masked_logits, dim=1) * safe_mask
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)

        fused = torch.zeros_like(feature_list[0])
        for idx, feature in enumerate(feature_list):
            fused = fused + feature * weights[:, idx].view(batch_size, 1, 1, 1)

        summary_token = torch.sum(tokens * weights.unsqueeze(-1), dim=1)
        fused = fused + self.token_to_feature(summary_token).unsqueeze(-1).unsqueeze(-1)
        fused = self.refine(fused, task_embedding)
        return fused, weights, summary_token


class SetConditionedFusionModule(nn.Module):
    """Task-aware set fusion over a multi-level feature pyramid."""

    def __init__(
        self,
        *,
        num_modalities: int = 4,
        base_dim: int = 64,
        condition_dim: int = 512,
        num_heads: int = 4,
        gate_hidden_ratio: float = 0.5,
    ) -> None:
        super().__init__()
        self.num_modalities = int(num_modalities)
        self.level_dims = [base_dim, base_dim * 2, base_dim * 4, base_dim * 8]
        self.levels = nn.ModuleList(
            _FusionLevel(
                dim=dim,
                num_modalities=self.num_modalities,
                condition_dim=condition_dim,
                num_heads=num_heads,
                gate_hidden_ratio=gate_hidden_ratio,
            )
            for dim in self.level_dims
        )

    def _resolve_level_mask(
        self,
        avail_mask: Optional[torch.Tensor],
        *,
        ordered_modality_ids: Sequence[int],
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        num_present = len(ordered_modality_ids)
        if avail_mask is None:
            return torch.ones(batch_size, num_present, dtype=torch.float32, device=device)

        mask = avail_mask.to(device=device, dtype=torch.float32)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        if mask.shape[0] == 1 and batch_size > 1:
            mask = mask.expand(batch_size, -1)
        if mask.shape[0] != batch_size:
            raise ValueError(
                f"avail_mask batch mismatch: expected {batch_size}, got {mask.shape[0]}."
            )

        if mask.shape[1] == num_present:
            return mask
        if mask.shape[1] == self.num_modalities:
            indices = torch.as_tensor(ordered_modality_ids, device=device, dtype=torch.long)
            return mask.index_select(dim=1, index=indices)
        raise ValueError(
            "avail_mask width must match either the number of provided modalities "
            f"({num_present}) or the global modality vocabulary size ({self.num_modalities})."
        )

    def forward(
        self,
        mod_features_dict: Mapping[int, Sequence[torch.Tensor]],
        *,
        task_embedding: torch.Tensor,
        avail_mask: Optional[torch.Tensor] = None,
        ordered_modality_ids: Optional[Sequence[int]] = None,
        return_weights: bool = False,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]] | tuple[torch.Tensor, ...]:
        if not mod_features_dict:
            raise ValueError("mod_features_dict cannot be empty.")

        modality_ids = tuple(
            ordered_modality_ids if ordered_modality_ids is not None else list(mod_features_dict.keys())
        )
        first_feats = mod_features_dict[modality_ids[0]]
        batch_size = int(first_feats[0].shape[0])
        device = first_feats[0].device
        level_mask = self._resolve_level_mask(
            avail_mask,
            ordered_modality_ids=modality_ids,
            batch_size=batch_size,
            device=device,
        )

        fused_pyramid = []
        fusion_weights = []
        summary_tokens = []
        for level_idx, level_module in enumerate(self.levels):
            level_features = [mod_features_dict[mod_id][level_idx] for mod_id in modality_ids]
            fused, weights, summary = level_module(
                level_features=level_features,
                ordered_modality_ids=modality_ids,
                level_mask=level_mask,
                task_embedding=task_embedding,
            )
            fused_pyramid.append(fused)
            fusion_weights.append(weights)
            summary_tokens.append(summary)

        fused_tuple = tuple(fused_pyramid)
        weight_tuple = tuple(fusion_weights)
        token_tuple = tuple(summary_tokens)
        if return_weights:
            return fused_tuple, weight_tuple, token_tuple
        return fused_tuple


@dataclass(slots=True)
class FusionEncoderOutput:
    fused_pyramid: tuple[torch.Tensor, ...]
    fused_tokens: torch.Tensor
    task_condition: TaskConditioningOutput
    level_tokens: tuple[torch.Tensor, ...]
    modality_features: dict[int, tuple[torch.Tensor, ...]]
    modality_names: tuple[str, ...]
    modality_ids: tuple[int, ...]
    fusion_weights: tuple[torch.Tensor, ...]


class FusionEncoder(nn.Module):
    """Shared encoder, task encoder, and set-attention fusion module."""

    DEFAULT_MODALITY_TO_ID = {
        "T1": 0,
        "T2": 1,
        "FLAIR": 2,
        "T1CE": 3,
    }

    def __init__(
        self,
        *,
        in_channels: int = 3,
        base_dim: int = 64,
        num_modalities: int = 4,
        task_embed_dim: Optional[int] = None,
        modality_to_id: Optional[Mapping[str, int]] = None,
        fusion_num_heads: int = 4,
        fusion_gate_hidden_ratio: float = 0.5,
    ) -> None:
        super().__init__()
        self.modality_to_id = dict(self.DEFAULT_MODALITY_TO_ID)
        if modality_to_id is not None:
            self.modality_to_id.update({str(k).upper(): int(v) for k, v in modality_to_id.items()})

        self.num_modalities = int(num_modalities)
        self.base_dim = int(base_dim)
        self.task_embed_dim = int(task_embed_dim or (self.base_dim * 8))
        self.shared_encoder = SharedEncoder(in_channels=in_channels, base_dim=self.base_dim)
        self.task_encoder = TaskConditionEncoder(
            num_modalities=self.num_modalities,
            embed_dim=self.task_embed_dim,
        )
        self.fusion = SetConditionedFusionModule(
            num_modalities=self.num_modalities,
            base_dim=self.base_dim,
            condition_dim=self.task_embed_dim,
            num_heads=fusion_num_heads,
            gate_hidden_ratio=fusion_gate_hidden_ratio,
        )
        self.global_token_proj = nn.Linear(
            self.task_embed_dim + sum([self.base_dim, self.base_dim * 2, self.base_dim * 4, self.base_dim * 8]),
            self.task_embed_dim,
        )

    @staticmethod
    def _normalize_modality_name(modality: str) -> str:
        return str(modality).replace("-", "").replace("_", "").upper()

    def _resolve_modality_id(self, modality: str) -> int:
        normalized = self._normalize_modality_name(modality)
        if normalized not in self.modality_to_id:
            raise KeyError(
                f"Unknown modality '{modality}'. Known modalities: {sorted(self.modality_to_id)}"
            )
        return int(self.modality_to_id[normalized])

    @staticmethod
    def _prepare_avail_mask(
        avail_mask: Optional[torch.Tensor],
        *,
        batch_size: int,
        num_modalities: int,
        device: torch.device,
    ) -> torch.Tensor:
        if avail_mask is None:
            return torch.ones(batch_size, num_modalities, dtype=torch.float32, device=device)
        mask = avail_mask.to(device=device, dtype=torch.float32)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        if mask.shape[0] == 1 and batch_size > 1:
            mask = mask.expand(batch_size, -1)
        if mask.shape[0] != batch_size:
            raise ValueError(
                f"avail_mask batch mismatch: expected {batch_size}, got {mask.shape[0]}."
            )
        if mask.shape[1] != num_modalities:
            raise ValueError(
                f"avail_mask width mismatch: expected {num_modalities}, got {mask.shape[1]}."
            )
        return mask

    def _infer_mask_from_sources(
        self,
        source_modalities: Mapping[str, torch.Tensor],
        *,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        mask = torch.zeros(batch_size, self.num_modalities, dtype=torch.float32, device=device)
        for modality_name in source_modalities:
            mod_id = self._resolve_modality_id(modality_name)
            mask[:, mod_id] = 1.0
        return mask

    @staticmethod
    def _prepare_optional_global_mask(
        mask: Optional[torch.Tensor],
        *,
        batch_size: int,
        num_modalities: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        if mask is None:
            return None
        prepared = mask.to(device=device, dtype=torch.float32)
        if prepared.ndim == 1:
            prepared = prepared.unsqueeze(0)
        if prepared.shape[0] == 1 and batch_size > 1:
            prepared = prepared.expand(batch_size, -1)
        if prepared.shape[0] != batch_size:
            raise ValueError(
                f"mask batch mismatch: expected {batch_size}, got {prepared.shape[0]}."
            )
        if prepared.shape[1] != num_modalities:
            raise ValueError(
                f"mask width mismatch: expected {num_modalities}, got {prepared.shape[1]}."
            )
        return prepared.clamp(0.0, 1.0)

    def _expand_local_avail_mask(
        self,
        avail_mask: torch.Tensor,
        *,
        source_modalities: Mapping[str, torch.Tensor],
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        mask = avail_mask.to(device=device, dtype=torch.float32)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        if mask.shape[0] == 1 and batch_size > 1:
            mask = mask.expand(batch_size, -1)
        if mask.shape[0] != batch_size:
            raise ValueError(
                f"avail_mask batch mismatch: expected {batch_size}, got {mask.shape[0]}."
            )
        if mask.shape[1] == self.num_modalities:
            return mask
        if mask.shape[1] != len(source_modalities):
            raise ValueError(
                f"Local avail_mask width must match len(source_modalities)={len(source_modalities)} "
                f"or global num_modalities={self.num_modalities}, got {mask.shape[1]}."
            )
        expanded = torch.zeros(batch_size, self.num_modalities, dtype=torch.float32, device=device)
        for local_idx, modality_name in enumerate(source_modalities.keys()):
            mod_id = self._resolve_modality_id(modality_name)
            expanded[:, mod_id] = mask[:, local_idx]
        return expanded

    def forward(
        self,
        source_modalities: Mapping[str, torch.Tensor],
        avail_mask: Optional[torch.Tensor] = None,
        task_available_mask: Optional[torch.Tensor] = None,
        target_mod_id: int | torch.Tensor | None = None,
    ) -> FusionEncoderOutput:
        if not source_modalities:
            raise ValueError("source_modalities cannot be empty.")

        modality_features: dict[int, tuple[torch.Tensor, ...]] = {}
        modality_names = []
        modality_ids = []
        first_tensor = next(iter(source_modalities.values()))
        batch_size = int(first_tensor.shape[0])
        device = first_tensor.device
        normalized_mask = None
        if avail_mask is not None:
            normalized_mask = self._expand_local_avail_mask(
                avail_mask,
                source_modalities=source_modalities,
                batch_size=batch_size,
                device=device,
            )
        prepared_mask = self._prepare_avail_mask(
            normalized_mask if normalized_mask is not None else self._infer_mask_from_sources(
                source_modalities,
                batch_size=batch_size,
                device=device,
            ),
            batch_size=batch_size,
            num_modalities=self.num_modalities,
            device=device,
        )
        target_ids = ensure_target_ids(
            0 if target_mod_id is None else target_mod_id,
            batch_size=batch_size,
            device=device,
        )
        prepared_task_available_mask = self._prepare_optional_global_mask(
            task_available_mask,
            batch_size=batch_size,
            num_modalities=self.num_modalities,
            device=device,
        )
        if prepared_task_available_mask is None:
            prepared_task_available_mask = prepared_mask.clone()
        prepared_task_available_mask = torch.maximum(prepared_task_available_mask, prepared_mask)
        prepared_task_available_mask = prepared_task_available_mask.clone()
        prepared_task_available_mask.scatter_(1, target_ids.unsqueeze(1), 1.0)
        task_condition = self.task_encoder(
            avail_mask=prepared_mask,
            target_mod_id=target_ids,
            task_available_mask=prepared_task_available_mask,
        )

        for modality_name, tensor in source_modalities.items():
            mod_id = self._resolve_modality_id(modality_name)
            if torch.all(prepared_mask[:, mod_id] <= 0):
                continue
            if mod_id in modality_features:
                raise ValueError(f"Duplicate modality id detected for '{modality_name}'.")
            modality_features[mod_id] = self.shared_encoder(tensor)
            modality_names.append(self._normalize_modality_name(modality_name))
            modality_ids.append(mod_id)

        if not modality_features:
            raise ValueError("All source modalities were masked out by avail_mask.")

        fused_pyramid, fusion_weights, level_tokens = self.fusion(
            modality_features,
            task_embedding=task_condition.task_embedding,
            avail_mask=prepared_mask,
            ordered_modality_ids=modality_ids,
            return_weights=True,
        )
        fused_tokens = self.global_token_proj(
            torch.cat([task_condition.task_embedding, *level_tokens], dim=1)
        )
        return FusionEncoderOutput(
            fused_pyramid=fused_pyramid,
            fused_tokens=fused_tokens,
            task_condition=task_condition,
            level_tokens=level_tokens,
            modality_features=modality_features,
            modality_names=tuple(modality_names),
            modality_ids=tuple(modality_ids),
            fusion_weights=fusion_weights,
        )
