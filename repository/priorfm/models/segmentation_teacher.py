"""Frozen segmentation teacher wrappers for anatomy-guided PriorFM training."""

from __future__ import annotations

from collections import OrderedDict
from typing import Mapping, Optional, Sequence

import torch
from torch import nn


def _normalize_target_names(
    *,
    batch_size: int,
    target_modality: Optional[object],
    target_mod_id: Optional[object],
    id_to_modality: Mapping[int, str],
) -> list[Optional[str]]:
    if target_modality is None and target_mod_id is None:
        return [None] * batch_size

    if target_modality is not None:
        if isinstance(target_modality, str):
            return [str(target_modality)] * batch_size
        if isinstance(target_modality, torch.Tensor):
            values = target_modality.detach().cpu().flatten().tolist()
        elif isinstance(target_modality, Sequence):
            values = list(target_modality)
        else:
            values = [target_modality]
        if len(values) == 1 and batch_size > 1:
            values = values * batch_size
        if len(values) != batch_size:
            raise ValueError(
                "target_modality length must match batch size. "
                f"Got len={len(values)} and batch_size={batch_size}."
            )
        return [None if value is None else str(value) for value in values]

    if isinstance(target_mod_id, torch.Tensor):
        values = target_mod_id.detach().cpu().flatten().tolist()
    elif isinstance(target_mod_id, Sequence):
        values = list(target_mod_id)
    else:
        values = [target_mod_id]
    if len(values) == 1 and batch_size > 1:
        values = values * batch_size
    if len(values) != batch_size:
        raise ValueError(
            "target_mod_id length must match batch size. "
            f"Got len={len(values)} and batch_size={batch_size}."
        )

    resolved: list[Optional[str]] = []
    for value in values:
        if value is None:
            resolved.append(None)
            continue
        modality = id_to_modality.get(int(value))
        if modality is None:
            raise ValueError(
                f"Unknown target_mod_id={value!r}. Known ids: {sorted(id_to_modality.keys())}."
            )
        resolved.append(str(modality))
    return resolved


class FrozenSegmentationTeacher(nn.Module):
    """
    Strictly frozen segmentation teacher.

    Important constraint:
      - teacher parameters must never be updated
      - teacher forward must remain differentiable with respect to the input image
      - do not wrap forward in `torch.no_grad()` during anatomy training, otherwise
        anatomy gradients cannot flow back into the generator / flow model
    """

    def __init__(
        self,
        backbone: nn.Module,
        *,
        teacher_name: str = "segmentation_teacher",
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.teacher_name = str(teacher_name)
        self._freeze_backbone()

    def _freeze_backbone(self) -> None:
        """Lock all teacher parameters and keep the backbone in eval mode."""
        self.backbone.eval()
        for param in self.backbone.parameters():
            param.requires_grad = False

    def freeze(self) -> "FrozenSegmentationTeacher":
        """Public helper for explicit re-freezing after checkpoint loading or replacement."""
        self._freeze_backbone()
        return self

    def unfreeze(self) -> "FrozenSegmentationTeacher":
        raise RuntimeError(
            "FrozenSegmentationTeacher does not support unfreeze(). "
            "Use the raw backbone if you need trainable segmentation."
        )

    def train(self, mode: bool = True) -> "FrozenSegmentationTeacher":
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(
        self,
        x: torch.Tensor,
        *,
        target_modality: Optional[object] = None,
        target_mod_id: Optional[object] = None,
    ) -> torch.Tensor:
        if self.backbone.training:
            self.backbone.eval()
        return self.backbone(x)


class SegmentationTeacherRouter(nn.Module):
    """Route generated images through modality-specific frozen teachers."""

    def __init__(
        self,
        *,
        teachers_by_modality: Mapping[str, FrozenSegmentationTeacher],
        id_to_modality: Mapping[int, str],
        default_teacher: Optional[FrozenSegmentationTeacher] = None,
        router_name: str = "segmentation_teacher_router",
    ) -> None:
        super().__init__()
        if not teachers_by_modality and default_teacher is None:
            raise ValueError("SegmentationTeacherRouter requires at least one teacher.")

        ordered_teachers = OrderedDict(
            (str(modality), teacher)
            for modality, teacher in teachers_by_modality.items()
        )
        self.teachers_by_modality = nn.ModuleDict(ordered_teachers)
        self.default_teacher = default_teacher
        self.id_to_modality = {int(mod_id): str(modality) for mod_id, modality in id_to_modality.items()}
        self.router_name = str(router_name)
        self._freeze_all_teachers()

    @property
    def teacher_name(self) -> str:
        return self.router_name

    @property
    def available_modalities(self) -> tuple[str, ...]:
        return tuple(self.teachers_by_modality.keys())

    def _freeze_all_teachers(self) -> None:
        for teacher in self.teachers_by_modality.values():
            teacher.freeze()
        if self.default_teacher is not None:
            self.default_teacher.freeze()

    def freeze(self) -> "SegmentationTeacherRouter":
        self._freeze_all_teachers()
        return self

    def train(self, mode: bool = True) -> "SegmentationTeacherRouter":
        super().train(mode)
        self._freeze_all_teachers()
        return self

    def _resolve_teacher(self, modality: Optional[str]) -> FrozenSegmentationTeacher:
        if modality is not None and modality in self.teachers_by_modality:
            return self.teachers_by_modality[modality]
        if self.default_teacher is not None:
            return self.default_teacher
        if modality is None:
            raise ValueError(
                "SegmentationTeacherRouter requires target modality context because no default "
                "teacher is configured."
            )
        raise ValueError(
            f"No segmentation teacher configured for target modality '{modality}'. "
            f"Available modality-specific teachers: {list(self.teachers_by_modality.keys())}."
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        target_modality: Optional[object] = None,
        target_mod_id: Optional[object] = None,
    ) -> torch.Tensor:
        if x.ndim < 1:
            raise ValueError(f"Expected batched tensor input, got shape {tuple(x.shape)}.")
        batch_size = int(x.shape[0])
        target_names = _normalize_target_names(
            batch_size=batch_size,
            target_modality=target_modality,
            target_mod_id=target_mod_id,
            id_to_modality=self.id_to_modality,
        )

        grouped_indices: "OrderedDict[Optional[str], list[int]]" = OrderedDict()
        for sample_idx, modality in enumerate(target_names):
            grouped_indices.setdefault(modality, []).append(sample_idx)

        output_chunks: list[torch.Tensor] = []
        index_chunks: list[torch.Tensor] = []
        reference_shape: Optional[tuple[int, ...]] = None
        reference_dtype: Optional[torch.dtype] = None
        for modality, sample_indices in grouped_indices.items():
            teacher = self._resolve_teacher(modality)
            index_tensor = torch.as_tensor(sample_indices, device=x.device, dtype=torch.long)
            subset = x.index_select(0, index_tensor)
            logits = teacher(subset)
            current_shape = tuple(logits.shape[1:])
            if reference_shape is None:
                reference_shape = current_shape
                reference_dtype = logits.dtype
            elif current_shape != reference_shape:
                raise ValueError(
                    "All routed teachers must produce the same logit shape. "
                    f"Expected {reference_shape}, got {current_shape} for modality {modality!r}."
                )
            elif reference_dtype is not None and logits.dtype != reference_dtype:
                raise ValueError(
                    "All routed teachers must produce the same dtype. "
                    f"Expected {reference_dtype}, got {logits.dtype} for modality {modality!r}."
                )
            output_chunks.append(logits)
            index_chunks.append(index_tensor)

        if not output_chunks:
            raise RuntimeError("SegmentationTeacherRouter produced no outputs.")

        combined_indices = torch.cat(index_chunks, dim=0)
        combined_outputs = torch.cat(output_chunks, dim=0)
        _, restore_order = torch.sort(combined_indices)
        return combined_outputs.index_select(0, restore_order)


class SegmentationTeacher(FrozenSegmentationTeacher):
    """Backward-compatible alias for earlier PriorFM scaffolding."""

