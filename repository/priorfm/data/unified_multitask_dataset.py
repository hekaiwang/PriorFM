"""Unified multitask 2.5D dataset for PriorFM."""

from __future__ import annotations

import itertools
import json
import math
import random
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset

from .brats25d_dataset import BraTS25DDataset
from .brats_shared_preload import BraTSMultimodalSharedPreloadBackend
from .modality_registry import ModalityRegistry


class UnifiedMultitaskPKLDataset(Dataset):
    """
    Unified multitask wrapper over the shared-preload pickle backend.

    Each sample returns:
      - a fixed global-modality dictionary for collate compatibility
      - an availability mask over the global modality registry
      - one dynamically selected target modality
    """

    def __init__(
        self,
        *,
        pickle_path: str,
        split: str = "train",
        source_modalities: Optional[Sequence[str]] = None,
        target_modalities: Optional[Sequence[str]] = None,
        target_slice_mode: str = "center",
        image_norm: str | dict[str, Any] = "none",
        mask_norm: str | dict[str, Any] = "none",
        norm_scope: str = "global",
        clip_percentiles: Optional[tuple[float, float]] = None,
        norm_eps: float = 1e-6,
        shared_cache_root: Optional[str] = None,
        cache_dtype: str = "float16",
        roi_dilation_iters: int = 3,
        filename_template: str = "{subject_id}_{modality}.nii.gz",
        seg_filename_template: str = "{subject_id}_seg.nii.gz",
        train_target_sampling: str = "random",
        eval_target_sampling: str = "all",
        min_source_modalities: int = 1,
        max_source_modalities: Optional[int] = None,
        train_target_weights: Optional[Mapping[str, float]] = None,
        train_source_count_weights: Optional[
            Mapping[str, float] | Mapping[int, float] | str
        ] = None,
        train_source_count_curriculum: Optional[Mapping[str, Any]] = None,
        train_source_count_weakest_group_boost: float = 2.0,
    ) -> None:
        Dataset.__init__(self)
        BraTS25DDataset._validate_runtime_dependencies()

        self.pickle_path = Path(pickle_path).expanduser().resolve()
        if not self.pickle_path.exists():
            raise FileNotFoundError(f"Unified multitask pickle dataset not found: {self.pickle_path}")

        meta_path = self.pickle_path.with_suffix(".json")
        if not meta_path.exists():
            raise FileNotFoundError(f"Unified multitask dataset metadata json not found: {meta_path}")
        with meta_path.open("r", encoding="utf-8") as handle:
            self.dataset_meta = json.load(handle)

        self.raw_root = Path(self.dataset_meta["source_raw_root"]).expanduser().resolve()
        self.mode = "valid" if str(split).lower() == "val" else str(split).lower()
        self.filename_template = str(filename_template)
        self.seg_filename_template = str(seg_filename_template)
        self.roi_dilation_iters = int(roi_dilation_iters)

        self.local_modalities = [str(mod).lower() for mod in self.dataset_meta["modalities"]]
        self.global_modalities = list(ModalityRegistry.GLOBAL_MODALITIES)
        self.modalities = list(self.global_modalities)
        self.mod_to_id = {
            modality: ModalityRegistry.get_id(modality)
            for modality in self.global_modalities
        }
        self.local_to_global = self._build_local_to_global_map(self.local_modalities)
        self.global_to_local = {
            canonical: local for local, canonical in self.local_to_global.items()
        }
        self.available_modalities = [
            self.local_to_global[local_modality]
            for local_modality in self.local_modalities
        ]

        self.source_mods = self._resolve_requested_modalities(
            source_modalities,
            field_name="source_modalities",
        )
        self.target_mods = self._resolve_requested_modalities(
            target_modalities,
            field_name="target_modalities",
        )
        if not self.source_mods:
            raise ValueError("source_modalities cannot be empty for UnifiedMultitaskPKLDataset.")
        if not self.target_mods:
            raise ValueError("target_modalities cannot be empty for UnifiedMultitaskPKLDataset.")

        self.input_mods = self._deduplicate_preserve_order(self.source_mods + self.target_mods)
        self.task_modalities = list(self.input_mods)
        self.train_target_sampling = str(train_target_sampling).lower()
        self.eval_target_sampling = str(eval_target_sampling).lower()
        self.min_source_modalities = max(1, int(min_source_modalities))
        self.max_source_modalities = (
            None if max_source_modalities is None else max(1, int(max_source_modalities))
        )
        self.target_slice_mode = str(target_slice_mode).lower()
        self.train_target_weights = self._resolve_target_weight_map(train_target_weights)
        (
            self.train_source_count_weight_mode,
            self.train_source_count_weights,
        ) = self._resolve_source_count_weight_config(train_source_count_weights)
        curriculum_cfg = dict(train_source_count_curriculum or {})
        self.train_source_count_curriculum_enabled = bool(curriculum_cfg.get("enabled", False))
        self.curriculum_start_progress = float(curriculum_cfg.get("start_progress", 0.0))
        self.curriculum_end_progress = float(curriculum_cfg.get("end_progress", 0.5))
        self.curriculum_easy_power = float(curriculum_cfg.get("easy_power", 1.0))
        self.train_source_count_weakest_group_boost = max(
            1.0,
            float(train_source_count_weakest_group_boost),
        )
        self._training_progress = 1.0 if not self.train_source_count_curriculum_enabled else 0.0
        self._source_count_validation_feedback: dict[int, float] = {}
        self._source_count_feedback_metric_mode = "max"

        self.backend = BraTSMultimodalSharedPreloadBackend(
            pickle_path=str(self.pickle_path),
            split=self.mode,
            source_modalities=[self.global_to_local[modality] for modality in self.input_mods],
            target_modalities=[self.global_to_local[modality] for modality in self.target_mods],
            target_slice_mode=self.target_slice_mode,
            image_norm=image_norm,
            mask_norm=mask_norm,
            norm_scope=norm_scope,
            clip_percentiles=clip_percentiles,
            norm_eps=norm_eps,
            shared_cache_root=shared_cache_root,
            cache_dtype=cache_dtype,
            roi_dilation_iters=self.roi_dilation_iters,
            filename_template=self.filename_template,
            seg_filename_template=self.seg_filename_template,
        )
        self.target_hw = tuple(int(v) for v in self.backend.target_hw)
        self.crop_size = self.target_hw
        self.slice_radius = int(self.backend.slice_radius)
        self.stack_depth = int(self.backend.channels_per_modality_sample)
        self.target_channels = self.stack_depth if self.target_slice_mode == "stack" else 1
        self.task_available_mask = torch.zeros(ModalityRegistry.NUM_MODALITIES, dtype=torch.float32)
        for modality in self.task_modalities:
            self.task_available_mask[self.mod_to_id[modality]] = 1.0
        self.task_available_count = int(self.task_available_mask.sum().item())

        self.subjects = self._collect_subjects_for_split()
        self.case_to_indices = {subject_id: [] for subject_id in self.subjects}
        self.case_slice_to_backend_idx: dict[str, dict[int, int]] = {
            subject_id: {} for subject_id in self.subjects
        }
        for sample_idx, (case_id, _) in enumerate(self.backend.sample_records):
            self.case_to_indices[case_id].append(sample_idx)
            backend_sample_idx = int(self.backend.sample_records[sample_idx][1])
            self.case_slice_to_backend_idx[case_id][backend_sample_idx] = sample_idx

        self.target_modality = self.target_mods[0]
        self.valid_task_pool = self._build_dynamic_task_pool()
        self.tasks_by_target, self.tasks_by_target_and_count = self._index_task_pool(self.valid_task_pool)
        self._forced_eval_task: Optional[dict[str, object]] = None
        self._task_records = self._build_task_records()

    @staticmethod
    def _deduplicate_preserve_order(values: Sequence[str]) -> list[str]:
        ordered: list[str] = []
        seen: set[str] = set()
        for value in values:
            if value in seen:
                continue
            seen.add(value)
            ordered.append(value)
        return ordered

    def _build_local_to_global_map(self, local_modalities: Sequence[str]) -> dict[str, str]:
        mapping: dict[str, str] = {}
        canonical_seen: dict[str, str] = {}
        for local_modality in local_modalities:
            canonical = ModalityRegistry.canonical_name(local_modality)
            existing_local = canonical_seen.get(canonical)
            if existing_local is not None and existing_local != local_modality:
                raise ValueError(
                    "Multiple dataset-local modalities map to the same global slot: "
                    f"{existing_local!r} and {local_modality!r} -> {canonical!r}."
                )
            canonical_seen[canonical] = local_modality
            mapping[local_modality] = canonical
        return mapping

    def _resolve_target_weight_map(
        self,
        weights: Optional[Mapping[str, float]],
    ) -> dict[str, float]:
        resolved = {modality: 1.0 for modality in getattr(self, "target_mods", [])}
        if not weights:
            return resolved
        for modality, weight in weights.items():
            canonical = ModalityRegistry.canonical_name(str(modality))
            resolved[canonical] = max(0.0, float(weight))
        return resolved

    @staticmethod
    def _resolve_source_count_weight_config(
        weights: Optional[Mapping[str, float] | Mapping[int, float] | str],
    ) -> tuple[str, dict[int, float]]:
        resolved: dict[int, float] = {}
        if not weights:
            return "uniform", resolved
        if isinstance(weights, str):
            normalized = weights.strip().lower()
            if normalized in {"auto", "adaptive", "difficulty", "hard"}:
                return "auto", resolved
            if normalized in {"weakest_group", "weakest_group_bias", "weakest", "feedback"}:
                return "weakest_group", resolved
            if normalized in {"uniform", "none", "off", "disabled"}:
                return "uniform", resolved
            raise ValueError(
                "train_source_count_weights string mode must be one of "
                "{auto, adaptive, difficulty, hard, weakest_group, weakest_group_bias, "
                "weakest, feedback, uniform, none, off, disabled}."
            )
        for raw_key, raw_weight in weights.items():
            resolved[int(raw_key)] = max(0.0, float(raw_weight))
        return "manual", resolved

    @staticmethod
    def _build_auto_source_count_weights(source_counts: Sequence[int]) -> list[float]:
        if not source_counts:
            return []
        max_count = max(int(source_count) for source_count in source_counts)
        max_count = max(1, max_count)
        return [
            float(max_count) / float(max(1, int(source_count)))
            for source_count in source_counts
        ]

    def _resolve_requested_modalities(
        self,
        requested: Optional[Sequence[str]],
        *,
        field_name: str,
    ) -> list[str]:
        if requested is None:
            return list(self.available_modalities)
        if isinstance(requested, (str, bytes)):
            requested = [str(requested)]

        resolved = []
        available = set(self.available_modalities)
        for modality in requested:
            canonical = ModalityRegistry.canonical_name(str(modality).lower())
            if canonical not in available:
                raise ValueError(
                    f"{field_name} contains modality '{modality}' which is not available in "
                    f"the current dataset. available={self.available_modalities}"
                )
            resolved.append(canonical)
        return self._deduplicate_preserve_order(resolved)

    def _normalize_task(self, task: dict[str, object]) -> dict[str, object]:
        raw_sources = task.get("sources")
        raw_target = task.get("target")
        if not isinstance(raw_sources, Sequence) or isinstance(raw_sources, (str, bytes)):
            raise TypeError("task['sources'] must be a non-string sequence of modality names.")
        if raw_target is None:
            raise ValueError("task['target'] is required.")

        target = ModalityRegistry.canonical_name(str(raw_target))
        sources = self._deduplicate_preserve_order(
            [ModalityRegistry.canonical_name(str(modality)) for modality in raw_sources]
        )
        if target not in self.target_mods:
            raise ValueError(
                f"Target modality '{target}' is not allowed. allowed={self.target_mods}"
            )
        if target in sources:
            raise ValueError("task sources must not include the target modality.")
        if not sources:
            raise ValueError("task sources cannot be empty.")

        disallowed_sources = [modality for modality in sources if modality not in self.source_mods]
        if disallowed_sources:
            raise ValueError(
                f"Task sources contain disallowed modalities {disallowed_sources}. "
                f"allowed={self.source_mods}"
            )

        source_count = len(sources)
        if source_count < self.min_source_modalities:
            raise ValueError(
                f"Task has {source_count} sources, smaller than min_source_modalities="
                f"{self.min_source_modalities}."
            )
        if self.max_source_modalities is not None and source_count > self.max_source_modalities:
            raise ValueError(
                f"Task has {source_count} sources, larger than max_source_modalities="
                f"{self.max_source_modalities}."
            )
        return {"sources": sources, "target": target}

    def _build_dynamic_task_pool(self) -> list[dict[str, object]]:
        tasks: list[dict[str, object]] = []
        for target in self.target_mods:
            candidates = [modality for modality in self.source_mods if modality != target]
            if not candidates:
                continue

            max_sources = len(candidates)
            if self.max_source_modalities is not None:
                max_sources = min(max_sources, self.max_source_modalities)
            min_sources = min(self.min_source_modalities, max_sources)
            if min_sources <= 0 or max_sources <= 0:
                continue

            for num_sources in range(min_sources, max_sources + 1):
                for combo in itertools.combinations(candidates, num_sources):
                    tasks.append({"sources": list(combo), "target": target})

        if not tasks:
            raise ValueError(
                "No valid source->target tasks were generated. "
                f"available_modalities={self.available_modalities} "
                f"source_mods={self.source_mods} target_mods={self.target_mods} "
                f"min_source_modalities={self.min_source_modalities} "
                f"max_source_modalities={self.max_source_modalities}"
            )
        return tasks

    @staticmethod
    def _index_task_pool(
        tasks: Sequence[dict[str, object]],
    ) -> tuple[dict[str, list[dict[str, object]]], dict[str, dict[int, list[dict[str, object]]]]]:
        by_target: dict[str, list[dict[str, object]]] = {}
        by_target_and_count: dict[str, dict[int, list[dict[str, object]]]] = {}
        for task in tasks:
            target = str(task["target"])
            source_count = len(task["sources"])
            by_target.setdefault(target, []).append(task)
            by_target_and_count.setdefault(target, {}).setdefault(source_count, []).append(task)
        return by_target, by_target_and_count

    def set_training_epoch(self, epoch: int, total_epochs: Optional[int] = None) -> None:
        if not self.train_source_count_curriculum_enabled:
            self._training_progress = 1.0
            return
        if total_epochs is None or int(total_epochs) <= 1:
            progress = 1.0
        else:
            progress = float(max(0, int(epoch) - 1)) / float(max(1, int(total_epochs) - 1))
        self._training_progress = min(1.0, max(0.0, progress))

    def set_source_count_validation_feedback(
        self,
        group_means: Mapping[str | int, float],
        *,
        metric_mode: str = "max",
    ) -> None:
        available_source_counts = {
            int(len(task["sources"]))
            for task in self.valid_task_pool
        }
        resolved_feedback: dict[int, float] = {}
        for raw_group_name, raw_value in group_means.items():
            if isinstance(raw_group_name, int):
                source_count = int(raw_group_name)
            else:
                text = str(raw_group_name).strip().lower()
                if text.endswith("src"):
                    text = text[:-3]
                if not text:
                    continue
                try:
                    source_count = int(text)
                except ValueError:
                    continue
            if source_count not in available_source_counts:
                continue
            resolved_feedback[source_count] = float(raw_value)
        self._source_count_validation_feedback = resolved_feedback
        normalized_metric_mode = str(metric_mode).strip().lower()
        self._source_count_feedback_metric_mode = (
            "min" if normalized_metric_mode == "min" else "max"
        )

    def get_all_valid_tasks(self) -> list[dict[str, object]]:
        return [
            {"sources": list(task["sources"]), "target": str(task["target"])}
            for task in self.valid_task_pool
        ]

    def set_eval_task(self, task: dict[str, object]) -> None:
        normalized = self._normalize_task(task)
        self._forced_eval_task = normalized
        self.target_modality = str(normalized["target"])

    def clear_eval_task(self) -> None:
        self._forced_eval_task = None
        self.target_modality = self.target_mods[0]

    def _collect_subjects_for_split(self) -> list[str]:
        seen = set()
        ordered = []
        for case_id, _ in self.backend.sample_records:
            if case_id not in seen:
                seen.add(case_id)
                ordered.append(case_id)
        return ordered

    def _build_task_records(self) -> Optional[list[tuple[int, str]]]:
        if self.mode == "train":
            return None
        if self.eval_target_sampling not in {"all", "exhaustive"}:
            return None
        records: list[tuple[int, str]] = []
        for backend_idx in range(len(self.backend)):
            for target_modality in self.target_mods:
                records.append((backend_idx, target_modality))
        return records

    def _resolve_path(self, subj_id: str, modality: str) -> str:
        modality_name = str(modality).lower()
        if modality_name in self.global_to_local:
            modality_name = self.global_to_local[modality_name]
        else:
            try:
                canonical = ModalityRegistry.canonical_name(modality_name)
            except ValueError:
                canonical = modality_name
            modality_name = self.global_to_local.get(canonical, modality_name)
        filename = self.filename_template.format(subject_id=subj_id, modality=modality_name)
        return str(self.raw_root / subj_id / filename)

    def _resolve_seg_path(self, subj_id: str) -> str:
        filename = self.seg_filename_template.format(subject_id=subj_id)
        return str(self.raw_root / subj_id / filename)

    def _split_source_tensor(self, source_tensor: torch.Tensor) -> dict[str, torch.Tensor]:
        if source_tensor.ndim != 3:
            raise ValueError(
                f"Expected source tensor [C, H, W], got {tuple(source_tensor.shape)}."
            )
        inputs_dict: dict[str, torch.Tensor] = {}
        for mod_idx, local_modality in enumerate(self.backend.source_modalities):
            start = mod_idx * self.stack_depth
            end = start + self.stack_depth
            canonical_modality = self.local_to_global[str(local_modality).lower()]
            inputs_dict[canonical_modality] = source_tensor[start:end]
        return inputs_dict

    def _split_target_tensor(self, target_tensor: torch.Tensor) -> dict[str, torch.Tensor]:
        if target_tensor.ndim != 3:
            raise ValueError(
                f"Expected target tensor [C, H, W], got {tuple(target_tensor.shape)}."
            )
        outputs_dict: dict[str, torch.Tensor] = {}
        for mod_idx, local_modality in enumerate(self.backend.target_modalities):
            start = mod_idx * self.target_channels
            end = start + self.target_channels
            canonical_modality = self.local_to_global[str(local_modality).lower()]
            outputs_dict[canonical_modality] = target_tensor[start:end]
        return outputs_dict

    def _sample_target_modality(self, idx: int, forced_target: Optional[str] = None) -> str:
        return self._sample_target_modality_with_rng(idx, forced_target=forced_target, rng=None)

    def _sample_target_modality_with_rng(
        self,
        idx: int,
        *,
        forced_target: Optional[str] = None,
        rng: Optional[random.Random] = None,
    ) -> str:
        if forced_target is not None:
            return forced_target
        chooser = rng if rng is not None else random
        if self.mode == "train" and self.train_target_sampling in {"random", "weighted", "balanced"}:
            weights = [self.train_target_weights.get(modality, 1.0) for modality in self.target_mods]
            if sum(weights) > 0:
                return chooser.choices(self.target_mods, weights=weights, k=1)[0]
            return chooser.choice(self.target_mods)
        return self.target_mods[idx % len(self.target_mods)]

    def _resolve_source_count_sampling_weights(
        self,
        target_modality: str,
    ) -> tuple[list[int], list[float]]:
        grouped = self.tasks_by_target_and_count.get(target_modality, {})
        source_counts = sorted(grouped.keys())
        if not source_counts:
            raise ValueError(f"No source-count groups available for target '{target_modality}'.")

        if self.train_source_count_weight_mode == "auto":
            final_weights = self._build_auto_source_count_weights(source_counts)
        elif self.train_source_count_weight_mode == "weakest_group":
            final_weights = self._build_weakest_group_source_count_weights(source_counts)
        else:
            final_weights = [
                self.train_source_count_weights.get(source_count, 1.0)
                for source_count in source_counts
            ]
        if not self.train_source_count_curriculum_enabled:
            return source_counts, final_weights

        start = float(self.curriculum_start_progress)
        end = float(max(start + 1e-6, self.curriculum_end_progress))
        alpha = (self._training_progress - start) / (end - start)
        alpha = min(1.0, max(0.0, alpha))
        easy_weights = [
            float(source_count) ** float(self.curriculum_easy_power)
            for source_count in source_counts
        ]
        blended = [
            (1.0 - alpha) * easy + alpha * final
            for easy, final in zip(easy_weights, final_weights)
        ]
        return source_counts, blended

    def _build_weakest_group_source_count_weights(
        self,
        source_counts: Sequence[int],
    ) -> list[float]:
        base_weights = self._build_auto_source_count_weights(source_counts)
        if not self._source_count_validation_feedback:
            return base_weights

        candidate_counts = [
            int(source_count)
            for source_count in source_counts
            if int(source_count) in self._source_count_validation_feedback
        ]
        if not candidate_counts:
            return base_weights

        if self._source_count_feedback_metric_mode == "min":
            weakest_count = max(
                candidate_counts,
                key=lambda count: self._source_count_validation_feedback[count],
            )
        else:
            weakest_count = min(
                candidate_counts,
                key=lambda count: self._source_count_validation_feedback[count],
            )

        boosted_weights = list(base_weights)
        max_base_weight = max(boosted_weights) if boosted_weights else 1.0
        boost_floor = max_base_weight * float(self.train_source_count_weakest_group_boost)
        for idx, source_count in enumerate(source_counts):
            if int(source_count) != int(weakest_count):
                continue
            boosted_weights[idx] = max(
                boosted_weights[idx] * float(self.train_source_count_weakest_group_boost),
                boost_floor,
            )
            break
        return boosted_weights

    def _sample_train_task(self, forced_target: Optional[str] = None) -> dict[str, object]:
        return self._sample_train_task_with_rng(forced_target=forced_target, rng=None)

    def _sample_train_task_with_rng(
        self,
        *,
        forced_target: Optional[str] = None,
        rng: Optional[random.Random] = None,
    ) -> dict[str, object]:
        chooser = rng if rng is not None else random
        target_modality = self._sample_target_modality_with_rng(
            0,
            forced_target=forced_target,
            rng=rng,
        )
        source_counts, source_count_weights = self._resolve_source_count_sampling_weights(target_modality)
        if sum(source_count_weights) > 0:
            selected_count = chooser.choices(source_counts, weights=source_count_weights, k=1)[0]
        else:
            selected_count = chooser.choice(source_counts)
        candidates = self.tasks_by_target_and_count[target_modality][selected_count]
        return chooser.choice(candidates)

    def _build_epoch_backend_indices(
        self,
        *,
        num_samples: int,
        rng: random.Random,
    ) -> list[int]:
        dataset_length = len(self.backend)
        if dataset_length <= 0:
            raise ValueError("Cannot sample training records from an empty backend.")

        sampled_indices: list[int] = []
        base_indices = list(range(dataset_length))
        while len(sampled_indices) < int(num_samples):
            shuffled = list(base_indices)
            rng.shuffle(shuffled)
            remaining = int(num_samples) - len(sampled_indices)
            sampled_indices.extend(shuffled[:remaining])
        return sampled_indices

    def build_epoch_index_batches(
        self,
        *,
        num_samples: int,
        batch_size: int,
        seed: int,
        epoch: int,
        drop_last: bool = True,
        homogeneous_task_groups: bool = True,
    ) -> list[list[tuple[int, str, tuple[str, ...]]]]:
        if self.mode != "train":
            raise ValueError("build_epoch_index_batches is only available for the training split.")

        batch_size = max(1, int(batch_size))
        requested_samples = max(1, int(num_samples))
        if drop_last:
            requested_samples = (requested_samples // batch_size) * batch_size
            if requested_samples <= 0:
                raise ValueError(
                    f"Requested num_samples={num_samples} is smaller than batch_size={batch_size}."
                )

        rng = random.Random(int(seed) + int(epoch))
        backend_indices = self._build_epoch_backend_indices(num_samples=requested_samples, rng=rng)
        total_batches = (
            requested_samples // batch_size
            if drop_last
            else int(math.ceil(float(requested_samples) / float(batch_size)))
        )

        batches: list[list[tuple[int, str, tuple[str, ...]]]] = []
        for batch_idx in range(total_batches):
            start = batch_idx * batch_size
            stop = min(start + batch_size, requested_samples)
            batch_backend_indices = backend_indices[start:stop]
            if len(batch_backend_indices) < batch_size and drop_last:
                break

            sampled_task_group: Optional[list[dict[str, object]]] = None
            if homogeneous_task_groups:
                sampled_task = self._sample_train_task_with_rng(rng=rng)
                sampled_target = str(sampled_task["target"])
                sampled_source_count = len(sampled_task["sources"])
                sampled_task_group = self.tasks_by_target_and_count[sampled_target][sampled_source_count]

            batch_records: list[tuple[int, str, tuple[str, ...]]] = []
            for backend_idx in batch_backend_indices:
                if sampled_task_group is None:
                    task = self._sample_train_task_with_rng(rng=rng)
                else:
                    task = rng.choice(sampled_task_group)
                batch_records.append(
                    (
                        int(backend_idx),
                        str(task["target"]),
                        tuple(str(modality) for modality in task["sources"]),
                    )
                )
            batches.append(batch_records)
        return batches

    def _select_source_modalities(self, target_modality: str) -> list[str]:
        candidates = [modality for modality in self.source_mods if modality != target_modality]
        if not candidates:
            raise ValueError(
                f"No source modalities remain after excluding target '{target_modality}'."
            )

        max_sources = len(candidates)
        if self.max_source_modalities is not None:
            max_sources = min(max_sources, self.max_source_modalities)
        min_sources = min(self.min_source_modalities, max_sources)

        if self.mode == "train" and max_sources > min_sources:
            chosen_count = random.randint(min_sources, max_sources)
            selected = random.sample(candidates, chosen_count)
            selected.sort(key=candidates.index)
            return selected

        return candidates[:max_sources]

    def _build_inputs_and_mask(
        self,
        *,
        source_stacks: dict[str, torch.Tensor],
        selected_sources: Sequence[str],
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        if not source_stacks:
            raise ValueError("source_stacks cannot be empty.")

        template = next(iter(source_stacks.values()))
        selected_set = set(selected_sources)
        inputs_dict: dict[str, torch.Tensor] = {}
        avail_mask = torch.zeros(ModalityRegistry.NUM_MODALITIES, dtype=torch.float32)

        for modality in self.global_modalities:
            mod_id = self.mod_to_id[modality]
            if modality in selected_set:
                inputs_dict[modality.upper()] = source_stacks[modality]
                avail_mask[mod_id] = 1.0
            else:
                inputs_dict[modality.upper()] = torch.zeros_like(template)
        return inputs_dict, avail_mask

    def _build_sample(
        self,
        backend_idx: int,
        *,
        forced_task: Optional[dict[str, object]] = None,
        forced_target: Optional[str] = None,
    ) -> dict[str, object]:
        backend_sample = self.backend[int(backend_idx)]
        case_id = str(backend_sample["case_id"])
        center_idx = int(backend_sample["slice_idx"])
        source_stacks = self._split_source_tensor(backend_sample["masks"])
        target_slices = self._split_target_tensor(backend_sample["images"])

        if forced_task is not None:
            task = self._normalize_task(forced_task)
            target_modality = str(task["target"])
            selected_sources = list(task["sources"])
        elif self.mode == "train":
            task = self._sample_train_task(forced_target=forced_target)
            target_modality = str(task["target"])
            selected_sources = list(task["sources"])
        else:
            target_modality = self._sample_target_modality(backend_idx, forced_target=forced_target)
            selected_sources = self._select_source_modalities(target_modality)

        if target_modality not in target_slices:
            raise KeyError(f"Target modality '{target_modality}' is not available in backend sample.")

        inputs_dict, avail_mask = self._build_inputs_and_mask(
            source_stacks=source_stacks,
            selected_sources=selected_sources,
        )
        source_count = len(selected_sources)
        target_modality_id = self.mod_to_id[target_modality]
        task_available_mask = self.task_available_mask.clone()
        task_max_source_count = max(
            1,
            self.task_available_count - int(task_available_mask[target_modality_id].item() > 0.5),
        )
        task_group_id = int(target_modality_id * (ModalityRegistry.NUM_MODALITIES + 1) + source_count)
        source_modalities_text = "+".join(selected_sources)
        available_modalities_text = "+".join(self.task_modalities)
        dataset_available_modalities_text = "+".join(self.available_modalities)
        slice_count = int(len(self.case_to_indices.get(case_id, ())))
        if slice_count <= 1:
            z_relative = 0.5
        else:
            z_relative = float((center_idx + 0.5) / float(slice_count))
        return {
            "inputs": inputs_dict,
            "avail_mask": avail_mask,
            "source_mask": avail_mask.clone(),
            "source_count": source_count,
            "task_available_mask": task_available_mask,
            "task_available_count": self.task_available_count,
            "task_max_source_count": task_max_source_count,
            "task_group_id": task_group_id,
            "target": target_slices[target_modality],
            "target_modality_id": target_modality_id,
            "seg_mask": backend_sample["seg"].long(),
            "roi_mask": backend_sample["roi"].float(),
            "meta": {
                "subject_id": case_id,
                "slice_idx": center_idx,
                "slice_count": slice_count,
                "z_relative": z_relative,
                "source_modalities_text": source_modalities_text,
                "available_modalities_text": available_modalities_text,
                "dataset_available_modalities_text": dataset_available_modalities_text,
                "target_modality": target_modality,
                "task_group_name": f"{target_modality}_src{source_count}",
                "task_available_count": self.task_available_count,
                "task_max_source_count": task_max_source_count,
                "mode": self.mode,
                "storage": "shared_preload",
                "task_family": "unified_multitask",
            },
        }

    def load_subject_case(self, subj_id: str) -> dict[str, object]:
        if subj_id not in self.case_to_indices:
            raise KeyError(f"Subject '{subj_id}' not found in split '{self.mode}'.")

        info = self.backend.case_infos[subj_id]
        bbox = (
            (int(info["h"][0]), int(info["h"][1])),
            (int(info["w"][0]), int(info["w"][1])),
            (int(info["d"][0]), int(info["d"][1])),
        )
        target_local_modality = self.global_to_local[self.target_mods[0]]
        path = self._resolve_path(subj_id, target_local_modality)
        nifti = nib.load(path)
        affine = np.asarray(nifti.affine, dtype=np.float32)
        header = nifti.header.copy()
        original_shape = tuple(int(v) for v in nifti.shape[:3])
        cropped_modalities = self.backend.load_case_modalities(subj_id)
        volumes = {
            modality: cropped_modalities[
                self.backend.modality_to_index[self.global_to_local[modality]]
            ].astype(
                np.float32,
                copy=False,
            )
            for modality in self.input_mods
        }
        seg_volume = self.backend.load_case_segmentation(subj_id)
        return {
            "subject_id": subj_id,
            "volumes": volumes,
            "seg_volume": seg_volume,
            "affine": affine,
            "header": header,
            "original_shape": original_shape,
            "shape": original_shape,
            "bbox": bbox,
            "model_hw": self.target_hw,
            "cropped_shape": tuple(int(v) for v in seg_volume.shape),
        }

    def build_slice_sample(
        self,
        subj_id: str,
        slice_idx: int,
    ) -> dict[str, object]:
        if subj_id not in self.case_to_indices:
            raise KeyError(f"Subject '{subj_id}' not found in split '{self.mode}'.")

        case = self.load_subject_case(subj_id)
        cropped_depth = int(case["cropped_shape"][2])
        if not 0 <= int(slice_idx) < cropped_depth:
            raise IndexError(f"slice_idx must be in [0, {cropped_depth - 1}], got {slice_idx}.")

        backend_idx = self.case_slice_to_backend_idx[subj_id].get(int(slice_idx))
        if backend_idx is None:
            raise KeyError(
                f"Slice {slice_idx} for subject '{subj_id}' is not available in split '{self.mode}'."
            )

        sample = self._build_sample(
            int(backend_idx),
            forced_task=self._forced_eval_task,
            forced_target=None if self._forced_eval_task is not None else self.target_modality,
        )
        sample["meta"]["bbox"] = case["bbox"]
        sample["meta"]["original_shape"] = case["shape"]
        return sample

    def __len__(self) -> int:
        if self._forced_eval_task is not None:
            return len(self.backend)
        if self._task_records is not None:
            return len(self._task_records)
        return len(self.backend)

    def __getitem__(self, idx: int) -> dict[str, object]:
        if isinstance(idx, tuple) and self.mode == "train":
            if len(idx) != 3:
                raise ValueError(
                    "Expected training tuple index as (backend_idx, target_modality, selected_sources)."
                )
            backend_idx, target_modality, selected_sources = idx
            return self._build_sample(
                int(backend_idx),
                forced_task={
                    "target": str(target_modality),
                    "sources": [str(modality) for modality in selected_sources],
                },
            )
        if self.mode == "train":
            return self._build_sample(int(idx))
        if self._forced_eval_task is not None:
            backend_idx = int(idx) % len(self.backend)
            return self._build_sample(
                backend_idx,
                forced_task=self._forced_eval_task,
            )
        if self._task_records is not None:
            backend_idx, target_modality = self._task_records[int(idx)]
            return self._build_sample(backend_idx, forced_target=target_modality)
        return self._build_sample(int(idx))
