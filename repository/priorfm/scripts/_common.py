"""Shared runtime helpers for PriorFM train/export/evaluation scripts."""

from __future__ import annotations

import json
import math
import os
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence

import numpy as np
import torch
import yaml
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import BatchSampler, DataLoader, Sampler, Subset

from ..data.brats25d_dataset import BraTS25DDataset, BraTS25DMultimodalPKLDataset
from ..data.modality_registry import ModalityRegistry
from ..data.unified_multitask_dataset import UnifiedMultitaskPKLDataset
from ..inference.ode_sampler import PriorFMODESampler, PriorFMSamplingOutput
from ..models.flow_unet import FlowUNet
from ..models.frequency_adapter import FrequencyAdapter
from ..models.fusion_encoder import FusionEncoder
from ..models.prior_generator import CoarsePriorGenerator
from ..models.segmentation_teacher import (
    FrozenSegmentationTeacher,
    SegmentationTeacherRouter,
)
from ..trainers import StageDFullTrainer

try:
    from monai.networks.nets import UNet as MonaiUNet
except Exception:  # pragma: no cover - depends on runtime environment
    MonaiUNet = None

if TYPE_CHECKING:  # pragma: no cover - import only for typing
    from matplotlib.figure import Figure
else:
    Figure = Any


DEFAULT_MODALITY_TO_ID = ModalityRegistry.build_mapping(
    include_aliases=True,
    normalized=True,
)
VISUALIZATION_Z_CENTER_WIDTH = 0.20
VISUALIZATION_Z_CENTER_WEIGHT = 1.5
CURRENT_WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_CONFIG_PATH_KEYS = {
    "train_subject_list",
    "val_subject_list",
    "test_subject_list",
    "subject_list",
}
RUNTIME_CONFIG_PATH_SUFFIXES = ("_path", "_dir", "_root", "_file")


def normalize_modality_name(modality: str) -> str:
    return ModalityRegistry.normalize_name(modality)


@dataclass(slots=True)
class PriorFMComponents:
    fusion_encoder: FusionEncoder
    prior_generator: CoarsePriorGenerator
    frequency_adapter: Optional[FrequencyAdapter]
    flow_unet: FlowUNet
    seg_teacher: Optional[torch.nn.Module]
    modality_to_id: dict[str, int]


def _is_runtime_path_key(key: Any) -> bool:
    if key is None:
        return False
    normalized = str(key).strip().lower()
    return normalized in RUNTIME_CONFIG_PATH_KEYS or normalized.endswith(
        RUNTIME_CONFIG_PATH_SUFFIXES
    )


def _rewrite_path_to_current_workspace(path_value: str) -> str:
    raw_value = str(path_value).strip()
    if not raw_value:
        return path_value

    expanded = Path(raw_value).expanduser()
    if expanded.is_absolute():
        if expanded.exists():
            return str(expanded.resolve())

        parts = expanded.parts
        workspace_name = CURRENT_WORKSPACE_ROOT.name
        if workspace_name in parts:
            anchor_idx = parts.index(workspace_name)
            candidate = CURRENT_WORKSPACE_ROOT.joinpath(*parts[anchor_idx + 1 :])
            return str(candidate.resolve()) if candidate.exists() else str(candidate)
        return str(expanded)

    candidate = CURRENT_WORKSPACE_ROOT / expanded
    return str(candidate.resolve()) if candidate.exists() else str(candidate)


def _normalize_runtime_config_paths(value: Any, *, key: Any = None) -> Any:
    if isinstance(value, Mapping):
        return {
            sub_key: _normalize_runtime_config_paths(sub_value, key=sub_key)
            for sub_key, sub_value in value.items()
        }
    if isinstance(value, list):
        return [_normalize_runtime_config_paths(item, key=key) for item in value]
    if isinstance(value, tuple):
        return tuple(_normalize_runtime_config_paths(item, key=key) for item in value)
    if isinstance(value, str) and _is_runtime_path_key(key):
        return _rewrite_path_to_current_workspace(value)
    return value


def load_yaml_config(
    config_path: str | os.PathLike[str],
    *,
    normalize_paths: bool = False,
) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Expected YAML dict at {config_path}, got {type(config)!r}.")
    if normalize_paths:
        config = _normalize_runtime_config_paths(config)
    return config


def save_json(data: Mapping[str, Any], path: str | os.PathLike[str]) -> None:
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    with path_obj.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_run_dir(
    config: Mapping[str, Any],
    *,
    config_path: str | os.PathLike[str],
    run_name: Optional[str] = None,
    output_dir: Optional[str | os.PathLike[str]] = None,
) -> Path:
    config_path_obj = Path(config_path).expanduser().resolve()
    if output_dir is not None:
        run_dir = Path(output_dir).expanduser().resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    train_args = dict(config.get("train_args", {}))
    project_args = dict(config.get("project_args", {}))
    config_stem = Path(config_path).stem
    experiment_name = str(
        run_name
        or project_args.get("experiment_name")
        or config_stem
    )
    checkpoint_dir = Path(str(train_args.get("checkpoint_dir", "checkpoints"))).expanduser()
    checkpoint_dir = checkpoint_dir.resolve()
    if checkpoint_dir.name == experiment_name:
        run_dir = checkpoint_dir
    else:
        run_dir = checkpoint_dir / experiment_name
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
    except PermissionError:
        # Older snapshots may embed an absolute checkpoint_dir from another machine.
        # When that path is not writable, reuse the directory that already contains
        # the current config snapshot if it matches the expected run name.
        fallback_run_dir = config_path_obj.parent
        if fallback_run_dir.name != experiment_name:
            raise
        fallback_run_dir.mkdir(parents=True, exist_ok=True)
        return fallback_run_dir
    return run_dir


def resolve_weights_dir(
    run_dir: Path,
    *,
    create: bool = False,
) -> Path:
    weights_dir = run_dir / "weights"
    if create:
        weights_dir.mkdir(parents=True, exist_ok=True)
    return weights_dir


def resolve_checkpoint_in_run_dir(
    run_dir: Path,
    filename: str,
    *,
    create_parent: bool = False,
) -> Path:
    filename = Path(filename).name
    weights_path = resolve_weights_dir(run_dir, create=create_parent) / filename
    legacy_path = run_dir / filename
    if weights_path.exists():
        return weights_path
    if legacy_path.exists():
        return legacy_path
    return weights_path


def copy_config_snapshot(
    config: Mapping[str, Any],
    config_path: str | os.PathLike[str],
    run_dir: Path,
) -> Path:
    snapshot_path = run_dir / "config_snapshot.yaml"
    with snapshot_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(dict(config), handle, sort_keys=False)
    meta_path = run_dir / "config_source.txt"
    meta_path.write_text(str(Path(config_path).expanduser().resolve()) + "\n", encoding="utf-8")
    return snapshot_path


def resolve_device(device_arg: Optional[str] = None) -> torch.device:
    if device_arg is None or str(device_arg).lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if str(device_arg).lower() == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available.")
    return torch.device(str(device_arg))


def build_modality_to_id(config: Mapping[str, Any]) -> dict[str, int]:
    data_args = dict(config.get("data_args", {}))
    override = data_args.get("modality_to_id") or config.get("modality_to_id")
    mapping = dict(DEFAULT_MODALITY_TO_ID)
    if override is None:
        return mapping
    if not isinstance(override, dict):
        raise TypeError(
            "modality_to_id override must be a dict aligned with the global modality registry."
        )

    unknown: list[str] = []
    mismatched: list[str] = []
    for raw_name, raw_id in override.items():
        normalized = normalize_modality_name(str(raw_name))
        expected_id = mapping.get(normalized)
        if expected_id is None:
            unknown.append(str(raw_name))
            continue
        provided_id = int(raw_id)
        if provided_id != expected_id:
            mismatched.append(f"{raw_name}:{provided_id}!=registry:{expected_id}")

    if unknown or mismatched:
        problems = []
        if unknown:
            problems.append(f"unknown={unknown}")
        if mismatched:
            problems.append(f"mismatched={mismatched}")
        raise ValueError(
            "modality_to_id must stay aligned with the global modality registry. "
            + " ".join(problems)
        )
    return mapping


def resolve_active_source_modalities(
    requested: Optional[str | list[str] | tuple[str, ...]],
    *,
    available_modalities: list[str] | tuple[str, ...],
) -> list[str]:
    available = [str(modality) for modality in available_modalities]
    if not available:
        raise ValueError("available_modalities cannot be empty.")

    if requested in {None, "", "all"}:
        return list(available)

    if isinstance(requested, str):
        tokens = [token.strip() for token in requested.split(",") if token.strip()]
    else:
        tokens = [str(token).strip() for token in requested if str(token).strip()]
    if not tokens:
        raise ValueError("Requested active_source_modalities resolved to an empty list.")

    available_by_normalized = {
        normalize_modality_name(modality): modality for modality in available
    }
    selected: list[str] = []
    seen: set[str] = set()
    unknown: list[str] = []
    for token in tokens:
        normalized = normalize_modality_name(token)
        resolved = available_by_normalized.get(normalized)
        if resolved is None:
            unknown.append(token)
            continue
        if normalized in seen:
            continue
        seen.add(normalized)
        selected.append(resolved)

    if unknown:
        raise ValueError(
            f"Unknown active_source_modalities={unknown}. "
            f"Available choices: {list(available)}"
        )
    if not selected:
        raise ValueError("No valid active_source_modalities were selected.")
    return selected


def filter_source_modalities(
    inputs: Mapping[str, torch.Tensor],
    *,
    active_modalities: list[str] | tuple[str, ...],
) -> dict[str, torch.Tensor]:
    active_normalized = {
        normalize_modality_name(modality)
        for modality in active_modalities
    }
    filtered = {
        str(modality_name): tensor
        for modality_name, tensor in inputs.items()
        if normalize_modality_name(str(modality_name)) in active_normalized
    }
    if not filtered:
        raise ValueError(
            f"Filtering removed all source modalities. active_modalities={list(active_modalities)} "
            f"available={list(inputs.keys())}"
        )
    return filtered


def summarize_dataset_task_pool(dataset: Any) -> Optional[dict[str, Any]]:
    get_all_valid_tasks = getattr(dataset, "get_all_valid_tasks", None)
    if not callable(get_all_valid_tasks):
        return None

    tasks = get_all_valid_tasks()
    if not isinstance(tasks, list) or not tasks:
        return {
            "num_tasks": 0,
            "num_targets": 0,
            "tasks_per_target": {},
            "source_size_hist": {},
        }

    tasks_per_target: dict[str, int] = {}
    source_size_hist: dict[int, int] = {}
    for task in tasks:
        if not isinstance(task, Mapping):
            continue
        target = str(task.get("target", ""))
        sources = task.get("sources", [])
        if not isinstance(sources, (list, tuple)):
            sources = []

        tasks_per_target[target] = tasks_per_target.get(target, 0) + 1
        source_count = len(sources)
        source_size_hist[source_count] = source_size_hist.get(source_count, 0) + 1

    return {
        "num_tasks": int(len(tasks)),
        "num_targets": int(len(tasks_per_target)),
        "tasks_per_target": dict(sorted(tasks_per_target.items())),
        "source_size_hist": dict(sorted(source_size_hist.items())),
    }


def format_task_pool_summary(summary: Optional[Mapping[str, Any]]) -> Optional[str]:
    if not summary:
        return None

    tasks_per_target = summary.get("tasks_per_target", {})
    source_size_hist = summary.get("source_size_hist", {})
    target_text = ",".join(
        f"{str(target).upper()}:{int(count)}"
        for target, count in tasks_per_target.items()
    ) or "none"
    source_text = ",".join(
        f"{int(source_count)}src:{int(count)}"
        for source_count, count in source_size_hist.items()
    ) or "none"
    return (
        f"tasks={int(summary.get('num_tasks', 0))} "
        f"targets={int(summary.get('num_targets', 0))} "
        f"tasks_per_target={target_text} "
        f"source_hist={source_text}"
    )


def _iter_dataset_chain(dataset: Any):
    current = dataset
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = getattr(current, "dataset", None)


def resolve_dataset_sample_space_size(dataset: Any) -> int:
    for current in _iter_dataset_chain(dataset):
        backend = getattr(current, "backend", None)
        if backend is not None:
            return int(len(backend))
    return int(len(dataset))


def resolve_dataset_subject_ids(dataset: Any) -> list[str]:
    for current in _iter_dataset_chain(dataset):
        subjects = getattr(current, "subjects", None)
        if isinstance(subjects, Sequence) and not isinstance(subjects, (str, bytes)):
            return [str(subject_id) for subject_id in subjects]
        case_to_indices = getattr(current, "case_to_indices", None)
        if isinstance(case_to_indices, Mapping):
            return [str(subject_id) for subject_id in case_to_indices.keys()]
    return []


def resolve_weakest_group_label(
    group_means: Optional[Mapping[Any, float]],
    *,
    metric_mode: str,
) -> Optional[str]:
    if not group_means:
        return None
    resolved = {
        str(group_name): float(group_value)
        for group_name, group_value in group_means.items()
    }
    if not resolved:
        return None
    if str(metric_mode).strip().lower() == "min":
        return max(resolved, key=resolved.get)
    return min(resolved, key=resolved.get)


def format_group_means_summary(group_means: Optional[Mapping[Any, float]]) -> str:
    if not group_means:
        return "none"
    return ",".join(
        f"{str(group_name)}:{float(group_value):.4f}"
        for group_name, group_value in sorted(group_means.items(), key=lambda item: str(item[0]))
    )


def apply_source_count_validation_feedback(
    dataset: Any,
    *,
    group_means: Optional[Mapping[Any, float]],
    metric_mode: str,
) -> bool:
    if not group_means:
        return False
    for current in _iter_dataset_chain(dataset):
        setter = getattr(current, "set_source_count_validation_feedback", None)
        if callable(setter):
            setter(group_means, metric_mode=metric_mode)
            return True
    return False


def _select_fixed_subject_ids(
    subject_ids: Sequence[str],
    *,
    num_subjects: int,
    seed: int,
) -> list[str]:
    ordered_subjects = [str(subject_id) for subject_id in subject_ids]
    if num_subjects >= len(ordered_subjects):
        return ordered_subjects
    shuffled_subjects = list(ordered_subjects)
    random.Random(int(seed)).shuffle(shuffled_subjects)
    selected_subjects = set(shuffled_subjects[: max(1, int(num_subjects))])
    return [subject_id for subject_id in ordered_subjects if subject_id in selected_subjects]


def build_validation_subset(
    config: Mapping[str, Any],
    *,
    dataset: torch.utils.data.Dataset,
    epoch: int,
    seed: int,
) -> tuple[torch.utils.data.Dataset, dict[str, Any]]:
    train_args = dict(config.get("train_args", {}))
    raw_mode = str(train_args.get("validation_subset_mode", "full")).strip().lower()
    requested_num_samples = max(0, int(train_args.get("num_val_samples", 0) or 0))
    requested_num_subjects = max(0, int(train_args.get("num_val_subjects", 0) or 0))
    sample_space_size = max(1, resolve_dataset_sample_space_size(dataset))
    subject_ids = resolve_dataset_subject_ids(dataset)
    subject_space_size = len(subject_ids)

    mode_aliases = {
        "": "full",
        "auto": "auto",
        "full": "full",
        "all": "full",
        "none": "full",
        "disabled": "full",
        "off": "full",
        "samples": "random_samples",
        "sample": "random_samples",
        "random": "random_samples",
        "random_samples": "random_samples",
        "random_sample": "random_samples",
        "fixed_subjects": "fixed_subjects",
        "fixed_subject": "fixed_subjects",
        "subjects": "fixed_subjects",
        "subjects_fixed": "fixed_subjects",
    }
    if raw_mode not in mode_aliases:
        raise ValueError(
            "validation_subset_mode must be one of "
            "{auto, full, random_samples, fixed_subjects}."
        )
    requested_mode = mode_aliases[raw_mode]
    if requested_mode == "auto":
        if requested_num_subjects > 0:
            resolved_mode = "fixed_subjects"
        elif requested_num_samples > 0:
            resolved_mode = "random_samples"
        else:
            resolved_mode = "full"
    else:
        resolved_mode = requested_mode

    summary: dict[str, Any] = {
        "requested_mode": requested_mode,
        "mode": resolved_mode,
        "requested_num_samples": int(requested_num_samples),
        "requested_num_subjects": int(requested_num_subjects),
        "sample_space_size": int(sample_space_size),
        "subject_space_size": int(subject_space_size),
        "sample_count": int(sample_space_size),
        "subject_count": int(subject_space_size),
        "dataset_changed": False,
    }

    if resolved_mode == "full":
        return dataset, summary

    if resolved_mode == "random_samples":
        if requested_num_samples <= 0:
            raise ValueError(
                "validation_subset_mode=random_samples requires train_args.num_val_samples > 0."
            )
        sample_count = min(requested_num_samples, sample_space_size)
        summary["sample_count"] = int(sample_count)
        summary["subject_count"] = 0
        summary["dataset_changed"] = sample_count < sample_space_size
        if sample_count >= sample_space_size:
            return dataset, summary
        generator = torch.Generator()
        generator.manual_seed(int(seed) + int(epoch))
        indices = torch.randperm(sample_space_size, generator=generator)[:sample_count].tolist()
        return Subset(dataset, indices), summary

    if requested_num_subjects <= 0:
        raise ValueError(
            "validation_subset_mode=fixed_subjects requires train_args.num_val_subjects > 0."
        )
    if not subject_ids:
        raise ValueError(
            "validation_subset_mode=fixed_subjects requires the dataset to expose subject ids."
        )

    selected_subject_ids = _select_fixed_subject_ids(
        subject_ids,
        num_subjects=requested_num_subjects,
        seed=seed,
    )
    summary["subject_count"] = int(len(selected_subject_ids))
    summary["dataset_changed"] = len(selected_subject_ids) < len(subject_ids)

    for current in _iter_dataset_chain(dataset):
        case_to_indices = getattr(current, "case_to_indices", None)
        if not isinstance(case_to_indices, Mapping):
            continue
        subset_indices: list[int] = []
        for subject_id in selected_subject_ids:
            raw_indices = case_to_indices.get(subject_id, [])
            subset_indices.extend(int(sample_idx) for sample_idx in raw_indices)
        if not subset_indices:
            raise ValueError(
                "Fixed-subject validation subset resolved to zero sample indices."
            )
        summary["sample_count"] = int(len(subset_indices))
        return Subset(dataset, subset_indices), summary

    subject_to_index = {
        str(subject_id): int(subject_index)
        for subject_index, subject_id in enumerate(subject_ids)
    }
    subset_indices = [
        int(subject_to_index[subject_id])
        for subject_id in selected_subject_ids
        if subject_id in subject_to_index
    ]
    if not subset_indices:
        raise ValueError("Fixed-subject validation subset resolved to zero subject indices.")
    summary["sample_count"] = int(len(subset_indices))
    return Subset(dataset, subset_indices), summary


def format_validation_subset_summary(summary: Optional[Mapping[str, Any]]) -> str:
    if not summary:
        return "mode=unknown"
    mode = str(summary.get("mode", "full"))
    sample_count = int(summary.get("sample_count", 0))
    sample_space_size = int(summary.get("sample_space_size", sample_count))
    subject_count = int(summary.get("subject_count", 0))
    subject_space_size = int(summary.get("subject_space_size", subject_count))

    parts = [f"mode={mode}"]
    if subject_space_size > 0 and mode == "fixed_subjects":
        parts.append(f"subjects={subject_count}/{subject_space_size}")
    if sample_space_size > 0:
        parts.append(f"samples={sample_count}/{sample_space_size}")
    return " ".join(parts)


class FixedLengthRandomSampler(Sampler[int]):
    """Shuffle a fixed number of samples each epoch, repeating when needed."""

    def __init__(
        self,
        dataset: torch.utils.data.Dataset,
        *,
        num_samples: int,
        shuffle: bool = True,
        seed: int = 0,
    ) -> None:
        self.dataset = dataset
        self.num_samples = max(1, int(num_samples))
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        dataset_length = len(self.dataset)
        if dataset_length <= 0:
            raise ValueError("Cannot sample from an empty dataset.")

        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(dataset_length, generator=generator).tolist()
        else:
            indices = list(range(dataset_length))

        if dataset_length < self.num_samples:
            repeats = math.ceil(self.num_samples / float(dataset_length))
            indices = (indices * repeats)[: self.num_samples]
        else:
            indices = indices[: self.num_samples]
        return iter(indices)

    def __len__(self) -> int:
        return self.num_samples


class HomogeneousTaskBatchSampler(BatchSampler):
    """Build homogeneous train batches for unified multitask datasets."""

    def __init__(
        self,
        dataset: UnifiedMultitaskPKLDataset,
        *,
        num_samples: int,
        batch_size: int,
        drop_last: bool = True,
        seed: int = 0,
        homogeneous_task_groups: bool = True,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        self.dataset = dataset
        self.num_samples = max(1, int(num_samples))
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.epoch = 0
        self.homogeneous_task_groups = bool(homogeneous_task_groups)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        batches = self.dataset.build_epoch_index_batches(
            num_samples=self.num_samples,
            batch_size=self.batch_size,
            seed=self.seed,
            epoch=self.epoch,
            drop_last=self.drop_last,
            homogeneous_task_groups=self.homogeneous_task_groups,
        )
        return iter(batches)

    def __len__(self) -> int:
        if self.drop_last:
            return self.num_samples // self.batch_size
        return int(math.ceil(float(self.num_samples) / float(self.batch_size)))


class DistributedHomogeneousTaskBatchSampler(BatchSampler):
    """Build homogeneous global train batches, then shard them across ranks."""

    def __init__(
        self,
        dataset: UnifiedMultitaskPKLDataset,
        *,
        num_samples: int,
        batch_size: int,
        num_replicas: int,
        rank: int,
        drop_last: bool = True,
        seed: int = 0,
        homogeneous_task_groups: bool = True,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        if num_replicas <= 0:
            raise ValueError(f"num_replicas must be positive, got {num_replicas}.")
        if rank < 0 or rank >= num_replicas:
            raise ValueError(f"rank must be in [0, {num_replicas}), got {rank}.")

        self.dataset = dataset
        self.local_batch_size = int(batch_size)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.epoch = 0
        self.homogeneous_task_groups = bool(homogeneous_task_groups)
        self.global_batch_size = self.local_batch_size * self.num_replicas

        requested_samples = max(1, int(num_samples))
        if self.drop_last:
            requested_samples = (
                requested_samples // self.global_batch_size
            ) * self.global_batch_size
            if requested_samples <= 0:
                raise ValueError(
                    f"Requested num_samples={num_samples} is smaller than "
                    f"global_batch_size={self.global_batch_size}."
                )
        self.epoch_num_samples = requested_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        global_batches = self.dataset.build_epoch_index_batches(
            num_samples=self.epoch_num_samples,
            batch_size=self.global_batch_size,
            seed=self.seed,
            epoch=self.epoch,
            drop_last=self.drop_last,
            homogeneous_task_groups=self.homogeneous_task_groups,
        )
        start = self.rank * self.local_batch_size
        stop = start + self.local_batch_size
        for global_batch in global_batches:
            local_batch = global_batch[start:stop]
            if len(local_batch) < self.local_batch_size and self.drop_last:
                continue
            if local_batch:
                yield local_batch

    def __len__(self) -> int:
        if self.drop_last:
            return self.epoch_num_samples // self.global_batch_size
        return int(math.ceil(float(self.epoch_num_samples) / float(self.global_batch_size)))


def compute_train_samples_per_epoch(
    n_slices: int,
    task_count: int,
    global_batch: int,
    *,
    extra_multiplier: float = 1.0,
) -> dict[str, float | int]:
    n_slices = max(1, int(n_slices))
    task_count = max(1, int(task_count))
    global_batch = max(1, int(global_batch))
    budget_multiplier = max(0.0, float(extra_multiplier))

    if n_slices < 5000:
        alpha_base = 1.0
    elif n_slices < 30000:
        alpha_base = 0.6
    else:
        alpha_base = 1.0

    # task 数越多，epoch 预算按 log 增长，最多放大到 2×N，避免指数爆炸
    gamma = 1.0 + math.log2(float(task_count) + 1.0) / 5.0
    gamma = min(gamma, 2.0)

    raw_samples = float(n_slices) * alpha_base * gamma * budget_multiplier
    lower_bound = 0.5 * float(n_slices)
    upper_bound = float(n_slices) * gamma
    clamped_samples = max(lower_bound, min(raw_samples, upper_bound))
    aligned_samples = int(math.ceil(clamped_samples / float(global_batch)) * float(global_batch))

    return {
        "task_count": int(task_count),
        "alpha_base": float(alpha_base),
        "gamma": float(gamma),
        "raw_samples": float(raw_samples),
        "lower_bound": float(lower_bound),
        "upper_bound": float(upper_bound),
        "effective_multiplier": float(clamped_samples / float(n_slices)),
        "resolved_samples": int(aligned_samples),
        "global_batch": int(global_batch),
    }


def resolve_train_epoch_sampling(
    config: Mapping[str, Any],
    *,
    dataset: torch.utils.data.Dataset,
    world_size: int = 1,
) -> dict[str, Any]:
    train_args = dict(config.get("train_args", {}))
    raw_requested = train_args.get("train_samples_per_epoch", 0)
    policy = str(train_args.get("train_samples_per_epoch_policy", "task_log_budget")).strip().lower()
    extra_multiplier = float(train_args.get("train_samples_per_epoch_multiplier", 1.0))
    minimum_samples = int(train_args.get("train_samples_per_epoch_min", 0) or 0)
    maximum_samples = int(train_args.get("train_samples_per_epoch_max", 0) or 0)
    global_batch = max(1, int(train_args.get("batch_size", 1))) * max(1, int(world_size))

    base_samples = max(1, resolve_dataset_sample_space_size(dataset))
    task_summary = summarize_dataset_task_pool(dataset)
    num_tasks = int(task_summary.get("num_tasks", 0)) if task_summary else 0
    num_targets = int(task_summary.get("num_targets", 0)) if task_summary else 0
    tasks_per_target = (
        float(num_tasks) / float(max(1, num_targets))
        if num_tasks > 0 and num_targets > 0
        else 1.0
    )

    requested_samples: Optional[int]
    requested_mode = "disabled"
    if isinstance(raw_requested, str):
        normalized = raw_requested.strip().lower()
        if normalized in {"", "0", "none", "null", "false", "off"}:
            requested_samples = None
        elif normalized in {"auto", "task_auto", "task_pool_auto"}:
            requested_samples = None
            requested_mode = "auto"
        else:
            requested_samples = int(normalized)
            requested_mode = "fixed"
    else:
        numeric_requested = int(raw_requested or 0)
        if numeric_requested > 0:
            requested_samples = numeric_requested
            requested_mode = "fixed"
        else:
            requested_samples = None

    resolved_samples: Optional[int] = None
    resolved_multiplier = 1.0
    resolved_policy = "dataset"
    task_budget: Optional[dict[str, float | int]] = None

    if requested_mode == "fixed" and requested_samples is not None:
        resolved_samples = requested_samples
        resolved_policy = "fixed"
    elif requested_mode == "auto":
        if policy in {"dataset", "base", "base_slices"}:
            resolved_multiplier = 1.0
            resolved_policy = "dataset"
        elif policy in {"tasks_per_target", "per_target", "source_combo_per_target"}:
            resolved_multiplier = tasks_per_target
            resolved_policy = "tasks_per_target"
        elif policy in {"all_tasks", "num_tasks"}:
            resolved_multiplier = float(max(1, num_tasks))
            resolved_policy = "all_tasks"
        elif policy in {"sqrt_tasks", "sqrt_num_tasks"}:
            resolved_multiplier = math.sqrt(float(max(1, num_tasks)))
            resolved_policy = "sqrt_tasks"
        elif policy in {"task_log_budget", "log_task_budget", "log_tasks", "auto_match"}:
            task_budget = compute_train_samples_per_epoch(
                base_samples,
                max(1, num_tasks),
                global_batch,
                extra_multiplier=extra_multiplier,
            )
            resolved_multiplier = float(task_budget["effective_multiplier"])
            resolved_samples = int(task_budget["resolved_samples"])
            resolved_policy = "task_log_budget"
        else:
            raise ValueError(
                "Unsupported train_samples_per_epoch_policy="
                f"{policy!r}. Expected one of: "
                "dataset, tasks_per_target, all_tasks, sqrt_tasks, task_log_budget."
            )

        if task_budget is None:
            resolved_multiplier = max(0.0, float(resolved_multiplier) * max(0.0, extra_multiplier))
            resolved_samples = max(1, int(math.ceil(float(base_samples) * resolved_multiplier)))

    if resolved_samples is not None:
        if minimum_samples > 0:
            resolved_samples = max(resolved_samples, minimum_samples)
        if maximum_samples > 0:
            resolved_samples = min(resolved_samples, maximum_samples)
        if world_size > 1 and resolved_samples % max(1, world_size) != 0:
            resolved_samples = int(
                math.ceil(float(resolved_samples) / float(max(1, world_size))) * float(max(1, world_size))
            )

    return {
        "enabled": resolved_samples is not None,
        "requested": raw_requested,
        "requested_mode": requested_mode,
        "policy": resolved_policy,
        "base_samples": int(base_samples),
        "num_tasks": int(num_tasks),
        "num_targets": int(num_targets),
        "tasks_per_target": float(tasks_per_target),
        "multiplier": float(resolved_multiplier),
        "resolved_samples": None if resolved_samples is None else int(resolved_samples),
        "world_size": int(max(1, world_size)),
        "global_batch": int(global_batch),
        "alpha_base": None if task_budget is None else float(task_budget["alpha_base"]),
        "gamma": None if task_budget is None else float(task_budget["gamma"]),
        "lower_bound": None if task_budget is None else float(task_budget["lower_bound"]),
        "upper_bound": None if task_budget is None else float(task_budget["upper_bound"]),
    }


def format_train_epoch_sampling_summary(summary: Optional[Mapping[str, Any]]) -> Optional[str]:
    if not summary:
        return None
    if not bool(summary.get("enabled", False)):
        return (
            f"mode={summary.get('requested_mode', 'disabled')} "
            f"base_samples={int(summary.get('base_samples', 0))}"
        )
    task_log_text = ""
    if summary.get("alpha_base") is not None and summary.get("gamma") is not None:
        task_log_text = (
            f"alpha_base={float(summary.get('alpha_base', 0.0)):.2f} "
            f"gamma={float(summary.get('gamma', 0.0)):.2f} "
        )
    return (
        f"mode={summary.get('requested_mode', 'fixed')} "
        f"policy={summary.get('policy', 'fixed')} "
        f"base_samples={int(summary.get('base_samples', 0))} "
        f"num_tasks={int(summary.get('num_tasks', 0))} "
        f"num_targets={int(summary.get('num_targets', 0))} "
        f"tasks_per_target={float(summary.get('tasks_per_target', 1.0)):.2f} "
        f"global_batch={int(summary.get('global_batch', 1))} "
        f"{task_log_text}"
        f"multiplier={float(summary.get('multiplier', 1.0)):.2f} "
        f"resolved_samples={int(summary.get('resolved_samples', 0))}"
    )


def _resolve_subject_list_path(data_args: Mapping[str, Any], split: str) -> Path:
    split_key_map = {
        "train": ("train_subject_list", "split_train"),
        "valid": ("val_subject_list", "split_val"),
        "val": ("val_subject_list", "split_val"),
        "test": ("test_subject_list", "split_test"),
    }
    explicit_key, legacy_key = split_key_map[split]
    subject_list = data_args.get(explicit_key)
    if subject_list is None:
        subject_list_files = data_args.get("subject_list_files", {})
        if isinstance(subject_list_files, dict):
            subject_list = (
                subject_list_files.get(split)
                or subject_list_files.get("valid" if split == "val" else split)
            )
    if subject_list is None and isinstance(data_args.get(legacy_key), str):
        candidate = data_args.get(legacy_key)
        if candidate and str(candidate).endswith(".txt"):
            subject_list = candidate

    if subject_list is None:
        raise ValueError(
            f"Could not resolve subject list for split='{split}'. "
            f"Please set data_args.{explicit_key} or data_args.subject_list_files.{split}."
        )
    return Path(str(subject_list)).expanduser().resolve()


def build_dataset(
    config: Mapping[str, Any],
    *,
    split: str,
    data_dir_override: Optional[str] = None,
    subject_list_override: Optional[str] = None,
    backend_override: Optional[str] = None,
) -> torch.utils.data.Dataset:
    data_args = dict(config.get("data_args", {}))
    logical_split = "valid" if split == "val" else str(split)
    split_key = {
        "train": "split_train",
        "valid": "split_val",
        "test": "split_test",
    }.get(logical_split)
    pickle_split = str(
        data_args.get(split_key, logical_split) if split_key is not None else logical_split
    ).lower()
    if pickle_split == "val":
        pickle_split = "valid"
    dataset_wrapper = str(
        data_args.get("dataset_wrapper", "BraTS25DMultimodalPKLDataset")
    ).lower()
    if dataset_wrapper not in {
        "brats25ddataset",
        "brats25dmultimodalpkldataset",
        "unifiedmultitaskpkldataset",
    }:
        raise NotImplementedError(
            "Current main script supports PriorFM single-task BraTS wrappers and the unified multitask pickle wrapper. "
            f"Got dataset_wrapper={data_args.get('dataset_wrapper')!r}."
        )

    source_modalities = data_args.get("source_modalities")
    raw_target_modalities = data_args.get("target_modalities")
    target_modalities = (
        raw_target_modalities
        if dataset_wrapper == "unifiedmultitaskpkldataset"
        else (raw_target_modalities or [])
    )
    if dataset_wrapper != "unifiedmultitaskpkldataset" and len(target_modalities) != 1:
        raise ValueError(
            "Single-task dataset wrappers currently expect exactly one target modality in config."
        )

    backend_choice = str(
        backend_override
        or data_args.get("dataset_backend")
        or data_args.get("storage_backend")
        or ""
    ).lower()
    pickle_path = data_args.get("pickle_path")
    use_pickle_backend = backend_choice in {"pickle", "shared_preload", "shared"} or (
        backend_choice not in {"raw", "nifti"}
        and data_dir_override is None
        and subject_list_override is None
        and pickle_path not in {None, "", "null"}
    )
    if use_pickle_backend:
        if pickle_path in {None, "", "null"}:
            raise ValueError("data_args.pickle_path is required for BraTS pickle backend.")
        if dataset_wrapper == "unifiedmultitaskpkldataset":
            max_source_modalities = data_args.get("max_source_modalities")
            return UnifiedMultitaskPKLDataset(
                pickle_path=str(pickle_path),
                split=pickle_split,
                source_modalities=source_modalities,
                target_modalities=target_modalities,
                target_slice_mode=str(data_args.get("target_slice_mode", "center")),
                image_norm=data_args.get("image_norm", "none"),
                mask_norm=data_args.get("mask_norm", "none"),
                norm_scope=str(data_args.get("norm_scope", "global")),
                clip_percentiles=data_args.get("clip_percentiles"),
                norm_eps=float(data_args.get("norm_eps", 1e-6)),
                shared_cache_root=data_args.get("shared_cache_root"),
                cache_dtype=str(data_args.get("cache_dtype", "float16")),
                roi_dilation_iters=int(data_args.get("roi_dilation_iters", 3)),
                filename_template=str(
                    data_args.get("filename_template", "{subject_id}_{modality}.nii.gz")
                ),
                seg_filename_template=str(
                    data_args.get("seg_filename_template", "{subject_id}_seg.nii.gz")
                ),
                train_target_sampling=str(data_args.get("train_target_sampling", "random")),
                eval_target_sampling=str(data_args.get("eval_target_sampling", "all")),
                min_source_modalities=int(data_args.get("min_source_modalities", 1)),
                max_source_modalities=(
                    None if max_source_modalities in {None, "", "null"} else int(max_source_modalities)
                ),
                train_target_weights=data_args.get("train_target_weights"),
                train_source_count_weights=data_args.get("train_source_count_weights"),
                train_source_count_curriculum=data_args.get("train_source_count_curriculum"),
                train_source_count_weakest_group_boost=float(
                    data_args.get("train_source_count_weakest_group_boost", 2.0)
                ),
            )
        return BraTS25DMultimodalPKLDataset(
            pickle_path=str(pickle_path),
            split=pickle_split,
            source_modalities=source_modalities,
            target_modality=str(target_modalities[0]),
            target_slice_mode=str(data_args.get("target_slice_mode", "center")),
            image_norm=data_args.get("image_norm", "none"),
            mask_norm=data_args.get("mask_norm", "none"),
            norm_scope=str(data_args.get("norm_scope", "global")),
            clip_percentiles=data_args.get("clip_percentiles"),
            norm_eps=float(data_args.get("norm_eps", 1e-6)),
            shared_cache_root=data_args.get("shared_cache_root"),
            cache_dtype=str(data_args.get("cache_dtype", "float16")),
            roi_dilation_iters=int(data_args.get("roi_dilation_iters", 3)),
            filename_template=str(data_args.get("filename_template", "{subject_id}_{modality}.nii.gz")),
            seg_filename_template=str(data_args.get("seg_filename_template", "{subject_id}_seg.nii.gz")),
        )

    data_dir = Path(str(data_dir_override or data_args.get("data_dir", ""))).expanduser()
    if not str(data_dir):
        raise ValueError("data_args.data_dir is required for BraTS raw-NIfTI backend.")
    if not data_dir.exists():
        raise FileNotFoundError(f"BraTS data_dir does not exist: {data_dir}")

    subject_list_file = (
        Path(subject_list_override).expanduser().resolve()
        if subject_list_override is not None
        else _resolve_subject_list_path(data_args, split)
    )
    if not subject_list_file.exists():
        raise FileNotFoundError(f"Subject list file does not exist: {subject_list_file}")

    mode = "valid" if split in {"valid", "val"} else split
    return BraTS25DDataset(
        data_dir=str(data_dir),
        subject_list_file=str(subject_list_file),
        mode=mode,
        source_modalities=data_args.get("source_modalities"),
        target_modality=str(target_modalities[0]),
        crop_size=tuple(data_args.get("crop_size", (240, 240))),
        stack_depth=int(data_args.get("stack_depth", 3)),
        tumor_sampling_prob=float(data_args.get("tumor_sampling_prob", 0.8)),
        tumor_area_threshold=int(data_args.get("tumor_area_threshold", 50)),
        roi_dilation_iters=int(data_args.get("roi_dilation_iters", 3)),
        eval_slice_strategy=str(data_args.get("eval_slice_strategy", "center_tumor")),
        train_index_mode=str(data_args.get("train_index_mode", "subject")),
        train_slice_stride=int(data_args.get("train_slice_stride", 1)),
        filename_template=str(data_args.get("filename_template", "{subject_id}_{modality}.nii.gz")),
        seg_filename_template=str(data_args.get("seg_filename_template", "{subject_id}_seg.nii.gz")),
    )


def build_dataloader(
    dataset: torch.utils.data.Dataset,
    *,
    config: Mapping[str, Any],
    split: str,
    sampler: Optional[Sampler[int]] = None,
    batch_sampler: Optional[Sampler[list[Any]]] = None,
) -> DataLoader:
    train_args = dict(config.get("train_args", {}))
    batch_size = int(
        train_args.get(
            "val_batch_size" if split in {"valid", "val", "test"} else "batch_size",
            train_args.get("batch_size", 1),
        )
    )
    num_workers = int(train_args.get("num_workers", 0))
    persistent_workers = bool(train_args.get("persistent_workers", False)) and num_workers > 0
    pin_memory = bool(train_args.get("pin_memory", torch.cuda.is_available()))
    if batch_sampler is not None:
        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=split == "train" and sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        drop_last=split == "train",
    )


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    config: Mapping[str, Any],
) -> Optional[LambdaLR]:
    train_args = dict(config.get("train_args", {}))
    scheduler_name = str(train_args.get("lr_scheduler", "none")).lower()
    if scheduler_name in {"none", "null", ""}:
        return None

    if scheduler_name != "cosine_with_warmup":
        raise NotImplementedError(f"Unsupported lr_scheduler={scheduler_name!r}.")

    num_epochs = max(1, int(train_args.get("num_epochs", 1)))
    warmup_epochs = max(0, int(train_args.get("warmup_epochs", 0)))
    warmup_start_factor = float(train_args.get("warmup_start_factor", 0.1))
    min_lr_ratio = float(train_args.get("min_lr_ratio", 0.0))

    def _schedule(epoch: int) -> float:
        if warmup_epochs > 0 and epoch < warmup_epochs:
            progress = float(epoch + 1) / float(warmup_epochs)
            return warmup_start_factor + (1.0 - warmup_start_factor) * progress

        if num_epochs <= warmup_epochs:
            return 1.0

        progress = float(epoch - warmup_epochs) / float(max(1, num_epochs - warmup_epochs))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda=_schedule)


def build_stage_d_trainer(
    config: Mapping[str, Any],
    *,
    components: PriorFMComponents,
    device: torch.device,
    logger: Any = None,
    is_main_process: bool = True,
) -> tuple[StageDFullTrainer, Optional[LambdaLR]]:
    train_args = dict(config.get("train_args", {}))
    loss_args = dict(config.get("loss_args", {}))
    segmentation_args = dict(config.get("segmentation_args", {}))
    anatomy_weight = float(loss_args.get("anatomy_loss", {}).get("weight", 0.2))
    detach_teacher = bool(segmentation_args.get("detach_teacher", False))

    if components.seg_teacher is not None and anatomy_weight > 0.0 and detach_teacher:
        raise ValueError(
            "segmentation_args.detach_teacher=true is incompatible with anatomy-guided training "
            "because it blocks gradients from the teacher back into the generator. "
            "Set detach_teacher=false when anatomy_loss.weight > 0."
        )

    trainer = StageDFullTrainer(
        fusion_encoder=components.fusion_encoder,
        prior_generator=components.prior_generator,
        frequency_adapter=components.frequency_adapter,
        flow_unet=components.flow_unet,
        seg_teacher=components.seg_teacher,
        device=device,
        learning_rate=float(train_args.get("lr", 5e-5)),
        optimizer_name=str(train_args.get("optimizer", "adamw")),
        optimizer_betas=tuple(train_args.get("optimizer_betas", (0.9, 0.999))),
        weight_decay=float(train_args.get("weight_decay", 1e-4)),
        precision_mode=str(train_args.get("precision", "32")),
        logger=logger,
        lambda_rec=float(loss_args.get("reconstruction_loss", {}).get("weight", 0.5)),
        lambda_ana=anatomy_weight,
        lambda_freq=float(loss_args.get("frequency_loss", {}).get("weight", 0.1)),
        reconstruction_mode=str(loss_args.get("reconstruction_loss", {}).get("name", "l1")),
        anatomy_num_classes=int(segmentation_args.get("num_classes", 1)),
        anatomy_apply_sigmoid=bool(
            segmentation_args.get("num_classes", 1) == 1
            or segmentation_args.get("apply_sigmoid", False)
        ),
        anatomy_label_values=tuple(segmentation_args.get("label_values", [])) or None,
        frequency_beta=float(loss_args.get("frequency_loss", {}).get("beta", 0.5)),
        frequency_gamma=float(loss_args.get("frequency_loss", {}).get("gamma", 1.0)),
        grad_clip_norm=float(train_args.get("grad_clip_norm", 1.0)),
        gradient_accumulation_steps=int(train_args.get("gradient_accumulation_steps", 1)),
        log_interval=int(train_args.get("log_every_n_steps", 25)) if is_main_process else 0,
        status_log_every_n_steps=int(
            train_args.get("status_log_every_n_steps", train_args.get("log_every_n_steps", 25))
        )
        if is_main_process
        else 0,
        progress_bar_refresh_rate=int(train_args.get("progress_bar_refresh_rate", 25))
        if is_main_process
        else 0,
        time_epsilon=float(train_args.get("time_epsilon", 1e-4)),
        sampled_training_steps=int(train_args.get("sampled_training_steps", 4)),
        sampled_validation_steps=int(
            train_args.get("sampled_validation_steps", train_args.get("visualization_num_steps", 10))
        ),
        coarse_rec_weight=float(loss_args.get("reconstruction_loss", {}).get("coarse_aux_weight", 0.5)),
        coarse_ana_weight=float(loss_args.get("anatomy_loss", {}).get("coarse_aux_weight", 0.5)),
        coarse_freq_weight=float(loss_args.get("frequency_loss", {}).get("coarse_aux_weight", 0.5)),
        one_step_rec_weight=float(loss_args.get("reconstruction_loss", {}).get("one_step_aux_weight", 0.25)),
        one_step_ana_weight=float(loss_args.get("anatomy_loss", {}).get("one_step_aux_weight", 0.25)),
        one_step_freq_weight=float(loss_args.get("frequency_loss", {}).get("one_step_aux_weight", 0.25)),
        refinement_margin_weight=float(loss_args.get("refinement_margin_loss", {}).get("weight", 0.1)),
        refinement_margin=float(loss_args.get("refinement_margin_loss", {}).get("margin", 0.0)),
        metric_data_range=float(train_args.get("metric_data_range", 1.0)),
        ssim_window_size=int(train_args.get("ssim_window_size", 11)),
        stable_rollout_fp32=bool(train_args.get("stable_rollout_fp32", True)),
        stable_loss_fp32=bool(train_args.get("stable_loss_fp32", True)),
        skip_nonfinite_batches=bool(train_args.get("skip_nonfinite_batches", True)),
        ema_enabled=bool(train_args.get("ema_enabled", False)),
        ema_decay=float(train_args.get("ema_decay", 0.999)),
        ema_update_every=int(train_args.get("ema_update_every", 1)),
        ema_start_step=int(train_args.get("ema_start_step", 0)),
        ema_use_for_eval=bool(train_args.get("ema_use_for_eval", True)),
        group_balanced_loss_enabled=bool(train_args.get("group_balanced_loss_enabled", True)),
        detach_teacher=detach_teacher,
    )
    scheduler = build_scheduler(trainer.optimizer, config=config)
    return trainer, scheduler


def resolve_resume_weights_only(
    train_args: Mapping[str, Any],
    *,
    resume_mode: str = "auto",
) -> bool:
    normalized_mode = str(resume_mode).strip().lower()
    if normalized_mode == "auto":
        return bool(train_args.get("resume_weights_only", False))
    if normalized_mode == "weights":
        return True
    if normalized_mode == "training":
        return False
    raise ValueError(
        f"Unsupported resume_mode={resume_mode!r}. Expected one of: auto, weights, training."
    )


def _extract_state_dict_from_checkpoint(checkpoint_obj: Any) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint_obj, dict):
        for key in ("state_dict", "model_state_dict", "model", "weights"):
            value = checkpoint_obj.get(key)
            if isinstance(value, dict):
                return value
        if all(isinstance(k, str) for k in checkpoint_obj.keys()):
            tensor_like = [value for value in checkpoint_obj.values() if torch.is_tensor(value)]
            if tensor_like:
                return checkpoint_obj
    raise ValueError("Unable to find a state_dict in the provided checkpoint object.")


def load_state_dict_flex(
    module: torch.nn.Module,
    state_dict: Mapping[str, Any],
    *,
    strict: bool = False,
    require_any_loaded: bool = True,
) -> dict[str, Any]:
    cleaned = {}
    for key, value in state_dict.items():
        new_key = str(key)
        for prefix in ("module.", "backbone."):
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix) :]
        cleaned[new_key] = value

    current_state = module.state_dict()
    adapted: dict[str, Any] = {}
    unexpected_input_keys: list[str] = []
    skipped_shape_keys: list[str] = []
    expanded_keys: list[str] = []
    loaded_keys: list[str] = []
    for key, value in cleaned.items():
        target_value = current_state.get(key)
        if target_value is None:
            unexpected_input_keys.append(key)
            continue
        if not torch.is_tensor(value) or not torch.is_tensor(target_value):
            adapted[key] = value
            loaded_keys.append(key)
            continue
        if torch.nn.parameter.is_lazy(target_value):
            adapted[key] = value
            loaded_keys.append(key)
            continue
        if tuple(value.shape) == tuple(target_value.shape):
            adapted[key] = value
            loaded_keys.append(key)
            continue

        is_modality_embedding = (
            ("target_embed" in key or "mod_embeddings" in key)
            and value.ndim >= 1
            and target_value.ndim == value.ndim
            and tuple(target_value.shape[1:]) == tuple(value.shape[1:])
            and int(value.shape[0]) <= int(target_value.shape[0])
        )
        if is_modality_embedding:
            expanded = target_value.detach().clone()
            copy_count = int(value.shape[0])
            expanded[:copy_count] = value.to(device=expanded.device, dtype=expanded.dtype)
            adapted[key] = expanded
            loaded_keys.append(key)
            expanded_keys.append(key)
            continue

        skipped_shape_keys.append(
            f"{key}: checkpoint{tuple(value.shape)} != model{tuple(target_value.shape)}"
        )

    missing, unexpected = module.load_state_dict(adapted, strict=False)
    report = {
        "module_name": module.__class__.__name__,
        "loaded_key_count": int(len(loaded_keys)),
        "loaded_keys": loaded_keys,
        "expanded_keys": expanded_keys,
        "missing_keys": list(missing),
        "unexpected_keys": list(unexpected_input_keys) + list(unexpected),
        "skipped_shape_keys": skipped_shape_keys,
        "is_partial": bool(missing or unexpected_input_keys or unexpected or skipped_shape_keys),
    }
    if require_any_loaded and not loaded_keys:
        raise RuntimeError(
            f"No compatible parameters could be loaded into {module.__class__.__name__}."
        )
    if strict and report["is_partial"]:
        raise RuntimeError(
            f"Strict loading failed for {module.__class__.__name__}: "
            f"missing={report['missing_keys']} unexpected={report['unexpected_keys']} "
            f"shape_mismatch={report['skipped_shape_keys']}"
        )
    return report


def _resolve_segmentation_teacher_specs(
    segmentation_args: Mapping[str, Any],
) -> dict[str, Any]:
    return (
        segmentation_args.get("teachers_by_modality")
        or segmentation_args.get("teacher_checkpoints")
        or segmentation_args.get("checkpoint_paths_by_modality")
        or segmentation_args.get("checkpoints_by_modality")
        or {}
    )


def _build_single_segmentation_teacher(
    segmentation_args: Mapping[str, Any],
    *,
    device: torch.device,
    teacher_name: str,
) -> FrozenSegmentationTeacher:
    checkpoint_path = segmentation_args.get("checkpoint_path")
    if checkpoint_path in {None, "", "null"}:
        raise ValueError(
            "Segmentation teacher requires a non-empty checkpoint_path. "
            "Provide segmentation_args.checkpoint_path or a modality-specific teacher mapping."
        )
    checkpoint_path = Path(str(checkpoint_path)).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Segmentation teacher checkpoint not found: {checkpoint_path}")

    architecture = str(segmentation_args.get("architecture", "unet")).lower()
    if architecture != "unet":
        raise NotImplementedError(
            f"Only MONAI UNet teacher loading is currently supported, got {architecture!r}."
        )
    if MonaiUNet is None:
        raise ImportError("MONAI is required to build the segmentation teacher backbone.")

    channels = tuple(segmentation_args.get("channels", (32, 64, 128, 256, 512)))
    strides = tuple(segmentation_args.get("strides", (2, 2, 2, 2)))
    if len(strides) != len(channels) - 1:
        raise ValueError("segmentation_args.strides length must equal len(channels) - 1.")

    backbone = MonaiUNet(
        spatial_dims=2,
        in_channels=int(segmentation_args.get("in_channels", 1)),
        out_channels=int(segmentation_args.get("num_classes", 1)),
        channels=channels,
        strides=strides,
        num_res_units=int(segmentation_args.get("num_res_units", 2)),
        norm=segmentation_args.get("norm", "INSTANCE"),
    )

    checkpoint_obj = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = _extract_state_dict_from_checkpoint(checkpoint_obj)
    load_state_dict_flex(backbone, state_dict, strict=True)
    return FrozenSegmentationTeacher(
        backbone,
        teacher_name=teacher_name,
    ).to(device).freeze()


def _merge_teacher_config(
    base_args: Mapping[str, Any],
    override: Any,
) -> dict[str, Any]:
    merged = dict(base_args)
    for dead_key in (
        "teachers_by_modality",
        "teacher_checkpoints",
        "checkpoint_paths_by_modality",
        "checkpoints_by_modality",
    ):
        merged.pop(dead_key, None)

    if isinstance(override, str):
        merged["checkpoint_path"] = override
        return merged
    if not isinstance(override, Mapping):
        raise TypeError(
            "Each modality-specific teacher spec must be a string checkpoint path or a mapping, "
            f"got {type(override)!r}."
        )
    merged.update(dict(override))
    return merged


def _validate_teacher_schema_consistency(
    *,
    base_args: Mapping[str, Any],
    teacher_args_by_modality: Mapping[str, Mapping[str, Any]],
    default_teacher_args: Optional[Mapping[str, Any]],
) -> None:
    expected_num_classes = int(base_args.get("num_classes", 1))
    expected_apply_sigmoid = bool(
        expected_num_classes == 1 or base_args.get("apply_sigmoid", False)
    )
    expected_label_values = tuple(base_args.get("label_values", [])) or None

    for modality, teacher_args in teacher_args_by_modality.items():
        num_classes = int(teacher_args.get("num_classes", expected_num_classes))
        apply_sigmoid = bool(num_classes == 1 or teacher_args.get("apply_sigmoid", False))
        label_values = tuple(teacher_args.get("label_values", [])) or None
        if num_classes != expected_num_classes:
            raise ValueError(
                "All segmentation teachers in one run must share the same num_classes. "
                f"Global config expects {expected_num_classes}, but modality {modality!r} "
                f"declares {num_classes}."
            )
        if apply_sigmoid != expected_apply_sigmoid:
            raise ValueError(
                "All segmentation teachers in one run must share the same activation semantics. "
                f"Global config expects apply_sigmoid={expected_apply_sigmoid}, but modality "
                f"{modality!r} resolves to apply_sigmoid={apply_sigmoid}."
            )
        if label_values != expected_label_values:
            raise ValueError(
                "All segmentation teachers in one run must share the same label_values. "
                f"Global config expects {expected_label_values}, but modality {modality!r} "
                f"declares {label_values}."
            )

    if default_teacher_args is not None:
        _validate_teacher_schema_consistency(
            base_args=base_args,
            teacher_args_by_modality={"__default__": default_teacher_args},
            default_teacher_args=None,
        )


def build_segmentation_teacher(
    config: Mapping[str, Any],
    *,
    device: torch.device,
) -> Optional[torch.nn.Module]:
    segmentation_args = dict(config.get("segmentation_args", {}))
    if not bool(segmentation_args.get("enabled", False)):
        return None

    teacher_name = str(segmentation_args.get("teacher_name", "segmentation_teacher"))
    modality_specs_raw = _resolve_segmentation_teacher_specs(segmentation_args)
    default_checkpoint = segmentation_args.get("checkpoint_path")

    if not modality_specs_raw and default_checkpoint in {None, "", "null"}:
        raise ValueError(
            "segmentation_args.enabled=true but no teacher checkpoint is configured. "
            "Set segmentation_args.checkpoint_path or provide a modality-specific teacher mapping."
        )

    if not modality_specs_raw:
        return _build_single_segmentation_teacher(
            segmentation_args,
            device=device,
            teacher_name=teacher_name,
        )

    teacher_args_by_modality: dict[str, dict[str, Any]] = {}
    for raw_modality, raw_spec in dict(modality_specs_raw).items():
        canonical_modality = ModalityRegistry.canonical_name(str(raw_modality))
        teacher_args_by_modality[canonical_modality] = _merge_teacher_config(
            segmentation_args,
            raw_spec,
        )

    default_teacher_args = None
    if default_checkpoint not in {None, "", "null"}:
        default_teacher_args = dict(segmentation_args)

    _validate_teacher_schema_consistency(
        base_args=segmentation_args,
        teacher_args_by_modality=teacher_args_by_modality,
        default_teacher_args=default_teacher_args,
    )

    teachers_by_modality = {
        modality: _build_single_segmentation_teacher(
            teacher_args,
            device=device,
            teacher_name=f"{teacher_name}:{modality}",
        )
        for modality, teacher_args in teacher_args_by_modality.items()
    }
    default_teacher = (
        _build_single_segmentation_teacher(
            default_teacher_args,
            device=device,
            teacher_name=f"{teacher_name}:default",
        )
        if default_teacher_args is not None
        else None
    )

    return SegmentationTeacherRouter(
        teachers_by_modality=teachers_by_modality,
        default_teacher=default_teacher,
        id_to_modality={
            ModalityRegistry.get_id(modality): modality
            for modality in ModalityRegistry.GLOBAL_MODALITIES
        },
        router_name=teacher_name,
    ).to(device).freeze()


def build_components(
    config: Mapping[str, Any],
    *,
    device: torch.device,
) -> PriorFMComponents:
    data_args = dict(config.get("data_args", {}))
    priorfm_args = dict(config.get("priorfm_args", {}))
    fusion_cfg = dict(priorfm_args.get("fusion_encoder", {}))
    prior_cfg = dict(priorfm_args.get("coarse_prior_generator", {}))
    freq_cfg = dict(priorfm_args.get("frequency_adapter", {}))
    flow_cfg = dict(priorfm_args.get("flow_unet", {}))

    modality_to_id = build_modality_to_id(config)
    num_modalities = ModalityRegistry.NUM_MODALITIES

    base_dim = int(
        fusion_cfg.get(
            "hidden_channels",
            fusion_cfg.get("base_dim", prior_cfg.get("base_dim", 64)),
        )
    )
    in_channels_per_modality = int(
        fusion_cfg.get(
            "in_channels_per_modality",
            data_args.get("stack_depth", 3),
        )
    )
    out_channels = int(prior_cfg.get("out_channels", 1))
    task_embed_dim = priorfm_args.get("task_embed_dim")
    if task_embed_dim in {None, "null", "auto"}:
        task_embed_dim = base_dim * 8
    task_embed_dim = int(task_embed_dim)
    context_dim = flow_cfg.get("context_dim")
    if context_dim in {None, "null", "auto"}:
        context_dim = task_embed_dim
    context_dim = int(context_dim)

    fusion_encoder = FusionEncoder(
        in_channels=in_channels_per_modality,
        base_dim=base_dim,
        num_modalities=num_modalities,
        task_embed_dim=task_embed_dim,
        modality_to_id=modality_to_id,
        fusion_num_heads=int(fusion_cfg.get("num_heads", 4)),
        fusion_gate_hidden_ratio=float(fusion_cfg.get("gate_hidden_ratio", 0.5)),
    ).to(device)
    prior_generator = CoarsePriorGenerator(
        base_dim=base_dim,
        task_embed_dim=task_embed_dim,
        out_channels=out_channels,
        use_skip_connections=bool(prior_cfg.get("use_skip_connections", True)),
    ).to(device)

    frequency_adapter = None
    if bool(freq_cfg.get("enabled", True)):
        frequency_adapter = FrequencyAdapter(
            in_channels=out_channels,
            out_dim=context_dim,
        ).to(device)

    flow_unet = FlowUNet(
        in_channels=out_channels,
        out_channels=out_channels,
        base_dim=int(flow_cfg.get("base_dim", base_dim)),
        time_dim=int(flow_cfg.get("time_dim", 256)),
        task_embed_dim=task_embed_dim,
        num_heads=int(flow_cfg.get("num_heads", 4)),
        context_dim=context_dim,
        frequency_pool_size=int(flow_cfg.get("frequency_pool_size", 4)),
        num_task_experts=int(flow_cfg.get("num_task_experts", 4)),
    ).to(device)
    seg_teacher = build_segmentation_teacher(config, device=device)

    return PriorFMComponents(
        fusion_encoder=fusion_encoder,
        prior_generator=prior_generator,
        frequency_adapter=frequency_adapter,
        flow_unet=flow_unet,
        seg_teacher=seg_teacher,
        modality_to_id=modality_to_id,
    )


def build_sampler(components: PriorFMComponents) -> PriorFMODESampler:
    return PriorFMODESampler(
        fusion_encoder=components.fusion_encoder,
        prior_generator=components.prior_generator,
        flow_unet=components.flow_unet,
        frequency_adapter=components.frequency_adapter,
    )


def unwrap_model(module: Any) -> Any:
    return getattr(module, "module", module)


def save_training_checkpoint(
    path: str | os.PathLike[str],
    *,
    epoch: int,
    best_metric: Optional[float],
    config: Mapping[str, Any],
    trainer: Any,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
) -> None:
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "checkpoint_kind": "training_full",
        "epoch": int(epoch),
        "best_metric": None if best_metric is None else float(best_metric),
        "config": dict(config),
        "optimizer": trainer.optimizer.state_dict(),
        "fusion_encoder": unwrap_model(trainer.fusion_encoder).state_dict(),
        "prior_generator": unwrap_model(trainer.prior_generator).state_dict(),
        "flow_unet": unwrap_model(trainer.flow_unet).state_dict(),
    }
    if trainer.frequency_adapter is not None:
        payload["frequency_adapter"] = unwrap_model(trainer.frequency_adapter).state_dict()
    ema_state = trainer.get_ema_checkpoint_state() if hasattr(trainer, "get_ema_checkpoint_state") else None
    if ema_state is not None:
        payload["ema"] = ema_state
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()
    torch.save(payload, path_obj)


def save_inference_checkpoint(
    path: str | os.PathLike[str],
    *,
    epoch: int,
    best_metric: Optional[float],
    config: Mapping[str, Any],
    trainer: Any,
    prefer_ema: Optional[bool] = None,
    metadata: Optional[Mapping[str, Any]] = None,
) -> None:
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)

    ema_state = trainer.get_ema_checkpoint_state() if hasattr(trainer, "get_ema_checkpoint_state") else None
    if prefer_ema is None:
        prefer_ema = bool(
            hasattr(trainer, "should_use_ema_for_eval")
            and trainer.should_use_ema_for_eval()
        )
    use_ema = bool(prefer_ema and isinstance(ema_state, Mapping))

    if use_ema:
        state_bundle = {
            "fusion_encoder": dict(ema_state["fusion_encoder"]),
            "prior_generator": dict(ema_state["prior_generator"]),
            "flow_unet": dict(ema_state["flow_unet"]),
        }
        if trainer.frequency_adapter is not None and isinstance(ema_state.get("frequency_adapter"), Mapping):
            state_bundle["frequency_adapter"] = dict(ema_state["frequency_adapter"])
        weights_source = "ema"
    else:
        state_bundle = {
            "fusion_encoder": unwrap_model(trainer.fusion_encoder).state_dict(),
            "prior_generator": unwrap_model(trainer.prior_generator).state_dict(),
            "flow_unet": unwrap_model(trainer.flow_unet).state_dict(),
        }
        if trainer.frequency_adapter is not None:
            state_bundle["frequency_adapter"] = unwrap_model(trainer.frequency_adapter).state_dict()
        weights_source = "live"

    payload: dict[str, Any] = {
        "checkpoint_kind": "inference_weights",
        "weights_source": weights_source,
        "epoch": int(epoch),
        "best_metric": None if best_metric is None else float(best_metric),
        "config": dict(config),
        **state_bundle,
    }
    if metadata is not None:
        payload["metadata"] = dict(metadata)
    torch.save(payload, path_obj)


def update_checkpoint_alias(
    alias_path: str | os.PathLike[str],
    *,
    target_path: str | os.PathLike[str],
) -> Path:
    alias = Path(alias_path)
    target = Path(target_path).expanduser().resolve()
    if not target.exists():
        raise FileNotFoundError(f"Cannot create checkpoint alias. Target does not exist: {target}")

    alias.parent.mkdir(parents=True, exist_ok=True)
    if alias.exists() or alias.is_symlink():
        alias.unlink()

    try:
        os.link(target, alias)
        return alias
    except OSError:
        try:
            relative_target = os.path.relpath(target, start=alias.parent)
            os.symlink(relative_target, alias)
            return alias
        except OSError:
            shutil.copy2(target, alias)
            return alias


def load_training_checkpoint(
    path: str | os.PathLike[str],
    *,
    trainer: Any,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    device: Optional[torch.device] = None,
    load_optimizer: bool = True,
    load_scheduler: bool = True,
) -> dict[str, Any]:
    checkpoint_path = str(Path(path).expanduser().resolve())
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device or "cpu",
        weights_only=False,
        mmap=True,
    )
    checkpoint_kind = str(checkpoint.get("checkpoint_kind", "training_full")).lower()
    if checkpoint_kind.startswith("inference") and (load_optimizer or load_scheduler):
        raise ValueError(
            "The requested checkpoint is inference-only and cannot restore optimizer/scheduler state. "
            "Resume from latest_model.pth for full training state, or use resume_mode=weights."
        )
    load_reports = {
        "fusion_encoder": load_state_dict_flex(
            unwrap_model(trainer.fusion_encoder),
            checkpoint["fusion_encoder"],
        ),
        "prior_generator": load_state_dict_flex(
            unwrap_model(trainer.prior_generator),
            checkpoint["prior_generator"],
        ),
        "flow_unet": load_state_dict_flex(
            unwrap_model(trainer.flow_unet),
            checkpoint["flow_unet"],
        ),
    }
    if trainer.frequency_adapter is not None and "frequency_adapter" in checkpoint:
        load_reports["frequency_adapter"] = load_state_dict_flex(
            unwrap_model(trainer.frequency_adapter),
            checkpoint["frequency_adapter"],
        )
    if hasattr(trainer, "load_ema_checkpoint_state"):
        trainer.load_ema_checkpoint_state(checkpoint.get("ema", {}))
    if load_optimizer and "optimizer" in checkpoint:
        try:
            trainer.optimizer.load_state_dict(checkpoint["optimizer"])
        except (ValueError, RuntimeError) as exc:
            raise ValueError(
                "Failed to restore optimizer state. The checkpoint weights were loaded, "
                "but the optimizer layout no longer matches the current architecture. "
                "Resume with resume_mode=weights or set resume_weights_only=true."
            ) from exc
    if load_scheduler and scheduler is not None and "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])
    checkpoint["_load_report"] = load_reports
    return checkpoint


def inspect_checkpoint_kind(
    path: str | os.PathLike[str],
    *,
    device: Optional[torch.device] = None,
) -> str:
    checkpoint_path = str(Path(path).expanduser().resolve())
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device or "cpu",
        weights_only=False,
        mmap=True,
    )
    return str(checkpoint.get("checkpoint_kind", "training_full")).lower()


def resolve_resume_checkpoint(
    run_dir: Path,
    *,
    explicit_path: Optional[str] = None,
    auto_resume: bool = False,
) -> Optional[Path]:
    if explicit_path:
        checkpoint_path = Path(explicit_path).expanduser().resolve()
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {checkpoint_path}")
        return checkpoint_path
    latest_checkpoint = resolve_checkpoint_in_run_dir(run_dir, "latest_model.pth")
    if auto_resume and latest_checkpoint.exists():
        return latest_checkpoint
    return None


def load_inference_checkpoint(
    path: str | os.PathLike[str],
    *,
    components: PriorFMComponents,
    device: Optional[torch.device] = None,
    prefer_ema: Optional[bool] = None,
) -> dict[str, Any]:
    checkpoint_path = str(Path(path).expanduser().resolve())
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device or "cpu",
        weights_only=False,
        mmap=True,
    )
    ema_bundle = checkpoint.get("ema") if isinstance(checkpoint.get("ema"), dict) else None
    if prefer_ema is None:
        prefer_ema = bool(ema_bundle and ema_bundle.get("use_for_eval", False))

    def _resolve_state(name: str) -> Mapping[str, Any]:
        if prefer_ema and ema_bundle is not None and isinstance(ema_bundle.get(name), dict):
            return ema_bundle[name]
        return checkpoint[name]

    load_reports = {
        "fusion_encoder": load_state_dict_flex(
            unwrap_model(components.fusion_encoder),
            _resolve_state("fusion_encoder"),
        ),
        "prior_generator": load_state_dict_flex(
            unwrap_model(components.prior_generator),
            _resolve_state("prior_generator"),
        ),
        "flow_unet": load_state_dict_flex(
            unwrap_model(components.flow_unet),
            _resolve_state("flow_unet"),
        ),
    }
    if components.frequency_adapter is not None:
        if prefer_ema and ema_bundle is not None and isinstance(ema_bundle.get("frequency_adapter"), dict):
            load_reports["frequency_adapter"] = load_state_dict_flex(
                unwrap_model(components.frequency_adapter),
                ema_bundle["frequency_adapter"],
            )
        elif "frequency_adapter" in checkpoint:
            load_reports["frequency_adapter"] = load_state_dict_flex(
                unwrap_model(components.frequency_adapter),
                checkpoint["frequency_adapter"],
            )
    checkpoint["_load_report"] = load_reports
    return checkpoint


def normalize_for_display(image: torch.Tensor) -> np.ndarray:
    x = image.detach().float().cpu().numpy()
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x_min = float(np.min(x))
    x_max = float(np.max(x))
    if x_max > x_min:
        x = (x - x_min) / (x_max - x_min)
    else:
        x = np.zeros_like(x, dtype=np.float32)
    return x.astype(np.float32, copy=False)


def _display_tensor_matches_reference(
    image: torch.Tensor,
    reference: torch.Tensor,
    *,
    atol: float = 1e-7,
    rtol: float = 1e-6,
) -> bool:
    if tuple(image.shape) != tuple(reference.shape):
        return False
    return bool(
        torch.allclose(
            image.detach(),
            reference.detach(),
            atol=float(atol),
            rtol=float(rtol),
        )
    )


def _resolve_visualization_modality_names(
    batch: Mapping[str, Any],
    *,
    sample_index: int,
    max_inputs: Optional[int],
) -> list[str]:
    inputs = batch.get("inputs")
    if not isinstance(inputs, Mapping) or not inputs:
        return []

    ordered_names = [str(name) for name in inputs.keys()]
    if not ordered_names:
        return []

    normalized_to_ordered = {
        normalize_modality_name(str(name)): str(name)
        for name in ordered_names
    }

    def _limit(names: list[str]) -> list[str]:
        if max_inputs is None:
            return names
        return names[: max(1, int(max_inputs))]

    meta = batch.get("meta")
    if isinstance(meta, Mapping):
        source_modalities_text = meta.get("source_modalities_text")
        if isinstance(source_modalities_text, Sequence) and not isinstance(
            source_modalities_text,
            (str, bytes),
        ) and sample_index < len(source_modalities_text):
            raw_text = source_modalities_text[sample_index]
            if isinstance(raw_text, str) and raw_text.strip():
                resolved_names: list[str] = []
                for token in raw_text.split("+"):
                    normalized = normalize_modality_name(token.strip())
                    ordered_name = normalized_to_ordered.get(normalized)
                    if ordered_name is not None and ordered_name not in resolved_names:
                        resolved_names.append(ordered_name)
                if resolved_names:
                    return _limit(resolved_names)

    avail_mask = batch.get("avail_mask")
    active_names: list[str] = []
    if isinstance(avail_mask, torch.Tensor) and avail_mask.ndim >= 2 and sample_index < avail_mask.shape[0]:
        sample_mask = avail_mask[sample_index]
        for modality_name in ordered_names:
            try:
                modality_id = ModalityRegistry.get_id(modality_name)
            except ValueError:
                continue
            if modality_id < sample_mask.shape[0] and float(sample_mask[modality_id].item()) > 0.5:
                active_names.append(modality_name)
        if active_names:
            return _limit(active_names)

    nonzero_names: list[str] = []
    for modality_name in ordered_names:
        tensor = inputs.get(modality_name)
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 4 or sample_index >= tensor.shape[0]:
            continue
        sample_tensor = tensor[sample_index]
        if sample_tensor.ndim != 3:
            continue
        center_slice = sample_tensor[sample_tensor.shape[0] // 2]
        if bool(torch.count_nonzero(center_slice).item() > 0):
            nonzero_names.append(modality_name)
    if nonzero_names:
        return _limit(nonzero_names)
    return _limit(ordered_names)


def _resolve_visualization_target_name(
    batch: Mapping[str, Any],
    *,
    sample_index: int,
) -> Optional[str]:
    meta = batch.get("meta")
    if isinstance(meta, Mapping):
        target_modality = meta.get("target_modality")
        if isinstance(target_modality, Sequence) and not isinstance(target_modality, (str, bytes)):
            if sample_index < len(target_modality):
                raw_name = target_modality[sample_index]
                if isinstance(raw_name, str) and raw_name.strip():
                    return str(raw_name).upper()
        elif isinstance(target_modality, str) and target_modality.strip():
            return str(target_modality).upper()
    return None


def _resolve_visualization_crop_slices(
    images: list[torch.Tensor],
    *,
    margin_ratio: float = 0.08,
    min_margin: int = 6,
) -> tuple[slice, slice]:
    reference_shape: Optional[tuple[int, int]] = None
    foreground_union: Optional[np.ndarray] = None

    for image in images:
        if not isinstance(image, torch.Tensor):
            continue
        array = image.detach().float().cpu().numpy()
        array = np.squeeze(np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0))
        if array.ndim != 2:
            continue
        if reference_shape is None:
            reference_shape = (int(array.shape[0]), int(array.shape[1]))
            foreground_union = np.zeros(reference_shape, dtype=bool)
        if reference_shape != (int(array.shape[0]), int(array.shape[1])) or foreground_union is None:
            continue

        magnitude = np.abs(array)
        max_value = float(np.max(magnitude))
        if max_value <= 0.0:
            continue
        threshold = max(1e-6, max_value * 0.03)
        foreground_union |= magnitude > threshold

    if reference_shape is None or foreground_union is None or not np.any(foreground_union):
        if reference_shape is None:
            return slice(0, 1), slice(0, 1)
        return slice(0, reference_shape[0]), slice(0, reference_shape[1])

    row_indices = np.where(np.any(foreground_union, axis=1))[0]
    col_indices = np.where(np.any(foreground_union, axis=0))[0]
    row_start = int(row_indices[0])
    row_stop = int(row_indices[-1]) + 1
    col_start = int(col_indices[0])
    col_stop = int(col_indices[-1]) + 1

    crop_height = max(1, row_stop - row_start)
    crop_width = max(1, col_stop - col_start)
    row_margin = max(int(round(crop_height * margin_ratio)), int(min_margin))
    col_margin = max(int(round(crop_width * margin_ratio)), int(min_margin))

    row_slice = slice(max(0, row_start - row_margin), min(reference_shape[0], row_stop + row_margin))
    col_slice = slice(max(0, col_start - col_margin), min(reference_shape[1], col_stop + col_margin))
    return row_slice, col_slice


def _crop_for_display(
    image: torch.Tensor,
    *,
    row_slice: slice,
    col_slice: slice,
) -> torch.Tensor:
    if not isinstance(image, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor for display crop, got {type(image)!r}.")
    if image.ndim != 2:
        raise ValueError(f"Expected 2D tensor for display crop, got {tuple(image.shape)}.")
    return image[row_slice, col_slice]


def _auto_crop_display_image(
    image: torch.Tensor,
    *,
    fallback_images: Optional[list[torch.Tensor]] = None,
) -> torch.Tensor:
    crop_row_slice, crop_col_slice = _resolve_visualization_crop_slices(
        [image] + list(fallback_images or [])
    )
    return _crop_for_display(
        image,
        row_slice=crop_row_slice,
        col_slice=crop_col_slice,
    )


def _visualization_panel_size(
    *,
    row_slice: slice,
    col_slice: slice,
    base_width: float = 3.2,
    base_height: float = 3.8,
) -> tuple[float, float]:
    crop_height = max(1, int(row_slice.stop) - int(row_slice.start))
    crop_width = max(1, int(col_slice.stop) - int(col_slice.start))
    aspect = float(crop_width) / float(crop_height)
    panel_width = base_width * max(0.9, min(1.6, aspect))
    panel_height = base_height * max(0.9, min(1.5, 1.0 / max(1e-6, aspect)))
    return panel_width, panel_height


def _get_matplotlib_pyplot():
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - depends on runtime environment
        raise RuntimeError(
            "matplotlib is required for visualization helpers, but it could not be imported."
        ) from exc
    return plt


def _compute_visualization_scores(batch: Mapping[str, Any]) -> Optional[torch.Tensor]:
    scores: Optional[torch.Tensor] = None

    inputs = batch.get("inputs")
    if isinstance(inputs, Mapping):
        for tensor in inputs.values():
            if not isinstance(tensor, torch.Tensor) or tensor.ndim != 4:
                continue
            center_slice = tensor[:, tensor.shape[1] // 2]
            modality_score = center_slice.ne(0).float().mean(dim=(-2, -1))
            scores = modality_score if scores is None else (scores + modality_score)

    target = batch.get("target")
    if isinstance(target, torch.Tensor) and target.ndim == 4:
        target_score = target[:, 0].ne(0).float().mean(dim=(-2, -1))
        scores = target_score if scores is None else (scores + target_score)

    roi_mask = batch.get("roi_mask")
    if isinstance(roi_mask, torch.Tensor) and roi_mask.ndim == 4:
        roi_score = roi_mask[:, 0].gt(0).float().mean(dim=(-2, -1))
        scores = roi_score if scores is None else (scores + 2.0 * roi_score)

    z_center_score = _compute_visualization_z_center_scores(batch)
    if z_center_score is not None:
        z_bonus = VISUALIZATION_Z_CENTER_WEIGHT * z_center_score
        scores = z_bonus if scores is None else (scores + z_bonus)

    return scores


def _resolve_visualization_meta_tensor(
    batch: Mapping[str, Any],
    key: str,
    *,
    batch_size: int,
) -> Optional[torch.Tensor]:
    meta = batch.get("meta")
    if not isinstance(meta, Mapping):
        return None

    value = meta.get(key)
    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            return value.float().repeat(int(batch_size))
        if int(value.shape[0]) == int(batch_size):
            return value.float()
        return None

    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) != int(batch_size):
            return None
        try:
            return torch.tensor([float(item) for item in value], dtype=torch.float32)
        except (TypeError, ValueError):
            return None

    if value is None:
        return None

    try:
        scalar_value = float(value)
    except (TypeError, ValueError):
        return None
    return torch.full((int(batch_size),), scalar_value, dtype=torch.float32)


def _compute_visualization_z_center_scores(batch: Mapping[str, Any]) -> Optional[torch.Tensor]:
    batch_size = _resolve_visualization_batch_size(batch)
    if batch_size <= 0:
        return None

    slice_idx = _resolve_visualization_meta_tensor(batch, "slice_idx", batch_size=batch_size)
    slice_count = _resolve_visualization_meta_tensor(batch, "slice_count", batch_size=batch_size)
    if slice_idx is None or slice_count is None:
        return None

    slice_count = torch.clamp(slice_count, min=1.0)
    z_relative = torch.clamp((slice_idx + 0.5) / slice_count, min=0.0, max=1.0)
    center_distance = torch.abs(z_relative - 0.5)
    return torch.clamp(
        1.0 - (center_distance / float(VISUALIZATION_Z_CENTER_WIDTH)),
        min=0.0,
        max=1.0,
    )


def compute_case_brain_slice_scores(
    case: Mapping[str, Any],
    *,
    modality_names: Optional[list[str]] = None,
    threshold: float = 1e-6,
) -> np.ndarray:
    volumes = case.get("volumes")
    if isinstance(volumes, Mapping) and volumes:
        normalized_to_name = {
            normalize_modality_name(str(name)): str(name)
            for name in volumes
        }
        selected_names: list[str] = []
        if modality_names:
            for modality_name in modality_names:
                resolved_name = normalized_to_name.get(
                    normalize_modality_name(str(modality_name))
                )
                if resolved_name is not None and resolved_name not in selected_names:
                    selected_names.append(resolved_name)
        if not selected_names:
            selected_names = [str(name) for name in volumes]

        union_mask: Optional[np.ndarray] = None
        for modality_name in selected_names:
            volume = np.asarray(volumes[modality_name])
            if volume.ndim != 3:
                continue
            mask = np.abs(volume) > float(threshold)
            if union_mask is None:
                union_mask = np.zeros(mask.shape, dtype=bool)
            if union_mask.shape != mask.shape:
                continue
            union_mask |= mask

        if union_mask is not None:
            return union_mask.mean(axis=(0, 1)).astype(np.float32, copy=False)

    seg_volume = np.asarray(case.get("seg_volume"))
    if seg_volume.ndim == 3:
        return (seg_volume > 0).mean(axis=(0, 1)).astype(np.float32, copy=False)
    return np.zeros((1,), dtype=np.float32)


def choose_case_brain_rich_slice_index(
    case: Mapping[str, Any],
    *,
    modality_names: Optional[list[str]] = None,
    threshold: float = 1e-6,
) -> tuple[int, float]:
    scores = compute_case_brain_slice_scores(
        case,
        modality_names=modality_names,
        threshold=threshold,
    )
    if scores.ndim != 1 or scores.size == 0:
        return 0, 0.0
    best_idx = int(np.argmax(scores))
    return best_idx, float(scores[best_idx])


def select_visualization_batch(
    dataloader: Any,
    *,
    scan_batches: int = 8,
) -> tuple[Optional[Mapping[str, Any]], int]:
    scan_batch_indices = _resolve_visualization_scan_batch_indices(
        dataloader,
        scan_batches=scan_batches,
    )
    best_batch: Optional[Mapping[str, Any]] = None
    best_sample_index = 0
    best_score = float("-inf")

    for batch_index, batch in enumerate(dataloader):
        if scan_batch_indices is not None:
            if batch_index > scan_batch_indices[-1]:
                break
            if batch_index not in scan_batch_indices:
                continue
        elif batch_index >= max(1, int(scan_batches)):
            break

        scores = _compute_visualization_scores(batch)
        if scores is None or scores.numel() == 0:
            if best_batch is None:
                best_batch = batch
            continue

        sample_index = int(torch.argmax(scores).item())
        score = float(scores[sample_index].item())
        if best_batch is None or score > best_score:
            best_batch = batch
            best_sample_index = sample_index
            best_score = score

    return best_batch, best_sample_index


def select_visualization_indices(
    batch: Mapping[str, Any],
    *,
    max_samples: int = 4,
) -> list[int]:
    scores = _compute_visualization_scores(batch)
    if scores is None or scores.numel() == 0:
        return [0]

    k = min(max(1, int(max_samples)), int(scores.numel()))
    ranked = torch.argsort(scores, descending=True)
    return [int(index.item()) for index in ranked[:k]]


def _resolve_visualization_batch_size(batch: Mapping[str, Any]) -> int:
    inputs = batch.get("inputs")
    if isinstance(inputs, Mapping):
        for tensor in inputs.values():
            if isinstance(tensor, torch.Tensor) and tensor.ndim >= 1:
                return int(tensor.shape[0])

    for key in ("target", "roi_mask", "seg_mask", "target_modality_id", "avail_mask"):
        value = batch.get(key)
        if isinstance(value, torch.Tensor) and value.ndim >= 1:
            return int(value.shape[0])

    meta = batch.get("meta")
    if isinstance(meta, Mapping):
        for value in meta.values():
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                return int(len(value))
    return 0


def _subset_visualization_batch_value(
    value: Any,
    *,
    sample_index: int,
    batch_size: int,
) -> Any:
    if isinstance(value, torch.Tensor):
        if value.ndim >= 1 and int(value.shape[0]) == int(batch_size):
            index_tensor = torch.tensor([int(sample_index)], device=value.device, dtype=torch.long)
            return value.index_select(0, index_tensor)
        return value

    if isinstance(value, Mapping):
        return {
            key: _subset_visualization_batch_value(
                item,
                sample_index=sample_index,
                batch_size=batch_size,
            )
            for key, item in value.items()
        }

    if isinstance(value, list):
        if len(value) == batch_size:
            return [value[int(sample_index)]]
        return list(value)

    if isinstance(value, tuple):
        if len(value) == batch_size:
            return (value[int(sample_index)],)
        return tuple(value)

    return value


def extract_visualization_batch_sample(
    batch: Mapping[str, Any],
    *,
    sample_index: int,
) -> Mapping[str, Any]:
    batch_size = _resolve_visualization_batch_size(batch)
    if batch_size <= 0:
        raise ValueError("Unable to infer batch size for visualization sample extraction.")
    if not 0 <= int(sample_index) < batch_size:
        raise IndexError(f"sample_index must be in [0, {batch_size - 1}], got {sample_index}.")
    return {
        key: _subset_visualization_batch_value(
            value,
            sample_index=int(sample_index),
            batch_size=batch_size,
        )
        for key, value in batch.items()
    }


def _merge_visualization_batch_values(values: Sequence[Any]) -> Any:
    if not values:
        raise ValueError("values cannot be empty.")

    first = values[0]
    if isinstance(first, torch.Tensor):
        if first.ndim == 0:
            return first
        return torch.cat([value for value in values], dim=0)

    if isinstance(first, Mapping):
        return {
            key: _merge_visualization_batch_values([value[key] for value in values])
            for key in first.keys()
        }

    if isinstance(first, list):
        merged: list[Any] = []
        for value in values:
            merged.extend(list(value))
        return merged

    if isinstance(first, tuple):
        merged_items: list[Any] = []
        for value in values:
            merged_items.extend(list(value))
        return tuple(merged_items)

    return first


def merge_visualization_batches(batch_samples: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    if not batch_samples:
        raise ValueError("batch_samples cannot be empty.")
    keys = list(batch_samples[0].keys())
    return {
        key: _merge_visualization_batch_values([batch_sample[key] for batch_sample in batch_samples])
        for key in keys
    }


def _resolve_visualization_meta_value(
    batch: Mapping[str, Any],
    key: str,
    *,
    sample_index: int,
) -> Any:
    meta = batch.get("meta")
    if not isinstance(meta, Mapping):
        return None
    value = meta.get(key)
    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            return value.item()
        if 0 <= int(sample_index) < int(value.shape[0]):
            return value[int(sample_index)].item()
        return None
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if 0 <= int(sample_index) < len(value):
            return value[int(sample_index)]
        return None
    return value


def extract_visualization_sample_metadata(
    batch: Mapping[str, Any],
    *,
    sample_index: int,
    score: Optional[float] = None,
) -> dict[str, Any]:
    subject_id = _resolve_visualization_meta_value(batch, "subject_id", sample_index=sample_index)
    slice_idx = _resolve_visualization_meta_value(batch, "slice_idx", sample_index=sample_index)
    slice_count = _resolve_visualization_meta_value(batch, "slice_count", sample_index=sample_index)
    z_relative = _resolve_visualization_meta_value(batch, "z_relative", sample_index=sample_index)
    source_modalities = _resolve_visualization_meta_value(
        batch,
        "source_modalities_text",
        sample_index=sample_index,
    )
    target_modality = _resolve_visualization_meta_value(
        batch,
        "target_modality",
        sample_index=sample_index,
    )
    resolved_slice_count = None if slice_count is None else int(slice_count)
    resolved_z_relative = None if z_relative is None else float(z_relative)
    if (
        resolved_z_relative is None
        and slice_idx is not None
        and resolved_slice_count is not None
        and resolved_slice_count > 0
    ):
        resolved_z_relative = float((int(slice_idx) + 0.5) / float(resolved_slice_count))
    return {
        "subject_id": None if subject_id is None else str(subject_id),
        "slice_idx": None if slice_idx is None else int(slice_idx),
        "slice_count": resolved_slice_count,
        "z_relative": resolved_z_relative,
        "source_modalities_text": None if source_modalities is None else str(source_modalities),
        "target_modality": None if target_modality is None else str(target_modality),
        "score": None if score is None else float(score),
    }


def select_visualization_samples(
    dataloader: Any,
    *,
    scan_batches: int = 8,
    max_samples: int = 2,
) -> tuple[Optional[Mapping[str, Any]], list[dict[str, Any]]]:
    scan_batch_indices = _resolve_visualization_scan_batch_indices(
        dataloader,
        scan_batches=scan_batches,
    )
    max_selected = max(1, int(max_samples))
    candidates: list[tuple[float, int, int, Mapping[str, Any], dict[str, Any]]] = []

    for batch_index, batch in enumerate(dataloader):
        if scan_batch_indices is not None:
            if batch_index > scan_batch_indices[-1]:
                break
            if batch_index not in scan_batch_indices:
                continue
        elif batch_index >= max(1, int(scan_batches)):
            break

        batch_size = _resolve_visualization_batch_size(batch)
        if batch_size <= 0:
            continue

        scores = _compute_visualization_scores(batch)
        if scores is None or scores.numel() == 0:
            scores = torch.zeros(batch_size, dtype=torch.float32)

        for sample_index in range(batch_size):
            score = float(scores[sample_index].item()) if sample_index < int(scores.numel()) else 0.0
            metadata = extract_visualization_sample_metadata(
                batch,
                sample_index=sample_index,
                score=score,
            )
            candidates.append((score, batch_index, sample_index, batch, metadata))

    if not candidates:
        return None, []

    candidates.sort(
        key=lambda item: (
            _visualization_z_sort_key(item[4]),
            -float(item[0]),
            int(item[1]),
            int(item[2]),
        )
    )
    selected_samples: list[Mapping[str, Any]] = []
    selected_metadata: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()

    for score, _, sample_index, batch, metadata in candidates:
        unique_key = (
            metadata.get("subject_id"),
            metadata.get("slice_idx"),
            metadata.get("source_modalities_text"),
            metadata.get("target_modality"),
        )
        if unique_key in seen_keys:
            continue
        seen_keys.add(unique_key)
        selected_samples.append(extract_visualization_batch_sample(batch, sample_index=sample_index))
        selected_metadata.append(
            {
                **metadata,
                "score": float(score),
            }
        )
        if len(selected_samples) >= max_selected:
            break

    if not selected_samples:
        score, _, sample_index, batch, metadata = candidates[0]
        selected_samples.append(extract_visualization_batch_sample(batch, sample_index=sample_index))
        selected_metadata.append(
            {
                **metadata,
                "score": float(score),
            }
        )

    return merge_visualization_batches(selected_samples), selected_metadata


def _resolve_visualization_scan_batch_indices(
    dataloader: Any,
    *,
    scan_batches: int,
) -> Optional[list[int]]:
    max_batches = max(1, int(scan_batches))
    try:
        total_batches = int(len(dataloader))
    except (TypeError, ValueError):
        return None

    if total_batches <= 0 or total_batches <= max_batches:
        return None

    indices = np.linspace(0, total_batches - 1, num=max_batches)
    ordered: list[int] = []
    seen: set[int] = set()
    for value in indices:
        batch_index = int(round(float(value)))
        batch_index = max(0, min(total_batches - 1, batch_index))
        if batch_index in seen:
            continue
        seen.add(batch_index)
        ordered.append(batch_index)
    return ordered or None


def _visualization_z_sort_key(metadata: Mapping[str, Any]) -> tuple[int, float]:
    z_relative = metadata.get("z_relative")
    if z_relative is None:
        return (1, float("inf"))

    z_relative = float(z_relative)
    center_distance = abs(z_relative - 0.5)
    outside_center_band = 0 if 0.30 <= z_relative <= 0.70 else 1
    return (outside_center_band, center_distance)


def create_validation_figure(
    batch: Mapping[str, Any],
    sampling_output: PriorFMSamplingOutput,
    *,
    sample_index: int = 0,
    sample_indices: Optional[list[int]] = None,
    max_inputs: Optional[int] = None,
    row_labels: Optional[list[str]] = None,
    figure_title: Optional[str] = None,
) -> Figure:
    plt = _get_matplotlib_pyplot()
    inputs = batch["inputs"]
    resolved_sample_indices = (
        [int(sample_index)] if sample_indices is None or len(sample_indices) == 0 else [int(idx) for idx in sample_indices]
    )
    input_limit = None if max_inputs is None else max(1, int(max_inputs))
    modality_names: list[str] = []
    seen_modalities: set[str] = set()
    for current_index in resolved_sample_indices:
        for modality_name in _resolve_visualization_modality_names(
            batch,
            sample_index=current_index,
            max_inputs=input_limit,
        ):
            if modality_name in seen_modalities:
                continue
            seen_modalities.add(modality_name)
            modality_names.append(modality_name)
            if input_limit is not None and len(modality_names) >= input_limit:
                break
        if input_limit is not None and len(modality_names) >= input_limit:
            break

    first_target_slice = batch["target"][resolved_sample_indices[0], 0]
    crop_row_slice, crop_col_slice = _resolve_visualization_crop_slices([first_target_slice])
    ncols = len(modality_names) + 3
    panel_width, panel_height = _visualization_panel_size(
        row_slice=crop_row_slice,
        col_slice=crop_col_slice,
    )
    num_rows = len(resolved_sample_indices)
    figure, axes = plt.subplots(
        num_rows,
        ncols,
        figsize=(panel_width * ncols, panel_height * num_rows),
    )
    if num_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, current_index in enumerate(resolved_sample_indices):
        active_modality_names = set(
            _resolve_visualization_modality_names(
                batch,
                sample_index=current_index,
                max_inputs=input_limit,
            )
        )
        target_name = _resolve_visualization_target_name(batch, sample_index=current_index)
        target_slice = batch["target"][current_index, 0]
        crop_sources = []
        for modality_name in modality_names:
            if modality_name not in active_modality_names:
                continue
            modality_tensor = inputs[modality_name][current_index]
            if modality_tensor.ndim != 3:
                raise ValueError(
                    f"Expected modality tensor [C, H, W], got {tuple(modality_tensor.shape)}."
                )
            crop_sources.append(modality_tensor[modality_tensor.shape[0] // 2])
        crop_row_slice, crop_col_slice = _resolve_visualization_crop_slices(
            crop_sources + [target_slice]
        )

        axis_idx = 0
        for modality_name in modality_names:
            axes[row_idx, axis_idx].axis("off")
            if row_idx == 0:
                axes[row_idx, axis_idx].set_title(f"Input:{modality_name}")
            if modality_name in active_modality_names:
                modality_tensor = inputs[modality_name][current_index]
                center_slice = modality_tensor[modality_tensor.shape[0] // 2]
                axes[row_idx, axis_idx].imshow(
                    normalize_for_display(
                        _crop_for_display(
                            center_slice,
                            row_slice=crop_row_slice,
                            col_slice=crop_col_slice,
                        )
                    ),
                    cmap="gray",
                )
            axis_idx += 1

        axes[row_idx, axis_idx].imshow(
            normalize_for_display(
                _crop_for_display(
                    sampling_output.coarse_prior[current_index, 0],
                    row_slice=crop_row_slice,
                    col_slice=crop_col_slice,
                )
            ),
            cmap="gray",
        )
        axes[row_idx, axis_idx].axis("off")
        if row_idx == 0:
            axes[row_idx, axis_idx].set_title(
                f"Coarse Prior ({target_name})" if target_name is not None else "Coarse Prior"
            )
        axis_idx += 1

        axes[row_idx, axis_idx].imshow(
            normalize_for_display(
                _crop_for_display(
                    sampling_output.sample[current_index, 0],
                    row_slice=crop_row_slice,
                    col_slice=crop_col_slice,
                )
            ),
            cmap="gray",
        )
        axes[row_idx, axis_idx].axis("off")
        if row_idx == 0:
            generated_title = (
                f"Generated ({target_name})" if target_name is not None else "Generated"
            )
            if _display_tensor_matches_reference(
                sampling_output.sample[current_index],
                sampling_output.coarse_prior[current_index],
            ):
                generated_title += " [= Coarse Prior]"
            axes[row_idx, axis_idx].set_title(
                generated_title
            )
        axis_idx += 1

        axes[row_idx, axis_idx].imshow(
            normalize_for_display(
                _crop_for_display(
                    target_slice,
                    row_slice=crop_row_slice,
                    col_slice=crop_col_slice,
                )
            ),
            cmap="gray",
        )
        axes[row_idx, axis_idx].axis("off")
        if row_idx == 0:
            axes[row_idx, axis_idx].set_title(
                f"Target ({target_name})" if target_name is not None else "Target"
            )

        if row_labels is not None and row_idx < len(row_labels):
            axes[row_idx, 0].set_ylabel(
                str(row_labels[row_idx]),
                rotation=0,
                ha="right",
                va="center",
                fontsize=8,
                labelpad=36,
            )

    if figure_title:
        figure.suptitle(str(figure_title), fontsize=12)
        figure.tight_layout(pad=0.6, w_pad=0.4, h_pad=0.6, rect=(0.0, 0.0, 1.0, 0.98))
    else:
        figure.tight_layout(pad=0.6, w_pad=0.4, h_pad=0.6)
    return figure


def create_solver_steps_figure(
    batch: Mapping[str, Any],
    sampling_output: PriorFMSamplingOutput,
    *,
    sample_indices: list[int],
    max_inputs: Optional[int] = None,
    row_labels: Optional[list[str]] = None,
    figure_title: Optional[str] = None,
) -> Figure:
    plt = _get_matplotlib_pyplot()
    trajectory = sampling_output.trajectory
    if not trajectory:
        raise ValueError("Sampling output does not contain a trajectory.")

    input_limit = None if max_inputs is None else max(1, int(max_inputs))
    num_rows = len(sample_indices)
    modality_names: list[str] = []
    seen_modalities: set[str] = set()
    for sample_index in sample_indices:
        for modality_name in _resolve_visualization_modality_names(
            batch,
            sample_index=sample_index,
            max_inputs=input_limit,
        ):
            if modality_name in seen_modalities:
                continue
            seen_modalities.add(modality_name)
            modality_names.append(modality_name)
            if input_limit is not None and len(modality_names) >= input_limit:
                break
        if input_limit is not None and len(modality_names) >= input_limit:
            break
    num_steps = len(trajectory)
    ncols = num_steps + len(modality_names) + 1
    step_matches_coarse = [
        all(
            _display_tensor_matches_reference(
                step_tensor[sample_index],
                sampling_output.coarse_prior[sample_index],
            )
            for sample_index in sample_indices
        )
        for step_tensor in trajectory
    ]

    figure, axes = plt.subplots(num_rows, ncols, figsize=(2.6 * ncols, 2.8 * num_rows))
    if num_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, sample_index in enumerate(sample_indices):
        active_modality_names = set(
            _resolve_visualization_modality_names(
                batch,
                sample_index=sample_index,
                max_inputs=input_limit,
            )
        )
        crop_sources = []
        for modality_name in modality_names:
            modality_tensor = batch["inputs"][modality_name][sample_index]
            if modality_tensor.ndim != 3:
                raise ValueError(
                    f"Expected modality tensor [C, H, W], got {tuple(modality_tensor.shape)}."
                )
            if modality_name in active_modality_names:
                crop_sources.append(modality_tensor[modality_tensor.shape[0] // 2])
        target_slice = batch["target"][sample_index, 0]
        crop_row_slice, crop_col_slice = _resolve_visualization_crop_slices(
            crop_sources + [target_slice]
        )
        col_idx = 0
        for step_index, step_tensor in enumerate(trajectory):
            axes[row_idx, col_idx].imshow(
                normalize_for_display(
                    _crop_for_display(
                        step_tensor[sample_index, 0],
                        row_slice=crop_row_slice,
                        col_slice=crop_col_slice,
                    )
                ),
                cmap="gray",
            )
            axes[row_idx, col_idx].axis("off")
            if row_idx == 0:
                title = f"Step {step_index}"
                if step_matches_coarse[step_index]:
                    title += " [= Coarse]"
                axes[row_idx, col_idx].set_title(title)
            col_idx += 1

        for modality_name in modality_names:
            axes[row_idx, col_idx].axis("off")
            if row_idx == 0:
                axes[row_idx, col_idx].set_title(f"Cond:{modality_name}")
            if modality_name in active_modality_names:
                modality_tensor = batch["inputs"][modality_name][sample_index]
                center_slice = modality_tensor[modality_tensor.shape[0] // 2]
                axes[row_idx, col_idx].imshow(
                    normalize_for_display(
                        _crop_for_display(
                            center_slice,
                            row_slice=crop_row_slice,
                            col_slice=crop_col_slice,
                        )
                    ),
                    cmap="gray",
                )
            col_idx += 1

        axes[row_idx, col_idx].imshow(
            normalize_for_display(
                _crop_for_display(
                    target_slice,
                    row_slice=crop_row_slice,
                    col_slice=crop_col_slice,
                )
            ),
            cmap="gray",
        )
        axes[row_idx, col_idx].axis("off")
        if row_idx == 0:
            axes[row_idx, col_idx].set_title("Target")

        if row_labels is not None and row_idx < len(row_labels):
            axes[row_idx, 0].set_ylabel(
                str(row_labels[row_idx]),
                rotation=0,
                ha="right",
                va="center",
                fontsize=8,
                labelpad=36,
            )

    if figure_title:
        figure.suptitle(str(figure_title), fontsize=12)
        figure.tight_layout(pad=0.5, w_pad=0.3, h_pad=0.4, rect=(0.0, 0.0, 1.0, 0.98))
    else:
        figure.tight_layout(pad=0.5, w_pad=0.3, h_pad=0.4)
    return figure


def restore_cropped_slice_to_shape(
    slice_image: np.ndarray,
    *,
    original_hw: tuple[int, int],
    crop_size: tuple[int, int],
) -> np.ndarray:
    """
    Invert the dataset center-crop/center-pad operation as far as possible.

    If the original image was larger than crop_size, the synthesized crop is placed back into
    the center of a zero canvas with the original size.
    If the original image was smaller than crop_size, the padded border is cropped away.
    """
    original_h, original_w = (int(original_hw[0]), int(original_hw[1]))
    crop_h, crop_w = (int(crop_size[0]), int(crop_size[1]))
    restored = np.asarray(slice_image, dtype=np.float32)

    if original_h < crop_h:
        start_h = (crop_h - original_h) // 2
        restored = restored[start_h : start_h + original_h, :]
    elif original_h > crop_h:
        canvas = np.zeros((original_h, restored.shape[1]), dtype=np.float32)
        start_h = (original_h - crop_h) // 2
        canvas[start_h : start_h + crop_h, :] = restored
        restored = canvas

    if original_w < crop_w:
        start_w = (crop_w - original_w) // 2
        restored = restored[:, start_w : start_w + original_w]
    elif original_w > crop_w:
        canvas = np.zeros((restored.shape[0], original_w), dtype=np.float32)
        start_w = (original_w - crop_w) // 2
        canvas[:, start_w : start_w + crop_w] = restored
        restored = canvas

    return restored.astype(np.float32, copy=False)


def restore_priorfm_slice_to_full_volume(
    slice_image: np.ndarray,
    *,
    case: Mapping[str, Any],
    slice_idx: int,
    crop_size: tuple[int, int],
) -> tuple[np.ndarray, int]:
    """
    Restore a model-output 2D slice into the original full-resolution subject volume space.

    Supports both:
      - raw BraTS dataset path (full slice -> crop/pad -> model)
      - pickle BraTS bottom path (bbox crop -> pad to target_hw -> model)
    """
    full_h, full_w, _ = (int(case["shape"][0]), int(case["shape"][1]), int(case["shape"][2]))
    if "bbox" not in case:
        restored = restore_cropped_slice_to_shape(
            slice_image,
            original_hw=(full_h, full_w),
            crop_size=crop_size,
        )
        return restored, int(slice_idx)

    bbox = case["bbox"]
    model_h, model_w = tuple(int(v) for v in case.get("model_hw", crop_size))
    bbox_h = int(bbox[0][1] - bbox[0][0])
    bbox_w = int(bbox[1][1] - bbox[1][0])

    restored_bbox = np.asarray(slice_image, dtype=np.float32)
    if restored_bbox.shape != (model_h, model_w):
        raise ValueError(
            f"Expected slice_image shape {(model_h, model_w)}, got {tuple(restored_bbox.shape)}."
        )

    if bbox_h < model_h:
        start_h = (model_h - bbox_h) // 2
        restored_bbox = restored_bbox[start_h : start_h + bbox_h, :]
    if bbox_w < model_w:
        start_w = (model_w - bbox_w) // 2
        restored_bbox = restored_bbox[:, start_w : start_w + bbox_w]

    full_slice = np.zeros((full_h, full_w), dtype=np.float32)
    full_slice[bbox[0][0] : bbox[0][1], bbox[1][0] : bbox[1][1]] = restored_bbox
    full_z = int(bbox[2][0] + slice_idx)
    return full_slice, full_z
