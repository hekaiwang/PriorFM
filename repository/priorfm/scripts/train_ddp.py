"""DDP training entrypoint for PriorFM."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Optional

if __package__ in {None, ""}:  # pragma: no cover - direct script execution support
    sys.path.append(str(Path(__file__).resolve().parents[2]))

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.parameter import UninitializedParameter
from torch.utils.data import DataLoader, DistributedSampler, Sampler, Subset
try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover - optional runtime dependency
    SummaryWriter = None

from priorfm.scripts._common import (
    DistributedHomogeneousTaskBatchSampler,
    PriorFMComponents,
    apply_source_count_validation_feedback,
    build_components,
    build_validation_subset,
    build_dataloader,
    build_dataset,
    build_sampler,
    build_stage_d_trainer,
    copy_config_snapshot,
    create_validation_figure,
    format_group_means_summary,
    create_solver_steps_figure,
    format_train_epoch_sampling_summary,
    format_task_pool_summary,
    format_validation_subset_summary,
    inspect_checkpoint_kind,
    load_training_checkpoint,
    load_yaml_config,
    resolve_weakest_group_label,
    resolve_train_epoch_sampling,
    resolve_device,
    resolve_resume_checkpoint,
    resolve_resume_weights_only,
    resolve_run_dir,
    resolve_weights_dir,
    save_json,
    save_inference_checkpoint,
    save_training_checkpoint,
    seed_everything,
    select_visualization_samples,
    summarize_dataset_task_pool,
    update_checkpoint_alias,
    unwrap_model,
)

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "configs" / "brats2021_train.yaml"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PriorFM with PyTorch DDP.")
    parser.add_argument(
        "--config_path",
        type=str,
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to the PriorFM YAML config.",
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="Optional run name override.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Optional explicit output directory override.",
    )
    parser.add_argument(
        "--resume_path",
        type=str,
        default=None,
        help="Optional checkpoint path to resume from.",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help="Optional data_args.data_dir override.",
    )
    parser.add_argument(
        "--train_subject_list",
        type=str,
        default=None,
        help="Optional training subject-list override.",
    )
    parser.add_argument(
        "--val_subject_list",
        type=str,
        default=None,
        help="Optional validation subject-list override.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional device override for non-DDP mode, e.g. cpu, cuda:0, auto.",
    )
    parser.add_argument(
        "--resume_mode",
        type=str,
        choices=("auto", "weights", "training"),
        default="auto",
        help="Override resume behavior: auto uses config, weights reloads only model weights, training resumes epoch/optimizer/scheduler state.",
    )
    return parser.parse_args()


def _log_metrics(
    writer: Any,
    metrics: Mapping[str, float],
    *,
    prefix: str,
    epoch: int,
) -> None:
    for name, value in metrics.items():
        writer.add_scalar(f"{prefix}/{name}", value, epoch)


def configure_file_logging(run_dir: Path) -> logging.Logger:
    logger = logging.getLogger("priorfm.train.ddp")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    file_handler = logging.FileHandler(run_dir / "train.log", mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def announce(message: str, *, logger: Optional[logging.Logger] = None, is_main: bool = True) -> None:
    if is_main:
        print(message)
    if logger is not None:
        logger.info(message)


def resolve_parallel_device_count(train_args: Mapping[str, Any], device: torch.device) -> int:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 1
    requested = train_args.get("devices", 1)
    if requested in {None, "auto"}:
        requested_count = torch.cuda.device_count()
    else:
        requested_count = max(1, int(requested))
    return max(1, min(requested_count, torch.cuda.device_count()))


def should_validate_epoch(
    epoch: int,
    *,
    dense_val_epochs: int,
    val_freq_after_dense: int,
    num_epochs: int,
    force_every_epoch: bool = False,
) -> bool:
    if force_every_epoch:
        return True
    if epoch <= dense_val_epochs:
        return True
    return epoch % max(1, val_freq_after_dense) == 0 or epoch == num_epochs


def should_save_periodic_checkpoint(
    epoch: int,
    *,
    save_every_epoch_until: int,
    checkpoint_every_n_epochs: int,
) -> bool:
    if epoch <= save_every_epoch_until:
        return True
    return checkpoint_every_n_epochs > 0 and epoch % checkpoint_every_n_epochs == 0


def _supports_dynamic_tasks(dataset: Any) -> bool:
    return callable(getattr(dataset, "get_all_valid_tasks", None)) and callable(
        getattr(dataset, "set_eval_task", None)
    )


def _resolve_task_pool_controller(dataset: Any) -> Optional[Any]:
    current = dataset
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if _supports_dynamic_tasks(current):
            return current
        current = getattr(current, "dataset", None)
    return None


def _notify_epoch_aware_dataset(dataset: Any, *, epoch: int, num_epochs: int) -> None:
    current = dataset
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        setter = getattr(current, "set_training_epoch", None)
        if callable(setter):
            setter(epoch, num_epochs)
            return
        current = getattr(current, "dataset", None)


def _average_metric_dicts(metric_dicts: list[Mapping[str, float]]) -> dict[str, float]:
    if not metric_dicts:
        return {}
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for metrics in metric_dicts:
        for name, value in metrics.items():
            totals[name] = totals.get(name, 0.0) + float(value)
            counts[name] = counts.get(name, 0) + 1
    return {
        name: totals[name] / float(max(1, counts[name]))
        for name in sorted(totals.keys())
    }


def _task_display_name(task: Mapping[str, Any]) -> str:
    sources = [str(modality).upper() for modality in task.get("sources", [])]
    target = str(task.get("target", "target")).upper()
    return f"{'+'.join(sources)}_to_{target}"


def _resolve_validation_sample_space_size(dataset: Any) -> int:
    controller = _resolve_task_pool_controller(dataset)
    backend = getattr(controller, "backend", None) if controller is not None else None
    if backend is not None:
        return int(len(backend))
    return int(len(dataset))


def _validate_epoch_with_task_macro(
    *,
    trainer: Any,
    dataset: Any,
    dataloader: Any,
    config: Mapping[str, Any],
    epoch: int,
    metric_name: str,
    logger: Optional[logging.Logger],
    is_main_process: bool,
    use_ddp: bool,
    rank: int,
    world_size: int,
    device: torch.device,
) -> tuple[dict[str, float], Optional[dict[str, Any]]]:
    controller = _resolve_task_pool_controller(dataset)
    if controller is None:
        metrics_local = trainer.validate_epoch(dataloader, epoch)
        return _reduce_metrics(metrics_local, use_ddp=use_ddp, device=device), None

    tasks = list(controller.get_all_valid_tasks())
    if len(tasks) <= 1:
        metrics_local = trainer.validate_epoch(dataloader, epoch)
        return _reduce_metrics(metrics_local, use_ddp=use_ddp, device=device), None

    announce(
        f"validation_mode epoch={epoch} mode=task_macro num_tasks={len(tasks)}",
        logger=logger,
        is_main=is_main_process,
    )
    task_metrics_list: list[dict[str, float]] = []
    task_context: list[dict[str, Any]] = []
    try:
        for task_idx, task in enumerate(tasks, start=1):
            controller.set_eval_task(task)
            task_loader, task_sampler = _build_ddp_dataloader(
                dataset,
                config=config,
                split="valid",
                use_ddp=use_ddp,
                rank=rank,
                world_size=world_size,
            )
            if task_sampler is not None and hasattr(task_sampler, "set_epoch"):
                task_sampler.set_epoch(epoch)
            task_metrics_local = trainer.validate_epoch(task_loader, epoch)
            task_metrics = _reduce_metrics(task_metrics_local, use_ddp=use_ddp, device=device)
            task_metrics_list.append(task_metrics)
            checkpoint_value = task_metrics.get(metric_name)
            subject_psnr = task_metrics.get("subject_sampled_psnr", task_metrics.get("sampled_psnr"))
            announce(
                f"validation_task epoch={epoch} task={task_idx}/{len(tasks)} "
                f"name={_task_display_name(task)} "
                f"{metric_name}={float(checkpoint_value) if checkpoint_value is not None else float('nan'):.4f} "
                f"subject_psnr={float(subject_psnr) if subject_psnr is not None else float('nan'):.4f}",
                logger=logger,
                is_main=is_main_process,
            )
            task_context.append(
                {
                    "task": {
                        "sources": [str(modality) for modality in task.get("sources", [])],
                        "target": str(task.get("target")),
                    },
                    "metrics": {name: float(value) for name, value in task_metrics.items()},
                }
            )
    finally:
        clear_eval_task = getattr(controller, "clear_eval_task", None)
        if callable(clear_eval_task):
            clear_eval_task()

    macro_metrics = _average_metric_dicts(task_metrics_list)
    macro_metrics["macro_num_tasks"] = float(len(task_metrics_list))
    return (
        macro_metrics,
        {
            "mode": "task_macro",
            "num_tasks": len(task_metrics_list),
            "tasks": task_context,
        },
    )


def _build_global_selection_metrics(
    *,
    val_metrics: Mapping[str, float],
    val_context: Optional[Mapping[str, Any]],
    metric_name: str,
    metric_mode: str,
    tail_fraction: float,
) -> dict[str, Any]:
    values: list[float] = []
    source_group_values: dict[int, list[float]] = {}
    tasks = []
    if isinstance(val_context, Mapping):
        raw_tasks = val_context.get("tasks")
        if isinstance(raw_tasks, list):
            tasks = raw_tasks

    for item in tasks:
        if not isinstance(item, Mapping):
            continue
        task = item.get("task", {})
        metrics = item.get("metrics", {})
        if not isinstance(task, Mapping) or not isinstance(metrics, Mapping):
            continue
        if metric_name not in metrics:
            continue
        value = float(metrics[metric_name])
        values.append(value)
        source_count = len(task.get("sources", [])) if isinstance(task.get("sources"), list) else 0
        source_group_values.setdefault(int(source_count), []).append(value)

    if not values:
        fallback_value = float(val_metrics[metric_name])
        values = [fallback_value]

    tail_fraction = min(1.0, max(0.0, float(tail_fraction)))
    tail_count = max(1, int(math.ceil(len(values) * tail_fraction)))
    worst_first = sorted(values, reverse=(metric_mode == "min"))
    tail_values = worst_first[:tail_count]
    macro_mean = sum(values) / float(len(values))
    task_std = math.sqrt(
        sum((value - macro_mean) ** 2 for value in values) / float(len(values))
    )

    grouped_means = {
        f"{source_count}src": sum(group_values) / float(len(group_values))
        for source_count, group_values in sorted(source_group_values.items())
        if group_values
    }
    if grouped_means:
        group_order = sorted(grouped_means.values(), reverse=(metric_mode == "min"))
        worst_group_mean = float(group_order[0])
    else:
        worst_group_mean = float(tail_values[0])

    return {
        "metric_name": metric_name,
        "metric_mode": metric_mode,
        "num_tasks": len(values),
        "tail_fraction": tail_fraction,
        "tail_count": tail_count,
        "macro_mean": float(macro_mean),
        "tail_mean": float(sum(tail_values) / float(len(tail_values))),
        "worst_task": float(tail_values[0]),
        "best_task": float(max(values) if metric_mode == "max" else min(values)),
        "task_std": float(task_std),
        "worst_group_mean": float(worst_group_mean),
        "group_means": grouped_means,
    }


def _global_selection_rank(metrics: Mapping[str, Any], metric_mode: str) -> tuple[float, float, float, float, float]:
    sign = 1.0 if metric_mode == "max" else -1.0
    return (
        sign * float(metrics["tail_mean"]),
        sign * float(metrics["worst_group_mean"]),
        sign * float(metrics["worst_task"]),
        sign * float(metrics["macro_mean"]),
        -float(metrics["task_std"]),
    )


def _is_global_selection_better(
    candidate: Mapping[str, Any],
    current_best: Optional[Mapping[str, Any]],
    *,
    metric_mode: str,
) -> bool:
    if current_best is None:
        return True
    return _global_selection_rank(candidate, metric_mode) > _global_selection_rank(
        current_best,
        metric_mode,
    )


def _load_checkpoint_index(index_path: Path) -> dict[str, Any]:
    if not index_path.exists():
        return {
            "format_version": 1,
            "epoch_checkpoints": {},
            "best_records": {},
            "best_aliases": {},
        }
    try:
        data = json.loads(index_path.read_text(encoding="utf-8"))
    except Exception:
        return {
            "format_version": 1,
            "epoch_checkpoints": {},
            "best_records": {},
            "best_aliases": {},
        }
    if not isinstance(data, dict):
        return {
            "format_version": 1,
            "epoch_checkpoints": {},
            "best_records": {},
            "best_aliases": {},
        }
    data.setdefault("format_version", 1)
    data.setdefault("epoch_checkpoints", {})
    data.setdefault("best_records", {})
    data.setdefault("best_aliases", {})
    return data


def _announce_dynamic_task_pool_warnings(
    *,
    train_dataset: Any,
    val_dataset: Any,
    logger: Optional[logging.Logger],
    is_main_process: bool,
) -> None:
    train_summary = summarize_dataset_task_pool(train_dataset)
    val_summary = summarize_dataset_task_pool(val_dataset)
    if train_summary is None and val_summary is None:
        return

    if train_summary is not None:
        announce(
            f"dynamic_task_pool train {format_task_pool_summary(train_summary)}",
            logger=logger,
            is_main=is_main_process,
        )
    if val_summary is not None:
        announce(
            f"dynamic_task_pool valid {format_task_pool_summary(val_summary)}",
            logger=logger,
            is_main=is_main_process,
        )
        if int(val_summary.get("num_tasks", 0)) > int(val_summary.get("num_targets", 0)):
            announce(
                "validation_mode unified task-macro validation is enabled during training; "
                "best_model will follow the group-aware global selection metric "
                "(tail_mean -> worst_group_mean -> worst_task -> macro_mean -> task_std).",
                logger=logger,
                is_main=is_main_process,
            )


def _save_visualization(
    *,
    sampler,
    val_dataset,
    config: Mapping[str, Any],
    writer: Any,
    output_dir: Path,
    epoch: int,
    num_steps: int,
    scan_batches: int,
    samples_per_task: int,
    logger: Optional[logging.Logger] = None,
) -> None:
    vis_dir = output_dir / "visualizations" / f"epoch_{epoch:04d}"
    vis_dir.mkdir(parents=True, exist_ok=True)

    controller = _resolve_task_pool_controller(val_dataset)
    tasks = list(controller.get_all_valid_tasks()) if controller is not None else [None]
    announce(
        f"visualization_mode epoch={epoch} num_tasks={len(tasks)} samples_per_task={samples_per_task} scan_batches={scan_batches}",
        logger=logger,
        is_main=True,
    )

    def _sanitize_visualization_name(name: str) -> str:
        sanitized = "".join(
            ch.lower() if ch.isalnum() else "_"
            for ch in str(name)
        )
        while "__" in sanitized:
            sanitized = sanitized.replace("__", "_")
        return sanitized.strip("_") or "task"

    manifest_tasks: list[dict[str, Any]] = []
    try:
        for task_idx, task in enumerate(tasks, start=1):
            if controller is not None and task is not None:
                controller.set_eval_task(task)

            task_name = _task_display_name(task) if task is not None else "VALIDATION"
            safe_task_name = _sanitize_visualization_name(task_name)
            task_loader, _ = _build_ddp_dataloader(
                val_dataset,
                config=config,
                split="valid",
                use_ddp=False,
                rank=0,
                world_size=1,
            )
            batch, sample_metadata = select_visualization_samples(
                task_loader,
                scan_batches=scan_batches,
                max_samples=samples_per_task,
            )
            if batch is None or not sample_metadata:
                announce(
                    f"visualization_task skipped epoch={epoch} task={task_idx}/{len(tasks)} name={task_name} reason=no_samples",
                    logger=logger,
                    is_main=True,
                )
                continue

            row_labels = []
            for sample_pos, metadata in enumerate(sample_metadata, start=1):
                label_lines = [str(metadata.get("subject_id") or f"sample_{sample_pos}")]
                slice_idx = metadata.get("slice_idx")
                slice_count = metadata.get("slice_count")
                if slice_idx is not None and slice_count is not None and int(slice_count) > 0:
                    label_lines.append(f"z={int(slice_idx)}/{int(slice_count)}")
                elif slice_idx is not None:
                    label_lines.append(f"z={int(slice_idx)}")
                score = metadata.get("score")
                if score is not None:
                    label_lines.append(f"score={float(score):.3f}")
                row_labels.append("\n".join(label_lines))

            sampling_output = sampler.forward(
                source_modalities=batch["inputs"],
                target_mod_id=batch["target_modality_id"],
                avail_mask=batch.get("avail_mask"),
                task_available_mask=batch.get("task_available_mask"),
                num_steps=num_steps,
                return_trajectory=True,
                return_details=True,
            )

            sample_indices = list(range(len(sample_metadata)))
            figure = None
            solver_steps_figure = None
            try:
                figure = create_validation_figure(
                    batch,
                    sampling_output,
                    sample_indices=sample_indices,
                    row_labels=row_labels,
                    figure_title=task_name,
                )
                if writer is not None:
                    writer.add_figure(
                        f"val/visualization/{safe_task_name}",
                        figure,
                        global_step=epoch,
                    )
                figure.savefig(
                    vis_dir / f"task_{task_idx:02d}_{safe_task_name}.png",
                    dpi=300,
                    bbox_inches="tight",
                )

                solver_steps_figure = create_solver_steps_figure(
                    batch,
                    sampling_output,
                    sample_indices=sample_indices,
                    row_labels=row_labels,
                    figure_title=task_name,
                )
                if writer is not None:
                    writer.add_figure(
                        f"val/solver_steps/{safe_task_name}",
                        solver_steps_figure,
                        global_step=epoch,
                    )
                solver_steps_figure.savefig(
                    vis_dir / f"task_{task_idx:02d}_{safe_task_name}_solver_steps.png",
                    dpi=300,
                    bbox_inches="tight",
                )
            finally:
                try:
                    import matplotlib.pyplot as plt

                    if figure is not None:
                        plt.close(figure)
                    if solver_steps_figure is not None:
                        plt.close(solver_steps_figure)
                except Exception:
                    pass

            manifest_tasks.append(
                {
                    "task_index": int(task_idx),
                    "task_name": str(task_name),
                    "task": (
                        {
                            "sources": [str(modality) for modality in task.get("sources", [])],
                            "target": str(task.get("target")),
                        }
                        if isinstance(task, Mapping)
                        else None
                    ),
                    "samples": sample_metadata,
                }
            )
            announce(
                f"visualization_task epoch={epoch} task={task_idx}/{len(tasks)} name={task_name} samples={len(sample_metadata)}",
                logger=logger,
                is_main=True,
            )
    except Exception as exc:
        announce(
            f"visualization skipped at epoch {epoch}: {exc}",
            logger=logger,
            is_main=True,
        )
    finally:
        clear_eval_task = getattr(controller, "clear_eval_task", None)
        if callable(clear_eval_task):
            clear_eval_task()

    save_json(
        {
            "epoch": int(epoch),
            "num_tasks": int(len(tasks)),
            "samples_per_task": int(samples_per_task),
            "tasks": manifest_tasks,
        },
        vis_dir / "manifest.json",
    )


def _setup_distributed(
    train_args: Mapping[str, Any],
    args: argparse.Namespace,
) -> tuple[bool, int, int, int, torch.device]:
    requested_devices = max(1, int(train_args.get("devices", 1)))
    world_size_env = int(os.environ.get("WORLD_SIZE", "1"))
    has_rank_env = "RANK" in os.environ and "LOCAL_RANK" in os.environ
    use_ddp = world_size_env > 1 or (has_rank_env and requested_devices > 1)

    if use_ddp:
        if not torch.cuda.is_available():
            raise RuntimeError("DDP requested but CUDA is not available.")
        backend = str(train_args.get("distributed_backend", "nccl"))
        if not dist.is_initialized():
            dist.init_process_group(backend=backend, init_method="env://")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank % max(1, torch.cuda.device_count())))
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        return True, rank, world_size, local_rank, device

    device = resolve_device(args.device or train_args.get("device"))
    if device.type == "cuda":
        local_rank = int(device.index if device.index is not None else 0)
        torch.cuda.set_device(local_rank)
    else:
        local_rank = 0
    return False, 0, 1, local_rank, device


def _cleanup_distributed(use_ddp: bool) -> None:
    if use_ddp and dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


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


class FixedLengthDistributedSampler(DistributedSampler):
    """Distributed sampler with an explicit per-rank epoch length."""

    def __init__(
        self,
        dataset: torch.utils.data.Dataset,
        *,
        num_replicas: int,
        rank: int,
        shuffle: bool,
        seed: int,
        num_samples_per_rank: int,
    ) -> None:
        self._fixed_num_samples = max(1, int(num_samples_per_rank))
        super().__init__(
            dataset,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=shuffle,
            seed=seed,
            drop_last=False,
        )
        self.num_samples = self._fixed_num_samples
        self.total_size = self.num_samples * self.num_replicas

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

        if dataset_length < self.total_size:
            repeats = math.ceil(self.total_size / float(dataset_length))
            indices = (indices * repeats)[: self.total_size]
        else:
            indices = indices[: self.total_size]

        indices = indices[self.rank : self.total_size : self.num_replicas]
        return iter(indices)

    def __len__(self) -> int:
        return self.num_samples


def _resolve_train_samples_per_epoch(
    dataset: torch.utils.data.Dataset,
    config: Mapping[str, Any],
    *,
    split: str,
    use_ddp: bool,
    world_size: int,
) -> Optional[int]:
    if split != "train":
        return None
    sampling = resolve_train_epoch_sampling(
        config,
        dataset=dataset,
        world_size=world_size if use_ddp else 1,
    )
    resolved = sampling.get("resolved_samples")
    return None if resolved is None else int(resolved)


def _estimate_epoch_samples(
    loader: DataLoader,
    sampler: Optional[Any],
    *,
    split: str,
    use_ddp: bool,
    world_size: int,
) -> int:
    if sampler is not None:
        epoch_num_samples = getattr(sampler, "epoch_num_samples", None)
        if split == "train" and epoch_num_samples is not None:
            return int(epoch_num_samples)

        local_batch_size = getattr(sampler, "local_batch_size", None)
        if split == "train" and local_batch_size is not None:
            multiplier = world_size if use_ddp else 1
            return int(len(sampler)) * int(local_batch_size) * multiplier

        multiplier = world_size if use_ddp and split == "train" else 1
        return int(len(sampler)) * multiplier

    batch_size = int(loader.batch_size or 1)
    multiplier = world_size if use_ddp and split == "train" else 1
    if split == "train":
        return int(len(loader)) * batch_size * multiplier
    return int(len(loader.dataset))


def _build_ddp_dataloader(
    dataset: torch.utils.data.Dataset,
    *,
    config: Mapping[str, Any],
    split: str,
    use_ddp: bool,
    rank: int,
    world_size: int,
) -> tuple[DataLoader, Optional[Sampler[int]]]:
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
    is_train = split == "train"
    train_samples_per_epoch = _resolve_train_samples_per_epoch(
        dataset,
        config,
        split=split,
        use_ddp=use_ddp,
        world_size=world_size,
    )
    if not use_ddp and train_samples_per_epoch is None:
        return build_dataloader(dataset, config=config, split=split), None

    sampler: Optional[Any]
    batch_sampler: Optional[Any] = None
    drop_last = is_train
    use_homogeneous_task_batches = bool(train_args.get("homogeneous_task_batches", True))
    if use_ddp:
        if (
            is_train
            and train_samples_per_epoch is not None
            and use_homogeneous_task_batches
            and hasattr(dataset, "build_epoch_index_batches")
        ):
            batch_sampler = DistributedHomogeneousTaskBatchSampler(
                dataset,
                num_samples=train_samples_per_epoch,
                batch_size=batch_size,
                num_replicas=world_size,
                rank=rank,
                drop_last=True,
                seed=int(train_args.get("seed", 42)),
                homogeneous_task_groups=True,
            )
            sampler = batch_sampler
        elif train_samples_per_epoch is not None:
            sampler = FixedLengthDistributedSampler(
                dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=is_train,
                seed=int(train_args.get("seed", 42)),
                num_samples_per_rank=train_samples_per_epoch // world_size,
            )
            drop_last = False
        else:
            sampler = DistributedSampler(
                dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=is_train,
                drop_last=is_train,
            )
    else:
        sampler = FixedLengthRandomSampler(
            dataset,
            num_samples=train_samples_per_epoch,
            shuffle=is_train,
            seed=int(train_args.get("seed", 42)),
        )
        drop_last = False

    if batch_sampler is not None:
        loader = DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )
        return loader, sampler

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        drop_last=drop_last,
    )
    return loader, sampler


def _sample_validation_dataset(
    dataset: torch.utils.data.Dataset,
    *,
    num_samples: int,
    epoch: int,
    seed: int,
) -> tuple[torch.utils.data.Dataset, int]:
    sample_space_size = _resolve_validation_sample_space_size(dataset)
    if num_samples <= 0 or num_samples >= sample_space_size:
        return dataset, sample_space_size
    generator = torch.Generator()
    generator.manual_seed(int(seed) + int(epoch))
    indices = torch.randperm(sample_space_size, generator=generator)[:num_samples].tolist()
    return Subset(dataset, indices), min(num_samples, sample_space_size)


def _build_epoch_validation_dataloader(
    dataset: torch.utils.data.Dataset,
    *,
    config: Mapping[str, Any],
    use_ddp: bool,
    rank: int,
    world_size: int,
    epoch: int,
    seed: int,
    num_samples: int,
) -> tuple[DataLoader, Optional[Sampler[int]], int]:
    sampled_dataset, sampled_count = _sample_validation_dataset(
        dataset,
        num_samples=num_samples,
        epoch=epoch,
        seed=seed,
    )
    loader, sampler = _build_ddp_dataloader(
        sampled_dataset,
        config=config,
        split="valid",
        use_ddp=use_ddp,
        rank=rank,
        world_size=world_size,
    )
    return loader, sampler, int(sampled_count)


def _maybe_wrap_ddp(
    module: Any,
    *,
    use_ddp: bool,
    local_rank: int,
    find_unused_parameters: bool,
    broadcast_buffers: bool,
    static_graph: bool,
) -> Any:
    if module is None or not use_ddp:
        return module
    if isinstance(module, DDP):
        return module
    return DDP(
        module,
        device_ids=[local_rank],
        output_device=local_rank,
        find_unused_parameters=find_unused_parameters,
        broadcast_buffers=broadcast_buffers,
        static_graph=static_graph,
    )


def _has_uninitialized_parameters(module: Any) -> bool:
    return any(isinstance(param, UninitializedParameter) for param in module.parameters())


def _materialize_flow_unet_for_ddp_if_needed(
    module: Any,
    *,
    config: Mapping[str, Any],
    device: torch.device,
) -> None:
    if module is None or not _has_uninitialized_parameters(module):
        return

    data_args = dict(config.get("data_args", {}))
    priorfm_args = dict(config.get("priorfm_args", {}))
    fusion_cfg = dict(priorfm_args.get("fusion_encoder", {}))
    prior_cfg = dict(priorfm_args.get("coarse_prior_generator", {}))
    flow_cfg = dict(priorfm_args.get("flow_unet", {}))

    crop_size = tuple(data_args.get("crop_size", (192, 224)))
    if len(crop_size) != 2:
        raise ValueError(f"Expected 2D crop_size, got {crop_size}.")

    base_dim = int(
        fusion_cfg.get(
            "hidden_channels",
            fusion_cfg.get("base_dim", prior_cfg.get("base_dim", 64)),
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

    height = max(8, int(crop_size[0]))
    width = max(8, int(crop_size[1]))
    batch_size = 2
    q_height = max(1, height // 8)
    q_width = max(1, width // 8)

    with torch.no_grad():
        module(
            x_t=torch.zeros(batch_size, out_channels, height, width, device=device),
            t=torch.zeros(batch_size, device=device),
            task_embedding=torch.zeros(batch_size, task_embed_dim, device=device),
            h_tokens=torch.zeros(batch_size, task_embed_dim, device=device),
            prior_context_pyramid=(
                torch.zeros(batch_size, base_dim, height, width, device=device),
                torch.zeros(batch_size, base_dim * 2, max(1, height // 2), max(1, width // 2), device=device),
                torch.zeros(batch_size, base_dim * 4, max(1, height // 4), max(1, width // 4), device=device),
                torch.zeros(batch_size, base_dim * 8, max(1, height // 8), max(1, width // 8), device=device),
            ),
            prior_global_token=torch.zeros(batch_size, task_embed_dim, device=device),
            q_low=torch.zeros(batch_size, context_dim, q_height, q_width, device=device),
            q_high=torch.zeros(batch_size, context_dim, q_height, q_width, device=device),
        )


def _reduce_metrics(
    metrics: Mapping[str, float],
    *,
    use_ddp: bool,
    device: torch.device,
) -> dict[str, float]:
    if not use_ddp:
        return dict(metrics)
    if not metrics:
        return {}
    keys = sorted(metrics.keys())
    values = torch.tensor([float(metrics[key]) for key in keys], device=device, dtype=torch.float64)
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    values = values / float(dist.get_world_size())
    return {key: float(values[idx].item()) for idx, key in enumerate(keys)}


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config_path, normalize_paths=True)
    train_args = dict(config.get("train_args", {}))

    use_ddp = False
    rank = 0
    world_size = 1
    local_rank = 0
    writer: Optional[SummaryWriter] = None

    try:
        use_ddp, rank, world_size, local_rank, device = _setup_distributed(train_args, args)
        is_main_process = rank == 0

        base_seed = int(train_args.get("seed", 42))
        seed_everything(base_seed + rank)

        run_dir = resolve_run_dir(
            config,
            config_path=args.config_path,
            run_name=args.run_name,
            output_dir=args.output_dir,
        )
        weights_dir = resolve_weights_dir(run_dir, create=True)
        logger = configure_file_logging(run_dir) if is_main_process else None
        if is_main_process:
            copy_config_snapshot(config, args.config_path, run_dir)

        build_start_time = time.perf_counter()
        announce("build_phase dataset_train:start", logger=logger, is_main=is_main_process)
        train_dataset = build_dataset(
            config,
            split="train",
            data_dir_override=args.data_dir,
            subject_list_override=args.train_subject_list,
        )
        announce(
            f"build_phase dataset_train:done seconds={time.perf_counter() - build_start_time:.2f} size={len(train_dataset)}",
            logger=logger,
            is_main=is_main_process,
        )

        val_build_start_time = time.perf_counter()
        announce("build_phase dataset_val:start", logger=logger, is_main=is_main_process)
        val_dataset = build_dataset(
            config,
            split="valid",
            data_dir_override=args.data_dir,
            subject_list_override=args.val_subject_list,
        )
        announce(
            f"build_phase dataset_val:done seconds={time.perf_counter() - val_build_start_time:.2f} size={len(val_dataset)}",
            logger=logger,
            is_main=is_main_process,
        )
        _, validation_preview_summary = build_validation_subset(
            config,
            dataset=val_dataset,
            epoch=1,
            seed=base_seed,
        )

        loader_build_start_time = time.perf_counter()
        announce("build_phase dataloader_train:start", logger=logger, is_main=is_main_process)
        train_loader, train_sampler = _build_ddp_dataloader(
            train_dataset,
            config=config,
            split="train",
            use_ddp=use_ddp,
            rank=rank,
            world_size=world_size,
        )
        train_samples_per_epoch = _estimate_epoch_samples(
            train_loader,
            train_sampler,
            split="train",
            use_ddp=use_ddp,
            world_size=world_size,
        )
        announce(
            f"build_phase dataloader_train:done seconds={time.perf_counter() - loader_build_start_time:.2f}",
            logger=logger,
            is_main=is_main_process,
        )

        val_loader_build_start_time = time.perf_counter()
        announce("build_phase dataloader_val:start", logger=logger, is_main=is_main_process)
        val_loader, val_sampler = _build_ddp_dataloader(
            val_dataset,
            config=config,
            split="valid",
            use_ddp=use_ddp,
            rank=rank,
            world_size=world_size,
        )
        announce(
            f"build_phase dataloader_val:done seconds={time.perf_counter() - val_loader_build_start_time:.2f}",
            logger=logger,
            is_main=is_main_process,
        )

        component_build_start_time = time.perf_counter()
        announce("build_phase components:start", logger=logger, is_main=is_main_process)
        components = build_components(config, device=device)
        announce(
            f"build_phase components:done seconds={time.perf_counter() - component_build_start_time:.2f}",
            logger=logger,
            is_main=is_main_process,
        )

        num_parallel_devices = world_size if use_ddp else resolve_parallel_device_count(train_args, device)
        if use_ddp:
            ddp_find_unused = bool(train_args.get("ddp_find_unused_parameters", False))
            ddp_broadcast_buffers = bool(train_args.get("ddp_broadcast_buffers", False))
            ddp_static_graph = bool(train_args.get("ddp_static_graph", False))
            announce(
                (
                    "build_phase ddp_wrap:start "
                    f"world_size={world_size} find_unused_parameters={ddp_find_unused} "
                    f"broadcast_buffers={ddp_broadcast_buffers} "
                    f"static_graph={ddp_static_graph}"
                ),
                logger=logger,
                is_main=is_main_process,
            )
            components.fusion_encoder = _maybe_wrap_ddp(
                components.fusion_encoder,
                use_ddp=use_ddp,
                local_rank=local_rank,
                find_unused_parameters=ddp_find_unused,
                broadcast_buffers=ddp_broadcast_buffers,
                static_graph=ddp_static_graph,
            )
            components.prior_generator = _maybe_wrap_ddp(
                components.prior_generator,
                use_ddp=use_ddp,
                local_rank=local_rank,
                find_unused_parameters=ddp_find_unused,
                broadcast_buffers=ddp_broadcast_buffers,
                static_graph=ddp_static_graph,
            )
            _materialize_flow_unet_for_ddp_if_needed(
                components.flow_unet,
                config=config,
                device=device,
            )
            components.flow_unet = _maybe_wrap_ddp(
                components.flow_unet,
                use_ddp=use_ddp,
                local_rank=local_rank,
                find_unused_parameters=ddp_find_unused,
                broadcast_buffers=ddp_broadcast_buffers,
                static_graph=ddp_static_graph,
            )
            if components.frequency_adapter is not None:
                components.frequency_adapter = _maybe_wrap_ddp(
                    components.frequency_adapter,
                    use_ddp=use_ddp,
                    local_rank=local_rank,
                    find_unused_parameters=ddp_find_unused,
                    broadcast_buffers=ddp_broadcast_buffers,
                    static_graph=ddp_static_graph,
                )
            announce("build_phase ddp_wrap:done", logger=logger, is_main=is_main_process)

        trainer, scheduler = build_stage_d_trainer(
            config,
            components=components,
            device=device,
            logger=logger,
            is_main_process=is_main_process,
        )

        sampler = None
        if is_main_process:
            sampler_components = PriorFMComponents(
                fusion_encoder=unwrap_model(components.fusion_encoder),
                prior_generator=unwrap_model(components.prior_generator),
                frequency_adapter=(
                    unwrap_model(components.frequency_adapter)
                    if components.frequency_adapter is not None
                    else None
                ),
                flow_unet=unwrap_model(components.flow_unet),
                seg_teacher=components.seg_teacher,
                modality_to_id=components.modality_to_id,
            )
            sampler = build_sampler(sampler_components)

        if is_main_process:
            writer = SummaryWriter(log_dir=str(run_dir / "tensorboard")) if SummaryWriter is not None else None
            if writer is None:
                announce(
                    "TensorBoard SummaryWriter is unavailable; continuing without tensorboard logging.",
                    logger=logger,
                    is_main=is_main_process,
                )
            metrics_log_path = run_dir / "metrics_history.jsonl"
            checkpoint_index_path = run_dir / "checkpoint_index.json"
            checkpoint_index = _load_checkpoint_index(checkpoint_index_path)
        else:
            metrics_log_path = None
            checkpoint_index_path = None
            checkpoint_index = None

        start_epoch = 1
        best_metric = None
        resumed_best_metric = None
        resume_weights_only = resolve_resume_weights_only(
            train_args,
            resume_mode=args.resume_mode,
        )
        resume_checkpoint = resolve_resume_checkpoint(
            run_dir,
            explicit_path=args.resume_path or train_args.get("ckpt_path"),
            auto_resume=bool(train_args.get("auto_resume", False)),
        )
        if resume_checkpoint is not None:
            if (
                not resume_weights_only
                and str(args.resume_mode).strip().lower() == "auto"
                and inspect_checkpoint_kind(resume_checkpoint, device=device).startswith("inference")
            ):
                resume_weights_only = True
                announce(
                    f"Auto-detected inference-only checkpoint at {resume_checkpoint}; "
                    "switching to weights-only initialization.",
                    logger=logger,
                    is_main=is_main_process,
                )
            checkpoint = load_training_checkpoint(
                resume_checkpoint,
                trainer=trainer,
                scheduler=scheduler,
                device=device,
                load_optimizer=not resume_weights_only,
                load_scheduler=not resume_weights_only,
            )
            if resume_weights_only:
                announce(
                    f"Initialized model weights from {resume_checkpoint} with fresh optimizer state.",
                    logger=logger,
                    is_main=is_main_process,
                )
            else:
                start_epoch = int(checkpoint.get("epoch", 0)) + 1
                resumed_best_metric = checkpoint.get("best_metric")
                announce(
                    f"Resumed from {resume_checkpoint} at epoch {start_epoch}.",
                    logger=logger,
                    is_main=is_main_process,
                )
        if use_ddp:
            dist.barrier()

        num_epochs = int(train_args.get("num_epochs", 1))
        val_freq = max(1, int(train_args.get("val_freq", 1)))
        dense_val_epochs = max(0, int(train_args.get("dense_val_epochs", 10)))
        val_freq_after_dense = max(1, int(train_args.get("val_freq_after_dense", val_freq)))
        vis_freq = max(1, int(train_args.get("visualization_every_n_epochs", val_freq_after_dense)))
        vis_steps = int(train_args.get("visualization_num_steps", 4))
        vis_selection_args = dict(train_args.get("val_sample_selection", {}))
        vis_scan_batches = int(vis_selection_args.get("scan_batches", 8))
        vis_samples_per_task = max(1, int(vis_selection_args.get("samples_per_task", 2)))
        metric_name = str(train_args.get("checkpoint_metric", "loss_total"))
        metric_mode = str(train_args.get("checkpoint_metric_mode", "min")).lower()
        global_best_tail_fraction = float(train_args.get("global_best_tail_fraction", 0.25))
        global_best_validate_every_epoch = bool(
            train_args.get("global_best_validate_every_epoch", False)
        )
        checkpoint_every_n_epochs = max(0, int(train_args.get("checkpoint_every_n_epochs", 0)))
        save_every_epoch_until = max(0, int(train_args.get("save_every_epoch_until", dense_val_epochs)))
        train_epoch_sampling = resolve_train_epoch_sampling(
            config,
            dataset=train_dataset,
            world_size=world_size if use_ddp else 1,
        )
        if is_main_process:
            best_records = dict(checkpoint_index.get("best_records", {})) if isinstance(checkpoint_index, dict) else {}
            best_macro_record = best_records.get("best_macro_all")
            best_global_record = best_records.get("global_best")
            if isinstance(best_macro_record, Mapping):
                best_metric = float(best_macro_record.get("metric_value"))
            elif resumed_best_metric is not None:
                best_metric = float(resumed_best_metric)
        else:
            best_macro_record = None
            best_global_record = None

        announce(
            "train_setup "
            f"epochs={num_epochs} steps_per_epoch={len(train_loader)} val_steps_per_epoch={len(val_loader)} "
            f"train_samples_per_epoch={train_samples_per_epoch} "
            f"train_epoch_sampling={format_train_epoch_sampling_summary(train_epoch_sampling)} "
            f"validation_subset={format_validation_subset_summary(validation_preview_summary)} "
            f"sampled_training_steps={int(train_args.get('sampled_training_steps', 4))} "
            f"sampled_validation_steps={int(train_args.get('sampled_validation_steps', train_args.get('visualization_num_steps', 10)))} "
            f"visualization_samples_per_task={vis_samples_per_task} "
            f"checkpoint_metric={metric_name} checkpoint_metric_mode={metric_mode} "
            f"dense_val_epochs={dense_val_epochs} val_freq_after_dense={val_freq_after_dense} "
            f"global_best_validate_every_epoch={global_best_validate_every_epoch} "
            f"checkpoint_every_epoch=True "
            f"configured_save_every_epoch_until={save_every_epoch_until} "
            f"configured_checkpoint_every_n_epochs={checkpoint_every_n_epochs} "
            f"parallel_devices={num_parallel_devices} use_ddp={use_ddp} rank={rank}/{world_size} "
            f"homogeneous_task_batches={bool(train_args.get('homogeneous_task_batches', True))} "
            f"ema_enabled={bool(train_args.get('ema_enabled', False))} "
            f"ema_use_for_eval={bool(train_args.get('ema_use_for_eval', True))}",
            logger=logger,
            is_main=is_main_process,
        )
        _announce_dynamic_task_pool_warnings(
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            logger=logger,
            is_main_process=is_main_process,
        )

        def _is_better(candidate: float, current_best: Optional[float]) -> bool:
            if current_best is None:
                return True
            if metric_mode == "max":
                return candidate > current_best
            return candidate < current_best

        for epoch in range(start_epoch, num_epochs + 1):
            _notify_epoch_aware_dataset(train_dataset, epoch=epoch, num_epochs=num_epochs)
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)

            train_metrics_local = trainer.train_epoch(train_loader, epoch)
            train_metrics = _reduce_metrics(train_metrics_local, use_ddp=use_ddp, device=device)

            if is_main_process and writer is not None:
                _log_metrics(writer, train_metrics, prefix="train", epoch=epoch)
            current_metrics: dict[str, Any] = {"epoch": epoch, "train": train_metrics}

            val_metrics = None
            val_context = None
            global_selection_metrics = None
            macro_best_updated = False
            global_best_updated = False
            if should_validate_epoch(
                epoch,
                dense_val_epochs=dense_val_epochs,
                val_freq_after_dense=val_freq_after_dense,
                num_epochs=num_epochs,
                force_every_epoch=global_best_validate_every_epoch,
            ):
                current_val_dataset, current_val_summary = build_validation_subset(
                    config,
                    dataset=val_dataset,
                    epoch=epoch,
                    seed=base_seed,
                )
                current_val_loader, current_val_sampler = _build_ddp_dataloader(
                    current_val_dataset,
                    config=config,
                    split="valid",
                    use_ddp=use_ddp,
                    rank=rank,
                    world_size=world_size,
                )
                if is_main_process:
                    announce(
                        f"validation_subset epoch={epoch} "
                        f"{format_validation_subset_summary(current_val_summary)}",
                        logger=logger,
                        is_main=True,
                    )
                with trainer.use_ema_weights():
                    val_metrics, val_context = _validate_epoch_with_task_macro(
                        trainer=trainer,
                        dataset=current_val_dataset,
                        dataloader=current_val_loader,
                        config=config,
                        epoch=epoch,
                        metric_name=metric_name,
                        logger=logger,
                        is_main_process=is_main_process,
                        use_ddp=use_ddp,
                        rank=rank,
                        world_size=world_size,
                        device=device,
                    )

                if metric_name not in val_metrics:
                    raise KeyError(
                        f"checkpoint_metric={metric_name!r} was not produced by validation. "
                        f"Available metrics: {sorted(val_metrics)}"
                    )
                global_selection_metrics = _build_global_selection_metrics(
                    val_metrics=val_metrics,
                    val_context=val_context,
                    metric_name=metric_name,
                    metric_mode=metric_mode,
                    tail_fraction=global_best_tail_fraction,
                )
                feedback_applied = apply_source_count_validation_feedback(
                    train_dataset,
                    group_means=global_selection_metrics.get("group_means"),
                    metric_mode=metric_mode,
                )
                if is_main_process and feedback_applied:
                    weakest_group = resolve_weakest_group_label(
                        global_selection_metrics.get("group_means"),
                        metric_mode=metric_mode,
                    )
                    announce(
                        f"train_sampling_feedback epoch={epoch} mode=weakest_group "
                        f"weakest_group={weakest_group or 'unknown'} "
                        f"group_means={format_group_means_summary(global_selection_metrics.get('group_means'))}",
                        logger=logger,
                        is_main=True,
                    )

                if is_main_process:
                    current_metrics["val"] = val_metrics
                    if val_context is not None:
                        current_metrics["val_context"] = val_context
                    if writer is not None:
                        _log_metrics(writer, val_metrics, prefix="val", epoch=epoch)
                    candidate_metric = float(val_metrics[metric_name])
                    if _is_better(candidate_metric, best_metric):
                        best_metric = candidate_metric
                        macro_best_updated = True

                    if _is_global_selection_better(
                        global_selection_metrics,
                        best_global_record["selection"] if isinstance(best_global_record, Mapping) else None,
                        metric_mode=metric_mode,
                    ):
                        global_best_updated = True

                    if sampler is not None and (epoch % vis_freq == 0 or epoch == num_epochs):
                        with trainer.use_ema_weights():
                            _save_visualization(
                                sampler=sampler,
                                val_dataset=current_val_dataset,
                                config=config,
                                writer=writer,
                                output_dir=run_dir,
                                epoch=epoch,
                                num_steps=vis_steps,
                                scan_batches=vis_scan_batches,
                                samples_per_task=vis_samples_per_task,
                                logger=logger,
                            )

            if scheduler is not None:
                scheduler.step()
                if is_main_process and writer is not None:
                    writer.add_scalar("train/lr", scheduler.get_last_lr()[0], epoch)
                    current_metrics["lr"] = float(scheduler.get_last_lr()[0])

            if is_main_process:
                save_training_checkpoint(
                    weights_dir / "latest_model.pth",
                    epoch=epoch,
                    best_metric=best_metric,
                    config=config,
                    trainer=trainer,
                    scheduler=scheduler,
                )
                epoch_checkpoint_path = weights_dir / f"epoch_{epoch:04d}.pth"
                save_inference_checkpoint(
                    weights_dir / f"epoch_{epoch:04d}.pth",
                    epoch=epoch,
                    best_metric=best_metric,
                    config=config,
                    trainer=trainer,
                    metadata={
                        "metric_name": metric_name,
                        "metric_mode": metric_mode,
                        "val_metrics": {name: float(value) for name, value in (val_metrics or {}).items()},
                        "global_selection": global_selection_metrics,
                    },
                )

                if val_metrics is not None:
                    current_metrics["val_global_selection"] = global_selection_metrics
                    if macro_best_updated:
                        best_macro_record = {
                            "epoch": epoch,
                            "metric_name": metric_name,
                            "metric_mode": metric_mode,
                            "metric_value": float(best_metric),
                            "infer_checkpoint": str(epoch_checkpoint_path),
                            "val_metrics": {name: float(value) for name, value in val_metrics.items()},
                        }
                        update_checkpoint_alias(
                            weights_dir / "best_macro_all.pth",
                            target_path=epoch_checkpoint_path,
                        )
                        announce(
                            f"best_macro_checkpoint epoch={epoch} path={weights_dir / 'best_macro_all.pth'} "
                            f"{metric_name}={best_metric:.4f}",
                            logger=logger,
                            is_main=True,
                        )

                    if global_best_updated and global_selection_metrics is not None:
                        best_global_record = {
                            "epoch": epoch,
                            "metric_name": metric_name,
                            "metric_mode": metric_mode,
                            "metric_value": float(val_metrics[metric_name]),
                            "infer_checkpoint": str(epoch_checkpoint_path),
                            "selection": dict(global_selection_metrics),
                            "val_metrics": {name: float(value) for name, value in val_metrics.items()},
                        }
                        update_checkpoint_alias(
                            weights_dir / "best_global.pth",
                            target_path=epoch_checkpoint_path,
                        )
                        update_checkpoint_alias(
                            weights_dir / "best_model.pth",
                            target_path=epoch_checkpoint_path,
                        )
                        announce(
                            f"global_best_checkpoint epoch={epoch} path={weights_dir / 'best_global.pth'} "
                            f"tail_mean={global_selection_metrics['tail_mean']:.4f} "
                            f"worst_task={global_selection_metrics['worst_task']:.4f} "
                            f"macro_mean={global_selection_metrics['macro_mean']:.4f} "
                            f"task_std={global_selection_metrics['task_std']:.4f}",
                            logger=logger,
                            is_main=True,
                        )

                if isinstance(checkpoint_index, dict) and checkpoint_index_path is not None:
                    checkpoint_index["epoch_checkpoints"][f"{epoch:04d}"] = {
                        "epoch": epoch,
                        "inference_checkpoint": str(epoch_checkpoint_path),
                        "latest_training_checkpoint": str(weights_dir / "latest_model.pth"),
                        "val_metrics": {name: float(value) for name, value in (val_metrics or {}).items()},
                        "global_selection": global_selection_metrics,
                    }
                    checkpoint_index["best_records"] = {
                        "best_macro_all": best_macro_record,
                        "global_best": best_global_record,
                    }
                    checkpoint_index["best_aliases"] = {
                        "best_model.pth": str(weights_dir / "best_model.pth"),
                        "best_global.pth": str(weights_dir / "best_global.pth"),
                        "best_macro_all.pth": str(weights_dir / "best_macro_all.pth"),
                    }
                    save_json(checkpoint_index, checkpoint_index_path)

                if metrics_log_path is not None:
                    with metrics_log_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(current_metrics, ensure_ascii=False) + "\n")

                summary = f"Epoch {epoch}/{num_epochs} | train_total={train_metrics['loss_total']:.4f}"
                if val_metrics is not None:
                    summary += f" | val_total={val_metrics['loss_total']:.4f}"
                    if "macro_num_tasks" in val_metrics:
                        summary += f" | val_macro_tasks={int(val_metrics['macro_num_tasks'])}"
                    if "sampled_mse" in val_metrics:
                        summary += f" | val_mse={val_metrics['sampled_mse']:.6f}"
                    if "sampled_psnr" in val_metrics:
                        summary += f" | val_psnr={val_metrics['sampled_psnr']:.4f}"
                    if "sampled_ssim" in val_metrics:
                        summary += f" | val_ssim={val_metrics['sampled_ssim']:.4f}"
                    if "subject_sampled_mse" in val_metrics:
                        summary += f" | val_subject_mse={val_metrics['subject_sampled_mse']:.6f}"
                    if "subject_sampled_psnr" in val_metrics:
                        summary += f" | val_subject_psnr={val_metrics['subject_sampled_psnr']:.4f}"
                    if "subject_sampled_ssim" in val_metrics:
                        summary += f" | val_subject_ssim={val_metrics['subject_sampled_ssim']:.4f}"
                    if "refine_psnr_gain" in val_metrics:
                        summary += f" | val_gain_psnr={val_metrics['refine_psnr_gain']:.4f}"
                    if "subject_refine_psnr_gain" in val_metrics:
                        summary += f" | val_subject_gain_psnr={val_metrics['subject_refine_psnr_gain']:.4f}"
                if best_metric is not None:
                    summary += f" | best_{metric_name}={best_metric:.4f}"
                if isinstance(best_global_record, Mapping):
                    selection = best_global_record.get("selection", {})
                    if isinstance(selection, Mapping) and "tail_mean" in selection:
                        summary += f" | best_global_tail={float(selection['tail_mean']):.4f}"
                announce(summary, logger=logger, is_main=True)

            if use_ddp:
                dist.barrier()

        if is_main_process:
            save_json(
                {
                "best_metric": best_metric,
                "metric_name": metric_name,
                "metric_mode": metric_mode,
                "best_macro_all": best_macro_record,
                "global_best": best_global_record,
                "num_epochs": num_epochs,
                "run_dir": str(run_dir),
            },
                run_dir / "train_summary.json",
            )
            announce(f"train_complete run_dir={run_dir}", logger=logger, is_main=True)
            if writer is not None:
                writer.close()
    finally:
        _cleanup_distributed(use_ddp)


if __name__ == "__main__":
    main()
