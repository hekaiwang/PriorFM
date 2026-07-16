"""Evaluate PriorFM on a full split using trainer-consistent 2D slice metrics."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Optional

if __package__ in {None, ""}:  # pragma: no cover - direct script execution support
    sys.path.append(str(Path(__file__).resolve().parents[3]))

import torch

from priorfm.scripts._common import (
    build_components,
    build_dataloader,
    build_dataset,
    build_stage_d_trainer,
    filter_source_modalities,
    load_inference_checkpoint,
    load_yaml_config,
    normalize_modality_name,
    resolve_active_source_modalities,
    resolve_device,
    resolve_run_dir,
    save_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a PriorFM checkpoint on the full split with 2D slice metrics."
    )
    parser.add_argument(
        "--config_path",
        type=str,
        required=True,
        help="Path to the PriorFM YAML config.",
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        required=True,
        help="Checkpoint path to evaluate.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "valid", "val", "test"],
        help="Dataset split to evaluate.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Optional directory for reports.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional device override.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Optional val/test batch size override.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=None,
        help="Optional dataloader worker override.",
    )
    parser.add_argument(
        "--num_steps",
        type=int,
        default=None,
        help="Optional override for sampled_validation_steps during evaluation.",
    )
    parser.add_argument(
        "--max_batches",
        type=int,
        default=0,
        help="Optional debug limit; 0 means evaluate the full split.",
    )
    parser.add_argument(
        "--log_every",
        type=int,
        default=50,
        help="Print a progress line every N batches.",
    )
    parser.add_argument(
        "--min_target_foreground_ratio",
        type=float,
        default=0.0,
        help=(
            "Optional minimum target nonzero ratio required for a slice to be "
            "included in metric aggregation. 0 disables filtering."
        ),
    )
    parser.add_argument(
        "--active_source_modalities",
        type=str,
        default=None,
        help="Optional comma-separated source subset. On unified datasets this filters tasks.",
    )
    parser.add_argument(
        "--target_modality",
        type=str,
        default=None,
        help="Optional target modality filter for unified datasets.",
    )
    return parser.parse_args()


def _resolve_output_dir(
    *,
    config: dict[str, Any],
    config_path: str,
    checkpoint_path: Path,
    split: str,
    output_dir: str | None,
) -> Path:
    if output_dir is not None:
        path = Path(output_dir).expanduser().resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path
    run_dir = resolve_run_dir(config, config_path=config_path)
    path = run_dir / f"{split}_{checkpoint_path.stem}_2d_full_metrics"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _coerce_subject_ids(meta: Any) -> list[str]:
    if not isinstance(meta, dict):
        return []
    subject_ids = meta.get("subject_id")
    if isinstance(subject_ids, tuple):
        subject_ids = list(subject_ids)
    if isinstance(subject_ids, list):
        return [str(item) for item in subject_ids]
    return []


def _coerce_slice_indices(
    meta: Any,
    *,
    expected_length: int,
) -> list[int]:
    if not isinstance(meta, dict):
        return list(range(expected_length))
    slice_indices = meta.get("slice_idx")
    if isinstance(slice_indices, tuple):
        slice_indices = list(slice_indices)
    if isinstance(slice_indices, list):
        parsed = [int(item) for item in slice_indices]
        if len(parsed) == expected_length:
            return parsed
    return list(range(expected_length))


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _mse_from_psnr(psnr: float, *, data_range: float) -> float:
    """Return the paper-reported MSE obtained by inverting an aggregated PSNR."""
    return float((data_range * data_range) / (10.0 ** (float(psnr) / 10.0)))


def _replace_mse_with_psnr_derived(
    metrics: dict[str, float],
    *,
    data_range: float,
    prefix: str = "",
) -> None:
    """Align reported MSE with the convention used in the manuscript.

    PSNR is aggregated first. MSE is then derived from that aggregate instead of
    independently averaging per-image pixel MSE values. Training losses are not
    affected by this reporting-only conversion.
    """
    sampled_psnr_key = f"{prefix}sampled_psnr"
    coarse_psnr_key = f"{prefix}coarse_psnr"
    sampled_mse_key = f"{prefix}sampled_mse"
    coarse_mse_key = f"{prefix}coarse_mse"
    refine_mse_gain_key = f"{prefix}refine_mse_gain"

    if sampled_psnr_key in metrics:
        metrics[sampled_mse_key] = _mse_from_psnr(
            metrics[sampled_psnr_key], data_range=data_range
        )
    if coarse_psnr_key in metrics:
        metrics[coarse_mse_key] = _mse_from_psnr(
            metrics[coarse_psnr_key], data_range=data_range
        )
    if sampled_mse_key in metrics and coarse_mse_key in metrics:
        metrics[refine_mse_gain_key] = (
            metrics[coarse_mse_key] - metrics[sampled_mse_key]
        )


def _supports_dynamic_tasks(dataset: Any) -> bool:
    return callable(getattr(dataset, "get_all_valid_tasks", None)) and callable(
        getattr(dataset, "set_eval_task", None)
    )


def _normalize_task(task: Mapping[str, Any]) -> dict[str, Any]:
    sources = [str(modality) for modality in task.get("sources", [])]
    target = str(task.get("target"))
    return {
        "sources": sources,
        "target": target,
    }


def _task_dirname(task: Mapping[str, Any]) -> str:
    sources_text = "+".join(str(modality).upper() for modality in task["sources"])
    target_text = str(task["target"]).upper()
    return f"{sources_text}_to_{target_text}"


def _resolve_requested_target(
    requested: Optional[str],
    *,
    available_targets: list[str],
) -> Optional[str]:
    if requested in {None, "", "all"}:
        return None
    normalized_available = {
        normalize_modality_name(modality): str(modality)
        for modality in available_targets
    }
    normalized = normalize_modality_name(str(requested))
    resolved = normalized_available.get(normalized)
    if resolved is None:
        raise ValueError(
            f"Unknown target_modality={requested!r}. Available choices: {available_targets}"
        )
    return resolved


def _task_matches_filters(
    task: Mapping[str, Any],
    *,
    requested_sources: Optional[list[str]],
    requested_target: Optional[str],
) -> bool:
    if requested_target is not None and normalize_modality_name(task["target"]) != normalize_modality_name(
        requested_target
    ):
        return False
    if requested_sources is not None:
        task_sources = [str(modality) for modality in task["sources"]]
        if len(task_sources) != len(requested_sources):
            return False
        if {
            normalize_modality_name(modality) for modality in task_sources
        } != {
            normalize_modality_name(modality) for modality in requested_sources
        }:
            return False
    return True


def _resolve_eval_tasks(
    dataset: Any,
    *,
    requested_sources_arg: Optional[str],
    requested_target_arg: Optional[str],
) -> tuple[list[dict[str, Any]], Optional[list[str]], Optional[str]]:
    if not _supports_dynamic_tasks(dataset):
        requested_sources = resolve_active_source_modalities(
            requested_sources_arg,
            available_modalities=tuple(getattr(dataset, "source_mods", [])),
        )
        requested_target = _resolve_requested_target(
            requested_target_arg,
            available_targets=[str(getattr(dataset, "target_modality", "target"))],
        )
        if requested_target is not None and normalize_modality_name(
            requested_target
        ) != normalize_modality_name(str(getattr(dataset, "target_modality", ""))):
            raise ValueError(
                f"target_modality={requested_target!r} does not match dataset target "
                f"{getattr(dataset, 'target_modality', None)!r}."
            )
        return [], requested_sources, requested_target

    all_tasks = [_normalize_task(task) for task in dataset.get_all_valid_tasks()]
    requested_sources = None
    if requested_sources_arg not in {None, "", "all"}:
        source_universe = sorted(
            {
                str(modality)
                for task in all_tasks
                for modality in task["sources"]
            },
            key=lambda value: value.upper(),
        )
        requested_sources = resolve_active_source_modalities(
            requested_sources_arg,
            available_modalities=tuple(source_universe),
        )
    requested_target = _resolve_requested_target(
        requested_target_arg,
        available_targets=sorted(
            {str(task["target"]) for task in all_tasks},
            key=lambda value: value.upper(),
        ),
    )

    selected_tasks = [
        task
        for task in all_tasks
        if _task_matches_filters(
            task,
            requested_sources=requested_sources,
            requested_target=requested_target,
        )
    ]
    if not selected_tasks:
        raise ValueError(
            "No valid tasks matched the requested filters. "
            f"requested_sources={requested_sources} requested_target={requested_target}"
        )
    return selected_tasks, requested_sources, requested_target


def _average_metric_dicts(items: list[Mapping[str, float]]) -> dict[str, float]:
    if not items:
        return {}
    sums: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for item in items:
        for key, value in item.items():
            sums[str(key)] += float(value)
            counts[str(key)] += 1
    return {
        key: sums[key] / float(max(1, counts[key]))
        for key in sorted(sums)
    }


def _compute_foreground_scores(
    batch: Mapping[str, Any],
    *,
    active_source_modalities: list[str],
) -> Optional[torch.Tensor]:
    scores: Optional[torch.Tensor] = None
    active_modalities = {
        normalize_modality_name(modality)
        for modality in active_source_modalities
    }

    inputs = batch.get("inputs")
    if isinstance(inputs, Mapping):
        for modality_name, tensor in inputs.items():
            if normalize_modality_name(str(modality_name)) not in active_modalities:
                continue
            if not isinstance(tensor, torch.Tensor) or tensor.ndim != 4:
                continue
            center_slice = tensor[:, tensor.shape[1] // 2]
            modality_score = center_slice.ne(0).float().mean(dim=(-2, -1))
            scores = modality_score if scores is None else (scores + modality_score)

    target = batch.get("target")
    if isinstance(target, torch.Tensor) and target.ndim == 4:
        target_score = target[:, 0].ne(0).float().mean(dim=(-2, -1))
        scores = target_score if scores is None else (scores + target_score)

    return scores


def _compute_target_foreground_ratios(batch: Mapping[str, Any]) -> Optional[torch.Tensor]:
    target = batch.get("target")
    if not isinstance(target, torch.Tensor) or target.ndim != 4:
        return None
    return target[:, 0].ne(0).float().mean(dim=(-2, -1))


def _run_single_evaluation(
    *,
    dataset: Any,
    dataloader,
    trainer,
    active_source_modalities: list[str],
    max_batches: int,
    log_every: int,
    min_target_foreground_ratio: float,
    task: Optional[dict[str, Any]] = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    task_label = (
        _task_dirname(task)
        if task is not None
        else f"{'+'.join(str(modality).upper() for modality in active_source_modalities)}_to_"
        f"{str(getattr(dataset, 'target_modality', 'target')).upper()}"
    )

    trainer_style_batch_sums: dict[str, float] = {}
    strict_sample_sums: dict[str, float] = defaultdict(float)
    subject_metric_sums: dict[str, dict[str, float]] = {}
    subject_metric_counts: dict[str, int] = {}
    subject_top_foreground_rows: dict[str, dict[str, Any]] = {}
    num_batches_ran = 0
    num_slices_total = 0
    num_slices_selected = 0
    num_slices_filtered_out = 0

    total_batches = len(dataloader)
    total_batches_to_run = min(total_batches, max_batches) if max_batches > 0 else total_batches
    started_at = time.perf_counter()

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader, start=1):
            if max_batches > 0 and batch_idx > max_batches:
                break
            batch = dict(batch)
            batch["inputs"] = filter_source_modalities(
                batch["inputs"],
                active_modalities=active_source_modalities,
            )
            batch["avail_mask"] = None

            with trainer._autocast_context():
                tensor_outputs, scalar_metrics = trainer._compute_losses(
                    batch,
                    sampled_steps=trainer.sampled_validation_steps,
                )

            if not trainer_style_batch_sums:
                trainer_style_batch_sums = {name: 0.0 for name in scalar_metrics}
            for name, value in scalar_metrics.items():
                trainer_style_batch_sums[name] += float(value)

            subject_ids = _coerce_subject_ids(batch.get("meta"))
            batch_size = len(subject_ids)
            if batch_size <= 0:
                batch_size = int(tensor_outputs["sampled_psnr_batch"].shape[0])
                subject_ids = [
                    f"sample_{sample_idx:06d}"
                    for sample_idx in range(num_slices_total, num_slices_total + batch_size)
                ]
            slice_indices = _coerce_slice_indices(batch.get("meta"), expected_length=batch_size)
            num_slices_total += batch_size
            num_batches_ran += 1

            target_foreground_ratios = _compute_target_foreground_ratios(batch)
            if target_foreground_ratios is not None:
                target_foreground_ratio_values = target_foreground_ratios.detach().cpu().tolist()
            else:
                target_foreground_ratio_values = [1.0] * batch_size
            selected_indices = [
                idx
                for idx, ratio in enumerate(target_foreground_ratio_values)
                if float(ratio) >= float(min_target_foreground_ratio)
            ]
            num_slices_selected += len(selected_indices)
            num_slices_filtered_out += batch_size - len(selected_indices)

            sampled_mse_batch = tensor_outputs["sampled_mse_batch"].detach().cpu().tolist()
            sampled_psnr_batch = tensor_outputs["sampled_psnr_batch"].detach().cpu().tolist()
            sampled_ssim_batch = tensor_outputs["sampled_ssim_batch"].detach().cpu().tolist()
            coarse_mse_batch = tensor_outputs["coarse_mse_batch"].detach().cpu().tolist()
            coarse_psnr_batch = tensor_outputs["coarse_psnr_batch"].detach().cpu().tolist()
            coarse_ssim_batch = tensor_outputs["coarse_ssim_batch"].detach().cpu().tolist()
            strict_sample_sums["sampled_mse"] += sum(float(sampled_mse_batch[idx]) for idx in selected_indices)
            strict_sample_sums["sampled_psnr"] += sum(float(sampled_psnr_batch[idx]) for idx in selected_indices)
            strict_sample_sums["sampled_ssim"] += sum(float(sampled_ssim_batch[idx]) for idx in selected_indices)
            strict_sample_sums["coarse_mse"] += sum(float(coarse_mse_batch[idx]) for idx in selected_indices)
            strict_sample_sums["coarse_psnr"] += sum(float(coarse_psnr_batch[idx]) for idx in selected_indices)
            strict_sample_sums["coarse_ssim"] += sum(float(coarse_ssim_batch[idx]) for idx in selected_indices)
            strict_sample_sums["refine_mse_gain"] += sum(
                float(coarse_mse_batch[idx]) - float(sampled_mse_batch[idx])
                for idx in selected_indices
            )
            strict_sample_sums["refine_psnr_gain"] += sum(
                float(sampled_psnr_batch[idx]) - float(coarse_psnr_batch[idx])
                for idx in selected_indices
            )
            strict_sample_sums["refine_ssim_gain"] += sum(
                float(sampled_ssim_batch[idx]) - float(coarse_ssim_batch[idx])
                for idx in selected_indices
            )
            foreground_scores = _compute_foreground_scores(
                batch,
                active_source_modalities=active_source_modalities,
            )
            foreground_score_values = (
                foreground_scores.detach().cpu().tolist()
                if foreground_scores is not None
                else [0.0] * batch_size
            )

            for idx in selected_indices:
                subject_id = subject_ids[idx]
                if subject_id not in subject_metric_sums:
                    subject_metric_sums[subject_id] = {
                        "sampled_mse": 0.0,
                        "sampled_psnr": 0.0,
                        "sampled_ssim": 0.0,
                        "coarse_mse": 0.0,
                        "coarse_psnr": 0.0,
                        "coarse_ssim": 0.0,
                        "refine_mse_gain": 0.0,
                        "refine_psnr_gain": 0.0,
                        "refine_ssim_gain": 0.0,
                    }
                    subject_metric_counts[subject_id] = 0

                entry = subject_metric_sums[subject_id]
                sampled_mse_value = float(sampled_mse_batch[idx])
                sampled_psnr_value = float(sampled_psnr_batch[idx])
                sampled_ssim_value = float(sampled_ssim_batch[idx])
                coarse_mse_value = float(coarse_mse_batch[idx])
                coarse_psnr_value = float(coarse_psnr_batch[idx])
                coarse_ssim_value = float(coarse_ssim_batch[idx])

                entry["sampled_mse"] += sampled_mse_value
                entry["sampled_psnr"] += sampled_psnr_value
                entry["sampled_ssim"] += sampled_ssim_value
                entry["coarse_mse"] += coarse_mse_value
                entry["coarse_psnr"] += coarse_psnr_value
                entry["coarse_ssim"] += coarse_ssim_value
                entry["refine_mse_gain"] += coarse_mse_value - sampled_mse_value
                entry["refine_psnr_gain"] += sampled_psnr_value - coarse_psnr_value
                entry["refine_ssim_gain"] += sampled_ssim_value - coarse_ssim_value
                subject_metric_counts[subject_id] += 1

                foreground_row = {
                    "subject_id": subject_id,
                    "slice_idx": int(slice_indices[idx]),
                    "foreground_score": float(foreground_score_values[idx]),
                    "target_foreground_ratio": float(target_foreground_ratio_values[idx]),
                    "task_source_modalities": list(active_source_modalities),
                    "task_target_modality": str(getattr(dataset, "target_modality", "target")),
                }
                current_best = subject_top_foreground_rows.get(subject_id)
                if current_best is None or float(foreground_row["foreground_score"]) > float(
                    current_best["foreground_score"]
                ):
                    subject_top_foreground_rows[subject_id] = foreground_row

            if batch_idx == 1 or batch_idx % log_every == 0 or batch_idx == total_batches_to_run:
                elapsed = max(1e-6, time.perf_counter() - started_at)
                it_per_sec = float(num_batches_ran) / elapsed
                remaining = max(0, total_batches_to_run - batch_idx)
                eta_seconds = float(remaining) / max(it_per_sec, 1e-6)
                print(
                    "eval_progress "
                    f"task={task_label} "
                    f"batch={batch_idx}/{total_batches_to_run} "
                    f"slices_total={num_slices_total} "
                    f"slices_selected={num_slices_selected} "
                    f"psnr={float(scalar_metrics['sampled_psnr']):.4f} "
                    f"ssim={float(scalar_metrics['sampled_ssim']):.4f} "
                    f"eta_sec={eta_seconds:.1f}",
                    flush=True,
                )

    if num_batches_ran == 0:
        raise RuntimeError("No batches were evaluated.")
    if num_slices_selected <= 0:
        raise RuntimeError(
            "No slices remained after foreground filtering. "
            f"min_target_foreground_ratio={min_target_foreground_ratio}"
        )

    trainer_style_batch_means = {
        name: value / float(num_batches_ran)
        for name, value in trainer_style_batch_sums.items()
    }
    strict_slice_means = {
        name: value / float(num_slices_selected)
        for name, value in strict_sample_sums.items()
    }
    metric_data_range = float(trainer.metric_data_range)
    _replace_mse_with_psnr_derived(
        trainer_style_batch_means,
        data_range=metric_data_range,
    )
    _replace_mse_with_psnr_derived(
        strict_slice_means,
        data_range=metric_data_range,
    )

    trainer_style_subject_means: dict[str, float] = {}
    per_subject_rows: list[dict[str, Any]] = []
    ranked_foreground_rows: list[dict[str, Any]] = []
    if subject_metric_sums:
        subject_totals = {
            "subject_sampled_mse": 0.0,
            "subject_sampled_psnr": 0.0,
            "subject_sampled_ssim": 0.0,
            "subject_coarse_mse": 0.0,
            "subject_coarse_psnr": 0.0,
            "subject_coarse_ssim": 0.0,
            "subject_refine_mse_gain": 0.0,
            "subject_refine_psnr_gain": 0.0,
            "subject_refine_ssim_gain": 0.0,
        }
        for subject_id in sorted(subject_metric_sums):
            count = float(max(1, subject_metric_counts[subject_id]))
            sums = subject_metric_sums[subject_id]
            row = {
                "subject_id": subject_id,
                "num_slices": int(subject_metric_counts[subject_id]),
                "sampled_mse": sums["sampled_mse"] / count,
                "sampled_psnr": sums["sampled_psnr"] / count,
                "sampled_ssim": sums["sampled_ssim"] / count,
                "coarse_mse": sums["coarse_mse"] / count,
                "coarse_psnr": sums["coarse_psnr"] / count,
                "coarse_ssim": sums["coarse_ssim"] / count,
                "refine_mse_gain": sums["refine_mse_gain"] / count,
                "refine_psnr_gain": sums["refine_psnr_gain"] / count,
                "refine_ssim_gain": sums["refine_ssim_gain"] / count,
                "task_source_modalities": list(active_source_modalities),
                "task_target_modality": str(getattr(dataset, "target_modality", "target")),
            }
            _replace_mse_with_psnr_derived(row, data_range=metric_data_range)
            per_subject_rows.append(row)
            subject_totals["subject_sampled_mse"] += row["sampled_mse"]
            subject_totals["subject_sampled_psnr"] += row["sampled_psnr"]
            subject_totals["subject_sampled_ssim"] += row["sampled_ssim"]
            subject_totals["subject_coarse_mse"] += row["coarse_mse"]
            subject_totals["subject_coarse_psnr"] += row["coarse_psnr"]
            subject_totals["subject_coarse_ssim"] += row["coarse_ssim"]
            subject_totals["subject_refine_mse_gain"] += row["refine_mse_gain"]
            subject_totals["subject_refine_psnr_gain"] += row["refine_psnr_gain"]
            subject_totals["subject_refine_ssim_gain"] += row["refine_ssim_gain"]

        num_subjects = float(len(per_subject_rows))
        trainer_style_subject_means = {
            key: value / num_subjects
            for key, value in subject_totals.items()
        }
        _replace_mse_with_psnr_derived(
            trainer_style_subject_means,
            data_range=metric_data_range,
            prefix="subject_",
        )
        ranked_foreground_rows = sorted(
            subject_top_foreground_rows.values(),
            key=lambda row: float(row["foreground_score"]),
            reverse=True,
        )

    elapsed_seconds = time.perf_counter() - started_at
    summary = {
        "split": None,
        "device": None,
        "num_steps": int(trainer.sampled_validation_steps),
        "source_modality_names": list(active_source_modalities),
        "target_modality": str(getattr(dataset, "target_modality", "target")),
        "task": {
            "sources": list(active_source_modalities),
            "target": str(getattr(dataset, "target_modality", "target")),
        },
        "task_dirname": task_label,
        "num_batches": int(num_batches_ran),
        "num_slices": int(num_slices_selected),
        "num_slices_total": int(num_slices_total),
        "num_slices_filtered_out": int(num_slices_filtered_out),
        "selected_slice_fraction": float(num_slices_selected) / float(max(1, num_slices_total)),
        "min_target_foreground_ratio": float(min_target_foreground_ratio),
        "num_subjects": int(len(per_subject_rows)),
        "elapsed_seconds": float(elapsed_seconds),
        "metric_reporting": {
            "psnr_aggregation": "arithmetic_mean",
            "mse_definition": "data_range^2 / 10^(aggregated_psnr / 10)",
            "data_range": metric_data_range,
            "note": "Reporting convention used in the manuscript; training losses are unchanged.",
        },
        "trainer_style_batch_means": trainer_style_batch_means,
        "trainer_style_subject_means": trainer_style_subject_means,
        "strict_slice_means": strict_slice_means,
        "max_foreground_score": (
            float(ranked_foreground_rows[0]["foreground_score"])
            if ranked_foreground_rows
            else None
        ),
    }
    return summary, per_subject_rows, ranked_foreground_rows


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config_path, normalize_paths=True)
    checkpoint_path = Path(args.checkpoint_path).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    train_args = dict(config.get("train_args", {}))
    if args.batch_size is not None:
        train_args["val_batch_size"] = int(args.batch_size)
    if args.num_workers is not None:
        train_args["num_workers"] = int(args.num_workers)
    config["train_args"] = train_args

    device = resolve_device(args.device or train_args.get("device"))
    output_dir = _resolve_output_dir(
        config=config,
        config_path=args.config_path,
        checkpoint_path=checkpoint_path,
        split=args.split,
        output_dir=args.output_dir,
    )

    dataset = build_dataset(config, split=args.split)
    selected_tasks, requested_sources, requested_target = _resolve_eval_tasks(
        dataset,
        requested_sources_arg=args.active_source_modalities,
        requested_target_arg=args.target_modality,
    )

    components = build_components(config, device=device)
    trainer, _ = build_stage_d_trainer(config, components=components, device=device)
    load_inference_checkpoint(checkpoint_path, components=components, device=device)

    if args.num_steps is not None:
        trainer.sampled_validation_steps = max(1, int(args.num_steps))
    trainer.progress_bar_refresh_rate = 0
    trainer.log_interval = 0
    trainer.status_log_every_n_steps = 0

    for module in (
        trainer.fusion_encoder,
        trainer.prior_generator,
        trainer.flow_unet,
        trainer.frequency_adapter,
        trainer.seg_teacher,
    ):
        if module is not None:
            module.eval()

    max_batches = max(0, int(args.max_batches))
    log_every = max(1, int(args.log_every))
    min_target_foreground_ratio = max(0.0, float(args.min_target_foreground_ratio))

    task_results: list[dict[str, Any]] = []
    is_dynamic = _supports_dynamic_tasks(dataset)
    try:
        if is_dynamic:
            for task in selected_tasks:
                dataset.set_eval_task(task)
                current_dataloader = build_dataloader(dataset, config=config, split=args.split)
                active_source_modalities = list(task["sources"])
                task_output_dir = output_dir / _task_dirname(task)
                task_output_dir.mkdir(parents=True, exist_ok=True)

                summary, per_subject_rows, ranked_foreground_rows = _run_single_evaluation(
                    dataset=dataset,
                    dataloader=current_dataloader,
                    trainer=trainer,
                    active_source_modalities=active_source_modalities,
                    max_batches=max_batches,
                    log_every=log_every,
                    min_target_foreground_ratio=min_target_foreground_ratio,
                    task=task,
                )
                summary.update(
                    {
                        "config_path": str(Path(args.config_path).expanduser().resolve()),
                        "checkpoint_path": str(checkpoint_path),
                        "split": args.split,
                        "device": str(device),
                    }
                )
                save_json(summary, task_output_dir / "summary.json")
                save_json({"items": per_subject_rows}, task_output_dir / "per_subject_metrics.json")
                _write_csv(per_subject_rows, task_output_dir / "per_subject_metrics.csv")
                save_json({"items": ranked_foreground_rows}, task_output_dir / "ranked_foreground_slices.json")
                _write_csv(ranked_foreground_rows, task_output_dir / "ranked_foreground_slices.csv")
                task_results.append(
                    {
                        "task": dict(task),
                        "task_dirname": _task_dirname(task),
                        "output_dir": str(task_output_dir),
                        "summary": summary,
                    }
                )
                print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
                print(f"Saved task summary to: {task_output_dir / 'summary.json'}", flush=True)
        else:
            dataloader = build_dataloader(dataset, config=config, split=args.split)
            active_source_modalities = requested_sources or resolve_active_source_modalities(
                args.active_source_modalities,
                available_modalities=tuple(getattr(dataset, "source_mods", [])),
            )
            summary, per_subject_rows, ranked_foreground_rows = _run_single_evaluation(
                dataset=dataset,
                dataloader=dataloader,
                trainer=trainer,
                active_source_modalities=active_source_modalities,
                max_batches=max_batches,
                log_every=log_every,
                min_target_foreground_ratio=min_target_foreground_ratio,
                task=None,
            )
            summary.update(
                {
                    "config_path": str(Path(args.config_path).expanduser().resolve()),
                    "checkpoint_path": str(checkpoint_path),
                    "split": args.split,
                    "device": str(device),
                }
            )
            save_json(summary, output_dir / "summary.json")
            save_json({"items": per_subject_rows}, output_dir / "per_subject_metrics.json")
            _write_csv(per_subject_rows, output_dir / "per_subject_metrics.csv")
            save_json({"items": ranked_foreground_rows}, output_dir / "ranked_foreground_slices.json")
            _write_csv(ranked_foreground_rows, output_dir / "ranked_foreground_slices.csv")
            print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
            print(f"Saved summary to: {output_dir / 'summary.json'}", flush=True)
            print(f"Saved per-subject metrics to: {output_dir / 'per_subject_metrics.json'}", flush=True)
            print(f"Saved per-subject csv to: {output_dir / 'per_subject_metrics.csv'}", flush=True)
            print(
                f"Saved ranked foreground slices to: {output_dir / 'ranked_foreground_slices.json'}",
                flush=True,
            )
            return
    finally:
        if is_dynamic:
            dataset.clear_eval_task()

    metric_data_range = float(trainer.metric_data_range)
    macro_trainer_style_batch_means = _average_metric_dicts(
        [item["summary"]["trainer_style_batch_means"] for item in task_results]
    )
    macro_trainer_style_subject_means = _average_metric_dicts(
        [item["summary"]["trainer_style_subject_means"] for item in task_results]
    )
    macro_strict_slice_means = _average_metric_dicts(
        [item["summary"]["strict_slice_means"] for item in task_results]
    )
    _replace_mse_with_psnr_derived(
        macro_trainer_style_batch_means,
        data_range=metric_data_range,
    )
    _replace_mse_with_psnr_derived(
        macro_trainer_style_subject_means,
        data_range=metric_data_range,
        prefix="subject_",
    )
    _replace_mse_with_psnr_derived(
        macro_strict_slice_means,
        data_range=metric_data_range,
    )

    aggregate = {
        "config_path": str(Path(args.config_path).expanduser().resolve()),
        "checkpoint_path": str(checkpoint_path),
        "split": args.split,
        "device": str(device),
        "num_tasks": len(task_results),
        "requested_source_modalities": requested_sources,
        "requested_target_modality": requested_target,
        "metric_reporting": {
            "psnr_aggregation": "arithmetic_mean",
            "mse_definition": "data_range^2 / 10^(aggregated_psnr / 10)",
            "data_range": metric_data_range,
            "note": "Reporting convention used in the manuscript; training losses are unchanged.",
        },
        "macro_trainer_style_batch_means": macro_trainer_style_batch_means,
        "macro_trainer_style_subject_means": macro_trainer_style_subject_means,
        "macro_strict_slice_means": macro_strict_slice_means,
        "tasks": task_results,
    }
    save_json(aggregate, output_dir / "summary_all_tasks.json")
    print(json.dumps(aggregate, indent=2, ensure_ascii=False), flush=True)
    print(f"Saved aggregate summary to: {output_dir / 'summary_all_tasks.json'}", flush=True)


if __name__ == "__main__":
    main()
