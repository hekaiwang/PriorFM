"""Visualize the best and worst 2D full-test subjects ranked by per-subject metrics."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Any, Optional

if __package__ in {None, ""}:  # pragma: no cover - direct script execution support
    sys.path.append(str(Path(__file__).resolve().parents[3]))

import numpy as np
import torch

from priorfm.scripts._common import (
    build_components,
    build_dataset,
    build_sampler,
    choose_case_brain_rich_slice_index,
    filter_source_modalities,
    load_inference_checkpoint,
    load_yaml_config,
    normalize_for_display,
    normalize_modality_name,
    resolve_active_source_modalities,
    resolve_device,
    save_json,
)


def _get_matplotlib_pyplot():
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise RuntimeError(
            "matplotlib is required for ranked visualization, but it could not be imported."
        ) from exc
    return plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize the best and worst subjects from 2D full-test metrics."
    )
    parser.add_argument("--config_path", type=str, required=True, help="Config snapshot path.")
    parser.add_argument("--checkpoint_path", type=str, required=True, help="Checkpoint path.")
    parser.add_argument(
        "--metrics_csv",
        type=str,
        required=True,
        help="Per-subject metrics CSV produced by evaluate_full_2d_metrics.py.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "valid", "val", "test"],
        help="Dataset split for visualization.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save the ranked visualizations.",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="sampled_psnr",
        choices=["sampled_psnr", "sampled_ssim", "sampled_mse"],
        help="Metric used for ranking subjects.",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=10,
        help="Number of top and bottom subjects to visualize.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional device override.",
    )
    parser.add_argument(
        "--num_steps",
        type=int,
        default=10,
        help="Number of ODE steps for visualization inference.",
    )
    parser.add_argument(
        "--active_source_modalities",
        type=str,
        default=None,
        help="Optional source subset. On unified datasets this selects a task when summary.json is absent.",
    )
    parser.add_argument(
        "--target_modality",
        type=str,
        default=None,
        help="Optional target modality. On unified datasets this selects a task when summary.json is absent.",
    )
    return parser.parse_args()


def _load_rows(csv_path: Path) -> list[dict[str, Any]]:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for row in reader:
            parsed = dict(row)
            parsed["num_slices"] = int(row["num_slices"])
            for key, value in row.items():
                if key in {"subject_id", "num_slices", "task_target_modality"}:
                    continue
                if key == "task_source_modalities":
                    parsed[key] = value
                    continue
                parsed[key] = float(value)
            rows.append(parsed)
    if not rows:
        raise ValueError(f"No rows found in metrics CSV: {csv_path}")
    return rows


def _choose_slice_index(
    case: dict[str, Any],
    *,
    active_source_modalities: list[str],
    target_modality: str,
) -> tuple[int, float]:
    modality_names = list(active_source_modalities) + [str(target_modality)]
    return choose_case_brain_rich_slice_index(
        case,
        modality_names=modality_names,
    )


def _to_single_batch(sample: dict[str, Any]) -> dict[str, Any]:
    batch_inputs = {
        name: tensor.unsqueeze(0)
        for name, tensor in sample["inputs"].items()
    }
    batch = {
        "inputs": batch_inputs,
        "avail_mask": sample.get("avail_mask").unsqueeze(0)
        if isinstance(sample.get("avail_mask"), torch.Tensor)
        else sample.get("avail_mask"),
        "task_available_mask": sample.get("task_available_mask").unsqueeze(0)
        if isinstance(sample.get("task_available_mask"), torch.Tensor)
        else sample.get("task_available_mask"),
        "target": sample["target"].unsqueeze(0),
        "target_modality_id": torch.tensor([int(sample["target_modality_id"])], dtype=torch.long),
        "seg_mask": sample.get("seg_mask").unsqueeze(0)
        if isinstance(sample.get("seg_mask"), torch.Tensor)
        else sample.get("seg_mask"),
        "roi_mask": sample.get("roi_mask").unsqueeze(0)
        if isinstance(sample.get("roi_mask"), torch.Tensor)
        else sample.get("roi_mask"),
        "meta": {
            "subject_id": [str(sample["meta"]["subject_id"])],
            "slice_idx": [int(sample["meta"]["slice_idx"])],
        },
    }
    return batch


def _supports_dynamic_tasks(dataset: Any) -> bool:
    return callable(getattr(dataset, "get_all_valid_tasks", None)) and callable(
        getattr(dataset, "set_eval_task", None)
    )


def _normalize_task(task: dict[str, Any]) -> dict[str, Any]:
    return {
        "sources": [str(modality) for modality in task.get("sources", [])],
        "target": str(task.get("target")),
    }


def _task_dirname(task: dict[str, Any]) -> str:
    return f"{'+'.join(str(modality).upper() for modality in task['sources'])}_to_{str(task['target']).upper()}"


def _load_task_from_summary(metrics_csv: Path) -> Optional[dict[str, Any]]:
    summary_path = metrics_csv.parent / "summary.json"
    if not summary_path.exists():
        return None
    data = load_yaml_config(summary_path) if summary_path.suffix in {".yaml", ".yml"} else None
    if data is None:
        import json

        with summary_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    task = data.get("task") if isinstance(data, dict) else None
    if not isinstance(task, dict):
        return None
    return _normalize_task(task)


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


def _resolve_visualization_task(
    dataset: Any,
    *,
    metrics_csv: Path,
    requested_sources_arg: Optional[str],
    requested_target_arg: Optional[str],
) -> tuple[Optional[dict[str, Any]], list[str]]:
    if not _supports_dynamic_tasks(dataset):
        active_sources = resolve_active_source_modalities(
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
        return None, active_sources

    summary_task = _load_task_from_summary(metrics_csv)
    if summary_task is not None:
        dataset.set_eval_task(summary_task)
        return summary_task, list(summary_task["sources"])

    requested_sources = None
    all_tasks = [_normalize_task(task) for task in dataset.get_all_valid_tasks()]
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

    selected = []
    for task in all_tasks:
        if requested_target is not None and normalize_modality_name(task["target"]) != normalize_modality_name(
            requested_target
        ):
            continue
        if requested_sources is not None:
            task_sources = [str(modality) for modality in task["sources"]]
            if len(task_sources) != len(requested_sources):
                continue
            if {
                normalize_modality_name(modality) for modality in task_sources
            } != {
                normalize_modality_name(modality) for modality in requested_sources
            }:
                continue
        selected.append(task)

    if len(selected) != 1:
        raise ValueError(
            "Unified visualization requires exactly one task. "
            "Pass --active_source_modalities/--target_modality or use a metrics CSV inside a task directory."
        )
    dataset.set_eval_task(selected[0])
    return selected[0], list(selected[0]["sources"])


def _visualize_group(
    *,
    title: str,
    rows: list[dict[str, Any]],
    dataset,
    sampler,
    active_source_modalities: list[str],
    metric_name: str,
    num_steps: int,
    output_path: Path,
) -> list[dict[str, Any]]:
    plt = _get_matplotlib_pyplot()
    nrows = len(rows)
    source_names = [
        str(name).upper()
        for name in active_source_modalities
    ]
    target_name = str(getattr(dataset, "target_modality", "target")).upper()
    col_titles = source_names + ["Coarse", f"Generated ({target_name})", f"Target ({target_name})", "|Err|"]
    ncols = len(col_titles)
    figure, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 3.0 * nrows))
    if nrows == 1:
        axes = np.expand_dims(axes, axis=0)
    metadata_rows: list[dict[str, Any]] = []

    for col_idx, col_title in enumerate(col_titles):
        axes[0, col_idx].set_title(col_title)

    for row_idx, row in enumerate(rows):
        subject_id = str(row["subject_id"])
        case = dataset.load_subject_case(subject_id)
        slice_idx, brain_score = _choose_slice_index(
            case,
            active_source_modalities=active_source_modalities,
            target_modality=str(getattr(dataset, "target_modality", "target")),
        )
        sample = dataset.build_slice_sample(subject_id, slice_idx)
        batch = _to_single_batch(sample)
        batch["inputs"] = filter_source_modalities(
            batch["inputs"],
            active_modalities=active_source_modalities,
        )
        batch["avail_mask"] = None
        sampling_output = sampler.forward(
            source_modalities=batch["inputs"],
            target_mod_id=batch["target_modality_id"],
            avail_mask=batch.get("avail_mask"),
            task_available_mask=batch.get("task_available_mask"),
            num_steps=num_steps,
            return_trajectory=False,
            return_details=True,
        )

        for col_idx, modality_name in enumerate(source_names):
            center_slice = batch["inputs"][modality_name][0]
            center_slice = center_slice[center_slice.shape[0] // 2]
            axes[row_idx, col_idx].imshow(normalize_for_display(center_slice), cmap="gray")
            axes[row_idx, col_idx].axis("off")

        coarse_image = sampling_output.coarse_prior[0, 0].detach().float().cpu()
        generated_image = sampling_output.sample[0, 0].detach().float().cpu()
        target_image = batch["target"][0, 0].detach().float().cpu()
        error_image = torch.abs(generated_image - target_image)

        display_tensors = [coarse_image, generated_image, target_image, error_image]
        start_col = len(source_names)
        error_col = ncols - 1
        for offset, tensor in enumerate(display_tensors, start=start_col):
            cmap = "inferno" if offset == error_col else "gray"
            axes[row_idx, offset].imshow(normalize_for_display(tensor), cmap=cmap)
            axes[row_idx, offset].axis("off")

        generated_col = start_col + 1
        metrics_text = (
            f"PSNR: {float(row['sampled_psnr']):.2f}\n"
            f"SSIM: {float(row['sampled_ssim']):.4f}"
        )
        axes[row_idx, generated_col].text(
            0.03,
            0.97,
            metrics_text,
            transform=axes[row_idx, generated_col].transAxes,
            ha="left",
            va="top",
            fontsize=9,
            color="white",
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "black",
                "edgecolor": "white",
                "linewidth": 0.5,
                "alpha": 0.7,
            },
        )

        label = (
            f"{row_idx + 1}. {subject_id}\n"
            f"{metric_name}={row[metric_name]:.4f}\n"
            f"slice={slice_idx}\n"
            f"brain_ratio={brain_score:.4f}"
        )
        axes[row_idx, 0].set_ylabel(label, rotation=0, labelpad=85, va="center", fontsize=9)

        metadata_rows.append(
            {
                "rank": row_idx + 1,
                "subject_id": subject_id,
                "slice_idx": slice_idx,
                "brain_score": float(brain_score),
                metric_name: float(row[metric_name]),
                "sampled_ssim": float(row["sampled_ssim"]),
                "sampled_mse": float(row["sampled_mse"]),
                "task_source_modalities": list(active_source_modalities),
                "task_target_modality": str(getattr(dataset, "target_modality", "target")),
            }
        )

    figure.suptitle(title, fontsize=16)
    figure.tight_layout(rect=(0.02, 0.02, 1.0, 0.98))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return metadata_rows


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config_path, normalize_paths=True)
    device = resolve_device(args.device or config.get("train_args", {}).get("device"))

    metrics_csv = Path(args.metrics_csv).expanduser().resolve()
    rows = _load_rows(metrics_csv)
    reverse = args.metric != "sampled_mse"
    ranked_rows = sorted(rows, key=lambda row: float(row[args.metric]), reverse=reverse)
    top_k = max(1, min(int(args.top_k), len(ranked_rows)))
    best_rows = ranked_rows[:top_k]
    worst_rows = ranked_rows[-top_k:]
    if reverse:
        worst_rows = list(reversed(worst_rows))

    dataset = build_dataset(config, split=args.split)
    task, active_source_modalities = _resolve_visualization_task(
        dataset,
        metrics_csv=metrics_csv,
        requested_sources_arg=args.active_source_modalities,
        requested_target_arg=args.target_modality,
    )

    components = build_components(config, device=device)
    load_inference_checkpoint(args.checkpoint_path, components=components, device=device)
    sampler = build_sampler(components)

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    best_meta = _visualize_group(
        title=f"Best {top_k} subjects by {args.metric}",
        rows=best_rows,
        dataset=dataset,
        sampler=sampler,
        active_source_modalities=active_source_modalities,
        metric_name=args.metric,
        num_steps=int(args.num_steps),
        output_path=output_dir / f"best{top_k}_grid.png",
    )
    worst_meta = _visualize_group(
        title=f"Worst {top_k} subjects by {args.metric}",
        rows=worst_rows,
        dataset=dataset,
        sampler=sampler,
        active_source_modalities=active_source_modalities,
        metric_name=args.metric,
        num_steps=int(args.num_steps),
        output_path=output_dir / f"worst{top_k}_grid.png",
    )

    payload = {
        "metric": args.metric,
        "checkpoint_path": str(Path(args.checkpoint_path).expanduser().resolve()),
        "source_modality_names": list(active_source_modalities),
        "target_modality": str(getattr(dataset, "target_modality", "target")),
        "task": task,
        "task_dirname": _task_dirname(task) if task is not None else None,
        "best": best_meta,
        "worst": worst_meta,
    }
    save_json(payload, output_dir / "ranked_subjects.json")
    print(f"Saved ranked visualizations to: {output_dir}", flush=True)

    if _supports_dynamic_tasks(dataset):
        dataset.clear_eval_task()


if __name__ == "__main__":
    main()
