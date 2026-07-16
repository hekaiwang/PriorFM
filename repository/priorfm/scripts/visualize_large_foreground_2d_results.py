"""Render top large-foreground PriorFM slices for each evaluated task."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Optional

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


def _get_pillow_modules():
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception as exc:
        raise RuntimeError(
            "Pillow is required for visualization, but it could not be imported."
        ) from exc
    return Image, ImageDraw, ImageFont


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize the largest-foreground slices from full PriorFM evaluation results."
    )
    parser.add_argument("--config_path", type=str, required=True, help="Config snapshot path.")
    parser.add_argument("--checkpoint_path", type=str, required=True, help="Checkpoint path.")
    parser.add_argument(
        "--eval_root_dir",
        type=str,
        required=True,
        help="Root directory produced by evaluate_full_2d_metrics.py.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="valid",
        choices=["train", "valid", "val", "test"],
        help="Dataset split for visualization.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory to save rendered visualizations. Defaults to <eval_root_dir>/large_foreground_visuals.",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        help="Number of large-foreground slices to visualize per task.",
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
        help="Optional comma-separated source subset filter for unified datasets.",
    )
    parser.add_argument(
        "--target_modality",
        type=str,
        default=None,
        help="Optional target modality filter for unified datasets.",
    )
    return parser.parse_args()


def _supports_dynamic_tasks(dataset: Any) -> bool:
    return callable(getattr(dataset, "get_all_valid_tasks", None)) and callable(
        getattr(dataset, "set_eval_task", None)
    )


def _normalize_task(task: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "sources": [str(modality) for modality in task.get("sources", [])],
        "target": str(task.get("target")),
    }


def _task_dirname(task: Mapping[str, Any]) -> str:
    return f"{'+'.join(str(modality).upper() for modality in task['sources'])}_to_{str(task['target']).upper()}"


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


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object at {path}, got {type(data)!r}.")
    return data


def _discover_task_entries(
    eval_root_dir: Path,
    *,
    requested_sources_arg: Optional[str],
    requested_target_arg: Optional[str],
) -> list[tuple[dict[str, Any], Path]]:
    summary_all_path = eval_root_dir / "summary_all_tasks.json"
    entries: list[tuple[dict[str, Any], Path]] = []

    requested_sources: Optional[list[str]] = None
    requested_target: Optional[str] = None

    if summary_all_path.exists():
        summary_all = _load_json(summary_all_path)
        raw_tasks = summary_all.get("tasks", [])
        if not isinstance(raw_tasks, list):
            raise ValueError(f"Invalid tasks payload in {summary_all_path}.")

        task_universe = [_normalize_task(item.get("task", {})) for item in raw_tasks if isinstance(item, dict)]
        if requested_sources_arg not in {None, "", "all"}:
            source_universe = sorted(
                {
                    str(modality)
                    for task in task_universe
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
                {str(task["target"]) for task in task_universe},
                key=lambda value: value.upper(),
            ),
        )

        for item in raw_tasks:
            if not isinstance(item, dict):
                continue
            task = _normalize_task(item.get("task", {}))
            if not _task_matches_filters(
                task,
                requested_sources=requested_sources,
                requested_target=requested_target,
            ):
                continue
            output_dir = Path(str(item["output_dir"])).expanduser().resolve()
            entries.append((task, output_dir))
    else:
        candidate_dirs = sorted(
            path for path in eval_root_dir.iterdir()
            if path.is_dir() and (path / "summary.json").exists()
        )
        if requested_sources_arg not in {None, "", "all"} or requested_target_arg not in {None, "", "all"}:
            task_universe = []
            for task_dir in candidate_dirs:
                summary = _load_json(task_dir / "summary.json")
                task_universe.append(_normalize_task(summary.get("task", {})))
            if requested_sources_arg not in {None, "", "all"}:
                source_universe = sorted(
                    {
                        str(modality)
                        for task in task_universe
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
                    {str(task["target"]) for task in task_universe},
                    key=lambda value: value.upper(),
                ),
            )

        for task_dir in candidate_dirs:
            summary = _load_json(task_dir / "summary.json")
            task = _normalize_task(summary.get("task", {}))
            if not _task_matches_filters(
                task,
                requested_sources=requested_sources,
                requested_target=requested_target,
            ):
                continue
            entries.append((task, task_dir))

    if not entries:
        raise ValueError(
            "No task directories matched the requested filters under "
            f"{eval_root_dir}."
        )
    return entries


def _to_single_batch(sample: dict[str, Any]) -> dict[str, Any]:
    batch_inputs = {
        name: tensor.unsqueeze(0)
        for name, tensor in sample["inputs"].items()
    }
    return {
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


def _load_ranked_foreground_rows(path: Path) -> list[dict[str, Any]]:
    payload = _load_json(path)
    rows = payload.get("items", [])
    if not isinstance(rows, list):
        raise ValueError(f"Invalid items payload in {path}.")
    parsed_rows: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        parsed_rows.append(
            {
                "subject_id": str(row["subject_id"]),
                "slice_idx": int(row["slice_idx"]),
                "foreground_score": float(row["foreground_score"]),
                "task_source_modalities": [str(item) for item in row.get("task_source_modalities", [])],
                "task_target_modality": str(row.get("task_target_modality", "")),
            }
        )
    if not parsed_rows:
        raise ValueError(f"No ranked foreground rows found in {path}.")
    return parsed_rows


def _select_brain_rich_rows(
    *,
    dataset,
    candidate_rows: list[dict[str, Any]],
    active_source_modalities: list[str],
    target_modality: str,
    top_k: int,
) -> list[dict[str, Any]]:
    subject_ids: list[str] = []
    seen_subject_ids: set[str] = set()
    for row in candidate_rows:
        subject_id = str(row["subject_id"])
        if subject_id in seen_subject_ids:
            continue
        seen_subject_ids.add(subject_id)
        subject_ids.append(subject_id)

    modality_names = list(active_source_modalities) + [str(target_modality)]
    selected_rows: list[dict[str, Any]] = []
    for subject_id in subject_ids:
        case = dataset.load_subject_case(subject_id)
        slice_idx, brain_score = choose_case_brain_rich_slice_index(
            case,
            modality_names=modality_names,
        )
        selected_rows.append(
            {
                "subject_id": subject_id,
                "slice_idx": int(slice_idx),
                "brain_score": float(brain_score),
                "task_source_modalities": list(active_source_modalities),
                "task_target_modality": str(target_modality),
            }
        )

    selected_rows.sort(
        key=lambda row: (float(row["brain_score"]), str(row["subject_id"])),
        reverse=True,
    )
    return selected_rows[: max(1, int(top_k))]


def _to_uint8_image(image: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)
    return np.rint(clipped * 255.0).astype(np.uint8, copy=False)


def _to_rgb_tile(image: np.ndarray, *, kind: str = "gray") -> np.ndarray:
    image_uint8 = _to_uint8_image(image)
    if kind == "gray":
        return np.repeat(image_uint8[..., None], 3, axis=2)
    if kind == "error":
        x = image_uint8.astype(np.float32) / 255.0
        red = np.rint(np.clip(1.6 * x, 0.0, 1.0) * 255.0).astype(np.uint8)
        green = np.rint(np.clip(0.75 * x, 0.0, 1.0) * 255.0).astype(np.uint8)
        blue = np.rint(np.clip(0.2 * x, 0.0, 1.0) * 255.0).astype(np.uint8)
        return np.stack([red, green, blue], axis=2)
    raise ValueError(f"Unsupported tile kind: {kind!r}")


def _visualize_task(
    *,
    rows: list[dict[str, Any]],
    dataset,
    sampler,
    active_source_modalities: list[str],
    num_steps: int,
    output_path: Path,
    title: str,
) -> list[dict[str, Any]]:
    Image, ImageDraw, ImageFont = _get_pillow_modules()
    nrows = len(rows)
    if nrows <= 0:
        raise ValueError("rows cannot be empty for visualization.")

    source_names = [str(name).upper() for name in active_source_modalities]
    target_name = str(getattr(dataset, "target_modality", "target")).upper()
    col_titles = source_names + ["Coarse", f"Generated ({target_name})", f"Target ({target_name})", "|Err|"]
    ncols = len(col_titles)

    rendered_rows: list[dict[str, Any]] = []
    rendered_tiles: list[list[np.ndarray]] = []
    row_labels: list[str] = []

    for row_idx, row in enumerate(rows):
        subject_id = str(row["subject_id"])
        slice_idx = int(row["slice_idx"])
        sample = dataset.build_slice_sample(subject_id, slice_idx)
        batch = _to_single_batch(sample)
        batch["inputs"] = filter_source_modalities(
            batch["inputs"],
            active_modalities=active_source_modalities,
        )
        batch["avail_mask"] = None
        with torch.no_grad():
            sampling_output = sampler.forward(
                source_modalities=batch["inputs"],
                target_mod_id=batch["target_modality_id"],
                avail_mask=batch.get("avail_mask"),
                task_available_mask=batch.get("task_available_mask"),
                num_steps=num_steps,
                return_trajectory=False,
                return_details=True,
            )

        row_tiles: list[np.ndarray] = []
        for col_idx, modality_name in enumerate(source_names):
            center_slice = batch["inputs"][modality_name][0]
            center_slice = center_slice[center_slice.shape[0] // 2]
            row_tiles.append(_to_rgb_tile(normalize_for_display(center_slice), kind="gray"))

        coarse_image = sampling_output.coarse_prior[0, 0].detach().float().cpu()
        generated_image = sampling_output.sample[0, 0].detach().float().cpu()
        target_image = batch["target"][0, 0].detach().float().cpu()
        error_image = torch.abs(generated_image - target_image)

        row_tiles.extend(
            [
                _to_rgb_tile(normalize_for_display(coarse_image), kind="gray"),
                _to_rgb_tile(normalize_for_display(generated_image), kind="gray"),
                _to_rgb_tile(normalize_for_display(target_image), kind="gray"),
                _to_rgb_tile(normalize_for_display(error_image), kind="error"),
            ]
        )
        rendered_tiles.append(row_tiles)
        row_labels.append(
            f"{row_idx + 1}. {subject_id}\n"
            f"slice={slice_idx}\n"
            f"brain_ratio={float(row['brain_score']):.4f}"
        )

        rendered_rows.append(
            {
                "rank": row_idx + 1,
                "subject_id": subject_id,
                "slice_idx": slice_idx,
                "brain_score": float(row["brain_score"]),
                "task_source_modalities": list(active_source_modalities),
                "task_target_modality": str(getattr(dataset, "target_modality", "target")),
            }
        )

    tile_h, tile_w = rendered_tiles[0][0].shape[:2]
    title_h = 30
    header_h = 26
    label_w = 170
    pad_x = 8
    pad_y = 8
    outer_margin = 12
    canvas_w = outer_margin * 2 + label_w + ncols * tile_w + max(0, ncols - 1) * pad_x
    canvas_h = (
        outer_margin * 2
        + title_h
        + header_h
        + nrows * tile_h
        + max(0, nrows - 1) * pad_y
    )

    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    draw.text((outer_margin, outer_margin), title, fill=(0, 0, 0), font=font)

    grid_x0 = outer_margin + label_w
    grid_y0 = outer_margin + title_h + header_h
    for col_idx, col_title in enumerate(col_titles):
        x = grid_x0 + col_idx * (tile_w + pad_x)
        draw.text((x, outer_margin + title_h), col_title, fill=(0, 0, 0), font=font)

    for row_idx, (row_tiles, row_label) in enumerate(zip(rendered_tiles, row_labels)):
        y = grid_y0 + row_idx * (tile_h + pad_y)
        draw.multiline_text(
            (outer_margin, y + 6),
            row_label,
            fill=(0, 0, 0),
            font=font,
            spacing=3,
        )
        for col_idx, tile in enumerate(row_tiles):
            x = grid_x0 + col_idx * (tile_w + pad_x)
            canvas.paste(Image.fromarray(tile, mode="RGB"), (x, y))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    return rendered_rows


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config_path, normalize_paths=True)
    device = resolve_device(args.device or config.get("train_args", {}).get("device"))
    eval_root_dir = Path(args.eval_root_dir).expanduser().resolve()
    if not eval_root_dir.exists():
        raise FileNotFoundError(f"Evaluation root directory not found: {eval_root_dir}")

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir is not None
        else eval_root_dir / "large_foreground_visuals"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = build_dataset(config, split=args.split)
    task_entries = _discover_task_entries(
        eval_root_dir,
        requested_sources_arg=args.active_source_modalities,
        requested_target_arg=args.target_modality,
    )

    components = build_components(config, device=device)
    load_inference_checkpoint(args.checkpoint_path, components=components, device=device)
    sampler = build_sampler(components)

    for module in (
        components.fusion_encoder,
        components.prior_generator,
        components.flow_unet,
        components.frequency_adapter,
        components.seg_teacher,
    ):
        if module is not None:
            module.eval()

    rendered_tasks: list[dict[str, Any]] = []
    is_dynamic = _supports_dynamic_tasks(dataset)
    try:
        for task, task_eval_dir in task_entries:
            if is_dynamic:
                dataset.set_eval_task(task)

            ranked_path = task_eval_dir / "ranked_foreground_slices.json"
            summary_path = task_eval_dir / "summary.json"
            if not ranked_path.exists():
                raise FileNotFoundError(
                    f"Expected ranked foreground metadata at {ranked_path}. "
                    "Please run evaluate_full_2d_metrics.py first."
                )
            if not summary_path.exists():
                raise FileNotFoundError(f"Expected task summary at {summary_path}.")

            ranked_rows = _load_ranked_foreground_rows(ranked_path)
            top_k = min(max(1, int(args.top_k)), len(ranked_rows))
            selected_rows = _select_brain_rich_rows(
                dataset=dataset,
                candidate_rows=ranked_rows,
                active_source_modalities=list(task["sources"]),
                target_modality=str(task["target"]),
                top_k=top_k,
            )
            task_name = _task_dirname(task)
            task_output_dir = output_dir / task_name
            rendered_rows = _visualize_task(
                rows=selected_rows,
                dataset=dataset,
                sampler=sampler,
                active_source_modalities=list(task["sources"]),
                num_steps=max(1, int(args.num_steps)),
                output_path=task_output_dir / f"top{top_k}_large_foreground_grid.png",
                title=f"Top {top_k} brain-rich slices: {task_name}",
            )

            payload = {
                "task": dict(task),
                "task_dirname": task_name,
                "checkpoint_path": str(Path(args.checkpoint_path).expanduser().resolve()),
                "eval_task_dir": str(task_eval_dir),
                "selection_mode": "brain_occupancy_ratio",
                "rendered": rendered_rows,
            }
            save_json(payload, task_output_dir / "selected_large_foreground_slices.json")
            rendered_tasks.append(
                {
                    "task": dict(task),
                    "task_dirname": task_name,
                    "output_dir": str(task_output_dir),
                    "num_rendered": len(rendered_rows),
                }
            )
            print(
                f"Saved large-foreground visualization for {task_name} to "
                f"{task_output_dir / f'top{top_k}_large_foreground_grid.png'}",
                flush=True,
            )
    finally:
        if is_dynamic:
            dataset.clear_eval_task()

    aggregate = {
        "config_path": str(Path(args.config_path).expanduser().resolve()),
        "checkpoint_path": str(Path(args.checkpoint_path).expanduser().resolve()),
        "eval_root_dir": str(eval_root_dir),
        "split": args.split,
        "top_k": max(1, int(args.top_k)),
        "num_tasks": len(rendered_tasks),
        "tasks": rendered_tasks,
    }
    save_json(aggregate, output_dir / "summary_large_foreground_visuals.json")
    print(
        f"Saved aggregate large-foreground visualization summary to: "
        f"{output_dir / 'summary_large_foreground_visuals.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
