#!/usr/bin/env python3
"""Prepare BraTS2021 volumes for the paper protocol."""

from __future__ import annotations

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np


DEFAULT_WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_ROOT = DEFAULT_WORKSPACE_ROOT / "datasets" / "raw" / "brats2021"
DEFAULT_OUTPUT_ROOT = DEFAULT_WORKSPACE_ROOT / "datasets" / "processed" / "brats2021"
DEFAULT_EXCLUDE_CASE_IDS: list[str] = []
INPUT_MODALITIES = ("t1", "t1ce", "t2", "flair")
ALL_MODALITIES = (*INPUT_MODALITIES, "seg")


def _compute_center_window(
    *,
    brain_mask: np.ndarray,
    fixed_slices: int,
) -> tuple[int, int, int, int, int]:
    depth = int(brain_mask.shape[2])
    if fixed_slices <= 0:
        raise ValueError(f"fixed_slices must be positive, got {fixed_slices}.")
    if fixed_slices > depth:
        raise ValueError(f"fixed_slices={fixed_slices} exceeds volume depth={depth}.")

    brain_slices = np.where(np.any(brain_mask, axis=(0, 1)))[0]
    if brain_slices.size == 0:
        brain_start = 0
        brain_end = depth - 1
    else:
        brain_start = int(brain_slices[0])
        brain_end = int(brain_slices[-1])

    center_idx = (brain_start + brain_end) // 2
    start_idx = center_idx - fixed_slices // 2
    start_idx = max(0, min(start_idx, depth - fixed_slices))
    stop_idx = start_idx + fixed_slices
    return start_idx, stop_idx, brain_start, brain_end, center_idx


def _crop_and_save(
    *,
    src_path: Path,
    dst_path: Path,
    z_start: int,
    z_stop: int,
) -> dict[str, object]:
    image = nib.load(str(src_path))
    cropped = image.slicer[:, :, z_start:z_stop]
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(cropped, str(dst_path))
    return {
        "path": str(dst_path),
        "shape": [int(v) for v in cropped.shape[:3]],
    }


def _process_case(
    case_id: str,
    *,
    source_root: Path,
    output_subjects_root: Path,
    fixed_slices: int,
) -> dict[str, object]:
    case_dir = source_root / case_id
    modality_paths = {modality: case_dir / f"{case_id}_{modality}.nii.gz" for modality in ALL_MODALITIES}
    missing = [modality for modality, path in modality_paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"{case_id} is missing files for modalities: {missing}")

    modality_arrays = []
    for modality in INPUT_MODALITIES:
        image = nib.load(str(modality_paths[modality]))
        modality_arrays.append(np.asarray(image.dataobj) > 0)
    brain_mask = np.logical_or.reduce(modality_arrays)
    z_start, z_stop, brain_start, brain_end, center_idx = _compute_center_window(
        brain_mask=brain_mask,
        fixed_slices=fixed_slices,
    )

    output_case_dir = output_subjects_root / case_id
    output_case_dir.mkdir(parents=True, exist_ok=True)
    saved_files = {}
    for modality in ALL_MODALITIES:
        saved_files[modality] = _crop_and_save(
            src_path=modality_paths[modality],
            dst_path=output_case_dir / f"{case_id}_{modality}.nii.gz",
            z_start=z_start,
            z_stop=z_stop,
        )

    return {
        "case_id": case_id,
        "source_case_dir": str(case_dir),
        "output_case_dir": str(output_case_dir),
        "brain_start": brain_start,
        "brain_end": brain_end,
        "brain_depth": brain_end - brain_start + 1,
        "brain_center_idx": center_idx,
        "selected_z_start": z_start,
        "selected_z_stop": z_stop,
        "selected_depth": z_stop - z_start,
        "files": saved_files,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare BraTS2021 T1/T1ce/T2/FLAIR data with 155 axial slices."
    )
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--fixed-slices", type=int, default=155)
    parser.add_argument("--exclude-case-ids", nargs="*", default=DEFAULT_EXCLUDE_CASE_IDS)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_root = args.source_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    output_subjects_root = output_root / "subjects"
    exclude_case_ids = {str(case_id) for case_id in args.exclude_case_ids}

    if not source_root.exists():
        raise FileNotFoundError(f"source root does not exist: {source_root}")

    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"output root already exists: {output_root}")
        shutil.rmtree(output_root)
    output_subjects_root.mkdir(parents=True, exist_ok=True)

    discovered_case_ids = sorted(path.name for path in source_root.iterdir() if path.is_dir())
    kept_case_ids = [case_id for case_id in discovered_case_ids if case_id not in exclude_case_ids]
    missing_excludes = sorted(exclude_case_ids - set(discovered_case_ids))

    case_rows: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=max(1, int(args.num_workers))) as executor:
        futures = [
            executor.submit(
                _process_case,
                case_id,
                source_root=source_root,
                output_subjects_root=output_subjects_root,
                fixed_slices=int(args.fixed_slices),
            )
            for case_id in kept_case_ids
        ]
        for future in futures:
            case_rows.append(future.result())

    case_rows.sort(key=lambda row: str(row["case_id"]))
    manifest = {
        "source_root": str(source_root),
        "output_root": str(output_root),
        "subjects_root": str(output_subjects_root),
        "modalities": list(INPUT_MODALITIES),
        "segmentation_modality": "seg",
        "excluded_case_ids": sorted(exclude_case_ids),
        "missing_excluded_case_ids": missing_excludes,
        "num_discovered_cases": len(discovered_case_ids),
        "num_kept_cases": len(kept_case_ids),
        "slice_selection": {
            "mode": "fixed_brain_center_window",
            "fixed_slices": int(args.fixed_slices),
            "center_definition": "floor((brain_start + brain_end) / 2)",
            "clamp_to_full_volume": True,
        },
        "cases": case_rows,
    }
    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        json.dumps(
            {
                "status": "ok",
                "source_root": str(source_root),
                "output_root": str(output_root),
                "num_discovered_cases": len(discovered_case_ids),
                "num_kept_cases": len(kept_case_ids),
                "excluded_case_ids": sorted(exclude_case_ids),
                "fixed_slices": int(args.fixed_slices),
                "manifest_path": str(manifest_path),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
