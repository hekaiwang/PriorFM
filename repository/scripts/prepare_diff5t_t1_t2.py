#!/usr/bin/env python3
"""Prepare the Diff5T T1/T2 data used by the paper."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to


DEFAULT_WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_ROOT = DEFAULT_WORKSPACE_ROOT / "datasets" / "raw" / "diff5t"
DEFAULT_OUTPUT_ROOT = DEFAULT_WORKSPACE_ROOT / "datasets" / "processed" / "diff5t"


@dataclass(frozen=True, slots=True)
class SubjectRecord:
    subject_id: str
    t1_path: str
    t2_path: str
    dwi_mask_path: str


def _find_single(subject_dir: Path, pattern: str) -> Path:
    matches = sorted(subject_dir.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No file matched '{pattern}' under {subject_dir}")
    if len(matches) > 1:
        raise RuntimeError(
            f"Expected exactly one file for '{pattern}' under {subject_dir}, got {len(matches)}"
        )
    return matches[0]


def discover_subjects(source_root: Path) -> list[SubjectRecord]:
    records: list[SubjectRecord] = []
    for subject_dir in sorted(source_root.iterdir()):
        if not subject_dir.is_dir() or not subject_dir.name.isdigit():
            continue
        t1_path = _find_single(
            subject_dir,
            "anat/t1w/dicom_img/preproc/*/T1w_acpc_dc_restore_brain.nii.gz",
        )
        t2_path = _find_single(
            subject_dir,
            "anat/t2w/dicom_img/preproc/*/T2w_acpc_dc_restore_brain.nii.gz",
        )
        dwi_mask_path = _find_single(
            subject_dir,
            "dwi/recon_img/preproc/*/nodif_brain_mask.nii.gz",
        )
        records.append(
            SubjectRecord(
                subject_id=subject_dir.name,
                t1_path=str(t1_path.resolve()),
                t2_path=str(t2_path.resolve()),
                dwi_mask_path=str(dwi_mask_path.resolve()),
            )
        )
    if not records:
        raise RuntimeError(f"No usable subjects found under {source_root}")
    return records


def _save_nifti(array: np.ndarray, reference: nib.spatialimages.SpatialImage, path: Path) -> None:
    header = reference.header.copy()
    header.set_data_dtype(array.dtype)
    nib.save(
        nib.Nifti1Image(array, affine=reference.affine, header=header),
        str(path),
    )


def _resample_image_to_reference(
    image: nib.spatialimages.SpatialImage,
    reference: nib.spatialimages.SpatialImage,
) -> np.ndarray:
    resampled = resample_from_to(image, reference, order=1)
    return np.asarray(resampled.get_fdata(dtype=np.float32), dtype=np.float32)


def _prepare_subject(
    record: SubjectRecord,
    *,
    subjects_root: Path,
    overwrite: bool,
) -> dict[str, object]:
    subject_dir = subjects_root / record.subject_id
    subject_dir.mkdir(parents=True, exist_ok=True)

    t1_out = subject_dir / f"{record.subject_id}_t1.nii.gz"
    t2_out = subject_dir / f"{record.subject_id}_t2.nii.gz"
    seg_out = subject_dir / f"{record.subject_id}_seg.nii.gz"

    if (
        not overwrite
        and t1_out.exists()
        and t2_out.exists()
        and seg_out.exists()
    ):
        seg_img = nib.load(str(seg_out))
        return {
            **asdict(record),
            "prepared_t1_path": str(t1_out),
            "prepared_t2_path": str(t2_out),
            "prepared_seg_path": str(seg_out),
            "shape": [int(v) for v in seg_img.shape[:3]],
        }

    t1_img = nib.load(record.t1_path)
    t2_img = nib.load(record.t2_path)
    dwi_mask_img = nib.load(record.dwi_mask_path)
    dwi_mask = np.asarray(dwi_mask_img.get_fdata() > 0, dtype=np.uint8)

    t1_resampled = _resample_image_to_reference(t1_img, dwi_mask_img)
    t2_resampled = _resample_image_to_reference(t2_img, dwi_mask_img)

    mask_f32 = dwi_mask.astype(np.float32, copy=False)
    t1_prepared = np.nan_to_num(t1_resampled * mask_f32, nan=0.0, posinf=0.0, neginf=0.0)
    t2_prepared = np.nan_to_num(t2_resampled * mask_f32, nan=0.0, posinf=0.0, neginf=0.0)

    t1_prepared = t1_prepared.astype(np.float32, copy=False)
    t2_prepared = t2_prepared.astype(np.float32, copy=False)
    seg_prepared = dwi_mask.astype(np.uint8, copy=False)

    _save_nifti(t1_prepared, dwi_mask_img, t1_out)
    _save_nifti(t2_prepared, dwi_mask_img, t2_out)
    _save_nifti(seg_prepared, dwi_mask_img, seg_out)

    return {
        **asdict(record),
        "prepared_t1_path": str(t1_out),
        "prepared_t2_path": str(t2_out),
        "prepared_seg_path": str(seg_out),
        "shape": [int(v) for v in dwi_mask.shape],
    }


def _iter_subject_ids(records: Iterable[SubjectRecord]) -> list[str]:
    return [record.subject_id for record in records]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare the aligned Diff5T T1/T2 dataset used by PriorFM."
    )
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--subject-ids",
        nargs="*",
        default=None,
        help="Optional explicit subject ids to process.",
    )
    parser.add_argument(
        "--max-subjects",
        type=int,
        default=0,
        help="Optional debug limit; 0 means process all subjects.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate prepared subject files even if they already exist.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_root = args.source_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    subjects_root = output_root / "subjects"
    subjects_root.mkdir(parents=True, exist_ok=True)

    records = discover_subjects(source_root)
    if args.subject_ids:
        selected = {str(subject_id) for subject_id in args.subject_ids}
        records = [record for record in records if record.subject_id in selected]
    max_subjects = max(0, int(args.max_subjects))
    if max_subjects > 0:
        records = records[:max_subjects]
    if not records:
        raise RuntimeError("No subjects selected for processing.")
    manifest_subjects = [
        _prepare_subject(
            record,
            subjects_root=subjects_root,
            overwrite=bool(args.overwrite),
        )
        for record in records
    ]

    manifest = {
        "source_root": str(source_root),
        "output_root": str(output_root),
        "subjects_root": str(subjects_root),
        "canonical_modalities": ["t1", "t2"],
        "num_subjects": len(records),
        "subject_ids": _iter_subject_ids(records),
        "subjects": manifest_subjects,
    }
    (output_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "status": "ok",
                "output_root": str(output_root),
                "subjects_root": str(subjects_root),
                "num_subjects": len(records),
                "canonical_modalities": manifest["canonical_modalities"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
