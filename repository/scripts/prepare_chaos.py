#!/usr/bin/env python3
"""Prepare the CHAOS T1in/T1out paper-protocol dataset."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path


DEFAULT_WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_ROOT = DEFAULT_WORKSPACE_ROOT / "datasets" / "raw" / "chaos"
DEFAULT_OUTPUT_NAME = "processed/chaos"
DEFAULT_DATASET_PREFIX = "chaos_t1in_t1out_paper"
DEFAULT_SPLITS_ROOT = (
    DEFAULT_WORKSPACE_ROOT / "splits" / "paper_protocol" / "chaos_5fold_seed42"
)

TRAIN_SPLIT = "train"
TEST_SPLIT = "test"
MODALITIES = ("t1in", "t1out")
SOURCE_MODALITY_NAMES = {
    "t1in": "T1in",
    "t1out": "T1out",
}


def _read_subject_ids(split_root: Path) -> list[str]:
    ids = set()
    for path in split_root.glob("image_*_T1in.nii.gz"):
        stem = path.name
        subject_id = stem[len("image_") : -len("_T1in.nii.gz")]
        ids.add(subject_id)
    return sorted(ids, key=lambda item: int(item))


def _safe_link(src: Path, dst: Path, overwrite: bool) -> None:
    if dst.exists() or dst.is_symlink():
        if not overwrite:
            return
        dst.unlink()
    dst.symlink_to(src)


def _ensure_subject(
    *,
    subject_id: str,
    split: str,
    source_root: Path,
    subjects_root: Path,
    overwrite: bool,
) -> dict[str, str]:
    subject_dir = subjects_root / subject_id
    subject_dir.mkdir(parents=True, exist_ok=True)
    split_root = source_root / split

    prepared: dict[str, str] = {
        "subject_id": subject_id,
        "split": split,
    }
    for modality in MODALITIES:
        src = split_root / f"image_{subject_id}_{SOURCE_MODALITY_NAMES[modality]}.nii.gz"
        if not src.exists():
            raise FileNotFoundError(f"Missing {modality} file for subject {subject_id}: {src}")
        dst = subject_dir / f"{subject_id}_{modality}.nii.gz"
        _safe_link(src.resolve(), dst, overwrite=overwrite)
        prepared[modality] = str(dst)

    # Binary foreground guidance only needs seg > 0. Reusing T1in keeps all cases valid.
    seg_dst = subject_dir / f"{subject_id}_seg.nii.gz"
    _safe_link((subject_dir / f"{subject_id}_t1in.nii.gz").resolve(), seg_dst, overwrite=overwrite)
    prepared["seg"] = str(seg_dst)
    return prepared


def _write_dataset_stub(
    *,
    output_pkl: Path,
    subjects_root: Path,
    dataset_name: str,
    train_file: Path,
    valid_file: Path,
    target_hw: tuple[int, int],
    slice_radius: int,
    seed: int,
    log_every_cases: int,
) -> None:
    train_ids = [line.strip() for line in train_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    valid_ids = [line.strip() for line in valid_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    discovered_ids = sorted([path.name for path in subjects_root.iterdir() if path.is_dir()], key=int)
    combined_ids = sorted(set(train_ids) | set(valid_ids), key=int)
    if combined_ids != discovered_ids:
        raise ValueError(
            "Split files do not match discovered CHAOS T1in/T1out subjects: "
            f"discovered={len(discovered_ids)} combined={len(combined_ids)}"
        )

    output_json = output_pkl.with_suffix(".json")
    meta = {
        "dataset_name": dataset_name,
        "source_raw_root": str(subjects_root),
        "modalities": list(MODALITIES),
        "seed": int(seed),
        "slice_radius": int(slice_radius),
        "channels_per_modality_sample": int(slice_radius) * 2 + 1,
        "target_hw": [int(target_hw[0]), int(target_hw[1])],
        "case_split_counts": {
            "train": len(train_ids),
            "valid": len(valid_ids),
            "test": 0,
        },
        "explicit_split_files": {
            "train": str(train_file),
            "valid": str(valid_file),
            "test": None,
        },
        "log_every_cases": int(log_every_cases),
    }
    payload = {
        "format": "priorfm_dataset_stub",
        "version": 1,
        "meta_json": str(output_json),
    }
    output_pkl.parent.mkdir(parents=True, exist_ok=True)
    with output_pkl.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    output_json.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare a complete CHAOS T1in/T1out dataset and 5-fold unified stubs."
    )
    parser.add_argument("--workspace-root", type=Path, default=DEFAULT_WORKSPACE_ROOT)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-name", type=str, default=DEFAULT_OUTPUT_NAME)
    parser.add_argument("--dataset-prefix", type=str, default=DEFAULT_DATASET_PREFIX)
    parser.add_argument("--splits-root", type=Path, default=DEFAULT_SPLITS_ROOT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--slice-radius", type=int, default=1)
    parser.add_argument("--target-hw", nargs=2, type=int, default=(400, 400))
    parser.add_argument("--log-every-cases", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    workspace_root = args.workspace_root.expanduser().resolve()
    source_root = args.source_root.expanduser().resolve()
    output_name = str(args.output_name).strip()
    dataset_prefix = str(args.dataset_prefix).strip()
    splits_root = args.splits_root.expanduser().resolve()
    subjects_root = workspace_root / "datasets" / output_name / "subjects"

    if not (source_root / TRAIN_SPLIT).exists():
        raise FileNotFoundError(f"Missing CHAOS train split under {source_root}")
    if not (source_root / TEST_SPLIT).exists():
        raise FileNotFoundError(f"Missing CHAOS test split under {source_root}")

    train_ids = _read_subject_ids(source_root / TRAIN_SPLIT)
    test_ids = _read_subject_ids(source_root / TEST_SPLIT)
    all_ids = sorted(set(train_ids) | set(test_ids), key=int)
    if len(all_ids) != len(train_ids) + len(test_ids):
        raise ValueError("Train/test subject ids overlap unexpectedly.")
    if len(all_ids) != 40:
        raise ValueError(f"Expected 40 CHAOS subjects, got {len(all_ids)}.")

    records = []
    for subject_id in train_ids:
        records.append(
            _ensure_subject(
                subject_id=subject_id,
                split=TRAIN_SPLIT,
                source_root=source_root,
                subjects_root=subjects_root,
                overwrite=bool(args.overwrite),
            )
        )
    for subject_id in test_ids:
        records.append(
            _ensure_subject(
                subject_id=subject_id,
                split=TEST_SPLIT,
                source_root=source_root,
                subjects_root=subjects_root,
                overwrite=bool(args.overwrite),
            )
        )

    manifest_path = workspace_root / "datasets" / output_name / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            {
                "dataset_name": output_name,
                "subjects_root": str(subjects_root),
                "modalities": list(MODALITIES),
                "seg_strategy": "symlink_to_t1in_for_binary_foreground_guidance",
                "train_source_ids": train_ids,
                "test_source_ids": test_ids,
                "records": records,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    data_root = workspace_root / "data"
    created = []
    for fold_idx in range(5):
        split_root = splits_root / f"fold{fold_idx}"
        train_file = split_root / "train.txt"
        val_file = split_root / "val.txt"
        if not train_file.is_file() or not val_file.is_file():
            raise FileNotFoundError(f"Missing CHAOS fold {fold_idx} under {split_root}")
        train_fold_ids = [
            line.strip()
            for line in train_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        val_ids = [
            line.strip()
            for line in val_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if (
            len(train_fold_ids) != 32
            or len(val_ids) != 8
            or set(train_fold_ids) & set(val_ids)
            or set(train_fold_ids) | set(val_ids) != set(all_ids)
        ):
            raise ValueError(f"Invalid released CHAOS fold {fold_idx}.")

        dataset_name = f"{dataset_prefix}_fold{fold_idx}"
        output_pkl = data_root / dataset_name / "dataset.pkl"
        _write_dataset_stub(
            output_pkl=output_pkl,
            subjects_root=subjects_root,
            dataset_name=dataset_name,
            train_file=train_file,
            valid_file=val_file,
            target_hw=(int(args.target_hw[0]), int(args.target_hw[1])),
            slice_radius=int(args.slice_radius),
            seed=int(args.seed),
            log_every_cases=int(args.log_every_cases),
        )
        created.append(
            {
                "fold": fold_idx,
                "dataset_pkl": str(output_pkl),
                "train_count": len(train_fold_ids),
                "val_count": len(val_ids),
            }
        )

    print(
        json.dumps(
            {
                "status": "ok",
                "subjects_root": str(subjects_root),
                "num_subjects": len(all_ids),
                "num_train_source": len(train_ids),
                "num_test_source": len(test_ids),
                "target_hw": [int(args.target_hw[0]), int(args.target_hw[1])],
                "splits_root": str(splits_root),
                "created": created,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
