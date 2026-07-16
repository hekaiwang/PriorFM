#!/usr/bin/env python3
"""Build the BraTS2021 fold-0 paper-protocol dataset stub."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path


DEFAULT_WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROCESSED_ROOT = DEFAULT_WORKSPACE_ROOT / "datasets" / "processed" / "brats2021"
DEFAULT_SPLIT_ROOT = (
    DEFAULT_WORKSPACE_ROOT
    / "splits"
    / "paper_protocol"
    / "brats2021_5fold_seed42"
    / "fold0"
)
DEFAULT_DATASET_NAME = "brats2021_t1_t1ce_t2_flair_paper_fold0"
DEFAULT_MODALITIES = ["t1", "t1ce", "t2", "flair"]


def _write_dataset_stub(
    *,
    output_pkl: Path,
    subjects_root: Path,
    train_file: Path,
    valid_file: Path,
    dataset_name: str,
    modalities: list[str],
    target_hw: tuple[int, int],
    slice_radius: int,
    seed: int,
    log_every_cases: int,
    processing_manifest_path: Path,
) -> None:
    train_ids = [line.strip() for line in train_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    valid_ids = [line.strip() for line in valid_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    discovered_ids = sorted(path.name for path in subjects_root.iterdir() if path.is_dir())
    combined_ids = sorted(set(train_ids) | set(valid_ids))
    if combined_ids != discovered_ids:
        missing = sorted(set(discovered_ids) - set(combined_ids))
        extra = sorted(set(combined_ids) - set(discovered_ids))
        raise ValueError(
            "Split files do not match discovered subjects. "
            f"missing={missing[:10]} extra={extra[:10]}"
        )

    output_json = output_pkl.with_suffix(".json")
    meta = {
        "dataset_name": dataset_name,
        "source_raw_root": str(subjects_root),
        "modalities": [str(mod).lower() for mod in modalities],
        "seed": int(seed),
        "slice_radius": int(slice_radius),
        "channels_per_modality_sample": int(slice_radius) * 2 + 1,
        "target_hw": [int(v) for v in target_hw],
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
        "z_bbox_mode": "full_volume",
        "processing_manifest_path": str(processing_manifest_path),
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
        description="Build the BraTS2021 fold-0 paper-protocol dataset stub."
    )
    parser.add_argument("--workspace-root", type=Path, default=DEFAULT_WORKSPACE_ROOT)
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--split-root", type=Path, default=DEFAULT_SPLIT_ROOT)
    parser.add_argument("--dataset-name", type=str, default=DEFAULT_DATASET_NAME)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-hw", nargs=2, type=int, default=[192, 224])
    parser.add_argument("--slice-radius", type=int, default=1)
    parser.add_argument("--log-every-cases", type=int, default=25)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    workspace_root = args.workspace_root.expanduser().resolve()
    processed_root = args.processed_root.expanduser().resolve()
    split_root = args.split_root.expanduser().resolve()
    dataset_name = str(args.dataset_name).strip()
    if not dataset_name:
        raise ValueError("--dataset-name cannot be empty")
    subjects_root = processed_root / "subjects"
    processing_manifest_path = processed_root / "manifest.json"
    if not subjects_root.exists():
        raise FileNotFoundError(f"subjects root does not exist: {subjects_root}")
    if not processing_manifest_path.exists():
        raise FileNotFoundError(f"processing manifest does not exist: {processing_manifest_path}")
    train_file = split_root / "train.txt"
    val_file = split_root / "val.txt"
    if not train_file.is_file() or not val_file.is_file():
        raise FileNotFoundError(f"Missing fold-0 split files under {split_root}")

    output_pkl = workspace_root / "data" / dataset_name / "dataset.pkl"
    _write_dataset_stub(
        output_pkl=output_pkl,
        subjects_root=subjects_root,
        train_file=train_file,
        valid_file=val_file,
        dataset_name=dataset_name,
        modalities=list(DEFAULT_MODALITIES),
        target_hw=tuple(int(v) for v in args.target_hw),
        slice_radius=int(args.slice_radius),
        seed=int(args.seed),
        log_every_cases=int(args.log_every_cases),
        processing_manifest_path=processing_manifest_path,
    )

    print(
        json.dumps(
            {
                "status": "ok",
                "subjects_root": str(subjects_root),
                "split_root": str(split_root),
                "dataset_pkl": str(output_pkl),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
