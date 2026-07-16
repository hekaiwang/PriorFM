#!/usr/bin/env python3
"""Build the Diff5T T1/T2 paper-protocol dataset stub."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path


DEFAULT_WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_ROOT = DEFAULT_WORKSPACE_ROOT / "datasets" / "processed" / "diff5t"
DEFAULT_DATASET_NAME = "diff5t_t1_t2_paper_fixed_split"


def _read_subjects(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a clean unified T1/T2 dataset stub from the final Diff5T raw dataset."
    )
    parser.add_argument("--workspace-root", type=Path, default=DEFAULT_WORKSPACE_ROOT)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--dataset-name", type=str, default=DEFAULT_DATASET_NAME)
    parser.add_argument(
        "--source-splits-root",
        type=Path,
        default=None,
        help="Defaults to the released paper split under splits/paper_protocol/.",
    )
    parser.add_argument(
        "--output-pkl",
        type=Path,
        default=None,
        help="Defaults to <workspace-root>/data/<dataset-name>/dataset.pkl.",
    )
    parser.add_argument("--target-hw", nargs=2, type=int, default=[256, 288])
    parser.add_argument("--slice-radius", type=int, default=1)
    parser.add_argument(
        "--z-bbox-mode",
        type=str,
        default="full_volume",
        choices=["full_volume", "nonzero"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every-cases", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    workspace_root = args.workspace_root.expanduser().resolve()
    dataset_root = args.dataset_root.expanduser().resolve()
    dataset_name = str(args.dataset_name).strip()
    if not dataset_name:
        raise ValueError("--dataset-name cannot be empty")

    subjects_root = dataset_root / "subjects"
    source_splits_root = (
        args.source_splits_root.expanduser().resolve()
        if args.source_splits_root is not None
        else workspace_root / "splits" / "paper_protocol" / "diff5t_fixed_seed42"
    )
    output_pkl = (
        args.output_pkl.expanduser().resolve()
        if args.output_pkl is not None
        else workspace_root / "data" / dataset_name / "dataset.pkl"
    )
    output_json = output_pkl.with_suffix(".json")

    if not subjects_root.exists():
        raise FileNotFoundError(f"subjects root does not exist: {subjects_root}")
    if not source_splits_root.exists():
        raise FileNotFoundError(f"splits root does not exist: {source_splits_root}")

    train_file = source_splits_root / "train.txt"
    test_file = source_splits_root / "test.txt"
    if not train_file.is_file() or not test_file.is_file():
        raise FileNotFoundError(f"Missing Diff5T train/test files under {source_splits_root}")

    train_ids = _read_subjects(train_file)
    test_ids = _read_subjects(test_file)

    discovered_ids = sorted(path.name for path in subjects_root.iterdir() if path.is_dir())
    combined_ids = sorted(set(train_ids) | set(test_ids))
    if combined_ids != discovered_ids:
        missing = sorted(set(discovered_ids) - set(combined_ids))
        extra = sorted(set(combined_ids) - set(discovered_ids))
        raise ValueError(
            "Split files do not match discovered subjects. "
            f"missing={missing[:10]} extra={extra[:10]}"
        )

    meta = {
        "dataset_name": dataset_name,
        "source_raw_root": str(subjects_root),
        "modalities": ["t1", "t2"],
        "seed": int(args.seed),
        "slice_radius": int(args.slice_radius),
        "channels_per_modality_sample": int(args.slice_radius) * 2 + 1,
        "target_hw": [int(v) for v in args.target_hw],
        "z_bbox_mode": str(args.z_bbox_mode),
        "case_split_counts": {
            "train": len(train_ids),
            "valid": 0,
            "test": len(test_ids),
        },
        "explicit_split_files": {
            "train": str(train_file),
            "valid": None,
            "test": str(test_file),
        },
        "log_every_cases": int(args.log_every_cases),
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

    print(
        json.dumps(
            {
                "status": "ok",
                "dataset_name": dataset_name,
                "dataset_root": str(dataset_root),
                "subjects_root": str(subjects_root),
                "splits_root": str(source_splits_root),
                "output_pkl": str(output_pkl),
                "output_json": str(output_json),
                "split_counts": meta["case_split_counts"],
                "target_hw": meta["target_hw"],
                "z_bbox_mode": meta["z_bbox_mode"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
