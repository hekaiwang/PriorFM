#!/usr/bin/env python3
"""Read-only integrity, anonymity, and scope checks for the release."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Iterator

import yaml


ROOT = Path(__file__).resolve().parents[1]

WEIGHTS = {
    "brats2021": (
        "weights/best_weight/brats2021_epoch0066_checkpoint_snapshot_latest_model.pth",
        66,
    ),
    "chaos": (
        "weights/best_weight/chaos_latest_model_epoch0100.pth",
        100,
    ),
    "diff5t": (
        "weights/best_weight/diff5t_epoch0095_inference_weights.pth",
        95,
    ),
}

MODEL_STATE_KEYS = (
    "fusion_encoder",
    "prior_generator",
    "frequency_adapter",
    "flow_unet",
)

EXPECTED_DATA_SCRIPTS = {
    "build_brats2021_dataset.py",
    "build_diff5t_dataset.py",
    "prepare_brats2021.py",
    "prepare_chaos.py",
    "prepare_diff5t_t1_t2.py",
}

EXPECTED_CONFIGS = {
    "brats2021_train.yaml": {
        "modalities": ["t1", "t1ce", "t2", "flair"],
        "val_split": "valid",
        "train_list": "splits/paper_protocol/brats2021_5fold_seed42/fold0/train.txt",
        "val_list": "splits/paper_protocol/brats2021_5fold_seed42/fold0/val.txt",
    },
    "chaos_train.yaml": {
        "modalities": ["t1in", "t1out"],
        "val_split": "valid",
        "train_list": "splits/paper_protocol/chaos_5fold_seed42/fold0/train.txt",
        "val_list": "splits/paper_protocol/chaos_5fold_seed42/fold0/val.txt",
    },
    "diff5t_train.yaml": {
        "modalities": ["t1", "t2"],
        "val_split": "test",
        "train_list": "splits/paper_protocol/diff5t_fixed_seed42/train.txt",
        "val_list": "splits/paper_protocol/diff5t_fixed_seed42/test.txt",
        "test_list": "splits/paper_protocol/diff5t_fixed_seed42/test.txt",
    },
}

PRIVATE_PATTERNS = {
    re.compile(
        rb"(?<![a-z0-9_$}])/(?:data\d*|home)/[a-z0-9_.-]+/"
    ): "absolute server account path",
    re.compile(rb"[a-z]:\\users\\[^\\\s]+", re.IGNORECASE): "absolute Windows profile",
    re.compile(b"wx" + b"id_[a-z0-9_]+", re.IGNORECASE): "messaging identifier",
    re.compile(b"tencent" + b"[/\\\\]wechat", re.IGNORECASE): "messaging path",
}

FORBIDDEN_DATA_SUFFIXES = (
    ".nii",
    ".nii.gz",
    ".pkl",
    ".npy",
    ".npz",
    ".dcm",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-weights",
        action="store_true",
        help="Validate the GitHub source tree before Hugging Face weights are downloaded.",
    )
    return parser.parse_args()


def _files(*, include_weights: bool) -> Iterator[Path]:
    for path in ROOT.rglob("*"):
        if not path.is_file() or ".git" in path.parts:
            continue
        if not include_weights and "weights" in path.parts and path.suffix.lower() in {
            ".pth",
            ".pt",
            ".ckpt",
        }:
            continue
        yield path


def _count_identifiers(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def _scan_file(path: Path) -> list[str]:
    findings: list[str] = []
    overlap = b""
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            block = (overlap + chunk).lower()
            for placeholder in (
                b"${priorfm_root}/",
                b"${data_root}/",
                b"${home}/",
            ):
                block = block.replace(placeholder, b"placeholder/")
            for pattern, label in PRIVATE_PATTERNS.items():
                if pattern.search(block):
                    findings.append(f"{path.relative_to(ROOT)}: {label}")
            overlap = block[-512:]
    return sorted(set(findings))


def check_anonymity_and_artifacts(*, include_weights: bool) -> None:
    findings: list[str] = []
    forbidden: list[str] = []
    unsafe_links: list[str] = []
    for path in _files(include_weights=include_weights):
        if path.name.lower().endswith(FORBIDDEN_DATA_SUFFIXES):
            forbidden.append(str(path.relative_to(ROOT)))
        findings.extend(_scan_file(path))

    for path in ROOT.rglob("*"):
        if ".git" in path.parts or not path.is_symlink():
            continue
        target = path.readlink()
        if target.is_absolute():
            unsafe_links.append(f"{path.relative_to(ROOT)} -> {target}")

    assert not findings, "Known private identifiers remain:\n" + "\n".join(findings)
    assert not forbidden, "Dataset/generated arrays remain:\n" + "\n".join(forbidden)
    assert not unsafe_links, "Absolute symlinks remain:\n" + "\n".join(unsafe_links)
    for relative in ("data", "cache", "evaluation_results"):
        assert not (ROOT / relative).exists(), relative

    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "\ndata/" not in "\n" + gitignore
    assert "\n/data/" in "\n" + gitignore
    assert (ROOT / "repository/priorfm/data/__init__.py").is_file()
    assert (ROOT / "tools/portable_inference/priorfm/data/__init__.py").is_file()


def check_public_scope() -> None:
    scripts_root = ROOT / "repository/scripts"
    actual_scripts = {path.name for path in scripts_root.iterdir() if path.is_file()}
    assert actual_scripts == EXPECTED_DATA_SCRIPTS, (
        sorted(actual_scripts),
        sorted(EXPECTED_DATA_SCRIPTS),
    )

    forbidden_path_tokens = (
        "tsc",
        "cirrmri",
        "braintumour",
        "center100",
        "unified_final",
        "dwi_b1000",
    )
    for path in ROOT.rglob("*"):
        if ".git" in path.parts:
            continue
        relative = path.relative_to(ROOT).as_posix().lower()
        assert not any(token in relative for token in forbidden_path_tokens), relative

    expected_records = {
        "README.md",
        "brats2021/metrics_history.jsonl",
        "chaos/metrics_history.jsonl",
        "diff5t/metrics_history.jsonl",
    }
    actual_records = {
        path.relative_to(ROOT / "training_records").as_posix()
        for path in (ROOT / "training_records").rglob("*")
        if path.is_file()
    }
    assert actual_records == expected_records, (
        sorted(actual_records),
        sorted(expected_records),
    )


def check_configs() -> None:
    config_root = ROOT / "repository/configs"
    assert {path.name for path in config_root.glob("*.yaml")} == set(EXPECTED_CONFIGS)
    for name, expected in EXPECTED_CONFIGS.items():
        config = yaml.safe_load((config_root / name).read_text(encoding="utf-8"))
        data_args = config["data_args"]
        assert data_args["source_modalities"] == expected["modalities"]
        assert data_args["target_modalities"] == expected["modalities"]
        assert int(data_args["stack_depth"]) == 3
        assert data_args["target_slice_mode"] == "center"
        assert data_args["split_val"] == expected["val_split"]
        assert data_args["train_subject_list"] == expected["train_list"]
        assert data_args["val_subject_list"] == expected["val_list"]
        if "test_list" in expected:
            assert data_args["test_subject_list"] == expected["test_list"]
        assert int(config["train_args"]["seed"]) == 42
        assert int(config["train_args"]["num_epochs"]) == 100
        assert int(config["infer_args"]["num_inference_steps"]) == 10


def check_splits() -> None:
    splits = ROOT / "repository/splits/paper_protocol"
    brats_root = splits / "brats2021_5fold_seed42"
    assert {path.name for path in brats_root.iterdir() if path.is_dir()} == {"fold0"}
    brats_train = _count_identifiers(brats_root / "fold0/train.txt")
    brats_val = _count_identifiers(brats_root / "fold0/val.txt")
    assert len(brats_train) == len(set(brats_train)) == 1000
    assert len(brats_val) == len(set(brats_val)) == 251
    assert not set(brats_train) & set(brats_val)

    for fold in range(5):
        chaos_train = _count_identifiers(
            splits / f"chaos_5fold_seed42/fold{fold}/train.txt"
        )
        chaos_val = _count_identifiers(
            splits / f"chaos_5fold_seed42/fold{fold}/val.txt"
        )
        assert len(chaos_train) == len(set(chaos_train)) == 32
        assert len(chaos_val) == len(set(chaos_val)) == 8
        assert not set(chaos_train) & set(chaos_val)

    diff_train = _count_identifiers(splits / "diff5t_fixed_seed42/train.txt")
    diff_test = _count_identifiers(splits / "diff5t_fixed_seed42/test.txt")
    assert len(diff_train) == len(set(diff_train)) == 40
    assert len(diff_test) == len(set(diff_test)) == 10
    assert not set(diff_train) & set(diff_test)
    assert not (splits / "diff5t_fixed_seed42/valid.txt").exists()

    manifest = json.loads((splits / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["brats2021"]["folds"] == [{
        "fold": 0,
        "train": 1000,
        "val": 251,
    }]
    assert manifest["diff5t"]["train"] == 40
    assert manifest["diff5t"]["test"] == 10
    assert "valid_aliases_test" not in manifest["diff5t"]


def _read_weight_manifest() -> dict[str, str]:
    path = ROOT / "weights/checksums.sha256"
    assert path.is_file(), path
    entries: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, relative = line.split(maxsplit=1)
        entries[relative.lstrip("* ")] = digest.lower()
    expected_paths = {relative for relative, _ in WEIGHTS.values()}
    assert set(entries) == expected_paths, (set(entries), expected_paths)
    return entries


def check_weights(*, skip: bool) -> None:
    manifest = _read_weight_manifest()
    if skip:
        return

    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PyTorch is required for full checkpoint verification") from exc

    for dataset, (relative, expected_epoch) in WEIGHTS.items():
        path = ROOT / relative
        assert path.is_file(), path
        actual_digest = _sha256(path)
        assert actual_digest == manifest[relative], (
            relative,
            actual_digest,
            manifest[relative],
        )

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )
        assert checkpoint.get("checkpoint_kind") == "inference_weights"
        assert int(checkpoint.get("epoch")) == expected_epoch
        assert not ({"optimizer", "scheduler", "config", "ema"} & set(checkpoint))
        for key in MODEL_STATE_KEYS:
            state = checkpoint.get(key)
            assert isinstance(state, Mapping) and state, (dataset, key)
        del checkpoint
        gc.collect()


def main() -> None:
    args = parse_args()
    check_anonymity_and_artifacts(include_weights=not args.skip_weights)
    check_public_scope()
    check_configs()
    check_splits()
    check_weights(skip=args.skip_weights)
    mode = "source-only" if args.skip_weights else "full"
    print(f"RELEASE VERIFICATION PASSED ({mode})")


if __name__ == "__main__":
    main()
