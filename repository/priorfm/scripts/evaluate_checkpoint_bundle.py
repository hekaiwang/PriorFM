"""Run the standard full validation bundle for a single PriorFM checkpoint.

This is the stable user-facing entrypoint for offline evaluation/visualization.
Given only a checkpoint path, it reproduces the approved output structure:

eval_outputs/<dataset_name>/<checkpoint_stem>_<split>_full/
  evaluate.log
  summary_all_tasks.json
  T1_to_T2/...
  T2_to_T1/...
  visuals_brain_rich/...
  ranked_psnr_brain/<task>/...
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

if __package__ in {None, ""}:  # pragma: no cover - direct script execution support
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from priorfm.scripts._common import load_yaml_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the standard PriorFM validation/evaluation bundle from a checkpoint path."
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        required=True,
        help="Checkpoint path, e.g. .../weights/epoch_0020.pth",
    )
    parser.add_argument(
        "--config_path",
        type=str,
        default=None,
        help="Optional config snapshot path. Defaults to <run_dir>/config_snapshot.yaml.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="valid",
        choices=["train", "valid", "val", "test"],
        help="Dataset split to evaluate.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Optional explicit output directory.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Runtime device: auto, cpu, cuda, or cuda:<index>.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Evaluation batch size.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=2,
        help="Evaluation dataloader workers.",
    )
    parser.add_argument(
        "--brain_top_k",
        type=int,
        default=8,
        help="Number of brain-rich slices rendered per task.",
    )
    parser.add_argument(
        "--ranked_top_k",
        type=int,
        default=5,
        help="Number of best/worst subjects rendered per task.",
    )
    parser.add_argument(
        "--rank_metric",
        type=str,
        default="sampled_psnr",
        choices=["sampled_psnr", "sampled_ssim", "sampled_mse"],
        help="Metric used for best/worst subject ranking.",
    )
    parser.add_argument(
        "--num_steps",
        type=int,
        default=10,
        help="Number of ODE steps for evaluation/visualization.",
    )
    parser.add_argument(
        "--log_every",
        type=int,
        default=20,
        help="Progress logging frequency for full evaluation.",
    )
    parser.add_argument(
        "--max_idle_gpu_mem_mb",
        type=int,
        default=2048,
        help="Maximum used memory for a GPU to be considered idle in auto mode.",
    )
    parser.add_argument(
        "--max_idle_gpu_util",
        type=int,
        default=20,
        help="Maximum utilization for a GPU to be considered idle in auto mode.",
    )
    parser.add_argument(
        "--reuse_existing",
        action="store_true",
        help="Reuse an existing output directory instead of recreating it from scratch.",
    )
    parser.add_argument(
        "--keep_legacy_outputs",
        action="store_true",
        help="Keep old confusing directories such as ranked_psnr and visuals_large_foreground if they exist.",
    )
    return parser.parse_args()


def _infer_run_dir(checkpoint_path: Path) -> Path:
    checkpoint_path = checkpoint_path.expanduser().resolve()
    if checkpoint_path.parent.name == "weights":
        return checkpoint_path.parent.parent
    return checkpoint_path.parent


def _infer_config_path(checkpoint_path: Path, explicit_config: Optional[str]) -> Path:
    if explicit_config:
        config_path = Path(explicit_config).expanduser().resolve()
        if not config_path.exists():
            raise FileNotFoundError(f"config_path not found: {config_path}")
        return config_path

    run_dir = _infer_run_dir(checkpoint_path)
    preferred = run_dir / "config_snapshot.yaml"
    if preferred.exists():
        return preferred

    candidates = sorted(run_dir.glob("*.yaml")) + sorted(run_dir.glob("*.yml"))
    if candidates:
        return candidates[0]
    raise FileNotFoundError(
        f"Could not infer config snapshot from checkpoint path: {checkpoint_path}"
    )


def _default_output_dir(
    *,
    checkpoint_path: Path,
    config_path: Path,
    split: str,
) -> Path:
    config = load_yaml_config(config_path, normalize_paths=True)
    project_args = dict(config.get("project_args", {}))
    dataset_name = str(project_args.get("dataset_name") or _infer_run_dir(checkpoint_path).name)
    return (
        Path("eval_outputs")
        / dataset_name
        / f"{checkpoint_path.stem}_{split}_full"
    ).resolve()


def _parse_gpu_rows(text: str) -> list[dict[str, int]]:
    rows: list[dict[str, int]] = []
    for line in text.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 3:
            continue
        rows.append(
            {
                "index": int(parts[0]),
                "memory_used_mb": int(parts[1]),
                "utilization_gpu": int(parts[2]),
            }
        )
    return rows


def _select_idle_gpu_index(*, max_mem_mb: int, max_util: int) -> int:
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
    except Exception as exc:  # pragma: no cover - depends on runtime environment
        raise RuntimeError(
            "Failed to query GPUs with nvidia-smi while device=auto."
        ) from exc

    rows = _parse_gpu_rows(output)
    if not rows:
        raise RuntimeError("No GPU rows were returned by nvidia-smi.")

    idle_rows = [
        row
        for row in rows
        if row["memory_used_mb"] <= int(max_mem_mb)
        and row["utilization_gpu"] <= int(max_util)
    ]
    if not idle_rows:
        raise RuntimeError(
            "No idle GPU matched the safety thresholds. "
            f"max_idle_gpu_mem_mb={max_mem_mb}, max_idle_gpu_util={max_util}"
        )

    idle_rows.sort(
        key=lambda row: (
            int(row["memory_used_mb"]),
            int(row["utilization_gpu"]),
            int(row["index"]),
        )
    )
    return int(idle_rows[0]["index"])


def _resolve_runtime(
    *,
    device_arg: str,
    max_idle_gpu_mem_mb: int,
    max_idle_gpu_util: int,
) -> tuple[dict[str, str], str]:
    env = os.environ.copy()
    normalized = str(device_arg or "auto").strip().lower()
    if normalized == "auto":
        gpu_index = _select_idle_gpu_index(
            max_mem_mb=max_idle_gpu_mem_mb,
            max_util=max_idle_gpu_util,
        )
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
        return env, "cuda"
    if normalized.startswith("cuda:"):
        gpu_index = int(normalized.split(":", 1)[1])
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
        return env, "cuda"
    return env, normalized


def _run_logged(
    *,
    cmd: list[str],
    env: dict[str, str],
    cwd: Path,
    log_path: Path,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_handle:
        process = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log_handle.write(line)
        return_code = process.wait()
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, cmd)


def _load_summary_all_tasks(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object at {path}.")
    return payload


def _cleanup_legacy_outputs(output_dir: Path) -> None:
    for name in ("ranked_psnr", "visuals_large_foreground"):
        legacy_path = output_dir / name
        if legacy_path.exists():
            shutil.rmtree(legacy_path)


def main() -> None:
    args = parse_args()

    checkpoint_path = Path(args.checkpoint_path).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"checkpoint_path not found: {checkpoint_path}")

    config_path = _infer_config_path(checkpoint_path, args.config_path)
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir is not None
        else _default_output_dir(
            checkpoint_path=checkpoint_path,
            config_path=config_path,
            split=args.split,
        )
    )

    if output_dir.exists() and not args.reuse_existing:
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.keep_legacy_outputs:
        _cleanup_legacy_outputs(output_dir)

    env, script_device = _resolve_runtime(
        device_arg=args.device,
        max_idle_gpu_mem_mb=int(args.max_idle_gpu_mem_mb),
        max_idle_gpu_util=int(args.max_idle_gpu_util),
    )

    repo_root = Path.cwd().resolve()
    python_exe = sys.executable
    summary_all_tasks_path = output_dir / "summary_all_tasks.json"

    if not summary_all_tasks_path.exists():
        evaluate_cmd = [
            python_exe,
            "-m",
            "priorfm.scripts.evaluate_full_2d_metrics",
            "--config_path",
            str(config_path),
            "--checkpoint_path",
            str(checkpoint_path),
            "--split",
            args.split,
            "--device",
            script_device,
            "--batch_size",
            str(int(args.batch_size)),
            "--num_workers",
            str(int(args.num_workers)),
            "--num_steps",
            str(int(args.num_steps)),
            "--output_dir",
            str(output_dir),
            "--log_every",
            str(int(args.log_every)),
        ]
        _run_logged(
            cmd=evaluate_cmd,
            env=env,
            cwd=repo_root,
            log_path=output_dir / "evaluate.log",
        )

    visuals_output_dir = output_dir / "visuals_brain_rich"
    large_foreground_cmd = [
        python_exe,
        "-m",
        "priorfm.scripts.visualize_large_foreground_2d_results",
        "--config_path",
        str(config_path),
        "--checkpoint_path",
        str(checkpoint_path),
        "--eval_root_dir",
        str(output_dir),
        "--split",
        args.split,
        "--device",
        script_device,
        "--output_dir",
        str(visuals_output_dir),
        "--top_k",
        str(int(args.brain_top_k)),
        "--num_steps",
        str(int(args.num_steps)),
    ]
    _run_logged(
        cmd=large_foreground_cmd,
        env=env,
        cwd=repo_root,
        log_path=visuals_output_dir / "render.log",
    )

    aggregate = _load_summary_all_tasks(summary_all_tasks_path)
    tasks = aggregate.get("tasks", [])
    if not isinstance(tasks, list) or not tasks:
        raise ValueError(f"No tasks were found in {summary_all_tasks_path}.")

    ranked_root = output_dir / "ranked_psnr_brain"
    for task_entry in tasks:
        if not isinstance(task_entry, dict):
            continue
        task_dirname = str(task_entry.get("task_dirname"))
        task_output_dir = ranked_root / task_dirname
        metrics_csv = output_dir / task_dirname / "per_subject_metrics.csv"
        if not metrics_csv.exists():
            raise FileNotFoundError(f"Missing per-subject metrics csv: {metrics_csv}")
        ranked_cmd = [
            python_exe,
            "-m",
            "priorfm.scripts.visualize_ranked_2d_results",
            "--config_path",
            str(config_path),
            "--checkpoint_path",
            str(checkpoint_path),
            "--metrics_csv",
            str(metrics_csv),
            "--split",
            args.split,
            "--device",
            script_device,
            "--output_dir",
            str(task_output_dir),
            "--metric",
            str(args.rank_metric),
            "--top_k",
            str(int(args.ranked_top_k)),
            "--num_steps",
            str(int(args.num_steps)),
        ]
        _run_logged(
            cmd=ranked_cmd,
            env=env,
            cwd=repo_root,
            log_path=task_output_dir / "render.log",
        )

    if not args.keep_legacy_outputs:
        _cleanup_legacy_outputs(output_dir)

    print("")
    print("Bundle completed.")
    print(f"checkpoint_path: {checkpoint_path}")
    print(f"config_path: {config_path}")
    print(f"output_dir: {output_dir}")


if __name__ == "__main__":
    main()
