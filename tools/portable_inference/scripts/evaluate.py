"""Evaluate normalized predictions with the metric convention used in the paper."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--data-range", type=float, default=1.0)
    return parser.parse_args()


def _nchw(array: np.ndarray) -> torch.Tensor:
    value = torch.as_tensor(np.asarray(array), dtype=torch.float32)
    if value.ndim == 2:
        value = value[None, None]
    elif value.ndim == 3:
        value = value[:, None]
    if value.ndim != 4:
        raise ValueError(f"Expected [H,W], [N,H,W], or [N,C,H,W], got {tuple(value.shape)}")
    return value


def _ssim_per_image(prediction: torch.Tensor, target: torch.Tensor, data_range: float) -> torch.Tensor:
    channels = int(prediction.shape[1])
    window_size = 11
    kernel = torch.full(
        (channels, 1, window_size, window_size),
        1.0 / float(window_size * window_size),
        dtype=prediction.dtype,
    )
    padding = window_size // 2
    mu_x = F.conv2d(prediction, kernel, padding=padding, groups=channels)
    mu_y = F.conv2d(target, kernel, padding=padding, groups=channels)
    var_x = (F.conv2d(prediction.square(), kernel, padding=padding, groups=channels) - mu_x.square()).clamp_min(0)
    var_y = (F.conv2d(target.square(), kernel, padding=padding, groups=channels) - mu_y.square()).clamp_min(0)
    cov_xy = F.conv2d(prediction * target, kernel, padding=padding, groups=channels) - mu_x * mu_y
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    score = ((2 * mu_x * mu_y + c1) * (2 * cov_xy + c2)) / (
        (mu_x.square() + mu_y.square() + c1) * (var_x + var_y + c2)
    ).clamp_min(1e-8)
    return score.mean(dim=(1, 2, 3))


def main() -> None:
    args = parse_args()
    prediction = _nchw(np.load(args.prediction)).clamp(0.0, args.data_range)
    target = _nchw(np.load(args.target)).clamp(0.0, args.data_range)
    if prediction.shape != target.shape:
        raise ValueError(f"Shape mismatch: prediction={tuple(prediction.shape)}, target={tuple(target.shape)}")

    pixel_mse = (prediction - target).square().mean(dim=(1, 2, 3))
    psnr = 10.0 * torch.log10((args.data_range ** 2) / pixel_mse.clamp_min(1e-8))
    mean_psnr = float(psnr.mean())
    paper_mse = float((args.data_range ** 2) / (10.0 ** (mean_psnr / 10.0)))
    report = {
        "num_images": int(prediction.shape[0]),
        "psnr": mean_psnr,
        "ssim": float(_ssim_per_image(prediction, target, args.data_range).mean()),
        "mse": paper_mse,
        "metric_reporting": {
            "psnr_aggregation": "arithmetic mean over images",
            "mse_definition": "data_range^2 / 10^(aggregated_psnr / 10)",
            "data_range": args.data_range,
        },
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
