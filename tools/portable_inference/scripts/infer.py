"""Run PriorFM on preprocessed 2.5D MRI slices stored in an NPZ file."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

if __package__ in {None, ""}:  # Direct `python scripts/infer.py` support.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from priorfm.data import ModalityRegistry
from priorfm.runtime import build_components, build_sampler, load_config, load_inference_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True, help="NPZ with one [B,3,H,W] array per source modality.")
    parser.add_argument("--sources", required=True, help="Comma-separated source modality names.")
    parser.add_argument("--target", required=True)
    parser.add_argument("--output", required=True, help="Output .npy path.")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def _as_2p5d_batch(array: np.ndarray, name: str) -> torch.Tensor:
    value = np.asarray(array, dtype=np.float32)
    if value.ndim == 3:
        value = value[None]
    if value.ndim != 4 or value.shape[1] != 3:
        raise ValueError(f"{name!r} must have shape [3,H,W] or [B,3,H,W], got {value.shape}.")
    return torch.from_numpy(value)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    config = load_config(args.config)
    components = build_components(config, device)
    checkpoint = load_inference_checkpoint(args.checkpoint, components, device)
    sampler = build_sampler(components).eval()

    sources = [item.strip() for item in args.sources.split(",") if item.strip()]
    if not sources:
        raise ValueError("At least one source modality is required.")
    with np.load(args.input) as bundle:
        missing = [name for name in sources if name not in bundle]
        if missing:
            raise KeyError(f"Input NPZ is missing source arrays: {missing}")
        tensors = {
            name: _as_2p5d_batch(bundle[name], name).to(
                device=device,
                non_blocking=device.type == "cuda",
            )
            for name in sources
        }

    batch_sizes = {int(tensor.shape[0]) for tensor in tensors.values()}
    if len(batch_sizes) != 1:
        raise ValueError("All source arrays must have the same batch size.")
    batch_size = next(iter(batch_sizes))
    availability = torch.zeros(
        (batch_size, ModalityRegistry.NUM_MODALITIES),
        dtype=torch.float32,
        device=device,
    )
    for name in sources:
        availability[:, ModalityRegistry.get_id(name)] = 1.0

    with torch.inference_mode():
        sample = sampler(
            tensors,
            target_mod_id=ModalityRegistry.get_id(args.target),
            avail_mask=availability,
            task_available_mask=availability,
            num_steps=args.steps,
        )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, sample.detach().float().clamp(0.0, 1.0).cpu().numpy())
    metadata = {
        "sources": sources,
        "target": args.target,
        "num_steps": args.steps,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "output_shape": list(sample.shape),
    }
    output_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
