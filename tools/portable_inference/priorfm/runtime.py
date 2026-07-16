"""Small inference runtime for released PriorFM checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
import yaml

from .data import ModalityRegistry
from .inference import PriorFMODESampler
from .models import CoarsePriorGenerator, FlowUNet, FrequencyAdapter, FusionEncoder


@dataclass(slots=True)
class PriorFMComponents:
    fusion_encoder: FusionEncoder
    prior_generator: CoarsePriorGenerator
    frequency_adapter: FrequencyAdapter | None
    flow_unet: FlowUNet
    modality_to_id: dict[str, int]


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("The configuration must contain a YAML mapping.")
    return config


def build_components(config: Mapping[str, Any], device: torch.device) -> PriorFMComponents:
    data_args = dict(config.get("data_args", {}))
    priorfm_args = dict(config.get("priorfm_args", {}))
    fusion_cfg = dict(priorfm_args.get("fusion_encoder", {}))
    prior_cfg = dict(priorfm_args.get("coarse_prior_generator", {}))
    freq_cfg = dict(priorfm_args.get("frequency_adapter", {}))
    flow_cfg = dict(priorfm_args.get("flow_unet", {}))

    base_dim = int(fusion_cfg.get("hidden_channels", 64))
    in_channels = int(fusion_cfg.get("in_channels_per_modality", data_args.get("stack_depth", 3)))
    out_channels = int(prior_cfg.get("out_channels", 1))
    task_embed_dim = int(priorfm_args.get("task_embed_dim") or base_dim * 8)
    context_dim_value = flow_cfg.get("context_dim")
    context_dim = task_embed_dim if context_dim_value in {None, "auto", "null"} else int(context_dim_value)
    modality_to_id = ModalityRegistry.build_mapping(include_aliases=True, normalized=True)

    fusion_encoder = FusionEncoder(
        in_channels=in_channels,
        base_dim=base_dim,
        num_modalities=ModalityRegistry.NUM_MODALITIES,
        task_embed_dim=task_embed_dim,
        modality_to_id=modality_to_id,
        fusion_num_heads=int(fusion_cfg.get("num_heads", 4)),
        fusion_gate_hidden_ratio=float(fusion_cfg.get("gate_hidden_ratio", 0.5)),
    ).to(device)
    prior_generator = CoarsePriorGenerator(
        base_dim=base_dim,
        task_embed_dim=task_embed_dim,
        out_channels=out_channels,
        use_skip_connections=bool(prior_cfg.get("use_skip_connections", True)),
    ).to(device)
    frequency_adapter = None
    if bool(freq_cfg.get("enabled", True)):
        frequency_adapter = FrequencyAdapter(in_channels=out_channels, out_dim=context_dim).to(device)
    flow_unet = FlowUNet(
        in_channels=out_channels,
        out_channels=out_channels,
        base_dim=int(flow_cfg.get("base_dim", base_dim)),
        time_dim=int(flow_cfg.get("time_dim", 256)),
        task_embed_dim=task_embed_dim,
        num_heads=int(flow_cfg.get("num_heads", 4)),
        context_dim=context_dim,
        frequency_pool_size=int(flow_cfg.get("frequency_pool_size", 4)),
        num_task_experts=int(flow_cfg.get("num_task_experts", 4)),
    ).to(device)
    return PriorFMComponents(
        fusion_encoder=fusion_encoder,
        prior_generator=prior_generator,
        frequency_adapter=frequency_adapter,
        flow_unet=flow_unet,
        modality_to_id=modality_to_id,
    )


def _load_module(module: torch.nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    cleaned = {}
    for key, value in state.items():
        name = str(key)
        if name.startswith("module."):
            name = name[len("module.") :]
        cleaned[name] = value
    missing, unexpected = module.load_state_dict(cleaned, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")


def load_inference_checkpoint(
    path: str | Path,
    components: PriorFMComponents,
    device: torch.device,
) -> dict[str, Any]:
    checkpoint = torch.load(Path(path), map_location=device, weights_only=False, mmap=True)
    ema = checkpoint.get("ema") if isinstance(checkpoint.get("ema"), dict) else None
    prefer_ema = bool(ema and ema.get("use_for_eval", False))

    def state(name: str) -> Mapping[str, torch.Tensor]:
        if prefer_ema and isinstance(ema.get(name), dict):
            return ema[name]
        return checkpoint[name]

    _load_module(components.fusion_encoder, state("fusion_encoder"))
    _load_module(components.prior_generator, state("prior_generator"))
    _load_module(components.flow_unet, state("flow_unet"))
    if components.frequency_adapter is not None and (
        "frequency_adapter" in checkpoint or (ema and "frequency_adapter" in ema)
    ):
        _load_module(components.frequency_adapter, state("frequency_adapter"))
    return checkpoint


def build_sampler(components: PriorFMComponents) -> PriorFMODESampler:
    return PriorFMODESampler(
        fusion_encoder=components.fusion_encoder,
        prior_generator=components.prior_generator,
        flow_unet=components.flow_unet,
        frequency_adapter=components.frequency_adapter,
    )
