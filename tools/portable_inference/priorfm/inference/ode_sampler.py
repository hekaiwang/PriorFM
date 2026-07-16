"""ODE sampler for PriorFM inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

import torch
from torch import nn

from ..models.flow_unet import FlowUNet
from ..models.frequency_adapter import FrequencyAdapter
from ..models.fusion_encoder import FusionEncoder, FusionEncoderOutput
from ..models.prior_generator import CoarsePriorGenerator, PriorGeneratorOutput


@dataclass(slots=True)
class PriorFMSamplingOutput:
    """Structured output for inference and ablation experiments."""

    sample: torch.Tensor
    coarse_prior: torch.Tensor
    fused_tokens: torch.Tensor
    fused_pyramid: tuple[torch.Tensor, ...]
    task_embedding: torch.Tensor
    prior_condition_pyramid: tuple[torch.Tensor, ...]
    prior_global_token: torch.Tensor
    q_low: Optional[torch.Tensor]
    q_high: Optional[torch.Tensor]
    trajectory: Optional[list[torch.Tensor]] = None


class PriorFMODESampler(nn.Module):
    """
    Euler ODE sampler for Prior-Guided Conditional Flow Matching.

    Integrates the learned velocity field from the coarse prior `p0` to the final
    synthesized target image `x1`.
    """

    def __init__(
        self,
        fusion_encoder: FusionEncoder,
        prior_generator: CoarsePriorGenerator,
        flow_unet: FlowUNet,
        frequency_adapter: Optional[FrequencyAdapter] = None,
    ) -> None:
        super().__init__()
        self.fusion_encoder = fusion_encoder
        self.prior_generator = prior_generator
        self.flow_unet = flow_unet
        self.frequency_adapter = frequency_adapter
        self.eval()

    @staticmethod
    def _detach_pyramid(features: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        return tuple(feature.detach() for feature in features)

    def _infer_device(self) -> torch.device:
        for module in (
            self.fusion_encoder,
            self.prior_generator,
            self.flow_unet,
            self.frequency_adapter,
        ):
            if module is None:
                continue
            try:
                return next(module.parameters()).device
            except StopIteration:
                continue
        return torch.device("cpu")

    def _infer_dtype(self) -> torch.dtype:
        for module in (
            self.fusion_encoder,
            self.prior_generator,
            self.flow_unet,
            self.frequency_adapter,
        ):
            if module is None:
                continue
            try:
                return next(module.parameters()).dtype
            except StopIteration:
                continue
        return torch.float32

    @staticmethod
    def _move_modalities(
        source_modalities: Mapping[str, torch.Tensor],
        device: torch.device,
        dtype: torch.dtype,
    ) -> dict[str, torch.Tensor]:
        if not source_modalities:
            raise ValueError("source_modalities cannot be empty.")
        moved: dict[str, torch.Tensor] = {}
        for name, tensor in source_modalities.items():
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    f"source_modalities['{name}'] must be a torch.Tensor, got {type(tensor)!r}."
                )
            target_dtype = dtype if tensor.is_floating_point() else tensor.dtype
            moved[str(name)] = tensor.to(device=device, dtype=target_dtype)
        return moved

    @staticmethod
    def _prepare_avail_mask(
        avail_mask: Optional[torch.Tensor],
        *,
        batch_size: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        if avail_mask is None:
            return None
        mask = avail_mask.to(device=device, dtype=torch.float32)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        if mask.shape[0] == 1 and batch_size > 1:
            mask = mask.expand(batch_size, -1)
        if mask.shape[0] != batch_size:
            raise ValueError(
                f"avail_mask batch mismatch: expected {batch_size}, got {mask.shape[0]}."
            )
        return mask

    @staticmethod
    def _prepare_target_mod_id(
        target_mod_id: int | torch.Tensor,
        *,
        batch_size: int,
        device: torch.device,
    ) -> int | torch.Tensor:
        if isinstance(target_mod_id, int):
            return target_mod_id

        target_tensor = target_mod_id.to(device=device, dtype=torch.long)
        if target_tensor.ndim == 0:
            return target_tensor.repeat(batch_size)
        if target_tensor.ndim == 1 and target_tensor.shape[0] == batch_size:
            return target_tensor
        raise ValueError(
            "target_mod_id must be an int, a scalar tensor, or a [B] tensor."
        )

    @torch.no_grad()
    def forward(
        self,
        source_modalities: Mapping[str, torch.Tensor],
        target_mod_id: int | torch.Tensor,
        avail_mask: Optional[torch.Tensor] = None,
        task_available_mask: Optional[torch.Tensor] = None,
        num_steps: int = 10,
        return_trajectory: bool = False,
        return_details: bool = False,
    ) -> torch.Tensor | list[torch.Tensor] | PriorFMSamplingOutput:
        """
        Args:
            source_modalities: dict of input modality tensors [B, C, H, W]
            target_mod_id: target modality id(s)
            avail_mask: optional modality availability mask
            num_steps: number of Euler steps, typically 1 / 2 / 4 / 8 / 10 / 16
            return_trajectory: if True, include all intermediate states from p0 to x1
            return_details: if True, return a structured object with p0 and context features
        Returns:
            final sample, trajectory, or detailed sampling output
        """
        if num_steps < 1:
            raise ValueError(f"num_steps must be at least 1, got {num_steps}.")

        device = self._infer_device()
        dtype = self._infer_dtype()
        source_modalities = self._move_modalities(source_modalities, device, dtype)
        first_tensor = next(iter(source_modalities.values()))
        batch_size = int(first_tensor.shape[0])

        avail_mask = self._prepare_avail_mask(
            avail_mask,
            batch_size=batch_size,
            device=device,
        )
        task_available_mask = self._prepare_avail_mask(
            task_available_mask,
            batch_size=batch_size,
            device=device,
        )
        target_mod_id = self._prepare_target_mod_id(
            target_mod_id,
            batch_size=batch_size,
            device=device,
        )

        self.eval()
        fusion_out: FusionEncoderOutput = self.fusion_encoder(
            source_modalities,
            avail_mask=avail_mask,
            task_available_mask=task_available_mask,
            target_mod_id=target_mod_id,
        )
        prior_out: PriorGeneratorOutput = self.prior_generator(
            fusion_out.fused_pyramid,
            fusion_out.task_condition.task_embedding,
        )
        coarse_prior = prior_out.coarse_prior

        q_low = None
        q_high = None
        if self.frequency_adapter is not None:
            q_low, q_high = self.frequency_adapter(coarse_prior)

        dt = 1.0 / float(num_steps)
        x_t = coarse_prior.clone()
        trajectory = [x_t.clone()] if return_trajectory else None

        for step in range(num_steps):
            t_value = float(step) * dt
            t_tensor = torch.full(
                (batch_size,),
                fill_value=t_value,
                device=device,
                dtype=torch.float32,
            )
            velocity = self.flow_unet(
                x_t=x_t,
                t=t_tensor,
                task_embedding=fusion_out.task_condition.task_embedding,
                h_tokens=fusion_out.fused_tokens,
                prior_context_pyramid=prior_out.condition_pyramid,
                prior_global_token=prior_out.global_token,
                q_low=q_low,
                q_high=q_high,
            )
            x_t = x_t + velocity * dt
            if trajectory is not None:
                trajectory.append(x_t.clone())

        if return_details:
            return PriorFMSamplingOutput(
                sample=x_t,
                coarse_prior=coarse_prior,
                fused_tokens=fusion_out.fused_tokens,
                fused_pyramid=fusion_out.fused_pyramid,
                task_embedding=fusion_out.task_condition.task_embedding,
                prior_condition_pyramid=prior_out.condition_pyramid,
                prior_global_token=prior_out.global_token,
                q_low=q_low,
                q_high=q_high,
                trajectory=trajectory,
            )
        if trajectory is not None:
            return trajectory
        return x_t

    @torch.no_grad()
    def sample_1_step(
        self,
        source_modalities: Mapping[str, torch.Tensor],
        target_mod_id: int | torch.Tensor,
        avail_mask: Optional[torch.Tensor] = None,
        *,
        return_details: bool = False,
    ) -> torch.Tensor | PriorFMSamplingOutput:
        """Utility for extremely fast 1-step inference."""
        return self.forward(
            source_modalities=source_modalities,
            target_mod_id=target_mod_id,
            avail_mask=avail_mask,
            num_steps=1,
            return_trajectory=False,
            return_details=return_details,
        )

    @torch.no_grad()
    def sample_4_step(
        self,
        source_modalities: Mapping[str, torch.Tensor],
        target_mod_id: int | torch.Tensor,
        avail_mask: Optional[torch.Tensor] = None,
        *,
        return_details: bool = False,
    ) -> torch.Tensor | PriorFMSamplingOutput:
        """Default 4-step inference utility."""
        return self.forward(
            source_modalities=source_modalities,
            target_mod_id=target_mod_id,
            avail_mask=avail_mask,
            num_steps=4,
            return_trajectory=False,
            return_details=return_details,
        )

    @torch.no_grad()
    def sample_2_step(
        self,
        source_modalities: Mapping[str, torch.Tensor],
        target_mod_id: int | torch.Tensor,
        avail_mask: Optional[torch.Tensor] = None,
        *,
        return_details: bool = False,
    ) -> torch.Tensor | PriorFMSamplingOutput:
        """Utility for lightweight 2-step inference."""
        return self.forward(
            source_modalities=source_modalities,
            target_mod_id=target_mod_id,
            avail_mask=avail_mask,
            num_steps=2,
            return_trajectory=False,
            return_details=return_details,
        )

    @torch.no_grad()
    def sample_8_step(
        self,
        source_modalities: Mapping[str, torch.Tensor],
        target_mod_id: int | torch.Tensor,
        avail_mask: Optional[torch.Tensor] = None,
        *,
        return_details: bool = False,
    ) -> torch.Tensor | PriorFMSamplingOutput:
        """Higher-fidelity 8-step inference utility for ablations."""
        return self.forward(
            source_modalities=source_modalities,
            target_mod_id=target_mod_id,
            avail_mask=avail_mask,
            num_steps=8,
            return_trajectory=False,
            return_details=return_details,
        )

    @torch.no_grad()
    def sample_10_step(
        self,
        source_modalities: Mapping[str, torch.Tensor],
        target_mod_id: int | torch.Tensor,
        avail_mask: Optional[torch.Tensor] = None,
        *,
        return_details: bool = False,
    ) -> torch.Tensor | PriorFMSamplingOutput:
        """Utility matching the current config default and legacy 10-step evaluations."""
        return self.forward(
            source_modalities=source_modalities,
            target_mod_id=target_mod_id,
            avail_mask=avail_mask,
            num_steps=10,
            return_trajectory=False,
            return_details=return_details,
        )

    @torch.no_grad()
    def sample_16_step(
        self,
        source_modalities: Mapping[str, torch.Tensor],
        target_mod_id: int | torch.Tensor,
        avail_mask: Optional[torch.Tensor] = None,
        *,
        return_details: bool = False,
    ) -> torch.Tensor | PriorFMSamplingOutput:
        """Higher-step inference utility for quality saturation ablations."""
        return self.forward(
            source_modalities=source_modalities,
            target_mod_id=target_mod_id,
            avail_mask=avail_mask,
            num_steps=16,
            return_trajectory=False,
            return_details=return_details,
        )
