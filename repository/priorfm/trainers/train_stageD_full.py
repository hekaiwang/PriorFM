"""Training loop orchestrator for PriorFM Stage D (full training)."""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager, nullcontext
from typing import Any, Mapping, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.optim import Adam, AdamW
from torch.utils.data import DataLoader

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - optional dependency
    tqdm = None

from ..losses.anatomy_loss import AnatomyDiceLoss
from ..losses.flow_loss import FlowMatchingLoss
from ..losses.frequency_loss import WaveletLoss
from ..losses.reconstruction_loss import ReconstructionLoss
from ..models.flow_unet import FlowUNet
from ..models.frequency_adapter import FrequencyAdapter
from ..models.fusion_encoder import FusionEncoder
from ..models.prior_generator import CoarsePriorGenerator
from ..models.segmentation_teacher import FrozenSegmentationTeacher


class StageDFullTrainer:
    """
    Native PyTorch Stage D trainer for PriorFM.

    The trainer keeps the PriorFM modules intact, but changes optimization into:
      1. coarse-prior supervision for the prior branch
      2. flow matching on a detached coarse prior so refinement cannot collapse
      3. reconstruction/frequency/anatomy supervision on a differentiable sampler rollout

    This removes the shortcut where the learnable coarse prior absorbs the whole task
    and leaves the refinement branch unused.
    """

    def __init__(
        self,
        *,
        fusion_encoder: FusionEncoder,
        prior_generator: CoarsePriorGenerator,
        flow_unet: FlowUNet,
        device: torch.device | str,
        frequency_adapter: Optional[FrequencyAdapter] = None,
        seg_teacher: Optional[FrozenSegmentationTeacher] = None,
        learning_rate: float = 5e-5,
        optimizer_name: str = "adamw",
        optimizer_betas: tuple[float, float] = (0.9, 0.999),
        weight_decay: float = 1e-4,
        precision_mode: str = "32",
        logger: Optional[logging.Logger] = None,
        lambda_rec: float = 0.5,
        lambda_ana: float = 0.2,
        lambda_freq: float = 0.1,
        reconstruction_mode: str = "l1",
        anatomy_num_classes: int = 1,
        anatomy_apply_sigmoid: bool = True,
        anatomy_label_values: tuple[int, ...] | None = None,
        frequency_beta: float = 0.5,
        frequency_gamma: float = 1.0,
        grad_clip_norm: float = 1.0,
        gradient_accumulation_steps: int = 1,
        log_interval: int = 50,
        status_log_every_n_steps: int = 50,
        progress_bar_refresh_rate: int = 25,
        time_epsilon: float = 1e-4,
        sampled_training_steps: int = 4,
        sampled_validation_steps: int = 10,
        coarse_rec_weight: float = 0.5,
        coarse_ana_weight: float = 0.5,
        coarse_freq_weight: float = 0.5,
        one_step_rec_weight: float = 0.25,
        one_step_ana_weight: float = 0.25,
        one_step_freq_weight: float = 0.25,
        refinement_margin_weight: float = 0.1,
        refinement_margin: float = 0.0,
        metric_data_range: float = 1.0,
        ssim_window_size: int = 11,
        stable_rollout_fp32: bool = True,
        stable_loss_fp32: bool = True,
        skip_nonfinite_batches: bool = True,
        ema_enabled: bool = False,
        ema_decay: float = 0.999,
        ema_update_every: int = 1,
        ema_start_step: int = 0,
        ema_use_for_eval: bool = True,
        group_balanced_loss_enabled: bool = True,
        detach_teacher: bool = False,
    ) -> None:
        self.device = torch.device(device)
        self.logger = logger
        self.log_interval = int(log_interval)
        self.status_log_every_n_steps = int(status_log_every_n_steps)
        self.progress_bar_refresh_rate = int(progress_bar_refresh_rate)
        self.grad_clip_norm = float(grad_clip_norm)
        self.gradient_accumulation_steps = max(1, int(gradient_accumulation_steps))
        self.time_epsilon = float(time_epsilon)
        self.precision_mode = str(precision_mode).lower()
        self.global_step = 0
        self.sampled_training_steps = max(1, int(sampled_training_steps))
        self.sampled_validation_steps = max(1, int(sampled_validation_steps))
        self.coarse_rec_weight = float(coarse_rec_weight)
        self.coarse_ana_weight = float(coarse_ana_weight)
        self.coarse_freq_weight = float(coarse_freq_weight)
        self.one_step_rec_weight = float(one_step_rec_weight)
        self.one_step_ana_weight = float(one_step_ana_weight)
        self.one_step_freq_weight = float(one_step_freq_weight)
        self.refinement_margin_weight = float(refinement_margin_weight)
        self.refinement_margin = float(refinement_margin)
        self.metric_data_range = float(metric_data_range)
        self.ssim_window_size = int(ssim_window_size)
        self.stable_rollout_fp32 = bool(stable_rollout_fp32)
        self.stable_loss_fp32 = bool(stable_loss_fp32)
        self.skip_nonfinite_batches = bool(skip_nonfinite_batches)
        self.ema_enabled = bool(ema_enabled)
        self.ema_decay = float(ema_decay)
        self.ema_update_every = max(1, int(ema_update_every))
        self.ema_start_step = max(0, int(ema_start_step))
        self.ema_use_for_eval = bool(ema_use_for_eval)
        self.group_balanced_loss_enabled = bool(group_balanced_loss_enabled)
        self.detach_teacher = bool(detach_teacher)
        self._ssim_kernel_cache: dict[tuple[int, str, str], torch.Tensor] = {}

        if not 0.0 <= self.time_epsilon < 0.5:
            raise ValueError(f"time_epsilon must be in [0, 0.5), got {self.time_epsilon}.")
        if self.metric_data_range <= 0.0:
            raise ValueError(
                f"metric_data_range must be > 0, got {self.metric_data_range}."
            )
        if self.ssim_window_size < 1 or self.ssim_window_size % 2 == 0:
            raise ValueError(
                f"ssim_window_size must be a positive odd integer, got {self.ssim_window_size}."
            )
        if not 0.0 < self.ema_decay <= 1.0:
            raise ValueError(f"ema_decay must be in (0, 1], got {self.ema_decay}.")

        self.fusion_encoder = fusion_encoder.to(self.device)
        self.prior_generator = prior_generator.to(self.device)
        self.frequency_adapter = (
            frequency_adapter.to(self.device) if frequency_adapter is not None else None
        )
        self.flow_unet = flow_unet.to(self.device)
        self.seg_teacher = seg_teacher.to(self.device).freeze() if seg_teacher is not None else None

        self.loss_flow_fn = FlowMatchingLoss()
        self.loss_rec_fn = ReconstructionLoss(mode=reconstruction_mode)
        self.loss_ana_fn = AnatomyDiceLoss(
            num_classes=anatomy_num_classes,
            apply_sigmoid=anatomy_apply_sigmoid,
            label_values=anatomy_label_values,
        )
        self.loss_freq_fn = WaveletLoss(beta=frequency_beta, gamma=frequency_gamma)

        self.lambda_rec = float(lambda_rec)
        self.lambda_ana = float(lambda_ana)
        self.lambda_freq = float(lambda_freq)
        if self.detach_teacher and self.seg_teacher is not None and self.lambda_ana > 0.0:
            raise ValueError(
                "detach_teacher=true disables anatomy gradients and is incompatible with "
                "anatomy-guided training."
            )

        self.trainable_parameters = [
            parameter
            for module in (
                self.fusion_encoder,
                self.prior_generator,
                self.frequency_adapter,
                self.flow_unet,
            )
            if module is not None
            for parameter in module.parameters()
            if parameter.requires_grad
        ]
        if not self.trainable_parameters:
            raise ValueError("No trainable parameters found for StageDFullTrainer.")

        optimizer_name = str(optimizer_name).lower()
        optimizer_kwargs = {
            "params": self.trainable_parameters,
            "lr": float(learning_rate),
            "betas": tuple(float(beta) for beta in optimizer_betas),
            "weight_decay": float(weight_decay),
        }
        if optimizer_name == "adam":
            self.optimizer = Adam(**optimizer_kwargs)
        elif optimizer_name == "adamw":
            self.optimizer = AdamW(**optimizer_kwargs)
        else:
            raise ValueError(
                f"Unsupported optimizer_name={optimizer_name!r}. Expected 'adam' or 'adamw'."
            )
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            self.grad_scaler = torch.amp.GradScaler(
                "cuda",
                enabled=self._use_grad_scaler(),
            )
        else:
            self.grad_scaler = torch.cuda.amp.GradScaler(
                enabled=self._use_grad_scaler(),
            )

        self._ema_states: Optional[dict[str, dict[str, torch.Tensor]]] = None
        self._ema_num_updates = 0

    def _forward_segmentation_teacher(
        self,
        image: torch.Tensor,
        *,
        target_mod_id: int | torch.Tensor,
    ) -> torch.Tensor:
        if self.seg_teacher is None:
            raise RuntimeError("Segmentation teacher is not available.")
        teacher_kwargs = {"target_mod_id": target_mod_id}
        if self.detach_teacher:
            with torch.no_grad():
                return self.seg_teacher(image.detach(), **teacher_kwargs).detach()
        return self.seg_teacher(image, **teacher_kwargs)

    @staticmethod
    def _format_duration(seconds: float) -> str:
        total_seconds = max(0, int(round(seconds)))
        hours, remainder = divmod(total_seconds, 3600)
        minutes, secs = divmod(remainder, 60)
        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"

    def _log_to_file(self, message: str) -> None:
        if self.logger is not None:
            self.logger.info(message)

    @staticmethod
    def _base_module(module: Any) -> Any:
        return getattr(module, "module", module)

    def _named_live_modules(self) -> list[tuple[str, Any]]:
        modules = [
            ("fusion_encoder", self.fusion_encoder),
            ("prior_generator", self.prior_generator),
            ("flow_unet", self.flow_unet),
        ]
        if self.frequency_adapter is not None:
            modules.append(("frequency_adapter", self.frequency_adapter))
        return [(name, self._base_module(module)) for name, module in modules]

    def _capture_live_module_states(self, *, clone: bool) -> dict[str, dict[str, torch.Tensor]]:
        snapshot: dict[str, dict[str, torch.Tensor]] = {}
        for module_name, module in self._named_live_modules():
            state_dict = module.state_dict()
            module_state: dict[str, torch.Tensor] = {}
            for key, value in state_dict.items():
                tensor = value.detach()
                module_state[key] = tensor.clone() if clone else tensor
            snapshot[module_name] = module_state
        return snapshot

    def _initialize_ema_states_from_live_weights(self) -> bool:
        if not self.ema_enabled:
            return False
        try:
            self._ema_states = self._capture_live_module_states(clone=True)
        except ValueError:
            self._ema_states = None
            return False
        return True

    def _load_module_states(self, state_bundle: Mapping[str, Mapping[str, torch.Tensor]]) -> None:
        for module_name, module in self._named_live_modules():
            module_state = state_bundle.get(module_name)
            if module_state is None:
                continue
            module.load_state_dict(module_state, strict=True)

    def _update_ema_states(self) -> None:
        if not self.ema_enabled:
            return
        if self._ema_states is None and not self._initialize_ema_states_from_live_weights():
            return
        if self.global_step < self.ema_start_step:
            return
        if self.global_step % self.ema_update_every != 0:
            return

        current_states = self._capture_live_module_states(clone=False)
        for module_name, module_state in current_states.items():
            ema_state = self._ema_states[module_name]
            for key, value in module_state.items():
                ema_tensor = ema_state[key]
                if value.is_floating_point() or value.is_complex():
                    ema_tensor.mul_(self.ema_decay).add_(value, alpha=1.0 - self.ema_decay)
                else:
                    ema_tensor.copy_(value)
        self._ema_num_updates += 1

    def has_ema(self) -> bool:
        return self.ema_enabled and self._ema_states is not None

    def should_use_ema_for_eval(self) -> bool:
        return self.has_ema() and self.ema_use_for_eval and self._ema_num_updates > 0

    def get_ema_checkpoint_state(self) -> Optional[dict[str, Any]]:
        if not self.has_ema() or self._ema_states is None:
            return None
        return {
            "enabled": True,
            "decay": self.ema_decay,
            "update_every": self.ema_update_every,
            "start_step": self.ema_start_step,
            "use_for_eval": self.ema_use_for_eval,
            "num_updates": self._ema_num_updates,
            "fusion_encoder": {k: v.clone() for k, v in self._ema_states["fusion_encoder"].items()},
            "prior_generator": {k: v.clone() for k, v in self._ema_states["prior_generator"].items()},
            "flow_unet": {k: v.clone() for k, v in self._ema_states["flow_unet"].items()},
            **(
                {
                    "frequency_adapter": {
                        k: v.clone() for k, v in self._ema_states["frequency_adapter"].items()
                    }
                }
                if "frequency_adapter" in self._ema_states
                else {}
            ),
        }

    def load_ema_checkpoint_state(self, ema_checkpoint: Mapping[str, Any]) -> None:
        if not self.ema_enabled:
            return
        expected_keys = {name for name, _ in self._named_live_modules()}
        if not expected_keys.issubset(set(ema_checkpoint.keys())):
            self._initialize_ema_states_from_live_weights()
            self._ema_num_updates = 0
            return
        self._ema_states = {
            module_name: {
                key: value.detach().clone()
                for key, value in dict(ema_checkpoint[module_name]).items()
            }
            for module_name in expected_keys
        }
        self._ema_num_updates = int(ema_checkpoint.get("num_updates", 0))

    @contextmanager
    def use_ema_weights(self):
        if not self.should_use_ema_for_eval() or self._ema_states is None:
            yield
            return

        raw_states = self._capture_live_module_states(clone=True)
        self._load_module_states(self._ema_states)
        try:
            yield
        finally:
            self._load_module_states(raw_states)

    def _emit(self, message: str, progress_bar: Any = None) -> None:
        self._log_to_file(message)
        if progress_bar is not None and tqdm is not None:
            progress_bar.write(message)
        else:
            print(message)

    def _autocast_context(self):
        if self.device.type != "cuda":
            return nullcontext()
        if self.precision_mode in {"bf16", "bf16-mixed", "bfloat16"}:
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if self.precision_mode in {"16", "16-mixed", "fp16", "float16"}:
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return nullcontext()

    def _autocast_disabled_context(self):
        if self.device.type != "cuda":
            return nullcontext()
        return torch.autocast(device_type="cuda", enabled=False)

    def _use_grad_scaler(self) -> bool:
        return self.device.type == "cuda" and self.precision_mode in {
            "16",
            "16-mixed",
            "fp16",
            "float16",
        }

    @staticmethod
    def _tensor_is_finite(tensor: torch.Tensor) -> bool:
        return bool(torch.isfinite(tensor.detach()).all().item())

    def _find_nonfinite_tensor_names(
        self,
        tensor_map: Mapping[str, Any],
    ) -> list[str]:
        bad_names: list[str] = []
        for name, value in tensor_map.items():
            if isinstance(value, torch.Tensor) and not self._tensor_is_finite(value):
                bad_names.append(str(name))
        return bad_names

    @staticmethod
    def _extract_subject_ids(batch: Mapping[str, Any]) -> list[str]:
        meta = batch.get("meta")
        if not isinstance(meta, Mapping):
            return []
        subject_ids = meta.get("subject_id")
        if isinstance(subject_ids, str):
            return [subject_ids]
        if isinstance(subject_ids, tuple):
            subject_ids = list(subject_ids)
        if isinstance(subject_ids, list):
            return [str(subject_id) for subject_id in subject_ids]
        return []

    def _ddp_any_true(self, flag: bool) -> bool:
        if not dist.is_available() or not dist.is_initialized():
            return bool(flag)
        flag_tensor = torch.tensor(
            1 if flag else 0,
            device=self.device,
            dtype=torch.int32,
        )
        dist.all_reduce(flag_tensor, op=dist.ReduceOp.MAX)
        return bool(flag_tensor.item())

    def _log_nonfinite_batch(
        self,
        phase: str,
        batch: Mapping[str, Any],
        tensor_names: list[str],
    ) -> None:
        subject_ids = self._extract_subject_ids(batch)
        subject_summary = ",".join(subject_ids[:4]) if subject_ids else "unknown"
        if len(subject_ids) > 4:
            subject_summary += ",..."
        self._log_to_file(
            f"{phase}_nonfinite tensors={','.join(tensor_names)} subjects={subject_summary}"
        )

    def _cast_loss_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.float() if self.stable_loss_fp32 else tensor

    @staticmethod
    def _move_inputs(
        inputs: Mapping[str, torch.Tensor],
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        if not inputs:
            raise ValueError("batch['inputs'] cannot be empty.")

        moved: dict[str, torch.Tensor] = {}
        for modality_name, tensor in inputs.items():
            if tensor is None:
                continue
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    f"Expected tensor for modality '{modality_name}', got {type(tensor)!r}."
                )
            target_dtype = tensor.dtype
            if device.type == "cpu" and tensor.is_floating_point():
                target_dtype = torch.float32
            moved[str(modality_name)] = tensor.to(device=device, dtype=target_dtype)

        if not moved:
            raise ValueError("No valid modality tensors found in batch['inputs'].")
        return moved

    @staticmethod
    def _move_optional_tensor(value: Any, device: torch.device) -> Optional[torch.Tensor]:
        if value is None:
            return None
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor or None, got {type(value)!r}.")
        target_dtype = value.dtype
        if device.type == "cpu" and value.is_floating_point():
            target_dtype = torch.float32
        return value.to(device=device, dtype=target_dtype)

    @staticmethod
    def _move_target_mod_id(
        target_mod_id: Any,
        device: torch.device,
    ) -> int | torch.Tensor:
        if isinstance(target_mod_id, int):
            return target_mod_id
        if not isinstance(target_mod_id, torch.Tensor):
            raise TypeError(
                "batch['target_modality_id'] must be an int or torch.Tensor, "
                f"got {type(target_mod_id)!r}."
            )
        return target_mod_id.to(device=device, dtype=torch.long)

    @staticmethod
    def _move_optional_long_tensor(value: Any, device: torch.device) -> Optional[torch.Tensor]:
        if value is None:
            return None
        if not isinstance(value, torch.Tensor):
            value = torch.as_tensor(value)
        return value.to(device=device, dtype=torch.long)

    @staticmethod
    def _index_batch_value(value: Any, indices: torch.Tensor) -> Any:
        if isinstance(value, torch.Tensor):
            if value.ndim == 0:
                return value
            return value.index_select(0, indices.to(device=value.device))
        if isinstance(value, Mapping):
            return {
                key: StageDFullTrainer._index_batch_value(subvalue, indices)
                for key, subvalue in value.items()
            }
        index_list = indices.detach().cpu().tolist()
        if isinstance(value, list):
            return [value[idx] for idx in index_list]
        if isinstance(value, tuple):
            return tuple(value[idx] for idx in index_list)
        return value

    def _split_batch_by_task_group(
        self,
        batch: Mapping[str, Any],
    ) -> list[tuple[int, Mapping[str, Any]]]:
        raw_group_ids = batch.get("task_group_id")
        if raw_group_ids is None:
            return [(0, batch)]

        group_ids = (
            raw_group_ids
            if isinstance(raw_group_ids, torch.Tensor)
            else torch.as_tensor(raw_group_ids)
        ).view(-1)
        if group_ids.numel() <= 1:
            return [(int(group_ids[0].item()) if group_ids.numel() == 1 else 0, batch)]

        ordered_unique: list[int] = []
        seen: set[int] = set()
        for group_id in group_ids.detach().cpu().tolist():
            int_group = int(group_id)
            if int_group in seen:
                continue
            seen.add(int_group)
            ordered_unique.append(int_group)

        if len(ordered_unique) == 1:
            return [(ordered_unique[0], batch)]

        split_batches: list[tuple[int, Mapping[str, Any]]] = []
        for group_id in ordered_unique:
            member_indices = torch.nonzero(group_ids == group_id, as_tuple=False).flatten()
            split_batches.append(
                (
                    group_id,
                    {
                        key: self._index_batch_value(value, member_indices)
                        for key, value in batch.items()
                    },
                )
            )
        return split_batches

    def _reduce_grouped_loss(
        self,
        per_sample_loss: torch.Tensor,
        group_ids: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if per_sample_loss.ndim != 1:
            raise ValueError(
                f"per_sample_loss must have shape [B], got {tuple(per_sample_loss.shape)}."
            )
        if (
            not self.group_balanced_loss_enabled
            or group_ids is None
            or group_ids.numel() == 0
        ):
            return per_sample_loss.mean()

        flat_groups = group_ids.view(-1)
        if flat_groups.shape[0] != per_sample_loss.shape[0]:
            raise ValueError(
                f"group_ids batch mismatch: expected {per_sample_loss.shape[0]}, got {flat_groups.shape[0]}."
            )

        unique_groups = torch.unique(flat_groups)
        group_means = []
        for group_id in unique_groups:
            member_mask = flat_groups == group_id
            if torch.any(member_mask):
                group_means.append(per_sample_loss[member_mask].mean())
        if not group_means:
            return per_sample_loss.mean()
        return torch.stack(group_means).mean()

    def _sample_time(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Sample FM time and return:
          - scalar time tensor [B] for FlowUNet
          - broadcast time tensor [B, 1, 1, 1] for image interpolation
        """
        if self.time_epsilon > 0.0:
            scale = 1.0 - 2.0 * self.time_epsilon
            t_scalar = torch.rand(batch_size, device=self.device) * scale + self.time_epsilon
        else:
            t_scalar = torch.rand(batch_size, device=self.device)
        return t_scalar, t_scalar.view(batch_size, 1, 1, 1)

    def _rollout_sample(
        self,
        *,
        coarse_prior: torch.Tensor,
        task_embedding: torch.Tensor,
        fused_tokens: torch.Tensor,
        prior_context_pyramid: tuple[torch.Tensor, ...],
        prior_global_token: torch.Tensor,
        q_low: Optional[torch.Tensor],
        q_high: Optional[torch.Tensor],
        num_steps: int,
    ) -> torch.Tensor:
        """Differentiable Euler rollout aligned with inference-time sampling."""
        batch_size = int(coarse_prior.shape[0])
        dt = 1.0 / float(num_steps)
        x_t = coarse_prior.float() if self.stable_rollout_fp32 else coarse_prior
        task_embedding_rollout = (
            task_embedding.float() if self.stable_rollout_fp32 else task_embedding
        )
        fused_tokens_rollout = fused_tokens.float() if self.stable_rollout_fp32 else fused_tokens
        prior_context_rollout = tuple(
            feature.float() if self.stable_rollout_fp32 else feature
            for feature in prior_context_pyramid
        )
        prior_global_rollout = (
            prior_global_token.float() if self.stable_rollout_fp32 else prior_global_token
        )
        q_low_rollout = q_low.float() if q_low is not None and self.stable_rollout_fp32 else q_low
        q_high_rollout = q_high.float() if q_high is not None and self.stable_rollout_fp32 else q_high

        rollout_context = (
            self._autocast_disabled_context() if self.stable_rollout_fp32 else nullcontext()
        )
        with rollout_context:
            for step in range(num_steps):
                t_value = float(step) * dt
                t_tensor = torch.full(
                    (batch_size,),
                    fill_value=t_value,
                    device=self.device,
                    dtype=torch.float32,
                )
                velocity = self.flow_unet(
                    x_t=x_t,
                    t=t_tensor,
                    task_embedding=task_embedding_rollout,
                    h_tokens=fused_tokens_rollout,
                    prior_context_pyramid=prior_context_rollout,
                    prior_global_token=prior_global_rollout,
                    q_low=q_low_rollout,
                    q_high=q_high_rollout,
                )
                if self.stable_rollout_fp32:
                    velocity = velocity.float()
                x_t = x_t + velocity * dt
        return x_t

    def _zero_loss(self, reference: torch.Tensor) -> torch.Tensor:
        return torch.zeros((), device=self.device, dtype=reference.dtype)

    def _get_ssim_kernel(
        self,
        channels: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        cache_key = (channels, str(device), str(dtype))
        kernel = self._ssim_kernel_cache.get(cache_key)
        if kernel is None:
            kernel = torch.full(
                (channels, 1, self.ssim_window_size, self.ssim_window_size),
                fill_value=1.0 / float(self.ssim_window_size * self.ssim_window_size),
                device=device,
                dtype=dtype,
            )
            self._ssim_kernel_cache[cache_key] = kernel
        return kernel

    def _compute_batch_image_metrics(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        prediction = torch.nan_to_num(
            prediction.detach().float(),
            nan=0.0,
            posinf=self.metric_data_range,
            neginf=0.0,
        ).clamp(0.0, self.metric_data_range)
        target = torch.nan_to_num(
            target.detach().float(),
            nan=0.0,
            posinf=self.metric_data_range,
            neginf=0.0,
        ).clamp(0.0, self.metric_data_range)

        mse = torch.mean((prediction - target) ** 2, dim=(1, 2, 3))
        psnr = 10.0 * torch.log10(
            (self.metric_data_range * self.metric_data_range) / mse.clamp_min(1e-8)
        )

        channels = int(prediction.shape[1])
        kernel = self._get_ssim_kernel(channels, device=prediction.device, dtype=prediction.dtype)
        padding = self.ssim_window_size // 2
        mu_pred = F.conv2d(prediction, kernel, padding=padding, groups=channels)
        mu_target = F.conv2d(target, kernel, padding=padding, groups=channels)
        mu_pred_sq = mu_pred.pow(2)
        mu_target_sq = mu_target.pow(2)
        mu_pred_target = mu_pred * mu_target

        sigma_pred = (
            F.conv2d(prediction * prediction, kernel, padding=padding, groups=channels)
            - mu_pred_sq
        ).clamp_min(0.0)
        sigma_target = (
            F.conv2d(target * target, kernel, padding=padding, groups=channels)
            - mu_target_sq
        ).clamp_min(0.0)
        sigma_pred_target = (
            F.conv2d(prediction * target, kernel, padding=padding, groups=channels)
            - mu_pred_target
        )

        c1 = (0.01 * self.metric_data_range) ** 2
        c2 = (0.03 * self.metric_data_range) ** 2
        numerator = (2.0 * mu_pred_target + c1) * (2.0 * sigma_pred_target + c2)
        denominator = (mu_pred_sq + mu_target_sq + c1) * (sigma_pred + sigma_target + c2)
        ssim_map = numerator / denominator.clamp_min(1e-8)
        ssim = torch.nan_to_num(
            ssim_map.mean(dim=(1, 2, 3)),
            nan=0.0,
            posinf=1.0,
            neginf=-1.0,
        ).clamp(-1.0, 1.0)
        return mse, psnr, ssim

    def _compute_losses(
        self,
        batch: Mapping[str, Any],
        *,
        sampled_steps: int,
        compute_image_metrics: bool = True,
    ) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        inputs_dict = self._move_inputs(batch["inputs"], self.device)
        avail_mask = self._move_optional_tensor(batch.get("avail_mask"), self.device)
        task_available_mask = self._move_optional_tensor(
            batch.get("task_available_mask"),
            self.device,
        )
        x_target = self._move_optional_tensor(batch.get("target"), self.device)
        if x_target is None:
            raise ValueError("batch['target'] is required for Stage D training.")
        if x_target.ndim != 4:
            raise ValueError(
                f"batch['target'] must have shape [B, C, H, W], got {tuple(x_target.shape)}."
            )

        target_mod_id = self._move_target_mod_id(batch["target_modality_id"], self.device)
        seg_mask = self._move_optional_tensor(batch.get("seg_mask"), self.device)
        roi_mask = self._move_optional_tensor(batch.get("roi_mask"), self.device)
        task_group_id = self._move_optional_long_tensor(batch.get("task_group_id"), self.device)
        batch_size = int(x_target.shape[0])

        fusion_out = self.fusion_encoder(
            inputs_dict,
            avail_mask=avail_mask,
            task_available_mask=task_available_mask,
            target_mod_id=target_mod_id,
        )
        prior_out = self.prior_generator(
            fusion_out.fused_pyramid,
            fusion_out.task_condition.task_embedding,
        )
        coarse_prior = prior_out.coarse_prior

        # Detach the coarse prior for the refinement path so the prior branch cannot
        # shrink the flow residual to zero and bypass refinement learning.
        coarse_prior_for_flow = coarse_prior.detach()
        prior_context_for_flow = tuple(feature.detach() for feature in prior_out.condition_pyramid)
        prior_global_for_flow = prior_out.global_token.detach()

        q_low = None
        q_high = None
        if self.frequency_adapter is not None:
            q_low, q_high = self.frequency_adapter(coarse_prior_for_flow)

        t_scalar, t_broadcast = self._sample_time(batch_size)
        x_t = (1.0 - t_broadcast) * coarse_prior_for_flow + t_broadcast * x_target
        u_star = x_target - coarse_prior_for_flow

        velocity = self.flow_unet(
            x_t=x_t,
            t=t_scalar,
            task_embedding=fusion_out.task_condition.task_embedding,
            h_tokens=fusion_out.fused_tokens,
            prior_context_pyramid=prior_context_for_flow,
            prior_global_token=prior_global_for_flow,
            q_low=q_low,
            q_high=q_high,
        )
        if self.stable_loss_fp32:
            x_hat = x_t.float() + (1.0 - t_broadcast.float()) * velocity.float()
        else:
            x_hat = x_t + (1.0 - t_broadcast) * velocity
        sampled_prediction = self._rollout_sample(
            coarse_prior=coarse_prior_for_flow.clone(),
            task_embedding=fusion_out.task_condition.task_embedding,
            fused_tokens=fusion_out.fused_tokens,
            prior_context_pyramid=prior_context_for_flow,
            prior_global_token=prior_global_for_flow,
            q_low=q_low,
            q_high=q_high,
            num_steps=sampled_steps,
        )

        velocity_for_loss = self._cast_loss_tensor(velocity)
        u_star_for_loss = self._cast_loss_tensor(u_star)
        sampled_prediction_for_loss = self._cast_loss_tensor(sampled_prediction)
        x_hat_for_loss = self._cast_loss_tensor(x_hat)
        coarse_prior_for_loss = self._cast_loss_tensor(coarse_prior)
        x_target_for_loss = self._cast_loss_tensor(x_target)

        loss_flow_per_sample = self.loss_flow_fn(
            velocity_for_loss,
            u_star_for_loss,
            reduction="none",
        )
        loss_flow = self._reduce_grouped_loss(loss_flow_per_sample, task_group_id)
        loss_rec_per_sample = self.loss_rec_fn(
            sampled_prediction_for_loss,
            x_target_for_loss,
            reduction="none",
        )
        loss_rec = self._reduce_grouped_loss(loss_rec_per_sample, task_group_id)
        loss_rec_one_step = (
            self._reduce_grouped_loss(
                self.loss_rec_fn(
                    x_hat_for_loss,
                    x_target_for_loss,
                    reduction="none",
                ),
                task_group_id,
            )
            if self.one_step_rec_weight > 0.0
            else self._zero_loss(x_target)
        )
        loss_rec_coarse = (
            self._reduce_grouped_loss(
                self.loss_rec_fn(
                    coarse_prior_for_loss,
                    x_target_for_loss,
                    reduction="none",
                ),
                task_group_id,
            )
            if self.coarse_rec_weight > 0.0
            else self._zero_loss(x_target)
        )

        loss_ana = self._zero_loss(x_target)
        loss_ana_one_step = self._zero_loss(x_target)
        loss_ana_coarse = self._zero_loss(x_target)
        if (
            self.seg_teacher is not None
            and seg_mask is not None
            and self.lambda_ana > 0.0
        ):
            loss_ana = self._reduce_grouped_loss(
                self.loss_ana_fn(
                    self._forward_segmentation_teacher(
                        sampled_prediction,
                        target_mod_id=target_mod_id,
                    ),
                    seg_mask,
                    reduction="none",
                ),
                task_group_id,
            )
            if self.one_step_ana_weight > 0.0:
                loss_ana_one_step = self._reduce_grouped_loss(
                    self.loss_ana_fn(
                        self._forward_segmentation_teacher(
                            x_hat,
                            target_mod_id=target_mod_id,
                        ),
                        seg_mask,
                        reduction="none",
                    ),
                    task_group_id,
                )
            if self.coarse_ana_weight > 0.0:
                loss_ana_coarse = self._reduce_grouped_loss(
                    self.loss_ana_fn(
                        self._forward_segmentation_teacher(
                            coarse_prior,
                            target_mod_id=target_mod_id,
                        ),
                        seg_mask,
                        reduction="none",
                    ),
                    task_group_id,
                )

        loss_freq = self._zero_loss(x_target)
        loss_freq_one_step = self._zero_loss(x_target)
        loss_freq_coarse = self._zero_loss(x_target)
        if self.lambda_freq > 0.0:
            loss_freq = self._reduce_grouped_loss(
                self.loss_freq_fn(
                    sampled_prediction_for_loss,
                    x_target_for_loss,
                    roi_mask,
                    reduction="none",
                ),
                task_group_id,
            )
            if self.one_step_freq_weight > 0.0:
                loss_freq_one_step = self._reduce_grouped_loss(
                    self.loss_freq_fn(
                        x_hat_for_loss,
                        x_target_for_loss,
                        roi_mask,
                        reduction="none",
                    ),
                    task_group_id,
                )
            if self.coarse_freq_weight > 0.0:
                loss_freq_coarse = self._reduce_grouped_loss(
                    self.loss_freq_fn(
                        coarse_prior_for_loss,
                        x_target_for_loss,
                        roi_mask,
                        reduction="none",
                    ),
                    task_group_id,
                )

        detached_coarse_mse_batch = torch.mean(
            (coarse_prior_for_flow.float() - x_target.float()) ** 2,
            dim=(1, 2, 3),
        )
        sampled_mse_for_loss_batch = torch.mean(
            (sampled_prediction_for_loss - x_target_for_loss) ** 2,
            dim=(1, 2, 3),
        )
        loss_refine_margin = (
            self._reduce_grouped_loss(
                F.relu(
                    sampled_mse_for_loss_batch - detached_coarse_mse_batch + self.refinement_margin
                ),
                task_group_id,
            )
            if self.refinement_margin_weight > 0.0
            else self._zero_loss(x_target)
        )

        loss_total = (
            loss_flow
            + self.lambda_rec
            * (
                loss_rec
                + self.one_step_rec_weight * loss_rec_one_step
                + self.coarse_rec_weight * loss_rec_coarse
            )
            + self.lambda_ana
            * (
                loss_ana
                + self.one_step_ana_weight * loss_ana_one_step
                + self.coarse_ana_weight * loss_ana_coarse
            )
            + self.lambda_freq
            * (
                loss_freq
                + self.one_step_freq_weight * loss_freq_one_step
                + self.coarse_freq_weight * loss_freq_coarse
            )
            + self.refinement_margin_weight * loss_refine_margin
        )

        tensor_outputs = {
            "loss_total": loss_total,
            "loss_flow": loss_flow,
            "loss_rec": loss_rec,
            "loss_rec_one_step": loss_rec_one_step,
            "loss_rec_coarse": loss_rec_coarse,
            "loss_ana": loss_ana,
            "loss_ana_one_step": loss_ana_one_step,
            "loss_ana_coarse": loss_ana_coarse,
            "loss_freq": loss_freq,
            "loss_freq_one_step": loss_freq_one_step,
            "loss_freq_coarse": loss_freq_coarse,
            "loss_refine_margin": loss_refine_margin,
            "coarse_prior": coarse_prior,
            "x_hat": x_hat,
            "sampled_prediction": sampled_prediction,
            "x_target": x_target,
            "velocity": velocity,
        }
        scalar_metrics = {
            key: float(value.detach().item())
            for key, value in tensor_outputs.items()
            if key.startswith("loss_")
        }
        if compute_image_metrics:
            sampled_mse, sampled_psnr, sampled_ssim = self._compute_batch_image_metrics(
                sampled_prediction,
                x_target,
            )
            coarse_mse, coarse_psnr, coarse_ssim = self._compute_batch_image_metrics(
                coarse_prior,
                x_target,
            )
            tensor_outputs.update(
                {
                    "sampled_mse_batch": sampled_mse,
                    "sampled_psnr_batch": sampled_psnr,
                    "sampled_ssim_batch": sampled_ssim,
                    "coarse_mse_batch": coarse_mse,
                    "coarse_psnr_batch": coarse_psnr,
                    "coarse_ssim_batch": coarse_ssim,
                }
            )
            scalar_metrics.update(
                {
                    "sampled_mse": float(sampled_mse.mean().item()),
                    "sampled_psnr": float(sampled_psnr.mean().item()),
                    "sampled_ssim": float(sampled_ssim.mean().item()),
                    "coarse_mse": float(coarse_mse.mean().item()),
                    "coarse_psnr": float(coarse_psnr.mean().item()),
                    "coarse_ssim": float(coarse_ssim.mean().item()),
                    "refine_mse_gain": float((coarse_mse - sampled_mse).mean().item()),
                    "refine_psnr_gain": float((sampled_psnr - coarse_psnr).mean().item()),
                    "refine_ssim_gain": float((sampled_ssim - coarse_ssim).mean().item()),
                }
            )
        return tensor_outputs, scalar_metrics

    def _finish_optimizer_step(self) -> bool:
        if self.grad_clip_norm > 0.0:
            if self.grad_scaler.is_enabled():
                self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.trainable_parameters, max_norm=self.grad_clip_norm)

        local_nonfinite_gradients = False
        for parameter in self.trainable_parameters:
            grad = parameter.grad
            if grad is not None and not self._tensor_is_finite(grad):
                local_nonfinite_gradients = True
                break

        if self._ddp_any_true(local_nonfinite_gradients):
            self.optimizer.zero_grad(set_to_none=True)
            if local_nonfinite_gradients:
                self._log_to_file("optimizer_step skipped due to nonfinite_gradients")
            else:
                self._log_to_file("optimizer_step skipped due to peer_nonfinite_gradients")
            if self.grad_scaler.is_enabled():
                self.grad_scaler.update()
            return False

        if self.grad_scaler.is_enabled():
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            self.optimizer.step()
        self._update_ema_states()
        self.optimizer.zero_grad(set_to_none=True)
        return True

    def train_step(
        self,
        batch: Mapping[str, Any],
        *,
        do_update: bool = True,
        zero_grad: bool = True,
    ) -> Optional[dict[str, float]]:
        """Run a single Stage D optimization step."""
        if zero_grad:
            self.optimizer.zero_grad(set_to_none=True)
        grouped_batches = self._split_batch_by_task_group(batch)
        metrics_accumulator: dict[str, float] = {}
        valid_group_count = 0
        loss_scale = float(self.gradient_accumulation_steps * max(1, len(grouped_batches)))

        for _, group_batch in grouped_batches:
            with self._autocast_context():
                tensor_outputs, scalar_metrics = self._compute_losses(
                    group_batch,
                    sampled_steps=self.sampled_training_steps,
                    compute_image_metrics=False,
                )
            critical_tensors = {
                name: tensor_outputs[name]
                for name in (
                    "loss_total",
                    "loss_flow",
                    "loss_rec",
                    "loss_freq",
                    "loss_refine_margin",
                    "coarse_prior",
                    "x_hat",
                    "sampled_prediction",
                    "x_target",
                    "velocity",
                )
            }
            bad_tensor_names = self._find_nonfinite_tensor_names(critical_tensors)
            global_bad_tensors = self._ddp_any_true(bool(bad_tensor_names))
            if global_bad_tensors and self.skip_nonfinite_batches:
                self.optimizer.zero_grad(set_to_none=True)
                if bad_tensor_names:
                    self._log_nonfinite_batch("train", group_batch, bad_tensor_names)
                else:
                    self._log_to_file("train_nonfinite tensors=peer_rank subjects=peer_only")
                return None

            loss_total = tensor_outputs["loss_total"] / loss_scale
            if self.grad_scaler.is_enabled():
                self.grad_scaler.scale(loss_total).backward()
            else:
                loss_total.backward()

            if not metrics_accumulator:
                metrics_accumulator = {name: 0.0 for name in scalar_metrics}
            for name, value in scalar_metrics.items():
                metrics_accumulator[name] += float(value)
            valid_group_count += 1

        if valid_group_count == 0:
            self.optimizer.zero_grad(set_to_none=True)
            return None

        if do_update and not self._finish_optimizer_step():
            return None

        return {
            name: value / float(valid_group_count)
            for name, value in metrics_accumulator.items()
        }

    @torch.no_grad()
    def evaluate_step(self, batch: Mapping[str, Any]) -> dict[str, float]:
        """Run a single validation step without gradient updates."""
        self.fusion_encoder.eval()
        self.prior_generator.eval()
        self.flow_unet.eval()
        if self.frequency_adapter is not None:
            self.frequency_adapter.eval()
        if self.seg_teacher is not None:
            self.seg_teacher.eval()

        with self._autocast_context():
            tensor_outputs, scalar_metrics = self._compute_losses(
                batch,
                sampled_steps=self.sampled_validation_steps,
            )
        critical_tensors = {
            name: tensor_outputs[name]
            for name in (
                "loss_total",
                "loss_flow",
                "loss_rec",
                "loss_freq",
                "loss_refine_margin",
                "coarse_prior",
                "x_hat",
                "sampled_prediction",
                "x_target",
                "velocity",
            )
        }
        bad_tensor_names = self._find_nonfinite_tensor_names(critical_tensors)
        global_bad_tensors = self._ddp_any_true(bool(bad_tensor_names))
        if global_bad_tensors and self.skip_nonfinite_batches:
            if bad_tensor_names:
                self._log_nonfinite_batch("val", batch, bad_tensor_names)
            else:
                self._log_to_file("val_nonfinite tensors=peer_rank subjects=peer_only")
            return {}
        return scalar_metrics

    def train_epoch(self, dataloader: DataLoader, epoch: int) -> dict[str, float]:
        """Train one epoch and return averaged metrics."""
        if len(dataloader) == 0:
            raise ValueError("dataloader is empty.")

        self.fusion_encoder.train()
        self.prior_generator.train()
        self.flow_unet.train()
        if self.frequency_adapter is not None:
            self.frequency_adapter.train()
        if self.seg_teacher is not None:
            self.seg_teacher.eval()

        epoch_metrics: dict[str, float] = {}
        steps_per_epoch = len(dataloader)
        epoch_start_time = time.perf_counter()
        previous_step_end_time = epoch_start_time
        progress_bar = None
        if tqdm is not None and self.progress_bar_refresh_rate > 0:
            progress_bar = tqdm(
                total=steps_per_epoch,
                desc=f"Train {epoch}",
                dynamic_ncols=True,
                miniters=max(1, self.progress_bar_refresh_rate),
                leave=True,
            )

        self.optimizer.zero_grad(set_to_none=True)
        valid_step_count = 0
        skipped_nonfinite_steps = 0
        for batch_idx, batch in enumerate(dataloader, start=1):
            batch_body_start_time = time.perf_counter()
            data_wait_seconds = batch_body_start_time - previous_step_end_time
            do_update = (
                batch_idx % self.gradient_accumulation_steps == 0
                or batch_idx == steps_per_epoch
            )
            step_metrics = self.train_step(
                batch,
                do_update=do_update,
                zero_grad=False,
            )
            step_end_time = time.perf_counter()
            step_time_seconds = step_end_time - batch_body_start_time
            previous_step_end_time = step_end_time
            self.global_step += 1
            current_lr = float(self.optimizer.param_groups[0]["lr"])
            elapsed = max(1e-6, step_end_time - epoch_start_time)
            iteration_speed = float(batch_idx) / elapsed
            eta_seconds = float(max(0, steps_per_epoch - batch_idx)) / max(iteration_speed, 1e-6)

            if progress_bar is not None:
                progress_bar.update(1)
                if step_metrics is None:
                    progress_bar.set_postfix(status="skip", lr=f"{current_lr:.2e}")
                elif (
                    batch_idx == 1
                    or batch_idx % max(1, self.progress_bar_refresh_rate) == 0
                    or batch_idx == steps_per_epoch
                ):
                    progress_bar.set_postfix(
                        loss=f"{step_metrics['loss_total']:.4f}",
                        lr=f"{current_lr:.2e}",
                    )

            if step_metrics is None:
                skipped_nonfinite_steps += 1
                if self.status_log_every_n_steps > 0 and (
                    batch_idx == 1 or batch_idx % self.status_log_every_n_steps == 0
                ):
                    bottleneck = "data" if data_wait_seconds > step_time_seconds else "compute"
                    self._log_to_file(
                        f"train_status epoch={epoch} step={batch_idx}/{steps_per_epoch} "
                        f"global_step={self.global_step} skipped=nonfinite "
                        f"lr={current_lr:.6e} progress=[{self._format_duration(elapsed)}"
                        f"<{self._format_duration(eta_seconds)}, {iteration_speed:.2f}it/s] "
                        f"data_wait={data_wait_seconds:.2f}s step_time={step_time_seconds:.2f}s "
                        f"bottleneck={bottleneck}"
                    )
                continue

            valid_step_count += 1
            if not epoch_metrics:
                epoch_metrics = {name: 0.0 for name in step_metrics}
            for name, value in step_metrics.items():
                epoch_metrics[name] += value

            if self.log_interval > 0 and (batch_idx == 1 or batch_idx % self.log_interval == 0):
                self._emit(
                    f"Epoch {epoch} | Step {batch_idx}/{steps_per_epoch} | "
                    f"Total {step_metrics['loss_total']:.4f} | "
                    f"Flow {step_metrics['loss_flow']:.4f} | "
                    f"Rec {step_metrics['loss_rec']:.4f} | "
                    f"CoarseRec {step_metrics['loss_rec_coarse']:.4f} | "
                    f"Freq {step_metrics['loss_freq']:.4f}",
                    progress_bar=progress_bar,
                )
            if self.status_log_every_n_steps > 0 and (
                batch_idx == 1 or batch_idx % self.status_log_every_n_steps == 0
            ):
                bottleneck = "data" if data_wait_seconds > step_time_seconds else "compute"
                self._log_to_file(
                    f"train_status epoch={epoch} step={batch_idx}/{steps_per_epoch} "
                    f"global_step={self.global_step} loss={step_metrics['loss_total']:.4f} "
                    f"lr={current_lr:.6e} progress=[{self._format_duration(elapsed)}"
                    f"<{self._format_duration(eta_seconds)}, {iteration_speed:.2f}it/s] "
                    f"data_wait={data_wait_seconds:.2f}s step_time={step_time_seconds:.2f}s "
                    f"bottleneck={bottleneck}"
                )

        if valid_step_count == 0:
            raise FloatingPointError(
                f"All training batches in epoch {epoch} produced non-finite tensors."
            )
        num_batches = float(valid_step_count)
        averaged_metrics = {name: value / num_batches for name, value in epoch_metrics.items()}
        epoch_duration = time.perf_counter() - epoch_start_time
        if progress_bar is not None:
            progress_bar.close()
        self._emit(
            f"train_epoch_end epoch={epoch} loss_epoch={averaged_metrics['loss_total']:.4f} "
            f"epoch_time={self._format_duration(epoch_duration)} "
            f"skipped_nonfinite={skipped_nonfinite_steps}"
        )
        return averaged_metrics

    @torch.no_grad()
    def validate_epoch(self, dataloader: DataLoader, epoch: int) -> dict[str, float]:
        """Validate one epoch and return averaged metrics."""
        if len(dataloader) == 0:
            raise ValueError("dataloader is empty.")

        self.fusion_encoder.eval()
        self.prior_generator.eval()
        self.flow_unet.eval()
        if self.frequency_adapter is not None:
            self.frequency_adapter.eval()
        if self.seg_teacher is not None:
            self.seg_teacher.eval()

        epoch_metrics: dict[str, float] = {}
        subject_metric_sums: dict[str, dict[str, float]] = {}
        subject_metric_counts: dict[str, int] = {}
        steps_per_epoch = len(dataloader)
        epoch_start_time = time.perf_counter()
        progress_bar = None
        if tqdm is not None and self.progress_bar_refresh_rate > 0:
            progress_bar = tqdm(
                total=steps_per_epoch,
                desc=f"Val {epoch}",
                dynamic_ncols=True,
                miniters=max(1, self.progress_bar_refresh_rate),
                leave=True,
            )

        valid_batch_count = 0
        skipped_nonfinite_batches = 0
        for batch in dataloader:
            with self._autocast_context():
                tensor_outputs, step_metrics = self._compute_losses(
                    batch,
                    sampled_steps=self.sampled_validation_steps,
                )
            critical_tensors = {
                name: tensor_outputs[name]
                for name in (
                    "loss_total",
                    "loss_flow",
                    "loss_rec",
                    "loss_freq",
                    "loss_refine_margin",
                    "coarse_prior",
                    "x_hat",
                    "sampled_prediction",
                    "x_target",
                    "velocity",
                )
            }
            bad_tensor_names = self._find_nonfinite_tensor_names(critical_tensors)
            global_bad_tensors = self._ddp_any_true(bool(bad_tensor_names))
            if global_bad_tensors and self.skip_nonfinite_batches:
                skipped_nonfinite_batches += 1
                if bad_tensor_names:
                    self._log_nonfinite_batch("val", batch, bad_tensor_names)
                else:
                    self._log_to_file("val_nonfinite tensors=peer_rank subjects=peer_only")
                if progress_bar is not None:
                    progress_bar.update(1)
                    progress_bar.set_postfix(status="skip")
                continue

            valid_batch_count += 1
            if not epoch_metrics:
                epoch_metrics = {name: 0.0 for name in step_metrics}
            for name, value in step_metrics.items():
                epoch_metrics[name] += value

            meta = batch.get("meta")
            subject_ids = None
            if isinstance(meta, Mapping):
                subject_ids = meta.get("subject_id")
            if isinstance(subject_ids, tuple):
                subject_ids = list(subject_ids)
            if isinstance(subject_ids, list) and subject_ids:
                sampled_mse_batch = tensor_outputs["sampled_mse_batch"].detach().cpu().tolist()
                sampled_psnr_batch = tensor_outputs["sampled_psnr_batch"].detach().cpu().tolist()
                sampled_ssim_batch = tensor_outputs["sampled_ssim_batch"].detach().cpu().tolist()
                coarse_mse_batch = tensor_outputs["coarse_mse_batch"].detach().cpu().tolist()
                coarse_psnr_batch = tensor_outputs["coarse_psnr_batch"].detach().cpu().tolist()
                coarse_ssim_batch = tensor_outputs["coarse_ssim_batch"].detach().cpu().tolist()

                for idx, subject_id in enumerate(subject_ids):
                    sid = str(subject_id)
                    if sid not in subject_metric_sums:
                        subject_metric_sums[sid] = {
                            "sampled_mse": 0.0,
                            "sampled_psnr": 0.0,
                            "sampled_ssim": 0.0,
                            "coarse_mse": 0.0,
                            "coarse_psnr": 0.0,
                            "coarse_ssim": 0.0,
                            "refine_mse_gain": 0.0,
                            "refine_psnr_gain": 0.0,
                            "refine_ssim_gain": 0.0,
                        }
                        subject_metric_counts[sid] = 0

                    entry = subject_metric_sums[sid]
                    sampled_mse_value = float(sampled_mse_batch[idx])
                    sampled_psnr_value = float(sampled_psnr_batch[idx])
                    sampled_ssim_value = float(sampled_ssim_batch[idx])
                    coarse_mse_value = float(coarse_mse_batch[idx])
                    coarse_psnr_value = float(coarse_psnr_batch[idx])
                    coarse_ssim_value = float(coarse_ssim_batch[idx])
                    entry["sampled_mse"] += sampled_mse_value
                    entry["sampled_psnr"] += sampled_psnr_value
                    entry["sampled_ssim"] += sampled_ssim_value
                    entry["coarse_mse"] += coarse_mse_value
                    entry["coarse_psnr"] += coarse_psnr_value
                    entry["coarse_ssim"] += coarse_ssim_value
                    entry["refine_mse_gain"] += coarse_mse_value - sampled_mse_value
                    entry["refine_psnr_gain"] += sampled_psnr_value - coarse_psnr_value
                    entry["refine_ssim_gain"] += sampled_ssim_value - coarse_ssim_value
                    subject_metric_counts[sid] += 1

            if progress_bar is not None:
                progress_bar.update(1)
                progress_bar.set_postfix(
                    psnr=f"{step_metrics['sampled_psnr']:.2f}",
                    dpsnr=f"{step_metrics['refine_psnr_gain']:.2f}",
                )

        if valid_batch_count == 0:
            raise FloatingPointError(
                f"All validation batches in epoch {epoch} produced non-finite tensors."
            )
        num_batches = float(valid_batch_count)
        averaged_metrics = {name: value / num_batches for name, value in epoch_metrics.items()}
        if subject_metric_sums:
            num_subjects = float(len(subject_metric_sums))
            subject_metric_totals = {
                "subject_sampled_mse": 0.0,
                "subject_sampled_psnr": 0.0,
                "subject_sampled_ssim": 0.0,
                "subject_coarse_mse": 0.0,
                "subject_coarse_psnr": 0.0,
                "subject_coarse_ssim": 0.0,
                "subject_refine_mse_gain": 0.0,
                "subject_refine_psnr_gain": 0.0,
                "subject_refine_ssim_gain": 0.0,
            }
            for subject_id, sums in subject_metric_sums.items():
                count = float(max(1, subject_metric_counts[subject_id]))
                subject_metric_totals["subject_sampled_mse"] += sums["sampled_mse"] / count
                subject_metric_totals["subject_sampled_psnr"] += sums["sampled_psnr"] / count
                subject_metric_totals["subject_sampled_ssim"] += sums["sampled_ssim"] / count
                subject_metric_totals["subject_coarse_mse"] += sums["coarse_mse"] / count
                subject_metric_totals["subject_coarse_psnr"] += sums["coarse_psnr"] / count
                subject_metric_totals["subject_coarse_ssim"] += sums["coarse_ssim"] / count
                subject_metric_totals["subject_refine_mse_gain"] += sums["refine_mse_gain"] / count
                subject_metric_totals["subject_refine_psnr_gain"] += sums["refine_psnr_gain"] / count
                subject_metric_totals["subject_refine_ssim_gain"] += sums["refine_ssim_gain"] / count
            averaged_metrics.update(
                {name: value / num_subjects for name, value in subject_metric_totals.items()}
            )

        epoch_duration = time.perf_counter() - epoch_start_time
        if progress_bar is not None:
            progress_bar.close()
        self._emit(
            f"val_epoch_end epoch={epoch} val_loss={averaged_metrics['loss_total']:.4f} "
            f"sampled_psnr={averaged_metrics['sampled_psnr']:.4f} "
            f"sampled_ssim={averaged_metrics['sampled_ssim']:.4f} "
            f"subject_psnr={averaged_metrics.get('subject_sampled_psnr', averaged_metrics['sampled_psnr']):.4f} "
            f"gain_psnr={averaged_metrics['refine_psnr_gain']:.4f} "
            f"epoch_time={self._format_duration(epoch_duration)} "
            f"skipped_nonfinite={skipped_nonfinite_batches}"
        )
        return averaged_metrics
