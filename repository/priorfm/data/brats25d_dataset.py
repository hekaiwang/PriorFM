"""BraTS 2.5D datasets for PriorFM missing-modality synthesis."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Sequence

import numpy as np

if TYPE_CHECKING:
    import nibabel as nib_types
    import torch as torch_types

    Nifti1Header = nib_types.nifti1.Nifti1Header
    TorchTensor = torch_types.Tensor
else:
    Nifti1Header = Any
    TorchTensor = Any

try:
    import torch
    from torch.utils.data import Dataset
except ImportError as exc:  # pragma: no cover - environment-specific fallback
    torch = None
    Dataset = object  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None

try:
    import nibabel as nib
except ImportError as exc:  # pragma: no cover - environment-specific fallback
    nib = None
    _NIBABEL_IMPORT_ERROR = exc
else:
    _NIBABEL_IMPORT_ERROR = None

try:
    from scipy.ndimage import binary_dilation
except ImportError as exc:  # pragma: no cover - environment-specific fallback
    binary_dilation = None
    _SCIPY_IMPORT_ERROR = exc
else:
    _SCIPY_IMPORT_ERROR = None

from .brats_shared_preload import BraTSMultimodalSharedPreloadBackend


class BraTS25DDataset(Dataset):
    """
    BraTS 2.5D dataset for missing-modality synthesis.

    Default task:
      - source: T1, T2, FLAIR
      - target: T1ce

    Output schema:
      - inputs: dict[str, Tensor]         each tensor is [3, H, W]
      - avail_mask: Tensor                [num_source_modalities]
      - target: Tensor                    [1, H, W]
      - target_modality_id: int
      - seg_mask: Tensor                  [1, H, W]
      - roi_mask: Tensor                  [1, H, W]
      - meta: dict
    """

    def __init__(
        self,
        data_dir: str,
        subject_list_file: str,
        mode: str = "train",
        *,
        source_modalities: Optional[Sequence[str]] = None,
        target_modality: str = "t1ce",
        crop_size: tuple[int, int] = (240, 240),
        stack_depth: int = 3,
        tumor_sampling_prob: float = 0.8,
        tumor_area_threshold: int = 50,
        roi_dilation_iters: int = 3,
        eval_slice_strategy: str = "center_tumor",
        train_index_mode: str = "subject",
        train_slice_stride: int = 1,
        filename_template: str = "{subject_id}_{modality}.nii.gz",
        seg_filename_template: str = "{subject_id}_seg.nii.gz",
    ) -> None:
        super().__init__()
        self._validate_runtime_dependencies()

        self.data_dir = os.path.expanduser(data_dir)
        self.mode = str(mode).lower()
        self.crop_size = tuple(int(v) for v in crop_size)
        self.stack_depth = int(stack_depth)
        self.tumor_sampling_prob = float(tumor_sampling_prob)
        self.tumor_area_threshold = int(tumor_area_threshold)
        self.roi_dilation_iters = int(roi_dilation_iters)
        self.eval_slice_strategy = str(eval_slice_strategy).lower()
        self.train_index_mode = str(train_index_mode).lower()
        self.train_slice_stride = max(1, int(train_slice_stride))
        self.filename_template = str(filename_template)
        self.seg_filename_template = str(seg_filename_template)

        self.modalities = ["t1", "t2", "flair", "t1ce"]
        self.mod_to_id = {"t1": 0, "t2": 1, "flair": 2, "t1ce": 3}
        self.target_modality = str(target_modality).lower()
        if self.target_modality not in self.mod_to_id:
            raise ValueError(
                f"Unsupported target_modality='{target_modality}'. "
                f"Expected one of {list(self.mod_to_id)}."
            )

        if source_modalities is None:
            self.source_mods = [mod for mod in self.modalities if mod != self.target_modality]
        else:
            self.source_mods = [str(mod).lower() for mod in source_modalities]

        if not self.source_mods:
            raise ValueError("source_modalities cannot be empty.")
        if self.target_modality in self.source_mods:
            raise ValueError("target_modality must not also appear in source_modalities.")
        unknown = [mod for mod in self.source_mods if mod not in self.mod_to_id]
        if unknown:
            raise ValueError(f"Unknown source modalities: {unknown}")

        if self.stack_depth <= 0 or self.stack_depth % 2 == 0:
            raise ValueError("stack_depth must be a positive odd integer, e.g. 3.")

        if self.mode not in {"train", "valid", "val", "test"}:
            raise ValueError("mode must be one of: train, valid, val, test.")
        if self.eval_slice_strategy not in {"center_tumor", "center", "middle", "random"}:
            raise ValueError(
                "eval_slice_strategy must be one of: center_tumor, center, middle, random."
            )
        if self.train_index_mode not in {"subject", "slice"}:
            raise ValueError("train_index_mode must be one of: subject, slice.")

        with open(subject_list_file, "r", encoding="utf-8") as f:
            self.subjects = [line.strip() for line in f.readlines() if line.strip()]
        if not self.subjects:
            raise ValueError(f"No subjects found in list file: {subject_list_file}")

        self.slice_records: Optional[list[tuple[str, int]]] = None
        if self.mode == "train" and self.train_index_mode == "slice":
            self.slice_records = self._build_train_slice_records()

    @staticmethod
    def _validate_runtime_dependencies() -> None:
        if _TORCH_IMPORT_ERROR is not None:
            raise ImportError(
                "BraTS25DDataset requires PyTorch. "
                "Install torch in the project environment."
            ) from _TORCH_IMPORT_ERROR
        if _NIBABEL_IMPORT_ERROR is not None:
            raise ImportError(
                "BraTS25DDataset requires nibabel for NIfTI loading."
            ) from _NIBABEL_IMPORT_ERROR
        if _SCIPY_IMPORT_ERROR is not None:
            raise ImportError(
                "BraTS25DDataset requires scipy for ROI dilation."
            ) from _SCIPY_IMPORT_ERROR

    def _resolve_path(self, subj_id: str, modality: str) -> str:
        filename = self.filename_template.format(subject_id=subj_id, modality=modality)
        return os.path.join(self.data_dir, subj_id, filename)

    def _resolve_seg_path(self, subj_id: str) -> str:
        filename = self.seg_filename_template.format(subject_id=subj_id)
        return os.path.join(self.data_dir, subj_id, filename)

    def _load_nii(self, filepath: str) -> np.ndarray:
        """Load a NIfTI file as float32 numpy array."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Missing file: {filepath}")
        image = nib.load(filepath).get_fdata()
        return image.astype(np.float32, copy=False)

    def _load_nii_with_meta(self, filepath: str) -> tuple[np.ndarray, np.ndarray, Nifti1Header]:
        """Load a NIfTI file and keep affine/header for volume export."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Missing file: {filepath}")
        nifti = nib.load(filepath)
        image = nifti.get_fdata().astype(np.float32, copy=False)
        return image, np.asarray(nifti.affine, dtype=np.float32), nifti.header.copy()

    def _normalize(self, image: np.ndarray) -> np.ndarray:
        """Z-score normalization restricted to non-zero brain voxels."""
        normalized = image.astype(np.float32, copy=True)
        mask = normalized > 0
        if not np.any(mask):
            return normalized
        mean = float(normalized[mask].mean())
        std = float(normalized[mask].std())
        normalized[mask] = (normalized[mask] - mean) / (std + 1e-8)
        return normalized

    def _center_crop_or_pad_2d(self, image: np.ndarray) -> np.ndarray:
        """Center crop or zero-pad a [H, W] array to crop_size."""
        target_h, target_w = self.crop_size
        h, w = image.shape

        if h > target_h:
            start_h = (h - target_h) // 2
            image = image[start_h : start_h + target_h, :]
            h = target_h
        if w > target_w:
            start_w = (w - target_w) // 2
            image = image[:, start_w : start_w + target_w]
            w = target_w

        pad_h = max(0, target_h - h)
        pad_w = max(0, target_w - w)
        if pad_h == 0 and pad_w == 0:
            return image.astype(np.float32, copy=False)

        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        padded = np.pad(
            image,
            ((pad_top, pad_bottom), (pad_left, pad_right)),
            mode="constant",
            constant_values=0,
        )
        return padded.astype(np.float32, copy=False)

    def _center_crop_or_pad_stack(self, image_stack: np.ndarray) -> np.ndarray:
        """Center crop or zero-pad a [C, H, W] stack to crop_size."""
        channels = [self._center_crop_or_pad_2d(image_stack[idx]) for idx in range(image_stack.shape[0])]
        return np.stack(channels, axis=0).astype(np.float32, copy=False)

    def _get_roi_mask(self, seg_slice: np.ndarray, iterations: Optional[int] = None) -> np.ndarray:
        """Dilate tumour labels to form a local reconstruction ROI."""
        dilation_iters = self.roi_dilation_iters if iterations is None else int(iterations)
        binary_seg = (seg_slice > 0).astype(np.uint8, copy=False)
        if binary_seg.sum() == 0 or dilation_iters <= 0:
            return binary_seg.astype(np.float32, copy=False)
        dilated = binary_dilation(binary_seg, iterations=dilation_iters)
        return dilated.astype(np.float32, copy=False)

    def _extract_25d_stack(self, volume: np.ndarray, center_k: int) -> np.ndarray:
        """Extract an odd-depth 2.5D stack with edge padding along z."""
        _, _, depth = volume.shape
        radius = self.stack_depth // 2
        stack = np.zeros((self.stack_depth, volume.shape[0], volume.shape[1]), dtype=np.float32)

        for i, z in enumerate(range(center_k - radius, center_k + radius + 1)):
            z_pad = max(0, min(z, depth - 1))
            stack[i] = volume[:, :, z_pad]
        return stack

    def _get_tumor_slices(self, seg_vol: np.ndarray, *, threshold: int) -> np.ndarray:
        return np.where(np.sum(seg_vol > 0, axis=(0, 1)) > threshold)[0]

    def _select_slice_index(self, seg_vol: np.ndarray) -> int:
        """Choose a training or evaluation slice index."""
        depth = int(seg_vol.shape[2])
        if depth <= 0:
            raise ValueError("Segmentation volume has invalid depth 0.")

        tumor_slices = self._get_tumor_slices(seg_vol, threshold=self.tumor_area_threshold)

        if self.mode == "train":
            if len(tumor_slices) > 0 and random.random() < self.tumor_sampling_prob:
                return int(random.choice(tumor_slices))
            return random.randint(0, depth - 1)

        if self.eval_slice_strategy in {"center_tumor", "center"}:
            nonzero_tumor = self._get_tumor_slices(seg_vol, threshold=0)
            if len(nonzero_tumor) > 0:
                return int(nonzero_tumor[len(nonzero_tumor) // 2])
            return depth // 2
        if self.eval_slice_strategy == "random":
            return random.randint(0, depth - 1)
        return depth // 2

    def _build_train_slice_records(self) -> list[tuple[str, int]]:
        records: list[tuple[str, int]] = []
        for subj_id in self.subjects:
            seg_vol = self._load_nii(self._resolve_seg_path(subj_id))
            depth = int(seg_vol.shape[2])
            for slice_idx in range(0, depth, self.train_slice_stride):
                records.append((subj_id, int(slice_idx)))
        if not records:
            raise ValueError("slice-level training produced an empty slice_records list.")
        return records

    def load_subject_case(self, subj_id: str) -> dict[str, object]:
        """
        Load all required subject-level volumes and metadata.

        Returns:
          {
            "subject_id": str,
            "volumes": dict[str, np.ndarray],
            "seg_volume": np.ndarray,
            "affine": np.ndarray,
            "header": nib header,
            "shape": tuple[int, int, int],
          }
        """
        volumes: dict[str, np.ndarray] = {}
        affine = None
        header = None
        for modality in [*self.source_mods, self.target_modality]:
            volume, cur_affine, cur_header = self._load_nii_with_meta(
                self._resolve_path(subj_id, modality)
            )
            volumes[modality] = self._normalize(volume)
            if affine is None:
                affine = cur_affine
                header = cur_header

        seg_volume = self._load_nii(self._resolve_seg_path(subj_id))
        return {
            "subject_id": subj_id,
            "volumes": volumes,
            "seg_volume": seg_volume,
            "affine": affine,
            "header": header,
            "shape": tuple(int(v) for v in seg_volume.shape),
        }

    def build_slice_sample(
        self,
        subj_id: str,
        slice_idx: int,
    ) -> dict[str, object]:
        """Build a deterministic sample dict for an explicit subject and z-index."""
        case = self.load_subject_case(subj_id)
        volumes = case["volumes"]
        seg_vol = case["seg_volume"]
        depth = int(seg_vol.shape[2])
        if not 0 <= int(slice_idx) < depth:
            raise IndexError(f"slice_idx must be in [0, {depth - 1}], got {slice_idx}.")

        inputs_dict: dict[str, TorchTensor] = {}
        for modality in self.source_mods:
            stack = self._extract_25d_stack(volumes[modality], int(slice_idx))
            stack = self._center_crop_or_pad_stack(stack)
            inputs_dict[modality.upper()] = torch.from_numpy(stack)

        target_slice = volumes[self.target_modality][:, :, int(slice_idx)]
        target_slice = self._center_crop_or_pad_2d(target_slice)
        target_tensor = torch.from_numpy(target_slice).unsqueeze(0)

        seg_center = seg_vol[:, :, int(slice_idx)].astype(np.int64, copy=False)
        roi_center = self._get_roi_mask(seg_center)
        seg_center = self._center_crop_or_pad_2d(seg_center.astype(np.float32, copy=False))
        roi_center = self._center_crop_or_pad_2d(roi_center)

        seg_tensor = torch.from_numpy(seg_center).unsqueeze(0).long()
        roi_tensor = torch.from_numpy(roi_center).unsqueeze(0)

        return {
            "inputs": inputs_dict,
            "avail_mask": torch.ones(len(self.source_mods), dtype=torch.float32),
            "target": target_tensor,
            "target_modality_id": self.mod_to_id[self.target_modality],
            "seg_mask": seg_tensor,
            "roi_mask": roi_tensor,
            "meta": {
                "subject_id": subj_id,
                "slice_idx": int(slice_idx),
                "source_modalities": list(self.source_mods),
                "target_modality": self.target_modality,
                "mode": self.mode,
                "original_shape": tuple(int(v) for v in case["shape"]),
            },
        }

    def __getitem__(self, idx: int) -> dict[str, object]:
        if self.slice_records is not None:
            subj_id, slice_idx = self.slice_records[idx]
            return self.build_slice_sample(subj_id, int(slice_idx))
        subj_id = self.subjects[idx]
        case = self.load_subject_case(subj_id)
        volumes = case["volumes"]
        seg_vol = case["seg_volume"]
        slice_idx = self._select_slice_index(seg_vol)
        return self.build_slice_sample(subj_id, int(slice_idx))

    def __len__(self) -> int:
        if self.slice_records is not None:
            return len(self.slice_records)
        return len(self.subjects)


class BraTS25DMultimodalPKLDataset(BraTS25DDataset):
    """
    PriorFM wrapper over the converted BraTS multimodal 2.5D pickle dataset.

    This is the preferred BraTS dataset backend for PriorFM:
      - data are read from the existing multimodal base dataset defined by `dataset.pkl`
      - each run fixes a source->target modality combination through config
      - the same data bottom can be reused for arbitrary modality translation tasks
    """

    def __init__(
        self,
        *,
        pickle_path: str,
        split: str = "train",
        source_modalities: Optional[Sequence[str]] = None,
        target_modality: str = "t1ce",
        target_slice_mode: str = "center",
        image_norm: str | dict[str, Any] = "none",
        mask_norm: str | dict[str, Any] = "none",
        norm_scope: str = "global",
        clip_percentiles: Optional[tuple[float, float]] = None,
        norm_eps: float = 1e-6,
        shared_cache_root: Optional[str] = None,
        cache_dtype: str = "float16",
        roi_dilation_iters: int = 3,
        filename_template: str = "{subject_id}_{modality}.nii.gz",
        seg_filename_template: str = "{subject_id}_seg.nii.gz",
    ) -> None:
        Dataset.__init__(self)
        self._validate_runtime_dependencies()

        self.pickle_path = Path(pickle_path).expanduser().resolve()
        if not self.pickle_path.exists():
            raise FileNotFoundError(f"BraTS pickle dataset not found: {self.pickle_path}")

        meta_path = self.pickle_path.with_suffix(".json")
        if not meta_path.exists():
            raise FileNotFoundError(f"BraTS dataset metadata json not found: {meta_path}")
        with meta_path.open("r", encoding="utf-8") as handle:
            self.dataset_meta = json.load(handle)

        self.raw_root = Path(self.dataset_meta["source_raw_root"]).expanduser().resolve()
        self.mode = "valid" if str(split).lower() == "val" else str(split).lower()
        self.filename_template = str(filename_template)
        self.seg_filename_template = str(seg_filename_template)
        self.roi_dilation_iters = int(roi_dilation_iters)

        self.modalities = [str(mod).lower() for mod in self.dataset_meta["modalities"]]
        self.mod_to_id = {mod: idx for idx, mod in enumerate(self.modalities)}
        self.target_modality = str(target_modality).lower()
        if self.target_modality not in self.mod_to_id:
            raise ValueError(
                f"Unsupported target_modality='{target_modality}'. "
                f"Expected one of {self.modalities}."
            )

        if source_modalities is None:
            self.source_mods = [mod for mod in self.modalities if mod != self.target_modality]
        else:
            self.source_mods = [str(mod).lower() for mod in source_modalities]
        if not self.source_mods:
            raise ValueError("source_modalities cannot be empty.")
        if self.target_modality in self.source_mods:
            raise ValueError("target_modality must not also appear in source_modalities.")
        unknown = [mod for mod in self.source_mods if mod not in self.mod_to_id]
        if unknown:
            raise ValueError(f"Unknown source modalities: {unknown}")

        self.backend = BraTSMultimodalSharedPreloadBackend(
            pickle_path=str(self.pickle_path),
            split=self.mode,
            source_modalities=self.source_mods,
            target_modalities=[self.target_modality],
            target_slice_mode=target_slice_mode,
            image_norm=image_norm,
            mask_norm=mask_norm,
            norm_scope=norm_scope,
            clip_percentiles=clip_percentiles,
            norm_eps=norm_eps,
            shared_cache_root=shared_cache_root,
            cache_dtype=cache_dtype,
            roi_dilation_iters=self.roi_dilation_iters,
        )
        self.target_hw = tuple(int(v) for v in self.backend.target_hw)
        self.crop_size = self.target_hw
        self.slice_radius = int(self.backend.slice_radius)
        self.stack_depth = int(self.backend.channels_per_modality_sample)

        self.subjects = self._collect_subjects_for_split()
        self.case_to_indices = {subject_id: [] for subject_id in self.subjects}
        for sample_idx, (case_id, _) in enumerate(self.backend.sample_records):
            self.case_to_indices[case_id].append(sample_idx)

        self._seg_cache_case_id: Optional[str] = None
        self._seg_cache_volume: Optional[np.ndarray] = None

    def _collect_subjects_for_split(self) -> list[str]:
        seen = set()
        ordered = []
        for case_id, _ in self.backend.sample_records:
            if case_id not in seen:
                seen.add(case_id)
                ordered.append(case_id)
        return ordered

    def _resolve_path(self, subj_id: str, modality: str) -> str:
        filename = self.filename_template.format(subject_id=subj_id, modality=modality)
        return str(self.raw_root / subj_id / filename)

    def _resolve_seg_path(self, subj_id: str) -> str:
        filename = self.seg_filename_template.format(subject_id=subj_id)
        return str(self.raw_root / subj_id / filename)

    def _load_subject_affine_header(self, subj_id: str) -> tuple[np.ndarray, Nifti1Header, tuple[int, int, int]]:
        path = self._resolve_path(subj_id, self.target_modality)
        nifti = nib.load(path)
        shape = tuple(int(v) for v in nifti.shape[:3])
        return np.asarray(nifti.affine, dtype=np.float32), nifti.header.copy(), shape

    def _get_case_seg_volume(self, case_id: str) -> np.ndarray:
        if self._seg_cache_case_id == case_id and self._seg_cache_volume is not None:
            return self._seg_cache_volume

        seg_volume = self.backend.load_case_segmentation(case_id)
        self._seg_cache_case_id = case_id
        self._seg_cache_volume = seg_volume
        return seg_volume

    def _split_source_tensor(self, source_tensor: TorchTensor) -> dict[str, TorchTensor]:
        if source_tensor.ndim != 3:
            raise ValueError(
                f"Expected source tensor [C, H, W], got {tuple(source_tensor.shape)}."
            )
        inputs_dict: dict[str, TorchTensor] = {}
        for mod_idx, modality in enumerate(self.source_mods):
            start = mod_idx * self.stack_depth
            end = start + self.stack_depth
            inputs_dict[modality.upper()] = source_tensor[start:end]
        return inputs_dict

    def _build_sample_from_backend(self, sample_idx: int) -> dict[str, object]:
        backend_sample = self.backend[int(sample_idx)]
        case_id = str(backend_sample["case_id"])
        center_idx = int(backend_sample["slice_idx"])
        slice_count = int(len(self.case_to_indices.get(case_id, ())))
        if slice_count <= 1:
            z_relative = 0.5
        else:
            z_relative = float((center_idx + 0.5) / float(slice_count))
        inputs_dict = self._split_source_tensor(backend_sample["masks"])
        target_tensor = backend_sample["images"]
        seg_tensor = backend_sample["seg"].long()
        roi_tensor = backend_sample["roi"].float()
        return {
            "inputs": inputs_dict,
            "avail_mask": torch.ones(len(self.source_mods), dtype=torch.float32),
            "target": target_tensor,
            "target_modality_id": self.mod_to_id[self.target_modality],
            "seg_mask": seg_tensor,
            "roi_mask": roi_tensor,
            "meta": {
                "subject_id": case_id,
                "slice_idx": center_idx,
                "slice_count": slice_count,
                "z_relative": z_relative,
                "source_modalities": list(self.source_mods),
                "target_modality": self.target_modality,
                "mode": self.mode,
                "storage": "shared_preload",
            },
        }

    def load_subject_case(self, subj_id: str) -> dict[str, object]:
        if subj_id not in self.case_to_indices:
            raise KeyError(f"Subject '{subj_id}' not found in split '{self.mode}'.")

        info = self.backend.case_infos[subj_id]
        bbox = (
            (int(info["h"][0]), int(info["h"][1])),
            (int(info["w"][0]), int(info["w"][1])),
            (int(info["d"][0]), int(info["d"][1])),
        )
        affine, header, original_shape = self._load_subject_affine_header(subj_id)
        cropped_modalities = self.backend.load_case_modalities(subj_id)
        volumes = {
            modality: cropped_modalities[self.backend.modality_to_index[modality]].astype(
                np.float32, copy=False
            )
            for modality in [*self.source_mods, self.target_modality]
        }
        seg_volume = self._get_case_seg_volume(subj_id)
        return {
            "subject_id": subj_id,
            "volumes": volumes,
            "seg_volume": seg_volume,
            "affine": affine,
            "header": header,
            "shape": original_shape,
            "bbox": bbox,
            "model_hw": self.target_hw,
            "cropped_shape": tuple(int(v) for v in seg_volume.shape),
        }

    def build_slice_sample(
        self,
        subj_id: str,
        slice_idx: int,
    ) -> dict[str, object]:
        if subj_id not in self.case_to_indices:
            raise KeyError(f"Subject '{subj_id}' not found in split '{self.mode}'.")

        case = self.load_subject_case(subj_id)
        cropped_depth = int(case["cropped_shape"][2])
        if not 0 <= int(slice_idx) < cropped_depth:
            raise IndexError(f"slice_idx must be in [0, {cropped_depth - 1}], got {slice_idx}.")

        sample = self._build_sample_from_backend(self.case_to_indices[subj_id][int(slice_idx)])
        sample["meta"]["bbox"] = case["bbox"]
        sample["meta"]["original_shape"] = case["shape"]
        return sample

    def __getitem__(self, idx: int) -> dict[str, object]:
        return self._build_sample_from_backend(int(idx))

    def __len__(self) -> int:
        return len(self.backend)
