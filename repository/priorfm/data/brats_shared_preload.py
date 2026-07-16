"""BraTS shared-preload backend for PriorFM."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
import random
import time
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import binary_dilation
from torch.utils.data import Dataset

DEFAULT_FILENAME_TEMPLATE = "{subject_id}_{modality}.nii.gz"
DEFAULT_SEG_FILENAME_TEMPLATE = "{subject_id}_seg.nii.gz"


def _split_cases_from_counts(
    case_ids: Sequence[str],
    case_split_counts: Dict[str, int],
    seed: int,
) -> Dict[str, list[str]]:
    shuffled = list(case_ids)
    random.Random(seed).shuffle(shuffled)

    num_train = int(case_split_counts["train"])
    num_valid = int(case_split_counts["valid"])
    num_test = int(case_split_counts["test"])
    if num_train + num_valid + num_test != len(shuffled):
        raise ValueError(
            "Case split counts from dataset.json do not match discovered case count: "
            f"{num_train}+{num_valid}+{num_test} != {len(shuffled)}"
        )

    return {
        "train": shuffled[:num_train],
        "valid": shuffled[num_train : num_train + num_valid],
        "test": shuffled[num_train + num_valid :],
    }


def _read_case_list(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _list_cases(raw_root: Path) -> list[str]:
    case_ids = [path.name for path in raw_root.iterdir() if path.is_dir()]
    case_ids.sort()
    return case_ids


def _load_case_modalities(
    case_dir: Path,
    modalities: Sequence[str],
    *,
    filename_template: str = DEFAULT_FILENAME_TEMPLATE,
) -> np.ndarray:
    volumes = []
    for modality in modalities:
        path = case_dir / str(filename_template).format(subject_id=case_dir.name, modality=modality)
        if not path.exists():
            raise FileNotFoundError(f"Missing modality file: {path}")
        volumes.append(nib.load(str(path)).get_fdata(dtype=np.float32))
    return np.stack(volumes, axis=0)


def _load_case_segmentation(
    case_dir: Path,
    *,
    seg_filename_template: str = DEFAULT_SEG_FILENAME_TEMPLATE,
) -> np.ndarray:
    path = case_dir / str(seg_filename_template).format(subject_id=case_dir.name)
    if not path.exists():
        raise FileNotFoundError(f"Missing segmentation file: {path}")
    return nib.load(str(path)).get_fdata(dtype=np.float32)


def _compute_nonzero_bbox(volumes: np.ndarray) -> Tuple[slice, slice, slice]:
    foreground = np.any(volumes != 0, axis=0)
    if not np.any(foreground):
        _, height, width, depth = volumes.shape
        return slice(0, height), slice(0, width), slice(0, depth)

    coords = np.where(foreground)
    return (
        slice(int(coords[0].min()), int(coords[0].max()) + 1),
        slice(int(coords[1].min()), int(coords[1].max()) + 1),
        slice(int(coords[2].min()), int(coords[2].max()) + 1),
    )


def _normalize_modalities(volumes: np.ndarray) -> np.ndarray:
    out = np.zeros_like(volumes, dtype=np.float32)
    for idx in range(volumes.shape[0]):
        x = volumes[idx]
        fg = x[x > 0]
        if fg.size == 0:
            continue
        lo = float(np.percentile(fg, 0.5))
        hi = float(np.percentile(fg, 99.5))
        if hi <= lo:
            lo = float(fg.min())
            hi = float(fg.max())
        x = np.clip(x, lo, hi)
        if hi > lo:
            x = (x - lo) / (hi - lo)
        else:
            x = np.zeros_like(x, dtype=np.float32)
        out[idx] = x.astype(np.float32, copy=False)
    return out


def _center_pad(array: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    _, height, width = array.shape
    target_h, target_w = target_hw
    if height > target_h or width > target_w:
        raise ValueError(
            f"Target size {target_hw} is smaller than sample slice size {(height, width)}."
        )

    pad_h = target_h - height
    pad_w = target_w - width
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left
    return np.pad(array, ((0, 0), (top, bottom), (left, right)), mode="constant")


def _canonicalize_cache_dtype_name(value: object) -> str:
    if isinstance(value, str) and value.startswith("<class 'numpy.") and value.endswith("'>"):
        value = value[len("<class 'numpy.") : -2]
    return np.dtype(value).name


def _canonicalize_cache_spec(spec: Dict[str, object]) -> Dict[str, object]:
    normalized = dict(spec)
    if "cache_dtype" in normalized:
        normalized["cache_dtype"] = _canonicalize_cache_dtype_name(normalized["cache_dtype"])

    filename_template = str(normalized.get("filename_template", DEFAULT_FILENAME_TEMPLATE))
    if filename_template == DEFAULT_FILENAME_TEMPLATE:
        normalized.pop("filename_template", None)
    else:
        normalized["filename_template"] = filename_template

    seg_filename_template = str(
        normalized.get("seg_filename_template", DEFAULT_SEG_FILENAME_TEMPLATE)
    )
    if seg_filename_template == DEFAULT_SEG_FILENAME_TEMPLATE:
        normalized.pop("seg_filename_template", None)
    else:
        normalized["seg_filename_template"] = seg_filename_template
    return normalized


def _normalize_minmax(
    tensor: torch.Tensor,
    out_range: tuple[float, float] = (0.0, 1.0),
    *,
    scope: str = "global",
    eps: float = 1e-6,
    clip_percentiles: Optional[Tuple[float, float]] = None,
) -> torch.Tensor:
    x = torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
    if scope not in {"global", "sample", "sample_channel"}:
        raise ValueError(f"Invalid scope='{scope}'.")

    reduce_dims = None
    if scope == "sample":
        reduce_dims = tuple(range(1, x.ndim))
    elif scope == "sample_channel":
        reduce_dims = tuple(range(2, x.ndim))

    if clip_percentiles is not None:
        lo, hi = clip_percentiles
        q_lo = torch.quantile(x, lo / 100.0, dim=reduce_dims, keepdim=reduce_dims is not None)
        q_hi = torch.quantile(x, hi / 100.0, dim=reduce_dims, keepdim=reduce_dims is not None)
        x = x.clamp(q_lo, q_hi)

    if reduce_dims is None:
        x_min = x.min()
        x_max = x.max()
    else:
        x_min = torch.amin(x, dim=reduce_dims, keepdim=True)
        x_max = torch.amax(x, dim=reduce_dims, keepdim=True)

    denom = (x_max - x_min).clamp_min(eps)
    y = (x - x_min) / denom
    out_min, out_max = out_range
    return y * (out_max - out_min) + out_min


def _normalize_zscore(
    tensor: torch.Tensor,
    *,
    scope: str = "global",
    eps: float = 1e-6,
    clip_percentiles: Optional[Tuple[float, float]] = None,
) -> torch.Tensor:
    x = torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
    if scope not in {"global", "sample", "sample_channel"}:
        raise ValueError(f"Invalid scope='{scope}'.")

    reduce_dims = None
    if scope == "sample":
        reduce_dims = tuple(range(1, x.ndim))
    elif scope == "sample_channel":
        reduce_dims = tuple(range(2, x.ndim))

    if clip_percentiles is not None:
        lo, hi = clip_percentiles
        q_lo = torch.quantile(x, lo / 100.0, dim=reduce_dims, keepdim=reduce_dims is not None)
        q_hi = torch.quantile(x, hi / 100.0, dim=reduce_dims, keepdim=reduce_dims is not None)
        x = x.clamp(q_lo, q_hi)

    if reduce_dims is None:
        mean = x.mean()
        std = x.std(unbiased=False)
    else:
        mean = x.mean(dim=reduce_dims, keepdim=True)
        std = x.std(dim=reduce_dims, unbiased=False, keepdim=True)
    return (x - mean) / std.clamp_min(eps)


def apply_normalization(
    tensor: torch.Tensor,
    *,
    mode: str = "minmax",
    scope: str = "global",
    clip_percentiles: Optional[Tuple[float, float]] = None,
    out_range: tuple[float, float] = (0.0, 1.0),
    eps: float = 1e-6,
) -> torch.Tensor:
    mode = (mode or "minmax").lower()
    scope = (scope or "global").lower()

    x = torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
    if mode in {"none", "identity", "raw"}:
        return x
    if mode in {"minmax_0_1", "0_1"}:
        return _normalize_minmax(
            x,
            out_range=(0.0, 1.0),
            scope=scope,
            eps=eps,
            clip_percentiles=clip_percentiles,
        )
    if mode in {"minmax_-1_1", "-1_1", "m1_1"}:
        return _normalize_minmax(
            x,
            out_range=(-1.0, 1.0),
            scope=scope,
            eps=eps,
            clip_percentiles=clip_percentiles,
        )
    if mode == "minmax":
        return _normalize_minmax(
            x,
            out_range=out_range,
            scope=scope,
            eps=eps,
            clip_percentiles=clip_percentiles,
        )
    if mode == "zscore":
        return _normalize_zscore(x, scope=scope, eps=eps, clip_percentiles=clip_percentiles)
    if mode == "auto":
        x_min = float(torch.amin(x).item())
        x_max = float(torch.amax(x).item())
        out_min, out_max = out_range
        if x_min >= out_min - 1e-3 and x_max <= out_max + 1e-3:
            return x
        if out_range == (0.0, 1.0) and x_min >= -1.0 - 1e-3 and x_max <= 1.0 + 1e-3:
            return (x + 1.0) / 2.0
        if out_range == (-1.0, 1.0) and x_min >= 0.0 - 1e-3 and x_max <= 1.0 + 1e-3:
            return x * 2.0 - 1.0
        return _normalize_minmax(
            x,
            out_range=out_range,
            scope=scope,
            eps=eps,
            clip_percentiles=clip_percentiles,
        )
    raise ValueError(f"Unknown normalization mode '{mode}'.")


def _resolve_torch_dtype(spec: Union[str, torch.dtype, None]) -> torch.dtype:
    if spec is None:
        return torch.float32
    if isinstance(spec, torch.dtype):
        return spec

    text = str(spec).strip().lower()
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "half": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "uint8": torch.uint8,
        "int16": torch.int16,
    }
    if text not in mapping:
        raise ValueError(
            f"Unsupported cache_dtype='{spec}'. Use one of: float32, float16, bfloat16, uint8, int16."
        )
    return mapping[text]


def _resolve_numpy_dtype(spec: Union[str, np.dtype, torch.dtype, None]) -> np.dtype:
    if spec is None:
        return np.dtype(np.float32)
    if isinstance(spec, np.dtype):
        return spec
    if isinstance(spec, torch.dtype):
        mapping = {
            torch.float32: np.float32,
            torch.float16: np.float16,
            torch.bfloat16: np.float16,
            torch.uint8: np.uint8,
            torch.int16: np.int16,
        }
        if spec not in mapping:
            raise ValueError(f"Unsupported torch dtype for numpy cache: {spec}.")
        return np.dtype(mapping[spec])
    return np.dtype(str(spec))


class BraTSMultimodalSharedPreloadBackend(Dataset):
    """Shared-preload 2.5D BraTS backend backed by memmap arrays."""

    CACHE_VERSION = 3

    def __init__(
        self,
        *,
        pickle_path: str,
        split: str,
        source_modalities: Sequence[str],
        target_modalities: Sequence[str],
        target_slice_mode: str = "center",
        image_norm: Union[str, Dict] = "none",
        mask_norm: Union[str, Dict] = "none",
        norm_scope: str = "global",
        clip_percentiles: Optional[Tuple[float, float]] = None,
        norm_eps: float = 1e-6,
        shared_cache_root: Optional[str] = None,
        cache_dtype: Union[str, torch.dtype, None] = "float16",
        roi_dilation_iters: int = 3,
        filename_template: str = "{subject_id}_{modality}.nii.gz",
        seg_filename_template: str = "{subject_id}_seg.nii.gz",
        build_timeout_seconds: float = 21600.0,
        poll_interval_seconds: float = 2.0,
    ) -> None:
        super().__init__()
        self.pickle_path = Path(pickle_path).expanduser().resolve()
        self.meta_path = self.pickle_path.with_suffix(".json")
        if not self.meta_path.is_file():
            raise FileNotFoundError(f"Missing dataset metadata json next to pickle: {self.meta_path}")

        self.dataset_meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.logger = logging.getLogger(__name__)
        self.raw_root = Path(self.dataset_meta["source_raw_root"]).expanduser().resolve()
        self.all_modalities = [m.lower() for m in self.dataset_meta["modalities"]]
        self.source_modalities = [m.lower() for m in source_modalities]
        self.target_modalities = [m.lower() for m in target_modalities]
        self.target_slice_mode = str(target_slice_mode or "center").lower()
        if self.target_slice_mode not in {"center", "stack"}:
            raise ValueError(
                f"Unsupported target_slice_mode='{self.target_slice_mode}'. Use 'center' or 'stack'."
            )

        missing = [
            modality
            for modality in self.source_modalities + self.target_modalities
            if modality not in self.all_modalities
        ]
        if missing:
            raise ValueError(
                f"Requested modalities {missing} are not present in dataset metadata {self.all_modalities}."
            )

        self.used_modalities = list(dict.fromkeys(self.source_modalities + self.target_modalities))
        self.modality_to_index = {m: i for i, m in enumerate(self.used_modalities)}
        self.split = "valid" if str(split).lower() == "val" else str(split).lower()
        self.slice_radius = int(self.dataset_meta["slice_radius"])
        self.channels_per_modality_sample = int(self.dataset_meta["channels_per_modality_sample"])
        self.target_hw = tuple(int(x) for x in self.dataset_meta["target_hw"])
        self.z_bbox_mode = str(self.dataset_meta.get("z_bbox_mode", "nonzero")).lower()
        if self.z_bbox_mode not in {"nonzero", "full_volume"}:
            raise ValueError(
                f"Unsupported z_bbox_mode='{self.z_bbox_mode}'. Use 'nonzero' or 'full_volume'."
            )
        self.image_norm = image_norm
        self.mask_norm = mask_norm
        self.norm_scope = norm_scope
        self.clip_percentiles = clip_percentiles
        self.norm_eps = float(norm_eps)
        self.roi_dilation_iters = int(roi_dilation_iters)
        self.filename_template = str(filename_template)
        self.seg_filename_template = str(seg_filename_template)
        self.build_timeout_seconds = float(build_timeout_seconds)
        self.poll_interval_seconds = float(poll_interval_seconds)
        self.log_every_cases = int(self.dataset_meta.get("log_every_cases", 25))

        self.cache_torch_dtype = _resolve_torch_dtype(cache_dtype)
        self.cache_numpy_dtype = _resolve_numpy_dtype(self.cache_torch_dtype)

        index_payload = self._load_or_build_index()
        if self.split not in index_payload["splits"]:
            raise ValueError(f"Split '{self.split}' not found in cached index.")
        self.case_infos = index_payload["case_infos"]
        self.sample_records = index_payload["splits"][self.split]

        target_channels = (
            self.channels_per_modality_sample if self.target_slice_mode == "stack" else 1
        )
        self.image_shape = (
            len(self.target_modalities) * target_channels,
            self.target_hw[0],
            self.target_hw[1],
        )
        self.mask_shape = (
            len(self.source_modalities) * self.channels_per_modality_sample,
            self.target_hw[0],
            self.target_hw[1],
        )
        self.seg_shape = (1, self.target_hw[0], self.target_hw[1])
        self.roi_shape = (1, self.target_hw[0], self.target_hw[1])

        self.primary_cache_root = (
            Path(shared_cache_root).expanduser().resolve()
            if shared_cache_root is not None
            else self.pickle_path.with_suffix(".shared_cache")
        )
        self.fallback_cache_root = self.pickle_path.with_suffix(".shared_cache")

        self.cache_dir = self._prepare_shared_cache()
        self.cache_meta = json.loads((self.cache_dir / "meta.json").read_text(encoding="utf-8"))
        self.case_ids = json.loads((self.cache_dir / "case_ids.json").read_text(encoding="utf-8"))

        self.images_memmap = np.load(self.cache_dir / "images.npy", mmap_mode="r")
        self.masks_memmap = np.load(self.cache_dir / "masks.npy", mmap_mode="r")
        self.seg_memmap = np.load(self.cache_dir / "seg.npy", mmap_mode="r")
        self.roi_memmap = np.load(self.cache_dir / "roi.npy", mmap_mode="r")
        self.case_index_memmap = np.load(self.cache_dir / "case_index.npy", mmap_mode="r")
        self.slice_index_memmap = np.load(self.cache_dir / "slice_index.npy", mmap_mode="r")

    def _emit(self, message: str) -> None:
        if self.logger.hasHandlers():
            self.logger.info(message)
        else:
            print(message)

    def _cache_path(self) -> Path:
        return self.meta_path.with_name(self.meta_path.stem + ".lazy_index.pkl")

    def _shared_cache_spec(self) -> Dict[str, object]:
        spec: Dict[str, object] = {
            "version": self.CACHE_VERSION,
            "pickle_path": str(self.pickle_path),
            "split": self.split,
            "image_norm": str(self.image_norm),
            "mask_norm": str(self.mask_norm),
            "norm_scope": str(self.norm_scope),
            "clip_percentiles": self.clip_percentiles,
            "norm_eps": self.norm_eps,
            "source_modalities": list(self.source_modalities),
            "target_modalities": list(self.target_modalities),
            "target_slice_mode": self.target_slice_mode,
            "target_hw": list(self.target_hw),
            "channels_per_modality_sample": self.channels_per_modality_sample,
            "cache_dtype": np.dtype(self.cache_numpy_dtype).name,
            "roi_dilation_iters": self.roi_dilation_iters,
            "seed": int(self.dataset_meta["seed"]),
        }
        if self.filename_template != DEFAULT_FILENAME_TEMPLATE:
            spec["filename_template"] = self.filename_template
        if self.seg_filename_template != DEFAULT_SEG_FILENAME_TEMPLATE:
            spec["seg_filename_template"] = self.seg_filename_template
        if self.z_bbox_mode != "nonzero":
            spec["z_bbox_mode"] = self.z_bbox_mode
        return _canonicalize_cache_spec(spec)

    def _cache_hash(self) -> str:
        payload = json.dumps(self._shared_cache_spec(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]

    def _cache_dir_name(self) -> str:
        return f"{self.split}_{self._cache_hash()}"

    def _cache_meta_matches(self, cache_dir: Path) -> bool:
        meta_path = cache_dir / "meta.json"
        ready_path = cache_dir / "READY"
        required = [
            cache_dir / "images.npy",
            cache_dir / "masks.npy",
            cache_dir / "seg.npy",
            cache_dir / "roi.npy",
            cache_dir / "case_ids.json",
            cache_dir / "case_index.npy",
            cache_dir / "slice_index.npy",
            meta_path,
            ready_path,
        ]
        if not all(path.exists() for path in required):
            return False
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        return (
            _canonicalize_cache_spec(meta.get("spec") or {}) == self._shared_cache_spec()
            and int(meta.get("length", -1)) == len(self.sample_records)
        )

    def _find_existing_cache_dir(self) -> Optional[Path]:
        candidate_roots = [self.primary_cache_root]
        if self.fallback_cache_root != self.primary_cache_root:
            candidate_roots.append(self.fallback_cache_root)

        direct_candidates = [root / self._cache_dir_name() for root in candidate_roots]
        for cache_dir in direct_candidates:
            if self._cache_meta_matches(cache_dir):
                self._emit(f"[BraTSSharedPreload] Reusing shared cache: {cache_dir}")
                return cache_dir

        for root in candidate_roots:
            if not root.exists():
                continue
            for cache_dir in sorted(root.glob(f"{self.split}_*")):
                if cache_dir.is_dir() and self._cache_meta_matches(cache_dir):
                    self._emit(f"[BraTSSharedPreload] Reusing shared cache: {cache_dir}")
                    return cache_dir
        return None

    def _load_or_build_index(self) -> Dict[str, object]:
        cache_path = self._cache_path()
        if cache_path.is_file():
            with cache_path.open("rb") as handle:
                payload = pickle.load(handle)
            meta = payload.get("meta", {})
            if (
                meta.get("source_raw_root") == str(self.raw_root)
                and meta.get("modalities") == list(self.all_modalities)
                and meta.get("seed") == int(self.dataset_meta["seed"])
                and meta.get("case_split_counts") == self.dataset_meta["case_split_counts"]
                and meta.get("explicit_split_files") == self.dataset_meta.get("explicit_split_files")
                and meta.get("z_bbox_mode", "nonzero") == self.z_bbox_mode
            ):
                return payload

        payload = self._build_index_payload()
        with cache_path.open("wb") as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
        return payload

    def _build_index_payload(self) -> Dict[str, object]:
        case_ids = _list_cases(self.raw_root)
        explicit_split_files = self.dataset_meta.get("explicit_split_files") or {}
        if explicit_split_files:
            split_cases = {}
            seen_case_ids = set()
            discovered_case_ids = set(case_ids)
            for split_name in ("train", "valid", "test"):
                split_path_text = explicit_split_files.get(split_name)
                split_path = Path(split_path_text).expanduser().resolve() if split_path_text else None
                split_case_ids = _read_case_list(split_path) if split_path is not None else []
                missing_case_ids = sorted(set(split_case_ids) - discovered_case_ids)
                if missing_case_ids:
                    raise FileNotFoundError(
                        f"Split '{split_name}' references missing case ids under {self.raw_root}: "
                        f"{missing_case_ids[:10]}"
                    )
                overlap = sorted(set(split_case_ids) & seen_case_ids)
                if overlap:
                    raise ValueError(
                        f"Explicit split files contain overlapping case ids in split '{split_name}': "
                        f"{overlap[:10]}"
                    )
                seen_case_ids.update(split_case_ids)
                split_cases[split_name] = split_case_ids
            if seen_case_ids != discovered_case_ids:
                missing_assignment = sorted(discovered_case_ids - seen_case_ids)
                raise ValueError(
                    "Explicit split files do not cover all discovered cases. "
                    f"Missing assignments: {missing_assignment[:10]}"
                )
        else:
            split_cases = _split_cases_from_counts(
                case_ids,
                case_split_counts=self.dataset_meta["case_split_counts"],
                seed=int(self.dataset_meta["seed"]),
            )

        case_infos: Dict[str, Dict[str, Tuple[int, int]]] = {}
        split_records: Dict[str, list[Tuple[str, int]]] = {"train": [], "valid": [], "test": []}

        for split_name, split_case_ids in split_cases.items():
            for case_id in split_case_ids:
                case_dir = self.raw_root / case_id
                modalities = _load_case_modalities(
                    case_dir,
                    self.used_modalities,
                    filename_template=self.filename_template,
                )
                bbox = _compute_nonzero_bbox(modalities)
                z_slice = bbox[2]
                if self.z_bbox_mode == "full_volume":
                    z_slice = slice(0, int(modalities.shape[-1]))
                depth = int(z_slice.stop - z_slice.start)
                case_infos[case_id] = {
                    "h": (int(bbox[0].start), int(bbox[0].stop)),
                    "w": (int(bbox[1].start), int(bbox[1].stop)),
                    "d": (int(z_slice.start), int(z_slice.stop)),
                }
                split_records[split_name].extend((case_id, z) for z in range(depth))

        meta_payload: Dict[str, object] = {
            "source_raw_root": str(self.raw_root),
            "modalities": list(self.all_modalities),
            "seed": int(self.dataset_meta["seed"]),
            "case_split_counts": dict(self.dataset_meta["case_split_counts"]),
            "explicit_split_files": explicit_split_files,
        }
        if self.z_bbox_mode != "nonzero":
            meta_payload["z_bbox_mode"] = self.z_bbox_mode
        return {
            "meta": meta_payload,
            "case_infos": case_infos,
            "splits": split_records,
        }

    def _lock_path(self, cache_dir: Path) -> Path:
        return cache_dir / "BUILDING.lock"

    def _prepare_shared_cache(self) -> Path:
        existing_cache_dir = self._find_existing_cache_dir()
        if existing_cache_dir is not None:
            return existing_cache_dir

        cache_root = self.primary_cache_root
        cache_root.mkdir(parents=True, exist_ok=True)
        cache_dir = cache_root / self._cache_dir_name()
        cache_dir.mkdir(parents=True, exist_ok=True)

        if self._cache_meta_matches(cache_dir):
            return cache_dir

        lock_path = self._lock_path(cache_dir)
        acquired_lock = False
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            acquired_lock = True
        except FileExistsError:
            acquired_lock = False

        if acquired_lock:
            try:
                self._emit(
                    f"[BraTSSharedPreload] Building shared cache for split='{self.split}' at {cache_dir}"
                )
                self._build_shared_cache(cache_dir)
            finally:
                if lock_path.exists():
                    lock_path.unlink()
            return cache_dir

        self._emit(
            f"[BraTSSharedPreload] Waiting for shared cache READY for split='{self.split}' at {cache_dir}"
        )
        start_time = time.monotonic()
        while time.monotonic() - start_time < self.build_timeout_seconds:
            if self._cache_meta_matches(cache_dir):
                self._emit(f"[BraTSSharedPreload] Shared cache READY: {cache_dir}")
                return cache_dir
            time.sleep(self.poll_interval_seconds)
        raise TimeoutError(f"Timed out waiting for shared cache READY in {cache_dir}.")

    def _load_preprocessed_case_modalities(self, case_id: str) -> np.ndarray:
        case_dir = self.raw_root / case_id
        modalities = _load_case_modalities(
            case_dir,
            self.used_modalities,
            filename_template=self.filename_template,
        )
        info = self.case_infos[case_id]
        bbox = (
            slice(info["h"][0], info["h"][1]),
            slice(info["w"][0], info["w"][1]),
            slice(info["d"][0], info["d"][1]),
        )
        modalities = modalities[(slice(None),) + bbox]
        return _normalize_modalities(modalities)

    def load_case_modalities(self, case_id: str) -> np.ndarray:
        return self._load_preprocessed_case_modalities(case_id)

    def _load_preprocessed_case_segmentation(self, case_id: str) -> np.ndarray:
        case_dir = self.raw_root / case_id
        seg = _load_case_segmentation(
            case_dir,
            seg_filename_template=self.seg_filename_template,
        )
        info = self.case_infos[case_id]
        bbox = (
            slice(info["h"][0], info["h"][1]),
            slice(info["w"][0], info["w"][1]),
            slice(info["d"][0], info["d"][1]),
        )
        return seg[bbox].astype(np.float32, copy=False)

    def load_case_segmentation(self, case_id: str) -> np.ndarray:
        return self._load_preprocessed_case_segmentation(case_id)

    def _build_target_array(self, modalities: np.ndarray, center_idx: int) -> np.ndarray:
        depth = modalities.shape[-1]
        target_channels = []
        for modality_name in self.target_modalities:
            modality = modalities[self.modality_to_index[modality_name]]
            if self.target_slice_mode == "stack":
                channels = []
                for offset in range(-self.slice_radius, self.slice_radius + 1):
                    z = min(max(center_idx + offset, 0), depth - 1)
                    channels.append(modality[:, :, z])
                target_channels.append(np.stack(channels, axis=0))
            else:
                target_channels.append(modality[:, :, center_idx][None, ...])
        image = np.concatenate(target_channels, axis=0).astype(np.float32, copy=False)
        return _center_pad(image, self.target_hw)

    def _build_source_array(self, modalities: np.ndarray, center_idx: int) -> np.ndarray:
        depth = modalities.shape[-1]
        source_channels = []
        for modality_name in self.source_modalities:
            modality = modalities[self.modality_to_index[modality_name]]
            for offset in range(-self.slice_radius, self.slice_radius + 1):
                z = min(max(center_idx + offset, 0), depth - 1)
                source_channels.append(modality[:, :, z])
        mask = np.stack(source_channels, axis=0).astype(np.float32, copy=False)
        return _center_pad(mask, self.target_hw)

    def _build_roi_array(self, seg_slice: np.ndarray) -> np.ndarray:
        roi = (seg_slice > 0).astype(np.uint8, copy=False)
        if roi.sum() > 0 and self.roi_dilation_iters > 0:
            roi = binary_dilation(roi, iterations=self.roi_dilation_iters).astype(np.uint8, copy=False)
        return roi

    def _write_shared_cache_arrays(self, cache_dir: Path) -> None:
        length = len(self.sample_records)
        images_mm = np.lib.format.open_memmap(
            cache_dir / "images.npy",
            mode="w+",
            dtype=self.cache_numpy_dtype,
            shape=(length,) + self.image_shape,
        )
        masks_mm = np.lib.format.open_memmap(
            cache_dir / "masks.npy",
            mode="w+",
            dtype=self.cache_numpy_dtype,
            shape=(length,) + self.mask_shape,
        )
        seg_mm = np.lib.format.open_memmap(
            cache_dir / "seg.npy",
            mode="w+",
            dtype=np.uint8,
            shape=(length,) + self.seg_shape,
        )
        roi_mm = np.lib.format.open_memmap(
            cache_dir / "roi.npy",
            mode="w+",
            dtype=np.uint8,
            shape=(length,) + self.roi_shape,
        )
        case_index_mm = np.lib.format.open_memmap(
            cache_dir / "case_index.npy",
            mode="w+",
            dtype=np.int32,
            shape=(length,),
        )
        slice_index_mm = np.lib.format.open_memmap(
            cache_dir / "slice_index.npy",
            mode="w+",
            dtype=np.int32,
            shape=(length,),
        )

        case_ids: list[str] = []
        case_id_to_index: dict[str, int] = {}
        current_case_id: Optional[str] = None
        current_modalities: Optional[np.ndarray] = None
        current_segmentation: Optional[np.ndarray] = None
        seen_cases = 0
        total_cases = len({case_id for case_id, _ in self.sample_records})

        for sample_idx, (case_id, center_idx) in enumerate(self.sample_records):
            if case_id != current_case_id:
                current_case_id = case_id
                current_modalities = self._load_preprocessed_case_modalities(case_id)
                current_segmentation = self._load_preprocessed_case_segmentation(case_id)
                if case_id not in case_id_to_index:
                    case_id_to_index[case_id] = len(case_ids)
                    case_ids.append(case_id)
                seen_cases += 1
                if self.log_every_cases > 0 and (
                    seen_cases == 1
                    or seen_cases % self.log_every_cases == 0
                    or seen_cases == total_cases
                ):
                    self._emit(
                        "[BraTSSharedPreload] "
                        f"split='{self.split}' cached {seen_cases}/{total_cases} cases "
                        f"({sample_idx + 1}/{len(self.sample_records)} samples)"
                    )

            assert current_modalities is not None
            assert current_segmentation is not None

            z_index = int(center_idx)
            images_mm[sample_idx] = self._build_target_array(current_modalities, z_index).astype(
                self.cache_numpy_dtype,
                copy=False,
            )
            masks_mm[sample_idx] = self._build_source_array(current_modalities, z_index).astype(
                self.cache_numpy_dtype,
                copy=False,
            )

            seg_slice = current_segmentation[:, :, z_index].astype(np.uint8, copy=False)
            seg_padded = _center_pad(seg_slice[None, ...], self.target_hw)
            roi_padded = _center_pad(self._build_roi_array(seg_slice)[None, ...], self.target_hw)
            seg_mm[sample_idx] = seg_padded
            roi_mm[sample_idx] = roi_padded
            case_index_mm[sample_idx] = case_id_to_index[case_id]
            slice_index_mm[sample_idx] = z_index

        images_mm.flush()
        masks_mm.flush()
        seg_mm.flush()
        roi_mm.flush()
        case_index_mm.flush()
        slice_index_mm.flush()
        (cache_dir / "case_ids.json").write_text(json.dumps(case_ids, ensure_ascii=False), encoding="utf-8")

    def _build_shared_cache(self, cache_dir: Path) -> None:
        ready_path = cache_dir / "READY"
        if ready_path.exists():
            ready_path.unlink()

        self._write_shared_cache_arrays(cache_dir)
        meta = {
            "spec": self._shared_cache_spec(),
            "length": len(self.sample_records),
            "has_masks": True,
            "has_seg": True,
            "has_roi": True,
        }
        (cache_dir / "meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        ready_path.write_text("ready\n", encoding="utf-8")

    def _normalize_output(self, tensor: torch.Tensor, spec: Union[str, Dict]) -> torch.Tensor:
        if isinstance(spec, dict):
            mode = str(spec.get("mode", "none"))
            scope = str(spec.get("scope", self.norm_scope))
            clip = spec.get("clip_percentiles", self.clip_percentiles)
            out_range = tuple(spec.get("range", (0.0, 1.0)))
            eps = float(spec.get("eps", self.norm_eps))
        else:
            mode = str(spec)
            scope = self.norm_scope
            clip = self.clip_percentiles
            out_range = (0.0, 1.0)
            eps = self.norm_eps

        return apply_normalization(
            tensor,
            mode=mode,
            scope=scope,
            clip_percentiles=clip,
            out_range=out_range,
            eps=eps,
        )

    def __len__(self) -> int:
        return int(self.images_memmap.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, object]:
        image = torch.from_numpy(np.array(self.images_memmap[idx], copy=True))
        masks = torch.from_numpy(np.array(self.masks_memmap[idx], copy=True))
        seg = torch.from_numpy(np.array(self.seg_memmap[idx], copy=True))
        roi = torch.from_numpy(np.array(self.roi_memmap[idx], copy=True))
        case_id = self.case_ids[int(self.case_index_memmap[idx])]
        slice_idx = int(self.slice_index_memmap[idx])

        return {
            "images": self._normalize_output(image, self.image_norm),
            "masks": self._normalize_output(masks, self.mask_norm),
            "seg": seg,
            "roi": roi,
            "case_id": case_id,
            "slice_idx": slice_idx,
        }
