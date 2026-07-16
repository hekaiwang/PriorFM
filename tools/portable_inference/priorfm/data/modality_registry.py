"""Global modality registry for PriorFM unified multitask training."""

from __future__ import annotations


class ModalityRegistry:
    """
    Global semantic slots shared by configs, datasets, and modality-conditioned modules.

    Important:
      - the ordering is append-only
      - the first slots preserve the historical ids already baked into old checkpoints
      - aliases resolve dataset-specific names onto the same semantic slot
    """

    GLOBAL_MODALITIES = (
        "t1",
        "t2",
        "flair",
        "t1ce",
        "dwi",
        "t1dualin",
        "t1dualout",
        "t2spair",
        "dwi_b0",
        "dwi_b1000",
        "dwi_b2000",
        "dwi_b3000",
        "ct",
        "pet",
    )

    ALIASES = {
        "t1in": "t1dualin",
        "t1out": "t1dualout",
    }

    MOD_TO_ID = {modality: idx for idx, modality in enumerate(GLOBAL_MODALITIES)}
    NUM_MODALITIES = len(GLOBAL_MODALITIES)

    @classmethod
    def normalize_name(cls, modality_name: str) -> str:
        return str(modality_name).replace("-", "").replace("_", "").upper()

    @classmethod
    def _normalized_to_canonical(cls) -> dict[str, str]:
        mapping = {
            cls.normalize_name(modality): modality
            for modality in cls.GLOBAL_MODALITIES
        }
        for alias, canonical in cls.ALIASES.items():
            mapping[cls.normalize_name(alias)] = canonical
        return mapping

    @classmethod
    def canonical_name(cls, modality_name: str) -> str:
        normalized = cls.normalize_name(modality_name)
        canonical = cls._normalized_to_canonical().get(normalized)
        if canonical is None:
            raise ValueError(f"Modality '{modality_name}' is not registered in the global registry.")
        return canonical

    @classmethod
    def get_id(cls, modality_name: str) -> int:
        return int(cls.MOD_TO_ID[cls.canonical_name(modality_name)])

    @classmethod
    def build_mapping(
        cls,
        *,
        include_aliases: bool = True,
        normalized: bool = True,
    ) -> dict[str, int]:
        mapping: dict[str, int] = {}
        for modality in cls.GLOBAL_MODALITIES:
            key = cls.normalize_name(modality) if normalized else modality
            mapping[key] = cls.MOD_TO_ID[modality]
        if include_aliases:
            for alias, canonical in cls.ALIASES.items():
                key = cls.normalize_name(alias) if normalized else alias
                mapping[key] = cls.MOD_TO_ID[canonical]
        return mapping
