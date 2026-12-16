import math
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class DatasetRuntimeContract:
    """
    Dataset geometry and loader settings used during training and evaluation.

    Args:
        dataset_name (str): Canonical directory and CLI name.
        num_classes (int): Number of segmentation classes, including background.
        channel_names (tuple[str, ...]): Image channels in stored order.
        canonical_spacing (tuple[float, float, float]): Default voxel spacing in millimeters, in stored spatial-axis order.
        training_crop (tuple[int, int, int]): Default training patch in stored spatial-axis order.
        categorical_evaluation_targets (bool): Return int64 maps for evaluation when true, or float32 one-hot targets otherwise.
        evaluation_num_workers (int): Number of validation or test workers.
        evaluation_pin_memory (bool | None): Pin evaluation batches when true. None uses CUDA availability.
    """

    dataset_name: str
    num_classes: int
    channel_names: tuple[str, ...]
    canonical_spacing: tuple[float, float, float]
    training_crop: tuple[int, int, int]
    categorical_evaluation_targets: bool = True
    evaluation_num_workers: int = 2
    evaluation_pin_memory: bool | None = False

    @property
    def in_channels(self) -> int:
        """
        Returns:
            int: Number of input image channels.
        """
        return len(self.channel_names)


def voxel_spacing(value: object, *, case_id: str) -> tuple[float, float, float]:
    """
    Args:
        value (object): Three voxel spacings from processed case metadata, in stored spatial-axis order.
        case_id (str): Case identifier reported for invalid metadata.

    Returns:
        tuple[float, float, float]: Finite, positive voxel spacings in millimeters.
    """
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 3
        or any(
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            or v <= 0
            for v in value
        )
    ):
        raise ValueError(
            f"Spacing for {case_id!r} must contain three finite positive numbers"
        )
    return float(value[0]), float(value[1]), float(value[2])


def _alias_token(name: str) -> str:
    """
    Args:
        name (str): Dataset directory, configuration key, or logical name.

    Returns:
        str: Case-folded alphanumeric dataset identifier.
    """
    return "".join(character for character in name.casefold() if character.isalnum())


DATASET_CONTRACTS = MappingProxyType(
    {
        _alias_token(contract.dataset_name): contract
        for contract in (
            DatasetRuntimeContract(
                dataset_name="BraTS-2025-GLI",
                num_classes=5,
                channel_names=("FLAIR", "T1ce", "T1", "T2"),
                canonical_spacing=(1.0, 1.0, 1.0),
                training_crop=(128, 128, 128),
                categorical_evaluation_targets=False,
                evaluation_pin_memory=None,
            ),
            DatasetRuntimeContract(
                dataset_name="AMOS-2022",
                num_classes=16,
                channel_names=("either_CT_or_MR",),
                canonical_spacing=(2.0, 0.712890625, 0.712890625),
                training_crop=(64, 160, 192),
                evaluation_num_workers=1,
            ),
            DatasetRuntimeContract(
                dataset_name="MAMA-MIA",
                num_classes=2,
                channel_names=("first_post_contrast_T1",),
                canonical_spacing=(2.0, 0.7, 0.7),
                training_crop=(64, 160, 192),
            ),
            DatasetRuntimeContract(
                dataset_name="KiTS-2023",
                num_classes=4,
                channel_names=("contrast_enhanced_CT",),
                canonical_spacing=(1.0, 0.78125, 0.78125),
                training_crop=(128, 128, 128),
            ),
            DatasetRuntimeContract(
                dataset_name="LiTS",
                num_classes=3,
                channel_names=("contrast_enhanced_CT",),
                canonical_spacing=(1.0, 0.767578125, 0.767578125),
                training_crop=(128, 128, 128),
            ),
        )
    }
)


def get_dataset_contract(dataset: str) -> DatasetRuntimeContract:
    """
    Look up the runtime settings for a dataset.

    Args:
        dataset (str): Dataset identifier. Case and punctuation are ignored.

    Returns:
        DatasetRuntimeContract: Settings for the matching dataset.

    Raises:
        ValueError: If the identifier does not match a registered dataset.
    """
    try:
        return DATASET_CONTRACTS[_alias_token(dataset)]
    except KeyError as exc:
        choices = ", ".join(row.dataset_name for row in DATASET_CONTRACTS.values())
        raise ValueError(
            f"Unknown dataset {dataset!r}; expected one of: {choices}"
        ) from exc
