from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
from torch.utils.data import Dataset

from source.dataset import DEFAULT_AUGMENTATION
from source.dataset.augmentation import PADDING_LABEL, sample_affine, sample_basic
from source.dataset.storage_backend import CaseReader, validated_cases


class _CaseDataset(Dataset):
    """Read aligned pairs from the processed B2ND dataset."""

    def __init__(
        self,
        root: str | Path,
        names: Sequence[str],
        *,
        num_classes: int,
        in_channels: int,
        training: bool,
    ) -> None:
        """
        Args:
            root (str | Path): Processed dataset root.
            names (Sequence[str]): Validated case identifiers in iteration order.
            num_classes (int): Number of classes including background.
            in_channels (int): Expected image channel count.
            training (bool): Require foreground-index sidecars for patch sampling.
        """
        self.num_classes = num_classes
        self.cases = validated_cases(
            Path(root),
            names,
            num_classes=num_classes,
            in_channels=in_channels,
            training=training,
        )
        self.reader = CaseReader()

    def __len__(self) -> int:
        """
        Returns:
            int: Number of selected cases.
        """
        return len(self.cases)

    def _tensors(
        self, volume: np.ndarray, label: np.ndarray, *, one_hot: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            volume (np.ndarray): Validated float32 channel-last image.
            label (np.ndarray): Aligned uint8 class map.
            one_hot (bool): Expand the labels into float32 class channels.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Contiguous CPU image (C, X, Y, Z) and float32 one-hot or int64 target.
        """
        if not np.isfinite(volume).all():
            raise ValueError("Volume contains NaN or infinite values")
        image = np.ascontiguousarray(np.moveaxis(volume, -1, 0))
        if one_hot:
            target = np.zeros((self.num_classes, *label.shape), dtype=np.float32)
            np.put_along_axis(target, label[None], 1, axis=0)
        else:
            target = np.ascontiguousarray(label, dtype=np.int64)
        return torch.from_numpy(image), torch.from_numpy(target)

    def close(self) -> None:
        """Release this process's cached arrays."""
        self.reader.close()


class TrainingCrop(NamedTuple):
    """Unaugmented XYZC image, uint8 XYZ map and worker-sampled parameters for CUDA."""

    image: torch.Tensor
    label: torch.Tensor
    spatial: torch.Tensor
    intensity: torch.Tensor
    name: str


class ExtensiveCrop(NamedTuple):
    """XYZC crop with optional context and an output-to-input matrix for CUDA resampling."""

    image: torch.Tensor
    label: torch.Tensor
    affine: np.ndarray | None
    seed: int
    name: str


class TrainingDataset(_CaseDataset):
    """Sample one unaugmented training patch and its transform parameters per case."""

    def __init__(
        self,
        root: str | Path,
        names: Sequence[str],
        *,
        num_classes: int,
        in_channels: int,
        crop_size: tuple[int, int, int],
        augmentation: str = DEFAULT_AUGMENTATION,
    ) -> None:
        """
        Args:
            root (str | Path): Processed dataset root.
            names (Sequence[str]): Training cases in sampling order.
            num_classes (int): Number of classes including background.
            in_channels (int): Number of image channels.
            crop_size (tuple[int, int, int]): Final patch extents in stored spatial-axis order.
            augmentation (str): GPU transform sequence, either "basic" or "extensive".
        """
        if augmentation not in ("basic", "extensive"):
            raise ValueError("augmentation must be basic or extensive")
        super().__init__(
            root, names, num_classes=num_classes, in_channels=in_channels, training=True
        )
        self.crop_size = crop_size
        self.augmentation = augmentation

    def __getitem__(self, index: int) -> TrainingCrop | ExtensiveCrop:
        """
        Args:
            index (int): Position in the training membership.

        Returns:
            TrainingCrop | ExtensiveCrop: Raw image, compact label, worker-sampled parameters and case ID.
        """
        case = self.cases[index]
        extensive = self.augmentation == "extensive"
        affine, margin = (
            sample_affine(self.crop_size) if extensive else (None, (0, 0, 0))
        )
        volume, label = self.reader.read_patch(
            case,
            self.crop_size,
            margin=margin,
            label_padding=PADDING_LABEL if affine is not None else 0,
        )
        if not np.isfinite(volume).all():
            raise ValueError("Volume contains NaN or infinite values")
        image = torch.from_numpy(volume)
        target = torch.from_numpy(label)
        if extensive:
            seed = int(np.random.randint(2**32))
            return ExtensiveCrop(image, target, affine, seed, case.name)

        plane, angle, flips, shifts, scales = sample_basic(volume.shape[-1])
        return TrainingCrop(
            image,
            target,
            torch.tensor((plane, angle, flips), dtype=torch.int32),
            torch.from_numpy(np.stack((shifts, scales)).astype(np.float32)),
            case.name,
        )


class EvaluationDataset(_CaseDataset):
    """Read complete labeled volumes and physical metadata for validation or testing."""

    def __init__(
        self,
        root: str | Path,
        names: Sequence[str],
        *,
        num_classes: int,
        in_channels: int,
        one_hot_targets: bool,
        metadata_by_name: Mapping[str, Mapping[str, Any]],
    ) -> None:
        """
        Args:
            root (str | Path): Processed dataset root.
            names (Sequence[str]): Evaluation cases in iteration order.
            num_classes (int): Number of classes including background.
            in_channels (int): Number of image channels.
            one_hot_targets (bool): Return float32 one-hot targets when true, or int64 class maps otherwise.
            metadata_by_name (Mapping[str, Mapping[str, Any]]): Validated physical metadata for the selected cases.
        """
        super().__init__(
            root,
            names,
            num_classes=num_classes,
            in_channels=in_channels,
            training=False,
        )
        self._one_hot = one_hot_targets
        self._metadata = {name: dict(metadata_by_name[name]) for name in names}

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, str, dict[str, Any]]:
        """
        Args:
            index (int): Position in the evaluation membership.

        Returns:
            tuple[torch.Tensor, torch.Tensor, str, dict[str, Any]]: Native-shape image and target, case identifier and metadata.
        """
        case = self.cases[index]
        volume, label = self.reader.read_volume(case)
        image, target = self._tensors(volume, label, one_hot=self._one_hot)
        return image, target, case.name, dict(self._metadata[case.name])
