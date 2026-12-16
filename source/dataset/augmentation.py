"""Sample small transform parameters in the loader. All voxel transforms run on CUDA."""

import math
import random

import numpy as np


ROTATION_PLANES = ((0, 1), (1, 2), (0, 2))
MAX_ANGLE = 10
# Preserve nnU-Net's -1 padding class in Flumina's uint8 maps until GPU resampling.
PADDING_LABEL = 255


def sample_basic(channels: int) -> tuple[int, int, int, np.ndarray, np.ndarray]:
    """
    Preserve the original order of the Python and NumPy draws.

    Args:
        channels (int): Number of input image channels.

    Returns:
        tuple: Plane index, signed angle in degrees, flip bits, per-channel shifts and scales.
    """
    plane = random.randint(0, len(ROTATION_PLANES) - 1)
    angle = random.randint(-MAX_ANGLE, MAX_ANGLE)
    flips = random.randint(0, 7)
    shifts = np.random.uniform(-0.1, 0.1, size=channels)
    scales = np.random.uniform(0.9, 1.1, size=channels)
    return plane, angle, flips, shifts, scales


def use_dummy_2d(crop: tuple[int, int, int]) -> bool:
    """Follow nnU-Net's strict anisotropy threshold for slice-wise spatial transforms."""
    return max(crop) > 3 * crop[0]


def sample_affine(
    crop: tuple[int, int, int],
) -> tuple[np.ndarray | None, tuple[int, int, int]]:
    """
    Sample nnU-Net's independent rotation and isotropic scaling events.

    Args:
        crop (tuple[int, int, int]): Final XYZ training shape used for foreground and background sampling.

    Returns:
        tuple: Output-to-input matrix in voxel coordinates, or None for identity, and extra context on each side.
    """
    rotate = np.random.random() < 0.2
    scale = np.random.random() < 0.2
    if not (rotate or scale):
        return None, (0, 0, 0)

    if use_dummy_2d(crop):
        angle = np.random.uniform(-math.pi, math.pi) if rotate else 0.0
        c, s = math.cos(angle), math.sin(angle)
        matrix = np.array([[c, -s], [s, c]])
    else:
        angles = (
            np.random.uniform(-math.pi / 6, math.pi / 6, 3) if rotate else np.zeros(3)
        )
        cx, cy, cz = np.cos(angles)
        sx, sy, sz = np.sin(angles)
        rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        matrix = rz @ ry @ rx
    if scale:
        matrix *= np.random.uniform(0.7, 1.4)

    # Bound the transformed corner coordinates, keeping the sampled center fixed.
    dim = len(matrix)
    radius = (np.array(crop[-dim:]) - 1) / 2
    extra = np.maximum(0, np.ceil(np.abs(matrix) @ radius - radius))
    depth = int(extra[0]) if dim == 3 else 0
    return matrix, (depth, int(extra[-2]), int(extra[-1]))
