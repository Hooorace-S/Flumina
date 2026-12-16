from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import platform
from typing import Any, Mapping, Sequence

import torch


CONFIG_ENV = "FLUMINA_FA4_TUNING_FILE"


def shape_key(shape: Sequence[int], dtype: str = "bfloat16") -> str:
    """
    Normalize a positive BF16 attention shape into a tuning lookup key.

    Args:
        shape (Sequence[int]): Query dimensions in (B, H, N, D) order.
        dtype (str): BF16 dtype name, optionally prefixed with torch.

    Returns:
        str: BF16 shape key with dimensions separated by x.
    """
    if len(shape) != 4 or any(type(value) is not int or value <= 0 for value in shape):
        raise ValueError("FA4 tuning requires a positive BHND shape")
    if dtype.removeprefix("torch.") != "bfloat16":
        raise ValueError("The FA4 tuning experiment requires BF16")
    return "bfloat16:" + "x".join(map(str, shape))


def validate_options(options: Mapping[str, Any]) -> dict[str, Any]:
    """
    Validate a supported FA4 configuration and normalize its tile dimensions.

    Args:
        options (Mapping[str, Any]): Public-default or private-forward kernel options.

    Returns:
        dict[str, Any]: Copied options with nonempty tile dimensions normalized to a list.
    """
    normalized = dict(options)
    match normalized.get("implementation"), normalized.get("input_layout"):
        case "public_default", "native" if len(normalized) == 2:
            return normalized
        case "public_default", _:
            raise ValueError("Invalid public default FA4 configuration")
        case "private_fwd", "bnhd_contiguous":
            if normalized.keys() != {
                "implementation",
                "input_layout",
                "tile_mn",
                "num_splits",
            }:
                raise ValueError("Unexpected FA4 tuning options")
        case _:
            raise ValueError("Unknown tuned FA4 implementation/layout")
    tile = normalized["tile_mn"]
    if tile is not None:
        if (
            not isinstance(tile, (list, tuple))
            or len(tile) != 2
            or any(type(value) is not int or value <= 0 for value in tile)
        ):
            raise ValueError("tile_mn must contain two positive integers")
        if tile[0] % 64 or tile[1] % 16:
            raise ValueError("SM120 FA4 tiles require M divisible by 64 and N by 16")
        normalized["tile_mn"] = list(tile)
    if normalized["num_splits"] != 1:
        raise ValueError("SM120 forward only supports num_splits=1")
    return normalized


@lru_cache(maxsize=4)
def environment_fingerprint(device: str) -> dict[str, Any]:
    """
    Identify the hardware, installed dependencies, and architecture settings.

    Args:
        device (str): CUDA device used for the tuning experiment.

    Returns:
        dict[str, Any]: Hardware details, package versions, and relevant environment variables.
    """
    requested = torch.device(device)
    properties = torch.cuda.get_device_properties(requested)
    return {
        "gpu_name": properties.name,
        "gpu_uuid": str(getattr(properties, "uuid", "unavailable")),
        "compute_capability": [properties.major, properties.minor],
        "multiprocessor_count": properties.multi_processor_count,
        "total_memory": properties.total_memory,
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "torch_cuda_version": torch.version.cuda,
        "packages": {
            name: metadata.version(name)
            for name in (
                "flash-attn-4",
                "nvidia-cutlass-dsl",
                "apache-tvm-ffi",
                "quack-kernels",
            )
        },
        "architecture_environment": {
            name: os.environ.get(name)
            for name in (
                "CUTE_DSL_ARCH",
                "FLASH_ATTENTION_ARCH",
                "FLASH_ATTENTION_NUM_SMS",
                "CUTE_DSL_PTXAS_PATH",
            )
        },
    }


@lru_cache(maxsize=1)
def _load_configuration(
    path: str,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], str]:
    """
    Load completed tuning choices backed by successful comparative measurements.

    Args:
        path (str): Path to the JSON tuning result.

    Returns:
        tuple[dict[str, Any], dict[str, dict[str, Any]], str]: Parsed document, per-shape options, and SHA-256 file digest.

    Raises:
        RuntimeError: If the file has incomplete measurements, duplicate shapes, or no supported choices.
    """
    raw = Path(path).read_bytes()
    document = json.loads(raw)
    if document.get("status") != "complete":
        raise RuntimeError("FA4 tuning file must be a complete tuning result")
    choices = {}
    for row in document["shapes"]:
        key = shape_key(row["shape"], row.get("dtype", "bfloat16"))
        if key in choices or row.get("status") != "complete":
            raise RuntimeError(f"Duplicate or incomplete FA4 tuning shape: {key}")
        options = validate_options(row["best_options"])
        trials = row["trials"]
        if len(trials) < 2 or not any(
            trial.get("status") == "passed" and trial.get("options") == options
            for trial in trials
        ):
            raise RuntimeError(f"FA4 choice lacks completed comparative trials: {key}")
        choices[key] = options
    if not choices:
        raise RuntimeError("FA4 tuning configuration is empty")
    return document, choices, sha256(raw).hexdigest()


@lru_cache(maxsize=4)
def _resolved_configuration_path(path: str) -> str:
    # Cache path resolution during preflight to avoid filesystem syscalls in every compiled attention operation.
    """
    Resolve and cache the immutable tuning file path.

    Args:
        path (str): Configured tuning file path.

    Returns:
        str: Absolute path with symbolic links resolved.
    """
    return str(Path(path).resolve())


@lru_cache(maxsize=4)
def _verified_configuration(path: str, device: str) -> dict[str, dict[str, Any]]:
    """
    Match the device and software environment before using the measured tuning choices.

    Args:
        path (str): Resolved tuning result path.
        device (str): CUDA device on which the choices will run.

    Returns:
        dict[str, dict[str, Any]]: Verified options indexed by BF16 attention shape.

    Raises:
        RuntimeError: If the measured environment differs from the current environment.
    """
    document, choices, _ = _load_configuration(path)
    measured = document["environment_fingerprint"]
    if not isinstance(measured, dict):
        raise RuntimeError("FA4 tuning environment_fingerprint must be a JSON object")
    # Older tuning files also recorded hashes of the adapter and kernel sources.
    measured = measured.copy()
    measured.pop("source_sha256", None)
    actual = environment_fingerprint(device)
    if measured != actual:
        differences = measured.keys() ^ actual.keys()
        differences.update(
            key
            for key in measured.keys() & actual.keys()
            if measured[key] != actual[key]
        )
        raise RuntimeError(
            "FA4 tuning environment/source mismatch: " + ", ".join(sorted(differences))
        )
    return choices


def selected_options(shape: Sequence[int], device: str) -> dict[str, Any] | None:
    """
    Select the measured configuration for the requested attention shape.

    Args:
        shape (Sequence[int]): Query dimensions in (B, H, N, D) order.
        device (str): CUDA device on which attention will run.

    Returns:
        dict[str, Any] | None: Measured options, or None when tuning is disabled.
    """
    path = os.environ.get(CONFIG_ENV)
    if not path:
        return None
    choices = _verified_configuration(_resolved_configuration_path(path), device)
    key = shape_key(shape)
    options = choices.get(key)
    if options is None:
        raise RuntimeError(
            f"FA4 tuning has no measured configuration for {key}; run the tuner first"
        )
    return options


def tuning_metadata(device: str | None = None) -> dict[str, Any]:
    """
    Describe optional measured tuning choices and their recorded environment.

    Args:
        device (str | None): CUDA device to verify, or None to read metadata without environment validation.

    Returns:
        dict[str, Any]: Tuning policy and, when enabled, the file path, hash, choices, and environment fingerprint.
    """
    path = os.environ.get(CONFIG_ENV)
    if not path:
        return {"tuning_enabled": False, "tuning_policy": "upstream public default"}
    resolved = _resolved_configuration_path(path)
    document, choices, digest = _load_configuration(resolved)
    if device is not None:
        _verified_configuration(resolved, device)
    return {
        "tuning_enabled": True,
        "tuning_file": resolved,
        "tuning_file_sha256": digest,
        "tuning_policy": "strict measured per-BHND-shape choice; no missing-shape fallback",
        "tuning_choices": choices,
        "tuning_environment_fingerprint": document["environment_fingerprint"],
    }
