from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from source.utils.runtime import strip_runtime_prefixes


@dataclass(frozen=True)
class LoadedCheckpoint:
    """
    Checkpoint state tensors on CPU with their saved metadata.

    Args:
        state_dict (dict[str, torch.Tensor]): CPU parameters and buffers keyed by unwrapped state name.
        metadata (dict[str, Any]): Saved model, dataset, seed, and epoch fields.
    """

    state_dict: Mapping[str, torch.Tensor]
    metadata: Mapping[str, Any]

    @property
    def decoder(self) -> str:
        """Return the saved decoder, identifying older or bare weights by their refinement layer."""
        if "decoder" in self.metadata:
            return self.metadata["decoder"]
        refinement = "decoder.decoder.stages.0.refinement.block.0.weight"
        return "original" if refinement in self.state_dict else "default"


def normalize_state_dict(state: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """
    Strip distributed and compiled wrapper prefixes from model state names.

    Args:
        state (Mapping[str, torch.Tensor]): Nonempty saved model state mapping.

    Returns:
        dict[str, torch.Tensor]: Unwrapped names with tensor values and shapes preserved.
    """
    normalized: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if not isinstance(key, str) or not torch.is_tensor(value):
            raise TypeError(
                "Expected a model_state_dict envelope or a bare string/tensor mapping"
            )
        name = strip_runtime_prefixes(key)
        if name in normalized:
            raise ValueError(f"Wrapper removal duplicates checkpoint key {name!r}")
        normalized[name] = value
    return normalized


def read_checkpoint(path: str | Path) -> LoadedCheckpoint:
    """
    Load checkpoint state tensors on CPU using the restricted unpickler.

    Args:
        path (str | Path): Training-issued inference checkpoint or a bare mapping of parameter names to tensors.

    Returns:
        LoadedCheckpoint: CPU state tensors and nested metadata. Bare weights have empty metadata.
    """
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError as error:
        if "mmap can only be used" not in str(error):
            raise
        payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise TypeError("Checkpoint payload must be a mapping")
    if "model_state_dict" in payload:
        state = payload["model_state_dict"]
        metadata = payload.get("metadata", {})
        if not isinstance(state, Mapping) or not isinstance(metadata, Mapping):
            raise TypeError("Checkpoint weights and metadata must be mappings")
        return LoadedCheckpoint(state, metadata)
    return LoadedCheckpoint(normalize_state_dict(payload), {})


def load_model(
    config: Mapping[str, Any],
    checkpoint: LoadedCheckpoint,
    device: str = "cpu",
    *,
    attention_post_norm: bool = True,
) -> torch.nn.Module:
    """
    Construct a formal Flumina model and load its complete model state.

    Args:
        config (Mapping[str, Any]): Validated model size, channel, class, crop, and attention normalization settings.
        checkpoint (LoadedCheckpoint): Normalized CPU state tensors and saved metadata.
        device (str): Device for the loaded model.
        attention_post_norm (bool): Apply the output normalization used when training the checkpoint.

    Returns:
        torch.nn.Module: Evaluation model mapping inputs of shape (B, C, D, H, W) to raw class logits of shape (B, K, D, H, W).
    """
    from models import build_model

    model = build_model(
        variant=config["model_variant"],
        in_channels=config["in_channels"],
        num_classes=config["num_classes"],
        crop_size=config["crop_size"],
        decoder=config.get("decoder", checkpoint.decoder),
        use_checkpoint=False,
        attention_post_norm=attention_post_norm,
    )
    model.load_state_dict(checkpoint.state_dict, strict=True)
    return model.to(device).eval()
