"""Safe, versioned checkpoint persistence for Bit AI training."""

import math
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from app.ai.config import BitAIConfig
from app.ai.model import BitTransformer
from app.ai.tokenizer import BitTokenizer

CHECKPOINT_FORMAT_VERSION = 1
CHECKPOINT_FILENAME = "checkpoint.pt"
TOKENIZER_FILENAME = "tokenizer.json"


@dataclass(frozen=True)
class CheckpointState:
    """Validated training state loaded from a checkpoint directory."""

    config: BitAIConfig
    tokenizer: BitTokenizer
    model_state_dict: dict[str, Tensor]
    optimizer_state_dict: dict[str, Any]
    completed_epochs: int
    global_step: int
    history: tuple[dict[str, int | float], ...]
    torch_rng_state: Tensor
    data_loader_rng_state: Tensor


def save_checkpoint(
    directory: str | Path,
    *,
    config: BitAIConfig,
    tokenizer: BitTokenizer,
    model: BitTransformer,
    optimizer: torch.optim.Optimizer,
    completed_epochs: int,
    global_step: int,
    history: list[dict[str, int | float]],
    data_loader_generator: torch.Generator,
) -> Path:
    """Save model, optimizer, progress, RNG state, and tokenizer vocabulary."""
    config.validate_tokenizer(tokenizer)
    if (
        isinstance(completed_epochs, bool)
        or not isinstance(completed_epochs, int)
        or completed_epochs < 0
        or isinstance(global_step, bool)
        or not isinstance(global_step, int)
        or global_step < 0
    ):
        raise ValueError("Checkpoint progress values must be non-negative integers.")
    if len(history) != completed_epochs:
        raise ValueError("Checkpoint history must match completed_epochs.")

    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    tokenizer.save_vocabulary(destination / TOKENIZER_FILENAME)

    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model_config": asdict(config),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "completed_epochs": completed_epochs,
        "global_step": global_step,
        "history": history,
        "torch_rng_state": torch.get_rng_state(),
        "data_loader_rng_state": data_loader_generator.get_state(),
    }

    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination,
            prefix=".checkpoint.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = temporary_file.name
        torch.save(payload, temporary_path)
        checkpoint_path = destination / CHECKPOINT_FILENAME
        os.replace(temporary_path, checkpoint_path)
        return checkpoint_path
    finally:
        if temporary_path is not None:
            Path(temporary_path).unlink(missing_ok=True)


def load_checkpoint(directory: str | Path) -> CheckpointState:
    """Load a checkpoint using PyTorch's restricted weights-only unpickler."""
    source = Path(directory)
    payload = torch.load(
        source / CHECKPOINT_FILENAME,
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint must contain a mapping.")
    format_version = payload.get("format_version")
    if (
        isinstance(format_version, bool)
        or not isinstance(format_version, int)
        or format_version != CHECKPOINT_FORMAT_VERSION
    ):
        raise ValueError("Unsupported checkpoint format version.")

    raw_config = payload.get("model_config")
    if not isinstance(raw_config, dict):
        raise ValueError("Checkpoint model_config must be a mapping.")
    try:
        config = BitAIConfig(**raw_config)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Checkpoint contains an invalid model configuration."
        ) from error

    tokenizer = BitTokenizer.load_vocabulary(source / TOKENIZER_FILENAME)
    config.validate_tokenizer(tokenizer)

    model_state_dict = payload.get("model_state_dict")
    optimizer_state_dict = payload.get("optimizer_state_dict")
    if not isinstance(model_state_dict, dict) or not isinstance(
        optimizer_state_dict, dict
    ):
        raise ValueError("Checkpoint model and optimizer states must be mappings.")

    completed_epochs = _require_non_negative_int(payload, "completed_epochs")
    global_step = _require_non_negative_int(payload, "global_step")
    raw_history = payload.get("history")
    if not isinstance(raw_history, list):
        raise ValueError("Checkpoint history must be a list of metric mappings.")
    for item in raw_history:
        if not isinstance(item, dict):
            raise ValueError("Checkpoint history must contain metric mappings.")
        epoch = item.get("epoch")
        step = item.get("global_step")
        loss = item.get("mean_loss")
        if (
            isinstance(epoch, bool)
            or not isinstance(epoch, int)
            or epoch <= 0
            or isinstance(step, bool)
            or not isinstance(step, int)
            or step < 0
            or isinstance(loss, bool)
            or not isinstance(loss, (int, float))
            or not math.isfinite(loss)
        ):
            raise ValueError("Checkpoint history contains invalid metric values.")
    if len(raw_history) != completed_epochs:
        raise ValueError("Checkpoint history does not match completed_epochs.")
    torch_rng_state = _require_rng_state(payload, "torch_rng_state")
    data_loader_rng_state = _require_rng_state(payload, "data_loader_rng_state")

    return CheckpointState(
        config=config,
        tokenizer=tokenizer,
        model_state_dict=model_state_dict,
        optimizer_state_dict=optimizer_state_dict,
        completed_epochs=completed_epochs,
        global_step=global_step,
        history=tuple(raw_history),
        torch_rng_state=torch_rng_state,
        data_loader_rng_state=data_loader_rng_state,
    )


def _require_non_negative_int(payload: dict[str, Any], key: str) -> int:
    """Read a required non-negative integer checkpoint field."""
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Checkpoint {key} must be a non-negative integer.")
    return value


def _require_rng_state(payload: dict[str, Any], key: str) -> Tensor:
    """Read a required CPU generator state tensor."""
    value = payload.get(key)
    if not isinstance(value, Tensor) or value.dtype != torch.uint8:
        raise ValueError(f"Checkpoint {key} must be a uint8 tensor.")
    return value
