"""Tests for AI configuration and intentionally unimplemented entry points."""

import pytest

from app.ai.config import BitAIConfig
from app.ai.inference import generate_response
from app.ai.train import train_model


def test_model_config_rejects_incompatible_dimensions() -> None:
    """Transformer attention heads must evenly divide the hidden size."""
    with pytest.raises(ValueError, match="divisible"):
        BitAIConfig(hidden_size=10, num_heads=3)


def test_training_is_explicitly_not_implemented() -> None:
    """The initial project foundation must not begin model training."""
    with pytest.raises(NotImplementedError, match="no model or training data"):
        train_model(BitAIConfig(), [])


def test_inference_is_explicitly_not_implemented() -> None:
    """Inference requires a future implementation and supplied model assets."""
    with pytest.raises(NotImplementedError, match="no model is loaded"):
        generate_response(None, None, "hello")  # type: ignore[arg-type]
