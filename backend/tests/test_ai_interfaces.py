"""Tests for AI configuration and intentionally unimplemented entry points."""

import pytest

from app.ai.config import BitAIConfig
from app.ai.inference import generate_response
from app.ai.train import train_model
from app.ai.tokenizer import BitTokenizer


def test_model_config_rejects_incompatible_dimensions() -> None:
    """Transformer attention heads must evenly divide the hidden size."""
    with pytest.raises(ValueError, match="divisible"):
        BitAIConfig(hidden_size=10, num_heads=3)


def test_model_config_derives_vocabulary_size_from_tokenizer() -> None:
    """A config can be created with the tokenizer's exact embedding size."""
    tokenizer = BitTokenizer(vocab_size=16).fit(["abc"])

    config = BitAIConfig.from_tokenizer(tokenizer)

    assert config.vocab_size == tokenizer.vocab_size
    config.validate_tokenizer(tokenizer)


def test_model_config_rejects_vocabulary_size_mismatch() -> None:
    """A config must reject a tokenizer that cannot match its embedding table."""
    tokenizer = BitTokenizer().fit(["abc"])

    with pytest.raises(ValueError, match="must match"):
        BitAIConfig(vocab_size=100).validate_tokenizer(tokenizer)


def test_model_config_requires_space_for_special_tokens() -> None:
    """Model vocabulary must reserve IDs for all four tokenizer markers."""
    with pytest.raises(ValueError, match="special tokens"):
        BitAIConfig(vocab_size=3)


def test_model_config_validates_feed_forward_and_dropout_settings() -> None:
    """Feed-forward width is positive and dropout stays in [0, 1)."""
    config = BitAIConfig(hidden_size=64)
    assert config.intermediate_size == 256

    with pytest.raises(ValueError, match="dropout"):
        BitAIConfig(dropout=1.0)
    with pytest.raises(ValueError, match="dimensions"):
        BitAIConfig(hidden_size=64, intermediate_size=0)


def test_training_is_explicitly_not_implemented() -> None:
    """The initial project foundation must not begin model training."""
    with pytest.raises(NotImplementedError, match="no model or training data"):
        train_model(BitAIConfig(), [])


def test_inference_is_explicitly_not_implemented() -> None:
    """Inference requires a future implementation and supplied model assets."""
    with pytest.raises(NotImplementedError, match="no model is loaded"):
        generate_response(None, None, "hello")  # type: ignore[arg-type]
