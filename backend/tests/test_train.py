"""Tests for small-scale Bit AI training and checkpoint resume."""

from pathlib import Path

import pytest
import torch

from app.ai.checkpoint import (
    CHECKPOINT_FILENAME,
    TOKENIZER_FILENAME,
    load_checkpoint,
)
from app.ai.config import BitAIConfig
from app.ai.train import TrainingConfig, train_model
from app.ai.tokenizer import BitTokenizer

TRAINING_TEXT = ["abcabc", "cab"]


def make_model_config() -> BitAIConfig:
    """Create a small model config; training will fit its own vocabulary."""
    return BitAIConfig(
        vocab_size=16,
        hidden_size=8,
        num_layers=1,
        num_heads=2,
        intermediate_size=16,
        max_sequence_length=8,
        dropout=0.0,
    )


def make_training_config(*, epochs: int = 1) -> TrainingConfig:
    """Return a deterministic, single-batch-friendly training setup."""
    return TrainingConfig(
        learning_rate=1e-2,
        batch_size=2,
        epochs=epochs,
        sequence_length=4,
        log_interval=1,
        seed=7,
    )


def test_one_cpu_training_run_has_finite_loss(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A small self-authored corpus completes a real AdamW update on CPU."""
    with caplog.at_level("INFO", logger="app.ai.train"):
        result = train_model(
            make_model_config(),
            TRAINING_TEXT,
            training_config=make_training_config(),
        )

    assert result.completed_epochs == 1
    assert result.global_step > 0
    assert result.model_config.vocab_size == result.tokenizer.vocab_size
    assert len(result.history) == 1
    assert torch.isfinite(torch.tensor(result.history[0].mean_loss))
    assert next(result.model.parameters()).device.type == "cpu"
    assert "Completed epoch=1/1" in caplog.text


def test_training_rejects_empty_data() -> None:
    """An empty corpus produces a clear data validation error."""
    with pytest.raises(ValueError, match="non-empty text"):
        train_model(
            make_model_config(),
            ["", "  "],
            training_config=make_training_config(),
        )


def test_training_rejects_sequence_longer_than_model_context() -> None:
    """Training batches cannot exceed the model's configured context length."""
    training_config = TrainingConfig(sequence_length=9)

    with pytest.raises(ValueError, match="max_sequence_length"):
        train_model(
            make_model_config(),
            TRAINING_TEXT,
            training_config=training_config,
        )


def test_training_rejects_invalid_training_documents() -> None:
    """Non-string training records fail before any optimizer step."""
    with pytest.raises(TypeError, match="training example"):
        train_model(
            make_model_config(),
            ["valid", 42],  # type: ignore[list-item]
            training_config=make_training_config(),
        )


def test_training_stops_on_non_finite_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    """NaN loss values are reported instead of silently updating weights."""
    class NonFiniteLoss(torch.nn.Module):
        def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
            del labels
            return logits.sum() * float("nan")

    monkeypatch.setattr(
        "app.ai.train.nn.CrossEntropyLoss",
        lambda **kwargs: NonFiniteLoss(),
    )

    with pytest.raises(FloatingPointError, match="Non-finite training loss"):
        train_model(
            make_model_config(),
            TRAINING_TEXT,
            training_config=make_training_config(),
        )


def test_checkpoint_saves_model_optimizer_and_tokenizer(
    tmp_path: Path,
) -> None:
    """A checkpoint round-trips model weights, optimizer, vocabulary, and progress."""
    result = train_model(
        make_model_config(),
        TRAINING_TEXT,
        training_config=make_training_config(),
        checkpoint_directory=tmp_path,
    )

    assert (tmp_path / CHECKPOINT_FILENAME).is_file()
    assert (tmp_path / TOKENIZER_FILENAME).is_file()
    checkpoint = load_checkpoint(tmp_path)
    restored_model = type(result.model)(checkpoint.config, checkpoint.tokenizer)
    restored_model.load_state_dict(checkpoint.model_state_dict)

    assert checkpoint.config == result.model_config
    assert checkpoint.tokenizer.id_to_token == result.tokenizer.id_to_token
    assert checkpoint.completed_epochs == 1
    assert checkpoint.global_step == result.global_step
    assert checkpoint.optimizer_state_dict["state"]
    for name, parameter in result.model.state_dict().items():
        assert torch.equal(parameter, restored_model.state_dict()[name])


def test_training_resumes_from_checkpoint(tmp_path: Path) -> None:
    """Resume restores optimizer progress and continues to the requested epoch."""
    first_run = train_model(
        make_model_config(),
        TRAINING_TEXT,
        training_config=make_training_config(),
        checkpoint_directory=tmp_path,
    )

    resumed = train_model(
        None,
        TRAINING_TEXT,
        training_config=make_training_config(epochs=2),
        resume_from=tmp_path,
    )

    assert resumed.completed_epochs == 2
    assert resumed.global_step > first_run.global_step
    assert len(resumed.history) == 2
    assert resumed.checkpoint_directory == tmp_path
    assert all(torch.isfinite(torch.tensor(item.mean_loss)) for item in resumed.history)


def test_checkpoint_rejects_vocabulary_size_mismatch(tmp_path: Path) -> None:
    """A checkpoint cannot pair model weights with a different-sized vocabulary."""
    train_model(
        make_model_config(),
        TRAINING_TEXT,
        training_config=make_training_config(),
        checkpoint_directory=tmp_path,
    )
    BitTokenizer().fit(["x"]).save_vocabulary(tmp_path / TOKENIZER_FILENAME)

    with pytest.raises(ValueError, match="must match"):
        load_checkpoint(tmp_path)


def test_training_can_read_a_utf8_text_file(tmp_path: Path) -> None:
    """The trainer accepts a local text path without external data services."""
    corpus_path = tmp_path / "自作データ.txt"
    corpus_path.write_text("猫\nBit\n", encoding="utf-8")

    result = train_model(
        make_model_config(),
        corpus_path,
        training_config=make_training_config(),
    )

    assert result.global_step > 0
    assert result.tokenizer.decode(result.tokenizer.encode("猫")) == "猫"

