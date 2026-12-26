"""Small-scale, from-scratch training for Bit AI's causal Transformer."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from app.ai.checkpoint import load_checkpoint, save_checkpoint
from app.ai.config import BitAIConfig
from app.ai.dataset import IGNORE_INDEX, TextDataset, load_text_file
from app.ai.model import BitTransformer
from app.ai.tokenizer import BitTokenizer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters for a local training run."""

    learning_rate: float = 3e-4
    batch_size: int = 8
    epochs: int = 1
    sequence_length: int = 128
    log_interval: int = 10
    seed: int = 42

    def __post_init__(self) -> None:
        """Reject invalid training hyperparameters."""
        if (
            isinstance(self.learning_rate, bool)
            or not isinstance(self.learning_rate, (int, float))
            or not math.isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):
            raise ValueError("learning_rate must be a finite positive number.")
        for name in ("batch_size", "epochs", "sequence_length", "log_interval"):
            value = getattr(self, name)
            minimum = 2 if name == "sequence_length" else 1
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < minimum
            ):
                raise ValueError(f"{name} must be an integer of at least {minimum}.")
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or self.seed < 0
        ):
            raise ValueError("seed must be a non-negative integer.")


@dataclass(frozen=True)
class EpochMetrics:
    """Aggregate training metrics for one completed epoch."""

    epoch: int
    global_step: int
    mean_loss: float


@dataclass(frozen=True)
class TrainingResult:
    """Trained model and the state needed to continue the run."""

    model: BitTransformer
    tokenizer: BitTokenizer
    model_config: BitAIConfig
    history: tuple[EpochMetrics, ...]
    completed_epochs: int
    global_step: int
    checkpoint_directory: Path | None


def train_model(
    config: BitAIConfig | None,
    training_data: Iterable[str] | str | Path,
    *,
    tokenizer: BitTokenizer | None = None,
    training_config: TrainingConfig | None = None,
    checkpoint_directory: str | Path | None = None,
    resume_from: str | Path | None = None,
) -> TrainingResult:
    """Train a fresh model or resume it from a Bit AI checkpoint.

    A path is read as a UTF-8, one-document-per-line corpus. On a fresh run,
    omitting ``tokenizer`` trains the project's tokenizer from those texts and
    adjusts the model vocabulary to its learned size. ``epochs`` is the total
    target epoch count when resuming, not an additional epoch count.
    """
    texts = _materialize_training_text(training_data)
    run_config = training_config or TrainingConfig()
    checkpoint_state = (
        load_checkpoint(resume_from) if resume_from is not None else None
    )

    if checkpoint_state is not None:
        if config is not None and config != checkpoint_state.config:
            raise ValueError("Provided model config does not match the checkpoint.")
        if tokenizer is not None and tokenizer.id_to_token != (
            checkpoint_state.tokenizer.id_to_token
        ):
            raise ValueError("Provided tokenizer vocabulary does not match checkpoint.")
        model_config = checkpoint_state.config
        tokenizer = checkpoint_state.tokenizer
    else:
        if config is None:
            raise ValueError("A model config is required for a new training run.")
        if tokenizer is None:
            tokenizer = BitTokenizer(vocab_size=config.vocab_size).fit(texts)
            model_config = replace(config, vocab_size=tokenizer.vocab_size)
        else:
            config.validate_tokenizer(tokenizer)
            model_config = config

    model_config.validate_tokenizer(tokenizer)
    if run_config.sequence_length > model_config.max_sequence_length:
        raise ValueError(
            "sequence_length cannot exceed the model max_sequence_length."
        )
    dataset = TextDataset(texts, tokenizer, run_config.sequence_length)
    data_loader_generator = torch.Generator(device="cpu")
    data_loader_generator.manual_seed(run_config.seed)
    data_loader = DataLoader(
        dataset,
        batch_size=run_config.batch_size,
        shuffle=True,
        generator=data_loader_generator,
    )

    if checkpoint_state is None:
        torch.manual_seed(run_config.seed)
        model = BitTransformer(model_config, tokenizer)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=run_config.learning_rate
        )
        completed_epochs = 0
        global_step = 0
        history: list[EpochMetrics] = []
    else:
        model = BitTransformer(model_config, tokenizer)
        model.load_state_dict(checkpoint_state.model_state_dict)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=run_config.learning_rate
        )
        optimizer.load_state_dict(checkpoint_state.optimizer_state_dict)
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = run_config.learning_rate
        completed_epochs = checkpoint_state.completed_epochs
        global_step = checkpoint_state.global_step
        history = [
            EpochMetrics(
                epoch=int(item["epoch"]),
                global_step=int(item["global_step"]),
                mean_loss=float(item["mean_loss"]),
            )
            for item in checkpoint_state.history
        ]
        torch.set_rng_state(checkpoint_state.torch_rng_state)
        data_loader_generator.set_state(checkpoint_state.data_loader_rng_state)

    if checkpoint_directory is not None:
        target_directory = Path(checkpoint_directory)
    elif resume_from is not None:
        target_directory = Path(resume_from)
    else:
        target_directory = None
    if target_directory is not None:
        target_directory.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Starting Bit AI training: examples=%d sequence_length=%d batch_size=%d "
        "target_epochs=%d device=cpu",
        len(dataset),
        run_config.sequence_length,
        run_config.batch_size,
        run_config.epochs,
    )
    loss_function = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    model.train()

    for epoch_index in range(completed_epochs, run_config.epochs):
        weighted_loss = 0.0
        valid_token_count = 0
        for input_ids, labels in data_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids)
            loss = loss_function(
                logits.reshape(-1, model_config.vocab_size),
                labels.reshape(-1),
            )
            if not torch.isfinite(loss).item():
                raise FloatingPointError(
                    f"Non-finite training loss at step {global_step + 1}."
                )

            loss.backward()
            optimizer.step()
            global_step += 1

            valid_tokens = int((labels != IGNORE_INDEX).sum().item())
            if valid_tokens == 0:
                raise ValueError("Training batch contains no prediction targets.")
            weighted_loss += float(loss.detach().item()) * valid_tokens
            valid_token_count += valid_tokens
            if global_step % run_config.log_interval == 0:
                logger.info(
                    "Training step=%d epoch=%d loss=%.6f",
                    global_step,
                    epoch_index + 1,
                    loss.detach().item(),
                )

        if valid_token_count == 0:
            raise ValueError("Training data produced no prediction targets.")
        metrics = EpochMetrics(
            epoch=epoch_index + 1,
            global_step=global_step,
            mean_loss=weighted_loss / valid_token_count,
        )
        history.append(metrics)
        logger.info(
            "Completed epoch=%d/%d step=%d mean_loss=%.6f",
            metrics.epoch,
            run_config.epochs,
            metrics.global_step,
            metrics.mean_loss,
        )

        if target_directory is not None:
            save_checkpoint(
                target_directory,
                config=model_config,
                tokenizer=tokenizer,
                model=model,
                optimizer=optimizer,
                completed_epochs=metrics.epoch,
                global_step=global_step,
                history=[asdict(entry) for entry in history],
                data_loader_generator=data_loader_generator,
            )
        completed_epochs = metrics.epoch

    model.eval()
    return TrainingResult(
        model=model,
        tokenizer=tokenizer,
        model_config=model_config,
        history=tuple(history),
        completed_epochs=completed_epochs,
        global_step=global_step,
        checkpoint_directory=target_directory,
    )


def _materialize_training_text(
    training_data: Iterable[str] | str | Path,
) -> tuple[str, ...]:
    """Resolve a corpus path or materialize iterable documents once."""
    if isinstance(training_data, (str, Path)):
        return load_text_file(training_data)
    if not isinstance(training_data, Iterable):
        raise TypeError(
            "training_data must be a text path or iterable of strings."
        )
    return tuple(training_data)
