"""Configuration for a future Bit AI model."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from app.ai.tokenizer import SPECIAL_TOKENS, BitTokenizer


@dataclass(frozen=True)
class BitAIConfig:
    """Small, explicit model configuration; no model is built or loaded."""

    vocab_size: int = 256
    hidden_size: int = 128
    num_layers: int = 2
    num_heads: int = 4
    intermediate_size: int | None = None
    max_sequence_length: int = 512
    dropout: float = 0.1

    def __post_init__(self) -> None:
        """Validate model dimensions and establish the default FFN width."""
        dimensions = (
            self.vocab_size,
            self.hidden_size,
            self.num_layers,
            self.num_heads,
            self.max_sequence_length,
        )
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in dimensions
        ):
            raise ValueError("Model dimensions must all be positive integers.")
        if self.vocab_size < len(SPECIAL_TOKENS):
            raise ValueError("vocab_size must include all tokenizer special tokens.")

        if self.intermediate_size is None:
            object.__setattr__(self, "intermediate_size", self.hidden_size * 4)
        intermediate_size = self.intermediate_size
        if (
            isinstance(intermediate_size, bool)
            or not isinstance(intermediate_size, int)
            or intermediate_size <= 0
        ):
            raise ValueError("Model dimensions must all be positive integers.")
        if self.hidden_size % self.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads.")
        if (
            isinstance(self.dropout, bool)
            or not isinstance(self.dropout, (float, int))
            or not isfinite(self.dropout)
            or not 0 <= self.dropout < 1
        ):
            raise ValueError("dropout must be a finite number in [0, 1).")

    @classmethod
    def from_tokenizer(
        cls,
        tokenizer: BitTokenizer,
        *,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        intermediate_size: int | None = None,
        max_sequence_length: int = 512,
        dropout: float = 0.1,
    ) -> BitAIConfig:
        """Create model settings with an embedding size matching the tokenizer."""
        return cls(
            vocab_size=tokenizer.vocab_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_heads=num_heads,
            intermediate_size=intermediate_size,
            max_sequence_length=max_sequence_length,
            dropout=dropout,
        )

    def validate_tokenizer(self, tokenizer: BitTokenizer) -> None:
        """Reject a tokenizer whose IDs do not fit the model vocabulary."""
        if tokenizer.vocab_size != self.vocab_size:
            raise ValueError(
                "Model vocab_size must match tokenizer.vocab_size "
                f"({self.vocab_size} != {tokenizer.vocab_size})."
            )
