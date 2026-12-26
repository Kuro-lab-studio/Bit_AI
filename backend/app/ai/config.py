"""Configuration for a future Bit AI model."""

from dataclasses import dataclass


@dataclass(frozen=True)
class BitAIConfig:
    """Small, explicit model configuration; no model is built or loaded."""

    vocab_size: int = 256
    hidden_size: int = 128
    num_layers: int = 2
    num_heads: int = 4
    max_sequence_length: int = 512

    def __post_init__(self) -> None:
        """Reject dimensions that cannot describe a valid Transformer."""
        if any(
            value <= 0
            for value in (
                self.vocab_size,
                self.hidden_size,
                self.num_layers,
                self.num_heads,
                self.max_sequence_length,
            )
        ):
            raise ValueError("Model dimensions must all be positive.")
        if self.hidden_size % self.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads.")
