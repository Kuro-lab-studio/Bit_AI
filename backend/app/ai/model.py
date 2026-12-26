"""Contract for the future, from-scratch Bit AI Transformer."""

from collections.abc import Sequence
from typing import Protocol


class BitTransformer(Protocol):
    """Expected interface for a model implemented and initialized by this project."""

    def __call__(
        self, input_ids: Sequence[int], *, training: bool = False
    ) -> Sequence[Sequence[float]]:
        """Return logits for input token IDs."""
        ...
