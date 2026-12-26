"""Contract for a tokenizer built for Bit AI's own training data."""

from collections.abc import Sequence
from typing import Protocol


class BitTokenizer(Protocol):
    """Expected encode/decode interface; no vocabulary is loaded by this scaffold."""

    def encode(self, text: str) -> Sequence[int]:
        """Convert text to token IDs."""
        ...

    def decode(self, token_ids: Sequence[int]) -> str:
        """Convert token IDs back to text."""
        ...
