"""Dataset utilities for training on project-owned text."""

from collections.abc import Iterable
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import Dataset

from app.ai.tokenizer import BitTokenizer

IGNORE_INDEX = -100


def load_text_file(path: str | Path) -> tuple[str, ...]:
    """Read a UTF-8 text corpus as one training example per line."""
    return tuple(Path(path).read_text(encoding="utf-8").splitlines())


class TextDataset(Dataset[tuple[Tensor, Tensor]]):
    """Create fixed-length next-token examples from user-supplied text."""

    def __init__(
        self,
        texts: Iterable[str],
        tokenizer: BitTokenizer,
        sequence_length: int,
    ) -> None:
        """Tokenize documents and split them into padded, shifted sequences."""
        if isinstance(texts, (str, bytes)):
            raise TypeError("texts must be an iterable of text documents.")
        if (
            isinstance(sequence_length, bool)
            or not isinstance(sequence_length, int)
            or sequence_length < 2
        ):
            raise ValueError("sequence_length must be an integer of at least 2.")

        token_stream: list[int] = []
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("Every training document must be a string.")
            if not text.strip():
                continue
            token_stream.extend(
                (tokenizer.BOS_ID, *tokenizer.encode(text), tokenizer.EOS_ID)
            )
        if len(token_stream) < 2:
            raise ValueError("Training data must contain non-empty text.")

        self.sequence_length = sequence_length
        self._examples: list[tuple[list[int], list[int]]] = []
        for start in range(0, len(token_stream) - 1, sequence_length):
            window = token_stream[start : start + sequence_length + 1]
            input_ids = window[:-1]
            labels = window[1:]
            valid_labels = len(labels)
            input_ids.extend([tokenizer.PAD_ID] * (sequence_length - len(input_ids)))
            labels.extend([IGNORE_INDEX] * (sequence_length - valid_labels))
            self._examples.append((input_ids, labels))

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        tokenizer: BitTokenizer,
        sequence_length: int,
    ) -> TextDataset:
        """Build a dataset from a UTF-8 text file with one document per line."""
        return cls(load_text_file(path), tokenizer, sequence_length)

    def __len__(self) -> int:
        """Return the number of fixed-length training examples."""
        return len(self._examples)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        """Return input IDs and next-token labels as integer tensors."""
        input_ids, labels = self._examples[index]
        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        )
