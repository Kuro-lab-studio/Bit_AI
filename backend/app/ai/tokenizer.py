"""Character-level tokenizer built from Bit AI's own training text."""

import json
import os
import tempfile
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import ClassVar, Mapping

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"
SPECIAL_TOKENS = (PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN)


class BitTokenizer:
    """Build a deterministic character vocabulary without pretrained assets.

    Vocabulary IDs are stable within a saved vocabulary. IDs 0–3 are reserved
    for PAD, UNK, BOS, and EOS, respectively. ``fit`` learns character tokens
    from supplied text; no external vocabulary is consulted.
    """

    FORMAT_VERSION: ClassVar[int] = 1
    PAD_TOKEN: ClassVar[str] = PAD_TOKEN
    UNK_TOKEN: ClassVar[str] = UNK_TOKEN
    BOS_TOKEN: ClassVar[str] = BOS_TOKEN
    EOS_TOKEN: ClassVar[str] = EOS_TOKEN
    SPECIAL_TOKENS: ClassVar[tuple[str, ...]] = SPECIAL_TOKENS
    PAD_ID: ClassVar[int] = 0
    UNK_ID: ClassVar[int] = 1
    BOS_ID: ClassVar[int] = 2
    EOS_ID: ClassVar[int] = 3

    def __init__(self, vocab_size: int = 256) -> None:
        """Initialize an empty tokenizer with a maximum vocabulary size."""
        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
            raise TypeError("vocab_size must be an integer.")
        if vocab_size < len(SPECIAL_TOKENS):
            raise ValueError(
                f"vocab_size must be at least {len(SPECIAL_TOKENS)} "
                "to include the special tokens."
            )
        self._max_vocab_size = vocab_size
        self._tokens: tuple[str, ...] = SPECIAL_TOKENS
        self._token_to_id: dict[str, int] = {
            token: token_id for token_id, token in enumerate(self._tokens)
        }

    @property
    def vocab_size(self) -> int:
        """Return the number of tokens currently in the vocabulary."""
        return len(self._tokens)

    @property
    def max_vocab_size(self) -> int:
        """Return the configured upper bound for the vocabulary."""
        return self._max_vocab_size

    @property
    def token_to_id(self) -> Mapping[str, int]:
        """Return a read-only view of token IDs."""
        return MappingProxyType(self._token_to_id)

    @property
    def id_to_token(self) -> tuple[str, ...]:
        """Return tokens in their ID order."""
        return self._tokens

    def fit(self, texts: Iterable[str]) -> BitTokenizer:
        """Learn frequent characters from text, replacing the current vocabulary.

        The four special tokens count toward ``vocab_size``. Characters with
        the same frequency are ordered by Unicode code point for reproducible
        IDs. This method is reusable as the tokenization strategy evolves.
        """
        counts: Counter[str] = Counter()
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("Every training example must be a string.")
            counts.update(self._tokenize(text))

        learned_tokens = sorted(
            counts,
            key=lambda token: (-counts[token], token),
        )[: self._max_vocab_size - len(SPECIAL_TOKENS)]
        self._set_vocabulary((*SPECIAL_TOKENS, *learned_tokens))
        return self

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        """Convert text to character IDs, mapping unseen characters to UNK.

        Optionally surround the encoded text with BOS and EOS IDs.
        """
        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        token_ids = [
            self._token_to_id.get(token, self.UNK_ID)
            for token in self._tokenize(text)
        ]
        if add_special_tokens:
            return [self.BOS_ID, *token_ids, self.EOS_ID]
        return token_ids

    def decode(
        self, token_ids: Sequence[int], *, skip_special_tokens: bool = False
    ) -> str:
        """Convert token IDs back to text.

        Unknown IDs raise ``ValueError`` instead of being silently discarded.
        Special-token markers are included unless ``skip_special_tokens`` is set.
        """
        if isinstance(token_ids, (str, bytes)) or not isinstance(
            token_ids, Sequence
        ):
            raise TypeError("token_ids must be a sequence of integers.")
        if not isinstance(skip_special_tokens, bool):
            raise TypeError("skip_special_tokens must be a boolean.")

        decoded: list[str] = []
        for token_id in token_ids:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise TypeError("Every token ID must be an integer.")
            if token_id < 0 or token_id >= len(self._tokens):
                raise ValueError(f"Token ID {token_id} is outside the vocabulary.")
            token = self._tokens[token_id]
            if skip_special_tokens and token in SPECIAL_TOKENS:
                continue
            decoded.append(token)
        return "".join(decoded)

    def save_vocabulary(self, path: str | Path) -> None:
        """Atomically save the vocabulary as a UTF-8 JSON file."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": self.FORMAT_VERSION,
            "tokenization": "character",
            "max_vocab_size": self._max_vocab_size,
            "tokens": list(self._tokens),
        }

        temporary_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=destination.parent,
                prefix=f".{destination.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = temporary_file.name
                json.dump(payload, temporary_file, ensure_ascii=False, indent=2)
                temporary_file.write("\n")
            os.replace(temporary_path, destination)
        finally:
            if temporary_path is not None:
                Path(temporary_path).unlink(missing_ok=True)

    @classmethod
    def load_vocabulary(cls, path: str | Path) -> BitTokenizer:
        """Load and validate a vocabulary saved by :meth:`save_vocabulary`."""
        try:
            with Path(path).open("r", encoding="utf-8") as vocabulary_file:
                payload = json.load(vocabulary_file)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(
                "Vocabulary file must contain valid UTF-8 JSON."
            ) from error
        if not isinstance(payload, dict):
            raise ValueError("Vocabulary file must contain a JSON object.")
        format_version = payload.get("format_version")
        if (
            isinstance(format_version, bool)
            or not isinstance(format_version, int)
            or format_version != cls.FORMAT_VERSION
        ):
            raise ValueError("Unsupported vocabulary format version.")
        if payload.get("tokenization") != "character":
            raise ValueError("Vocabulary does not use character tokenization.")

        max_vocab_size = payload.get("max_vocab_size")
        tokens = payload.get("tokens")
        if isinstance(max_vocab_size, bool) or not isinstance(max_vocab_size, int):
            raise ValueError("Vocabulary max_vocab_size must be an integer.")
        if max_vocab_size < len(SPECIAL_TOKENS):
            raise ValueError("Vocabulary max_vocab_size is too small.")
        if not isinstance(tokens, list) or any(
            not isinstance(token, str) or not token for token in tokens
        ):
            raise ValueError("Vocabulary tokens must be non-empty strings.")
        if len(tokens) > max_vocab_size:
            raise ValueError("Vocabulary exceeds its configured size limit.")
        if len(tokens) != len(set(tokens)):
            raise ValueError("Vocabulary contains duplicate tokens.")
        if tuple(tokens[: len(SPECIAL_TOKENS)]) != SPECIAL_TOKENS:
            raise ValueError("Vocabulary is missing the required special tokens.")
        if any(len(token) != 1 for token in tokens[len(SPECIAL_TOKENS) :]):
            raise ValueError("Character vocabulary entries must be single characters.")

        tokenizer = cls(vocab_size=max_vocab_size)
        tokenizer._set_vocabulary(tuple(tokens))
        return tokenizer

    @staticmethod
    def _tokenize(text: str) -> tuple[str, ...]:
        """Split text into Unicode code points; overridable for future tokenizers."""
        return tuple(text)

    def _set_vocabulary(self, tokens: tuple[str, ...]) -> None:
        """Replace internal token tables while preserving one ID per token."""
        self._tokens = tokens
        self._token_to_id = {
            token: token_id for token_id, token in enumerate(tokens)
        }
