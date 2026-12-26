"""Tests for Bit AI's from-scratch character tokenizer."""

import json
from pathlib import Path

import pytest

from app.ai.tokenizer import (
    BOS_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    SPECIAL_TOKENS,
    UNK_TOKEN,
    BitTokenizer,
)


def test_japanese_text_round_trips() -> None:
    """Japanese characters learned from supplied text retain their IDs."""
    tokenizer = BitTokenizer().fit(["こんにちは世界"])
    text = "こんにちは世界"

    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_english_text_round_trips() -> None:
    """English characters learned from supplied text retain their IDs."""
    tokenizer = BitTokenizer().fit(["Hello, Bit AI!"])
    text = "Hello, Bit AI!"

    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_unicode_combining_marks_round_trip_without_normalization() -> None:
    """Distinct Unicode code points remain unchanged through encode/decode."""
    text = "Cafe\u0301 日本語"
    tokenizer = BitTokenizer().fit([text])

    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_multi_codepoint_emoji_round_trip() -> None:
    """Emoji modifiers and zero-width joiners are preserved as code points."""
    text = "🙂👍🏽👨‍👩‍👧‍👦"
    tokenizer = BitTokenizer().fit([text])

    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_empty_text_encodes_and_decodes_to_empty() -> None:
    """Empty input does not produce implicit special tokens."""
    tokenizer = BitTokenizer().fit(["sample"])

    assert tokenizer.encode("") == []
    assert tokenizer.decode([]) == ""


def test_unknown_characters_encode_as_unk() -> None:
    """Characters absent from the learned vocabulary use the UNK ID."""
    tokenizer = BitTokenizer().fit(["a"])

    assert tokenizer.encode("🙂") == [tokenizer.UNK_ID]
    assert tokenizer.decode([tokenizer.UNK_ID]) == UNK_TOKEN


def test_special_token_ids_and_optional_boundaries() -> None:
    """Special IDs are reserved and BOS/EOS can wrap an encoded sequence."""
    tokenizer = BitTokenizer().fit(["a"])

    assert tokenizer.id_to_token[:4] == (PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN)
    assert tokenizer.token_to_id[PAD_TOKEN] == tokenizer.PAD_ID
    assert tokenizer.encode("a", add_special_tokens=True) == [
        tokenizer.BOS_ID,
        tokenizer.token_to_id["a"],
        tokenizer.EOS_ID,
    ]
    assert tokenizer.decode(
        [tokenizer.PAD_ID, tokenizer.BOS_ID, tokenizer.EOS_ID],
        skip_special_tokens=True,
    ) == ""


def test_vocabulary_save_and_load_preserve_encoding(tmp_path: Path) -> None:
    """UTF-8 JSON persistence preserves vocabulary, IDs, and size limit."""
    tokenizer = BitTokenizer(vocab_size=12).fit(["猫とdog"])
    vocabulary_path = tmp_path / "vocabulary.json"

    tokenizer.save_vocabulary(vocabulary_path)
    restored = BitTokenizer.load_vocabulary(vocabulary_path)

    assert vocabulary_path.read_text(encoding="utf-8")
    assert restored.max_vocab_size == 12
    assert restored.id_to_token == tokenizer.id_to_token
    assert restored.encode("猫とdog") == tokenizer.encode("猫とdog")


def test_save_vocabulary_creates_parent_directories(tmp_path: Path) -> None:
    """Saving to a nested path creates missing directories."""
    tokenizer = BitTokenizer().fit(["語彙"])
    vocabulary_path = tmp_path / "nested" / "vocabulary.json"

    tokenizer.save_vocabulary(vocabulary_path)

    assert BitTokenizer.load_vocabulary(vocabulary_path).encode("語彙") == (
        tokenizer.encode("語彙")
    )


def test_fit_respects_size_limit_including_special_tokens() -> None:
    """Only the most frequent characters fit in the remaining vocabulary."""
    tokenizer = BitTokenizer(vocab_size=6).fit(["aaabbc"])

    assert tokenizer.vocab_size == 6
    assert tokenizer.max_vocab_size == 6
    assert tokenizer.encode("abc") == [
        tokenizer.token_to_id["a"],
        tokenizer.token_to_id["b"],
        tokenizer.UNK_ID,
    ]


def test_vocabulary_size_must_fit_reserved_tokens() -> None:
    """A size too small to hold all reserved IDs is rejected."""
    with pytest.raises(ValueError, match="at least 4"):
        BitTokenizer(vocab_size=3)


def test_fit_rejects_non_string_training_examples() -> None:
    """Invalid training records fail explicitly."""
    with pytest.raises(TypeError, match="training example"):
        BitTokenizer().fit(["valid", 42])  # type: ignore[list-item]


def test_load_rejects_invalid_special_token_layout(tmp_path: Path) -> None:
    """A malformed vocabulary cannot shift the Transformer-facing special IDs."""
    vocabulary_path = tmp_path / "invalid.json"
    vocabulary_path.write_text(
        json.dumps(
            {
                "format_version": 1,
                "tokenization": "character",
                "max_vocab_size": 4,
                "tokens": [UNK_TOKEN, PAD_TOKEN, BOS_TOKEN, EOS_TOKEN],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="special tokens"):
        BitTokenizer.load_vocabulary(vocabulary_path)


@pytest.mark.parametrize(
    "payload",
    [
        None,
        {
            "format_version": True,
            "tokenization": "character",
            "max_vocab_size": 4,
            "tokens": list(SPECIAL_TOKENS),
        },
        {
            "format_version": 1,
            "tokenization": "character",
            "max_vocab_size": 4,
            "tokens": [*SPECIAL_TOKENS, "extra"],
        },
        {
            "format_version": 1,
            "tokenization": "character",
            "max_vocab_size": 4,
            "tokens": [*SPECIAL_TOKENS, "aa"],
        },
        {
            "format_version": 1,
            "tokenization": "character",
            "max_vocab_size": 5,
            "tokens": [*SPECIAL_TOKENS, "a", "a"],
        },
    ],
)
def test_load_rejects_inconsistent_vocabulary_files(
    tmp_path: Path, payload: object
) -> None:
    """Invalid versions, token shapes, duplicates, and size limits are rejected."""
    vocabulary_path = tmp_path / "inconsistent.json"
    vocabulary_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError):
        BitTokenizer.load_vocabulary(vocabulary_path)


def test_load_rejects_malformed_json(tmp_path: Path) -> None:
    """Malformed JSON raises a clear vocabulary validation error."""
    vocabulary_path = tmp_path / "malformed.json"
    vocabulary_path.write_text('{"tokens":', encoding="utf-8")

    with pytest.raises(ValueError, match="valid UTF-8 JSON"):
        BitTokenizer.load_vocabulary(vocabulary_path)


def test_load_rejects_non_utf8_vocabulary(tmp_path: Path) -> None:
    """Vocabulary files must use UTF-8 encoding."""
    vocabulary_path = tmp_path / "non_utf8.json"
    vocabulary_path.write_bytes(b"\xff\xfe")

    with pytest.raises(ValueError, match="valid UTF-8 JSON"):
        BitTokenizer.load_vocabulary(vocabulary_path)
