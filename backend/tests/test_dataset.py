"""Tests for self-authored text dataset preparation."""

from pathlib import Path

import pytest
import torch

from app.ai.dataset import IGNORE_INDEX, TextDataset, load_text_file
from app.ai.tokenizer import BitTokenizer


def test_dataset_builds_shifted_next_token_sequences() -> None:
    """Each label is the following token, including document boundary markers."""
    tokenizer = BitTokenizer().fit(["abc"])
    dataset = TextDataset(["abc"], tokenizer, sequence_length=2)

    first_input, first_labels = dataset[0]
    second_input, second_labels = dataset[1]

    assert first_input.tolist() == [tokenizer.BOS_ID, tokenizer.token_to_id["a"]]
    assert first_labels.tolist() == [
        tokenizer.token_to_id["a"],
        tokenizer.token_to_id["b"],
    ]
    assert second_input.tolist() == [
        tokenizer.token_to_id["b"],
        tokenizer.token_to_id["c"],
    ]
    assert second_labels.tolist() == [
        tokenizer.token_to_id["c"],
        tokenizer.EOS_ID,
    ]


def test_dataset_pads_inputs_and_ignores_padding_labels() -> None:
    """Final short sequences are padded without contributing to the loss."""
    tokenizer = BitTokenizer().fit(["a"])
    dataset = TextDataset(["a"], tokenizer, sequence_length=4)
    input_ids, labels = dataset[0]

    assert input_ids.tolist() == [
        tokenizer.BOS_ID,
        tokenizer.token_to_id["a"],
        tokenizer.PAD_ID,
        tokenizer.PAD_ID,
    ]
    assert labels.tolist() == [
        tokenizer.token_to_id["a"],
        tokenizer.EOS_ID,
        IGNORE_INDEX,
        IGNORE_INDEX,
    ]
    assert input_ids.dtype == labels.dtype == torch.long


def test_dataset_rejects_empty_data_and_invalid_documents() -> None:
    """Empty or non-text corpora fail with explicit validation errors."""
    tokenizer = BitTokenizer().fit(["valid"])

    with pytest.raises(ValueError, match="non-empty text"):
        TextDataset(["", " \n"], tokenizer, sequence_length=4)
    with pytest.raises(TypeError, match="document must be a string"):
        TextDataset(["valid", None], tokenizer, sequence_length=4)  # type: ignore[list-item]
    with pytest.raises(TypeError, match="iterable of text documents"):
        TextDataset("not a document list", tokenizer, sequence_length=4)


def test_dataset_validates_sequence_length() -> None:
    """Sequence lengths must allow at least one input and one target."""
    tokenizer = BitTokenizer().fit(["valid"])

    with pytest.raises(ValueError, match="at least 2"):
        TextDataset(["valid"], tokenizer, sequence_length=1)


def test_load_text_file_reads_utf8_lines(tmp_path: Path) -> None:
    """The file loader preserves Unicode text and separates documents by line."""
    corpus_path = tmp_path / "my_corpus.txt"
    corpus_path.write_text("自作文章\nBit AI\n", encoding="utf-8")

    assert load_text_file(corpus_path) == ("自作文章", "Bit AI")
    dataset = TextDataset.from_file(
        corpus_path, BitTokenizer().fit(["自作文章", "Bit AI"]), sequence_length=8
    )
    assert len(dataset) > 0

