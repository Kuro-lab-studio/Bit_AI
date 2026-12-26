"""Tests for Bit AI's from-scratch Transformer components."""

import pytest
import torch
from torch import Tensor

from app.ai.config import BitAIConfig
from app.ai.model import (
    BitTransformer,
    CausalSelfAttention,
    MultiHeadAttention,
    create_causal_mask,
)
from app.ai.tokenizer import BitTokenizer


@pytest.fixture
def tokenizer() -> BitTokenizer:
    """Return a small vocabulary trained only on test-owned text."""
    return BitTokenizer(vocab_size=16).fit(["abcde"])


@pytest.fixture
def config(tokenizer: BitTokenizer) -> BitAIConfig:
    """Return a compact Transformer configuration for CPU tests."""
    return BitAIConfig.from_tokenizer(
        tokenizer,
        hidden_size=16,
        num_layers=2,
        num_heads=4,
        intermediate_size=32,
        max_sequence_length=8,
        dropout=0.0,
    )


def test_causal_mask_blocks_future_positions() -> None:
    """The strict upper triangle represents attention edges to block."""
    mask = create_causal_mask(4, torch.device("cpu"))
    expected = torch.tensor(
        [
            [False, True, True, True],
            [False, False, True, True],
            [False, False, False, True],
            [False, False, False, False],
        ]
    )

    assert torch.equal(mask, expected)


def test_causal_attention_and_multihead_shapes(
    config: BitAIConfig,
) -> None:
    """Single and multi-head attention preserve batch and sequence dimensions."""
    hidden_states = torch.randn(2, 5, config.hidden_size)

    single_head = CausalSelfAttention(
        config.hidden_size // config.num_heads, config.dropout
    )
    multi_head = MultiHeadAttention(config)

    assert single_head(hidden_states[:, :, :4]).shape == (2, 5, 4)
    assert multi_head(hidden_states).shape == (2, 5, config.hidden_size)


def test_embedding_and_forward_shapes(
    config: BitAIConfig, tokenizer: BitTokenizer
) -> None:
    """Embedding tables and logits match configured vocabulary and dimensions."""
    model = BitTransformer(config, tokenizer)
    input_ids = torch.randint(0, tokenizer.vocab_size, (2, 5))

    logits = model(input_ids)

    assert model.token_embedding.weight.shape == (
        config.vocab_size,
        config.hidden_size,
    )
    assert model.position_embedding.weight.shape == (
        config.max_sequence_length,
        config.hidden_size,
    )
    assert logits.shape == (2, 5, config.vocab_size)
    assert torch.isfinite(logits).all()


def test_model_rejects_tokenizer_vocabulary_mismatch(
    config: BitAIConfig,
) -> None:
    """The model cannot be constructed with an incompatible tokenizer."""
    other_tokenizer = BitTokenizer().fit(["different"])

    with pytest.raises(ValueError, match="must match"):
        BitTransformer(config, other_tokenizer)


def test_future_token_changes_do_not_affect_previous_logits(
    config: BitAIConfig, tokenizer: BitTokenizer
) -> None:
    """Causal masking prevents later tokens from influencing earlier outputs."""
    model = BitTransformer(config, tokenizer).eval()
    original = torch.tensor([[4, 5, 6, 7]])
    changed_future = torch.tensor([[4, 5, 8, 4]])

    with torch.no_grad():
        original_logits = model(original)
        changed_logits = model(changed_future)

    assert torch.allclose(original_logits[:, :2], changed_logits[:, :2], atol=1e-6)


def test_gradients_flow_through_all_model_parameters(
    config: BitAIConfig, tokenizer: BitTokenizer
) -> None:
    """A scalar training objective produces finite gradients for each parameter."""
    model = BitTransformer(config, tokenizer)
    input_ids = torch.randint(0, tokenizer.vocab_size, (2, 5))
    logits = model(input_ids)

    logits.square().mean().backward()

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_weights_are_randomly_initialized_from_scratch(
    config: BitAIConfig, tokenizer: BitTokenizer
) -> None:
    """Independent models receive non-constant, independently initialized weights."""
    first_model = BitTransformer(config, tokenizer)
    second_model = BitTransformer(config, tokenizer)

    first_weights = first_model.token_embedding.weight
    second_weights = second_model.token_embedding.weight
    assert torch.count_nonzero(first_weights) > 0
    assert torch.std(first_weights) > 0
    assert not torch.equal(first_weights, second_weights)
    assert torch.equal(first_model.final_norm.weight, torch.ones(config.hidden_size))


def test_model_runs_on_cpu(
    config: BitAIConfig, tokenizer: BitTokenizer
) -> None:
    """The model and logits stay on CPU without device-specific setup."""
    model = BitTransformer(config, tokenizer)
    input_ids = torch.tensor([[4, 5, 6]], dtype=torch.long)

    logits: Tensor = model(input_ids)

    assert next(model.parameters()).device.type == "cpu"
    assert logits.device.type == "cpu"


def test_model_rejects_invalid_input_shape_and_sequence_length(
    config: BitAIConfig, tokenizer: BitTokenizer
) -> None:
    """Invalid ranks and sequences beyond the configured context fail clearly."""
    model = BitTransformer(config, tokenizer)

    with pytest.raises(ValueError, match="batch, sequence"):
        model(torch.ones(4, dtype=torch.long))
    with pytest.raises(ValueError, match="max_sequence_length"):
        model(torch.ones(1, config.max_sequence_length + 1, dtype=torch.long))

