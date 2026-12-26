"""From-scratch causal Transformer components for Bit AI."""

import math

import torch
from torch import Tensor, nn

from app.ai.config import BitAIConfig
from app.ai.tokenizer import BitTokenizer


def create_causal_mask(sequence_length: int, device: torch.device) -> Tensor:
    """Return a boolean mask that blocks attention to future positions."""
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive.")
    return torch.triu(
        torch.ones(
            (sequence_length, sequence_length), dtype=torch.bool, device=device
        ),
        diagonal=1,
    )


class CausalSelfAttention(nn.Module):
    """Scaled dot-product causal attention for one attention head."""

    def __init__(
        self, hidden_size: int, dropout: float, *, head_size: int | None = None
    ) -> None:
        """Initialize projections for a single attention head."""
        super().__init__()
        if hidden_size <= 0 or (head_size is not None and head_size <= 0):
            raise ValueError("Attention dimensions must be positive.")
        output_size = hidden_size if head_size is None else head_size
        self.query = nn.Linear(hidden_size, output_size, bias=False)
        self.key = nn.Linear(hidden_size, output_size, bias=False)
        self.value = nn.Linear(hidden_size, output_size, bias=False)
        self.attention_dropout = nn.Dropout(dropout)

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Apply causal self-attention to [batch, sequence, head_size]."""
        sequence_length = hidden_states.size(1)
        query = self.query(hidden_states)
        key = self.key(hidden_states)
        value = self.value(hidden_states)

        scores = query @ key.transpose(-2, -1)
        scores = scores / math.sqrt(hidden_states.size(-1))
        mask = create_causal_mask(sequence_length, hidden_states.device)
        scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        weights = self.attention_dropout(weights)
        return weights @ value


class MultiHeadAttention(nn.Module):
    """Concatenate independent causal heads and project back to hidden size."""

    def __init__(self, config: BitAIConfig) -> None:
        """Create the configured number of equal-width attention heads."""
        super().__init__()
        head_size = config.hidden_size // config.num_heads
        self.heads = nn.ModuleList(
            CausalSelfAttention(
                config.hidden_size, config.dropout, head_size=head_size
            )
            for _ in range(config.num_heads)
        )
        self.output_projection = nn.Linear(config.hidden_size, config.hidden_size)
        self.output_dropout = nn.Dropout(config.dropout)

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Apply all heads and return [batch, sequence, hidden_size]."""
        combined = torch.cat(
            [head(hidden_states) for head in self.heads],
            dim=-1,
        )
        return self.output_dropout(self.output_projection(combined))


class FeedForwardNetwork(nn.Module):
    """Two-layer GELU feed-forward sublayer."""

    def __init__(self, config: BitAIConfig) -> None:
        """Build hidden-to-intermediate-to-hidden projections."""
        super().__init__()
        assert config.intermediate_size is not None
        self.layers = nn.Sequential(
            nn.Linear(config.hidden_size, config.intermediate_size),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.intermediate_size, config.hidden_size),
            nn.Dropout(config.dropout),
        )

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Apply the feed-forward sublayer."""
        return self.layers(hidden_states)


class TransformerBlock(nn.Module):
    """Pre-LayerNorm Transformer block with residual connections."""

    def __init__(self, config: BitAIConfig) -> None:
        """Initialize attention, feed-forward, normalization, and residual paths."""
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.hidden_size)
        self.attention = MultiHeadAttention(config)
        self.feed_forward_norm = nn.LayerNorm(config.hidden_size)
        self.feed_forward = FeedForwardNetwork(config)
        self.residual_dropout = nn.Dropout(config.dropout)

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Apply pre-normalized attention and feed-forward residual sublayers."""
        hidden_states = hidden_states + self.residual_dropout(
            self.attention(self.attention_norm(hidden_states))
        )
        return hidden_states + self.residual_dropout(
            self.feed_forward(self.feed_forward_norm(hidden_states))
        )


class BitTransformer(nn.Module):
    """Decoder-only causal language model with project-owned random weights."""

    def __init__(self, config: BitAIConfig, tokenizer: BitTokenizer) -> None:
        """Construct a fresh model after validating its tokenizer vocabulary."""
        super().__init__()
        config.validate_tokenizer(tokenizer)
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embedding = nn.Embedding(
            config.max_sequence_length, config.hidden_size
        )
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            TransformerBlock(config) for _ in range(config.num_layers)
        )
        self.final_norm = nn.LayerNorm(config.hidden_size)
        self.language_model_head = nn.Linear(
            config.hidden_size, config.vocab_size, bias=False
        )
        self.apply(self._initialize_weights)

    def forward(self, input_ids: Tensor) -> Tensor:
        """Return next-token logits with shape [batch, sequence, vocab_size]."""
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence].")
        sequence_length = input_ids.size(1)
        if sequence_length == 0:
            raise ValueError("input sequence must not be empty.")
        if sequence_length > self.config.max_sequence_length:
            raise ValueError(
                "input sequence exceeds max_sequence_length "
                f"({sequence_length} > {self.config.max_sequence_length})."
            )
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must use an integer tensor dtype.")

        positions = torch.arange(sequence_length, device=input_ids.device)
        hidden_states = self.token_embedding(input_ids) + self.position_embedding(
            positions
        )
        hidden_states = self.embedding_dropout(hidden_states)
        for block in self.blocks:
            hidden_states = block(hidden_states)
        return self.language_model_head(self.final_norm(hidden_states))

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        """Initialize learned weights from scratch and normalization scales."""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
