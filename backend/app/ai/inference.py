"""Inference entry point contract for a future Bit AI model."""

from app.ai.model import BitTransformer
from app.ai.tokenizer import BitTokenizer


def generate_response(
    model: BitTransformer,
    tokenizer: BitTokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 128,
) -> str:
    """Generate a response using an explicitly supplied Bit AI model.

    Inference is intentionally not implemented in this foundation phase.
    """
    del model, tokenizer, prompt, max_new_tokens
    raise NotImplementedError(
        "Bit AI inference is not implemented; no model is loaded."
    )
