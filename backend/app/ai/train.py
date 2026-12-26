"""Training entry point contract for future, project-owned model training."""

from collections.abc import Iterable

from app.ai.config import BitAIConfig
from app.ai.model import BitTransformer


def train_model(
    config: BitAIConfig, training_data: Iterable[str]
) -> BitTransformer:
    """Train a Bit AI model from project-owned data.

    Training is intentionally not implemented in this foundation phase.
    """
    del config, training_data
    raise NotImplementedError(
        "Bit AI training is not implemented; no model or training data is loaded."
    )
