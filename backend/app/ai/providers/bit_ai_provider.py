"""Adapter reserved for Bit AI's independently trained model."""

from collections.abc import Sequence

from app.ai.providers.base import ChatMessage, ProviderNotReadyError


class BitAIProvider:
    """Keep the provider switch ready while local model inference is unfinished."""

    provider_name = "bit_ai"
    model_name = "bit-ai-local"

    async def generate(self, messages: Sequence[ChatMessage]) -> str:
        """Fail explicitly until checkpoint loading and generation are implemented."""
        del messages
        raise ProviderNotReadyError(
            "Bit AI inference is not ready yet; the existing model and training "
            "modules have been preserved."
        )

    async def close(self) -> None:
        """No external resources are allocated until local inference is implemented."""
        return None
