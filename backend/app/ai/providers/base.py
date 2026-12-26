"""Shared contract and exceptions for inference providers."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

MessageRole = Literal["user", "assistant"]


@dataclass(frozen=True)
class ChatMessage:
    """A validated conversation message sent to an inference provider."""

    role: MessageRole
    content: str


class AIProvider(Protocol):
    """Common asynchronous interface for hosted and project-owned inference."""

    provider_name: str
    model_name: str

    async def generate(self, messages: Sequence[ChatMessage]) -> str:
        """Generate one assistant response for the supplied conversation."""
        ...

    async def close(self) -> None:
        """Release provider resources."""
        ...


class ProviderError(Exception):
    """Base class for safe, user-facing provider failures."""


class ProviderConfigurationError(ProviderError):
    """The selected provider is not configured correctly."""


class ProviderNotReadyError(ProviderError):
    """The selected provider exists but is not ready to generate responses."""


class ProviderRateLimitError(ProviderError):
    """The upstream provider rejected a request due to rate limits."""


class ProviderTimeoutError(ProviderError):
    """The upstream provider did not respond before the timeout."""


class ProviderUpstreamError(ProviderError):
    """The upstream inference provider could not complete a request."""
