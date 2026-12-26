"""Groq Chat Completions adapter."""

from collections.abc import Sequence

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncGroq,
)

from app.ai.providers.base import (
    ChatMessage,
    ProviderConfigurationError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUpstreamError,
)


class GroqProvider:
    """Call Groq from the backend without exposing its API key to clients."""

    provider_name = "groq"

    def __init__(
        self,
        api_key: str,
        model_name: str,
        *,
        timeout_seconds: float = 45.0,
        client: AsyncGroq | None = None,
    ) -> None:
        """Create a provider, allowing a fake client to be injected in tests."""
        if not api_key.strip() and client is None:
            raise ProviderConfigurationError("GROQ_API_KEY is not configured.")
        if not model_name.strip():
            raise ProviderConfigurationError("GROQ_MODEL must not be empty.")
        self.model_name = model_name
        self._client = client or AsyncGroq(
            api_key=api_key,
            timeout=timeout_seconds,
            max_retries=0,
        )

    async def generate(self, messages: Sequence[ChatMessage]) -> str:
        """Request a bounded, non-streaming chat completion from Groq."""
        try:
            completion = await self._client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": message.role, "content": message.content}
                    for message in messages
                ],
                max_completion_tokens=1024,
                temperature=0.7,
                stream=False,
            )
        except APITimeoutError as error:
            raise ProviderTimeoutError("The AI provider timed out.") from error
        except APIStatusError as error:
            if error.status_code == 429:
                raise ProviderRateLimitError(
                    "The AI provider rate limit was reached."
                ) from error
            if error.status_code in (401, 403):
                raise ProviderConfigurationError(
                    "The Groq API key is invalid or does not have access."
                ) from error
            raise ProviderUpstreamError(
                "The AI provider returned an unsuccessful response."
            ) from error
        except APIConnectionError as error:
            raise ProviderUpstreamError(
                "The AI provider could not be reached."
            ) from error

        try:
            content = completion.choices[0].message.content
        except (AttributeError, IndexError, TypeError) as error:
            raise ProviderUpstreamError(
                "The AI provider returned an invalid response."
            ) from error
        if not isinstance(content, str) or not content.strip():
            raise ProviderUpstreamError(
                "The AI provider returned an empty response."
            )
        return content.strip()

    async def close(self) -> None:
        """Close the SDK's underlying asynchronous HTTP client."""
        await self._client.close()
