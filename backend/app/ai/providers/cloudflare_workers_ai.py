"""Cloudflare Workers AI REST API adapter."""

from collections.abc import Sequence
from urllib.parse import quote
import re

import httpx

from app.ai.providers.base import (
    ChatMessage,
    ProviderConfigurationError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUpstreamError,
)


class CloudflareWorkersAIProvider:
    """Call Workers AI from the backend using a server-side API token."""

    provider_name = "cloudflare"

    def __init__(
        self,
        account_id: str,
        api_token: str,
        model_name: str,
        *,
        timeout_seconds: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        """Create a provider with validated account settings."""
        if not re.fullmatch(r"[0-9a-fA-F]{32}", account_id):
            raise ProviderConfigurationError(
                "CLOUDFLARE_ACCOUNT_ID must be a 32-character account ID."
            )
        if not api_token.strip():
            raise ProviderConfigurationError(
                "CLOUDFLARE_API_TOKEN is not configured."
            )
        if not model_name.startswith("@cf/") or any(
            character.isspace() for character in model_name
        ):
            raise ProviderConfigurationError(
                "CLOUDFLARE_AI_MODEL must be a Workers AI model ID starting with @cf/."
            )

        self.model_name = model_name
        self._url = (
            "https://api.cloudflare.com/client/v4/accounts/"
            f"{account_id}/ai/run/{quote(model_name, safe='@/')}"
        )
        self._api_token = api_token
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds),
            follow_redirects=False,
        )

    async def generate(self, messages: Sequence[ChatMessage]) -> str:
        """Run a chat completion and parse Cloudflare's API response envelope."""
        try:
            response = await self._client.post(
                self._url,
                headers={
                    "Authorization": f"Bearer {self._api_token}",
                    "Content-Type": "application/json",
                },
                json={
                    "messages": [
                        {"role": message.role, "content": message.content}
                        for message in messages
                    ],
                    "max_completion_tokens": 1024,
                    "temperature": 0.7,
                    "stream": False,
                    "chat_template_kwargs": {
                        "enable_thinking": False,
                        "clear_thinking": True,
                    },
                },
            )
        except httpx.TimeoutException as error:
            raise ProviderTimeoutError(
                "Cloudflare Workers AI timed out."
            ) from error
        except httpx.RequestError as error:
            raise ProviderUpstreamError(
                "Cloudflare Workers AI could not be reached."
            ) from error

        if response.status_code == 429:
            raise ProviderRateLimitError(
                "Cloudflare Workers AI rate limit was reached."
            )
        if response.status_code in (401, 403):
            raise ProviderConfigurationError(
                "Cloudflare rejected the API token or this model is not enabled."
            )
        if response.status_code >= 400:
            raise ProviderUpstreamError(
                "Cloudflare Workers AI returned an unsuccessful response."
            )

        try:
            payload = response.json()
        except ValueError as error:
            raise ProviderUpstreamError(
                "Cloudflare Workers AI returned invalid JSON."
            ) from error

        if not isinstance(payload, dict) or payload.get("success") is False:
            raise ProviderUpstreamError(
                "Cloudflare Workers AI could not complete the request."
            )

        try:
            content = payload["result"]["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise ProviderUpstreamError(
                "Cloudflare Workers AI returned an invalid chat response."
            ) from error
        if not isinstance(content, str) or not content.strip():
            raise ProviderUpstreamError(
                "Cloudflare Workers AI returned an empty response."
            )
        return content.strip()

    async def close(self) -> None:
        """Close the asynchronous HTTP client."""
        await self._client.aclose()
