"""Unit tests for the Cloudflare Workers AI adapter without network access."""

import asyncio

import httpx
import pytest

from app.ai.providers.base import (
    ChatMessage,
    ProviderConfigurationError,
    ProviderRateLimitError,
)
from app.ai.providers.cloudflare_workers_ai import CloudflareWorkersAIProvider


def test_cloudflare_provider_sends_chat_messages_and_parses_result() -> None:
    """The adapter calls the account REST endpoint and parses its result envelope."""
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["authorization"] = request.headers.get("Authorization")
        seen["body"] = request.read().decode("utf-8")
        return httpx.Response(
            200,
            json={
                "success": True,
                "errors": [],
                "result": {
                    "choices": [
                        {"message": {"role": "assistant", "content": "  Cloudflareの回答  "}}
                    ]
                },
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = CloudflareWorkersAIProvider(
        account_id="0123456789abcdef0123456789abcdef",
        api_token="test-token",
        model_name="@cf/zai-org/glm-4.7-flash",
        client=client,
    )

    result = asyncio.run(
        provider.generate(
            [
                ChatMessage(role="user", content="こんにちは"),
                ChatMessage(role="assistant", content="こんにちは！"),
            ]
        )
    )

    assert result == "Cloudflareの回答"
    assert seen["url"].endswith(
        "/accounts/0123456789abcdef0123456789abcdef/"
        "ai/run/@cf/zai-org/glm-4.7-flash"
    )
    assert seen["authorization"] == "Bearer test-token"
    assert '"max_completion_tokens":1024' in seen["body"]
    assert '"chat_template_kwargs":{"enable_thinking":false,"clear_thinking":true}' in seen["body"]
    assert '"role":"user"' in seen["body"]
    assert '"content":"こんにちは"' in seen["body"]
    asyncio.run(provider.close())


def test_cloudflare_provider_maps_rate_limit_response() -> None:
    """Cloudflare HTTP 429 is translated to the shared provider rate-limit error."""
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(429, json={"success": False})
        )
    )
    provider = CloudflareWorkersAIProvider(
        account_id="0123456789abcdef0123456789abcdef",
        api_token="test-token",
        model_name="@cf/zai-org/glm-4.7-flash",
        client=client,
    )

    with pytest.raises(ProviderRateLimitError):
        asyncio.run(provider.generate([ChatMessage(role="user", content="hi")]))

    asyncio.run(provider.close())


def test_cloudflare_provider_requires_account_token_and_workers_model() -> None:
    """Invalid or missing credentials fail before attempting a network request."""
    with pytest.raises(ProviderConfigurationError, match="ACCOUNT_ID"):
        CloudflareWorkersAIProvider(
            account_id="bad",
            api_token="token",
            model_name="@cf/zai-org/glm-4.7-flash",
        )

    with pytest.raises(ProviderConfigurationError, match="API_TOKEN"):
        CloudflareWorkersAIProvider(
            account_id="0123456789abcdef0123456789abcdef",
            api_token="",
            model_name="@cf/zai-org/glm-4.7-flash",
        )

    with pytest.raises(ProviderConfigurationError, match="starting with @cf/"):
        CloudflareWorkersAIProvider(
            account_id="0123456789abcdef0123456789abcdef",
            api_token="token",
            model_name="not-a-workers-ai-model",
        )
