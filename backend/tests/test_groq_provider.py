"""Unit tests for the Groq adapter using a fake SDK client."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.ai.providers.base import ChatMessage, ProviderConfigurationError
from app.ai.providers.groq_provider import GroqProvider


def test_groq_provider_sends_chat_messages_and_returns_content() -> None:
    """The adapter sends only chat fields and returns the assistant text."""
    create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="  Groqからの回答  ")
                )
            ]
        )
    )
    close = AsyncMock()
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=create)
        ),
        close=close,
    )
    provider = GroqProvider(
        api_key="",
        model_name="openai/gpt-oss-20b",
        client=fake_client,  # type: ignore[arg-type]
    )

    result = asyncio.run(
        provider.generate(
            [
                ChatMessage(role="user", content="こんにちは"),
                ChatMessage(role="assistant", content="こんにちは！"),
            ]
        )
    )

    assert result == "Groqからの回答"
    create.assert_awaited_once()
    kwargs = create.await_args.kwargs
    assert kwargs["model"] == "openai/gpt-oss-20b"
    assert kwargs["messages"] == [
        {"role": "user", "content": "こんにちは"},
        {"role": "assistant", "content": "こんにちは！"},
    ]
    assert kwargs["max_completion_tokens"] == 1024
    assert kwargs["stream"] is False

    asyncio.run(provider.close())
    close.assert_awaited_once()


def test_groq_provider_rejects_missing_key_without_injected_client() -> None:
    """Production construction cannot proceed without a server-side key."""
    with pytest.raises(ProviderConfigurationError, match="GROQ_API_KEY"):
        GroqProvider(api_key="", model_name="openai/gpt-oss-20b")
