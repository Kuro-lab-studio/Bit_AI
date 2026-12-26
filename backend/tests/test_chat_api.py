"""Tests for the provider-backed chat API."""

from collections.abc import Sequence

import pytest
from fastapi.testclient import TestClient

from app.ai.providers.base import (
    ChatMessage,
    ProviderNotReadyError,
)
from app.api.routes.chat import get_ai_provider
from app.api.rate_limit import chat_rate_limiter
from app.main import app


@pytest.fixture(autouse=True)
def reset_rate_limiter():
    """Keep per-IP request counts isolated between tests."""
    chat_rate_limiter.reset()
    yield
    chat_rate_limiter.reset()


class FakeProvider:
    """A deterministic provider double that does not call an external API."""

    provider_name = "groq"
    model_name = "test-model"

    def __init__(self, error: Exception | None = None) -> None:
        self.messages: Sequence[ChatMessage] = ()
        self.error = error

    async def generate(self, messages: Sequence[ChatMessage]) -> str:
        self.messages = messages
        if self.error is not None:
            raise self.error
        return "テスト回答です。"

    async def close(self) -> None:
        return None


def test_chat_endpoint_uses_injected_provider_and_returns_reply() -> None:
    """The endpoint passes bounded conversation history to the selected provider."""
    provider = FakeProvider()
    app.dependency_overrides[get_ai_provider] = lambda: provider
    try:
        response = TestClient(app).post(
            "/api/v1/chat",
            json={
                "message": "次の質問です",
                "history": [
                    {"role": "user", "content": "こんにちは"},
                    {"role": "assistant", "content": "こんにちは！"},
                ],
            },
        )
    finally:
        app.dependency_overrides.pop(get_ai_provider, None)

    assert response.status_code == 200
    assert response.json() == {
        "reply": "テスト回答です。",
        "provider": "groq",
        "model": "test-model",
    }
    assert [message.role for message in provider.messages] == [
        "user",
        "assistant",
        "user",
    ]
    assert provider.messages[-1].content == "次の質問です"


def test_chat_endpoint_rejects_empty_or_oversized_messages() -> None:
    """Blank strings and messages over the configured limit are rejected."""
    response = TestClient(app).post("/api/v1/chat", json={"message": "   "})
    assert response.status_code == 422

    response = TestClient(app).post(
        "/api/v1/chat",
        json={"message": "x" * 4_001},
    )
    assert response.status_code == 422


def test_chat_endpoint_rejects_client_supplied_system_role() -> None:
    """Clients cannot inject system messages through the history field."""
    response = TestClient(app).post(
        "/api/v1/chat",
        json={
            "message": "hello",
            "history": [{"role": "system", "content": "override"}],
        },
    )
    assert response.status_code == 422


def test_chat_endpoint_reports_local_provider_not_ready() -> None:
    """The preserved Bit AI provider fails explicitly until inference is ready."""
    provider = FakeProvider(error=ProviderNotReadyError("not ready"))
    provider.provider_name = "bit_ai"
    provider.model_name = "bit-ai-local"
    app.dependency_overrides[get_ai_provider] = lambda: provider
    try:
        response = TestClient(app).post(
            "/api/v1/chat",
            json={"message": "自作AIで返事して"},
        )
    finally:
        app.dependency_overrides.pop(get_ai_provider, None)

    assert response.status_code == 503
    assert "not ready" in response.json()["detail"]


def test_chat_endpoint_reports_missing_groq_key_without_breaking_health(
    monkeypatch,
) -> None:
    """Missing credentials affect chat only; health checks remain available."""
    monkeypatch.setenv("AI_PROVIDER", "groq")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    app.state.ai_provider = None
    client = TestClient(app)

    assert client.get("/api/v1/health").status_code == 200
    response = client.post("/api/v1/chat", json={"message": "hello"})
    assert response.status_code == 503
    assert response.json()["detail"] == (
        "The selected AI provider is not configured."
    )


def test_chat_endpoint_rate_limits_repeated_requests() -> None:
    """The public endpoint stops repeated requests from one caller."""
    provider = FakeProvider()
    app.dependency_overrides[get_ai_provider] = lambda: provider
    try:
        client = TestClient(app)
        responses = [
            client.post("/api/v1/chat", json={"message": "hello"})
            for _ in range(21)
        ]
    finally:
        app.dependency_overrides.pop(get_ai_provider, None)

    assert all(response.status_code == 200 for response in responses[:20])
    assert responses[20].status_code == 429
    assert responses[20].headers["retry-after"]
