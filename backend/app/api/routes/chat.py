"""Chat endpoint backed by the configured inference provider."""

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.ai.providers.base import (
    AIProvider,
    ChatMessage,
    ProviderConfigurationError,
    ProviderNotReadyError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUpstreamError,
)
from app.ai.providers.factory import create_ai_provider
from app.core.config import get_settings
from app.api.rate_limit import chat_rate_limiter

router = APIRouter()

MAX_MESSAGE_CHARS = 4_000
MAX_HISTORY_MESSAGES = 20
MAX_CONVERSATION_CHARS = 12_000


class HistoryMessage(BaseModel):
    """One prior user or assistant message; clients cannot inject system prompts."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)

    @field_validator("content")
    @classmethod
    def strip_content(cls, value: str) -> str:
        """Reject whitespace-only history messages and normalize surrounding space."""
        normalized = value.strip()
        if not normalized:
            raise ValueError("Message content must not be empty.")
        return normalized


class ChatRequest(BaseModel):
    """Validated chat input with a bounded conversation history."""

    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    history: list[HistoryMessage] = Field(
        default_factory=list,
        max_length=MAX_HISTORY_MESSAGES,
    )

    @field_validator("message")
    @classmethod
    def strip_message(cls, value: str) -> str:
        """Reject whitespace-only messages and normalize surrounding space."""
        normalized = value.strip()
        if not normalized:
            raise ValueError("Message must not be empty.")
        return normalized

    @model_validator(mode="after")
    def validate_conversation_size(self) -> "ChatRequest":
        """Bound total text sent upstream, including the new user message."""
        total_chars = len(self.message) + sum(
            len(item.content) for item in self.history
        )
        if total_chars > MAX_CONVERSATION_CHARS:
            raise ValueError("Conversation is too long.")
        return self


class ChatResponse(BaseModel):
    """Assistant response and non-secret provider metadata."""

    reply: str
    provider: str
    model: str


def get_ai_provider(request: Request) -> AIProvider:
    """Build the provider lazily so health checks work without an API key."""
    provider = getattr(request.app.state, "ai_provider", None)
    if provider is not None:
        return provider

    try:
        provider = create_ai_provider(get_settings())
    except (ProviderConfigurationError, ValueError) as error:
        raise HTTPException(
            status_code=503,
            detail="The selected AI provider is not configured.",
        ) from error

    request.app.state.ai_provider = provider
    return provider


@router.post("/chat", response_model=ChatResponse)
async def create_chat_completion(
    payload: ChatRequest,
    request: Request,
) -> ChatResponse:
    """Generate a reply without logging or returning upstream credentials."""
    provider_override = request.app.dependency_overrides.get(get_ai_provider)
    provider = provider_override() if provider_override is not None else get_ai_provider(request)

    client_key = request.client.host if request.client is not None else "unknown"
    retry_after = chat_rate_limiter.check(client_key)
    if retry_after is not None:
        raise HTTPException(
            status_code=429,
            detail="Too many chat requests. Try again later.",
            headers={"Retry-After": str(retry_after)},
        )

    messages = [
        ChatMessage(role=item.role, content=item.content)
        for item in payload.history
    ]
    messages.append(ChatMessage(role="user", content=payload.message))

    try:
        reply = await provider.generate(messages)
    except ProviderRateLimitError as error:
        raise HTTPException(
            status_code=429,
            detail="The AI service is temporarily rate limited. Try again later.",
        ) from error
    except ProviderTimeoutError as error:
        raise HTTPException(
            status_code=504,
            detail="The AI service took too long to respond.",
        ) from error
    except ProviderConfigurationError as error:
        raise HTTPException(
            status_code=503,
            detail="The selected AI provider is not configured correctly.",
        ) from error
    except ProviderNotReadyError as error:
        raise HTTPException(
            status_code=503,
            detail="Bit AI's own inference engine is not ready yet.",
        ) from error
    except ProviderUpstreamError as error:
        raise HTTPException(
            status_code=502,
            detail="The AI service could not complete the request.",
        ) from error

    return ChatResponse(
        reply=reply,
        provider=provider.provider_name,
        model=provider.model_name,
    )
