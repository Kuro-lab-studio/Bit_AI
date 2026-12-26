"""Construct the configured inference provider."""

from app.ai.providers.base import AIProvider, ProviderConfigurationError
from app.ai.providers.bit_ai_provider import BitAIProvider
from app.ai.providers.cloudflare_workers_ai import CloudflareWorkersAIProvider
from app.ai.providers.groq_provider import GroqProvider
from app.core.config import Settings


def create_ai_provider(settings: Settings) -> AIProvider:
    """Return the provider selected by AI_PROVIDER."""
    if settings.ai_provider == "cloudflare":
        return CloudflareWorkersAIProvider(
            account_id=settings.cloudflare_account_id,
            api_token=settings.cloudflare_api_token,
            model_name=settings.cloudflare_ai_model,
            timeout_seconds=settings.cloudflare_ai_timeout_seconds,
        )
    if settings.ai_provider == "groq":
        return GroqProvider(
            api_key=settings.groq_api_key,
            model_name=settings.groq_model,
            timeout_seconds=settings.groq_timeout_seconds,
        )
    if settings.ai_provider == "bit_ai":
        return BitAIProvider()
    raise ProviderConfigurationError("AI_PROVIDER is not supported.")
