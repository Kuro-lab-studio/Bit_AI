"""Tests for environment-backed application settings."""

import pytest

from app.core.config import get_settings


def test_settings_parse_groq_and_cloudflare_provider_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Settings normalize provider choices and read both providers' secrets."""
    monkeypatch.setenv("BIT_AI_LOG_LEVEL", "debug")
    monkeypatch.setenv(
        "BIT_AI_CORS_ORIGINS", " http://localhost:3000, ,https://example.test "
    )
    monkeypatch.setenv("AI_PROVIDER", "GROQ")
    monkeypatch.setenv("GROQ_API_KEY", " test-key ")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("GROQ_TIMEOUT_SECONDS", "30")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", " 0123456789abcdef0123456789abcdef ")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", " cf-test-token ")
    monkeypatch.setenv("CLOUDFLARE_AI_MODEL", "@cf/zai-org/glm-4.7-flash")
    monkeypatch.setenv("CLOUDFLARE_AI_TIMEOUT_SECONDS", "75")

    settings = get_settings()

    assert settings.log_level == "DEBUG"
    assert settings.cors_origins == (
        "http://localhost:3000",
        "https://example.test",
    )
    assert settings.ai_provider == "groq"
    assert settings.groq_api_key == "test-key"
    assert settings.groq_model == "openai/gpt-oss-20b"
    assert settings.groq_timeout_seconds == 30
    assert settings.cloudflare_account_id == "0123456789abcdef0123456789abcdef"
    assert settings.cloudflare_api_token == "cf-test-token"
    assert settings.cloudflare_ai_model == "@cf/zai-org/glm-4.7-flash"
    assert settings.cloudflare_ai_timeout_seconds == 75


def test_settings_default_to_cloudflare_workers_ai(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The intended default is Cloudflare while credentials remain optional at startup."""
    monkeypatch.delenv("AI_PROVIDER", raising=False)
    settings = get_settings()

    assert settings.ai_provider == "cloudflare"
    assert settings.cloudflare_ai_model == "@cf/zai-org/glm-4.7-flash"


def test_settings_reject_invalid_log_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid logging configuration fails clearly instead of silently defaulting."""
    monkeypatch.setenv("BIT_AI_LOG_LEVEL", "VERBOSE")

    with pytest.raises(ValueError, match="BIT_AI_LOG_LEVEL"):
        get_settings()


def test_settings_reject_invalid_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the explicitly supported provider names are accepted."""
    monkeypatch.setenv("AI_PROVIDER", "unknown")

    with pytest.raises(ValueError, match="AI_PROVIDER"):
        get_settings()


def test_settings_reject_invalid_groq_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Groq provider timeout must remain in its supported range."""
    monkeypatch.setenv("GROQ_TIMEOUT_SECONDS", "0")

    with pytest.raises(ValueError, match="GROQ_TIMEOUT_SECONDS"):
        get_settings()


def test_settings_reject_invalid_cloudflare_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cloudflare provider timeout must remain in its supported range."""
    monkeypatch.setenv("CLOUDFLARE_AI_TIMEOUT_SECONDS", "0")

    with pytest.raises(ValueError, match="CLOUDFLARE_AI_TIMEOUT_SECONDS"):
        get_settings()
