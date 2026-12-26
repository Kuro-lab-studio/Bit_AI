"""Tests for environment-backed application settings."""

import pytest

from app.core.config import get_settings


def test_settings_parse_log_level_origins_and_groq_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Settings normalize simple values and read provider credentials securely."""
    monkeypatch.setenv("BIT_AI_LOG_LEVEL", "debug")
    monkeypatch.setenv(
        "BIT_AI_CORS_ORIGINS", " http://localhost:3000, ,https://example.test "
    )
    monkeypatch.setenv("AI_PROVIDER", "GROQ")
    monkeypatch.setenv("GROQ_API_KEY", " test-key ")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("GROQ_TIMEOUT_SECONDS", "30")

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
    """Provider timeouts stay within a safe finite range."""
    monkeypatch.setenv("GROQ_TIMEOUT_SECONDS", "0")

    with pytest.raises(ValueError, match="GROQ_TIMEOUT_SECONDS"):
        get_settings()
