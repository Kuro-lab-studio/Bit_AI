"""Tests for environment-backed application settings."""

import pytest

from app.core.config import get_settings


def test_settings_parse_log_level_and_comma_separated_origins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Settings normalize log levels and trim empty CORS origin entries."""
    monkeypatch.setenv("BIT_AI_LOG_LEVEL", "debug")
    monkeypatch.setenv(
        "BIT_AI_CORS_ORIGINS", " http://localhost:3000, ,https://example.test "
    )

    settings = get_settings()

    assert settings.log_level == "DEBUG"
    assert settings.cors_origins == (
        "http://localhost:3000",
        "https://example.test",
    )


def test_settings_reject_invalid_log_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid logging configuration fails clearly instead of silently defaulting."""
    monkeypatch.setenv("BIT_AI_LOG_LEVEL", "VERBOSE")

    with pytest.raises(ValueError, match="BIT_AI_LOG_LEVEL"):
        get_settings()
