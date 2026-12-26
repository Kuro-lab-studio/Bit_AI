"""Environment-backed application settings."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    log_level: str
    cors_origins: tuple[str, ...]
    ai_provider: str
    groq_api_key: str
    groq_model: str
    groq_timeout_seconds: float


def get_settings() -> Settings:
    """Build settings from the process environment."""
    log_level = os.getenv("BIT_AI_LOG_LEVEL", "INFO").upper()
    valid_log_levels = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"}
    if log_level not in valid_log_levels:
        raise ValueError(
            "BIT_AI_LOG_LEVEL must be one of: "
            + ", ".join(sorted(valid_log_levels))
        )

    origins = os.getenv("BIT_AI_CORS_ORIGINS", "http://localhost:3000")
    cors_origins = tuple(
        origin.strip() for origin in origins.split(",") if origin.strip()
    )

    ai_provider = os.getenv("AI_PROVIDER", "groq").strip().lower()
    if ai_provider not in {"groq", "bit_ai"}:
        raise ValueError("AI_PROVIDER must be either 'groq' or 'bit_ai'.")

    groq_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()
    if not groq_model:
        raise ValueError("GROQ_MODEL must not be empty.")

    try:
        groq_timeout_seconds = float(os.getenv("GROQ_TIMEOUT_SECONDS", "45"))
    except ValueError as error:
        raise ValueError("GROQ_TIMEOUT_SECONDS must be a positive number.") from error
    if not 1 <= groq_timeout_seconds <= 120:
        raise ValueError("GROQ_TIMEOUT_SECONDS must be between 1 and 120.")

    return Settings(
        log_level=log_level,
        cors_origins=cors_origins,
        ai_provider=ai_provider,
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=groq_model,
        groq_timeout_seconds=groq_timeout_seconds,
    )
