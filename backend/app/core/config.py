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
    cloudflare_account_id: str
    cloudflare_api_token: str
    cloudflare_ai_model: str
    cloudflare_ai_timeout_seconds: float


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

    ai_provider = os.getenv("AI_PROVIDER", "cloudflare").strip().lower()
    if ai_provider not in {"groq", "cloudflare", "bit_ai"}:
        raise ValueError(
            "AI_PROVIDER must be one of: 'groq', 'cloudflare', or 'bit_ai'."
        )

    groq_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()
    if not groq_model:
        raise ValueError("GROQ_MODEL must not be empty.")

    try:
        groq_timeout_seconds = float(os.getenv("GROQ_TIMEOUT_SECONDS", "45"))
    except ValueError as error:
        raise ValueError("GROQ_TIMEOUT_SECONDS must be a positive number.") from error
    if not 1 <= groq_timeout_seconds <= 120:
        raise ValueError("GROQ_TIMEOUT_SECONDS must be between 1 and 120.")

    cloudflare_ai_model = os.getenv(
        "CLOUDFLARE_AI_MODEL", "@cf/zai-org/glm-4.7-flash"
    ).strip()
    if not cloudflare_ai_model:
        raise ValueError("CLOUDFLARE_AI_MODEL must not be empty.")

    try:
        cloudflare_ai_timeout_seconds = float(
            os.getenv("CLOUDFLARE_AI_TIMEOUT_SECONDS", "60")
        )
    except ValueError as error:
        raise ValueError(
            "CLOUDFLARE_AI_TIMEOUT_SECONDS must be a positive number."
        ) from error
    if not 1 <= cloudflare_ai_timeout_seconds <= 120:
        raise ValueError(
            "CLOUDFLARE_AI_TIMEOUT_SECONDS must be between 1 and 120."
        )

    return Settings(
        log_level=log_level,
        cors_origins=cors_origins,
        ai_provider=ai_provider,
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=groq_model,
        groq_timeout_seconds=groq_timeout_seconds,
        cloudflare_account_id=os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip(),
        cloudflare_api_token=os.getenv("CLOUDFLARE_API_TOKEN", "").strip(),
        cloudflare_ai_model=cloudflare_ai_model,
        cloudflare_ai_timeout_seconds=cloudflare_ai_timeout_seconds,
    )
