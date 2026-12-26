"""Environment-backed application settings."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    log_level: str
    cors_origins: tuple[str, ...]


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
    cors_origins = tuple(origin.strip() for origin in origins.split(",") if origin.strip())
    return Settings(log_level=log_level, cors_origins=cors_origins)
