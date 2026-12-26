"""Logging configuration."""

import logging


def configure_logging(log_level: str) -> None:
    """Configure a consistent application log format."""
    logging.basicConfig(
        level=getattr(logging, log_level),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        force=True,
    )
