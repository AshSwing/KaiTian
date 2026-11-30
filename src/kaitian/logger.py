from collections.abc import Mapping
from typing import Any

from loguru import logger

logger.disable(__package__)


def formatter(record: Mapping[str, Any]) -> str:
    """Format Loguru records and append non-empty extra context."""

    log_format = (
        "<green>{time:HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
        "<level>{message}</level>"
    )
    exception = record.get("exception")
    exception_text = ""
    if exception is not None and exception.value is not None:
        exception_type = exception.type
        exception_text = (
            f"{exception_type.__module__}.{exception_type.__qualname__}: "
            f"{exception.value}"
        )
        exception_text = (
            exception_text.replace("\n", "\\n")
            .replace("\r", "\\r")
            .replace("{", "{{")
            .replace("}", "}}")
        )
    exception_suffix = f"\n{exception_text}" if exception_text else ""
    extra = record.get("extra")
    if not extra:
        return f"{log_format}{exception_suffix}\n"

    context = ", ".join(
        f"{key}={value}".replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("{", "{{")
        .replace("}", "}}")
        for key, value in extra.items()
    )
    return f"{log_format}\n<light-black>context: {context}</light-black>{exception_suffix}\n"


__all__ = ["formatter"]
