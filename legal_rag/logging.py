"""Structured JSON logging using structlog."""

import logging
import sys
from typing import Any

import structlog

from legal_rag.config import get_settings


def setup_logging() -> None:
    """Configure structlog and standard logging."""
    settings = get_settings()

    # Standard logging configuration
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, settings.log_level),
    )

    # structlog configuration
    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            structlog.stdlib.PositionalArgumentsFormatter(),
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.UnicodeDecoder(),
            structlog.processors.JSONRenderer(),
        ],
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> Any:
    """Get a structlog logger."""
    return structlog.get_logger(name)


class LogContext:
    """Context manager for adding context to logs."""

    def __init__(self, **context: Any) -> None:
        """Initialize with context fields."""
        self.context = context
        self.logger = get_logger(__name__)

    def __enter__(self) -> "LogContext":
        """Enter context."""
        self.logger.msg("context_enter", **self.context)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Exit context."""
        if exc_type is not None:
            self.logger.exception("context_exception", exc_info=(exc_type, exc_val, exc_tb))
        else:
            self.logger.msg("context_exit", **self.context)


# Initialize on import
setup_logging()
