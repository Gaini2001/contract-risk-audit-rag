"""Tests for logging setup."""

from legal_rag.logging import get_logger, setup_logging


def test_logging_setup():
    """Test that logging can be set up without errors."""
    try:
        setup_logging()
    except Exception as e:
        pytest.fail(f"Logging setup failed: {e}")


def test_get_logger():
    """Test that logger can be retrieved."""
    logger = get_logger("test_module")
    assert logger is not None
    assert hasattr(logger, "msg")


def test_logger_msg():
    """Test that logger can emit messages."""
    logger = get_logger("test_module")
    try:
        logger.msg("test_message", key="value")
    except Exception as e:
        pytest.fail(f"Logger message failed: {e}")


import pytest
