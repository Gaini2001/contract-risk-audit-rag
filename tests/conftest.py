"""Pytest configuration and fixtures."""

import os
import pytest


@pytest.fixture(autouse=True)
def env_setup(monkeypatch):
    """Set up minimal environment for tests."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    monkeypatch.setenv("SEC_USER_AGENT", "Legal Contract RAG/1.0 (test@example.com)")
    monkeypatch.setenv("LOG_LEVEL", "INFO")


@pytest.fixture
def settings():
    """Provide a configured Settings instance for tests."""
    from legal_rag.config import Settings

    return Settings(
        openai_api_key="sk-test-key",
        sec_user_agent="Legal Contract RAG/1.0 (test@example.com)",
    )


@pytest.fixture
def logger():
    """Provide a test logger."""
    from legal_rag.logging import get_logger

    return get_logger("test")
