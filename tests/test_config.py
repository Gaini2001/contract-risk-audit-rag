"""Tests for configuration validation."""

import os
import pytest
from pydantic import ValidationError

from legal_rag.config import Settings


def test_valid_settings():
    """Test that valid settings load successfully."""
    settings = Settings(
        openai_api_key="sk-test-key",
        sec_user_agent="Legal Contract RAG/1.0 (test@example.com)",
    )
    assert settings.openai_api_key == "sk-test-key"
    assert settings.llm_model == "gpt-5-nano"
    assert settings.log_level == "INFO"


def test_missing_openai_key():
    """Test that missing OpenAI key raises validation error."""
    with pytest.raises(ValueError, match="OPENAI_API_KEY is required"):
        Settings(sec_user_agent="Legal Contract RAG/1.0 (test@example.com)")


def test_invalid_sec_user_agent():
    """Test that invalid SEC user agent raises validation error."""
    with pytest.raises(ValueError, match="SEC_USER_AGENT must be customized"):
        Settings(
            openai_api_key="sk-test-key",
            sec_user_agent="Legal Contract RAG/1.0 (you@example.com)",
        )


def test_judge_2_requires_model():
    """Test that judge_2_provider requires judge_2_model."""
    with pytest.raises(ValueError, match="JUDGE_2_MODEL is required"):
        Settings(
            openai_api_key="sk-test-key",
            sec_user_agent="Legal Contract RAG/1.0 (test@example.com)",
            judge_2_provider="gemini",
        )


def test_gemini_judge_requires_key():
    """Test that Gemini judge requires Google API key."""
    with pytest.raises(ValueError, match="GOOGLE_API_KEY is required"):
        Settings(
            openai_api_key="sk-test-key",
            sec_user_agent="Legal Contract RAG/1.0 (test@example.com)",
            judge_2_provider="gemini",
            judge_2_model="gemini-2.0-flash",
        )


def test_groq_judge_requires_key():
    """Test that Groq judge requires Groq API key."""
    with pytest.raises(ValueError, match="GROQ_API_KEY is required"):
        Settings(
            openai_api_key="sk-test-key",
            sec_user_agent="Legal Contract RAG/1.0 (test@example.com)",
            judge_2_provider="groq",
            judge_2_model="llama-3-70b",
        )


def test_caselaw_requires_token():
    """Test that case law requires CourtListener token."""
    with pytest.raises(ValueError, match="COURTLISTENER_TOKEN is required"):
        Settings(
            openai_api_key="sk-test-key",
            sec_user_agent="Legal Contract RAG/1.0 (test@example.com)",
            enable_caselaw=True,
        )


def test_settings_from_env(monkeypatch):
    """Test that settings load from environment variables."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
    monkeypatch.setenv("SEC_USER_AGENT", "Legal Contract RAG/1.0 (env@example.com)")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    settings = Settings()
    assert settings.openai_api_key == "sk-from-env"
    assert settings.log_level == "DEBUG"
