"""Configuration management using pydantic-settings."""

from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Single source of truth for all configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- LLM (required) ---
    openai_api_key: str = Field(default="", description="OpenAI API key")
    llm_model: str = Field(default="gpt-5-nano", description="Main LLM model")
    llm_fallback_model: str = Field(default="gpt-4.1-mini", description="Fallback model")
    llm_temperature: float = Field(default=0.1, description="LLM temperature (0-1)")
    llm_max_output_tokens: int = Field(default=1200, description="Max output tokens")

    # --- Judge ensemble ---
    judge_1_model: str = Field(default="gpt-5-nano", description="Primary judge model")
    judge_2_provider: Literal["gemini", "groq", ""] = Field(
        default="", description="Secondary judge provider"
    )
    judge_2_model: str = Field(default="", description="Secondary judge model")
    google_api_key: str = Field(default="", description="Google API key for Gemini")
    groq_api_key: str = Field(default="", description="Groq API key")

    # --- Embeddings (local, no key) ---
    embed_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="Embedding model",
    )
    rerank_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="Reranking model",
    )
    embed_device: Literal["auto", "cpu", "cuda", "mps"] = Field(
        default="auto", description="Device for embeddings"
    )

    # --- Stores ---
    chroma_path: str = Field(default="./data/index/chroma", description="Chroma DB path")
    sqlite_path: str = Field(default="./data/index/legal_rag.sqlite", description="SQLite DB path")
    bm25_path: str = Field(default="./data/index/bm25.pkl", description="BM25 index path")

    # --- Free APIs ---
    tavily_api_key: str = Field(default="", description="Tavily Search API key (optional)")
    govinfo_api_key: str = Field(default="", description="GovInfo API key from api.data.gov")
    sec_user_agent: str = Field(
        default="ContractRAG/1.0 (you@example.com)",
        description="User-Agent for SEC EDGAR requests (required)",
    )
    courtlistener_token: str = Field(default="", description="CourtListener API token")
    enable_caselaw: bool = Field(default=False, description="Enable case law verification")

    # --- Tracing ---
    trace_backend: str = Field(
        default="jsonl,openai",
        description="Comma-separated list of tracing backends (jsonl, openai, otel)",
    )
    openai_agents_disable_tracing: int = Field(
        default=0, description="Set to 1 to disable OpenAI tracing"
    )
    trace_dir: str = Field(default="./data/traces", description="Trace output directory")

    # --- Service ---
    api_base_url: str = Field(default="http://localhost:8000", description="API base URL")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO", description="Logging level"
    )
    enable_tools: bool = Field(default=True, description="Enable tool calling")

    # --- Additional (derived) ---
    environment: Literal["development", "production"] = Field(
        default="development", description="Environment"
    )

    @model_validator(mode="after")
    def validate_required_keys(self) -> "Settings":
        """Validate that required keys are present."""
        if not self.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY is required. Set it in .env or environment variables."
            )
        if not self.sec_user_agent or self.sec_user_agent == "ContractRAG/1.0 (you@example.com)":
            raise ValueError(
                "SEC_USER_AGENT must be customized. Update .env with your contact info (required by SEC)."
            )
        if self.enable_caselaw and not self.courtlistener_token:
            raise ValueError(
                "COURTLISTENER_TOKEN is required when ENABLE_CASELAW=true. "
                "Note: CourtListener API access is now membership-based; "
                "verify current terms at courtlistener.com/api/rest/v4/"
            )
        if self.judge_2_provider and not self.judge_2_model:
            raise ValueError(
                f"JUDGE_2_MODEL is required when JUDGE_2_PROVIDER={self.judge_2_provider}"
            )
        if self.judge_2_provider == "gemini" and not self.google_api_key:
            raise ValueError("GOOGLE_API_KEY is required for Gemini judge")
        if self.judge_2_provider == "groq" and not self.groq_api_key:
            raise ValueError("GROQ_API_KEY is required for Groq judge")
        return self


def get_settings() -> Settings:
    """Get or create the global settings instance."""
    return Settings()
