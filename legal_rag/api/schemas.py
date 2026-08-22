"""Request/response schemas for API (§10.2)."""

from typing import List, Optional

from pydantic import BaseModel, Field


class Citation(BaseModel):
    """Citation marker linking answer to source."""

    marker: str = Field(description="[C1], [C2], etc.")
    chunk_id: str
    contract_id: str
    document_name: str
    section_path: str
    char_start: int
    char_end: int
    text: str
    rerank_score: float
    supports: Optional[bool] = None  # From output rail O2
    evidence_quote: Optional[str] = None


class QueryRequest(BaseModel):
    """Request to /v1/query endpoint."""

    query: str = Field(description="User question about contracts")
    contract_id: Optional[str] = None  # Optional filter
    session_id: Optional[str] = None


class QueryResponse(BaseModel):
    """Response from /v1/query endpoint."""

    answer_markdown: str
    citations: List[Citation]
    confidence: str  # "high", "medium", "low"
    caveats: List[str]
    unanswered_aspects: List[str]
    insufficient_evidence: bool
    routed_categories: List[tuple]  # [(category, score), ...]
    query_variants: List[str]  # From multiquery
    tools_used: List[str]
    guardrails_fired: List[str]
    trace_id: str
    timings_ms: dict  # Stage timings
    cost_usd: float
    disclaimer: str


class ContractMetadata(BaseModel):
    """Contract metadata."""

    contract_id: str
    document_name: str
    parties: List[str]
    agreement_date: Optional[str]
    effective_date: Optional[str]
    expiration_date: Optional[str]
    governing_law: str
    contract_type: str
    n_chars: int
    n_tokens: int
    has_redactions: bool


class AnalyzeRequest(BaseModel):
    """Request to /v1/analyze endpoint (full 41-category sweep)."""

    contract_id: str


class AnalyzeResponse(BaseModel):
    """Response from /v1/analyze (risk dashboard)."""

    job_id: str
    contract_id: str
    status: str  # "pending", "running", "complete", "failed"
    risk_score: Optional[float] = None
    category_results: Optional[dict] = None  # {category: result}
    error: Optional[str] = None


class CompareRequest(BaseModel):
    """Request to /v1/compare endpoint."""

    contract_id_1: str
    contract_id_2: str
    categories: Optional[List[str]] = None  # Subset of 41


class EvalRunRequest(BaseModel):
    """Request to /v1/eval/run endpoint."""

    query_set: str  # "templated", "paraphrased", "negative", etc.
    config_overrides: Optional[dict] = None


class HealthResponse(BaseModel):
    """Response from /healthz."""

    status: str  # "ok", "degraded", "error"
    models_loaded: bool
    chroma_ready: bool
    bm25_ready: bool
    message: str = ""


class UploadContractRequest(BaseModel):
    """Request to /v1/upload endpoint for custom contracts."""

    contract_name: str = Field(description="Display name or title of custom contract")
    contract_text: str = Field(description="Full text content of contract")


class UploadContractResponse(BaseModel):
    """Response from /v1/upload endpoint."""

    contract_id: str
    status: str
    num_parent_chunks: int
    num_child_chunks: int
    message: str

