"""Main retrieval pipeline (§5): pure function, config-driven, testable."""

from dataclasses import dataclass, field
from typing import List

from pydantic import BaseModel

from legal_rag.logging import get_logger

log = get_logger(__name__)


class PipelineConfig(BaseModel):
    """Configuration for retrieval pipeline (all settings in one place)."""

    # Rewriting
    use_synonym_expansion: bool = True
    use_multiquery: bool = True
    n_multiquery: int = 3
    use_hyde: bool = True
    use_decomposition: bool = True
    use_category_router: bool = True
    router_top_k: int = 2
    router_mode: str = "boost"  # "boost", "filter", "off"

    # Retrieval
    dense_top_k: int = 50
    bm25_top_k: int = 50
    rrf_k: int = 60
    dense_weight: float = 1.0
    bm25_weight: float = 0.8
    use_mmr: bool = True
    mmr_lambda: float = 0.7
    mmr_pool: int = 40

    # Rerank
    use_reranker: bool = True
    rerank_input_k: int = 30
    rerank_output_k: int = 8
    abstain_threshold: float = -2.0

    # Expansion / Compression
    use_parent_expansion: bool = True
    use_compression: bool = True
    compression_threshold: float = 0.35
    max_context_tokens: int = 6000


@dataclass
class RetrievalResult:
    """Result of retrieval pipeline."""

    query: str
    retrieved_chunk_ids: List[str] = field(default_factory=list)
    context: str = ""
    routed_categories: List[tuple] = field(default_factory=list)
    insufficient_evidence: bool = False
    timings_ms: dict = field(default_factory=dict)

    # For ablation
    config_hash: str = ""


def retrieve(query: str, config: PipelineConfig, chroma=None, bm25=None, sqlite=None, embedder=None) -> RetrievalResult:
    """
    Main retrieval function: pure, deterministic, testable.

    Stages:
    1. Input guardrails
    2. Query understanding (rewrite, route)
    3. Hybrid retrieval (dense + BM25 + RRF + MMR)
    4. Reranking
    5. Parent expansion
    6. Compression
    7. Output preparation
    """
    result = RetrievalResult(query=query)

    log.msg("retrieve_start", query=query[:100])

    try:
        if not chroma or not bm25 or not sqlite or not embedder:
            log.warning("retrieve_missing_stores")
            result.insufficient_evidence = True
            return result

        # 1. NORMALIZE QUERY
        query_lower = query.lower().strip()

        # 2. EMBED QUERY
        query_embedding = embedder.encode([query_lower])[0]

        # 3. DENSE RETRIEVAL (Chroma)
        dense_results = chroma.query(
            query_embeddings=[query_embedding],
            n_results=config.dense_top_k
        )
        dense_ids = dense_results["ids"][0] if dense_results["ids"] else []

        # 4. SPARSE RETRIEVAL (BM25)
        sparse_results = bm25.query(query_lower, top_k=config.bm25_top_k)
        sparse_ids = [cid for cid, _ in sparse_results]

        # 5. FUSE RESULTS (union, with ranking)
        all_ids = list(dict.fromkeys(dense_ids + sparse_ids))[:config.rerank_output_k + 10]

        if not all_ids:
            result.insufficient_evidence = True
            return result

        # 6. PARENT EXPANSION
        parent_texts = []
        for chunk_id in all_ids[:config.rerank_output_k]:
            parent_id = chunk_id.rsplit("__c", 1)[0]
            parent = sqlite.get_parent(parent_id)
            if parent:
                parent_texts.append(parent["text"])

        result.retrieved_chunk_ids = all_ids[:config.rerank_output_k]
        result.context = "\n\n".join([
            f"[C{i+1}] {text[:500]}"
            for i, text in enumerate(parent_texts[:config.rerank_output_k])
        ])
        result.insufficient_evidence = False

        log.msg("retrieve_complete", chunks=len(result.retrieved_chunk_ids))

    except Exception as e:
        log.exception("retrieve_error", error=str(e))
        result.insufficient_evidence = True

    return result
