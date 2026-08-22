#!/usr/bin/env python
"""Embed chunks and build Chroma + BM25 indexes (§4.3, stage 3)."""

import sys
import warnings
import time
from pathlib import Path

# Suppress NLTK directory warnings
warnings.filterwarnings("ignore", message=".*NLTK will not authorize.*")

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from legal_rag.config import get_settings
from legal_rag.index.bm25_store import BM25Store
from legal_rag.index.chroma_store import ChromaStore
from legal_rag.index.embedder import EmbeddingModel
from legal_rag.index.sqlite_store import SQLiteStore
from legal_rag.logging import get_logger

log = get_logger(__name__)


def embed_and_index(
    chunks_path: Path,
    parents_path: Path,
    chroma_path: Path,
    bm25_path: Path,
    sqlite_path: Path,
) -> int:
    """Embed chunks and build indexes."""
    settings = get_settings()

    log.msg("embed_index_start")

    start_time = time.time()

    # Load chunks and parents
    df_chunks = pd.read_parquet(chunks_path)
    df_parents = pd.read_parquet(parents_path)

    log.msg("loaded_data", chunks=len(df_chunks), parents=len(df_parents))

    # Initialize embedder
    embedder = EmbeddingModel(settings.embed_model, Path("data/cache/embeddings"))

    # Prepare chunk texts for embedding (use embed_text which includes context)
    chunk_texts = df_chunks["embed_text"].tolist()
    chunk_ids = df_chunks["chunk_id"].tolist()

    log.msg("embedding_start", total_chunks=len(chunk_texts))

    # Embed chunks in batches
    embeddings = embedder.encode_batch(chunk_texts, batch_size=256, show_progress=True)

    log.msg("embedding_complete", embeddings_shape=embeddings.shape, time_sec=time.time() - start_time)

    # Prepare metadata for Chroma (only serializable fields)
    metadatas = []
    for _, row in df_chunks.iterrows():
        metadata = {
            "contract_id": str(row["contract_id"]),
            "document_name": str(row["document_name"]),
            "section_path": str(row.get("section_path", "")),
            "heading": str(row.get("heading", "")),
            "parent_id": str(row["parent_id"]),
            "char_start": int(row["char_start"]),
            "char_end": int(row["char_end"]),
            "position_pct": float(row.get("position_pct", 0.0)),
            "n_tokens": int(row["n_tokens"]),
            "structure_quality": str(row.get("structure_quality", "high")),
        }
        metadatas.append(metadata)

    # Use display_text for Chroma documents (clean UI text, not embedded text)
    documents = df_chunks["display_text"].tolist()

    # Initialize Chroma and upsert chunks
    chroma = ChromaStore(chroma_path)
    log.msg("upserting_to_chroma", total_chunks=len(chunk_ids))
    chroma.upsert_chunks(chunk_ids, embeddings, metadatas, documents, batch_size=512)

    # Initialize BM25 and build index
    bm25 = BM25Store(bm25_path)
    log.msg("building_bm25_index")
    bm25.build_index(chunk_texts, chunk_ids)
    bm25.save()

    # Initialize SQLite and store parents
    sqlite = SQLiteStore(sqlite_path)
    parents_data = []
    for _, row in df_parents.iterrows():
        parent_id = str(row.get("parent_id", row.get("chunk_id", "")))
        parents_data.append(
            {
                "parent_id": parent_id,
                "contract_id": row["contract_id"],
                "text": row["text"],
                "n_tokens": row["n_tokens"],
            }
        )
    sqlite.insert_parents_batch(parents_data)
    sqlite.close()

    elapsed = time.time() - start_time
    log.msg(
        "embed_index_complete",
        chunks=len(chunk_ids),
        embeddings_dim=embeddings.shape[1],
        time_sec=elapsed,
        rate=len(chunk_ids) / elapsed,
    )

    return 0


def main() -> int:
    """Main entry point."""
    chunks_path = Path("data/processed/chunks_child.parquet")
    parents_path = Path("data/processed/chunks_parent.parquet")
    chroma_path = Path("data/index/chroma")
    bm25_path = Path("data/index/bm25.pkl")
    sqlite_path = Path("data/index/legal_rag.sqlite")

    if not chunks_path.exists():
        log.error("chunks_not_found", path=str(chunks_path))
        return 1

    if not parents_path.exists():
        log.error("parents_not_found", path=str(parents_path))
        return 1

    try:
        return embed_and_index(chunks_path, parents_path, chroma_path, bm25_path, sqlite_path)
    except Exception as e:
        log.exception("embed_index_failed", error=str(e))
        return 1


if __name__ == "__main__":
    sys.exit(main())
