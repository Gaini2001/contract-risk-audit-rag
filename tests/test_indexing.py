"""Tests for indexing components."""

import tempfile
from pathlib import Path

import numpy as np
import pytest

from legal_rag.index.bm25_store import BM25Store
from legal_rag.index.embedder import EmbeddingModel
from legal_rag.index.sqlite_store import SQLiteStore


def test_embedder_init():
    """Test embedder initialization."""
    with tempfile.TemporaryDirectory() as tmpdir:
        embedder = EmbeddingModel(
            "sentence-transformers/all-MiniLM-L6-v2", Path(tmpdir)
        )
        assert embedder.model_name == "sentence-transformers/all-MiniLM-L6-v2"
        assert embedder.get_embedding_dim() == 384


def test_embedder_encode():
    """Test encoding a single text."""
    with tempfile.TemporaryDirectory() as tmpdir:
        embedder = EmbeddingModel(
            "sentence-transformers/all-MiniLM-L6-v2", Path(tmpdir)
        )
        text = "The parties agree to terminate the contract upon written notice."
        embeddings = embedder.encode([text], batch_size=1)

        assert embeddings.shape == (1, 384)
        assert np.all(np.isfinite(embeddings))


def test_embedder_batch_encode():
    """Test batch encoding."""
    with tempfile.TemporaryDirectory() as tmpdir:
        embedder = EmbeddingModel(
            "sentence-transformers/all-MiniLM-L6-v2", Path(tmpdir)
        )
        texts = [
            "Governing law is New York law.",
            "Non-compete duration is two years.",
            "Liability cap is one million dollars.",
        ]
        embeddings = embedder.encode_batch(texts, batch_size=2)

        assert embeddings.shape == (3, 384)
        assert np.all(np.isfinite(embeddings))


def test_embedder_caching():
    """Test that embeddings are cached."""
    with tempfile.TemporaryDirectory() as tmpdir:
        embedder = EmbeddingModel(
            "sentence-transformers/all-MiniLM-L6-v2", Path(tmpdir)
        )
        text = "This is a test sentence for caching."

        # First encode
        emb1 = embedder.encode([text], batch_size=1)

        # Second encode (should come from cache)
        emb2 = embedder.encode([text], batch_size=1)

        assert np.allclose(emb1, emb2)


def test_bm25_tokenization():
    """Test BM25 tokenization."""
    with tempfile.TemporaryDirectory() as tmpdir:
        bm25 = BM25Store(Path(tmpdir) / "index.pkl")

        text = "The parties agree to NOT compete without consent."
        tokens = bm25.tokenize(text)

        assert "the" not in tokens  # Stopword removed
        assert "not" in tokens  # Legal-critical word preserved
        assert "parties" in tokens


def test_bm25_build_and_query():
    """Test BM25 index building and querying."""
    with tempfile.TemporaryDirectory() as tmpdir:
        bm25 = BM25Store(Path(tmpdir) / "index.pkl")

        texts = [
            "The company must maintain confidentiality.",
            "Non-compete clause is effective for two years.",
            "Governing law is New York.",
        ]
        chunk_ids = ["c1", "c2", "c3"]

        bm25.build_index(texts, chunk_ids)

        results = bm25.query("confidentiality", top_k=2)

        assert len(results) > 0
        # First result should be the confidentiality clause
        assert results[0][0] == "c1"


def test_bm25_save_load():
    """Test saving and loading BM25 index."""
    with tempfile.TemporaryDirectory() as tmpdir:
        index_path = Path(tmpdir) / "index.pkl"

        bm25_1 = BM25Store(index_path)
        texts = ["Confidential information", "Non-compete clause"]
        chunk_ids = ["c1", "c2"]
        bm25_1.build_index(texts, chunk_ids)
        bm25_1.save()

        # Load in new instance
        bm25_2 = BM25Store(index_path)
        assert bm25_2.load()
        assert bm25_2.chunk_ids == chunk_ids


def test_sqlite_init():
    """Test SQLite store initialization."""
    with tempfile.TemporaryDirectory() as tmpdir:
        sqlite = SQLiteStore(Path(tmpdir) / "test.db")
        sqlite.close()
        # Tables should be created
        assert (Path(tmpdir) / "test.db").exists()


def test_sqlite_parents_crud():
    """Test parent CRUD operations."""
    with tempfile.TemporaryDirectory() as tmpdir:
        sqlite = SQLiteStore(Path(tmpdir) / "test.db")

        parents = [
            {
                "parent_id": "p1",
                "contract_id": "c1",
                "text": "Parent text 1",
                "n_tokens": 100,
            },
            {
                "parent_id": "p2",
                "contract_id": "c1",
                "text": "Parent text 2",
                "n_tokens": 200,
            },
        ]

        sqlite.insert_parents_batch(parents)

        retrieved = sqlite.get_parent("p1")
        assert retrieved is not None
        assert retrieved["text"] == "Parent text 1"

        sqlite.close()


def test_sqlite_gold_spans_crud():
    """Test gold spans CRUD operations."""
    with tempfile.TemporaryDirectory() as tmpdir:
        sqlite = SQLiteStore(Path(tmpdir) / "test.db")

        gold_spans = [
            {
                "query_id": "q1",
                "contract_id": "c1",
                "category": "Governing Law",
                "gold_spans_start": 100,
                "gold_spans_end": 200,
                "gold_chunk_ids": "ch1|ch2",
                "gold_parent_ids": "p1",
                "normalized_answer": "New York",
                "is_answerable": True,
            }
        ]

        sqlite.insert_gold_spans_batch(gold_spans)

        retrieved = sqlite.get_gold_span("q1")
        assert retrieved is not None
        assert retrieved["category"] == "Governing Law"

        sqlite.close()
