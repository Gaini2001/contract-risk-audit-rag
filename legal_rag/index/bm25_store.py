"""BM25 indexing with legal tokenizer (§4.3)."""

import pickle
from pathlib import Path
from typing import List

import nltk
from rank_bm25 import BM25Okapi

from legal_rag.logging import get_logger

log = get_logger(__name__)

# Legal-critical stopwords that must NOT be removed
LEGAL_CRITICAL_WORDS = {
    "not",
    "no",
    "nor",
    "unless",
    "except",
    "shall",
    "may",
    "must",
    "without",
}


class BM25Store:
    """BM25 index with legal-aware tokenization."""

    def __init__(self, index_path: Path) -> None:
        """Initialize BM25 store."""
        self.index_path = Path(index_path)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)

        # Load stopwords
        try:
            self.stopwords = set(nltk.corpus.stopwords.words("english"))
        except LookupError:
            nltk.download("stopwords", quiet=True)
            self.stopwords = set(nltk.corpus.stopwords.words("english"))

        # Remove legal-critical words from stopwords
        self.stopwords -= LEGAL_CRITICAL_WORDS

        self.bm25 = None
        self.chunk_ids = []

    def tokenize(self, text: str) -> List[str]:
        """Tokenize text for BM25 (legal-aware)."""
        # Lowercase
        text = text.lower()

        # Strip punctuation except § and - in words
        import re

        text = re.sub(r"[^\w\s§-]", " ", text)

        # Split on whitespace
        tokens = text.split()

        # Remove stopwords (except legal-critical)
        tokens = [t for t in tokens if t not in self.stopwords and len(t) > 1]

        return tokens

    def build_index(self, texts: List[str], chunk_ids: List[str]) -> None:
        """Build BM25 index from texts."""
        log.msg("bm25_build_start", total_texts=len(texts))

        # Tokenize all texts
        corpus_tokens = [self.tokenize(text) for text in texts]

        # Build BM25
        self.bm25 = BM25Okapi(corpus_tokens, k1=1.2, b=0.75)
        self.chunk_ids = chunk_ids

        log.msg("bm25_index_built", total_docs=len(corpus_tokens))

    def query(self, query_text: str, top_k: int = 50) -> List[tuple]:
        """
        Query BM25 index.

        Returns: [(chunk_id, score), ...]
        """
        if self.bm25 is None:
            return []

        query_tokens = self.tokenize(query_text)

        # Get scores
        scores = self.bm25.get_scores(query_tokens)

        # Sort by score
        scored_results = [(self.chunk_ids[i], scores[i]) for i in range(len(self.chunk_ids))]
        scored_results.sort(key=lambda x: -x[1])

        return scored_results[:top_k]

    def save(self) -> None:
        """Save index to disk."""
        if self.bm25 is None:
            log.warning("bm25_save_no_index")
            return

        data = {
            "bm25": self.bm25,
            "chunk_ids": self.chunk_ids,
        }

        with open(self.index_path, "wb") as f:
            pickle.dump(data, f)

        log.msg("bm25_saved", path=str(self.index_path), size_bytes=self.index_path.stat().st_size)

    def load(self) -> bool:
        """Load index from disk."""
        if not self.index_path.exists():
            log.warning("bm25_load_not_found", path=str(self.index_path))
            return False

        try:
            with open(self.index_path, "rb") as f:
                data = pickle.load(f)

            self.bm25 = data["bm25"]
            self.chunk_ids = data["chunk_ids"]

            log.msg("bm25_loaded", path=str(self.index_path), docs=len(self.chunk_ids))
            return True

        except Exception as e:
            log.exception("bm25_load_failed", error=str(e))
            return False
