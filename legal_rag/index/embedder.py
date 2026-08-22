"""Embedding with SentenceTransformer and disk caching (§4.3)."""

import hashlib
from pathlib import Path
from typing import List

import diskcache
import numpy as np
from sentence_transformers import SentenceTransformer

from legal_rag.config import get_settings
from legal_rag.logging import get_logger

log = get_logger(__name__)


class EmbeddingModel:
    """Wrapper around SentenceTransformer with caching."""

    def __init__(self, model_name: str, cache_dir: Path) -> None:
        """Initialize embedder."""
        self.model_name = model_name
        self.cache = diskcache.Cache(str(cache_dir))
        self.model = SentenceTransformer(model_name)

        log.msg("embedder_init", model=model_name, max_seq_length=self.model.max_seq_length)

    def encode(
        self, texts: List[str], batch_size: int = 256, show_progress: bool = True
    ) -> np.ndarray:
        """
        Encode texts to embeddings with caching.

        Returns: (n_texts, 384) embeddings normalized to unit length
        """
        embeddings = []

        for text in texts:
            # Cache key: hash of (model_name + text)
            cache_key = hashlib.sha256(f"{self.model_name}|{text}".encode()).hexdigest()

            # Check cache
            if cache_key in self.cache:
                emb = self.cache[cache_key]
            else:
                # Encode
                emb = self.model.encode(
                    text,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                )
                # Cache
                self.cache[cache_key] = emb

            embeddings.append(emb)

        return np.array(embeddings, dtype=np.float32)

    def encode_batch(
        self, texts: List[str], batch_size: int = 256, show_progress: bool = True
    ) -> np.ndarray:
        """Encode a batch of texts (more efficient for large batches)."""
        return self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        )

    def get_embedding_dim(self) -> int:
        """Get embedding dimension."""
        return self.model.get_sentence_embedding_dimension()
