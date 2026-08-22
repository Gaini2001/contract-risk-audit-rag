"""ChromaDB collection management (§4.3)."""

from pathlib import Path
from typing import List, Optional

import chromadb
import numpy as np

from legal_rag.config import get_settings
from legal_rag.logging import get_logger

log = get_logger(__name__)


class ChromaStore:
    """Manage ChromaDB collections for chunks and categories."""

    def __init__(self, persist_dir: Path) -> None:
        """Initialize Chroma client."""
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        # Create persistent client
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))

        # Determine HNSW config based on ChromaDB version
        self.hnsw_config = self._get_hnsw_config()

        log.msg("chroma_init", persist_dir=str(self.persist_dir))

    def _get_hnsw_config(self) -> dict:
        """
        Get correct HNSW config for installed ChromaDB version.

        ChromaDB 0.5.x uses metadata={"hnsw:space": ...}
        ChromaDB 1.x uses configuration={"hnsw": {...}}
        """
        try:
            import chromadb

            version = chromadb.__version__
            major_version = int(version.split(".")[0])

            if major_version >= 1:
                return {
                    "configuration": {
                        "hnsw": {
                            "space": "cosine",
                            "ef_construction": 256,
                            "ef_search": 128,
                            "max_neighbors": 32,
                        }
                    }
                }
            else:
                return {
                    "metadata": {
                        "hnsw:space": "cosine",
                        "hnsw:construction_ef": 256,
                        "hnsw:search_ef": 128,
                        "hnsw:M": 32,
                    }
                }
        except Exception as e:
            log.warning("hnsw_config_detection_failed", error=str(e))
            # Default to 1.x config
            return {
                "configuration": {
                    "hnsw": {
                        "space": "cosine",
                        "ef_construction": 256,
                        "ef_search": 128,
                        "max_neighbors": 32,
                    }
                }
            }

    def create_or_get_chunks_collection(self) -> chromadb.Collection:
        """Create or get the cuad_chunks collection."""
        col = self.client.get_or_create_collection(
            name="cuad_chunks",
            embedding_function=None,  # We pass vectors explicitly
            **self.hnsw_config,
        )

        log.msg("chunks_collection_ready", name="cuad_chunks")
        return col

    def create_or_get_categories_collection(self) -> chromadb.Collection:
        """Create or get the cuad_categories collection."""
        col = self.client.get_or_create_collection(
            name="cuad_categories",
            embedding_function=None,
            **self.hnsw_config,
        )

        log.msg("categories_collection_ready", name="cuad_categories")
        return col

    def upsert_chunks(
        self,
        chunk_ids: List[str],
        embeddings: np.ndarray,
        metadatas: List[dict],
        documents: List[str],
        batch_size: int = 512,
    ) -> None:
        """Upsert chunks into the collection."""
        col = self.create_or_get_chunks_collection()

        log.msg("upserting_chunks", total=len(chunk_ids))

        # Batch upsert to avoid memory issues
        for i in range(0, len(chunk_ids), batch_size):
            batch_end = min(i + batch_size, len(chunk_ids))
            batch_ids = chunk_ids[i:batch_end]
            batch_embeddings = embeddings[i:batch_end]
            batch_metadatas = metadatas[i:batch_end]
            batch_documents = documents[i:batch_end]

            col.upsert(
                ids=batch_ids,
                embeddings=batch_embeddings.tolist(),
                metadatas=batch_metadatas,
                documents=batch_documents,
            )

            if i % (batch_size * 5) == 0:
                log.msg("upsert_progress", processed=batch_end, total=len(chunk_ids))

        log.msg("upsert_complete", total=len(chunk_ids))

    def upsert_categories(
        self,
        category_ids: List[str],
        embeddings: np.ndarray,
        documents: List[str],
    ) -> None:
        """Upsert category descriptions."""
        col = self.create_or_get_categories_collection()

        col.upsert(
            ids=category_ids,
            embeddings=embeddings.tolist(),
            documents=documents,
        )

        log.msg("categories_upserted", count=len(category_ids))

    def query(
        self, query_embeddings: List[np.ndarray], n_results: int = 10
    ) -> dict:
        """Query the chunks collection."""
        col = self.create_or_get_chunks_collection()

        results = col.query(
            query_embeddings=[e.tolist() for e in query_embeddings],
            n_results=n_results,
        )

        return results

    def query_categories(self, query_embeddings: List[np.ndarray], n_results: int = 5) -> dict:
        """Query the categories collection."""
        col = self.create_or_get_categories_collection()

        results = col.query(
            query_embeddings=[e.tolist() for e in query_embeddings],
            n_results=n_results,
        )

        return results

    def get_collection_count(self, collection_name: str = "cuad_chunks") -> int:
        """Get number of items in a collection."""
        col = self.client.get_collection(name=collection_name)
        return col.count()
