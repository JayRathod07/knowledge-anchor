"""
app/services/vector_store.py
─────────────────────────────
ChromaDB vector store wrapper.

Design decisions:
  • Encapsulates all vector-DB concerns behind a clean interface so the rest of
    the code never imports chromadb directly — swapping Chroma for Pinecone or
    Qdrant later requires only changing this file.
  • Uses ChromaDB's built-in OpenAI embedding function so embeddings are
    computed server-side via the OpenAI Embeddings API (no local GPU needed).
  • The 'upsert' strategy (add with duplicate IDs) prevents re-indexing the
    same document content twice if a file is uploaded more than once.
  • Returns a rich SearchResult dataclass from search() to give callers typed
    access to id, content, metadata, and similarity distance.
"""

import logging
from dataclasses import dataclass
from typing import List, Optional

import chromadb
from chromadb.utils.embedding_functions import (
    DefaultEmbeddingFunction,
    OpenAIEmbeddingFunction,
)

from .chunker import TextChunk

logger = logging.getLogger(__name__)


# ── Result Model ──────────────────────────────────────────────────────────────

@dataclass
class SearchResult:
    """A single result returned from the vector store search."""
    chunk_id: str
    content: str
    metadata: dict
    distance: float  # lower distance = more similar (L2 or cosine depending on config)


# ── Custom Exceptions ─────────────────────────────────────────────────────────

class VectorStoreError(Exception):
    """Raised on unrecoverable ChromaDB operation failures."""


# ── VectorStore ───────────────────────────────────────────────────────────────

class VectorStore:
    """
    Persistent local ChromaDB vector store with OpenAI embeddings.

    Args:
        db_path         : Filesystem path where ChromaDB persists data.
        collection_name : Name of the ChromaDB collection to use.
        openai_api_key  : OpenAI API key used by the embedding function.
        embedding_model : OpenAI embedding model name.
    """

    def __init__(
        self,
        db_path: str,
        collection_name: str,
        openai_api_key: str = "",
        embedding_model: str = "text-embedding-3-small",
    ) -> None:
        self._collection_name = collection_name

        # ── Embedding function ────────────────────────────────────────────────────
        # When embedding_model == "local", use ChromaDB's built-in ONNX model
        # (all-MiniLM-L6-v2) which runs entirely offline on the CPU.
        # This is the recommended setting for the free/local setup.
        if embedding_model.strip().lower() == "local":
            self._embedding_fn = DefaultEmbeddingFunction()
            logger.info("VectorStore: Using local ONNX embeddings (all-MiniLM-L6-v2) — no API key needed")
        else:
            self._embedding_fn = OpenAIEmbeddingFunction(
                api_key=openai_api_key,
                model_name=embedding_model,
            )
            logger.info("VectorStore: Using OpenAI embedding model '%s'", embedding_model)

        # ── ChromaDB client (persistent local storage) ──────────────────────
        self._client = chromadb.PersistentClient(path=db_path)
        logger.info("VectorStore: ChromaDB persistence path '%s'", db_path)

        # ── Get or create the collection ────────────────────────────────────
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=self._embedding_fn,
            metadata={"hnsw:space": "cosine"},  # use cosine similarity
        )
        logger.info(
            "VectorStore: Collection '%s' ready — current count: %d",
            collection_name,
            self._collection.count(),
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def add_chunks(self, chunks: List[TextChunk]) -> int:
        """
        Embed and upsert TextChunks into ChromaDB.

        Uses chunk_id as the document ID, so re-ingesting the same content
        is idempotent (ChromaDB will overwrite duplicates silently).

        Returns:
            The number of chunks actually submitted to ChromaDB.
        """
        if not chunks:
            logger.warning("VectorStore.add_chunks(): received empty chunk list")
            return 0

        ids = [c.chunk_id for c in chunks]
        documents = [c.content for c in chunks]
        metadatas = [c.metadata for c in chunks]

        try:
            # upsert = add if new, update if existing (by ID)
            self._collection.upsert(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
            )
        except Exception as exc:
            logger.error("VectorStore.add_chunks() failed: %s", exc)
            raise VectorStoreError(f"Failed to upsert chunks: {exc}") from exc

        logger.info("VectorStore: Upserted %d chunk(s) into '%s'", len(chunks), self._collection_name)
        return len(chunks)

    def search(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """
        Perform a semantic similarity search against the vector store.

        Args:
            query : Natural-language question or query string.
            top_k : Number of most-similar results to return.

        Returns:
            List of SearchResult objects sorted by relevance (best first).
        """
        if not query.strip():
            raise ValueError("Query string cannot be empty.")

        current_count = self._collection.count()
        if current_count == 0:
            logger.warning("VectorStore.search(): Collection is empty — no documents indexed yet.")
            return []

        # Clamp top_k to the number of available documents
        effective_k = min(top_k, current_count)

        try:
            raw = self._collection.query(
                query_texts=[query],
                n_results=effective_k,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            logger.error("VectorStore.search() failed: %s", exc)
            raise VectorStoreError(f"Search failed: {exc}") from exc

        results: List[SearchResult] = []
        ids = raw["ids"][0]
        documents = raw["documents"][0]
        metadatas = raw["metadatas"][0]
        distances = raw["distances"][0]

        for chunk_id, doc, meta, dist in zip(ids, documents, metadatas, distances):
            results.append(
                SearchResult(
                    chunk_id=chunk_id,
                    content=doc,
                    metadata=meta,
                    distance=dist,
                )
            )

        logger.info(
            "VectorStore.search(): Query='%s...' returned %d result(s)",
            query[:60],
            len(results),
        )
        return results

    def delete_by_source(self, source_filename: str) -> int:
        """
        Delete all chunks belonging to a specific source document.

        Args:
            source_filename : The filename stored in chunk metadata['source'].

        Returns:
            Number of chunks deleted.
        """
        try:
            existing = self._collection.get(
                where={"source": source_filename},
                include=["documents"],
            )
            ids_to_delete = existing["ids"]

            if not ids_to_delete:
                logger.info(
                    "VectorStore.delete_by_source(): No chunks found for '%s'",
                    source_filename,
                )
                return 0

            self._collection.delete(ids=ids_to_delete)
            logger.info(
                "VectorStore.delete_by_source(): Deleted %d chunk(s) for '%s'",
                len(ids_to_delete),
                source_filename,
            )
            return len(ids_to_delete)

        except Exception as exc:
            logger.error("VectorStore.delete_by_source() failed: %s", exc)
            raise VectorStoreError(f"Delete failed: {exc}") from exc

    def list_sources(self) -> List[str]:
        """Return a deduplicated list of all source filenames in the collection."""
        try:
            all_docs = self._collection.get(include=["metadatas"])
            sources = {
                m.get("source", "unknown")
                for m in all_docs["metadatas"]
                if m
            }
            return sorted(sources)
        except Exception as exc:
            logger.error("VectorStore.list_sources() failed: %s", exc)
            raise VectorStoreError(f"list_sources failed: {exc}") from exc

    @property
    def total_chunks(self) -> int:
        """Return the total number of chunks currently in the collection."""
        return self._collection.count()
