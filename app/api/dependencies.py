"""
app/api/dependencies.py
────────────────────────
FastAPI dependency injection functions.

Design decisions:
  • Each service (VectorStore, RAGEngine) is constructed once via lru_cache
    and injected by FastAPI's Depends() mechanism. This avoids creating a
    new ChromaDB client and embedding function on every request.
  • Separating dependencies from routes keeps route handlers thin and testable.
  • Tests can override these dependencies with fakes via app.dependency_overrides.
"""

import logging
from functools import lru_cache

from fastapi import Depends

from app.core.config import Settings, get_settings
from app.services.rag_engine import RAGEngine
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _get_vector_store(
    db_path: str,
    collection_name: str,
    openai_api_key: str,
    embedding_model: str,
) -> VectorStore:
    """
    Internal cached factory for VectorStore.

    lru_cache ensures only ONE VectorStore instance is created per unique
    combination of arguments — which in practice means exactly one instance
    for the lifetime of the process.
    """
    logger.info("dependencies: Initialising VectorStore (cached)")
    return VectorStore(
        db_path=db_path,
        collection_name=collection_name,
        openai_api_key=openai_api_key,
        embedding_model=embedding_model,
    )


def get_vector_store(settings: Settings = Depends(get_settings)) -> VectorStore:
    """
    FastAPI dependency — returns the singleton VectorStore.

    Inject with: `store: VectorStore = Depends(get_vector_store)`
    """
    return _get_vector_store(
        db_path=str(settings.vector_db_path_resolved),
        collection_name=settings.COLLECTION_NAME,
        openai_api_key=settings.OPENAI_API_KEY,
        embedding_model=settings.EMBEDDING_MODEL,
    )


def get_rag_engine(
    vector_store: VectorStore = Depends(get_vector_store),
    settings: Settings = Depends(get_settings),
) -> RAGEngine:
    """
    FastAPI dependency — returns a RAGEngine wired to the shared VectorStore.

    A new RAGEngine is created per request but it is lightweight (no network
    calls at construction time) and shares the cached VectorStore underneath.

    Inject with: `rag: RAGEngine = Depends(get_rag_engine)`
    """
    return RAGEngine(
        vector_store=vector_store,
        openai_api_key=settings.OPENAI_API_KEY,
        llm_model=settings.LLM_MODEL,
        top_k=settings.TOP_K_RETRIEVAL,
    )
