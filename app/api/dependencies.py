"""
app/api/dependencies.py
────────────────────────
FastAPI dependency injection functions — Phase 3 upgrade.

Phase 3 additions:
  • get_retriever()          — returns a singleton HybridRetriever wired to the
                               VectorStore, with settings-driven feature flags.
  • get_conversation_store() — returns the process-wide ConversationStore singleton.
  • get_rag_engine()         — now injects the retriever and conversation store.

Design decisions:
  • All heavy singletons are cached with lru_cache so ChromaDB, BM25, and
    sentence-transformers are initialised at most ONCE per process.
  • Tests can override any dependency via app.dependency_overrides without
    touching the cache — just override get_retriever and get_conversation_store.
"""

import logging
from functools import lru_cache

from fastapi import Depends

from app.core.config import Settings, get_settings
from app.services.conversation import ConversationStore
from app.services.rag_engine import RAGEngine
from app.services.retriever import HybridRetriever
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)


# ── VectorStore ───────────────────────────────────────────────────────────────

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


# ── HybridRetriever (Phase 3) ─────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _get_retriever(
    db_path: str,
    collection_name: str,
    openai_api_key: str,
    embedding_model: str,
    llm_model: str,
    llm_base_url: str,
    top_k: int,
    bm25_top_k: int,
    use_hybrid: bool,
    use_reranking: bool,
    use_query_rewriting: bool,
    reranker_model: str,
) -> HybridRetriever:
    """Cached factory for HybridRetriever."""
    logger.info("dependencies: Initialising HybridRetriever (cached)")
    vector_store = _get_vector_store(
        db_path=db_path,
        collection_name=collection_name,
        openai_api_key=openai_api_key,
        embedding_model=embedding_model,
    )
    return HybridRetriever(
        vector_store=vector_store,
        openai_api_key=openai_api_key,
        llm_model=llm_model,
        llm_base_url=llm_base_url,
        top_k=top_k,
        bm25_top_k=bm25_top_k,
        use_hybrid=use_hybrid,
        use_reranking=use_reranking,
        use_query_rewriting=use_query_rewriting,
        reranker_model=reranker_model,
    )


def get_retriever(settings: Settings = Depends(get_settings)) -> HybridRetriever:
    """
    FastAPI dependency — returns the singleton HybridRetriever.

    Feature flags are read from config so they can be changed via env vars
    without code changes.

    Inject with: `retriever: HybridRetriever = Depends(get_retriever)`
    """
    return _get_retriever(
        db_path=str(settings.vector_db_path_resolved),
        collection_name=settings.COLLECTION_NAME,
        openai_api_key=settings.OPENAI_API_KEY,
        embedding_model=settings.EMBEDDING_MODEL,
        llm_model=settings.LLM_MODEL,
        llm_base_url=settings.LLM_BASE_URL,
        top_k=settings.TOP_K_RETRIEVAL,
        bm25_top_k=settings.BM25_TOP_K,
        use_hybrid=settings.USE_HYBRID_SEARCH,
        use_reranking=settings.USE_RERANKING,
        use_query_rewriting=settings.USE_QUERY_REWRITING,
        reranker_model=settings.RERANKER_MODEL,
    )


# ── ConversationStore (Phase 3) ───────────────────────────────────────────────

@lru_cache(maxsize=1)
def _get_conversation_store(ttl_minutes: int) -> ConversationStore:
    """Cached factory for ConversationStore."""
    logger.info("dependencies: Initialising ConversationStore (cached, TTL=%d min)", ttl_minutes)
    return ConversationStore(ttl_minutes=ttl_minutes)


def get_conversation_store(
    settings: Settings = Depends(get_settings),
) -> ConversationStore:
    """
    FastAPI dependency — returns the singleton ConversationStore.

    Inject with: `conv_store: ConversationStore = Depends(get_conversation_store)`
    """
    return _get_conversation_store(ttl_minutes=settings.CONVERSATION_TTL_MINUTES)


# ── RAGEngine ──────────────────────────────────────────────────────────────────

def get_rag_engine(
    vector_store: VectorStore = Depends(get_vector_store),
    retriever: HybridRetriever = Depends(get_retriever),
    conversation_store: ConversationStore = Depends(get_conversation_store),
    settings: Settings = Depends(get_settings),
) -> RAGEngine:
    """
    FastAPI dependency — returns a RAGEngine wired to the shared services.

    The RAGEngine is lightweight at construction time (no I/O calls), so
    a new instance per request is fine. It shares the cached VectorStore,
    HybridRetriever, and ConversationStore singletons underneath.

    Inject with: `rag: RAGEngine = Depends(get_rag_engine)`
    """
    return RAGEngine(
        vector_store=vector_store,
        openai_api_key=settings.OPENAI_API_KEY,
        llm_model=settings.LLM_MODEL,
        llm_base_url=settings.LLM_BASE_URL,
        top_k=settings.TOP_K_RETRIEVAL,
        retriever=retriever,
        conversation_store=conversation_store,
    )
