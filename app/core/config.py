"""
app/core/config.py
──────────────────
Centralised configuration using pydantic-settings.
All values are read from environment variables / .env file.
Use get_settings() with @lru_cache to get a singleton instance.

Phase 2 additions:
  - API_KEY for X-API-Key header authentication
  - MAX_FILE_SIZE_MB for upload size limiting
  - ALLOWED_EXTENSIONS whitelist for file type validation
  - CORS_ORIGINS for configurable cross-origin access

Phase 3 additions:
  - USE_HYBRID_SEARCH    : enable BM25 + vector fusion
  - USE_RERANKING        : enable cross-encoder re-ranking
  - USE_QUERY_REWRITING  : enable LLM query rewriting
  - CONVERSATION_TTL_MINUTES : session expiry window
  - BM25_TOP_K           : keyword retrieval candidate count
  - RERANK_TOP_K         : final top-k after re-ranking
  - RERANKER_MODEL       : cross-encoder model name

Phase 4 additions:
  - LLM_BASE_URL : custom base URL for OpenAI-compatible APIs (Groq, OpenRouter, etc.)
                   Leave empty to use the default OpenAI endpoint.
"""

import logging
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# ── Logger ────────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    """
    Application-wide configuration.

    All fields can be overridden by environment variables or a .env file.
    """

    # ── General ───────────────────────────────────────────────────────────────
    APP_NAME: str = "KnowledgeAnchor"
    DEBUG: bool = False

    # ── LLM Provider ───────────────────────────────────────────────────────────
    # Set OPENAI_API_KEY to your provider key (OpenAI, Groq, OpenRouter, etc.)
    # Empty default allows tests to run without a real key.
    OPENAI_API_KEY: str = ""

    # Optional: custom base URL for OpenAI-compatible providers.
    # Examples:
    #   Groq       -> https://api.groq.com/openai/v1
    #   OpenRouter -> https://openrouter.ai/api/v1
    # Leave empty ("") to use the official OpenAI endpoint.
    LLM_BASE_URL: str = ""

    # Embedding model name OR "local" to use ChromaDB's built-in offline embeddings.
    # "local" uses all-MiniLM-L6-v2 via ONNX — no API key or internet required.
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    LLM_MODEL: str = "gpt-4o-mini"

    # ── Vector Database (ChromaDB) ─────────────────────────────────────────────
    VECTOR_DB_PATH: str = "./data/chroma_db"
    COLLECTION_NAME: str = "documents"

    # ── Chunking ──────────────────────────────────────────────────────────────
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 50

    # ── Retrieval ─────────────────────────────────────────────────────────────
    TOP_K_RETRIEVAL: int = 5

    # ── Security (Phase 2) ────────────────────────────────────────────────────
    # If API_KEY is set, every request must carry "X-API-Key: <value>".
    # Leave blank / unset to disable authentication (dev-only).
    API_KEY: str = ""

    # ── File Upload (Phase 2) ─────────────────────────────────────────────────
    MAX_FILE_SIZE_MB: int = 50
    ALLOWED_EXTENSIONS: str = ".pdf,.docx,.txt"   # comma-separated

    # ── CORS (Phase 2) ────────────────────────────────────────────────────────
    # Comma-separated list of allowed origins, or "*" for development.
    CORS_ORIGINS: str = "*"

    # ── Advanced RAG (Phase 3) ───────────────────────────────────────────────
    # Hybrid search: merge BM25 keyword results with vector results via RRF.
    USE_HYBRID_SEARCH: bool = True
    BM25_TOP_K: int = 10        # keyword candidates fetched before RRF

    # Re-ranking: cross-encoder model re-scores candidates for precision.
    # Requires: pip install sentence-transformers  (disabled if not installed)
    USE_RERANKING: bool = False
    RERANK_TOP_K: int = 5
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Query rewriting: LLM reformulates ambiguous queries before retrieval.
    # Adds ~0.5s latency per query; disabled by default.
    USE_QUERY_REWRITING: bool = False

    # Conversation memory: TTL for in-memory sessions (0 = never expire).
    CONVERSATION_TTL_MINUTES: int = 30

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",          # ignore unknown env vars gracefully
    )

    @property
    def allowed_extensions_list(self) -> list[str]:
        """Return ALLOWED_EXTENSIONS as a Python list."""
        return [ext.strip().lower() for ext in self.ALLOWED_EXTENSIONS.split(",") if ext.strip()]

    @property
    def cors_origins_list(self) -> list[str]:
        """Return CORS_ORIGINS as a Python list."""
        if self.CORS_ORIGINS.strip() == "*":
            return ["*"]
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    @property
    def vector_db_path_resolved(self) -> Path:
        """Return an absolute Path to the ChromaDB directory."""
        return Path(self.VECTOR_DB_PATH).resolve()


@lru_cache()
def get_settings() -> Settings:
    """
    Return the global Settings singleton.

    Uses @lru_cache so the .env file is read only once per process.
    """
    settings = Settings()  # type: ignore[call-arg]
    logger.info("Configuration loaded: APP_NAME=%s, DEBUG=%s", settings.APP_NAME, settings.DEBUG)
    return settings
