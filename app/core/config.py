"""
app/core/config.py
──────────────────
Centralised configuration using pydantic-settings.
All values are read from environment variables / .env file.
Use get_settings() with @lru_cache to get a singleton instance.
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

    # ── OpenAI ────────────────────────────────────────────────────────────────
    OPENAI_API_KEY: str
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

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",          # ignore unknown env vars gracefully
    )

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
