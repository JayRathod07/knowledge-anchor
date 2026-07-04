"""
app/main.py
────────────
FastAPI application entry point for KnowledgeAnchor — Phase 4.

Responsibilities:
  1. Create and configure the FastAPI app instance.
  2. Register CORS + request-logging middleware.
  3. Mount the API router (all routes defined in app/api/routes.py).
  4. Attach global exception handlers so every error has a consistent JSON shape.
  5. Use the lifespan context manager to run startup / shutdown logic.

Phase 4 additions:
  - RequestLoggingMiddleware from app.core.monitoring (M20)
  - Version bump to 4.0.0

Usage:
    uvicorn app.main:app --reload                    # development
    uvicorn app.main:app --host 0.0.0.0 --port 8000  # production
    docker-compose up --build                        # containerised
"""

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.core.config import get_settings
from app.core.logging import setup_logging
from app.core.monitoring import RequestLoggingMiddleware

# ── Lifespan ───────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    FastAPI lifespan event handler.

    Code before `yield` runs on startup.
    Code after `yield` runs on shutdown.
    """
    settings = get_settings()

    # Configure structured logging FIRST so all subsequent logs are formatted
    setup_logging(debug=settings.DEBUG)

    logger = logging.getLogger(__name__)
    logger.info(
        "KnowledgeAnchor starting up | app=%s | debug=%s | model=%s | embedding=%s",
        settings.APP_NAME,
        settings.DEBUG,
        settings.LLM_MODEL,
        settings.EMBEDDING_MODEL,
    )
    logger.info(
        "Vector DB path: %s | Collection: %s",
        settings.vector_db_path_resolved,
        settings.COLLECTION_NAME,
    )
    auth_status = "ENABLED" if settings.API_KEY else "DISABLED (dev mode)"
    logger.info("API Key Authentication: %s", auth_status)

    yield  # ── Application runs here ──────────────────────────────────────────

    logger.info("KnowledgeAnchor shutting down gracefully.")


# ── App Factory ────────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    """
    Construct and configure the FastAPI application.

    Extracted into a factory function so tests can call create_app()
    independently without side effects from module-level code.
    """
    settings = get_settings()

    app = FastAPI(
        title="KnowledgeAnchor API",
        description=(
            "Enterprise RAG system: upload documents and ask questions with "
            "source citations. Built with FastAPI, OpenAI, and ChromaDB."
        ),
        version="4.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
        contact={
            "name": "KnowledgeAnchor",
            "url": "https://github.com/JayRathod07/knowledge-anchor",
        },
        license_info={"name": "MIT"},
    )

    # ── Middleware ─────────────────────────────────────────────────────────────
    # Note: middleware is applied in reverse order — CORS first, then logging.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    # Phase 4: request-level monitoring (logs every request to data/request_logs.jsonl)
    app.add_middleware(RequestLoggingMiddleware)

    # ── Routes ─────────────────────────────────────────────────────────────────
    app.include_router(router)

    # ── Global Exception Handlers ──────────────────────────────────────────────
    # These ensure every unhandled error returns consistent RFC 7807-style JSON

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        """Catch-all for unhandled exceptions — prevents stack traces leaking to clients."""
        logger = logging.getLogger("app.main")
        logger.error(
            "Unhandled exception on %s %s: %s",
            request.method,
            request.url.path,
            exc,
            exc_info=True,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": "InternalServerError",
                "detail": "An unexpected error occurred. Please try again later.",
                "status_code": 500,
            },
        )

    @app.exception_handler(ValueError)
    async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
        """Convert Python ValueErrors to 400 Bad Request responses."""
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "error": "BadRequest",
                "detail": str(exc),
                "status_code": 400,
            },
        )

    return app


# ── Module-level app instance (used by uvicorn) ────────────────────────────────
app = create_app()
