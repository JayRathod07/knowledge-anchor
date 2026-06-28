"""
app/api/routes.py
──────────────────
All REST API route handlers for KnowledgeAnchor Phase 2.

Endpoints:
  POST   /upload                  — Upload and index a document
  POST   /query                   — Ask a question about indexed documents
  GET    /documents               — List all indexed source documents
  DELETE /documents/{source}      — Remove a document and all its vectors
  GET    /health                  — Service health check

Design decisions:
  • File ingestion uses FastAPI BackgroundTasks so the HTTP response is
    returned immediately (202 Accepted) and indexing continues async.
    For a portfolio project this avoids timeouts on large PDFs without
    needing Celery/Redis.
  • All routes are registered on an APIRouter so main.py stays clean.
  • Every route that mutates state is guarded by verify_api_key.
  • File validation (type + size) happens BEFORE writing to disk.
  • Temporary files are always cleaned up in a finally block.
"""

import logging
import os
import tempfile
import time
import uuid
from pathlib import Path

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Security,
    UploadFile,
    status,
)

from app.api.dependencies import get_rag_engine, get_vector_store
from app.core.config import Settings, get_settings
from app.core.security import verify_api_key
from app.models.schemas import (
    DeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    SourceChunkResponse,
    UploadResponse,
)
from app.services.chunker import ChunkingService
from app.services.parser import UnsupportedFileTypeError, get_parser
from app.services.rag_engine import RAGEngine
from app.services.vector_store import VectorStore, VectorStoreError

logger = logging.getLogger(__name__)

router = APIRouter()


# ── Upload ─────────────────────────────────────────────────────────────────────

def _ingest_document(
    file_path: str,
    original_filename: str,
    settings: Settings,
    vector_store: VectorStore,
) -> None:
    """
    Background task: parse → chunk → embed → store.

    Runs after the HTTP response has been sent (202 Accepted).
    Any exception here is logged but does not affect the HTTP response.
    """
    tmp_path = Path(file_path)
    try:
        logger.info("Background ingest started for '%s'", original_filename)

        # Parse
        parser = get_parser(tmp_path)
        raw_chunks = parser.parse(tmp_path)

        if not raw_chunks:
            logger.warning("No text extracted from '%s' — skipping indexing.", original_filename)
            return

        # Chunk
        chunker = ChunkingService(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )
        text_chunks = chunker.chunk(raw_chunks)

        # Store
        n = vector_store.add_chunks(text_chunks)
        logger.info(
            "Background ingest complete: '%s' → %d chunks indexed", original_filename, n
        )

    except Exception as exc:
        logger.error("Background ingest FAILED for '%s': %s", original_filename, exc)
    finally:
        # Always clean up the temp file
        try:
            os.unlink(file_path)
        except OSError:
            pass


@router.post(
    "/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload and index a document",
    description=(
        "Upload a PDF, DOCX, or TXT file. The document is parsed, chunked, "
        "embedded, and stored in the vector database as a background task. "
        "Returns immediately with a document ID."
    ),
    tags=["Documents"],
)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="The document to upload (PDF, DOCX, or TXT)."),
    settings: Settings = Depends(get_settings),
    vector_store: VectorStore = Depends(get_vector_store),
    _auth: str | None = Security(verify_api_key),
) -> UploadResponse:
    """Upload and asynchronously index a document."""

    # ── 1. Validate file extension ─────────────────────────────────────────
    filename = file.filename or "unknown"
    ext = Path(filename).suffix.lower()

    if ext not in settings.allowed_extensions_list:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"File type '{ext}' is not supported. "
                f"Allowed types: {settings.allowed_extensions_list}"
            ),
        )

    # ── 2. Read file and validate size ─────────────────────────────────────
    content = await file.read()
    max_bytes = settings.MAX_FILE_SIZE_MB * 1024 * 1024

    if len(content) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=(
                f"File size ({len(content) / 1024 / 1024:.1f} MB) exceeds "
                f"the {settings.MAX_FILE_SIZE_MB} MB limit."
            ),
        )

    if len(content) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    # ── 3. Write to a temp file (safe suffix preserves extension) ──────────
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    # ── 4. Generate a document ID and queue the background task ────────────
    doc_id = str(uuid.uuid4())
    logger.info(
        "upload: Received '%s' (%d bytes) — doc_id=%s, queuing background ingest",
        filename,
        len(content),
        doc_id,
    )

    background_tasks.add_task(
        _ingest_document,
        file_path=tmp_path,
        original_filename=filename,
        settings=settings,
        vector_store=vector_store,
    )

    return UploadResponse(
        status="accepted",
        document_id=doc_id,
        chunks_indexed=0,   # will be populated async; 0 indicates pending
        filename=filename,
        message=(
            f"Document '{filename}' received and queued for indexing. "
            "Chunks will be available for querying within a few seconds."
        ),
    )


# ── Query ──────────────────────────────────────────────────────────────────────

@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Ask a question about uploaded documents",
    description=(
        "Submit a natural-language question. The system retrieves the most "
        "relevant document chunks and generates a cited answer using an LLM."
    ),
    tags=["Query"],
)
async def query_documents(
    request: QueryRequest,
    rag: RAGEngine = Depends(get_rag_engine),
    _auth: str | None = Security(verify_api_key),
) -> QueryResponse:
    """Retrieve relevant context and generate a cited answer."""

    start_ms = time.monotonic()

    try:
        rag_response = await rag.query(question=request.question)
    except VectorStoreError as exc:
        logger.error("query: VectorStore error — %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Vector store unavailable: {exc}",
        ) from exc
    except Exception as exc:
        logger.error("query: Unexpected error — %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query failed: {exc}",
        ) from exc

    latency_ms = int((time.monotonic() - start_ms) * 1000)

    sources = [
        SourceChunkResponse(
            chunk_id=sr.chunk_id,
            content=sr.content,
            metadata=sr.metadata,
            relevance_score=round(sr.distance, 4),
        )
        for sr in rag_response.sources
    ]

    return QueryResponse(
        answer=rag_response.answer,
        sources=sources,
        tokens_used=rag_response.tokens_used,
        latency_ms=latency_ms,
        model=rag_response.model,
    )


# ── Documents ──────────────────────────────────────────────────────────────────

@router.get(
    "/documents",
    response_model=DocumentListResponse,
    summary="List indexed documents",
    description="Returns a list of all source documents currently in the vector store.",
    tags=["Documents"],
)
async def list_documents(
    vector_store: VectorStore = Depends(get_vector_store),
    _auth: str | None = Security(verify_api_key),
) -> DocumentListResponse:
    """Return all indexed source filenames."""

    try:
        sources = vector_store.list_sources()
    except VectorStoreError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    # Build info per document (chunk counts require a separate query per source,
    # so we keep it simple and just list filenames for now)
    docs = [DocumentInfo(filename=s, total_chunks=0) for s in sources]

    return DocumentListResponse(
        documents=docs,
        total_documents=len(docs),
    )


@router.delete(
    "/documents/{source}",
    response_model=DeleteResponse,
    summary="Delete a document",
    description=(
        "Remove all vector chunks for a specific source document. "
        "The source name must match exactly what was stored during upload "
        "(i.e., the original filename)."
    ),
    tags=["Documents"],
)
async def delete_document(
    source: str,
    vector_store: VectorStore = Depends(get_vector_store),
    _auth: str | None = Security(verify_api_key),
) -> DeleteResponse:
    """Delete all chunks for a given source filename."""

    try:
        deleted = vector_store.delete_by_source(source)
    except VectorStoreError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    if deleted == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No document with source='{source}' found in the vector store.",
        )

    logger.info("delete_document: Deleted %d chunk(s) for '%s'", deleted, source)

    return DeleteResponse(
        status="deleted",
        chunks_deleted=deleted,
        filename=source,
    )


# ── Health ─────────────────────────────────────────────────────────────────────

@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Returns the current health status of the API and vector store.",
    tags=["System"],
)
async def health_check(
    vector_store: VectorStore = Depends(get_vector_store),
    settings: Settings = Depends(get_settings),
) -> HealthResponse:
    """Return API health status including vector store chunk count."""

    try:
        chunk_count = vector_store.total_chunks
    except Exception:
        chunk_count = -1

    return HealthResponse(
        status="healthy",
        version="2.0.0",
        app_name=settings.APP_NAME,
        vector_store_chunks=chunk_count,
    )
