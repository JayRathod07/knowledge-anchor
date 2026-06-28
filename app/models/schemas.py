"""
app/models/schemas.py
─────────────────────
Pydantic request and response schemas for the KnowledgeAnchor REST API.

Design decisions:
  • All schemas use strict typing so FastAPI can auto-generate accurate
    OpenAPI docs and validate inputs without extra code.
  • Response models are kept separate from domain models so the API contract
    can evolve independently of the internal service layer.
  • Validation constraints (Field min/max) are defined here to provide
    descriptive error messages to API consumers.
"""

from typing import Any, Optional
from pydantic import BaseModel, Field


# ── Request Schemas ───────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    """
    Request body for POST /query.

    Fields:
        question        : The natural-language question to answer.
        top_k           : Number of context chunks to retrieve (1-20).
        conversation_id : Optional ID to maintain multi-turn chat history.
    """
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The question to ask about the uploaded documents.",
        examples=["What are the termination conditions in the contract?"],
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of document chunks to retrieve as context.",
    )
    conversation_id: Optional[str] = Field(
        default=None,
        description="Conversation ID for multi-turn chat sessions.",
    )


# ── Response Schemas ──────────────────────────────────────────────────────────

class SourceChunkResponse(BaseModel):
    """A single source chunk included in a query response."""
    chunk_id: str = Field(description="Unique ID of this chunk in the vector store.")
    content: str = Field(description="Text content of the chunk.")
    metadata: dict[str, Any] = Field(description="Source metadata (file, page, etc.).")
    relevance_score: float = Field(
        description="Cosine distance score — lower means more similar to the query."
    )


class QueryResponse(BaseModel):
    """
    Response body for POST /query.

    Fields:
        answer      : LLM-generated answer grounded in retrieved context.
        sources     : The document chunks used to form the answer.
        tokens_used : Total OpenAI tokens consumed.
        latency_ms  : End-to-end query latency in milliseconds.
        model       : LLM model name used for generation.
    """
    answer: str
    sources: list[SourceChunkResponse]
    tokens_used: int
    latency_ms: int
    model: str


class UploadResponse(BaseModel):
    """Response body for POST /upload."""
    status: str = Field(description="'success' or 'error'.")
    document_id: str = Field(description="Unique identifier for the uploaded document.")
    chunks_indexed: int = Field(description="Number of chunks embedded and stored.")
    filename: str = Field(description="Original filename of the uploaded document.")
    message: str = Field(description="Human-readable status message.")


class DocumentInfo(BaseModel):
    """Metadata for a single indexed document."""
    filename: str
    total_chunks: int


class DocumentListResponse(BaseModel):
    """Response body for GET /documents."""
    documents: list[DocumentInfo]
    total_documents: int


class DeleteResponse(BaseModel):
    """Response body for DELETE /documents/{source}."""
    status: str
    chunks_deleted: int
    filename: str


class HealthResponse(BaseModel):
    """Response body for GET /health."""
    status: str
    version: str
    app_name: str
    vector_store_chunks: int


class ErrorResponse(BaseModel):
    """
    RFC 7807-style error response.

    Returned by the global exception handlers so every error has a consistent shape.
    """
    error: str
    detail: str
    status_code: int
