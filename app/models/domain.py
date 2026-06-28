"""
app/models/domain.py
─────────────────────
Business domain entities for KnowledgeAnchor.

These are pure Python dataclasses used internally by the service layer.
They are distinct from the Pydantic API schemas in schemas.py so that
internal logic can evolve independently of the API contract.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


class DocumentStatus(str, Enum):
    """Lifecycle status of an ingested document."""
    PENDING = "pending"
    PROCESSING = "processing"
    INDEXED = "indexed"
    FAILED = "failed"


@dataclass
class DocumentRecord:
    """
    Represents a document that has been submitted for indexing.

    Fields:
        document_id   : UUID-like unique identifier for this ingestion job.
        filename      : Original filename as uploaded by the client.
        file_type     : Extension, e.g. 'pdf', 'docx', 'txt'.
        file_size_bytes: Raw byte size of the uploaded file.
        total_chunks  : Number of vector chunks produced after chunking.
        status        : Current processing status.
        created_at    : Timestamp when the upload was received.
        indexed_at    : Timestamp when indexing completed (None if pending).
        error_message : Populated if status is FAILED.
    """
    document_id: str
    filename: str
    file_type: str
    file_size_bytes: int = 0
    total_chunks: int = 0
    status: DocumentStatus = DocumentStatus.PENDING
    created_at: datetime = field(default_factory=datetime.utcnow)
    indexed_at: Optional[datetime] = None
    error_message: Optional[str] = None


@dataclass
class ConversationTurn:
    """
    A single question-answer exchange in a multi-turn conversation.

    Stored in memory (no DB) for the lifetime of the API process.
    In a production system this would be persisted to PostgreSQL / Redis.
    """
    question: str
    answer: str
    sources: list = field(default_factory=list)
    tokens_used: int = 0
    created_at: datetime = field(default_factory=datetime.utcnow)
