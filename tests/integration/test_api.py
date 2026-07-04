"""
tests/integration/test_api.py
───────────────────────────────
Integration tests for the KnowledgeAnchor FastAPI application.

Strategy:
  • Uses FastAPI TestClient (synchronous HTTPX-based client) — no real server needed.
  • Heavy dependencies overridden with lightweight fakes:
      - FakeVectorStore   : in-memory, no ChromaDB
      - FakeRAGEngine     : deterministic responses, no OpenAI
      - FakeConversationStore : real ConversationStore (it's pure Python, no deps)
  • Tests verify HTTP status codes, response schemas, and business logic.

Test groups:
  1. Health endpoint
  2. Upload endpoint (valid + invalid inputs)
  3. Query endpoint (valid + invalid inputs + Phase 3 fields)
  4. Documents list endpoint
  5. Document delete endpoint
  6. Authentication (when API_KEY is set)
  7. Conversations (Phase 3 — M15)
"""

import io
from typing import List, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_conversation_store, get_rag_engine, get_vector_store
from app.core.config import get_settings
from app.main import create_app
from app.services.conversation import ConversationStore
from app.services.rag_engine import RAGResponse
from app.services.vector_store import SearchResult


# ── Fake / Stub Services ──────────────────────────────────────────────────────

class FakeVectorStore:
    """
    In-memory vector store stub.
    Does NOT call ChromaDB or OpenAI — purely for testing logic.
    """

    def __init__(self) -> None:
        self._chunks: dict[str, dict] = {}
        self._sources: list[str] = []

    def add_chunks(self, chunks) -> int:
        for c in chunks:
            self._chunks[c.chunk_id] = c
            src = c.metadata.get("source", "unknown")
            if src not in self._sources:
                self._sources.append(src)
        return len(chunks)

    def search(self, query: str, top_k: int = 5) -> List[SearchResult]:
        results = []
        for chunk in list(self._chunks.values())[:top_k]:
            results.append(SearchResult(
                chunk_id=chunk.chunk_id,
                content=chunk.content,
                metadata=chunk.metadata,
                distance=0.1,
            ))
        return results

    def list_sources(self) -> List[str]:
        return sorted(self._sources)

    def delete_by_source(self, source_filename: str) -> int:
        to_delete = [
            cid for cid, c in self._chunks.items()
            if c.metadata.get("source") == source_filename
        ]
        for cid in to_delete:
            src = self._chunks[cid].metadata.get("source", "unknown")
            del self._chunks[cid]
            if src in self._sources:
                self._sources.remove(src)
        return len(to_delete)

    @property
    def total_chunks(self) -> int:
        return len(self._chunks)


class FakeRAGEngine:
    """Fake RAG engine that returns a deterministic canned response."""

    async def query(
        self,
        question: str,
        conversation_history=None,
        conversation_id: Optional[str] = None,
    ) -> RAGResponse:
        return RAGResponse(
            answer=f"Fake answer to: {question}",
            sources=[],
            tokens_used=42,
            model="fake-model",
            rewritten_query=question,
            used_hybrid=True,
            used_reranking=False,
        )


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def fake_store() -> FakeVectorStore:
    """A fresh in-memory fake vector store for each test."""
    return FakeVectorStore()


@pytest.fixture
def fake_conv_store() -> ConversationStore:
    """A fresh real ConversationStore for each test (pure Python, no mocking needed)."""
    return ConversationStore(ttl_minutes=30)


@pytest.fixture
def client(fake_store: FakeVectorStore, fake_conv_store: ConversationStore) -> TestClient:
    """
    TestClient with all heavy dependencies overridden.

    - VectorStore       → FakeVectorStore (no ChromaDB / OpenAI)
    - RAGEngine         → FakeRAGEngine   (no OpenAI)
    - ConversationStore → real ConversationStore (pure Python, no deps)
    - Settings          → real settings with a dummy OPENAI_API_KEY injected
    """
    get_settings.cache_clear()
    app = create_app()

    from app.core.config import Settings
    mock_settings = Settings(
        OPENAI_API_KEY="sk-test-fake-key",
        API_KEY="",
        DEBUG=True,
    )

    app.dependency_overrides[get_settings] = lambda: mock_settings
    app.dependency_overrides[get_vector_store] = lambda: fake_store
    app.dependency_overrides[get_rag_engine] = lambda: FakeRAGEngine()
    app.dependency_overrides[get_conversation_store] = lambda: fake_conv_store

    with TestClient(app, raise_server_exceptions=True) as c:
        yield c

    get_settings.cache_clear()


@pytest.fixture
def authed_client(fake_store: FakeVectorStore, fake_conv_store: ConversationStore) -> TestClient:
    """TestClient with API key authentication ENABLED."""
    get_settings.cache_clear()
    app = create_app()

    from app.core.config import Settings
    mock_settings = Settings(
        OPENAI_API_KEY="sk-test-fake-key",
        API_KEY="test-secret-key",
        DEBUG=True,
    )

    app.dependency_overrides[get_settings] = lambda: mock_settings
    app.dependency_overrides[get_vector_store] = lambda: fake_store
    app.dependency_overrides[get_rag_engine] = lambda: FakeRAGEngine()
    app.dependency_overrides[get_conversation_store] = lambda: fake_conv_store

    with TestClient(app, raise_server_exceptions=True) as c:
        yield c

    get_settings.cache_clear()


# ── Helper fixtures for file content ─────────────────────────────────────────

@pytest.fixture
def txt_file_content() -> bytes:
    """Simple text content for upload tests."""
    return b"This is a test document.\n\nIt has multiple paragraphs for chunking."


@pytest.fixture
def minimal_pdf_content() -> bytes:
    """Minimal valid PDF binary content."""
    return (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]\n"
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        b"4 0 obj\n<< /Length 52 >>\nstream\n"
        b"BT /F1 12 Tf 100 700 Td (Hello World from KnowledgeAnchor) Tj ET\n"
        b"endstream\nendobj\n"
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
        b"xref\n0 6\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000058 00000 n \n"
        b"0000000115 00000 n \n"
        b"0000000266 00000 n \n"
        b"0000000370 00000 n \n"
        b"trailer\n<< /Size 6 /Root 1 0 R >>\n"
        b"startxref\n456\n%%EOF\n"
    )


# ── 1. Health endpoint ─────────────────────────────────────────────────────────

class TestHealth:
    def test_health_returns_200(self, client: TestClient) -> None:
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_response_schema(self, client: TestClient) -> None:
        data = client.get("/health").json()
        assert data["status"] == "healthy"
        assert data["version"] == "4.0.0"
        assert "app_name" in data
        assert "vector_store_chunks" in data

    def test_health_requires_no_auth(self, authed_client: TestClient) -> None:
        """Health check must work even without an API key (for load balancer probes)."""
        response = authed_client.get("/health")
        # Health endpoint does NOT require auth
        assert response.status_code == 200


# ── 2. Upload endpoint ─────────────────────────────────────────────────────────

class TestUpload:
    def test_upload_txt_returns_202(self, client: TestClient, txt_file_content: bytes) -> None:
        response = client.post(
            "/upload",
            files={"file": ("test.txt", io.BytesIO(txt_file_content), "text/plain")},
        )
        assert response.status_code == 202

    def test_upload_txt_response_schema(self, client: TestClient, txt_file_content: bytes) -> None:
        data = client.post(
            "/upload",
            files={"file": ("test.txt", io.BytesIO(txt_file_content), "text/plain")},
        ).json()
        assert data["status"] == "accepted"
        assert "document_id" in data
        assert data["filename"] == "test.txt"
        assert "message" in data

    def test_upload_pdf_returns_202(self, client: TestClient, minimal_pdf_content: bytes) -> None:
        response = client.post(
            "/upload",
            files={"file": ("document.pdf", io.BytesIO(minimal_pdf_content), "application/pdf")},
        )
        assert response.status_code == 202

    def test_upload_unsupported_type_returns_400(self, client: TestClient) -> None:
        response = client.post(
            "/upload",
            files={"file": ("virus.exe", io.BytesIO(b"MZ..."), "application/octet-stream")},
        )
        assert response.status_code == 400
        assert "not supported" in response.json()["detail"].lower()

    def test_upload_empty_file_returns_400(self, client: TestClient) -> None:
        response = client.post(
            "/upload",
            files={"file": ("empty.txt", io.BytesIO(b""), "text/plain")},
        )
        assert response.status_code == 400
        assert "empty" in response.json()["detail"].lower()

    def test_upload_requires_auth_when_configured(self, authed_client: TestClient, txt_file_content: bytes) -> None:
        """Upload without API key should return 401 when auth is configured."""
        response = authed_client.post(
            "/upload",
            files={"file": ("test.txt", io.BytesIO(txt_file_content), "text/plain")},
        )
        assert response.status_code == 401

    def test_upload_succeeds_with_valid_api_key(self, authed_client: TestClient, txt_file_content: bytes) -> None:
        response = authed_client.post(
            "/upload",
            files={"file": ("test.txt", io.BytesIO(txt_file_content), "text/plain")},
            headers={"X-API-Key": "test-secret-key"},
        )
        assert response.status_code == 202


# ── 3. Query endpoint ─────────────────────────────────────────────────────────

class TestQuery:
    def test_query_returns_200(self, client: TestClient) -> None:
        response = client.post("/query", json={"question": "What is RAG?"})
        assert response.status_code == 200

    def test_query_response_schema(self, client: TestClient) -> None:
        data = client.post("/query", json={"question": "What is RAG?"}).json()
        assert "answer" in data
        assert "sources" in data
        assert "tokens_used" in data
        assert "latency_ms" in data
        assert "model" in data

    def test_query_answer_content(self, client: TestClient) -> None:
        data = client.post("/query", json={"question": "What is RAG?"}).json()
        assert "What is RAG?" in data["answer"]   # FakeRAGEngine echoes the question

    def test_query_empty_question_returns_422(self, client: TestClient) -> None:
        """Empty string fails Pydantic min_length=1 validation → 422."""
        response = client.post("/query", json={"question": ""})
        assert response.status_code == 422

    def test_query_missing_question_returns_422(self, client: TestClient) -> None:
        response = client.post("/query", json={})
        assert response.status_code == 422

    def test_query_top_k_out_of_range_returns_422(self, client: TestClient) -> None:
        response = client.post("/query", json={"question": "test", "top_k": 99})
        assert response.status_code == 422

    def test_query_sources_is_list(self, client: TestClient) -> None:
        data = client.post("/query", json={"question": "test"}).json()
        assert isinstance(data["sources"], list)

    def test_query_latency_is_non_negative(self, client: TestClient) -> None:
        data = client.post("/query", json={"question": "test"}).json()
        assert data["latency_ms"] >= 0


# ── 4. Documents list endpoint ────────────────────────────────────────────────

class TestDocumentsList:
    def test_list_empty_returns_200(self, client: TestClient) -> None:
        response = client.get("/documents")
        assert response.status_code == 200

    def test_list_response_schema(self, client: TestClient) -> None:
        data = client.get("/documents").json()
        assert "documents" in data
        assert "total_documents" in data
        assert isinstance(data["documents"], list)

    def test_list_empty_store_returns_zero(self, client: TestClient) -> None:
        data = client.get("/documents").json()
        assert data["total_documents"] == 0


# ── 5. Document delete endpoint ───────────────────────────────────────────────

class TestDocumentDelete:
    def test_delete_nonexistent_returns_404(self, client: TestClient) -> None:
        response = client.delete("/documents/nonexistent.pdf")
        assert response.status_code == 404

    def test_delete_existing_returns_200(
        self, client: TestClient, fake_store: FakeVectorStore, txt_file_content: bytes
    ) -> None:
        """
        Pre-populate the fake store with a chunk, then verify deletion succeeds.
        """
        from app.services.chunker import TextChunk

        # Manually add a chunk to the fake store
        fake_chunk = TextChunk(
            chunk_id="test-chunk-001",
            content="Some test content",
            metadata={"source": "to_delete.txt", "type": "txt"},
        )
        fake_store.add_chunks([fake_chunk])

        response = client.delete("/documents/to_delete.txt")
        assert response.status_code == 200

        data = response.json()
        assert data["status"] == "deleted"
        assert data["chunks_deleted"] == 1
        assert data["filename"] == "to_delete.txt"

    def test_delete_removes_from_store(
        self, client: TestClient, fake_store: FakeVectorStore
    ) -> None:
        from app.services.chunker import TextChunk

        fake_chunk = TextChunk(
            chunk_id="test-chunk-002",
            content="Content to be removed",
            metadata={"source": "remove_me.txt", "type": "txt"},
        )
        fake_store.add_chunks([fake_chunk])

        assert "remove_me.txt" in fake_store.list_sources()
        client.delete("/documents/remove_me.txt")
        assert "remove_me.txt" not in fake_store.list_sources()


# ── 6. Authentication ─────────────────────────────────────────────────────────

class TestAuthentication:
    def test_no_auth_config_allows_all_requests(self, client: TestClient) -> None:
        """When API_KEY is empty, all requests pass without a key."""
        response = client.get("/documents")
        assert response.status_code == 200

    def test_valid_api_key_allows_request(self, authed_client: TestClient) -> None:
        response = authed_client.get(
            "/documents", headers={"X-API-Key": "test-secret-key"}
        )
        assert response.status_code == 200

    def test_missing_api_key_returns_401(self, authed_client: TestClient) -> None:
        response = authed_client.get("/documents")
        assert response.status_code == 401

    def test_wrong_api_key_returns_401(self, authed_client: TestClient) -> None:
        response = authed_client.get(
            "/documents", headers={"X-API-Key": "wrong-key"}
        )
        assert response.status_code == 401

    def test_401_response_has_detail(self, authed_client: TestClient) -> None:
        data = authed_client.get("/documents").json()
        assert "detail" in data


# ── 7. Phase 3 — Query Response Fields ───────────────────────────────────────

class TestQueryPhase3Fields:
    def test_query_response_has_rewritten_query(self, client: TestClient) -> None:
        data = client.post("/query", json={"question": "What is RAG?"}).json()
        assert "rewritten_query" in data

    def test_query_response_has_used_hybrid(self, client: TestClient) -> None:
        data = client.post("/query", json={"question": "test"}).json()
        assert "used_hybrid" in data

    def test_query_response_has_used_reranking(self, client: TestClient) -> None:
        data = client.post("/query", json={"question": "test"}).json()
        assert "used_reranking" in data

    def test_query_response_conversation_id_is_none_by_default(
        self, client: TestClient
    ) -> None:
        data = client.post("/query", json={"question": "test"}).json()
        assert data["conversation_id"] is None

    def test_query_with_conversation_id_echoes_it(
        self, client: TestClient, fake_conv_store: ConversationStore
    ) -> None:
        session = fake_conv_store.create_session()
        data = client.post(
            "/query",
            json={"question": "Follow up?", "conversation_id": session.session_id},
        ).json()
        assert data["conversation_id"] == session.session_id


# ── 8. Phase 3 — Conversations ────────────────────────────────────────────────

class TestConversations:
    def test_create_conversation_returns_201(self, client: TestClient) -> None:
        response = client.post("/conversations")
        assert response.status_code == 201

    def test_create_conversation_response_has_session_id(
        self, client: TestClient
    ) -> None:
        data = client.post("/conversations").json()
        assert "session_id" in data
        assert len(data["session_id"]) == 36  # UUID4

    def test_create_conversation_response_has_message(
        self, client: TestClient
    ) -> None:
        data = client.post("/conversations").json()
        assert "message" in data

    def test_two_conversations_have_different_ids(self, client: TestClient) -> None:
        id1 = client.post("/conversations").json()["session_id"]
        id2 = client.post("/conversations").json()["session_id"]
        assert id1 != id2

    def test_get_conversation_returns_200(self, client: TestClient) -> None:
        session_id = client.post("/conversations").json()["session_id"]
        response = client.get(f"/conversations/{session_id}")
        assert response.status_code == 200

    def test_get_conversation_response_schema(self, client: TestClient) -> None:
        session_id = client.post("/conversations").json()["session_id"]
        data = client.get(f"/conversations/{session_id}").json()
        assert "session_id" in data
        assert "turn_count" in data
        assert "history" in data
        assert "created_at" in data
        assert "last_active" in data

    def test_get_nonexistent_conversation_returns_404(
        self, client: TestClient
    ) -> None:
        response = client.get("/conversations/nonexistent-id")
        assert response.status_code == 404

    def test_new_conversation_has_empty_history(self, client: TestClient) -> None:
        session_id = client.post("/conversations").json()["session_id"]
        data = client.get(f"/conversations/{session_id}").json()
        assert data["history"] == []
        assert data["turn_count"] == 0

    def test_delete_conversation_returns_200(self, client: TestClient) -> None:
        session_id = client.post("/conversations").json()["session_id"]
        response = client.delete(f"/conversations/{session_id}")
        assert response.status_code == 200

    def test_delete_conversation_response_schema(self, client: TestClient) -> None:
        session_id = client.post("/conversations").json()["session_id"]
        data = client.delete(f"/conversations/{session_id}").json()
        assert data["status"] == "deleted"
        assert data["session_id"] == session_id

    def test_delete_nonexistent_conversation_returns_404(
        self, client: TestClient
    ) -> None:
        response = client.delete("/conversations/nonexistent-id")
        assert response.status_code == 404

    def test_deleted_conversation_not_retrievable(self, client: TestClient) -> None:
        session_id = client.post("/conversations").json()["session_id"]
        client.delete(f"/conversations/{session_id}")
        response = client.get(f"/conversations/{session_id}")
        assert response.status_code == 404

    def test_health_version_is_3(self, client: TestClient) -> None:
        """Phase 4 bumps the API version to 4.0.0."""
        data = client.get("/health").json()
        assert data["version"] == "4.0.0"
