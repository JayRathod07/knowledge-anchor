"""
tests/unit/test_rag_engine.py
──────────────────────────────
Unit tests for the RAGEngine service.

Strategy:
  • All external dependencies (VectorStore, OpenAI) are mocked.
  • Tests verify business logic: context building, message formatting,
    error handling, and response structure.
  • No real API calls are made — tests run without internet access.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.rag_engine import ChatMessage, RAGEngine, RAGResponse
from app.services.vector_store import SearchResult


# ── Fixtures ──────────────────────────────────────────────────────────────────

def make_search_result(
    content: str = "Sample content",
    source: str = "doc.pdf",
    page: int = 1,
    distance: float = 0.1,
) -> SearchResult:
    """Factory helper to create SearchResult instances for tests."""
    return SearchResult(
        chunk_id="test-id",
        content=content,
        metadata={"source": source, "page": page, "type": "pdf"},
        distance=distance,
    )


@pytest.fixture
def mock_vector_store() -> MagicMock:
    """Mock VectorStore that returns predictable search results."""
    store = MagicMock()
    store.search.return_value = [
        make_search_result("Paris is the capital of France.", source="geography.pdf", page=1),
        make_search_result("France is in Western Europe.", source="geography.pdf", page=2),
    ]
    return store


@pytest.fixture
def mock_openai_response() -> MagicMock:
    """Mock OpenAI ChatCompletion response."""
    choice = MagicMock()
    choice.message.content = "Paris is the capital of France [Source: geography.pdf, Page: 1]."

    usage = MagicMock()
    usage.total_tokens = 123

    response = MagicMock()
    response.choices = [choice]
    response.usage = usage

    return response


@pytest.fixture
def rag_engine(mock_vector_store: MagicMock) -> RAGEngine:
    """RAGEngine with a mock VectorStore and mocked AsyncOpenAI client."""
    with patch("app.services.rag_engine.AsyncOpenAI") as mock_openai_cls:
        mock_openai_cls.return_value = AsyncMock()
        engine = RAGEngine(
            vector_store=mock_vector_store,
            openai_api_key="sk-fake-test-key",
            llm_model="gpt-4o-mini",
            top_k=5,
        )
    return engine


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestBuildContext:
    """Tests for the _build_context private method."""

    def test_empty_chunks_returns_no_context_message(self, rag_engine: RAGEngine) -> None:
        context = rag_engine._build_context([])
        assert "No relevant context" in context

    def test_single_chunk_includes_source(self, rag_engine: RAGEngine) -> None:
        chunks = [make_search_result("Some text", source="test.pdf", page=3)]
        context = rag_engine._build_context(chunks)
        assert "test.pdf" in context
        assert "Page 3" in context
        assert "Some text" in context

    def test_multiple_chunks_are_separated(self, rag_engine: RAGEngine) -> None:
        chunks = [
            make_search_result("First chunk", source="a.pdf", page=1),
            make_search_result("Second chunk", source="b.pdf", page=2),
        ]
        context = rag_engine._build_context(chunks)
        assert "First chunk" in context
        assert "Second chunk" in context
        assert "---" in context  # separator between chunks

    def test_paragraph_metadata_used(self, rag_engine: RAGEngine) -> None:
        result = SearchResult(
            chunk_id="x",
            content="Paragraph content",
            metadata={"source": "doc.docx", "paragraph": 5, "type": "docx"},
            distance=0.2,
        )
        context = rag_engine._build_context([result])
        assert "Paragraph 5" in context

    def test_block_metadata_used(self, rag_engine: RAGEngine) -> None:
        result = SearchResult(
            chunk_id="y",
            content="Block content",
            metadata={"source": "notes.txt", "block": 3, "type": "txt"},
            distance=0.3,
        )
        context = rag_engine._build_context([result])
        assert "Block 3" in context

    def test_unknown_location_shows_na(self, rag_engine: RAGEngine) -> None:
        result = SearchResult(
            chunk_id="z",
            content="No location",
            metadata={"source": "mystery.pdf"},
            distance=0.5,
        )
        context = rag_engine._build_context([result])
        assert "N/A" in context


class TestBuildMessages:
    """Tests for the _build_messages private method."""

    def test_always_has_system_message_first(self, rag_engine: RAGEngine) -> None:
        messages = rag_engine._build_messages("What?", "Some context", [])
        assert messages[0]["role"] == "system"

    def test_last_message_is_user(self, rag_engine: RAGEngine) -> None:
        messages = rag_engine._build_messages("What?", "Context here", [])
        assert messages[-1]["role"] == "user"

    def test_user_message_contains_question_and_context(self, rag_engine: RAGEngine) -> None:
        messages = rag_engine._build_messages("What is AI?", "AI is...", [])
        user_content = messages[-1]["content"]
        assert "What is AI?" in user_content
        assert "AI is..." in user_content

    def test_conversation_history_injected(self, rag_engine: RAGEngine) -> None:
        history = [
            ChatMessage(role="user", content="Previous question"),
            ChatMessage(role="assistant", content="Previous answer"),
        ]
        messages = rag_engine._build_messages("Follow-up?", "Context", history)
        roles = [m["role"] for m in messages]
        assert "user" in roles
        assert "assistant" in roles
        # History appears between system and final user message
        assert messages[1]["content"] == "Previous question"
        assert messages[2]["content"] == "Previous answer"

    def test_empty_history_gives_two_messages(self, rag_engine: RAGEngine) -> None:
        messages = rag_engine._build_messages("Q?", "C", [])
        assert len(messages) == 2  # system + user


class TestQuery:
    """Tests for the public query() method."""

    @pytest.mark.asyncio
    async def test_query_returns_rag_response(
        self,
        rag_engine: RAGEngine,
        mock_openai_response: MagicMock,
    ) -> None:
        with patch.object(rag_engine, "_call_openai", new_callable=AsyncMock) as mock_call:
            mock_call.return_value = mock_openai_response
            result = await rag_engine.query("What is the capital of France?")

        assert isinstance(result, RAGResponse)
        assert "Paris" in result.answer
        assert result.tokens_used == 123
        assert result.model == "gpt-4o-mini"

    @pytest.mark.asyncio
    async def test_query_calls_vector_store_search(
        self,
        rag_engine: RAGEngine,
        mock_vector_store: MagicMock,
        mock_openai_response: MagicMock,
    ) -> None:
        with patch.object(rag_engine, "_call_openai", new_callable=AsyncMock) as mock_call:
            mock_call.return_value = mock_openai_response
            await rag_engine.query("Test question")

        mock_vector_store.search.assert_called_once_with("Test question", top_k=5)

    @pytest.mark.asyncio
    async def test_query_includes_sources_in_response(
        self,
        rag_engine: RAGEngine,
        mock_openai_response: MagicMock,
    ) -> None:
        with patch.object(rag_engine, "_call_openai", new_callable=AsyncMock) as mock_call:
            mock_call.return_value = mock_openai_response
            result = await rag_engine.query("Question")

        assert len(result.sources) == 2   # matches mock_vector_store's 2 results

    @pytest.mark.asyncio
    async def test_empty_question_raises_value_error(self, rag_engine: RAGEngine) -> None:
        with pytest.raises(ValueError, match="cannot be empty"):
            await rag_engine.query("   ")

    @pytest.mark.asyncio
    async def test_whitespace_only_question_raises_value_error(self, rag_engine: RAGEngine) -> None:
        with pytest.raises(ValueError):
            await rag_engine.query("\n\t  ")

    @pytest.mark.asyncio
    async def test_query_with_conversation_history(
        self,
        rag_engine: RAGEngine,
        mock_openai_response: MagicMock,
    ) -> None:
        history = [
            ChatMessage(role="user", content="Previous Q"),
            ChatMessage(role="assistant", content="Previous A"),
        ]
        with patch.object(rag_engine, "_call_openai", new_callable=AsyncMock) as mock_call:
            mock_call.return_value = mock_openai_response
            result = await rag_engine.query("Follow-up", conversation_history=history)

        assert isinstance(result, RAGResponse)
        # The mock call should have been made with history included
        call_args = mock_call.call_args[0][0]  # messages list
        assert len(call_args) == 4  # system + 2 history + user
