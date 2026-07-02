"""
tests/unit/test_retriever.py
──────────────────────────────
Unit tests for the Phase 3 retrieval components:
  - reciprocal_rank_fusion()
  - BM25Retriever
  - QueryRewriter
  - HybridRetriever

Strategy:
  • All external dependencies (VectorStore, OpenAI) are mocked.
  • BM25 is tested with mock ChromaDB .get() responses.
  • HybridRetriever is tested end-to-end with all mocked sub-components.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.retriever import (
    BM25Retriever,
    HybridRetriever,
    QueryRewriter,
    reciprocal_rank_fusion,
)
from app.services.vector_store import SearchResult


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_result(chunk_id: str, content: str = "content", distance: float = 0.1) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        content=content,
        metadata={"source": "test.pdf"},
        distance=distance,
    )


# ── Reciprocal Rank Fusion ────────────────────────────────────────────────────

class TestReciprocalRankFusion:
    def test_empty_lists_returns_empty(self) -> None:
        assert reciprocal_rank_fusion([]) == []

    def test_single_list_preserves_order(self) -> None:
        results = [make_result("a"), make_result("b"), make_result("c")]
        fused = reciprocal_rank_fusion([results])
        # Order should be preserved (a gets rank 1, b rank 2, c rank 3)
        assert fused[0].chunk_id == "a"
        assert fused[1].chunk_id == "b"
        assert fused[2].chunk_id == "c"

    def test_two_lists_with_overlap_deduplicates(self) -> None:
        list1 = [make_result("a"), make_result("b")]
        list2 = [make_result("b"), make_result("c")]
        fused = reciprocal_rank_fusion([list1, list2])
        ids = [r.chunk_id for r in fused]
        # "b" appears in both lists so it should only appear once
        assert ids.count("b") == 1

    def test_shared_results_rank_higher(self) -> None:
        # "b" appears in BOTH lists → should beat "a" and "c" which appear in one
        list1 = [make_result("a"), make_result("b")]
        list2 = [make_result("b"), make_result("c")]
        fused = reciprocal_rank_fusion([list1, list2])
        assert fused[0].chunk_id == "b"

    def test_output_length_equals_unique_chunks(self) -> None:
        list1 = [make_result("x"), make_result("y")]
        list2 = [make_result("y"), make_result("z")]
        fused = reciprocal_rank_fusion([list1, list2])
        assert len(fused) == 3  # x, y, z (y deduplicated)

    def test_returns_search_result_objects(self) -> None:
        results = [make_result("a")]
        fused = reciprocal_rank_fusion([results])
        assert all(isinstance(r, SearchResult) for r in fused)

    def test_custom_k_parameter_affects_scores(self) -> None:
        """RRF with very large k flattens scores — all results should still appear."""
        results = [make_result("a"), make_result("b")]
        fused_default = reciprocal_rank_fusion([results], k=60)
        fused_large_k = reciprocal_rank_fusion([results], k=1000)
        # Both should return the same 2 results (just with different scores)
        assert len(fused_default) == len(fused_large_k) == 2


# ── BM25 Retriever ────────────────────────────────────────────────────────────

class TestBM25Retriever:
    @pytest.fixture
    def mock_vector_store(self) -> MagicMock:
        store = MagicMock()
        store._collection = MagicMock()
        # Simulate ChromaDB .get() response
        store._collection.get.return_value = {
            "ids": ["id1", "id2", "id3"],
            "documents": [
                "The contract termination clause requires 30 days notice.",
                "Salary and compensation details are in section 4.",
                "The governing law is the state of California.",
            ],
            "metadatas": [
                {"source": "contract.pdf", "page": 1},
                {"source": "contract.pdf", "page": 4},
                {"source": "contract.pdf", "page": 9},
            ],
        }
        return store

    def test_search_returns_list(self, mock_vector_store: MagicMock) -> None:
        retriever = BM25Retriever(mock_vector_store)
        results = retriever.search("termination clause", top_k=3)
        assert isinstance(results, list)

    def test_search_returns_search_result_objects(
        self, mock_vector_store: MagicMock
    ) -> None:
        retriever = BM25Retriever(mock_vector_store)
        results = retriever.search("salary compensation", top_k=3)
        for r in results:
            assert isinstance(r, SearchResult)

    def test_search_respects_top_k(self, mock_vector_store: MagicMock) -> None:
        retriever = BM25Retriever(mock_vector_store)
        results = retriever.search("contract", top_k=2)
        assert len(results) <= 2

    def test_keyword_match_ranks_higher(self, mock_vector_store: MagicMock) -> None:
        retriever = BM25Retriever(mock_vector_store)
        results = retriever.search("termination", top_k=3)
        # The chunk mentioning "termination" should be ranked first
        assert results[0].chunk_id == "id1"

    def test_empty_collection_returns_empty_list(self) -> None:
        store = MagicMock()
        store._collection = MagicMock()
        store._collection.get.return_value = {
            "ids": [],
            "documents": [],
            "metadatas": [],
        }
        retriever = BM25Retriever(store)
        results = retriever.search("anything", top_k=5)
        assert results == []

    def test_search_results_have_distance(self, mock_vector_store: MagicMock) -> None:
        retriever = BM25Retriever(mock_vector_store)
        results = retriever.search("contract termination", top_k=3)
        for r in results:
            assert 0.0 <= r.distance <= 1.0


# ── Query Rewriter ────────────────────────────────────────────────────────────

class TestQueryRewriter:
    @pytest.fixture
    def mock_openai_client(self) -> AsyncMock:
        client = AsyncMock()
        response = MagicMock()
        response.choices = [MagicMock()]
        response.choices[0].message.content = "termination notice period contract requirements"
        client.chat.completions.create.return_value = response
        return client

    @pytest.mark.asyncio
    async def test_rewrite_returns_string(self, mock_openai_client: AsyncMock) -> None:
        rewriter = QueryRewriter(mock_openai_client)
        result = await rewriter.rewrite("when can I leave?")
        assert isinstance(result, str)
        assert len(result) > 0

    @pytest.mark.asyncio
    async def test_rewrite_returns_openai_content(
        self, mock_openai_client: AsyncMock
    ) -> None:
        rewriter = QueryRewriter(mock_openai_client)
        result = await rewriter.rewrite("when can I leave?")
        assert "termination" in result

    @pytest.mark.asyncio
    async def test_rewrite_falls_back_on_error(self) -> None:
        """If OpenAI call fails, the original question is returned unchanged."""
        client = AsyncMock()
        client.chat.completions.create.side_effect = Exception("Network error")
        rewriter = QueryRewriter(client)
        original = "What is the salary?"
        result = await rewriter.rewrite(original)
        assert result == original


# ── Hybrid Retriever ──────────────────────────────────────────────────────────

class TestHybridRetriever:
    @pytest.fixture
    def mock_vector_store(self) -> MagicMock:
        store = MagicMock()
        # search() returns two results
        store.search.return_value = [
            make_result("vec-1", "Vector result 1"),
            make_result("vec-2", "Vector result 2"),
        ]
        # _collection.get() for BM25
        store._collection = MagicMock()
        store._collection.get.return_value = {
            "ids": ["vec-1", "bm25-only"],
            "documents": ["Vector result 1", "BM25 only result"],
            "metadatas": [
                {"source": "a.pdf", "page": 1},
                {"source": "b.pdf", "page": 2},
            ],
        }
        return store

    @pytest.mark.asyncio
    async def test_retrieve_returns_retrieval_result(
        self, mock_vector_store: MagicMock
    ) -> None:
        with patch("app.services.retriever.AsyncOpenAI"):
            retriever = HybridRetriever(
                vector_store=mock_vector_store,
                openai_api_key="sk-fake",
                use_hybrid=True,
                use_reranking=False,
                use_query_rewriting=False,
                top_k=5,
            )
        from app.services.retriever import RetrievalResult
        result = await retriever.retrieve("test query")
        assert isinstance(result, RetrievalResult)

    @pytest.mark.asyncio
    async def test_retrieve_returns_chunks(self, mock_vector_store: MagicMock) -> None:
        with patch("app.services.retriever.AsyncOpenAI"):
            retriever = HybridRetriever(
                vector_store=mock_vector_store,
                openai_api_key="sk-fake",
                use_hybrid=False,
                use_reranking=False,
                use_query_rewriting=False,
                top_k=5,
            )
        result = await retriever.retrieve("test query")
        assert len(result.chunks) > 0
        assert all(isinstance(c, SearchResult) for c in result.chunks)

    @pytest.mark.asyncio
    async def test_vector_only_mode(self, mock_vector_store: MagicMock) -> None:
        with patch("app.services.retriever.AsyncOpenAI"):
            retriever = HybridRetriever(
                vector_store=mock_vector_store,
                openai_api_key="sk-fake",
                use_hybrid=False,
                use_reranking=False,
                use_query_rewriting=False,
                top_k=5,
            )
        result = await retriever.retrieve("question")
        assert result.used_hybrid is False

    @pytest.mark.asyncio
    async def test_original_query_preserved(self, mock_vector_store: MagicMock) -> None:
        with patch("app.services.retriever.AsyncOpenAI"):
            retriever = HybridRetriever(
                vector_store=mock_vector_store,
                openai_api_key="sk-fake",
                use_hybrid=False,
                use_reranking=False,
                use_query_rewriting=False,
                top_k=5,
            )
        result = await retriever.retrieve("original question")
        assert result.original_query == "original question"

    @pytest.mark.asyncio
    async def test_rewritten_query_equals_original_when_no_rewriting(
        self, mock_vector_store: MagicMock
    ) -> None:
        with patch("app.services.retriever.AsyncOpenAI"):
            retriever = HybridRetriever(
                vector_store=mock_vector_store,
                openai_api_key="sk-fake",
                use_hybrid=False,
                use_reranking=False,
                use_query_rewriting=False,
                top_k=5,
            )
        result = await retriever.retrieve("test")
        assert result.rewritten_query == result.original_query

    @pytest.mark.asyncio
    async def test_calls_vector_store_search(self, mock_vector_store: MagicMock) -> None:
        with patch("app.services.retriever.AsyncOpenAI"):
            retriever = HybridRetriever(
                vector_store=mock_vector_store,
                openai_api_key="sk-fake",
                use_hybrid=False,
                use_reranking=False,
                use_query_rewriting=False,
                top_k=5,
            )
        await retriever.retrieve("my question")
        mock_vector_store.search.assert_called_once()
