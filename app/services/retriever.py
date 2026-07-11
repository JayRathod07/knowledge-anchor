"""
app/services/retriever.py
──────────────────────────
Advanced retrieval pipeline for Phase 3 (M12 + M13 + M14).

Components:
  ┌─────────────────────────────────────────────────────────────────┐
  │  Query ──▶ [Optional: QueryRewriter] ──▶ Rewritten Query       │
  │                                              │                  │
  │                    ┌─────────────────────────┤                  │
  │                    ▼                         ▼                  │
  │            BM25Retriever              VectorStore.search()      │
  │          (keyword search)           (semantic search)           │
  │                    └────────────┬────────────┘                  │
  │                                 ▼                               │
  │                    Reciprocal Rank Fusion (RRF)                 │
  │                                 │                               │
  │                                 ▼                               │
  │            [Optional: CrossEncoderReranker]                     │
  │                                 │                               │
  │                                 ▼                               │
  │                        Top-K ranked chunks                      │
  └─────────────────────────────────────────────────────────────────┘

Design decisions:
  • BM25 is built at query time from the ChromaDB collection contents.
    This avoids maintaining a separate index and keeps the system simple.
    For very large collections (>50k chunks) you'd persist the BM25 index.
  • Reciprocal Rank Fusion (k=60) is used to merge ranked lists. RRF is
    parameter-free, robust, and consistently outperforms score-based fusion.
  • Re-ranking via sentence-transformers is optional and guarded by a
    try/import so the service starts even without the library installed.
  • Query rewriting adds ~0.5s latency (one LLM call). It's disabled by
    default and can be toggled per-request or globally via config.
  • All components are independently testable via dependency injection.
"""

import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from openai import AsyncOpenAI, OpenAIError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.services.vector_store import SearchResult, VectorStore

logger = logging.getLogger(__name__)

# ── BM25 import (rank_bm25) ───────────────────────────────────────────────────
try:
    from rank_bm25 import BM25Okapi
    _BM25_AVAILABLE = True
except ImportError:
    _BM25_AVAILABLE = False
    logger.warning(
        "retriever: rank_bm25 not installed — hybrid search will fall back to "
        "pure vector search. Install with: pip install rank-bm25"
    )

# ── Cross-encoder import (sentence-transformers) ──────────────────────────────
try:
    from sentence_transformers import CrossEncoder
    _CROSS_ENCODER_AVAILABLE = True
except ImportError:
    _CROSS_ENCODER_AVAILABLE = False
    logger.info(
        "retriever: sentence-transformers not installed — re-ranking disabled. "
        "Install with: pip install sentence-transformers"
    )


# ── Query Rewriter ────────────────────────────────────────────────────────────

class QueryRewriter:
    """
    Uses an LLM to reformulate user queries for better retrieval.

    Why it helps:
      • Users ask vague questions ("what does it say about pay?")
      • The rewriter expands them into precise retrieval queries
        ("salary, compensation, and pay structure information")
      • Reduces vocabulary mismatch between query and document language

    Args:
        client    : An AsyncOpenAI client.
        llm_model : Chat completion model to use for rewriting.
    """

    _REWRITE_PROMPT = (
        "You are a search query optimizer. Your job is to rewrite a user's "
        "question into a precise search query that will retrieve the most "
        "relevant document chunks from a vector database.\n\n"
        "Rules:\n"
        "1. Keep the core intent of the original question.\n"
        "2. Expand abbreviations and resolve pronouns.\n"
        "3. Add relevant synonyms or related terms in parentheses.\n"
        "4. Output ONLY the rewritten query — no explanation, no preamble.\n\n"
        "Original question: {question}\n"
        "Rewritten search query:"
    )

    def __init__(self, client: AsyncOpenAI, llm_model: str = "gpt-4o-mini") -> None:
        self._client = client
        self._llm_model = llm_model

    @retry(
        retry=retry_if_exception_type(OpenAIError),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        stop=stop_after_attempt(2),
        reraise=True,
    )
    async def rewrite(self, question: str) -> str:
        """
        Rewrite a user question into an optimised retrieval query.

        Returns the original question unchanged on any error so the
        pipeline can continue gracefully.
        """
        try:
            response = await self._client.chat.completions.create(
                model=self._llm_model,
                messages=[
                    {
                        "role": "user",
                        "content": self._REWRITE_PROMPT.format(question=question),
                    }
                ],
                temperature=0.0,
                max_tokens=200,
            )
            rewritten = response.choices[0].message.content or question
            rewritten = rewritten.strip()
            logger.info(
                "QueryRewriter: '%s' -> '%s'",
                question[:60],
                rewritten[:60],
            )
            return rewritten
        except Exception as exc:
            logger.warning("QueryRewriter failed, using original query: %s", exc)
            return question


# ── BM25 Retriever ────────────────────────────────────────────────────────────

class BM25Retriever:
    """
    Keyword-based retrieval using BM25 Okapi algorithm.

    Built on top of the ChromaDB collection — fetches all document text
    at query time and runs BM25 scoring in memory.

    This is efficient for collections up to ~20k chunks. Larger collections
    should use a dedicated search index (Elasticsearch, Typesense, etc.).
    """

    def __init__(self, vector_store: VectorStore) -> None:
        self._vector_store = vector_store

    def search(self, query: str, top_k: int = 10) -> List[SearchResult]:
        """
        Retrieve top-k chunks by BM25 keyword relevance.

        Returns an empty list if rank_bm25 is not installed or if the
        collection is empty.
        """
        if not _BM25_AVAILABLE:
            return []

        # Fetch all documents from ChromaDB
        try:
            all_data = self._vector_store._collection.get(
                include=["documents", "metadatas"]
            )
        except Exception as exc:
            logger.error("BM25Retriever: Failed to fetch documents: %s", exc)
            return []

        ids = all_data.get("ids", [])
        documents = all_data.get("documents", [])
        metadatas = all_data.get("metadatas", [])

        if not documents:
            return []

        # Tokenise (simple whitespace split — sufficient for BM25)
        tokenised = [doc.lower().split() for doc in documents]
        bm25 = BM25Okapi(tokenised)

        query_tokens = query.lower().split()
        scores = bm25.get_scores(query_tokens)

        # Get top-k by BM25 score (highest first)
        n = min(top_k, len(scores))
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]

        results = []
        for idx in top_indices:
            if scores[idx] <= 0:
                continue  # skip zero-score (not matching) results
            results.append(
                SearchResult(
                    chunk_id=ids[idx],
                    content=documents[idx],
                    metadata=metadatas[idx] or {},
                    distance=float(1.0 / (1.0 + scores[idx])),  # normalise to [0,1]
                )
            )

        logger.debug(
            "BM25Retriever: query='%s' -> %d results", query[:60], len(results)
        )
        return results


# ── Reciprocal Rank Fusion ────────────────────────────────────────────────────

def reciprocal_rank_fusion(
    ranked_lists: List[List[SearchResult]],
    k: int = 60,
) -> List[SearchResult]:
    """
    Merge multiple ranked result lists using Reciprocal Rank Fusion.

    RRF formula: score(d) = Σ 1 / (k + rank(d))
    where rank is 1-indexed position in each list.

    Args:
        ranked_lists : List of ranked SearchResult lists (e.g. [bm25_results, vector_results]).
        k            : Smoothing constant (default 60 is standard in literature).

    Returns:
        A single deduplicated list sorted by RRF score (best first).
        Documents are deduplicated by chunk_id, keeping the entry with
        the best (lowest) distance value.
    """
    rrf_scores: Dict[str, float] = {}
    chunk_store: Dict[str, SearchResult] = {}

    for ranked_list in ranked_lists:
        for rank, result in enumerate(ranked_list, start=1):
            cid = result.chunk_id
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)
            # Keep the best-distance version of duplicate chunks
            if cid not in chunk_store or result.distance < chunk_store[cid].distance:
                chunk_store[cid] = result

    # Sort by RRF score (descending = best first)
    sorted_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)
    return [chunk_store[cid] for cid in sorted_ids]


# ── Cross-Encoder Reranker ────────────────────────────────────────────────────

class CrossEncoderReranker:
    """
    Re-ranks retrieval results using a sentence-transformers CrossEncoder.

    A cross-encoder considers both the query AND the candidate passage
    simultaneously, producing a more accurate relevance score than
    the bi-encoder embeddings used for initial retrieval.

    Model: cross-encoder/ms-marco-MiniLM-L-6-v2 (fast, ~80MB, great quality)
    This is automatically downloaded on first use by sentence-transformers.

    Falls back to the original order if sentence-transformers is not installed.
    """

    _DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(self, model_name: str = _DEFAULT_MODEL) -> None:
        self._model = None
        if _CROSS_ENCODER_AVAILABLE:
            try:
                self._model = CrossEncoder(model_name)
                logger.info("CrossEncoderReranker: Loaded model '%s'", model_name)
            except Exception as exc:
                logger.warning(
                    "CrossEncoderReranker: Failed to load model '%s': %s — "
                    "re-ranking disabled.", model_name, exc
                )

    def rerank(
        self,
        query: str,
        results: List[SearchResult],
        top_k: int = 5,
    ) -> List[SearchResult]:
        """
        Score each (query, passage) pair with the cross-encoder and re-sort.

        Returns the top_k best results. If the model is unavailable, returns
        the first top_k results from the input (preserving original order).
        """
        if self._model is None or not results:
            return results[:top_k]

        pairs = [(query, r.content) for r in results]
        try:
            scores = self._model.predict(pairs)
        except Exception as exc:
            logger.warning("CrossEncoderReranker.rerank() failed: %s", exc)
            return results[:top_k]

        # Attach cross-encoder score as distance (lower = better → negate)
        scored = sorted(
            zip(scores, results),
            key=lambda x: x[0],
            reverse=True,  # higher cross-encoder score = more relevant
        )

        top = [
            SearchResult(
                chunk_id=r.chunk_id,
                content=r.content,
                metadata=r.metadata,
                distance=float(1.0 / (1.0 + math.exp(score))),  # sigmoid → [0,1]
            )
            for score, r in scored[:top_k]
        ]

        logger.debug(
            "CrossEncoderReranker: Reranked %d results to top-%d", len(results), top_k
        )
        return top


# ── Hybrid Retriever (main entry point) ──────────────────────────────────────

@dataclass
class RetrievalResult:
    """
    Output of the HybridRetriever.

    Attributes:
        chunks          : Final ranked list of retrieved chunks.
        original_query  : The query as submitted by the user.
        rewritten_query : The LLM-rewritten query (same as original if not rewritten).
        used_hybrid     : Whether hybrid (BM25+vector) search was used.
        used_reranking  : Whether cross-encoder re-ranking was applied.
    """
    chunks: List[SearchResult]
    original_query: str
    rewritten_query: str
    used_hybrid: bool
    used_reranking: bool


class HybridRetriever:
    """
    Orchestrates the full Phase 3 retrieval pipeline.

    Features (all individually toggleable):
      1. Query rewriting   — LLM reformulates the query for better recall
      2. BM25 keyword search — catches exact-match terms semantic search misses
      3. Vector semantic search — captures conceptual similarity
      4. RRF fusion        — merges BM25 + vector ranked lists
      5. Cross-encoder re-ranking — precision re-scoring of top candidates

    Args:
        vector_store      : Shared VectorStore instance.
        openai_api_key    : OpenAI API key (used by QueryRewriter).
        llm_model         : Model for query rewriting.
        top_k             : Final number of chunks to return after all stages.
        bm25_top_k        : How many BM25 candidates to retrieve before RRF.
        use_hybrid        : Enable BM25 + vector fusion (default: True).
        use_reranking     : Enable cross-encoder re-ranking (default: False).
        use_query_rewriting : Enable LLM query rewriting (default: False).
        reranker_model    : Cross-encoder model name.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        openai_api_key: str,
        llm_model: str = "gpt-4o-mini",
        top_k: int = 5,
        bm25_top_k: int = 10,
        use_hybrid: bool = True,
        use_reranking: bool = False,
        use_query_rewriting: bool = False,
        reranker_model: str = CrossEncoderReranker._DEFAULT_MODEL,
        llm_base_url: str = "",
    ) -> None:
        self._vector_store = vector_store
        self._top_k = top_k
        self._bm25_top_k = bm25_top_k
        self._use_hybrid = use_hybrid and _BM25_AVAILABLE
        self._use_reranking = use_reranking and _CROSS_ENCODER_AVAILABLE
        self._use_query_rewriting = use_query_rewriting

        # Sub-components
        self._bm25 = BM25Retriever(vector_store)
        self._reranker = CrossEncoderReranker(reranker_model) if use_reranking else None
        self._query_rewriter: Optional[QueryRewriter] = None
        if use_query_rewriting and openai_api_key:
            client_kwargs = {"api_key": openai_api_key}
            if llm_base_url:
                client_kwargs["base_url"] = llm_base_url
            client = AsyncOpenAI(**client_kwargs)
            self._query_rewriter = QueryRewriter(client, llm_model)

        logger.info(
            "HybridRetriever initialised: hybrid=%s, reranking=%s, rewriting=%s, top_k=%d",
            self._use_hybrid,
            self._use_reranking,
            self._use_query_rewriting,
            top_k,
        )

    async def retrieve(self, query: str) -> RetrievalResult:
        """
        Run the full retrieval pipeline and return ranked chunks.

        Steps:
          1. Optionally rewrite the query via LLM
          2. Run BM25 keyword search (if hybrid enabled)
          3. Run vector semantic search
          4. Merge with RRF (if hybrid enabled, else use vector results only)
          5. Optionally re-rank the merged list with a cross-encoder
          6. Return top_k chunks
        """
        original_query = query
        rewritten_query = query

        # ── Step 1: Query rewriting ────────────────────────────────────────
        if self._use_query_rewriting and self._query_rewriter:
            rewritten_query = await self._query_rewriter.rewrite(query)

        # ── Step 2 & 3: Retrieval ──────────────────────────────────────────
        # Retrieve more candidates than top_k for re-ranking quality
        retrieve_k = max(self._top_k * 3, self._bm25_top_k)

        vector_results = self._vector_store.search(rewritten_query, top_k=retrieve_k)

        if self._use_hybrid:
            bm25_results = self._bm25.search(rewritten_query, top_k=self._bm25_top_k)
            merged = reciprocal_rank_fusion([bm25_results, vector_results])
            logger.info(
                "HybridRetriever: BM25=%d, vector=%d -> merged=%d (RRF)",
                len(bm25_results), len(vector_results), len(merged),
            )
        else:
            merged = vector_results
            logger.info(
                "HybridRetriever: vector-only=%d results", len(merged)
            )

        # ── Step 4: Re-ranking ─────────────────────────────────────────────
        used_reranking = False
        if self._use_reranking and self._reranker and merged:
            merged = self._reranker.rerank(rewritten_query, merged, top_k=self._top_k)
            used_reranking = True
        else:
            merged = merged[: self._top_k]

        return RetrievalResult(
            chunks=merged,
            original_query=original_query,
            rewritten_query=rewritten_query,
            used_hybrid=self._use_hybrid,
            used_reranking=used_reranking,
        )
