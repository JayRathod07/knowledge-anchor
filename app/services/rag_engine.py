"""
app/services/rag_engine.py
───────────────────────────
Core RAG (Retrieval-Augmented Generation) engine — Phase 3 upgrade.

Phase 3 changes:
  • Accepts an optional HybridRetriever; falls back to plain VectorStore
    search when not provided (preserves Phase 2 compatibility).
  • Accepts an optional ConversationStore + conversation_id so every query
    can be part of a multi-turn session. History is injected into the prompt
    automatically and the new turn is persisted after generation.
  • RAGResponse now includes rewritten_query, used_hybrid, used_reranking
    for transparency / debugging.

Design decisions (unchanged from Phase 2):
  • Temperature 0.1 — near-deterministic, maximises factual accuracy.
  • System prompt mandates ONLY answering from provided context.
  • Tenacity retry with exponential backoff on OpenAI errors.
  • All external calls have explicit max_tokens to prevent runaway costs.
"""

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Optional

from openai import AsyncOpenAI, OpenAIError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from .vector_store import SearchResult, VectorStore

if TYPE_CHECKING:
    from app.services.retriever import HybridRetriever
    from app.services.conversation import ConversationStore

logger = logging.getLogger(__name__)


# ── Data Models ───────────────────────────────────────────────────────────────

@dataclass
class ChatMessage:
    """Represents a single message in a conversation."""
    role: str   # "user" | "assistant" | "system"
    content: str


@dataclass
class RAGResponse:
    """
    The complete response from a RAG query.

    Attributes:
        answer           : The LLM-generated answer grounded in document context.
        sources          : The retrieved chunks used to build the answer.
        tokens_used      : Total OpenAI tokens consumed by this request.
        model            : The LLM model that generated the answer.
        rewritten_query  : The query after optional LLM rewriting.
        used_hybrid      : Whether hybrid BM25+vector search was used.
        used_reranking   : Whether cross-encoder re-ranking was applied.
    """
    answer: str
    sources: List[SearchResult]
    tokens_used: int
    model: str
    rewritten_query: str = ""
    used_hybrid: bool = False
    used_reranking: bool = False


# ── RAG Engine ────────────────────────────────────────────────────────────────

class RAGEngine:
    """
    Orchestrates retrieval and generation to produce grounded, cited answers.

    Args:
        vector_store  : An initialised VectorStore instance.
        openai_api_key: Your OpenAI API key.
        llm_model     : Chat completion model to use (default: gpt-4o-mini).
        top_k         : Number of context chunks to retrieve per query.
        retriever     : Optional HybridRetriever. If provided it replaces the
                        plain vector search with the full Phase 3 pipeline.
        conversation_store : Optional ConversationStore for multi-turn sessions.
    """

    # ── System Prompt (the single most important configuration in a RAG system) ──
    _SYSTEM_PROMPT = """You are KnowledgeAnchor, a precise and reliable document assistant.

Your ONLY job is to answer questions using the context passages provided below.

STRICT RULES — follow all of them without exception:
1. Base your answer EXCLUSIVELY on the provided context. Do NOT use any outside knowledge.
2. For every factual claim in your answer, include a citation in the format:
       [Source: <filename>, Page: <page_number>]
   or  [Source: <filename>, Block: <block_number>]
   depending on what metadata is available.
3. If the context does NOT contain enough information to answer the question, respond with:
       "I cannot find this information in the uploaded documents."
   Do NOT guess, infer, or make up information.
4. Be concise but thorough. Do not pad your answer with unnecessary filler.
5. If multiple context passages contain relevant information, synthesise them into a single coherent answer.
"""

    def __init__(
        self,
        vector_store: VectorStore,
        openai_api_key: str,
        llm_model: str = "gpt-4o-mini",
        top_k: int = 5,
        retriever: Optional["HybridRetriever"] = None,
        conversation_store: Optional["ConversationStore"] = None,
        llm_base_url: str = "",
    ) -> None:
        self._vector_store = vector_store
        self._llm_model = llm_model
        self._top_k = top_k
        # Pass base_url only if explicitly set — allows Groq, OpenRouter, etc.
        client_kwargs = {"api_key": openai_api_key}
        if llm_base_url:
            client_kwargs["base_url"] = llm_base_url
        self._client = AsyncOpenAI(**client_kwargs)
        self._retriever = retriever
        self._conversation_store = conversation_store
        logger.info(
            "RAGEngine initialised: model=%s, top_k=%d, hybrid=%s, conversations=%s",
            llm_model,
            top_k,
            retriever is not None,
            conversation_store is not None,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    async def query(
        self,
        question: str,
        conversation_history: Optional[List[ChatMessage]] = None,
        conversation_id: Optional[str] = None,
    ) -> RAGResponse:
        """
        Execute a full RAG pipeline for a given question.

        Steps:
          1. Load conversation history (from store if conversation_id given,
             or from the passed list).
          2. Retrieve top-k context chunks (via HybridRetriever if available,
             else plain vector search).
          3. Format chunks into a structured context block with citation markers.
          4. Build the message list (system + history + user question).
          5. Call the OpenAI Chat Completion API with retry logic.
          6. Persist the new turn to the conversation store (if applicable).
          7. Return RAGResponse with answer, sources, and metadata.

        Args:
            question             : The user's natural-language question.
            conversation_history : Explicit history list (Phase 2 compatibility).
            conversation_id      : Session ID to auto-load + auto-save history.

        Returns:
            RAGResponse containing the answer, source chunks, and metadata.
        """
        if not question.strip():
            raise ValueError("Question cannot be empty.")

        # ── Step 1: Load history ───────────────────────────────────────────
        history: List[ChatMessage] = []
        if conversation_id and self._conversation_store:
            history = self._conversation_store.get_history(conversation_id)
            logger.info(
                "RAGEngine.query(): Loaded %d history turns for session '%s'",
                len(history),
                conversation_id,
            )
        elif conversation_history:
            history = conversation_history

        # ── Step 2: Retrieve relevant context chunks ───────────────────────
        rewritten_query = question
        used_hybrid = False
        used_reranking = False

        if self._retriever is not None:
            # Phase 3: full advanced retrieval pipeline
            from app.services.retriever import RetrievalResult
            result: RetrievalResult = await self._retriever.retrieve(question)
            chunks = result.chunks
            rewritten_query = result.rewritten_query
            used_hybrid = result.used_hybrid
            used_reranking = result.used_reranking
            logger.info(
                "RAGEngine.query(): HybridRetriever returned %d chunk(s)", len(chunks)
            )
        else:
            # Phase 1/2 fallback: plain vector search
            logger.info(
                "RAGEngine.query(): Retrieving top-%d chunks (vector-only)", self._top_k
            )
            chunks = self._vector_store.search(question, top_k=self._top_k)

        # ── Step 3: Build context block ────────────────────────────────────
        context = self._build_context(chunks)

        # ── Step 4: Compose the message list ──────────────────────────────
        messages = self._build_messages(question, context, history)

        # ── Step 5: Call OpenAI ────────────────────────────────────────────
        logger.info("RAGEngine.query(): Calling %s ...", self._llm_model)
        raw_response = await self._call_openai(messages)

        answer = raw_response.choices[0].message.content or ""
        tokens_used = raw_response.usage.total_tokens if raw_response.usage else 0

        logger.info(
            "RAGEngine.query(): Answer generated — %d tokens used, %d source(s) cited",
            tokens_used,
            len(chunks),
        )

        # ── Step 6: Persist turn to conversation store ────────────────────
        if conversation_id and self._conversation_store:
            self._conversation_store.add_turn(
                session_id=conversation_id,
                question=question,
                answer=answer,
            )

        return RAGResponse(
            answer=answer,
            sources=chunks,
            tokens_used=tokens_used,
            model=self._llm_model,
            rewritten_query=rewritten_query,
            used_hybrid=used_hybrid,
            used_reranking=used_reranking,
        )

    # ── Private Helpers ───────────────────────────────────────────────────────

    def _build_context(self, chunks: List[SearchResult]) -> str:
        """
        Format retrieved chunks into a structured context string for the prompt.

        Each chunk is labelled with its citation marker so the LLM can easily
        reproduce it in the answer.
        """
        if not chunks:
            return "No relevant context found in the uploaded documents."

        parts: List[str] = []
        for i, chunk in enumerate(chunks, start=1):
            meta = chunk.metadata
            source = meta.get("source", "Unknown")

            # Build the location descriptor (page / paragraph / block)
            if "page" in meta:
                location = f"Page {meta['page']}"
            elif "paragraph" in meta:
                location = f"Paragraph {meta['paragraph']}"
            elif "block" in meta:
                location = f"Block {meta['block']}"
            else:
                location = "N/A"

            label = f"[Context {i}] Source: {source}, {location}"
            parts.append(f"{label}\n{chunk.content}")

        return "\n\n---\n\n".join(parts)

    def _build_messages(
        self,
        question: str,
        context: str,
        history: List[ChatMessage],
    ) -> List[dict]:
        """Compose the full OpenAI-compatible message list."""
        messages: List[dict] = [
            {"role": "system", "content": self._SYSTEM_PROMPT},
        ]

        # Include prior conversation turns if this is a multi-turn session
        for turn in history:
            messages.append({"role": turn.role, "content": turn.content})

        # Inject context + question as the final user message
        user_content = (
            f"CONTEXT FROM DOCUMENTS:\n\n{context}\n\n"
            f"---\n\n"
            f"QUESTION: {question}"
        )
        messages.append({"role": "user", "content": user_content})

        return messages

    @retry(
        retry=retry_if_exception_type(OpenAIError),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def _call_openai(self, messages: List[dict]):
        """
        Call the OpenAI Chat Completion API with automatic exponential-backoff
        retry on transient errors (rate limits, network timeouts, etc.).
        """
        return await self._client.chat.completions.create(
            model=self._llm_model,
            messages=messages,
            temperature=0.1,        # near-deterministic: maximises factual accuracy
            max_tokens=1024,        # prevent runaway token usage
        )
