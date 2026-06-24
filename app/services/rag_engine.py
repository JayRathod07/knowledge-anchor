"""
app/services/rag_engine.py
───────────────────────────
Core RAG (Retrieval-Augmented Generation) engine.

Design decisions:
  • The engine is stateless: each query() call is fully self-contained.
  • Temperature is deliberately set to 0.1 (near-deterministic) to maximise
    factual accuracy and reduce hallucinations.
  • The system prompt explicitly mandates:
      1. Answer ONLY from provided context.
      2. Cite every claim with [Source: <filename>, Page/Block: <n>].
      3. If the answer is not in the context, say so explicitly — never guess.
  • Conversation history is accepted as an optional parameter so the same
    engine method can serve both single-turn Q&A and multi-turn chat sessions.
  • All external OpenAI calls use tenacity for automatic retry with exponential
    backoff to handle transient API errors gracefully.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Optional

from openai import AsyncOpenAI, OpenAIError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from .vector_store import SearchResult, VectorStore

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
        answer      : The LLM-generated answer grounded in document context.
        sources     : The retrieved chunks used to build the answer.
        tokens_used : Total OpenAI tokens consumed by this request.
        model       : The LLM model that generated the answer.
    """
    answer: str
    sources: List[SearchResult]
    tokens_used: int
    model: str


# ── RAG Engine ────────────────────────────────────────────────────────────────

class RAGEngine:
    """
    Orchestrates retrieval and generation to produce grounded, cited answers.

    Args:
        vector_store  : An initialised VectorStore instance.
        openai_api_key: Your OpenAI API key.
        llm_model     : Chat completion model to use (default: gpt-4o-mini).
        top_k         : Number of context chunks to retrieve per query.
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
    ) -> None:
        self._vector_store = vector_store
        self._llm_model = llm_model
        self._top_k = top_k
        self._client = AsyncOpenAI(api_key=openai_api_key)
        logger.info("RAGEngine initialised: model=%s, top_k=%d", llm_model, top_k)

    # ── Public API ────────────────────────────────────────────────────────────

    async def query(
        self,
        question: str,
        conversation_history: Optional[List[ChatMessage]] = None,
    ) -> RAGResponse:
        """
        Execute a full RAG pipeline for a given question.

        Steps:
          1. Retrieve top-k semantically similar chunks from ChromaDB.
          2. Format them into a structured context block with citation markers.
          3. Build the message list (system prompt + optional history + user question).
          4. Call the OpenAI Chat Completion API with retry logic.
          5. Return a RAGResponse with the answer, sources, and token usage.

        Args:
            question             : The user's natural-language question.
            conversation_history : Previous turns (for multi-turn chat sessions).

        Returns:
            RAGResponse containing the answer, source chunks, and metadata.
        """
        if not question.strip():
            raise ValueError("Question cannot be empty.")

        # ── Step 1: Retrieve relevant context chunks ──────────────────────────
        logger.info("RAGEngine.query(): Retrieving top-%d chunks for question: '%s...'",
                    self._top_k, question[:80])
        chunks = self._vector_store.search(question, top_k=self._top_k)

        # ── Step 2: Build context block ───────────────────────────────────────
        context = self._build_context(chunks)

        # ── Step 3: Compose the message list ─────────────────────────────────
        messages = self._build_messages(question, context, conversation_history or [])

        # ── Step 4: Call OpenAI ───────────────────────────────────────────────
        logger.info("RAGEngine.query(): Calling %s ...", self._llm_model)
        raw_response = await self._call_openai(messages)

        answer = raw_response.choices[0].message.content or ""
        tokens_used = raw_response.usage.total_tokens if raw_response.usage else 0

        logger.info(
            "RAGEngine.query(): Answer generated — %d tokens used, %d source(s) cited",
            tokens_used,
            len(chunks),
        )

        return RAGResponse(
            answer=answer,
            sources=chunks,
            tokens_used=tokens_used,
            model=self._llm_model,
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
