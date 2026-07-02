"""
app/services/conversation.py
──────────────────────────────
In-memory conversation session store for multi-turn chat (Phase 3 — M15).

Design decisions:
  • Pure in-memory storage (Python dict) — no database dependency.
    Suitable for a single-process deployment. In production you'd swap
    this for Redis or PostgreSQL using the same interface.
  • Sessions expire automatically after a configurable TTL so the process
    doesn't accumulate stale data indefinitely.
  • Thread-safe via a simple threading.Lock — FastAPI runs async but
    background tasks may access the store from worker threads.
  • The store is a singleton obtained via get_conversation_store() which
    is wired into FastAPI's DI system in dependencies.py.
"""

import logging
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional

from app.services.rag_engine import ChatMessage

logger = logging.getLogger(__name__)


# ── Data Models ───────────────────────────────────────────────────────────────

@dataclass
class ConversationSession:
    """
    A single conversation session holding ordered chat turns.

    Attributes:
        session_id   : UUID string identifying this conversation.
        history      : Ordered list of user/assistant ChatMessage turns.
        created_at   : When the session was created.
        last_active  : Timestamp of the last message — used for TTL expiry.
    """
    session_id: str
    history: List[ChatMessage] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.utcnow)
    last_active: datetime = field(default_factory=datetime.utcnow)

    def add_turn(self, question: str, answer: str) -> None:
        """Append a user question and assistant answer as two new turns."""
        self.history.append(ChatMessage(role="user", content=question))
        self.history.append(ChatMessage(role="assistant", content=answer))
        self.last_active = datetime.utcnow()

    @property
    def turn_count(self) -> int:
        """Number of complete Q&A exchanges (each exchange = 2 messages)."""
        return len(self.history) // 2

    def to_dict(self) -> dict:
        """Serialise the session for API responses."""
        return {
            "session_id": self.session_id,
            "turn_count": self.turn_count,
            "history": [
                {"role": msg.role, "content": msg.content}
                for msg in self.history
            ],
            "created_at": self.created_at.isoformat(),
            "last_active": self.last_active.isoformat(),
        }


# ── Conversation Store ────────────────────────────────────────────────────────

class ConversationStore:
    """
    Thread-safe in-memory store for conversation sessions.

    Args:
        ttl_minutes : Sessions inactive for longer than this are expired.
                      Set to 0 to disable expiry entirely.
    """

    def __init__(self, ttl_minutes: int = 30) -> None:
        self._sessions: Dict[str, ConversationSession] = {}
        self._ttl = timedelta(minutes=ttl_minutes) if ttl_minutes > 0 else None
        self._lock = threading.Lock()
        logger.info(
            "ConversationStore initialised: TTL=%s minutes",
            ttl_minutes if ttl_minutes > 0 else "disabled",
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def create_session(self) -> ConversationSession:
        """
        Create a new conversation session and return it.

        The session is stored immediately so it can be retrieved by ID.
        """
        session = ConversationSession(session_id=str(uuid.uuid4()))
        with self._lock:
            self._sessions[session.session_id] = session
        logger.info("ConversationStore: Created session '%s'", session.session_id)
        return session

    def get_session(self, session_id: str) -> Optional[ConversationSession]:
        """
        Retrieve a session by ID.

        Returns None if the session does not exist or has expired.
        Expired sessions are deleted on access (lazy expiry).
        """
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return None

            # Lazy TTL check
            if self._is_expired(session):
                del self._sessions[session_id]
                logger.info(
                    "ConversationStore: Session '%s' expired and removed", session_id
                )
                return None

        return session

    def add_turn(
        self,
        session_id: str,
        question: str,
        answer: str,
    ) -> Optional[ConversationSession]:
        """
        Append a Q&A turn to an existing session.

        Returns the updated session, or None if the session doesn't exist.
        """
        session = self.get_session(session_id)
        if session is None:
            logger.warning(
                "ConversationStore.add_turn: session '%s' not found", session_id
            )
            return None

        with self._lock:
            session.add_turn(question, answer)

        logger.debug(
            "ConversationStore: Added turn to session '%s' (total turns: %d)",
            session_id,
            session.turn_count,
        )
        return session

    def clear_session(self, session_id: str) -> bool:
        """
        Delete a session entirely.

        Returns True if the session existed and was deleted, False otherwise.
        """
        with self._lock:
            existed = session_id in self._sessions
            if existed:
                del self._sessions[session_id]
                logger.info("ConversationStore: Cleared session '%s'", session_id)
        return existed

    def get_history(self, session_id: str) -> List[ChatMessage]:
        """
        Return the conversation history for a session, or [] if not found.

        Convenience wrapper used by RAGEngine to inject history into prompts.
        """
        session = self.get_session(session_id)
        return session.history if session else []

    def list_sessions(self) -> List[str]:
        """Return all active (non-expired) session IDs."""
        with self._lock:
            active = [
                sid
                for sid, sess in list(self._sessions.items())
                if not self._is_expired(sess)
            ]
        return active

    @property
    def active_count(self) -> int:
        """Number of active sessions (excludes expired)."""
        return len(self.list_sessions())

    # ── Private ───────────────────────────────────────────────────────────────

    def _is_expired(self, session: ConversationSession) -> bool:
        """Return True if the session has exceeded its TTL."""
        if self._ttl is None:
            return False
        return (datetime.utcnow() - session.last_active) > self._ttl
