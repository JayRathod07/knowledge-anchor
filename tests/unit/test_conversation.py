"""
tests/unit/test_conversation.py
─────────────────────────────────
Unit tests for the ConversationStore service (Phase 3 — M15).

Tests verify:
  - Session creation and retrieval
  - Adding turns and history ordering
  - TTL expiry (simulated via datetime patching)
  - Session clearing
  - Edge cases (missing session, expired session)
"""

import time
from datetime import datetime, timedelta
from unittest.mock import patch

import pytest

from app.services.conversation import ConversationSession, ConversationStore
from app.services.rag_engine import ChatMessage


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def store() -> ConversationStore:
    """Fresh ConversationStore with 30-minute TTL for each test."""
    return ConversationStore(ttl_minutes=30)


@pytest.fixture
def no_ttl_store() -> ConversationStore:
    """ConversationStore with TTL disabled (0 minutes)."""
    return ConversationStore(ttl_minutes=0)


# ── Session Creation ──────────────────────────────────────────────────────────

class TestSessionCreation:
    def test_create_session_returns_session(self, store: ConversationStore) -> None:
        session = store.create_session()
        assert isinstance(session, ConversationSession)

    def test_created_session_has_uuid_id(self, store: ConversationStore) -> None:
        session = store.create_session()
        assert len(session.session_id) == 36  # UUID4 length

    def test_two_sessions_have_different_ids(self, store: ConversationStore) -> None:
        s1 = store.create_session()
        s2 = store.create_session()
        assert s1.session_id != s2.session_id

    def test_new_session_has_empty_history(self, store: ConversationStore) -> None:
        session = store.create_session()
        assert session.history == []

    def test_new_session_turn_count_is_zero(self, store: ConversationStore) -> None:
        session = store.create_session()
        assert session.turn_count == 0

    def test_session_is_immediately_retrievable(self, store: ConversationStore) -> None:
        session = store.create_session()
        retrieved = store.get_session(session.session_id)
        assert retrieved is not None
        assert retrieved.session_id == session.session_id


# ── Get Session ────────────────────────────────────────────────────────────────

class TestGetSession:
    def test_get_missing_session_returns_none(self, store: ConversationStore) -> None:
        result = store.get_session("nonexistent-id")
        assert result is None

    def test_get_existing_session_returns_session(self, store: ConversationStore) -> None:
        session = store.create_session()
        retrieved = store.get_session(session.session_id)
        assert retrieved is not None

    def test_get_returns_same_object(self, store: ConversationStore) -> None:
        session = store.create_session()
        retrieved = store.get_session(session.session_id)
        assert retrieved is session


# ── Adding Turns ──────────────────────────────────────────────────────────────

class TestAddTurn:
    def test_add_turn_returns_updated_session(self, store: ConversationStore) -> None:
        session = store.create_session()
        result = store.add_turn(session.session_id, "Hello?", "Hi there!")
        assert result is not None

    def test_add_turn_increases_history_by_two_messages(self, store: ConversationStore) -> None:
        session = store.create_session()
        store.add_turn(session.session_id, "Q1", "A1")
        assert len(session.history) == 2

    def test_add_multiple_turns_accumulate(self, store: ConversationStore) -> None:
        session = store.create_session()
        store.add_turn(session.session_id, "Q1", "A1")
        store.add_turn(session.session_id, "Q2", "A2")
        assert len(session.history) == 4

    def test_history_order_is_user_then_assistant(self, store: ConversationStore) -> None:
        session = store.create_session()
        store.add_turn(session.session_id, "My question", "My answer")
        assert session.history[0].role == "user"
        assert session.history[1].role == "assistant"

    def test_history_content_preserved(self, store: ConversationStore) -> None:
        session = store.create_session()
        store.add_turn(session.session_id, "What is RAG?", "RAG stands for...")
        assert session.history[0].content == "What is RAG?"
        assert session.history[1].content == "RAG stands for..."

    def test_turn_count_equals_exchanges(self, store: ConversationStore) -> None:
        session = store.create_session()
        store.add_turn(session.session_id, "Q1", "A1")
        store.add_turn(session.session_id, "Q2", "A2")
        assert session.turn_count == 2

    def test_add_turn_to_nonexistent_session_returns_none(
        self, store: ConversationStore
    ) -> None:
        result = store.add_turn("nonexistent-id", "Q", "A")
        assert result is None


# ── Get History ────────────────────────────────────────────────────────────────

class TestGetHistory:
    def test_get_history_returns_list(self, store: ConversationStore) -> None:
        session = store.create_session()
        history = store.get_history(session.session_id)
        assert isinstance(history, list)

    def test_get_history_empty_on_new_session(self, store: ConversationStore) -> None:
        session = store.create_session()
        assert store.get_history(session.session_id) == []

    def test_get_history_returns_empty_list_for_missing_session(
        self, store: ConversationStore
    ) -> None:
        assert store.get_history("missing") == []

    def test_get_history_reflects_added_turns(self, store: ConversationStore) -> None:
        session = store.create_session()
        store.add_turn(session.session_id, "Q", "A")
        history = store.get_history(session.session_id)
        assert len(history) == 2
        assert isinstance(history[0], ChatMessage)


# ── Session Clearing ──────────────────────────────────────────────────────────

class TestClearSession:
    def test_clear_existing_session_returns_true(self, store: ConversationStore) -> None:
        session = store.create_session()
        result = store.clear_session(session.session_id)
        assert result is True

    def test_clear_nonexistent_session_returns_false(
        self, store: ConversationStore
    ) -> None:
        result = store.clear_session("nonexistent-id")
        assert result is False

    def test_cleared_session_is_not_retrievable(self, store: ConversationStore) -> None:
        session = store.create_session()
        store.clear_session(session.session_id)
        assert store.get_session(session.session_id) is None

    def test_clear_reduces_active_count(self, store: ConversationStore) -> None:
        session = store.create_session()
        assert store.active_count == 1
        store.clear_session(session.session_id)
        assert store.active_count == 0


# ── TTL Expiry ─────────────────────────────────────────────────────────────────

class TestTTLExpiry:
    def test_session_expires_after_ttl(self, store: ConversationStore) -> None:
        """Simulate expiry by patching last_active to the past."""
        session = store.create_session()
        # Move last_active back past the TTL
        session.last_active = datetime.utcnow() - timedelta(minutes=31)
        # Next get_session call should trigger lazy expiry
        retrieved = store.get_session(session.session_id)
        assert retrieved is None

    def test_expired_session_removed_from_store(self, store: ConversationStore) -> None:
        session = store.create_session()
        session.last_active = datetime.utcnow() - timedelta(minutes=31)
        store.get_session(session.session_id)  # trigger lazy expiry
        assert store.active_count == 0

    def test_no_ttl_session_never_expires(self, no_ttl_store: ConversationStore) -> None:
        session = no_ttl_store.create_session()
        # Move last_active 100 years into the past
        session.last_active = datetime.utcnow() - timedelta(days=36500)
        retrieved = no_ttl_store.get_session(session.session_id)
        assert retrieved is not None

    def test_recent_session_not_expired(self, store: ConversationStore) -> None:
        session = store.create_session()
        # 29 minutes ago — within TTL
        session.last_active = datetime.utcnow() - timedelta(minutes=29)
        retrieved = store.get_session(session.session_id)
        assert retrieved is not None


# ── Active Count ──────────────────────────────────────────────────────────────

class TestActiveCount:
    def test_empty_store_has_zero_active(self, store: ConversationStore) -> None:
        assert store.active_count == 0

    def test_active_count_increments_on_create(self, store: ConversationStore) -> None:
        store.create_session()
        store.create_session()
        assert store.active_count == 2

    def test_list_sessions_returns_ids(self, store: ConversationStore) -> None:
        s1 = store.create_session()
        s2 = store.create_session()
        ids = store.list_sessions()
        assert s1.session_id in ids
        assert s2.session_id in ids


# ── Session.to_dict ───────────────────────────────────────────────────────────

class TestSessionToDict:
    def test_to_dict_has_required_keys(self, store: ConversationStore) -> None:
        session = store.create_session()
        d = session.to_dict()
        assert "session_id" in d
        assert "turn_count" in d
        assert "history" in d
        assert "created_at" in d
        assert "last_active" in d

    def test_to_dict_history_is_list(self, store: ConversationStore) -> None:
        session = store.create_session()
        store.add_turn(session.session_id, "Q", "A")
        d = session.to_dict()
        assert isinstance(d["history"], list)
        assert d["history"][0]["role"] == "user"
        assert d["history"][1]["role"] == "assistant"
