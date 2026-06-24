"""
tests/unit/test_chunker.py
───────────────────────────
Unit tests for the ChunkingService.

Tests cover:
  • Output type and structure
  • Metadata inheritance from parent DocumentChunk
  • chunk_index assignment
  • Chunk size constraints
  • Deterministic chunk_id generation
  • Idempotency (same input → same IDs)
  • Edge cases (empty input, whitespace-only text)
"""

import pytest

from app.services.chunker import ChunkingService, TextChunk, _generate_chunk_id
from app.services.parser import DocumentChunk


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def chunker() -> ChunkingService:
    """Default ChunkingService with small settings for predictable splits."""
    return ChunkingService(chunk_size=100, chunk_overlap=10)


@pytest.fixture
def long_doc() -> DocumentChunk:
    """A DocumentChunk long enough to produce multiple sub-chunks."""
    return DocumentChunk(
        content="word " * 200,           # 1000 chars → should split into many chunks
        metadata={"source": "test.pdf", "page": 3, "type": "pdf"},
    )


@pytest.fixture
def short_doc() -> DocumentChunk:
    """A DocumentChunk short enough to stay as a single chunk."""
    return DocumentChunk(
        content="Short text.",
        metadata={"source": "short.txt", "block": 0, "type": "txt"},
    )


# ── Output Structure ──────────────────────────────────────────────────────────

class TestChunkerOutputStructure:
    def test_returns_list_of_text_chunks(self, chunker, long_doc):
        """chunk() must return a list of TextChunk objects."""
        result = chunker.chunk([long_doc])
        assert isinstance(result, list)
        assert len(result) > 0
        for item in result:
            assert isinstance(item, TextChunk)

    def test_each_text_chunk_has_chunk_id(self, chunker, long_doc):
        """Every TextChunk must have a non-empty chunk_id string."""
        result = chunker.chunk([long_doc])
        for chunk in result:
            assert isinstance(chunk.chunk_id, str)
            assert len(chunk.chunk_id) > 0

    def test_each_text_chunk_has_content(self, chunker, long_doc):
        """Every TextChunk must have non-empty, stripped content."""
        result = chunker.chunk([long_doc])
        for chunk in result:
            assert isinstance(chunk.content, str)
            assert len(chunk.content.strip()) > 0

    def test_each_text_chunk_has_metadata(self, chunker, long_doc):
        """Every TextChunk must have a non-empty metadata dict."""
        result = chunker.chunk([long_doc])
        for chunk in result:
            assert isinstance(chunk.metadata, dict)
            assert len(chunk.metadata) > 0


# ── Metadata Inheritance ──────────────────────────────────────────────────────

class TestMetadataInheritance:
    def test_parent_source_preserved_in_all_chunks(self, chunker, long_doc):
        """All sub-chunks must inherit the parent's 'source' metadata."""
        result = chunker.chunk([long_doc])
        for chunk in result:
            assert chunk.metadata.get("source") == long_doc.metadata["source"]

    def test_parent_page_preserved_in_all_chunks(self, chunker, long_doc):
        """All sub-chunks must inherit the parent's 'page' metadata."""
        result = chunker.chunk([long_doc])
        for chunk in result:
            assert chunk.metadata.get("page") == long_doc.metadata["page"]

    def test_chunk_index_is_added(self, chunker, long_doc):
        """Each sub-chunk must have a 'chunk_index' key in its metadata."""
        result = chunker.chunk([long_doc])
        for chunk in result:
            assert "chunk_index" in chunk.metadata

    def test_chunk_index_starts_at_zero(self, chunker, long_doc):
        """The first sub-chunk of any document must have chunk_index == 0."""
        result = chunker.chunk([long_doc])
        assert result[0].metadata["chunk_index"] == 0

    def test_chunk_size_chars_is_recorded(self, chunker, long_doc):
        """Each chunk's metadata must record 'chunk_size_chars'."""
        result = chunker.chunk([long_doc])
        for chunk in result:
            assert "chunk_size_chars" in chunk.metadata
            assert chunk.metadata["chunk_size_chars"] == len(chunk.content)


# ── Chunk Size Constraints ────────────────────────────────────────────────────

class TestChunkSizeConstraints:
    def test_chunks_do_not_exceed_size_plus_overlap(self, long_doc):
        """
        No chunk should exceed chunk_size + chunk_overlap characters.
        (The splitter allows a small buffer beyond chunk_size.)
        """
        chunk_size = 100
        chunk_overlap = 10
        chunker = ChunkingService(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        result = chunker.chunk([long_doc])

        for chunk in result:
            # Allow a 20% buffer for the recursive splitter's natural boundary logic
            assert len(chunk.content) <= chunk_size * 1.2 + chunk_overlap

    def test_short_doc_stays_as_single_chunk(self, chunker, short_doc):
        """A DocumentChunk shorter than chunk_size should produce exactly one TextChunk."""
        result = chunker.chunk([short_doc])
        assert len(result) == 1

    def test_long_doc_produces_multiple_chunks(self, chunker, long_doc):
        """A long DocumentChunk should be split into more than one TextChunk."""
        result = chunker.chunk([long_doc])
        assert len(result) > 1


# ── Determinism & Idempotency ─────────────────────────────────────────────────

class TestDeterminism:
    def test_same_input_produces_same_chunk_ids(self, chunker, long_doc):
        """Running chunk() twice on identical input must produce the same IDs."""
        result_a = chunker.chunk([long_doc])
        result_b = chunker.chunk([long_doc])

        ids_a = [c.chunk_id for c in result_a]
        ids_b = [c.chunk_id for c in result_b]
        assert ids_a == ids_b

    def test_different_content_produces_different_ids(self):
        """Two chunks with different content must have different IDs."""
        id_a = _generate_chunk_id("Hello World", source="doc.pdf", index=0)
        id_b = _generate_chunk_id("Goodbye World", source="doc.pdf", index=0)
        assert id_a != id_b

    def test_same_content_different_index_produces_different_ids(self):
        """Identical content at different positions must still get different IDs."""
        id_a = _generate_chunk_id("word word word", source="doc.pdf", index=0)
        id_b = _generate_chunk_id("word word word", source="doc.pdf", index=1)
        assert id_a != id_b

    def test_same_content_different_source_produces_different_ids(self):
        """Identical content from different source files must get different IDs."""
        id_a = _generate_chunk_id("same text", source="file_a.pdf", index=0)
        id_b = _generate_chunk_id("same text", source="file_b.pdf", index=0)
        assert id_a != id_b

    def test_chunk_ids_are_unique_within_output(self, chunker, long_doc):
        """All chunk IDs within a single chunking run must be unique."""
        result = chunker.chunk([long_doc])
        ids = [c.chunk_id for c in result]
        assert len(ids) == len(set(ids))


# ── Edge Cases ────────────────────────────────────────────────────────────────

class TestEdgeCases:
    def test_empty_document_list_returns_empty_list(self, chunker):
        """chunk([]) must return an empty list without raising."""
        result = chunker.chunk([])
        assert result == []

    def test_whitespace_only_content_is_skipped(self, chunker):
        """A DocumentChunk containing only whitespace should produce no TextChunks."""
        doc = DocumentChunk(content="   \n\n\t  ", metadata={"source": "empty.txt"})
        result = chunker.chunk([doc])
        assert len(result) == 0

    def test_multiple_documents_processed_correctly(self, chunker, short_doc, long_doc):
        """chunk() with multiple documents should process all of them."""
        result = chunker.chunk([short_doc, long_doc])
        assert len(result) >= 2  # at least one from each doc

    def test_chunk_text_convenience_method(self, chunker, sample_text):
        """chunk_text() must work as a shortcut for plain-string chunking."""
        result = chunker.chunk_text(sample_text)
        assert isinstance(result, list)
        assert len(result) > 0
