"""
tests/unit/test_parser.py
──────────────────────────
Unit tests for all document parser implementations.

Tests cover:
  • PDFParser  — reads pages from a minimal valid PDF
  • TXTParser  — reads blocks from a plain-text file
  • get_parser — factory function returns correct parser for each extension
  • Error paths — missing files, unsupported extensions
"""

from pathlib import Path

import pytest

from app.services.parser import (
    DocumentChunk,
    DOCXParser,
    PDFParser,
    TXTParser,
    UnsupportedFileTypeError,
    get_parser,
)


# ── PDFParser ─────────────────────────────────────────────────────────────────

class TestPDFParser:
    def test_parse_returns_list_of_document_chunks(self, tmp_pdf: Path):
        """PDFParser.parse() must return a list of DocumentChunk objects."""
        parser = PDFParser()
        chunks = parser.parse(tmp_pdf)

        assert isinstance(chunks, list)
        assert len(chunks) >= 1
        for chunk in chunks:
            assert isinstance(chunk, DocumentChunk)

    def test_parse_chunk_has_required_metadata_keys(self, tmp_pdf: Path):
        """Every chunk must carry source, page, total_pages, and type metadata."""
        parser = PDFParser()
        chunks = parser.parse(tmp_pdf)

        for chunk in chunks:
            assert "source" in chunk.metadata
            assert "page" in chunk.metadata
            assert "total_pages" in chunk.metadata
            assert chunk.metadata["type"] == "pdf"

    def test_parse_source_matches_filename(self, tmp_pdf: Path):
        """The metadata 'source' field must match the PDF filename."""
        parser = PDFParser()
        chunks = parser.parse(tmp_pdf)

        for chunk in chunks:
            assert chunk.metadata["source"] == tmp_pdf.name

    def test_parse_page_numbers_are_positive(self, tmp_pdf: Path):
        """Page numbers should be 1-indexed (≥ 1)."""
        parser = PDFParser()
        chunks = parser.parse(tmp_pdf)

        for chunk in chunks:
            assert chunk.metadata["page"] >= 1

    def test_parse_content_is_non_empty_string(self, tmp_pdf: Path):
        """Every returned chunk must have non-empty, stripped content."""
        parser = PDFParser()
        chunks = parser.parse(tmp_pdf)

        for chunk in chunks:
            assert isinstance(chunk.content, str)
            assert len(chunk.content.strip()) > 0

    def test_parse_raises_on_missing_file(self, tmp_path: Path):
        """PDFParser must raise FileNotFoundError for non-existent paths."""
        parser = PDFParser()
        missing = tmp_path / "does_not_exist.pdf"

        with pytest.raises(FileNotFoundError):
            parser.parse(missing)


# ── TXTParser ─────────────────────────────────────────────────────────────────

class TestTXTParser:
    def test_parse_returns_list_of_document_chunks(self, tmp_txt: Path):
        """TXTParser.parse() must return a list of DocumentChunk objects."""
        parser = TXTParser()
        chunks = parser.parse(tmp_txt)

        assert isinstance(chunks, list)
        assert len(chunks) >= 1

    def test_parse_chunk_has_required_metadata_keys(self, tmp_txt: Path):
        """Every chunk must carry source, block, and type metadata."""
        parser = TXTParser()
        chunks = parser.parse(tmp_txt)

        for chunk in chunks:
            assert "source" in chunk.metadata
            assert "block" in chunk.metadata
            assert chunk.metadata["type"] == "txt"

    def test_parse_splits_on_blank_lines(self, tmp_path: Path):
        """TXTParser must produce one chunk per paragraph (blank-line separated)."""
        text = "Paragraph one.\n\nParagraph two.\n\nParagraph three."
        txt_file = tmp_path / "multi_para.txt"
        txt_file.write_text(text, encoding="utf-8")

        parser = TXTParser()
        chunks = parser.parse(txt_file)

        assert len(chunks) == 3

    def test_parse_content_is_stripped(self, tmp_path: Path):
        """Chunk content must be stripped of leading/trailing whitespace."""
        text = "   Hello World.   \n\n   Another block.   "
        txt_file = tmp_path / "whitespace.txt"
        txt_file.write_text(text, encoding="utf-8")

        parser = TXTParser()
        chunks = parser.parse(txt_file)

        for chunk in chunks:
            assert chunk.content == chunk.content.strip()

    def test_parse_raises_on_missing_file(self, tmp_path: Path):
        """TXTParser must raise FileNotFoundError for non-existent paths."""
        parser = TXTParser()
        missing = tmp_path / "missing.txt"

        with pytest.raises(FileNotFoundError):
            parser.parse(missing)


# ── get_parser Factory ────────────────────────────────────────────────────────

class TestGetParserFactory:
    def test_returns_pdf_parser_for_pdf_extension(self, tmp_path: Path):
        p = tmp_path / "doc.pdf"
        p.touch()
        assert isinstance(get_parser(p), PDFParser)

    def test_returns_docx_parser_for_docx_extension(self, tmp_path: Path):
        p = tmp_path / "doc.docx"
        p.touch()
        assert isinstance(get_parser(p), DOCXParser)

    def test_returns_txt_parser_for_txt_extension(self, tmp_path: Path):
        p = tmp_path / "doc.txt"
        p.touch()
        assert isinstance(get_parser(p), TXTParser)

    def test_raises_for_unsupported_extension(self, tmp_path: Path):
        p = tmp_path / "doc.xlsx"

        with pytest.raises(UnsupportedFileTypeError):
            get_parser(p)

    def test_extension_matching_is_case_insensitive(self, tmp_path: Path):
        p = tmp_path / "doc.PDF"
        p.touch()
        assert isinstance(get_parser(p), PDFParser)
