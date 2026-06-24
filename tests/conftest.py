"""
tests/conftest.py
──────────────────
Shared pytest fixtures available to all test modules.
"""

import os
import textwrap
from pathlib import Path

import pytest


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_text() -> str:
    """A multi-paragraph text block useful for chunker tests."""
    return textwrap.dedent("""\
        Artificial intelligence is transforming the way we work and live.
        Machine learning models can now perform tasks that were once considered
        exclusively human domains.

        Retrieval-Augmented Generation (RAG) is a technique that combines
        information retrieval with language generation. It grounds the language
        model in real document content, reducing hallucinations significantly.

        The key components of a RAG system are: a document parser, a chunking
        service, a vector store, and a generation engine. Each component has a
        distinct responsibility and can be swapped independently.

        Source citations are critical in enterprise RAG deployments. Auditors,
        legal teams, and compliance officers need to trace every AI-generated
        claim back to its original document and page number.
    """)


@pytest.fixture
def tmp_pdf(tmp_path: Path) -> Path:
    """
    Create a minimal valid single-page PDF file for parser tests.

    Note: This is a hand-crafted PDF that pypdf can read.
    It contains the text 'Hello World from KnowledgeAnchor test PDF.'
    """
    pdf_content = (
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
    pdf_path = tmp_path / "test_document.pdf"
    pdf_path.write_bytes(pdf_content)
    return pdf_path


@pytest.fixture
def tmp_txt(tmp_path: Path, sample_text: str) -> Path:
    """Create a plain-text file for parser tests."""
    txt_path = tmp_path / "test_document.txt"
    txt_path.write_text(sample_text, encoding="utf-8")
    return txt_path
