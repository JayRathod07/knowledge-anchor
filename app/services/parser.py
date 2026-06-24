"""
app/services/parser.py
───────────────────────
Document parsing layer.

Design decisions:
  • Abstract base class (BaseParser) enforces a single interface across formats.
  • Each concrete parser (PDF, DOCX, TXT) returns a list of DocumentChunk objects
    so the chunker can work format-agnostically.
  • Metadata is attached at parse time — the chunker simply preserves and extends it.
  • Per-page / per-paragraph granularity keeps citations meaningful.
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

logger = logging.getLogger(__name__)


# ── Data Model ────────────────────────────────────────────────────────────────

@dataclass
class DocumentChunk:
    """
    A piece of text extracted from a source document, together with
    any metadata that will be stored alongside it in the vector store.
    """
    content: str
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Strip leading / trailing whitespace from every chunk at creation time.
        self.content = self.content.strip()


# ── Custom Exceptions ─────────────────────────────────────────────────────────

class DocumentParseError(Exception):
    """Raised when a document cannot be parsed."""


class UnsupportedFileTypeError(DocumentParseError):
    """Raised when an unsupported file extension is encountered."""


# ── Abstract Base Parser ──────────────────────────────────────────────────────

class BaseParser(ABC):
    """
    All document parsers implement this interface.
    parse() receives the absolute Path to a file and returns a list of
    DocumentChunk objects — one per logical unit (page, paragraph, etc.)
    """

    @abstractmethod
    def parse(self, file_path: Path) -> List[DocumentChunk]:
        """Parse the file and return a list of raw DocumentChunk objects."""


# ── PDF Parser ────────────────────────────────────────────────────────────────

class PDFParser(BaseParser):
    """
    Parses PDF files page-by-page using the pypdf library.

    Each page becomes one raw DocumentChunk whose metadata includes:
      - source   : original filename
      - page     : 1-indexed page number
      - type     : "pdf"
    """

    def parse(self, file_path: Path) -> List[DocumentChunk]:
        try:
            # pypdf is imported here so the module can be imported without
            # the dependency if only DOCX / TXT parsing is needed.
            from pypdf import PdfReader
        except ImportError as exc:
            raise DocumentParseError(
                "pypdf is not installed. Run: pip install pypdf"
            ) from exc

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        logger.info("PDFParser: Parsing '%s'", file_path.name)
        chunks: List[DocumentChunk] = []

        try:
            reader = PdfReader(str(file_path))
            total_pages = len(reader.pages)
            logger.info("PDFParser: '%s' has %d page(s)", file_path.name, total_pages)

            for page_num, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    chunks.append(
                        DocumentChunk(
                            content=text,
                            metadata={
                                "source": file_path.name,
                                "page": page_num,
                                "total_pages": total_pages,
                                "type": "pdf",
                            },
                        )
                    )

        except Exception as exc:
            logger.error("PDFParser: Failed to parse '%s': %s", file_path.name, exc)
            raise DocumentParseError(f"Could not parse PDF '{file_path.name}': {exc}") from exc

        logger.info(
            "PDFParser: Extracted %d non-empty page(s) from '%s'",
            len(chunks),
            file_path.name,
        )
        return chunks


# ── DOCX Parser ───────────────────────────────────────────────────────────────

class DOCXParser(BaseParser):
    """
    Parses .docx files paragraph-by-paragraph using python-docx.

    Each non-empty paragraph becomes one raw DocumentChunk whose metadata includes:
      - source    : original filename
      - paragraph : 0-indexed paragraph number
      - type      : "docx"
    """

    def parse(self, file_path: Path) -> List[DocumentChunk]:
        try:
            from docx import Document
        except ImportError as exc:
            raise DocumentParseError(
                "python-docx is not installed. Run: pip install python-docx"
            ) from exc

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        logger.info("DOCXParser: Parsing '%s'", file_path.name)
        chunks: List[DocumentChunk] = []

        try:
            doc = Document(str(file_path))
            total_paragraphs = len(doc.paragraphs)
            logger.info(
                "DOCXParser: '%s' has %d paragraph(s) total",
                file_path.name,
                total_paragraphs,
            )

            for para_num, para in enumerate(doc.paragraphs):
                if para.text.strip():
                    chunks.append(
                        DocumentChunk(
                            content=para.text,
                            metadata={
                                "source": file_path.name,
                                "paragraph": para_num,
                                "type": "docx",
                            },
                        )
                    )

        except Exception as exc:
            logger.error("DOCXParser: Failed to parse '%s': %s", file_path.name, exc)
            raise DocumentParseError(
                f"Could not parse DOCX '{file_path.name}': {exc}"
            ) from exc

        logger.info(
            "DOCXParser: Extracted %d non-empty paragraph(s) from '%s'",
            len(chunks),
            file_path.name,
        )
        return chunks


# ── TXT Parser ────────────────────────────────────────────────────────────────

class TXTParser(BaseParser):
    """
    Parses plain-text files.

    The entire file is split by blank lines into logical blocks.
    Each non-empty block becomes one raw DocumentChunk.
    """

    def parse(self, file_path: Path) -> List[DocumentChunk]:
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        logger.info("TXTParser: Parsing '%s'", file_path.name)
        chunks: List[DocumentChunk] = []

        try:
            text = file_path.read_text(encoding="utf-8", errors="replace")
            blocks = [b.strip() for b in text.split("\n\n") if b.strip()]

            for block_num, block in enumerate(blocks):
                chunks.append(
                    DocumentChunk(
                        content=block,
                        metadata={
                            "source": file_path.name,
                            "block": block_num,
                            "type": "txt",
                        },
                    )
                )

        except Exception as exc:
            logger.error("TXTParser: Failed to parse '%s': %s", file_path.name, exc)
            raise DocumentParseError(
                f"Could not parse TXT '{file_path.name}': {exc}"
            ) from exc

        logger.info(
            "TXTParser: Extracted %d block(s) from '%s'",
            len(chunks),
            file_path.name,
        )
        return chunks


# ── Parser Factory ────────────────────────────────────────────────────────────

_EXTENSION_MAP: dict[str, type[BaseParser]] = {
    ".pdf": PDFParser,
    ".docx": DOCXParser,
    ".txt": TXTParser,
}

SUPPORTED_EXTENSIONS = list(_EXTENSION_MAP.keys())


def get_parser(file_path: Path) -> BaseParser:
    """
    Factory function — returns the correct parser for a given file extension.

    Raises:
        UnsupportedFileTypeError: if the extension is not supported.
    """
    ext = file_path.suffix.lower()
    parser_cls = _EXTENSION_MAP.get(ext)

    if parser_cls is None:
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{ext}'. "
            f"Supported types: {SUPPORTED_EXTENSIONS}"
        )

    return parser_cls()
