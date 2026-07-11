"""
app/services/chunker.py
────────────────────────
Text chunking layer.

Design decisions:
  • Uses LangChain's RecursiveCharacterTextSplitter ONLY as a utility — we
    don't use LangChain's chains, retrievers, or any other high-level
    abstractions. This keeps the implementation raw and understandable.
  • Recursive splitting tries paragraph → sentence → word boundaries before
    hard-cutting, which preserves semantic meaning far better than naive
    fixed-size splits.
  • Every sub-chunk inherits the parent DocumentChunk's metadata plus a new
    'chunk_index' field so we can reconstruct document order later.
  • A deterministic content-hash ID is generated for each chunk, preventing
    duplicate vectors on re-ingestion of the same document.
"""

import hashlib
import logging
from dataclasses import dataclass, field
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .parser import DocumentChunk

logger = logging.getLogger(__name__)


@dataclass
class TextChunk:
    """
    A smaller, indexed piece of a DocumentChunk ready for embedding.

    Fields:
        chunk_id  : Deterministic SHA-256 hash of content + position salt (prevents
                    both cross-document duplicates and within-document collisions
                    when a document contains repeated identical paragraphs).
        content   : The text content of this chunk.
        metadata  : All parent metadata + chunk_index.
    """
    chunk_id: str
    content: str
    metadata: dict = field(default_factory=dict)


def _generate_chunk_id(content: str, source: str = "", index: int = 0) -> str:
    """
    Generate a deterministic, collision-resistant ID for a chunk.

    The ID is computed from content + source filename + chunk index so that:
      • Two identical passages in DIFFERENT documents get DIFFERENT IDs.
      • Two identical passages in the SAME document at DIFFERENT positions
        (e.g. repeated headings) also get DIFFERENT IDs.
      • Re-ingesting the same document always produces the same IDs (idempotent).
    """
    salt = f"{source}::{index}::{content}"
    return hashlib.sha256(salt.encode("utf-8")).hexdigest()[:16]


class ChunkingService:
    """
    Splits raw DocumentChunks into smaller, overlapping TextChunks.

    Args:
        chunk_size    : Maximum character count per chunk. Default: 512.
        chunk_overlap : Character overlap between consecutive chunks. Default: 50.

    The separator order [paragraph, newline, sentence, space, empty] ensures
    the splitter respects natural language boundaries before hard-cutting.
    """

    _SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=self._SEPARATORS,
        )

        logger.info(
            "ChunkingService initialised: chunk_size=%d, chunk_overlap=%d",
            chunk_size,
            chunk_overlap,
        )

    def chunk(self, documents: List[DocumentChunk]) -> List[TextChunk]:
        """
        Split a list of raw DocumentChunks into indexed, hashed TextChunks.

        Args:
            documents: Output of any BaseParser.parse() call.

        Returns:
            A flat list of TextChunk objects ready for embedding and storage.
        """
        if not documents:
            logger.warning("ChunkingService.chunk() received an empty document list.")
            return []

        result: List[TextChunk] = []

        for doc in documents:
            if not doc.content:
                logger.debug("Skipping empty DocumentChunk from '%s'", doc.metadata.get("source"))
                continue

            raw_splits = self._splitter.split_text(doc.content)

            for i, split_text in enumerate(raw_splits):
                if not split_text.strip():
                    continue  # skip whitespace-only splits

                # Build per-chunk metadata inheriting parent fields
                chunk_metadata = {
                    **doc.metadata,
                    "chunk_index": i,
                    "chunk_size_chars": len(split_text),
                }

                # Pass source + index as positional salt so identical content
                # chunks at different positions get unique IDs.
                source = doc.metadata.get("source", "")
                chunk_id = _generate_chunk_id(split_text, source=source, index=i)

                result.append(
                    TextChunk(
                        chunk_id=chunk_id,
                        content=split_text.strip(),
                        metadata=chunk_metadata,
                    )
                )

        logger.info(
            "ChunkingService: %d document(s) -> %d TextChunk(s)",
            len(documents),
            len(result),
        )
        return result

    def chunk_text(self, text: str, base_metadata: dict | None = None) -> List[TextChunk]:
        """
        Convenience method to chunk a plain string directly.

        Useful for chunking text that has already been extracted elsewhere.
        """
        doc = DocumentChunk(content=text, metadata=base_metadata or {})
        return self.chunk([doc])
