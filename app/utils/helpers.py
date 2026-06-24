"""
app/utils/helpers.py
─────────────────────
General-purpose utility functions shared across the application.
"""

import logging
import os
import tempfile
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# ── File Utilities ─────────────────────────────────────────────────────────────

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB


def is_allowed_extension(filename: str) -> bool:
    """Return True if the file extension is in the allowed set."""
    ext = Path(filename).suffix.lower()
    return ext in ALLOWED_EXTENSIONS


def validate_file_size(file_bytes: bytes, max_bytes: int = MAX_FILE_SIZE_BYTES) -> None:
    """
    Raise a ValueError if the file exceeds the maximum allowed size.

    Args:
        file_bytes : Raw file content.
        max_bytes  : Size limit in bytes (default 50 MB).
    """
    size = len(file_bytes)
    if size > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        actual_mb = size / (1024 * 1024)
        raise ValueError(
            f"File size {actual_mb:.1f} MB exceeds the {max_mb:.0f} MB limit."
        )


def save_temp_file(content: bytes, suffix: str) -> Path:
    """
    Save raw bytes to a named temporary file and return its Path.

    The caller is responsible for deleting the file when done
    (use try/finally with os.unlink).

    Args:
        content : Raw file bytes.
        suffix  : File extension including the dot (e.g. '.pdf').

    Returns:
        Path to the temporary file.
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)

    logger.debug("Saved temp file: %s (%d bytes)", tmp_path, len(content))
    return tmp_path


def cleanup_temp_file(path: Path) -> None:
    """Silently delete a temporary file, logging a warning if it fails."""
    try:
        if path.exists():
            os.unlink(path)
            logger.debug("Deleted temp file: %s", path)
    except OSError as exc:
        logger.warning("Could not delete temp file '%s': %s", path, exc)


# ── Text Utilities ─────────────────────────────────────────────────────────────

def truncate(text: str, max_chars: int = 200, ellipsis: str = "…") -> str:
    """
    Truncate text to max_chars characters, appending an ellipsis if needed.

    Safe for display in UI previews of chunk content.
    """
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + ellipsis


def format_source_citation(metadata: dict) -> str:
    """
    Build a human-readable citation string from chunk metadata.

    Examples:
      "contract.pdf — Page 3"
      "employee_handbook.docx — Paragraph 42"
      "notes.txt — Block 7"
    """
    source = metadata.get("source", "Unknown")

    if "page" in metadata:
        location = f"Page {metadata['page']}"
    elif "paragraph" in metadata:
        location = f"Paragraph {metadata['paragraph']}"
    elif "block" in metadata:
        location = f"Block {metadata['block']}"
    else:
        location = "N/A"

    return f"{source} — {location}"


# ── Logging Setup ─────────────────────────────────────────────────────────────

def setup_logging(level: int = logging.INFO) -> None:
    """
    Configure structured console logging for the application.

    Called once at startup (in main.py or app.py).
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    # Reduce noise from third-party libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
