"""
app/core/logging.py
────────────────────
Structured logging configuration for KnowledgeAnchor.

Design decisions:
  • Uses Python's standard `logging` module — no extra dependencies.
  • In DEBUG mode: human-readable format with colours (for local dev).
  • In production (DEBUG=False): JSON-like structured format suitable for
    log aggregation tools (Loki, CloudWatch, Datadog).
  • Called once at application startup via the FastAPI lifespan handler.
  • All loggers in the `app.*` namespace inherit this configuration.
"""

import logging
import sys


def setup_logging(debug: bool = False) -> None:
    """
    Configure root and app-level logging.

    Args:
        debug: If True, use verbose DEBUG level with a readable format.
               If False, use INFO level with a structured format.
    """
    level = logging.DEBUG if debug else logging.INFO

    if debug:
        fmt = (
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
        )
        datefmt = "%H:%M:%S"
    else:
        # Structured format — easy to parse with log aggregators
        fmt = (
            '{"time": "%(asctime)s", "level": "%(levelname)s", '
            '"logger": "%(name)s", "message": "%(message)s"}'
        )
        datefmt = "%Y-%m-%dT%H:%M:%S"

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(fmt=fmt, datefmt=datefmt))

    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    root_logger.handlers.clear()
    root_logger.addHandler(handler)

    # Quieten noisy third-party libraries
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.INFO)

    logging.getLogger("app").info(
        "Logging configured: level=%s, debug=%s",
        logging.getLevelName(level),
        debug,
    )
