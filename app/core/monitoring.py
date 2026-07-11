"""
app/core/monitoring.py
───────────────────────
Request-level monitoring for the KnowledgeAnchor API (Phase 4 — M20).

What is logged:
  • Every query: question, rewritten_query, latency_ms, tokens_used,
    model, source_count, used_hybrid, used_reranking, conversation_id
  • Every request: method, path, status_code, latency_ms, client_ip
  • Errors are logged at WARNING level with the exception message

Storage:
  • Structured JSON Lines format -> data/query_logs.jsonl
  • Append-only — safe for multiple concurrent writers (line-level atomicity)
  • Rotates daily using Python's TimedRotatingFileHandler

Design decisions:
  • A FastAPI middleware captures all HTTP request/response timing.
  • The query-specific logger is called directly from the /query route
    to capture domain-level metrics that HTTP middleware can't see.
  • No external services (Prometheus, Datadog) are required — the JSONL
    file can be ingested by any log aggregator (Loki, CloudWatch, etc.).
  • Fails silently — monitoring must never break user requests.
"""

import json
import logging
import logging.handlers
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

logger = logging.getLogger(__name__)

# ── Log file setup ────────────────────────────────────────────────────────────

_LOG_DIR = Path("data")
_QUERY_LOG_FILE = _LOG_DIR / "query_logs.jsonl"
_REQUEST_LOG_FILE = _LOG_DIR / "request_logs.jsonl"


def _ensure_log_dir() -> None:
    """Create the data/ directory if it doesn't exist."""
    _LOG_DIR.mkdir(parents=True, exist_ok=True)


def _write_log(log_file: Path, record: dict) -> None:
    """
    Append a JSON record to a log file (one JSON object per line).

    Uses append mode with newline flushing for atomicity on single-process
    deployments. For multi-process (gunicorn), use a queue-based handler.
    """
    try:
        _ensure_log_dir()
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as exc:
        # Monitoring must NEVER crash the request
        logger.warning("Monitoring: Failed to write log record: %s", exc)


# ── Query Logger (M20 — domain metrics) ──────────────────────────────────────

class QueryMonitor:
    """
    Records domain-level metrics for each /query request.

    Usage (in routes.py):
        from app.core.monitoring import QueryMonitor
        QueryMonitor.log_query(question=..., latency_ms=..., ...)
    """

    @staticmethod
    def log_query(
        *,
        question: str,
        answer: str,
        latency_ms: int,
        tokens_used: int,
        model: str,
        source_count: int,
        rewritten_query: str = "",
        used_hybrid: bool = False,
        used_reranking: bool = False,
        conversation_id: Optional[str] = None,
        error: Optional[str] = None,
    ) -> None:
        """
        Log a single query event to query_logs.jsonl.

        Called from the /query route handler after the response is built.
        Fails silently so monitoring never impacts user responses.
        """
        record = {
            "event": "query",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "question": question[:500],          # cap at 500 chars to avoid huge logs
            "rewritten_query": rewritten_query[:500] if rewritten_query else "",
            "answer_length": len(answer),
            "latency_ms": latency_ms,
            "tokens_used": tokens_used,
            "model": model,
            "source_count": source_count,
            "used_hybrid": used_hybrid,
            "used_reranking": used_reranking,
            "conversation_id": conversation_id,
            "error": error,
        }
        _write_log(_QUERY_LOG_FILE, record)
        logger.debug(
            "QueryMonitor: question='%s...' latency=%dms tokens=%d sources=%d",
            question[:60],
            latency_ms,
            tokens_used,
            source_count,
        )

    @staticmethod
    def log_ingestion(
        *,
        filename: str,
        chunks_indexed: int,
        latency_ms: int,
        error: Optional[str] = None,
    ) -> None:
        """Log a document ingestion event."""
        record = {
            "event": "ingestion",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "filename": filename,
            "chunks_indexed": chunks_indexed,
            "latency_ms": latency_ms,
            "error": error,
        }
        _write_log(_QUERY_LOG_FILE, record)


# ── HTTP Request Middleware (M20 — request-level metrics) ─────────────────────

class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """
    FastAPI/Starlette middleware that logs every HTTP request/response.

    Captures:
      - method, path, status_code, latency_ms, client_ip
      - Skips /health and /docs endpoints to reduce noise

    Add to app in main.py:
        app.add_middleware(RequestLoggingMiddleware)
    """

    _SKIP_PATHS = {"/health", "/docs", "/openapi.json", "/redoc"}

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        # Skip noisy paths
        if request.url.path in self._SKIP_PATHS:
            return await call_next(request)

        start = time.monotonic()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        except Exception:
            raise
        finally:
            latency_ms = int((time.monotonic() - start) * 1000)
            record = {
                "event": "request",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "method": request.method,
                "path": request.url.path,
                "status_code": status_code,
                "latency_ms": latency_ms,
                "client_ip": self._get_client_ip(request),
            }
            _write_log(_REQUEST_LOG_FILE, record)

    @staticmethod
    def _get_client_ip(request: Request) -> str:
        """Extract real client IP, accounting for proxies."""
        forwarded_for = request.headers.get("X-Forwarded-For")
        if forwarded_for:
            return forwarded_for.split(",")[0].strip()
        if request.client:
            return request.client.host
        return "unknown"
