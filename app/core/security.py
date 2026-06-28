"""
app/core/security.py
─────────────────────
API-key authentication for Phase 2.

Design decisions:
  • Authentication is optional: if API_KEY is blank in settings, all requests
    pass through without a key check. This allows easy local development while
    enforcing auth in production just by setting the env var.
  • The key is read from the "X-API-Key" request header, which is the industry
    standard for REST API key auth (used by OpenAI, Stripe, etc.).
  • Uses FastAPI's dependency injection system so any route can opt in by
    adding "api_key: str = Security(verify_api_key)" to its signature.
  • Returns HTTP 401 (Unauthorized) with a clear message on failure.
"""

import logging

from fastapi import Depends, HTTPException, Security, status
from fastapi.security import APIKeyHeader

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)

# Header scheme — FastAPI will document this in Swagger UI automatically
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(
    api_key: str | None = Security(_api_key_header),
    settings: "Settings" = Depends(get_settings),
) -> str | None:
    """
    FastAPI dependency that validates the X-API-Key header.

    Behaviour:
      - If API_KEY is not configured (empty string), auth is DISABLED and every
        request is allowed through. This is intentional for local development.
      - If API_KEY is configured, the request header must match exactly.
      - On failure, raises HTTP 401 with a descriptive error message.

    Usage:
        @router.get("/protected", dependencies=[Depends(verify_api_key)])
        async def protected_endpoint(): ...
    """
    # Auth disabled — no key configured
    if not settings.API_KEY:
        logger.debug("security: API_KEY not set — auth is disabled (dev mode)")
        return None

    # Auth enabled — validate the header
    if api_key is None:
        logger.warning("security: Request missing X-API-Key header")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key. Provide it via the X-API-Key header.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    if api_key != settings.API_KEY:
        logger.warning("security: Invalid API key provided")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    logger.debug("security: API key verified successfully")
    return api_key
