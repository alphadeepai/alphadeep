"""Exception hierarchy for the AlphaDeep Python SDK and CLI."""

from __future__ import annotations

from typing import Any


class AlphaDeepError(Exception):
    """Base exception for all AlphaDeep SDK errors."""

    def __init__(self, message: str, *, status_code: int | None = None, details: Any = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.details = details


class AlphaDeepAuthError(AlphaDeepError):
    """Raised when credentials are missing, invalid, or rejected (401/403)."""


class AlphaDeepQuotaError(AlphaDeepError):
    """Raised when compute credits / daily quota are exhausted (429)."""


class AlphaDeepToolError(AlphaDeepError):
    """Raised when an MCP tool returns `isError=True`."""


class AlphaDeepJobTimeoutError(AlphaDeepError):
    """Raised when waiting for an asynchronous job exceeds the timeout."""
