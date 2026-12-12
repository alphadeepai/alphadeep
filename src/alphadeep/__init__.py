"""Official AlphaDeep Python SDK and CLI."""

from .client import AlphaDeepClient, AsyncAlphaDeepClient
from .exceptions import (
    AlphaDeepAuthError,
    AlphaDeepError,
    AlphaDeepJobTimeoutError,
    AlphaDeepQuotaError,
    AlphaDeepToolError,
)
from .session import AsyncSession, Session

__version__ = "0.1.2"

__all__ = [
    "AlphaDeepAuthError",
    "AlphaDeepClient",
    "AlphaDeepError",
    "AlphaDeepJobTimeoutError",
    "AlphaDeepQuotaError",
    "AlphaDeepToolError",
    "AsyncAlphaDeepClient",
    "AsyncSession",
    "Session",
    "__version__",
]
