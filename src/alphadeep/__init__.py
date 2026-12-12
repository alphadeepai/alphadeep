"""Official AlphaDeep Python SDK and CLI."""

from .adapter import Adapter, AsyncAdapter
from .client import AlphaDeepClient, AsyncAlphaDeepClient
from .exceptions import (
    AlphaDeepAuthError,
    AlphaDeepError,
    AlphaDeepJobTimeoutError,
    AlphaDeepQuotaError,
    AlphaDeepToolError,
)
from .session import AsyncSession, Session

__version__ = "0.1.4"

__all__ = [
    "Adapter",
    "AlphaDeepAuthError",
    "AlphaDeepClient",
    "AlphaDeepError",
    "AlphaDeepJobTimeoutError",
    "AlphaDeepQuotaError",
    "AlphaDeepToolError",
    "AsyncAdapter",
    "AsyncAlphaDeepClient",
    "AsyncSession",
    "Session",
    "__version__",
]
