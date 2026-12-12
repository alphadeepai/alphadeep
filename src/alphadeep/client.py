"""Async and synchronous MCP clients for AlphaDeep."""

from __future__ import annotations

import asyncio
import json
import mimetypes
import threading
from collections.abc import Coroutine
from pathlib import Path
from typing import Any, TypeVar

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client
from typing_extensions import Self

from .auth import resolve_credentials
from .exceptions import (
    AlphaDeepAuthError,
    AlphaDeepError,
    AlphaDeepQuotaError,
    AlphaDeepToolError,
)
from .session import AsyncSession, Session

T = TypeVar("T")


def _parse_tool_result(result: Any) -> Any:
    """Extract JSON or plain text from an MCP CallToolResult and raise typed errors on failure."""
    texts: list[str] = []
    for block in getattr(result, "content", []) or []:
        text = getattr(block, "text", None)
        if isinstance(text, str):
            texts.append(text)
    raw_text = "\n".join(texts).strip()

    parsed: Any = raw_text
    if raw_text:
        try:
            parsed = json.loads(raw_text)
        except ValueError:
            parsed = raw_text

    if getattr(result, "isError", False):
        err_msg = parsed.get("error") if isinstance(parsed, dict) and "error" in parsed else (raw_text or "MCP tool execution failed")
        if "credit" in str(err_msg).lower() or "limit" in str(err_msg).lower() or "429" in str(err_msg):
            raise AlphaDeepQuotaError(str(err_msg), status_code=429, details=parsed)
        raise AlphaDeepToolError(str(err_msg), details=parsed)

    return parsed


def _unwrap_exception(exc: BaseException) -> BaseException:
    """Recursively unwrap anyio/asyncio BaseExceptionGroup to surface the root cause."""
    while hasattr(exc, "exceptions") and getattr(exc, "exceptions", None):
        exc = exc.exceptions[0]
    return exc


def _raise_for_http_error(resp: Any) -> None:
    status_code = getattr(resp, "status_code", 500)
    text = getattr(resp, "text", str(resp))
    if status_code in (401, 403):
        raise AlphaDeepAuthError(f"Authentication failed ({status_code}): {text}", status_code=status_code)
    if status_code == 429:
        raise AlphaDeepQuotaError(f"Quota exceeded (429): {text}", status_code=429)
    if status_code >= 400:
        raise AlphaDeepError(f"HTTP {status_code}: {text}", status_code=status_code)


class AsyncAlphaDeepClient:
    """Asynchronous MCP-powered client for AlphaDeep.

    Connects to AlphaDeep's Streamable HTTP MCP endpoint (`/api/mcp`) and
    high-speed multipart upload API (`/api/v1/sessions/:id/upload`).

    Args:
        api_key: AlphaDeep API token (`ad_...`). If omitted, resolves from
            `ALPHADEEP_API_TOKEN` or the OS config file (`credentials.json`).
        base_url: Base URL of the AlphaDeep server. Defaults to
            `ALPHADEEP_BASE_URL` or `https://agent.alphadeep.ai`.
        timeout: HTTP request timeout in seconds (default `120.0`).

    Example:
        ```python
        async with AsyncAlphaDeepClient() as client:
            async with await client.create_session("My Detector", modality="vision") as s:
                await s.import_hf("Francesco/road-signs-6ih4y", limit=80)
        ```
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        creds = resolve_credentials(api_key=api_key, base_url=base_url)
        self.api_key = creds.api_key
        self.base_url = creds.base_url
        self.mcp_url = f"{self.base_url}/api/mcp"
        self.timeout = timeout
        self._http_client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close underlying HTTP connections."""
        if self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None

    def _get_upload_http_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(
                base_url=self.base_url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=self.timeout,
            )
        return self._http_client

    async def _run_mcp(self, fn: Any) -> Any:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            async with (
                create_mcp_http_client(headers=headers) as mcp_http,
                streamable_http_client(self.mcp_url, http_client=mcp_http) as streams,
                ClientSession(streams[0], streams[1]) as mcp_session,
            ):
                await mcp_session.initialize()
                return await fn(mcp_session)
        except AlphaDeepError:
            raise
        except BaseException as exc:  # noqa: BLE001 — unwrap anyio BaseExceptionGroup
            root = _unwrap_exception(exc)
            if isinstance(root, AlphaDeepError):
                raise root from None
            resp = getattr(root, "response", None)
            if resp is not None and hasattr(resp, "status_code"):
                _raise_for_http_error(resp)
            msg = str(root)
            if "401" in msg or "403" in msg or "Unauthorized" in msg:
                raise AlphaDeepAuthError(
                    f"Authentication failed: {msg}. Check your ALPHADEEP_API_TOKEN.",
                    status_code=401,
                ) from None
            if "Server returned an error response" in msg or "MCPError" in type(root).__name__:
                raise AlphaDeepError(
                    f"MCP request failed: {msg} (verify your API token and server URL {self.mcp_url})",
                    details=repr(root),
                ) from None
            raise root from None

    # --- Generic MCP Primitives ---

    async def list_tools(self) -> list[dict[str, Any]]:
        """List all tools dynamically exposed by the AlphaDeep MCP server.

        Returns:
            List of MCP tool definitions with `name`, `description`, `inputSchema`,
            and `annotations`.
        """
        res = await self._run_mcp(lambda s: s.list_tools())
        return [t.model_dump() for t in res.tools]

    async def call_tool(self, name: str, **arguments: Any) -> Any:
        """Invoke any AlphaDeep MCP tool by name with keyword arguments.

        Args:
            name: Exact MCP tool name (e.g., `"create_session"`, `"audit_dataset"`).
            **arguments: Tool-specific input arguments matching its JSON Schema.

        Returns:
            Parsed JSON dict/list returned by the tool, or plain text if non-JSON.

        Raises:
            AlphaDeepAuthError: If the API token is invalid or lacks session access.
            AlphaDeepQuotaError: If compute credits are exhausted (HTTP 429).
            AlphaDeepToolError: If the tool returns an execution error (`isError=True`).
        """
        res = await self._run_mcp(lambda s: s.call_tool(name, arguments=arguments))
        return _parse_tool_result(res)

    async def list_resources(self) -> list[dict[str, Any]]:
        """List static MCP resources exposed by AlphaDeep.

        Returns:
            List of resource descriptors (`uri`, `name`, `description`, `mimeType`).
        """
        res = await self._run_mcp(lambda s: s.list_resources())
        return [r.model_dump() for r in res.resources]

    async def read_resource(self, uri: str) -> Any:
        """Read an AlphaDeep MCP resource by URI.

        Args:
            uri: Resource URI, e.g. `"alphadeep://sessions"`,
                `"alphadeep://sessions/{sessionId}/files"`, or
                `"alphadeep://sessions/{sessionId}/jobs/{jobId}"`.

        Returns:
            Parsed JSON payload or raw text content.
        """
        res = await self._run_mcp(lambda s: s.read_resource(uri))
        contents = getattr(res, "contents", []) or []
        if not contents:
            return None
        text = getattr(contents[0], "text", None)
        if isinstance(text, str):
            try:
                return json.loads(text)
            except ValueError:
                return text
        return text

    # --- High-Level Workspace & Dataset Helpers ---

    async def create_session(self, title: str | None = None, modality: str | None = None) -> AsyncSession:
        """Create a new AlphaDeep workspace session owned by the authenticated user.

        The created session immediately appears in the AlphaDeep web UI sidebar.

        Args:
            title: Optional human-readable title for the new session.
            modality: Optional initial session modality (`"vision"` or `"text"`).

        Returns:
            An `AsyncSession` instance bound to the newly created `session_id`.
        """
        args: dict[str, Any] = {}
        if title is not None:
            args["title"] = title
        if modality is not None:
            args["modality"] = modality
        data = await self.call_tool("create_session", **args)
        return AsyncSession(
            self,
            data["session_id"],
            title=data.get("title"),
            modality=data.get("modality"),
            web_url=data.get("web_url"),
        )

    def session(self, session_id: str) -> AsyncSession:
        """Bind to an existing AlphaDeep session ID without creating a new session.

        Args:
            session_id: Existing 16-character or UUID AlphaDeep session ID.

        Returns:
            An `AsyncSession` bound to `session_id`.
        """
        return AsyncSession(self, session_id)

    async def list_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        """List AlphaDeep sessions owned by the authenticated user.

        Includes sessions created via both MCP/SDK and the AlphaDeep web UI.

        Args:
            limit: Maximum number of sessions to return (default `20`, max `100`).

        Returns:
            List of session summaries (`session_id`, `title`, `modality`, `web_url`, `created_at`).
        """
        data = await self.call_tool("list_sessions", limit=limit)
        return data.get("sessions", []) if isinstance(data, dict) else data

    async def list_public_datasets(self) -> list[dict[str, Any]]:
        """List all available built-in public sample datasets and their descriptions.

        Returns:
            List of public dataset descriptors (`name`, `description`, etc.).
        """
        data = await self.call_tool("list_public_datasets")
        return data.get("datasets", []) if isinstance(data, dict) else data

    async def search_huggingface(
        self,
        query: str,
        *,
        modality: str = "image",
        limit: int = 10,
    ) -> Any:
        """Search the Hugging Face Hub for datasets matching a query.

        Args:
            query: Search query terms (e.g., `"planes"`, `"solar panels"`, `"customer support"`).
            modality: Dataset modality filter (`"image"`, `"text"`, `"any"`).
                Pass `"text"` when searching for LLM / `text-sft` datasets.
            limit: Maximum number of dataset results to return (max `20`, default `10`).

        Returns:
            Search results with dataset IDs, descriptions, and download counts.
        """
        return await self.call_tool("search_huggingface_datasets", query=query, modality=modality, limit=limit)

    async def upload_multipart(
        self,
        session_id: str,
        file_paths: list[Path],
        *,
        batch_size: int = 10,
        max_batch_bytes: int = 15 * 1024 * 1024,
    ) -> dict[str, Any]:
        """Upload files directly via `POST /api/v1/sessions/{sessionId}/upload`.

        Automatically packs files into batches respecting both `batch_size` and
        `max_batch_bytes` (15 MB default) to stay safely under Cloud Run's 32 MB
        request body limit.

        Args:
            session_id: Target AlphaDeep session ID.
            file_paths: List of local file `Path` objects to upload.
            batch_size: Maximum number of files per multipart HTTP request (default `10`).
            max_batch_bytes: Maximum total payload bytes per request (default `15 MiB`).

        Returns:
            Summary dict with `sessionId`, `uploaded` count, and `files` metadata.
        """
        http = self._get_upload_http_client()
        all_uploaded: list[dict[str, Any]] = []

        batches: list[list[Path]] = []
        current_batch: list[Path] = []
        current_bytes = 0

        for p in file_paths:
            size = p.stat().st_size
            if current_batch and (
                len(current_batch) >= batch_size or current_bytes + size > max_batch_bytes
            ):
                batches.append(current_batch)
                current_batch = []
                current_bytes = 0
            current_batch.append(p)
            current_bytes += size

        if current_batch:
            batches.append(current_batch)

        for batch in batches:
            multipart_files = []
            for p in batch:
                mime, _ = mimetypes.guess_type(p.name)
                multipart_files.append(("files", (p.name, p.read_bytes(), mime or "application/octet-stream")))

            resp = await http.post(f"/api/v1/sessions/{session_id}/upload", files=multipart_files)
            _raise_for_http_error(resp)
            payload = resp.json()
            all_uploaded.extend(payload.get("files", []))

        return {
            "sessionId": session_id,
            "uploaded": len(all_uploaded),
            "files": all_uploaded,
        }


class AlphaDeepClient:
    """Synchronous MCP-powered client for AlphaDeep (safe in scripts, CLI, and Jupyter).

    Args:
        api_key: AlphaDeep API token (`ad_...`). If omitted, resolves from
            `ALPHADEEP_API_TOKEN` or the OS config file (`credentials.json`).
        base_url: Base URL of the AlphaDeep server. Defaults to
            `ALPHADEEP_BASE_URL` or `https://agent.alphadeep.ai`.
        timeout: HTTP request timeout in seconds (default `120.0`).

    Example:
        ```python
        client = AlphaDeepClient()
        with client.create_session("Road Signs", modality="vision") as s:
            s.import_hf("Francesco/road-signs-6ih4y", limit=80)
        ```
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        self._async = AsyncAlphaDeepClient(api_key=api_key, base_url=base_url, timeout=timeout)
        self.api_key = self._async.api_key
        self.base_url = self._async.base_url
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()

    def _run(self, coro: Coroutine[Any, Any, T]) -> T:
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def close(self) -> None:
        """Close HTTP connections and stop the internal background event loop."""
        if self._loop.is_running():
            try:
                self._run(self._async.aclose())
            finally:
                self._loop.call_soon_threadsafe(self._loop.stop)
                self._thread.join(timeout=2.0)

    def list_tools(self) -> list[dict[str, Any]]:
        """List all tools dynamically exposed by the AlphaDeep MCP server.

        Returns:
            List of MCP tool definitions with `name`, `description`, `inputSchema`,
            and `annotations`.
        """
        return self._run(self._async.list_tools())

    def call_tool(self, name: str, **arguments: Any) -> Any:
        """Invoke any AlphaDeep MCP tool by name with keyword arguments.

        Args:
            name: Exact MCP tool name (e.g., `"create_session"`, `"audit_dataset"`).
            **arguments: Tool-specific input arguments matching its JSON Schema.

        Returns:
            Parsed JSON dict/list returned by the tool, or plain text if non-JSON.
        """
        return self._run(self._async.call_tool(name, **arguments))

    def list_resources(self) -> list[dict[str, Any]]:
        """List static MCP resources exposed by AlphaDeep."""
        return self._run(self._async.list_resources())

    def read_resource(self, uri: str) -> Any:
        """Read an AlphaDeep MCP resource by URI."""
        return self._run(self._async.read_resource(uri))

    def create_session(self, title: str | None = None, modality: str | None = None) -> Session:
        """Create a new AlphaDeep workspace session owned by the authenticated user.

        Args:
            title: Optional human-readable title for the new session.
            modality: Optional initial session modality (`"vision"` or `"text"`).

        Returns:
            A `Session` instance (context-manager compatible) bound to the new `session_id`.
        """
        async_sess = self._run(self._async.create_session(title=title, modality=modality))
        return Session(self, async_sess)

    def session(self, session_id: str) -> Session:
        """Bind to an existing AlphaDeep session ID.

        Args:
            session_id: Existing 16-character or UUID AlphaDeep session ID.

        Returns:
            A `Session` bound to `session_id`.
        """
        return Session(self, self._async.session(session_id))

    def list_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        """List AlphaDeep sessions owned by the authenticated user.

        Args:
            limit: Maximum number of sessions to return (default `20`, max `100`).

        Returns:
            List of session summaries (`session_id`, `title`, `modality`, `web_url`, `created_at`).
        """
        return self._run(self._async.list_sessions(limit=limit))

    def list_public_datasets(self) -> list[dict[str, Any]]:
        """List all available built-in public sample datasets and their descriptions."""
        return self._run(self._async.list_public_datasets())

    def search_huggingface(self, query: str, *, modality: str = "image", limit: int = 10) -> Any:
        """Search the Hugging Face Hub for datasets matching a query.

        Args:
            query: Search query terms (e.g., `"planes"`, `"solar panels"`, `"customer support"`).
            modality: Dataset modality filter (`"image"`, `"text"`, `"any"`).
            limit: Maximum number of dataset results to return (max `20`, default `10`).

        Returns:
            Search results with dataset IDs, descriptions, and download counts.
        """
        return self._run(self._async.search_huggingface(query, modality=modality, limit=limit))
