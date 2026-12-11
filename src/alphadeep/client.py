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


def _raise_for_http_error(resp: httpx.Response) -> None:
    if resp.status_code in (401, 403):
        raise AlphaDeepAuthError(f"Authentication failed ({resp.status_code}): {resp.text}", status_code=resp.status_code)
    if resp.status_code == 429:
        raise AlphaDeepQuotaError(f"Quota exceeded (429): {resp.text}", status_code=429)
    if resp.status_code >= 400:
        raise AlphaDeepError(f"HTTP {resp.status_code}: {resp.text}", status_code=resp.status_code)


class AsyncAlphaDeepClient:
    """Asynchronous MCP-powered client for AlphaDeep."""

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
        except httpx.HTTPStatusError as exc:
            _raise_for_http_error(exc.response)
        except Exception as exc:
            msg = str(exc)
            if "401" in msg or "403" in msg or "Unauthorized" in msg:
                raise AlphaDeepAuthError(msg) from exc
            raise

    # --- Generic MCP Primitives ---

    async def list_tools(self) -> list[dict[str, Any]]:
        """List all tools dynamically exposed by the AlphaDeep MCP server."""
        res = await self._run_mcp(lambda s: s.list_tools())
        return [t.model_dump() for t in res.tools]

    async def call_tool(self, name: str, **arguments: Any) -> Any:
        """Invoke any MCP tool by name with keyword arguments."""
        res = await self._run_mcp(lambda s: s.call_tool(name, arguments=arguments))
        return _parse_tool_result(res)

    async def list_resources(self) -> list[dict[str, Any]]:
        res = await self._run_mcp(lambda s: s.list_resources())
        return [r.model_dump() for r in res.resources]

    async def read_resource(self, uri: str) -> Any:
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
        """Create a new AlphaDeep workspace session (visible in the web UI sidebar)."""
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
        """Bind to an existing AlphaDeep session ID."""
        return AsyncSession(self, session_id)

    async def list_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        data = await self.call_tool("list_sessions", limit=limit)
        return data.get("sessions", []) if isinstance(data, dict) else data

    async def list_public_datasets(self) -> list[dict[str, Any]]:
        data = await self.call_tool("list_public_datasets")
        return data.get("datasets", []) if isinstance(data, dict) else data

    async def search_huggingface(
        self,
        query: str,
        *,
        modality: str = "image",
        limit: int = 10,
    ) -> Any:
        return await self.call_tool("search_huggingface_datasets", query=query, modality=modality, limit=limit)

    async def upload_multipart(
        self,
        session_id: str,
        file_paths: list[Path],
        *,
        batch_size: int = 50,
    ) -> dict[str, Any]:
        """Upload files directly via `POST /api/v1/sessions/{sessionId}/upload`."""
        http = self._get_upload_http_client()
        all_uploaded: list[dict[str, Any]] = []

        for i in range(0, len(file_paths), batch_size):
            batch = file_paths[i : i + batch_size]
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
    """Synchronous MCP-powered client for AlphaDeep (safe in scripts, CLI, and Jupyter)."""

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
        if self._loop.is_running():
            try:
                self._run(self._async.aclose())
            finally:
                self._loop.call_soon_threadsafe(self._loop.stop)
                self._thread.join(timeout=2.0)

    def list_tools(self) -> list[dict[str, Any]]:
        return self._run(self._async.list_tools())

    def call_tool(self, name: str, **arguments: Any) -> Any:
        return self._run(self._async.call_tool(name, **arguments))

    def list_resources(self) -> list[dict[str, Any]]:
        return self._run(self._async.list_resources())

    def read_resource(self, uri: str) -> Any:
        return self._run(self._async.read_resource(uri))

    def create_session(self, title: str | None = None, modality: str | None = None) -> Session:
        async_sess = self._run(self._async.create_session(title=title, modality=modality))
        return Session(self, async_sess)

    def session(self, session_id: str) -> Session:
        return Session(self, self._async.session(session_id))

    def list_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        return self._run(self._async.list_sessions(limit=limit))

    def list_public_datasets(self) -> list[dict[str, Any]]:
        return self._run(self._async.list_public_datasets())

    def search_huggingface(self, query: str, *, modality: str = "image", limit: int = 10) -> Any:
        return self._run(self._async.search_huggingface(query, modality=modality, limit=limit))
