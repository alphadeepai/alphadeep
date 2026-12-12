"""Tests for AlphaDeepClient, Session context managers, wait_for_job, and multipart uploads."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from alphadeep import (
    AlphaDeepAuthError,
    AlphaDeepClient,
    AlphaDeepError,
    AlphaDeepQuotaError,
    AlphaDeepToolError,
)
from alphadeep.client import _parse_tool_result, _unwrap_exception


class _FakeToolResult:
    def __init__(self, payload: Any, *, is_error: bool = False) -> None:
        self.isError = is_error
        text = payload if isinstance(payload, str) else json.dumps(payload)
        self.content = [type("Block", (), {"text": text})()]


def test_parse_tool_result_handles_json_and_errors() -> None:
    ok = _parse_tool_result(_FakeToolResult({"session_id": "abc123"}))
    assert ok == {"session_id": "abc123"}

    with pytest.raises(AlphaDeepToolError):
        _parse_tool_result(_FakeToolResult({"error": "Dataset empty"}, is_error=True))

    with pytest.raises(AlphaDeepQuotaError):
        _parse_tool_result(_FakeToolResult({"error": "Insufficient compute credits (429)"}, is_error=True))


def test_context_managers_and_workflow(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []
    poll_count = 0

    async def fake_call_tool(self: Any, name: str, **arguments: Any) -> Any:
        nonlocal poll_count
        calls.append((name, arguments))
        if name == "create_session":
            return {"session_id": "sess16char000001", "title": arguments.get("title"), "modality": arguments.get("modality")}
        if name == "finetuning":
            return {"job_id": "job_ft_1", "status": "processing"}
        if name == "get_job_status":
            poll_count += 1
            if poll_count == 1:
                return {"id": "job_ft_1", "status": "processing", "progress": 45}
            return {"id": "job_ft_1", "status": "completed", "progress": 100}
        if name == "predict":
            return {"predictions": ["stop"], "credits_charged": 1}
        return {"ok": True}

    monkeypatch.setattr("alphadeep.client.AsyncAlphaDeepClient.call_tool", fake_call_tool)
    monkeypatch.setattr("alphadeep.session.asyncio.sleep", lambda _s: _noop())

    # Prepare sample files for multipart upload
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    (img_dir / "a.jpg").write_bytes(b"fake-jpg-1")
    (img_dir / "b.png").write_bytes(b"fake-png-2")

    upload_requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        upload_requests.append(request.url.path)
        assert request.headers["authorization"] == "Bearer ad_test"
        return httpx.Response(200, json={"uploaded": 2, "files": [{"name": "a.jpg"}, {"name": "b.png"}]})

    with AlphaDeepClient(api_key="ad_test", base_url="http://localhost:3000") as client:
        client._async._http_client = httpx.AsyncClient(
            base_url="http://localhost:3000",
            headers={"Authorization": "Bearer ad_test"},
            transport=httpx.MockTransport(handler),
        )
        with client.create_session("Test Session", modality="vision") as s:
            assert s.id == "sess16char000001"
            up = s.upload(img_dir)
            assert up["uploaded"] == 2
            assert upload_requests == ["/api/v1/sessions/sess16char000001/upload"]

            seen_progress: list[int] = []
            res = s.finetune(
                lora_name="signs_v1",
                task_type="object-detection",
                epochs=3,
                wait=True,
                on_progress=lambda j: seen_progress.append(j["progress"]),
            )
            assert res["status"] == "completed"
            assert res.lora_name == "signs_v1"
            assert res.uri == "alphadeep://sessions/sess16char000001/adapters/signs_v1"
            assert seen_progress == [45, 100]

            # Stateful Adapter handle delegates evaluate/deploy/predict without repeating lora_name
            eval_res = res.evaluate(wait=True)
            assert eval_res == {"ok": True}
            res.deploy()
            pred = res.predict(img_dir / "a.jpg", classes=["stop"])
            assert pred["predictions"] == ["stop"]
            assert any(c[0] == "predict" and c[1].get("lora_name") == "signs_v1" and "image_base64" in c[1] for c in calls)


async def _noop() -> None:
    return None


def test_upload_chunks_by_max_batch_bytes(tmp_path: Path) -> None:
    d = tmp_path / "big"
    d.mkdir()
    for idx in range(5):
        (d / f"img_{idx}.jpg").write_bytes(b"x" * 600)

    batches_seen: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        # Count multipart parts in request body
        batches_seen.append(request.content.count(b'name="files"'))
        return httpx.Response(200, json={"uploaded": 1, "files": [{"name": "ok.jpg"}]})

    with AlphaDeepClient(api_key="ad_test", base_url="http://localhost:3000") as client:
        client._async._http_client = httpx.AsyncClient(
            base_url="http://localhost:3000",
            headers={"Authorization": "Bearer ad_test"},
            transport=httpx.MockTransport(handler),
        )
        with client.session("sess_chunk") as s:
            # 1000 byte cap fits 1 file (600B) per request, not 2 (1200B)
            res = s.upload(d, batch_size=10, max_batch_bytes=1000)
            assert res["uploaded"] == 5
            assert batches_seen == [1, 1, 1, 1, 1]


def test_unwrap_exception_group_surfaces_root_error() -> None:
    class _FakeGroup(Exception):
        def __init__(self, exceptions: list[BaseException]) -> None:
            super().__init__("TaskGroup error")
            self.exceptions = exceptions

    inner = AlphaDeepAuthError("Invalid token", status_code=401)
    grouped = _FakeGroup([_FakeGroup([inner])])
    assert _unwrap_exception(grouped) is inner
    assert isinstance(AlphaDeepError("x"), Exception)
