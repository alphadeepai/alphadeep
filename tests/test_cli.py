"""Tests for the `alphadeep` Typer CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner
from typing_extensions import Self

from alphadeep.cli import app

runner = CliRunner()


def test_cli_auth_token_status_and_clear(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("ALPHADEEP_API_TOKEN", raising=False)
    monkeypatch.setattr("alphadeep.auth.user_config_dir", lambda _app: str(tmp_path / "alphadeep"))

    res_set = runner.invoke(app, ["auth", "token", "ad_cli_secret_123456"])
    assert res_set.exit_code == 0

    res_status = runner.invoke(app, ["auth", "status", "--json"])
    assert res_status.exit_code == 0
    data = json.loads(res_status.stdout)
    assert data["configured"] is True
    assert data["source"] == "config"

    res_clear = runner.invoke(app, ["auth", "clear"])
    assert res_clear.exit_code == 0


def test_cli_sessions_and_mcp_call(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ALPHADEEP_API_TOKEN", "ad_cli_test")

    class _FakeClient:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def list_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
            return [{"session_id": "abc123def4567890", "title": "Road Signs", "modality": "vision", "web_url": "https://agent.alphadeep.ai/chat/abc123def4567890"}]

        def call_tool(self, name: str, **kwargs: Any) -> dict[str, Any]:
            return {"tool": name, "args": kwargs}

    monkeypatch.setattr("alphadeep.cli.AlphaDeepClient", lambda **_kw: _FakeClient())

    res_list = runner.invoke(app, ["sessions", "list", "--json"])
    assert res_list.exit_code == 0
    assert json.loads(res_list.stdout)[0]["session_id"] == "abc123def4567890"

    res_call = runner.invoke(app, ["mcp", "call", "audit_dataset", "--arg", "session_id=abc123def4567890", "--json"])
    assert res_call.exit_code == 0
    parsed = json.loads(res_call.stdout)
    assert parsed["tool"] == "audit_dataset"
    assert parsed["args"] == {"session_id": "abc123def4567890"}
