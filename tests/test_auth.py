"""Tests for cross-platform AlphaDeep credential resolution and storage."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from alphadeep.auth import (
    DEFAULT_BASE_URL,
    ENV_API_TOKEN,
    ENV_BASE_URL,
    clear_credentials,
    get_credentials_path,
    resolve_credentials,
    save_credentials,
)
from alphadeep.exceptions import AlphaDeepAuthError


def test_save_and_resolve_from_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(ENV_API_TOKEN, raising=False)
    monkeypatch.delenv(ENV_BASE_URL, raising=False)
    monkeypatch.setattr("alphadeep.auth.user_config_dir", lambda _app: str(tmp_path / "alphadeep"))

    saved_path = save_credentials("ad_from_config_123", base_url="http://localhost:3000/")
    assert saved_path == get_credentials_path()
    assert saved_path.is_file()
    if os.name == "posix":
        assert (saved_path.stat().st_mode & 0o777) == 0o600

    creds = resolve_credentials()
    assert creds.api_key == "ad_from_config_123"
    assert creds.base_url == "http://localhost:3000"
    assert creds.source == "config"

    assert clear_credentials() is True
    assert clear_credentials() is False


def test_precedence_arg_over_env_over_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("alphadeep.auth.user_config_dir", lambda _app: str(tmp_path / "alphadeep"))
    save_credentials("ad_config")

    monkeypatch.setenv(ENV_API_TOKEN, "ad_env")
    monkeypatch.setenv(ENV_BASE_URL, "https://staging.alphadeep.ai/")

    env_creds = resolve_credentials()
    assert env_creds.api_key == "ad_env"
    assert env_creds.base_url == "https://staging.alphadeep.ai"
    assert env_creds.source == "env"

    arg_creds = resolve_credentials(api_key="ad_arg", base_url="http://127.0.0.1:3000/")
    assert arg_creds.api_key == "ad_arg"
    assert arg_creds.base_url == "http://127.0.0.1:3000"
    assert arg_creds.source == "arg"


def test_missing_credentials_raises_auth_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(ENV_API_TOKEN, raising=False)
    monkeypatch.setattr("alphadeep.auth.user_config_dir", lambda _app: str(tmp_path / "empty"))

    with pytest.raises(AlphaDeepAuthError) as exc_info:
        resolve_credentials()
    assert DEFAULT_BASE_URL in str(exc_info.value) or "ALPHADEEP_API_TOKEN" in str(exc_info.value)
