"""Credential resolution and cross-platform config storage for AlphaDeep."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from platformdirs import user_config_dir

from .exceptions import AlphaDeepAuthError

DEFAULT_BASE_URL = "https://agent.alphadeep.ai"
ENV_API_TOKEN = "ALPHADEEP_API_TOKEN"
ENV_BASE_URL = "ALPHADEEP_BASE_URL"


@dataclass(frozen=True)
class Credentials:
    """Resolved AlphaDeep API credentials."""

    api_key: str
    base_url: str
    source: str  # 'arg' | 'env' | 'config'


def get_config_dir() -> Path:
    """Return the OS-appropriate AlphaDeep config directory (`~/.config/alphadeep` on Linux)."""
    return Path(user_config_dir("alphadeep"))


def get_credentials_path() -> Path:
    """Return the full path to `credentials.json`."""
    return get_config_dir() / "credentials.json"


def _normalize_base_url(url: str) -> str:
    return url.strip().rstrip("/")


def load_saved_credentials() -> dict[str, str]:
    """Read stored credentials from the user's config file if present."""
    path = get_credentials_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items() if v is not None}
    except (OSError, ValueError):
        return {}
    return {}


def save_credentials(api_key: str, base_url: str | None = None) -> Path:
    """Persist API token and base URL to the OS user config file with restricted permissions."""
    clean_token = api_key.strip()
    if not clean_token:
        raise AlphaDeepAuthError("API token cannot be empty.")

    cfg_dir = get_config_dir()
    cfg_dir.mkdir(parents=True, exist_ok=True)
    path = cfg_dir / "credentials.json"

    existing = load_saved_credentials()
    payload = {
        "api_key": clean_token,
        "base_url": _normalize_base_url(base_url or existing.get("base_url") or DEFAULT_BASE_URL),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if os.name == "posix":
        os.chmod(path, 0o600)

    return path


def clear_credentials() -> bool:
    """Remove saved credentials from disk. Returns True if a file existed and was removed."""
    path = get_credentials_path()
    if path.is_file():
        path.unlink()
        return True
    return False


def resolve_credentials(
    api_key: str | None = None,
    base_url: str | None = None,
) -> Credentials:
    """Resolve API credentials in priority order: explicit arg > env var > config file."""
    saved = load_saved_credentials()

    resolved_url = _normalize_base_url(
        base_url
        or os.environ.get(ENV_BASE_URL)
        or saved.get("base_url")
        or DEFAULT_BASE_URL
    )

    if api_key and api_key.strip():
        return Credentials(api_key=api_key.strip(), base_url=resolved_url, source="arg")

    env_token = os.environ.get(ENV_API_TOKEN, "").strip()
    if env_token:
        return Credentials(api_key=env_token, base_url=resolved_url, source="env")

    saved_token = saved.get("api_key", "").strip()
    if saved_token:
        return Credentials(api_key=saved_token, base_url=resolved_url, source="config")

    raise AlphaDeepAuthError(
        "No AlphaDeep API token found. Pass `api_key=...`, set `ALPHADEEP_API_TOKEN`, "
        f"or run `alphadeep auth token <ad_...>` (stored in {get_credentials_path()})."
    )
