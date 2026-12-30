"""Profile-driven configuration for the analysis web app.

A single ``WebConfig`` dataclass is resolved at app-creation time from
environment variables. Route handlers consult the config; no profile branches
live inside route bodies.
"""

from __future__ import annotations

import os
import secrets
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


def _env_int(name: str, default: Optional[int]) -> Optional[int]:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class WebConfig:
    """Resolved web-app configuration.

    Built via :func:`get_config` from ``GIGASEAL_WEB_PROFILE`` (``public``
    or ``lab``) and a handful of override env vars.
    """

    profile: str = "lab"

    # Preset the page lists first, preselects and marks as recommended (None = no recommendation).
    recommended_preset: Optional[str] = None

    # Upload limits (None = unlimited; public profile clamps these).
    max_files_per_session: Optional[int] = None
    max_file_size_mb: Optional[int] = None

    # Session lifecycle.
    session_ttl_h: int = 24
    session_root: Path = field(
        default_factory=lambda: Path(tempfile.gettempdir()) / "gigaseal_sessions"
    )

    # Auth (lab profile only).
    require_auth: bool = False
    api_token: Optional[str] = None

    # Server-side file picker (lab profile only).
    allow_server_paths: bool = False
    server_path_root: Optional[Path] = None

    # Rate limiting (public profile only).
    rate_limit: Optional[str] = None  # e.g. "20/minute"

    # Concurrency cap shared across sessions.
    max_concurrent_jobs: int = 4

    # Worker resource ceilings (public profile only, Linux only).
    job_cpu_seconds: Optional[int] = None
    job_memory_mb: Optional[int] = None

    # Demo dataset preload (public profile only).
    demo_dataset_path: Optional[Path] = None

    # Import of public NWB files from the DANDI Archive (both profiles).
    # Imported files share the upload quota and size cap above.
    allow_dandi: bool = True
    dandi_api_url: str = "https://api.dandiarchive.org/api"
    dandi_max_concurrent: int = 2

    # Folder of the shared, persistent cell databases (lab profile). None keeps
    # each browser session's databases in its own temporary folder (public).
    database_root: Optional[Path] = None

    # Number of reverse proxies in front of the app (Railway / Fly / Render
    # each add one). >0 makes Flask trust X-Forwarded-For / -Proto so rate
    # limiting keys on the real client IP.
    trust_proxy: int = 0

    # Flask secret for signed session cookies.
    secret_key: str = field(default_factory=lambda: secrets.token_hex(32))
    secret_key_from_env: bool = False

    @property
    def max_upload_bytes(self) -> Optional[int]:
        if self.max_file_size_mb is None:
            return None
        return self.max_file_size_mb * 1024 * 1024


def _public_defaults() -> WebConfig:
    repo_data = Path(__file__).resolve().parents[3] / "data"
    return WebConfig(
        profile="public",
        max_files_per_session=5,
        max_file_size_mb=50,
        session_ttl_h=1,
        require_auth=False,
        allow_server_paths=False,
        rate_limit="20/minute",
        max_concurrent_jobs=2,
        job_cpu_seconds=120,
        job_memory_mb=1024,
        demo_dataset_path=repo_data if repo_data.is_dir() else None,
        trust_proxy=1,
        recommended_preset="atlas_long_square",
    )


def _lab_defaults() -> WebConfig:
    token = os.environ.get("GIGASEAL_API_TOKEN")
    server_root = os.environ.get("GIGASEAL_SERVER_PATH_ROOT")
    return WebConfig(
        profile="lab",
        max_files_per_session=None,
        max_file_size_mb=None,
        session_ttl_h=24,
        require_auth=bool(token),
        api_token=token,
        allow_server_paths=bool(server_root),
        server_path_root=Path(server_root) if server_root else None,
        rate_limit=None,
        max_concurrent_jobs=_env_int("GIGASEAL_MAX_CONCURRENT_JOBS", 4) or 4,
        demo_dataset_path=None,
        database_root=Path(os.environ.get("GIGASEAL_DATABASE_DIR") or Path.home() / "gigaseal_databases"),
    )


def get_config() -> WebConfig:
    """Build a :class:`WebConfig` from environment variables."""

    profile = os.environ.get("GIGASEAL_WEB_PROFILE", "lab").strip().lower()
    if profile == "public":
        cfg = _public_defaults()
    else:
        cfg = _lab_defaults()

    # Generic overrides applied to both profiles.
    session_root = os.environ.get("GIGASEAL_SESSION_DIR")
    if session_root:
        cfg.session_root = Path(session_root)

    ttl = _env_int("GIGASEAL_SESSION_TTL_H", None)
    if ttl is not None:
        cfg.session_ttl_h = ttl

    secret = os.environ.get("GIGASEAL_SECRET_KEY")
    if secret:
        cfg.secret_key = secret
        cfg.secret_key_from_env = True

    demo_dir = os.environ.get("GIGASEAL_DEMO_DIR")
    if demo_dir and cfg.profile == "public":
        cfg.demo_dataset_path = Path(demo_dir) if Path(demo_dir).is_dir() else None

    trust_proxy = _env_int("GIGASEAL_TRUST_PROXY", None)
    if trust_proxy is not None:
        cfg.trust_proxy = max(0, trust_proxy)

    cfg.allow_dandi = _env_bool("GIGASEAL_ALLOW_DANDI", cfg.allow_dandi)
    dandi_api = os.environ.get("GIGASEAL_DANDI_API_URL")
    if dandi_api:
        cfg.dandi_api_url = dandi_api.strip().rstrip("/")
    dandi_slots = _env_int("GIGASEAL_DANDI_MAX_CONCURRENT", None)
    if dandi_slots is not None:
        cfg.dandi_max_concurrent = max(1, dandi_slots)

    cfg.session_root.mkdir(parents=True, exist_ok=True)
    return cfg
