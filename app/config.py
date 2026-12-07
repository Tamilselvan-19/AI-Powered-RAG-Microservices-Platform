from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass
class Settings:
    """Runtime settings. All secrets are read from the environment."""

    database_path: str = "data/app.db"
    jwt_secret: str | None = None
    jwt_expire_seconds: int = 86_400
    cors_origins: tuple[str, ...] = ("*",)
    require_auth: bool = False
    seed_demo_data: bool = False
    llm_timeout_seconds: float = 30.0
    max_upload_mb: float = 10.0
    web_fallback: bool = True
    _ephemeral_jwt_secret: str | None = field(default=None, repr=False)

    @classmethod
    def from_env(cls) -> "Settings":
        database_path = (
            os.getenv("DATABASE_PATH")
            or os.getenv("SQLITE_PATH")
            or ("/tmp/ai-rag.db" if os.getenv("RENDER") else str(BASE_DIR / "data" / "app.db"))
        )

        expire_seconds = _env_int("JWT_EXPIRE_SECONDS", 0)
        if expire_seconds <= 0:
            expire_ms = _env_int("JWT_EXPIRATION_MS", 86_400_000)
            expire_seconds = max(60, expire_ms // 1000)

        cors_raw = os.getenv("ALLOWED_ORIGINS", "*")
        cors_origins = tuple(origin.strip() for origin in cors_raw.split(",") if origin.strip()) or ("*",)

        return cls(
            database_path=database_path,
            jwt_secret=os.getenv("JWT_SECRET") or os.getenv("APP_JWT_SECRET"),
            jwt_expire_seconds=expire_seconds,
            cors_origins=cors_origins,
            require_auth=_env_bool("REQUIRE_AUTH", False),
            seed_demo_data=_env_bool("SEED_DEMO_DATA", False),
            llm_timeout_seconds=_env_float("LLM_TIMEOUT_SECONDS", 30.0),
            max_upload_mb=_env_float("MAX_UPLOAD_MB", 10.0),
            web_fallback=_env_bool("WEB_FALLBACK", True) and not _env_bool("DISABLE_WEB_FALLBACK", False),
        )

    @property
    def max_upload_bytes(self) -> int:
        return max(1, int(self.max_upload_mb * 1024 * 1024))

    def get_jwt_secret(self) -> str:
        if self.jwt_secret:
            return self.jwt_secret
        if self._ephemeral_jwt_secret is None:
            self._ephemeral_jwt_secret = secrets.token_urlsafe(48)
        return self._ephemeral_jwt_secret
