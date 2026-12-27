"""Application configuration and compute limits for DataGenius AI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Settings:
    """Centralized platform configuration with honest single-node resource bounds."""

    app_name: str = "DataGenius AI - The Autonomous Intelligence Workspace"
    base_dir: Path = Path(os.getenv("DATAGENIUS_HOME", Path(__file__).resolve().parents[2] / "data"))
    db_path: Path = Path(os.getenv("DATAGENIUS_DB_PATH", Path(__file__).resolve().parents[2] / "data" / "datagenius.db"))
    storage_dir: Path = Path(os.getenv("DATAGENIUS_STORAGE_DIR", Path(__file__).resolve().parents[2] / "data" / "storage"))
    jwt_secret: str = os.getenv("DATAGENIUS_JWT_SECRET", "datagenius-dev-secret-change-in-production")
    token_ttl_seconds: int = int(os.getenv("DATAGENIUS_TOKEN_TTL", "86400"))

    # Honest single-node compute routing thresholds
    max_upload_mb: int = int(os.getenv("DATAGENIUS_MAX_UPLOAD_MB", "500"))
    tier1_pandas_max_mb: float = float(os.getenv("DATAGENIUS_TIER1_MB", "50.0"))
    tier2_polars_max_mb: float = float(os.getenv("DATAGENIUS_TIER2_MB", "500.0"))
    python_timeout_seconds: int = int(os.getenv("DATAGENIUS_PY_TIMEOUT", "20"))
    approval_row_drop_threshold_pct: float = 5.0

    # Optional LLM provider keys (platform works deterministically offline if unset)
    gemini_api_key: str | None = os.getenv("GEMINI_API_KEY")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    groq_api_key: str | None = os.getenv("GROQ_API_KEY")


settings = Settings()


def ensure_directories() -> None:
    """Create local workspace storage folders if missing."""
    settings.base_dir.mkdir(parents=True, exist_ok=True)
    settings.storage_dir.mkdir(parents=True, exist_ok=True)
