"""Configuration and resource limits for DataGenius AI."""

from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent.parent
STORAGE_DIR = Path(os.getenv("DATAGENIUS_STORAGE_DIR", BASE_DIR / "storage"))
RAW_DIR = STORAGE_DIR / "raw"
PARQUET_DIR = STORAGE_DIR / "parquet"
EXPORT_DIR = STORAGE_DIR / "exports"
DB_PATH = Path(os.getenv("DATAGENIUS_DB_PATH", STORAGE_DIR / "metadata.db"))
FRONTEND_DIR = BASE_DIR / "frontend"

for _d in (STORAGE_DIR, RAW_DIR, PARQUET_DIR, EXPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Honest resource limits for single-node Tier 1/2 local execution
MAX_UPLOAD_BYTES = 250 * 1024 * 1024  # 250 MB upload cap in local MVP mode
PANDAS_THRESHOLD_BYTES = 50 * 1024 * 1024  # Use DuckDB out-of-core beyond 50 MB
SANDBOX_TIMEOUT_SECONDS = 15
SANDBOX_MAX_OUTPUT_CHARS = 12_000
DESTRUCTIVE_ROW_DROP_PCT = 5.0  # Require human approval when >= 5% rows would be removed
