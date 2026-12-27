"""Tiered compute router (Pandas, Polars, DuckDB) and virtualized grid reader."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

try:
    import polars as pl
except ImportError:
    pl = None

from ..core.config import settings


def select_compute_engine(file_path: Path, row_count: int | None = None) -> dict[str, Any]:
    """Select Pandas, Polars, or DuckDB transparently with honest single-node limits."""
    size_mb = round(file_path.stat().st_size / (1024 * 1024), 3) if file_path.exists() else 0.0
    if size_mb > settings.max_upload_mb:
        return {
            "engine": "rejected",
            "size_mb": size_mb,
            "limit_mb": settings.max_upload_mb,
            "reason": f"File size {size_mb:.1f} MB exceeds configured single-node limit of {settings.max_upload_mb} MB.",
        }
    if size_mb <= settings.tier1_pandas_max_mb and (row_count is None or row_count <= 250_000):
        return {
            "engine": "pandas+duckdb",
            "size_mb": size_mb,
            "limit_mb": settings.max_upload_mb,
            "reason": "Small/medium dataset fits comfortably in Pandas memory with DuckDB SQL acceleration.",
        }
    return {
        "engine": "polars+duckdb" if pl is not None else "duckdb-streaming",
        "size_mb": size_mb,
        "limit_mb": settings.max_upload_mb,
        "reason": "Larger dataset routed to out-of-core Parquet scans (Polars/DuckDB).",
    }


def load_dataframe(parquet_path: str | Path) -> pd.DataFrame:
    """Load canonical Parquet dataset into a Pandas DataFrame."""
    return pd.read_parquet(parquet_path)


def load_polars_lazy(parquet_path: str | Path) -> Any:
    """Return a Polars LazyFrame when installed, or DuckDB relation fallback."""
    if pl is not None:
        return pl.scan_parquet(str(parquet_path))
    path_str = str(Path(parquet_path).resolve()).replace("\\", "/")
    return duckdb.sql(f"SELECT * FROM read_parquet('{path_str}')")


def query_grid_rows(
    parquet_path: str | Path,
    offset: int = 0,
    limit: int = 100,
    sort_col: str | None = None,
    sort_dir: str = "asc",
    search: str | None = None,
) -> dict[str, Any]:
    """Serve virtualized AG Grid pages directly via DuckDB without loading the full table in UI."""
    path_str = str(Path(parquet_path).resolve()).replace("\\", "/")
    conn = duckdb.connect(database=":memory:")
    try:
        conn.execute("SET enable_external_access = false")
        # Allow local parquet read via registered view before locking external access?
        # DuckDB blocks parquet_scan if enable_external_access=false, so read parquet first then disable.
    except Exception:
        pass
    finally:
        conn.close()

    conn = duckdb.connect(database=":memory:")
    try:
        conn.execute(f"CREATE TEMP TABLE active_data AS SELECT * FROM read_parquet('{path_str}')")
        conn.execute("SET enable_external_access = false")

        cols_info = conn.execute("DESCRIBE active_data").fetchall()
        col_names = [c[0] for c in cols_info]

        where_clause = ""
        params: list[Any] = []
        if search and search.strip():
            like_clauses = [f"CAST(\"{c}\" AS VARCHAR) ILIKE ?" for c in col_names[:15]]
            where_clause = " WHERE " + " OR ".join(like_clauses)
            params.extend([f"%{search.strip()}%"] * len(like_clauses))

        total_filtered = conn.execute(f"SELECT COUNT(*) FROM active_data{where_clause}", params).fetchone()[0]

        order_clause = ""
        if sort_col and sort_col in col_names:
            direction = "DESC" if sort_dir.lower() == "desc" else "ASC"
            order_clause = f' ORDER BY "{sort_col}" {direction}'

        safe_limit = max(1, min(limit, 500))
        safe_offset = max(0, offset)
        rows_cur = conn.execute(
            f"SELECT * FROM active_data{where_clause}{order_clause} LIMIT {safe_limit} OFFSET {safe_offset}",
            params,
        )
        records = rows_cur.fetchdf().fillna("").to_dict(orient="records")
        return {
            "columns": [{"field": c[0], "dtype": str(c[1])} for c in cols_info],
            "rows": records,
            "total_rows": int(total_filtered),
            "offset": safe_offset,
            "limit": safe_limit,
        }
    finally:
        conn.close()


def execute_duckdb_sql(parquet_path: str | Path, sql: str, max_rows: int = 500) -> dict[str, Any]:
    """Execute read-only analytical SQL against the active dataset registered as table `dataset`."""
    cleaned = sql.strip().rstrip(";")
    forbidden = ("attach ", "copy ", "export ", "import ", "install ", "load ", "pragma ", "call ")
    lowered = cleaned.lower()
    if any(tok in lowered for tok in forbidden):
        raise ValueError("Blocked unsafe DuckDB command outside analytical SELECT/WITH scope.")
    if not (lowered.startswith("select") or lowered.startswith("with") or lowered.startswith("describe") or lowered.startswith("summarize")):
        raise ValueError("Only read-only SELECT, WITH, DESCRIBE, or SUMMARIZE queries are allowed.")

    path_str = str(Path(parquet_path).resolve()).replace("\\", "/")
    conn = duckdb.connect(database=":memory:")
    try:
        conn.execute(f"CREATE TEMP TABLE dataset AS SELECT * FROM read_parquet('{path_str}')")
        conn.execute("SET enable_external_access = false")
        df = conn.execute(cleaned).fetchdf()
        truncated = len(df) > max_rows
        preview = df.head(max_rows).fillna("").to_dict(orient="records")
        return {
            "columns": list(df.columns),
            "row_count": int(len(df)),
            "truncated": truncated,
            "rows": preview,
        }
    finally:
        conn.close()
