"""Universal ingestion engine converting structured files into canonical Parquet + DuckDB views."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any

import chardet
import duckdb
import numpy as np
import pandas as pd

from ..config import PANDAS_THRESHOLD_BYTES, PARQUET_DIR, RAW_DIR


SUPPORTED_EXTENSIONS = {".csv", ".tsv", ".xlsx", ".xls", ".json", ".parquet", ".db", ".sqlite"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def detect_encoding(path: Path) -> str:
    raw = path.read_bytes()[:65536]
    detected = chardet.detect(raw)
    encoding = detected.get("encoding") or "utf-8"
    return "utf-8" if encoding.lower() in {"ascii", "utf-8-sig"} else encoding


def _infer_semantic_role(col_name: str, series: pd.Series) -> str:
    lower = col_name.lower()
    if pd.api.types.is_datetime64_any_dtype(series) or any(k in lower for k in ("date", "time", "timestamp")):
        return "datetime"
    if any(k in lower for k in ("id", "uuid", "invoice", "order_no", "key")) and series.nunique(dropna=True) > len(series) * 0.5:
        return "identifier"
    if pd.api.types.is_numeric_dtype(series):
        return "metric"
    return "dimension"


def profile_schema(df: pd.DataFrame) -> list[dict[str, Any]]:
    total = max(len(df), 1)
    schema: list[dict[str, Any]] = []
    for col in df.columns:
        s = df[col]
        nulls = int(s.isna().sum())
        schema.append(
            {
                "name": str(col),
                "dtype": str(s.dtype),
                "semantic_role": _infer_semantic_role(str(col), s),
                "null_count": nulls,
                "null_pct": round(nulls / total * 100, 2),
                "unique_count": int(s.nunique(dropna=True)),
            }
        )
    return schema


def _coerce_arrow_friendly(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip() or f"col_{i}" for i, c in enumerate(out.columns)]
    for col in out.columns:
        if out[col].dtype == "object":
            sample = out[col].dropna().head(50)
            if not sample.empty and any(k in col.lower() for k in ("date", "time")):
                parsed = pd.to_datetime(out[col], errors="coerce")
                if parsed.notna().sum() >= len(sample) * 0.7:
                    out[col] = parsed
                    continue
            # Ensure mixed object values become clean strings for Arrow/Parquet serialization
            if out[col].map(lambda v: isinstance(v, (dict, list))).any():
                out[col] = out[col].map(lambda v: json.dumps(v) if isinstance(v, (dict, list)) else v)
    return out


def load_dataframe_from_file(raw_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    ext = raw_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")

    size_bytes = raw_path.stat().st_size
    engine_selected = "DuckDB Out-of-Core + PyArrow" if size_bytes > PANDAS_THRESHOLD_BYTES else "Pandas + DuckDB"
    encoding = "binary"

    if ext in {".csv", ".tsv"}:
        encoding = detect_encoding(raw_path)
        sep = "\t" if ext == ".tsv" else ","
        try:
            df = pd.read_csv(raw_path, sep=sep, encoding=encoding)
        except UnicodeDecodeError:
            encoding = "latin1"
            df = pd.read_csv(raw_path, sep=sep, encoding=encoding)
    elif ext in {".xlsx", ".xls"}:
        df = pd.read_excel(raw_path)
    elif ext == ".json":
        encoding = detect_encoding(raw_path)
        try:
            df = pd.read_json(raw_path, encoding=encoding)
        except ValueError:
            df = pd.read_json(raw_path, lines=True, encoding=encoding)
    elif ext == ".parquet":
        df = pd.read_parquet(raw_path)
    elif ext in {".db", ".sqlite"}:
        conn = sqlite3.connect(str(raw_path))
        try:
            tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            if not tables:
                raise ValueError("SQLite database contains no tables.")
            df = pd.read_sql_query(f'SELECT * FROM "{tables[0][0]}"', conn)
        finally:
            conn.close()
    else:
        raise ValueError(f"Unhandled extension {ext}")

    df = _coerce_arrow_friendly(df)
    meta = {
        "encoding": encoding,
        "engine_selected": engine_selected,
        "raw_size_bytes": size_bytes,
    }
    return df, meta


def ingest_bytes(filename: str, content: bytes) -> dict[str, Any]:
    """Save uploaded raw file, parse it, and write canonical Parquet v0."""
    uid = str(uuid.uuid4())
    ext = Path(filename).suffix.lower() or ".csv"
    safe_name = Path(filename).name
    raw_path = RAW_DIR / f"{uid}_{safe_name}"
    raw_path.write_bytes(content)

    df, meta = load_dataframe_from_file(raw_path)
    parquet_path = PARQUET_DIR / f"{uid}_v0.parquet"
    df.to_parquet(parquet_path, index=False, engine="pyarrow")

    schema = profile_schema(df)
    return {
        "name": safe_name,
        "original_ext": ext,
        "raw_path": str(raw_path),
        "parquet_path": str(parquet_path),
        "row_count": int(len(df)),
        "col_count": int(len(df.columns)),
        "schema": schema,
        "sha256": file_sha256(parquet_path),
        "meta": meta,
        "df": df,
    }


def query_grid_rows(
    parquet_path: str,
    offset: int = 0,
    limit: int = 100,
    sort_col: str | None = None,
    sort_dir: str = "asc",
    search: str = "",
) -> dict[str, Any]:
    """Serve paginated data grid slices directly via DuckDB."""
    con = duckdb.connect(database=":memory:")
    try:
        escaped_path = parquet_path.replace("'", "''")
        cols_info = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{escaped_path}')").fetchall()
        col_names = [c[0] for c in cols_info]

        where_clause = ""
        params: list[Any] = []
        if search.strip():
            like_val = f"%{search.strip()}%"
            predicates = [f'CAST("{c}" AS VARCHAR) ILIKE ?' for c in col_names]
            where_clause = "WHERE " + " OR ".join(predicates)
            params.extend([like_val] * len(col_names))

        order_clause = ""
        if sort_col and sort_col in col_names:
            direction = "DESC" if sort_dir.lower() == "desc" else "ASC"
            order_clause = f'ORDER BY "{sort_col}" {direction} NULLS LAST'

        total_filtered = con.execute(
            f"SELECT COUNT(*) FROM read_parquet('{escaped_path}') {where_clause}",
            params,
        ).fetchone()[0]

        query = f"""
            SELECT * FROM read_parquet('{escaped_path}')
            {where_clause}
            {order_clause}
            LIMIT ? OFFSET ?
        """
        df_slice = con.execute(query, params + [int(limit), int(offset)]).fetchdf()
        # JSON-safe serialization for timestamps/NaNs
        records = json.loads(df_slice.to_json(orient="records", date_format="iso"))
        return {
            "columns": col_names,
            "total_rows": int(total_filtered),
            "offset": int(offset),
            "limit": int(limit),
            "rows": records,
        }
    finally:
        con.close()
