"""Universal Data Import Engine supporting tabular, document, and SQLite sources."""

from __future__ import annotations

import hashlib
import html.parser
import json
import sqlite3
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import chardet
import docx
import pandas as pd
import pypdf

from ..core.config import settings
from ..core.database import MetadataStore, new_id, utc_now
from .compute import select_compute_engine


class _HTMLTextExtractor(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.chunks: list[str] = []

    def handle_data(self, data: str) -> None:
        text = data.strip()
        if text:
            self.chunks.append(text)


def sha256_file(path: Path) -> str:
    """Compute SHA256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_encoding(path: Path) -> str:
    """Detect text file encoding cleanly with UTF-8 fallback."""
    sample = path.read_bytes()[:65536]
    res = chardet.detect(sample)
    return res.get("encoding") or "utf-8"


def _parse_document_to_df(path: Path, ext: str) -> pd.DataFrame:
    """Extract structured paragraph/section records from non-tabular documents."""
    records: list[dict[str, Any]] = []
    if ext == ".pdf":
        reader = pypdf.PdfReader(str(path))
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            records.append({"section_index": idx, "section_type": "pdf_page", "text": text, "char_count": len(text)})
    elif ext == ".docx":
        doc = docx.Document(str(path))
        for idx, para in enumerate(doc.paragraphs, start=1):
            text = para.text.strip()
            if text:
                records.append({"section_index": idx, "section_type": "paragraph", "text": text, "char_count": len(text)})
    elif ext == ".html":
        try:
            tables = pd.read_html(str(path))
            if tables:
                return tables[0]
        except Exception:
            pass
        parser = _HTMLTextExtractor()
        parser.feed(path.read_text(encoding=detect_encoding(path), errors="replace"))
        for idx, line in enumerate(parser.chunks, start=1):
            records.append({"section_index": idx, "section_type": "html_block", "text": line, "char_count": len(line)})
    else:
        enc = detect_encoding(path)
        for idx, line in enumerate(path.read_text(encoding=enc, errors="replace").splitlines(), start=1):
            if line.strip():
                records.append({"section_index": idx, "section_type": ext.lstrip("."), "text": line.strip(), "char_count": len(line.strip())})

    if not records:
        records.append({"section_index": 1, "section_type": ext.lstrip("."), "text": "", "char_count": 0})
    return pd.DataFrame(records)


def parse_file_to_dataframe(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse structured files, documents, or SQLite DBs into a canonical DataFrame + import metadata."""
    ext = path.suffix.lower()
    meta: dict[str, Any] = {"detected_format": ext.lstrip("."), "encoding": "binary", "notes": []}

    if ext in (".csv", ".tsv"):
        enc = detect_encoding(path)
        meta["encoding"] = enc
        sep = "\t" if ext == ".tsv" else ","
        df = pd.read_csv(path, sep=sep, encoding=enc, on_bad_lines="warn")
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    elif ext == ".parquet":
        df = pd.read_parquet(path)
    elif ext == ".json":
        enc = detect_encoding(path)
        meta["encoding"] = enc
        raw = json.loads(path.read_text(encoding=enc, errors="replace"))
        if isinstance(raw, list):
            df = pd.json_normalize(raw)
        elif isinstance(raw, dict):
            # Look for first list-of-dicts field if wrapped
            list_key = next((k for k, v in raw.items() if isinstance(v, list)), None)
            df = pd.json_normalize(raw[list_key]) if list_key else pd.json_normalize([raw])
        else:
            df = pd.DataFrame([{"value": raw}])
    elif ext == ".xml":
        tree = ET.parse(path)
        root = tree.getroot()
        rows = [{child.tag: child.text for child in elem} for elem in root]
        df = pd.DataFrame(rows) if rows else pd.DataFrame([{"root_tag": root.tag, "text": root.text or ""}])
    elif ext in (".db", ".sqlite", ".sqlite3"):
        conn = sqlite3.connect(str(path))
        try:
            tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
            if not tables:
                raise ValueError("SQLite database contains no user tables.")
            meta["notes"].append(f"Loaded first SQLite table '{tables[0]}' out of {tables}")
            df = pd.read_sql_query(f'SELECT * FROM "{tables[0]}"', conn)
        finally:
            conn.close()
    elif ext in (".pdf", ".docx", ".txt", ".md", ".html"):
        meta["notes"].append("Non-tabular document extracted into structured section index table.")
        df = _parse_document_to_df(path, ext)
    else:
        raise ValueError(f"Unsupported file extension '{ext}'. Supported: CSV, TSV, XLSX, XLS, JSON, XML, Parquet, SQLite, PDF, DOCX, TXT, MD, HTML.")

    # Normalize column names to clean strings
    df.columns = [str(c).strip() or f"col_{i}" for i, c in enumerate(df.columns)]
    # Attempt safe datetime parsing for date-like object columns
    for col in df.columns:
        if df[col].dtype == "object" and any(k in col.lower() for k in ("date", "time", "timestamp")):
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().mean() >= 0.7:
                df[col] = parsed

    return df, meta


def infer_schema(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Build detailed column schema summary with role hints."""
    schema: list[dict[str, Any]] = []
    n = max(len(df), 1)
    for col in df.columns:
        s = df[col]
        dtype_str = str(s.dtype)
        null_pct = round(float(s.isna().sum()) / n * 100, 2)
        nunique = int(s.nunique(dropna=True))
        if pd.api.types.is_datetime64_any_dtype(s):
            semantic = "datetime"
        elif pd.api.types.is_numeric_dtype(s):
            semantic = "identifier" if ("id" in col.lower() and nunique > n * 0.8) else "numeric"
        elif nunique <= max(30, int(n * 0.05)):
            semantic = "categorical"
        else:
            semantic = "text_or_id"
        schema.append({
            "column": col,
            "dtype": dtype_str,
            "semantic_type": semantic,
            "null_count": int(s.isna().sum()),
            "null_pct": null_pct,
            "unique_count": nunique,
        })
    return schema


def ingest_file(
    store: MetadataStore,
    project_id: str,
    source_path: Path,
    dataset_name: str | None = None,
    source_type: str = "file",
) -> dict[str, Any]:
    """Ingest a file, store canonical Parquet + v0 snapshot, and register metadata."""
    compute_plan = select_compute_engine(source_path)
    if compute_plan["engine"] == "rejected":
        raise ValueError(compute_plan["reason"])

    dataset_id = new_id()
    version_id = new_id()
    ds_dir = settings.storage_dir / project_id / dataset_id
    ds_dir.mkdir(parents=True, exist_ok=True)

    raw_dest = ds_dir / f"raw_{source_path.name}"
    if source_path.resolve() != raw_dest.resolve():
        raw_dest.write_bytes(source_path.read_bytes())

    df, import_meta = parse_file_to_dataframe(raw_dest)
    parquet_path = ds_dir / "v1.parquet"
    df.to_parquet(parquet_path, index=False)
    schema = infer_schema(df)
    digest = sha256_file(parquet_path)
    now = utc_now()
    name = dataset_name or source_path.stem

    with store.connect() as conn:
        conn.execute(
            """INSERT INTO datasets (id, project_id, name, source_type, source_format, current_version_id, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (dataset_id, project_id, name, source_type, import_meta["detected_format"], version_id, now),
        )
        conn.execute(
            """INSERT INTO dataset_versions
               (id, dataset_id, parent_version_id, version_num, parquet_path, raw_path, row_count, col_count, schema_json, quality_score, transform_spec_json, sha256, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                version_id,
                dataset_id,
                None,
                1,
                str(parquet_path),
                str(raw_dest),
                int(len(df)),
                int(len(df.columns)),
                json.dumps(schema),
                100.0,
                json.dumps({"action": "initial_ingest", "import_meta": import_meta}),
                digest,
                now,
            ),
        )

    store.log_audit("ingest_dataset", "dataset", dataset_id, details={"filename": source_path.name, "rows": len(df)})
    return {
        "dataset_id": dataset_id,
        "version_id": version_id,
        "version_num": 1,
        "name": name,
        "row_count": int(len(df)),
        "col_count": int(len(df.columns)),
        "schema": schema,
        "compute_plan": compute_plan,
        "import_meta": import_meta,
        "parquet_path": str(parquet_path),
        "sha256": digest,
    }
