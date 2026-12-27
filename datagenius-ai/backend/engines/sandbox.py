"""Isolated DuckDB SQL and subprocess Python execution sandbox."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import duckdb

from ..config import SANDBOX_MAX_OUTPUT_CHARS, SANDBOX_TIMEOUT_SECONDS

FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(ATTACH|DETACH|COPY\s+.*TO|CREATE\s+SECRET|INSTALL|LOAD|PRAGMA\s+.*_dir|EXPORT\s+DATABASE)\b",
    re.IGNORECASE,
)

FORBIDDEN_IMPORTS = {"subprocess", "socket", "ctypes", "http", "urllib", "requests", "ftplib", "telnetlib"}
FORBIDDEN_ATTRS = {"system", "popen", "spawn", "rmtree", "unlink", "remove", "eval", "exec"}


def _validate_python_ast(code: str) -> None:
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    raise PermissionError(f"Sandbox policy blocks import '{root}'")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in FORBIDDEN_IMPORTS:
                raise PermissionError(f"Sandbox policy blocks import from '{root}'")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRS:
            raise PermissionError(f"Sandbox policy blocks call to '.{node.attr}'")
        elif isinstance(node, ast.Name) and node.id in {"eval", "exec", "__import__", "open"}:
            raise PermissionError(f"Sandbox policy blocks built-in '{node.id}'")


def execute_sql(parquet_path: str, sql_query: str, max_rows: int = 200) -> dict[str, Any]:
    """Run read-only analytical SQL against the registered 'data' view in DuckDB."""
    sql_clean = sql_query.strip().rstrip(";")
    if not sql_clean:
        raise ValueError("SQL query cannot be empty.")
    if FORBIDDEN_SQL_PATTERN.search(sql_clean):
        raise PermissionError("SQL sandbox blocks external access, file writes, or extension loading.")

    start = time.perf_counter()
    con = duckdb.connect(database=":memory:")
    try:
        escaped = parquet_path.replace("'", "''")
        con.execute(f"CREATE TEMP TABLE data AS SELECT * FROM read_parquet('{escaped}');")
        con.execute("SET enable_external_access=false;")
        rel = con.execute(sql_clean)
        df = rel.fetchdf()
        total_rows = len(df)
        preview = df.head(max_rows)
        rows = json.loads(preview.to_json(orient="records", date_format="iso"))
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        return {
            "columns": [str(c) for c in preview.columns],
            "rows": rows,
            "total_rows": int(total_rows),
            "truncated": total_rows > max_rows,
            "duration_ms": elapsed_ms,
        }
    finally:
        con.close()


def execute_python(parquet_path: str, code: str) -> dict[str, Any]:
    """Execute user/agent Python in an isolated child process with AST guardrails and timeout."""
    if not code.strip():
        raise ValueError("Python code cannot be empty.")
    _validate_python_ast(code)

    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        result_json_path = tmp / "result_preview.json"
        script_path = tmp / "run_cell.py"

        wrapper = f"""
import json, math
import numpy as np
import pandas as pd

df = pd.read_parquet({json.dumps(parquet_path)})
result = None

{code}

if isinstance(result, pd.DataFrame):
    payload = {{"type": "dataframe", "columns": [str(c) for c in result.columns], "rows": json.loads(result.head(100).to_json(orient="records", date_format="iso")), "total_rows": int(len(result))}}
elif isinstance(result, pd.Series):
    payload = {{"type": "series", "data": json.loads(result.head(50).to_json(date_format="iso"))}}
elif result is not None:
    payload = {{"type": "value", "value": repr(result)}}
else:
    payload = {{"type": "none"}}

with open({json.dumps(str(result_json_path))}, "w", encoding="utf-8") as fh:
    json.dump(payload, fh)
"""
        script_path.write_text(wrapper, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=SANDBOX_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"Python sandbox timed out after {SANDBOX_TIMEOUT_SECONDS}s") from exc

        elapsed_ms = int((time.perf_counter() - start) * 1000)
        stdout = (proc.stdout or "")[:SANDBOX_MAX_OUTPUT_CHARS]
        stderr = (proc.stderr or "")[:SANDBOX_MAX_OUTPUT_CHARS]
        structured = None
        if proc.returncode == 0 and result_json_path.exists():
            structured = json.loads(result_json_path.read_text(encoding="utf-8"))

        return {
            "returncode": proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "result": structured,
            "duration_ms": elapsed_ms,
        }
