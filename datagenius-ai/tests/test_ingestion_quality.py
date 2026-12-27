"""Unit tests for ingestion, quality diagnostics, cleaning versioning, and sandboxes."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest

from backend.engines.cleaning import apply_cleaning_action
from backend.engines.ingestion import ingest_bytes, query_grid_rows
from backend.engines.quality import analyze_data_quality
from backend.engines.sandbox import execute_python, execute_sql


def test_ingest_csv_and_query_grid() -> None:
    df = pd.DataFrame(
        {
            "Order_ID": ["A1", "A2", "A3", "A3"],
            "Category": ["Tech", "Furniture", "Tech", "Tech"],
            "Sales": [100.0, 200.0, 150.0, 150.0],
            "Profit": [25.0, None, 30.0, 30.0],
        }
    )
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    res = ingest_bytes("sales.csv", csv_bytes)
    assert res["row_count"] == 4
    assert res["col_count"] == 4
    assert Path(res["parquet_path"]).exists()

    grid = query_grid_rows(res["parquet_path"], offset=0, limit=2, search="Furniture")
    assert grid["total_rows"] == 1
    assert grid["rows"][0]["Category"] == "Furniture"


def test_ingest_xlsx_and_quality_checks() -> None:
    df = pd.DataFrame(
        {
            "Category": ["A", "A", "B", "B", "B", "B", "B", "B", "B", "B", "B", "B", "B"],
            "Sales": ["$100", "$120", "$130", "$140", "$150", "$160", "$170", "$180", "$190", "$200", "$210", "$220", "$9999"],
            "ConstCol": ["SAME"] * 13,
        }
    )
    buf = io.BytesIO()
    df.to_excel(buf, index=False, engine="openpyxl")
    res = ingest_bytes("messy.xlsx", buf.getvalue())
    quality = analyze_data_quality(res["df"])
    issue_ids = {i["id"] for i in quality["issues"]}
    assert "type_mismatches" in issue_ids
    assert "constant_columns" in issue_ids

    # Apply cleaning action to cast numeric text
    cleaned = apply_cleaning_action(res["parquet_path"], "cast_numeric", ["Sales"])
    assert cleaned["row_count"] == 13
    recheck = analyze_data_quality(pd.read_parquet(cleaned["parquet_path"]))
    assert "type_mismatches" not in {i["id"] for i in recheck["issues"]}


def test_sql_and_python_sandboxes_enforce_security() -> None:
    df = pd.DataFrame({"x": [10, 20, 30], "y": [1, 2, 3]})
    ing = ingest_bytes("sandbox.csv", df.to_csv(index=False).encode("utf-8"))

    sql_res = execute_sql(ing["parquet_path"], "SELECT SUM(x) AS total_x FROM data")
    assert sql_res["rows"][0]["total_x"] == 60

    with pytest.raises(PermissionError):
        execute_sql(ing["parquet_path"], "COPY data TO 'evil.csv'")

    py_res = execute_python(ing["parquet_path"], "result = df[['x']].sum().to_frame('s')")
    assert py_res["returncode"] == 0
    assert py_res["result"]["rows"][0]["s"] == 60

    with pytest.raises(PermissionError):
        execute_python(ing["parquet_path"], "import subprocess\nprint('blocked')")
