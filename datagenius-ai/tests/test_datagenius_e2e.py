"""Comprehensive unit, integration, security, and API tests for DataGenius AI."""

from __future__ import annotations

import json
import sqlite3
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from datagenius_ai.core.config import settings
from datagenius_ai.core.database import MetadataStore
from datagenius_ai.core.events import ControlCenterBus
from datagenius_ai.core.security import (
    create_access_token,
    decode_access_token,
    has_permission,
    hash_password,
    redact_secrets,
    sanitize_cell_for_export,
    verify_password,
)
from datagenius_ai.engines.advisory import diagnose_business_problem
from datagenius_ai.engines.bi import build_dashboard_spec
from datagenius_ai.engines.cleaning import commit_cleaned_version, preview_cleaning_impact, rollback_dataset_version
from datagenius_ai.engines.compute import execute_duckdb_sql, query_grid_rows
from datagenius_ai.engines.eda import run_eda_suite
from datagenius_ai.engines.exports import generate_all_exports
from datagenius_ai.engines.ingestion import ingest_file
from datagenius_ai.engines.ml import forecast_time_series, train_and_evaluate_ml
from datagenius_ai.engines.quality import profile_data_quality
from datagenius_ai.engines.reporting import build_coordinated_reports
from datagenius_ai.engines.sandbox import execute_python_sandbox, validate_python_ast


@pytest.fixture()
def temp_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[MetadataStore, dict[str, str]]:
    monkeypatch.setattr(settings, "base_dir", tmp_path)
    monkeypatch.setattr(settings, "db_path", tmp_path / "test.db")
    monkeypatch.setattr(settings, "storage_dir", tmp_path / "storage")
    store = MetadataStore(tmp_path / "test.db")
    defaults = store.ensure_default_workspace()
    return store, defaults


def _make_sample_df(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2025-01-01", periods=n, freq="7D")
    cats = rng.choice(["Technology", "Furniture", "Office Supplies"], size=n)
    regs = rng.choice(["East", "West", "South", "Central"], size=n)
    sales = np.round(rng.uniform(80, 1200, size=n), 2)
    profit = np.where(cats == "Furniture", np.round(sales * -0.05, 2), np.round(sales * 0.22, 2))
    df = pd.DataFrame({
        "Order_ID": [f"ORD-{1000 + i}" for i in range(n)],
        "Order_Date": dates,
        "Category": cats,
        "Region": regs,
        "Sales": sales,
        "Profit": profit,
        "Quantity": rng.integers(1, 8, size=n),
    })
    # Inject quality issues (nulls + duplicates)
    df.loc[0:5, "Sales"] = np.nan
    df = pd.concat([df, df.iloc[0:5]], ignore_index=True)
    return df


def test_auth_and_security_controls() -> None:
    hashed = hash_password("StrongPass123!")
    assert verify_password("StrongPass123!", hashed)
    assert not verify_password("wrong", hashed)

    token = create_access_token("u1", "analyst@test.local", "analyst")
    decoded = decode_access_token(token)
    assert decoded is not None and decoded["sub"] == "u1"
    assert has_permission("owner", "approve")
    assert not has_permission("viewer", "clean")

    assert "[REDACTED_SECRET]" in redact_secrets("api_key=sk-1234567890abcdef123456")
    assert sanitize_cell_for_export("=CMD()") == "'=CMD()"
    assert sanitize_cell_for_export("normal") == "normal"


def test_universal_ingestion_multi_format(tmp_path: Path, temp_store: tuple[MetadataStore, dict[str, str]]) -> None:
    store, defaults = temp_store
    pid = defaults["project_id"]

    # CSV
    csv_file = tmp_path / "sales.csv"
    _make_sample_df(40).to_csv(csv_file, index=False)
    r_csv = ingest_file(store, pid, csv_file)
    assert r_csv["row_count"] == 45

    # JSON
    json_file = tmp_path / "records.json"
    json_file.write_text(json.dumps([{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]), encoding="utf-8")
    r_json = ingest_file(store, pid, json_file)
    assert r_json["row_count"] == 2

    # SQLite
    db_file = tmp_path / "mini.sqlite"
    conn = sqlite3.connect(db_file)
    pd.DataFrame({"id": [1, 2], "val": [10.0, 20.0]}).to_sql("metrics", conn, index=False)
    conn.close()
    r_db = ingest_file(store, pid, db_file)
    assert r_db["row_count"] == 2

    # Markdown document
    md_file = tmp_path / "notes.md"
    md_file.write_text("# Heading\nLine one insight\nLine two insight", encoding="utf-8")
    r_md = ingest_file(store, pid, md_file)
    assert r_md["row_count"] == 3


def test_quality_cleaning_approval_and_rollback(tmp_path: Path, temp_store: tuple[MetadataStore, dict[str, str]]) -> None:
    store, defaults = temp_store
    csv_file = tmp_path / "dirty.csv"
    _make_sample_df(60).to_csv(csv_file, index=False)
    ing = ingest_file(store, defaults["project_id"], csv_file)

    df_v1 = pd.read_parquet(ing["parquet_path"])
    q = profile_data_quality(df_v1)
    assert q["issue_count"] >= 2
    assert q["quality_score"] < 100.0

    actions = [{"operation": "deduplicate_exact", "columns": []}, {"operation": "median_imputation", "columns": ["Sales"]}]
    impact = preview_cleaning_impact(df_v1, actions)
    assert impact["requires_approval"] is True  # 5/65 > 5%

    cleaned = commit_cleaned_version(store, ing["dataset_id"], actions)
    assert cleaned["version_num"] == 2
    assert cleaned["quality_score"] > q["quality_score"]

    restored = rollback_dataset_version(store, ing["dataset_id"], ing["version_id"])
    assert restored["version_num"] == 1
    assert restored["sha256"] == ing["sha256"]


def test_duckdb_sql_and_python_sandbox(tmp_path: Path, temp_store: tuple[MetadataStore, dict[str, str]]) -> None:
    store, defaults = temp_store
    csv_file = tmp_path / "grid.csv"
    _make_sample_df(50).to_csv(csv_file, index=False)
    ing = ingest_file(store, defaults["project_id"], csv_file)

    page = query_grid_rows(ing["parquet_path"], offset=0, limit=10)
    assert len(page["rows"]) == 10
    assert page["total_rows"] == 55

    sql_res = execute_duckdb_sql(ing["parquet_path"], "SELECT Category, COUNT(*) AS cnt FROM dataset GROUP BY Category")
    assert sql_res["row_count"] >= 2

    with pytest.raises(ValueError):
        execute_duckdb_sql(ing["parquet_path"], "COPY dataset TO 'evil.csv'")

    with pytest.raises(ValueError):
        validate_python_ast("import os\nos.listdir('.')")

    py_res = execute_python_sandbox(ing["parquet_path"], "print(len(df))\nresult = df[['Category', 'Sales']].head(3)")
    assert py_res["ok"] is True
    assert py_res["table"] is not None


def test_eda_ml_bi_reports_and_verified_exports(tmp_path: Path, temp_store: tuple[MetadataStore, dict[str, str]]) -> None:
    store, defaults = temp_store
    csv_file = tmp_path / "biz.csv"
    _make_sample_df(90).to_csv(csv_file, index=False)
    ing = ingest_file(store, defaults["project_id"], csv_file)
    df = pd.read_parquet(ing["parquet_path"]).dropna().drop_duplicates()

    eda = run_eda_suite(df)
    assert eda["kpis"]["row_count"] == len(df)
    assert len(eda["hypothesis_tests"]) >= 1

    ml_res = train_and_evaluate_ml(df, target_col="Profit", model_output_path=tmp_path / "model.joblib")
    assert "Order_ID" in ml_res["excluded_leakage_columns"]
    assert ml_res["best_model"] in ("Ridge", "RandomForest", "XGBoost")
    assert (tmp_path / "model.joblib").exists()

    fc = forecast_time_series(df, "Order_Date", "Sales", horizon=4)
    assert fc["available"] is True and len(fc["forecast"]) == 4

    dash = build_dashboard_spec(df, nl_command="Sales greater than 200")
    assert len(dash["charts"]) >= 5
    assert dash["applied_filters"]

    quality = profile_data_quality(df)
    advisory = diagnose_business_problem("Why are margins negative in Furniture?", df, eda, quality, ml_res)
    assert "Furniture" in advisory["main_diagnosis"]
    assert len(advisory["prioritized_actions"]) >= 2

    reports = build_coordinated_reports("Test Project", "biz", 1, quality, eda, advisory, ml_res)
    assert reports["qa_consistency_passed"] is True

    exports = generate_all_exports(
        store,
        defaults["project_id"],
        "biz",
        ing["parquet_path"],
        csv_file,
        ing["schema"],
        eda,
        advisory,
        reports,
        ml_result=ml_res,
    )
    kinds = {e["kind"] for e in exports}
    assert {"csv", "parquet", "xlsx", "pdf", "pptx", "py", "sql", "ipynb", "pbids", "zip"}.issubset(kinds)
    zip_art = next(e for e in exports if e["kind"] == "zip")
    zip_row = store.fetch_one("SELECT file_path FROM artifacts WHERE id = ?", (zip_art["artifact_id"],))
    assert zip_row is not None
    with zipfile.ZipFile(zip_row["file_path"], "r") as zf:
        assert "report_a_executive.html" in zf.namelist()


def test_fastapi_endpoints_and_orchestrator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from datagenius_ai.api import main as api_main

    client = TestClient(api_main.app)
    r_health = client.get("/api/v1/health")
    assert r_health.status_code == 200
    assert r_health.json()["total_specialized_roles"] == 26

    r_boot = client.get("/api/v1/workspace/bootstrap")
    assert r_boot.status_code == 200
    boot = r_boot.json()
    assert len(boot["datasets"]) >= 1
    ds_id = boot["datasets"][0]["id"]

    r_sql = client.post("/api/v1/execute/sql", json={"dataset_id": ds_id, "sql": "SELECT COUNT(*) AS n FROM dataset"})
    assert r_sql.status_code == 200
    assert r_sql.json()["rows"][0]["n"] >= 1

    r_bi = client.post("/api/v1/dashboards/build", json={"dataset_id": ds_id})
    assert r_bi.status_code == 200
    assert len(r_bi.json()["charts"]) >= 3

    # Test full LangGraph orchestrator run synchronously through FastAPI background task
    r_run = client.post(
        "/api/v1/agents/runs",
        json={"project_id": boot["active_project_id"], "dataset_id": ds_id, "prompt": "Analyze data, run ML, and export full report"},
    )
    assert r_run.status_code == 200
    run_id = r_run.json()["run_id"]
    r_status = client.get(f"/api/v1/agents/runs/{run_id}")
    assert r_status.status_code == 200
    run_data = r_status.json()
    assert run_data["status"] == "completed"
    assert run_data["result"]["reports"]["qa_consistency_passed"] is True
    assert len(run_data["events"]) >= 4

    # Verify artifact download endpoint
    exports = run_data["result"]["exports"]
    assert len(exports) >= 8
    dl_res = client.get(exports[0]["download_url"])
    assert dl_res.status_code == 200
    assert len(dl_res.content) > 0

    # Verify Decision Intelligence plain-English solver & What-If simulator endpoints
    r_ask = client.post(
        "/api/v1/decision/ask",
        json={"dataset_id": ds_id, "question": "Why is profit dropping or what are top performers?"},
    )
    assert r_ask.status_code == 200
    assert len(r_ask.json()["plain_answer"]) > 10

    r_sim = client.post(
        "/api/v1/decision/simulate",
        json={"dataset_id": ds_id, "price_change_pct": 10.0, "volume_change_pct": 5.0, "cost_reduction_pct": 5.0},
    )
    assert r_sim.status_code == 200
    sim_data = r_sim.json()
    assert sim_data["simulated"]["revenue"] > sim_data["baseline"]["revenue"]
    assert sim_data["delta"]["profit_change"] > 0

    r_pulse = client.get(f"/api/v1/decision/pulse?dataset_id={ds_id}&project_id={boot['active_project_id']}")
    assert r_pulse.status_code == 200
    pulse_data = r_pulse.json()
    assert 0 <= pulse_data["pulse"]["health_score"] <= 100
    assert len(pulse_data["pulse"]["scenarios"]) == 3

    r_demo = client.post(f"/api/v1/datasets/demo/saas?project_id={boot['active_project_id']}")
    assert r_demo.status_code == 200
    assert r_demo.json()["row_count"] >= 200


def test_decision_intelligence_root_cause_and_what_if() -> None:
    from datagenius_ai.engines.decision_intel import (
        answer_plain_english_question,
        decompose_root_cause,
        simulate_what_if,
    )

    df = _make_sample_df(80).dropna().drop_duplicates()
    eda = run_eda_suite(df)
    quality = profile_data_quality(df)
    rc = decompose_root_cause(df, eda)
    assert rc["period_drivers"]["available"] is True
    assert rc["loss_leakage"]["available"] is True
    assert rc["loss_leakage"]["negative_records"] > 0
    assert rc["loss_leakage"]["recoverable_profit_potential"] > 0

    sim = simulate_what_if(df, eda, price_change_pct=10.0, cost_reduction_pct=10.0, target_segment="Furniture")
    assert sim["scope"] == "Furniture"
    assert sim["simulated"]["profit"] > sim["baseline"]["profit"]

    ans = answer_plain_english_question(df, eda, quality, rc, "Compare Furniture vs Technology")
    assert "Furniture" in ans["plain_answer"] and "Technology" in ans["plain_answer"]
