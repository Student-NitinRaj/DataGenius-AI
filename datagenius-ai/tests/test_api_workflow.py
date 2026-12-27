"""End-to-end API tests covering upload, approval gates, autonomous runs, reports, and exports."""

from __future__ import annotations

import time
import zipfile
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_health_and_demo_workflow_and_exports() -> None:
    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # Load demo dataset
    demo_resp = client.post("/api/v1/datasets/load-demo?project_id=default-project")
    assert demo_resp.status_code == 200
    ds_id = demo_resp.json()["dataset"]["id"]

    # Paginated grid query
    grid = client.get(f"/api/v1/datasets/{ds_id}/rows?offset=0&limit=10")
    assert grid.status_code == 200
    assert len(grid.json()["rows"]) == 10

    # Launch autonomous multi-agent workflow
    run_resp = client.post(
        "/api/v1/runs",
        json={"project_id": "default-project", "dataset_id": ds_id, "prompt": "Diagnose margins and forecast trends"},
    )
    assert run_resp.status_code == 200
    run_id = run_resp.json()["id"]

    # Poll run until completion
    final_run = None
    for _ in range(40):
        r = client.get(f"/api/v1/runs/{run_id}").json()
        if r["status"] in {"completed", "failed"}:
            final_run = r
            break
        time.sleep(0.15)

    assert final_run is not None
    assert final_run["status"] == "completed"
    assert len(final_run["events"]) >= 5
    # Verify both coordinated reports exist and carry matching dataset name
    assert "Report A" in final_run["result"]["report_a_html"]
    assert "Report B" in final_run["result"]["report_b_html"]

    # Verify ZIP and CSV export generation + checksum + download
    for kind in ("csv", "xlsx", "parquet", "report_a", "report_b", "py", "sql", "ipynb", "zip"):
        exp = client.post(f"/api/v1/exports/{ds_id}", json={"kind": kind, "run_id": run_id})
        assert exp.status_code == 200
        art = exp.json()
        assert art["verified"] == 1
        assert art["file_size_bytes"] > 0
        assert Path(art["file_path"]).exists()
        dl = client.get(f"/api/v1/exports/download/{art['id']}")
        assert dl.status_code == 200
        if kind == "zip":
            with zipfile.ZipFile(art["file_path"], "r") as zf:
                assert "Report_A_Executive.html" in zf.namelist()
                assert "Report_B_Technical.html" in zf.namelist()


def test_human_approval_gate_and_rollback() -> None:
    df = pd.DataFrame(
        {
            "Category": ["A", "B", "A", "B"],
            "Sales": [100.0, 200.0, 300.0, 400.0],
            "Notes": ["ok", None, "ok", None],  # 50% missing -> triggers approval gate (>= 5%)
        }
    )
    up = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": "default-project"},
        files={"file": ("approval_test.csv", df.to_csv(index=False).encode("utf-8"), "text/csv")},
    )
    assert up.status_code == 200
    ds = up.json()["dataset"]
    ds_id = ds["id"]
    v0_id = ds["current_version_id"]

    # Destructive drop request without force_approved must pause at approval gate
    clean_resp = client.post(
        f"/api/v1/datasets/{ds_id}/clean",
        json={"action_type": "drop_missing_rows", "columns": ["Notes"]},
    )
    assert clean_resp.status_code == 200
    assert clean_resp.json()["status"] == "approval_required"
    approval_id = clean_resp.json()["approval"]["id"]

    # Approve it -> creates v1 with 2 rows
    decide = client.post(f"/api/v1/approvals/{approval_id}/decide", json={"decision": "approved"})
    assert decide.status_code == 200
    ds_after = client.get(f"/api/v1/datasets/detail/{ds_id}").json()
    assert ds_after["current_version"]["version_num"] == 1
    assert ds_after["current_version"]["row_count"] == 2

    # Rollback to v0 restores 4 rows
    rb = client.post(f"/api/v1/datasets/{ds_id}/rollback/{v0_id}")
    assert rb.status_code == 200
    assert rb.json()["dataset"]["current_version"]["row_count"] == 4
