"""FastAPI control plane for DataGenius AI – The Autonomous Intelligence Workspace."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .agents.orchestrator import event_bus, execute_autonomous_workflow, resume_after_approval
from .config import DESTRUCTIVE_ROW_DROP_PCT, FRONTEND_DIR, MAX_UPLOAD_BYTES, SANDBOX_TIMEOUT_SECONDS
from .db import MetadataStore
from .engines.analytics import build_dashboard_bundle, run_eda_and_stats, run_ml_benchmark
from .engines.cleaning import apply_cleaning_action
from .engines.ingestion import ingest_bytes, query_grid_rows
from .engines.quality import analyze_data_quality
from .engines.reporting import build_verified_export, generate_two_level_reports
from .engines.sandbox import execute_python, execute_sql

app = FastAPI(
    title="DataGenius AI",
    description="Autonomous Hybrid Multi-Agent Data Intelligence & Business Problem-Solving Platform",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

store = MetadataStore()


class ProjectCreate(BaseModel):
    name: str
    domain: str = "General Business"
    problem_statement: str = ""


class CleanRequest(BaseModel):
    action_type: str
    columns: list[str] = []
    force_approved: bool = False


class SqlRequest(BaseModel):
    dataset_id: str
    sql: str


class PythonRequest(BaseModel):
    dataset_id: str
    code: str


class RunRequest(BaseModel):
    project_id: str
    dataset_id: str
    prompt: str


class ApprovalDecision(BaseModel):
    decision: str  # "approved" or "rejected"


class ExportRequest(BaseModel):
    kind: str
    run_id: str | None = None
    sql_history: list[str] = []
    python_history: list[str] = []


@app.get("/api/v1/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "platform": "DataGenius AI",
        "phase": "Phase 2 Foundation + Ingestion + Live Control Center",
        "engines": ["DuckDB", "PyArrow Parquet", "Pandas", "Scikit-learn"],
        "limits": {
            "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
            "sandbox_timeout_sec": SANDBOX_TIMEOUT_SECONDS,
            "destructive_approval_threshold_pct": DESTRUCTIVE_ROW_DROP_PCT,
        },
    }


@app.get("/api/v1/projects")
def list_projects() -> list[dict[str, Any]]:
    return store.list_projects()


@app.post("/api/v1/projects")
def create_project(req: ProjectCreate) -> dict[str, Any]:
    return store.create_project(req.name, req.domain, req.problem_statement)


@app.post("/api/v1/datasets/upload")
async def upload_dataset(
    project_id: str = Form("default-project"),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB local MVP limit.")
    try:
        ingested = ingest_bytes(file.filename or "dataset.csv", content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    quality = analyze_data_quality(ingested["df"])
    ds = store.create_dataset_with_v0(
        project_id=project_id,
        name=ingested["name"],
        source_type="uploaded_file",
        original_ext=ingested["original_ext"],
        parquet_path=ingested["parquet_path"],
        row_count=ingested["row_count"],
        col_count=ingested["col_count"],
        schema=ingested["schema"],
        quality_score=quality["quality_score"],
        sha256=ingested["sha256"],
    )
    return {"dataset": ds, "quality": quality, "ingest_meta": ingested["meta"]}


@app.post("/api/v1/datasets/load-demo")
def load_demo_dataset(project_id: str = Query("default-project")) -> dict[str, Any]:
    sample_csv = Path(__file__).resolve().parent.parent.parent / "sample_data.csv"
    if sample_csv.exists():
        content = sample_csv.read_bytes()
        name = "sample_data_demo.csv"
    else:
        demo_df = pd.DataFrame(
            {
                "Order_ID": [f"ORD-{100+i}" for i in range(60)],
                "Order_Date": pd.date_range("2025-01-01", periods=60, freq="7D").astype(str),
                "Category": ["Technology", "Furniture", "Office Supplies"] * 20,
                "Region": ["North", "South", "East", "West"] * 15,
                "Sales": [round(120 + (i * 17) % 450, 2) for i in range(60)],
                "Profit": [round(-20 + (i * 13) % 140, 2) for i in range(60)],
                "Quantity": [1 + i % 6 for i in range(60)],
            }
        )
        # Inject realistic nulls & 1 duplicate so Quality Studio has actionable findings
        demo_df.loc[4, "Profit"] = None
        demo_df.loc[11, "Region"] = None
        demo_df = pd.concat([demo_df, demo_df.iloc[[0]]], ignore_index=True)
        content = demo_df.to_csv(index=False).encode("utf-8")
        name = "demo_synthetic_business.csv"

    ingested = ingest_bytes(name, content)
    quality = analyze_data_quality(ingested["df"])
    ds = store.create_dataset_with_v0(
        project_id=project_id,
        name=ingested["name"],
        source_type="demo_synthetic",
        original_ext=".csv",
        parquet_path=ingested["parquet_path"],
        row_count=ingested["row_count"],
        col_count=ingested["col_count"],
        schema=ingested["schema"],
        quality_score=quality["quality_score"],
        sha256=ingested["sha256"],
    )
    return {"dataset": ds, "quality": quality, "ingest_meta": ingested["meta"]}


@app.get("/api/v1/datasets/{project_id}")
def list_datasets(project_id: str) -> list[dict[str, Any]]:
    return store.list_datasets(project_id)


@app.get("/api/v1/datasets/detail/{dataset_id}")
def get_dataset(dataset_id: str) -> dict[str, Any]:
    try:
        return store.get_dataset(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v1/datasets/{dataset_id}/rows")
def get_dataset_rows(
    dataset_id: str,
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=500),
    sort_col: str | None = None,
    sort_dir: str = "asc",
    search: str = "",
) -> dict[str, Any]:
    try:
        ds = store.get_dataset(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return query_grid_rows(ds["current_version"]["parquet_path"], offset, limit, sort_col, sort_dir, search)


@app.get("/api/v1/datasets/{dataset_id}/quality")
def get_dataset_quality(dataset_id: str) -> dict[str, Any]:
    ds = store.get_dataset(dataset_id)
    df = pd.read_parquet(ds["current_version"]["parquet_path"])
    return analyze_data_quality(df)


@app.post("/api/v1/datasets/{dataset_id}/clean")
def clean_dataset(dataset_id: str, req: CleanRequest) -> dict[str, Any]:
    ds = store.get_dataset(dataset_id)
    ver = ds["current_version"]
    df = pd.read_parquet(ver["parquet_path"])
    quality = analyze_data_quality(df)

    # Enforce approval gate for destructive operations unless explicitly approved
    if req.action_type in {"drop_missing_rows", "drop_duplicates", "drop_constant_columns"} and not req.force_approved:
        matching = next(
            (i for i in quality["issues"] if any(s["action_type"] == req.action_type for s in i["recommended_solutions"])),
            None,
        )
        if matching and matching.get("requires_approval"):
            run = store.create_run(ds["project_id"], dataset_id, f"Manual clean: {req.action_type}")
            approval = store.create_approval(
                run_id=run["id"],
                dataset_id=dataset_id,
                action_type=req.action_type,
                summary=f"Confirm '{req.action_type}' affecting {matching['affected_pct']}% of rows?",
                affected_rows_pct=matching["affected_pct"],
                trade_offs={"impact": matching["impact"], "columns": matching["columns"]},
                params={"columns": req.columns or matching["columns"]},
            )
            store.update_run(run["id"], status="waiting_approval", active_agent="Security & Governance", progress_pct=50)
            return {"status": "approval_required", "approval": approval}

    try:
        cleaned = apply_cleaning_action(ver["parquet_path"], req.action_type, req.columns)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    updated_ds = store.add_dataset_version(
        dataset_id=dataset_id,
        parent_version_id=ver["id"],
        parquet_path=cleaned["parquet_path"],
        row_count=cleaned["row_count"],
        col_count=cleaned["col_count"],
        schema=cleaned["schema"],
        quality_score=cleaned["quality_score"],
        transform_summary=cleaned["transform_summary"],
        sha256=cleaned["sha256"],
    )
    return {"status": "applied", "dataset": updated_ds, "quality": cleaned["quality"]}


@app.post("/api/v1/datasets/{dataset_id}/rollback/{version_id}")
def rollback_dataset(dataset_id: str, version_id: str) -> dict[str, Any]:
    try:
        ds = store.set_current_version(dataset_id, version_id)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    df = pd.read_parquet(ds["current_version"]["parquet_path"])
    return {"dataset": ds, "quality": analyze_data_quality(df)}


@app.get("/api/v1/datasets/{dataset_id}/dashboard")
def get_dashboard(
    dataset_id: str,
    category: str | None = None,
    region: str | None = None,
) -> dict[str, Any]:
    ds = store.get_dataset(dataset_id)
    df = pd.read_parquet(ds["current_version"]["parquet_path"])
    base = build_dashboard_bundle(df)
    aligned = base["aligned_columns"]

    filtered = df
    if category and aligned.get("category") and category != "ALL":
        filtered = filtered[filtered[aligned["category"]].astype(str) == category]
    if region and aligned.get("region") and region != "ALL":
        filtered = filtered[filtered[aligned["region"]].astype(str) == region]

    bundle = build_dashboard_bundle(filtered) if not filtered.empty else {**base, "kpis": [], "charts": []}
    bundle["filter_options"] = base["filter_options"]
    return bundle


@app.post("/api/v1/execute/sql")
def run_sql(req: SqlRequest) -> dict[str, Any]:
    ds = store.get_dataset(req.dataset_id)
    try:
        return execute_sql(ds["current_version"]["parquet_path"], req.sql)
    except (ValueError, PermissionError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"SQL Error: {exc}") from exc


@app.post("/api/v1/execute/python")
def run_python(req: PythonRequest) -> dict[str, Any]:
    ds = store.get_dataset(req.dataset_id)
    try:
        return execute_python(ds["current_version"]["parquet_path"], req.code)
    except (ValueError, PermissionError, TimeoutError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/runs")
async def start_run(req: RunRequest) -> dict[str, Any]:
    projects = {p["id"]: p for p in store.list_projects()}
    project = projects.get(req.project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        dataset = store.get_dataset(req.dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    run = store.create_run(req.project_id, req.dataset_id, req.prompt)
    asyncio.create_task(execute_autonomous_workflow(store, run["id"], project, dataset, req.prompt))
    return run


@app.get("/api/v1/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    try:
        run = store.get_run(run_id)
        run["events"] = store.list_events(run_id)
        return run
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v1/runs/{run_id}/stream")
async def stream_run(run_id: str) -> StreamingResponse:
    async def event_generator():
        q = event_bus.subscribe(run_id)
        try:
            last_id = 0
            for evt in store.list_events(run_id, after_id=0):
                last_id = max(last_id, evt["id"])
                yield f"data: {json.dumps(evt)}\n\n"

            while True:
                run = store.get_run(run_id)
                if run["status"] in {"completed", "failed", "cancelled", "waiting_approval"} and q.empty():
                    yield f"event: run_status\ndata: {json.dumps({'status': run['status'], 'progress_pct': run['progress_pct']})}\n\n"
                    break
                try:
                    evt = await asyncio.wait_for(q.get(), timeout=1.0)
                    if evt["id"] > last_id:
                        last_id = evt["id"]
                        yield f"data: {json.dumps(evt)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        finally:
            event_bus.unsubscribe(run_id, q)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/api/v1/approvals")
def list_approvals(project_id: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
    return store.list_approvals(project_id, status)


@app.post("/api/v1/approvals/{approval_id}/decide")
async def decide_approval(approval_id: str, req: ApprovalDecision) -> dict[str, Any]:
    if req.decision not in {"approved", "rejected"}:
        raise HTTPException(status_code=400, detail="Decision must be 'approved' or 'rejected'")
    return await resume_after_approval(store, approval_id, req.decision)


@app.post("/api/v1/exports/{dataset_id}")
def create_export(dataset_id: str, req: ExportRequest) -> dict[str, Any]:
    ds = store.get_dataset(dataset_id)
    ver = ds["current_version"]
    projects = {p["id"]: p for p in store.list_projects()}
    project = projects.get(ds["project_id"], {"id": ds["project_id"], "name": "DataGenius AI", "problem_statement": ""})

    report_a, report_b = "", ""
    if req.kind in {"report_a", "report_b", "zip"}:
        df = pd.read_parquet(ver["parquet_path"])
        quality = analyze_data_quality(df)
        eda = run_eda_and_stats(df)
        ml = run_ml_benchmark(df)
        dash = build_dashboard_bundle(df)
        report_a, report_b = generate_two_level_reports(
            project_name=project["name"],
            dataset_name=ds["name"],
            version_num=ver["version_num"],
            problem_statement=project.get("problem_statement", ""),
            quality=quality,
            eda=eda,
            ml=ml,
            dashboard=dash,
        )

    export_meta = build_verified_export(
        parquet_path=ver["parquet_path"],
        dataset_name=ds["name"],
        version_num=ver["version_num"],
        kind=req.kind,
        report_a_html=report_a,
        report_b_html=report_b,
        sql_history=req.sql_history,
        python_history=req.python_history,
    )
    return store.register_artifact(
        project_id=ds["project_id"],
        run_id=req.run_id,
        kind=export_meta["kind"],
        filename=export_meta["filename"],
        file_path=export_meta["file_path"],
        file_size_bytes=export_meta["file_size_bytes"],
        sha256=export_meta["sha256"],
        verified=export_meta["verified"],
    )


@app.get("/api/v1/exports/{project_id}")
def list_exports(project_id: str) -> list[dict[str, Any]]:
    return store.list_artifacts(project_id)


@app.get("/api/v1/exports/download/{artifact_id}")
def download_export(artifact_id: str) -> FileResponse:
    art = store.get_artifact(artifact_id)
    path = Path(art["file_path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Export file missing on disk")
    return FileResponse(path=str(path), filename=art["filename"], media_type="application/octet-stream")


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
