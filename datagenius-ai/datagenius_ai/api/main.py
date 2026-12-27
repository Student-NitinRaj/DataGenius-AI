"""FastAPI Control Plane & Real-Time SSE API for DataGenius AI."""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from ..agents.orchestrator import AGENT_ROLE_CATALOG, DataGeniusOrchestrator
from ..core.config import ensure_directories, settings
from ..core.database import MetadataStore, new_id, utc_now
from ..core.events import ControlCenterBus
from ..core.security import create_access_token, hash_password, verify_password
from ..engines.advisory import diagnose_business_problem
from ..engines.bi import build_dashboard_spec
from ..engines.cleaning import commit_cleaned_version, preview_cleaning_impact, rollback_dataset_version
from ..engines.compute import execute_duckdb_sql, query_grid_rows
from ..engines.decision_intel import (
    answer_plain_english_question,
    build_business_health_pulse,
    decompose_root_cause,
    simulate_what_if,
)
from ..engines.eda import run_eda_suite
from ..engines.exports import generate_all_exports
from ..engines.ingestion import ingest_file
from ..engines.ml import forecast_time_series, train_and_evaluate_ml
from ..engines.quality import profile_data_quality
from ..engines.reporting import build_coordinated_reports
from ..engines.research import audit_public_website, fetch_public_market_context
from ..engines.sandbox import execute_python_sandbox

ensure_directories()
store = MetadataStore()
defaults = store.ensure_default_workspace()
bus = ControlCenterBus(store)
orchestrator = DataGeniusOrchestrator(store, bus)

app = FastAPI(title=settings.app_name, version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

WEB_DIR = Path(__file__).resolve().parents[1] / "web"


def _generate_demo_csv(kind: str, dest_path: Path) -> str:
    """Create rich domain-specific demo datasets so founders can explore real business diagnostics immediately."""
    import numpy as np

    rng = np.random.default_rng(42)
    if kind == "saas":
        n = 240
        dates = pd.date_range("2025-01-01", periods=n, freq="2D")
        plans = rng.choice(["Starter", "Growth", "Enterprise"], size=n, p=[0.45, 0.35, 0.20])
        regions = rng.choice(["North America", "Europe", "APAC", "LATAM"], size=n)
        price_map = {"Starter": 49.0, "Growth": 199.0, "Enterprise": 899.0}
        sales = np.array([round(price_map[p] * rng.uniform(0.85, 1.25), 2) for p in plans])
        # Starter tier has high support/CAC drag -> negative margins on some accounts
        profit = np.where(plans == "Starter", np.round(sales * rng.uniform(-0.35, 0.15, size=n), 2), np.round(sales * rng.uniform(0.28, 0.62, size=n), 2))
        df = pd.DataFrame({
            "Account_ID": [f"ACC-{2000+i}" for i in range(n)],
            "Signup_Date": dates,
            "Category": plans,
            "Region": regions,
            "Sales": sales,
            "Profit": profit,
            "Quantity": rng.integers(1, 15, size=n),
        })
        df.loc[3:7, "Sales"] = np.nan
        df = pd.concat([df, df.iloc[0:4]], ignore_index=True)
        df.to_csv(dest_path, index=False)
        return "SaaS_Subscription_Growth_Demo"

    # Default 'commerce': Retail & E-Commerce P&L with visible discount/margin leaks
    n = 240
    dates = pd.date_range("2025-01-01", periods=n, freq="2D")
    cats = rng.choice(["Technology", "Furniture", "Office Supplies"], size=n, p=[0.35, 0.35, 0.30])
    regs = rng.choice(["East", "West", "Central", "South"], size=n)
    base = {"Technology": 340.0, "Furniture": 280.0, "Office Supplies": 75.0}
    qty = rng.integers(1, 7, size=n)
    disc = np.where(cats == "Furniture", rng.choice([0.1, 0.25, 0.45], size=n), rng.choice([0.0, 0.05, 0.15], size=n))
    sales = np.array([round(base[c] * q * (1 - d) + rng.uniform(5, 45), 2) for c, q, d in zip(cats, qty, disc)])
    profit = np.where(
        (cats == "Furniture") & (disc >= 0.25),
        np.round(-sales * rng.uniform(0.08, 0.22, size=n), 2),
        np.round(sales * rng.uniform(0.14, 0.34, size=n), 2),
    )
    df = pd.DataFrame({
        "Order_ID": [f"ORD-{5000+i}" for i in range(n)],
        "Order_Date": dates,
        "Category": cats,
        "Region": regs,
        "Sales": sales,
        "Profit": profit,
        "Quantity": qty,
        "Discount": disc,
    })
    df.loc[4:9, "Sales"] = np.nan
    df = pd.concat([df, df.iloc[0:4]], ignore_index=True)
    df.to_csv(dest_path, index=False)
    return "Retail_Commerce_PnL_Demo"


def _seed_sample_dataset_if_empty() -> None:
    """Auto-load rich Commerce P&L demo dataset if no dataset exists yet so first visit shines immediately."""
    existing = store.fetch_one("SELECT id FROM datasets WHERE project_id = ? LIMIT 1", (defaults["project_id"],))
    if existing:
        return
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        tmp_path = Path(tmp.name)
    try:
        ds_name = _generate_demo_csv("commerce", tmp_path)
        ingest_file(store, defaults["project_id"], tmp_path, dataset_name=ds_name, source_type="demo_seed")
    finally:
        tmp_path.unlink(missing_ok=True)


_seed_sample_dataset_if_empty()


# ------------------ Pydantic Schemas ------------------
class LoginReq(BaseModel):
    email: str
    password: str


class ProjectReq(BaseModel):
    name: str
    domain: str = "business_analytics"
    problem_statement: str = ""


class CleanReq(BaseModel):
    actions: list[dict[str, Any]]
    approved: bool = False


class SqlReq(BaseModel):
    dataset_id: str | None = None
    sql: str


class PythonReq(BaseModel):
    dataset_id: str | None = None
    code: str


class AgentRunReq(BaseModel):
    project_id: str = Field(default="")
    dataset_id: str | None = None
    prompt: str


class ApprovalDecisionReq(BaseModel):
    decision: str  # approved | rejected


class DashboardFilterReq(BaseModel):
    dataset_id: str | None = None
    category_filter: list[str] | None = None
    region_filter: list[str] | None = None
    nl_command: str | None = None


class MLTrainReq(BaseModel):
    dataset_id: str | None = None
    target_col: str | None = None
    task_type: str = "auto"


class ScheduleReq(BaseModel):
    project_id: str
    name: str
    cron_expr: str
    task_type: str = "refresh_dashboard"


class AskReq(BaseModel):
    dataset_id: str | None = None
    question: str


class SimulateReq(BaseModel):
    dataset_id: str | None = None
    price_change_pct: float = 0.0
    volume_change_pct: float = 0.0
    cost_reduction_pct: float = 0.0
    target_segment: str | None = None


class WebsiteAuditReq(BaseModel):
    url: str


class MarketResearchReq(BaseModel):
    project_id: str = ""
    topic: str


# ------------------ Helper ------------------
def _get_dataset_version(project_id: str, dataset_id: str | None = None) -> dict[str, Any]:
    if dataset_id:
        row = store.fetch_one(
            """SELECT d.id AS dataset_id, d.name, d.project_id, dv.*
               FROM datasets d JOIN dataset_versions dv ON d.current_version_id = dv.id
               WHERE d.id = ?""",
            (dataset_id,),
        )
    else:
        row = store.fetch_one(
            """SELECT d.id AS dataset_id, d.name, d.project_id, dv.*
               FROM datasets d JOIN dataset_versions dv ON d.current_version_id = dv.id
               WHERE d.project_id = ? ORDER BY d.created_at DESC LIMIT 1""",
            (project_id,),
        )
    if not row:
        raise HTTPException(status_code=404, detail="No active dataset found for project.")
    row["schema"] = json.loads(row["schema_json"])
    return row


# ------------------ Routes ------------------
@app.get("/", response_class=HTMLResponse)
def serve_workspace() -> HTMLResponse:
    index_file = WEB_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>DataGenius AI Backend Running</h1><p>UI pending.</p>")
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/v1/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "app": settings.app_name,
        "default_project_id": defaults["project_id"],
        "agent_subgraphs": len(AGENT_ROLE_CATALOG),
        "total_specialized_roles": sum(len(v) for v in AGENT_ROLE_CATALOG.values()),
    }


@app.post("/api/v1/auth/login")
def login(req: LoginReq) -> dict[str, Any]:
    user = store.fetch_one("SELECT * FROM users WHERE email = ?", (req.email,))
    if not user or not verify_password(req.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid credentials.")
    member = store.fetch_one("SELECT role FROM workspace_members WHERE user_id = ? LIMIT 1", (user["id"],))
    role = member["role"] if member else "analyst"
    token = create_access_token(user["id"], user["email"], role)
    return {"access_token": token, "token_type": "bearer", "role": role, "full_name": user["full_name"]}


@app.get("/api/v1/workspace/bootstrap")
def bootstrap_workspace() -> dict[str, Any]:
    projects = store.fetch_all("SELECT * FROM projects ORDER BY created_at DESC")
    active_proj = projects[0]["id"] if projects else defaults["project_id"]
    datasets = store.fetch_all(
        """SELECT d.*, dv.version_num, dv.row_count, dv.col_count, dv.quality_score
           FROM datasets d JOIN dataset_versions dv ON d.current_version_id = dv.id
           WHERE d.project_id = ? ORDER BY d.created_at DESC""",
        (active_proj,),
    )
    runs = store.fetch_all("SELECT * FROM workflow_runs WHERE project_id = ? ORDER BY started_at DESC LIMIT 15", (active_proj,))
    approvals = store.fetch_all("SELECT * FROM approval_requests WHERE project_id = ? AND status = 'pending'", (active_proj,))
    artifacts = store.fetch_all("SELECT * FROM artifacts WHERE project_id = ? ORDER BY created_at DESC LIMIT 30", (active_proj,))
    return {
        "projects": projects,
        "active_project_id": active_proj,
        "datasets": datasets,
        "runs": runs,
        "pending_approvals": approvals,
        "artifacts": artifacts,
        "agent_catalog": AGENT_ROLE_CATALOG,
    }


@app.post("/api/v1/projects")
def create_project(req: ProjectReq) -> dict[str, Any]:
    pid = new_id()
    now = utc_now()
    store.execute(
        "INSERT INTO projects (id, workspace_id, name, domain, problem_statement, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (pid, defaults["workspace_id"], req.name, req.domain, req.problem_statement, now),
    )
    return {"id": pid, "name": req.name, "domain": req.domain, "problem_statement": req.problem_statement}


@app.post("/api/v1/datasets/upload")
async def upload_dataset(
    project_id: str = Form(default=""),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    pid = project_id or defaults["project_id"]
    suffix = Path(file.filename or "upload.csv").suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)
    try:
        res = ingest_file(store, pid, tmp_path, dataset_name=Path(file.filename or "dataset").stem, source_type="upload")
        return res
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)


@app.get("/api/v1/datasets/{dataset_id}/rows")
def get_grid_rows(
    dataset_id: str,
    offset: int = 0,
    limit: int = 100,
    sort_col: str | None = None,
    sort_dir: str = "asc",
    search: str | None = None,
) -> dict[str, Any]:
    ver = _get_dataset_version(defaults["project_id"], dataset_id)
    return query_grid_rows(ver["parquet_path"], offset=offset, limit=limit, sort_col=sort_col, sort_dir=sort_dir, search=search)


@app.get("/api/v1/datasets/{dataset_id}/versions")
def list_dataset_versions(dataset_id: str) -> list[dict[str, Any]]:
    return store.fetch_all(
        "SELECT id, version_num, row_count, col_count, quality_score, transform_spec_json, sha256, created_at FROM dataset_versions WHERE dataset_id = ? ORDER BY version_num DESC",
        (dataset_id,),
    )


@app.post("/api/v1/datasets/{dataset_id}/rollback/{version_id}")
def rollback_version(dataset_id: str, version_id: str) -> dict[str, Any]:
    try:
        return rollback_dataset_version(store, dataset_id, version_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v1/quality/{dataset_id}")
def quality_scan(dataset_id: str) -> dict[str, Any]:
    ver = _get_dataset_version(defaults["project_id"], dataset_id)
    df = pd.read_parquet(ver["parquet_path"])
    return profile_data_quality(df)


@app.post("/api/v1/quality/{dataset_id}/clean")
def clean_dataset(dataset_id: str, req: CleanReq) -> dict[str, Any]:
    ver = _get_dataset_version(defaults["project_id"], dataset_id)
    df = pd.read_parquet(ver["parquet_path"])
    impact = preview_cleaning_impact(df, req.actions)
    if impact["requires_approval"] and not req.approved:
        return {"status": "approval_required", "impact": impact}
    res = commit_cleaned_version(store, dataset_id, req.actions)
    return {"status": "applied", "impact": impact, "result": res}


@app.post("/api/v1/execute/sql")
def run_sql(req: SqlReq) -> dict[str, Any]:
    ver = _get_dataset_version(defaults["project_id"], req.dataset_id)
    try:
        return execute_duckdb_sql(ver["parquet_path"], req.sql)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/execute/python")
def run_python(req: PythonReq) -> dict[str, Any]:
    ver = _get_dataset_version(defaults["project_id"], req.dataset_id)
    try:
        return execute_python_sandbox(ver["parquet_path"], req.code)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/eda/{dataset_id}")
def run_eda(dataset_id: str) -> dict[str, Any]:
    ver = _get_dataset_version(defaults["project_id"], dataset_id)
    df = pd.read_parquet(ver["parquet_path"])
    return run_eda_suite(df)


@app.post("/api/v1/ml/train")
def train_ml(req: MLTrainReq) -> dict[str, Any]:
    ver = _get_dataset_version(defaults["project_id"], req.dataset_id)
    df = pd.read_parquet(ver["parquet_path"])
    model_path = settings.storage_dir / ver["project_id"] / "models" / f"model_v{ver['version_num']}.joblib"
    try:
        res = train_and_evaluate_ml(df, target_col=req.target_col, task_type=req.task_type, model_output_path=model_path)
        eda = run_eda_suite(df)
        if eda["roles"]["date"] and eda["roles"]["sales"]:
            res["forecast"] = forecast_time_series(df, eda["roles"]["date"], eda["roles"]["sales"])
        return res
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/dashboards/build")
def build_dashboard(req: DashboardFilterReq) -> dict[str, Any]:
    ver = _get_dataset_version(defaults["project_id"], req.dataset_id)
    df = pd.read_parquet(ver["parquet_path"])
    return build_dashboard_spec(
        df,
        title=f"{ver['name']} — Interactive BI",
        category_filter=req.category_filter,
        region_filter=req.region_filter,
        nl_command=req.nl_command,
    )


@app.post("/api/v1/reports/generate")
def generate_reports(project_id: str = "", dataset_id: str | None = None, problem: str = "") -> dict[str, Any]:
    pid = project_id or defaults["project_id"]
    ver = _get_dataset_version(pid, dataset_id)
    df = pd.read_parquet(ver["parquet_path"])
    quality = profile_data_quality(df)
    eda = run_eda_suite(df)
    advisory = diagnose_business_problem(problem or "Comprehensive business diagnosis", df, eda, quality)
    proj = store.fetch_one("SELECT name FROM projects WHERE id = ?", (pid,))
    reports = build_coordinated_reports(
        proj["name"] if proj else "DataGenius Project",
        ver["name"],
        ver["version_num"],
        quality,
        eda,
        advisory,
    )
    exports = generate_all_exports(
        store,
        pid,
        ver["name"],
        ver["parquet_path"],
        ver["raw_path"],
        ver["schema"],
        eda,
        advisory,
        reports,
    )
    return {"advisory": advisory, "reports": reports, "exports": exports}


@app.post("/api/v1/agents/runs")
def start_agent_run(req: AgentRunReq, background_tasks: BackgroundTasks) -> dict[str, Any]:
    pid = req.project_id or defaults["project_id"]
    run_id = new_id()
    now = utc_now()
    store.execute(
        """INSERT INTO workflow_runs (id, project_id, thread_id, prompt, status, active_agent, progress_pct, started_at)
           VALUES (?, ?, ?, ?, 'running', 'Master Orchestrator Agent', 5, ?)""",
        (run_id, pid, run_id, req.prompt, now),
    )
    bus.emit(run_id, "Master Orchestrator Agent", "Running", "status", "Workflow initialized.", {"prompt": req.prompt}, progress_pct=5)
    background_tasks.add_task(orchestrator.execute_run, run_id, pid, req.prompt, req.dataset_id)
    return {"run_id": run_id, "status": "running"}


@app.get("/api/v1/agents/runs/{run_id}")
def get_agent_run(run_id: str) -> dict[str, Any]:
    run = store.fetch_one("SELECT * FROM workflow_runs WHERE id = ?", (run_id,))
    if not run:
        raise HTTPException(status_code=404, detail="Workflow run not found.")
    run["result"] = json.loads(run.pop("result_json", "{}"))
    run["events"] = bus.get_run_events(run_id)
    return run


@app.get("/api/v1/agents/runs/{run_id}/stream")
async def stream_agent_run(run_id: str) -> StreamingResponse:
    return StreamingResponse(bus.subscribe(run_id), media_type="text/event-stream")


@app.post("/api/v1/approvals/{approval_id}/decide")
def decide_approval(approval_id: str, req: ApprovalDecisionReq, background_tasks: BackgroundTasks) -> dict[str, Any]:
    row = store.fetch_one("SELECT * FROM approval_requests WHERE id = ?", (approval_id,))
    if not row:
        raise HTTPException(status_code=404, detail="Approval request not found.")
    decision = req.decision.lower()
    if decision not in ("approved", "rejected"):
        raise HTTPException(status_code=400, detail="Decision must be 'approved' or 'rejected'.")

    store.execute(
        "UPDATE approval_requests SET status = ?, decided_by = ?, decided_at = ? WHERE id = ?",
        (decision, defaults["user_id"], utc_now(), approval_id),
    )
    run = store.fetch_one("SELECT * FROM workflow_runs WHERE id = ?", (row["run_id"],))
    if decision == "rejected":
        bus.emit(row["run_id"], "Security and Governance Agent", "Cancelled", "status", "User rejected proposed destructive transformation.", {}, progress_pct=100)
        return {"status": "rejected"}

    bus.emit(row["run_id"], "Security and Governance Agent", "Running", "status", "Approval granted. Resuming workflow...", {}, progress_pct=32)
    background_tasks.add_task(
        orchestrator.execute_run,
        row["run_id"],
        row["project_id"],
        run["prompt"] if run else "Analyze and clean dataset",
        row["dataset_id"],
        "approved",
    )
    return {"status": "approved", "resumed_run_id": row["run_id"]}


@app.post("/api/v1/agents/runs/{run_id}/cancel")
def cancel_run(run_id: str) -> dict[str, Any]:
    store.execute("UPDATE workflow_runs SET status = 'cancelled', ended_at = ? WHERE id = ?", (utc_now(), run_id))
    bus.emit(run_id, "Master Orchestrator Agent", "Cancelled", "status", "Workflow cancelled by user.", {}, progress_pct=100)
    return {"run_id": run_id, "status": "cancelled"}


@app.get("/api/v1/exports/{artifact_id}/download")
def download_artifact(artifact_id: str) -> FileResponse:
    art = store.fetch_one("SELECT * FROM artifacts WHERE id = ?", (artifact_id,))
    if not art or not Path(art["file_path"]).exists():
        raise HTTPException(status_code=404, detail="Artifact not found on disk.")
    return FileResponse(path=art["file_path"], filename=art["filename"])


@app.post("/api/v1/schedules")
def create_schedule(req: ScheduleReq) -> dict[str, Any]:
    sid = new_id()
    store.execute(
        "INSERT INTO scheduled_jobs (id, project_id, name, cron_expr, task_type, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (sid, req.project_id, req.name, req.cron_expr, req.task_type, utc_now()),
    )
    return {"id": sid, "name": req.name, "cron_expr": req.cron_expr}


@app.post("/api/v1/datasets/demo/{kind}")
def load_demo_dataset(kind: str, project_id: str = "") -> dict[str, Any]:
    pid = project_id or defaults["project_id"]
    if kind == "hr":
        workspace_sample = Path(__file__).resolve().parents[3] / "sample_data.csv"
        if workspace_sample.exists():
            return ingest_file(store, pid, workspace_sample, dataset_name="Workforce_HR_Demo", source_type="demo_seed")
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        tmp_path = Path(tmp.name)
    try:
        ds_name = _generate_demo_csv(kind, tmp_path)
        return ingest_file(store, pid, tmp_path, dataset_name=ds_name, source_type="demo_seed")
    finally:
        tmp_path.unlink(missing_ok=True)


@app.get("/api/v1/decision/pulse")
def get_business_pulse(dataset_id: str | None = None, project_id: str = "") -> dict[str, Any]:
    pid = project_id or defaults["project_id"]
    ver = _get_dataset_version(pid, dataset_id)
    df = pd.read_parquet(ver["parquet_path"])
    quality = profile_data_quality(df)
    eda = run_eda_suite(df)
    root_cause = decompose_root_cause(df, eda)
    pulse = build_business_health_pulse(df, eda, quality, root_cause)
    advisory = diagnose_business_problem("Executive health check & turnaround priorities", df, eda, quality)
    return {
        "dataset": {"id": ver["dataset_id"], "name": ver["name"], "version_num": ver["version_num"]},
        "pulse": pulse,
        "advisory": advisory,
        "quality": quality,
    }


@app.post("/api/v1/decision/ask")
def ask_plain_english(req: AskReq) -> dict[str, Any]:
    ver = _get_dataset_version(defaults["project_id"], req.dataset_id)
    df = pd.read_parquet(ver["parquet_path"])
    quality = profile_data_quality(df)
    eda = run_eda_suite(df)
    root_cause = decompose_root_cause(df, eda)
    return answer_plain_english_question(df, eda, quality, root_cause, req.question)


@app.post("/api/v1/decision/simulate")
def run_what_if_simulation(req: SimulateReq) -> dict[str, Any]:
    ver = _get_dataset_version(defaults["project_id"], req.dataset_id)
    df = pd.read_parquet(ver["parquet_path"])
    eda = run_eda_suite(df)
    try:
        return simulate_what_if(
            df,
            eda,
            price_change_pct=req.price_change_pct,
            volume_change_pct=req.volume_change_pct,
            cost_reduction_pct=req.cost_reduction_pct,
            target_segment=req.target_segment,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/research/website")
def run_website_audit(req: WebsiteAuditReq) -> dict[str, Any]:
    try:
        return audit_public_website(req.url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/research/market")
def run_market_research(req: MarketResearchReq) -> dict[str, Any]:
    pid = req.project_id or defaults["project_id"]
    return fetch_public_market_context(store, pid, req.topic)
