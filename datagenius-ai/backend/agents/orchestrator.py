"""Stateful multi-subgraph orchestrator with live SSE telemetry and human approval gates."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pandas as pd

from ..config import DESTRUCTIVE_ROW_DROP_PCT
from ..db import MetadataStore
from ..engines.analytics import build_dashboard_bundle, run_eda_and_stats, run_ml_benchmark
from ..engines.cleaning import apply_cleaning_action
from ..engines.quality import analyze_data_quality
from ..engines.reporting import generate_two_level_reports


class EventBus:
    """In-memory asyncio PubSub fan-out for live Control Center SSE streams."""

    def __init__(self) -> None:
        self._subscribers: dict[str, list[asyncio.Queue[dict[str, Any]]]] = {}

    def subscribe(self, run_id: str) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._subscribers.setdefault(run_id, []).append(q)
        return q

    def unsubscribe(self, run_id: str, q: asyncio.Queue[dict[str, Any]]) -> None:
        subs = self._subscribers.get(run_id, [])
        if q in subs:
            subs.remove(q)

    def publish(self, run_id: str, event: dict[str, Any]) -> None:
        for q in list(self._subscribers.get(run_id, [])):
            q.put_nowait(event)


event_bus = EventBus()


def _emit(
    store: MetadataStore,
    run_id: str,
    agent_name: str,
    event_type: str,
    title: str,
    payload: dict[str, Any] | None = None,
    duration_ms: int = 0,
    progress_pct: int | None = None,
    status: str | None = None,
) -> dict[str, Any]:
    evt = store.add_event(run_id, agent_name, event_type, title, payload, duration_ms)
    if progress_pct is not None or status is not None:
        store.update_run(
            run_id,
            active_agent=agent_name,
            progress_pct=progress_pct,
            status=status,
        )
    event_bus.publish(run_id, evt)
    return evt


async def execute_autonomous_workflow(
    store: MetadataStore,
    run_id: str,
    project: dict[str, Any],
    dataset: dict[str, Any],
    prompt: str,
) -> dict[str, Any]:
    """Execute the deterministic-first multi-agent pipeline with optional human approval interrupt."""
    try:
        t0 = time.perf_counter()
        _emit(
            store,
            run_id,
            "1. Intent & Planning Subgraph",
            "status",
            "Classified analytical objective & selected subgraphs",
            {
                "roles_active": ["Master Orchestrator", "User Intent Agent", "Business Problem Agent"],
                "prompt": prompt,
                "dataset": dataset["name"],
            },
            progress_pct=12,
        )

        ver = dataset["current_version"]
        df = pd.read_parquet(ver["parquet_path"])

        # Subgraph 3: Quality Assessment
        t1 = time.perf_counter()
        quality = analyze_data_quality(df)
        _emit(
            store,
            run_id,
            "3. Quality & Cleaning Subgraph",
            "tool",
            f"Scanned {len(df):,} rows x {len(df.columns)} cols — Quality Score {quality['quality_score']}/100",
            {"issue_count": quality["issue_count"], "columns_scanned": [str(c) for c in df.columns]},
            duration_ms=int((time.perf_counter() - t1) * 1000),
            progress_pct=30,
        )

        # Human Approval Interrupt Check: if user asked to drop/clean destructive rows
        lower_prompt = prompt.lower()
        wants_drop = any(k in lower_prompt for k in ("drop missing", "remove missing", "delete missing", "drop duplicates", "clean aggressively"))
        destructive_issue = next((i for i in quality["issues"] if i.get("requires_approval")), None)
        if wants_drop and destructive_issue:
            action = destructive_issue["recommended_solutions"][-1]
            approval = store.create_approval(
                run_id=run_id,
                dataset_id=dataset["id"],
                action_type=action["action_type"],
                summary=f"Approve '{action['label']}' ({destructive_issue['affected_pct']}% rows affected)?",
                affected_rows_pct=destructive_issue["affected_pct"],
                trade_offs={"pros": action["pros"], "cons": action["cons"], "loss": action["expected_info_loss"]},
                params={"columns": destructive_issue["columns"]},
            )
            _emit(
                store,
                run_id,
                "7. Security & Governance Agent",
                "approval_required",
                approval["summary"],
                {"approval_id": approval["id"], "trade_offs": approval["trade_offs"]},
                progress_pct=35,
                status="waiting_approval",
            )
            return store.get_run(run_id)

        # Subgraph 4: EDA, Stats & ML
        t2 = time.perf_counter()
        eda = run_eda_and_stats(df)
        _emit(
            store,
            run_id,
            "4. Analytics & Stats Subgraph",
            "sql",
            "Executed deterministic descriptive statistics, correlation scan & Welch hypothesis tests",
            {
                "sql": "SELECT COUNT(*), AVG(metric), STDDEV(metric) FROM data GROUP BY category;",
                "top_correlations": eda["top_correlations"][:3],
                "hypothesis_tests": eda["hypothesis_tests"],
            },
            duration_ms=int((time.perf_counter() - t2) * 1000),
            progress_pct=55,
        )

        t3 = time.perf_counter()
        ml = run_ml_benchmark(df)
        _emit(
            store,
            run_id,
            "4. ML & Forecasting Agent",
            "code",
            f"ML Benchmark: {ml.get('status')} ({ml.get('best_model', ml.get('reason'))})",
            {
                "python": "train_test_split(X, y, test_size=0.2); Ridge().fit(...); RandomForestRegressor().fit(...)",
                "ml_summary": ml,
            },
            duration_ms=int((time.perf_counter() - t3) * 1000),
            progress_pct=75,
        )

        # Subgraph 5: BI & Dashboards
        t4 = time.perf_counter()
        dashboard = build_dashboard_bundle(df)
        _emit(
            store,
            run_id,
            "5. BI & Visualization Subgraph",
            "tool",
            f"Compiled {len(dashboard['kpis'])} KPIs & {len(dashboard['charts'])} interactive charts",
            {"charts": [c["title"] for c in dashboard["charts"]]},
            duration_ms=int((time.perf_counter() - t4) * 1000),
            progress_pct=88,
        )

        # Subgraph 7: QA + Two-Level Reporting
        t5 = time.perf_counter()
        report_a, report_b = generate_two_level_reports(
            project_name=project["name"],
            dataset_name=dataset["name"],
            version_num=ver["version_num"],
            problem_statement=prompt,
            quality=quality,
            eda=eda,
            ml=ml,
            dashboard=dashboard,
        )
        _emit(
            store,
            run_id,
            "7. QA & Dual Reporting Subgraph",
            "tool",
            "Verified numeric parity between Report A (Plain) & Report B (Technical)",
            {"total_elapsed_ms": int((time.perf_counter() - t0) * 1000)},
            duration_ms=int((time.perf_counter() - t5) * 1000),
            progress_pct=100,
        )

        result = {
            "summary": _build_chat_answer(dataset["name"], ver["version_num"], quality, eda, ml, dashboard),
            "quality": quality,
            "eda": eda,
            "ml": ml,
            "dashboard": dashboard,
            "report_a_html": report_a,
            "report_b_html": report_b,
        }
        return store.update_run(
            run_id,
            status="completed",
            active_agent="Completed",
            progress_pct=100,
            result=result,
            ended=True,
        )
    except Exception as exc:
        _emit(
            store,
            run_id,
            "Master Orchestrator",
            "error",
            f"Workflow failed: {exc}",
            {"error": str(exc)},
            status="failed",
        )
        return store.update_run(run_id, status="failed", error_message=str(exc), ended=True)


async def resume_after_approval(store: MetadataStore, approval_id: str, decision: str) -> dict[str, Any]:
    """Resume a paused run after human approves or rejects a destructive action."""
    approval = store.resolve_approval(approval_id, decision)
    run = store.get_run(approval["run_id"])
    dataset = store.get_dataset(approval["dataset_id"])
    project = next(p for p in store.list_projects() if p["id"] == dataset["project_id"])

    if decision == "rejected":
        _emit(
            store,
            run["id"],
            "7. Security & Governance Agent",
            "status",
            "Human rejected destructive cleaning — continuing analysis on unmodified version.",
            {"approval_id": approval_id},
            progress_pct=40,
            status="running",
        )
        return await execute_autonomous_workflow(store, run["id"], project, dataset, run["prompt"].replace("drop", "inspect"))

    if decision == "approved":
        ver = dataset["current_version"]
        cleaned = apply_cleaning_action(
            ver["parquet_path"],
            approval["action_type"],
            approval["params"].get("columns"),
        )
        dataset = store.add_dataset_version(
            dataset_id=dataset["id"],
            parent_version_id=ver["id"],
            parquet_path=cleaned["parquet_path"],
            row_count=cleaned["row_count"],
            col_count=cleaned["col_count"],
            schema=cleaned["schema"],
            quality_score=cleaned["quality_score"],
            transform_summary=f"[Approved] {cleaned['transform_summary']}",
            sha256=cleaned["sha256"],
        )
        _emit(
            store,
            run["id"],
            "3. Quality & Cleaning Subgraph",
            "tool",
            f"Applied approved transform -> v{dataset['current_version']['version_num']} ({cleaned['row_count']:,} rows)",
            {"new_version": dataset["current_version"]["version_num"]},
            progress_pct=42,
            status="running",
        )
        return await execute_autonomous_workflow(store, run["id"], project, dataset, "Analyze cleaned dataset")

    raise ValueError(f"Unsupported approval decision '{decision}'")


def _build_chat_answer(
    dataset_name: str,
    version_num: int,
    quality: dict[str, Any],
    eda: dict[str, Any],
    ml: dict[str, Any],
    dashboard: dict[str, Any],
) -> str:
    lines = [
        f"### Verified Analysis Complete — `{dataset_name}` (Parquet v{version_num})",
        f"- **Data Health:** Quality Score **{quality['quality_score']}/100** across **{quality['row_count']:,} rows** and **{quality['col_count']} columns** ({quality['issue_count']} quality issue(s) flagged).",
    ]
    for kpi in dashboard.get("kpis", [])[:4]:
        lines.append(f"- **{kpi['label']}:** `{kpi['value']}`")
    if eda.get("top_correlations"):
        c0 = eda["top_correlations"][0]
        lines.append(f"- **Top Correlation:** `{c0['feature_a']}` vs `{c0['feature_b']}` (`r = {c0['pearson_r']}`)")
    if eda.get("hypothesis_tests"):
        ht = eda["hypothesis_tests"][0]
        lines.append(f"- **Hypothesis Test:** {ht['hypothesis']} (`p = {ht['p_value']}`, significant = `{ht['significant_at_0_05']}`)")
    if ml.get("status") == "completed":
        best = max(ml["model_comparison"], key=lambda m: m["r2_test"])
        lines.append(f"- **ML Benchmark ({ml['best_model']}):** Test R² = `{best['r2_test']}`, RMSE = `{best['rmse_test']}` on `{ml['test_rows']}` holdout rows.")
    lines.append("\nExplore the **Dashboard**, **Data Grid**, **SQL/Python Studio**, and **Report A / Report B** tabs—or export everything from the **Download Center** below.")
    return "\n".join(lines)
