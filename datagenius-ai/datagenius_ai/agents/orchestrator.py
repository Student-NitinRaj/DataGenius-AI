"""Stateful LangGraph Multi-Agent Orchestrator (Modules G, H, I, K, L)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, TypedDict

import pandas as pd
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from ..core.config import settings
from ..core.database import MetadataStore, new_id, utc_now
from ..core.events import ControlCenterBus
from ..engines.advisory import diagnose_business_problem
from ..engines.bi import build_dashboard_spec
from ..engines.cleaning import commit_cleaned_version, preview_cleaning_impact
from ..engines.decision_intel import answer_plain_english_question
from ..engines.eda import run_eda_suite
from ..engines.exports import generate_all_exports
from ..engines.ml import train_and_evaluate_ml
from ..engines.quality import profile_data_quality
from ..engines.reporting import build_coordinated_reports

AGENT_ROLE_CATALOG = {
    "IntakeAndPlanningSubgraph": [
        "Master Orchestrator Agent",
        "User Intent Understanding Agent",
        "Business Problem Analysis Agent",
    ],
    "DataPlatformSubgraph": [
        "Data Discovery Agent",
        "Universal Data Ingestion Agent",
        "Schema Detection Agent",
    ],
    "QualityAndCleaningSubgraph": [
        "Data Quality Agent",
        "Data Cleaning Agent",
        "Data Engineering Agent",
    ],
    "AnalyticsAndMLSubgraph": [
        "Exploratory Data Analysis Agent",
        "Statistical Analysis Agent",
        "Machine Learning Agent",
        "Forecasting Agent",
    ],
    "BIAndVisualizationSubgraph": [
        "Business Intelligence Agent",
        "Visualization Agent",
        "Dashboard Generation Agent",
    ],
    "ExternalStrategySubgraph": [
        "Market Research and Intelligence Agent",
        "Competitor and Peer Benchmarking Agent",
        "Digital Presence and Marketing Intelligence Agent",
        "Business Growth Strategy Agent",
        "Funding and Capital Research Agent",
    ],
    "GovernanceAndReportingSubgraph": [
        "Recommendation Agent",
        "Quality Assurance Agent",
        "Reporting Agent",
        "Security and Governance Agent",
        "Executive Report Simplification Agent",
    ],
}


class DataGeniusState(TypedDict, total=False):
    run_id: str
    project_id: str
    dataset_id: str
    dataset_name: str
    version_num: int
    parquet_path: str
    raw_path: str
    schema: list[dict[str, Any]]
    prompt: str
    intents: list[str]
    quality: dict[str, Any]
    proposed_actions: list[dict[str, Any]]
    approval_required: bool
    approval_id: str | None
    approval_decision: str | None
    eda: dict[str, Any]
    ml_result: dict[str, Any] | None
    dashboard: dict[str, Any]
    advisory: dict[str, Any]
    reports: dict[str, Any]
    exports: list[dict[str, Any]]
    assistant_reply: str
    cancelled: bool


def _classify_intents(prompt: str) -> list[str]:
    q = prompt.lower()
    intents = ["quality", "eda", "bi", "advisory", "reporting"]
    if any(k in q for k in ("clean", "impute", "dedup", "duplicate", "missing", "fix")):
        intents.append("clean")
    if any(k in q for k in ("predict", "model", "ml", "forecast", "anomaly", "cluster", "regression", "classification")):
        intents.append("ml")
    if any(k in q for k in ("export", "download", "zip", "pdf", "ppt", "excel")):
        intents.append("export")
    # Default full autonomous flow for broad problem statements
    if any(k in q for k in ("full", "complete", "solve", "diagnose", "why", "analyze", "report", "all")):
        for extra in ("ml", "export"):
            if extra not in intents:
                intents.append(extra)
    return intents


def _maybe_llm_narrative(prompt: str, advisory: dict[str, Any], eda: dict[str, Any]) -> str | None:
    """Optionally polish plain-language narrative via Groq if key exists; never invent numbers."""
    if not settings.groq_api_key:
        return None
    try:
        from langchain_groq import ChatGroq

        llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=settings.groq_api_key, temperature=0.1)
        summary_ctx = {
            "diagnosis": advisory["main_diagnosis"],
            "kpis": eda["kpis"],
            "top_findings": eda["findings"][:4],
            "actions": advisory["prioritized_actions"][:3],
        }
        resp = llm.invoke(
            "Summarize these verified analytics results in 3 concise executive sentences without inventing any new numbers:\n"
            f"User Question: {prompt}\nVerified Data: {json.dumps(summary_ctx, default=str)}"
        )
        return str(resp.content)
    except Exception:
        return None


class DataGeniusOrchestrator:
    """Compiles and runs the stateful LangGraph pipeline with SSE telemetry & approval gates."""

    def __init__(self, store: MetadataStore, bus: ControlCenterBus) -> None:
        self.store = store
        self.bus = bus
        self.checkpointer = MemorySaver()
        self.graph = self._build_graph()

    def _is_cancelled(self, run_id: str) -> bool:
        row = self.store.fetch_one("SELECT status FROM workflow_runs WHERE id = ?", (run_id,))
        return bool(row and row["status"] == "cancelled")

    def _load_active_dataset_context(self, project_id: str, dataset_id: str | None) -> dict[str, Any]:
        if dataset_id:
            row = self.store.fetch_one(
                """SELECT d.id AS dataset_id, d.name, dv.id AS version_id, dv.version_num, dv.parquet_path, dv.raw_path, dv.schema_json
                   FROM datasets d JOIN dataset_versions dv ON d.current_version_id = dv.id
                   WHERE d.id = ?""",
                (dataset_id,),
            )
        else:
            row = self.store.fetch_one(
                """SELECT d.id AS dataset_id, d.name, dv.id AS version_id, dv.version_num, dv.parquet_path, dv.raw_path, dv.schema_json
                   FROM datasets d JOIN dataset_versions dv ON d.current_version_id = dv.id
                   WHERE d.project_id = ? ORDER BY d.created_at DESC LIMIT 1""",
                (project_id,),
            )
        if not row:
            raise ValueError("No dataset found in project. Upload a dataset first.")
        row["schema"] = json.loads(row["schema_json"])
        return row

    def _node_intake(self, state: DataGeniusState) -> DataGeniusState:
        t0 = time.perf_counter()
        run_id = state["run_id"]
        intents = _classify_intents(state["prompt"])
        ctx = self._load_active_dataset_context(state["project_id"], state.get("dataset_id"))
        self.bus.emit(
            run_id,
            "Master Orchestrator Agent",
            "Running",
            "status",
            f"Parsed intent ({', '.join(intents)}) on '{ctx['name']}' v{ctx['version_num']}.",
            {"roles_active": AGENT_ROLE_CATALOG["IntakeAndPlanningSubgraph"], "dataset": ctx["name"]},
            duration_ms=int((time.perf_counter() - t0) * 1000),
            progress_pct=15,
        )
        return {
            **state,
            "dataset_id": ctx["dataset_id"],
            "dataset_name": ctx["name"],
            "version_num": ctx["version_num"],
            "parquet_path": ctx["parquet_path"],
            "raw_path": ctx["raw_path"],
            "schema": ctx["schema"],
            "intents": intents,
        }

    def _node_quality(self, state: DataGeniusState) -> DataGeniusState:
        if self._is_cancelled(state["run_id"]):
            return {**state, "cancelled": True}
        t0 = time.perf_counter()
        df = pd.read_parquet(state["parquet_path"])
        quality = profile_data_quality(df)

        proposed_actions: list[dict[str, Any]] = []
        if any(i["issue_type"] == "duplicate_rows" for i in quality["issues"]):
            proposed_actions.append({"operation": "deduplicate_exact", "columns": []})
        for issue in quality["issues"]:
            if issue["issue_type"] == "missing_values":
                sol = issue["recommended_solutions"][0]
                proposed_actions.append({"operation": sol, "columns": issue["affected_columns"]})

        impact = preview_cleaning_impact(df, proposed_actions) if proposed_actions else {"requires_approval": False, "estimated_rows_removed_pct": 0.0, "summaries": []}
        approval_id = None
        approval_required = False

        if "clean" in state.get("intents", []) and proposed_actions:
            if impact["requires_approval"] and state.get("approval_decision") != "approved":
                approval_required = True
                approval_id = new_id()
                self.store.execute(
                    """INSERT INTO approval_requests
                       (id, run_id, project_id, dataset_id, action_type, summary, affected_rows_pct, proposal_json, status, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)""",
                    (
                        approval_id,
                        state["run_id"],
                        state["project_id"],
                        state["dataset_id"],
                        "data_cleaning",
                        "; ".join(impact["summaries"]),
                        impact["estimated_rows_removed_pct"],
                        json.dumps({"actions": proposed_actions, "impact": impact}),
                        utc_now(),
                    ),
                )
                self.bus.emit(
                    state["run_id"],
                    "Data Quality Agent",
                    "Waiting for Approval",
                    "approval",
                    f"Approval needed: {'; '.join(impact['summaries'])} ({impact['estimated_rows_removed_pct']}% rows impacted).",
                    {"approval_id": approval_id, "impact": impact},
                    duration_ms=int((time.perf_counter() - t0) * 1000),
                    progress_pct=30,
                )
                return {**state, "quality": quality, "proposed_actions": proposed_actions, "approval_required": True, "approval_id": approval_id}

            # Safe non-destructive cleaning or explicitly approved
            cleaned_res = commit_cleaned_version(self.store, state["dataset_id"], proposed_actions)
            ctx = self._load_active_dataset_context(state["project_id"], state["dataset_id"])
            self.bus.emit(
                state["run_id"],
                "Data Cleaning Agent",
                "Running",
                "transformation",
                f"Created clean dataset v{cleaned_res['version_num']} (Quality {cleaned_res['quality_score']}/100).",
                {"applied_log": cleaned_res["applied_log"], "sha256": cleaned_res["sha256"]},
                duration_ms=int((time.perf_counter() - t0) * 1000),
                progress_pct=35,
            )
            return {
                **state,
                "quality": profile_data_quality(pd.read_parquet(ctx["parquet_path"])),
                "parquet_path": ctx["parquet_path"],
                "version_num": ctx["version_num"],
                "schema": ctx["schema"],
                "proposed_actions": proposed_actions,
                "approval_required": False,
            }

        self.bus.emit(
            state["run_id"],
            "Data Quality Agent",
            "Running",
            "validation",
            f"Quality scan complete: {quality['quality_score']}/100 ({quality['issue_count']} issues flagged).",
            {"quality_score": quality["quality_score"], "columns_scanned": [c["column"] for c in state["schema"]]},
            duration_ms=int((time.perf_counter() - t0) * 1000),
            progress_pct=35,
        )
        return {**state, "quality": quality, "proposed_actions": proposed_actions, "approval_required": False}

    def _node_analytics_ml(self, state: DataGeniusState) -> DataGeniusState:
        if state.get("approval_required") or state.get("cancelled") or self._is_cancelled(state["run_id"]):
            return state
        t0 = time.perf_counter()
        df = pd.read_parquet(state["parquet_path"])
        eda = run_eda_suite(df)
        self.bus.emit(
            state["run_id"],
            "Exploratory Data Analysis & Statistical Agent",
            "Running",
            "tool",
            f"Completed EDA, {len(eda['correlations'])} correlations, and {len(eda['hypothesis_tests'])} hypothesis tests.",
            {"sql_equivalent": f"SELECT COUNT(*), SUM({eda['kpis'].get('primary_metric_col')}) FROM dataset", "kpis": eda["kpis"]},
            duration_ms=int((time.perf_counter() - t0) * 1000),
            progress_pct=55,
        )

        ml_result = None
        if "ml" in state.get("intents", []) and len(df) >= 25:
            t_ml = time.perf_counter()
            try:
                model_path = settings.storage_dir / state["project_id"] / "models" / f"best_model_v{state['version_num']}.joblib"
                ml_result = train_and_evaluate_ml(df, model_output_path=model_path)
                self.bus.emit(
                    state["run_id"],
                    "Machine Learning & Forecasting Agent",
                    "Running",
                    "code",
                    f"Trained {len(ml_result.get('model_comparison', []))} models; selected '{ml_result.get('best_model', 'clustering')}' via CV.",
                    {"excluded_leakage": ml_result.get("excluded_leakage_columns", []), "comparison": ml_result.get("model_comparison", [])},
                    duration_ms=int((time.perf_counter() - t_ml) * 1000),
                    progress_pct=70,
                )
            except Exception as exc:
                self.bus.emit(
                    state["run_id"],
                    "Machine Learning Agent",
                    "Running",
                    "warning",
                    f"Skipped ML model training: {exc}",
                    {},
                    progress_pct=70,
                )

        return {**state, "eda": eda, "ml_result": ml_result}

    def _node_bi_and_advisory(self, state: DataGeniusState) -> DataGeniusState:
        if state.get("approval_required") or state.get("cancelled") or self._is_cancelled(state["run_id"]):
            return state
        t0 = time.perf_counter()
        df = pd.read_parquet(state["parquet_path"])
        dashboard = build_dashboard_spec(df, title=f"{state['dataset_name']} Intelligence Dashboard")
        proj = self.store.fetch_one("SELECT name FROM projects WHERE id = ?", (state["project_id"],))
        advisory = diagnose_business_problem(
            state["prompt"],
            df,
            state["eda"],
            state["quality"],
            state.get("ml_result"),
        )
        self.bus.emit(
            state["run_id"],
            "BI & Business Growth Strategy Agent",
            "Running",
            "tool",
            f"Built {len(dashboard['charts'])}-chart BI dashboard and 30/60/90-day diagnosis.",
            {"chart_ids": [c["id"] for c in dashboard["charts"]], "diagnosis": advisory["main_diagnosis"]},
            duration_ms=int((time.perf_counter() - t0) * 1000),
            progress_pct=85,
        )

        # Save dashboard spec
        dash_id = new_id()
        now = utc_now()
        self.store.execute(
            "INSERT INTO dashboards (id, project_id, dataset_version_id, title, spec_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (dash_id, state["project_id"], str(state["version_num"]), dashboard["title"], json.dumps(dashboard), now, now),
        )

        reports = build_coordinated_reports(
            proj["name"] if proj else "DataGenius Project",
            state["dataset_name"],
            state["version_num"],
            state["quality"],
            state["eda"],
            advisory,
            state.get("ml_result"),
        )

        exports: list[dict[str, Any]] = []
        if "export" in state.get("intents", []):
            exports = generate_all_exports(
                self.store,
                state["project_id"],
                state["dataset_name"],
                state["parquet_path"],
                state.get("raw_path"),
                state["schema"],
                state["eda"],
                advisory,
                reports,
                run_id=state["run_id"],
                ml_result=state.get("ml_result"),
            )

        qa_answer = answer_plain_english_question(
            df,
            state["eda"],
            state["quality"],
            advisory.get("root_cause", {}),
            state["prompt"],
        )
        narrative = _maybe_llm_narrative(state["prompt"], advisory, state["eda"])
        if not narrative:
            narrative = (
                f"**Plain Answer:** {qa_answer['plain_answer']}\n\n"
                f"**Diagnosis:** {advisory['main_diagnosis']}\n\n"
                f"**Key Metrics:** {state['eda']['kpis']['row_count']:,} records | "
                f"Primary Total `{state['eda']['kpis']['total_primary_metric']:,.2f}` | "
                f"Profit `{state['eda']['kpis']['total_profit']:,.2f}` ({state['eda']['kpis']['profit_margin_pct']:.1f}% margin) | "
                f"Data Trust `{state['quality']['quality_score']}/100`.\n\n"
                f"**QA Consistency Check:** Report A & Report B verified identical (`{reports['qa_consistency_passed']}`)."
            )

        self.bus.emit(
            state["run_id"],
            "QA & Reporting Agent",
            "Completed",
            "validation",
            f"All tasks finished. QA number consistency={reports['qa_consistency_passed']}. Generated {len(exports)} verified export(s).",
            {"qa_checks": reports["qa_checks"], "exports_count": len(exports)},
            duration_ms=int((time.perf_counter() - t0) * 1000),
            progress_pct=100,
        )
        return {
            **state,
            "dashboard": dashboard,
            "advisory": advisory,
            "reports": reports,
            "exports": exports,
            "assistant_reply": narrative,
        }

    def _build_graph(self):
        builder = StateGraph(DataGeniusState)
        builder.add_node("intake", self._node_intake)
        builder.add_node("quality", self._node_quality)
        builder.add_node("analytics_ml", self._node_analytics_ml)
        builder.add_node("bi_advisory_report", self._node_bi_and_advisory)

        builder.set_entry_point("intake")
        builder.add_edge("intake", "quality")
        builder.add_conditional_edges(
            "quality",
            lambda s: "wait_approval" if s.get("approval_required") else "proceed",
            {"wait_approval": END, "proceed": "analytics_ml"},
        )
        builder.add_edge("analytics_ml", "bi_advisory_report")
        builder.add_edge("bi_advisory_report", END)
        return builder.compile(checkpointer=self.checkpointer)

    def execute_run(
        self,
        run_id: str,
        project_id: str,
        prompt: str,
        dataset_id: str | None = None,
        approval_decision: str | None = None,
    ) -> DataGeniusState:
        """Invoke the compiled LangGraph orchestrator and persist run summary."""
        config = {"configurable": {"thread_id": run_id}}
        initial: DataGeniusState = {
            "run_id": run_id,
            "project_id": project_id,
            "prompt": prompt,
            "dataset_id": dataset_id or "",
            "approval_decision": approval_decision,
        }
        try:
            final_state = self.graph.invoke(initial, config=config)
            if not final_state.get("approval_required"):
                compact = {
                    "assistant_reply": final_state.get("assistant_reply"),
                    "quality": final_state.get("quality"),
                    "eda": final_state.get("eda"),
                    "ml_result": final_state.get("ml_result"),
                    "dashboard": final_state.get("dashboard"),
                    "advisory": final_state.get("advisory"),
                    "reports": final_state.get("reports"),
                    "exports": final_state.get("exports", []),
                }
                self.store.execute(
                    "UPDATE workflow_runs SET status = 'completed', progress_pct = 100, result_json = ?, ended_at = ? WHERE id = ?",
                    (json.dumps(compact, default=str), utc_now(), run_id),
                )
            return final_state
        except Exception as exc:
            self.bus.emit(run_id, "Master Orchestrator Agent", "Failed", "error", str(exc), {}, progress_pct=100)
            raise
