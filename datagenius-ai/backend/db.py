"""SQLite metadata, versioning, lineage, approvals, and event store for DataGenius AI."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .config import DB_PATH


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id() -> str:
    return str(uuid.uuid4())


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    domain TEXT NOT NULL DEFAULT 'General Business',
    problem_statement TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    source_type TEXT NOT NULL,
    original_ext TEXT NOT NULL,
    current_version_id TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dataset_versions (
    id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    parent_version_id TEXT,
    version_num INTEGER NOT NULL,
    parquet_path TEXT NOT NULL,
    row_count INTEGER NOT NULL,
    col_count INTEGER NOT NULL,
    schema_json TEXT NOT NULL,
    quality_score REAL NOT NULL,
    transform_summary TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS workflow_runs (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    dataset_id TEXT,
    prompt TEXT NOT NULL,
    status TEXT NOT NULL,
    active_agent TEXT NOT NULL,
    progress_pct INTEGER NOT NULL DEFAULT 0,
    result_json TEXT NOT NULL DEFAULT '{}',
    error_message TEXT,
    started_at TEXT NOT NULL,
    ended_at TEXT
);

CREATE TABLE IF NOT EXISTS agent_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES workflow_runs(id) ON DELETE CASCADE,
    agent_name TEXT NOT NULL,
    event_type TEXT NOT NULL,
    title TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    duration_ms INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS approval_requests (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES workflow_runs(id) ON DELETE CASCADE,
    dataset_id TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    action_type TEXT NOT NULL,
    summary TEXT NOT NULL,
    affected_rows_pct REAL NOT NULL,
    trade_offs_json TEXT NOT NULL,
    params_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL,
    decided_at TEXT
);

CREATE TABLE IF NOT EXISTS artifacts (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    run_id TEXT,
    kind TEXT NOT NULL,
    filename TEXT NOT NULL,
    file_path TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    verified INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);
"""


class MetadataStore:
    """Thread-safe lightweight SQLite metadata repository."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init_db(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)
            # Ensure a default workspace project exists for immediate onboarding
            existing = conn.execute("SELECT id FROM projects LIMIT 1").fetchone()
            if not existing:
                conn.execute(
                    "INSERT INTO projects (id, name, domain, problem_statement, created_at) VALUES (?, ?, ?, ?, ?)",
                    (
                        "default-project",
                        "Enterprise Intelligence Workspace",
                        "Sales & Operations",
                        "Diagnose revenue, profitability, and operational bottlenecks.",
                        utc_now(),
                    ),
                )

    # --- Projects ---
    def list_projects(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM projects ORDER BY created_at DESC").fetchall()
            return [dict(r) for r in rows]

    def create_project(self, name: str, domain: str = "General Business", problem_statement: str = "") -> dict[str, Any]:
        pid = new_id()
        now = utc_now()
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO projects (id, name, domain, problem_statement, created_at) VALUES (?, ?, ?, ?, ?)",
                (pid, name, domain, problem_statement, now),
            )
            row = conn.execute("SELECT * FROM projects WHERE id = ?", (pid,)).fetchone()
            return dict(row)

    # --- Datasets & Versions ---
    def create_dataset_with_v0(
        self,
        project_id: str,
        name: str,
        source_type: str,
        original_ext: str,
        parquet_path: str,
        row_count: int,
        col_count: int,
        schema: list[dict[str, Any]],
        quality_score: float,
        sha256: str,
    ) -> dict[str, Any]:
        dataset_id = new_id()
        version_id = new_id()
        now = utc_now()
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO datasets (id, project_id, name, source_type, original_ext, current_version_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (dataset_id, project_id, name, source_type, original_ext, version_id, now),
            )
            conn.execute(
                """INSERT INTO dataset_versions
                (id, dataset_id, parent_version_id, version_num, parquet_path, row_count, col_count, schema_json, quality_score, transform_summary, sha256, created_at)
                VALUES (?, ?, NULL, 0, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    version_id,
                    dataset_id,
                    parquet_path,
                    row_count,
                    col_count,
                    json.dumps(schema),
                    quality_score,
                    "Initial canonical Parquet ingestion",
                    sha256,
                    now,
                ),
            )
        return self.get_dataset(dataset_id)

    def add_dataset_version(
        self,
        dataset_id: str,
        parent_version_id: str,
        parquet_path: str,
        row_count: int,
        col_count: int,
        schema: list[dict[str, Any]],
        quality_score: float,
        transform_summary: str,
        sha256: str,
    ) -> dict[str, Any]:
        version_id = new_id()
        now = utc_now()
        with self.connect() as conn:
            max_v = conn.execute(
                "SELECT COALESCE(MAX(version_num), -1) AS mv FROM dataset_versions WHERE dataset_id = ?",
                (dataset_id,),
            ).fetchone()["mv"]
            conn.execute(
                """INSERT INTO dataset_versions
                (id, dataset_id, parent_version_id, version_num, parquet_path, row_count, col_count, schema_json, quality_score, transform_summary, sha256, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    version_id,
                    dataset_id,
                    parent_version_id,
                    max_v + 1,
                    parquet_path,
                    row_count,
                    col_count,
                    json.dumps(schema),
                    quality_score,
                    transform_summary,
                    sha256,
                    now,
                ),
            )
            conn.execute(
                "UPDATE datasets SET current_version_id = ? WHERE id = ?",
                (version_id, dataset_id),
            )
        return self.get_dataset(dataset_id)

    def set_current_version(self, dataset_id: str, version_id: str) -> dict[str, Any]:
        with self.connect() as conn:
            ver = conn.execute(
                "SELECT id FROM dataset_versions WHERE id = ? AND dataset_id = ?",
                (version_id, dataset_id),
            ).fetchone()
            if not ver:
                raise ValueError("Target dataset version not found")
            conn.execute("UPDATE datasets SET current_version_id = ? WHERE id = ?", (version_id, dataset_id))
        return self.get_dataset(dataset_id)

    def list_datasets(self, project_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT id FROM datasets WHERE project_id = ? ORDER BY created_at DESC",
                (project_id,),
            ).fetchall()
        return [self.get_dataset(r["id"]) for r in rows]

    def get_dataset(self, dataset_id: str) -> dict[str, Any]:
        with self.connect() as conn:
            ds = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
            if not ds:
                raise KeyError(f"Dataset {dataset_id} not found")
            versions = conn.execute(
                "SELECT * FROM dataset_versions WHERE dataset_id = ? ORDER BY version_num DESC",
                (dataset_id,),
            ).fetchall()
        ds_dict = dict(ds)
        parsed_versions = []
        current_version = None
        for v in versions:
            vd = dict(v)
            vd["schema"] = json.loads(vd.pop("schema_json"))
            parsed_versions.append(vd)
            if vd["id"] == ds_dict["current_version_id"]:
                current_version = vd
        ds_dict["current_version"] = current_version
        ds_dict["versions"] = parsed_versions
        return ds_dict

    # --- Runs, Events & Approvals ---
    def create_run(self, project_id: str, dataset_id: str | None, prompt: str) -> dict[str, Any]:
        run_id = new_id()
        now = utc_now()
        with self.connect() as conn:
            conn.execute(
                """INSERT INTO workflow_runs
                (id, project_id, dataset_id, prompt, status, active_agent, progress_pct, started_at)
                VALUES (?, ?, ?, ?, 'running', 'Master Orchestrator', 5, ?)""",
                (run_id, project_id, dataset_id, prompt, now),
            )
            row = conn.execute("SELECT * FROM workflow_runs WHERE id = ?", (run_id,)).fetchone()
            return dict(row)

    def update_run(
        self,
        run_id: str,
        *,
        status: str | None = None,
        active_agent: str | None = None,
        progress_pct: int | None = None,
        result: dict[str, Any] | None = None,
        error_message: str | None = None,
        ended: bool = False,
    ) -> dict[str, Any]:
        fields: list[str] = []
        values: list[Any] = []
        if status is not None:
            fields.append("status = ?")
            values.append(status)
        if active_agent is not None:
            fields.append("active_agent = ?")
            values.append(active_agent)
        if progress_pct is not None:
            fields.append("progress_pct = ?")
            values.append(progress_pct)
        if result is not None:
            fields.append("result_json = ?")
            values.append(json.dumps(result))
        if error_message is not None:
            fields.append("error_message = ?")
            values.append(error_message)
        if ended:
            fields.append("ended_at = ?")
            values.append(utc_now())
        if fields:
            values.append(run_id)
            with self.connect() as conn:
                conn.execute(f"UPDATE workflow_runs SET {', '.join(fields)} WHERE id = ?", values)
        return self.get_run(run_id)

    def get_run(self, run_id: str) -> dict[str, Any]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM workflow_runs WHERE id = ?", (run_id,)).fetchone()
            if not row:
                raise KeyError(f"Run {run_id} not found")
            d = dict(row)
            d["result"] = json.loads(d.pop("result_json") or "{}")
            return d

    def add_event(
        self,
        run_id: str,
        agent_name: str,
        event_type: str,
        title: str,
        payload: dict[str, Any] | None = None,
        duration_ms: int = 0,
    ) -> dict[str, Any]:
        now = utc_now()
        payload_str = json.dumps(payload or {})
        with self.connect() as conn:
            cur = conn.execute(
                """INSERT INTO agent_events (run_id, agent_name, event_type, title, payload_json, duration_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (run_id, agent_name, event_type, title, payload_str, duration_ms, now),
            )
            row = conn.execute("SELECT * FROM agent_events WHERE id = ?", (cur.lastrowid,)).fetchone()
            d = dict(row)
            d["payload"] = json.loads(d.pop("payload_json"))
            return d

    def list_events(self, run_id: str, after_id: int = 0) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM agent_events WHERE run_id = ? AND id > ? ORDER BY id ASC",
                (run_id, after_id),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["payload"] = json.loads(d.pop("payload_json"))
            out.append(d)
        return out

    def create_approval(
        self,
        run_id: str,
        dataset_id: str,
        action_type: str,
        summary: str,
        affected_rows_pct: float,
        trade_offs: dict[str, Any],
        params: dict[str, Any],
    ) -> dict[str, Any]:
        aid = new_id()
        now = utc_now()
        with self.connect() as conn:
            conn.execute(
                """INSERT INTO approval_requests
                (id, run_id, dataset_id, action_type, summary, affected_rows_pct, trade_offs_json, params_json, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)""",
                (
                    aid,
                    run_id,
                    dataset_id,
                    action_type,
                    summary,
                    affected_rows_pct,
                    json.dumps(trade_offs),
                    json.dumps(params),
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM approval_requests WHERE id = ?", (aid,)).fetchone()
            return self._parse_approval(row)

    def _parse_approval(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["trade_offs"] = json.loads(d.pop("trade_offs_json"))
        d["params"] = json.loads(d.pop("params_json"))
        return d

    def list_approvals(self, project_id: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
        sql = """
            SELECT a.* FROM approval_requests a
            JOIN datasets d ON a.dataset_id = d.id
            WHERE 1=1
        """
        params: list[Any] = []
        if project_id:
            sql += " AND d.project_id = ?"
            params.append(project_id)
        if status:
            sql += " AND a.status = ?"
            params.append(status)
        sql += " ORDER BY a.created_at DESC"
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._parse_approval(r) for r in rows]

    def resolve_approval(self, approval_id: str, status: str) -> dict[str, Any]:
        with self.connect() as conn:
            conn.execute(
                "UPDATE approval_requests SET status = ?, decided_at = ? WHERE id = ?",
                (status, utc_now(), approval_id),
            )
            row = conn.execute("SELECT * FROM approval_requests WHERE id = ?", (approval_id,)).fetchone()
            if not row:
                raise KeyError(f"Approval {approval_id} not found")
            return self._parse_approval(row)

    # --- Verified Artifacts ---
    def register_artifact(
        self,
        project_id: str,
        run_id: str | None,
        kind: str,
        filename: str,
        file_path: str,
        file_size_bytes: int,
        sha256: str,
        verified: bool = True,
    ) -> dict[str, Any]:
        aid = new_id()
        now = utc_now()
        with self.connect() as conn:
            conn.execute(
                """INSERT INTO artifacts
                (id, project_id, run_id, kind, filename, file_path, file_size_bytes, sha256, verified, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (aid, project_id, run_id, kind, filename, file_path, file_size_bytes, sha256, int(verified), now),
            )
            row = conn.execute("SELECT * FROM artifacts WHERE id = ?", (aid,)).fetchone()
            return dict(row)

    def list_artifacts(self, project_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM artifacts WHERE project_id = ? ORDER BY created_at DESC",
                (project_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_artifact(self, artifact_id: str) -> dict[str, Any]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM artifacts WHERE id = ?", (artifact_id,)).fetchone()
            if not row:
                raise KeyError(f"Artifact {artifact_id} not found")
            return dict(row)
