"""Real-time SSE event bus and AI Control Center telemetry store."""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from typing import Any, AsyncIterator

from .database import MetadataStore, utc_now
from .security import redact_secrets


class ControlCenterBus:
    """Persists agent execution telemetry and broadcasts real-time SSE updates."""

    def __init__(self, store: MetadataStore) -> None:
        self.store = store
        self._subscribers: dict[str, list[asyncio.Queue[dict[str, Any]]]] = defaultdict(list)

    def emit(
        self,
        run_id: str,
        agent_name: str,
        status: str,
        event_type: str,
        message: str,
        payload: dict[str, Any] | None = None,
        duration_ms: int = 0,
        progress_pct: int | None = None,
        cost_delta_usd: float = 0.0,
    ) -> dict[str, Any]:
        """Record an agent event in SQLite and push to active SSE subscribers."""
        safe_message = redact_secrets(message)
        safe_payload_str = redact_secrets(json.dumps(payload or {}, default=str))
        safe_payload = json.loads(safe_payload_str)
        now = utc_now()

        with self.store.connect() as conn:
            cur = conn.execute(
                """INSERT INTO agent_events
                   (run_id, agent_name, status, event_type, message, payload_json, duration_ms, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (run_id, agent_name, status, event_type, safe_message, safe_payload_str, duration_ms, now),
            )
            event_id = cur.lastrowid

            updates = ["active_agent = ?", "estimated_cost_usd = estimated_cost_usd + ?"]
            params: list[Any] = [agent_name, cost_delta_usd]
            if progress_pct is not None:
                updates.append("progress_pct = ?")
                params.append(progress_pct)
            if status in ("Completed", "Failed", "Cancelled", "Waiting for Approval"):
                run_status_map = {
                    "Completed": "completed" if progress_pct == 100 else "running",
                    "Failed": "failed",
                    "Cancelled": "cancelled",
                    "Waiting for Approval": "waiting_approval",
                }
                updates.append("status = ?")
                params.append(run_status_map[status])
                if run_status_map[status] in ("completed", "failed", "cancelled"):
                    updates.append("ended_at = ?")
                    params.append(now)
            params.append(run_id)
            conn.execute(f"UPDATE workflow_runs SET {', '.join(updates)} WHERE id = ?", tuple(params))

        event = {
            "id": event_id,
            "run_id": run_id,
            "agent_name": agent_name,
            "status": status,
            "event_type": event_type,
            "message": safe_message,
            "payload": safe_payload,
            "duration_ms": duration_ms,
            "progress_pct": progress_pct,
            "created_at": now,
        }

        for queue in list(self._subscribers.get(run_id, [])):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                pass
        return event

    def get_run_events(self, run_id: str) -> list[dict[str, Any]]:
        rows = self.store.fetch_all(
            "SELECT * FROM agent_events WHERE run_id = ? ORDER BY id ASC",
            (run_id,),
        )
        for row in rows:
            row["payload"] = json.loads(row.pop("payload_json", "{}"))
        return rows

    async def subscribe(self, run_id: str) -> AsyncIterator[str]:
        """Yield existing and live SSE frames for a workflow run."""
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=200)
        self._subscribers[run_id].append(queue)
        try:
            for existing in self.get_run_events(run_id):
                yield f"data: {json.dumps(existing)}\n\n"
            run = self.store.fetch_one("SELECT status FROM workflow_runs WHERE id = ?", (run_id,))
            if run and run["status"] in ("completed", "failed", "cancelled"):
                yield f"event: done\ndata: {json.dumps({'status': run['status']})}\n\n"
                return

            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"data: {json.dumps(event)}\n\n"
                    run = self.store.fetch_one("SELECT status FROM workflow_runs WHERE id = ?", (run_id,))
                    if run and run["status"] in ("completed", "failed", "cancelled") and event.get("progress_pct") == 100:
                        yield f"event: done\ndata: {json.dumps({'status': run['status']})}\n\n"
                        break
                except asyncio.TimeoutError:
                    yield ": heartbeat\n\n"
        finally:
            if queue in self._subscribers.get(run_id, []):
                self._subscribers[run_id].remove(queue)
