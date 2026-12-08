"""SQLite trace store: every routed request is logged for stats and self-calibration."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

from .config import DATA_DIR
from .schemas import RouteResult

SCHEMA = """
CREATE TABLE IF NOT EXISTS traces (
    id TEXT PRIMARY KEY,
    ts REAL,
    query TEXT,
    status TEXT,
    tier INTEGER,
    confidence REAL,
    cost REAL,
    baseline_cost REAL,
    latency REAL,
    escalations INTEGER,
    difficulty TEXT,
    risk TEXT,
    result_json TEXT,
    feedback INTEGER
);
"""


class TraceStore:
    def __init__(self, path: Path | str | None = None):
        self.path = str(path or DATA_DIR / "traces.sqlite")
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.execute(SCHEMA)
        self._conn.commit()

    def log(self, query: str, result: RouteResult) -> None:
        est = result.estimate
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO traces VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,NULL)",
                (result.request_id, time.time(), query, result.status, result.tier_used,
                 result.confidence, result.cost_usd, result.baseline_large_cost_usd,
                 result.latency_ms, result.escalations,
                 est.difficulty if est else None, est.risk if est else None,
                 result.model_dump_json()),
            )
            self._conn.commit()

    def feedback(self, request_id: str, good: bool) -> bool:
        with self._lock:
            cur = self._conn.execute("UPDATE traces SET feedback=? WHERE id=?", (1 if good else 0, request_id))
            self._conn.commit()
            return cur.rowcount > 0

    def get(self, request_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT query, result_json FROM traces WHERE id=?", (request_id,)).fetchone()
        return {"query": row[0], "result": json.loads(row[1])} if row else None

    def labelled(self) -> list[dict]:
        """Requests with user feedback, for online recalibration."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT query, result_json, feedback FROM traces WHERE feedback IS NOT NULL").fetchall()
        return [{"query": q, "result": json.loads(r), "good": bool(f)} for q, r, f in rows]

    def stats(self) -> dict:
        with self._lock:
            return self._stats()

    def _stats(self) -> dict:
        cur = self._conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(cost),0), COALESCE(SUM(baseline_cost),0), "
            "COALESCE(AVG(latency),0), COALESCE(AVG(escalations),0) FROM traces")
        n, cost, base, lat, esc = cur.fetchone()
        tiers = dict(self._conn.execute(
            "SELECT COALESCE(CAST(tier AS TEXT), status), COUNT(*) FROM traces GROUP BY 1").fetchall())
        statuses = dict(self._conn.execute("SELECT status, COUNT(*) FROM traces GROUP BY 1").fetchall())
        fb = self._conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(feedback),0) FROM traces WHERE feedback IS NOT NULL").fetchone()
        return {
            "requests": n, "total_cost_usd": cost, "always_large_cost_usd": base,
            "saved_pct": (1 - cost / base) * 100 if base else 0.0,
            "avg_latency_ms": lat, "avg_escalations": esc,
            "by_tier": tiers, "by_status": statuses,
            "feedback": {"count": fb[0], "positive": fb[1]},
        }

    def recent(self, limit: int = 20) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, ts, query, status, tier, confidence, cost, latency FROM traces "
                "ORDER BY ts DESC LIMIT ?", (min(limit, 200),)).fetchall()
        keys = ["id", "ts", "query", "status", "tier", "confidence", "cost", "latency"]
        return [dict(zip(keys, r)) for r in rows]
