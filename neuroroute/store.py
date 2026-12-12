"""SQLite trace store: routed requests are logged for stats, the caller's own history and
reviewed self-calibration.

Privacy: each row carries an `owner` (a hash of the session or API-key id, never the token);
rows expire after NEUROROUTE_RETENTION_DAYS (default 7); NEUROROUTE_STORE_QUERIES=0 keeps only a
hash of the question text. All SQL uses bound parameters.
"""
from __future__ import annotations

import hashlib
import json
import os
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
# Columns added after the first release; added in place on older databases.
MIGRATIONS = {
    "owner": "ALTER TABLE traces ADD COLUMN owner TEXT",
    "feedback_ts": "ALTER TABLE traces ADD COLUMN feedback_ts REAL",
    "review": "ALTER TABLE traces ADD COLUMN review TEXT",   # NULL | pending | applied | rejected
}


def retention_days() -> float:
    try:
        return float(os.getenv("NEUROROUTE_RETENTION_DAYS", "7"))
    except ValueError:
        return 7.0


def _store_queries() -> bool:
    return os.getenv("NEUROROUTE_STORE_QUERIES", "1") == "1"


def _hash_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


class TraceStore:
    def __init__(self, path: Path | str | None = None):
        self.path = str(path or DATA_DIR / "traces.sqlite")
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.execute(SCHEMA)
        cols = {r[1] for r in self._conn.execute("PRAGMA table_info(traces)")}
        for col, sql in MIGRATIONS.items():
            if col not in cols:
                self._conn.execute(sql)
        self._conn.execute("CREATE INDEX IF NOT EXISTS traces_owner_ts ON traces(owner, ts)")
        self._conn.execute("CREATE INDEX IF NOT EXISTS traces_ts ON traces(ts)")
        self._conn.commit()
        self._writes = 0
        self.purge_expired()

    # ------------------------------------------------------------------ writes
    def log(self, query: str, result: RouteResult, owner: str | None = None) -> None:
        est = result.estimate
        stored_query = query if _store_queries() else _hash_text(query)
        result_json = result.model_dump_json() if _store_queries() else "{}"
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO traces (id, ts, query, status, tier, confidence, cost, "
                "baseline_cost, latency, escalations, difficulty, risk, result_json, feedback, owner) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,NULL,?)",
                (result.request_id, time.time(), stored_query, result.status, result.tier_used,
                 result.confidence, result.cost_usd, result.baseline_large_cost_usd,
                 result.latency_ms, result.escalations,
                 est.difficulty if est else None, est.risk if est else None,
                 result_json, owner),
            )
            self._conn.commit()
            self._writes += 1
            due = self._writes % 200 == 0
        if due:
            self.purge_expired()

    def feedback(self, request_id: str, good: bool, owner: str | None = None,
                 review: str | None = "pending") -> str:
        """Record one verdict. Returns 'ok', 'not_found', 'not_owner' or 'already_voted'.
        With an owner given, only that owner's request can be rated, and only once."""
        with self._lock:
            row = self._conn.execute("SELECT owner, feedback FROM traces WHERE id=?",
                                     (request_id,)).fetchone()
            if row is None:
                return "not_found"
            if owner is not None and row[0] != owner:
                return "not_owner"
            if row[1] is not None:
                return "already_voted"
            self._conn.execute("UPDATE traces SET feedback=?, feedback_ts=?, review=? WHERE id=?",
                               (1 if good else 0, time.time(), review, request_id))
            self._conn.commit()
            return "ok"

    def set_review(self, request_id: str, state: str) -> bool:
        with self._lock:
            cur = self._conn.execute("UPDATE traces SET review=? WHERE id=? AND feedback IS NOT NULL",
                                     (state, request_id))
            self._conn.commit()
            return cur.rowcount > 0

    def delete(self, request_id: str, owner: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM traces WHERE id=? AND owner=?", (request_id, owner))
            self._conn.commit()
            return cur.rowcount > 0

    def purge_expired(self) -> int:
        days = retention_days()
        if days <= 0:
            return 0
        with self._lock:
            cur = self._conn.execute("DELETE FROM traces WHERE ts < ?", (time.time() - days * 86400,))
            self._conn.commit()
            return cur.rowcount

    # ------------------------------------------------------------------ reads
    def get(self, request_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT query, result_json, owner, feedback FROM traces WHERE id=?",
                                     (request_id,)).fetchone()
        if not row:
            return None
        return {"query": row[0], "result": json.loads(row[1] or "{}"), "owner": row[2],
                "good": None if row[3] is None else bool(row[3])}

    def labelled(self, reviewed_only: bool = True) -> list[dict]:
        """Requests with user feedback, for recalibration. By default only verdicts an admin
        approved, so a burst of fake votes can't steer calibration."""
        sql = "SELECT query, result_json, feedback FROM traces WHERE feedback IS NOT NULL"
        if reviewed_only:
            sql += " AND review='applied'"
        with self._lock:
            rows = self._conn.execute(sql).fetchall()
        return [{"query": q, "result": json.loads(r or "{}"), "good": bool(f)} for q, r, f in rows]

    def pending_reviews(self, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, ts, query, tier, confidence, feedback FROM traces "
                "WHERE review='pending' ORDER BY feedback_ts DESC LIMIT ?", (max(1, min(limit, 500)),)
            ).fetchall()
        keys = ["id", "ts", "query", "tier", "confidence", "good"]
        return [dict(zip(keys, r)) for r in rows]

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
            "retention_days": retention_days(),
        }

    def recent(self, limit: int = 20, owner: str | None = None) -> list[dict]:
        """Newest requests; with `owner`, only that owner's (the public 'my requests' view)."""
        limit = max(1, min(int(limit), 200))
        sql = "SELECT id, ts, query, status, tier, confidence, cost, latency FROM traces"
        args: tuple = ()
        if owner is not None:
            sql += " WHERE owner=?"
            args = (owner,)
        sql += " ORDER BY ts DESC LIMIT ?"
        with self._lock:
            rows = self._conn.execute(sql, (*args, limit)).fetchall()
        keys = ["id", "ts", "query", "status", "tier", "confidence", "cost", "latency"]
        return [dict(zip(keys, r)) for r in rows]
