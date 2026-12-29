"""Analysis history. SQLite, no ORM, no migrations to think about yet."""
from __future__ import annotations
import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

DB_PATH = os.environ.get(
    "SBET_DB", os.path.join(os.path.dirname(__file__), "data", "sbet.db")
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id            TEXT PRIMARY KEY,
    created_at    TEXT NOT NULL,
    sport         TEXT NOT NULL,
    a_id          TEXT NOT NULL,
    b_id          TEXT NOT NULL,
    a_name        TEXT NOT NULL,
    b_name        TEXT NOT NULL,
    prob_a        REAL NOT NULL,
    model_version TEXT NOT NULL,
    payload       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_analyses_created ON analyses(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_analyses_sport   ON analyses(sport);
"""


def _conn() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c


def init() -> None:
    with _conn() as c:
        c.executescript(SCHEMA)


def save(sport: str, a: Dict[str, Any], b: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    rec = {
        "id": uuid.uuid4().hex[:12],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sport": sport,
        "a_id": a["id"], "b_id": b["id"],
        "a_name": a["name"], "b_name": b["name"],
        "prob_a": result["prob_a"],
        "model_version": result["model_version"],
    }
    payload = {**rec, "result": result, "a": a, "b": b}
    with _conn() as c:
        c.execute(
            "INSERT INTO analyses (id, created_at, sport, a_id, b_id, a_name, b_name, "
            "prob_a, model_version, payload) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (rec["id"], rec["created_at"], sport, rec["a_id"], rec["b_id"],
             rec["a_name"], rec["b_name"], rec["prob_a"], rec["model_version"],
             json.dumps(payload)),
        )
    return payload


def list_recent(sport: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
    q = ("SELECT id, created_at, sport, a_name, b_name, prob_a, model_version "
         "FROM analyses")
    args: list = []
    if sport:
        q += " WHERE sport = ?"
        args.append(sport)
    q += " ORDER BY created_at DESC LIMIT ?"
    args.append(limit)
    with _conn() as c:
        return [dict(r) for r in c.execute(q, args).fetchall()]


def get(analysis_id: str) -> Optional[Dict[str, Any]]:
    with _conn() as c:
        row = c.execute("SELECT payload FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
    return json.loads(row["payload"]) if row else None


def delete(analysis_id: str) -> bool:
    with _conn() as c:
        return c.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,)).rowcount > 0
