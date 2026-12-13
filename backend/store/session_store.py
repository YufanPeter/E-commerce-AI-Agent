"""Versioned session snapshots. A completed turn and its journal entry commit together."""
from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3
from typing import Any
from uuid import uuid4

from store import checkpoints
from agent.session import AgentSession, Message
from store.product_store import DEFAULT_DB_PATH


class SessionConflict(Exception):
    """A more recent turn or reset already owns this session."""


class SqliteSessionStore:
    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = db_path
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            checkpoints.install(conn)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS agent_sessions (
                    session_id TEXT PRIMARY KEY, history_json TEXT NOT NULL, memory_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT (datetime('now')), revision INTEGER NOT NULL DEFAULT 0
                )
            """)
            columns = {r["name"] for r in conn.execute("PRAGMA table_info(agent_sessions)")}
            if "revision" not in columns:
                conn.execute("ALTER TABLE agent_sessions ADD COLUMN revision INTEGER NOT NULL DEFAULT 0")
            # Keep execution metadata, never duplicate chat text, images or addresses.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS agent_turns (
                    session_id TEXT NOT NULL, revision INTEGER NOT NULL, turn_id TEXT NOT NULL,
                    status TEXT NOT NULL, tool TEXT, action TEXT, view_version INTEGER NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (datetime('now')),
                    PRIMARY KEY(session_id, revision), UNIQUE(session_id, turn_id)
                )
            """)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def get_or_create(self, session_id: str | None) -> AgentSession:
        sid = session_id or uuid4().hex
        with closing(self._connect()) as conn, conn:
            row = conn.execute("SELECT * FROM agent_sessions WHERE session_id=?", (sid,)).fetchone()
            if row is None:
                conn.execute(
                    "INSERT OR IGNORE INTO agent_sessions(session_id,history_json,memory_json) VALUES (?, '[]', '{}')",
                    (sid,),
                )
                row = conn.execute("SELECT * FROM agent_sessions WHERE session_id=?", (sid,)).fetchone()
        # Never mistake a read or decoding error for a missing session.
        return AgentSession(
            session_id=sid, revision=row["revision"],
            history=[Message(**m) for m in json.loads(row["history_json"])],
            working_memory=json.loads(row["memory_json"]),
        )

    def save(self, session: AgentSession, *, turn_id: str | None = None, status: str = "completed",
             result: dict[str, Any] | None = None, display_ack: bool = False) -> None:
        history = json.dumps([vars(m) for m in session.history], ensure_ascii=False)
        memory = json.dumps(session.persisted_memory(), ensure_ascii=False, allow_nan=False)
        sid = session.session_id
        with closing(self._connect()) as conn, conn:
            changed = conn.execute("""
                UPDATE agent_sessions SET history_json=?, memory_json=?, updated_at=datetime('now'),
                    revision=revision+1 WHERE session_id=? AND revision=?
            """, (history, memory, sid, session.revision))
            if changed.rowcount != 1:
                raise SessionConflict("Session changed. Reload the conversation.")
            if session.journal is not None:
                session.journal.finish(conn, status)
            elif display_ack:
                # Display acknowledgements are versioned, but do not start a new task.
                conn.execute("UPDATE runtime_active SET revision=revision+1 WHERE sid=? AND revision=?",
                             (sid,session.revision))
            if turn_id:
                result = result or {}
                conn.execute("""
                    INSERT INTO agent_turns(session_id, revision, turn_id, status, tool, action, view_version)
                    VALUES (?,?,?,?,?,?,?)
                """, (sid, session.revision + 1, turn_id, status, result.get("tool_name"),
                      (result.get("payload") or {}).get("action"), session.task.active_view.version))
        session.revision += 1

    def reset(self, session_id: str) -> None:
        # Preserve the monotonic revision so a late writer cannot resurrect a reset conversation.
        with closing(self._connect()) as conn, conn:
            conn.execute("""
                UPDATE agent_sessions SET history_json='[]', memory_json='{}',
                    updated_at=datetime('now'), revision=revision+1 WHERE session_id=?
            """, (session_id,))
            checkpoints.discard(conn,session_id)
            conn.execute("UPDATE runtime_requests SET response=NULL WHERE sid=?", (session_id,))
            conn.execute("DELETE FROM agent_turns WHERE session_id=?", (session_id,))
