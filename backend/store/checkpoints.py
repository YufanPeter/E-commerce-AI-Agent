"""Durable, session-scoped request ownership and incremental shopping checkpoints."""

from __future__ import annotations

import hashlib
import json
import re
from contextlib import closing, contextmanager
from uuid import uuid4

from store.cart_store import IdempotencyConflict

CONTINUE = re.compile(
    r"(?:继续(?:刚才的任务|上次的任务|执行)?|resume(?: (?:my |the )?(?:last )?task)?|continue)[.!。！]?",
    re.IGNORECASE,
)


def install(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS runtime_active(
        sid TEXT PRIMARY KEY, owner TEXT NOT NULL, revision INTEGER NOT NULL,
        token TEXT NOT NULL, task TEXT NOT NULL, query TEXT NOT NULL,
        plan TEXT, decision TEXT, progress TEXT)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS runtime_nodes(
        task TEXT NOT NULL, node TEXT NOT NULL, output TEXT NOT NULL,
        PRIMARY KEY(task,node))""")
    conn.execute("""CREATE TABLE IF NOT EXISTS runtime_requests(
        sid TEXT NOT NULL, owner TEXT NOT NULL, key TEXT NOT NULL,
        digest TEXT NOT NULL, task TEXT NOT NULL, response TEXT,
        PRIMARY KEY(sid,owner,key))""")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS runtime_request_task ON runtime_requests(task)"
    )


def discard(conn, sid):
    conn.execute(
        "DELETE FROM runtime_nodes WHERE task IN (SELECT task FROM runtime_active WHERE sid=?)",
        (sid,),
    )
    conn.execute("DELETE FROM runtime_active WHERE sid=?", (sid,))


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def session_id(req, key):
    # Retry even when a first response containing the server session ID was lost.
    if req.session_id or not key:
        return req.session_id
    return hashlib.sha256(encode([req.user_id, key]).encode()).hexdigest()[:32]


class Journal:
    def __init__(self, turn, req, key):
        self.store = turn.store
        self.sid = turn.session.session_id
        self.revision = turn.session.revision
        self.owner = (req.user_id or "").strip()
        self.token = turn.turn_id
        self.key = key
        self.query = req.query.strip()
        self.task = uuid4().hex
        self.saved = None
        self.response = None
        self.replay = None
        self.digest = hashlib.sha256(
            encode([self.query, req.image_url, req.image_base64]).encode()
        ).hexdigest()
        with self.write(claim=True) as conn:
            request = (
                conn.execute(
                    "SELECT * FROM runtime_requests WHERE sid=? AND owner=? AND key=?",
                    (self.sid, self.owner, key),
                ).fetchone()
                if key
                else None
            )
            if request:
                if request["digest"] != self.digest:
                    raise IdempotencyConflict(
                        "Request key already used with different input."
                    )
                if request["response"]:
                    self.replay = json.loads(request["response"])
                    return
            row = conn.execute(
                "SELECT * FROM runtime_active WHERE sid=?", (self.sid,)
            ).fetchone()
            valid = (
                row and row["owner"] == self.owner and row["revision"] == self.revision
            )
            resume = (
                valid
                and row["plan"]
                and not req.image_url
                and not req.image_base64
                and CONTINUE.fullmatch(self.query)
            )
            if request and not (valid and row["task"] == request["task"]):
                raise IdempotencyConflict("This request has been superseded.")
            if request or resume:
                self.saved = dict(row)
                self.task, self.query = row["task"], row["query"]
                conn.execute(
                    "UPDATE runtime_active SET token=? WHERE sid=?",
                    (self.token, self.sid),
                )
            else:
                discard(conn, self.sid)
                conn.execute(
                    "INSERT INTO runtime_active(sid,owner,revision,token,task,query) VALUES(?,?,?,?,?,?)",
                    (
                        self.sid,
                        self.owner,
                        self.revision,
                        self.token,
                        self.task,
                        self.query,
                    ),
                )
            if key and not request:
                conn.execute(
                    "INSERT INTO runtime_requests(sid,owner,key,digest,task) VALUES(?,?,?,?,?)",
                    (self.sid, self.owner, key, self.digest, self.task),
                )
        turn.session.journal = self

    @contextmanager
    def write(self, claim=False):
        from store.session_store import SessionConflict

        with closing(self.store._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            if not conn.execute(
                "SELECT 1 FROM agent_sessions WHERE session_id=? AND revision=?",
                (self.sid, self.revision),
            ).fetchone():
                raise SessionConflict("Stale session revision.")
            if not claim:
                self.verify(conn)
            yield conn

    def verify(self, conn):
        from store.session_store import SessionConflict

        if not conn.execute(
            "SELECT 1 FROM runtime_active WHERE sid=? AND token=?",
            (self.sid, self.token),
        ).fetchone():
            raise SessionConflict("Stale checkpoint writer.")

    def start(self, decision, plan=None):
        with self.write() as conn:
            conn.execute(
                "UPDATE runtime_active SET decision=?,plan=? WHERE sid=?",
                (
                    encode(decision.to_dict()),
                    plan.model_dump_json() if plan else None,
                    self.sid,
                ),
            )

    def outputs(self):
        with closing(self.store._connect()) as conn:
            return {
                r["node"]: json.loads(r["output"])
                for r in conn.execute(
                    "SELECT node,output FROM runtime_nodes WHERE task=?", (self.task,)
                )
            }

    def save(self, state, node=None):
        from runtime.recovery import pack

        progress = encode(
            {
                "version": state.version,
                "attempts": state.attempts,
                "steps": state.steps,
                "issues": state.issues,
                "patches": state.patches,
            }
        )
        with self.write() as conn:
            if node:
                conn.execute(
                    "INSERT OR REPLACE INTO runtime_nodes VALUES(?,?,?)",
                    (self.task, node, encode(pack(state.outputs[node]))),
                )
            else:
                # Persist the revised graph and evict obsolete descendants atomically.
                for r in conn.execute(
                    "SELECT node FROM runtime_nodes WHERE task=?", (self.task,)
                ).fetchall():
                    if r["node"] not in state.outputs:
                        conn.execute(
                            "DELETE FROM runtime_nodes WHERE task=? AND node=?",
                            (self.task, r["node"]),
                        )
            conn.execute(
                "UPDATE runtime_active SET plan=?,progress=? WHERE sid=?",
                (state.plan.model_dump_json(), progress, self.sid),
            )

    def finish(self, conn, status):
        # Called inside the optimistic session/turn commit.
        self.verify(conn)
        runtime = ((self.response or {}).get("trace") or {}).get("runtime") or {}
        retryable = runtime.get("status") in {
            "timeout",
            "deadline",
            "tool_error",
            "cancelled",
            "model_unavailable",
        }
        if (
            status in ("completed", "replayed")
            and self.response is not None
            and not retryable
        ):
            conn.execute(
                "UPDATE runtime_requests SET response=? WHERE task=?",
                (encode(self.response), self.task),
            )
            discard(conn, self.sid)
        else:
            conn.execute(
                "UPDATE runtime_active SET revision=revision+1 WHERE sid=?", (self.sid,)
            )
