"""Request-independent ownership of a conversation, shared by chat, SSE and reset."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import threading
from time import monotonic
from typing import Any, Iterator
from uuid import uuid4

from agent.session import AgentSession
from store.session_store import SessionConflict, SqliteSessionStore


@dataclass
class Lease:
    query: str
    replay: list[str]
    finished: threading.Event = field(default_factory=threading.Event)
    abandoned: bool = False
    saving: bool = False


@dataclass
class Turn:
    session: AgentSession
    lease: Lease
    gate: SessionTurnGate
    store: SqliteSessionStore
    turn_id: str = field(default_factory=lambda: uuid4().hex)
    result: dict[str, Any] | None = None
    committed: bool = False

    def protect(self) -> None:
        """An already executing cart mutation must finish before a new turn can start."""
        if not self.gate.claim_save(self.lease):
            raise SessionConflict("Turn superseded.")

    def commit(self, status: str) -> None:
        if self.committed:
            raise RuntimeError("Turn already committed")
        self.protect()
        payload = (self.result or {}).get("payload") or {}
        if status == "completed" and payload.get("error"):
            status = "failed"
        if status == "completed" and payload.get("replayed"):
            status = "replayed"
        self.store.save(self.session, turn_id=self.turn_id, status=status, result=self.result)
        self.committed = True


class SessionTurnGate:
    """Serialize per session. Wait outside the lock, then verify ownership again."""

    def __init__(self, wait_seconds: float = 3.0, save_grace_seconds: float = 2.0) -> None:
        self._wait_seconds = wait_seconds
        self._save_grace_seconds = save_grace_seconds
        self._lock = threading.Lock()
        self._active: dict[str, Lease] = {}

    def begin(self, session_id: str | None, query: str = "") -> Lease | None:
        if not session_id:
            return None
        while True:
            with self._lock:
                prior = self._active.get(session_id)
                if prior is None:
                    turn = Lease(query, [])
                    self._active[session_id] = turn
                    return turn
            if prior.finished.wait(self._wait_seconds):
                continue
            with self._lock:
                if self._active.get(session_id) is not prior:
                    continue
                if not prior.saving:
                    prior.abandoned = True
                    turn = Lease(query, [*prior.replay, prior.query])
                    self._active[session_id] = turn
                    return turn
            if not prior.finished.wait(self._save_grace_seconds):
                raise SessionConflict("Previous turn is committing. Retry shortly.")

    def claim_save(self, turn: Lease) -> bool:
        with self._lock:
            if turn.abandoned or turn.finished.is_set():
                return False
            turn.saving = True
            return True

    def finish(self, session_id: str | None, turn: Lease | None) -> None:
        if turn is None or not session_id:
            return
        with self._lock:
            if self._active.get(session_id) is turn:
                del self._active[session_id]
            turn.finished.set()

    @contextmanager
    def display_update(self, sid: str) -> Iterator[None]:
        # A delayed acknowledgement must never supersede a running request.
        deadline = monotonic() + self._wait_seconds + self._save_grace_seconds
        while True:
            with self._lock:
                prior = self._active.get(sid)
                if prior is None:
                    barrier = Lease("", [], saving=True)
                    self._active[sid] = barrier
                    break
            if not prior.finished.wait(max(0, deadline - monotonic())):
                raise SessionConflict("Turn still running. Retry display confirmation.")
        try:
            yield
        finally:
            self.finish(sid, barrier)

    def reset(self, store: SqliteSessionStore, session_id: str) -> None:
        with self._lock:
            prior = self._active.get(session_id)
            if prior and prior.saving:
                raise SessionConflict("Previous turn is committing. Retry shortly.")
            if prior:
                prior.abandoned = True
                del self._active[session_id]
                prior.finished.set()
            barrier = Lease("", [], saving=True)
            self._active[session_id] = barrier
        try:
            store.reset(session_id)
        finally:
            self.finish(session_id, barrier)

    @contextmanager
    def open(self, store: SqliteSessionStore, session_id: str | None, query: str) -> Iterator[Turn]:
        sid = session_id or uuid4().hex
        lease = self.begin(sid, query)
        assert lease is not None
        try:
            session = store.get_or_create(sid)
            if lease.replay:
                from agent.orchestrator import record_abandoned_turn

                for previous in lease.replay:
                    record_abandoned_turn(session, previous)
            turn = Turn(session, lease, self, store)
            session.is_cancelled = lambda: lease.abandoned
            session.protect_write = turn.protect
            try:
                yield turn
            finally:
                session.is_cancelled = None
                session.protect_write = None
        finally:
            self.finish(sid, lease)
