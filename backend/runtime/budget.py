"""Per-attempt runtime limits. Never change the shopper's price constraints."""
import json
import logging
import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Lock
from time import monotonic
from uuid import uuid4

from runtime.contracts import Issue


_output_lock = Lock()


def setting(name, default, minimum=1):
    value = int(os.getenv("CARTPILOT_RUNTIME_" + name, str(default)))
    if value < minimum:
        raise ValueError(f"Invalid runtime limit: {name}")
    return value


_current = ContextVar("runtime_budget", default=None)


@dataclass
class Budget:
    seconds: int = field(default_factory=lambda: setting("SECONDS", 60))
    max_nodes: int = field(default_factory=lambda: setting("NODES", 64))
    max_calls: int = field(default_factory=lambda: setting("CALLS", 32))
    max_replans: int = field(default_factory=lambda: setting("REPLANS", 2, 0))
    attempt_id: str = field(default_factory=lambda: uuid4().hex)
    started: float = field(default_factory=monotonic)
    nodes: int = 0
    calls: int = 0
    measured: int = 0
    tokens: int = 0
    exhausted: str | None = None
    _lock: Lock = field(default_factory=Lock, repr=False)

    @contextmanager
    def scope(self):
        token = _current.set(self)
        try:
            yield
        finally:
            _current.reset(token)

    def remaining(self):
        left = self.seconds - (monotonic() - self.started)
        if left <= 0:
            self.exhausted = "deadline"
        if self.exhausted:
            raise Issue(self.exhausted)
        return min(left, 15)

    def reserve(self, resource):
        with self._lock:
            timeout = self.remaining()
            if resource == "node":
                if self.nodes >= self.max_nodes:
                    self.exhausted = "node_budget"
                else:
                    self.nodes += 1
            elif resource == "call":
                if self.calls >= self.max_calls:
                    self.exhausted = "call_budget"
                else:
                    self.calls += 1
            else:
                raise ValueError(resource)
            if self.exhausted:
                raise Issue(self.exhausted)
            return timeout

    def record(self, response):
        total = getattr(getattr(response, "usage", None), "total_tokens", None)
        if isinstance(total, int) and total >= 0:
            with self._lock:
                self.tokens += total
                self.measured += 1

    def report(self, trace, plan):
        runtime = trace.get("runtime") or {}
        status = self.exhausted or plan.planning_error or trace.get("fallback_reason") or runtime.get("status")
        if status in (None, "running"):
            status = trace.get("execution", "unknown")
        with self._lock:
            trace["v4"] = {
                "attempt_id": self.attempt_id,
                "task_id": runtime.get("task_id"),
                "status": status,
                "resumed": bool(runtime.get("resumed") or trace.get("recovery")),
                "reused_nodes": len(runtime.get("reused_nodes", [])),
                "elapsed_ms": round((monotonic() - self.started) * 1000, 2),
                "limits": {"seconds": self.seconds, "nodes": self.max_nodes,
                           "calls": self.max_calls, "replans": self.max_replans},
                "exhausted": self.exhausted,
                "nodes": self.nodes,
                "calls": self.calls,
                "tokens": self.tokens,
                "unmetered_calls": self.calls - self.measured,
                "plan_version": runtime.get("plan_version"),
                "replans_total": runtime.get("replan_count", 0),
            }

        # Optional local telemetry contains no prompts, user IDs or tool payloads.
        path = os.getenv("CARTPILOT_RUNTIME_JSONL")
        if path:
            try:
                with _output_lock, open(path, "a", encoding="utf-8") as stream:
                    stream.write(json.dumps(trace["v4"]) + "\n")
            except OSError:
                logging.getLogger(__name__).warning("Cannot append runtime metrics", exc_info=True)


def current():
    return _current.get()
