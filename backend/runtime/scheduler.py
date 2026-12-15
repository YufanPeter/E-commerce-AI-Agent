"""One coordinator owns all state. Workers receive only completed dependencies."""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextvars import copy_context
from dataclasses import dataclass, field
from time import monotonic
from uuid import uuid4

from runtime.budget import Budget, current
from runtime.contracts import Issue, Plan


@dataclass
class TaskState:
    plan: Plan
    task_id: str = field(default_factory=lambda: uuid4().hex)
    version: int = 1
    outputs: dict = field(default_factory=dict)
    attempts: dict = field(default_factory=dict)
    steps: list = field(default_factory=list)
    issues: list = field(default_factory=list)
    patches: list = field(default_factory=list)
    journal: object | None = None
    budget: Budget = field(default_factory=lambda: current() or Budget())

    def remaining(self):
        return self.budget.remaining()

    def invalidate(self, *roots):
        stale = set(roots)
        while True:
            downstream = {s.id for s in self.plan.steps if stale.intersection(s.deps)}
            if downstream <= stale:
                break
            stale.update(downstream)
        for key in stale:
            self.outputs.pop(key, None)
        self.version += 1


def run_graph(state, execute, cancelled):
    pending = {s.id: s for s in state.plan.steps if s.id not in state.outputs}
    running = {}
    errors = []
    pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="shopping")
    retries = set()
    try:
        while pending or running:
            if cancelled():
                raise Issue("cancelled")
            state.remaining()
            for key, step in list(pending.items()):
                # Drain already funded work before declining another dispatch.
                # Otherwise a small budget can cancel the same first node on every resume.
                if len(running) == 3 or (running and state.budget.nodes >= state.budget.max_nodes):
                    break
                if not set(step.deps) <= state.outputs.keys():
                    continue
                state.budget.reserve("node")
                del pending[key]
                inputs = {k: state.outputs[k] for k in step.deps}
                state.attempts[key] = state.attempts.get(key, 0) + 1
                record = {
                    "id": key,
                    "name": step.op,
                    "deps": step.deps,
                    "version": state.version,
                    "attempt": state.attempts[key],
                    "status": "running",
                }
                state.steps.append(record)
                start = monotonic()
                future = pool.submit(copy_context().run, execute, step, inputs)
                running[future] = (step, record, start)
            if not running:
                for step in pending.values():
                    state.steps.append(
                        {
                            "id": step.id,
                            "name": step.op,
                            "status": "blocked",
                            "version": state.version,
                        }
                    )
                raise errors[0] if errors else Issue("blocked")
            done, _ = wait(running, timeout=0.1, return_when=FIRST_COMPLETED)
            for future in done:
                step, record, start = running.pop(future)
                record["ms"] = round((monotonic() - start) * 1000, 2)
                try:
                    output = future.result()
                    state.outputs[step.id] = output
                    record.update(status="ok", **output.summary())
                    if state.journal:
                        state.journal.save(state, step.id)
                except TimeoutError:
                    record.update(status="failed", code="timeout")
                    if step.id not in retries:
                        retries.add(step.id)
                        pending[step.id] = step
                    else:
                        errors.append(Issue("timeout", node=step.id))
                except Issue as exc:
                    record.update(status="failed", code=exc.code)
                    exc.facts.update(node=step.id)
                    exc.facts.setdefault("item", step.item)
                    errors.append(exc)
                except Exception as exc:
                    record.update(status="failed", code="tool_error")
                    raise Issue(
                        "tool_error", node=step.id, error=type(exc).__name__
                    ) from exc
        if errors:
            raise errors[0]
    finally:
        for future, (_, record, _) in running.items():
            future.cancel()
            record["status"] = "cancelled"
        pool.shutdown(wait=False, cancel_futures=True)
