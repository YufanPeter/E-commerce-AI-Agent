"""First-turn latency on the Amazon catalog through the streaming path the app uses.

    CARTPILOT_CATALOG=amazon python -m eval.latency_en [--queries 30] [--out report.json]

Each query runs twice in fresh sessions: cold (the first time this process sees it, so no
cache can answer) and warm (asked again, as when a shopper repeats a search or taps a
popular-search chip). Per turn it records the router, tool and composer stages, when the
product cards arrive and when the first words of the reply arrive.

Queries are single-turn shopping requests from the generated test split. One warm-up turn
loads the indexes first and is not counted. Calls go to the primary provider only (chat)
and to the configured embedding and rerank services; a turn with any fallback or error is
reported and makes the command exit non-zero unless --allow-fallback.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any

from eval._common import load_env
from eval import _model_run as runs

DATASET = "amazon_query_cases_gen.json"
QUERY_TAGS = {"type", "type_alt", "budget_max", "budget_min", "budget_range", "brand_include", "measurement", "feature"}
WARMUP = "coffee mug"
METRICS = ("router_ms", "tool_ms", "composer_ms", "first_results_ms", "first_words_ms", "total_ms")


def pick_queries(count: int) -> list[str]:
    """A fixed, varied sample of single-turn requests from the test split."""
    cases = [c for c in runs.load_cases([DATASET], "test") if c["tags"][0] in QUERY_TAGS and len(c["turns"]) == 1]
    cases.sort(key=lambda c: hashlib.sha256(c["id"].encode()).hexdigest())
    return [c["turns"][0] for c in cases[:count]]


class _AllWarnings(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage()[:200])


def timed_turn(agent: Any, query: str) -> dict[str, Any]:
    from agent.session import AgentSession

    session = AgentSession()
    started = time.perf_counter()
    elapsed = lambda: int((time.perf_counter() - started) * 1000)  # noqa: E731
    row: dict[str, Any] = {"query": query, "first_results_ms": None, "first_words_ms": None}
    for event in agent.handle_turn_stream(query, session):
        kind = event.get("type")
        if kind == "meta":
            row["tool"] = event["data"]["decision"]["tool"]
            row["rewritten_query"] = event["data"]["decision"].get("rewritten_query")
        elif kind == "tool_result" and row["first_results_ms"] is None:
            row["first_results_ms"] = elapsed()
        elif kind in ("narrative", "token") and event.get("data") and row["first_words_ms"] is None:
            row["first_words_ms"] = elapsed()
        elif kind == "done":
            data = event["data"]
            row.update({k: data["timings"].get(k) for k in ("router_ms", "tool_ms", "composer_ms")})
            row["errors"] = {k: v for k, v in (data.get("trace") or {}).items() if k.endswith("_error")}
    row["total_ms"] = elapsed()
    return row


def percentiles(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"turns": len(rows)}
    for metric in METRICS:
        values = sorted(r[metric] for r in rows if r.get(metric) is not None)
        if values:
            out[metric] = {"p50": values[len(values) // 2] if len(values) % 2 else
                           (values[len(values) // 2 - 1] + values[len(values) // 2]) // 2,
                           "p90": values[min(len(values) - 1, int(0.9 * len(values)))]}
    return out


def run(count: int) -> dict[str, Any]:
    from agent.orchestrator import Agent

    queries = pick_queries(count)
    runs.pin_primary_provider()
    meta = runs.run_metadata([DATASET], uses_model=True, queries=len(queries), path="handle_turn_stream")
    agent = Agent()
    timed_turn(agent, WARMUP)
    watch = _AllWarnings()
    logging.getLogger().addHandler(watch)
    rows: dict[str, list[dict[str, Any]]] = {"cold": [], "warm": []}
    try:
        with runs.count_usage() as usage:
            for phase in ("cold", "warm"):
                for query in queries:
                    watch.messages.clear()
                    row = timed_turn(agent, query)
                    row["warnings"] = list(watch.messages)
                    rows[phase].append(row)
    finally:
        logging.getLogger().removeHandler(watch)
    flagged = [r["query"] for phase in rows.values() for r in phase if r.get("errors") or r["warnings"]]
    summary = {phase: percentiles(phase_rows) for phase, phase_rows in rows.items()}
    clean = {phase: percentiles([r for r in phase_rows if not (r.get("errors") or r["warnings"])])
             for phase, phase_rows in rows.items()}
    return {"meta": meta, "summary": summary, "summary_without_flagged_turns": clean,
            "flagged_turns": flagged, "usage": dict(usage), "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--queries", type=int, default=30)
    parser.add_argument("--allow-fallback", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    load_env()
    runs.require_amazon()
    report = run(args.queries)
    print(json.dumps({k: report[k] for k in ("meta", "summary", "summary_without_flagged_turns", "flagged_turns", "usage")},
                     indent=1, ensure_ascii=False))
    runs.write_report(args.out, report)
    if report["flagged_turns"] and not args.allow_fallback:
        sys.exit(f"{len(report['flagged_turns'])} turns logged a warning or error; see flagged_turns.")


if __name__ == "__main__":
    main()
