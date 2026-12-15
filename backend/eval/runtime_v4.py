"""Aggregate V4 summaries, raw traces or /chat responses (JSON Lines)."""
import argparse
import json
from collections import Counter
from math import ceil


def summarize(records):
    attempts = {}
    for record in records:
        trace = record.get("trace", record)
        if trace.get("replayed"):
            continue
        row = trace.get("v4", trace)
        if row.get("attempt_id"):
            attempts[row["attempt_id"]] = row
    rows = list(attempts.values())
    recovered = [r for r in rows if r["resumed"]]
    times = sorted(r["elapsed_ms"] for r in rows)

    def rate(group):
        if group:
            return sum(r["status"] == "completed" for r in group) / len(group)
        return None

    return {
        "attempts": len(rows),
        "status": dict(Counter(r["status"] for r in rows)),
        "completion_rate": rate(rows),
        "resume_attempts": len(recovered),
        "resume_completion_rate": rate(recovered),
        "p50_ms": times[ceil(len(times) * .50) - 1] if times else None,
        "p95_ms": times[ceil(len(times) * .95) - 1] if times else None,
        "exhausted": dict(Counter(r["exhausted"] for r in rows if r["exhausted"])),
        **{k: sum(r[k] for r in rows)
           for k in ("nodes", "reused_nodes", "calls", "tokens", "unmetered_calls")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=argparse.FileType("r", encoding="utf-8"))
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(line) for line in args.path if line.strip()), indent=2))
