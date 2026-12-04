"""Shared plumbing for evals that call a chat model: case selection, provider pinning,
fallback detection, repeated runs and the metadata a reported number needs.

A model eval is only meaningful if the named model answered every call. The app quietly
falls back (to another provider, or from the parser model to rules), which is right for
shoppers and wrong for a score, so these runs pin the provider and count every fallback.
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import logging
import os
from pathlib import Path
import platform
import subprocess
from typing import Any, Iterator

from eval._common import DATASETS_DIR, PROJECT_ROOT

# Log lines the app writes when a model call did not produce the answer being scored.
FALLBACK_MARKERS = (
    "fell back to rules",          # catalog query parser
    "Router failed",               # orchestrator
    "defaulting to recommend",     # router gave no valid tool after its retry
    "自动切换",                     # provider chain moved to another provider
    "不接受指定函数的 tool_choice",  # provider retried without the forced tool
)


def require_amazon() -> None:
    """These evals read the Amazon catalog; the demo catalog would score something else."""
    import sys

    from catalog_config import CATALOG_MODE

    if CATALOG_MODE != "amazon":
        sys.exit("Set CARTPILOT_CATALOG=amazon: this eval scores the Amazon catalog.")


ORIGINAL_IDS = DATASETS_DIR / "amazon_original_ids.json"


def load_cases(names: list[str], split: str = "all", tags: list[str] | None = None,
               original_only: bool = False) -> list[dict[str, Any]]:
    """Cases from the named dataset files; hand-written files count as dev and tag 'legacy'.

    ``original_only`` keeps the cases of the first English eval sets (67 query, 59 routing).
    """
    import json

    original = json.loads(ORIGINAL_IDS.read_text(encoding="utf-8")) if original_only else {}
    cases = []
    for name in names:
        data = json.loads((DATASETS_DIR / name).read_text(encoding="utf-8"))
        for case in data["cases"]:
            if original_only and case["id"] not in set(original.get(name, ())):
                continue
            case = {"split": "dev", "tags": ["legacy"], **case, "dataset": name}
            if split != "all" and case["split"] != split:
                continue
            if tags and not set(tags) & set(case["tags"]):
                continue
            cases.append(case)
    return cases


def pin_primary_provider() -> None:
    """Use only the configured primary provider; a failed call then shows up as a fallback."""
    from llm import client

    os.environ["LLM_FALLBACK_PROVIDERS"] = ""
    client.get_client.cache_clear()


class FallbackWatch(logging.Handler):
    """Collect warnings that mean a scored answer did not come from the model."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.events: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if any(marker in message for marker in FALLBACK_MARKERS):
            self.events.append(message[:200])

    def take(self) -> list[str]:
        events, self.events = self.events, []
        return events


@contextmanager
def watch_fallbacks() -> Iterator[FallbackWatch]:
    watch = FallbackWatch()
    root = logging.getLogger()
    root.addHandler(watch)
    try:
        yield watch
    finally:
        root.removeHandler(watch)


@contextmanager
def count_usage() -> Iterator[Counter[str]]:
    """Token use of every chat call made inside the block, as the provider reports it."""
    from openai.resources.chat.completions import Completions

    totals: Counter[str] = Counter()
    original = Completions.create

    def counted(self: Any, *args: Any, **kwargs: Any) -> Any:
        totals["calls"] += 1
        response = original(self, *args, **kwargs)
        usage = getattr(response, "usage", None)
        if usage is not None:
            for key in ("prompt_tokens", "completion_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens"):
                totals[key] += int(getattr(usage, key, 0) or 0)
        return response

    Completions.create = counted  # type: ignore[method-assign]
    try:
        yield totals
    finally:
        Completions.create = original  # type: ignore[method-assign]


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001 - metadata only
        return ""


def run_metadata(datasets: list[str], uses_model: bool, **extra: Any) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "datasets": {name: hashlib.sha256((DATASETS_DIR / name).read_bytes()).hexdigest()[:16] for name in datasets},
        "python": platform.python_version(),
        "http_transport": os.getenv("MODEL_HTTP_TRANSPORT") or "httpx",
        "llm_cache_ttl": os.getenv("LLM_CACHE_TTL", "default"),
        **extra,
    }
    if uses_model:
        from llm.client import _provider_chain, get_model_id, get_provider_name

        meta.update(provider=get_provider_name(), provider_chain=_provider_chain(),
                    model=get_model_id(), fast_model=get_model_id("fast"))
    return meta


def score_case(fields: tuple[str, ...], expect: dict[str, Any], passes: Any, seen: dict[str, Any]) -> list[str]:
    """Fields of ``expect`` that the observation gets wrong, in ``fields`` order."""
    return [f for f in fields if f in expect and not passes(f, expect[f], seen)]


def tally(results: list[dict[str, Any]], fields: tuple[str, ...]) -> dict[str, Any]:
    """Pass counts per field, per tag and per split for one run."""
    totals: Counter[tuple[str, bool]] = Counter()
    by_tag: Counter[tuple[str, bool]] = Counter()
    by_split: Counter[tuple[str, bool]] = Counter()
    for result in results:
        ok = not result["wrong"]
        for field in result["checked"]:
            totals[(field, field not in result["wrong"])] += 1
        totals[("case", ok)] += 1
        by_tag[(result["tags"][0], ok)] += 1
        by_split[(result["split"], ok)] += 1

    def ratios(counter: Counter[tuple[str, bool]], keys: list[str]) -> dict[str, str]:
        return {k: f"{counter[(k, True)]}/{counter[(k, True)] + counter[(k, False)]}"
                for k in keys if counter[(k, True)] + counter[(k, False)]}

    return {
        "by_field": ratios(totals, ["case", *fields]),
        "by_tag": ratios(by_tag, sorted({k for k, _ in by_tag})),
        "by_split": ratios(by_split, ["dev", "test"]),
    }


def summarize_repeats(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Case accuracy across repeated runs, and the cases that did not pass every time."""
    def fraction(ratio: str) -> float:
        passed, total = ratio.split("/")
        return int(passed) / int(total)

    accuracies = [fraction(run["tally"]["by_field"]["case"]) for run in runs]
    passes: Counter[str] = Counter()
    for run in runs:
        for result in run["results"]:
            passes[result["id"]] += not result["wrong"]
    usage: Counter[str] = Counter()
    for run in runs:
        usage.update(run.get("usage") or {})
    return {
        "runs": len(runs),
        "case_accuracy": {"mean": round(sum(accuracies) / len(accuracies), 4),
                          "min": round(min(accuracies), 4), "max": round(max(accuracies), 4)},
        "unstable_cases": sorted(case_id for case_id, n in passes.items() if 0 < n < len(runs)),
        "fallbacks": sum(len(run["fallbacks"]) for run in runs),
        "usage": dict(usage),
    }


def write_report(path: Path | None, report: dict[str, Any]) -> None:
    import json

    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
