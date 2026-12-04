"""Score English query understanding on the Amazon catalog.

Runs each case's turns through the same parse and merge steps that search uses, then
checks the listed fields of the final intent. No retrieval runs, so a full pass costs
one fast-model call per turn.

    CARTPILOT_CATALOG=amazon python -m eval.query_understanding_eval [--rules] [--set all|legacy|generated]
        [--split all|dev|test] [--tag TAG ...] [--repeat N] [--out report.json]

Model runs use only the primary provider. Any turn the model did not answer (timeout,
error, provider fallback) is counted, and the run exits non-zero unless --allow-fallback,
because such a turn was scored on the rules instead.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any
from unittest.mock import patch

from eval._common import load_env
from eval import _model_run as runs

FIELDS = (
    "type", "min", "max", "brand_in", "brand_out", "excl_attr", "excl_type", "numeric", "features", "features_has",
    "devices", "unavailable", "not_sold", "text_has", "text_lacks",
)
SETS = {
    "original": ["amazon_query_cases.json"],  # the first 67 cases only, to compare with runs from then
    "legacy": ["amazon_query_cases.json"],
    "generated": ["amazon_query_cases_gen.json"],
    "all": ["amazon_query_cases.json", "amazon_query_cases_gen.json"],
}


def _observed(parsed: Any, text: str) -> dict[str, Any]:
    return {
        "type": parsed.sub_category,
        "min": parsed.min_price,
        "max": parsed.max_price,
        "brand_in": sorted(b.casefold() for b in parsed.brand_include),
        "brand_out": sorted(b.casefold() for b in parsed.brand_exclude),
        "excl_attr": sorted(parsed.excluded_attributes),
        "excl_type": sorted(parsed.sub_category_exclude),
        "numeric": sorted([c["attribute"], c["op"], float(c["value"])] for c in getattr(parsed, "numeric", [])),
        "features": sorted(getattr(parsed, "features", [])),
        "devices": sorted(parsed.compatible_with),
        "unavailable": bool(parsed.unavailable_terms),
        # The catalog does not sell what was asked for: either reported as unavailable, or a
        # device answered with its accessories instead ("I need an iPhone" -> phone accessories).
        "not_sold": bool(parsed.unavailable_terms) or bool(getattr(parsed, "instead_of", None)),
        "text": text,
    }


def _passes(field: str, expected: Any, seen: dict[str, Any]) -> bool:
    if field == "type":
        return seen["type"] in expected
    if field in ("min", "max"):
        return seen[field] == (None if expected is None else float(expected))
    if field in ("brand_in", "brand_out"):
        return seen[field] == sorted(b.casefold() for b in expected)
    if field in ("excl_attr", "excl_type", "features", "devices"):
        return seen[field] == sorted(expected)
    if field == "features_has":
        return set(expected) <= set(seen["features"])
    if field == "numeric":
        return seen["numeric"] == sorted([a, op, float(v)] for a, op, v in expected)
    if field in ("unavailable", "not_sold"):
        return seen[field] == expected
    text = seen["text"].casefold()
    if field == "text_has":
        return all(word.casefold() in text for word in expected)
    return not any(word.casefold() in text for word in expected)  # text_lacks


def score(cases: list[dict[str, Any]], timeout: float, watch: runs.FallbackWatch | None = None) -> list[dict[str, Any]]:
    """One pass over the cases; each result says which fields were wrong and what was seen."""
    from catalog_config import PROFILE
    from search import catalog_understanding as cu
    from store.product_store import ProductStore

    vocabulary = cu.open_vocabulary(ProductStore(PROFILE.db_path))
    results = []
    for case in cases:
        base = None
        for turn in case["turns"]:
            base = cu.merge_turn(cu.understand(turn, vocabulary, timeout=timeout, base=base), base, {})
        seen = _observed(base, cu.semantic_query(base))
        wrong = runs.score_case(FIELDS, case["expect"], _passes, seen)
        results.append({
            "id": case["id"], "tags": case["tags"], "split": case["split"], "turns": case["turns"],
            "checked": list(case["expect"]), "wrong": wrong,
            "expected": {f: case["expect"][f] for f in wrong}, "seen": seen,
            "fallbacks": watch.take() if watch else [],
        })
    return results


def run(rules_only: bool = False, set_name: str = "all", split: str = "all", tags: list[str] | None = None,
        repeat: int = 1, timeout: float = 6.0) -> dict[str, Any]:
    from search import catalog_understanding as cu

    datasets = SETS[set_name]
    cases = runs.load_cases(datasets, split, tags, original_only=set_name == "original")
    if not rules_only:
        runs.pin_primary_provider()
    meta = runs.run_metadata(datasets, uses_model=not rules_only, mode="rules" if rules_only else "model",
                             set=set_name, split=split, tags=tags or [], timeout_s=timeout, cases=len(cases))
    passes = []
    for _ in range(1 if rules_only else repeat):
        cu._call_model.cache_clear()  # each repeat asks the model again
        if rules_only:
            with patch.object(cu, "_call_model", side_effect=TimeoutError("rules only")):
                results, fallbacks, usage = score(cases, timeout), [], {}
        else:
            with runs.watch_fallbacks() as watch, runs.count_usage() as usage:
                results = score(cases, timeout, watch)
                fallbacks = [event for r in results for event in r["fallbacks"]]
        passes.append({"tally": runs.tally(results, FIELDS), "fallbacks": fallbacks, "usage": dict(usage),
                       "results": results})
    return {"meta": meta, "summary": runs.summarize_repeats(passes), "runs": passes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rules", action="store_true", help="Disable the model to score the fallback path.")
    parser.add_argument("--set", dest="set_name", choices=sorted(SETS), default="all")
    parser.add_argument("--split", choices=("all", "dev", "test"), default="all")
    parser.add_argument("--tag", action="append", help="Only cases with this tag (repeatable).")
    parser.add_argument("--repeat", type=int, default=1, help="Model runs to repeat, to see how stable the score is.")
    parser.add_argument("--timeout", type=float, default=6.0, help="Per-turn model timeout; the app uses 6 s.")
    parser.add_argument("--allow-fallback", action="store_true", help="Exit 0 even if some turns fell back.")
    parser.add_argument("--out", type=Path, help="Write the full report as JSON.")
    args = parser.parse_args()
    load_env()
    runs.require_amazon()
    report = run(args.rules, args.set_name, args.split, args.tag, max(1, args.repeat), args.timeout)
    last = report["runs"][-1]
    print(json.dumps({"meta": report["meta"], "summary": report["summary"], **last["tally"]}, indent=1, ensure_ascii=False))
    for result in last["results"]:
        if result["wrong"]:
            seen = {k: result["seen"][k] for k in result["wrong"] if k in result["seen"]}
            if "features_has" in result["wrong"]:
                seen["features"] = result["seen"]["features"]
            print(f"- {result['id']} {result['turns']}: expected={result['expected']} seen={seen}")
    runs.write_report(args.out, report)
    if report["summary"]["fallbacks"] and not args.allow_fallback:
        sys.exit(f"{report['summary']['fallbacks']} turns were not answered by the model; the score is not a model score.")


if __name__ == "__main__":
    main()
