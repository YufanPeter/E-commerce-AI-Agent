"""Retrieval quality on the Amazon catalog, adding one recall channel at a time.

    CARTPILOT_CATALOG=amazon python -m eval.retrieval_ablation_en [--stages bm25,products,...]
        [--split all|dev|test] [--tag TAG ...] [--parser rules|model] [--out report.json]

Stages are cumulative: bm25 → +product vectors → +review vectors → +knowledge graph →
+rerank → production (adds recall of products whose listing confirms a wanted attribute).
Only bm25 runs without paid calls; vector stages embed each query and rerank calls the
rerank model. The graph stage needs a running Neo4j and is skipped (and reported) if absent.

Labels come from ``amazon_retrieval_cases.json`` criteria applied to the catalog database.
For measurement and ingredient queries, products without an observed listing value are
unjudged; they are removed from each ranking before scoring ("condensed" lists), so a
stage is neither rewarded nor punished for them. For feature queries a product is relevant
only when its listing confirms the feature, so those scores are a lower bound. Type and
type-plus-budget queries are settled by SQLite filters and mostly check for regressions;
compare stages on the other tags. Metrics per query:

- Hit@1, P@k (share of the top k that is relevant), nR@k = hits@k / min(k, relevant)
  (1.0 when the top k is as relevant as it can be), nDCG@10 and MRR.
- Out-of-catalog queries score a false accept when products come back without the search
  saying the item is not sold. A device the catalog lacks ("a tablet for my kid") is
  answered with its accessories and that note by design, and is counted separately.

The parser is pinned to rules by default so stages differ only in retrieval.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, closing
import json
import logging
import math
import os
from pathlib import Path
import sqlite3
import sys
from typing import Any
from unittest.mock import patch

from eval._common import load_env
from eval import _model_run as runs

DATASET = "amazon_retrieval_cases.json"
STAGES = ("bm25", "products", "reviews", "graph", "rerank", "production")
KS = (1, 5, 10)


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------


def judge(case: dict[str, Any], conn: sqlite3.Connection) -> tuple[set[str], set[str]]:
    """(relevant, unjudged) product ids for a case; everything else counts as not relevant."""
    from store.attribute_rules import WANTED_ATTRIBUTES
    from store.numeric_attributes import satisfies

    criteria = case.get("criteria")
    if not criteria:
        return set(), set()
    rows = conn.execute(
        """SELECT p.product_id, p.brand, r.min_price FROM products p JOIN product_price_ranges r USING (product_id)
           WHERE p.sub_category = ? AND p.status = 'active'""",
        (criteria["leaf"],),
    ).fetchall()
    brands = {b.casefold() for b in criteria.get("brands", [])}
    excluded = {b.casefold() for b in criteria.get("exclude_brands", [])}
    eligible = [
        pid for pid, brand, price in rows
        if (criteria.get("max_usd") is None or price <= criteria["max_usd"])
        and (not brands or brand.casefold() in brands) and brand.casefold() not in excluded
    ]

    def observed(pid: str, attributes: tuple[str, ...]) -> set[str]:
        marks = ",".join("?" * len(attributes))
        return {row[0] for row in conn.execute(
            f"SELECT value FROM product_attributes WHERE product_id = ? AND status = 'observed' AND attribute IN ({marks})",
            (pid, *attributes))}

    relevant, unjudged = set(), set()
    for pid in eligible:
        if "numeric" in criteria:
            attribute, op, limit = criteria["numeric"]
            verdict = satisfies(observed(pid, (attribute,)), op, float(limit))
        elif "free_of" in criteria:
            ingredient = criteria["free_of"]
            verdict = (True if ingredient in observed(pid, ("free_of",))
                       else False if ingredient in observed(pid, ("contains",)) else None)
        elif "feature" in criteria:
            # Listings never say what they lack, so silence cannot be judged either way; a product
            # counts only when its listing confirms the feature, which makes the score a lower bound.
            verdict = criteria["feature"] in observed(pid, tuple(WANTED_ATTRIBUTES))
        else:
            verdict = True
        if verdict is True:
            relevant.add(pid)
        elif verdict is None:
            unjudged.add(pid)
    return relevant, unjudged


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def query_metrics(ranked: list[str], relevant: set[str], unjudged: set[str]) -> dict[str, float]:
    ranking = [pid for pid in ranked if pid not in unjudged]
    hits = {k: sum(pid in relevant for pid in ranking[:k]) for k in KS}
    first = next((i for i, pid in enumerate(ranking, start=1) if pid in relevant), None)
    dcg = sum(1 / math.log2(i + 1) for i, pid in enumerate(ranking[:10], start=1) if pid in relevant)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(10, len(relevant)) + 1))
    return {
        "hit@1": float(hits[1] > 0),
        **{f"p@{k}": hits[k] / k for k in KS if k > 1},
        **{f"nr@{k}": hits[k] / min(k, len(relevant)) for k in KS},
        "ndcg@10": dcg / ideal if ideal else 0.0,
        "mrr": 1 / first if first else 0.0,
    }


def aggregate(rows: list[dict[str, Any]], stage: str) -> dict[str, Any]:
    scored = [r for r in rows if r["relevant"] and stage in r["stages"]]
    probes = [r for r in rows if r.get("out_of_catalog") and stage in r["stages"]]
    names = list(scored[0]["stages"][stage]["metrics"]) if scored else []
    summary: dict[str, Any] = {
        "queries": len(scored),
        **{name: round(sum(r["stages"][stage]["metrics"][name] for r in scored) / len(scored), 4) for name in names},
        # Products returned for something the catalog does not sell, without saying so.
        "out_of_catalog_false_accepts": f"{sum(bool(r['stages'][stage]['ids']) and not r['stages'][stage].get('instead_of') for r in probes)}"
                                        f"/{sum(not r['stages'][stage].get('instead_of') for r in probes)}",
        # Devices answered with their accessories plus a note that the device itself is not sold.
        "out_of_catalog_device_accessories": sum(bool(r["stages"][stage].get("instead_of")) for r in probes),
        "warnings": sum(len(r["stages"][stage]["warnings"]) for r in rows if stage in r["stages"]),
    }
    by_tag: dict[str, list[dict[str, Any]]] = {}
    for r in scored:
        by_tag.setdefault(r["tags"][0], []).append(r)
    summary["by_tag"] = {
        tag: {name: round(sum(r["stages"][stage]["metrics"][name] for r in members) / len(members), 4)
              for name in ("hit@1", "p@5", "nr@5", "ndcg@10")} | {"queries": len(members)}
        for tag, members in sorted(by_tag.items())
    }
    return summary


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


def _graph_ready(graph: Any) -> bool:
    """Whether the knowledge graph answers; a configured but stopped Neo4j counts as absent."""
    if graph is None:
        return False
    try:
        return bool(graph._ready())
    except Exception:  # noqa: BLE001 - any connection error means the stage cannot run
        return False


class _Warnings(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage()[:200])


def run(stages: tuple[str, ...] = STAGES, split: str = "all", tags: list[str] | None = None,
        parser: str = "rules") -> dict[str, Any]:
    from catalog_config import PROFILE
    from search import catalog_understanding as cu
    from search.catalog_search import CatalogSearchService

    os.environ["RERANK_BUDGET_MS"] = "0"  # score the reranker's order, not what a time budget left
    cases = runs.load_cases([DATASET], split, tags)
    pending = [c for c in cases if c.get("judgment") == "pending"]
    cases = [c for c in cases if c.get("judgment") != "pending"]
    service = CatalogSearchService()
    product, review, graph = service._product_index, service._review_index, service.graph
    graph_ready = _graph_ready(graph)
    skipped = {}
    if "graph" in stages and not graph_ready:
        skipped["graph"] = "Neo4j is not configured or not reachable"
    if {"products", "reviews"} & set(stages) and (product is None or review is None):
        skipped["vectors"] = "the Chroma index is missing"
    if parser == "model":
        runs.pin_primary_provider()
    meta = runs.run_metadata([DATASET], uses_model=parser == "model" or bool({"products", "reviews", "rerank", "production"} & set(stages)),
                             stages=list(stages), skipped=skipped, parser=parser, split=split, tags=tags or [],
                             cases=len(cases), pending_semantic_cases=len(pending))
    order = [s for s in STAGES if s in stages and s not in skipped]
    watch = _Warnings()
    logging.getLogger().addHandler(watch)
    rows = []
    try:
        with closing(sqlite3.connect(f"file:{PROFILE.db_path}?mode=ro", uri=True)) as conn:
            for case in cases:
                relevant, unjudged = judge(case, conn)
                if case.get("criteria") and not relevant:
                    raise ValueError(f"{case['id']}: no relevant products; check the criteria")
                with ExitStack() as stack:
                    if parser == "rules":
                        stack.enter_context(patch.object(cu, "_call_model", side_effect=TimeoutError("rules only")))
                    parsed = cu.understand(case["query"], service.vocabulary)
                row = {"id": case["id"], "tags": case["tags"], "split": case["split"], "query": case["query"],
                       "out_of_catalog": bool(case.get("out_of_catalog")), "relevant": len(relevant),
                       "unjudged": len(unjudged), "stages": {}}
                for stage in order:
                    level = STAGES.index(stage)
                    service._product_index = product if level >= 1 else None
                    service._review_index = review if level >= 2 else None
                    service.graph = graph if level >= 3 and graph_ready else None
                    os.environ["USE_RERANK"] = "1" if level >= 4 else "0"
                    watch.messages.clear()
                    with ExitStack() as stack:
                        if level < 5:
                            stack.enter_context(patch.object(service, "_confirmed_recall", return_value=[]))
                        outcome = service.search(case["query"], top_k_products=10, parsed=parsed)
                    ids = [hit.product_id for hit in outcome.hits]
                    row["stages"][stage] = {
                        "ids": ids, "warnings": list(watch.messages),
                        # A device the catalog does not sell is answered with its accessories and says so.
                        "instead_of": getattr(outcome.parsed, "instead_of", None),
                        "metrics": query_metrics(ids, relevant, unjudged) if relevant else {},
                    }
                rows.append(row)
    finally:
        logging.getLogger().removeHandler(watch)
        service._product_index, service._review_index, service.graph = product, review, graph
    return {"meta": meta, "summary": {stage: aggregate(rows, stage) for stage in order}, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stages", default=",".join(STAGES), help=f"Comma-separated subset of {','.join(STAGES)}.")
    parser.add_argument("--split", choices=("all", "dev", "test"), default="all")
    parser.add_argument("--tag", action="append", help="Only cases with this tag (repeatable).")
    parser.add_argument("--parser", choices=("rules", "model"), default="rules")
    parser.add_argument("--out", type=Path, help="Write the full report as JSON.")
    args = parser.parse_args()
    stages = tuple(s.strip() for s in args.stages.split(",") if s.strip())
    unknown = set(stages) - set(STAGES)
    if unknown:
        sys.exit(f"Unknown stages: {sorted(unknown)}")
    load_env()
    runs.require_amazon()
    report = run(stages, args.split, args.tag, args.parser)
    print(json.dumps({"meta": report["meta"], "summary": report["summary"]}, indent=1, ensure_ascii=False))
    runs.write_report(args.out, report)


if __name__ == "__main__":
    main()
