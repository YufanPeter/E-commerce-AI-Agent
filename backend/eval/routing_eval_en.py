"""Score English turn routing on the Amazon catalog: the tool and the arguments it acts on.

Each case builds a conversation state (results on screen, focus, cart, a waiting
question, earlier visits), then asks the orchestrator how it would handle the message.
No tool runs.

    CARTPILOT_CATALOG=amazon python -m eval.routing_eval_en [--set all|legacy|generated]
        [--split all|dev|test] [--tag TAG ...] [--repeat N] [--out report.json]

Runs use only the primary provider; a turn the router model did not answer is counted
and makes the run exit non-zero unless --allow-fallback.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Callable

from eval._common import DATASETS_DIR, load_env
from eval import _model_run as runs

FIELDS = (
    "tool", "positions", "cart_action", "cart_item", "quantity", "size_step", "clear", "cheaper", "whole_order",
    "history_item", "history_search", "history_conversation",
)
SETS = {
    "original": ["amazon_routing_cases.json"],  # the first 59 cases only, to compare with runs from then
    "legacy": ["amazon_routing_cases.json"],
    "generated": ["amazon_routing_cases_gen.json"],
    "all": ["amazon_routing_cases.json", "amazon_routing_cases_gen.json"],
}


def _lists(fixtures: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Product lists by name; the hand-written set has only the speakers list."""
    return fixtures.get("lists") or {"speakers": {
        "query": "Bluetooth speakers", "sub_category": "Bluetooth Speakers", "noun": "Bluetooth speakers",
        "items": fixtures["speakers"],
    }}


def build_session(state: dict[str, Any], fixtures: dict[str, Any]) -> Any:
    from agent.session import AgentSession

    session = AgentSession()
    for role, text in state.get("history", []):
        (session.add_user if role == "user" else session.add_assistant)(text)
    shown = state.get("list")
    spec = _lists(fixtures)["speakers" if shown is True or not shown else shown]
    items = [{"product_id": pid, "title": title} for pid, title in spec["items"]]
    tshirt_id, tshirt_title = fixtures["tshirt"]
    if shown:
        if not state.get("history"):
            session.add_user(spec["query"])
        session.add_assistant(f"Here are five {spec['noun']}: " + "; ".join(i["title"] for i in items))
        session.remember_search({"original_query": spec["query"], "sub_category": spec["sub_category"]}, items)
    if state.get("focus"):
        session.task.focus_on(items[state["focus"] - 1]["product_id"])
    if state.get("cart_view"):
        session.task.show("cart", [{"product_id": pid, "title": title} for pid, title in fixtures["cart"]])
        session.add_assistant("Your cart: 1. " + fixtures["cart"][0][1] + " 2. " + fixtures["cart"][1][1])
    if state.get("last_added"):
        session.task.added_to_cart(tshirt_id, "sim_eval_sku")
        session.add_assistant(f"Added {tshirt_title} (S, White) to your cart.")
    if state.get("pending") == "cart_sku":
        session.task.ask("cart_sku", {"product_id": tshirt_id, "title": tshirt_title, "quantity": 1, "selected": {}, "resolution": {}})
        session.add_assistant(f"Which size and color of {tshirt_title}? Sizes XS-XXL; colors White, Beige, Gray.")
    if state.get("pending") == "cart_pick":
        session.task.ask("cart_pick", {"candidates": items[:2], "quantity": 1})
        session.add_assistant(f"Which one should I add? 1. {items[0]['title']} 2. {items[1]['title']}")
    if state.get("trail"):
        trail = fixtures["trail"]
        session.product_trail = [dict(item) for item in trail["products"]]
        session.search_trail = [dict(item) for item in trail["searches"]]
        session.conversation_trail = [dict(item) for item in trail["conversations"]]
    return session


def _passes(field: str, expected: Any, seen: dict[str, Any]) -> bool:
    if field == "tool":
        return seen["tool"] in expected
    if field == "clear":
        return sorted(seen.get("clear") or []) == sorted(expected)
    if field in ("cheaper", "whole_order"):
        return bool(seen.get(field)) == expected
    if field == "size_step":
        return int(seen.get("size_step") or 0) == expected
    return seen.get(field) == expected


def _trail_position(picked: Any, trail: list[dict[str, Any]]) -> int | None:
    """1-based position of a trail entry the slots carry, or None."""
    return next((i for i, item in enumerate(trail, start=1) if picked is not None and item == picked), None)


def decide_with_orchestrator(orchestrator: Any) -> Callable[[str, Any], dict[str, Any]]:
    """Normalize the orchestrator's decision and slots into the fields this eval checks."""

    def decide(message: str, session: Any) -> dict[str, Any]:
        decision, slots = orchestrator.decide(message, session, {"timings": {}})
        items = session.task.add_targets() if decision.tool == "cart" else session.task.active_view.items
        if "product_ids" in slots:
            ids = [i["product_id"] for i in items]
            positions = [ids.index(p) + 1 for p in slots["product_ids"] if p in ids]
        else:
            positions = [i + 1 for i in (slots.get("target") or {}).get("indices", [])]
        return {
            "tool": decision.tool,
            "positions": positions,
            "cart_action": slots.get("cart_action"),
            "cart_item": slots.get("cart_item"),
            "quantity": slots.get("quantity"),
            "size_step": (slots.get("spec_update") or {}).get("step", 0),
            "clear": (slots.get("constraint_ops") or {}).get("clear", []),
            "cheaper": slots.get("cheaper", False),
            "whole_order": slots.get("whole_order", False),
            "history_item": _trail_position(slots.get("history_product"), session.product_trail),
            "history_search": _trail_position(slots.get("history_search"), session.search_trail),
            "history_conversation": _trail_position(slots.get("history_conversation"), session.conversation_trail),
        }

    return decide


def score(cases: list[dict[str, Any]], decide: Callable[[str, Any], dict[str, Any]],
          watch: runs.FallbackWatch | None = None) -> list[dict[str, Any]]:
    fixtures = {name: json.loads((DATASETS_DIR / name).read_text(encoding="utf-8"))["fixtures"]
                for name in {case["dataset"] for case in cases}}
    results = []
    for case in cases:
        session = build_session(case["state"], fixtures[case["dataset"]])
        session.add_user(case["message"])
        seen = decide(case["message"], session)
        wrong = runs.score_case(FIELDS, case["expect"], _passes, seen)
        results.append({
            "id": case["id"], "tags": case["tags"], "split": case["split"], "message": case["message"],
            "checked": list(case["expect"]), "wrong": wrong,
            "expected": {f: case["expect"][f] for f in wrong}, "seen": seen,
            "fallbacks": watch.take() if watch else [],
        })
    return results


def run(set_name: str = "all", split: str = "all", tags: list[str] | None = None, repeat: int = 1,
        decide: Callable[[str, Any], dict[str, Any]] | None = None) -> dict[str, Any]:
    from agent import intent_router

    datasets = SETS[set_name]
    cases = runs.load_cases(datasets, split, tags, original_only=set_name == "original")
    uses_model = decide is None
    if uses_model:
        from agent.orchestrator import Agent as Orchestrator

        runs.pin_primary_provider()
        decide = decide_with_orchestrator(Orchestrator())
    meta = runs.run_metadata(datasets, uses_model=uses_model, set=set_name, split=split, tags=tags or [], cases=len(cases))
    passes = []
    for _ in range(repeat):
        intent_router.clear_route_cache()  # each repeat asks the router again
        with runs.watch_fallbacks() as watch, runs.count_usage() as usage:
            results = score(cases, decide, watch)
        passes.append({"tally": runs.tally(results, FIELDS), "fallbacks": [event for r in results for event in r["fallbacks"]],
                       "usage": dict(usage), "results": results})
    return {"meta": meta, "summary": runs.summarize_repeats(passes), "runs": passes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", dest="set_name", choices=sorted(SETS), default="all")
    parser.add_argument("--split", choices=("all", "dev", "test"), default="all")
    parser.add_argument("--tag", action="append", help="Only cases with this tag (repeatable).")
    parser.add_argument("--repeat", type=int, default=1, help="Runs to repeat, to see how stable the score is.")
    parser.add_argument("--allow-fallback", action="store_true", help="Exit 0 even if the router fell back.")
    parser.add_argument("--out", type=Path, help="Write the full report as JSON.")
    args = parser.parse_args()
    load_env()
    runs.require_amazon()
    report = run(args.set_name, args.split, args.tag, max(1, args.repeat))
    last = report["runs"][-1]
    print(json.dumps({"meta": report["meta"], "summary": report["summary"], **last["tally"]}, indent=1, ensure_ascii=False))
    for result in last["results"]:
        if result["wrong"]:
            seen = {k: result["seen"].get(k) for k in result["wrong"]}
            print(f"- {result['id']}: {result['message']!r} expected={result['expected']} seen={seen}")
    runs.write_report(args.out, report)
    if report["summary"]["fallbacks"] and not args.allow_fallback:
        sys.exit(f"{report['summary']['fallbacks']} turns were not routed by the model; the score is not a model score.")


if __name__ == "__main__":
    main()
