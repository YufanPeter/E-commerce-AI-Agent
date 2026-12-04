from __future__ import annotations

from collections import Counter, defaultdict
import json
import logging
import sqlite3

import pytest

from catalog_config import AMAZON_DB_PATH
from eval import _model_run as runs
from eval._common import DATASETS_DIR
from eval.retrieval_ablation_en import query_metrics

needs_catalog = pytest.mark.skipif(not AMAZON_DB_PATH.exists(), reason="needs the local Amazon catalog")


def _load(name: str) -> dict:
    return json.loads((DATASETS_DIR / name).read_text(encoding="utf-8"))


QUERY = _load("amazon_query_cases_gen.json")
ROUTING = _load("amazon_routing_cases_gen.json")
RETRIEVAL = _load("amazon_retrieval_cases.json")


def test_ids_are_unique_across_hand_written_and_generated_sets():
    for legacy, generated in (("amazon_query_cases.json", QUERY), ("amazon_routing_cases.json", ROUTING)):
        ids = [c["id"] for c in _load(legacy)["cases"]] + [c["id"] for c in generated["cases"]]
        assert len(ids) == len(set(ids)), legacy
    assert len({c["id"] for c in RETRIEVAL["cases"]}) == len(RETRIEVAL["cases"])


@pytest.mark.parametrize("data", [QUERY, ROUTING, RETRIEVAL], ids=["query", "routing", "retrieval"])
def test_each_tag_is_split_evenly_between_dev_and_test(data):
    by_tag: dict[str, Counter] = defaultdict(Counter)
    for case in data["cases"]:
        assert case["split"] in {"dev", "test"}
        by_tag[case["tags"][0]][case["split"]] += 1
    for tag, counts in by_tag.items():
        assert abs(counts["dev"] - counts["test"]) <= 1, tag


def test_brand_names_belong_to_one_listed_title():
    from eval.amazon_case_phrases import ROUTING_LISTS

    for name, spec in ROUTING_LISTS.items():
        titles = [title.casefold() for _, title in ROUTING["fixtures"]["lists"][name]["items"]]
        for position, brand in enumerate(spec["names"], start=1):
            assert [i for i, title in enumerate(titles, start=1) if brand.casefold() in title] == [position], (name, brand)


def test_named_products_sit_at_the_expected_positions():
    """'the Bose' or 'the K50' must name the product at the position the case expects."""
    from eval.amazon_case_phrases import ROUTING_LISTS

    checked = 0
    for case in ROUTING["cases"]:
        if case["tags"][0] not in {"detail_named", "add_named", "compare_named", "similar_cheaper"}:
            continue
        spec = ROUTING_LISTS[case["state"]["list"]]
        message = case["message"].casefold()
        named = {position for position, labels in enumerate(zip(spec["names"], spec["models"]), start=1)
                 if any(label.casefold() in message for label in labels)}
        assert named == set(case["expect"]["positions"]), (case["id"], named)
        checked += 1
    assert checked >= 12


def test_history_expectations_point_inside_the_trail():
    trail = ROUTING["fixtures"]["trail"]
    sizes = {"history_item": len(trail["products"]), "history_search": len(trail["searches"]),
             "history_conversation": len(trail["conversations"])}
    for case in ROUTING["cases"]:
        for field, size in sizes.items():
            value = case["expect"].get(field)
            assert value is None or 1 <= value <= size, case["id"]


def test_routing_sessions_build_for_every_state():
    from eval.routing_eval_en import build_session

    fixtures = {"amazon_routing_cases.json": _load("amazon_routing_cases.json")["fixtures"],
                "amazon_routing_cases_gen.json": ROUTING["fixtures"]}
    for name, data in (("amazon_routing_cases.json", _load("amazon_routing_cases.json")),
                       ("amazon_routing_cases_gen.json", ROUTING)):
        for case in data["cases"]:
            session = build_session(case["state"], fixtures[name])
            if case["state"].get("list"):
                assert len(session.task.active_view.items) in (2, 5)
            if case["state"].get("trail"):
                assert session.product_trail and session.search_trail and session.conversation_trail


def test_hand_written_list_state_is_unchanged():
    """The speakers list keeps the wording the 65 hand-written cases were labeled with."""
    from eval.routing_eval_en import build_session

    legacy = _load("amazon_routing_cases.json")["fixtures"]
    session = build_session({"list": True}, legacy)
    assert session.history[0].content == "Bluetooth speakers"
    assert session.history[1].content.startswith("Here are five Bluetooth speakers: Anker Soundcore 2")


def test_condensed_metrics_skip_unjudged_products():
    ranked = ["u1", "r1", "n1", "r2", "u2", "n2"]
    metrics = query_metrics(ranked, relevant={"r1", "r2", "r3"}, unjudged={"u1", "u2"})
    assert metrics["hit@1"] == 1.0  # u1 is dropped, so r1 leads
    assert metrics["p@5"] == pytest.approx(2 / 5)
    assert metrics["nr@5"] == pytest.approx(2 / 3)
    assert metrics["mrr"] == 1.0


def test_fallback_watch_counts_only_scoring_fallbacks():
    with runs.watch_fallbacks() as watch:
        logger = logging.getLogger("eval.test")
        logger.warning("Catalog query parsing fell back to rules: %r", TimeoutError())
        logger.warning("Router failed (%r), searching or asking to retry", RuntimeError())
        logger.warning("something unrelated")
    assert len(watch.events) == 2


def test_tally_and_repeat_summary():
    def result(case_id: str, wrong: list[str]) -> dict:
        return {"id": case_id, "tags": ["t"], "split": "test", "checked": ["tool"], "wrong": wrong}

    first = [result("a", []), result("b", ["tool"])]
    second = [result("a", []), result("b", [])]
    passes = [{"tally": runs.tally(r, ("tool",)), "fallbacks": [], "results": r} for r in (first, second)]
    assert passes[0]["tally"]["by_field"] == {"case": "1/2", "tool": "1/2"}
    summary = runs.summarize_repeats(passes)
    assert summary["case_accuracy"] == {"mean": 0.75, "min": 0.5, "max": 1.0}
    assert summary["unstable_cases"] == ["b"]


@needs_catalog
def test_generated_files_match_a_fresh_build():
    from eval.build_amazon_cases import _render, build

    for path, data in build(AMAZON_DB_PATH).items():
        assert path.read_text(encoding="utf-8") == _render(data), f"{path.name} is stale; run python -m eval.build_amazon_cases"


@needs_catalog
def test_expected_types_exist_in_the_catalog_vocabulary():
    from search.catalog_understanding import load_vocabulary

    with sqlite3.connect(f"file:{AMAZON_DB_PATH}?mode=ro", uri=True) as conn:
        vocabulary = load_vocabulary(conn)
    known = set(vocabulary.product_types)
    for case in QUERY["cases"]:
        for field in ("type", "excl_type"):
            assert set(case["expect"].get(field) or []) <= known, case["id"]
    for case in RETRIEVAL["cases"]:
        if case.get("criteria"):
            assert case["criteria"]["leaf"] in vocabulary.labels, case["id"]
