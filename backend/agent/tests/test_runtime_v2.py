"""Offline model boundary, real orchestration, scheduling, validation and publication."""

import json
from collections import Counter
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from agent.intent_router import IntentDecision
from agent.orchestrator import Agent
from agent.session import AgentSession
from agent.tools.base import ToolResult
from runtime.contracts import Issue, Patch, Pick, Plan, Step
from runtime.planner import plan_shopping
from runtime.validators import validate_plan
from store.product_store import ProductSku

QUERY = "键盘和鼠标各一个，总预算不超过100元，选最便宜的组合"


def make_plan(categories=("键盘", "鼠标")):
    bundle = len(categories) > 1
    goal = {
        "currency": "CNY",
        "strict": False,
        "budget_minor": 10000,
        "count": 1 if bundle else 2,
        "objective": "cheapest",
        "preferences": [],
        "items": [
            {"category": c, "quantity": 1, "required": [], "excluded": []}
            for c in categories
        ],
    }
    steps = []
    for i, c in enumerate(categories):
        steps.extend(
            [
                {"op": "search", "id": f"s{i}", "deps": [], "query": c, "item": i},
                {"op": "details", "id": f"d{i}", "deps": [f"s{i}"], "item": i},
            ]
        )
    steps.extend(
        [
            {
                "op": "bundle" if bundle else "compare",
                "id": "join",
                "deps": [f"d{i}" for i in range(len(categories))],
            },
            {"op": "select", "id": "pick", "deps": ["join"]},
        ]
    )
    return Plan(goal=goal, steps=steps)


def detail(pid, cat, price, stock=3):
    sku = ProductSku("sku" + pid, pid, {}, price, stock, "active")
    return SimpleNamespace(
        product_id=pid,
        title=cat + pid,
        sub_category=cat,
        brand="",
        skus=[sku],
        attributes={},
        reviews=[SimpleNamespace(content="戴着很舒适", source_index=1)],
    )


@pytest.fixture
def shopping(monkeypatch):
    monkeypatch.setenv("CARTPILOT_RUNTIME_V2", "1")
    monkeypatch.setenv("CARTPILOT_STRUCTURED_GOAL", "0")  # Legacy Plan model fixture
    agent = Agent()
    plan = make_plan()
    monkeypatch.setattr(
        "agent.orchestrator.route",
        lambda q, s: IntentDecision("recommend", q, "high", "", execution_mode="plan"),
    )
    monkeypatch.setattr("runtime.llm_planner.ask", Mock(return_value=plan))
    patch = Mock(return_value=Patch(search_id="s1", query="便宜鼠标", top_k=8))
    monkeypatch.setattr("runtime.llm_planner.revise", patch)
    catalog = {
        "键盘": detail("a", "键盘", 72),
        "鼠标": detail("b", "鼠标", 35),
        "便宜鼠标": detail("c", "鼠标", 24),
    }
    calls = Counter()
    barrier = Barrier(2, timeout=3)

    def search(q, session, slots):
        calls[q] += 1
        if q in ("键盘", "鼠标") and calls[q] == 1:
            barrier.wait()
        d = catalog[q]
        assert slots["runtime_branch"]
        cards = [{"product_id": d.product_id, "title": d.title}]
        assert not session.recall_hits()
        session.remember_search({}, cards)
        return ToolResult("recommend", {"products": cards})

    monkeypatch.setattr(agent._tools["recommend"], "run", search)
    monkeypatch.setattr(
        agent._tools["compare"],
        "load_details",
        lambda ids: [d for d in catalog.values() if d.product_id in ids],
    )
    return agent, calls, patch, catalog, plan


@pytest.mark.parametrize("stream", [False, True])
def test_budget_repair_and_publish_once(shopping, stream):
    agent, calls, patch, _, _ = shopping
    session = AgentSession()
    if stream:
        events = list(agent.handle_turn_stream(QUERY, session))
        results = [e["data"]["payload"] for e in events if e["type"] == "tool_result"]
        assert len(results) == 1
        payload = results[0]
        trace = events[-1]["data"]["trace"]
    else:
        reply = agent.handle_turn(QUERY, session)
        payload, trace = reply.tool_result.payload, reply.trace
    assert trace["runtime"]["status"] == "completed"
    assert trace["runtime"]["issues"][0]["minimum_minor"] == 10700
    assert trace["runtime"]["replan_count"] == 1
    assert calls == {"键盘": 1, "鼠标": 1, "便宜鼠标": 1}
    assert patch.call_count == 1
    assert payload["bundle"]["total_minor"] == 9600
    assert [h["product_id"] for h in session.recall_hits()] == ["a", "c"]
    assert session.task.active_view.version == 1
    assert [g["products"][0]["sku_id"] for g in payload["groups"]] == ["skua", "skuc"]


@pytest.mark.parametrize(
    "failure", ["cycle", "unknown", "budget", "category", "quantity", "join"]
)
def test_bad_plan_rejected(failure):
    p = make_plan()
    if failure == "cycle":
        p.steps[0].deps.append("join")
    if failure == "unknown":
        p.steps[0].deps.append("unknown")
    if failure == "budget":
        p = p.model_copy(
            update={"goal": p.goal.model_copy(update={"budget_minor": 100})}
        )
    if failure == "category":
        p.goal.items.pop()
    if failure == "quantity":
        p = p.model_copy(update={"goal": p.goal.model_copy(update={"count": 3})})
    if failure == "join":
        p.steps[-2].deps.pop()
    with pytest.raises(Issue):
        validate_plan(p, QUERY, "CNY")


def test_no_writes_or_changed_budget():
    with pytest.raises(ValidationError):
        Step(op="cart", id="x", deps=[])
    with pytest.raises(ValidationError):
        Patch(search_id="s0", query="test", top_k=3, budget_minor=99999)
    assert plan_shopping("Find and compare three mice under $1,000").maximum == 1000


@pytest.mark.parametrize(
    "failure", ["category", "stock", "repeated", "cancelled", "exhausted"]
)
def test_failure_keeps_prior_view(shopping, failure):
    agent, calls, patch, catalog, _ = shopping
    if failure == "category":
        catalog["鼠标"] = detail("b", "装饰画", 5)
        catalog["便宜鼠标"] = detail("c", "U盘", 5)
    if failure == "stock":
        catalog["鼠标"] = detail("b", "鼠标", 5, 0)
        catalog["便宜鼠标"] = detail("c", "鼠标", 5, 0)
    if failure in {"repeated", "exhausted"}:
        catalog["便宜鼠标"] = detail("c", "鼠标", 36)
    if failure == "exhausted":
        patch.side_effect = [
            Patch(search_id="s1", query="便宜鼠标", top_k=k) for k in (7, 9)
        ]
    session = AgentSession()
    if failure == "cancelled":
        session.is_cancelled = lambda: True
    before = session.persisted_memory()
    reply = agent.handle_turn(QUERY, session)
    assert reply.tool_result.tool_name == "clarify"
    assert session.persisted_memory() == before
    runtime = reply.trace["runtime"]
    if failure == "cancelled":
        assert not calls
    elif failure == "exhausted":
        assert runtime["replan_count"] == 2 and patch.call_count == 2
    else:
        assert runtime["status"] == "no_progress"
        assert (
            runtime["issues"][0]["code"]
            == {
                "stock": "insufficient_results",
                "category": "category_mismatch",
                "repeated": "over_budget",
            }[failure]
        )


@pytest.mark.parametrize(
    "price,strict,expected", [(28, False, 10000), (28, True, 9600), (27.99, True, 9999)]
)
def test_budget_boundary(shopping, price, strict, expected):
    agent, _, _, catalog, p = shopping
    catalog["鼠标"] = detail("b", "鼠标", price)
    if strict:
        from runtime import llm_planner

        llm_planner.ask.return_value = p.model_copy(
            update={"goal": p.goal.model_copy(update={"strict": True})}
        )
    reply = agent.handle_turn(
        QUERY.replace("不超过", "低于") if strict else QUERY, AgentSession()
    )
    assert reply.tool_result.payload["bundle"]["total_minor"] == expected


@pytest.mark.parametrize("good", [True, False])
def test_review_evidence_selection(shopping, monkeypatch, good):
    agent, _, _, _, _ = shopping
    p = make_plan(("耳机",))
    p = p.model_copy(update={"goal": p.goal.model_copy(update={"objective": "fit"})})
    p.steps.append(Step(id="e", op="evidence", item=0, deps=["d0"]))
    p.steps[2].deps.append("e")
    ds = [detail("a", "耳机", 15), detail("b", "耳机", 25)]
    cards = [{"product_id": d.product_id, "title": d.title} for d in ds]
    monkeypatch.setattr("runtime.llm_planner.ask", Mock(return_value=p))
    monkeypatch.setattr(
        "runtime.llm_planner.choose",
        lambda *a: Pick(option=0, evidence=["a:review:1" if good else "fake"]),
    )
    monkeypatch.setattr(
        agent._tools["recommend"],
        "run",
        Mock(return_value=ToolResult("recommend", {"products": cards})),
    )
    monkeypatch.setattr(agent._tools["compare"], "load_details", lambda ids: ds)
    table = [
        dict(card, price=d.skus[0].price, sku={"sku_id": d.skus[0].sku_id})
        for d, card in zip(ds, cards)
    ]
    monkeypatch.setattr(
        agent._tools["compare"],
        "compare_details",
        Mock(return_value=ToolResult("compare", {"comparison": {"products": table}})),
    )
    reply = agent.handle_turn("找两款100元以内耳机，结合评价选舒适的", AgentSession())
    assert reply.trace["runtime"]["status"] == (
        "completed" if good else "comparison_only"
    )
    assert bool(json.loads(reply.narrative).get("picks")) == good


@pytest.mark.parametrize("stream", [False, True])
def test_api_bundle(shopping, monkeypatch, stream):
    from fastapi.testclient import TestClient

    from api import main

    monkeypatch.setattr(main, "_get_agent", lambda: shopping[0])
    path = "/chat/stream" if stream else "/chat"
    result = TestClient(main.app).post(path, json={"query": QUERY}).raise_for_status()
    if stream:
        events = [e.splitlines() for e in result.text.split("\n\n") if e]
        payloads = [
            json.loads(e[1][6:])["payload"]
            for e in events
            if e[0] == "event: tool_result"
        ]
        assert len(payloads) == 1
        payload = payloads[0]
        data = json.loads(next(e[1][6:] for e in events if e[0] == "event: done"))
    else:
        data = result.json()
        payload = data["tool_result"]["payload"]
    assert data["trace"]["runtime"]["status"] == "completed"
    assert payload["bundle"]["total_minor"] == 9600


def test_real_schema_and_citation_scope(monkeypatch):
    from runtime import llm_planner

    options = [{"total_minor": 100, "facts": {"id:review:1": "quiet"}}]
    monkeypatch.setattr(
        llm_planner, "ask", Mock(return_value=Pick(option=0, evidence=["f0_0"]))
    )
    assert llm_planner.choose("quiet", options, 1).evidence == ["id:review:1"]
    llm_planner.ask.return_value = Pick(option=0, evidence=["f1_0"])
    with pytest.raises(Issue, match="invalid_citation"):
        llm_planner.choose("quiet", options, 1)


def test_normalize_duplicated_price():
    from runtime.llm_planner import normalize

    p = make_plan(("headphone",))
    p.goal.items[0].required.extend(["under $100", "wireless"])
    assert normalize(p).goal.items[0].required == ["wireless"]


def test_pending_never_plans(shopping, monkeypatch):
    session = AgentSession()
    session.task.ask("cart_pick", {})
    plan = Mock(side_effect=AssertionError)
    monkeypatch.setattr("runtime.llm_planner.plan", plan)
    assert shopping[0]._plan(QUERY, session, {"timings": {}}).runtime_plan is None
    plan.assert_not_called()


def test_combined_transaction_cannot_write_old_product(shopping, monkeypatch):
    agent = shopping[0]
    session = AgentSession()
    session.remember_search({}, [{"product_id": "old", "title": "old"}])
    monkeypatch.setattr(
        "agent.orchestrator.route", lambda q, s: IntentDecision("cart", q, "high", "")
    )
    write = Mock(side_effect=AssertionError)
    monkeypatch.setattr(agent._tools["cart"], "run", write)
    result = agent.handle_turn("帮我找一款键盘并加入购物车", session)
    assert result.tool_result.payload["reason"] == "mixed_action"
    write.assert_not_called()


def test_repair_invalid_graph_once(shopping):
    from runtime import llm_planner

    bad = make_plan()
    bad.steps[0].deps.append("join")
    llm_planner.ask.side_effect = [bad, bad]
    response = shopping[0].handle_turn(QUERY, AgentSession())
    assert response.trace["plan_errors"] == ["cycle", "cycle"]
    assert response.tool_result.tool_name == "clarify"
    assert not shopping[1]


def test_timeout_retries_only_failed_branch(shopping, monkeypatch):
    agent, _calls, _, _, _ = shopping
    run = agent._tools["recommend"].run
    attempts = Counter()

    def fail_once(q, session, slots):
        attempts[q] += 1
        if q == "键盘" and attempts[q] == 1:
            raise TimeoutError
        return run(q, session, slots)

    monkeypatch.setattr(agent._tools["recommend"], "run", fail_once)
    reply = agent.handle_turn(QUERY, AgentSession())
    assert reply.trace["runtime"]["status"] == "completed"
    assert attempts == {"键盘": 2, "鼠标": 1, "便宜鼠标": 1}


def test_empty_price_probe_can_switch_branch(shopping):
    agent, calls, patch, catalog, _ = shopping
    catalog["便宜鼠标"] = detail("c", "鼠标", 24, 0)
    catalog["便宜键盘"] = detail("d", "键盘", 60)
    patch.side_effect = [
        Patch(search_id="s1", query="便宜鼠标", top_k=8),
        Patch(search_id="s0", query="便宜键盘", top_k=10),
    ]
    reply = agent.handle_turn(QUERY, AgentSession())
    assert reply.trace["runtime"]["status"] == "completed"
    assert patch.call_args_list[0].args[1]["unit_ceilings_minor"]["s1"] == 2800
    assert patch.call_args_list[1].args[1]["failed_search"] == "s1"
    assert calls["鼠标"] == 2
    assert reply.tool_result.payload["bundle"]["total_minor"] == 9500


def test_requested_pick_cannot_stop_at_compare():
    p = make_plan(("headphone",))
    p = p.model_copy(
        update={
            "goal": p.goal.model_copy(update={"objective": "compare"}),
            "steps": p.steps[:-1],
        }
    )
    validate_plan(p, "Compare two headphones, don't recommend one", "CNY")
    with pytest.raises(Issue, match="recommendation_requires_select"):
        validate_plan(p, "Compare two headphones and recommend one", "CNY")


def test_citation_repair_only_sees_chosen_product(monkeypatch):
    from runtime import llm_planner

    options = [{"total_minor": 100, "facts": {f"{k}:review:1": k}} for k in ("a", "b")]
    model = Mock(
        side_effect=[
            Pick(option=1, evidence=["f0_0"]),
            Pick(option=1, evidence=["f1_0"]),
        ]
    )
    monkeypatch.setattr(llm_planner, "ask", model)
    assert llm_planner.choose("commute", options, 10).evidence == ["b:review:1"]
    assert [x["index"] for x in model.call_args.args[2]["options"]] == [1]


def test_strategy_changes_ranking_and_reserves_budget_options():
    from search.strategy import Strategy

    a, b, c = [
        SimpleNamespace(
            product_id=k, title=t, rating={"average": r, "count": 100}, evidence=[]
        )
        for k, t, r in [("a", "basic", 2), ("b", "portable", 3), ("c", "standard", 4.9)]
    ]
    prices = {"a": 5, "b": 9, "c": 8}
    assert Strategy("cheapest").rank([c, b, a], prices, 2)[0] == a
    assert Strategy("value").rank([a, b, c], prices, 2)[0] == c
    assert Strategy("fit", preferences=("portable",), budget=10, bundle=True).rank(
        [c, b, a], prices, 2
    ) == [b, a]


def test_new_comparison_needs_candidate_search(shopping, monkeypatch):
    agent, _, _, _, plan = shopping
    monkeypatch.setattr(
        "agent.orchestrator.route",
        lambda q, s: IntentDecision("compare", q, "high", ""),
    )
    planner = Mock(return_value=plan)
    monkeypatch.setattr("runtime.llm_planner.plan", planner)
    trace = {"timings": {}}
    agent._plan("Compare two mice under $25 and recommend one", AgentSession(), trace)
    assert trace["route_adjustment"] == "comparison_needs_candidates"
    agent._plan("Compare these two", AgentSession(), {"timings": {}})
    planner.assert_called_once()


def test_value_explanation_uses_actual_price_difference():
    from runtime.workflow import value_summary

    chosen = SimpleNamespace(
        key="a", cost=599, card={"rating": {"average": 4.3, "count": 9295}}
    )
    other = SimpleNamespace(key="b", cost=799)
    summary = value_summary(chosen, [chosen, other], "USD", True)
    assert "4.3/5" in summary and "9,295" in summary and "USD 2.00 less" in summary


def test_category_alias_and_accessory_boundary(monkeypatch):
    import re

    from runtime import validators

    vocab = SimpleNamespace(
        patterns={"Hair Brushes": re.compile(r"hair ?brush(?:es)?", re.IGNORECASE)},
        expand=lambda labels: labels,
    )
    monkeypatch.setattr(validators, "_taxonomy", lambda: vocab)
    brush = SimpleNamespace(
        catalog_source={"dataset": "test"}, sub_category="Hair Brushes"
    )
    assert validators.category_ok("hair brush", brush)
    assert validators.category_ok("hairbrush", brush)
    brush.sub_category = "Hair Brush Cases"
    assert not validators.category_ok("hair brush", brush)


def test_review_passage_keeps_late_complaint():
    from runtime.ranking import review_passages

    d = detail("a", "speaker", 19)
    d.reviews[0].content = (
        "Great sound. " * 34 + "But the battery only lasted one hour."
    )
    passage = review_passages(d, ["long battery life"])["a:review:1"]
    assert "only lasted one hour" in passage and passage in d.reviews[0].content


@pytest.mark.parametrize(
    "indices,expected", [([2, 0, 1], ["c", "a", "b"]), ([2, 2, 4], ["a", "b", "c"])]
)
def test_context_ranks_full_pool_before_comparison(monkeypatch, indices, expected):
    from runtime.bundle import Candidate
    from runtime.ranking import Ranking, rank_offers
    from runtime.scheduler import TaskState

    plan = make_plan(("speaker",))
    state = TaskState(
        plan.model_copy(
            update={
                "goal": plan.goal.model_copy(
                    update={"objective": "fit", "preferences": ["battery life"]}
                )
            }
        )
    )
    ds = [detail(k, "speaker", 12) for k in "abc"]
    rows = [Candidate(0, d, d.skus[0], {}, 1) for d in ds]
    model = Mock(return_value=Ranking(order=indices))
    monkeypatch.setattr("runtime.llm_planner.ask", model)
    ranked, trace = rank_offers(state, "for a picnic", rows)
    assert len(model.call_args.args[2]["candidates"]) == 3
    assert [r.key for r in ranked] == expected
    assert trace["ranking"] == ("fallback" if indices[-1] == 4 else "context")


@pytest.mark.parametrize("accepted,first", [([], "b"), ([0], "a")])
def test_price_order_checks_function_before_price(monkeypatch, accepted, first):
    from runtime.bundle import Candidate
    from runtime.ranking import Identity, rank_offers
    from runtime.scheduler import TaskState

    plan = make_plan(("hair brush", "shampoo"))
    ds = [detail(k, "hair brush", price) for k, price in [("a", 3.49), ("b", 3.99)]]
    ds[0].title = "Scalp massager"
    rows = [Candidate(0, d, d.skus[0], {}, 1) for d in ds]
    model = Mock(
        return_value=Identity(primary_use="detangling", matching_indices=accepted)
    )
    monkeypatch.setattr("runtime.llm_planner.ask", model)
    ranked, trace = rank_offers(TaskState(plan), "Find the cheapest pair", rows)
    assert ranked[0].key == first
    assert trace["reviewed"] == 1
    assert model.call_args.args[2]["uncertain"] == [
        {"index": 0, "title": "Scalp massager"}
    ]


def test_feedback_changes_retrieval_without_changing_budget(monkeypatch):
    from runtime.quality import Verdict, validate_fit
    from runtime.replanner import repair
    from runtime.scheduler import TaskState
    from search.retrieval_plan import RetrievalPlan

    plan = make_plan(("headphone",))
    goal = plan.goal.model_copy(update={"objective": "fit", "preferences": ["comfort"]})
    state = TaskState(plan.model_copy(update={"goal": goal}))
    chosen = SimpleNamespace(
        item=0, key="a", detail=detail("a", "headphone", 20), card={}
    )
    model = Mock(
        return_value=Verdict(supported=False, item=0, gap="no comfort evidence")
    )
    monkeypatch.setattr("runtime.llm_planner.ask", model)
    with pytest.raises(Issue, match="quality_gap") as exc:
        validate_fit(state, "headphone for commuting", [chosen], {}, "comfortable")
    patch = Patch(
        search_id="s0",
        query="headphone",
        top_k=5,
        retrieval=RetrievalPlan(mode="reviews", aspects=["comfort"]),
    )
    revise = Mock(return_value=patch)
    monkeypatch.setattr("runtime.llm_planner.revise", revise)
    repair(state, "headphone for commuting", exc.value)
    assert revise.call_args.args[1]["gap"] == "no comfort evidence"
    assert state.plan.steps[0].retrieval.mode == "reviews"
    assert state.plan.goal == goal
    assert state.version == 2


def test_graph_citations_keep_product_scope(monkeypatch):
    from runtime import llm_planner
    from runtime.ranking import graph_facts

    row = SimpleNamespace(
        key="p1",
        card={
            "graph_evidence": [
                {
                    "relation": "PRAISED_FOR",
                    "value": "comfort",
                    "quote": "soft",
                    "source": "r1",
                }
            ]
        },
    )
    facts = graph_facts(row)
    assert "soft" in facts["p1:graph:0"]
    monkeypatch.setattr(
        llm_planner, "ask", Mock(return_value=Pick(option=0, evidence=["f0_0"]))
    )
    picked = llm_planner.choose(
        "comfortable", [{"facts": facts, "total_minor": 100}], 1
    )
    assert picked.evidence == ["p1:graph:0"]


def test_failed_quality_audit_retrieves_again_before_publishing(shopping, monkeypatch):
    from runtime.quality import Verdict
    from search.retrieval_plan import RetrievalPlan

    agent, _, revise, _, _ = shopping
    plan = make_plan(("耳机",))
    plan = plan.model_copy(
        update={
            "goal": plan.goal.model_copy(
                update={"objective": "fit", "preferences": ["comfort"]}
            )
        }
    )
    revise.return_value = Patch(
        search_id="s0",
        query="耳机",
        top_k=5,
        retrieval=RetrievalPlan(mode="reviews", aspects=["comfort"]),
    )
    monkeypatch.setattr(
        "runtime.llm_planner.ask",
        Mock(
            side_effect=[
                plan,
                Verdict(supported=False, item=0, gap="no comfort evidence"),
                Verdict(supported=True, item=0, gap=""),
            ]
        ),
    )
    monkeypatch.setattr(
        "runtime.llm_planner.choose",
        Mock(
            side_effect=[
                Pick(option=0, evidence=["a:title"]),
                Pick(option=0, evidence=["c:graph:0"]),
            ]
        ),
    )
    products = {k: detail(k, "耳机", 20) for k in "abc"}
    modes = []

    def search(query, session, slots):
        directive = slots["strategy"].retrieval
        modes.append(directive.mode if directive else None)
        ids = "cb" if directive else "ab"
        cards = [{"product_id": k, "title": products[k].title} for k in ids]
        if directive:
            cards[0]["graph_evidence"] = [
                {
                    "relation": "PRAISED_FOR",
                    "value": "comfort",
                    "quote": "comfortable",
                    "source": "r1",
                }
            ]
        return ToolResult("recommend", {"products": cards})

    def table(query, session, slots, details):
        return ToolResult(
            "compare",
            {
                "comparison": {
                    "products": [
                        {
                            "product_id": d.product_id,
                            "title": d.title,
                            "price": 20,
                            "sku": {"sku_id": d.skus[0].sku_id},
                        }
                        for d in details
                    ]
                }
            },
        )

    monkeypatch.setattr(agent._tools["recommend"], "run", search)
    monkeypatch.setattr(
        agent._tools["compare"], "load_details", lambda ids: [products[k] for k in ids]
    )
    monkeypatch.setattr(agent._tools["compare"], "compare_details", table)
    session = AgentSession()
    reply = agent.handle_turn("找两款100元以内耳机，选舒适的", session)
    assert modes == [None, "reviews"]
    assert reply.trace["runtime"]["status"] == "completed"
    assert reply.trace["runtime"]["issues"][0]["code"] == "quality_gap"
    assert list(reply.tool_result.payload["citations"]) == ["c:graph:0"]
    assert [hit["product_id"] for hit in session.recall_hits()] == ["c", "b"]


@pytest.mark.parametrize("question", [
    "Compare two headphones and tell me which to buy",
    "Find the best monitor for a future purchase",
    "对比两款咖啡机，哪款值得下单？",
])
def test_advice_keeps_read_only_route(shopping, monkeypatch, question):
    agent, _, _, _, plan = shopping
    planner = Mock(return_value=plan)
    monkeypatch.setattr("runtime.llm_planner.plan", planner)
    selected = agent._plan(question, AgentSession(), {"timings": {}})
    assert selected.runtime_plan is plan
    assert selected.decision.tool == "recommend"
    planner.assert_called_once()
