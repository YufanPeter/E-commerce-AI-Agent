"""Exercise the shared goal boundary, batch planner and real scheduler."""
from unittest.mock import Mock

import pytest

from agent import goal_understanding
from agent.goal_verification import Audit, risks
from agent.tests.test_bound_plan import goal
from agent.tests.test_runtime_v2 import detail, make_plan, shopping  # noqa: F401
from agent.tests.test_runtime_v3 import BODY, KEY, reopen
from runtime import llm_planner
from runtime.bundle import Candidate, combinations, validate_selection
from runtime.contracts import Issue, Plan, StepGraph
from runtime.goal_binding import project
from runtime.validators import validate_plan


def test_audit_repair(monkeypatch):
    before = goal(("手表",))
    after = goal(("手表",), total_budget=dict(source="explicit", max_minor=9000, max_inclusive=False))
    ask = Mock(side_effect=[before, Audit(valid=False, discrepancy="exclusive 90"),
                            after, Audit(valid=True, discrepancy="")])
    monkeypatch.setattr(goal_understanding, "ask", ask)
    trace = {}
    assert goal_understanding.understand_goal("低于90元的手表", trace=trace) == after
    assert trace["attempts"] == 2
    assert ask.call_args_list[2].args[2]["validation_error"]["correction"] == "exclusive 90"


def test_risks():
    target = goal(("手表",))
    assert risks("低于100元", target, None)
    assert not risks("最多100元", target, None)
    assert risks("please get 3 watches", target, None)
    with pytest.raises(Issue, match="wrong_currency"):
        risks("under $100", target, None)


def graph(_, prompt, data):
    categories = [i["category"] for i in data["structured_goal"]["items"]]
    assert 2 <= len(categories) <= 4
    return StepGraph(steps=make_plan(categories).steps)


@pytest.mark.parametrize("size", range(5, 13))
def test_batch_indices_and_roundtrip(size, monkeypatch):
    source = goal(tuple(f"品类{i}" for i in range(size)))
    monkeypatch.setattr(llm_planner, "ask", graph)
    trace = {}
    result = llm_planner.plan_goal(source, trace)
    saved = Plan.model_validate_json(result.model_dump_json())
    validate_plan(saved, "", "CNY")
    assert saved.goal.structured == source
    assert len(trace["planning_batches"]) == (size + 3) // 4
    assert [s.item for s in saved.steps if s.op == "search"] == list(range(size))
    assert [s.op for s in saved.steps if s.op in ("bundle", "select")] == ["bundle", "select"]


def test_resume_across_batches(shopping, monkeypatch, tmp_path):
    agent, calls, _, catalog, _ = shopping
    monkeypatch.delenv("CARTPILOT_STRUCTURED_GOAL")
    categories = tuple(f"品类{i}" for i in range(8))
    catalog.update({c: detail(f"p{i}", c, 10) for i, c in enumerate(categories)})
    read = Mock(side_effect=[goal(categories), Audit(valid=True, discrepancy="")])
    monkeypatch.setattr(goal_understanding, "ask", read)
    steps = Mock(side_effect=graph)
    monkeypatch.setattr(llm_planner, "ask", steps)
    db = tmp_path / "state.db"
    with monkeypatch.context() as limited:
        limited.setenv("CARTPILOT_RUNTIME_NODES", "4")
        first = reopen(db, limited, agent).post("/chat", json=BODY, headers=KEY).json()
    assert first["trace"]["runtime"]["status"] == "node_budget"
    second = reopen(db, monkeypatch, agent).post("/chat", json=BODY, headers=KEY).json()
    assert second["trace"]["runtime"]["status"] == "completed"
    assert read.call_count == steps.call_count == 2
    assert calls == {c: 1 for c in categories}


def test_large_shared_budget():
    categories = tuple(f"品类{i}" for i in range(12))
    pools = []
    for i, c in enumerate(categories):
        pool = []
        for j in range(12, 0, -1):
            d = detail(f"p{i}_{j}", c, j)
            pool.append(Candidate(i, d, d.skus[0], {}, 1))
        pools.append(pool)
    request = project(goal(categories, total_budget=dict(source="explicit", max_minor=1200)))
    options = combinations(request, pools)
    assert validate_selection(request, options[0]) == 1200
    with pytest.raises(Issue, match="over_budget"):
        combinations(request.model_copy(update={"strict": True}), pools)
    options = combinations(project(goal(categories)), pools)
    assert len(options) == 8 and sum(c.cost for c in options[0]) == 1200


@pytest.mark.parametrize("query,side,expected", [
    ("under $100", "max", False), ("不超过100美元", "max", True),
    ("above USD 100", "min", False), ("at least $100", "min", True),
    ("不低于100美元", "min", True), ("below $100", "max", False),
])
def test_verified_boundary(query, side, expected):
    from agent.goal_verification import normalize_boundary
    price = {"source": "explicit", side + "_minor": 10000,
             side + "_inclusive": not expected}
    source = goal(("watch",), currency="USD", total_budget=price)
    result = normalize_boundary(query, source)
    assert getattr(result.total_budget, side + "_inclusive") is expected


def test_keep_soft_and_ambiguous_prices():
    from agent.goal_verification import normalize_boundary
    source = goal(("watch",), currency="USD", total_budget=dict(
        source="explicit", preferred_max_minor=10000))
    assert normalize_boundary("preferably under $100", source) == source
    hard = goal(("watch",), currency="USD")
    assert normalize_boundary("under $100 each, $100 total", hard) == hard
