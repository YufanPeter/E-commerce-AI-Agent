"""Structured intent -> steps -> execution, including API checkpoint boundaries."""
import json
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from agent import goal_understanding as understanding
from agent.session import AgentSession
from agent.tests.test_runtime_v2 import QUERY, make_plan, shopping  # noqa: F401
from agent.tests.test_runtime_v3 import BODY, KEY, reopen
from runtime import llm_planner
from runtime.contracts import Issue, Plan, StepGraph
from runtime.goal_binding import offer_allowed, project
from runtime.structured_goal import StructuredGoal
from runtime.validators import validate_plan


def goal(categories=("键盘", "鼠标"), **changes):
    data = {
        "schema_version": "1", "intent": "shopping", "objective": "cheapest",
        "currency": "CNY", "items": [
            {"category": c, "quantity": 1, "source": "explicit"} for c in categories
        ],
        "total_budget": {"source": "explicit", "max_minor": 10000},
        "expected_output": {"comparison": len(categories) == 1,
                            "selection": True, "explanation": True},
    }
    return StructuredGoal.model_validate_json(json.dumps({**data, **changes}))


@pytest.fixture
def bound(shopping, monkeypatch):
    monkeypatch.delenv("CARTPILOT_STRUCTURED_GOAL", raising=False)
    monkeypatch.setattr(understanding, "verify", lambda *args: None)
    read = Mock(return_value=goal(optional_questions=["偏好什么颜色？"]))
    monkeypatch.setattr(understanding, "ask", read)
    graph = Mock(return_value=StepGraph(steps=shopping[-1].steps))
    monkeypatch.setattr(llm_planner, "ask", graph)
    return shopping[0], read, graph


@pytest.mark.parametrize("stream", [True, False])
def test_new_plan_repair(bound, stream):
    agent, read, graph = bound
    session = AgentSession()
    if stream:
        trace = list(agent.handle_turn_stream(QUERY, session))[-1]["data"]["trace"]
    else:
        trace = agent.handle_turn(QUERY, session).trace
    assert trace["runtime"]["status"] == "completed"
    assert trace["runtime"]["replan_count"] == 1
    assert trace["structured_goal"]["total_budget"]["max_minor"] == 10000
    assert graph.call_args.args[0] is StepGraph
    assert read.call_count == graph.call_count == 1
    assert [h["product_id"] for h in session.recall_hits()] == ["a", "c"]


def test_resume_reuses_structured_goal(bound, monkeypatch, tmp_path):
    agent, read, graph = bound
    db = tmp_path / "state.sqlite3"
    with monkeypatch.context() as limited:
        limited.setenv("CARTPILOT_RUNTIME_NODES", "2")
        first = reopen(db, limited, agent).post("/chat", json=BODY, headers=KEY).json()
    assert first["trace"]["runtime"]["status"] == "node_budget"
    second = reopen(db, monkeypatch, agent).post("/chat", json=BODY, headers=KEY).json()
    assert second["trace"]["runtime"]["status"] == "completed"
    assert first["trace"]["structured_goal"] == second["trace"]["structured_goal"]
    assert read.call_count == graph.call_count == 1


@pytest.mark.parametrize("reason", ["none", "compatibility"])
def test_clarification_gates_planning(bound, reason):
    agent, read, graph = bound
    read.side_effect = [goal(clarification_questions=["型号？"]),
                        understanding.ClarificationCheck(blocker=reason)]
    reply = agent.handle_turn(QUERY, AgentSession())
    if reason == "none":
        assert reply.trace["runtime"]["status"] == "completed"
    else:
        assert reply.tool_result.narrative_override == "型号？"
        graph.assert_not_called()


def test_model_cannot_rewrite_goal_or_omit_selection(bound):
    agent, read, graph = bound
    read.return_value = goal(("耳机",), objective="fit")
    steps = make_plan(("耳机",)).steps
    with pytest.raises(ValidationError):
        StepGraph(steps=steps, goal={})
    graph.side_effect = [StepGraph(steps=steps[:-1]), StepGraph(steps=steps)]
    trace = {"timings": {}}
    plan = agent._plan("Compare two headphones without cables and tell me which to buy",
                       AgentSession(), trace).runtime_plan
    assert trace["plan_errors"] == ["invalid_selection"]
    assert read.call_count == 1
    assert plan.goal.structured == read.return_value
    assert plan.steps[-1].op == "select"


def test_goal_checks_survive_serialization():
    source = goal(expected_output={"selection": True, "comparison": False,
                                   "explanation": True, "evidence": "reviews"})
    p = Plan(goal=project(source), steps=make_plan().steps)
    saved = Plan.model_validate_json(p.model_dump_json())
    with pytest.raises(Issue, match="missing_evidence"):
        validate_plan(saved, "", "CNY")
    changed = saved.goal.model_copy(update={"budget_minor": None})
    with pytest.raises(Issue, match="goal_changed"):
        validate_plan(saved.model_copy(update={"goal": changed}), "", "CNY")


def test_unit_caps_do_not_turn_preferences_into_filters(shopping):
    d = shopping[3]["键盘"]
    data = goal().model_dump(mode="json")
    data["items"][0]["unit_price"] = dict(source="explicit", preferred_max_minor=5000,
                                         max_minor=8000, max_inclusive=False)
    g = project(StructuredGoal.model_validate_json(json.dumps(data)))
    assert offer_allowed(g, 0, d, d.skus[0], 7200)
    assert not offer_allowed(g, 0, d, d.skus[0], 8000)


def test_generic_comparison_does_not_require_candidate_names(bound):
    agent, read, graph = bound
    request = goal(("茶杯",), objective="fit", clarification_questions=["哪两款？"],
                   expected_output=dict(comparison=True, selection=True, alternatives=2, explanation=True))
    read.side_effect = [request, understanding.ClarificationCheck(blocker="missing_identity")]
    graph.return_value = StepGraph(steps=make_plan(("茶杯",)).steps)
    result = agent._plan("给我比较两款茶杯并选一款", AgentSession(), {"timings": {}})
    assert result.runtime_plan.goal.structured.optional_questions == ("哪两款？",)


def test_out_of_capacity_never_truncates(bound):
    agent, read, graph = bound
    read.return_value = goal(tuple(f"类别{i}" for i in range(13)))
    result = agent.handle_turn(QUERY, AgentSession())
    assert result.tool_result.payload["reason"] == "goal_capacity"
    assert len(result.trace["structured_goal"]["items"]) == 13
    graph.assert_not_called()


def test_unavailable_branch_not_replaced_by_partial_bundle(bound, monkeypatch):
    from agent.tools.base import ToolResult

    agent, _, _ = bound
    no_hits = ToolResult("recommend", {"summary": {"unavailable_terms": ["键盘"]}})
    monkeypatch.setattr(agent._tools["recommend"], "run", lambda *a, **k: no_hits)
    session = AgentSession()
    result = agent.handle_turn(QUERY, session)
    assert result.trace["runtime"]["replan_count"] == 0
    assert result.tool_result.payload["reason"] == "unavailable_category"
    assert result.trace["runtime"]["status"] == "unavailable_category"
    assert not session.recall_hits()


def test_hard_predicates_are_rechecked_after_query_rewrite(shopping):
    d = shopping[3]["键盘"]
    data = goal().model_dump(mode="json")
    data["items"][0].update(
        conditions=[dict(field="brand", operator="exclude", values=["Brand A"], source="explicit")],
        measurements=[dict(attribute="battery_hours", unit="hours", minimum=8, source="explicit")],
    )
    g = project(StructuredGoal.model_validate_json(json.dumps(data)))
    assert not offer_allowed(g, 0, d, d.skus[0], 7200)
    d.attributes["battery_hours"] = ["10"]
    d.brand = "Brand B"
    assert offer_allowed(g, 0, d, d.skus[0], 7200)
    d.brand = "Brand A"
    assert not offer_allowed(g, 0, d, d.skus[0], 7200)
