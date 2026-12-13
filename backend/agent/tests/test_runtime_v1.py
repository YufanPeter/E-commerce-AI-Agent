"""Offline V1 integration: real catalog details, SKU selection, comparison and composer."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.intent_router import IntentDecision
from agent.orchestrator import Agent
from agent.session import AgentSession
from agent.tools.base import ToolResult
from runtime.planner import plan_shopping

QUERY = "Find three phones under $15000, compare their prices, and recommend one for travel."
IDS = ["p_digital_003", "p_digital_001", "p_digital_002"]


@pytest.mark.parametrize("query", [
    "Find me headphones under $150", "Compare the first two", "找两款耳机",
    "Find three phones, compare them and add the cheapest to my cart",
    "找三款手机，比较后下单", "Find five phones and compare prices",
    "推荐一些比较便宜的耳机",
    "Show me those phones and compare them",
])
def test_single_route_preserved(query):
    assert plan_shopping(query) is None


@pytest.mark.parametrize("query,search,count,maximum", [
    ("Find three wireless headphones under $150, compare their battery life and noise cancellation, "
     "and recommend the best one for commuting.", "wireless headphones under $150", 3, 150),
    ("帮我找三款500元以内的耳机，对比续航并推荐一款", "500元以内的耳机", 3, 500),
    ("Find and compare three phones under $500", "phones under $500", 3, 500),
    ("Find me three phones and compare them", "phones", 3, None),
    ("Show me two monitors and compare prices", "monitors", 2, None),
])
def test_plan(query, search, count, maximum):
    plan = plan_shopping(query)
    assert (plan.search, plan.count, plan.maximum) == (search, count, maximum)


@pytest.fixture
def agent(monkeypatch):
    monkeypatch.setenv('CARTPILOT_RUNTIME_V2', '0')
    agent = Agent()
    def search(query, session, slots):
        cards = [{"product_id": pid, "title": pid} for pid in IDS[:slots["top_k"]]]
        session.remember_search({}, cards)
        return ToolResult("recommend", {"products": cards})
    monkeypatch.setattr(agent._tools["recommend"], "run", Mock(side_effect=search))
    monkeypatch.setattr(agent._tools["cart"], "run", Mock(side_effect=AssertionError))
    monkeypatch.setattr("agent.composer.get_model_id", lambda **kwargs: "offline")
    client = Mock()
    def create(**kwargs):
        assert "选出一款" in kwargs["messages"][0]["content"]
        line = "开场｜价格比较\n建议｜按价格选择\n"
        if kwargs.get("stream"):
            return iter([SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=line))])])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=line))])
    client.chat.completions.create.side_effect = create
    monkeypatch.setattr("agent.composer.get_client", lambda: client)
    return agent


@pytest.mark.parametrize("stream", [False, True])
def test_search_compare_pick(agent, stream):
    session = AgentSession()
    if stream:
        events = list(agent.handle_turn_stream(QUERY, session))
        results = [e["data"] for e in events if e["type"] == "tool_result"]
        assert len(results) == 1
        payload = results[0]["payload"]
        trace = events[-1]["data"]["trace"]
        narrative = events[-1]["data"]["narrative"]
    else:
        reply = agent.handle_turn(QUERY, session)
        payload, trace, narrative = reply.tool_result.payload, reply.trace, reply.narrative
    assert [p["product_id"] for p in payload["comparison"]["products"]] == IDS
    assert json.loads(narrative)["picks"]
    assert [s["name"] for s in trace["runtime"]["steps"]] == ["search", "details", "compare", "validate", "recommend"]
    assert trace["runtime"]["status"] == "completed"
    assert session.task.comparison["product_ids"] == IDS
    assert [p["product_id"] for p in session.recall_hits()] == IDS
    assert [m.role for m in session.history] == ["user", "assistant"]
    agent._tools["cart"].run.assert_not_called()


@pytest.mark.parametrize("failure", ["insufficient_results", "missing_details", "price_mismatch", "failed"])
def test_no_partial_publication(agent, failure, monkeypatch):
    session = AgentSession()
    session.remember_search({}, [{"product_id": "old", "title": "old"}])
    before = session.persisted_memory()
    query = QUERY
    if failure == "price_mismatch":
        query = query.replace("15000", "1")
    elif failure == "insufficient_results":
        monkeypatch.setattr(agent._tools["recommend"], "run", Mock(return_value=ToolResult("recommend")))
    else:
        load = Mock(return_value=[], side_effect=TimeoutError if failure == "failed" else None)
        monkeypatch.setattr(agent._tools["compare"], "load_details", load)
    result = agent.handle_turn(query, session)
    assert result.trace["runtime"]["status"] == failure
    assert not result.tool_result.needs_composer
    assert session.persisted_memory() == before


def test_simple_search_runs_once(agent, monkeypatch):
    route = Mock(return_value=IntentDecision("recommend", "phones", "high", ""))
    monkeypatch.setattr(agent, "_safe_route", route)
    monkeypatch.setattr(agent._composer, "compose", lambda *_: "ok")
    response = agent.handle_turn("Find phones", AgentSession())
    assert "runtime" not in response.trace
    route.assert_called_once()
    agent._tools["recommend"].run.assert_called_once()


def test_missing_model_does_not_invent_a_winner(agent, monkeypatch):
    monkeypatch.setattr(agent._composer, "compose", Mock(side_effect=TimeoutError))
    reply = agent.handle_turn(QUERY, AgentSession())
    assert reply.trace["runtime"]["status"] == "comparison_only"
    assert not json.loads(reply.narrative).get("picks")


def test_interrupt_after_table_preserves_only_final_view(agent):
    session = AgentSession()
    stream = agent.handle_turn_stream(QUERY, session)
    for event in stream:
        if event["type"] == "tool_result":
            assert event["data"]["tool_name"] == "compare"
            break
    stream.close()
    assert session.task.comparison["product_ids"] == IDS


def test_pending_question_keeps_router_in_control(agent, monkeypatch):
    session = AgentSession()
    session.task.ask("cart_pick", {})
    route = Mock(return_value=IntentDecision("clarify", QUERY, "high", "pending"))
    monkeypatch.setattr(agent, "_safe_route", route)
    assert agent._plan(QUERY, session, {"timings": {}}).shopping is None
    route.assert_called_once()
