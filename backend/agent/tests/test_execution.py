"""Failure injection at the boundary between planning and tool execution."""
from unittest.mock import Mock

import pytest

from agent.intent_router import IntentDecision, KNOWN_TOOLS
from agent.orchestrator import Agent
from agent.session import AgentSession
from agent.tools.base import ToolResult


def _agent(monkeypatch, decision):
    tools = {name: Mock(name=name) for name in KNOWN_TOOLS}
    agent = Agent(tools=tools)
    def route(query, draft, trace):
        draft.task.end_pending()
        return decision
    monkeypatch.setattr(agent, "_safe_route", route)
    return agent, tools[decision.tool]


def test_planning_does_not_change_pending_state(monkeypatch):
    session = AgentSession()
    session.task.ask("cart_sku", {"product_id": "A"})
    agent, tool = _agent(monkeypatch, IntentDecision("recommend", "shoes", "high", ""))
    agent.decide("shoes", session, {"timings": {}})
    assert session.task.pending_data("cart_sku") == {"product_id": "A"}
    tool.run.assert_not_called()


@pytest.mark.parametrize("invalid", ["exception", "nonserializable", "error"])
def test_tool_failure_discards_all_draft_changes(monkeypatch, invalid):
    session = AgentSession()
    session.remember_search({"type": "watch"}, [{"product_id": "A", "title": "Watch"}])
    session.task.ask("cart_pick", {"candidates": session.recall_hits()})
    before = session.persisted_memory()
    agent, tool = _agent(monkeypatch, IntentDecision("recommend", "shoes", "high", ""))

    def run(query, draft, slots):
        draft.task.active_view.items[0]["title"] = "bad"
        draft.remember_search({"type": "shoes"}, [])
        if invalid == "exception":
            raise TimeoutError("temporary failure")
        if invalid == "nonserializable":
            return ToolResult("recommend", {"bad": object()})
        return ToolResult("recommend", {"error": "temporary failure"})

    tool.run.side_effect = run
    trace = {"timings": {}}
    plan = agent._plan("shoes", session, trace)
    result = agent._safe_run_tool(plan, session, trace, "shoes")
    assert result.payload["error"] and trace["execution"] == "failed"
    assert session.persisted_memory() == before


@pytest.mark.parametrize("position,change_view", [(1, True), (2, False)])
def test_unsafe_ordinal_never_calls_cart(monkeypatch, position, change_view):
    session = AgentSession()
    session.remember_search({}, [{"product_id": "p1", "title": "One"}])
    decision = IntentDecision("cart", "add", "high", "", {"cart_action": "add", "positions": [position]})
    agent, tool = _agent(monkeypatch, decision)
    trace = {"timings": {}}
    plan = agent._plan("add", session, trace)
    if change_view:
        session.remember_search({}, [{"product_id": "p2", "title": "Two"}])
    agent._safe_run_tool(plan, session, trace, "add")
    assert trace["execution"] == "skipped"
    tool.run.assert_not_called()
