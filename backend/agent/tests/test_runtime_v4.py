import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.session import AgentSession
from agent.tests.test_runtime_v2 import QUERY, make_plan, shopping  # noqa: F401
from eval.runtime_v4 import summarize
from runtime import llm_planner
from runtime.budget import Budget, current
from runtime.contracts import Issue, Plan


@pytest.mark.parametrize("stream", [True, False])
def test_repaired_attempt(shopping, stream):
    agent = shopping[0]
    if stream:
        events = agent.handle_turn_stream(QUERY, AgentSession())
        traces = []
        for event in events:
            assert current() is None
            if event["type"] == "done":
                traces.append(event["data"]["trace"])
        trace, = traces
    else:
        trace = agent.handle_turn(QUERY, AgentSession()).trace
    row = trace["v4"]
    assert row["status"] == "completed"
    assert row["replans_total"] == 1
    assert row["task_id"] == trace["runtime"]["task_id"]
    assert row["nodes"] == 9
    assert sum(step["status"] == "blocked" for step in trace["runtime"]["steps"]) == 1
    assert row["exhausted"] is None
    assert current() is None
    assert summarize([trace, {"trace": trace}, {**trace, "replayed": True}])["attempts"] == 1
    json.dumps(row)


def test_node_budget_blocks_publication(shopping, monkeypatch):
    monkeypatch.setenv("CARTPILOT_RUNTIME_NODES", "2")
    session = AgentSession()
    reply = shopping[0].handle_turn(QUERY, session)
    row = reply.trace["v4"]
    assert row["status"] == row["exhausted"] == "node_budget"
    assert row["nodes"] == 2
    assert not session.recall_hits()


def test_repair_limit(shopping, monkeypatch):
    monkeypatch.setenv("CARTPILOT_RUNTIME_REPLANS", "0")
    agent, _, revise, *_ = shopping
    reply = agent.handle_turn(QUERY, AgentSession())
    assert reply.trace["v4"]["status"] == "over_budget"
    revise.assert_not_called()


def test_meter_and_limit(monkeypatch):
    client = Mock()
    monkeypatch.setattr(llm_planner, "get_client", lambda: client)
    monkeypatch.setattr(llm_planner, "get_model_id", lambda **kw: "test")
    create = client.chat.completions.create
    response = create.return_value
    response.usage.total_tokens = 51
    call = SimpleNamespace(name="plan", arguments=make_plan().model_dump_json())
    response.choices = [SimpleNamespace(message=SimpleNamespace(
        tool_calls=[SimpleNamespace(function=call)]))]
    budget = Budget(max_calls=1)
    with budget.scope():
        assert llm_planner.ask(Plan, "", {}) == make_plan()
        with pytest.raises(Issue, match="call_budget"):
            llm_planner.ask(Plan, "", {})
    assert budget.tokens == 51 and create.call_count == 1
    assert current() is None


def test_deadline_and_empty_summary():
    with pytest.raises(Issue, match="deadline"):
        Budget(started=-100).reserve("node")
    assert summarize([])["completion_rate"] is None


def test_summary_export(shopping, tmp_path, monkeypatch):
    path = tmp_path / "attempts.jsonl"
    monkeypatch.setenv("CARTPILOT_RUNTIME_JSONL", str(path))
    trace = shopping[0].handle_turn(QUERY, AgentSession()).trace
    record = json.loads(path.read_text())
    assert record == trace["v4"]
    assert summarize([record, trace])["nodes"] == 9
    assert "query" not in record


def test_one_node_budget_finishes_dispatched_branch():
    from runtime.nodes import Output
    from runtime.scheduler import TaskState, run_graph

    state = TaskState(make_plan(), budget=Budget(max_nodes=1))
    with pytest.raises(Issue, match="node_budget"):
        run_graph(state, lambda step, deps: Output(), lambda: False)
    assert list(state.outputs) == ["s0"]
    assert state.steps[0]["status"] == "ok"
