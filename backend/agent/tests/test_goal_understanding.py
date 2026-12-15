from unittest.mock import Mock

import pytest

from agent import goal_understanding as goals
from agent.goal_verification import Audit
from runtime.contracts import Issue
from runtime.structured_goal import StructuredGoal


def test_refinement_supplies_full_previous_goal(monkeypatch):
    initial = StructuredGoal.model_validate_json("""{
        "schema_version":"1","intent":"shopping","objective":"browse","currency":"USD",
        "items":[{"category":"coat","quantity":1,"source":"explicit"}],
        "total_budget":{"source":"explicit","max_minor":3000},
        "expected_output":{"comparison":false,"selection":false,"explanation":false}
    }""")
    updated = initial.model_copy(update={"intent": "refine", "total_budget": None})
    ask = Mock(side_effect=[Issue("invalid_schema", fields=[["intent"]]), updated, Audit(valid=True, discrepancy="")])
    monkeypatch.setattr(goals, "ask", ask)
    trace = {}
    assert goals.understand_goal("Drop the price cap", initial, trace=trace) == updated
    assert trace["attempts"] == 2
    data = ask.call_args_list[1].args[2]
    assert data["previous_goal"] == initial.model_dump(mode="json")
    assert data["validation_error"]["fields"] == [["intent"]]
    assert data["measurement_units"]["storage_gb"] == "GB"
    assert ask.call_args.kwargs["timeout"] <= ask.call_args_list[0].kwargs["timeout"]


@pytest.mark.parametrize("code,count", [
    ("model_unavailable", 1), ("call_budget", 1), ("invalid_schema", 2),
])
def test_bounded_repair(monkeypatch, code, count):
    ask = Mock(side_effect=Issue(code))
    monkeypatch.setattr(goals, "ask", ask)
    with pytest.raises(Issue, match=code):
        goals.understand_goal("show jackets")
    assert ask.call_count == count


def test_empty_input(monkeypatch):
    ask = Mock()
    monkeypatch.setattr(goals, "ask", ask)
    with pytest.raises(ValueError):
        goals.understand_goal("  ")
    ask.assert_not_called()
