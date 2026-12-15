"""Contract checks without a model, a running catalog or a planner."""
import json

import pytest
from pydantic import ValidationError

from runtime.structured_goal import StructuredGoal


@pytest.fixture
def request_data():
    return {
        "schema_version": "1",
        "intent": "shopping",
        "objective": "fit",
        "currency": "USD",
        "total_budget": {"max_minor": 10000, "source": "explicit"},
        "scenarios": ["commuting"],
        "items": [{
            "category": "headphones", "quantity": 1, "source": "explicit",
            "conditions": [{"field": "feature", "operator": "exclude",
                            "values": ["in-ear"], "source": "explicit"}],
            "preferences": [{"value": "noise cancellation", "source": "inferred"}],
            "measurements": [{"attribute": "battery_hours", "minimum": 8,
                              "unit": "hours", "source": "inherited"}],
        }],
        "expected_output": {"comparison": True, "selection": True,
                            "explanation": True, "alternatives": 3},
    }


def parse(data):
    return StructuredGoal.model_validate_json(json.dumps(data))


def test_round_trip_and_immutability(request_data):
    goal = parse(request_data)
    assert StructuredGoal.model_validate_json(goal.model_dump_json()) == goal
    assert not goal.needs_clarification
    assert goal.items[0].quantity == 1 and goal.expected_output.alternatives == 3
    with pytest.raises(ValidationError):
        goal.items[0].quantity = 3
    assert StructuredGoal.model_json_schema()["additionalProperties"] is False


@pytest.mark.parametrize("field,value", [
    ("schema_version", "2"), ("intent", "checkout"), ("objective", "compare"),
    ("items", []), ("steps", []), ("top_k", 5), ("currency", "EUR"),
    ("total_budget", {"max_minor": 300, "source": "inferred"}),
    ("total_budget", {"max_minor": 10.5, "source": "explicit"}),
    ("total_budget", {"min_minor": 9, "max_minor": 10, "min_inclusive": False,
                      "max_inclusive": False, "source": "explicit"}),
])
def test_invalid_goal(request_data, field, value):
    with pytest.raises(ValidationError):
        parse({**request_data, field: value})


@pytest.mark.parametrize("field,value", [("selection", False), ("alternatives", 1)])
def test_output_must_match_objective(request_data, field, value):
    request_data["expected_output"][field] = value
    with pytest.raises(ValidationError):
        parse(request_data)


def test_compare_only_and_clarification(request_data):
    request_data["objective"] = "compare"
    request_data["expected_output"]["selection"] = False
    assert not parse(request_data).expected_output.selection
    request_data.update(items=[], clarification_questions=["Which category?"])
    assert parse(request_data).needs_clarification


def test_no_inferred_exclusion(request_data):
    request_data["items"][0]["conditions"][0]["source"] = "inferred"
    with pytest.raises(ValidationError):
        parse(request_data)


def test_include_any_and_exclude(request_data):
    conditions = request_data["items"][0]["conditions"]
    conditions.append(dict(field="feature", operator="include",
                           values=["IN-EAR", "over-ear"], source="inherited"))
    assert parse(request_data)
    conditions[-1]["values"].pop()
    with pytest.raises(ValidationError):
        parse(request_data)


def test_units_are_checked(request_data):
    request_data["items"][0]["measurements"][0]["unit"] = "mAh"
    with pytest.raises(ValidationError):
        parse(request_data)


def test_bundle_quantity_and_exclusive_total(request_data):
    request_data["items"][0].update(quantity=2, unit_price={"min_minor": 4000, "source": "explicit"})
    request_data["items"].append(dict(category="charger", quantity=1, source="explicit",
                                      unit_price={"min_minor": 2000, "source": "explicit"}))
    assert parse(request_data)
    request_data["total_budget"]["max_inclusive"] = False
    with pytest.raises(ValidationError):
        parse(request_data)


def test_price_target_and_suggested_categories_are_not_hard_limits(request_data):
    request_data["total_budget"] = {"target_minor": 5000, "source": "explicit"}
    request_data["items"].extend(dict(category=f"extra {i}", quantity=1, source="inferred")
                                 for i in range(6))
    goal = parse(request_data)
    assert len(goal.items) == 7
    assert goal.total_budget.max_minor is None


def test_soft_floor_does_not_invalidate_bundle(request_data):
    request_data["items"][0].update(quantity=3, unit_price={
        "source": "explicit", "preferred_min_minor": 4500, "preferred_max_minor": 6000,
    })
    price = parse(request_data).items[0].unit_price
    assert price.minimum_minor == 0 and price.max_minor is None


def test_preference_and_limit_can_coexist(request_data):
    request_data["total_budget"].update(preferred_max_minor=8000)
    goal = parse(request_data)
    assert goal.total_budget.max_minor == 10000
    assert goal.total_budget.preferred_max_minor == 8000
    assert StructuredGoal.model_validate_json(goal.model_dump_json()) == goal


@pytest.mark.parametrize("bounds", [
    {"preferred_min_minor": 500, "preferred_max_minor": 499},
    {"min_minor": 300, "min_inclusive": False, "preferred_max_minor": 300},
    {"max_minor": 500, "max_inclusive": False, "preferred_min_minor": 500},
    {"preferred_max_minor": 500, "max_inclusive": False},
])
def test_invalid_price_boundaries(request_data, bounds):
    request_data["total_budget"] = dict(source="explicit", **bounds)
    with pytest.raises(ValidationError):
        parse(request_data)


def test_optional_question_does_not_block_or_replace_missing_category(request_data):
    request_data["optional_questions"] = ["Any color preference?"]
    assert not parse(request_data).needs_clarification
    request_data["items"] = []
    with pytest.raises(ValidationError):
        parse(request_data)
    request_data["clarification_questions"] = ["Which product?"]
    assert parse(request_data).needs_clarification
    request_data["clarification_questions"] = request_data["optional_questions"]
    with pytest.raises(ValidationError):
        parse(request_data)
