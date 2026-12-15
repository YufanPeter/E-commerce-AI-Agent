"""Closed, read-only planning vocabulary. Monetary amounts are minor units."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from runtime.structured_goal import StructuredGoal
from search.retrieval_plan import RetrievalPlan


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class Item(Contract):
    category: str = Field(min_length=1, max_length=60)
    quantity: int = Field(ge=1, le=10)
    required: list[str] = Field(max_length=6)
    excluded: list[str] = Field(max_length=6)


MAX_ITEMS = 12
BATCH_SIZE = 4


class Goal(Contract):
    structured: StructuredGoal | None = None
    items: list[Item] = Field(min_length=1, max_length=MAX_ITEMS)
    currency: Literal["USD", "CNY"]
    budget_minor: int | None = Field(ge=1)
    strict: bool
    count: int = Field(ge=1, le=3)
    objective: Literal["compare", "cheapest", "fit", "value"]
    preferences: list[str]


class Step(Contract):
    retrieval: RetrievalPlan | None = None
    id: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]{0,23}$")
    op: Literal["search", "details", "evidence", "compare", "bundle", "select"]
    deps: list[str] = Field(max_length=2 * MAX_ITEMS)
    item: int | None = Field(default=None, ge=0)
    query: str = Field(default="", max_length=200)
    top_k: int = Field(default=5, ge=1, le=12)


class StepGraph(Contract):
    steps: list[Step] = Field(min_length=3, max_length=3 * MAX_ITEMS + 2)


class Plan(StepGraph):
    goal: Goal


class Patch(Contract):
    retrieval: RetrievalPlan | None = None
    search_id: str
    query: str = Field(min_length=1, max_length=200)
    top_k: int = Field(ge=1, le=12)


class Pick(Contract):
    reason: str = Field(default="", max_length=240)
    option: int | None = Field(ge=0)
    evidence: list[str] = Field(max_length=5)


# A continuation prompt and retention of the underlying plan must agree.
RESUMABLE_STATUSES = frozenset({
    "timeout", "deadline", "node_budget", "call_budget",
    "tool_error", "cancelled", "model_unavailable",
})


class Issue(Exception):
    def __init__(self, code, **facts):
        super().__init__(code)
        self.code = code
        self.facts = facts
