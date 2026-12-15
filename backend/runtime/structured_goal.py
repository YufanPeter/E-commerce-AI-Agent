"""Versioned, read-only shopping requirements, independent of any execution plan."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from store.numeric_attributes import numeric_attributes

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]
HardSource = Literal["explicit", "inherited"]
Source = Literal["explicit", "inherited", "inferred"]
Minor = Annotated[int, Field(ge=0)]
Number = Annotated[float, Field(allow_inf_nan=False)]


class GoalRecord(BaseModel):
    # Tuples keep nested collections immutable, including across JSON checkpoints.
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class PriceRange(GoalRecord):
    """All values use the parent goal's currency, in cents or fen."""

    source: HardSource
    min_minor: Minor | None = Field(default=None, description="Mandatory floor only. Never use for preferences.")
    max_minor: Minor | None = Field(default=None, description="Absolute ceiling only. More expensive offers must be rejected.")
    preferred_min_minor: Minor | None = Field(default=None, description="Soft lower threshold for ranking only.")
    preferred_max_minor: Minor | None = Field(default=None, description="Desired ceiling that may be exceeded. Can coexist with a higher absolute ceiling.")
    min_inclusive: bool = True
    max_inclusive: bool = True
    target_minor: Minor | None = Field(default=None, description="Approximate price, never a hard cap.")

    @model_validator(mode="after")
    def check_range(self):
        if all(v is None for v in (
            self.min_minor, self.max_minor, self.preferred_min_minor,
            self.preferred_max_minor, self.target_minor,
        )):
            raise ValueError("Specify a price or omit the range")
        if (self.min_minor is None and not self.min_inclusive) or (
            self.max_minor is None and not self.max_inclusive
        ):
            raise ValueError("Exclusive bounds require an amount")
        low = self.minimum_minor
        high = None if self.max_minor is None else self.max_minor - int(not self.max_inclusive)
        if high is not None and low > high:
            raise ValueError("No price in minor units satisfies the bounds")
        if (self.preferred_min_minor is not None and self.preferred_max_minor is not None
                and self.preferred_min_minor > self.preferred_max_minor):
            raise ValueError("Inverted preferred price range")
        if self.preferred_max_minor is not None and self.preferred_max_minor < low:
            raise ValueError("Preferred maximum below mandatory minimum")
        if high is not None and self.preferred_min_minor is not None and self.preferred_min_minor > high:
            raise ValueError("Preferred minimum above mandatory maximum")
        if self.target_minor is not None and (
            self.target_minor < low or (high is not None and self.target_minor > high)
        ):
            raise ValueError("Price target outside hard bounds")
        return self

    def distance(self, amount: int) -> int:
        """Ranking penalty in minor units. Never used to disqualify an offer."""
        return (max(0, (self.preferred_min_minor or 0) - amount)
                + max(0, amount - (self.preferred_max_minor if self.preferred_max_minor is not None else amount))
                + (abs(amount - self.target_minor) if self.target_minor is not None else 0))

    @property
    def minimum_minor(self) -> int:
        return (self.min_minor or 0) + int(not self.min_inclusive)


class Condition(GoalRecord):
    """A hard predicate. Alternatives in one predicate are OR; predicates are AND."""

    field: Literal["brand", "model", "compatible_device", "feature", "ingredient", "category"]
    operator: Literal["include", "exclude"]
    values: tuple[Text, ...] = Field(min_length=1)
    source: HardSource


class Measurement(GoalRecord):
    attribute: Text
    unit: Text
    minimum: Number | None = None
    maximum: Number | None = None
    source: HardSource

    @model_validator(mode="after")
    def check_bounds(self):
        spec = numeric_attributes().get(self.attribute)
        if not spec or spec.unit != self.unit:
            raise ValueError("Use a catalog measurement and its canonical unit")
        if self.minimum is None and self.maximum is None:
            raise ValueError("Measurement needs a bound")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError("Inverted measurement bounds")
        return self


class Preference(GoalRecord):
    value: Text
    source: Source


class RequestedItem(GoalRecord):
    category: Text
    source: Source
    quantity: int = Field(ge=1, description="Units to acquire, not the number of alternatives")
    unit_price: PriceRange | None = None
    conditions: tuple[Condition, ...] = ()
    measurements: tuple[Measurement, ...] = ()
    preferences: tuple[Preference, ...] = ()

    @model_validator(mode="after")
    def check_constraints(self):
        denied = {
            (c.field, v.casefold()) for c in self.conditions
            if c.operator == "exclude" for v in c.values
        }
        for c in self.conditions:
            if c.operator == "include" and all((c.field, v.casefold()) in denied for v in c.values):
                raise ValueError("All alternatives are excluded")
        attributes = [m.attribute.casefold() for m in self.measurements]
        if len(attributes) != len(set(attributes)):
            raise ValueError("Combine bounds for each measurement in one canonical unit")
        return self


class ExpectedOutput(GoalRecord):
    comparison: bool
    selection: bool
    explanation: bool
    alternatives: int | None = Field(default=None, ge=1, description="Explicit number of options to show")
    evidence: Literal["none", "listing", "reviews", "both"] = "none"

    @model_validator(mode="after")
    def check_count(self):
        if self.comparison and self.alternatives == 1:
            raise ValueError("Comparison requires at least two alternatives")
        return self


class StructuredGoal(GoalRecord):
    """Resolved shopping goal. Missing essentials must be represented as open questions."""

    schema_version: Literal["1"]
    intent: Literal["shopping", "refine", "similar", "accessories", "buying_guide"]
    objective: Literal["browse", "compare", "fit", "value", "cheapest"]
    currency: Literal["USD", "CNY"]
    total_budget: PriceRange | None
    items: tuple[RequestedItem, ...]
    scenarios: tuple[Text, ...] = ()
    preferences: tuple[Preference, ...] = ()
    expected_output: ExpectedOutput
    clarification_questions: tuple[Text, ...] = Field(
        default=(), description="Only missing facts that make safe search impossible. Empty if candidates can be found."
    )
    optional_questions: tuple[Text, ...] = Field(
        default=(), description="Non-blocking refinements. Never delay search to obtain these answers."
    )

    @property
    def needs_clarification(self) -> bool:
        return bool(self.clarification_questions)

    @model_validator(mode="after")
    def check_goal(self):
        if set(self.clarification_questions).intersection(self.optional_questions):
            raise ValueError("A question cannot be both required and optional")
        output = self.expected_output
        if self.objective == "compare" and (not output.comparison or output.selection):
            raise ValueError("Use compare for comparison without a final pick")
        if self.objective == "browse" and (output.selection or output.comparison):
            raise ValueError("Browse cannot require a comparison or final pick")
        if self.objective in ("fit", "value") and not output.selection:
            raise ValueError("Recommendation requires a final pick")
        if not self.items and not self.needs_clarification:
            raise ValueError("Missing product categories require clarification")
        if self.total_budget and self.total_budget.max_minor is not None:
            floor = sum(
                item.quantity * item.unit_price.minimum_minor for item in self.items
                if item.unit_price and item.source != "inferred"
            )
            if floor > self.total_budget.max_minor - int(not self.total_budget.max_inclusive):
                raise ValueError("Required quantities exceed the total budget")
        return self
