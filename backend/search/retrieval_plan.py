"""Shared retrieval policy for a catalog search and a planner's search branch."""

import re
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, get_args

if TYPE_CHECKING:
    from search.query_understanding import ParsedQuery

from pydantic import BaseModel, ConfigDict, Field

Mode = Literal[
    "auto", "exact", "price", "scenario", "reviews", "compatibility", "hybrid"
]
MODES = get_args(Mode)


class RetrievalPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    mode: Mode = "auto"
    aspects: list[str] = Field(default_factory=list, max_length=6)
    use_cases: list[str] = Field(default_factory=list, max_length=4)


# lexical, product embeddings, review embeddings, graph, confirmed attributes
WEIGHTS = {
    "hybrid": (1, 1, 1, 1, 1),
    "exact": (3, 1, 0, 0, 1),
    "price": (1, 0, 0, 0, 1),
    "scenario": (0.7, 1.4, 1, 2, 1),
    "reviews": (0.6, 1, 2, 2, 1),
    "compatibility": (1.5, 1, 0, 2, 2),
}


@dataclass(frozen=True)
class Policy:
    mode: str
    intent: "ParsedQuery"

    def model_pattern(self):
        """Only scope explicit model-code requests, never a use case or an accessory."""
        if self.mode != "exact" or self.intent.compatible_with:
            return None
        codes = re.findall(
            r"(?<![a-z0-9])([a-z]{1,8})-?(\d{2,6}[a-z]*)(?![a-z0-9])",
            self.intent.original_query,
            re.IGNORECASE,
        )
        if len(codes) != 1 or codes[0][0].lower() in {"ip", "spf", "usb"}:
            return None
        prefix, number = codes[0]
        return re.compile(
            rf"(?<![a-z0-9]){prefix}[ -]?{number}(?![a-z0-9])", re.IGNORECASE
        )

    @property
    def weights(self):
        return WEIGHTS[self.mode]

    def fuse(self, lexical, products, reviews, graph, confirmed, eligible):
        """Use ranks across unlike channels and preserve bounded graph strength."""
        scores = {}
        graph_scores = {h.product_id: h.score for h in graph}
        channels = (lexical, products, reviews, graph_scores, confirmed)
        for channel, (weight, ids) in enumerate(zip(self.weights, channels)):
            if not weight:
                continue
            for rank, pid in enumerate(dict.fromkeys(ids), 1):
                if pid not in eligible:
                    continue
                strength = graph_factor(graph_scores[pid]) if channel == 3 else 1
                scores[pid] = scores.get(pid, 0) + weight * strength / (60 + rank)
        return sorted(scores, key=scores.get, reverse=True)


def graph_factor(score):
    # A strong match can break close ties, but cannot override eligibility.
    return 1 + 0.25 * score / (1 + abs(score))


def resolve(intent, strategy, vocabulary):
    directive = strategy.retrieval if strategy else None
    mode = (
        directive.mode
        if directive and directive.mode != "auto"
        else intent.retrieval_mode
    )
    preferences = strategy.preferences if strategy and not strategy.bundle else ()

    def terms(parsed, planned, allowed):
        # An unrecognized soft term still participates in text retrieval.
        names = (
            x.strip().casefold().replace(" ", "_")
            for x in [*parsed, *planned, *preferences]
        )
        return list(dict.fromkeys(x for x in names if x in allowed))

    aspects = terms(
        intent.aspects, directive.aspects if directive else [], vocabulary.aspects
    )
    uses = terms(
        intent.use_cases, directive.use_cases if directive else [], vocabulary.use_cases
    )
    if (
        strategy
        and strategy.objective == "cheapest"
        and not (directive and directive.mode != "auto")
    ):
        mode = "price"
    if mode == "exact" and intent.compatible_with:
        mode = "compatibility"
    if mode not in WEIGHTS:
        mode = (
            "compatibility"
            if intent.compatible_with
            else "scenario"
            if uses or aspects
            else "hybrid"
        )
    # Without a resolved type the whole catalog is not a valid price pool.
    if mode == "price" and not intent.sub_category:
        mode = "hybrid"
    return Policy(
        mode, replace(intent, aspects=aspects, use_cases=uses, retrieval_mode=mode)
    )
