"""Bounded retrieval controls. Model preferences influence ranking, never eligibility."""

import re
from dataclasses import dataclass

from search.retrieval_plan import RetrievalPlan


@dataclass(frozen=True)
class Strategy:
    objective: str
    quantity: int = 1
    preferences: tuple[str, ...] = ()
    budget: float | None = None
    bundle: bool = False
    required: tuple[str, ...] = ()
    excluded: tuple[str, ...] = ()
    retrieval: RetrievalPlan | None = None

    def rank(self, hits, prices, size):
        available = [h for h in hits if h.product_id in prices]
        if not available:
            return []

        def price(hit):
            return prices[hit.product_id]

        by_price = sorted(available, key=price)
        if self.objective == "cheapest":
            return by_price
        if self.objective == "value":
            floor = price(by_price[0])
            available.sort(key=lambda h: -value_score(h.rating, price(h), floor))
        if self.preferences:

            def matches(hit):
                text = " ".join(
                    [hit.title, *(c.document for c in hit.evidence)]
                ).casefold()
                return sum(p.casefold() in text for p in self.preferences if p.strip())

            # Interleave literal matches with the semantic ranking. A product
            # using a synonym must get a chance to reach the context reranker.
            focused = sorted(available, key=lambda h: -matches(h))
            merged = {}
            for pair in zip(focused, available):
                for hit in pair:
                    merged.setdefault(hit.product_id, hit)
            available = list(merged.values())
        if self.bundle and self.budget is not None:
            # Reserve seats for affordable alternatives even on a relevance-first branch.
            reserve = by_price[: max(1, size // 3)]
            ids = {h.product_id for h in reserve}
            chosen = [h for h in available if h.product_id not in ids][
                : size - len(reserve)
            ]
            ids.update(h.product_id for h in chosen)
            return [h for h in available if h.product_id in ids]
        return available


def value_score(rating, price, floor):
    # Shrink small samples toward 3.5 stars. Price contributes up to one star.
    rating = rating or {}
    count = rating.get("count") or 0
    return ((rating.get("average") or 0) * count + 35) / (count + 10) + floor / price


def matches_features(text, required, excluded):
    def literal(value):
        return re.sub(r"[^a-z0-9\u4e00-\u9fff]", "", value.casefold())

    facts = literal(text)
    return all(literal(x) in facts for x in required) and not any(
        literal(x) in facts for x in excluded
    )
