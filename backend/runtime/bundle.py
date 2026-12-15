from dataclasses import dataclass
from heapq import nsmallest
from itertools import product

from runtime.contracts import BATCH_SIZE
from runtime.goal_binding import offer_allowed, within
from runtime.validators import category_ok, check, limit, minor
from search.strategy import matches_features, value_score


@dataclass(frozen=True)
class Candidate:
    item: int
    detail: object
    sku: object
    card: dict
    quantity: int

    @property
    def cost(self):
        return minor(self.sku.price) * self.quantity

    @property
    def key(self):
        return self.detail.product_id

    def line(self):
        return {
            "item": self.item,
            "product_id": self.key,
            "sku_id": self.sku.sku_id,
            "unit_minor": minor(self.sku.price),
            "quantity": self.quantity,
        }


def eligible(item, detail, sku):
    if (
        sku.status != "active"
        or sku.stock_qty < item.quantity
        or sku.product_id != detail.product_id
    ):
        return False
    return matches_features(
        f"{detail.title} {detail.brand} {detail.attributes} {sku.properties}",
        item.required,
        item.excluded,
    )


def validate_selection(goal, rows):
    check([r.item for r in rows] == list(range(len(goal.items))), "missing_category")
    check(len({r.key for r in rows}) == len(rows), "duplicate_product")
    for row, item in zip(rows, goal.items):
        check(
            row.quantity == item.quantity
            and category_ok(item.category, row.detail)
            and row.sku in row.detail.skus
            and eligible(item, row.detail, row.sku)
            and offer_allowed(goal, row.item, row.detail, row.sku, minor(row.sku.price)),
            "invalid_sku",
        )
    total = sum(r.cost for r in rows)
    check(limit(goal) is None or total <= limit(goal), "over_budget", total_minor=total)
    if goal.structured and goal.structured.total_budget:
        check(within(goal.structured.total_budget, total), "budget_mismatch")
    return total


def combinations(goal, pools):
    # Keep exhaustive evaluation for small baskets.
    cap = limit(goal)
    cheapest = [min(p, key=lambda x: x.cost) for p in pools]
    low = sum(r.cost for r in cheapest)
    check(
        cap is None or low <= cap,
        "over_budget",
        minimum_minor=low,
        budget_minor=cap,
        costs=[r.cost for r in cheapest],
    )
    feasible = (
        rows
        for rows in product(*pools)
        if len({r.key for r in rows}) == len(rows)
        and (cap is None or sum(r.cost for r in rows) <= cap)
        and (not goal.structured or not goal.structured.total_budget
             or within(goal.structured.total_budget, sum(r.cost for r in rows)))
    )

    # Keep the verified branch ordering when pruning the Cartesian product.
    positions = [{row.key: i for i, row in enumerate(pool)} for pool in pools]

    budget = goal.structured.total_budget if goal.structured else None

    def rank(rows):
        cost = sum(r.cost for r in rows)
        distance = budget.distance(cost) if budget and len(rows) == len(pools) else 0
        if goal.objective == "value":
            quality = sum(
                value_score(r.card.get("rating"), r.cost, cheapest[r.item].cost)
                for r in rows
            )
            return distance, -quality, cost, tuple(r.key for r in rows)
        penalty = (
            sum(positions[r.item][r.key] for r in rows)
            if goal.objective == "fit"
            else 0
        )
        return distance, penalty, cost, tuple(r.key for r in rows)

    if len(pools) > BATCH_SIZE:
        # Bounded beam. Reserve cheap and high-cost paths for upper and lower bounds.
        beam = [()]
        remaining = low
        for i, pool in enumerate(pools):
            remaining -= cheapest[i].cost
            expanded = [
                rows + (candidate,) for rows in beam for candidate in pool
                if all(r.key != candidate.key for r in rows)
                and (cap is None or sum(r.cost for r in rows) + candidate.cost + remaining <= cap)
            ]
            if i == len(pools) - 1:
                beam = expanded
                break
            by_cost = sorted(expanded, key=lambda rows: sum(r.cost for r in rows))
            keep = nsmallest(192, expanded, key=rank) + by_cost[:32] + by_cost[-32:]
            beam = list({tuple(r.key for r in rows): rows for rows in keep}.values())
        feasible = (rows for rows in beam if not goal.structured or not goal.structured.total_budget
                    or within(goal.structured.total_budget, sum(r.cost for r in rows)))
    options = nsmallest(8, feasible, key=rank)
    check(options, "no_combination")
    return options
