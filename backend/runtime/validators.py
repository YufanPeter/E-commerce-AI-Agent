"""Reject illegal graphs before dispatch, and check facts independently of the model."""

import re
from decimal import Decimal
from functools import lru_cache
from graphlib import CycleError, TopologicalSorter

from runtime.contracts import Issue, Plan
from runtime.goal_binding import project


def check(ok, code, **facts):
    if not ok:
        raise Issue(code, **facts)


def minor(price):
    amount = Decimal(str(price)) * 100
    check(
        amount.is_finite() and amount > 0 and amount == amount.to_integral_value(),
        "invalid_price",
    )
    return int(amount)


def limit(goal):
    return goal.budget_minor - int(goal.strict) if goal.budget_minor else None


def norm(text):
    text = text.lower().replace("mice", "mouse").replace("smartwatches", "smartwatch")
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]", "", text).removesuffix("s")


@lru_cache(maxsize=1)
def _taxonomy():
    from search.catalog_understanding import open_vocabulary
    from store.product_store import ProductStore

    return open_vocabulary(ProductStore())


def category_ok(category, detail):
    # Use the same aliases and group membership as catalog retrieval. Avoid
    # treating every title mentioning a device as an instance of that device.
    if getattr(detail, "catalog_source", None) and detail.sub_category:
        vocabulary = _taxonomy()
        exact = [
            name
            for name, pattern in vocabulary.patterns.items()
            if pattern.fullmatch(category.strip())
        ]
        if exact:
            return detail.sub_category in vocabulary.expand(exact)
    term = norm(category)
    sub = norm(detail.sub_category or "")
    return bool(
        term and (sub.endswith(term) or (not sub and term in norm(detail.title)))
    )


def validate_plan(plan: Plan, query: str, currency: str):
    g = plan.goal
    n = len(g.items)
    check(g.currency == currency, "wrong_currency")
    check(len({norm(i.category) for i in g.items}) == n, "duplicate_category")
    check(
        (n == 1 and g.count >= 2 and g.items[0].quantity == 1)
        or (n > 1 and g.count == 1 and g.objective != "compare"),
        "bad_count",
    )
    if g.structured is not None:
        check(g == project(g.structured), "goal_changed")
        reviews = g.structured.expected_output.evidence in ("reviews", "both")
    else:
        reviews = _validate_legacy_request(g, query, currency)
    nodes = {s.id: s for s in plan.steps}
    check(len(nodes) == len(plan.steps), "duplicate_node")
    for s in plan.steps:
        check(
            len(set(s.deps)) == len(s.deps) and set(s.deps) <= nodes.keys(),
            "bad_dependency",
        )
    try:
        list(TopologicalSorter({s.id: s.deps for s in plan.steps}).static_order())
    except CycleError:
        raise Issue("cycle") from None
    # Validate the entire graph, including otherwise unreachable branches.
    searches = {}
    details = {}
    evidence = {}
    joins = []
    picks = []
    for s in plan.steps:
        if s.op in ("search", "details", "evidence"):
            check(s.item is not None and s.item < n, "bad_item")
            group = {"search": searches, "details": details, "evidence": evidence}[s.op]
            check(s.item not in group, "duplicate_branch")
            group[s.item] = s.id
        else:
            (picks if s.op == "select" else joins).append(s)
    check(len(searches) == len(details) == n, "missing_branch")
    for idx in range(n):
        s = nodes[searches[idx]]
        check(not s.deps and s.query.strip() and s.top_k >= g.count, "invalid_search")
        check(nodes[details[idx]].deps == [s.id], "invalid_details")
        if idx in evidence:
            check(nodes[evidence[idx]].deps == [details[idx]], "invalid_evidence")
    if reviews:
        check(len(evidence) == n, "missing_evidence")
    check(
        len(joins) == 1
        and joins[0].op == ("bundle" if n > 1 else "compare")
        and set(joins[0].deps) == set(details.values()) | set(evidence.values()),
        "invalid_join",
    )
    check(
        len(picks) == int(g.objective != "compare")
        and all(p.deps == [joins[0].id] for p in picks),
        "invalid_selection",
    )


def _validate_legacy_request(g, query, currency):
    # Only plans created before structured goals use the original text checks.
    n = len(g.items)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", query.lower())
    check(
        not (
            ("$" in text and currency != "USD")
            or (re.search(r"[¥￥]|元", text) and currency != "CNY")
        ),
        "wrong_currency",
    )
    amounts = re.findall(r"[$¥￥]\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*元", text)
    if not amounts:
        amounts = re.findall(
            r"(?:under|below|at most|up to|budget(?: of)?|不超过|低于|预算)\s*(\d+(?:\.\d+)?)()",
            text,
        )
    if amounts:
        check(
            {minor(a or b) for a, b in amounts} == {g.budget_minor}, "budget_mismatch"
        )
    if re.search(
        r"(?:\bunder|\bbelow|低于|不超过|at most|up to)\s*[$¥￥]?\s*\d|\d\s*元?以内",
        text,
    ):
        check(
            g.strict
            == bool(re.search(r"(?:\bunder|\bbelow|低于)\s*[$¥￥]?\s*\d", text)),
            "budget_boundary",
        )
    if n == 1:
        size = re.search(
            r"\b(?:find|compare|show me)\s+(two|three|[2-9])\b|([两二三四五2-9])款",
            text,
        )
        if size:
            word = size[1] or size[2]
            check(
                g.count
                == {
                    "two": 2,
                    "three": 3,
                    "两": 2,
                    "二": 2,
                    "三": 3,
                    "2": 2,
                    "3": 3,
                }.get(word),
                "count_mismatch",
            )
    if re.search(
        r"\b(total|combined|altogether)\b|总预算|一共|合计", text
    ) and re.search(r"\band (?!compare|recommend|pick|choose)|和|、", text):
        check(n > 1, "missing_category")
    if re.search(r"不要推荐|do not recommend|don't recommend", text):
        check(g.objective == "compare", "negated_pick")
    elif re.search(
        r"\b(?:recommend|pick|choose)\b|推荐|帮我选", text
    ) and not re.search(r"\b(?:no|not|without|avoid|don't)\b|无需|不用|不要", text):
        check(g.objective != "compare", "recommendation_requires_select")
    if re.search(r"不要.*最便宜|not the cheapest", text):
        check(g.objective != "cheapest", "negated_pick")
    return bool(re.search(r"reviews?|评价|评论", text))
