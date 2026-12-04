"""Generate the larger English Amazon eval sets from hand-written wording and catalog facts.

    python -m eval.build_amazon_cases [--check]

Writes three files next to the hand-written sets in ``eval/datasets``:

- ``amazon_query_cases_gen.json``: query understanding, every leaf type plus budgets, brands,
  ingredients, measurements, devices, out-of-catalog requests and multi-turn changes.
- ``amazon_routing_cases_gen.json``: routing over four product lists, the cart, waiting
  questions and earlier visits.
- ``amazon_retrieval_cases.json``: retrieval queries with criteria; the eval derives relevant
  products from the catalog when it runs, so labels follow the catalog it is pointed at.

Expected values come from what each message means (see ``amazon_case_phrases``); budgets
and brands are drawn from the catalog so every request is one the catalog can answer.
No model is called. Output is deterministic: the same catalog and seed give the same files,
and ``--check`` fails when the files on disk are stale.

Each generated case has a ``split``. ``dev`` cases may be inspected while tuning prompts
and rules; ``test`` cases are for reporting and should not be tuned against.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import random
import re
import sqlite3
import sys
from typing import Any, Callable

from eval._common import DATASETS_DIR
from eval import amazon_case_phrases as P

SEED = 20261203
QUERY_OUT = DATASETS_DIR / "amazon_query_cases_gen.json"
ROUTING_OUT = DATASETS_DIR / "amazon_routing_cases_gen.json"
RETRIEVAL_OUT = DATASETS_DIR / "amazon_retrieval_cases.json"

_BRAND_SHAPE = re.compile(r"^[A-Za-z][A-Za-z .&'+-]{2,24}$")
# Brand names that read as ordinary words in a request ("Unique balloons").
_WORDLIKE_BRANDS = {"unique", "home", "simple", "classic", "natural", "basic", "comfort", "premium", "deluxe", "elegant"}
_NUMBER_WORDS = {
    5: "five", 10: "ten", 15: "fifteen", 20: "twenty", 25: "twenty-five", 30: "thirty", 40: "forty",
    50: "fifty", 60: "sixty", 70: "seventy", 75: "seventy-five", 80: "eighty", 90: "ninety", 100: "a hundred",
    150: "a hundred and fifty", 200: "two hundred",
}
_MEASURE_NAMES = {
    "battery_hours": "battery life", "storage_gb": "storage size", "cable_length_ft": "cable length",
    "wattage": "wattage", "spf": "SPF", "capacity_cups": "capacity", "volume_ml": "bottle size",
}


# ---------------------------------------------------------------------------
# Catalog facts
# ---------------------------------------------------------------------------


class Catalog:
    """Per-leaf prices and brands, read once from the catalog database."""

    def __init__(self, db_path: Path) -> None:
        from search.catalog_understanding import load_vocabulary

        with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            self.vocabulary = load_vocabulary(conn)
            rows = conn.execute(
                """SELECT p.product_id, p.sub_category, p.brand, r.min_price, a.is_generic_brand
                   FROM products p JOIN amazon_product_metadata a USING (product_id)
                   JOIN product_price_ranges r USING (product_id)
                   WHERE p.status = 'active' ORDER BY p.product_id"""
            ).fetchall()
            self.groups = {row["label"]: row["catalog_group"] for row in conn.execute(
                "SELECT label, catalog_group FROM catalog_taxonomy")}
        self.prices: dict[str, list[float]] = defaultdict(list)
        brand_counts: dict[str, Counter[str]] = defaultdict(Counter)
        digest = hashlib.sha256()
        for row in rows:
            self.prices[row["sub_category"]].append(row["min_price"])
            if not row["is_generic_brand"]:
                brand_counts[row["sub_category"]][row["brand"]] += 1
            digest.update(f"{row['product_id']}|{row['sub_category']}|{row['brand']}|{row['min_price']}\n".encode())
        self.digest = digest.hexdigest()
        for prices in self.prices.values():
            prices.sort()
        self.brands = {
            leaf: [brand for brand, count in counts.most_common() if count >= 3 and self._usable_brand(brand)]
            for leaf, counts in brand_counts.items()
        }
        missing = sorted(set(P.LEAF_PHRASES) ^ set(self.prices))
        if missing:
            raise ValueError(f"Leaf phrases and catalog leaves differ: {missing}")

    def _usable_brand(self, brand: str) -> bool:
        """A brand a shopper can name without it reading as a product word."""
        return (
            bool(_BRAND_SHAPE.match(brand)) and brand.casefold() not in _WORDLIKE_BRANDS
            and not any(pattern.search(brand) for pattern in self.vocabulary.patterns.values())
        )

    def quantile(self, leaf: str, q: float) -> float:
        prices = self.prices[leaf]
        return prices[int(q * (len(prices) - 1))]

    def accepted(self, leaf: str) -> list[str]:
        group = self.groups.get(leaf)
        return [leaf, *([group] if group else []), *P.EXTRA_ACCEPTED.get(leaf, ())]


def nice(amount: float) -> int:
    """A round budget a shopper would say: $5 steps under $20, $10 under $100, then $25 and $50."""
    step = 5 if amount < 20 else 10 if amount < 100 else 25 if amount < 300 else 50
    return max(step, int(round(amount / step)) * step)


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.casefold()).strip("-")


def assign_splits(cases: list[dict[str, Any]], legacy_ids: set[str] = frozenset()) -> None:
    """Half of each tag goes to test, chosen by a hash of the case id so it never shifts."""
    by_tag: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        by_tag[case["tags"][0]].append(case)
    for members in by_tag.values():
        members.sort(key=lambda case: hashlib.sha256(case["id"].encode()).hexdigest())
        for i, case in enumerate(members):
            case["split"] = "dev" if i % 2 == 0 else "test"
    clash = legacy_ids & {case["id"] for case in cases}
    if clash:
        raise ValueError(f"Generated ids collide with hand-written ones: {sorted(clash)}")


def _unique_ids(cases: list[dict[str, Any]]) -> None:
    seen = Counter(case["id"] for case in cases)
    duplicates = [case_id for case_id, count in seen.items() if count > 1]
    if duplicates:
        raise ValueError(f"Duplicate case ids: {duplicates}")


# ---------------------------------------------------------------------------
# Query understanding
# ---------------------------------------------------------------------------


def _case(case_id: str, tag: str, turns: list[str], expect: dict[str, Any]) -> dict[str, Any]:
    return {"id": case_id, "tags": [tag], "turns": turns, "expect": expect}


def _budget(rng: random.Random, catalog: Catalog, leaf: str, kind: str) -> tuple[str, dict[str, Any]]:
    """A budget phrase for this leaf and the min/max it means."""
    p50, p25, p75 = (nice(catalog.quantile(leaf, q)) for q in (0.5, 0.25, 0.75))
    if kind == "max":
        template = rng.choice(("under ${x}", "below ${x}", "for less than ${x}", "for no more than ${x}",
                               ", ${x} or less", "with a budget of ${x}"))
        return template.format(x=p50), {"min": None, "max": p50}
    if kind == "min":
        template = rng.choice(("over ${x}", "above ${x}", "for more than ${x}", "that costs at least ${x}"))
        return template.format(x=p75), {"min": p75, "max": None}
    if kind == "range":
        high = p75 if p75 > p25 else p25 + nice(p25 / 2)
        template = rng.choice(("between ${a} and ${b}", "${a}-${b}", "from ${a} to ${b}"))
        return template.format(a=p25, b=high), {"min": p25, "max": high}
    if kind == "around":
        template = rng.choice(("around ${x}", "for about ${x}", "roughly ${x}"))
        return template.format(x=p50), {"min": round(p50 * 0.75, 2), "max": round(p50 * 1.25, 2)}
    words = _NUMBER_WORDS.get(p50)
    if words is None:  # no natural spoken form for this amount; say it with digits
        return _budget(rng, catalog, leaf, "max")
    return f"under {words} dollars", {"min": None, "max": p50}


def _join(phrase: str, tail: str) -> str:
    return f"{phrase}{tail}" if tail.startswith(",") else f"{phrase} {tail}"


def query_cases(catalog: Catalog) -> list[dict[str, Any]]:
    rng = random.Random(SEED)
    leaves = sorted(P.LEAF_PHRASES)
    cases: list[dict[str, Any]] = []

    for leaf in leaves:
        plain, other = P.LEAF_PHRASES[leaf]
        cases.append(_case(f"g-type-{slug(leaf)}", "type", [plain],
                           {"type": catalog.accepted(leaf), "min": None, "max": None, "not_sold": False}))
        frame = rng.choice(P.REQUEST_FRAMES)
        cases.append(_case(f"g-type-alt-{slug(leaf)}", "type_alt", [frame.format(p=other)],
                           {"type": catalog.accepted(leaf)}))

    kinds = ["max", "min", "range", "around", "words"]
    for i, leaf in enumerate(rng.sample(leaves, 45)):
        kind = kinds[i % len(kinds)]
        tail, prices = _budget(rng, catalog, leaf, kind)
        cases.append(_case(f"g-budget-{kind}-{slug(leaf)}", f"budget_{kind}",
                           [_join(P.LEAF_PHRASES[leaf][0], tail)], {"type": catalog.accepted(leaf), **prices}))

    branded = [leaf for leaf in leaves if catalog.brands.get(leaf)]
    include_frames = ("{b} {p}", "{p} by {b}", "{p} from {b}", "only {b} {p}", "{p}, {b} only")
    for i, leaf in enumerate(rng.sample(branded, min(36, len(branded)))):
        brand = rng.choice(catalog.brands[leaf][:4])
        text = include_frames[i % len(include_frames)].format(b=brand, p=P.LEAF_PHRASES[leaf][0])
        cases.append(_case(f"g-brand-in-{slug(leaf)}", "brand_include", [text],
                           {"type": catalog.accepted(leaf), "brand_in": [brand]}))
    exclude_frames = ("{p}, not {b}", "{p} but no {b}", "{p}, anything except {b}", "{p}, avoid {b}")
    for i, leaf in enumerate(rng.sample(branded, min(18, len(branded)))):
        brand = rng.choice(catalog.brands[leaf][:4])
        text = exclude_frames[i % len(exclude_frames)].format(b=brand, p=P.LEAF_PHRASES[leaf][0])
        cases.append(_case(f"g-brand-out-{slug(leaf)}", "brand_exclude", [text],
                           {"type": catalog.accepted(leaf), "brand_out": [brand]}))

    for i, (leaf, attributes) in enumerate(sorted(P.EXCLUDABLE.items())):
        plain = P.LEAF_PHRASES[leaf][0]
        first = rng.choice(attributes)
        frame = P.EXCLUSION_FRAMES[i % len(P.EXCLUSION_FRAMES)]
        text = frame.format(p=plain, a=_avoid_word(first, free="-free" in frame))
        cases.append(_case(f"g-ingredient-{slug(leaf)}", "ingredient_exclude", [text],
                           {"type": catalog.accepted(leaf), "excl_attr": [first]}))
        if len(attributes) >= 2:
            a, b = rng.sample(attributes, 2)
            text = rng.choice((f"{plain} without {_avoid_word(a)} or {_avoid_word(b)}",
                               f"{_avoid_word(a, free=True)}-free and {_avoid_word(b, free=True)}-free {plain}",
                               f"{plain} with no {_avoid_word(a)} and no {_avoid_word(b)}"))
            cases.append(_case(f"g-ingredient-two-{slug(leaf)}", "ingredient_exclude_two", [text],
                               {"type": catalog.accepted(leaf), "excl_attr": sorted([a, b])}))

    for i, (leaf, tail, numeric) in enumerate(P.NUMERIC_CASES):
        cases.append(_case(f"g-measure-{slug(leaf)}-{i}", "measurement", [f"{P.LEAF_PHRASES[leaf][0]} {tail}"],
                           {"type": catalog.accepted(leaf), "numeric": [numeric], "min": None, "max": None}))
    for i, (leaf, text, budget, numeric) in enumerate(P.NUMERIC_WITH_BUDGET):
        cases.append(_case(f"g-measure-budget-{slug(leaf)}-{i}", "measurement_budget", [text],
                           {"type": catalog.accepted(leaf), "numeric": [numeric], "max": budget}))

    for text, types, devices, budget in P.DEVICE_CASES:
        expect: dict[str, Any] = {"type": types, "devices": sorted(devices)}
        if budget is not None:
            expect["max"] = budget
        cases.append(_case(f"g-device-{slug(text)}", "device", [text], expect))
    for text, types, excluded in P.TYPE_EXCLUSIONS:
        cases.append(_case(f"g-type-exclude-{slug(text)}", "type_exclude", [text],
                           {"type": types, "excl_type": excluded}))
    for text, types, features in P.FEATURE_CASES:
        cases.append(_case(f"g-feature-{slug(text)}", "feature", [text], {"type": types, "features_has": features}))
    for text in P.OUT_OF_CATALOG:
        cases.append(_case(f"g-outside-{slug(text)}", "out_of_catalog", [text], {"not_sold": True}))
    for text in P.AUDIENCE_GAPS:
        cases.append(_case(f"g-audience-{slug(text)}", "audience_gap", [text], {"not_sold": True}))
    for tag, text, expect in P.ROBUSTNESS_CASES:
        cases.append(_case(f"g-{tag}-{slug(text)[:48]}", tag, [text], expect))

    cases.extend(_multi_turn_cases(rng, catalog, leaves, branded))
    _unique_ids(cases)
    return cases


def _avoid_word(attribute: str, free: bool = False) -> str:
    """'parabens' when avoided, 'paraben' before '-free'; BPA keeps its capitals."""
    if attribute == "bpa":
        return "BPA"
    return attribute if free else P.ATTRIBUTE_WORDS[attribute]


def _multi_turn_cases(
    rng: random.Random, catalog: Catalog, leaves: list[str], branded: list[str],
) -> list[dict[str, Any]]:
    cases = []

    def add(kind: str, leaf: str, turns: list[str], expect: dict[str, Any]) -> None:
        cases.append(_case(f"g-turns-{kind}-{slug(leaf)}", f"turns_{kind}", turns, expect))

    for leaf in rng.sample(leaves, 6):
        x = nice(catalog.quantile(leaf, 0.5))
        follow = rng.choice(("under ${x}", "keep it under ${x}", "my budget is ${x}")).format(x=x)
        add("add-budget", leaf, [P.LEAF_PHRASES[leaf][0], follow], {"type": catalog.accepted(leaf), "max": x})
    for leaf in rng.sample(leaves, 5):
        x = nice(catalog.quantile(leaf, 0.25))
        y = nice(catalog.quantile(leaf, 0.75))
        y = y if y > x else x + nice(x)
        follow = rng.choice(("actually up to ${y}", "make that under ${y}", "I can go up to ${y}")).format(y=y)
        add("change-budget", leaf, [f"{P.LEAF_PHRASES[leaf][0]} under ${x}", follow],
            {"type": catalog.accepted(leaf), "max": y})
    for leaf in rng.sample(branded, 5):
        brand = rng.choice(catalog.brands[leaf][:4])
        follow = rng.choice(("only {b}", "just {b} please", "show me {b} ones")).format(b=brand)
        add("add-brand", leaf, [P.LEAF_PHRASES[leaf][0], follow], {"type": catalog.accepted(leaf), "brand_in": [brand]})
    for leaf in rng.sample(branded, 4):
        brand = rng.choice(catalog.brands[leaf][:4])
        follow = rng.choice(("no {b}", "not {b} please", "anything but {b}")).format(b=brand)
        add("exclude-brand", leaf, [P.LEAF_PHRASES[leaf][0], follow], {"type": catalog.accepted(leaf), "brand_out": [brand]})
    excludable = sorted(P.EXCLUDABLE)
    for leaf in rng.sample(excludable, 4):
        attribute = rng.choice(P.EXCLUDABLE[leaf])
        follow = rng.choice((f"without {_avoid_word(attribute)}", f"{_avoid_word(attribute, free=True)}-free please",
                             f"no {_avoid_word(attribute)} please"))
        add("add-ingredient", leaf, [P.LEAF_PHRASES[leaf][0], follow],
            {"type": catalog.accepted(leaf), "excl_attr": [attribute]})
    for leaf in rng.sample([leaf for leaf in excludable if len(P.EXCLUDABLE[leaf]) >= 2], 4):
        kept, released = rng.sample(P.EXCLUDABLE[leaf], 2)
        follow = rng.choice(("I'm okay with {n} actually", "actually I don't mind {n}", "{n} is fine after all"))
        add("release-ingredient", leaf,
            [f"{P.LEAF_PHRASES[leaf][0]} without {_avoid_word(kept)} or {_avoid_word(released)}",
             follow.format(n=_avoid_word(released))],
            {"type": catalog.accepted(leaf), "excl_attr": [kept]})
    measured = list(P.NUMERIC_CASES)
    for leaf, tail, numeric in rng.sample(measured, 4):
        add("add-measure", leaf, [P.LEAF_PHRASES[leaf][0], tail], {"type": catalog.accepted(leaf), "numeric": [numeric]})
    for leaf, tail, numeric in rng.sample([c for c in measured if c[2][0] != "spf"], 3):
        name = _MEASURE_NAMES[numeric[0]]
        follow = rng.choice((f"the {name} doesn't matter", f"forget the {name} requirement", f"any {name} is fine"))
        add("release-measure", leaf, [f"{P.LEAF_PHRASES[leaf][0]} {tail}", follow],
            {"type": catalog.accepted(leaf), "numeric": []})
    by_category: dict[str, list[str]] = defaultdict(list)
    for leaf in leaves:
        by_category[catalog.vocabulary.labels[leaf]].append(leaf)
    for category in sorted(by_category):
        for _ in range(2 if category != "Electronics" else 1):
            first, second = rng.sample(by_category[category], 2)
            x = nice(catalog.quantile(first, 0.5))
            follow = rng.choice(("actually show me {p} instead", "never mind, {p}", "switch to {p}"))
            add("switch-type", second, [f"{P.LEAF_PHRASES[first][0]} under ${x}", follow.format(p=P.LEAF_PHRASES[second][0])],
                {"type": catalog.accepted(second)})
    for turns, types, devices in (
        (["iPhone 13 case", "for the iPhone 15 instead"], ["Phone Cases", "Phone Basic Cases"], ["iphone", "iphone_15"]),
        (["case for iPhone 12", "actually it's an iPhone 14 Pro"], ["Phone Cases", "Phone Basic Cases"], ["iphone", "iphone_14_pro"]),
        (["screen protector for iPhone 13", "sorry, iPhone 15 Pro"], ["Phone Screen Protectors", "Screen Protectors"],
         ["iphone", "iphone_15_pro"]),
    ):
        cases.append(_case(f"g-turns-switch-device-{slug(turns[1])}", "turns_switch-device", turns,
                           {"type": types, "devices": sorted(devices)}))
    for leaf in rng.sample(branded, 4):
        x = nice(catalog.quantile(leaf, 0.75))
        brand = rng.choice(catalog.brands[leaf][:4])
        add("three", leaf, [P.LEAF_PHRASES[leaf][0], f"under ${x}", f"only {brand}"],
            {"type": catalog.accepted(leaf), "max": x, "brand_in": [brand]})
    return cases


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------

_ORDINAL = {
    1: ["the first one", "the 1st one", "number 1", "the top one"],
    2: ["the second one", "the 2nd one", "number 2"],
    3: ["the third one", "the 3rd one", "number 3", "the middle one"],
    4: ["the fourth one", "the 4th one", "number 4"],
    5: ["the fifth one", "the 5th one", "the last one", "number 5"],
}
_SHORT = {1: ["first", "1st"], 2: ["second", "2nd"], 3: ["third", "3rd"], 4: ["fourth", "4th"], 5: ["fifth", "5th"]}


def _route(case_id: str, tag: str, message: str, state: dict[str, Any], expect: dict[str, Any]) -> dict[str, Any]:
    return {"id": case_id, "tags": [tag], "message": message, "state": state, "expect": expect}


def routing_cases(catalog: Catalog, legacy: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(SEED + 1)
    fixtures = {
        "lists": {
            name: {"query": spec["query"], "sub_category": spec["sub_category"], "noun": spec["noun"],
                   "items": spec["items"] or legacy["fixtures"][name]}
            for name, spec in P.ROUTING_LISTS.items()
        },
        "tshirt": legacy["fixtures"]["tshirt"],
        "cart": legacy["fixtures"]["cart"],
        "trail": {
            "products": [
                {"product_id": "amz_B09MMWM2Y8", "title": "JBL FLIP 5, Waterproof Portable Bluetooth Speaker, Gray",
                 "action": "bought", "at": "2026-11-28"},
                {"product_id": "amz_B07X5F81JS", "title": "Bose Noise Cancelling Wireless Bluetooth Headphones 700",
                 "action": "opened", "at": "2026-11-26"},
                {"product_id": "amz_B081T8YK5Z", "title": "Brooks Mens Ghost 12 Running Shoe", "action": "added", "at": "2026-11-20"},
            ],
            "searches": [
                {"query": "airpods", "sub_category": "Earbud Headphones", "at": "2026-11-29"},
                {"query": "laptop stand under $40", "sub_category": "Laptop Stands", "at": "2026-11-25"},
                {"query": "fragrance-free face moisturizer", "sub_category": "Face Moisturizers", "at": "2026-11-18"},
            ],
            "conversations": [
                {"at": "2026-11-30", "title": "Gift for dad",
                 "summary": "Compared coffee makers under $100; he liked the Cuisinart but wanted a thermal carafe."},
                {"at": "2026-11-22", "title": "Running gear",
                 "summary": "Looked at men's running shoes and athletic socks for a half marathon."},
            ],
        },
    }
    cases: list[dict[str, Any]] = []
    for name in sorted(P.ROUTING_LISTS):
        spec = P.ROUTING_LISTS[name]
        state = {"list": name}
        n = 0

        def add(tag: str, message: str, expect: dict[str, Any], extra: dict[str, Any] | None = None) -> None:
            nonlocal n
            n += 1
            cases.append(_route(f"g-{name}-{tag}-{n}", tag, message, {**state, **(extra or {})}, expect))

        for k in rng.sample(range(1, 6), 3):
            frame = rng.choice(("tell me more about {o}", "what do reviews say about {o}?", "details on {o} please",
                                "is {o} any good?", "what's the warranty on {o}?"))
            add("detail_ordinal", frame.format(o=rng.choice(_ORDINAL[k])), {"tool": ["product_detail"], "positions": [k]})
        for k in rng.sample(range(1, 6), 2):
            label = rng.choice((spec["names"][k - 1], spec["models"][k - 1]))
            question = rng.choice(spec["detail_questions"]).format(x=label)
            add("detail_named", question, {"tool": ["product_detail"], "positions": [k]})
        k = rng.randint(1, 5)
        add("detail_focus", rng.choice(("what do people complain about?", "how's the build quality?", "is it worth the price?")),
            {"tool": ["product_detail"], "positions": [k]}, {"focus": k})
        k = rng.randint(2, 4)
        if rng.random() < 0.5:
            add("detail_next", rng.choice(("what about the next one?", "and the one after that?")),
                {"tool": ["product_detail"], "positions": [k + 1]}, {"focus": k})
        else:
            add("detail_previous", rng.choice(("and the previous one?", "go back to the one before it")),
                {"tool": ["product_detail"], "positions": [k - 1]}, {"focus": k})

        a, b = sorted(rng.sample(range(1, 6), 2))
        add("compare_ordinal", rng.choice(("compare the {a} and {b}", "how does the {a} stack up against the {b}?",
                                           "{a} vs {b}, which is better?")).format(a=rng.choice(_SHORT[a]), b=rng.choice(_SHORT[b])),
            {"tool": ["compare"], "positions": [a, b]})
        a, b = sorted(rng.sample(range(1, 6), 2))
        add("compare_named", rng.choice(("{x} vs {y}", "which is better, the {x} or the {y}?", "compare the {x} with the {y}")).format(
            x=spec["names"][a - 1], y=spec["names"][b - 1]), {"tool": ["compare"], "positions": [a, b]})
        if rng.random() < 0.5:
            add("compare_range", "compare the first three", {"tool": ["compare"], "positions": [1, 2, 3]})
        else:
            add("compare_range", "compare the last two", {"tool": ["compare"], "positions": [4, 5]})

        for k in rng.sample(range(1, 6), 2):
            frame = rng.choice(("add {o} to my cart", "I'll take {o}", "put {o} in my cart", "buy {o}"))
            add("add_ordinal", frame.format(o=rng.choice(_ORDINAL[k])), {"tool": ["cart"], "cart_action": "add", "positions": [k]})
        k = rng.randint(1, 5)
        add("add_named", rng.choice(("I'll take the {b}", "add the {b} to my cart", "I want to buy the {b}")).format(b=spec["names"][k - 1]),
            {"tool": ["cart"], "cart_action": "add", "positions": [k]})
        k, quantity = rng.randint(1, 5), rng.choice((2, 3))
        add("add_quantity", rng.choice(("add {q} of {o}", "I'd like {w} of {o}")).format(
            q=quantity, w={2: "two", 3: "three"}[quantity], o=rng.choice(_ORDINAL[k])),
            {"tool": ["cart"], "cart_action": "add", "positions": [k], "quantity": quantity})
        k = rng.randint(1, 5)
        add("add_focus", rng.choice(("add it to my cart", "I'll take this one", "buy it")),
            {"tool": ["cart"], "cart_action": "add", "positions": [k]}, {"focus": k})

        k = rng.randint(1, 5)
        add("similar", rng.choice(("show me something like {o}", "anything similar to {o}?")).format(o=rng.choice(_ORDINAL[k])),
            {"tool": ["similar"], "positions": [k], "cheaper": False})
        k = rng.randint(1, 5)
        add("similar_cheaper", rng.choice(("something like the {b} but cheaper", "similar to the {b} but less expensive")).format(
            b=spec["names"][k - 1]), {"tool": ["similar"], "positions": [k], "cheaper": True})
        if spec.get("accessory"):
            k = rng.randint(1, 5)
            add("accessories", spec["accessory"].format(o=rng.choice(_SHORT[k])), {"tool": ["accessories"], "positions": [k]})

        add("refine_budget", rng.choice(("under ${x}", "anything under ${x}?", "keep it below ${x}")).format(x=nice(
            catalog.quantile(fixtures["lists"][name]["sub_category"], 0.25))), {"tool": ["refine"], "clear": [], "cheaper": False})
        add("refine_cheaper", rng.choice(("cheaper ones please", "anything less expensive?", "too pricey, show me cheaper")),
            {"tool": ["refine"], "cheaper": True})
        add("refine_feature", spec["feature"], {"tool": ["refine"]})
        other = rng.choice([leaf for leaf in P.LEAF_PHRASES if leaf != fixtures["lists"][name]["sub_category"]
                            and catalog.vocabulary.labels[leaf] != "Electronics"])
        add("new_search", rng.choice(("now find me a {p}", "actually I need a {p}", "show me a {p}")).format(p=P.LEAF_PHRASES[other][0]),
            {"tool": ["recommend"]})

    def add_plain(tag: str, message: str, state: dict[str, Any], expect: dict[str, Any]) -> None:
        cases.append(_route(f"g-{tag}-{slug(message)[:40]}", tag, message, state, expect))

    for leaf in rng.sample(sorted(P.LEAF_PHRASES), 6):
        tail, _ = _budget(rng, catalog, leaf, "max")
        add_plain("first_search", _join(P.LEAF_PHRASES[leaf][0], tail), {}, {"tool": ["recommend"]})
    for message in ("just looking around", "I have sensitive skin", "I usually wear a size 10", "I never buy Maybelline"):
        add_plain("clarify", message, {}, {"tool": ["clarify"]})
    for message in ("hi there", "hello!"):
        add_plain("greeting", message, {}, {"tool": ["clarify", "fallback"]})
    for message in ("who won the game last night?", "write me a poem about the sea", "what's 17 times 23?",
                    "how do I reset my wifi router?", "tell me a joke", "what's the capital of Australia?"):
        add_plain("fallback", message, {}, {"tool": ["fallback"]})
    for message in ("what should I look for in a mattress?", "how do I choose a good skillet?", "any tips for buying running shoes?",
                    "is a drip coffee maker or an espresso machine better for beginners?",
                    "what's the difference between over-ear headphones and earbuds?", "how much SPF do I really need?"):
        add_plain("buying_guide", message, {}, {"tool": ["buying_guide"]})
    for message, action, extra in (
        ("what's in my cart?", "view", {}), ("open my cart", "view", {}), ("I'm ready to check out", "checkout", {}),
        ("complete my purchase", "checkout", {}), ("show my past orders", "order_history", {}),
        ("what did I order last month?", "order_history", {}), ("reorder everything from my last order", "reorder", {"whole_order": True}),
        ("buy the Champion shirt again", "reorder", {"whole_order": False}),
    ):
        add_plain("cart_plain", message, {}, {"tool": ["cart"], "cart_action": action, **extra})

    cart_state = {"list": "speakers", "cart_view": True}
    for message, expect in (
        ("remove the first item", {"cart_action": "remove", "cart_item": 1}),
        ("take the Champion one out of my cart", {"cart_action": "remove", "cart_item": 2}),
        ("change the second item to 3", {"cart_action": "set_quantity", "cart_item": 2, "quantity": 3}),
        ("make it 2 of the first item", {"cart_action": "set_quantity", "cart_item": 1, "quantity": 2}),
        ("checkout now", {"cart_action": "checkout"}),
        ("also add the Bose", {"cart_action": "add", "positions": [5]}),
    ):
        add_plain("cart_view", message, cart_state, {"tool": ["cart"], **expect})
    added = {"list": "speakers", "last_added": True}
    for message, expect in (
        ("can I get it in medium instead?", {"cart_action": "change_spec", "size_step": 0}),
        ("go one size bigger", {"cart_action": "change_spec", "size_step": 1}),
        ("a size down please", {"cart_action": "change_spec", "size_step": -1}),
        ("do it in black", {"cart_action": "change_spec"}),
        ("I need 3 of those", {"cart_action": "set_quantity", "quantity": 3}),
        ("actually I want two of them", {"cart_action": "set_quantity", "quantity": 2}),
    ):
        add_plain("after_add", message, added, {"tool": ["cart"], **expect})
    waiting = {"list": "speakers", "pending": "cart_sku"}
    for message, expect in (
        ("large, black", {"tool": ["cart"], "cart_action": "answer"}),
        ("M", {"tool": ["cart"], "cart_action": "answer"}),
        ("small in gray please", {"tool": ["cart"], "cart_action": "answer"}),
        ("forget it", {"tool": ["cart"], "cart_action": "cancel"}),
        ("cancel that", {"tool": ["cart"], "cart_action": "cancel"}),
        ("go one size down", {"tool": ["cart"], "cart_action": "answer", "size_step": -1}),
        ("actually show me running shoes instead", {"tool": ["recommend"]}),
        ("show me my cart first", {"tool": ["cart"], "cart_action": "view"}),
    ):
        add_plain("pending_sku", message, waiting, expect)
    for name, message in (("headphones", "the first one"), ("coffee", "the Mr. Coffee please"), ("running", "the 2nd")):
        add_plain("pending_pick", message, {"list": name, "pending": "cart_pick"}, {"tool": ["cart"], "cart_action": "answer"})

    for list_name, said, message, cleared in (
        ("headphones", "over-ear headphones, no Beats", "any brand is fine", ["brand"]),
        ("coffee", "coffee makers under $80", "forget the budget", ["budget"]),
        ("speakers", "Bluetooth speakers of at least 20 watts", "the wattage doesn't matter anymore", ["measurements"]),
        ("headphones", "over-ear headphones for my iPhone 15", "it doesn't need to work with an iPhone", ["device"]),
        ("speakers", "waterproof Bluetooth speakers with a microphone", "forget about the features", ["features"]),
        ("coffee", "Cuisinart coffee makers under $80", "price and brand don't matter", ["brand", "budget"]),
        ("headphones", "over-ear headphones, no Beats or Skullcandy", "actually Skullcandy is okay", []),
    ):
        add_plain("refine_clear", message, {"list": list_name, "history": [["user", said]]}, {"tool": ["refine"], "clear": cleared})

    trail = {"trail": True}
    for message, expect in (
        ("what did we talk about last time?", {"tool": ["resume"], "history_conversation": 1}),
        ("let's pick up the gift search for my dad", {"tool": ["resume"], "history_conversation": 1}),
        ("what did you suggest for my running gear?", {"tool": ["resume"], "history_conversation": 2}),
        ("remind me what we decided about the coffee maker", {"tool": ["resume"], "history_conversation": 1}),
        ("do you remember I searched for airpods?", {"tool": ["recommend"], "history_search": 1}),
        ("run my laptop stand search again", {"tool": ["recommend"], "history_search": 2}),
        ("show me that moisturizer search from before", {"tool": ["recommend"], "history_search": 3}),
        ("something like the speaker I bought last time", {"tool": ["similar"], "history_item": 1}),
        ("anything similar to the shoes I added before, but cheaper", {"tool": ["similar"], "history_item": 3, "cheaper": True}),
        ("is the Bose I looked at earlier good for calls?", {"tool": ["product_detail"], "history_item": 2}),
        ("does the JBL I bought float?", {"tool": ["product_detail"], "history_item": 1}),
        ("a case for the headphones I looked at", {"tool": ["accessories"], "history_item": 2}),
        ("bluetooth speaker", {"tool": ["recommend"], "history_item": None, "history_search": None}),
        ("face moisturizer", {"tool": ["recommend"], "history_search": None}),
    ):
        add_plain("history", message, trail, expect)

    _unique_ids(cases)
    return cases, fixtures


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


MIN_RELEVANT = 3  # fewer known positives than this cannot separate stages


def retrieval_cases(catalog: Catalog, db_path: Path) -> list[dict[str, Any]]:
    from eval.retrieval_ablation_en import judge

    rng = random.Random(SEED + 2)
    leaves = sorted(P.LEAF_PHRASES)
    cases: list[dict[str, Any]] = []
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)

    def add(case_id: str, scope: str, query: str, criteria: dict[str, Any] | None, **extra: Any) -> None:
        case = {"id": case_id, "tags": [scope], "query": query, "criteria": criteria, **extra}
        if criteria:
            relevant, unjudged = judge(case, conn)
            if len(relevant) < MIN_RELEVANT:
                return  # the catalog has too few confirmed matches to score this query
            case["relevant_at_build"] = len(relevant)
            case["unjudged_at_build"] = len(unjudged)
        cases.append(case)

    for leaf in rng.sample(leaves, 25):
        add(f"r-type-{slug(leaf)}", "type", P.LEAF_PHRASES[leaf][0], {"leaf": leaf})
    for leaf in rng.sample(leaves, 25):
        x = nice(catalog.quantile(leaf, 0.5))
        add(f"r-budget-{slug(leaf)}", "type_budget", f"{P.LEAF_PHRASES[leaf][0]} under ${x}", {"leaf": leaf, "max_usd": x})
    branded = [leaf for leaf in leaves if catalog.brands.get(leaf)]
    for leaf in rng.sample(branded, 15):
        brand = rng.choice(catalog.brands[leaf][:4])
        add(f"r-brand-{slug(leaf)}", "type_brand", f"{brand} {P.LEAF_PHRASES[leaf][0]}", {"leaf": leaf, "brands": [brand]})
    for leaf in rng.sample(branded, 5):
        brand = catalog.brands[leaf][0]
        add(f"r-not-brand-{slug(leaf)}", "type_not_brand", f"{P.LEAF_PHRASES[leaf][0]}, not {brand}",
            {"leaf": leaf, "exclude_brands": [brand]})
    for i, (leaf, tail, numeric) in enumerate(P.NUMERIC_CASES):
        add(f"r-measure-{slug(leaf)}-{i}", "measurement", f"{P.LEAF_PHRASES[leaf][0]} {tail}", {"leaf": leaf, "numeric": numeric})
    for leaf, attributes in sorted(P.EXCLUDABLE.items()):
        attribute = attributes[0]
        add(f"r-free-of-{slug(leaf)}", "ingredient_free", f"{_avoid_word(attribute, free=True)}-free {P.LEAF_PHRASES[leaf][0]}",
            {"leaf": leaf, "free_of": attribute})
    for text, types, features in P.FEATURE_CASES:
        add(f"r-feature-{slug(text)}", "feature", text, {"leaf": types[0], "feature": features[0]})
    for text in P.OUT_OF_CATALOG[::2]:
        add(f"r-outside-{slug(text)}", "out_of_catalog", text, None, out_of_catalog=True)
    for text in P.SEMANTIC_RETRIEVAL_QUERIES:
        add(f"r-semantic-{slug(text)[:48]}", "semantic", text, None, judgment="pending")
    conn.close()
    _unique_ids(cases)
    return cases


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def _tag_counts(cases: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for case in cases:
        counts[case["tags"][0]][case["split"]] += 1
    return {tag: dict(sorted(c.items())) for tag, c in sorted(counts.items())}


def build(db_path: Path) -> dict[Path, dict[str, Any]]:
    from eval._common import load_dataset

    catalog = Catalog(db_path)
    generator = hashlib.sha256(Path(__file__).read_bytes() + Path(P.__file__).read_bytes()).hexdigest()
    source = {"generator_sha256": generator, "catalog_sha256": catalog.digest, "seed": SEED}

    legacy_query = load_dataset("amazon_query_cases.json")
    queries = query_cases(catalog)
    assign_splits(queries, {case["id"] for case in legacy_query["cases"]})
    legacy_routing = load_dataset("amazon_routing_cases.json")
    routes, fixtures = routing_cases(catalog, legacy_routing)
    assign_splits(routes, {case["id"] for case in legacy_routing["cases"]})
    retrieval = retrieval_cases(catalog, db_path)
    assign_splits(retrieval)

    return {
        QUERY_OUT: {
            "description": (
                "Generated English query understanding cases; same fields as amazon_query_cases.json, plus "
                "'features_has' (these feature values must be among the wanted features) and 'not_sold' (the "
                "catalog does not sell what was asked for: reported unavailable, or a device answered with its "
                "accessories instead). Built by "
                "eval/build_amazon_cases.py from hand-written wording and catalog prices and brands. "
                "'split' is dev (may be inspected while tuning) or test (report only)."
            ),
            **source, "counts": _tag_counts(queries), "cases": queries,
        },
        ROUTING_OUT: {
            "description": (
                "Generated English routing cases; same fields as amazon_routing_cases.json. 'list' names a product "
                "list in fixtures.lists ('true' means speakers); 'trail' adds the fixtures.trail products, searches "
                "and conversations from earlier visits; history_item, history_search and history_conversation are "
                "1-based positions in those lists, null meaning none. 'split' is dev or test."
            ),
            **source, "counts": _tag_counts(routes), "fixtures": fixtures, "cases": routes,
        },
        RETRIEVAL_OUT: {
            "description": (
                "English retrieval queries for the Amazon catalog. 'criteria' says which products are relevant and "
                "the eval derives the labels from the catalog database: leaf type, max_usd against the lowest SKU "
                "price, brands, exclude_brands. For measurement and free_of only products with an observed listing "
                "value are judged and the rest of the leaf is unjudged; for feature a product is relevant only when "
                "its listing confirms the feature. relevant_at_build and unjudged_at_build record the counts when "
                "the file was built. Out-of-catalog queries must return nothing. Semantic queries have judgment "
                "'pending' and are skipped until judged."
            ),
            **source, "counts": _tag_counts(retrieval), "cases": retrieval,
        },
    }


def _render(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False, indent=1) + "\n"


def main() -> None:
    from catalog_config import AMAZON_DB_PATH

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", type=Path, default=AMAZON_DB_PATH)
    parser.add_argument("--check", action="store_true", help="Fail if the files on disk differ from a fresh build.")
    args = parser.parse_args()
    outputs = build(args.db)
    stale = [path for path, data in outputs.items() if not path.exists() or path.read_text(encoding="utf-8") != _render(data)]
    if args.check:
        if stale:
            sys.exit("Stale generated eval files: " + ", ".join(p.name for p in stale))
        print("Generated eval files are up to date.")
        return
    for path, data in outputs.items():
        path.write_text(_render(data), encoding="utf-8")
        print(f"{path.name}: {len(data['cases'])} cases; " + json.dumps(data["counts"]))


if __name__ == "__main__":
    main()
