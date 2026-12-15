"""Compile catalog filters from a verified branch; search rewrites are ranking hints only."""
from dataclasses import replace

from search.catalog_understanding import parse_rules
from search.strategy import Strategy


def strategy_for(source, index=0, retrieval=None):
    item = source.items[index]
    prices = [item.unit_price, source.total_budget]
    caps = [(p.max_minor - int(not p.max_inclusive)) // units
            for p, units in zip(prices, (1, item.quantity)) if p and p.max_minor is not None]
    preferences = [p.value for p in (*source.preferences, *item.preferences)]
    return Strategy(
        source.objective, item.quantity, tuple(preferences + list(source.scenarios)),
        min(caps) / 100 if caps else None, bundle=len(source.items) > 1,
        retrieval=retrieval, source=source, item_index=index,
    )


def compile_query(query, strategy, vocabulary):
    source = strategy.source
    item = source.items[strategy.item_index]
    base = parse_rules(item.category, vocabulary)
    words = [item.category, *strategy.preferences]
    if strategy.retrieval or strategy.bundle:
        words.append(query)
    brands, denied, devices, features, avoided = [], [], [], [], []
    for condition in item.conditions:
        include = condition.operator == "include"
        if include:
            words.extend(condition.values)
        if condition.field == "brand":
            (brands if include else denied).extend(condition.values)
        elif condition.field == "compatible_device" and include and len(condition.values) == 1:
            devices.extend(parse_rules(condition.values[0], vocabulary).compatible_with)
        elif condition.field in ("ingredient", "feature"):
            (features if include else avoided).extend(condition.values)
    bounds = []
    for measure in item.measurements:
        for op, amount in ((">=", measure.minimum), ("<=", measure.maximum)):
            if amount is not None:
                bounds.append(dict(attribute=measure.attribute, op=op, value=amount))
    floor = item.unit_price.minimum_minor if item.unit_price else 0
    if not strategy.bundle and source.total_budget:
        floor = max(floor, -(-source.total_budget.minimum_minor // item.quantity))
    text = " ".join(dict.fromkeys(words))
    signals = parse_rules(text, vocabulary)
    if not base.sub_category and not base.category:
        # A structured category must not fall through to every primary product.
        base = replace(base, unavailable_terms=[item.category])
    return replace(
        base, original_query=query, retrieval_query=text, search_text=text,
        min_price=floor / 100 if floor else None, max_price=strategy.budget,
        brand_include=brands or base.brand_include, brand_exclude=denied,
        compatible_with=devices or base.compatible_with, numeric=bounds,
        excluded_attributes=avoided, features=features or base.features,
        aspects=signals.aspects, use_cases=signals.use_cases,
    )


def missing_compatibility(goal, vocabulary):
    """Only require exact host identity for catalog types molded for a device."""
    from search.catalog_search import _DEVICE_MODEL, _MODEL_SHAPED

    for item in goal.items:
        label = vocabulary.match_types(item.category)[0]
        if not label or not any(
            leaf in vocabulary.accessory_labels and _MODEL_SHAPED.search(leaf)
            for leaf in vocabulary.expand([label])
        ):
            continue
        names = [v for c in item.conditions
                 if c.field == "compatible_device" and c.operator == "include" for v in c.values]
        known = [d for name in names for d in parse_rules(name, vocabulary).compatible_with]
        if not names or (known and not any(_DEVICE_MODEL.match(d) for d in known)):
            return item.category
    return None
