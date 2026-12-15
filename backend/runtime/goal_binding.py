"""Bind validated requirements to the subset supported by the current DAG."""
from runtime.contracts import MAX_ITEMS, Goal, Issue, Item
from runtime.structured_goal import StructuredGoal


def project(source: StructuredGoal) -> Goal:
    if source.needs_clarification:
        raise Issue("goal_clarification")
    output = source.expected_output
    bundle = len(source.items) > 1
    if len(source.items) > MAX_ITEMS or any(i.quantity > 10 or len(i.category) > 60 for i in source.items):
        raise Issue("goal_capacity")
    if bundle:
        if output.comparison or output.alternatives not in (None, 1):
            raise Issue("bundle_comparison")
        count = 1
    else:
        count = output.alternatives or 2
        if count == 1 and output.selection:
            count = 2  # Compare internal candidates for a single winner.
        if count not in (2, 3) or source.items[0].quantity != 1:
            raise Issue("goal_capacity")
        if not (output.selection or output.comparison):
            raise Issue("goal_deliverable")
    budget = source.total_budget
    cap = budget.max_minor if budget else None
    if cap == 0:
        raise Issue("over_budget")
    objective = source.objective
    if not output.selection:
        objective = "fit" if bundle else "compare"
    preferences = [p.value for p in source.preferences]
    preferences.extend(source.scenarios)
    if not bundle:
        preferences.extend(p.value for p in source.items[0].preferences)
    return Goal(
        structured=source, currency=source.currency, objective=objective, count=count,
        items=[Item(category=i.category, quantity=i.quantity, required=[], excluded=[])
               for i in source.items],
        budget_minor=cap, strict=cap is not None and not budget.max_inclusive,
        preferences=list(dict.fromkeys(preferences)),
    )


def offer_allowed(goal, index, detail, sku, price_minor):
    """Recheck the original branch even after a search rewrite or checkpoint restore."""
    if not goal.structured:
        return True
    return branch_allowed(goal.structured.items[index], detail, sku, price_minor)


def branch_allowed(request, detail, sku, price_minor):
    from search.strategy import matches_features
    price = request.unit_price
    if price and not within(price, price_minor):
        return False
    for measurement in request.measurements:
        matches = False
        for raw in detail.attributes.get(measurement.attribute, []):
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            if ((measurement.minimum is None or measurement.minimum <= value)
                    and (measurement.maximum is None or value <= measurement.maximum)):
                matches = True
                break
        if not matches:
            return False
    for condition in request.conditions:
        field = condition.field
        if field == "ingredient" and condition.operator == "exclude":
            free = {norm_device(str(v)) for v in detail.attributes.get("free_of", [])}
            if any(norm_device(v) not in free for v in condition.values):
                return False
        if field == "brand":
            from search.catalog_search import same_brand
            hit = any(same_brand(detail.brand or "", v) or
                      (detail.brand or "").casefold() == v.casefold() for v in condition.values)
        else:
            facts = {
                "category": detail.sub_category,
                "ingredient": detail.attributes.get("contains", []),
                "compatible_device": sku.properties.get("compatible_device") or
                    detail.attributes.get("compatible_device", []),
                "model": sku.properties.get("model") or detail.title,
                "feature": (detail.title, detail.attributes, sku.properties),
            }[field]
            if field == "compatible_device":
                devices = facts if isinstance(facts, (tuple, list)) else [facts]
                hit = any(norm_device(v) == norm_device(str(d)) for v in condition.values for d in devices)
            else:
                hit = any(matches_features(str(facts), [v], []) for v in condition.values)
        if hit != (condition.operator == "include"):
            return False
    return True


def norm_device(name):
    return "".join(c for c in name.casefold() if c.isalnum())


def within(price, amount):
    return amount >= price.minimum_minor and (
        price.max_minor is None or amount <= price.max_minor - int(not price.max_inclusive)
    )
