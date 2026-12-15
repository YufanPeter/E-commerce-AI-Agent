"""Only data crosses a restart. Resolve product and SKU references from the live catalog."""

import json
from graphlib import TopologicalSorter

from agent.tools.base import ToolResult
from runtime.bundle import Candidate, eligible
from runtime.contracts import Issue
from runtime.goal_binding import offer_allowed
from runtime.nodes import Output
from runtime.validators import category_ok, minor


def pack(out):
    def ref(row):
        return {**row.line(), "card": row.card}

    return {
        "cards": out.cards,
        "reason": out.reason,
        "retrieval": out.retrieval,
        "parsed": out.parsed,
        "evidence": out.evidence,
        "citations": out.citations,
        "table": out.table.to_dict() if out.table else None,
        "rows": [ref(r) for r in out.rows],
        "options": [[ref(r) for r in option] for option in out.options],
        "selected": [ref(r) for r in out.selected],
    }


def restore(state, journal, compare):
    state.task_id = journal.task
    if not journal.saved or not journal.saved["progress"]:
        return []
    progress = json.loads(journal.saved["progress"])
    state.version = progress["version"]
    state.attempts = progress["attempts"]
    state.steps = progress["steps"]
    state.patches = progress["patches"]
    state.issues = progress["issues"]
    for record in state.steps:
        if record["status"] == "running":
            record["status"] = "interrupted"
    outputs = journal.outputs()
    steps = {s.id: s for s in state.plan.steps}
    ids = list(
        dict.fromkeys(
            r["product_id"]
            for k, o in outputs.items()
            if steps[k].op == "details"
            for r in o["rows"]
        )
    )
    details = {d.product_id: d for d in compare.load_details(ids)} if ids else {}

    def resolve(ref):
        item = state.plan.goal.items[ref["item"]]
        detail = details.get(ref["product_id"])
        if not detail or not category_ok(item.category, detail):
            raise ValueError("Product unavailable")
        sku = next((s for s in detail.skus if s.sku_id == ref["sku_id"]), None)
        if (
            not sku
            or not eligible(item, detail, sku)
            or minor(sku.price) != ref["unit_minor"]
            or not offer_allowed(state.plan.goal, ref["item"], detail, sku, ref["unit_minor"])
        ):
            raise ValueError("Offer changed")
        return Candidate(ref["item"], detail, sku, ref["card"], item.quantity)

    for key in TopologicalSorter({k: s.deps for k, s in steps.items()}).static_order():
        if key not in outputs or not set(steps[key].deps) <= state.outputs.keys():
            continue
        data = outputs[key]
        try:
            data["rows"] = [resolve(r) for r in data["rows"]]
            data["options"] = [
                tuple(resolve(r) for r in opt) for opt in data["options"]
            ]
            data["selected"] = tuple(resolve(r) for r in data["selected"])
            if data["table"]:
                data["table"] = ToolResult(**data["table"])
            state.outputs[key] = Output(**data)
        except (ValueError, Issue):
            state.issues.append({"code": "offer_changed", "node": key})
    journal.save(state)
    return list(state.outputs)
