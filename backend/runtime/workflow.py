"""Run a validated plan. Publish only the final user-visible view."""

import json
from dataclasses import replace

from agent.tools.base import ToolResult
from agent.tools.compare import _remember_comparison
from i18n import is_english
from runtime.bundle import validate_selection
from runtime.contracts import RESUMABLE_STATUSES, Issue
from runtime.nodes import Nodes, Output
from runtime.recovery import restore
from runtime.replanner import repair
from runtime.scheduler import TaskState, run_graph
from runtime.validators import check

# An unmapped structured category cannot change through a query-only patch.
REPAIRABLE = {
    "quality_gap",
    "over_budget",
    "no_combination",
    "category_mismatch",
    "missing_details",
    "missing_evidence",
    "no_candidates",
    "insufficient_results",
    "constraints_unresolved",
}


def clarify(code, *, resumable=False):
    if code in {
        "over_budget",
        "no_combination",
        "insufficient_results",
        "no_candidates",
    }:
        en, zh = (
            "No verified matches within budget. Can you adjust the budget?",
            "当前候选无法满足预算和数量要求，可以调整预算吗？",
        )
    elif resumable and code in RESUMABLE_STATUSES:
        en, zh = (
            "The task was interrupted. Say ‘continue’ to resume.",
            "任务中断，回复“继续”可从上次进度恢复。",
        )
    elif code in {"goal_capacity", "bundle_comparison", "goal_deliverable"}:
        en, zh = (
            "I can compare two or three options in one category, or build one set of up to twelve categories. Which would you like?",
            "当前支持比较同一品类的两到三款商品，或搭配最多十二类商品的一套方案。你想先看哪一种？",
        )
    elif code == "unavailable_category":
        en, zh = (
            "The catalog could not match one of the requested products. Can you change that requirement?",
            "商品库无法匹配其中一项需求，可以调整商品要求吗？",
        )
    elif code == "mixed_action":
        en, zh = (
            "Which product should I find first? Please confirm your choice before adding it.",
            "请先确认要查找的商品，再选择具体款式加购。",
        )
    elif code in {"category_mismatch", "missing_category"}:
        en, zh = "Which product types should I include?", "请确认需要包含哪些商品品类？"
    elif code == "goal_mismatch":
        en, zh = "Please confirm the items, quantities and budget.", "请确认商品、数量和预算。参与执行的条件还未核实。"
    elif code in {"budget_mismatch", "budget_boundary", "wrong_currency"}:
        en, zh = "Please confirm the total budget and currency.", "请确认总预算和币种。"
    else:
        en, zh = (
            "I couldn't verify the full request. Can you specify the required items and filters?",
            "暂时无法核实全部要求，请确认商品和筛选条件。",
        )
    return ToolResult(
        "clarify",
        {"reason": code},
        narrative_override=en if is_english() else zh,
        needs_composer=False,
    )


def value_summary(chosen, rows, currency, en):
    rating = chosen.card.get("rating") or {}
    if not rating.get("count") or not rating.get("average"):
        return ""
    delta = min(r.cost for r in rows if r.key != chosen.key) - chosen.cost
    amount = f"{currency} {abs(delta) / 100:.2f}"
    if en:
        summary = f"Rated {rating['average']}/5 across {rating['count']:,} ratings."
        if delta > 0:
            return f"{summary} It costs {amount} less than the next cheapest option."
        if delta < 0:
            return f"{summary} It costs {amount} more than the lowest-priced option."
        return f"{summary} It ties for the lowest price."
    summary = f"{rating['count']:,} 人评分，平均 {rating['average']}/5。"
    if delta > 0:
        return f"{summary}比其余候选中最便宜的一款低 {amount}。"
    if delta < 0:
        return f"{summary}比最低价高 {amount}。"
    return f"{summary}与最低价持平。"


def render(state, draft, query, comparison_only):
    goal = state.plan.goal
    by_op = {
        s.op: state.outputs[s.id] for s in state.plan.steps if s.id in state.outputs
    }
    pick = by_op.get("select", Output())
    en = is_english()
    narrative = {"items": [], "followup": []}
    if "compare" in by_op:
        out = by_op["compare"]
        draft.task.constraints = out.parsed
        draft.task.show(
            "compare",
            [{"product_id": r.key, "title": r.detail.title} for r in out.rows],
        )
        draft.task.seen_product_ids = [r.key for r in out.rows]
        draft.task.multi_search = False
        _remember_comparison(
            draft, out.table.payload["comparison"], [r.detail for r in out.rows]
        )
        result = out.table
        narrative["opening"] = "Here is the comparison." if en else "以下是商品对比。"
        if comparison_only:
            narrative["summary"] = (
                "I couldn't verify a best fit."
                if en
                else "现有证据不足以推荐其中一款。"
            )
        elif pick.selected:
            row = pick.selected[0]
            label = (
                ("Lowest price" if en else "最低价")
                if goal.objective == "cheapest"
                else ("Pick" if en else "推荐")
            )
            narrative["picks"] = [
                f"{label} · {row.detail.title} ({goal.currency} {row.cost / 100:.2f})"
            ]
    else:
        total = validate_selection(goal, pick.selected)
        cards, groups, hits = [], [], []
        for row in pick.selected:
            category = goal.items[row.item].category
            card = dict(
                row.card,
                price=row.sku.price,
                sku_id=row.sku.sku_id,
                price_display=f"{goal.currency} {row.sku.price:.2f}",
            )
            cards.append(card)
            groups.append({"label": category, "query": category, "products": [card]})
            hits.append(
                {
                    "product_id": row.key,
                    "title": row.detail.title,
                    "sku_id": row.sku.sku_id,
                    "quantity": row.quantity,
                }
            )
            narrative["items"].append(
                {
                    "productId": row.key,
                    "description": f"{category} × {row.quantity} · {card['price_display']}",
                }
            )
        draft.remember_search({}, hits)
        draft.task.multi_search = True
        bundle = {
            "lines": [r.line() for r in pick.selected],
            "total_minor": total,
            "currency": goal.currency,
        }
        result = ToolResult(
            "recommend",
            {"query": query, "products": cards, "groups": groups, "bundle": bundle},
        )
        narrative["opening"] = (
            "Bundle total" if en else "组合总价"
        ) + f" · {goal.currency} {total / 100:.2f}"
    summary = pick.reason or next(
        (v for k, v in pick.citations.items() if ":review:" in k), ""
    )
    if goal.objective == "value" and pick.selected and "compare" in by_op:
        summary = (
            value_summary(pick.selected[0], by_op["compare"].rows, goal.currency, en)
            or summary
        )
    if en:
        if any("\u4e00" <= c <= "\u9fff" for c in summary):
            summary = next(
                (v for k, v in pick.citations.items() if ":review:" in k), ""
            )
        summary += " Prices and stock are simulated."
    narrative["summary"] = (narrative.get("summary", "") + " " + summary).strip()
    payload = dict(
        result.payload,
        selection=[r.line() for r in pick.selected],
        citations=pick.citations,
    )
    return replace(
        result,
        payload=payload,
        narrative_override=json.dumps(narrative, ensure_ascii=False),
        needs_composer=False,
    )


def execute_v2(tool_plan, query, session, tools, trace):
    state = TaskState(tool_plan.runtime_plan, journal=session.journal)
    reused = (
        restore(state, session.journal, tools["compare"]) if session.journal else []
    )
    if session.journal:
        query = session.journal.query
    runtime = trace["runtime"] = {
        "task_id": state.task_id,
        "resumed": bool(session.journal and session.journal.saved),
        "reused_nodes": reused,
        "status": "running",
        "steps": state.steps,
        "issues": state.issues,
        "patches": state.patches,
    }
    nodes = Nodes(state, tools, query, tool_plan.draft)

    def cancelled():
        return session.task.active_view.version != tool_plan.version or (
            session.is_cancelled is not None and session.is_cancelled()
        )

    comparison_only = False
    try:
        while True:
            try:
                run_graph(state, nodes, cancelled)
                break
            except Issue as exc:
                state.issues.append(dict(code=exc.code, **exc.facts))
                if any(
                    s.op == "compare" and s.id in state.outputs
                    for s in state.plan.steps
                ) and (
                    exc.code == "quality_gap"
                    and len(state.patches) >= state.budget.max_replans
                    or exc.code
                    in {
                        "invalid_citation",
                        "missing_evidence",
                        "model_unavailable",
                        "invalid_schema",
                    }
                ):
                    comparison_only = True
                    break
                if cancelled() or exc.code not in REPAIRABLE or len(state.patches) >= state.budget.max_replans:
                    raise
                repair(state, query, exc)
                if state.journal:
                    state.journal.save(state)
        state.remaining()
        result = render(state, tool_plan.draft, query, comparison_only)
        check(not cancelled(), "cancelled")
        if state.plan.goal.structured:
            tool_plan.draft.task.structured_goal = state.plan.goal.structured.model_dump(mode="json")
        tool_plan.publish(session, result)
        runtime.update(
            status="comparison_only" if comparison_only else "completed",
            product_ids=[h["product_id"] for h in session.recall_hits()],
            selection=result.payload["selection"],
        )
        return result
    except Issue as exc:
        if not state.issues or state.issues[-1]["code"] != exc.code:
            state.issues.append(dict(code=exc.code, **exc.facts))
        runtime["status"] = exc.code
        reason = (
            state.issues[0]["code"]
            if exc.code in {"no_progress", "unrelated_patch"}
            else exc.code
        )
        result = clarify(reason, resumable=state.journal is not None)
        if reason == "unavailable_category":
            category = next((i.get("category") for i in reversed(state.issues)
                             if i["code"] == reason and i.get("category")), None)
            if category:
                result = replace(result, narrative_override=(
                    f"I couldn't find a match for {category}. Can you change that requirement?"
                    if is_english() else f"没有找到符合要求的{category}，可以调整这项需求吗？"
                ))
        return result
    except Exception:
        runtime["status"] = "failed"
        raise
    finally:
        runtime.update(plan_version=state.version, replan_count=len(state.patches))
