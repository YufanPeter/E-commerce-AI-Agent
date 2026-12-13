"""Bounded read-only execution. The caller owns publication and final composition."""
import json
from math import isfinite
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from time import perf_counter
from typing import Any, Iterator
from uuid import uuid4

from agent.session import AgentSession
from agent.tools.base import Tool, ToolResult
from agent.tools.compare import CompareTool
from i18n import is_english
from runtime.planner import ShoppingPlan


@dataclass
class TaskState:
    task_id: str = field(default_factory=lambda: uuid4().hex)
    status: str = "running"
    product_ids: list[str] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)

    @contextmanager
    def step(self, name: str) -> Iterator[None]:
        start = perf_counter()
        try:
            yield
        except Exception:
            self.status = "failed"
            raise
        finally:
            self.steps.append({"name": name, "status": "ok" if self.status == "running" else self.status,
                               "ms": round((perf_counter() - start) * 1000, 2)})

    def stop(self, reason: str, en: str, zh: str) -> ToolResult:
        self.status = reason
        return ToolResult("clarify", {"reason": reason}, narrative_override=en if is_english() else zh,
                          needs_composer=False)


def execute(plan: ShoppingPlan, query: str, draft: AgentSession, search: Tool,
            compare: CompareTool, state: TaskState) -> ToolResult:
    with state.step("search"):
        result = search.run(plan.search, draft, slots={"top_k": plan.count})
        if result.payload.get("error"):
            state.status = "failed"
            return result
        summary = result.payload.get("summary") or {}
        if any(summary.get(k) for k in ("needs_clarification", "unavailable_terms", "instead_of",
                                        "over_budget", "relaxed")) or result.payload.get("groups"):
            return state.stop("constraints_unresolved", "I couldn't verify all filters. Which can I relax?",
                              "无法确认所有筛选条件。你愿意放宽哪一项？")
        cards = result.payload.get("products") or []
        state.product_ids = list(dict.fromkeys(p["product_id"] for p in cards if p.get("product_id")))[:plan.count]
        if len(state.product_ids) != plan.count:
            return state.stop("insufficient_results",
                              f"I found fewer than {plan.count} matches. Can I broaden the search?",
                              f"符合条件的商品不足 {plan.count} 款，可以放宽筛选条件吗？")

    with state.step("details"):
        details = compare.load_details(state.product_ids)
        if [d.product_id for d in details] != state.product_ids:
            return state.stop("missing_details", "Some product details are missing. Try other candidates?",
                              "部分商品缺少详情，换一批候选商品吗？")

    with state.step("compare"):
        table = compare.compare_details(query, draft, {}, details)
        if not table.payload.get("comparison"):
            raise ValueError("Could not build comparison")

    with state.step("validate"):
        products = table.payload["comparison"]["products"]
        if [p["product_id"] for p in products] != state.product_ids:
            raise ValueError("Comparison changed candidate identities or order")
        parsed = draft.recall_parsed() or {}
        for product in products:
            price = product["price"]
            if (price is None or not isfinite(price) or price <= 0
                    or (plan.maximum is not None and (price > plan.maximum or (plan.strict and price == plan.maximum)))
                    or (parsed.get("max_price") is not None and price > parsed["max_price"])
                    or (parsed.get("min_price") is not None and price < parsed["min_price"])):
                return state.stop("price_mismatch", "I couldn't verify prices in your range. Change the budget?",
                                  "无法确认这些规格都符合价格要求。需要调整预算吗？")
    state.status = "validated"
    # The existing composer handles both transports and sees only the final table.
    return replace(table, payload={**table.payload, "pick_for_use_case": plan.pick})


def finish_composition(trace: dict[str, Any], narrative: str) -> None:
    """Record delivery separately from successful validation of the comparison."""
    runtime = trace.get("runtime")
    if not runtime or runtime["status"] != "validated":
        return
    name = trace["plan"]["steps"][-1]
    status = "completed"
    if name == "recommend":
        try:
            reply = json.loads(narrative)
        except ValueError:
            reply = None
        if not isinstance(reply, dict) or not reply.get("picks"):
            status = "comparison_only"
    runtime["status"] = status
    runtime["steps"].append({"name": name, "status": status, "ms": trace["timings"]["composer_ms"]})
