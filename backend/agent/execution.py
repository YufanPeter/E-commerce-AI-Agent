"""Stage routing and tools on a private shopping task before publishing state."""
from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import dataclass
import json
from typing import Any

from agent.intent_router import IntentDecision
from agent.session import AgentSession
from agent.tools.base import ToolResult
from i18n import t
from runtime.planner import ShoppingPlan
from runtime.contracts import Plan
from runtime.structured_goal import StructuredGoal


def draft_session(session: AgentSession) -> AgentSession:
    # History and long-term signals are inputs, not tool outputs. Do not deepcopy
    # the whole session: it can hold a live lease with locks and a store.
    draft = copy(session)
    draft.task = deepcopy(session.task)
    draft.history = list(session.history)
    draft.working_memory = deepcopy(session.working_memory)
    return draft


@dataclass
class ToolPlan:
    decision: IntentDecision
    draft: AgentSession
    version: int
    shopping: ShoppingPlan | None = None

    runtime_plan: Plan | None = None
    planning_error: str | None = None
    direct_goal: StructuredGoal | None = None

    def validate(self, session: AgentSession) -> ToolResult | None:
        args = self.decision.args or {}
        if args.get("unavailable"):
            return ToolResult("fallback", {}, narrative_override=t("error.tool"), needs_composer=False)
        if self.version != session.task.active_view.version:
            return ToolResult("clarify", {}, narrative_override=t("error.tool"), needs_composer=False)
        if self.decision.tool == "cart":
            action = args.get("cart_action")
            if action == "add" and args.get("positions"):
                positions = args["positions"]
                if len(positions) != 1 or not 1 <= positions[0] <= len(session.task.add_targets()):
                    return ToolResult("cart", {"action": "noop"}, narrative_override=t("cart.ask_add"),
                                      needs_composer=False)
            if action not in ("view", "order_history", "cancel") and session.protect_write:
                session.protect_write()
        return None

    def publish(self, session: AgentSession, result: ToolResult) -> None:
        # Refine and contextual tools may delegate to recommend. Validate the
        # shared envelope, not equality of router name and final tool name.
        if not isinstance(result, ToolResult) or not isinstance(result.payload, dict):
            raise ValueError("Invalid tool result")
        json.dumps(result.to_dict(), allow_nan=False)
        json.dumps(self.draft.persisted_memory(), allow_nan=False)
        if not result.payload.get("error"):
            session.task = self.draft.task
