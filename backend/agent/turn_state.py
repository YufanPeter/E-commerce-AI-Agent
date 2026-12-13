"""Reduce the emitted stream to the context a shopper could actually reference."""
from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy
import json
from typing import Any

from agent.session import AgentSession, ShoppingTask
from i18n import is_english

_INTERRUPTED_EMPTY_NOTE = "(Interrupted before any results.)" if is_english() else "（用户中断了这轮回答，尚未给出结果）"
_INTERRUPTED_TEXT_SUFFIX = " (Interrupted.)" if is_english() else "（回答被用户中断）"


class _TurnProgress:
    """记录本轮已经发给客户端的内容，中断时据此写入历史和工作记忆。"""

    def __init__(self, before: ShoppingTask) -> None:
        self.before = before
        self._tool = None
        self._opening = ""
        self._items: list[dict[str, str]] = []
        self._summary = ""
        self._tokens: list[str] = []
        self._structured = False

    def observe(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        data = event.get("data")
        if kind == "tool_result" and isinstance(data, dict):
            self._tool = data.get("tool_name")
        if kind == "token" and isinstance(data, str):
            self._tokens.append(data)
        if kind != "narrative" or not isinstance(data, dict):
            return
        self._structured = True
        part = data.get("part")
        if part == "opening":
            self._opening += data.get("delta") or ""
        elif part == "opening_end":
            self._opening = data.get("text") or self._opening
        elif part == "item" and data.get("productId"):
            item = {"productId": data["productId"], "description": data.get("description") or ""}
            if data.get("group"):
                item["group"] = data["group"]
            self._items.append(item)
        elif part == "summary":
            self._summary = data.get("text") or ""

    def commit(self, session: AgentSession) -> None:
        """用户消息还没有回答时才写入，已正常结束的回合不受影响。"""
        if not session.history or session.history[-1].role != "user":
            return
        session.add_assistant(self._narrative())
        self._align_last_hits(session)

    def align_order_with_display(self, session: AgentSession) -> None:
        _align_view_with_items(session, self._items)

    def _narrative(self) -> str:
        if self._structured:
            structured: dict[str, Any] = {"opening": self._opening, "items": self._items, "followup": []}
            if self._summary:
                structured["summary"] = self._summary
            structured["interrupted"] = True
            return json.dumps(structured, ensure_ascii=False)
        text = "".join(self._tokens).strip()
        return f"{text}{_INTERRUPTED_TEXT_SUFFIX}" if text else _INTERRUPTED_EMPTY_NOTE

    def _align_last_hits(self, session: AgentSession) -> None:
        """让"第二个"指向用户实际看到的第二个：一张卡都没发就恢复上一轮的引用。
        没展示出来的商品也不算看过，之后"看更多"还能出现。"""
        # A delivered cart result already includes the authoritative snapshot.
        # Comparison and detail payloads are also displayed without narrative cards.
        if self._tool in {"cart", "compare", "product_detail"}:
            return
        if self._tool is None or session.task.active_view.version == self.before.active_view.version:
            session.task = self.before
            return
        hits = {hit["product_id"]: hit for hit in session.recall_hits()}
        shown = [hits[pid] for pid in dict.fromkeys(i["productId"] for i in self._items) if pid in hits]
        if not shown:
            session.task = self.before
            return
        shown_ids = {item["product_id"] for item in shown}
        unseen = hits.keys() - shown_ids
        task = session.task
        task.seen_product_ids = [pid for pid in task.seen_product_ids if pid not in unseen]
        task.active_view.items = shown
        if task.focus_product_id not in shown_ids:
            task.focus_product_id = None


def _align_view_with_items(session: AgentSession, items: list[dict[str, Any]]) -> None:
    """模型分组时会调整商品顺序，"第一个"要按屏幕上的顺序算。

    没有解说的商品客户端会排在最后，这里保持一致。"""
    hits = session.recall_hits()
    by_id = {hit.get("product_id"): hit for hit in hits}
    shown = [by_id[item["productId"]] for item in items if item.get("productId") in by_id]
    if not shown:
        return
    shown_ids = {hit.get("product_id") for hit in shown}
    rest = [hit for hit in hits if hit.get("product_id") not in shown_ids]
    session.task.active_view.items = shown + rest


def _align_view_with_narrative(session: AgentSession, narrative: str) -> None:
    """The non-streaming reply is the same structured JSON; align by its items too."""
    try:
        data = json.loads(narrative)
    except (TypeError, ValueError):
        return
    items = data.get("items") if isinstance(data, dict) else None
    if isinstance(items, list):
        _align_view_with_items(session, [item for item in items if isinstance(item, dict)])


def _capture_interrupt(
    events: Iterator[dict[str, Any]],
    session: AgentSession,
) -> Iterator[dict[str, Any]]:
    """转发回合事件。调用方提前关闭生成器时，把已发出的部分记入会话。"""
    progress = _TurnProgress(deepcopy(session.task))
    try:
        for event in events:
            progress.observe(event)
            if event.get("type") == "done":
                progress.align_order_with_display(session)
            yield event
    except (GeneratorExit, Exception):
        progress.commit(session)
        raise
    finally:
        events.close()


def confirm_display(session: AgentSession, turn_id: str, ids: list[str]) -> bool:
    """Reconcile only the latest opted-in search, even when SSE finished before UI playback."""
    pending = session.pending_display
    if not pending or pending["turn_id"] != turn_id:
        return False
    hits = {hit["product_id"]: hit for hit in session.recall_hits()}
    if len(set(ids)) != len(ids) or any(pid not in hits for pid in ids):
        raise ValueError("Invalid displayed products for this turn.")
    before = ShoppingTask.from_dict(pending["before"])
    task = session.task
    if not ids:
        session.task = before
    else:
        hidden = hits.keys() - set(ids) - set(before.seen_product_ids)
        task.seen_product_ids = [pid for pid in task.seen_product_ids if pid not in hidden]
        task.active_view.items = [hits[pid] for pid in ids]
        if task.focus_product_id not in ids:
            task.focus_product_id = None
    if session.history and session.history[-1].role == "assistant":
        last = session.history[-1]
        try:
            data = json.loads(last.content)
        except ValueError:
            data = None
        items = data.get("items") if isinstance(data, dict) else None
        by_id = {i.get("productId"): i for i in items or [] if isinstance(i, dict)}
        last.content = json.dumps({
            "items": [by_id.get(pid, {"productId": pid}) for pid in ids],
            "interrupted": True,
        }, ensure_ascii=False) if ids else _INTERRUPTED_EMPTY_NOTE
    session.pending_display = None
    return True
