from __future__ import annotations

"""Top-level orchestration from router to tool to answer composer.

Public entry points:
    - ``handle_turn`` returns one complete ``AgentResponse``.
    - ``handle_turn_stream`` yields structured events in order:
      meta, tool_result, zero or more tokens, then done or error.

Turn pipeline:

    user_query
        │
        ▼  ① intent_router.route()
    IntentDecision(tool, rewritten_query, confidence)
        │
        ▼  ② tool.run(rewritten_query, session, slots)
    ToolResult(payload, narrative_override?, composer_hint?)
        │
        ▼  ③ composer.compose() / compose_stream()  # only when needs_composer=True
    narrative: str
        │
        ▼
    AgentResponse(decision, tool_result, narrative, trace)

Fallback strategy:
    - An unavailable Amazon router asks for a retry on follow-ups and preserves the pending task.
    - Tool failures produce a fallback response and record the error in the trace.
    - Blocking composer failures use a local fallback message.
    - Streaming composer failures append a fallback; emitted pieces are still stored in
      session history.
"""

import json
import logging
from catalog_config import PROFILE
from i18n import is_english, t
from i18n import en as english
import os
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import Any

from agent.composer import AnswerComposer, comparison_fallback
from runtime.engine import TaskState, execute, finish_composition
from runtime.planner import plan_shopping
from runtime import llm_planner
from runtime.budget import Budget
from runtime.contracts import Issue, Plan
from runtime.validators import validate_plan
from runtime.workflow import execute_v2, clarify
from agent.execution import ToolPlan, draft_session
from agent.turn_state import (
    _align_view_with_narrative, _capture_interrupt, _INTERRUPTED_EMPTY_NOTE, _INTERRUPTED_TEXT_SUFFIX,
)
from agent.intent_router import IntentDecision, KNOWN_TOOLS, route
from agent.session import AgentSession
from agent.tools.base import Tool, ToolResult
from agent.tools.cart import CartTool, detect_order_intent
from agent.tools.clarify import ClarifyTool
from agent.tools.compare import CompareTool, is_compare_selection_reply
from agent.tools.fallback import FallbackTool
from agent.tools.product_detail import ProductDetailTool, is_detail_selection_reply
from agent.tools.resolve import has_relative_reference, resolve_by_name, resolve_indices
from agent.turn_args import cleared_constraints, routed_slots, tool_slots
from agent.tools.recommend import RecommendTool
from agent.tools.refine import RefineTool, parse_more_request
from store.cart_store import IdempotencyConflict


logger = logging.getLogger(__name__)


@dataclass
class AgentResponse:
    """Complete public response for one turn."""

    decision: IntentDecision
    tool_result: ToolResult
    narrative: str
    trace: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.to_dict(),
            "tool_result": self.tool_result.to_dict(),
            "narrative": self.narrative,
            "trace": self.trace,
        }


# ---------------------------------------------------------------------------
# Streaming event contract
# ---------------------------------------------------------------------------

# 流式 yield 出的 dict 用以下 type：
#   status:      阶段进度提示（人类可读，前端显示"识别中…"这类胶囊）
#   meta:        路由决策 + trace 元信息（结构化，给开发者/调试）
#   tool_result: 工具产出的结构化 payload（前端立刻渲染卡片）
#   narrative:   composer 的结构化流式片段：{"part": "opening"|"opening_end"|"group"|"item"|"summary"|"followup", ...}
#                开场白逐字到、商品解说一款一款到、总结和追问最后到——前端按到达顺序弹出
#   token:       一段文本片段（纯文本工具逐 token；结构化工具在末尾再补一份完整 JSON 兼容旧客户端）
#   done:        本轮结束，附最终 timings
#   error:       致命错误（router / tool 阶段不可恢复时）
#
# This is an internal protocol; the FastAPI adapter serializes it as SSE.

_DEFAULT_ROUTER_ERROR_TEXT = "（路由器调用失败，已退回到默认推荐流程）"

_DETAIL_ATTRIBUTE_WORDS = (
    "续航", "性能", "屏幕", "拍照", "降噪", "配置", "重量", "轻薄",
    "评价", "口碑", "评论", "差评", "缺点", "问题",
    "敏感肌", "刺激", "酒精", "过敏", "泛红",
    "尺码", "偏大", "偏小", "合脚", "版型", "脚感",
)
_DETAIL_QUESTION_WORDS = (
    "怎么样", "如何", "好吗", "好不好", "行不行", "能不能", "适合吗",
    "有没有", "详细", "说说", "讲讲", "介绍", "表现",
)
_DETAIL_DEICTIC_WORDS = (
    "这款", "这个", "这件", "这双", "那款", "那个", "刚才", "刚刚", "上面", "前面",
)
_GROUP_COMPARE_WORDS = (
    "这些", "这几款", "这几个", "它们", "他们", "哪款", "哪个", "谁更", "哪个更", "哪款更",
)
_NEW_SEARCH_WORDS = (
    "推荐", "找", "看看", "看一下", "有哪些", "有什么", "想买", "给我", "来几款",
)
_BRAND_OR_MODEL_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9]+|[\u4e00-\u9fff]{2,}")

# 各工具对应的"正在工作中"提示文案，前端显示成思考步骤
_TOOL_WORKING_HINT = {
    "recommend": "正在搜索商品…",
    "refine": "正在重新筛选…",
    "compare": "正在对比商品…",
    "product_detail": "正在查看商品详情…",
    "cart": "正在处理购物车…",
    "clarify": "正在整理追问…",
    "fallback": "正在生成回复…",
}
_STEP_QUERY_MAX_CHARS = 24
# 口语开头对"正在搜索 XX"这句话没有信息量，去掉后只留要找的东西
_STEP_QUERY_FILLER_RE = re.compile(
    r"^(你好|您好|请|麻烦)?((?:帮我|给我)(?![妈爸爷奶姥外老女儿孩家])|我想要|我想|我要|想要)?"
    r"(推荐|找|搜索|搜|看看|买)?(一下|几款|一些|一款|几个)?"
)

# User-facing composition messages by tool.
_TOOL_COMPOSE_HINT = {
    "recommend": "正在生成推荐解说…",
    "refine": "正在生成筛选说明…",
    "compare": "正在生成对比总结…",
    "product_detail": "正在生成详细介绍…",
        "clarify": "",  # Uses narrative_override and skips the composer.
    "fallback": "",
}


class Agent:
    """Public orchestrator; the FastAPI layer owns one shared instance."""

    def __init__(
        self,
        tools: dict[str, Tool] | None = None,
        composer: AnswerComposer | None = None,
    ) -> None:
        self._tools: dict[str, Tool] = tools or self._default_tools()
        self._composer = composer or AnswerComposer()
        # Verify that every router tool has an implementation.
        missing = [t for t in KNOWN_TOOLS if t not in self._tools]
        if missing:
            raise RuntimeError(f"Missing tool implementations for: {missing}")

    @staticmethod
    def _default_tools() -> dict[str, Tool]:
        capabilities = PROFILE.capabilities
        recommend = (
            RecommendTool() if capabilities.query_decomposition
            else RecommendTool(decomposer=lambda _query: [])
        )
        if capabilities.cart:
            cart: Tool = CartTool()
        else:
            from agent.amazon import CatalogMessageTool

            cart = CatalogMessageTool("cart", t("cart.unavailable"))
        tools: dict[str, Tool] = {
            "recommend": recommend,
            "refine": RefineTool(recommend=recommend),
            "compare": CompareTool(),
            "product_detail": ProductDetailTool(),
            "cart": cart,
            "clarify": ClarifyTool(),
            "fallback": FallbackTool(),
        }
        if is_english():
            from agent.tools.knowledge import knowledge_tools

            tools.update(knowledge_tools(recommend))
        return tools

    # ----------------------------- Blocking -----------------------------

    def _start_text(self, query: str, session: AgentSession, trace: dict[str, Any]) -> AgentResponse | None:
        """Both transports apply the same shortcuts and append the user exactly once."""
        if not query:
            return self._build_empty_query_response(session, trace)
        session.add_user(query)
        if not _cancels_interrupted_turn(query, session):
            return None
        decision = IntentDecision("clarify", query, "high", "user cancelled the interrupted turn")
        result = ToolResult("clarify", narrative_override=_CANCEL_ACK, needs_composer=False)
        session.task.end_pending()
        session.add_assistant(_CANCEL_ACK)
        return AgentResponse(decision, result, _CANCEL_ACK, trace)

    def handle_turn(self, query: str, session: AgentSession) -> AgentResponse:
        trace: dict[str, Any] = {"timings": {}}
        query = (query or "").strip()

        shortcut = self._start_text(query, session, trace)
        if shortcut:
            return shortcut

        budget = Budget()
        with budget.scope():
            plan = self._plan(query, session, trace, prefetch=True)
        decision = plan.decision
        with budget.scope():
            tool_result = self._safe_run_tool(plan, session, trace, raw_query=query)
        if plan.runtime_plan or plan.planning_error or "planner_ms" in trace["timings"]:
            budget.report(trace, plan)

        t2 = time.perf_counter()
        try:
            narrative = self._composer.compose(tool_result, session)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Composer failed")
            trace["composer_error"] = repr(exc)
            narrative = self._fallback_narrative(tool_result)
        trace["timings"]["composer_ms"] = int((time.perf_counter() - t2) * 1000)
        logger.info("composer done in %dms", trace["timings"]["composer_ms"])

        finish_composition(trace, narrative)
        session.add_assistant(narrative)
        _align_view_with_narrative(session, narrative)

        return AgentResponse(
            decision=decision,
            tool_result=tool_result,
            narrative=narrative,
            trace=trace,
        )

    # ----------------------------- Streaming -----------------------------

    def handle_turn_stream(
        self,
        query: str,
        session: AgentSession,
    ) -> Iterator[dict[str, Any]]:
        """流式版：按顺序 yield meta/tool_result/token*/done。调用方提前关闭时记录半截回合。"""
        return _capture_interrupt(self._turn_events(query, session), session)

    def _turn_events(
        self,
        query: str,
        session: AgentSession,
    ) -> Iterator[dict[str, Any]]:
        trace: dict[str, Any] = {"timings": {}}
        query = (query or "").strip()

        shortcut = self._start_text(query, session, trace)
        if shortcut:
            yield {"type": "meta", "data": {"decision": shortcut.decision.to_dict(), "trace": trace}}
            yield {"type": "tool_result", "data": shortcut.tool_result.to_dict()}
            yield {"type": "token", "data": shortcut.narrative}
            yield {"type": "done", "data": {"timings": trace["timings"], "narrative": shortcut.narrative}}
            return

        # ① 路由（同时后台预取 query 解析 / 多需求拆解，和 router 并行）
        yield {"type": "status", "data": {"phase": "routing", "message": t("status.thinking")}}
        budget = Budget()
        with budget.scope():
            plan = self._plan(query, session, trace, prefetch=True)
        decision = plan.decision
        yield {"type": "meta", "data": {
            "decision": decision.to_dict(),
            "trace": {k: v for k, v in trace.items() if k != "timings"} | {"timings": dict(trace["timings"])},
        }}

        # Run the selected tool.
        yield {"type": "status", "data": {
            "phase": "tool",
            "tool": decision.tool,
            "message": _tool_step_text(decision, query),
        }}
        with budget.scope():
            tool_result = self._safe_run_tool(plan, session, trace, raw_query=query)
        if plan.runtime_plan or plan.planning_error or "planner_ms" in trace["timings"]:
            budget.report(trace, plan)
        yield {"type": "tool_result", "data": tool_result.to_dict()}

        # ③ Composer：流式（结构化事件）
        if tool_result.needs_composer:
            yield {"type": "status", "data": {"phase": "compose", "message": _compose_step_text(tool_result)}}
        t2 = time.perf_counter()
        narrative = yield from self._stream_composer(tool_result, session, trace)
        trace["timings"]["composer_ms"] = int((time.perf_counter() - t2) * 1000)

        finish_composition(trace, narrative)
        session.add_assistant(narrative)

        yield {"type": "done", "data": {
            "timings": trace["timings"],
            "narrative": narrative,
            "trace": trace,
        }}

    # ----------------------------- Visual search -----------------------------

    def handle_image_turn_stream(
        self,
        image: str,
        session: AgentSession,
        hint_text: str = "",
    ) -> Iterator[dict[str, Any]]:
        """图片输入的流式入口，提前关闭时的处理与文本链路一致。"""
        return _capture_interrupt(self._image_turn_events(image, session, hint_text), session)

    def _image_turn_events(
        self,
        image: str,
        session: AgentSession,
        hint_text: str = "",
    ) -> Iterator[dict[str, Any]]:
        """图片输入的流式入口：看图 → 抽检索词 → 视觉重排检索 → composer 流式。

        The modality is already known, so this path bypasses routing and directly uses
        recommendation. ``hint_text`` is optional text submitted with the image.
        """
        from llm.vision import UNRECOGNIZED, parsed_query_from_phrase, vision_extract_query

        trace: dict[str, Any] = {"timings": {}}
        image = (image or "").strip()
        hint_text = (hint_text or "").strip()

        # ① 看图：把图片抽成中文检索词。图片向量只依赖原图，和 VLM 看图并行算，
        #    后面视觉重排直接用现成结果（省一次 embedding 往返）。
        yield {"type": "status", "data": {"phase": "vision", "message": t("status.vision")}}
        embedding_future = _prefetch_image_embedding(image) if PROFILE.capabilities.image_similarity else None
        t0 = time.perf_counter()
        try:
            extracted = vision_extract_query(image)
        except Exception as exc:  # noqa: BLE001 - degrade instead of breaking the stream
            logger.exception("vision_extract_query failed")
            trace["vision_error"] = repr(exc)
            extracted = UNRECOGNIZED
        trace["timings"]["vision_ms"] = int((time.perf_counter() - t0) * 1000)

        # Store this image turn, including optional text, for composer context.
        display = t("image.display_hint", hint=hint_text).strip() if hint_text else t("image.display")
        session.add_user(display)

        # Merge image and text terms so textual constraints affect retrieval.
        effective_query = extracted
        # 纯图搜：检索意图由 VLM 短语确定性构造（品类按 taxonomy 匹配），跳过 2s 的
        # 文本 query 解析。图+文：附带文字可能带价格 / 否定等约束，仍交给 query 解析。
        prebuilt_parsed = None
        if extracted != UNRECOGNIZED and hint_text:
            effective_query = f"{extracted} {hint_text}"
        elif extracted != UNRECOGNIZED and PROFILE.capabilities.image_similarity:
            try:
                prebuilt_parsed = parsed_query_from_phrase(extracted)
            except Exception as exc:  # noqa: BLE001 - 构造失败就走原来的 LLM 解析
                logger.warning("parsed_query_from_phrase failed: %r", exc)

        decision = IntentDecision(
            tool="recommend",
            rewritten_query=effective_query,
            confidence="high",
            reasoning="image visual search",
        )
        yield {"type": "meta", "data": {
            "decision": decision.to_dict(),
            "trace": {
                "timings": dict(trace["timings"]),
                "extracted_query": extracted,
                "vision_parsed": prebuilt_parsed.to_dict() if prebuilt_parsed is not None else None,
            },
        }}

        # Skip retrieval and clarify when the image cannot be recognized.
        if extracted == UNRECOGNIZED:
            text = t("image.unrecognized")
            yield {"type": "tool_result", "data": {
                "tool_name": "recommend",
                "payload": {"action": "image_unrecognized", "products": []},
            }}
            yield {"type": "token", "data": text}
            session.add_assistant(text)
            yield {"type": "done", "data": {"timings": trace["timings"], "narrative": text}}
            return

        # Run visual search and reranking.
        yield {"type": "status", "data": {
            "phase": "tool", "tool": "recommend", "message": t("status.visual_search"),
        }}
        t1 = time.perf_counter()
        recommend = self._tools["recommend"]
        plan = ToolPlan(decision, draft_session(session), session.task.active_view.version)
        try:
            try:
                tool_result = recommend.run_image(
                    effective_query, image, plan.draft,
                    image_embedding=embedding_future, parsed=prebuilt_parsed,
                )
            except TypeError:
                # 测试 stub / 老实现不认识 image_embedding 参数
                tool_result = recommend.run_image(effective_query, image, plan.draft)
            plan.publish(session, tool_result)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Visual search tool failed")
            trace["tool_error"] = repr(exc)
            tool_result = ToolResult(
                tool_name="recommend",
                payload={"query": effective_query, "products": [], "error": repr(exc)},
                narrative_override="抱歉，图片搜索暂时不可用，换种说法或稍后再试？",
                needs_composer=False,
            )
        trace["timings"]["tool_ms"] = int((time.perf_counter() - t1) * 1000)
        yield {"type": "tool_result", "data": tool_result.to_dict()}

        # Stream composition using the same contract as the text path.
        if tool_result.needs_composer:
            yield {"type": "status", "data": {"phase": "compose", "message": _compose_step_text(tool_result)}}
        t2 = time.perf_counter()
        narrative = yield from self._stream_composer(tool_result, session, trace)
        trace["timings"]["composer_ms"] = int((time.perf_counter() - t2) * 1000)

        session.add_assistant(narrative)
        yield {"type": "done", "data": {
            "timings": trace["timings"],
            "narrative": narrative,
            "trace": trace,
        }}

    # ----------------------------- Internal helpers -----------------------------

    def _stream_composer(
        self,
        tool_result: ToolResult,
        session: AgentSession,
        trace: dict[str, Any],
    ) -> Iterator[dict[str, Any]]:
        """把 composer 的结构化事件转成对外事件；返回最终 narrative（generator return）。

        事件顺序：narrative*（开场白 delta → 商品解说逐款 → 追问逐条）/ token* →
        末尾再发一次完整 narrative 的 token（结构化工具是 JSON），旧客户端据此渲染，
        新客户端若已收到 narrative 片段可忽略它。"""
        narrative = ""
        structured_seen = False
        events = None
        try:
            events = self._composer.compose_events(tool_result, session)
            for ev in events:
                kind = ev.get("type")
                if kind == "final":
                    narrative = (ev.get("data") or "").strip()
                    break
                if kind == "narrative":
                    structured_seen = True
                yield ev
        except Exception as exc:  # noqa: BLE001 - 兜底，理论 compose_events 已经吞了
            logger.exception("Streaming composer raised unexpectedly")
            trace["composer_error"] = repr(exc)
        finally:
            close_events = getattr(events, "close", None)
            if close_events is not None:
                close_events()
        if not narrative:
            # 极端情况下流没产出任何内容，给个兜底
            narrative = self._fallback_narrative(tool_result)
            yield {"type": "token", "data": narrative}
            return narrative
        if structured_seen:
            # 兼容：旧客户端只认 token 里的 JSON；新客户端收到 narrative 片段后会忽略这条。
            yield {"type": "token", "data": narrative}
        elif tool_result.narrative_override is None and tool_result.needs_composer:
            # 纯文本工具（product_detail）已经逐 token 发过了，这里不再重复
            pass
        return narrative

    @staticmethod
    def _prefetch_search_understanding(query: str, session: AgentSession | None = None) -> None:
        """在 router LLM 还在跑时，并行预取检索链路里的两次 LLM 调用。

        首轮 / refine 的 rewritten_query 大多等于原句，预取结果直接命中缓存，
        把"router → 解析 → 拆解"三段串行压成一段。猜错时只多花一次调用，不加延迟。"""
        try:
            if PROFILE.search_backend == "catalog":
                # Only a conversation's first search parses the message with no carried search,
                # which is the request the search tool will make; later turns would miss.
                if session is not None and session.recall_parsed():
                    return
                from search import catalog_understanding
                from search.search_service import get_search_service

                catalog_understanding.prefetch(query, get_search_service().vocabulary)
                return
            from search.query_decomposer import prefetch_decompose
            from search.query_understanding import prefetch_understand

            prefetch_understand(query)
            prefetch_decompose(query)
        except Exception as exc:  # noqa: BLE001 - 预取只是加速，失败不影响主链路
            logger.debug("prefetch skipped: %r", exc)

    def _safe_route(
        self, query: str, session: AgentSession, trace: dict[str, Any],
    ) -> IntentDecision:
        logger.info("turn start: query=%r", query[:60])
        # 若上一轮 cart 正在等用户选规格或选商品，则本轮强制走 cart，跳过 router LLM——
        # 否则"暗夜黑 42码""第一个"这类回答会被路由误判为 refine/recommend。
        # 例外：用户明确改口开新检索（“推荐几款笔记本”“有没有便宜点的平板”），这类话
        # 带检索动词、不会是规格应答，应释放 pending 交回正常路由，而不是硬塞进 cart。
        more_label = parse_more_request(query)
        # English turns show the waiting question to the router, which tells an answer from a new request.
        if not is_english() and session.task.pending_data("cart_sku", "cart_pick") is not None:
            if _is_new_search_escape(query) or more_label is not None:
                session.task.end_pending()
                logger.info("pending cart released: new-search escape detected")
            else:
                decision = IntentDecision(
                    tool="cart",
                    rewritten_query=query,
                    confidence="high",
                    reasoning="pending cart selection",
                )
                trace["timings"]["router_ms"] = 0
                trace["decision"] = decision.to_dict()
                logger.info("router skipped: pending cart selection → tool=cart")
                return decision
        # Route selection-like answers back to a pending product-detail clarification;
        # release the state when the user changes topic.
        if session.task.pending_data("detail_pick"):
            if is_detail_selection_reply(query):
                decision = IntentDecision(
                    tool="product_detail",
                    rewritten_query=query,
                    confidence="high",
                    reasoning="pending detail clarification",
                )
                trace["timings"]["router_ms"] = 0
                trace["decision"] = decision.to_dict()
                logger.info("router skipped: pending detail clarification → tool=product_detail")
                return decision
            session.task.end_pending()
        # Likewise, return selection-like answers to a pending comparison.
        if session.task.pending_data("compare_pick"):
            hit_count = len(session.recall_hits())
            if is_compare_selection_reply(query, hit_count):
                decision = IntentDecision(
                    tool="compare",
                    rewritten_query=query,
                    confidence="high",
                    reasoning="pending compare clarification",
                )
                trace["timings"]["router_ms"] = 0
                trace["decision"] = decision.to_dict()
                logger.info("router skipped: pending compare clarification → tool=compare")
                return decision
            session.task.end_pending()
        # "看更多"的意思是确定的，走 refine 沿用上一轮条件，不用再问 router。
        if more_label is not None and session.recall_parsed():
            decision = IntentDecision(
                tool="refine",
                rewritten_query=more_label or query,
                confidence="high",
                reasoning="see more of previous results",
            )
            trace["timings"]["router_ms"] = 0
            trace["decision"] = decision.to_dict()
            logger.info("router skipped: see more → tool=refine")
            return decision
        t0 = time.perf_counter()
        try:
            if not PROFILE.capabilities.llm_routing:
                raise RuntimeError("model routing is disabled for this catalog")
            decision = route(query, session)
        except Exception as exc:  # noqa: BLE001
            # On router failure, deterministic keywords preserve clear cart/checkout
            # intent; other requests use recommendation as the safe default.
            trace["router_error"] = repr(exc)
            if is_english():
                from agent.amazon import unrouted

                logger.warning("Router failed (%r), searching or asking to retry", exc)
                decision = unrouted(query, session)
            else:
                fallback_tool = self._keyword_fallback_tool(query)
                logger.warning(
                    "Router failed (%r), keyword fallback → %s", exc, fallback_tool
                )
                decision = IntentDecision(
                    tool=fallback_tool,
                    rewritten_query=query,
                    confidence="low",
                    reasoning=f"router failure, keyword fallback to {fallback_tool}",
                )
        trace["timings"]["router_ms"] = int((time.perf_counter() - t0) * 1000)
        if is_english():
            decision = self._settle_english(query, session, decision)
        else:
            decision = self._apply_post_route_guards(query, session, decision)
            decision = self._with_spec_change_route(query, session, decision)
        trace["decision"] = decision.to_dict()
        logger.info(
            "router done in %dms → tool=%s",
            trace["timings"]["router_ms"], decision.tool,
        )
        return decision

    def _settle_english(self, query: str, session: AgentSession, decision: IntentDecision) -> IntentDecision:
        """Apply the router's own reading; no rule second-guesses its choice."""
        args = decision.args or {}
        if decision.tool not in self._tools:
            decision = IntentDecision("recommend", decision.rewritten_query, "low", f"unregistered tool {decision.tool}", args)
        if decision.tool == "refine" and args.get("cheaper") and "$" not in query:
            from agent.amazon import with_cheaper_bound

            decision = with_cheaper_bound(decision, session)
        if args.get("unavailable"):
            return decision
        answering = decision.tool == "cart" and args.get("cart_action") in {"answer", "cancel"}
        if not answering:
            session.task.end_pending("cart_sku", "cart_pick")  # The shopper moved on.
        return decision

    def _plan(
        self, query: str, session: AgentSession, trace: dict[str, Any], *, prefetch: bool = False,
    ) -> ToolPlan:
        draft = draft_session(session)
        version = session.task.active_view.version
        journal = session.journal
        if journal and journal.saved and journal.saved["decision"]:
            decision = IntentDecision(**json.loads(journal.saved["decision"]))
            trace.update(decision=decision.to_dict(), recovery=True)
            trace["timings"]["router_ms"] = 0
            if journal.saved["plan"]:
                restored = Plan.model_validate_json(journal.saved["plan"])
                validate_plan(restored, journal.query, PROFILE.currency)
                if restored.goal.structured:
                    trace["structured_goal"] = restored.goal.structured.model_dump(mode="json")
                trace.update(mode="runtime_v2", plan=restored.model_dump())
                return ToolPlan(decision, draft, version, runtime_plan=restored)
            return ToolPlan(decision, draft, version)
        pending = bool(draft.task.pending)
        v2 = os.getenv("CARTPILOT_RUNTIME_V2", "1") != "0"
        decision = None
        if v2 and llm_planner.enabled():
            unified = (PROFILE.search_backend == "catalog" and PROFILE.capabilities.llm_query_parsing
                       and os.getenv("CARTPILOT_STRUCTURED_GOAL", "1") != "0")
            if not unified and prefetch and _should_prefetch(query, draft):
                self._prefetch_search_understanding(query, draft)
            decision = self._safe_route(query, draft, trace)
            # A request to discover a product and buy it cannot authorize a write
            # against a different product left in the previous view.
            if (not pending and decision.tool == "cart"
                    and re.search(r"\b(find|search|compare)\b|找|搜|对比", query, re.I)
                    and re.search(r"\b(add|buy|checkout|purchase)\b|加购|加入购物车|下单", query, re.I)):
                decision = IntentDecision("clarify", query, "high", "choose the product before a write")
                trace["decision"] = decision.to_dict()
                return ToolPlan(decision, draft, version, planning_error="mixed_action")
            args = decision.args or {}
            if (unified and not pending and "router_error" not in trace
                    and decision.tool in {"recommend", "refine", "compare"}
                    and not any(args.get(k) for k in ("history_item", "history_search", "history_conversation", "positions", "unavailable"))
                    and not (decision.tool == "compare" and draft.recall_hits() and decision.execution_mode == "single")):
                return self._goal_plan(query, decision, draft, version, trace)
            if pending or decision.tool not in {"recommend", "compare"}:
                return ToolPlan(decision, draft, version)
            # A fresh comparison with explicit shopping criteria has no visible
            # products for CompareTool. Resolve the candidates through the planner.
            if (decision.execution_mode == "single" and not draft.recall_hits()
                    and not (decision.args or {}).get("positions")
                    and re.search(r"\bcompare\s+(?:two|three|[23])\s+|(?:对比|比较)[两二三23]款", query, re.I)
                    and not re.search(r"\b(?:these|those|them|previous|first|second)\b|这两|上次|之前", query, re.I)):
                decision = replace(decision, tool="recommend", execution_mode="plan")
                trace["decision"] = decision.to_dict()
                trace["route_adjustment"] = "comparison_needs_candidates"
            if decision.execution_mode == "plan":
                start = time.perf_counter()
                try:
                    runtime_plan = llm_planner.plan(query, decision, draft, trace)
                    if journal:
                        journal.start(decision, runtime_plan)
                    trace.update(mode="runtime_v2", plan=runtime_plan.model_dump())
                    return ToolPlan(decision, draft, version, runtime_plan=runtime_plan)
                except Issue as exc:
                    if exc.code != "model_unavailable" or "understanding" in trace:
                        return ToolPlan(decision, draft, version, planning_error=exc.code)
                    trace["fallback_reason"] = exc.code
                finally:
                    elapsed = (time.perf_counter() - start) * 1000
                    understanding = trace["timings"].get("understanding_ms", 0)
                    trace["timings"]["planner_ms"] = round(max(0, elapsed - understanding), 2)
            elif "router_error" not in trace:
                return ToolPlan(decision, draft, version)
        shopping = plan_shopping(query) if not pending else None
        if (v2 and not pending and re.search(r"\b(total|combined|altogether)\b|总预算|合计|一共", query, re.I)
                and re.search(r"\band\b|和|、|搭配|组合", query, re.I)):
            decision = decision or IntentDecision("clarify", query, "low", "planning unavailable")
            trace["decision"] = decision.to_dict()
            return ToolPlan(decision, draft, version, planning_error="model_unavailable")
        if v2 and re.search(r"不要|别选|don't|do not|not the", query, re.I):
            shopping = None
        if shopping:
            decision = IntentDecision("compare", shopping.search, "high", "search then compare")
            trace["timings"].setdefault("router_ms", 0)
            trace["decision"] = decision.to_dict()
            trace["mode"] = "multi_step"
            trace["plan"] = {"count": shopping.count, "max_price": shopping.maximum,
                             "steps": ["search", "details", "compare", "validate",
                                       "recommend" if shopping.pick else "summarize"]}
            return ToolPlan(decision, draft, version, shopping)
        if decision is not None:
            return ToolPlan(decision, draft, version, planning_error=trace.get("fallback_reason"))
        if prefetch and _should_prefetch(query, draft):
            self._prefetch_search_understanding(query, draft)
        decision = self._safe_route(query, draft, trace)
        return ToolPlan(decision, draft, session.task.active_view.version)

    def _goal_plan(self, query, decision, draft, version, trace):
        from runtime.structured_goal import StructuredGoal

        try:
            if parse_more_request(query) is not None and draft.task.structured_goal:
                goal = StructuredGoal.model_validate_json(json.dumps(draft.task.structured_goal))
                trace["structured_goal"] = goal.model_dump(mode="json")
                if len(goal.items) == 1 and not goal.needs_clarification:
                    trace["mode"] = "goal_search"
                    return ToolPlan(decision, draft, version, direct_goal=goal)
            goal = llm_planner.read_goal(query, draft, trace)
            multi = (len(goal.items) > 1 or goal.expected_output.comparison
                     or (decision.execution_mode == "plan" and goal.expected_output.selection
                         and goal.items[0].quantity == 1 and (goal.expected_output.alternatives or 1) <= 3))
            decision = replace(decision, execution_mode="plan" if multi else "single")
            trace["decision"] = decision.to_dict()
            if not multi:
                trace["mode"] = "goal_search"
                return ToolPlan(decision, draft, version, direct_goal=goal)
            start = time.perf_counter()
            try:
                plan = llm_planner.plan_goal(goal, trace)
            finally:
                trace["timings"]["planner_ms"] = round((time.perf_counter() - start) * 1000, 2)
            if draft.journal:
                draft.journal.start(decision, plan)
            trace.update(mode="runtime_v2", plan=plan.model_dump())
            return ToolPlan(decision, draft, version, runtime_plan=plan)
        except Issue as exc:
            return ToolPlan(decision, draft, version, planning_error=exc.code)

    def decide(self, query: str, session: AgentSession, trace: dict[str, Any]) -> tuple[IntentDecision, dict[str, Any]]:
        """The tool for this turn and the arguments it will act on, without running it."""
        plan = self._plan(query, session, trace)
        decision = plan.decision
        return decision, self._slots_for(decision, query, plan.draft)

    @staticmethod
    def _slots_for(decision: IntentDecision, raw_query: str, session: AgentSession) -> dict[str, Any]:
        if decision.args is not None:
            return routed_slots(decision, session, raw_query)
        return tool_slots(decision.tool, raw_query, session)

    def _with_spec_change_route(self, query: str, session: AgentSession, decision: IntentDecision) -> IntentDecision:
        """"Change it to large" right after adding edits that cart line, not the search."""
        cart = self._tools.get("cart")
        check = getattr(cart, "is_spec_change", None)
        if decision.tool == "cart" or check is None or not check(query, session):
            return decision
        return IntentDecision("cart", query, "high", f"post-route guard: cart spec change; original={decision.tool}")

    @staticmethod
    def _apply_post_route_guards(
        query: str,
        session: AgentSession,
        decision: IntentDecision,
    ) -> IntentDecision:
        """Apply deterministic guards for a few high-confidence intents."""
        raw_text = query or ""
        # 「再买一次」「我买过什么」查的是订单，不能走商品检索。
        if decision.tool != "cart" and detect_order_intent(raw_text):
            return IntentDecision(
                tool="cart",
                rewritten_query=query,
                confidence="high",
                reasoning=f"post-route guard: order history or reorder; original={decision.tool}",
            )
        # "Any brand is fine" changes the current search; it is not a new one.
        if (
            decision.tool in {"recommend", "clarify", "fallback"}
            and session.recall_parsed()
            and cleared_constraints(raw_text)
            and not _is_new_search_escape(raw_text)
        ):
            return IntentDecision(
                tool="refine",
                rewritten_query=query,
                confidence="high",
                reasoning=f"post-route guard: constraint withdrawn; original={decision.tool}",
            )
        # 「上一个 / 下一个呢」是相对当前聚焦商品的指代，不是让我重新推荐。
        if (
            decision.tool in {"recommend", "refine", "clarify"}
            and has_relative_reference(raw_text)
            and session.task.focus_product_id
            and session.recall_hits()
        ):
            return IntentDecision(
                tool="product_detail",
                rewritten_query=query,
                confidence="high",
                reasoning=f"post-route guard: relative reference to focused product; original={decision.tool}",
            )
        # 上一轮刚出对比表，这句只是换规格（「换成 512G 的」）→ 留在 compare 重算
        last_cmp = session.task.comparison
        if last_cmp and decision.tool in {"recommend", "refine", "product_detail", "clarify"}:
            from agent.tools.compare import is_spec_switch_reply

            if is_spec_switch_reply(raw_text, last_cmp):
                return IntentDecision(
                    tool="compare",
                    rewritten_query=query,
                    confidence="high",
                    reasoning=f"post-route guard: spec switch on last comparison; original={decision.tool}",
                )
        compare_words = ("对比", "比较", "区别", "哪个好", "哪款好", "哪个更", "哪款更")
        if decision.tool == "recommend" and any(w in raw_text for w in compare_words):
            return IntentDecision(
                tool="compare",
                rewritten_query=decision.rewritten_query or query,
                confidence="high",
                reasoning=f"post-route guard: compare intent detected; original={decision.tool}",
            )
        if decision.tool in {"recommend", "refine"}:
            guarded = _guard_attribute_followup(query, session, decision)
            if guarded is not None:
                return guarded
        return decision

    @staticmethod
    def _keyword_fallback_tool(query: str) -> str:
        """Choose a deterministic keyword fallback after a router failure.

        Only clear cart and checkout intents are special-cased; everything else falls
        back to recommendation.
        """
        text = query or ""
        cart_words = (
            "加入购物车", "加购", "购物车", "加进来", "来一件", "来一个",
            "下单", "结算", "买这些", "就买", "删掉", "删除", "去掉",
            "不要了", "改成", "数量",
        )
        if detect_order_intent(text) or any(w in text for w in cart_words):
            return "cart"
        return "recommend"

    def _safe_run_tool(
        self,
        plan: ToolPlan,
        session: AgentSession,
        trace: dict[str, Any],
        raw_query: str = "",
    ) -> ToolResult:
        decision = plan.decision
        if decision.tool == "cart" and session.journal and session.request_key:
            session.journal.start(decision)
        rejected = plan.validate(session)
        if rejected:
            trace["execution"] = "skipped"
            return rejected
        draft = plan.draft
        t1 = time.perf_counter()
        try:
            if plan.planning_error:
                tool_result = clarify(plan.planning_error)
                if plan.planning_error == "goal_clarification":
                    tool_result = replace(tool_result, narrative_override=trace["structured_goal"]["clarification_questions"][0])
                    draft.task.structured_goal = trace["structured_goal"]
                    plan.publish(session, tool_result)
            elif plan.direct_goal:
                from search.goal_query import strategy_for
                goal = plan.direct_goal
                more = parse_more_request(raw_query) is not None
                tool_result = self._tools["recommend"].run(raw_query, draft, slots={
                    "runtime_branch": True, "strategy": strategy_for(goal),
                    "exclude_seen": more, "top_k": min(20, goal.expected_output.alternatives or 5),
                })
                draft.task.structured_goal = goal.model_dump(mode="json")
                plan.publish(session, tool_result)
            elif plan.runtime_plan:
                tool_result = execute_v2(plan, raw_query, session, self._tools, trace)
            elif plan.shopping:
                state = TaskState()
                try:
                    tool_result = execute(plan.shopping, raw_query, draft, self._tools["recommend"],
                                          self._tools["compare"], state)
                    if state.status == "validated":
                        plan.publish(session, tool_result)
                except Exception:
                    state.status = "failed"
                    raise
                finally:
                    trace["runtime"] = vars(state)
            else:
                # Tools that resolve ordinals or demonstratives must receive the raw query;
                # a rewritten product name could otherwise change the referenced item.
                slots = self._slots_for(decision, raw_query, draft)
                # A rewrite can restore the very condition the shopper just withdrew.
                uses_raw = (decision.tool in {"compare", "product_detail"} or "constraint_ops" in slots
                            or _first_catalog_search(decision, session, slots))
                tool_query = raw_query if uses_raw else decision.rewritten_query
                more_label = parse_more_request(raw_query)
                if decision.tool == "refine" and more_label is not None and session.recall_parsed():
                    slots["more_label"] = more_label
                tool_result = self._tools[decision.tool].run(tool_query, draft, slots=slots)
                plan.publish(session, tool_result)
            trace["execution"] = "failed" if tool_result.payload.get("error") else "completed"
            if (plan.shopping or plan.runtime_plan or plan.planning_error) and tool_result.tool_name == "clarify":
                trace["execution"] = "needs_input"
        except IdempotencyConflict:
            raise
        except Exception as exc:  # noqa: BLE001
            trace["execution"] = "failed"
            logger.exception("Tool %s failed", decision.tool)
            trace["tool_error"] = repr(exc)
            tool_result = ToolResult(
                tool_name=decision.tool,
                payload={"query": decision.rewritten_query, "error": repr(exc)},
                narrative_override=t("error.tool"),
                needs_composer=False,
            )
        trace["timings"]["tool_ms"] = int((time.perf_counter() - t1) * 1000)
        logger.info("tool %s done in %dms", decision.tool, trace["timings"]["tool_ms"])
        return _acknowledge_memory(tool_result, decision, session)

    def _build_empty_query_response(
        self, session: AgentSession, trace: dict[str, Any],
    ) -> AgentResponse:
        decision = IntentDecision(
            tool="clarify",
            rewritten_query="",
            confidence="high",
            reasoning="empty input shortcut",
        )
        tool_result = self._tools["clarify"].run("", session, slots={})
        return AgentResponse(
            decision=decision,
            tool_result=tool_result,
            narrative=tool_result.narrative_override or "",
            trace=trace,
        )

    @staticmethod
    def _fallback_narrative(tool_result: ToolResult) -> str:
        if tool_result.payload.get("pick_for_use_case"):
            return json.dumps(comparison_fallback(tool_result), ensure_ascii=False)
        if is_english():
            from agent.amazon import reply

            response = reply(tool_result)
            return response if isinstance(response, str) else json.dumps(response, ensure_ascii=False)
        # Local narrative used when composition fails.
        if tool_result.tool_name == "recommend":
            hits = tool_result.payload.get("products") or tool_result.payload.get("hits") or []
            if not hits:
                return "暂时没找到匹配的商品，可以放宽预算或换个关键词再试试～"
            titles = "、".join(h.get("title", "") for h in hits[:3])
            return f"为你找到 {len(hits)} 款商品，包括：{titles}。"
        return tool_result.narrative_override or "好的。"


_IMAGE_EXECUTOR: Any | None = None


def _tool_step_text(decision: IntentDecision, raw_query: str) -> str:
    if is_english():
        return english.TOOL_STEPS.get(decision.tool, english.DEFAULT_TOOL_STEP)
    """工具开始前的步骤文案。此时结构化解析还没出来，用 router 改写后的查询说明在找什么。"""
    if decision.tool not in {"recommend", "refine"}:
        return _TOOL_WORKING_HINT.get(decision.tool, "处理中…")
    more_label = parse_more_request(raw_query)
    if more_label is not None:
        return f"正在找更多{more_label}…" if more_label else "正在找更多商品…"
    phrase = _STEP_QUERY_FILLER_RE.sub("", (decision.rewritten_query or "").strip(), count=1)
    phrase = phrase.strip().rstrip("？?。.!！~～ 吧吗呢")
    if not phrase:
        return _TOOL_WORKING_HINT[decision.tool]
    if len(phrase) > _STEP_QUERY_MAX_CHARS:
        phrase = phrase[:_STEP_QUERY_MAX_CHARS] + "…"
        return f"正在搜索{phrase}"
    return f"正在搜索{phrase}…"


def _filter_summary(parsed: dict[str, Any]) -> str:
    """把解析出的硬条件拼成一句人能读的话，让用户看到系统是怎么理解需求的。"""
    parts: list[str] = []
    target = parsed.get("sub_category") or parsed.get("category")
    if target:
        parts.append(str(target))
    brands = parsed.get("brand_include") or []
    if brands:
        parts.append("、".join(str(b) for b in brands))
    low, high = parsed.get("min_price"), parsed.get("max_price")
    if low is not None and high is not None:
        parts.append(f"{low:g}-{high:g} 元")
    elif high is not None:
        parts.append(f"{high:g} 元以内")
    elif low is not None:
        parts.append(f"{low:g} 元以上")
    avoid = [*(parsed.get("negative_ingredients") or []), *(parsed.get("brand_exclude") or [])]
    if avoid:
        parts.append("不要" + "、".join(str(a) for a in avoid))
    return " · ".join(parts)


def _compose_step_text(tool_result: ToolResult) -> str:
    if is_english():
        return english.COMPOSE_STEP
    """工具结束后的步骤文案：说清实际找到了什么，只说发生过的事。"""
    if tool_result.tool_name not in {"recommend", "refine"}:
        return _TOOL_COMPOSE_HINT.get(tool_result.tool_name) or "正在生成回复…"
    payload = tool_result.payload or {}
    count = len(payload.get("products") or [])
    if not count:
        return "没有找到完全符合的，正在想替代方向…"
    parsed = (payload.get("debug") or {}).get("parsed")
    filters = _filter_summary(parsed) if isinstance(parsed, dict) else ""
    found = f"按「{filters}」找到 {count} 款" if filters else f"找到 {count} 款"
    return f"{found}，正在写推荐理由…"


# 打断之后只说了"算了"：整句都是取消的话才算，"算了，看看手机"还要继续处理。
_CANCEL_ONLY_RE = re.compile(
    r"^(?:算了|不要了?|不用了?|不看了?|不买了?|不找了?|先不[看要用买找]了?|别[找搜看]了|取消|没事了?|吧|啊|呀|哈)+$"
)
if is_english():
    _CANCEL_ONLY_RE = re.compile(r"^(?:cancel|stop|nevermind|forgetit|no(?:thanks)?|don['’]?t)$", re.I)
_CANCEL_ACK = "Okay, I’ll stop here." if is_english() else "好的，先不看了。想找别的随时告诉我。"


def _acknowledge_memory(result: ToolResult, decision: IntentDecision, session: AgentSession) -> ToolResult:
    """Say what this message taught the memory, so "I never buy Maybelline" is not met with silence.

    A message that only tells about the shopper (routed to clarify) is answered with the
    acknowledgement; a search that also carried such a fact mentions it in passing.
    """
    notes = getattr(session, "turn_memory", None) or []
    if not notes:
        return result
    said = t("memory.join").join(notes)
    if decision.tool in {"clarify", "fallback"}:
        return replace(result, narrative_override=t("memory.ack_only", notes=said), needs_composer=False)
    if result.needs_composer and result.narrative_override is None:
        return replace(result, composer_hint=f"{result.composer_hint or ''} {t('memory.ack_hint', notes=said)}".strip())
    return result


def record_abandoned_turn(session: AgentSession, query: str) -> None:
    """旧回合卡住被放弃时没有保存，把它的问题补进历史，下一句"只要便宜的"才接得上。"""
    session.add_user(query)
    session.add_assistant(_INTERRUPTED_EMPTY_NOTE)


def _cancels_interrupted_turn(query: str, session: AgentSession) -> bool:
    """用户打断上一轮后说不要了。这时反问想看什么品类是答非所问。调用时本轮问题已入历史。"""
    if not _CANCEL_ONLY_RE.match(re.sub(r"[\s，,。.！!~～、]", "", query)):
        return False
    if len(session.history) < 2 or session.history[-2].role != "assistant":
        return False
    previous = session.history[-2].content
    return (
        previous == _INTERRUPTED_EMPTY_NOTE
        or previous.endswith(_INTERRUPTED_TEXT_SUFFIX)
        or '"interrupted": true' in previous
    )




def _prefetch_image_embedding(image: str) -> Any | None:
    """后台计算图片向量；失败不抛（视觉重排会自行降级）。返回 Future 或 None。"""
    global _IMAGE_EXECUTOR
    if os.getenv("LLM_PREFETCH", "1").strip().lower() in {"0", "false", "no", "off"}:
        return None
    try:
        from concurrent.futures import ThreadPoolExecutor
        from llm.vision import embed_image_with_provider

        if _IMAGE_EXECUTOR is None:
            _IMAGE_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="img-embed")
        return _IMAGE_EXECUTOR.submit(embed_image_with_provider, image)
    except Exception as exc:  # noqa: BLE001
        logger.debug("image embedding prefetch skipped: %r", exc)
        return None


def _first_catalog_search(decision: IntentDecision, session: AgentSession, slots: dict[str, Any]) -> bool:
    """A conversation's first catalog search reads the shopper's own words.

    There is no earlier search for the router's rewrite to add, and the parse started while
    the router ran was of those words; a rewrite that only drops "help me pick" would make
    the search parse again.
    """
    return (PROFILE.search_backend == "catalog" and decision.tool == "recommend"
            and not slots.get("history_search") and not session.recall_parsed())


def _should_prefetch(query: str, session: AgentSession) -> bool:
    if not PROFILE.capabilities.query_prefetch:
        return False
    """只在大概率要走检索的回合预取：pending 态（选规格/选商品）和极短指代应答不预取。"""
    if os.getenv("LLM_PREFETCH", "1").strip().lower() in {"0", "false", "no", "off"}:
        return False
    if session.task.pending_data("cart_sku", "cart_pick") is not None:
        return False
    text = (query or "").strip()
    if len(text) < 2:
        return False
    if any(word in text for word in _DETAIL_DEICTIC_WORDS):
        return False
    # "看更多"沿用上一轮的解析结果，不需要预取
    if parse_more_request(text) is not None and session.recall_parsed():
        return False
    return True


def _guard_attribute_followup(
    query: str,
    session: AgentSession,
    decision: IntentDecision,
) -> IntentDecision | None:
    """Route context-dependent attribute questions away from fresh recommendation.

    Examples:
    - Asking about one named product's battery life after a phone list -> product_detail
    - Asking which listed product has better battery life -> compare
    - Requesting tablets with good battery life -> keep recommend/refine
    """
    hits = session.recall_hits()
    if not hits:
        return None

    raw_text = query or ""
    text = f"{raw_text} {decision.rewritten_query or ''}"
    if not any(word in text for word in _DETAIL_ATTRIBUTE_WORDS):
        return None

    if any(word in raw_text for word in _GROUP_COMPARE_WORDS):
        return IntentDecision(
            tool="compare",
            rewritten_query=query,
            confidence="high",
            reasoning=f"post-route guard: group attribute follow-up; original={decision.tool}",
        )

    if _is_new_search_attribute_request(query or ""):
        return None

    has_question_signal = any(word in text for word in _DETAIL_QUESTION_WORDS)
    if has_question_signal and _has_detail_target_signal(query, hits):
        return IntentDecision(
            tool="product_detail",
            rewritten_query=query,
            confidence="high",
            reasoning=f"post-route guard: product attribute follow-up; original={decision.tool}",
        )
    focus_id = session.task.focus_product_id
    if has_question_signal and focus_id and any(hit.get("product_id") == focus_id for hit in hits):
        return IntentDecision(
            tool="product_detail",
            rewritten_query=query,
            confidence="high",
            reasoning=f"post-route guard: focused product attribute follow-up; original={decision.tool}",
        )
    return None


def _is_new_search_attribute_request(text: str) -> bool:
    if not any(word in text for word in _NEW_SEARCH_WORDS):
        return False
    return not any(word in text for word in _DETAIL_DEICTIC_WORDS)


def _has_detail_target_signal(query: str, hits: list[dict[str, Any]]) -> bool:
    text = query or ""
    if any(word in text for word in _DETAIL_DEICTIC_WORDS):
        return True
    if len(resolve_indices(text, len(hits))) == 1:
        return True
    if resolve_by_name(text, hits):
        return True

    query_tokens = set(_BRAND_OR_MODEL_TOKEN_RE.findall(text))
    if not query_tokens:
        return False
    for hit in hits:
        title_tokens = set(_BRAND_OR_MODEL_TOKEN_RE.findall(str(hit.get("title", ""))))
        brand_tokens = set(_BRAND_OR_MODEL_TOKEN_RE.findall(str(hit.get("brand", ""))))
        if query_tokens & (title_tokens | brand_tokens):
            return True
    return False


# Explicit search signals release pending product/SKU selection. Requiring a strong
# search verb while excluding demonstrative-only replies protects normal selections.
_ESCAPE_SEARCH_WORDS: tuple[str, ...] = (
    "推荐", "有没有", "有什么", "想看", "想买", "看看别的", "换成", "换个", "再找", "找找",
    "其他", "别的",
)


def _is_new_search_escape(query: str) -> bool:
    """Return whether a turn starts a new search and should release pending cart state.

    A strong search verb counts unless the query contains a focused demonstrative.
    Pure selection replies remain pending so the cart operation can finish.
    """
    text = (query or "").strip()
    if not text:
        return False
    if any(word in text for word in _DETAIL_DEICTIC_WORDS):
        return False
    return any(word in text for word in _ESCAPE_SEARCH_WORDS)
