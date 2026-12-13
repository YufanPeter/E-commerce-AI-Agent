from __future__ import annotations

"""CompareTool：对比上一轮命中的 2-3 个商品。

触发场景：
    - "这两个有什么区别"
    - "A 和 B 哪个适合干皮"
    - "对比一下第一个和第三个"
    - 主动型："帮我对比下"（默认取 last_hits 前 2 个）

设计意图：
    把对比拆成"定位 + 结构化抽取"两步：
        ① 用 reference 模块把"第一个和第三个"/"华为和小米"映射回具体商品；
        ② 用 agent.comparison.build_comparison 产出干净的维度表 + 购买建议。
    iOS 端拿到的是可直接渲染的 comparison 结构（products + rows + recommendation），
    而不是一段自由发挥的文本。

依赖：
    - ProductStore.get_product_detail：取每个商品的全貌（spec/faq/review）
    - session.recall_hits()：上一轮命中商品，供指代定位
"""

import logging
import re
from typing import Any

from agent.comparison import build_comparison
from store.sku_select import mentioned_constraints, sku_to_dict
from agent.session import AgentSession
from agent.tools.base import ToolResult
from agent.tools.resolve import resolve_many
from agent.tools.resolve import resolve_by_name, resolve_indices
from catalog_config import PROFILE
from agent.tools.resolve import enrich_candidates, focus_index_in
from i18n import is_english, t
from store.product_store import ProductStore


logger = logging.getLogger(__name__)

# Compare exactly two products for a clear two-column table.
_MAX_COMPARE = 2

_NAME_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9]+|[\u4e00-\u9fff]{2,}")
_GENERIC_NAME_TOKENS = {
    "pro", "max", "plus", "ultra", "mini", "air", "gb", "tb", "手机", "商品",
    "旗舰", "推荐", "列表", "差异", "区别", "对比", "比较", "两个", "两款",
    "这两个", "这两款", "哪款", "哪个",
}


class CompareTool:
    name: str = "compare"

    def __init__(self, product_store: ProductStore | None = None) -> None:
        self._store = product_store or ProductStore()

    def run(
        self,
        query: str,
        session: AgentSession,
        slots: dict[str, Any],
    ) -> ToolResult:
        last_hits = session.recall_hits()

        # 规格切换：上一轮刚出过对比表，这句只是「换成 512G 的 / 看看白色的」——
        # 不重新选商品，只换规格重算同一张表。
        last_cmp = session.task.comparison
        if last_cmp and not slots.get("product_ids") and is_spec_switch_reply(query, last_cmp):
            return self._switch_specs(query, session, last_cmp)

        if len(last_hits) < 2:
            return self._plain(t("compare.none"))

        # The comparison screen may provide product IDs directly.
        explicit_ids = slots.get("product_ids")
        if explicit_ids:
            product_ids = [pid for pid in explicit_ids][:_MAX_COMPARE]
        else:
            product_ids = self._resolve_targets(query, last_hits, focus_index=focus_index_in(last_hits, session))
            # 规则定位不到 2 款 → 用共享分层 resolver 的 LLM 语义兼底再试一次
            # （如「对比华为耳机和小米手机」这类口语品类词）。只有凑足 2 款才采纳，
            # 避免把“只点名了一款”的场景幻出第二款（那是故意的反问）。
            if len(product_ids) < 2 and PROFILE.capabilities.llm_target_resolution:
                llm_ids = self._resolve_targets_llm(query, last_hits)
                if len(llm_ids) >= 2:
                    product_ids = llm_ids

        if len(product_ids) < 2:
            # Mark a pending comparison before asking, so an ordinal answer returns to
            # this tool. Candidates are the complete last-hit set and need not be copied.
            session.task.ask("compare_pick", {"hit_count": len(last_hits)})
            return self._plain(t("compare.ask_which"))

        # Clear resolved pending state so it does not capture the next turn.
        session.task.end_pending("compare_pick")

        details = self.load_details(product_ids)
        if len(details) < 2:
            return self._plain(t("compare.incomplete"))

        return self.compare_details(query, session, slots, details)

    def load_details(self, product_ids: list[str]) -> list[Any]:
        details = []
        for pid in product_ids:
            detail = self._store.get_product_detail(pid)
            if detail is not None:
                details.append(detail)
        return details

    def compare_details(self, query: str, session: AgentSession, slots: dict[str, Any],
                        details: list[Any]) -> ToolResult:
        focus = slots.get("focus") or query
        budget_max, budget_min = _budget_from_session(session)
        try:
            try:
                comparison = build_comparison(
                    details,
                    focus=focus,
                    selections=slots.get("selections") or None,
                    query=query,
                    budget_max=budget_max,
                    budget_min=budget_min,
                )
            except TypeError:
                # 测试 stub / 老实现不认识 SKU 级参数
                comparison = build_comparison(details, focus=focus)
        except Exception:  # noqa: BLE001 - 兜底，绝不让对比把整个 turn 打挂
            logger.exception("build_comparison failed")
            return self._plain(t("compare.failed"))
        # The compared products become the list later turns count through.
        session.task.show(
            "compare",
            [{"product_id": p["product_id"], "title": p["title"]} for p in comparison["products"]],
        )
        _remember_comparison(session, comparison, details)

        # 表本身零 LLM、立刻可用；差异解读和选购建议交给 composer 流式补上。
        return ToolResult(
            tool_name=self.name,
            payload={"action": "compare", "query": query, "comparison": comparison},
            composer_hint=t("compare.hint"),
        )

    def _resolve_targets(
        self, query: str, last_hits: list[dict[str, Any]], focus_index: int | None = None
    ) -> list[str]:
        """Resolve comparison product IDs, preserving order and uniqueness.

        Explicit names take priority over generic demonstratives, followed by ordinals.
        If no target is stated, use the first two products.
        """
        if not PROFILE.capabilities.llm_target_resolution:
            indices = resolve_indices(query, len(last_hits), focus_index)
            if not indices:
                indices = resolve_by_name(query, last_hits)
            return [last_hits[i]["product_id"] for i in indices[:_MAX_COMPARE]]
        strict_named = _resolve_context_names(query, last_hits)
        # 名称匹配用补齐了 SKU 规格值的候选：「黑色那款和白色那款对比」也能定位。
        enriched_hits = enrich_candidates(last_hits, self._store)
        if len(strict_named) >= 2:
            indices = strict_named
        else:
            named = strict_named or resolve_by_name(query, enriched_hits)
            # 若用户已经点名了某些商品，"这两款/两个"只是语气里的泛指，不能再把
            # 目标兜底成前两个；否则 "小米和华为这两款" 在小米不在 last_hits 时
            # 会错误对比前两个 Apple。先剥掉泛指词，只保留真正的序号解析。
            index_query = _strip_generic_pair_words(query) if named else query
            indices = resolve_indices(index_query, len(last_hits), focus_index=focus_index)
            if len(indices) < 2:
                for i in named:  # Merge matches while preserving order and uniqueness.
                    if i not in indices:
                        indices.append(i)
        if len(indices) < 2 and not (strict_named or resolve_by_name(query, enriched_hits)):
            indices = list(range(min(2, len(last_hits))))  # 没点名 → 默认前两个

        ordered: list[str] = []
        for i in indices[:_MAX_COMPARE]:
            pid = last_hits[i]["product_id"]
            if pid not in ordered:
                ordered.append(pid)
        return ordered

    def _resolve_targets_llm(
        self, query: str, last_hits: list[dict[str, Any]]
    ) -> list[str]:
        """Use semantic resolution when rules cannot identify two products.

        让"对比华为耳机和小米手机"这类口语品类词也能命中对应商品；LLM 不可用
        时返回空列表，调用方据此继续走反问。"""
        enriched = enrich_candidates(last_hits, self._store)

        picked = resolve_many(query, enriched, k=_MAX_COMPARE)
        ordered: list[str] = []
        for i in picked:
            pid = last_hits[i]["product_id"]
            if pid not in ordered:
                ordered.append(pid)
        return ordered

    def _switch_specs(self, query: str, session: AgentSession, last_cmp: dict[str, Any]) -> ToolResult:
        """只换规格重算上一张对比表：话里点到的规格值落到有该取值的那一列（可多列）。"""
        product_ids = list(last_cmp.get("product_ids") or [])
        selections = dict(last_cmp.get("selections") or {})
        details = [d for d in (self._store.get_product_detail(pid) for pid in product_ids) if d is not None]
        if len(details) < 2:
            session.task.comparison = None
            return self._plain(t("compare.lost"))

        named = _resolve_context_names(query, [{"product_id": d.product_id, "title": d.title, "brand": d.brand} for d in details])
        targets = [details[i] for i in named] if named else details
        changed = False
        for d in targets:
            skus = [sku_to_dict(s) for s in d.skus]
            constraints = mentioned_constraints(query, skus)
            if not constraints:
                continue
            # 只换说到的那个维度，其它维度沿用当前选中的规格（「高配版呢」不该把 512G 退回 256G）
            current = next((s for s in skus if str(s.get("sku_id")) == str(selections.get(d.product_id))), None)
            merged = {**((current or {}).get("options") or {}), **constraints}
            matched = [s for s in skus if all((s.get("options") or {}).get(k) == v for k, v in merged.items())]
            if not matched:
                matched = [s for s in skus if all((s.get("options") or {}).get(k) == v for k, v in constraints.items())]
            if matched:
                selections[d.product_id] = min(matched, key=lambda s: s["price"])["sku_id"]
                changed = True
        if not changed:
            return self._plain(t("compare.spec_missing"))

        budget_max, budget_min = _budget_from_session(session)
        try:
            comparison = build_comparison(
                details, selections=selections, budget_max=budget_max, budget_min=budget_min,
            )
        except Exception:  # noqa: BLE001
            logger.exception("build_comparison failed on spec switch")
            return self._plain(t("compare.retry"))
        _remember_comparison(session, comparison, details)
        joiner = ", " if is_english() else "」「"
        labels = joiner.join(f"{p['title'][:12 if not is_english() else 30]} {p['sku']['label']}" for p in comparison["products"] if p.get("sku"))
        return ToolResult(
            tool_name=self.name,
            payload={"action": "compare", "comparison": comparison},
            narrative_override=t("compare.respecced", labels=labels),
            needs_composer=False,
        )

    def _plain(self, text: str) -> ToolResult:
        return ToolResult(
            tool_name=self.name,
            payload={"action": "compare", "comparison": None},
            narrative_override=text,
            needs_composer=False,
        )


def _budget_from_session(session: AgentSession) -> tuple[float | None, float | None]:
    """上一轮检索意图里的预算，对比默认按预算内最便宜规格对齐口径。"""
    parsed = session.recall_parsed() or {}
    if not isinstance(parsed, dict):
        return None, None
    return parsed.get("max_price"), parsed.get("min_price")


def _remember_comparison(session: AgentSession, comparison: dict[str, Any], details: list[Any]) -> None:
    """记住这张表的商品、选中规格和各自可选规格值，供「换成 512G 的」接续。"""
    session.task.comparison = {
        "product_ids": [p["product_id"] for p in comparison["products"]],
        "selections": {p["product_id"]: p["sku"]["sku_id"] for p in comparison["products"] if p.get("sku")},
        "options": {
            d.product_id: _option_values(d) for d in details
        },
    }


def _option_values(detail: Any) -> dict[str, list[str]]:
    values: dict[str, list[str]] = {}
    for sku in getattr(detail, "skus", None) or []:
        for k, v in (getattr(sku, "properties", None) or {}).items():
            bucket = values.setdefault(str(k), [])
            if str(v) not in bucket:
                bucket.append(str(v))
    return values


_SPEC_SWITCH_WORDS: tuple[str, ...] = ("换成", "改成", "换", "看看", "选", "用", "要", "的呢", "那款", "版本", "配置")


def is_spec_switch_reply(query: str, last_comparison: dict[str, Any] | None) -> bool:
    """这句是不是在给上一张对比表换规格（「换成 512G 的」「看看白色的」）。

    判据：点到了被对比商品的某个规格取值，且不是在开新检索 / 加购 / 重新点名两款。"""
    text = (query or "").strip()
    if not text or not last_comparison:
        return False
    if any(word in text for word in _COMPARE_NEW_SEARCH_WORDS if word not in ("换成", "换个")):
        return False
    if len(resolve_indices(text, 99)) >= 2:
        return False
    options = last_comparison.get("options") or {}
    # 逐商品判断：同一个「512G」在两款里写法不同（16GB+512GB / 12GB+512GB），
    # 混在一个池里会互相打平成歧义；各自看，只要有一款能定下来就算切换。
    for pid, dims in options.items():
        skus_like = [
            {"sku_id": f"{pid}:{dim}:{v}", "options": {dim: v}, "price": 0}
            for dim, values in dims.items()
            for v in values
        ]
        if skus_like and mentioned_constraints(text, skus_like):
            return True
    return False


def _resolve_context_names(query: str, hits: list[dict[str, Any]]) -> list[int]:
    """Match explicitly named brands or models in the previous hits.

    Unlike the recall-oriented generic resolver, this matcher ignores generic model
    terms such as ``Pro`` and favors conservative identification.
    """
    text = query or ""
    lowered = text.lower()
    mentions: list[tuple[int, int, int]] = []  # (query position, -token length, hit index)

    for i, hit in enumerate(hits):
        tokens = _significant_tokens(hit.get("title", ""))
        tokens.extend(_significant_tokens(hit.get("brand", "")))
        seen: set[str] = set()
        for token in tokens:
            key = token.lower() if token.isascii() else token
            if key in seen:
                continue
            seen.add(key)
            pos = lowered.find(key) if token.isascii() else text.find(token)
            if pos >= 0:
                mentions.append((pos, -len(token), i))
                break

    mentions.sort()
    indices: list[int] = []
    for _, _, i in mentions:
        if i not in indices:
            indices.append(i)
    return indices


def _significant_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for token in _NAME_TOKEN_RE.findall(text or ""):
        key = token.lower() if token.isascii() else token
        if key in _GENERIC_NAME_TOKENS:
            continue
        tokens.append(token)
    return tokens


def _strip_generic_pair_words(query: str) -> str:
    text = query or ""
    for word in ("这两款", "这两个", "那两款", "那两个", "两款", "两个", "这俩", "俩", "二者"):
        text = text.replace(word, " ")
    return text


# Signals that release pending comparison state for a new search or category.
_COMPARE_NEW_SEARCH_WORDS: tuple[str, ...] = (
    "推荐", "找", "有哪些", "有什么", "想买", "给我", "来几款", "换个", "换成", "看看别的",
    "加入购物车", "加购", "下单", "结算",
)

# Relationship words connecting two named products.
_COMPARE_LINK_WORDS: tuple[str, ...] = ("和", "跟", "与", "还有", "以及", "对比", "比较", "vs", "VS")


def is_compare_selection_reply(query: str, hit_count: int) -> bool:
    """Return whether the query resembles an answer to a pending comparison.

    Two ordinals or a relationship word count as an answer. New-search signals release
    the pending state.
    """
    text = (query or "").strip()
    if not text:
        return False
    if any(word in text for word in _COMPARE_NEW_SEARCH_WORDS):
        return False
    if len(resolve_indices(text, max(hit_count, 1))) >= 2:
        return True
    if any(word in text for word in _COMPARE_LINK_WORDS):
        return True
    return False

