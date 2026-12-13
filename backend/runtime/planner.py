"""Conservative, offline planner for explicit search-then-compare requests."""
from dataclasses import dataclass
import re

_SEARCH = re.compile(
    r"^(?:(?:please|can you|could you|help me)\s+)*(?:find|search for|show me|recommend|look for)\s+"
    r"|^(?:请|帮我|给我|麻烦|我想)*(?:找找|找|搜一下|搜索|搜|推荐|挑选)(?:一下)?", re.I)
_COMPARE = re.compile(
    r"(?:[,，。;；.\s]+(?:and\s+)?(?:then\s+)?compare\b|[,，。;；\s]*(?:然后|并且|并|再)?(?:对比|比较(?!便宜|贵|好看|适合|轻|小|大|好用)))", re.I)
_WRITE = re.compile(r"\b(?:cart|checkout|order|purchase|buy|add|remove|pay)\b|加购|购物车|下单|付款|结账|买下", re.I)
_COUNT = re.compile(r"^(?:the\s+)?(?:top\s+)?(two|three|\d+|four|five|six|seven|eight|nine|ten)\s+|^([一二两三四五六七八九十\d]+)[款个件]", re.I)
_LIMIT = re.compile(r"(?:under|below|up to|at most|不超过|低于)\s*[$¥￥]?\s*(\d+(?:\.\d+)?)|"
                    r"(\d+(?:\.\d+)?)\s*元?以内", re.I)


@dataclass(frozen=True)
class ShoppingPlan:
    search: str
    count: int
    maximum: float | None
    strict: bool
    pick: bool


def plan_shopping(query: str) -> ShoppingPlan | None:
    query = re.sub(r"(?<=\d),(?=\d{3}\b)", "", query)
    start = _SEARCH.match(query)
    if not start or _WRITE.search(query):
        return None
    # Normalize an explicit "find and compare X" into the same bounded plan.
    joint = re.match(r"and compare\s+|并(?:对比|比较)", query[start.end():], re.I)
    if joint:
        rest = query[start.end()+joint.end():]
        parts = re.split(r"[,，;；]|\s+and (?:then )?(?=recommend|pick|choose)", rest, 1, flags=re.I)
        target, advice = parts[0], " ".join(parts[1:])
        query = query[:start.end()] + target + ", compare " + advice
    compare = _COMPARE.search(query, start.end())
    if not compare:
        return None
    search = query[start.end():compare.start()].strip(" ,，")
    if re.search(r"\b(?:these|those|them|previous|first|second|third)\b|上次|刚才|这几|第[一二三\d]", search, re.I):
        return None
    search = re.sub(r"^me\s+", "", search, flags=re.I)
    count = 2
    number = _COUNT.match(search)
    if number:
        word = (number[1] or number[2]).lower()
        count = {"two": 2, "three": 3, "两": 2, "二": 2, "三": 3, "2": 2, "3": 3}.get(word)
        if not count:
            return None
        search = search[number.end():].strip()
    if not search or search.lower() in {"me", "and", "one", "some"}:
        return None
    tail = query[compare.end():]
    requested = re.search(r"\b(?:top|first)\s+(three|two|\d+)\b|前([两二三\d]+)", tail, re.I)
    if requested:
        size = (requested[1] or requested[2]).lower()
        if size not in ("two", "three", "2", "3", "二", "两", "三"):
            return None
        count = 3 if size in ("three", "三", "3") else 2
    limit = _LIMIT.search(query)
    maximum = float(limit[1] or limit[2]) if limit else None
    strict = bool(limit and re.match(r"under|below|低于", limit[0], re.I))
    pick = bool(re.search(r"\b(recommend|pick|choose|best|suggest|select)\b|选|推荐|哪款|哪个", tail, re.I))
    return ShoppingPlan(search, count, maximum, strict, pick)
