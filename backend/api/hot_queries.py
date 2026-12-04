"""A daily pool of popular searches, warmed into the caches so tapping one answers at once.

The home screen offers a handful of popular searches drawn from real brand/type pairs and
bare product types. Warming all ~1,300 candidates is too costly, so each day a fixed pool
(``HOT_QUERY_POOL``, default 20) is chosen from them by the date, the home screen samples
only from that pool, and the pool's first turns run once in the background. Entries stored
while warming live ``HOT_QUERY_TTL_S`` (default 25 h) instead of the usual minutes, and a
new day's pool is warmed when the date changes.

A warm turn runs the same streamed first turn as the app, for a shopper with no history.
A shopper with saved products or preferences still reuses the parse, vectors and rerank
scores, though not the route or the reply.
"""

from __future__ import annotations

from contextlib import closing
from datetime import date
from functools import lru_cache
import logging
import os
import random
import threading
import time
from typing import Any, Callable

from catalog_config import PROFILE

logger = logging.getLogger(__name__)

# Amazon has thousands of small or generic brands, so only well-reviewed pairs are suggested.
_HOT_PAIRS_SQL = {
    False: (
        "SELECT DISTINCT brand, sub_category FROM products "
        "WHERE status='active' AND brand <> '' AND sub_category <> ''"
    ),
    True: (
        "SELECT p.brand, p.sub_category FROM products p "
        "JOIN amazon_product_metadata a ON a.product_id = p.product_id "
        "WHERE p.status='active' AND p.brand <> '' AND a.is_generic_brand = 0 "
        "GROUP BY p.brand, p.sub_category HAVING SUM(a.rating_number) >= 5000"
    ),
}

LAST_WARM: dict[str, Any] = {}


def _pool_size() -> int:
    try:
        return max(2, int(os.getenv("HOT_QUERY_POOL", "20")))
    except ValueError:
        return 20


def _ttl_seconds() -> float:
    try:
        return max(60.0, float(os.getenv("HOT_QUERY_TTL_S", str(25 * 3600))))
    except ValueError:
        return 25 * 3600.0


def _hot_search_term(brand: str, sub_category: str) -> str:
    """拼热搜词。中英混排的品牌（"Apple 苹果"）只取一段；纯英文品牌（"The Ordinary"）不能截断。"""
    parts = brand.split()
    has_chinese = any("一" <= char <= "鿿" for char in brand)
    if len(parts) > 1 and has_chinese:
        return f"{parts[0]}{sub_category}"
    return f"{brand} {sub_category}" if parts[-1:] and parts[-1].isascii() else f"{brand}{sub_category}"


def candidates(conn: Any) -> tuple[list[str], list[str]]:
    """(brand terms, bare types) the popular searches are drawn from, in a stable order."""
    pairs = sorted(
        (row["brand"], row["sub_category"])
        for row in conn.execute(_HOT_PAIRS_SQL[PROFILE.search_backend == "catalog"]).fetchall()
        if row["brand"].isascii()
    )
    types = sorted(
        row["sub_category"] for row in conn.execute(
            "SELECT DISTINCT sub_category FROM products WHERE status='active' AND sub_category <> ''"
        ).fetchall()
    )
    return [_hot_search_term(brand, sub) for brand, sub in pairs], types


def pool_for(day: date, brand_terms: list[str], types: list[str], size: int) -> list[str]:
    """The day's pool: half brand terms, half bare types, the same all day and different the next."""
    rng = random.Random(f"hot-queries-{day.isoformat()}")
    half = size // 2
    picked = rng.sample(brand_terms, min(half, len(brand_terms))) + rng.sample(types, min(size - half, len(types)))
    rng.shuffle(picked)
    return picked


@lru_cache(maxsize=4)
def _pool_cached(day_iso: str, size: int, db_path: str) -> tuple[str, ...]:
    from store.product_store import ProductStore

    with closing(ProductStore().connect()) as conn:
        brand_terms, types = candidates(conn)
    return tuple(pool_for(date.fromisoformat(day_iso), brand_terms, types, size))


def daily_pool(day: date | None = None) -> list[str]:
    """Today's popular searches (or ``day``'s); the home screen samples from these."""
    day = day or date.today()
    return list(_pool_cached(day.isoformat(), _pool_size(), str(PROFILE.db_path)))


def warm(agent: Any, terms: list[str], passes: int = 2) -> dict[str, Any]:
    """Run each term's first turn so every cache on its path holds the answer for a long time.

    A second pass runs every term again. A term whose first pass went well is answered from
    the caches and costs nothing; one whose rerank or model call failed the first time cached
    a reply that would not match what the next shopper gets, and is answered properly now.
    """
    from agent.session import AgentSession
    from llm.cache import entry_ttl
    from search.catalog_search import without_rerank_budget

    started = time.perf_counter()
    failed: list[str] = []
    # Nobody waits on a warm turn, so it keeps the reranked order a later shopper will get.
    with entry_ttl(_ttl_seconds()), without_rerank_budget():
        for _ in range(max(1, passes)):
            failed = []
            for term in terms:
                try:
                    for _ in agent.handle_turn_stream(term, AgentSession()):
                        pass
                except Exception as exc:  # noqa: BLE001 - one failed term must not stop the rest
                    logger.warning("Warming popular search %r failed: %r", term, exc)
                    failed.append(term)
    return {"terms": len(terms), "failed": failed, "seconds": round(time.perf_counter() - started, 1)}


def warm_daily(get_agent: Callable[[], Any], stop: threading.Event | None = None, check_every_s: float = 3600) -> None:
    """Warm today's pool now and again whenever the date changes; runs until ``stop`` is set."""
    stop = stop or threading.Event()
    warmed: str | None = None
    while not stop.is_set():
        today = date.today()
        if today.isoformat() != warmed:
            try:
                result = warm(get_agent(), daily_pool(today))
                LAST_WARM.update(day=today.isoformat(), **result)
                logger.info("Warmed %d popular searches in %.0f s (%d failed)",
                            result["terms"], result["seconds"], len(result["failed"]))
                warmed = today.isoformat()
            except Exception as exc:  # noqa: BLE001 - warming only speeds things up
                logger.warning("Warming popular searches failed: %r", exc)
        stop.wait(check_every_s)
