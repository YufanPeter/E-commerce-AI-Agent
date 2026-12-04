"""The daily popular-search pool, its warm-up, and how long warmed answers live."""

from __future__ import annotations

from datetime import date
import sqlite3
from types import SimpleNamespace

from api import hot_queries
from llm import cache
from llm.cache import TTLCache, entry_ttl
from search.catalog_search import CatalogSearchService

BRANDS = [f"Brand{i} Mugs" for i in range(30)]
TYPES = [f"Type{i}" for i in range(30)]


def test_pool_is_fixed_within_a_day_and_changes_the_next():
    today = hot_queries.pool_for(date(2026, 12, 3), BRANDS, TYPES, 20)
    assert today == hot_queries.pool_for(date(2026, 12, 3), BRANDS, TYPES, 20)
    assert today != hot_queries.pool_for(date(2026, 12, 4), BRANDS, TYPES, 20)
    assert len(today) == 20 and len(set(today)) == 20
    assert sum(term in BRANDS for term in today) == 10 and sum(term in TYPES for term in today) == 10


def test_entries_stored_while_warming_outlive_the_usual_ttl(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(cache.time, "monotonic", lambda: clock[0])
    store = TTLCache(maxsize=8, ttl=600)
    store.set("everyday", 1)
    with entry_ttl(25 * 3600):
        store.set("popular", 2)
    clock[0] += 11 * 60
    assert store.get("everyday") is None
    assert store.get("popular") == 2
    clock[0] += 25 * 3600
    assert store.get("popular") is None


def test_rerank_scores_cached_in_its_worker_keep_the_warm_lifetime(monkeypatch):
    monkeypatch.setenv("RERANK_BUDGET_MS", "2000")
    monkeypatch.setenv("USE_RERANK", "1")
    seen = []

    class Reranker:
        def rerank(self, text, documents):
            seen.append(cache._ENTRY_TTL.get())
            return []

    service = SimpleNamespace(_rows=[{"title": "Mug", "description": "A mug"}], _position={"p1": 0}, _reranker=Reranker())
    with entry_ttl(1234):
        CatalogSearchService._rerank_scores(service, "mug", ["p1"])
    assert seen == [1234]


def test_warm_runs_every_term_and_survives_a_failure():
    asked = []

    from search import catalog_search

    class Agent:
        def handle_turn_stream(self, query, session):
            assert catalog_search._NO_RERANK_BUDGET.get()  # warm turns keep the reranked order
            asked.append((query, cache._ENTRY_TTL.get()))
            if query == "broken":
                raise RuntimeError("model down")
            yield {"type": "done"}

    terms = ["coffee mugs", "broken", "Throw Blankets"]
    result = hot_queries.warm(Agent(), terms)
    assert [q for q, _ in asked] == terms * 2  # the second pass redoes anything the first got wrong
    assert all(ttl == hot_queries._ttl_seconds() for _, ttl in asked)
    assert result["failed"] == ["broken"] and result["terms"] == 3


def test_suggestions_come_from_the_daily_pool(monkeypatch, tmp_path):
    from api import main
    from store import product_store

    db = tmp_path / "catalog.sqlite3"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE products (category TEXT, status TEXT)")
        conn.execute("INSERT INTO products VALUES ('Home & Kitchen', 'active')")

    class Store:
        def connect(self):
            conn = sqlite3.connect(db)
            conn.row_factory = sqlite3.Row
            return conn

    pool = [f"term {i}" for i in range(20)]
    monkeypatch.setattr(product_store, "ProductStore", Store)
    monkeypatch.setattr(hot_queries, "daily_pool", lambda day=None: pool)
    body = main.get_suggestions()
    assert body["categories"] == ["Home & Kitchen"]
    assert len(body["hot_searches"]) == 8 and set(body["hot_searches"]) <= set(pool)
