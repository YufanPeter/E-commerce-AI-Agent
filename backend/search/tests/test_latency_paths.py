"""Latency paths: a parse started early is reused, and a slow rerank cannot hold a search."""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

from search import catalog_understanding as cu
from search.catalog_search import CatalogSearchService
from search.tests.test_catalog_understanding import VOCABULARY


def _slow_model(calls: list[str], delay: float = 0.2):
    def call(query, vocabulary_id, timeout, previous=""):
        calls.append(query)
        time.sleep(delay)
        return json.dumps({"product_type": "Smartwatches", "max_price": 80, "search_text": "smartwatch"})
    return call


def test_understand_waits_for_a_prefetched_parse_instead_of_asking_again():
    calls: list[str] = []
    with patch.object(cu, "_call_model", side_effect=_slow_model(calls)):
        cu.prefetch("smartwatch under $80", VOCABULARY)
        parsed = cu.understand("smartwatch under $80", VOCABULARY)
    assert calls == ["smartwatch under $80"]
    assert parsed.sub_category == "Smartwatches" and parsed.max_price == 80


def test_a_different_carried_search_is_a_different_request():
    calls: list[str] = []
    base = cu.parse_rules("Sony headphones", VOCABULARY)
    with patch.object(cu, "_call_model", side_effect=_slow_model(calls, delay=0.05)):
        cu.prefetch("smartwatch under $80", VOCABULARY)
        cu.understand("smartwatch under $80", VOCABULARY, base=base)
    assert len(calls) == 2


def test_only_a_first_catalog_search_reads_the_raw_words(monkeypatch):
    from agent import orchestrator
    from agent.intent_router import IntentDecision
    from agent.session import AgentSession

    monkeypatch.setattr(orchestrator, "PROFILE", SimpleNamespace(search_backend="catalog"))
    recommend = IntentDecision("recommend", "cocktail dress for a wedding", "high", "")
    session = AgentSession()
    assert orchestrator._first_catalog_search(recommend, session, {})
    assert not orchestrator._first_catalog_search(recommend, session, {"history_search": {"query": "airpods"}})
    assert not orchestrator._first_catalog_search(IntentDecision("refine", "x", "high", ""), session, {})
    session.remember_search({"original_query": "smartwatches", "sub_category": "Smartwatches"}, [])
    assert not orchestrator._first_catalog_search(recommend, session, {})


def test_rerank_over_budget_keeps_the_fused_order_without_waiting(monkeypatch):
    monkeypatch.setenv("RERANK_BUDGET_MS", "100")
    monkeypatch.setenv("USE_RERANK", "1")
    released = threading.Event()

    class SlowReranker:
        def rerank(self, text, documents):
            released.wait(2)
            return []

    service = SimpleNamespace(
        _rows=[{"title": "Watch", "description": "A watch"}], _position={"p1": 0}, _reranker=SlowReranker(),
    )
    started = time.perf_counter()
    scores = CatalogSearchService._rerank_scores(service, "smartwatch", ["p1"])
    released.set()
    assert scores == {}
    assert time.perf_counter() - started < 1.0


def test_warming_waits_for_rerank_past_the_budget(monkeypatch):
    from rag.retriever import RetrievedChunk
    from rag.reranker import RerankedChunk
    from search.catalog_search import without_rerank_budget

    monkeypatch.setenv("RERANK_BUDGET_MS", "50")
    monkeypatch.setenv("USE_RERANK", "1")

    class SlowReranker:
        def rerank(self, text, documents):
            time.sleep(0.3)
            return [RerankedChunk(chunk=RetrievedChunk("p1", "x", {}, None), rerank_score=0.9)]

    service = SimpleNamespace(_rows=[{"title": "Watch", "description": "A watch"}], _position={"p1": 0}, _reranker=SlowReranker())
    with without_rerank_budget():
        assert CatalogSearchService._rerank_scores(service, "smartwatch", ["p1"]) == {"p1": 0.9}
