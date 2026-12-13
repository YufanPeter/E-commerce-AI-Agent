"""FastAPI endpoint tests covering happy paths and edge cases for `/chat` and `/chat/stream`.

Uses TestClient and a mock agent to avoid real LLM calls.
"""

from __future__ import annotations

from typing import Iterator
from unittest.mock import patch

import sqlite3
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    # Import lazily because api.main imports the agent at module load time, while conftest or
    # another test may already have mocked the client.
    from api import main as api_main

    # Reset the agent singleton so mocks cannot leak from a previous test.
    api_main._agent = None
    return TestClient(api_main.app), api_main


class _FakeAgent:
    """Controllable fake agent that returns structured events."""

    def __init__(self, events=None, response=None):
        self._events = events or []
        self._response = response

    def handle_turn(self, query, session):
        from agent.intent_router import IntentDecision
        from agent.tools.base import ToolResult
        from agent.orchestrator import AgentResponse
        if self._response is not None:
            return self._response
        return AgentResponse(
            decision=IntentDecision(tool="recommend", rewritten_query=query, confidence="high", reasoning="ok"),
            tool_result=ToolResult(tool_name="recommend", payload={"hits": []}),
            narrative=f"对 {query} 的回答",
            trace={"timings": {"router_ms": 1, "tool_ms": 1, "composer_ms": 1}},
        )

    def handle_turn_stream(self, query, session) -> Iterator[dict]:
        if self._events:
            yield from self._events
            return
        yield {"type": "meta", "data": {"decision": {"tool": "recommend", "rewritten_query": query, "confidence": "high", "reasoning": ""}, "trace": {"timings": {}}}}
        yield {"type": "tool_result", "data": {"tool_name": "recommend", "payload": {"hits": []}}}
        yield {"type": "token", "data": "hi "}
        yield {"type": "token", "data": query}
        yield {"type": "done", "data": {"timings": {"router_ms": 1, "tool_ms": 1, "composer_ms": 1}, "narrative": f"hi {query}"}}

    def handle_image_turn_stream(self, image, session, hint_text="") -> Iterator[dict]:
        # Record the received image so tests can verify visual-search routing.
        self.received_image = image
        self.received_hint = hint_text
        yield {"type": "meta", "data": {"decision": {"tool": "recommend", "rewritten_query": "视觉query", "confidence": "high", "reasoning": "image"}, "trace": {"timings": {}, "extracted_query": "视觉query"}}}
        yield {"type": "tool_result", "data": {"tool_name": "recommend", "payload": {"products": [{"product_id": "p_clothes_001"}], "summary": {"source": "visual_search"}}}}
        yield {"type": "token", "data": "根据图片找到相似商品"}
        yield {"type": "done", "data": {"timings": {}, "narrative": "根据图片找到相似商品"}}


class TestHealthz:
    def test_ok(self, client):
        c, _ = client
        r = c.get("/health")
        assert r.status_code == 200
        assert r.json() == {"status": "ok"}

    def test_warmup_status_shape(self, client):
        c, _ = client
        r = c.get("/warmup")
        assert r.status_code == 200
        body = r.json()
        assert "status" in body
        assert "message" in body


class TestChatBlocking:
    def test_happy_path(self, client):
        c, m = client
        m._agent = _FakeAgent()
        r = c.post("/chat", json={"query": "推荐精华"})
        assert r.status_code == 200
        body = r.json()
        assert body["narrative"] == "对 推荐精华 的回答"
        assert body["decision"]["tool"] == "recommend"
        assert body["session_id"]

    def test_empty_query_rejected(self, client):
        c, m = client
        m._agent = _FakeAgent()
        r = c.post("/chat", json={"query": "   "})
        assert r.status_code == 400

    def test_session_persists_across_calls(self, client):
        c, m = client
        m._agent = _FakeAgent()
        r1 = c.post("/chat", json={"query": "first"})
        sid = r1.json()["session_id"]
        r2 = c.post("/chat", json={"query": "second", "session_id": sid})
        assert r2.json()["session_id"] == sid

    def test_chat_loads_user_preference_into_session(self, client, tmp_path):
        c, m = client
        from store.user_memory_store import UserMemoryStore, UserPreference

        db = tmp_path / "memory.sqlite3"
        sqlite3.connect(db).close()
        m._user_memory = UserMemoryStore(db_path=db)
        m._user_memory.put_preference(UserPreference(user_id="u1", brand_exclude=["Apple"]))

        class _CaptureAgent(_FakeAgent):
            def handle_turn(self, query, session):
                self.profile = session.user_profile
                return super().handle_turn(query, session)

        agent = _CaptureAgent()
        m._agent = agent

        r = c.post("/chat", json={"query": "推荐手机", "user_id": "u1"})

        assert r.status_code == 200
        assert agent.profile["brand_exclude"] == ["Apple"]

    def test_chat_auto_writes_memory_update_trace(self, client, tmp_path):
        c, m = client
        from store.user_memory_store import UserMemoryStore

        db = tmp_path / "memory.sqlite3"
        sqlite3.connect(db).close()
        m._user_memory = UserMemoryStore(db_path=db)
        m._agent = _FakeAgent()

        r = c.post("/chat", json={"query": "以后不要给我推荐苹果", "user_id": "u1"})

        assert r.status_code == 200
        assert m._user_memory.get_preference("u1").brand_exclude == ["Apple"]
        updates = r.json()["trace"]["memory_updates"]
        assert updates[0]["field"] == "brand_exclude"
        assert updates[0]["undo_token"].startswith("undo_")


class TestChatStream:
    def _parse_sse(self, raw: str) -> list[tuple[str, str]]:
        """Parse SSE permissively into `(event, data)` pairs."""
        out: list[tuple[str, str]] = []
        cur_event = "message"
        cur_data: list[str] = []
        for line in raw.splitlines():
            if line.startswith("event: "):
                cur_event = line[len("event: "):]
            elif line.startswith("data: "):
                cur_data.append(line[len("data: "):])
            elif line == "":
                if cur_data:
                    out.append((cur_event, "\n".join(cur_data)))
                cur_event = "message"
                cur_data = []
        if cur_data:
            out.append((cur_event, "\n".join(cur_data)))
        return out

    def test_stream_event_sequence(self, client):
        c, m = client
        m._agent = _FakeAgent()
        with c.stream("POST", "/chat/stream", json={"query": "hello"}) as r:
            assert r.status_code == 200
            assert r.headers["content-type"].startswith("text/event-stream")
            body = "".join(chunk for chunk in r.iter_text())
        events = self._parse_sse(body)
        types = [e for e, _ in events]
        assert types[0] == "session"
        assert "meta" in types
        assert "tool_result" in types
        assert "token" in types
        assert types[-1] == "done"

    def test_stream_pipeline_exception_emits_error_event(self, client):
        c, m = client

        class _BoomAgent:
            def handle_turn_stream(self, *a, **kw):
                yield {"type": "meta", "data": {}}
                raise RuntimeError("pipeline boom")

        m._agent = _BoomAgent()
        with c.stream("POST", "/chat/stream", json={"query": "x"}) as r:
            body = "".join(chunk for chunk in r.iter_text())
        events = self._parse_sse(body)
        # The stream should include session, metadata, and error events.
        types = [e for e, _ in events]
        assert "error" in types

    def test_stream_session_id_in_first_event(self, client):
        c, m = client
        m._agent = _FakeAgent()
        with c.stream("POST", "/chat/stream", json={"query": "x"}) as r:
            body = "".join(chunk for chunk in r.iter_text())
        events = self._parse_sse(body)
        assert events[0][0] == "session"
        import json as _json
        sid = _json.loads(events[0][1])["session_id"]
        assert sid

    def test_stream_emits_memory_update_before_done(self, client, tmp_path):
        c, m = client
        from store.user_memory_store import UserMemoryStore

        db = tmp_path / "memory.sqlite3"
        sqlite3.connect(db).close()
        m._user_memory = UserMemoryStore(db_path=db)
        m._agent = _FakeAgent()

        with c.stream(
            "POST",
            "/chat/stream",
            json={"query": "以后推荐轻一点的", "user_id": "u1"},
        ) as r:
            body = "".join(chunk for chunk in r.iter_text())

        events = self._parse_sse(body)
        types = [e for e, _ in events]
        assert "memory_update" in types
        assert types.index("memory_update") < types.index("done")
        assert m._user_memory.get_preference("u1").preference_keywords == ["轻量"]


class TestPreferences:
    def test_preferences_round_trip_and_undo(self, client, tmp_path):
        c, m = client
        from store.user_memory_store import PreferenceUpdate, UserMemoryStore

        db = tmp_path / "memory.sqlite3"
        sqlite3.connect(db).close()
        m._user_memory = UserMemoryStore(db_path=db)

        r = c.get("/preferences/u1")
        assert r.status_code == 200
        assert r.json()["user_id"] == "u1"
        assert r.json()["brand_exclude"] == []

        r = c.put(
            "/preferences/u1",
            json={
                "budget_min": 100,
                "budget_max": 500,
                "personalization_enabled": False,
                "price_tier": "balanced",
                "favorite_categories": ["数码电子"],
                "brand_include": ["Nike"],
                "brand_exclude": ["Apple"],
                "preference_keywords": ["通勤"],
                "style_tags": ["轻量"],
                "category_specific": {},
                "preference_note": "补充偏好",
                "notes": "旧备注",
            },
        )
        assert r.status_code == 200
        assert r.json()["brand_exclude"] == ["Apple"]
        assert r.json()["personalization_enabled"] is False
        assert r.json()["preference_keywords"] == ["通勤"]
        assert r.json()["preference_note"] == "补充偏好"

        event = m._user_memory.apply_update(
            "u1",
            PreferenceUpdate(field="preference_keywords", value="送礼", message="已记住：偏好送礼"),
        )
        assert event is not None
        undo = c.post("/preferences/u1/undo", json={"undo_token": event["undo_token"]})
        assert undo.status_code == 200
        assert undo.json()["preference"]["preference_keywords"] == ["通勤"]


class TestMemoryEndpoints:
    def _client(self, client, tmp_path):
        c, m = client
        from store.user_memory_store import UserMemoryStore

        db = tmp_path / "memory.sqlite3"
        sqlite3.connect(db).close()
        m._user_memory = UserMemoryStore(db_path=db)
        return c, m

    def test_tell_then_delete_then_undo(self, client, tmp_path):
        c, _ = self._client(client, tmp_path)

        told = c.post("/memory/u1/tell", json={"text": "我一直不买华为"}).json()
        assert told["view"]["count"] == 1
        item = told["view"]["groups"][0]["items"][0]
        assert item["label"] == "不买 华为"

        deleted = c.delete(f"/memory/u1/items/{item['id']}")
        assert deleted.status_code == 200
        assert deleted.json()["view"]["count"] == 0
        assert c.get("/preferences/u1").json()["brand_exclude"] == []

        undone = c.post("/memory/u1/undo", json={"undo_token": deleted.json()["undo_token"]})
        assert undone.json()["view"]["count"] == 1
        assert c.get("/preferences/u1").json()["brand_exclude"] == ["华为"]

    def test_sensitive_statement_needs_confirmation(self, client, tmp_path):
        c, _ = self._client(client, tmp_path)

        view = c.post("/memory/u1/tell", json={"text": "我对酒精过敏"}).json()["view"]
        assert view["count"] == 0
        suggestion = view["suggestions"][0]

        confirmed = c.post(f"/memory/u1/items/{suggestion['id']}/confirm")
        assert confirmed.status_code == 200
        assert c.get("/preferences/u1").json()["avoid_terms"] == ["酒精"]

    def test_reject_suggestion_and_unknown_item(self, client, tmp_path):
        c, _ = self._client(client, tmp_path)

        view = c.post("/memory/u1/tell", json={"text": "我对酒精过敏"}).json()["view"]
        rejected = c.post(f"/memory/u1/items/{view['suggestions'][0]['id']}/reject")
        assert rejected.json()["view"]["suggestions"] == []
        assert c.post("/memory/u1/items/nope/confirm").status_code == 404
        assert c.delete("/memory/u1/items/nope").status_code == 404

    def test_other_user_cannot_touch_item(self, client, tmp_path):
        c, _ = self._client(client, tmp_path)

        item = c.post("/memory/u1/tell", json={"text": "我一直不买华为"}).json()["view"]["groups"][0]["items"][0]
        assert c.delete(f"/memory/u2/items/{item['id']}").status_code == 404
        assert c.get("/memory/u1").json()["count"] == 1

    def test_settings_and_clear(self, client, tmp_path):
        c, _ = self._client(client, tmp_path)

        c.post("/memory/u1/tell", json={"text": "我是油皮"})
        off = c.put("/memory/u1/settings", json={"personalization_enabled": False}).json()
        assert off["personalization_enabled"] is False
        assert off["count"] == 1
        cleared = c.delete("/memory/u1").json()
        assert cleared["count"] == 0
        assert cleared["personalization_enabled"] is True

    def test_old_client_put_keeps_confirmed_avoid_terms(self, client, tmp_path):
        c, _ = self._client(client, tmp_path)

        view = c.post("/memory/u1/tell", json={"text": "我对酒精过敏"}).json()["view"]
        c.post(f"/memory/u1/items/{view['suggestions'][0]['id']}/confirm")
        c.put("/preferences/u1", json={"preference_keywords": ["通勤"]})
        assert c.get("/preferences/u1").json()["avoid_terms"] == ["酒精"]

    def test_chat_records_behaviour_events(self, client, tmp_path):
        c, m = self._client(client, tmp_path)
        m._agent = _FakeAgent()

        with patch.object(m.memory_service, "record_turn") as record:
            assert c.post("/chat", json={"query": "推荐手机", "user_id": "u1"}).status_code == 200
        args = record.call_args.args
        assert args[1] == "u1"
        assert args[4] == "推荐手机"


class TestCheckoutAndOrders:
    def _setup(self, client, tmp_path):
        c, m = client
        from store.cart_store import CartStore
        from store.order_store import OrderStore
        from store.user_memory_store import UserMemoryStore

        db = tmp_path / "shop.sqlite3"
        conn = sqlite3.connect(db)
        conn.executescript("""
            CREATE TABLE products (product_id TEXT PRIMARY KEY, title TEXT, brand TEXT, category TEXT, sub_category TEXT);
            CREATE TABLE product_skus (sku_id TEXT PRIMARY KEY, product_id TEXT, properties_json TEXT DEFAULT '{}', price REAL, stock_qty INTEGER DEFAULT 9, status TEXT DEFAULT 'active');
            CREATE TABLE cart_items (cart_item_id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT, product_id TEXT, sku_id TEXT, selected_options_json TEXT DEFAULT '{}', quantity INTEGER, unit_price REAL, selected INTEGER DEFAULT 1, UNIQUE(user_id, sku_id));
            INSERT INTO products VALUES ('p1', '洁面乳', '珊珂', '美妆护肤', '洁面');
            INSERT INTO product_skus (sku_id, product_id, price) VALUES ('s1', 'p1', 52);
        """)
        conn.commit()
        conn.close()
        m._user_memory = UserMemoryStore(db_path=db)
        store = CartStore(db)
        return c, m, store, db, OrderStore, CartStore

    def test_checkout_saves_order_and_records_event(self, client, tmp_path):
        c, m, store, db, OrderStore, CartStore = self._setup(client, tmp_path)
        line = store.add_product("p1", sku_id="s1", quantity=2)

        with patch.object(m, "CartStore", lambda: CartStore(db)), patch.object(m, "OrderStore", lambda: OrderStore(db)):
            r = c.post("/cart/checkout", json={"user_id": "u1", "cart_item_ids": [str(line.cart_item_id)]})
            orders = c.get("/orders/u1")

        assert r.status_code == 200
        assert r.json()["order"]["total"] == 104
        assert r.json()["cart"]["lines"] == []
        assert orders.json()["orders"][0]["lines"][0]["title"] == "洁面乳"
        assert m._user_memory.recent_events("u1")[0]["type"] == "checkout"

    def test_cart_api_idempotency_survives_reopened_store(self, client, tmp_path):
        c, m, store, db, OrderStore, CartStore = self._setup(client, tmp_path)
        with patch.object(m, "CartStore", lambda: CartStore(db)):
            headers = {"Idempotency-Key": "add-1"}
            add = {"action": "add", "productID": "p1"}
            for _ in range(2):
                assert c.post("/cart/mutate", json=add, headers=headers).json()["cart"]["item_count"] == 1
            assert c.post("/cart/mutate", json={**add, "quantity": 2}, headers=headers).status_code == 409
            headers = {"Idempotency-Key": "order-1"}
            first = c.post("/cart/checkout", json={"user_id": "u1"}, headers=headers)
            store.add_product("p1")
            retry = c.post("/cart/checkout", json={"user_id": "u1"}, headers=headers)
            assert first.json()["order"] == retry.json()["order"]
            assert retry.json()["cart"]["item_count"] == 1
            assert len(OrderStore(db).list_orders("u1")) == 1
            assert len(m._user_memory.recent_events("u1")) == 1

    def test_checkout_empty_cart_is_rejected(self, client, tmp_path):
        c, m, _, db, _, CartStore = self._setup(client, tmp_path)
        with patch.object(m, "CartStore", lambda: CartStore(db)):
            assert c.post("/cart/checkout", json={"user_id": "u1"}).status_code == 400


class TestCartReset:
    def test_reset_clears_cart(self, client):
        c, m = client
        with patch.object(m, "CartStore") as MockStore:
            MockStore.return_value.clear.return_value = 3
            r = c.post("/cart/reset")
        assert r.status_code == 200
        assert r.json() == {"status": "cleared", "removed": 3}
        MockStore.return_value.clear.assert_called_once_with()


class TestCompareEndpoint:
    def test_too_few_ids_rejected(self, client):
        c, _ = client
        r = c.post("/compare", json={"product_ids": ["p1"]})
        assert r.status_code == 400

    def test_happy_path_returns_comparison(self, client):
        c, _ = client

        fake = {
            "title": "对比：A vs B",
            "products": [{"product_id": "p1", "title": "A"}, {"product_id": "p2", "title": "B"}],
            "rows": [{"label": "价格", "values": ["¥1", "¥2"], "highlight": 0}],
            "recommendation": "选 A。",
        }

        class _D:  # 占位 detail，只要非 None 即可通过有效性校验
            pass

        with patch("store.product_store.ProductStore.get_product_detail", return_value=_D()), \
             patch("agent.comparison.build_comparison", return_value=fake):
            r = c.post("/compare", json={"product_ids": ["p1", "p2"], "focus": "续航"})
        assert r.status_code == 200
        body = r.json()
        assert body["title"] == "对比：A vs B"
        assert len(body["rows"]) == 1

    def test_fewer_than_two_valid_products(self, client):
        c, _ = client
        with patch("store.product_store.ProductStore.get_product_detail", return_value=None):
            r = c.post("/compare", json={"product_ids": ["x1", "x2"]})
        assert r.status_code == 404


class TestResolveImage:
    def _req(self, **kw):
        from api.main import ChatRequest
        return ChatRequest(query=kw.pop("query", ""), **kw)

    def test_no_image_returns_none(self):
        from api.main import _resolve_image
        assert _resolve_image(self._req()) is None

    def test_image_url_takes_priority(self):
        from api.main import _resolve_image
        req = self._req(image_url="https://x/y.jpg", image_base64="abc")
        assert _resolve_image(req) == "https://x/y.jpg"

    def test_raw_base64_gets_data_uri_prefix(self):
        from api.main import _resolve_image
        req = self._req(image_base64="/9j/abcd")
        assert _resolve_image(req) == "data:image/jpeg;base64,/9j/abcd"

    def test_data_uri_passthrough(self):
        from api.main import _resolve_image
        data_uri = "data:image/png;base64,iVBOR"
        req = self._req(image_base64=data_uri)
        assert _resolve_image(req) == data_uri


class TestVisualSearchStream:
    def _parse_sse(self, raw: str):
        out = []
        cur_event, cur_data = "message", []
        for line in raw.splitlines():
            if line.startswith("event: "):
                cur_event = line[len("event: "):]
            elif line.startswith("data: "):
                cur_data.append(line[len("data: "):])
            elif line == "":
                if cur_data:
                    out.append((cur_event, "\n".join(cur_data)))
                cur_event, cur_data = "message", []
        if cur_data:
            out.append((cur_event, "\n".join(cur_data)))
        return out

    def test_image_request_routes_to_visual_search(self, client):
        c, m = client
        agent = _FakeAgent()
        m._agent = agent
        with c.stream(
            "POST", "/chat/stream",
            json={"query": "", "image_base64": "/9j/zzz"},
        ) as r:
            assert r.status_code == 200
            body = "".join(chunk for chunk in r.iter_text())
        # Visual-search routing should run and add a data-URI prefix to Base64 input.
        assert agent.received_image == "data:image/jpeg;base64,/9j/zzz"
        events = self._parse_sse(body)
        types = [e for e, _ in events]
        assert types[0] == "session"
        assert "tool_result" in types
        assert types[-1] == "done"

    def test_text_request_does_not_route_to_visual(self, client):
        c, m = client
        agent = _FakeAgent()
        m._agent = agent
        with c.stream("POST", "/chat/stream", json={"query": "推荐耳机"}) as r:
            body = "".join(chunk for chunk in r.iter_text())
        # Plain text must not trigger visual search.
        assert not hasattr(agent, "received_image")


class TestGetCart:
    def test_returns_snapshot_shape(self, client):
        c, m = client

        class _Line:
            quantity = 2

            @property
            def subtotal(self):
                return 100.0

            def to_dict(self):
                return {"product_id": "p1", "quantity": 2, "subtotal": 100.0}

        with patch("api.main.CartStore") as MockStore:
            MockStore.return_value.list_items.return_value = [_Line()]
            r = c.get("/cart")
        assert r.status_code == 200
        body = r.json()
        assert body["cart"]["item_count"] == 2
        assert body["cart"]["total"] == 100.0
        assert body["cart"]["lines"][0]["product_id"] == "p1"


class TestCartMutate:
    def test_remove_deletes_line_and_returns_snapshot(self, client):
        c, _ = client

        with patch("api.main.CartStore") as MockStore:
            store = MockStore.return_value
            store.execute_once.side_effect = lambda *args: args[-1](store)
            store.remove_item.return_value = True
            store.list_items.return_value = []
            r = c.post("/cart/mutate", json={"action": "remove", "cartItemID": "12"})

        assert r.status_code == 200
        assert r.json()["cart"]["lines"] == []
        store.remove_item.assert_called_once_with(12)

    def test_remove_missing_line_returns_404(self, client):
        c, _ = client

        with patch("api.main.CartStore") as MockStore:
            MockStore.return_value.execute_once.side_effect = lambda *args: args[-1](MockStore.return_value)
            MockStore.return_value.remove_item.return_value = False
            r = c.post("/cart/mutate", json={"action": "remove", "cartItemID": "12"})

        assert r.status_code == 404


class TestTitleEndpoint:
    def test_empty_user_text_rejected(self, client):
        c, _ = client
        r = c.post("/title", json={"user_text": "  "})
        assert r.status_code == 400

    def test_llm_failure_falls_back_to_truncation(self, client):
        c, _ = client
        # Make get_client fail and verify fallback to the excerpt-based title.
        with patch("llm.client.get_client", side_effect=RuntimeError("boom")):
            r = c.post("/title", json={"user_text": "推荐一款适合油皮的洗面奶啊啊啊啊啊啊啊"})
        assert r.status_code == 200
        title = r.json()["title"]
        assert title  # 非空
        assert len(title) <= 12

    def test_happy_path_uses_llm_title(self, client):
        c, _ = client

        class _Msg:
            content = "油皮洗面奶"

        class _Resp:
            choices = [type("C", (), {"message": _Msg()})()]

        class _FakeClient:
            def __init__(self):
                self.chat = type("Chat", (), {"completions": self})()

            def create(self, **kw):
                return _Resp()

        with patch("llm.client.get_client", return_value=_FakeClient()), \
             patch("llm.client.get_model_id", return_value="m"):
            r = c.post("/title", json={"user_text": "推荐油皮洗面奶", "assistant_text": "给你推荐几款"})
        assert r.status_code == 200
        assert r.json()["title"] == "油皮洗面奶"



def test_feedback_validates_rating(client):
    test_client, api_main = client
    saved = {}
    with patch.object(api_main, "_feedback") as store:
        store.save.side_effect = lambda **kw: saved.update(kw)
        ok = test_client.post("/feedback", json={"message_id": "m1", "rating": "down", "query": "问", "answer": "答"})
        bad = test_client.post("/feedback", json={"message_id": "m1", "rating": "meh"})
    assert ok.status_code == 200
    assert saved["rating"] == "down" and saved["query"] == "问"
    assert bad.status_code == 400


def test_home_skips_interests_without_products(client):
    test_client, api_main = client
    recent = {"returning": True, "interests": [
        {"label": "防晒", "sub_category": "防晒", "category": "美妆护肤", "product_id": None},
        {"label": "已下架", "sub_category": "已下架", "category": None, "product_id": None},
    ]}
    with patch.object(api_main.memory_service, "recent_interests", return_value=recent):
        response = test_client.get("/home/u1")
    body = response.json()
    assert body["returning"] is True
    assert [e["title"] for e in body["entries"]] == ["接着看防晒"]
    assert body["entries"][0]["query"] == "推荐防晒"
    assert "/images/" in body["entries"][0]["image_url"]


@pytest.mark.parametrize("brand,expected", [
    ("Apple 苹果", "Apple精华"),
    ("The Ordinary", "The Ordinary 精华"),
    ("Nike", "Nike 精华"),
    ("华为", "华为精华"),
])
def test_hot_search_term_keeps_brand_readable(brand, expected):
    from api.main import _hot_search_term
    assert _hot_search_term(brand, "精华") == expected
