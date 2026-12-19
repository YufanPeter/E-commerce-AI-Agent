"""Cross-transport invariants, using real SQLite and a deterministic agent."""
from concurrent.futures import ThreadPoolExecutor
import sqlite3
from threading import Barrier, Event

from fastapi.testclient import TestClient
import pytest

from api import main
from api.tests.test_api import _FakeAgent
from api.turns import SessionTurnGate
from store.session_store import SessionConflict, SqliteSessionStore


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    store = SqliteSessionStore(tmp_path / "test.sqlite3")
    gate = SessionTurnGate(wait_seconds=0.02, save_grace_seconds=0.02)
    monkeypatch.setattr(main, "_sessions", store)
    monkeypatch.setattr(main, "_turn_gate", gate)
    monkeypatch.setattr(main, "_get_agent", _FakeAgent)
    return store, gate, TestClient(main.app)


def test_two_waiters_recheck_ownership_after_waking():
    gate = SessionTurnGate(wait_seconds=2)
    first = gate.begin("s")
    both_waiting = Barrier(3)
    wait = first.finished.wait

    def synchronized_wait(timeout):
        both_waiting.wait(timeout=2)
        return wait(timeout)

    first.finished.wait = synchronized_wait
    release = Event()
    acquired = Event()
    owners = []

    def run():
        lease = gate.begin("s")
        owners.append(lease)
        acquired.set()
        assert gate.claim_save(lease)
        assert release.wait(3)
        gate.finish("s", lease)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run) for _ in range(2)]
        both_waiting.wait(timeout=2)
        gate.finish("s", first)
        assert acquired.wait(2)
        assert gate._active["s"] is owners[0]
        release.set()
        for future in futures:
            future.result()
    assert len(owners) == 2 and not gate._active
    assert not gate.claim_save(owners[0])


def test_shared_commit_order_and_journal(runtime, monkeypatch):
    store, gate, client = runtime
    params = {"session_id": "s", "query": "hello"}
    response = client.post("/chat", json=params)
    assert response.json()["trace"]["revision"] == 1
    save = store.save
    order = []

    def record_save(*args, **kwargs):
        save(*args, **kwargs)
        order.append("saved")

    def record_delivery(payload):
        if payload.startswith("event: done"):
            order.append("done")

    monkeypatch.setattr(store, "save", record_save)
    close = main._close_when_finished

    async def observe(generator):
        async for payload in close(generator):
            record_delivery(payload)
            yield payload

    monkeypatch.setattr(main, "_close_when_finished", observe)
    response = client.post("/chat/stream", json=params)
    assert '"revision": 2' in response.text and order == ["saved", "done"]
    with sqlite3.connect(store.db_path) as db:
        assert db.execute("SELECT revision, status, tool FROM agent_turns ORDER BY revision").fetchall() == [
            (1, "completed", "recommend"), (2, "completed", "recommend")
        ]
    assert not gate._active


def test_save_failure_is_never_reported_as_done(runtime, monkeypatch):
    store, gate, client = runtime

    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("unavailable")

    monkeypatch.setattr(store, "save", fail)
    response = client.post("/chat/stream", json={"session_id": "s", "query": "hello"})
    assert "event: done" not in response.text and "event: error" in response.text
    assert not gate._active and store.get_or_create("s").revision == 0


def test_superseded_turn_cannot_start_a_write_and_reset_invalidates_it(runtime):
    store, gate, client = runtime
    with gate.open(store, "s", "first") as turn:
        assert client.post("/sessions/s/reset").status_code == 200
        with pytest.raises(SessionConflict):
            turn.session.protect_write()
        with pytest.raises(SessionConflict):
            turn.commit("completed")
    assert not gate._active
    assert not store.get_or_create("s").history


def test_sync_and_reset_cannot_replace_cart_commit(runtime):
    store, gate, client = runtime
    with gate.open(store, "s", "checkout") as turn:
        turn.protect()
        assert client.post("/chat", json={"session_id": "s", "query": "next"}).status_code == 409
        assert client.post("/sessions/s/reset").status_code == 409
        turn.commit("completed")
    assert client.post("/sessions/s/reset").status_code == 200


@pytest.mark.parametrize("shown", [[], ["b", "a"]])
def test_display_confirmation_reconciles_buffered_search(runtime, monkeypatch, shown):
    import json

    store, gate, client = runtime
    session = store.get_or_create("s")
    session.task.show("search", [{"product_id": "old"}])
    session.task.constraints = {"max_price": 20}
    session.task.seen_product_ids = ["old"]
    store.save(session)

    class BufferedAgent:
        def handle_turn_stream(self, query, session):
            session.add_user(query)
            session.task.show("search", [{"product_id": p} for p in "abc"])
            session.task.constraints = {"max_price": 50}
            session.task.seen_product_ids.extend("abc")
            session.task.focus_product_id = "c"
            session.add_assistant(json.dumps({"items": [{"productId": p} for p in "abc"]}))
            yield {"type": "tool_result", "data": {"tool_name": "recommend", "payload": {}}}
            yield {"type": "done", "data": {}}

    monkeypatch.setattr(main, "_get_agent", BufferedAgent)
    stream = client.post("/chat/stream", json={"session_id": "s", "query": "new", "confirm_display": True})
    meta = json.loads(stream.text.splitlines()[1].removeprefix("data: "))
    assert meta["display_ack"]
    ack = {"session_id": "s", "turn_id": meta["turn_id"], "product_ids": shown}
    for invalid in [["other"], ["a", "a"]]:
        assert client.post("/chat/display", json={**ack, "product_ids": invalid}).status_code == 422
    assert not client.post("/chat/display", json={**ack, "turn_id": "stale"}).json()["applied"]
    assert client.post("/chat/display", json=ack).json() == {"applied": True, "revision": 3}
    assert client.post("/chat/display", json=ack).json() == {"applied": False, "revision": 3}
    saved = store.get_or_create("s")
    assert [p["product_id"] for p in saved.recall_hits()] == (shown or ["old"])
    assert saved.task.constraints == {"max_price": 50 if shown else 20}
    assert set(saved.task.seen_product_ids) == {"old", *shown}
    assert saved.task.focus_product_id is None
    assert saved.pending_display is None and not gate._active
    if shown:
        assert [i["productId"] for i in json.loads(saved.history[-1].content)["items"]] == shown
    else:
        assert "productId" not in saved.history[-1].content


def test_late_display_confirmation_cannot_take_over_live_request(runtime):
    store, gate, client = runtime
    with gate.open(store, "s", "new query") as turn:
        response = client.post("/chat/display", json={"session_id": "s", "turn_id": "old", "product_ids": []})
        assert response.status_code == 409
        assert not turn.lease.abandoned
        turn.commit("completed")
