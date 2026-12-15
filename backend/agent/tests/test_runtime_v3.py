"""Crash/reopen at real SQLite boundaries, with deterministic catalog and model fixtures."""

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from agent.intent_router import IntentDecision, english_args
from agent.orchestrator import Agent
from agent.tests import test_runtime_v2 as v2
from agent.tests import test_shopping_task as carts
from agent.tests.test_runtime_v2 import QUERY, detail
from api import main
from api.turns import SessionTurnGate
from store.checkpoints import Journal
from store.session_store import SqliteSessionStore

shopping = v2.shopping
store = carts.store
tool = carts.tool
english_rules = carts.english_rules

BODY = {"session_id": "recover", "query": QUERY}
KEY = {"Idempotency-Key": "first"}


def reopen(path, monkeypatch, agent):
    monkeypatch.setattr(main, "_sessions", SqliteSessionStore(path))
    monkeypatch.setattr(main, "_turn_gate", SessionTurnGate())
    monkeypatch.setattr(main, "_get_agent", lambda: agent)
    return TestClient(main.app)


class Crash(BaseException):
    pass


@pytest.mark.parametrize("point", ["d0", "replan", "pick"])
@pytest.mark.parametrize("resume", [True, False])
def test_crash_restart(tmp_path, monkeypatch, shopping, point, resume):
    agent, calls, patch, _, _ = shopping
    db = tmp_path / "test.sqlite3"
    reopen(db, monkeypatch, agent)
    save = Journal.save

    def crash_after_save(self, state, node=None):
        save(self, state, node)
        if node == point or (point == "replan" and node is None and state.version == 2):
            raise Crash

    with monkeypatch.context() as fault:
        fault.setattr(Journal, "save", crash_after_save)
        with pytest.raises(Crash):
            main.chat(main.ChatRequest(**BODY), "first")
    with main._sessions._connect() as conn:
        task = conn.execute("SELECT task FROM runtime_active").fetchone()[0]
    client = reopen(db, monkeypatch, Agent(tools=agent._tools))
    monkeypatch.setattr("agent.orchestrator.route", Mock(side_effect=AssertionError))
    retry = client.post(
        "/chat",
        json={**BODY, "query": "继续刚才的任务"} if resume else BODY,
        headers={"Idempotency-Key": "resume"} if resume else KEY,
    ).json()
    r = retry["trace"]["runtime"]
    assert r["task_id"] == task and r["resumed"] and "d0" in r["reused_nodes"]
    assert calls["键盘"] == 1 and patch.call_count == 1
    assert (
        r["plan_version"] == 2
        and retry["tool_result"]["payload"]["bundle"]["total_minor"] == 9600
    )
    if point == "pick":
        assert len(r["reused_nodes"]) == 6
    with main._sessions._connect() as conn:
        assert conn.execute("select count(*) from runtime_nodes").fetchone()[0] == 0
    replay = client.post("/chat/stream", json=BODY, headers=KEY).text
    assert replay.count("event: tool_result") == 1 and '"replayed": true' in replay
    assert main._sessions.get_or_create("recover").revision == 1


def test_changed_offer_invalidates_dependents(tmp_path, monkeypatch, shopping):
    agent, calls, _, catalog, _ = shopping
    db = tmp_path / "test.sqlite3"
    reopen(db, monkeypatch, agent)
    with monkeypatch.context() as fault:
        fault.setattr(main._sessions, "save", Mock(side_effect=Crash))
        with pytest.raises(Crash):
            main.chat(main.ChatRequest(**BODY), "first")
    catalog["便宜鼠标"] = detail("c", "鼠标", 26)
    result = reopen(db, monkeypatch, agent).post("/chat", json=BODY, headers=KEY).json()
    assert result["tool_result"]["payload"]["bundle"]["total_minor"] == 9800
    assert set(result["trace"]["runtime"]["reused_nodes"]) == {"s0", "d0", "s1"}
    assert calls["便宜鼠标"] == 1


def test_interrupted_sse_and_explicit_continue(tmp_path, monkeypatch, shopping):
    from asyncio import run

    from starlette.requests import Request

    agent = shopping[0]
    db = tmp_path / "test.sqlite3"
    reopen(db, monkeypatch, agent)

    async def disconnect():
        request = Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/chat/stream",
                "headers": [],
                "scheme": "http",
                "server": ("localhost", 80),
                "query_string": b"",
            }
        )
        response = main.chat_stream(main.ChatRequest(**BODY), request, "k")
        async for event in response.body_iterator:
            if "event: tool_result" in event:
                break
        await response.body_iterator.aclose()

    run(disconnect())
    result = (
        reopen(db, monkeypatch, agent)
        .post("/chat", json={**BODY, "query": "continue"})
        .json()
    )
    assert len(result["trace"]["runtime"]["reused_nodes"]) == 6


def test_conflicts_and_reset(tmp_path, monkeypatch, shopping):
    client = reopen(tmp_path / "store.db", monkeypatch, shopping[0])
    assert client.post("/chat", headers=KEY, json=BODY).status_code == 200
    assert (
        client.post("/chat", headers=KEY, json={**BODY, "query": "other"}).status_code
        == 409
    )
    main._sessions.reset("recover")
    assert client.post("/chat", headers=KEY, json=BODY).status_code == 409


def cart_client(store, tool, monkeypatch):
    agent = Agent()
    agent._tools["cart"] = tool
    monkeypatch.setattr(
        "agent.orchestrator.route",
        lambda q, s: IntentDecision(
            "cart",
            q,
            "high",
            "",
            english_args({"cart_action": "add", "positions": [1], "quantity": 1}),
        ),
    )
    client = reopen(store.db_path, monkeypatch, agent)
    session = main._sessions.get_or_create("recover")
    session.remember_search({}, [{"product_id": "mug", "title": "Ceramic Mug"}])
    main._sessions.save(session)
    return client, agent


def test_cart_crash_between_transactions(monkeypatch, store, tool, english_rules):
    client, agent = cart_client(store, tool, monkeypatch)
    body = {**BODY, "query": "add the first one"}
    with monkeypatch.context() as fault:
        fault.setattr(main._sessions, "save", Mock(side_effect=Crash))
        with pytest.raises(Crash):
            main.chat(main.ChatRequest(**body), "first")
    assert store.list_items()[0].quantity == 1
    client = reopen(store.db_path, monkeypatch, agent)
    replay = client.post("/chat", json=body, headers=KEY).json()
    assert replay["tool_result"]["payload"]["replayed"]
    assert store.list_items()[0].quantity == 1
    assert client.post("/chat", json=body, headers=KEY).json()["trace"]["replayed"]
    assert (
        client.post(
            "/chat", json=body, headers={"Idempotency-Key": "second"}
        ).status_code
        == 200
    )
    assert store.list_items()[0].quantity == 2


def test_concurrent_duplicate(monkeypatch, store, tool, english_rules):
    client, _ = cart_client(store, tool, monkeypatch)

    def send(_):
        return client.post(
            "/chat", json={**BODY, "query": "add the first one"}, headers=KEY
        ).json()

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(send, range(2)))
    assert sum(bool(x["trace"].get("replayed")) for x in results) == 1
    assert store.list_items()[0].quantity == 1


def test_fresh_interpreter_recovers_after_hard_exit(tmp_path):
    """The child exits without Python cleanup. A new interpreter cannot use RAM state."""
    import subprocess
    import sys
    from pathlib import Path

    code = """
import os, sys, pytest
from agent.tests.test_runtime_v3 import reopen, BODY, KEY, shopping
from store.checkpoints import Journal
from api import main
from runtime import llm_planner
mp = pytest.MonkeyPatch()
agent, calls, patch, catalog, plan = shopping.__wrapped__(mp)
client = reopen(sys.argv[1],mp,agent)
if sys.argv[2]=='crash':
    save=Journal.save
    def checkpoint(self,state,node=None):
        save(self,state,node)
        if state.version==2 and node is None:
            os._exit(42)
    Journal.save=checkpoint
else:
    llm_planner.ask.side_effect=AssertionError('must not replan')
result=client.post('/chat',json=BODY,headers=KEY).json()
assert result['trace']['runtime']['resumed']
assert calls=={'便宜鼠标':1}, calls
assert result['tool_result']['payload']['bundle']['total_minor']==9600
"""
    for mode, expected in [("crash", 42), ("restart", 0)]:
        process = subprocess.run(
            [sys.executable, "-c", code, str(tmp_path / "restart.db"), mode],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert process.returncode == expected, process.stderr


def test_new_request_invalidates_interrupted_task(tmp_path, monkeypatch, shopping):
    from api.tests.test_api import _FakeAgent

    client = reopen(tmp_path / "store.db", monkeypatch, shopping[0])
    with monkeypatch.context() as fault:
        fault.setattr(main._sessions, "save", Mock(side_effect=Crash))
        with pytest.raises(Crash):
            main.chat(main.ChatRequest(**BODY), "first")
    monkeypatch.setattr(main, "_get_agent", _FakeAgent)
    assert (
        client.post("/chat", json={**BODY, "query": "new question"}).status_code == 200
    )
    assert client.post("/chat", json=BODY, headers=KEY).status_code == 409
    with main._sessions._connect() as conn:
        assert not conn.execute("SELECT 1 FROM runtime_nodes").fetchone()


def test_reset_fences_late_writer(tmp_path, monkeypatch, shopping):
    from store.session_store import SessionConflict

    reopen(tmp_path / "db", monkeypatch, shopping[0])
    with main._turn_gate.open(main._sessions, "recover", QUERY) as turn:
        journal = Journal(turn, main.ChatRequest(**BODY), "first")
        main._sessions.reset("recover")
        with pytest.raises(SessionConflict):
            journal.start(IntentDecision("recommend", QUERY, "high", ""), shopping[-1])


def test_timeout_can_continue_without_request_key(tmp_path, monkeypatch, shopping):
    agent, calls, _, _, _ = shopping
    client = reopen(tmp_path / "db", monkeypatch, agent)
    original = agent._tools["compare"].load_details

    def unavailable(ids):
        if "a" in ids:
            raise TimeoutError
        return original(ids)

    with monkeypatch.context() as fault:
        fault.setattr(agent._tools["compare"], "load_details", unavailable)
        first = client.post("/chat", json=BODY).json()
        assert first["trace"]["runtime"]["status"] == "timeout"
    result = client.post("/chat", json={**BODY, "query": "继续"}).json()
    assert result["trace"]["runtime"]["status"] == "completed"
    from eval.runtime_v4 import summarize

    previous, resumed = first["trace"]["v4"], result["trace"]["v4"]
    assert resumed["task_id"] == previous["task_id"]
    assert resumed["attempt_id"] != previous["attempt_id"]
    assert resumed["reused_nodes"] > 0
    metrics = summarize([first, result])
    assert metrics["completion_rate"] == 0.5
    assert metrics["resume_completion_rate"] == 1
    assert calls["键盘"] == 1 and calls["鼠标"] == 1


def test_first_request_without_session_is_replayable(tmp_path, monkeypatch, shopping):
    client = reopen(tmp_path / "db", monkeypatch, shopping[0])
    body = {"query": QUERY}
    first = client.post("/chat", json=body, headers=KEY).json()
    other = client.post("/chat", json=body, headers=KEY).json()
    assert other["session_id"] == first["session_id"]
    assert other["trace"]["replayed"]


@pytest.mark.parametrize("limit", ["node", "call"])
@pytest.mark.parametrize("continue_message", [False, True])
def test_budget_exhaustion_keeps_progress(tmp_path, monkeypatch, shopping, limit, continue_message):
    from runtime.budget import current

    agent, calls, revise, *_ = shopping
    path = tmp_path / "budget.sqlite3"
    client = reopen(path, monkeypatch, agent)
    with monkeypatch.context() as limited:
        if limit == "node":
            limited.setenv("CARTPILOT_RUNTIME_NODES", "2")
        else:
            # Exercise the actual per-attempt counter without contacting a provider.
            limited.setenv("CARTPILOT_RUNTIME_CALLS", "1")

            def consume_calls(*args):
                current().reserve("call")
                current().reserve("call")

            limited.setattr(revise, "side_effect", consume_calls)
        first = client.post("/chat", json=BODY, headers=KEY).json()
    before = first["trace"]["runtime"]
    assert before["status"] == limit + "_budget"
    assert "继续" in first["narrative"]
    client = reopen(path, monkeypatch, agent)
    if continue_message:
        result = client.post("/chat", json={**BODY, "query": "继续"}).json()
    else:
        result = client.post("/chat", json=BODY, headers=KEY).json()
    after = result["trace"]["runtime"]
    assert after["status"] == "completed"
    assert after["task_id"] == before["task_id"]
    assert {"s0", "s1"} <= set(after["reused_nodes"])
    assert calls["键盘"] == calls["鼠标"] == 1
    replay = client.post("/chat", json=BODY, headers=KEY).json()
    assert replay["trace"]["replayed"]
    assert replay["trace"]["runtime"]["status"] == "completed"
