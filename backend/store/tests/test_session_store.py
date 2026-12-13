from __future__ import annotations

"""SqliteSessionStore 持久化测试（用临时 DB，不触网）。"""

import sqlite3

import pytest

from agent.session import AgentSession
from store.session_store import SessionConflict, SqliteSessionStore


@pytest.fixture
def store(tmp_path):
    # The agent_sessions table is created lazily, so an empty database file is sufficient.
    db = tmp_path / "test.sqlite3"
    sqlite3.connect(db).close()
    return SqliteSessionStore(db_path=db)


def test_save_and_reload_history(store, tmp_path):
    sess = store.get_or_create("s1")
    sess.add_user("买手机")
    sess.add_assistant("推荐几款")
    store.save(sess)

    # A new store instance simulates a backend restart.
    reloaded_store = SqliteSessionStore(db_path=store.db_path)
    loaded = reloaded_store.get_or_create("s1")
    assert [(m.role, m.content) for m in loaded.history] == [
        ("user", "买手机"),
        ("assistant", "推荐几款"),
    ]


def test_working_memory_persists(store):
    sess = store.get_or_create("s2")
    sess.task.show("search", [{"product_id": "p1", "title": "A"}])
    sess.task.ask("cart_sku", {"product_id": "p1", "title": "A", "quantity": 1})
    store.save(sess)

    loaded = SqliteSessionStore(db_path=store.db_path).get_or_create("s2")
    assert loaded.recall_hits() == [{"product_id": "p1", "title": "A"}]
    assert loaded.task.pending_data("cart_sku")["product_id"] == "p1"


def test_get_or_create_new_session_is_empty(store):
    sess = store.get_or_create("brand_new")
    assert sess.history == []
    assert sess.working_memory == {}


def test_reset_removes_session(store):
    sess = store.get_or_create("s3")
    sess.add_user("hi")
    store.save(sess)
    store.reset("s3")
    # Reading after reset should return an empty session.
    loaded = SqliteSessionStore(db_path=store.db_path).get_or_create("s3")
    assert loaded.history == []


def test_nonserializable_memory_preserves_last_good_snapshot(store):
    sess = store.get_or_create("s4")
    sess.task.ask("cart_sku", {"product_id": "p1"})
    store.save(sess)
    sess.working_memory["bad"] = object()
    with pytest.raises(TypeError):
        store.save(sess)
    loaded = store.get_or_create("s4")
    assert loaded.task.pending_data("cart_sku") == {"product_id": "p1"}
    assert loaded.revision == 1


def test_stale_snapshot_cannot_overwrite_commit_or_reset(store):
    first = store.get_or_create("s")
    other = SqliteSessionStore(store.db_path)
    stale = other.get_or_create("s")
    first.add_user("latest")
    store.save(first)
    with pytest.raises(SessionConflict):
        other.save(stale)
    assert store.get_or_create("s").history[0].content == "latest"
    other.reset("s")
    with pytest.raises(SessionConflict):
        store.save(first)
    assert store.get_or_create("s").history == []


def test_migration_preserves_old_history_and_is_repeatable(tmp_path):
    db = tmp_path / "prior.sqlite3"
    with sqlite3.connect(db) as conn:
        conn.executescript("""
            CREATE TABLE agent_sessions(session_id TEXT PRIMARY KEY, history_json TEXT NOT NULL,
                memory_json TEXT NOT NULL, updated_at TEXT NOT NULL DEFAULT (datetime('now')));
            INSERT INTO agent_sessions(session_id,history_json,memory_json)
                VALUES ('s', '[{"role":"user","content":"hello"}]', '{"session_summary":"earlier"}');
        """)
    store = SqliteSessionStore(db)
    session = store.get_or_create("s")
    assert session.revision == 0 and session.history[0].content == "hello"
    store.save(session, turn_id="t")
    restored = SqliteSessionStore(db).get_or_create("s")
    assert restored.revision == 1 and restored.working_memory["session_summary"] == "earlier"
