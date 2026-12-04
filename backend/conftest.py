"""测试全局夹具：隔离进程内 LLM 缓存，并关闭后台预取（预取会绕过 mock 真打 LLM）。

The demo database also stores sessions, carts and memory, and the API builds its stores
when it is imported. Before any test module is imported, the app is pointed at a copy of
that database in a temporary directory, so tests read the same catalog but never write to
the developer's own data.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile

import pytest

_SOURCE_DB = Path(os.environ.get("CARTPILOT_DEMO_DB") or Path(__file__).resolve().parent / "storage" / "ecommerce_agent.sqlite3")
_TEST_STORAGE = Path(tempfile.mkdtemp(prefix="cartpilot-tests-"))
os.environ["CARTPILOT_DEMO_DB"] = str(_TEST_STORAGE / _SOURCE_DB.name)
if _SOURCE_DB.is_file():
    shutil.copy2(_SOURCE_DB, os.environ["CARTPILOT_DEMO_DB"])


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(_TEST_STORAGE, ignore_errors=True)


@pytest.fixture(autouse=True)
def _isolate_llm_caches(monkeypatch):
    monkeypatch.setenv("LLM_PREFETCH", "0")
    monkeypatch.setenv("MEMORY_LLM_EXTRACT", "0")
    from agent import composer, intent_router
    from search import query_decomposer

    intent_router.clear_route_cache()
    composer.clear_narrative_cache()
    query_decomposer.clear_decompose_cache()
    yield
    intent_router.clear_route_cache()
    composer.clear_narrative_cache()
    query_decomposer.clear_decompose_cache()
