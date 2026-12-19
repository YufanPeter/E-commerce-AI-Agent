"""Build fresh regression fixtures before the API binds its process-wide stores.

The Chinese regression suite uses the small checked-in dataset. The Amazon API
suite launches a fresh interpreter with its own temporary catalog.
"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

import pytest

from store.import_image_manifest import DEFAULT_IMAGE_MANIFEST, import_image_manifest
from store.import_product_data import DEFAULT_DATA_DIR, DEFAULT_INIT_SQL, import_all

_storage = tempfile.TemporaryDirectory(prefix="cartpilot-tests-")
_test_db = Path(_storage.name) / "fixtures.sqlite3"
os.environ["CARTPILOT_CATALOG"] = "demo"
os.environ["CARTPILOT_DEMO_DB"] = str(_test_db)
import_all(DEFAULT_DATA_DIR, _test_db, DEFAULT_INIT_SQL)
import_image_manifest(_test_db, DEFAULT_IMAGE_MANIFEST, strict=True)


def pytest_sessionfinish(session, exitstatus):
    _storage.cleanup()


@pytest.fixture(autouse=True)
def _isolate_llm_caches(monkeypatch):
    monkeypatch.setenv("LLM_PREFETCH", "0")
    monkeypatch.setenv("MEMORY_LLM_EXTRACT", "0")
    # Keep background highlight generation out of offline tests, including
    # subprocess transports which cannot be intercepted by a socket mock.
    if os.environ.get("RUN_E2E") != "1":
        from store import product_highlights
        monkeypatch.setattr(product_highlights, "write_points", lambda *args, **kwargs: [])
    from agent import composer, intent_router
    from search import query_decomposer

    intent_router.clear_route_cache()
    composer.clear_narrative_cache()
    query_decomposer.clear_decompose_cache()
    yield
    intent_router.clear_route_cache()
    composer.clear_narrative_cache()
    query_decomposer.clear_decompose_cache()
