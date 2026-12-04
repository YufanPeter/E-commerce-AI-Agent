"""Tests run against a copy of the demo database, never the developer's own."""

from catalog_config import DEMO_DB_PATH, STORAGE_DIR


def test_app_stores_point_at_the_test_copy():
    from api import main
    from store.product_store import DEFAULT_DB_PATH

    real = (STORAGE_DIR / "ecommerce_agent.sqlite3").resolve()
    assert DEMO_DB_PATH != real
    assert DEFAULT_DB_PATH == DEMO_DB_PATH
    assert main._sessions.db_path == DEMO_DB_PATH
