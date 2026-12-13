"""Regression coverage for the English Amazon API without external model calls."""

import json
import os
from pathlib import Path
import subprocess
import sys

from store.import_amazon import build_amazon_catalog


CELLS = {
    "Smartwatches": "Electronics > Wearable Technology > Smartwatches",
    "Smartwatch Bands": "Cell Phones & Accessories > Accessories > Smartwatch Accessories > Smartwatch Bands",
}


def test_english_amazon_catalog_turns(tmp_path):
    source = tmp_path / "source"
    data = source / "electronics" / "data"
    data.mkdir(parents=True)
    manifest = {}
    samples = [
        ("B000000001", "Atlas Smartwatch", "Atlas", 25, "Smartwatches"),
        ("B000000002", "Summit Smartwatch", "Summit", 42, "Smartwatches"),
        ("B000000003", "Apex Smartwatch", "Apex", 65, "Smartwatches"),
        ("B000000004", "Atlas Smartwatch Band", "Atlas", 8, "Smartwatch Bands"),
    ]
    for asin, title, brand, usd, cell in samples:
        pid = f"amz_{asin}"
        url = f"https://example.com/{asin}.jpg"
        manifest[pid] = url
        (data / f"{pid}.json").write_text(json.dumps({
            "product_id": pid, "title": title, "brand": brand, "category": "数码电子",
            "base_price": round(usd * 7.2, 2), "image_path": "",
            "source": {"dataset": "amazon_reviews_2023", "parent_asin": asin, "image_url": url,
                       "cell": CELLS[cell], "amazon_category": "Electronics",
                       "price_usd": usd, "average_rating": 4.5, "rating_number": 30},
            "rag_knowledge": {"marketing_description": f"Listing details for the {title}.",
                              "user_reviews": [{"nickname": "Amazon 用户", "content": "Easy to use.", "rating": 4}]},
            "skus": [{"sku_id": "placeholder", "price": usd * 7.2}],
        }), encoding="utf-8")
    (source / "image_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (source / "sample_report.json").write_text(json.dumps({"summary": {"products": 4}, "usd_cny": 7.2}))
    db = tmp_path / "catalog.sqlite3"
    assert build_amazon_catalog(source, db) == 4
    # A fresh process ensures the process-level catalog mode matches what Uvicorn uses.
    check = r"""
import json
from unittest.mock import patch
from fastapi.testclient import TestClient
from api.main import app
from catalog_config import PROFILE
assert (PROFILE.id, PROFILE.locale, PROFILE.currency) == ("amazon", "en", "USD")

from dataclasses import replace
import agent.orchestrator as orchestrator
from agent.intent_router import IntentDecision, english_args

# The router is a model call; this fake returns what it reads from each message, so the
# test covers the API, orchestrator and tools without the network.
READINGS = {
    "Find smartwatches under $80, no watch bands": ("recommend", {}),
    "Under $50": ("refine", {}),
    "Compare the second and first": ("compare", {"positions": [2, 1]}),
    "Show reviews for the second one": ("product_detail", {"positions": [2]}),
    "Add the second one to my cart": ("cart", {"cart_action": "add", "positions": [2]}),
    "Checkout": ("cart", {"cart_action": "checkout"}),
}

def fake_route(query, session, timeout=6.0):
    tool, args = READINGS.get(query, ("cart", {"cart_action": "answer"}) if session.task.pending else ("recommend", {}))
    return IntentDecision(tool, query, "high", "fake router", english_args(args))

orchestrator.route = fake_route
orchestrator.PROFILE = replace(orchestrator.PROFILE, capabilities=replace(orchestrator.PROFILE.capabilities, llm_routing=True))
c = TestClient(app)
with patch("socket.socket.connect", side_effect=AssertionError("unexpected outbound network")):
    assert c.get("/health").status_code == 200
    with patch("api.products._highlight_pool.submit") as submit:
        from api.products import warm_highlights
        warm_highlights({"products": [{"product_id": "amz_B000000001"}]})
        submit.assert_not_called()
    products = c.get("/products/search", params={"q": "Smartwatches under $50, no watch bands"}).json()["products"]
    assert {p["price"]["amountMinor"] for p in products} == {2500, 4200}
    assert all(p["price"]["currency"] == "USD" and p["category"] == "Electronics"
               and p["priceType"] == "simulated" and p["availability"] == "inStock" and p["skus"]
               and all(s["id"].startswith("sim_") for s in p["skus"])
               and p["reviews"][0]["nickname"] == "Amazon customer" for p in products)
    session = None
    def turn(q, tool):
        global session
        result = c.post("/chat", json={"query": q, "session_id": session}).raise_for_status().json()
        session = result["session_id"]
        assert result["decision"]["tool"] == tool and not result["trace"].get("tool_error"), result
        return result
    compound = "Find three smartwatches under $80, compare prices and recommend the cheapest."
    multi = turn(compound, "compare")
    table = multi["tool_result"]["payload"]["comparison"]
    ids = [p["product_id"] for p in table["products"]]
    assert len(set(ids)) == 3 and max(p["price"] for p in table["products"]) < 80
    assert multi["trace"]["runtime"]["product_ids"] == ids
    cheapest = min(table["products"], key=lambda p: p["price"])
    assert cheapest["title"] in json.loads(multi["narrative"])["picks"][0]
    followup = turn("Show reviews for the second one", "product_detail")
    assert followup["tool_result"]["payload"]["product"]["product_id"] == ids[1]
    session = None
    body = c.post("/chat/stream", json={"query": compound}).raise_for_status().text
    assert body.count("event: tool_result") == 1 and "event: done" in body
    assert all(pid in body for pid in ids)
    first = turn("Find smartwatches under $80, no watch bands", "recommend")
    assert len(first["tool_result"]["payload"]["products"]) == 3
    narrowed = turn("Under $50", "refine")
    ordered = [p["product_id"] for p in narrowed["tool_result"]["payload"]["products"]]
    assert len(ordered) == 2
    compared = turn("Compare the second and first", "compare")
    assert [p["product_id"] for p in compared["tool_result"]["payload"]["comparison"]["products"]] == ordered[::-1]
    detail = turn("Show reviews for the second one", "product_detail")
    assert detail["tool_result"]["payload"]["product"]["product_id"] == ordered[0]
    assert "Easy to use." in detail["narrative"]
    added = c.post("/cart/mutate", json={"action": "add", "productID": ordered[0]}).raise_for_status().json()
    assert len(added["cart"]["lines"]) == 1
    too_many = c.post("/cart/mutate", json={"action": "add", "productID": ordered[0], "quantity": 5000})
    assert too_many.status_code == 409 and too_many.json()["code"] == "OUT_OF_STOCK"
    picking = turn("Add the second one to my cart", "cart")
    assert "several options" in picking["narrative"]
    colors = picking["tool_result"]["payload"]["dimensions"][0]["values"]
    # A failed router must leave the pending SKU intact through SQLite reload.
    def offline(*args, **kwargs):
        raise TimeoutError("router unavailable")
    with patch.object(orchestrator, "route", offline):
        failed = turn(colors[1], "fallback")
        assert failed["trace"]["execution"] == "skipped"
    bought = turn(colors[1], "cart")
    assert "Added" in bought["narrative"] and "$" in bought["narrative"] and "元" not in bought["narrative"]
    assert "Order placed" in turn("Checkout", "cart")["narrative"]
    saved = c.post("/memory/english-test/tell", json={"text": "I avoid Atlas"}).raise_for_status().json()
    assert saved["view"]["groups"][0]["items"][0]["label"] == "Avoids Atlas"
    with c.stream("POST", "/chat/stream", json={"query": "Smartwatches", "user_id": "english-test"}) as stream:
        stream.raise_for_status()
        body = "".join(stream.iter_text())
    assert "event: narrative" in body and "Thinking" in body and "event: done" in body
    assert "amz_B000000001" not in body and "amz_B000000002" in body

    from search.strategy import Strategy
    from search.search_service import get_search_service
    service = get_search_service()
    def cheapest(**kwargs):
        return [h.brand for h in service.search("smartwatch", top_k_products=1,
                strategy=Strategy("cheapest", **kwargs)).hits]
    # The $8 band is not a watch. The price channel must survive a missing lexical hit.
    with patch.object(service, "_lexical_ranking", return_value=["amz_B000000003"]):
        assert cheapest() == ["Atlas"]
        assert cheapest(required=("Summit",)) == ["Summit"]
        assert cheapest(budget=24.99) == []
        with service._store.connect() as conn:
            conn.execute("UPDATE product_skus SET stock_qty=0 WHERE product_id='amz_B000000001'")
        assert cheapest() == ["Summit"]
"""
    backend = Path(__file__).resolve().parents[2]
    env = {**os.environ, "PYTHONPATH": str(backend),
           "CARTPILOT_AMAZON_DB": str(db), "CARTPILOT_AMAZON_LLM": "0", "USE_RERANK": "0", "CARTPILOT_GRAPH": "0",
           "CARTPILOT_AMAZON_VISION": "0", "BACKEND_WARMUP": "0", "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("CARTPILOT_CATALOG", None)  # Verify the real application default.
    result = subprocess.run([sys.executable, "-c", check], env=env, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr


def test_default_api_rejects_legacy_database_before_writing(tmp_path):
    import sqlite3

    db = tmp_path / "old.sqlite3"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE catalog_build_info(key TEXT, value TEXT)")
        conn.execute("INSERT INTO catalog_build_info VALUES ('schema_version', 'amazon-catalog-v1')")
    original = db.read_bytes()
    env = {**os.environ, "CARTPILOT_AMAZON_DB": str(db)}
    env.pop("CARTPILOT_CATALOG", None)
    result = subprocess.run(
        [sys.executable, "-c", "import api.main"], cwd=Path(__file__).resolve().parents[2],
        env=env, capture_output=True, text=True, timeout=20,
    )
    assert result.returncode != 0 and "incompatible Amazon v2 catalog" in result.stderr
    assert db.read_bytes() == original
