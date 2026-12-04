# Backend Data Layer

This backend folder contains the local product store and RAG data layer for the shopping agent.

## English Amazon catalog

Run `bash scripts/start_amazon.sh` from the repository root after installing dependencies. On first run it imports `amazon_dense_10k/` into `backend/storage/amazon/catalog_en.sqlite3`, then starts the API in Amazon mode. The exporter data is kept as supplied. The importer normalizes the four top-level categories and uses the source USD price, not the export's converted CNY price.

The English path includes keyword search and category filters, explicit USD budgets and brand filters, conversational refinement, ordinal detail and comparisons, and simple saved English preferences. The API retains its current SSE and product payload contracts; snapshot items add `priceType: "reference"` and catalog provenance. There are no simulated SKUs or inventory in this database. The previous demo data remains available through the original startup commands.

The chat model reads each English turn: which tool to run and what it acts on (positions, cart action, quantity, size change, withdrawn conditions), plus the search text and filters. Without a model key, or with `CARTPILOT_AMAZON_LLM=0`, a first message runs a keyword search with rule-parsed filters and deterministic copy; follow-ups such as details, comparisons and cart actions ask the shopper to try again.

Offline evaluations score this reading without running tools; see [Evaluations](#evaluations). To enable photo-to-English-query extraction, export `CARTPILOT_AMAZON_VISION=1` with a configured vision provider. Amazon photo search uses the extracted English description with the same text index; it does not use the demo image vectors. Neither option changes the English lexical ranking baseline.

The importer and `graph.build_graph` check every extracted attribute against its source text with the configured chat model, so building the catalog needs a model key. Rows that fail are kept in `attribute_rejections`, and results are cached in `attribute_verdicts.jsonl`. Pass `--off-peak` to wait for cheaper hours, or `--skip-verification` to the importer to publish rule-extracted attributes unchecked without a key.

Use a different `CARTPILOT_AMAZON_DB` path when rebuilding a catalog. The importer refuses to overwrite an existing file. Rebuild Amazon-specific relevance labels before reporting retrieval improvements; the legacy demo labels refer to different product IDs.

The [Amazon labeling pilot](../docs/amazon-labels.md) builds evidence-backed catalog attributes, English evaluation cases and separate demo SKU fixtures.

### Evaluations

Run from `backend` with `CARTPILOT_CATALOG=amazon`. Each writes a JSON report with `--out`.

| Command | Scores | Paid calls |
| --- | --- | --- |
| `python -m eval.query_understanding_eval [--rules]` | Search intent of each turn: type, budget, brands, ingredients, measurements, devices, out-of-catalog | One fast-model call per turn (619 turns); none with `--rules` |
| `python -m eval.routing_eval_en` | Tool and arguments for a message in a given state | One router call per case (228) |
| `python -m eval.retrieval_ablation_en [--stages ...]` | Ranking, adding BM25, product vectors, review vectors, graph, rerank and confirmed attributes in turn | Embedding and rerank per query; `--stages bm25` is free |
| `python -m eval.latency_en [--queries 30]` | Router, tool and composer time, and time to product cards and to first words, for first turns asked cold and again warm | A full streamed turn per cold query; warm turns mostly hit caches |

`--set original` scores only the first 67 query and 59 routing cases (`amazon_original_ids.json`), whose labels have not changed, to compare with runs from that time.

The hand-written sets (`amazon_query_cases.json`, `amazon_routing_cases.json`) are joined by generated ones from `python -m eval.build_amazon_cases`, which combines hand-written wording (`eval/amazon_case_phrases.py`) with catalog prices, brands and verified attributes. Rerun it after changing either; `--check` and a test fail on stale files. Every generated case has a `split`: inspect `dev` while tuning, and report `test`. Hand-written cases count as `dev`. Select with `--set legacy|generated|all`, `--split` and `--tag`.

Model runs use only the primary provider (`LLM_FALLBACK_PROVIDERS` is cleared). A turn the model did not answer (timeout, error, a fallback to rules or to another provider) is counted in the report, and the command exits non-zero, because that turn was scored on something else. `--repeat N` asks the model again N times and reports the spread and the cases that changed. Set `MODEL_HTTP_TRANSPORT=curl` when Python cannot reach the provider but `curl` can.

## Setup

Install dependencies:

```bash
# Run from the repository root.
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
```

## SQLite Product Store

The demo database (`backend/storage/ecommerce_agent.sqlite3`, or `CARTPILOT_DEMO_DB`) also keeps sessions, carts and memory. The test suite copies it to a temporary directory and points `CARTPILOT_DEMO_DB` at the copy, so running tests never writes to it.

Build or rebuild the local SQLite product store after product data changes:

```bash
cd backend
source ../.venv/bin/activate
python -m store.import_product_data --reset
python -m store.import_image_manifest
```

Generated SQLite files are written to `backend/storage/ecommerce_agent.sqlite3` and should not be committed.

SQLite stores deterministic product facts and detail-page content:

- `products`: product-level facts such as title, brand, category, base price, and image paths.
- `product_skus`: SKU properties and SKU prices, the source of truth for budget filtering and cart pricing.
- `product_descriptions`: marketing descriptions for detail pages and RAG evidence alignment.
- `product_faqs`: one official FAQ row per source item, aligned with Chroma FAQ chunks by `product_id + source_index`.
- `product_reviews`: one user review row per source item, aligned with Chroma review chunks by `product_id + source_index`.
- `users` and `cart_items`: demo user and cart data.
- `product_price_ranges`: a SQLite view for card price display and budget filtering by minimum SKU price.

Inspect the product store locally:

```bash
python -m store.product_store candidates --category 服饰运动 --max-price 500 --limit 5
python -m store.product_store detail p_beauty_010
python -m store.product_store reviews p_beauty_010 --polarity negative
```

Runtime code should use `ProductStore` as the SQLite fact layer:

```python
from store.product_store import ProductStore

store = ProductStore()
candidates = store.find_candidates(category="服饰运动", max_price=500)
detail = store.get_product_detail("p_beauty_010")
```

## Offline Index Build

Build or rebuild the local Chroma collection after product data changes:

```bash
cd backend
source ../.venv/bin/activate
python -m rag.build_chroma --reset
```

Generated files are written to `backend/storage/chroma/` and should not be committed.

The Chroma collection stores semantic evidence chunks only. Product prices, SKU fields, and image paths are kept in metadata for filtering/debugging, but the final source of truth should be a structured Product Store such as SQLite.

## Runtime Retrieval

User-facing APIs should create one long-running retriever instance at backend startup and reuse it for every request:

```python
from rag.retriever import ChromaRetriever

retriever = ChromaRetriever()
hits = retriever.search("适合油皮的洗面奶", top_k=5, where={"category": "美妆护肤"})
```

The runtime path should only embed the current user query and search the existing Chroma collection. It should not rebuild the index during a user request.

## Local Inspection

For development checks, query an existing Chroma collection without rebuilding it:

```bash
python -m rag.query_chroma "适合油皮的洗面奶" --repeat 3
python -m rag.query_chroma "适合油皮的洗面奶" --where '{"category":"美妆护肤"}'
```

## Performance Notes

`build_chroma` is an offline indexing command. It loads the embedding model and embeds every chunk, so it should not run during a user request.

For product search APIs, keep a backend process alive and load the Chroma collection plus embedding model once at startup. The first query in a new process includes model cold-start cost; later queries reuse the loaded model and should be much faster.

Local measurement on the current dataset:

```text
collection count: 1092 chunks
process/model init: ~64.6s
first query after init: ~0.16s
warm query in same process: ~0.01s
```

User-facing APIs should therefore reuse a long-running `ChromaRetriever` instead of spawning `python -m rag.query_chroma` per request.

### English turn latency

`python -m eval.latency_en` times first turns through the streamed path. A cold first search makes four remote calls in a row: router, catalog parse, query embedding and rerank, then the composer streams. Three settings shape it:

- A conversation's first catalog search parses the shopper's own words. That parse starts as soon as the turn does, in parallel with the router (`query_prefetch`), so the search finds it ready instead of waiting for a second call.
- `RERANK_BUDGET_MS` (default 2500, 0 to disable) caps how long a search waits for rerank scores. Past it the fused order stands, and a late answer still fills the rerank cache. The retrieval eval disables the cap.
- With `BACKEND_WARMUP=1`, startup also warms the day's popular-search pool (`api/hot_queries.py`): `HOT_QUERY_POOL` terms (default 20) chosen by the date from the same brand/type candidates as before, run as first turns. Their cached answers live `HOT_QUERY_TTL_S` (default 25 h) instead of `LLM_CACHE_TTL`, and `/suggestions` samples only from that pool. A new day's pool is warmed when the date changes. `HOT_QUERY_WARMUP=0` turns this off; `/warmup` reports the last warm.
