# Backend Data Layer

This backend folder contains the local product store and RAG data layer for the shopping agent.

## English Amazon catalog

The default catalog is Amazon v2 (English, USD). Run `./scripts/start_backend.sh` from the project root. The API checks the schema before opening writable stores. `bash scripts/start_amazon.sh` remains an alias.

The database lives at `backend/storage/amazon/v2/catalog.sqlite3`. SKUs, inventory and checkout are simulated. The product API returns `priceType: "simulated"`. The SQLite file also holds sessions, carts, orders and memory. Keep it private and back it up before changing snapshots.

The chat model reads each English turn: which tool to run and what it acts on (positions, cart action, quantity, size change, withdrawn conditions), plus the search text and filters. Without a model key, or with `CARTPILOT_AMAZON_LLM=0`, a first message runs a keyword search with rule-parsed filters and deterministic copy; follow-ups such as details, comparisons and cart actions ask the shopper to try again.

Offline evaluations score this reading without running tools; see [Evaluations](#evaluations). To enable photo-to-English-query extraction, export `CARTPILOT_AMAZON_VISION=1` with a configured vision provider. Amazon photo search uses the extracted English description with the same text index; it does not use the demo image vectors. Vector recall is optional and uses the v2 Chroma index when available.

The importer and `graph.build_graph` check every extracted attribute against its source text with the configured chat model, so building the catalog needs a model key. Rows that fail are kept in `attribute_rejections`, and results are cached in `attribute_verdicts.jsonl`. Pass `--off-peak` to wait for cheaper hours, or `--skip-verification` to the importer to publish rule-extracted attributes unchecked without a key.

Use a different `CARTPILOT_AMAZON_DB` path when rebuilding a catalog. The importer refuses to overwrite an existing file. Rebuild Amazon-specific relevance labels before reporting retrieval improvements; the legacy demo labels refer to different product IDs.

The [Amazon labeling pilot](../docs/amazon-labels.md) builds evidence-backed catalog attributes, English evaluation cases and separate demo SKU fixtures.

### Evaluations

Run from `backend` with the default catalog. Each writes a JSON report with `--out`.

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

### Build and run

Use an existing v2 database or supply `amazon_dense_10k/` in the repository root. The dataset, generated SQLite database and Chroma indexes are excluded from Git. Choose one initial build from the repository root.

- Offline import with unchecked attributes: `(cd backend && python -m store.import_amazon --skip-verification)`.
- Verified import and vector build with paid model calls: `bash scripts/build_amazon.sh`.
- To add vectors to an existing v2 database, run `(cd backend && python -m rag.build_catalog_index)` with embedding credentials.

Start with `./scripts/start_backend.sh`. Export `CARTPILOT_AMAZON_DB` to select a different v2 SQLite file locally. The default index is its sibling `chroma/` directory. Use a separate directory per snapshot to keep indexes aligned.

### Docker

The image excludes local storage. Set `NEO4J_PASSWORD` in the root `.env` for local Compose interpolation, even when the graph profile is off. Local Compose mounts `backend/storage/amazon/v2/` read-write. Production Compose expects `storage/amazon/v2/catalog.sqlite3` beside the deployed Compose file, with optional sibling `chroma/`. Provision a clean catalog on the server before the first deploy. Deployment preserves server state and does not upload local user history.

### Regression tests

Run `(cd backend && ../.venv/bin/python -m pytest -q)`. The Chinese regression suite builds an isolated temporary SQLite fixture from `data/`. The English API suite builds a separate Amazon fixture and starts a fresh process with no catalog selector. Neither suite requires a developer's demo database. The opt-in legacy live-model tests also require their own rebuilt demo vectors.

### English turn latency

`python -m eval.latency_en` times first turns through the streamed path. A cold first search makes four remote calls in a row: router, catalog parse, query embedding and rerank, then the composer streams. Three settings shape it:

- A conversation's first catalog search parses the shopper's own words. That parse starts as soon as the turn does, in parallel with the router (`query_prefetch`), so the search finds it ready instead of waiting for a second call.
- `RERANK_BUDGET_MS` (default 2500, 0 to disable) caps how long a search waits for rerank scores. Past it the fused order stands, and a late answer still fills the rerank cache. The retrieval eval disables the cap.
- With `BACKEND_WARMUP=1`, startup also warms the day's popular-search pool (`api/hot_queries.py`): `HOT_QUERY_POOL` terms (default 20) chosen by the date from the same brand/type candidates as before, run as first turns. Their cached answers live `HOT_QUERY_TTL_S` (default 25 h) instead of `LLM_CACHE_TTL`, and `/suggestions` samples only from that pool. A new day's pool is warmed when the date changes. `HOT_QUERY_WARMUP=0` turns this off; `/warmup` reports the last warm.
