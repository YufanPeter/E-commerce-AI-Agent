# CartPilot

**A catalog-grounded, multimodal shopping agent for iOS.**

[简体中文](README.zh-CN.md) · [Backend](backend/README.md) · [iOS client](client/README.md)

CartPilot transforms natural-language shopping requests into grounded product recommendations, comparisons, and cart actions. It combines a native SwiftUI client with a FastAPI agent backend, hybrid retrieval, and persistent shopping state.

Originally developed for the ByteDance AI full-stack challenge, where it received an Outstanding Project Award. The current default catalog is an English-language Amazon-derived snapshot.

## Architecture

```mermaid
flowchart TD
    Client["SwiftUI · text / voice / photo"] --> API["FastAPI · REST + SSE"]
    API --> Turn["Session turn coordinator"]
    Turn --> Router["Intent router"]
    Router --> Exec["Validated tool execution"]
    Exec --> Search["Catalog search"]
    Exec --> Actions["Compare · Detail · Cart · Memory"]
    Search --> Filter["SQLite eligibility checks"]
    Filter --> Recall["BM25 + optional vector / graph recall"]
    Recall --> Rank["Rank fusion + optional reranking"]
    Rank --> Exec
    Filter --> DB[("SQLite · catalog and user state")]
    Actions <--> DB
    Exec --> Composer["Response composer"]
    Composer -->|"Product cards + narrative events"| API
```

- **Agent execution:** The LLM interprets the request and selects a tool. The backend validates arguments against the active shopping view, stages execution on a private session draft, and publishes valid results. The turn coordinator protects concurrent cart mutations and reconciles product references with cards actually displayed, including interrupted streams.
- **Retrieval and grounding:** SQLite determines eligible products using category, budget, brand, compatibility and supported attribute constraints. BM25 and optional product/review vectors and graph recall propose candidates; rank fusion and optional reranking order them. Product facts and simulated prices come from the catalog rather than generated text.
- **Context and memory:** Current shopping constraints, previously surfaced products and durable preferences are kept separate. Users can refine a search, refer to products by position, and inspect, confirm, reject or undo remembered preferences.
- **Graceful degradation:** Search can fall back to available retrieval channels when optional semantic services are unavailable. An offline rules-and-keywords path supports basic first-turn search.

## Catalog

The default catalog is a prepared sample from [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) (UCSD McAuley Lab).

| Products | Catalog leaves | Simulated SKUs | Categories |
| ---: | ---: | ---: | --- |
| 10,270 | 85 | 61,708 | Beauty, electronics, clothing & sports, home & kitchen |

English and USD are the defaults. Prices, stock and checkout are snapshot-based or simulated; checkout does not place real Amazon orders. The prepared dataset and generated indexes are supplied separately and excluded from Git. A prepared snapshot is required for full reproduction. The previous Chinese catalog under `data/` is retained for regression tests.

## Quick start

**Requirements:** Python 3.10+ (3.11 or 3.12 recommended); macOS, Xcode, and iOS 17+ for the native app.

```bash
git clone https://github.com/YufanPeter/E-commerce-AI-Agent.git
cd E-commerce-AI-Agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
```

### 1. Prepare the catalog

Place the prepared `amazon_dense_10k/` source in the repository root, or provide an existing v2 SQLite snapshot at `backend/storage/amazon/v2/catalog.sqlite3`. To import from the prepared source without paid verification:

```bash
(cd backend && python -m store.import_amazon --skip-verification)
```

For model-verified attributes and vector indexes, configure credentials and use `bash scripts/build_amazon.sh` instead. The importer refuses to overwrite an existing snapshot. See [backend setup](backend/README.md#setup) for custom paths and Docker.

### 2. Configure and start

Copy `.env.example` to `.env` and configure a supported chat provider (DeepSeek, DashScope or Ark). Embedding, reranking, graph and vision capabilities have separate configuration requirements.

```bash
./scripts/start_backend.sh
curl http://127.0.0.1:8000/health
```

For basic keyword search without model credentials:

```bash
CARTPILOT_AMAZON_LLM=0 USE_RERANK=0 CARTPILOT_GRAPH=0 ./scripts/start_backend.sh
```

This fallback does not offer full conversational shopping. Enable `CARTPILOT_AMAZON_VISION=1` with a compatible vision model to extract an English search query from a photo.

### 3. Try the API or iOS client

```bash
curl -N http://127.0.0.1:8000/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"query":"Find smartwatches under $80, no watch bands","user_id":"local-user"}'
```

The stream emits metadata, progress, tool results, narrative events and a terminal event. FastAPI documentation is at `http://127.0.0.1:8000/docs`.

```bash
open client/AIShoppingGuide.xcodeproj
```

Select an iPhone simulator and run. The default backend endpoint is `http://127.0.0.1:8000`; override it with `BACKEND_BASE_URL` in the Xcode scheme if needed. See the [client guide](client/README.md).

## Evaluation

The harness separates query understanding, routing, retrieval quality, memory and end-to-end latency. Use the development split for tuning and the test split for reporting.

```bash
cd backend
../.venv/bin/python -m pytest -q
../.venv/bin/python -m eval.query_understanding_eval --rules --split test
../.venv/bin/python -m eval.retrieval_ablation_en --stages bm25 --split test
```

The last two commands require the prepared Amazon catalog but do not require paid model calls. Other evaluation modes may require model credentials or running optional services. See [evaluation documentation](backend/README.md#evaluations).

Migration validation (December 19, 2026): 822 offline regression tests passed, 21 skipped with a dummy model configuration. Local socket-binding tests were excluded in the restricted execution environment. This does not establish online recommendation accuracy.

## Repository layout

```text
backend/
  agent/       Intent routing, execution, tools, composition, memory
  api/         FastAPI, SSE and session turn coordination
  search/      Catalog parsing, eligibility and hybrid search
  rag/         Vector indexing and reranking
  graph/       Optional knowledge graph retrieval
  store/       SQLite catalog and shopping state
  eval/        Query, routing, retrieval and latency evaluation
  evals/       Memory and narrative evaluation
client/        Native SwiftUI iOS application
data/          Legacy regression fixture
deploy/        Docker and deployment configuration
scripts/       Catalog build and backend lifecycle
docs/          Design and engineering notes
```

## Project status

The main branch contains the Amazon migration and scoped conversational shopping agent. Later multi-step Runtime and retrieval research remain on separate experiment branches and are not required to run this baseline.

- [Turn lifecycle and state management](docs/agent-turns.zh-CN.md)
- [Engineering roadmap (historical design notes)](docs/agent-engineering-roadmap.zh-CN.md)
- [Legacy competition interface screenshot](assets/demo_pic.png) — predates the English Amazon catalog.

## License

[MIT](LICENSE). Amazon-derived data remains subject to its source terms.
