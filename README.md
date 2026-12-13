# CartPilot — Multimodal E-commerce AI Agent

[English](README.md) | [简体中文](README.zh-CN.md)

<p align="center">
  <img alt="ByteDance Outstanding Project" src="https://img.shields.io/badge/ByteDance-Outstanding_Project-F5A623?style=flat&amp;logo=bytedance&amp;logoColor=white">
  <a href="client/README.md"><img alt="iOS 17+" src="https://img.shields.io/badge/iOS-17%2B-000000?logo=apple&amp;logoColor=white"></a>
  <a href="#1-requirements"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&amp;logoColor=white"></a>
  <a href="https://github.com/YufanPeter/E-commerce-AI-Agent/stargazers"><img alt="GitHub stars" src="https://img.shields.io/github/stars/YufanPeter/E-commerce-AI-Agent?style=flat&amp;logo=github"></a>
  <a href="https://github.com/YufanPeter/E-commerce-AI-Agent/issues"><img alt="GitHub issues" src="https://img.shields.io/github/issues/YufanPeter/E-commerce-AI-Agent?logo=github"></a>
  <img alt="Repository visitors" src="https://visitor-badge.laobi.icu/badge?page_id=YufanPeter.E-commerce-AI-Agent&amp;left_text=visitors&amp;left_color=%23595959&amp;right_color=%231283C3&amp;logo=github">
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/license-MIT-22C55E"></a>
</p>

<p align="center">
  <img src="bytedance.svg" height="35">
</p>

<h3 align="center">
  Bytedance Outstanding Project Award
</h3>

CartPilot is a conversational shopping assistant for iOS. Users can describe a need by text or voice, upload a product photo, refine recommendations across multiple turns, compare products, inspect details, and manage a persistent cart in one conversation.

The project uses a native SwiftUI client, a FastAPI backend, a controllable `router → tool → composer` agent, hybrid RAG retrieval, and SQLite-backed product facts.

## Demo

<p align="center">
  <a href="assets/demo_pic.png"><img src="assets/demo_pic.png" alt="CartPilot iOS app home screen" width="300"></a>
</p>

<p align="center"><sub>CartPilot iOS app — start a shopping conversation with text, voice, or a product image.</sub></p>

## Core capabilities

- **Multimodal input:** text, voice, and optional photo search (`CARTPILOT_AMAZON_VISION=1`).
- **Conversational shopping:** recommendation, refinement, clarification, comparison, product detail, and cart operations.
- **Context and memory:** resolves references such as “the second one,” keeps session context, and stores undoable user preferences.
- **Hybrid retrieval:** structured filters + Chroma vector recall + BM25/RRF + optional reranking.
- **Negative constraints:** handles requests such as “sunscreen without alcohol” at the product level.
- **Grounded facts:** prices, SKUs, stock, and cart totals come from SQLite rather than generated text.

The default Amazon v2 snapshot contains 10,270 products and 61,708 simulated SKUs across beauty, electronics, clothing & sports, and home & kitchen. English and USD are the defaults. Stock and checkout are simulated.

## Architecture

[Agent turn lifecycle and recovery (中文)](docs/agent-turns.zh-CN.md)

[Agent engineering roadmap · Harness, Runtime and Memory (中文)](docs/agent-engineering-roadmap.zh-CN.md)

```mermaid
flowchart LR
    U["Text · voice · image"] --> IOS["SwiftUI iOS app"]
    IOS <-->|"REST + SSE"| API["FastAPI"]
    API --> AGENT["Router → Tool → Composer"]
    AGENT --> SEARCH["Query understanding + hybrid RAG"]
    SEARCH --> CHROMA["Chroma vectors"]
    SEARCH --> BM25["BM25 + RRF"]
    SEARCH --> RERANK["Optional rerank"]
    AGENT --> DB["SQLite facts · sessions · cart · preferences"]
```

The LLM interprets intent and writes the response. Deterministic tools perform search, comparison, and cart mutations; SQLite remains the source of truth for product facts.

## Quick start

```bash
git clone https://github.com/YufanPeter/E-commerce-AI-Agent.git
cd E-commerce-AI-Agent
```

### 1. Requirements

- macOS with Xcode 15+ and an iOS 17+ simulator
- Python 3.10+; Python 3.11 or 3.12 is recommended
- Compatible model API credentials for the capabilities enabled below

### 2. Configure API keys

The project uses three model capabilities; it does not require a specific model name:

| Capability | Where it is used | Interface requirement |
| --- | --- | --- |
| General multimodal LLM | Intent routing, query understanding, response composition, and image-to-query understanding | OpenAI-compatible chat API with function calling and image input |
| Embedding model | Optional Chroma index construction and text-query embedding | Text and image embeddings in the same vector space; compatible with the current multimodal embedding adapter |
| Reranking model (optional) | Reorders retrieved evidence chunks before product aggregation | Rerank API compatible with the current reranker response format |

`LLM_PROVIDER` selects the primary chat provider (`deepseek`, `dashscope`, or `ark`); other configured providers become automatic fallbacks. See `.env.example` for every option.

Create `.env` in the repository root:

```dotenv
LLM_PROVIDER=dashscope
DASHSCOPE_API_KEY=your_dashscope_api_key
DASHSCOPE_MODEL=deepseek-v4.1-flash
DASHSCOPE_VISION_MODEL=qwen3-vl-plus
DASHSCOPE_EMBEDDING_MODEL=qwen3-vl-embedding
DASHSCOPE_RERANK_MODEL=qwen3-rerank

USE_HYBRID=1
USE_RERANK=1
```

To run without reranking, set `USE_RERANK=0`.

### 3. Install and initialize data

If `backend/storage/amazon/v2/catalog.sqlite3` exists, go straight to startup. For a new database, supply `amazon_dense_10k/` in the project root. This offline import skips model verification of extracted attributes.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
(cd backend && python -m store.import_amazon --skip-verification)
```

For verified attributes and vector indexes, use `bash scripts/build_amazon.sh` for the initial build instead. This uses paid APIs. See [backend setup](backend/README.md).

### 4. Start the backend

```bash
./scripts/start_backend.sh
```

Confirm that it is ready:

```bash
curl http://127.0.0.1:8000/health
```

Expected response:

```json
{"status":"ok"}
```

For automatic reload during Python development, use `./scripts/dev.sh`.

### 5. Run the iOS app

```bash
open client/AIShoppingGuide.xcodeproj
```

In Xcode, open **Product → Scheme → Edit Scheme → Run → Arguments**. Set `BACKEND_BASE_URL` to `http://127.0.0.1:8000`, or disable that variable to use the simulator's localhost default.

Select an iPhone simulator, press **Run**, and try:

```text
Find smartwatches under $80, no watch bands
```

## Try the API directly

FastAPI documentation is available at `http://127.0.0.1:8000/docs`.

```bash
curl -N http://127.0.0.1:8000/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"query":"Noise cancelling headphones under $80","user_id":"local-user"}'
```

The stream emits session metadata, progress status, structured tool results, text tokens, optional preference updates, and a final `done` event.

## Project structure

```text
backend/
├── api/       # FastAPI routes and SSE
├── agent/     # Router, orchestrator, composer, and tools
├── search/    # Query understanding, filters, BM25/RRF, visual search
├── rag/       # Chroma retrieval, embeddings, reranker, index builders
├── store/     # SQLite product, cart, session, and preference stores
├── eval/      # Labeled quality evaluations
└── llm/       # Model API client adapters

client/AIShoppingGuide/
├── GuideView.swift
├── FrontendServices.swift
├── ProductDetailView.swift
├── ComparisonView.swift
├── CartView.swift
└── PreferenceView.swift

amazon_dense_10k/  # Local Amazon source, supplied separately
scripts/       # Local start, stop, restart, and development helpers
```

## Verification

```bash
cd backend
../.venv/bin/python -m pytest -q
../.venv/bin/python -m eval.query_understanding_eval --rules
```

More implementation details are available in [the system design document](docs/system-design.md), [backend/README.md](backend/README.md), and [client/README.md](client/README.md).

## License

Released under the [MIT License](LICENSE).
