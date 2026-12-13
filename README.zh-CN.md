# CartPilot — 多模态电商智能导购 AI Agent

[English](README.md) | [简体中文](README.zh-CN.md)

<p align="center">
  <img alt="ByteDance 优秀项目" src="https://img.shields.io/badge/ByteDance-优秀项目-F5A623?style=flat&amp;logo=bytedance&amp;logoColor=white">
  <a href="client/README.zh-CN.md"><img alt="iOS 17+" src="https://img.shields.io/badge/iOS-17%2B-000000?logo=apple&amp;logoColor=white"></a>
  <a href="#1-环境要求"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&amp;logoColor=white"></a>
  <a href="https://github.com/YufanPeter/E-commerce-AI-Agent/stargazers"><img alt="GitHub stars" src="https://img.shields.io/github/stars/YufanPeter/E-commerce-AI-Agent?style=flat&amp;logo=github"></a>
  <a href="https://github.com/YufanPeter/E-commerce-AI-Agent/issues"><img alt="GitHub issues" src="https://img.shields.io/github/issues/YufanPeter/E-commerce-AI-Agent?logo=github"></a>
  <img alt="Repository visitors" src="https://visitor-badge.laobi.icu/badge?page_id=YufanPeter.E-commerce-AI-Agent&amp;left_text=visitors&amp;left_color=%23595959&amp;right_color=%231283C3&amp;logo=github">
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/license-MIT-22C55E"></a>
</p>

<p align="center">
  <img src="bytedance.svg" height="35">
</p>

<h3 align="center">
  🏆 字节跳动优秀项目奖
</h3>

CartPilot 是一款面向 iOS 的对话式智能导购。用户可以通过文字、语音或商品图片表达需求，并在同一段对话中完成推荐、条件细化、商品对比、详情查询和购物车管理。

项目采用原生 SwiftUI 客户端、FastAPI 后端、可控的 `router → tool → composer` Agent、混合 RAG 检索与 SQLite 商品事实库。

## Demo

<p align="center">
  <a href="assets/demo_pic.png"><img src="assets/demo_pic.png" alt="CartPilot iOS App 首页" width="200"></a>
</p>

<p align="center"><sub>CartPilot iOS App — 通过文字、语音或商品图片开启导购对话。</sub></p>

## 核心能力

- **多模态输入：** 支持文字和语音。图片搜索需配置视觉模型并设置 `CARTPILOT_AMAZON_VISION=1`。
- **对话式导购：** 支持推荐、细化、澄清、对比、商品详情和购物车操作。
- **上下文与记忆：** 能理解“第二个”等指代，保存会话上下文，并记录可撤销的用户偏好。
- **混合检索：** 结构化过滤 + Chroma 向量召回 + BM25/RRF + 可选精排。
- **否定条件：** 在商品级处理“不要含酒精”等排他需求。
- **事实一致性：** 价格、SKU、库存和购物车总价来自 SQLite，不由大模型生成。

默认使用 Amazon v2 英文商品库，覆盖美妆、电子、服饰运动、家居厨房，共 10,270 件商品、61,708 个模拟 SKU。以美元计价，库存与下单均为模拟。

## 系统架构

[Agent 回合管理、状态恢复与购物车事务](docs/agent-turns.zh-CN.md)

[Agent 工程路线图 · Harness、Runtime 与 Memory](docs/agent-engineering-roadmap.zh-CN.md)

```mermaid
flowchart LR
    U["文字 · 语音 · 图片"] --> IOS["SwiftUI iOS App"]
    IOS <-->|"REST + SSE"| API["FastAPI"]
    API --> AGENT["Router → Tool → Composer"]
    AGENT --> SEARCH["查询理解 + 混合 RAG"]
    SEARCH --> CHROMA["Chroma 向量检索"]
    SEARCH --> BM25["BM25 + RRF"]
    SEARCH --> RERANK["可选精排"]
    AGENT --> DB["SQLite 商品事实 · 会话 · 购物车 · 偏好"]
```

大模型负责理解意图和组织回答；检索、对比和购物车操作由确定性工具执行，SQLite 始终是商品事实的权威来源。

## 快速开始

```bash
git clone https://github.com/YufanPeter/E-commerce-AI-Agent.git
cd E-commerce-AI-Agent
```

### 1. 环境要求

- macOS、Xcode 15+、iOS 17+ 模拟器
- Python 3.10+，推荐 Python 3.11 或 3.12
- 下表所需能力对应的兼容模型 API 凭证

### 2. 配置 API Key

项目使用三类模型能力，但不限定具体模型名称：

| 能力 | 使用位置 | 接口要求 |
| --- | --- | --- |
| 通用多模态大模型 | 意图路由、查询理解、回答生成、图片转检索词 | 兼容 OpenAI Chat API，支持 function calling 和图片输入 |
| Embedding 模型 | 按需构建 Chroma 索引、在线查询向量化 | 文本与图片位于同一向量空间，并兼容当前多模态 embedding 适配器 |
| Reranking 模型（可选） | 在商品聚合前对召回的证据 chunk 重新排序 | 返回格式兼容当前 reranker 适配器 |

`LLM_PROVIDER` 决定主对话 provider（`deepseek`、`dashscope` 或 `ark`），其余已配置的 provider 自动作为 fallback。完整选项见 `.env.example`。

在仓库根目录创建 `.env`：

```dotenv
LLM_PROVIDER=dashscope
DASHSCOPE_API_KEY=你的百炼_API_Key
DASHSCOPE_MODEL=deepseek-v4.1-flash
DASHSCOPE_VISION_MODEL=qwen3-vl-plus
DASHSCOPE_EMBEDDING_MODEL=qwen3-vl-embedding
DASHSCOPE_RERANK_MODEL=qwen3-rerank

USE_HYBRID=1
USE_RERANK=1
```

如果不使用 Reranking，设置 `USE_RERANK=0` 即可。

### 3. 安装依赖并初始化数据

已有 `backend/storage/amazon/v2/catalog.sqlite3` 时直接启动。首次建库需要自行提供仓库根目录下的 `amazon_dense_10k/`。以下命令离线导入，跳过模型属性核验。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
(cd backend && python -m store.import_amazon --skip-verification)
```

如需模型核验和向量索引，可在首次建库时改用 `bash scripts/build_amazon.sh`，会产生 API 费用。详见[后端说明](backend/README.md)。

### 4. 启动后端

```bash
./scripts/start_backend.sh
```

检查服务是否正常：

```bash
curl http://127.0.0.1:8000/health
```

预期返回：

```json
{"status":"ok"}
```

开发时需要 Python 自动重载，可以使用 `./scripts/dev.sh`。

### 5. 运行 iOS App

```bash
open client/AIShoppingGuide.xcodeproj
```

在 Xcode 中打开 **Product → Scheme → Edit Scheme → Run → Arguments**，将 `BACKEND_BASE_URL` 设置为 `http://127.0.0.1:8000`；也可以取消勾选该变量，让模拟器使用默认 localhost。

选择一个 iPhone 模拟器，点击 **Run**，然后尝试：

```text
Find smartwatches under $80, no watch bands
```

## 直接调用 API

FastAPI 交互式文档位于 `http://127.0.0.1:8000/docs`。

```bash
curl -N http://127.0.0.1:8000/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"query":"Noise cancelling headphones under $80","user_id":"local-user"}'
```

SSE 会依次返回会话信息、执行进度、结构化工具结果、文本 token、可选偏好更新和最终 `done` 事件。

## 项目结构

```text
backend/
├── api/       # FastAPI 路由与 SSE
├── agent/     # Router、编排器、回答生成器与工具
├── search/    # 查询理解、过滤、BM25/RRF、视觉检索
├── rag/       # Chroma、embedding、reranker、索引构建
├── store/     # SQLite 商品、购物车、会话与偏好存储
├── eval/      # 标注质量评测
└── llm/       # 模型 API 客户端适配器

client/AIShoppingGuide/
├── GuideView.swift
├── FrontendServices.swift
├── ProductDetailView.swift
├── ComparisonView.swift
├── CartView.swift
└── PreferenceView.swift

amazon_dense_10k/  # 本地 Amazon 原始数据，单独提供
scripts/       # 本地启动、停止、重启和开发脚本
```

## 验证

```bash
cd backend
../.venv/bin/python -m pytest -q
../.venv/bin/python -m eval.query_understanding_eval --rules
```

更多实现细节见 [系统设计文档](docs/系统设计文档.md)、[backend/README.md](backend/README.md) 和 [客户端说明](client/README.zh-CN.md)。

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
