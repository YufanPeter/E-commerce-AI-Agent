# CartPilot

**基于商品目录的多模态 iOS 智能导购 Agent。**

[English](README.md) · [后端文档](backend/README.md) · [客户端文档](client/README.zh-CN.md)

CartPilot 将自然语言购物需求转化为有商品依据的推荐、对比与购物车操作。项目由原生 SwiftUI 客户端、FastAPI Agent 后端、混合检索和持久化购物状态构成，曾获字节跳动 AI 全栈挑战赛 Outstanding Project Award。目前默认使用英文 Amazon 商品快照。

## 架构

```mermaid
flowchart TD
    Client["SwiftUI · 文字 / 语音 / 图片"] --> API["FastAPI · REST + SSE"]
    API --> Turn["会话轮次协调"]
    Turn --> Router["意图路由"]
    Router --> Exec["校验与工具执行"]
    Exec --> Search["商品检索"]
    Exec --> Actions["对比 · 详情 · 购物车 · 记忆"]
    Search --> Filter["SQLite 硬约束筛选"]
    Filter --> Recall["BM25 + 可选向量 / 图谱"]
    Recall --> Rank["排序融合 + 可选重排"]
    Rank --> Exec
    Filter --> DB[("SQLite 商品与用户状态")]
    Actions <--> DB
    Exec --> Composer["回答生成"]
    Composer -->|"商品卡片与流式事件"| API
```

- **Agent 执行：** 模型负责理解需求、选择工具；后端基于当前商品视图校验参数，在独立会话草稿中执行并发布有效结果。轮次协调器保护并发购物车写入，并在流式中断时同步实际展示的商品顺序。
- **检索：** SQLite 决定商品是否满足预算、品牌和已支持属性等硬条件；词法、可选向量及图谱提供候选和证据，再融合排序。
- **上下文与记忆：** 分离当前购物约束、已展示商品和长期偏好，支持多轮商品指代与偏好查看、确认、拒绝及撤销。
- **降级能力：** 可选语义服务不可用时使用剩余检索通道；离线规则与关键词支持基础单轮查询。

## Amazon V2 商品目录

数据来源：[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/)（UCSD McAuley Lab）。

| 商品 | 叶级类目 | 模拟 SKU | 覆盖范围 |
| ---: | ---: | ---: | --- |
| 10,270 | 85 | 61,708 | 美妆护肤、数码电子、服饰运动、家居厨房 |

默认使用英文及美元。价格、库存与结算基于快照或模拟数据，不会提交真实 Amazon 订单。预处理后的数据及生成索引不纳入 Git，需要单独准备；旧中文 `data/` 仅作为回归测试目录。

## 本地运行

**环境：** Python 3.10+（建议 3.11/3.12）；原生客户端需要 macOS、Xcode、iOS 17+。

```bash
git clone https://github.com/YufanPeter/E-commerce-AI-Agent.git
cd E-commerce-AI-Agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
```

### 1. 准备商品目录

将已预处理的 `amazon_dense_10k/` 放在项目根目录，或准备已有的 `backend/storage/amazon/v2/catalog.sqlite3`。首次离线导入（不调用付费模型验证属性）：

```bash
(cd backend && python -m store.import_amazon --skip-verification)
```

如需模型验证属性及构建向量索引，配置凭证后改用 `bash scripts/build_amazon.sh`。导入程序不会覆盖已有数据库。自定义路径与 Docker 部署见[后端文档](backend/README.md#setup)。

### 2. 配置与启动

复制 `.env.example` 为 `.env`，配置 DeepSeek、DashScope 或 Ark 对话模型。嵌入、重排、图谱和视觉功能有各自配置要求。

```bash
./scripts/start_backend.sh
curl http://127.0.0.1:8000/health
```

无模型凭证时，可运行基础关键词查询：

```bash
CARTPILOT_AMAZON_LLM=0 USE_RERANK=0 CARTPILOT_GRAPH=0 ./scripts/start_backend.sh
```

此模式不提供完整多轮导购能力。配置兼容视觉模型并启用 `CARTPILOT_AMAZON_VISION=1` 后，可从图片提取英文搜索描述。

### 3. 使用 API 或 iOS 客户端

```bash
curl -N http://127.0.0.1:8000/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"query":"Find smartwatches under $80, no watch bands","user_id":"local-user"}'
```

API 文档：`http://127.0.0.1:8000/docs`。

```bash
open client/AIShoppingGuide.xcodeproj
```

选择 iPhone 模拟器并运行。默认后端地址为 `http://127.0.0.1:8000`，可在 Xcode Scheme 中使用 `BACKEND_BASE_URL` 覆盖。详见[客户端指南](client/README.zh-CN.md)。

## 评估

评估体系分别验证意图理解、工具路由、检索质量、记忆和端到端延迟；开发集用于调优，测试集用于报告。

```bash
cd backend
../.venv/bin/python -m pytest -q
../.venv/bin/python -m eval.query_understanding_eval --rules --split test
../.venv/bin/python -m eval.retrieval_ablation_en --stages bm25 --split test
```

后两项需要已准备好的 Amazon 目录，但无需付费模型调用。其他评测模式可能需要模型凭证或可选服务。详细命令见[后端评测文档](backend/README.md#evaluations)。

迁移验证（2026-12-19）：使用测试模型配置运行离线回归测试，822 项通过、21 项跳过；受限环境无法运行本地监听端口相关测试，已排除。本结果不代表真实线上推荐准确率。

## 仓库结构

```text
backend/
  agent/       意图路由、执行、工具、回答生成、记忆
  api/         FastAPI、SSE、轮次协调
  search/      目录解析、硬约束、词法与混合检索
  rag/         向量索引与重排
  graph/       可选知识图谱
  store/       商品目录与购物状态
  eval/        检索、路由与延迟评估
  evals/       记忆与回答评估
client/        SwiftUI iOS 客户端
data/          旧版回归测试目录
deploy/        Docker 与部署配置
scripts/       数据构建与后端启动
docs/          设计与工程文档
```

## 项目状态

主分支保留 Amazon 迁移后的导购 Agent 基线；后续多步 Runtime 与检索实验位于独立实验分支，不影响基线运行。

- [轮次生命周期与状态管理](docs/agent-turns.zh-CN.md)
- [工程演进路线（历史设计记录）](docs/agent-engineering-roadmap.zh-CN.md)
- [早期比赛版界面截图](assets/demo_pic.png) — 使用旧中文目录，并非当前英文 Amazon 界面。

## 许可证

[MIT](LICENSE)。Amazon 来源数据仍遵循其原始使用条款。
