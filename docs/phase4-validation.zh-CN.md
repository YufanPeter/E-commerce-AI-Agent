# Structured Goal Phase 4 验证记录

2026-12-14 · 后端 Agent 与本地 Amazon 目录。使用真实模型调用 Agent.handle_turn，检查 trace、工具输出和会话状态。以下为开发过程中分场景复测的样本，未覆盖 iOS UI，也不能据此估计总体推荐成功率。

## 4A / 4B 单步、追问和约束

| 输入或操作 | 观察结果 |
| --- | --- |
| Show me smartwatches under $19.99. | goal_search。模型给出含边界，验证器将 max_inclusive 修正为 false。只返回 $18.98 和 $18.44。 |
| Now include the ones at $19.99 too. | refine 继承品类，max_minor 仍为 1999，允许等价，返回 5 款，其中 3 款为 $19.99。另一会话反向修改，5 款变回 2 款。 |
| 预算收紧到低于 $1，再要求换一批 | 两轮均为空，换一批复用目标，没有自动放宽预算。 |
| 中文跑步手表，预算从 30 美元以内调到 50 美元 | 复核保留跑步场景，两轮各 5 款，最高展示价分别为 $29.99 和 $44.99。 |
| Find a phone case for my iPhone. | 先询问具体型号。补充 iPhone 13 并排除透明后，目标包含设备和透明相关排除词，返回 5 款。未人工核验实物材质。 |
| U 盘至少 128GB，最好低于 $15，排除 Kingston | 容量和品牌为硬条件，1500 写入 preferred_max_minor。5 款价格 $9.99–$13.56，没有 Kingston。 |
| Compare two headphones and tell me which to buy. | 路由到多步 DAG，状态 completed。 |

## 4C 多品类与失败路径

中文请求「给我搭配一套最便宜的办公用品，包括鼠标、笔记本支架、U盘、充电头和咖啡杯，总计不超过 50 美元。」

1. 模型识别 5 个明确品类，复核数量、品类覆盖和预算作用域。
2. planning_batches 分成鼠标、支架一批，U 盘、充电头、咖啡杯一批。
3. 各分支搜索和加载详情，全局组合汇总 $5.99 + $7.95 + $4.00 + $5.99 + $7.91 = $31.84。完成一次最终选择。

| 变化 | 实际结果 |
| --- | --- |
| 加入 USB 线，6 类总价低于 $100 | 3 + 3 分批，6 类完整返回，合计 $36.70。 |
| 五类总预算降至 $15 | 候选最低合计 $31.84。两轮重规划仍超预算，最终 over_budget，未发布超支清单。 |
| 用台灯替换充电头 | USB drive 对齐 USB Flash Drives。仅 Desk Lamps 无法匹配，直接澄清，没有重复重规划。 |
| 8 类，中途只允许 4 个节点 | 离线 API 测试使用模拟商品、真实调度和 SQLite。重开数据库并用同一请求键恢复，8 个搜索各执行一次，两批计划各生成一次。 |

5–12 类逐个验证规划、序列化和全局索引。每类构造 12 个不同候选，以最低价为目标，每个规模运行 5 次。仅计本机组合函数耗时，不含模型、检索和网络。

| 品类数 | 搜索方式 | 中位耗时 |
| --- | --- | --- |
| 4 | 穷举 | 80.2 ms |
| 6 | 束搜索 | 41.9 ms |
| 8 | 束搜索 | 75.5 ms |
| 12 | 束搜索 | 160.4 ms |

12 类各选 1 件，最低合计 1200 分。上限为 1200 分时通过，严格低于 1200 分时拒绝。大组合采用近似搜索，无法保证全局最优。

## 测试环境与复现

在 backend 目录使用项目虚拟环境运行。

```sh
python -B -m pytest -p no:cacheprovider -q
RUN_E2E=1 python -B -m pytest -p no:cacheprovider -q agent/tests/test_e2e.py
CARTPILOT_STRUCTURED_GOAL=0 RUN_E2E=1 python -B -m pytest -p no:cacheprovider -q agent/tests/test_e2e.py -k 'recommend_happy or multi_turn_refine'
```

- 默认套件 1,032 项通过，7 项跳过。重点见 [Phase 4 测试](../backend/agent/tests/test_phase4.py) 和[目录检索测试](../backend/search/tests/test_catalog_search.py)。
- 单独开启 7 项旧 demo 目录端到端测试，5 项通过。test_recommend_happy 的精华检索为空，本机 demo 两个 Chroma 集合均为 0 条，百炼嵌入请求返回 400。test_multi_turn_refine 对「再便宜点」预期 recommend，实际为 refine。关闭 Structured Goal 后两项仍失败。保留了原测试断言。
- 主要实测隔离图谱、向量和重排，使用真实模型、目录筛选和词法召回。另对跑步手表和 U 盘开启完整通道复测。Neo4j 本地端口拒绝连接，百炼返回账户状态错误，备用重排出现 429 或超时。降级后两次分别有 16 和 34 个候选，各展示 5 款。图谱过滤和证据透传仅用模拟图谱验证，未测得线上图谱与向量的增益。
