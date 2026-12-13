# CartPilot V2 实现方案

设计基线为 `feat/runtime-v1@7aa90b1`。已实现版本默认开启，可用 `CARTPILOT_RUNTIME_V2=0` 切回 V1。下文保留原始设计，实际字段以 `backend/runtime/contracts.py` 为准。V2 的验收目标是用户只描述购物需求和总预算，系统能自主拆解、搜索、验证组合，在首次结果不可用时定向修正，最终给出可核对的 SKU 方案或明确说明缺口。

## 运行与检查

在 backend 下运行 `python -m pytest -q agent/tests/test_runtime_v2.py`。离线测试固定模型边界，覆盖计划修复、预算回退、引用校验和两个 HTTP 接口。线上模式需要可调用的模型，并开启目录的 LLM 路由。用 `/chat` 或 `/chat/stream` 发送以下请求。

```json
{"query":"Find a mouse and laptop stand for at most $14 total and recommend the cheapest pair."}
```

检查 `trace.mode` 为 `runtime_v2`、`trace.plan` 初始图、`trace.runtime.steps` 各次尝试和 `patches` 定向修改。金额为最小货币单位。一次真实模型试跑中初始最低总价 1794，重搜鼠标后为 599 + 795 = 1394。候选和重规划行为可能随模型变化。

实际实现使用零起始品类索引，步骤参数直接放在节点上。每次最多四个品类、每类十二个候选，三个并发节点。调度阶段时限 60 秒，最多两次局部重规划。运行中的只读调用可能在取消后才返回，结果不再发布。仅支持单一币种的总预算，单品类对比两三款，组合在候选集中求解。评价节点读取详情内的评价，模型只能引用本轮候选证据。最终文案使用验证后的结构化数据和模板。无法核实的语义偏好仍可能导致只给对比或请求澄清。

## 1. 统一入口与 Intent Router

V1 的 `Agent._plan()` 先调用 `plan_shopping()`，匹配时构造 `IntentDecision("compare", ...)`，跳过 `_safe_route()`。这会漏掉隐含的多步需求，也会让正则误读的预算直接进入执行。V2 保留现有 Router 作为唯一的意图分流入口。沿用已有的确定性快捷路径、上下文处理和交易保护。

| 用户输入 | Router 输出示例 | 处理方式 |
|---|---|---|
| 找一款耳机 | recommend / single | 现有检索流程 |
| 比较刚才第一和第三款 | compare / single | 复用当前视图和位置参数 |
| 我每天坐地铁两小时，耳机戴久会疼，帮我结合评价选一款 | recommend / plan | 检索、舒适度证据、比较、选择 |
| 键盘和鼠标各一个，总共不超过 100 美元，优先静音 | recommend / plan | 两个独立检索分支，共享总预算 |
| 刚才第二款加入购物车 | cart / single | 保留 ToolPlan.validate 和现有交易流程 |
| 找两款并把便宜的加购 | clarify / single | 商品和规格尚未确定，先澄清或展示候选，不自动写入 |

### 建议改动

1. 在 `backend/agent/intent_router.py` 的 `IntentDecision` 末尾增加 `execution_mode: Literal["single","plan"] = "single"`。同步更新中英文路由提示词、两套函数 schema、解析、序列化和缓存版本。字段与 `args` 分离，避免被 `english_args()` 过滤。旧响应缺字段默认 single。工具名继续使用现有枚举，避免 `_settle_english()` 将未知工具重写为 recommend。
2. 在 `orchestrator.py::_plan()` 先保存进入本轮时的 pending 和视图版本，在 draft 上执行 `_safe_route()`，再按最终 decision 分流。英文分支可能清掉 pending，中文守卫可能替换 decision。进入本轮已有待处理动作、交易意图、不可用指代、图片专用流程均保持原路径。单独比较已展示商品继续用 compare。仅对合法的只读 plan 请求调用 Planner。保留原句，不能仅传可能丢失条件的 rewritten_query。
3. `ToolPlan` 增加可选 `runtime_plan`，与 V1 的 `shopping` 互斥。统一执行入口在原有 `ToolPlan.validate()` 之后分派。同步和流式共用计划与执行逻辑，`decide()` 只做决策，不启动节点。复杂请求的预取结果仅在搜索条件完全一致时复用。
4. 模型关闭、超时或计划格式无效时，仅在 V1 模板完整覆盖目标且预算、数量、否定条件均一致时降级，记录原因。多品类总预算不得退回普通单次搜索并宣称完成。对含歧义的请求返回具体澄清。修复 V1 联合句式对数字千位逗号的切分再启用该降级。

正常单步请求不增加规划模型调用。复杂请求在路由后增加一次规划调用，可单独统计路由误分与规划错误。Router 只判断需求类型和是否需要计划，不重复生成步骤。

## 2. LLM Planner 和计划契约

新增 `backend/runtime/contracts.py`、`llm_planner.py`。通过现有 LLM 客户端以函数调用返回结构化数据。输入为原句、路由结果、必要的已展示商品引用、用户明确偏好、目录币种、可用操作及参数 schema。模型不得生成商品 ID、价格、库存或任意可执行表达式。对已有商品只接受由服务端提供的引用。

将不可随重规划修改的任务目标和可变的步骤分开。显式约束保留原文片段，推断偏好不能升级成硬约束。以下是示例计划，操作名为 V2 内部接口。

> Find a keyboard and a mouse for at most $100 total. Prefer quiet models.

```json
{
  "goal": {
    "kind": "bundle",
    "items": [
      {"key": "k", "category": "keyboard", "quantity": 1},
      {"key": "m", "category": "mouse", "quantity": 1}
    ],
    "budget": {"scope": "total", "currency": "USD", "minor": 10000, "op": "lte", "source": "at most $100 total"},
    "preferences": ["quiet"],
    "required_output": "one_bundle"
  },
  "steps": [
    {"id": "ks", "op": "search", "item": "k", "args": {"query": "keyboard", "top_k": 5}, "deps": []},
    {"id": "ms", "op": "search", "item": "m", "args": {"query": "mouse", "top_k": 5}, "deps": []},
    {"id": "kd", "op": "details", "item": "k", "deps": ["ks"]},
    {"id": "md", "op": "details", "item": "m", "deps": ["ms"]},
    {"id": "b", "op": "bundle", "deps": ["kd", "md"]},
    {"id": "p", "op": "select", "deps": ["b"]}
  ]
}
```

每个 op 有独立的输入和输出类型，deps 引用上游结果。服务端生成 task_id、计划版本和执行上限。计划只描述业务步骤，强制校验、状态发布、澄清和最终文案由 Runtime 控制。即使模型漏写校验也无法绕过。单品类可生成 search → details → compare → select，若要求评价则并行提取 evidence 并在 select 前汇合。仅比较时允许 compare 为终点。

## 3. Executor 与 DAG Scheduler

保留 `runtime/engine.py` 作为入口。把 V1 中直接串联的代码拆成 `nodes.py` 的只读适配器和 `scheduler.py` 的依赖调度。模型只可使用注册表中启用的操作。

| 操作 | 复用与新增实现 | 输出 |
|---|---|---|
| search | 复用 RecommendTool 的单品类检索路径，关闭分支内的再次拆解，保留检索降级标记 | 有序候选、解析条件、缺口 |
| details | 复用 CompareTool.load_details，按 ID 关联，读取可售 SKU | 商品、规格、价格和库存 |
| evidence | 从 product_detail.py 提取只读证据函数，按商品和维度组织评价 | 商品 ID、证据 ID、来源及内容 |
| compare | 复用 compare_details 和已有 SKU 选择，同品类内构建表格 | 比较表和可引用的行 |
| bundle | 新增确定性组合求解器 | 可行组合与分项价格 |
| select | 最低价目标用规则，语义目标由模型从已验证候选中选择 | 选中引用、证据引用或无法选择的原因 |

### 状态和并发

- 扩展 `TaskState` 保存 goal、plan_version、节点状态、attempt、outputs、issues、replan_count、final_selection。与 `AgentSession.task` 的展示状态分开。显式生成 trace 摘要替代 `vars(state)`，不序列化完整详情、提示词或内部对象。
- 启动前做拓扑排序。每轮提交依赖均成功的节点，建议初始并发上限 3。节点状态为 pending → running → succeeded / failed / blocked / cancelled。失败仅阻断依赖节点，保留其他成功结果。无就绪且无运行节点时必须结束或进入修正流程。
- `RecommendTool` 调用 `remember_search()`，`CompareTool` 会写 comparison。每个节点使用独立 draft 和显式上游数据，不共享可变会话、SQLite 连接或线程上下文。按请求传播目录及语言上下文。调度器单点合并结果，按计划顺序展示，不能依靠线程完成顺序。
- 断流或取消时停止派发，丢弃迟到结果。发布前再次核对初始视图版本和回合有效性。由最终结果重建 draft 的 active_view、商品顺序和选中规格，只调用一次 `ToolPlan.publish()`。失败不覆盖上一次视图。

### 总预算的执行规则

每个品类先筛选正确品类、可售、满足硬约束的 SKU。用整数最小货币单位计算 `sum(unit_minor × quantity)`，区分严格小于和小于等于。总预算不平均分给各品类。对小规模候选按品类做有界枚举，用剩余各类最低价剪枝。先过滤不合规组合，再按有证据的偏好匹配度、总价和稳定 ID 排序。找不到组合只能说明当前候选不足，不能断言全库无解。

## 4. Validator 与 Replanning

建议在 `validators.py` 统一返回 `Issue(code, node_id, item, expected, actual, retryable)`。约束来源由服务端保留，每次重规划重新校验。

| 校验时点 | 必查条件 | 失败处理 |
|---|---|---|
| 计划生成后 | 对照原句核对预算范围、币种、数量、否定词和品类覆盖，检查白名单、参数、引用类型、重复 ID、环、孤立节点和终点 | 禁止执行无效计划，允许一次结构修复，仍有歧义则澄清 |
| 每个节点完成后 | 品类、数量、ID、SKU 归属、库存、价格、放宽过滤标志、证据来源 | 过滤错误候选，剩余不足时只修正受影响分支 |
| 选择完成后 | 各类数量、总价、硬约束、所选 ID 和证据引用真实有效 | 未选出具体商品不能记为推荐成功，保留可用对比 |
| 发布前 | 最终展示顺序与已选 SKU、价格、总价一致，视图版本未变 | 过期回合不发布 |

优先使用目录分类和结构化属性判断品类。证据缺失记为 unknown，硬约束无法核实的商品不得入选。对“戴久了疼”等语义偏好可由模型结合引用评估，金额、库存、ID 和权限由代码判断。

`replanner.py` 接收冻结目标、失败原因、已完成节点摘要和剩余尝试次数。超时先原参数重试一次。品类偏差、缺候选、证据不足或组合超预算时才请求模型给出局部修改。允许修改搜索词、扩大候选池、补取证据。禁止改变预算、数量、币种、明确排除项和写权限。重新验证整张图，使被修改节点及其下游失效，其他输入未变的成功节点直接复用。用计划指纹检测重复修正。建议每轮最多两次重规划，重复计划、没有进展或达到时限时停止并提出具体问题。

**示例轨迹，使用构造价格。** 键盘 72 美元、鼠标 35 美元，总计 107 美元。预算校验返回 `over_total_budget`，差额 7 美元。保留键盘，先扩大鼠标检索，按剩余 28 美元筛选。找到 24 美元鼠标后重算总价 96 美元，验证成功再发布。28 美元只适用于这次固定键盘的尝试。若仍无解，可改搜更便宜的键盘，不能永久锁定首次选择。

## 5. 回复、状态与验收

V1 的 `finish_composition()` 根据非空 picks 判定推荐完成，连“按价格选择”也能通过。V2 在发布前产出结构化 selection。Composer 只解释已选商品和证据，商品名称、金额、数量和合计从验证结果渲染。流式回复先完成选择验证，只发一次最终 tool_result，之后输出解释。若模型文案失败，使用已验证选择生成模板。仅比较任务可以正常完成，请求推荐却缺少依据时标为 comparison_only。分别记录执行是否结束和用户目标是否达成。

单品类沿用 compare 结果。多品类复用 recommend 的 products 和 groups 展示，新增可选 bundle 字段记录 item、product_id、sku_id、quantity、unit_minor、total_minor、currency。每组只展示最终选择，保持 products、groups 和 active_view 顺序一致。同步响应和 SSE done 都保留 trace.plan、trace.runtime，并增加版本、依赖、各次尝试耗时、校验错误、修正动作和复用节点。

### 建议按以下顺序合入

1. **路由与契约**。新增 V2 开关、中英文 Router 字段、计划解析和计划校验。验证普通搜索、已有列表比较、待选规格、购物车、隐含任务和路由超时。先用固定计划测试，不执行无效图。
2. **调度与只读节点**。先串行复现 V1，再开启独立分支并发。用屏障测试两条搜索能重叠、汇合节点等待所有依赖、完成顺序不影响视图、取消后不发布。
3. **组合与校验**。加入分品类 SKU 组合、结构化选择和证据校验。覆盖 72 + 28 恰好达标、严格小于 100、数量乘价、价格缺失、库存不足、不同币种、显示器误召 U 盘、“按价格选择”无具体 ID。
4. **定向重规划与接口联调**。断言 107 → 96 的轨迹中键盘只检索一次，鼠标两次，最终只发布一次。补测重复计划、耗尽次数、非法放宽预算、旧视图保护、同步与流式结果一致。
5. **真实模型验收**。使用同一商品快照分别跑明确多步、隐含通勤、组合预算、无法满足和普通单步请求。保存 Router 决策、结构化计划、节点产物摘要和最终 SKU。离线固定响应验证控制流，真实模型验证意图和计划质量，分别报告。
