# Structured Goal v1

[StructuredGoal](../backend/runtime/structured_goal.py) 表示一轮只读购物需求合并上下文后的快照。Amazon 的单步检索、条件追问和多步购物共用此契约。

## 示例

用户想比较 3 款通勤耳机、选 1 件并说明理由，总价不超过 100 美元，不要入耳式。上一轮的续航下限继续有效。

```json
{
  "schema_version": "1",
  "intent": "shopping",
  "objective": "fit",
  "currency": "USD",
  "total_budget": {"max_minor": 10000, "source": "explicit"},
  "scenarios": ["commuting"],
  "items": [{
    "category": "headphones",
    "source": "explicit",
    "quantity": 1,
    "conditions": [
      {"field": "feature", "operator": "exclude", "values": ["in-ear"], "source": "explicit"}
    ],
    "measurements": [
      {"attribute": "battery_hours", "unit": "hours", "minimum": 8, "source": "inherited"}
    ],
    "preferences": [{"value": "noise cancellation", "source": "inferred"}]
  }],
  "expected_output": {"comparison": true, "selection": true, "explanation": true, "alternatives": 3}
}
```

## 字段约定

- intent 表达购物、调整、相似商品、配件或选购指南。购买建议属于只读购物。交易、会话控制和写入授权继续由各自协议管理。
- objective 区分浏览、仅比较、匹配需求、性价比和最低价。比较后选一款用 fit、value 或 cheapest 并声明 comparison 和 selection。cheapest 可只按价格列出选项。未指定展示数量时省略 alternatives，不填检索 Top-K。
- explicit 来自本轮用户，inherited 来自仍有效的历史要求，inferred 为模型推断。推断品类仅是建议项，不能挤掉必需品。偏好按优先级排列，顶层适用于全局，单品内仅作用于对应分支。模型推断不能作为排除条件、数值限制或预算。
- 金额用整数分。total_budget 约束整套商品，unit_price 约束单件，target_minor 只表示期望价。默认含边界，严格低于使用 max_inclusive=false。无总预算显式填 null。
- 同一 include 的值任选其一，exclude 排除其中任一值，不同条件同时成立。兼容设备与商品本身型号分开。测量使用[目录规范单位](../backend/db/amazon_numeric_attributes.json)，上下限均包含边界。涉及未支持的单位或歧义时保留问题，不静默删除要求。
- clarification_questions 非空时先澄清，调用方读取 needs_clarification。空品类列表只允许出现在待澄清目标中。遇到条件冲突应重新提取或询问用户。
- 理解层负责来源核实与历史条件撤销。Planner 读取目标，单独生成步骤。用户更改要求才生成新快照。运行时容量、检索策略和重规划不修改目标。最终发布时还要核对实际商品、选择、解释和证据。

## 验证边界

在 backend 目录用 StructuredGoal.model_json_schema() 获取结构定义，用 StructuredGoal.model_validate_json(payload) 解析模型或检查点的 JSON。跨字段校验在 Python 侧执行。严格模式下 Python 字典需要使用元组表示集合。版本不匹配时拒绝加载。

契约可以检查数据内部一致性，无法仅凭结构判断大模型是否漏读原文。当前执行适配层保留原始快照，供约束复核和恢复使用。

## 独立意图理解实测

在 backend 目录运行以下命令。第一条跑内置中英文场景，第二条将每个参数作为同一对话的下一轮；都会调用项目配置的真实主模型并产生用量。

```sh
CARTPILOT_CATALOG=amazon python -m eval.goal_understanding
CARTPILOT_CATALOG=amazon python -m eval.goal_understanding '找个手机壳' 'iPhone 14，不要透明的' '预算改成 15 美元'
```

每行 JSON 包含模型、轮次、耗时、尝试次数和目标或错误。默认值省略。仅传递上轮已校验目标，若失败则终止该组对话。工具不调用线上 Router、Planner、商品库搜索或交易动作。脚本仅采集，不把结构校验当作语义评分。

## 价格强度与追问策略

价格区间中的 min_minor、max_minor 表示必须满足的范围。preferred_min_minor、preferred_max_minor 是用于排序的期望范围，可以超出；target_minor 表示接近某个价位。期望上限和绝对上限可同时存在。包含边界的标志只作用于硬条件。单件期望最低价不参与总预算的最低成本核算。

clarification_questions 仅保存无法继续时必须询问的问题。optional_questions 用于可能改善结果的补充问题，调用方不应因此暂停任务。两个字段都可为空，界面不必一次展示全部可选问题。

运行 `CARTPILOT_CATALOG=amazon python -m eval.goal_policy` 调用真实模型，输出逐轮预期与检查结果。仅检查是否阻塞、硬上限和期望上限的金额；不检查金额的作用域、边界或最终推荐效果。模型只会看到当前提问与先前目标，不会收到测试标签。

## Phase 4A 统一目标入口

[路由](../backend/agent/orchestrator.py) 先判断操作类型。开启 V2、LLM 路由和目录语言解析后，普通购物请求通过[目标理解](../backend/agent/goal_understanding.py) 合并当前输入、上轮目标、检索条件和可见商品。简单搜索走 goal_search，默认返回 5 款，明确指定数量时最多展示 20 款。换一批复用目标并排除已展示商品。比较和多品类走 runtime_v2。历史记录、按位置操作、交易沿用专门工具。

[查询编译](../backend/search/goal_query.py) 从目标构造筛选条件，搜索词可补充召回信号。检索按库存、单价、数量、设备兼容性和属性过滤，再排序。展示价来自符合条件的 SKU。设置 CARTPILOT_STRUCTURED_GOAL=0 可回退。

## Phase 4B 验证与纠正

[验证器](../backend/agent/goal_verification.py) 校验币种。只有一个明确金额且可唯一对应到已有硬上下限时，才直接修正包含边界的标志。软预算用于排序。多品类、数量、金额异常或撤销条件等情况触发独立模型复核。目标不合格时最多重建一次，仍无法确认则澄清。适配特定型号的配件会检查设备信息。

在 trace.understanding 下查看 attempts、verification、errors、boundary_correction，结合 trace.structured_goal 查看最终约束。模型抽取、复核和目录属性都可能有遗漏。

## Phase 4C 分批规划与共享预算

[目标转换](../backend/runtime/goal_binding.py) 保留结构化快照。单品比较支持两到三款，多品类支持一套、最多十二类，每类最多十件。五类起由[规划器](../backend/runtime/llm_planner.py) 均衡分批，每批最多四类，分别生成 StepGraph。局部节点验证后重新编号，合并为一张 DAG，只保留一次全局组合与选择。查询 trace.planning_batches、trace.plan 和 trace.runtime 可还原过程。重规划只能修改搜索分支，恢复时复用已保存的目标与计划。

[组合选择](../backend/runtime/bundle.py) 对四类以内穷举，对更大任务使用束搜索。中间层最多保留 256 个部分组合，包括低价和高价路径，最终保留最多 8 套。选择前复核 SKU、库存、去重和总预算。剪枝可能漏掉可行解或最优解。目录未收录的品类直接指出并请求调整。

[验证记录](phase4-validation.zh-CN.md)
