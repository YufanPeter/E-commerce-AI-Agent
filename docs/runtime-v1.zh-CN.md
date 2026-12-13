# 单回合多步购物任务

在 Amazon 目录下，可向 `/chat` 或 `/chat/stream` 提交以下请求。

```json
{"query":"Find three wireless headphones under $150, compare their battery life and noise cancellation, and recommend the best one for commuting."}
```

中文演示目录可试「帮我找三款 500 元以内的耳机，对比续航并推荐一款」。实际结果取决于目录中有多少符合条件的商品和可核实的参数。

## 分流与执行

- `runtime/planner.py` 用规则识别明确要求先搜索再比较的中英文请求，默认两款，可指定两款或三款。无需额外调用规划模型。单独搜索、对已有列表的比较、待处理追问和识别到的交易请求沿用原有路由。
- `runtime/engine.py` 在会话副本上运行推荐工具，按检索顺序读取商品详情，复用原有对比表和 SKU 选择逻辑。校验数量、ID 顺序、所选规格价格和已解析的预算。只发布最终通过校验的对比表。流式接口只发一次 `tool_result`。
- Composer 根据对比表解释差异。用户明确要求推荐时，提示模型给出有数据支持的选择。无模型时可按明确的最低价要求选择，其余用途只提供对比并说明限制。模型给出的理由仍需单独评测。
- 候选不足、缺少详情或价格不满足要求时，返回澄清消息，保留原商品列表。新一轮需要重新表达搜索条件。执行状态只存在于本次请求，不支持跨进程恢复。

## 排查与验证

查看同步回复或 SSE 的 `done` 中的 `trace.plan` 和 `trace.runtime`。后者记录任务 ID、候选 ID、每步耗时及状态。`completed` 表示已返回摘要或推荐建议，`comparison_only` 表示请求了推荐但没有生成建议。状态不评价推荐是否正确。

在 backend 目录运行以下离线测试。Amazon API 测试在临时目录构建三款手表和一款表带，关闭模型并禁止外部网络连接。

```bash
python -m pytest -q agent/tests/test_runtime_v1.py search/tests/test_amazon_catalog_en.py
```

V1 仅覆盖固定顺序的只读单品类任务。多品类预算分配、并行调度、重新规划和交易恢复仍在后续计划中。
