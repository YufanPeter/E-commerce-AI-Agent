# Runtime V4 首版运行预算与评估

多步文本购物任务自动输出 `trace.v4`。同步取响应的 trace，SSE 取 done 事件。详细计划、每步耗时、失败原因和搜索调整仍在 `trace.plan`、`trace.runtime`。普通单步搜索和交易不进入此评估。

| 环境变量 | 默认 | 口径 |
| --- | ---: | --- |
| CARTPILOT_RUNTIME_SECONDS | 60 | 路由开始至工具执行结束的时间窗口。规划调用和调度器协作检查，不能强制中断已发送的外部请求。 |
| CARTPILOT_RUNTIME_NODES | 64 | 每次尝试实际提交的节点数，含重试，不含被阻塞或恢复复用的节点。 |
| CARTPILOT_RUNTIME_CALLS | 32 | 每次尝试经 llm_planner.ask 发起的逻辑调用上限，包含规划、重规划、排序与证据审核。 |
| CARTPILOT_RUNTIME_REPLANS | 2 | 同一任务累计允许的计划修订次数，设为 0 可禁用修订。 |

限额为正整数，重规划次数可为零。时间、调用和节点预算在恢复时刷新。购物金额单独由 Goal 校验。预算耗尽不会发布尚未完成的选择。上限适用于调度和逻辑调用，不保证供应商停止计费。

## 采集和复核

启动后端前可设置 `CARTPILOT_RUNTIME_JSONL` 为可写文件的绝对路径。默认不落盘。按当前单进程部署，每次执行追加一条摘要，不写入用户原文或商品详情。文件需自行轮转。也可每行保存一份完整 /chat 响应再汇总。

在 backend 下执行

```sh
python -m eval.runtime_v4 /tmp/cartpilot-runtime.jsonl
python -m pytest -q agent/tests/test_runtime_v4.py agent/tests/test_runtime_v3.py
```

按 attempt_id 去重，忽略重放。完成率只计 completed，降级比较单列。恢复率仅统计进入恢复流程的尝试。任务跨尝试通过 task_id 关联。进程崩溃、客户端在执行前断开等没有输出摘要的尝试不会进入分母。延迟不含答案生成。tokens 仅汇总供应商返回的 total_tokens，缺失次数见 unmetered_calls。路由、嵌入、检索服务、答案生成及内部重试费用未覆盖。完成率不衡量推荐内容是否正确。
