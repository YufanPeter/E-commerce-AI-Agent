# Agent 回合管理与状态恢复

同一个会话可以交替调用 `POST /chat` 和 `POST /chat/stream`。客户端保存服务端返回的 `session_id`，用 `turn_id` 关联一次执行，用 `revision` 判断服务端已经保存到哪一版。商品序号则由 `ShoppingTask.active_view.version` 约束，这个版本只表示列表变化。

## 一轮请求如何执行

1. [SessionTurnGate](../backend/api/turns.py) 为当前会话分配执行权。即使请求没有传会话 ID，服务端也会先生成 ID，再读取快照。
2. [API](../backend/api/main.py) 载入用户偏好与历史线索，并处理用户主动声明的长期偏好。
3. [Agent](../backend/agent/orchestrator.py) 在任务副本上路由。[ToolPlan](../backend/agent/execution.py) 检查列表版本、加购位置和写入资格。工具返回可序列化的有效结果后，才把新任务交给当前会话。离线路由失败、工具异常和无效结果保留原任务。
4. [流式状态处理](../backend/agent/turn_state.py) 按实际发出的卡片修正顺序。新搜索在首张卡片发出前中断，恢复此前的整份购物任务，包括预算、焦点、待选规格和已看商品。只发出了部分卡片时，保留新条件和这些卡片。已交付的购物车变更继续有效。
5. [SessionStore](../backend/store/session_store.py) 比较读取时的版本，成功后在同一事务里保存会话、递增版本、写入 `agent_turns`。SSE 在提交成功后才发送 `done`。同步响应把版本和回合 ID 放在 `trace` 中。

## 并发、断连与重试

- 同会话的新请求先等待前一轮。前一轮卡在可中断的阶段时，新轮接管并补入未完成的问题。旧轮不能再保存，也不能启动购物车写操作。
- 正在写购物车或保存会话时，新请求等待超时会收到冲突。同步接口返回 HTTP 409，已打开的流发送 `error`。客户端应先重新获取购物车和会话状态。
- 重置清空聊天历史、购物任务和回合日志，同时递增版本。重置不撤销已发生的交易，也不清除独立的长期偏好。
- [CartStore](../backend/store/cart_store.py) 在 SQLite 写事务里读取和校验购物车，再写订单并移除对应行。多个商品却没有指定目标时，删除或改数量会先追问。如果用户在其他页面改过购物车，旧序号对应的请求会返回最新快照，等待用户重新选择。
- 直接修改购物车、结算以及 Amazon 对话购物车工具支持可选的 `Idempotency-Key` 请求头。同一操作的网络重试应复用同一键，新操作使用新键。回执与购物车变更原子提交，重复结算会返回原订单和最新购物车。聊天中的键按用户与会话区分，保护工具副作用，不缓存整段模型回复。键值最长 128 个字符。

## 部署与排障

首次启动会给已有 `agent_sessions` 表补上 `revision`，保留原记录。可在当前商品库中查看某次对话的提交记录。

```sql
SELECT revision, turn_id, status, tool, action, view_version, created_at
FROM agent_turns WHERE session_id = ? ORDER BY revision;
```

单进程内协调等待与接管。SQLite 版本检查能阻止跨进程的旧快照覆盖，但多进程之间不共享回合执行权。购物车仍沿用单用户演示模型。购物车事务、会话提交和长期偏好更新各自独立。进程在购物车提交后异常退出时，用原键重试并重新读取购物车。数据库包含聊天、交易和操作回执，需要按用户数据管理。

## 回归验证

在项目根目录执行以下命令。测试会创建独立的 SQLite 临时库，Amazon 英文用例使用模拟路由和真实工具。

```bash
cd backend
../.venv/bin/python -m pytest -q agent/tests/test_execution.py agent/tests/test_stream_interrupt.py \
  agent/tests/test_shopping_task.py agent/tests/test_orders.py api/tests/test_turn_lifecycle.py \
  api/tests/test_stream_disconnect.py api/tests/test_api.py store/tests/test_session_store.py \
  search/tests/test_amazon_catalog_en.py
```

## 停止回复时确认已展示的商品

iOS 在流式请求中传入 `confirm_display: true`。当首个 `session` 事件含有 `display_ack: true` 时，用户停止回复或流意外断开后，客户端将已加入当前消息的商品 ID 按卡片顺序发给 `POST /chat/display`。例如

```json
{"session_id":"s","turn_id":"t","product_ids":["p2","p1"]}
```

客户端先在本地保存确认，网络失败时在同一会话下次提问前重试。服务端只校正最近一次支持确认的搜索。即便服务端已经发出 done，也能处理客户端仍在逐张展示的情况。空数组恢复搜索前的购物任务。确认会同步更新对话历史和商品列表，递增会话 revision，不新增对话回合。重复或过期的确认返回 applied=false。重复商品或列表外商品返回 422。会话忙时返回 409，可重试。购物车交易不受影响。
