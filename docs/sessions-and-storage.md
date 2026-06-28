# 会话与存储

会话文件式落盘，跨天持久，单用户本机零外部依赖。实现：[orchestrator/chat/store.py](../orchestrator/chat/store.py)`::ChatStore`。

## 目录结构

```
chat_sessions/
  <session_id>/
    meta.json                 会话元数据（Pydantic SessionMeta）
    messages.jsonl            每行一条消息（OpenAI message 形状 + 私有字段）
    turns/<turn_id>.json      每回合调试包（system / context / 工具 I/O / usage / cost）
    images/<img_id>.<ext>     多模态附件（如有）
  _index.jsonl                列表/排序薄索引（每行一条 SessionMeta 摘要）
```

`session_id` 形如 `20260628_003829_729a_adhoc`（时间戳 + 随机 + 后缀）。

## SessionMeta

关键字段（[store.py](../orchestrator/chat/store.py)`::SessionMeta`）：

- `id / created_at / updated_at / env`
- `provider / model / thinking`：会话级 LLM 设置（`/model`、`/provider`、`/thinking` 改）。
- `cache_pin_key`：key 池粘附键（空 → 回退用 id）。**续接/分叉写父会话的键以复用缓存**，见 [prompt-caching.md](prompt-caching.md)。
- `title`：自动总结或默认名。
- `message_count` + 累计计量 `total_prompt_tokens / total_completion_tokens / total_tokens / total_cache_read / total_cost_usd / total_cost_rmb`（每回合 `append_turn` 累加）。
- 另有 `stock_code / stock_name / sector / report_id` 几个**可选空字段**：抽取时为最小化改写保留，CLI 不设。通用业务可无视，或当作「主体绑定」字段复用。

## 消息形状

`messages.jsonl` 逐行存 **OpenAI message 形状**（`role` / `content` / `tool_calls` / `tool_call_id`），加私有字段：

- `_ts`：落盘时间（`append_message` 自动补）。驱动重载时的「提问时刻」复原，见 [prompt-caching.md](prompt-caching.md)。
- `_turn_id` / `_msg_id`：回合 / 消息标识（`stream_turn` 的 `_persist` 注入）。
- `_anthropic_thinking_blocks`：Anthropic 思考块（含 signature），多轮严格回传用。
- `_ui_usage / _ui_cost / _ui_model`：终轮 assistant 附本回合用量+花费，重载历史时 footer 仍可显示。

`content` 为字符串或多模态块列表；图片以 `image_ref` 引用块存盘、按需展开成 base64。

## 读历史（load_messages 的几个态）

`load_messages(sid, *, for_engine, expand_images, inject_question_time, for_ui)`：

- **`for_engine=True`**：剥 `_ts/_turn_id/_msg_id/_ui*`（保留 `_anthropic_thinking_blocks`），得可直接喂回引擎的纯 OpenAI 列表。CLI 每回合用这个。
- **`inject_question_time=True`**：按每条 user 的 `_ts` 复原「提问时刻」hint（跨轮字节对齐保缓存）。须在剥 `_ts` 前做。
- **`expand_images=True`**：把 `image_ref` 读盘展开成 base64（喂模型用）。
- `for_ui=True`：列表展示瘦身（剥思考块、工具结果换预览），与 `for_engine` 互斥。

## 落盘时机

- 每条新消息：`stream_turn` 的 `persist` 回调 → `append_message`（自动补 `_ts`、累加 `message_count`）。中途断连保留已完成部分。
- 回合末：`persist_turn` 回调 → `append_turn`（写 `turns/<turn_id>.json` 调试包 + 累加 `SessionMeta.total_*`）。

## CLI 的会话操作

- `--new`（默认）：`create_session` 建新会话。
- `--resume <id>`：`get_meta` 载历史会话，沿用其 provider/model/thinking + `cache_pin_key`（缓存续上）。
- `--list` / `/sessions`：`list_sessions`（按 updated_at 倒序）打 id / 时间 / 标题 / 累计 token / 花费。
- `/new`：会话内开新会话。
- `/summary`：流式生成「交接摘要」（[summary.py](../orchestrator/chat/summary.py)），把当前会话浓缩成可带去新会话的开场白。

## 回合调试包

`turns/<turn_id>.json` 存该回合完整上下文：`system_prefix`/`system_dynamic`、喂模型的 `context`（图片已脱敏）、
每个 `tool_calls` 的 args+result、每轮 `usage`、`usage_total`、`cost`、`compaction` 信息、`final_content`、`error`。
排查「模型为什么这么答 / 缓存为什么没命中 / 工具传了什么参」时看这里。
