# 成本与 token

内核每个回合都算 token 用量与花费，打进终端 footer，并累加进会话。无外部账单依赖——纯靠本地价表估算。

## token 归一化

各 provider 的 usage 字段命名不同。[llm/pricing.py](../llm/pricing.py)`::normalize_usage(resp)` 统一成：

```
prompt_tokens / completion_tokens / total_tokens
cache_read       # Anthropic cache_read_input_tokens / OpenAI prompt_tokens_details.cached_tokens
cache_write      # Anthropic cache_creation_input_tokens（5min 写）
cache_write_1h   # Anthropic cache_creation_1h_input_tokens（1h 写）
```

`stream_turn` 每轮把归一化 usage 累加进 `usage_total`，回合末随 `events.usage` 事件发出。

## 进程级累计

[llm/token_stats.py](../llm/token_stats.py) 在每次 LLM 调用后 `record(model, prompt, cached, completion, cache_write, agent_label)`，
按模型 / 按 agent 累计（含缓存命中率）。`snapshot()` 导出汇总，供需要时观测。

## 计价

[llm/pricing.py](../llm/pricing.py)`::compute_cost(usage, model, provider=None)` → `{"usd": float, "rmb": float}`：

- 价表来自 [providers.yaml](../config/providers.yaml)`::providers[provider].pricing[model]`（美元 / 每 100 万 token，input/output 分开）。
- **输入分段计价**：未缓存全价输入 + 缓存写入（5min 1.25×、1h 2.0×，按 `cache_write` / `cache_write_1h` 拆）+ 缓存命中读 0.1×。
- **输出**按 completion 全价。
- USD→CNY 用 `providers.yaml::usd_to_rmb`。
- 价表缺该模型 → 返回 0（优雅降级，不抛）。

缓存命中（`cache_read` 大、`cache_write` 仅首轮大）会显著拉低成本——这正是 [prompt-caching.md](prompt-caching.md) 的收益，footer 据此可见。

## 终端 footer 与会话累计

CLI 在每回合末的 `usage` 事件里打：

```
tokens: in=… out=… cache_read=… cache_write=… | $0.0081 / ¥0.058 | <model>
```

同时 [store.py](../orchestrator/chat/store.py)`::append_turn` 把本回合 usage/cost 累加进 `SessionMeta.total_*`
（`total_prompt_tokens / total_completion_tokens / total_tokens / total_cache_read / total_cost_usd / total_cost_rmb`），
`--list` / `/sessions` 可见每会话累计花费。

## 验证缓存省了多少

同一会话内一轮触发多次工具迭代 + 连续追问，看 footer：第 2+ 轮 `cache_read` 应显著 > 0、`cache_write` 仅首轮大额。
`--resume` 续问继续命中（说明 `cache_pin_key` 继承生效）。
