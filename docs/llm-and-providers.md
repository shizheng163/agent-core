# LLM 客户端与 provider 配置

内核把「OpenAI 兼容」与「Anthropic 原生」两套 SDK 抽象成一个 `LLMClient`，
按模型名/端点路由，对上层只暴露统一的 `create()` / `stream()` 与归一化输出。

## LLMClient 路由

[llm/client.py](../llm/client.py)`::LLMClient` 同时持有 `AsyncOpenAI`（必有）与 `AsyncAnthropic`（能推导出端点时）。
每次调用按 `_route_dialect(model, base_url)` 判别走哪条 adapter：

- 端点含 `openrouter.ai` → openrouter（OpenAI 协议）
- 模型名含 `claude` / `anthropic` 且 anthropic client 已注入 → **anthropic 原生**（[anthropic_adapter.py](../llm/anthropic_adapter.py)）
- 其它 → **OpenAI 兼容**（[openai_adapter.py](../llm/openai_adapter.py)）

为什么 claude 走原生 SDK：经某些网关的 OpenAI 协议会丢 thinking blocks、且拿不到完整 cache 字段。
原生路径才能做 [prompt-caching.md](prompt-caching.md) 的多轮工具调用缓存。

### 统一输出契约

两条 adapter 的返回都归一成与 OpenAI ChatCompletion 同构的 `SimpleNamespace`：
`resp.choices[0].message.{content, tool_calls, reasoning_content, model_extra}` + `resp.usage`。
Anthropic 的 thinking blocks（含 signature）挂在 `model_extra["_anthropic_thinking_blocks"]`，
多轮严格回传（[llm/thinking.py](../llm/thinking.py)`::assemble_assistant_message`），否则下一轮 400 校验失败。

流式同理：两条 adapter 的生成器都 yield 统一的 `StreamEvent`（[llm/events.py](../llm/events.py)）：
`text_delta / reasoning_delta / tool_call_started / done`。上层 `stream_turn` 只认 StreamEvent，与 dialect 无关。

## thinking（扩展思考）

[llm/thinking.py](../llm/thinking.py)`::_build_thinking_kwargs` 按方言构造透传参数：

- **anthropic**：`{type: enabled, budget_tokens: N}`；但 Opus 4.7+ 起 display 默认 omitted 且废弃 budget_tokens，必须 `{type: adaptive, display: summarized}` 才返回思考摘要——这类模型 id 列在 [providers.yaml](../config/providers.yaml)`::adaptive_thinking_models`，`model_needs_adaptive_thinking()` 据此自动切。anthropic thinking 模式要求 `temperature=1.0`。
- **openai**：`{extra_body: {reasoning_effort: low/medium/high}}`（o 系列）。
- **openrouter**：`{extra_body: {reasoning: {effort: ...}}}`。

思考强度 `off/low/medium/high` 由档位默认（`models.thinking.<tier>`）或 per-agent 覆盖决定；CLI 用 `--thinking` / `/thinking` 设会话级强度。
启动可选 `health_check_thinking` 探测一次是否生效（仅 warn，不阻塞）。

## key 池

[llm/key_pool.py](../llm/key_pool.py)：按 provider 维度组织，配置在 `config/<provider>.keys.yaml`（gitignore）：

```yaml
keys:
  - { key: "sk-ant-xxx", alias: "agentcore-1" }
  - { key: "sk-ant-yyy", alias: "agentcore-2" }
```

- `acquire(provider)`：跨进程 `flock` 顺序抢一把空闲 key，全占用 → `KeyPoolExhausted`（不排队）。
- `acquire(provider, pin_key=...)`：把稳定标识（会话用 `cache_pin_key`）哈希钉到固定一把 key——同会话跨轮恒定保缓存命中，不同会话摊到多把。选中被占也不换（缓存命中优先于互斥）。详见 [prompt-caching.md](prompt-caching.md)。
- key 本体永不进日志，只 echo `alias`。

调用约定：`key = key_pool.acquire(provider)` → `build_llm_client(ctx, key_override=key.key, provider=provider)`。`build_llm_client` 不内建 key 池，key 必须由调用方注入。

## 配置体系

三类文件，用 `AGENTCORE_ENV` / `--env` 选环境组（[config/schemas.py](../config/schemas.py)`::load_config`）：

| 文件 | 入 git | 作用 |
|---|---|---|
| `config/settings.<env>.yaml` | 是 | provider 选择、模型档（fast/standard/heavy + thinking）、cache 配置 |
| `config/providers.yaml` | 是 | 每个 provider 的端点 / 可选模型 / 价表 / adaptive_thinking_models |
| `config/<provider>.keys.yaml` | **否** | key 池 |
| `.env` | **否** | 真密钥（默认无必需项；业务自行在 `Settings` 加字段） |
| `config/user_profile.yaml` | 否（可选） | 自由 dict，注入块A |

最小必需：`settings.<env>.yaml` + `providers.yaml` + `<provider>.keys.yaml`。
改 YAML 前先改 `config/schemas.py` 的 Pydantic model（校验失败 fail-fast）。

### 模型档与 per-agent 覆盖

`settings.<env>.yaml::models` 定义 `fast/standard/heavy` 三档具体模型 + `thinking` 默认 + `agents` 覆盖。
`ModelsConfig.resolve_agent(name)` 把档位别名/具体模型名解析成 `(model, thinking, tier)`，供 [run_agent](extending.md) 用。
CLI 单对话默认用 `--model`（缺省取该 provider 的默认模型）。

### 运行时切 provider

`build_llm_client(ctx, key_override=..., provider="openai")` 可按调用覆盖 provider，
端点从 `providers.yaml` 解析。CLI 的 `/provider <name>` 即据此在 openai↔anthropic 间切换（同时换 key 池）。

### 加一个 provider

1. 在 [providers.yaml](../config/providers.yaml)`::providers` 加一项：`openai_base_url`（必填）、`anthropic_base_url`（claude 走原生时填，否则留 `""`）、`models`、`pricing`、`adaptive_thinking_models`。
2. 建 `config/<provider>.keys.yaml` 填 key。
3. `settings.<env>.yaml::provider` 指向它（或运行时 `/provider` 切）。

### 加一个 env

复制 `settings.dev.yaml` 为 `settings.<env>.yaml` 改内容，用 `--env <env>` 选。env 名仅允许 `[a-z0-9_-]`。
