# CLAUDE.md — agent-core

通用多轮对话 Agent 内核：流式多轮 ReAct + 工具调用 + 运行时 skill + 长期记忆 + 多 provider + token/账单 + CLI。
从 AlphaRadar 抽取剥离而来。技术栈：单进程 asyncio。业务以 **skill + tool（+ 未来 MCP）可插拔**挂在内核外。

## 硬约束（别做 X，改用 Y）
- 别 LangChain/LangGraph/CrewAI，业务也别直接 `from openai|anthropic import` → 走 `llm.LLMClient`
  （provider 由 `settings.<env>.yaml::provider` 选，base_url 从 `config/providers.yaml` 解析；
  `build_llm_client(provider=)` 可按调用覆盖，实现运行时切 provider）
- 别让 tool 同步阻塞外部 SDK / 网络 → 一律 `await asyncio.to_thread(...)`（见 `tools/demo/*`）
- 别把 API key 写进 `.env` → 走 `config/<provider>.keys.yaml`（文件名前缀即 provider，gitignore，key 池）
- `.env` 只放真密钥（业务自行在 `config/schemas.py::Settings` 加字段）；base_url/provider/模型档/缓存全在 `settings.<env>.yaml`，用 `AGENTCORE_ENV`/`--env` 选组
- 入口跑完即退（CLI REPL 是交互前台；别在内核里加常驻 cron / while True）

## 加 tool（连带步骤，最容易漏）
1. 写 `tools/<name>.py`（或 `tools/demo/<name>.py`）：同步核心 `_sync_*` 做阻塞 I/O，`@register_tool` 的 async 包一层 `await asyncio.to_thread(...)`；返回统一走 `tools/_common.py` 的 `ok(...)/fail(...)`。
2. 在 `tools/__init__.py` 加一行 `from . import <name>`（import 即注册）。
3. 让模型用得到：加进 CLI `--tools` 白名单，或 `orchestrator/chat/chat_engine.py::DEFAULT_TOOL_NAMES`。
4. 缓存 TTL：在 `config/settings.<env>.yaml::cache.tool.tools` 按数据时效声明（实时/本地/纯计算 `{enabled: false}`，联网短 TTL，静态长 TTL）。

## 加 runtime skill（无需改代码，自动发现）
- 建 `.claude/skills/<name>/SKILL.md`，frontmatter 必含 `name` / `description` / `runtime: true`。
- `tools/skills.py` 自动发现：`list_skills` 列出、`read_skill` 读正文；`description` 经 `prompt/assembly.py` 注入块A，让模型「知道有哪些 skill、何时该读」。
- 不标 `runtime: true` 的 SKILL.md = dev-only，不暴露给运行时 LLM。
- `.claude/skills/` 入 git、随仓部署。**别新建 `knowledge/` 之类并行知识库**。

## 改 YAML 先改 schema
改 `config/*.yaml` 前先改 `config/schemas.py` 的 Pydantic model（校验失败 fail-fast），再改 YAML。

## 双块 prompt 缓存铁律（多 provider 的核心价值）
- 块A = `system_prefix`（`prompt/assembly.py::build_system_prefix`）：**跨会话字节恒定**，
  **严禁**混会话级动态数据（日期/主题/会话 id）。动态留块B（`build_system_dynamic`）。
- 当前时刻不进块B：随每条 user 消息尾隐藏注入（`format_question_time_hint`），历史轮按 `_ts` 复原 → history 跨轮命中缓存。
- 多轮工具调用 cache control 全在 `llm/anthropic_adapter.py`（`_tag_last_message_cache` 让 turn 内多轮工具迭代命中已写前缀；`_tag_anchor_message_cache` 锚定压缩稳定区；`_build_system_blocks` 排 1h/5m TTL）——**改这块前先读懂，别简化**。
- CLI 透传 `cache_ttl=("1h" if cache.conversation_cache_1h else None)` 进 `stream_turn`，并按会话 `cache_pin_key` 经 `key_pool.acquire(pin_key=...)` 钉同一把 key（**Anthropic 缓存桶按 key 隔离，换 key 即全冷**；续接/分叉须继承父会话 pin_key）。

## 采信闸 / 离线评测（v1 未实现，留接口）
`cli.py::on_turn_complete(bundle)` 是 post-turn 钩子（默认 no-op）：未来在此对模型输出做可信度标记/评测样本采集，**不拦截**已展示输出。`bundle` 是 `stream_turn` 落盘的回合调试包（system/context/tool_calls/usage/cost）。

## 文档地图（遇到 X → 读 docs 篇 + 源文件）
子系统详细文档在 [docs/](docs/)（[docs/README.md](docs/README.md) 是索引）。速查：

| 主题 | docs 篇 | 源文件 |
|---|---|---|
| 内核分层 + 一个回合的数据流 | [architecture](docs/architecture.md) | `orchestrator/chat/chat_engine.py::stream_turn`、`cli.py` |
| 双块 + 多轮工具调用 cache control ⭐ | [prompt-caching](docs/prompt-caching.md) | `llm/anthropic_adapter.py`、`prompt/assembly.py`、`orchestrator/chat/compaction.py` |
| 多 provider 客户端 / thinking / key 池 / 配置 | [llm-and-providers](docs/llm-and-providers.md) | `llm/{client,openai_adapter,anthropic_adapter,thinking,key_pool}.py`、`config/*` |
| token 计量 / 计价 | [cost-and-tokens](docs/cost-and-tokens.md) | `llm/{token_stats,pricing}.py` |
| 工具注册/执行 + skill 机制（加 tool/skill） | [tools-and-skills](docs/tools-and-skills.md) | `tools/{registry,skills,memory}.py`、`prompt/assembly.py` |
| 长期记忆（维度/确认闸/三层注入） | [memory](docs/memory.md) | `memory/memory_store.py`、`tools/memory.py` |
| 会话落盘（meta/messages/turns）/ 续接 | [sessions-and-storage](docs/sessions-and-storage.md) | `orchestrator/chat/store.py`、`cli.py` |
| 接业务域 / 采信闸扩展点 / 非流式 run_agent | [extending](docs/extending.md) | `cli.py`、`llm/thinking.py`、`tools/registry.py` |

## 命令
```bash
python cli.py                          # 新会话（默认 env/provider/model）
python cli.py --env dev --thinking medium
python cli.py --resume <session_id>    # 续接会话（缓存 pin 命中）
python cli.py --list                   # 列出会话
# 会话内：/model /provider /thinking /new /sessions /summary /exit；Ctrl-C 中断本轮
```
