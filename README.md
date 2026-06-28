# agent-core

通用多轮对话 Agent 内核。一个终端里就能跑起来的「会聊天、会调工具、会按需读 skill、会记长期记忆」的 agent 骨架，
多 provider（OpenAI / Anthropic）、自带 token 计量与花费估算、会话持久化。

脱胎自内部项目 **AlphaRadar** 的对话内核 —— 领域业务已全部移除，
留下与领域无关的内核，业务以 **skill + tool（+ 未来 MCP）可插拔**挂在外面。

> 子系统详细文档见 **[docs/](docs/)**（[docs/README.md](docs/README.md) 是索引）；内核硬约束与连带步骤见 [CLAUDE.md](CLAUDE.md)。

## 能力
- **多轮流式 ReAct**：LLM 流式输出 → 调工具 → 回灌结果 → 再来一轮，直到给出最终答案。
- **工具调用**：`@register_tool` 注册，按白名单暴露给模型；外部 SDK 走 `asyncio.to_thread` 不阻塞。
- **运行时 skill**：`.claude/skills/<name>/SKILL.md`（`runtime: true`），模型按需 `read_skill` 自取领域知识，自动发现无需改代码。
- **长期记忆**：`save_memory`/`search_memory`，candidate→confirmed 人工确认闸（未确认不会被检索/注入）。
- **多 provider + 多轮工具调用 cache control**：OpenAI 与 Anthropic 双适配器；Anthropic 双块 prompt 缓存 + 增量多轮缓存，省 token。
- **token / 账单**：每轮打 token 用量（含 cache_read/write）与美元/人民币花费，累加进会话。
- **会话持久化**：`chat_sessions/<id>/`（meta + messages.jsonl + turns 调试包），可 `--resume` 续接。

## 快速上手
```bash
python -m pip install -r requirements.txt        # 需 Python ≥ 3.10

# 1) 配 key 池（gitignore）
cp config/deepseek.keys.yaml.example config/deepseek.keys.yaml
$EDITOR config/deepseek.keys.yaml                # 填入 DeepSeek API key

# 2)（可选）调 provider / 模型档：config/settings.dev.yaml + config/providers.yaml
#    默认 provider=deepseek，模型档 fast/standard/heavy。另注册了 poe（claude/gpt/gemini）。
#    切 provider：改 settings.dev.yaml::provider，或运行时 /provider poe（需配 poe.keys.yaml）。

# 3) 开聊
python cli.py                                    # 新会话
python cli.py --thinking medium                  # 开思考
python cli.py --list                             # 列出历史会话
python cli.py --resume <session_id>              # 续接会话（缓存 pin 命中）
```
会话内 slash：`/model <id>`、`/provider <name>`、`/thinking off|low|medium|high`、`/new`、`/sessions`、`/summary`、`/exit`。
Ctrl-C 中断在途回合，Ctrl-D 退出。

试一句触发工具/skill/记忆，例如：「算一下 (1234*56+7)/3」「读一下 ./README.md 讲了什么」「记住我喜欢简洁的回答」。

## 目录
```
cli.py                 终端 REPL（回合编排 + 流式渲染 + post-turn 钩子）
llm/                   多 provider 客户端 / 适配器 / 计价 / key 池 / token 统计 / thinking
tools/                 注册表 + skill 加载 + 长期记忆工具 + demo 工具(read_file/http_fetch/calculator)
prompt/assembly.py     双块 system 组装（块A 静态缓存 / 块B 动态）
orchestrator/chat/     stream_turn 多轮引擎 / 会话存储 / 压缩 / 标题 / 摘要
memory/memory_store.py 长期记忆库（candidate→confirmed 闸 + 三层注入）
config/                schemas + settings.<env>.yaml + providers.yaml + <provider>.keys.yaml
.claude/skills/        运行时 skill（示例 2 个；业务照格式增删）
```

## 扩展
- **加工具 / 加 skill / 改配置**：见 [CLAUDE.md](CLAUDE.md) 连带步骤清单 + [docs/tools-and-skills.md](docs/tools-and-skills.md)。
- **接业务域**：给一组 skill（领域规则）+ 一组 tool（或 MCP）即可让内核跑起来；不给某些工具/skill 即「阉割」出半成品。详见 [docs/extending.md](docs/extending.md)。
- **采信闸 / 离线评测**（v1 未实现）：在 `cli.py::on_turn_complete(bundle)` 钩子上挂——对模型输出做可信度标记 / 采集评测样本，**不拦截**已展示输出。见 [docs/extending.md](docs/extending.md)。
- **为什么多轮工具调用省 token**：见 [docs/prompt-caching.md](docs/prompt-caching.md)（内核最值钱的部分）。
