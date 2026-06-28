# 更新日志

本项目所有显著变更记录于此。

格式遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)（MAJOR.MINOR.PATCH）。

写法规矩见 dev-time skill [`.claude/skills/writing-changelog`](.claude/skills/writing-changelog/SKILL.md)。

## [Unreleased]

（下一个版本的变更累积在这里；发版时归入新的版本号小节。）

## [1.0.0] - 2026-06-28

首个正式版本：通用多轮对话 Agent 内核（CLI 即可跑起来的「会聊天、会调工具、会按需读 skill、会记长期记忆」骨架）。

### Added
- **流式多轮 ReAct 对话引擎** `orchestrator/chat/chat_engine.py::stream_turn`：LLM 流式 → 调工具 → 回灌结果 → 再轮，直到给出最终答案；逐事件输出（token/reasoning/tool_call/tool_result/done/usage）。
- **工具机制** `tools/registry.py`：`@register_tool` 注册、JSON schema、白名单暴露、`asyncio.to_thread` 同步桥、可选缓存/快照 seam。
- **运行时 skill 加载** `tools/skills.py`：`.claude/skills/<name>/SKILL.md` + `runtime: true` 自动发现，`list_skills`/`read_skill`，目录注入块A。
- **长期记忆** `memory/memory_store.py` + `tools/memory.py`：六维度、candidate→confirmed 人工确认闸、三层按需注入（L0/L1/L2）。
- **多 provider 客户端** `llm/`：OpenAI 与 Anthropic 双适配器、按模型名路由、统一输出契约、thinking（三方言）、流式 `StreamEvent`、key 池（flock 轮询 + 会话粘 key）。
- **多轮工具调用 prompt 缓存**：双块 system（块A 静态 / 块B 动态）+ Anthropic cache control（增量多轮缓存 + 压缩锚点 + 1h/5m TTL）+ 按会话 `cache_pin_key` 钉同一把 key。
- **token 计量与花费估算** `llm/{token_stats,pricing}.py`：跨 provider usage 归一、分段计价（缓存写/读折扣）、usd/¥ 双显，累加进会话。
- **文件式会话存储** `orchestrator/chat/store.py`：`chat_sessions/<id>/`（meta + messages.jsonl + turns 调试包）、`--resume` 续接、`--list`。
- **CLI 多轮对话入口** `cli.py`：流式渲染、`--env/--provider/--model/--thinking/--resume/--list/--tools`、slash 命令、Ctrl-C 中断、`on_turn_complete` 扩展钩子。
- **配置体系** `config/`：`settings.<env>.yaml` + `providers.yaml` + `<provider>.keys.yaml`，`--env` 选环境；默认 provider=deepseek，另注册 poe（claude/gpt/gemini）。
- **demo 工具**：`calculator`（安全算术）、`read_file`（本地文本）。
- **文档**：`docs/`（9 篇子系统文档）+ `CLAUDE.md`（内核硬约束）+ `README.md`。
- **去关联门禁脚本**（`scripts/` 下）：git grep 跟踪文件，校验无领域/来源残留，可挂 CI / pre-commit。

[Unreleased]: https://example.com/your-org/agent-core/compare/v1.0.0...HEAD
[1.0.0]: https://example.com/your-org/agent-core/releases/tag/v1.0.0
