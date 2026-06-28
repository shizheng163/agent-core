# 扩展内核

agent-core 是「内核」：对话循环、缓存、计量、存储是稳定底座；业务以**可插拔件**挂在外面。

## 接一个业务域

让内核服务于某个领域 = 给它三样东西，**不改内核**：

1. **一组 tool**（[tools-and-skills.md](tools-and-skills.md)）：领域的数据/动作。写 `tools/<domain>/*.py` 用 `@register_tool`，在 `tools/__init__.py` import，加进 CLI `--tools` 或 `DEFAULT_TOOL_NAMES`。
2. **一组 skill**（`.claude/skills/<name>/SKILL.md` + `runtime: true`）：领域的规则/流程知识，模型按需 `read_skill` 自取。
3.（可选）**领域 system prompt**：在 [prompt/assembly.py](../prompt/assembly.py) 的 `FRAMEWORK_RULES` 追加领域规则到块A，或自己写一套 `build_system_prefix/dynamic`（只要产出「字节稳定的块A + 动态块B」）。

「半成品 / 阉割版」= 同一内核，不给某些 tool/skill 即可。未来也可接 MCP server 作为工具来源（当前未内置）。

## 采信闸 / 离线评测扩展点

v1 **未实现**采信闸（对模型输出做可信度标记/评测，**不拦截**已展示输出），但留了挂载点：

[cli.py](../cli.py)`::on_turn_complete(bundle)` —— 每回合 `done`/`usage` 后调用一次（默认 no-op）。
`bundle` 是落盘的回合调试包（见 [sessions-and-storage.md](sessions-and-storage.md)）：含 `system_prefix/dynamic`、`context`、
`tool_calls`（每个含 args+result）、`usage_total`、`cost`、`final_content`。

在这里可以挂：

- **采信/评判**：跑一个轻量评判（工具是否调齐、是否有未被工具/证据支撑的结论），给输出打可信度标签展示给用户。
- **评测样本采集**：把 bundle 写进评测集，离线对一批样本跑 LLM judge（有没有幻觉、有没有说谎、结论是否分了事实/推断）。
- **长期记忆抽取**：从 bundle 抽候选记忆落库（candidate，待确认）。

设计原则（来自架构讨论）：**相信模型的输出、照原文展示，规则退化为对输出的「评论/标记」而非「拦截闸」**。

## 非流式 run_agent

CLI 走流式 `stream_turn`，但内核也带一个非流式 ReAct 跑法：[llm/thinking.py](../llm/thinking.py)`::run_agent(llm, config, task_prompt)`，
返回结构化 `AgentResult`（含 content / tool_trace / token 用量 / 缓存切片）。适合：

- 批量/并发跑同类任务（每个一个 `AgentConfig`，可共享静态块A——此时需自加预热，见 [prompt-caching.md](prompt-caching.md)）。
- 不需要逐 token 流式的后台单轮任务。

`AgentConfig`（[llm/thinking.py](../llm/thinking.py)）带 `system_prefix`（块A）/ `system_prompt`（块B）/ `tool_names` / `model` / `thinking` / `max_iterations`，
模型档由 [ModelsConfig.resolve_agent](llm-and-providers.md) 解析。

## 可选 tool 缓存 / 快照

[tools/registry.py](../tools/registry.py)`::set_tool_cache(cache)` / `set_snapshot_writer(writer)`（默认关）：
注入鸭子类型实现即可给工具调用加 TTL 去重缓存 / 录制回放。见 [tools-and-skills.md](tools-and-skills.md)。

## v1 范围外（刻意未做）

- Web 前端 / 后端（当前 CLI-only）。换成 FastAPI+SSE 后端只需把 `stream_turn` 的事件序列化成 SSE——引擎本身与前台无关。
- 调度 / 常驻 daemon（入口跑完即退）。
- 采信闸 / 离线评测的**实现**（仅留 `on_turn_complete` 钩子）。
- 记忆批量聚合（candidate 自动升 confirmed 的聚合器）——当前靠人工确认。
- MCP 工具来源。

这些都能在不动内核的前提下增量加上。
