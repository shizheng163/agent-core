# 工具与 skill

两套「让模型获得能力」的机制：**工具**是模型能调的函数（拿数据/算东西/产生副作用）；
**skill** 是模型按需读取的领域知识（Markdown），不直接执行。

## 工具机制

### 注册

[tools/registry.py](../tools/registry.py)`::@register_tool` 把一个 async 函数登记进 `_REGISTRY`，连带它的 OpenAI function-calling JSON schema：

```python
@register_tool(
    name="calculator",
    description="计算一个算术表达式…",
    parameters={"type": "object", "properties": {...}, "required": [...]},
)
async def calculator(expression: str) -> dict:
    ...
```

### 同步桥（硬约束）

工具**别同步阻塞外部 SDK / 网络 / 磁盘**——会卡死事件循环。模式（见 [tools/demo/read_file.py](../tools/demo/read_file.py)）：
同步核心 `_sync_*()` 做阻塞 I/O，async 包一层 `await asyncio.to_thread(_sync_*, ...)`。

### 返回契约

工具一律返回 dict，永不抛给上层。统一走 [tools/_common.py](../tools/_common.py)：
成功 `ok(data, source=..., data_date=...)`，失败 `fail("原因")`（`{error, fallback, data:None}`）。

### 执行与白名单

- `get_openai_tools(names)`：按名字白名单返回 schema 列表，喂给 LLM（`tool_names=[]` = 无工具）。
- `execute_tool(name, args_json)`：按名分发、解析 args、调函数、兜底异常。
- CLI 默认工具集 = [chat_engine.py](../orchestrator/chat/chat_engine.py)`::DEFAULT_TOOL_NAMES`（list_skills/read_skill/save_memory/search_memory/read_file/http_fetch/calculator），可用 `--tools a,b,c` 覆盖；`resolve_tool_names` 过滤掉未注册名。

### 可选缓存 / 快照 seam

`execute_tool` 内有两个默认关闭的钩子：`set_tool_cache(cache)`（鸭子类型 `load/save`，按 TTL 去重 API 调用）、`set_snapshot_writer(writer)`（鸭子类型 `push`，录制调用供回放）。
默认 None = 直通。TTL 配置在 [config/settings.dev.yaml](../config/settings.dev.yaml)`::cache.tool`（实时/本地/纯计算 `{enabled: false}`，联网短 TTL，静态长 TTL）。

### 加一个工具（连带步骤）

1. 写 `tools/<name>.py`（或 `tools/demo/<name>.py`）：`_sync_*` + `@register_tool` 的 async 包 `to_thread`；返回走 `ok/fail`。
2. [tools/__init__.py](../tools/__init__.py) 加一行 `from . import <name>`（import 即注册）。
3. 让模型用得到：加进 CLI `--tools`，或 `chat_engine.DEFAULT_TOOL_NAMES`。
4. 在 `settings.<env>.yaml::cache.tool.tools` 按数据时效声明 TTL。

## skill 机制

skill = 仓库 `.claude/skills/<name>/SKILL.md`，frontmatter 标 `runtime: true` 的才暴露给运行时 LLM：

```markdown
---
name: using-memory-bank
description: Use when … / 触发词 …
runtime: true
---
# 正文（Markdown，领域规则细节）
```

[tools/skills.py](../tools/skills.py) 提供两个工具 + 一个注入函数：

- `list_skills()`：扫 `.claude/skills/`，列出 `runtime: true` 的 name + description。
- `read_skill(name)`：读某 skill 正文（剥 frontmatter）；非 runtime 拒绝。
- `runtime_skill_catalog_lines()`：生成 `- name：description` 目录行，被 [prompt/assembly.py](../prompt/assembly.py)`::_skill_catalog_block` 注入**块A**（一次构建后缓存，字节稳定）。

### 模型怎么用 skill

块A 里的 skill 目录让模型「知道有哪些 skill、何时该读」；需要某领域规则细节时，模型自己调 `read_skill(name)` 取正文再答——
避免把所有规则都常驻塞进 system。`description` 写清**触发条件**（什么时候该读）最关键。

### dev-only vs runtime

不标 `runtime: true` 的 SKILL.md = dev-time 专用（给开发者/编码助手看），不进 `list_skills`、不暴露给运行时 LLM。
两类同目录、靠 `runtime` 标记区分受众。

### 加一个 skill（无需改代码）

建 `.claude/skills/<name>/SKILL.md` 带 `name`/`description`/`runtime: true` 即可——自动发现，无需注册。
`.claude/skills/` 入 git、随仓部署。**别新建 `knowledge/` 之类并行知识库**。
现有示例：[using-memory-bank](../.claude/skills/using-memory-bank/SKILL.md)、[answering-with-tools](../.claude/skills/answering-with-tools/SKILL.md)。
