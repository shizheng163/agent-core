# 架构总览

agent-core 是单进程 asyncio 的多轮对话 Agent 内核。一个 CLI 前台驱动一个对话引擎，
引擎调工具、按需读 skill、读写长期记忆，跑在多 provider 的统一客户端之上。

## 分层

依赖方向自上而下（上层依赖下层，下层不反向依赖）：

```
cli.py                      终端 REPL：回合编排 + 流式渲染 + post-turn 钩子
  │
orchestrator/chat/          对话引擎
  ├ chat_engine.stream_turn 多轮 ReAct 循环（核心）
  ├ store.ChatStore         会话落盘（meta / messages.jsonl / turns）
  ├ compaction              长会话历史压缩 + 缓存锚点
  ├ events                  对外事件（token/reasoning/tool_call/tool_result/done/usage）
  ├ title / summary         自动标题 / 交接摘要（可选）
  │
prompt/assembly.py          双块 system 组装（块A 静态 / 块B 动态）
tools/                      registry（注册/执行/白名单）+ skills + memory 工具 + demo 工具
memory/memory_store.py      长期记忆库（候选→确认 + 三层注入）
  │
llm/                        多 provider 客户端（client + openai/anthropic adapter + thinking
                            + pricing + token_stats + key_pool + events）
config/                     schemas + settings.<env>.yaml + providers.yaml + <provider>.keys.yaml
```

各层一句话职责：

- **[llm/](../llm/)**：把「OpenAI 兼容」与「Anthropic 原生」两套 SDK 抽象成一个 `LLMClient`，对上层只暴露统一的 `create()`/`stream()` 与归一化输出。详见 [llm-and-providers.md](llm-and-providers.md)。
- **[tools/](../tools/)**：`@register_tool` 注册的 async 工具，按白名单暴露给模型；含基建工具（skill 读取、长期记忆）与 demo 工具。详见 [tools-and-skills.md](tools-and-skills.md)。
- **[prompt/assembly.py](../prompt/assembly.py)**：把框架规则、skill 目录、记忆注入组装成「块A 静态 + 块B 动态」两段 system，服务于 prompt 缓存。详见 [prompt-caching.md](prompt-caching.md)。
- **[memory/](../memory/)**：跨会话长期记忆，落盘 JSON。详见 [memory.md](memory.md)。
- **[orchestrator/chat/](../orchestrator/chat/)**：把上面这些编排成「一个用户回合」。
- **[cli.py](../cli.py)**：交互前台，把回合编排到终端。

## 一个回合的端到端数据流

`cli.py` 读到一行用户输入后，编排一个回合（对照 [cli.py](../cli.py)`::ChatCLI.run_turn`）：

1. **取记忆**：`MemoryStore.tiered_injection("")` 取 L0/L1 记忆行（线程内，失败降级空）。
2. **组装双块 system**：`build_system_prefix(user_profile)` → 块A（跨会话字节恒定）；`build_system_dynamic(now, l0, l1)` → 块B（当日 + 记忆）。
3. **载历史**：`store.load_messages(sid, for_engine=True, inject_question_time=True, expand_images=True)` 取可直接喂回引擎的历史。
4. **当前轮消息**：把「提问时刻」hint 拼到喂模型态的 user content 尾（落盘态保持干净，重载时按 `_ts` 复原，跨轮字节对齐）。
5. **取 key**：`key_pool.acquire(provider, pin_key=session 的 cache_pin_key)` —— 同会话钉同一把 key 保缓存命中。
6. **建客户端**：`build_llm_client(ctx, key_override=lease.key, provider=...)`。
7. **跑引擎**：`stream_turn(...)`，把 `persist`/`persist_turn`/`cache_ttl` 透传进去。

`stream_turn` 内部是多轮 ReAct 循环（对照 [chat_engine.py](../orchestrator/chat/chat_engine.py)`::stream_turn`）：

```
组装 messages = [块A][块B][history][当前 user]
loop（最多 max_iterations 轮）:
    async for ev in llm.stream(...):          # provider 无关
        text_delta     → yield events.token
        reasoning_delta→ yield events.reasoning
        tool_call_started→ yield events.tool_call
        done           → 拿到本轮完整 response
    解析 response.tool_calls:
        无  → yield events.done(正文) ; 跳出循环
        有  → 顺序执行每个工具:
                 yield events.tool_call(name, args)
                 result = await execute_tool(name, args)
                 yield events.tool_result(name, ok, preview)
                 把 tool 结果回灌进 messages
            → 进入下一轮
回合末: 落盘调试包 persist_turn(bundle) ; yield events.usage(turn_id, usage, cost, model)
```

- 每条新消息（user / assistant / tool）即时经 `persist` 回调落盘（带 `_turn_id`/`_msg_id`），中途断连也保留已完成部分。
- 长会话在循环前先 `compress_history`（非破坏性：只压喂引擎的内存副本，落盘不变），并给压缩稳定区末条打缓存锚点。见 [prompt-caching.md](prompt-caching.md)。

## 事件流

`stream_turn` 是异步生成器，逐个 `yield` 事件 dict（见 [events.py](../orchestrator/chat/events.py)）：
`turn_start → (token / reasoning / tool_call / tool_result …) → done → usage`。

CLI 把它们渲染到终端（正文流式、思考灰显、工具调用/结果、footer 打 token+花费）；
换成 Web 后端即可序列化成 SSE 推前端——引擎本身与前台无关。

## 并发模型

引擎本身无锁、纯生成器。进程级竞态（`set_global_ctx` 全局 ctx、工具内共享资源）由调用方串行化——
CLI 单用户串行跑回合，天然无竞争。多用户后端则需把单个回合用锁串起来。
