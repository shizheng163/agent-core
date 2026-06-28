# agent-core 文档

通用多轮对话 Agent 内核的子系统文档。每篇聚焦一个子系统的机制 + 关键代码锚点。
快速上手见仓库根的 [README.md](../README.md)；内核硬约束与连带步骤见 [CLAUDE.md](../CLAUDE.md)。

## 阅读顺序

新接手先读前三篇，足以建立全局认识：

1. [architecture.md](architecture.md) —— **从这开始**。内核分层 + 一个对话回合的端到端数据流。
2. [prompt-caching.md](prompt-caching.md) ⭐ —— 双块缓存 + 多轮工具调用 cache control。内核最值钱、也最难自悟的部分。
3. [llm-and-providers.md](llm-and-providers.md) —— 多 provider 客户端、thinking、key 池，以及 provider/env/模型档配置。

按需查阅：

4. [cost-and-tokens.md](cost-and-tokens.md) —— token 计量与花费估算。
5. [tools-and-skills.md](tools-and-skills.md) —— 工具注册/执行机制 + 运行时 skill 机制（含加 tool / 加 skill）。
6. [memory.md](memory.md) —— 长期记忆：维度、candidate→confirmed 确认闸、三层注入。
7. [sessions-and-storage.md](sessions-and-storage.md) —— 会话落盘结构与续接。
8. [extending.md](extending.md) —— 接业务域、采信闸/评测扩展点、非流式 run_agent、roadmap。

## 子系统 → 文档 速查

| 想了解 | 读 | 源码 |
|---|---|---|
| 一个回合怎么跑 | architecture | [chat_engine.py](../orchestrator/chat/chat_engine.py)、[cli.py](../cli.py) |
| 多轮工具调用为什么省 token | prompt-caching | [anthropic_adapter.py](../llm/anthropic_adapter.py)、[prompt/assembly.py](../prompt/assembly.py) |
| 怎么切 provider / 加模型 | llm-and-providers | [llm/client.py](../llm/client.py)、[config/providers.yaml](../config/providers.yaml) |
| footer 的花费怎么算 | cost-and-tokens | [llm/pricing.py](../llm/pricing.py) |
| 加一个工具 / skill | tools-and-skills | [tools/registry.py](../tools/registry.py)、[tools/skills.py](../tools/skills.py) |
| 记忆为什么有候选/确认 | memory | [memory/memory_store.py](../memory/memory_store.py) |
| 会话存在哪、怎么续 | sessions-and-storage | [orchestrator/chat/store.py](../orchestrator/chat/store.py) |
| 怎么接自己的业务 | extending | [cli.py](../cli.py)、[llm/thinking.py](../llm/thinking.py) |
