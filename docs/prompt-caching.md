# Prompt 缓存（双块 + 多轮工具调用 cache control）

> 这是 **provider 原生 prompt caching**（Anthropic ephemeral cache），命中读价 = 原价 10%、写价 = 125%（5min）/ 200%（1h）。
> 与 [cache-strategy（见 tools-and-skills.md）](tools-and-skills.md) 的「自家 tool 结果缓存」是两套独立机制。
> 这是内核最值钱的部分——**多轮工具调用**与**多轮对话**下不重复全价付 system+tools+历史。仅 Anthropic 路径生效。

## 1. 基本原理：缓存的是「前缀」

Anthropic 按 `cache_control` **断点之前的整段前缀**缓存。请求顺序固定 `system → tools → messages`，
断点的缓存 key = 从请求开头到该断点的**逐字字节**。差一个字 → 不同 key → 不命中。

实现入口：[llm/anthropic_adapter.py](../llm/anthropic_adapter.py)。OpenAI/DeepSeek 自动缓存、其它不支持，均不注入。

## 2. 双块 system：块A 静态 + 块B 动态

对话里 system 天然分两段，**字节稳定性不同**，所以切成两块各打一个断点：

```
system = [ 块A 静态前缀 (cache_control 1h) ][ 块B 动态 (cache_control) ] → tools → messages
           ↑ 跨会话字节恒定                    ↑ 本会话当日变
```

由 [prompt/assembly.py](../prompt/assembly.py) 产出：

- **块A `build_system_prefix(user_profile)`**：框架规则 + 运行时 skill 目录（`_skill_catalog_block`）+ 记忆使用指南 + 可选用户画像。**跨会话字节恒定** → 配 1h TTL 写 1 次、之后长读 @10%。
  - **铁律**：块A **严禁**混任何会话级动态数据（日期、主题、会话 id）。混进去就每会话一个 key，缓存全失效。
- **块B `build_system_dynamic(now, l0_lines, l1_lines)`**：当日日期 + 注入的长期记忆 L0/L1 行。本会话内字节稳定（当日不变），仍在 system 缓存区，within-session 多轮照常命中。

### 当前时刻为什么不进块B

「现在几点」每条请求都变。若放块B，块B 每请求字节变 → 毒化其后整段缓存。
所以当前时刻**随每条 user 消息尾隐藏注入**（`assembly.format_question_time_hint(dt)`），不进 system：

- 当前轮：CLI 把 `format_question_time_hint(now)` 拼到喂模型态的 user content 尾。
- 历史轮：[store.py](../orchestrator/chat/store.py)`::_append_question_time` 重载时按每条 user 的冻结 `_ts` 复原同一 hint。

两处用**同一格式**，保证历史轮时间与首次发送字节一致 → history 跨轮命中缓存。

## 3. 多轮工具调用的增量缓存（核心）

一个回合内若调多轮工具，每轮把 `assistant(tool_use) + tool_result` 追加后**重发整段前缀**。
若只在最末消息打一个断点，compaction 每轮突变会让整段历史 2× 重写。三件套解决（[anthropic_adapter.py](../llm/anthropic_adapter.py)）：

- **`_tag_last_message_cache(messages, cache_ttl)`**：在末消息打 `cache_control` 断点，使第 2+ 次工具迭代**命中**已写前缀（system + tools + 之前的历史），只增量写新追加的 tool 结果。没有它，每轮工具调用都全价重写 system+tools+历史。
- **`_tag_anchor_message_cache(messages, cache_ttl)`**：长会话压缩后，给「稳定占位区末条」（带私有标记 `_cache_anchor`）打断点。锚点由 [compaction.py](../orchestrator/chat/compaction.py)`::stable_cache_anchor` 选出、[chat_engine.py](../orchestrator/chat/chat_engine.py) 在压缩后打标。把一个断点钉在稳定历史末尾，让整段稳定历史跨轮 @10% 命中，只重写 kept 窗 + 当前轮——根治 compaction 每轮突变导致的整段重写。
- **`_build_system_blocks(blocks, has_tools, has_msg_breakpoint, has_anchor, cache_ttl)`**：给两块 system 逐块打 `cache_control`。断点总数（块A + 块B + tools + 末消息 + 锚点）≤ `_MAX_CACHE_BREAKPOINTS = 4`，超出只给靠前的块打。**Anthropic 约束：所有 1h 断点须排在所有 5min 断点之前**；渲染序 `块A → 块B → tools → messages`，故默认只把最靠前的块A 设 1h（`_STATIC_CACHE_1H`），其余 5min（`_CACHE_5M`）。

## 4. 1h TTL + 会话粘 key

两个旋钮让对话扛过「问一句、隔几分钟再问一句」的 idle（默认 5min ephemeral 一过就凉）：

- **`conversation_cache_1h`**（[config/settings.dev.yaml](../config/settings.dev.yaml)`::cache`）：开启时 CLI 透传 `cache_ttl="1h"` 进 `stream_turn`，`_build_system_blocks` 全块用 1h（无 1h/5m 混排，满足排序约束），末消息/锚点也 1h。关掉 → 回 5min 默认。
- **会话粘 key**：Anthropic **缓存桶按 key/org 隔离，换一把 key 就丢全部命中**。所以 CLI 用稳定的 `cache_pin_key`（默认 = session_id）经 [key_pool.py](../llm/key_pool.py)`::acquire(pin_key=...)` 把同一会话**钉到同一把 key**（`_sticky_index` 用 blake2b 稳定哈希，跨进程/重启恒定）；不同会话经哈希摊到多把 key，各自缓存域互不打扰。`--resume` / 分叉会话**继承父会话 `cache_pin_key`**，续上缓存。

## 5. 已知边界

- **仅 Anthropic 路径**：OpenAI/DeepSeek 自动缓存、其它不支持。换 provider 时本机制不生效但不报错。
- **差一字节即不命中**：改块A 内容（框架规则/skill 目录）会让全体已写缓存失效一次，重新写一次后恢复。
- **TTL 到期即凉**：1h 内无请求，下次重写一次。
- **批量并发预热（未内置）**：CLI 是单会话串行，块A 由第一轮自然写入、后续命中，无需预热。若你做「多个 `run_agent` 实例并发、共享同一静态块A」的批量场景，会遇到冷并发写竞争（N 写 0 读），届时需自行加一个「先发一条只含块A 的请求暖缓存、再并发」的预热步骤。内核当前未带此模块。
