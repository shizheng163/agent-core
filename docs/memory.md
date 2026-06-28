# 长期记忆

跨会话的长期记忆库，让助手把「值得长期记住」的事实落库、并在需要时检索/注入回来。
纯文件式 JSON，无数据库。核心设计：**candidate→confirmed 人工确认闸** + **三层按需注入**。

实现：[memory/memory_store.py](../memory/memory_store.py)（存储）+ [tools/memory.py](../tools/memory.py)（两个工具）。
用法指引（给模型读的 runtime skill）：[.claude/skills/using-memory-bank](../.claude/skills/using-memory-bank/SKILL.md)。

## 一条记忆（MemoryRecord）

关键字段：

- **dimension（维度，6 类）**：`global`（用户全局画像）/ `entity`（某具体主体，subject 填其标识）/ `topic`（某领域话题）/ `tactic`（可复用方法）/ `calibration`（AI 对用户的理解偏差）/ `error`（AI 客观错误，默认写不读，仅 pinned 露出 lesson）。
- **kind（子类型）**：`rule`（长期纪律/规律，进注入、不过期）/ `news`（有时效消息，填 `as_of_date`，不注入、靠 search 拉）/ `info`（弱时效背景，不注入）。
- **status**：`candidate`（待确认）/ `confirmed`（已确认，可被检索/注入）。
- **source**：`realtime`（对话中 save 的候选）/ `aggregation` / `manual`。
- `subject` / `subject_name` / `title` / `content`(markdown) / `tags` / `pinned` / `archived` / 时间戳。
- id 形如 `<dimension>__<YYYYMMDD_HHMMSS>__<hex6>`。

存储布局：`memory_bank/records/<id>.json`（单条）+ `memory_bank/state/<session>.json`（聚合增量标记）。
读端全扫 `records/`（单用户低量级，O(n) 可接受），写盘 `.tmp→replace` 原子替换。

## candidate→confirmed 确认闸（关键）

- `save_memory`（[tools/memory.py](../tools/memory.py)）落的永远是 **candidate**。
- `search_memory` **只返回 `status=confirmed` 且未归档**的记忆——候选绝不会被助手当事实用。
- 块B 注入（下文）同样只取 confirmed。

含义：模型可以放心大胆地 `save_memory`（不污染），但要等人工把候选确认成 confirmed 后才会真正生效。
符合「不编造」原则——未经核实的机器抽取不进决策。v1 单机暂无确认 UI，可手工把 record 的 `status` 改成 `confirmed`（或后续接一个确认入口）。

## 三层按需注入

[memory_store.py](../memory/memory_store.py)`::tiered_injection(subject)` 单次扫盘产出三件套，供组装块B（[prompt/assembly.py](../prompt/assembly.py)`::render_memory_injection`）：

- **L0 常驻**（~500 字预算）：`pinned ∩ confirmed ∩ {global, tactic, calibration}`，渲染「标题：正文」，每轮必带。
- **L1 索引**（~200 字预算）：其余 confirmed 的极短目录行 `[维度·主体·tags] 标题` + pinned error 的 lesson；模型据此决定是否 `search_memory` 拉全文。
- **L2 详情**：模型按需调 `search_memory` 读全文（同 `read_skill` 机制）。
- 仅 `kind=rule` 进 L0/L1；`news/info` 靠 search 按需拉；`archived` 一律排除。

CLI 每回合先 `tiered_injection("")` 取 L0/L1 喂块B（失败降级空）。`subject` 传具体主体时还会回报该主体已有记忆条数，提示模型可 search 细节。

## 两个工具

- `save_memory(title, dimension, content, subject, kind, as_of_date, tags, ...)`：存候选。用户说「记住…」或模型判断值得长期复用时调。只存持久、可泛化的事实，不存瞬时数据。
- `search_memory(keyword, dimension, subject, tags, limit)`：检索 confirmed 记忆。回答涉及某主体/话题、或块B 的 L1 索引出现相关条目时先查。
