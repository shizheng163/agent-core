---
name: using-memory-bank
description: Use when deciding whether to save or recall long-term memory / 长期记忆 / 记住 / save_memory / search_memory / 用户习惯 / 跨会话记忆 / 什么该记什么不该记. Triggers when judging if a fact is worth persisting, or wanting to recall past context before answering.
runtime: true
---

# 用好长期记忆库

记忆库让助手把「值得长期记住」的事实跨会话沉淀、并在需要时检索回来。

## 维度（dimension）
- `global`：用户的全局画像/偏好（说话风格、长期目标）
- `entity`：某个具体主体（人/项目/服务/对象）的事实与约束，`subject` 填其标识名
- `topic`：某个领域/话题的规律，`subject` 填话题名
- `tactic`：可复用的操作方法/套路
- `calibration`：你（AI）对用户的理解偏差——被用户指出误解时存，`content` 写「偏差 + 正确理解」
- `error`：你犯的客观错误——`title` 写一行避坑 lesson，`content` 写完整复现 case

## 子类型（kind）
- `rule`（默认）：长期纪律/规律，会被注入对话块B
- `news`：有时效的消息/事件，必填 `as_of_date`（YYYYMMDD），不注入、靠 search 拉
- `info`：弱时效背景信息，不注入

## 何时 save_memory
- 用户明说「记住…/帮我记一下…」
- 你发现一个**持久、可泛化**的事实（不是瞬时数据）值得复用
- 存的是**候选（candidate）**，需人工确认升 `confirmed` 后才会被 search 返回 / 注入——所以放心存，不会污染。

## 何时 search_memory
- 回答涉及某个主体/话题，且块B 的「长期记忆·索引」出现相关条目
- 需要回忆用户过往习惯/纪律/给过的方法时
- search **只返回 confirmed**（已人工确认），候选不会出现。

## 不要存
实时、易过期的数据；一次性的中间推导；与长期无关的寒暄。
