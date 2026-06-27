---
name: answering-with-tools
description: Use when a question needs facts you should verify rather than recall / 需要核实 / 别编造 / 用工具 / 算一下 / 读文件 / 抓网页 / 给依据. Triggers when the honest answer depends on data you can fetch with a tool instead of guessing.
runtime: true
---

# 用工具核实，别凭记忆编

这是一个**示例 runtime skill**，演示 `.claude/skills/<name>/SKILL.md` + `runtime: true` 的格式，
也给出一条通用工作原则。业务可照此格式增删自己的 skill（无需改代码，自动发现）。

## 原则
- 需要**具体事实/数值/文件内容/网页内容**时，调用工具核实，而不是凭记忆作答。
- 内置 demo 工具：
  - `calculator(expression)`：算术计算，别口算复杂表达式。
  - `read_file(path)`：读本地文本文件，用户提到某文件就读它再答。
  - `http_fetch(url)`：抓 http(s) 网页/接口的原始文本。
- 答案里**区分**：哪些是工具/文件给出的「事实」，哪些是你的「推断」。
- 工具失败或拿不到时，明说缺什么、可以怎么补，而不是编一个。

## 反例
- ❌ 用户给了个表达式，你心算一个可能错的数。→ ✅ 调 `calculator`。
- ❌ 用户问某文件里写了什么，你猜。→ ✅ 调 `read_file` 读了再说。
