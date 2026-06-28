---
name: writing-changelog
description: Use when making a user-visible change to agent-core (feature / behavior / API / config / CLI) or cutting a release — how to update CHANGELOG.md and bump the version. Dev-time skill (not exposed to the runtime assistant).
---

# 写 CHANGELOG 的规矩

本仓库的 [CHANGELOG.md](../../../CHANGELOG.md) 遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) +
[语义化版本](https://semver.org/lang/zh-CN/)。中文书写，与仓库一致。

## 何时要记
**有用户/调用方可见的变动**就在 `## [Unreleased]` 下记一笔：
- 新功能、行为变化、接口/配置/CLI 变化、删除、修复、安全相关。

**不记**：纯内部重构、注释/文案、测试、格式化——这些对使用者无感知。
（拿不准就问：「用了这个骨架的人需要知道吗？」需要→记。）

## 怎么记
1. 改动落地的同一个提交里，顺手在 `## [Unreleased]` 下按分类加条目。
2. **分类**（只用到的）：`Added` 新增 / `Changed` 变更 / `Deprecated` 弃用 / `Removed` 移除 / `Fixed` 修复 / `Security` 安全。
3. **一条 = 动词开头，说清「变了什么 + 影响」**，必要时点到文件或接口。
   - ✅ `Removed demo 工具 http_fetch（沙箱不可验证 + SSRF 隐患）；联网抓取改由业务自加。`
   - ❌ `优化了一些东西` / `更新代码`
4. 条目按「读者关心度」排，重要的在前。

## 发版（cut a release）
把累积的 `[Unreleased]` 条目归到一个新版本号小节：
1. 新建 `## [x.y.z] - YYYY-MM-DD`（日期用当天），把 `[Unreleased]` 的条目移进去；`[Unreleased]` 重新留空。
2. **版本号按语义化版本定**：破坏性变更 → 升 MAJOR；向后兼容的新功能 → 升 MINOR；只是修复 → 升 PATCH。
3. **同步 `pyproject.toml::version`**——两处版本号必须一致。
4. 打 git tag（如 `v1.0.0`）。

（本项目不维护 Keep a Changelog 底部的版本对比链接；如需可点击跳转，再按 `github.com/<org>/<repo>/compare|releases` 自行补。）

## 反例（别犯）
- 改完代码不记 changelog → 下次发版漏掉、使用者不知道变了什么。
- 把内部重构/改注释也记进去 → changelog 变噪声。
- 升了 CHANGELOG 版本却忘了改 `pyproject.toml` → 两处版本对不上。
- 破坏性变更只升 PATCH → 误导依赖方以为安全升级。
