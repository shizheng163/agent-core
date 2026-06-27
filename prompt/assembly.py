"""通用 system prompt 组装（双块缓存契约）。

`stream_turn(system_prefix=块A, system_dynamic=块B)` 两块分别打 cache_control：
- 块A（system_prefix）：**跨会话字节恒定**——框架规则 + 运行时 skill 目录 + 记忆使用指南
  + 可选用户画像。**严禁**混入会话级动态数据（日期/主题/会话 id），否则毒化整段缓存。
- 块B（system_dynamic）：本会话动态——当前日期 + 注入的长期记忆 L0/L1 行。

业务定制：替换 FRAMEWORK_RULES / 追加领域规则到块A，或在块B 注入业务上下文即可；
也可写自己的组装函数，只要产出「字节稳定的块A + 动态块B」两段字符串。
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from tools.skills import runtime_skill_catalog_lines

# ---------------------------------------------------------------------------
# 块A 静态内容（跨会话字节恒定）
# ---------------------------------------------------------------------------
FRAMEWORK_RULES = (
    "你是一个多轮对话助手，可调用工具、按需读取领域知识（skill）、读写长期记忆。\n\n"
    "工作方式：\n"
    "- 直接回答；需要事实/数据时**调用工具**核实，别凭记忆编造。\n"
    "- 不确定就说不确定，并说明缺什么、可怎么补。\n"
    "- 遇到某领域的规则细节，先 list_skills 看有没有相关 skill，有则 read_skill 读全文再答。\n"
    "- 结论要给依据；区分「已核实的事实」与「你的推断」。\n"
)

MEMORY_GUIDE = (
    "## 长期记忆\n"
    "- 用户让你「记住…」、或你发现值得长期复用的事实（用户习惯/某主体的事实/可复用方法/对用户的理解偏差），"
    "调 save_memory 存为候选（需人工确认后才会被检索/注入）。只存持久、可泛化的事实，不存瞬时数据。\n"
    "- 回答涉及某主体/话题、或下方记忆索引出现相关条目时，先 search_memory 拉全文再答。\n"
)

# skill 目录块一次性构建后缓存（读盘解析 frontmatter；跨会话字节稳定）。
_SKILL_CATALOG_BLOCK: Optional[str] = None


def _skill_catalog_block() -> str:
    global _SKILL_CATALOG_BLOCK
    if _SKILL_CATALOG_BLOCK is None:
        lines = runtime_skill_catalog_lines()
        body = "\n".join(lines) if lines else "（暂无 runtime skill）"
        _SKILL_CATALOG_BLOCK = "## 可按需读取的领域知识（skill）\n" + body
    return _SKILL_CATALOG_BLOCK


def _render_user_profile(user_profile: dict) -> str:
    """把可选用户画像（自由 dict）渲染成块A 的一段（字节稳定：按 key 排序）。"""
    if not user_profile:
        return ""
    lines = ["## 用户画像"]
    for k in sorted(user_profile):
        v = user_profile[k]
        lines.append(f"- {k}：{v}")
    return "\n".join(lines)


def build_system_prefix(user_profile: Optional[dict] = None) -> str:
    """块A：框架规则 + skill 目录 + 记忆指南 + 可选用户画像。**跨会话字节恒定**。"""
    parts = [FRAMEWORK_RULES, _skill_catalog_block(), MEMORY_GUIDE]
    profile_block = _render_user_profile(user_profile or {})
    if profile_block:
        parts.append(profile_block)
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# 块B 动态内容（本会话）
# ---------------------------------------------------------------------------
_WEEKDAY_CN = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")


def render_memory_injection(
    l0_lines: Optional[list[str]] = None,
    l1_lines: Optional[list[str]] = None,
    subject_count: int = 0,
) -> list[str]:
    """把 MemoryStore.tiered_injection 的 L0/L1 渲染成块B 的若干行。"""
    out: list[str] = []
    if l0_lines:
        out.append("## 长期记忆·常驻")
        out.extend(f"- {ln}" for ln in l0_lines)
    if l1_lines:
        out.append("## 长期记忆·索引（需要时 search_memory 拉全文）")
        out.extend(f"- {ln}" for ln in l1_lines)
    if subject_count:
        out.append(f"（当前主体已有 {subject_count} 条记忆，可用 search_memory 拉细节）")
    return out


def build_system_dynamic(
    *,
    now: Optional[datetime] = None,
    l0_lines: Optional[list[str]] = None,
    l1_lines: Optional[list[str]] = None,
    subject_count: int = 0,
) -> str:
    """块B：当前日期 + 注入的长期记忆行。**不含逐请求变化的当前时刻**（时刻随每条 user 消息注入）。"""
    now = now or datetime.now()
    lines = ["## 会话上下文", f"- 当前日期：{now:%Y-%m-%d}（{_WEEKDAY_CN[now.weekday()]}）"]
    lines.extend(render_memory_injection(l0_lines, l1_lines, subject_count))
    return "\n".join(lines)


def format_question_time_hint(dt: datetime) -> str:
    """逐条 user 消息隐藏注入的「提问时刻」（喂模型用，不入库、不显示）。

    把当前时刻从块B 移到每条 user 消息尾：历史轮时间与首次发送一致 → history 跨轮命中缓存
    （块B 字节稳定，不被逐请求时间毒化）。store._append_question_time 与 cli 当前轮都调它，
    两处格式一致以保证跨轮字节对齐。
    """
    return f"（提问时刻：{dt:%Y-%m-%d %H:%M:%S} {_WEEKDAY_CN[dt.weekday()]}）"
