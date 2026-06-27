"""盘中对话助手：会话「交接摘要」流式生成。

把一段盘中对话浓缩成**用户第一人称口吻**的一段开场白，供用户带到新对话继续追问。
与标题总结（title.py）不同：用**会话主 provider/model**（质量优先）、**流式**产出、
**计入会话花费**（usage 由路由累加进 SessionMeta.total_*）。

输入处理（与 compaction 同思路）：
- 全量喂入，不截断（靠主模型上下文窗口）；
- 只取 user/assistant 的**正文文本**，剥所有思考块与工具调用/结果（噪声且占 token）。

异常一律吞掉并 yield 一个 error 事件（不影响主对话；摘要不持久化、用完即丢）。
"""
from __future__ import annotations

import logging
from typing import Any, AsyncIterator

from llm import build_llm_client, key_pool
from llm.pricing import compute_cost
from orchestrator.chat.chat_engine import _normalize_usage

logger = logging.getLogger(__name__)

_SYSTEM = (
    "你是对话的「交接摘要」生成器。用户刚结束一段对话，想新开一段对话继续推进，"
    "需要你把这段对话里**值得带走的关键信息**浓缩成一段话，作为用户在新对话里发给 AI 的开场白。\n\n"
    "【口吻】以**用户第一人称**写，读起来像用户自己在说话——"
    "「我刚才在另一段对话里跟你聊了 XX，结论是……现在想继续」。不要写成第三方摘要、不要旁白。\n\n"
    "【保留——按重要性自然融进一段话，不要逐条罗列】\n"
    "- 主题与目标：在解决什么问题 / 想达成什么\n"
    "- 已形成的结论与关键决定（含理由）\n"
    "- 关键事实与约束：对话中确认过的事实、限制条件、给定参数\n"
    "- 待执行动作 / 下一步计划\n"
    "- 未决问题 / 需继续核实或观察的点\n\n"
    "【果断丢弃】\n"
    "- 寒暄、口头确认、重复表述\n"
    "- 中间推导过程、被后续推翻的旧结论（只留最终结论）\n"
    "- 已过时、需重新拉取的具体实时数值（可保留「截至某时点」的定性结论，并提示新对话需重新核实）\n\n"
    "【输出要求】\n"
    "- **一段连贯的话**，不分点、不加小标题、不用 Markdown\n"
    "- 信息密集、用词精确\n"
    "- 只陈述对话中实际出现过的内容，不补充、不编造\n"
    "- 直接输出开场白正文，不要任何前后缀（不要「好的」「以下是摘要」之类）"
)


def _text_of(content: Any) -> str:
    """提取消息正文文本：str 原样；list 取其中 text 块拼接；其余忽略（图片等）。"""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            blk.get("text") or ""
            for blk in content
            if isinstance(blk, dict) and blk.get("type") == "text"
        ]
        return "\n".join(p for p in parts if p).strip()
    return ""


def _render_dialogue(messages: list[dict]) -> str:
    """把会话历史渲染成纯文本对话：只留 user/assistant 正文，剥思考与工具。"""
    lines: list[str] = []
    for msg in messages:
        role = msg.get("role")
        if role not in ("user", "assistant"):
            continue  # 跳过 tool 结果消息
        text = _text_of(msg.get("content"))
        if not text:
            continue  # 跳过纯工具调用轮（assistant 正文为空）
        who = "用户" if role == "user" else "助手"
        lines.append(f"{who}：{text}")
    return "\n\n".join(lines)


async def stream_session_summary(
    ctx: Any,
    *,
    session_id: str,
    store: Any,
    provider: str,
    model: str,
) -> AsyncIterator[dict]:
    """流式生成会话交接摘要。

    yield 的事件 dict（供路由序列化成 SSE）：
    - {"type": "token", "text": <增量>}
    - {"type": "usage", "usage": {...归一化...}, "cost": {"usd":..,"rmb":..}}（末尾，供路由累加进 meta）
    - {"type": "done", "content": <完整摘要>}
    - {"type": "error", "message": <原因>}（任何异常）
    """
    messages = store.load_messages(session_id)
    dialogue = _render_dialogue(messages)
    if not dialogue:
        yield {"type": "error", "message": "会话暂无可摘要的对话内容"}
        return

    user_msg = (
        "以下是需要浓缩的盘中对话（已剥除思考过程与工具调用细节）：\n\n"
        "───\n"
        f"{dialogue}\n"
        "───\n\n"
        "请以用户第一人称口吻输出新对话的开场白："
    )

    lease = None
    try:
        try:
            # 按 session 粘 key，与对话主链路同一把（同会话稳定命中、跨会话摊开）。
            lease = key_pool.acquire(provider, pin_key=session_id)
        except (key_pool.KeyPoolExhausted, key_pool.KeyPoolConfigError) as e:
            yield {"type": "error", "message": f"Key 池不可用：{e}"}
            return
        llm = build_llm_client(ctx, key_override=lease.key, provider=provider)
        llm_messages = [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": user_msg},
        ]
        full = ""
        done_resp = None
        async for ev in llm.stream(model=model, messages=llm_messages, temperature=0.3):
            etype = getattr(ev, "type", None)
            if etype == "text_delta":
                delta = ev.text or ""
                if delta:
                    full += delta
                    yield {"type": "token", "text": delta}
            elif etype == "done":
                done_resp = ev.response
        usage = _normalize_usage(done_resp)
        cost = compute_cost(usage, model)
        yield {"type": "usage", "usage": usage, "cost": cost}
        yield {"type": "done", "content": full}
    except Exception as e:  # noqa: BLE001 — 摘要失败绝不影响主对话
        logger.warning("会话摘要生成失败: %s", e, exc_info=True)
        yield {"type": "error", "message": f"摘要生成失败：{e}"}
    finally:
        if lease is not None:
            lease.release()
