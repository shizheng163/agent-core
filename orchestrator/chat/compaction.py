"""盘中助手长会话上下文压缩（喂引擎前的只读变换）。

非破坏性：只压缩**喂给 LLM 的内存副本**，messages.jsonl 全保真不动（UI/调试要看）。
做两件事（仅作用于已完成的历史轮，绝不碰当前进行中 turn 的消息）：

1. 旧工具结果**占位替换** —— 保留 tool_use/tool_result 配对骨架，只把旧 result 内容换成短占位符。
   工具 JSON（分时/新闻/资金）是最大 token 头，且旧结果对后续轮基本无复用价值。
2. 旧思考块**剥离**（`_anthropic_thinking_blocks` / `reasoning_content`）—— 跨 turn 价值极低，
   既贵又稀释注意力。最近 N 轮保留（兼顾「你刚才为什么这么说」类追问）。

触发：历史估算 token 超阈值才压（短会话零开销）。阈值/窗口写死为模块常量（dev/prod 对 chat
无差异需求；这不是 cache TTL，不受 CLAUDE.md「TTL 入 settings」约束）。
"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# --- 调优常量（写死，不进 settings/schema/.env）---
COMPACT_TRIGGER_TOKENS = 30000     # 历史估算超此值才压缩（~4.5-6万字）；增量缓存已吃成本大头，
                                   # 压缩退为保注意力+封顶，故触发偏晚、平时不打扰
COMPACT_KEEP_THINKING_TURNS = 1    # 已完成轮只留最近 N 轮思考
COMPACT_KEEP_TOOLRESULT_TURNS = 1  # 已完成轮只留最近 M 轮完整工具结果

_TOOLRESULT_PLACEHOLDER = "[历史工具结果已省略以节省上下文]"
_CHARS_PER_TOKEN = 2.5  # 中英 + JSON 混合粗估，仅用于阈值判断


def _msg_chars(msg: dict) -> int:
    """单条消息的字符量（content 文本 + tool_calls 参数 + 思考块）。"""
    n = 0
    content = msg.get("content")
    if isinstance(content, str):
        n += len(content)
    elif isinstance(content, list):
        for blk in content:
            if isinstance(blk, dict):
                n += len(blk.get("text") or "")  # image 等非文本块忽略（base64 不计入估算）
            else:
                n += len(str(blk))
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        n += len(fn.get("arguments") or "") + len(fn.get("name") or "")
    for tb in msg.get("_anthropic_thinking_blocks") or []:
        if isinstance(tb, dict):
            n += len(tb.get("thinking") or "") + len(tb.get("signature") or "")
    rc = msg.get("reasoning_content")
    if isinstance(rc, str):
        n += len(rc)
    return n


def estimate_tokens(history: list[dict]) -> int:
    """粗估历史 token（字符数 / ~2.5）。仅用于阈值判断，不需精确。"""
    return int(sum(_msg_chars(m) for m in history) / _CHARS_PER_TOKEN)


def _split_turns(history: list[dict]) -> list[list[dict]]:
    """按真实 user 轮边界切分：role=='user' 起新轮；assistant/tool 归当前轮。

    tool 结果是 role=='tool'，不算 user 边界（无需 _turn_id —— for_engine 已剥离，结构切分更稳）。
    history 起始若非 user（少见）也兜底成一轮。
    """
    turns: list[list[dict]] = []
    cur: list[dict] = []
    for msg in history:
        if msg.get("role") == "user" and cur:
            turns.append(cur)
            cur = []
        cur.append(msg)
    if cur:
        turns.append(cur)
    return turns


def compress_history(
    history: list[dict],
    *,
    trigger_tokens: int = COMPACT_TRIGGER_TOKENS,
    keep_thinking_turns: int = COMPACT_KEEP_THINKING_TURNS,
    keep_toolresult_turns: int = COMPACT_KEEP_TOOLRESULT_TURNS,
) -> list[dict]:
    """压缩会话历史（非破坏性，返回新 list；改动到的 msg 浅拷贝，绝不 mutate 入参）。

    低于阈值原样返回。否则按「距末尾轮序」处理已完成轮：
    - 最近 keep_thinking_turns 轮**外**：assistant 上剥 `_anthropic_thinking_blocks`/`reasoning_content`。
      （历史完成轮的 assistant 即使含 tool_use，剥掉 thinking 后仍合法 —— 签名严格性只针对进行中 turn。）
    - 最近 keep_toolresult_turns 轮**外**：role=='tool' 的 content → 占位符；role/tool_call_id/name 保留，
      tool_use/tool_result 配对不破。两种 dialect 都合法（改的只是 tool 消息的 content 字符串）。

    注：reasoning_content 剥离对 DeepSeek（OpenAI dialect）—— 跨轮 DeepSeek 不要求回传旧轮 reasoning，
    within-turn 强制回传的那条不在 history 里（压缩不碰当前 turn），故安全；多 provider 回归验证兜底。
    """
    if not history:
        return history
    if estimate_tokens(history) <= trigger_tokens:
        return history

    turns = _split_turns(history)
    n = len(turns)
    out: list[dict] = []
    stripped_thinking = 0
    cleared_tools = 0
    for idx, turn in enumerate(turns):
        from_end = n - idx  # 最后一轮 = 1
        strip_thinking = from_end > keep_thinking_turns
        strip_toolresult = from_end > keep_toolresult_turns
        for msg in turn:
            role = msg.get("role")
            if (
                role == "assistant"
                and strip_thinking
                and ("_anthropic_thinking_blocks" in msg or "reasoning_content" in msg)
            ):
                msg = {
                    k: v
                    for k, v in msg.items()
                    if k not in ("_anthropic_thinking_blocks", "reasoning_content")
                }
                stripped_thinking += 1
            elif (
                role == "tool"
                and strip_toolresult
                and msg.get("content") != _TOOLRESULT_PLACEHOLDER
            ):
                msg = {**msg, "content": _TOOLRESULT_PLACEHOLDER}
                cleared_tools += 1
            out.append(msg)

    if stripped_thinking or cleared_tools:
        logger.debug(
            "chat 历史压缩：%d 轮，剥思考 %d 条、占位工具结果 %d 条",
            n, stripped_thinking, cleared_tools,
        )
    return out


def stable_cache_anchor(
    history: list[dict],
    *,
    keep_thinking_turns: int = COMPACT_KEEP_THINKING_TURNS,
    keep_toolresult_turns: int = COMPACT_KEEP_TOOLRESULT_TURNS,
) -> int | None:
    """返回「稳定占位区末条」消息在 `history` 中的索引（缓存锚点用），无合适锚点则 None。

    背景：盘中消息区只有「末消息」一个缓存断点 → 整段历史是不可分缓存条目；compaction 每轮把
    刚滑出保留窗的那一轮压成占位（中段一字节变），令该条目整体作废、被 2× 重写整段历史。

    锚点 = **紧贴 kept 完整窗之前的那一轮的末条消息**。该条及之前的历史逐轮**字节恒定**（占位一旦
    生成不再变、思考一旦剥不再回），故可作跨轮命中的缓存边界；kept 窗 + 当前轮在锚点之后、逐轮重写
    （量小，仅 1~2 轮）。适配器据此把一个断点钉在锚点、回收块B 名额，让整段稳定历史被 0.1× 命中。

    **闸门在调用方**（`chat_engine` 用压缩前估算判断本轮是否触发了压缩，仅触发时才调用本函数）——
    不在此对**压缩后**的 history 复检 token 阈值：占位会把估算压回阈值下，复检会恰在最需要锚点的
    边界/稳态压缩轮把它误关掉、退回单末消息断点招致整段 2× 重写。本函数只算结构性锚点，无足够
    稳定区（`anchor_turn < 0`）则 None。锚点逐轮前移 ~1 轮（<20 块，满足 Anthropic 20-block 回看）；
    kept 窗取思考/工具两个保留轮的较大者。
    """
    if not history:
        return None
    turns = _split_turns(history)
    n = len(turns)
    keep = max(keep_thinking_turns, keep_toolresult_turns)
    anchor_turn = n - keep - 1  # 紧贴 kept 窗之前的那一轮（其 tool 占位、thinking 已剥，逐轮恒定）
    if anchor_turn < 0:
        return None
    # 该轮末条消息在 history 中的索引 = 前 (anchor_turn+1) 轮长度之和 - 1
    return sum(len(t) for t in turns[: anchor_turn + 1]) - 1
