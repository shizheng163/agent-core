"""Anthropic SDK 适配层。

把 LLMClient.create() 的 OpenAI-风格 kwargs 转成 Anthropic Messages API 调用，
再把响应转回 OpenAI-同构 SimpleNamespace，让 agents/base._run_loop 等下游
完全无感知。

核心动机：Poe 等代理在 OpenAI-compatible 路径上会丢 Claude 的 thinking 内容、
且长 thinking 时容易掐连接。走 anthropic SDK + Poe 原生 Anthropic 端点
（https://api.poe.com）可以拿到原生 thinking_blocks（含 signature），
并且 SDK 自带的连接管理对长思考更稳定。

转换要点：
- messages：OpenAI 的 `role:system` 抽到 Anthropic 顶层 `system` 参数；
  `role:tool` 合并到下一条 user message 的 content blocks（type=tool_result）；
  assistant 上若挂着 `_anthropic_thinking_blocks` 私有字段，原样还原到 content
  blocks 头部（保 signature，多轮 tool_use 场景必须）
- tools：OpenAI 的 `{type:function, function:{name, description, parameters}}` →
  Anthropic 的 `{name, description, input_schema}`
- thinking：openai 透传形式 `extra_body={"thinking": {...}}` 抽到 anthropic
  原生 thinking 参数；强制 temperature=1.0
- response：content blocks 拍平 — text → message.content，thinking →
  message.reasoning_content + model_extra["_anthropic_thinking_blocks"]
  （原始 dict，保 signature），tool_use → message.tool_calls
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from anthropic import AsyncAnthropic

logger = logging.getLogger(__name__)


class ThinkingBudgetExhaustedError(RuntimeError):
    """thinking 跑飞（thinking 有内容、content 为空、无 tool_use）的 silent failure。

    Poe 等代理对 Anthropic `budget_tokens` 软限不强制，sonnet-4.6 实测会把思考链
    写到远超 budget 的长度，把 content 预算耗光 → 流式结束时拿不到任何正文。
    抛此专用异常，让上层重试循环识别后**剥离 thinking 重试**（而非原样重发必然再炸）。
    """


def _log_and_record_usage(model: str, usage: SimpleNamespace) -> None:
    """打印单次 Anthropic 调用的缓存命中情况 + 进程级累计。"""
    import llm.token_stats as token_stats

    prompt = getattr(usage, "prompt_tokens", 0) or 0
    cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
    cache_write = getattr(usage, "cache_creation_input_tokens", 0) or 0
    completion = getattr(usage, "completion_tokens", 0) or 0
    total_in = prompt + cache_read + cache_write
    hit = (cache_read / total_in * 100) if total_in else 0.0
    logger.info(
        "anthropic usage | model=%s prompt=%d cache_read=%d cache_write=%d completion=%d hit=%.0f%%",
        model, prompt, cache_read, cache_write, completion, hit,
    )
    from llm.thinking import current_agent_var
    token_stats.record(
        model=model,
        prompt=prompt + cache_write,
        cached=cache_read,
        completion=completion,
        cache_write=cache_write,
        agent_label=current_agent_var.get(),
    )


# ============================================================
# OpenAI → Anthropic 入参转换
# ============================================================


def _convert_user_content(content: Any) -> Any:
    """user content 的规范形态(OpenAI 块)→ Anthropic 方言。

    字符串原样返回；块列表里 `text`→Anthropic `text`，`image_url` 的 base64
    data-url→`{"type":"image","source":{"type":"base64",..}}`。这是「LLM 层多模态
    规范 = OpenAI 块、各 adapter 翻译」契约在 Anthropic 侧的落点。
    无法解析的图片块降级为提示文本，避免整条消息发不出去。
    """
    if not isinstance(content, list):
        return content
    from llm.content import parse_data_url

    out: list[dict] = []
    for blk in content:
        if not isinstance(blk, dict):
            continue
        btype = blk.get("type")
        if btype == "text":
            out.append({"type": "text", "text": blk.get("text", "")})
        elif btype == "image_url":
            url = (blk.get("image_url") or {}).get("url", "")
            parsed = parse_data_url(url)
            if parsed is None:
                # Anthropic 也支持 {"type":"image","source":{"type":"url","url":..}}，
                # 但 Poe 网关未必能取外链；这里只接受内联 base64，其余降级。
                out.append({"type": "text", "text": "[图片无法解析]"})
                continue
            media_type, b64 = parsed
            out.append({
                "type": "image",
                "source": {"type": "base64", "media_type": media_type, "data": b64},
            })
        else:
            # 未知块原样保留（防御）
            out.append(blk)
    return out or ""


def _convert_messages(messages: list[dict]) -> tuple[list[str], list[dict]]:
    """OpenAI messages list → (system_prompt, anthropic_messages)。

    转换规则：
    1. role:system → 抽出来作为 Anthropic 顶层 `system` 参数（取所有 system 拼接）
    2. role:user / role:assistant → 直接搬过去，content 保持 string 或 blocks
    3. role:tool → 转成 user message 的 content block `{type:"tool_result", tool_use_id, content}`，
       与上一条/相邻 tool 合并（Anthropic 要求多个 tool_result 在同一条 user 消息里）
    4. assistant message 上的 `_anthropic_thinking_blocks`（私有字段）→ 原样塞回 content blocks 头部
    5. assistant message 上的 `tool_calls` → 转成 content block `{type:"tool_use", id, name, input}`
    """
    system_parts: list[str] = []
    out: list[dict] = []
    # 累积器：连续 tool 消息合并到一条 user 消息
    pending_tool_results: list[dict] = []
    # 缓存锚点标记透传：源消息带 `_cache_anchor` → 落到转换后对应的 out 条目上（供适配器钉断点）。
    # tool 消息会被合并成一条 user 消息，故锚点若是 tool 需延到 flush 时打到合并条目上。
    pending_anchor = False

    def _flush_tool_results():
        nonlocal pending_tool_results, pending_anchor
        if pending_tool_results:
            out.append({"role": "user", "content": pending_tool_results})
            pending_tool_results = []
            if pending_anchor:
                out[-1]["_cache_anchor"] = True
                pending_anchor = False

    for msg in messages:
        role = msg.get("role")

        if role == "system":
            content = msg.get("content")
            if isinstance(content, str) and content:
                system_parts.append(content)
            elif isinstance(content, list):
                # 防御：少见但允许 list-of-blocks 形式
                for blk in content:
                    if isinstance(blk, dict) and blk.get("type") == "text":
                        system_parts.append(blk.get("text", ""))
            continue

        if role == "tool":
            # tool_call_id 必给（OpenAI 必有，Anthropic 必填）
            tool_result_content = msg.get("content")
            # content 通常是 json string；Anthropic 接受 string 或 list-of-blocks
            pending_tool_results.append({
                "type": "tool_result",
                "tool_use_id": msg.get("tool_call_id"),
                "content": tool_result_content if isinstance(tool_result_content, str)
                else json.dumps(tool_result_content, ensure_ascii=False),
            })
            if msg.get("_cache_anchor"):
                pending_anchor = True  # 延到合并 flush 时打到那条 user 消息上
            continue

        # 非 tool 角色：先 flush 待定 tool_results
        _flush_tool_results()

        if role == "user":
            out.append({"role": "user", "content": _convert_user_content(msg.get("content", ""))})
            if msg.get("_cache_anchor"):
                out[-1]["_cache_anchor"] = True
            continue

        if role == "assistant":
            blocks: list[dict] = []
            # 多轮 thinking 严格回传：原样还原 thinking blocks 到头部
            thinking_blocks = msg.get("_anthropic_thinking_blocks") or []
            for tb in thinking_blocks:
                # 原始 dict 必须含 signature（adapter 落盘时已保留）
                blocks.append(dict(tb))
            content = msg.get("content")
            if content:
                blocks.append({"type": "text", "text": content})
            tool_calls = msg.get("tool_calls") or []
            for tc in tool_calls:
                # OpenAI 风格：{id, type:"function", function:{name, arguments(str)}}
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments") or "{}"
                try:
                    parsed_input = json.loads(raw_args)
                except json.JSONDecodeError:
                    parsed_input = {"_raw": raw_args}
                blocks.append({
                    "type": "tool_use",
                    "id": tc.get("id"),
                    "name": fn.get("name"),
                    "input": parsed_input,
                })
            if not blocks:
                # 空 assistant 用空 text block 兜底（Anthropic 要求非空 content）
                blocks.append({"type": "text", "text": ""})
            out.append({"role": "assistant", "content": blocks})
            if msg.get("_cache_anchor"):
                out[-1]["_cache_anchor"] = True
            continue

        # 未知角色：保底原样放入
        out.append({"role": role or "user", "content": msg.get("content", "")})

    _flush_tool_results()

    # 返回 system 块列表（每条 role:system message 一块），保留边界供 adapter 分别打
    # cache_control 断点（双块缓存：静态前缀块 + 动态块）。单块 agent → 1 元素列表。
    system_blocks = [s for s in system_parts if s]
    return system_blocks, out


_MAX_CACHE_BREAKPOINTS = 4  # Anthropic 单请求 cache_control 断点上限
# 静态段（tools + 块A 静态前缀）用 1h TTL：跨会话字节恒定、值得保温久点，扛住「隔几分钟/上小时
# 再问一句」的 idle（默认 5min ephemeral 一过就凉）。**Anthropic 约束：所有 1h 断点须排在所有
# 5min 断点之前**；渲染序 tools→块A→块B→messages，故 1h 只能给最靠前的 tools + 块A，其余 5min。
_STATIC_CACHE_1H = {"type": "ephemeral", "ttl": "1h"}
_CACHE_5M = {"type": "ephemeral"}


def _build_system_blocks(
    blocks: list[str], *, has_tools: bool, has_msg_breakpoint: bool = False,
    has_anchor: bool = False, cache_ttl: str | None = None,
) -> list[dict]:
    """system 块列表 → Anthropic system 参数（逐块打 cache_control）。

    断点总数（system 块 + tools 占 1 + 末消息占 1 + 历史锚点占 1）≤ _MAX_CACHE_BREAKPOINTS。
    超出时只给靠前的块打（靠前 = 越稳定/越可共享，优先缓存）。挤占优先级：静态前缀 A > tools >
    末消息/锚点 > 动态块 B（先丢 B 的断点）。两种典型布局，恰好用满 4 个：
    - 无锚点（盘前/短会话）：[块A, 块B] + tools + 末消息。
    - 有锚点（盘中长会话，见 `_tag_anchor_message_cache`）：[块A] + tools + 锚点 + 末消息 ——
      **块B 让出断点名额给历史锚点**；块B 本身仍被锚点那条前缀一起缓存（锚点在块B 之后），不亏。

    默认第一块（块A 静态前缀，跨会话恒定）用 1h TTL，其余块（块B 动态）用 5min。
    `cache_ttl=="1h"`（盘中 copilot）时**所有**块都用 1h —— 配合 tools/锚点/末消息也 1h，全 1h
    无混排，满足「1h 须排在 5min 前」约束。
    """
    budget = (
        _MAX_CACHE_BREAKPOINTS
        - (1 if has_tools else 0)
        - (1 if has_msg_breakpoint else 0)
        - (1 if has_anchor else 0)
    )
    force_1h = cache_ttl == "1h"
    out: list[dict] = []
    for i, text in enumerate(blocks):
        blk: dict[str, Any] = {"type": "text", "text": text}
        if i < budget:
            blk["cache_control"] = dict(
                _STATIC_CACHE_1H if (force_1h or i == 0) else _CACHE_5M
            )
        out.append(blk)
    return out


def _has_reusable_prefix(messages_raw: list[dict]) -> bool:
    """messages 中是否已有 assistant/tool 消息（即存在可跨调用复用的对话前缀）。

    用于门控末消息缓存断点：首次单发调用（只有 system+system+user）无可复用前缀，
    打断点只会给「永不复用」的 user 段付 1.25x 写入溢价纯亏 —— 跳过。处于工具循环中段
    （iter≥2 已含 assistant tool_call + tool 结果）或带历史的多轮对话才打。
    """
    return any(m.get("role") in ("assistant", "tool") for m in messages_raw)


def _apply_cache_control(msg: dict, cc: dict) -> bool:
    """在一条消息的最后一个 content block 上打 cache_control（原地修改）。返回是否成功。

    content 为 block 列表 → 打最后一个 dict 块；为非空字符串 → 包成 text block 再打。
    空/无法处理则跳过返回 False（防御）。
    """
    content = msg.get("content")
    if isinstance(content, list) and content:
        for blk in reversed(content):
            if isinstance(blk, dict):
                blk["cache_control"] = dict(cc)
                return True
    elif isinstance(content, str) and content:
        msg["content"] = [{"type": "text", "text": content, "cache_control": dict(cc)}]
        return True
    return False


def _tag_last_message_cache(
    anthropic_messages: list[dict], *, cache_ttl: str | None = None
) -> None:
    """在最后一条消息上打 cache_control（增量多轮缓存：保住 turn 内多迭代重发前缀的命中）。

    默认 5min；`cache_ttl=="1h"`（盘中 copilot）时打 1h，让整段对话前缀扛过盘中问盘间隔。
    """
    cc = dict(_STATIC_CACHE_1H) if cache_ttl == "1h" else {"type": "ephemeral"}
    if anthropic_messages:
        _apply_cache_control(anthropic_messages[-1], cc)


def _tag_anchor_message_cache(
    anthropic_messages: list[dict], *, cache_ttl: str | None = None
) -> bool:
    """给带 `_cache_anchor` 标记的消息打 cache_control 断点，并剥除该私有标记。返回是否打成。

    锚点 = compaction「稳定占位区末条」（见 `compaction.stable_cache_anchor` + `chat_engine`），
    其前缀逐轮字节恒定 → 跨轮命中、只重写 kept 窗+当前轮。标记由 `_convert_messages` 从源消息
    透传到转换后的消息上；**必须在此剥除**（Anthropic API 不接受未知 message 键）。
    """
    cc = dict(_STATIC_CACHE_1H) if cache_ttl == "1h" else {"type": "ephemeral"}
    tagged = False
    for m in anthropic_messages:
        if m.pop("_cache_anchor", None):
            # 只在首个标记处打断点；即便 apply 失败也已剥除标记（避免泄漏给 API）
            if not tagged and _apply_cache_control(m, cc):
                tagged = True
    return tagged


def _convert_tools(tools: list[dict] | None) -> list[dict] | None:
    """OpenAI function-calling tool schema → Anthropic tool schema。

    OpenAI: {"type":"function","function":{"name","description","parameters"}}
    Anthropic: {"name","description","input_schema"}
    """
    if not tools:
        return None
    out = []
    for t in tools:
        fn = t.get("function") if isinstance(t, dict) else None
        if fn:
            out.append({
                "name": fn.get("name"),
                "description": fn.get("description", ""),
                "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
            })
        elif isinstance(t, dict) and "name" in t and "input_schema" in t:
            # 已经是 anthropic 格式，原样透传
            out.append(t)
    return out or None


def _convert_tool_choice(tool_choice: Any) -> dict | None:
    """OpenAI tool_choice → Anthropic tool_choice。

    OpenAI: "auto" / "required" / "none" / {"type":"function","function":{"name":"x"}}
    Anthropic: {"type":"auto"} / {"type":"any"} / {"type":"tool","name":"x"}
    """
    if tool_choice is None or tool_choice == "auto":
        return {"type": "auto"}
    if tool_choice == "required":
        return {"type": "any"}
    if tool_choice == "none":
        return None  # Anthropic 不支持显式 "none"；直接不传 tools 即可（由上层控制）
    if isinstance(tool_choice, dict):
        fn = tool_choice.get("function") or {}
        name = fn.get("name") or tool_choice.get("name")
        if name:
            return {"type": "tool", "name": name}
    return {"type": "auto"}


def _extract_thinking_param(extra_body: dict | None) -> dict | None:
    """从 OpenAI 透传形式的 extra_body 抽出 Anthropic thinking 参数。

    上游 _build_thinking_kwargs 对 anthropic dialect 返回两种形态之一：
        {"extra_body": {"thinking": {"type": "enabled", "budget_tokens": N}}}      # sonnet-4.6 等
        {"extra_body": {"thinking": {"type": "adaptive", "display": "summarized"}}}  # Opus 4.7+
    本函数对形态不敏感，原样取出透传给 anthropic SDK。
    """
    if not extra_body:
        return None
    return extra_body.get("thinking")


# ============================================================
# Anthropic → OpenAI 响应转换
# ============================================================


def _extract_1h_cache_write(usage_raw: Any) -> int:
    """从 usage.cache_creation 取 1h ephemeral 写入 token（object 或 dict 均兼容）；无则 0。"""
    cc = getattr(usage_raw, "cache_creation", None)
    if cc is None:
        return 0
    if isinstance(cc, dict):
        return int(cc.get("ephemeral_1h_input_tokens", 0) or 0)
    return int(getattr(cc, "ephemeral_1h_input_tokens", 0) or 0)


def _convert_response(resp: Any) -> SimpleNamespace:
    """Anthropic Message → OpenAI-同构 SimpleNamespace。

    返回结构：
        SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(
                    content: str,                 # 拼接的 text blocks
                    tool_calls: list | None,      # 转换后的 tool_use blocks
                    reasoning_content: str | None,# thinking blocks 文本拼接
                    model_extra={                 # _anthropic_thinking_blocks 原始 dict 列表
                        "_anthropic_thinking_blocks": [...],
                    },
                ),
                finish_reason: str,
            )],
            usage=SimpleNamespace(prompt_tokens, completion_tokens, total_tokens),
        )
    """
    text_parts: list[str] = []
    thinking_text_parts: list[str] = []
    thinking_blocks_raw: list[dict] = []
    tool_calls: list[Any] = []

    blocks = getattr(resp, "content", None) or []
    for blk in blocks:
        btype = getattr(blk, "type", None) or (blk.get("type") if isinstance(blk, dict) else None)
        if btype == "text":
            text_parts.append(getattr(blk, "text", None) or (blk.get("text") if isinstance(blk, dict) else "") or "")
        elif btype == "thinking":
            tb_text = getattr(blk, "thinking", None) or (blk.get("thinking") if isinstance(blk, dict) else "") or ""
            thinking_text_parts.append(tb_text)
            # 完整原始 dict（含 signature）必须保留供多轮回传
            if hasattr(blk, "model_dump"):
                thinking_blocks_raw.append(blk.model_dump())
            elif isinstance(blk, dict):
                thinking_blocks_raw.append(dict(blk))
            else:
                # 退化兜底：手动构造（不含 signature 也勉强可用，但多轮可能失败）
                thinking_blocks_raw.append({
                    "type": "thinking",
                    "thinking": tb_text,
                    "signature": getattr(blk, "signature", ""),
                })
        elif btype == "redacted_thinking":
            # Anthropic 安全机制：内部把高敏 thinking 加密成 opaque blob，必须原样回传
            if hasattr(blk, "model_dump"):
                thinking_blocks_raw.append(blk.model_dump())
            elif isinstance(blk, dict):
                thinking_blocks_raw.append(dict(blk))
        elif btype == "tool_use":
            block_id = getattr(blk, "id", None) or (blk.get("id") if isinstance(blk, dict) else None)
            name = getattr(blk, "name", None) or (blk.get("name") if isinstance(blk, dict) else None)
            tool_input = getattr(blk, "input", None) or (blk.get("input") if isinstance(blk, dict) else None) or {}
            tool_calls.append(SimpleNamespace(
                id=block_id,
                type="function",
                function=SimpleNamespace(
                    name=name,
                    arguments=json.dumps(tool_input, ensure_ascii=False, default=str),
                ),
            ))

    full_content = "".join(text_parts)
    full_reasoning = "".join(thinking_text_parts)

    msg = SimpleNamespace(
        content=full_content,
        tool_calls=tool_calls or None,
    )
    if full_reasoning:
        msg.reasoning_content = full_reasoning
    # model_extra 是 OpenAI Pydantic 模型的"未知字段桶"；adapter 这里手工补一个
    # dict 让下游 _run_loop / debug_dump 统一从 model_extra 取 _anthropic_thinking_blocks
    if thinking_blocks_raw:
        msg.model_extra = {"_anthropic_thinking_blocks": thinking_blocks_raw}
    else:
        msg.model_extra = {}

    # Anthropic stop_reason → OpenAI finish_reason
    stop_reason = getattr(resp, "stop_reason", None)
    finish_reason_map = {
        "end_turn": "stop",
        "max_tokens": "length",
        "tool_use": "tool_calls",
        "stop_sequence": "stop",
    }
    finish_reason = finish_reason_map.get(stop_reason, stop_reason or "stop")

    usage_raw = getattr(resp, "usage", None)
    if usage_raw is not None:
        in_tok = getattr(usage_raw, "input_tokens", 0) or 0
        out_tok = getattr(usage_raw, "output_tokens", 0) or 0
        # 缓存读/写 token 由 Anthropic 单独计费，不计入 input_tokens。
        cache_read = getattr(usage_raw, "cache_read_input_tokens", 0) or 0
        cache_write = getattr(usage_raw, "cache_creation_input_tokens", 0) or 0
        # 写入按 TTL 拆分：1h ephemeral 写入计 2x，5min 计 1.25x（混用 TTL 时 Anthropic 在
        # usage.cache_creation.ephemeral_{5m,1h}_input_tokens 给出拆分）。取不到则按全 5min。
        cache_write_1h = _extract_1h_cache_write(usage_raw)
        usage = SimpleNamespace(
            prompt_tokens=in_tok,
            completion_tokens=out_tok,
            total_tokens=in_tok + out_tok,
            cache_read_input_tokens=cache_read,
            cache_creation_input_tokens=cache_write,
            cache_creation_1h_input_tokens=cache_write_1h,
            cached_tokens=cache_read,
        )
    else:
        usage = SimpleNamespace(
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
            cached_tokens=0,
        )

    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg, finish_reason=finish_reason)],
        usage=usage,
    )


# ============================================================
# Streaming：消费 anthropic SDK stream events 并打进度日志
# ============================================================


async def _call_anthropic_streaming(anthropic_client: AsyncAnthropic, req_kwargs: dict) -> Any:
    """走 anthropic SDK 的 messages.stream() context manager。

    优点（相对 OpenAI Chat Completions stream）：
    - SDK 自动累积 final_message（含完整 thinking_blocks 含 signature），无需手动拼装
    - thinking_delta / text_delta / input_json_delta 事件流原生分类
    - 长 thinking 阶段也会持续 ping，连接更稳定

    本函数职责：消费 event 流打进度日志（每 5s 一次，与 openai_adapter 节奏一致），
    最后用 get_final_message() 拿完整 Message 返回给 call_anthropic 走响应转换。
    """
    start = time.monotonic()
    last_progress_at = start
    first_token_at: float | None = None
    event_count = 0
    text_chars = 0
    thinking_chars = 0
    tool_args_chars = 0
    current_phase = "init"

    async with anthropic_client.messages.stream(**req_kwargs) as stream:
        async for event in stream:
            event_count += 1
            # SDK 把所有 server-sent events 解析成对象；用 type 字段分类
            etype = getattr(event, "type", None)

            # 事件细化（rough 分类，不强 schema 校验）
            if etype == "content_block_start":
                blk = getattr(event, "content_block", None)
                btype = getattr(blk, "type", None) if blk else None
                if btype == "thinking":
                    current_phase = "thinking"
                elif btype == "text":
                    current_phase = "content"
                elif btype == "tool_use":
                    current_phase = "tool_calls"
                if first_token_at is None:
                    first_token_at = time.monotonic() - start
            elif etype == "content_block_delta":
                delta = getattr(event, "delta", None)
                dtype = getattr(delta, "type", None) if delta else None
                if dtype == "thinking_delta":
                    thinking_chars += len(getattr(delta, "thinking", "") or "")
                    if first_token_at is None:
                        first_token_at = time.monotonic() - start
                elif dtype == "text_delta":
                    text_chars += len(getattr(delta, "text", "") or "")
                    if first_token_at is None:
                        first_token_at = time.monotonic() - start
                elif dtype == "input_json_delta":
                    tool_args_chars += len(getattr(delta, "partial_json", "") or "")
                    if first_token_at is None:
                        first_token_at = time.monotonic() - start
                elif dtype == "signature_delta":
                    # thinking signature 增量；SDK 自动落到 thinking block 上，这里无需累积
                    pass

            # 进度日志：每 5s 打一次
            now = time.monotonic()
            if first_token_at is not None and (now - last_progress_at >= 5.0):
                logger.info(
                    "📡 anthropic stream | 耗时=%.1fs | first_token=%.1fs | events=%d | "
                    "phase=%s | content=%d 字 | thinking=%d 字 | tool_args=%d 字",
                    now - start, first_token_at, event_count, current_phase,
                    text_chars, thinking_chars, tool_args_chars,
                )
                last_progress_at = now

        final_message = await stream.get_final_message()

    total_elapsed = time.monotonic() - start
    if first_token_at is not None:
        logger.info(
            "📡 anthropic stream 完成 | first_token=%.1fs total=%.1fs events=%d "
            "| content=%d 字 thinking=%d 字 tool_args=%d 字",
            first_token_at, total_elapsed, event_count,
            text_chars, thinking_chars, tool_args_chars,
        )
    else:
        logger.warning(
            "📡 anthropic stream finished without any delta (total=%.1fs, events=%d)",
            total_elapsed, event_count,
        )

    # 防御：thinking 模式下 max_tokens 配额不足时会出现「thinking 有内容、content 为空、无 tool_use」
    # 的 silent failure（参考 b948a58 切原生协议后 Step B 翻车）。直接抛错让上层 retry / fail-loud。
    if text_chars == 0 and thinking_chars > 0 and tool_args_chars == 0:
        raise ThinkingBudgetExhaustedError(
            f"Anthropic stream produced thinking={thinking_chars} 字 but content=0; "
            f"likely max_tokens budget exhausted by thinking. "
            f"req max_tokens={req_kwargs.get('max_tokens')}, "
            f"thinking budget={(req_kwargs.get('thinking') or {}).get('budget_tokens', 0)}"
        )

    return final_message


# ============================================================
# 主调用入口
# ============================================================


def _normalize_anthropic_model(model: str) -> str:
    """剥掉 `anthropic/` / `openai/` 等 vendor 前缀。

    项目 settings.yaml 统一用 `vendor/model` 命名，但 anthropic SDK + Poe
    要求纯模型名（如 `claude-sonnet-4.6`）。规则与 openai_adapter 的
    _normalize_model_for_gateway 一致。
    """
    if not model or "/" not in model:
        return model
    return model.split("/", 1)[1]


def _strip_thinking_for_retry(kwargs: dict) -> dict:
    """从 anthropic kwargs 剥掉 thinking 字段，用于 budget_tokens 不被支持时的 fallback。"""
    cleaned = dict(kwargs)
    cleaned.pop("thinking", None)
    return cleaned


def _build_anthropic_req_kwargs(
    kwargs: dict, *, cache_ttl: str | None = None
) -> tuple[str, dict]:
    """OpenAI 风格 kwargs → (model, anthropic req_kwargs)。

    纯参数转换（消息/工具/tool_choice/thinking/max_tokens 预算），无副作用、无 IO。
    供非流式 call_anthropic 与流式 _stream_anthropic_events 共用，避免复制 max_tokens
    预算这段微妙逻辑（单一真相源）。

    `cache_ttl="1h"`（盘中 copilot 专用）：把动态块B + 末消息的缓存 TTL 升到 1h，扛过盘中
    问盘间隔；默认 None → 现状（块A 1h、块B/末消息 5min）。
    """
    # --- 参数转换 ---
    model = _normalize_anthropic_model(kwargs.get("model", ""))
    messages_raw = kwargs.get("messages", [])
    tools_raw = kwargs.get("tools")
    tool_choice_raw = kwargs.get("tool_choice")
    extra_body = kwargs.get("extra_body") or {}

    system_blocks, anthropic_messages = _convert_messages(messages_raw)
    # 历史缓存锚点（盘中长会话）：给「稳定占位区末条」打断点，让整段稳定历史跨轮 0.1× 命中、
    # 只重写 kept 窗+当前轮——根治 compaction 每轮突变令单一末消息断点整段 2× 重写。无标记则
    # 返回 False（盘前/短会话走原布局）。**无条件调用**：它同时剥除私有 `_cache_anchor` 标记，
    # 防止泄漏给 Anthropic API。
    has_anchor = _tag_anchor_message_cache(anthropic_messages, cache_ttl=cache_ttl)
    # 增量多轮缓存：有可复用对话前缀时（工具循环 iter≥2 / 多轮历史）给末消息打断点，
    # 让重发的前缀命中缓存（~1 折）而非全价 —— 直击「同 turn 内多轮重复全价计费」。
    has_msg_breakpoint = _has_reusable_prefix(messages_raw)
    if has_msg_breakpoint:
        _tag_last_message_cache(anthropic_messages, cache_ttl=cache_ttl)
    anthropic_tools = _convert_tools(tools_raw)
    anthropic_tool_choice = (
        _convert_tool_choice(tool_choice_raw) if anthropic_tools else None
    )
    thinking_param = _extract_thinking_param(extra_body)

    # temperature：thinking 开启时 Anthropic 要求 1.0；否则透传
    temperature = kwargs.get("temperature", 0.3)
    if thinking_param:
        temperature = 1.0

    # max_tokens：Anthropic 必填（OpenAI 可省）；缺省给个安全大值
    # 关键 1：Anthropic 协议下 max_tokens 必须 > budget_tokens，差值是 content 实际可写预算。
    # 关键 2：thinking budget 是 *软* 限——实测 sonnet-4.6 在 budget=2000 时仍会把思考链写到
    #         17k+ token（5/29 SectorPosition 故障：thinking 16951 字、content=0、max_tokens=22384）。
    #         budget 调小并不会让模型少想（Poe 不强制软限），只会把 max_tokens 头寸压小、挤光 content。
    # 关键 3：max_tokens 只是 *上限不是计费量*——按实际生成 token 计费，调大它不花钱也不变慢。
    #         所以 thinking 开启时直接给一个 *绝对地板*，保证思考超限到 ~25k 后 content 仍有 ~15k 空间，
    #         主请求带着 thinking 一次成功，根本走不到「剥离 thinking 重试」的兜底（那才会掉推理质量）。
    # 公式：thinking 时 max_tokens >= max(budget*FACTOR + CONTENT_MIN, THINKING_FLOOR)，封顶 MAX_OUTPUT。
    CONTENT_MIN_TOKENS = 16384         # content 至少 16k token 预算
    THINKING_OVERRUN_FACTOR = 3        # 给 thinking 留 3 倍 budget 的实际生成空间
    THINKING_FLOOR_TOKENS = 40000      # thinking 开启时的 max_tokens 绝对地板（软限超支兜底，不计费）
    MAX_OUTPUT_TOKENS = 64000          # claude sonnet/opus extended output 硬上限
    user_max_tokens = kwargs.get("max_tokens")
    budget = (thinking_param or {}).get("budget_tokens", 0) if thinking_param else 0
    if thinking_param:
        # 只要开了 thinking 就给地板：adaptive 模式（无 budget_tokens，budget=0）也要保证
        # 思考 + content 有 ~40k 空间，不被压到 CONTENT_MIN 而截断。
        safe_max = max(budget * THINKING_OVERRUN_FACTOR + CONTENT_MIN_TOKENS, THINKING_FLOOR_TOKENS)
    else:
        safe_max = CONTENT_MIN_TOKENS
    if user_max_tokens is None:
        max_tokens = safe_max
    else:
        max_tokens = max(user_max_tokens, safe_max)
    max_tokens = min(max_tokens, MAX_OUTPUT_TOKENS)
    if thinking_param:
        logger.info(
            "anthropic budget plan | model=%s thinking_budget=%d max_tokens=%d (overrun_factor=%d content_min=%d floor=%d cap=%d)",
            model, budget, max_tokens, THINKING_OVERRUN_FACTOR, CONTENT_MIN_TOKENS, THINKING_FLOOR_TOKENS, MAX_OUTPUT_TOKENS,
        )

    req_kwargs: dict[str, Any] = {
        "model": model,
        "messages": anthropic_messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if system_blocks:
        # 多块 system + 逐块 cache_control（双块缓存）：静态前缀块跨实例共享（配预热），
        # 动态块仍在 system 缓存区供 within-agent iter2 命中。单块 agent → 1 块（同 Phase 1）。
        req_kwargs["system"] = _build_system_blocks(
            system_blocks,
            has_tools=bool(anthropic_tools),
            has_msg_breakpoint=has_msg_breakpoint,
            has_anchor=has_anchor,
            cache_ttl=cache_ttl,
        )
    if anthropic_tools:
        # 给最后一个 tool 打 cache_control 断点，前面所有 tool schema 一起进缓存。
        # tools 渲染序在块A 之前 → 须与块A 同为 1h（1h 断点必须排在 5min 之前）。
        anthropic_tools[-1] = {
            **anthropic_tools[-1],
            "cache_control": dict(_STATIC_CACHE_1H),
        }
        req_kwargs["tools"] = anthropic_tools
        if anthropic_tool_choice:
            req_kwargs["tool_choice"] = anthropic_tool_choice
    if thinking_param:
        req_kwargs["thinking"] = thinking_param

    return model, req_kwargs


async def _stream_anthropic_events(
    anthropic_client: AsyncAnthropic, *, cache_ttl: str | None = None, **kwargs
):
    """流式生成器孪生：消费 anthropic stream 同时 yield StreamEvent。

    与 _call_anthropic_streaming 同源（消费 messages.stream()），但**在事件循环内
    yield 文本/思考增量**，末尾 yield done(组装好的 OpenAI-同构 SimpleNamespace)。

    重试策略（与非流式 call_anthropic 对齐但适配生成器）：仅在**尚未 yield 任何正文**前
    才重试（BadRequest 剥 thinking / ThinkingBudgetExhausted 剥 thinking / 瞬时错误退避）；
    一旦已向用户吐字，错误直接上抛（中途重试会重复输出）。
    """
    from llm.events import StreamEvent
    from anthropic import (
        APIError as AnthropicAPIError,
        APIConnectionError as AnthropicAPIConnectionError,
        APITimeoutError as AnthropicAPITimeoutError,
        BadRequestError as AnthropicBadRequestError,
        RateLimitError as AnthropicRateLimitError,
    )

    model, req_kwargs = _build_anthropic_req_kwargs(kwargs, cache_ttl=cache_ttl)
    max_retries = kwargs.get("max_retries", 3)
    delay = 1.0
    thinking_stripped = False
    last_exc: Exception | None = None

    for attempt in range(max_retries):
        text_chars = 0
        thinking_chars = 0
        tool_args_chars = 0
        try:
            async with anthropic_client.messages.stream(**req_kwargs) as stream:
                async for event in stream:
                    etype = getattr(event, "type", None)
                    if etype == "content_block_start":
                        blk = getattr(event, "content_block", None)
                        if blk is not None and getattr(blk, "type", None) == "tool_use":
                            yield StreamEvent.tool_call_started(getattr(blk, "name", "") or "")
                    elif etype == "content_block_delta":
                        delta = getattr(event, "delta", None)
                        dtype = getattr(delta, "type", None) if delta else None
                        if dtype == "text_delta":
                            t = getattr(delta, "text", "") or ""
                            text_chars += len(t)
                            if t:
                                yield StreamEvent.text_delta(t)
                        elif dtype == "thinking_delta":
                            t = getattr(delta, "thinking", "") or ""
                            thinking_chars += len(t)
                            if t:
                                yield StreamEvent.reasoning_delta(t)
                        elif dtype == "input_json_delta":
                            tool_args_chars += len(getattr(delta, "partial_json", "") or "")
                final_message = await stream.get_final_message()

            # thinking 跑飞 silent failure 守卫（与非流式同款）
            if text_chars == 0 and thinking_chars > 0 and tool_args_chars == 0:
                raise ThinkingBudgetExhaustedError(
                    f"Anthropic stream produced thinking={thinking_chars} 字 but content=0; "
                    f"likely max_tokens budget exhausted by thinking."
                )

            out = _convert_response(final_message)
            _log_and_record_usage(model, out.usage)
            yield StreamEvent.done(out)
            return

        except (AnthropicBadRequestError, ThinkingBudgetExhaustedError) as e:
            # 仅在未吐正文前才能安全剥 thinking 重试
            err_body = str(getattr(e, "body", "") or e).lower()
            can_strip = (
                text_chars == 0
                and not thinking_stripped
                and req_kwargs.get("thinking")
                and (
                    isinstance(e, ThinkingBudgetExhaustedError)
                    or "thinking" in err_body
                    or "budget_tokens" in err_body
                )
            )
            if can_strip:
                logger.warning("anthropic stream 剥离 thinking 重试：%s", str(e)[:200])
                req_kwargs = _strip_thinking_for_retry(req_kwargs)
                req_kwargs["temperature"] = kwargs.get("temperature", 0.3)
                thinking_stripped = True
                continue
            raise
        except (
            AnthropicRateLimitError,
            AnthropicAPITimeoutError,
            AnthropicAPIConnectionError,
            AnthropicAPIError,
            TimeoutError,
        ) as e:
            last_exc = e
            if text_chars > 0:
                raise  # 已吐字，不能重试
            status_code = getattr(e, "status_code", None)
            # 鉴权/权限/404 等非瞬时 4xx 立即上抛（重试无意义且掩盖真因）
            if status_code in (401, 403, 404):
                logger.error("anthropic stream 非瞬时错误 (status=%s): %s", status_code, e)
                raise
            retry_delay = 2.0 if status_code in (502, 503) else delay
            logger.warning(
                "anthropic stream 失败 (attempt %d/%d) delay=%.1fs: %s",
                attempt + 1, max_retries, retry_delay, e,
            )
            await asyncio.sleep(retry_delay)
            delay *= 2

    # 重试耗尽：抛出真实最后异常（含 root cause），不要用泛化 RuntimeError 掩盖
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"anthropic stream 重试 {max_retries} 次仍失败 | model={model}")


async def call_anthropic(
    anthropic_client: AsyncAnthropic,
    *,
    max_retries: int = 3,
    stream: bool = False,
    cache_ttl: str | None = None,
    **kwargs,
) -> SimpleNamespace:
    """anthropic SDK 调用入口。

    入参兼容 LLMClient.create 的 OpenAI 风格 kwargs（model / messages / tools /
    tool_choice / temperature / max_tokens / extra_body 等）。内部完成 OpenAI →
    Anthropic 协议转换、调用、响应反向转换。
    """
    from anthropic import (
        APIError as AnthropicAPIError,
        APIConnectionError as AnthropicAPIConnectionError,
        APITimeoutError as AnthropicAPITimeoutError,
        BadRequestError as AnthropicBadRequestError,
        RateLimitError as AnthropicRateLimitError,
    )

    model, req_kwargs = _build_anthropic_req_kwargs(kwargs, cache_ttl=cache_ttl)

    # --- 重试循环 ---
    delay = 1.0
    thinking_stripped = False
    last_exc: Exception | None = None

    for attempt in range(max_retries):
        try:
            if stream:
                resp = await _call_anthropic_streaming(anthropic_client, req_kwargs)
            else:
                resp = await anthropic_client.messages.create(**req_kwargs)
            out = _convert_response(resp)
            _log_and_record_usage(model, out.usage)
            return out

        except AnthropicBadRequestError as e:
            err_body = str(getattr(e, "body", "") or e)
            # Claude Opus 4.7 等只支持 adaptive thinking；budget_tokens 会 400
            if not thinking_stripped and (
                "thinking" in err_body.lower()
                or "budget_tokens" in err_body.lower()
            ):
                logger.warning(
                    "Anthropic 400 含 thinking/budget 字段，剥离后重试：%s",
                    err_body[:200],
                )
                req_kwargs = _strip_thinking_for_retry(req_kwargs)
                # 剥 thinking 后 temperature 也回归用户原值
                req_kwargs["temperature"] = kwargs.get("temperature", 0.3)
                thinking_stripped = True
                continue
            last_exc = e
            logger.error("Anthropic 400 BadRequest: %s", err_body[:300])
            raise
        except ThinkingBudgetExhaustedError as e:
            # thinking 跑飞耗光 content 预算：剥离 thinking 重试一次（Poe 不强制 budget 软限）。
            # 已剥过仍失败 → 视为硬错误抛出，避免无限同样重发。
            last_exc = e
            if not thinking_stripped and req_kwargs.get("thinking"):
                logger.warning(
                    "thinking 耗光 content 预算（%s），剥离 thinking 重试", e,
                )
                req_kwargs = _strip_thinking_for_retry(req_kwargs)
                req_kwargs["temperature"] = kwargs.get("temperature", 0.3)
                thinking_stripped = True
                continue
            logger.error("thinking 剥离后仍无正文输出，放弃：%s", e)
            raise
        except (
            AnthropicRateLimitError,
            AnthropicAPITimeoutError,
            AnthropicAPIConnectionError,
            AnthropicAPIError,
            TimeoutError,
        ) as e:
            last_exc = e
            status_code = getattr(e, "status_code", None)
            retry_delay = 2.0 if status_code in (502, 503) else delay
            logger.warning(
                "Anthropic call failed (attempt %d/%d), delay(%.1fs): %s\n"
                "  model=%s status=%s body=%s",
                attempt + 1, max_retries, retry_delay, e,
                req_kwargs.get("model"), status_code, getattr(e, "body", None),
                exc_info=True,
            )
            await asyncio.sleep(retry_delay)
            delay *= 2
        except Exception as e:
            last_exc = e
            logger.error(
                "Anthropic call unexpected error (attempt %d/%d): %r",
                attempt + 1, max_retries, e, exc_info=True,
            )
            await asyncio.sleep(delay)
            delay *= 2

    assert last_exc is not None
    raise last_exc
