"""盘中对话助手核心：流式多轮 ReAct 引擎。

仅依赖 `LLMClient.stream()`（provider 无关）+ 工具注册表 + agents.base 的共享件，
不直接 import 任何 LLM SDK。一次 stream_turn = 一个用户回合：

    LLM 流式 → (text/reasoning/tool_call 增量逐个 yield) → done 事件解析 tool_calls
    → 有则执行工具(yield tool_call/tool_result) → 把 tool 结果回灌 → 再来一轮
    → 直到无 tool_calls → yield done(最终正文)

持久化：通过 `persist` 回调把每条新消息（user/assistant/tool）即时落盘，
即便流式中途断连也保留已完成部分。消息均为 OpenAI message 形状（含 Anthropic
thinking blocks 私有字段），可直接作为下一回合 history 喂回。

并发：引擎本身无锁、纯函数式；进程级 ctx 竞态（set_global_ctx / tushare get_pro）
由调用方（后端路由）用全局锁把整个回合串行化（单用户 MVP 足够）。
"""
from __future__ import annotations

import copy
import json
import logging
import uuid
from datetime import datetime
from typing import Any, AsyncIterator, Callable

from llm.thinking import assemble_assistant_message
from llm.pricing import compute_cost, normalize_usage
from tools.registry import execute_tool, get_openai_tools

from . import events
from .compaction import (
    COMPACT_KEEP_THINKING_TURNS,
    COMPACT_KEEP_TOOLRESULT_TURNS,
    COMPACT_TRIGGER_TOKENS,
    _TOOLRESULT_PLACEHOLDER,
    compress_history,
    estimate_tokens,
    stable_cache_anchor,
)

logger = logging.getLogger(__name__)

# 默认工具集（通用骨架）：领域知识 skill 读取 + 长期记忆 + demo 工具。
# 业务通过 cli 的 --tools / 直接传 tool_names 覆盖；execute 前按注册表过滤未注册名（防 KeyError）。
DEFAULT_TOOL_NAMES: list[str] = [
    # 领域知识（按需读取 .claude/skills 规则文档）
    "list_skills", "read_skill",
    # 长期记忆（存/查跨会话沉淀的习惯/规律/纪律）
    "save_memory", "search_memory",
    # 通用 demo 工具
    "read_file", "http_fetch", "calculator",
]


def resolve_tool_names(names: list[str] | None = None) -> list[str]:
    """过滤到注册表中实际存在的工具名（缺失名跳过并告警）。"""
    from tools.registry import _REGISTRY

    wanted = names or DEFAULT_TOOL_NAMES
    out = [n for n in wanted if n in _REGISTRY]
    missing = [n for n in wanted if n not in _REGISTRY]
    if missing:
        logger.warning("chat 工具名未注册，已跳过: %s", missing)
    return out

# agents.base._build_thinking_kwargs 复用（按 model/dialect 构造 thinking 透传）
try:  # 软依赖：缺失时退化为无思考
    from llm.thinking import _build_thinking_kwargs
except Exception:  # pragma: no cover
    def _build_thinking_kwargs(*_a, **_k) -> dict:  # type: ignore
        return {}


def _result_preview(result: dict, limit: int = 160) -> str:
    """工具结果摘要（给 UI 的 tool_result.preview）。"""
    if not isinstance(result, dict):
        return str(result)[:limit]
    if result.get("error"):
        return f"error: {result['error']}"[:limit]
    data = result.get("data", result)
    return json.dumps(data, ensure_ascii=False, default=str)[:limit]


def _flag_stale_year(result: Any, now_year: int) -> Any:
    """工具结果 data_date 年份 ≠ 当前年份时，注入显式 warning。

    防御模型把日期参数年份写错（如当前 2026 却传 20250605，Tushare 静默返回去年数据）。
    放在 chat 回路唯一汇聚点而非工具内：replay/eval/premarket 不走此处，故不会误报合法历史查询。
    就地修改并返回同一 dict（无 data_date / 非 dict 则原样返回）。
    """
    if not isinstance(result, dict):
        return result
    dd = result.get("data_date")
    if not isinstance(dd, str) or len(dd) < 4 or not dd[:4].isdigit():
        return result
    if int(dd[:4]) != now_year:
        result["warning"] = (
            f"⚠️ 本结果数据日 {dd} 与当前年份 {now_year} 不一致，疑似 date 参数年份写错。"
            "若你想查最近交易日，请重新调用且**不要传 date 参数**（工具会自动解析到最近交易日）；"
            "勿凭记忆推算日期，勿直接采用本结果。"
        )
    return result


def _redact_images(messages: list[dict]) -> list[dict]:
    """调试包瘦身：把 content 块里 image_url 的 base64 data-url 换成短占位，
    避免 turns.jsonl 因内联 base64 巨大。返回深拷贝，不动原 messages。"""
    out: list[dict] = []
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            out.append(msg)
            continue
        new_blocks: list[Any] = []
        for blk in content:
            if isinstance(blk, dict) and blk.get("type") == "image_url":
                url = (blk.get("image_url") or {}).get("url", "")
                n = len(url)
                new_blocks.append({"type": "image_url",
                                   "image_url": {"url": f"<image data-url, {n} chars 已省略>"}})
            else:
                new_blocks.append(blk)
        out.append({**msg, "content": new_blocks})
    return out


def _normalize_usage(resp: Any) -> dict:
    """provider usage 归一化。已抽到 llm.pricing.normalize_usage（与记忆聚合共用）；此处保留薄别名。"""
    return normalize_usage(resp)


async def stream_turn(
    llm: Any,
    *,
    model: str,
    system_prefix: str,
    system_dynamic: str,
    history: list[dict],
    user_text: str,
    tool_names: list[str],
    user_content: str | list | None = None,
    persist_user_content: str | list | None = None,
    thinking_config: Any = None,
    thinking: str = "off",
    temperature: float = 0.4,
    max_iterations: int = 8,
    compact_trigger_tokens: int = COMPACT_TRIGGER_TOKENS,
    compact_keep_thinking_turns: int = COMPACT_KEEP_THINKING_TURNS,
    compact_keep_toolresult_turns: int = COMPACT_KEEP_TOOLRESULT_TURNS,
    persist: Callable[[dict], None] | None = None,
    persist_turn: Callable[[dict], None] | None = None,
    cache_ttl: str | None = None,
) -> AsyncIterator[dict]:
    """跑一个用户回合，逐个 yield 事件 dict（见 events.py）。

    history 为本会话此前的消息（OpenAI 形状，不含本次 user）。
    - user_content：本回合 user 消息**喂模型的 content**（规范多模态块或字符串）；
      None 时回退到 user_text（纯文本回合，向后兼容）。
    - persist_user_content：本回合 user 消息**落盘的 content**（图片为精简引用块）；
      None 时回退到 user_text。喂模型态与落盘态分离：jsonl 存引用、上下文带 base64。
    - user_text：始终为纯文本（调试包/标题总结用）。
    - persist：每条新消息（user/assistant/tool）即时落盘（带 _turn_id/_msg_id）。
    - persist_turn：回合末落盘调试包（context / 工具 I/O / usage 等）。
    - compact_*：长会话上下文压缩（仅作用于 history 内存副本，落盘不变）。
      compact_trigger_tokens=0 关闭；默认取 compaction.py 模块常量。

    事件序列：turn_start → (token/reasoning/tool_call/tool_result …) → done → usage。
    """
    turn_id = uuid.uuid4().hex
    engine_user_content = user_content if user_content is not None else user_text
    store_user_content = persist_user_content if persist_user_content is not None else user_text

    def _persist(msg: dict) -> dict:
        out = dict(msg)
        out["_turn_id"] = turn_id
        out["_msg_id"] = uuid.uuid4().hex
        if persist is not None:
            try:
                persist(out)
            except Exception as e:  # noqa: BLE001 — 落盘失败不应中断对话
                logger.warning("chat persist 失败: %s", e)
        return out

    yield events.turn_start(turn_id)

    # 长会话压缩（非破坏性：只压喂引擎的内存副本，落盘的 history 不变）。
    compaction_info: dict[str, Any] | None = None
    if compact_trigger_tokens:
        est_before = estimate_tokens(history)
        triggered = est_before > compact_trigger_tokens
        history = compress_history(
            history,
            trigger_tokens=compact_trigger_tokens,
            keep_thinking_turns=compact_keep_thinking_turns,
            keep_toolresult_turns=compact_keep_toolresult_turns,
        )
        # 缓存锚点：把「稳定占位区末条」标记出来（私有 `_cache_anchor`，仅 anthropic 适配器读取、
        # 发送前剥除；openai 路径与 `_anthropic_thinking_blocks` 一样被忽略）。适配器据此把一个
        # cache_control 断点钉在锚点、回收块B 名额，让整段稳定历史跨轮 0.1× 命中、只重写 kept 窗+
        # 当前轮——根治 compaction 每轮突变导致单一末消息断点整段 2× 重写。
        # 闸门用**压缩前**估算（`triggered`）：仅真正压缩了的轮才钉锚点；不在压缩后 history 上复检
        # 阈值——占位会把估算压回阈值下，恰把最需锚点的边界/稳态压缩轮误关掉（见 stable_cache_anchor）。
        anchor = None
        if triggered:
            anchor = stable_cache_anchor(
                history,
                keep_thinking_turns=compact_keep_thinking_turns,
                keep_toolresult_turns=compact_keep_toolresult_turns,
            )
            if anchor is not None:
                history = list(history)
                history[anchor] = {**history[anchor], "_cache_anchor": True}
        # 调试可观测：本回合是否压缩 / 占位了几条旧工具结果 / 缓存锚点落在哪（落进回合调试包）。
        compaction_info = {
            "triggered": triggered,
            "trigger_tokens": compact_trigger_tokens,
            "est_tokens_before": est_before,
            "placeholders": sum(
                1 for m in history
                if m.get("role") == "tool" and m.get("content") == _TOOLRESULT_PLACEHOLDER
            ),
            "anchor_index": anchor,
        }

    # 双块 system + 历史 + 本次 user
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prefix},
        {"role": "system", "content": system_dynamic},
        *history,
        {"role": "user", "content": engine_user_content},
    ]
    _persist({"role": "user", "content": store_user_content})

    tools_param = get_openai_tools(tool_names) if tool_names else None
    base_url = getattr(llm, "base_url", None)
    thinking_kwargs = _build_thinking_kwargs(thinking_config, model, thinking, base_url)

    final_content = ""
    collected_tools: list[dict] = []
    iter_records: list[dict] = []
    usage_total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
                   "cache_read": 0, "cache_write": 0, "cache_write_1h": 0}
    error_msg: str | None = None
    finished = False

    for i in range(max_iterations):
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools_param:
            kwargs["tools"] = tools_param
            kwargs["tool_choice"] = "auto"
        kwargs.update(thinking_kwargs)
        # 盘中 copilot 缓存 TTL 偏好（"1h"）：client.stream pop 后只喂 anthropic 路径。
        if cache_ttl:
            kwargs["cache_ttl"] = cache_ttl

        done_resp = None
        try:
            async for ev in llm.stream(**kwargs):
                if ev.type == "text_delta":
                    yield events.token(ev.text)
                elif ev.type == "reasoning_delta":
                    yield events.reasoning(ev.text)
                elif ev.type == "tool_call_started":
                    yield events.tool_call(ev.tool_name)
                elif ev.type == "done":
                    done_resp = ev.response
        except Exception as e:  # noqa: BLE001
            logger.error("chat stream 失败 (iter %d): %s", i + 1, e, exc_info=True)
            error_msg = f"LLM 调用失败：{e}"
            yield events.error(error_msg)
            break

        if done_resp is None or not getattr(done_resp, "choices", None):
            error_msg = "LLM 未返回有效响应"
            yield events.error(error_msg)
            break

        u = _normalize_usage(done_resp)
        for k in usage_total:
            usage_total[k] += u[k]
        iter_records.append({"usage": u, "finish_reason": done_resp.choices[0].finish_reason})

        msg = done_resp.choices[0].message
        assistant_msg = assemble_assistant_message(msg)
        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            # 终轮（展示用 assistant 气泡）：把本回合累计 usage + 预估花费附到这条消息，
            # 用 _ui 前缀（load_messages(for_engine=True) 会剥离，不污染喂回引擎的上下文），
            # 使刷新/切换会话重载历史时 footer 仍能显示 token 与花费（usage 事件只在实时流里有）。
            assistant_msg["_ui_usage"] = dict(usage_total)
            assistant_msg["_ui_cost"] = compute_cost(usage_total, model)
            assistant_msg["_ui_model"] = model  # 每轮模型可不同，footer 展示用
        messages.append(assistant_msg)
        _persist(assistant_msg)
        final_content = msg.content or final_content

        if not tool_calls:
            yield events.done(msg.content or "")
            finished = True
            break

        # 执行工具（顺序执行以便有序发 tool_result 事件；回合已被路由全局锁串行化）
        for tc in tool_calls:
            name = tc.function.name
            raw_args = tc.function.arguments or "{}"
            try:
                args_obj = json.loads(raw_args)
            except Exception:
                args_obj = {"_raw": raw_args}
            yield events.tool_call(name, args_obj)
            result = await execute_tool(name, raw_args)
            result = _flag_stale_year(result, datetime.now().year)
            ok = not (isinstance(result, dict) and result.get("error"))
            yield events.tool_result(name, ok, _result_preview(result))
            collected_tools.append({
                "id": tc.id, "name": name, "args": args_obj,
                "result": result, "iteration": i + 1,
            })
            tool_msg = {
                "role": "tool",
                "tool_call_id": tc.id,
                "name": name,
                "content": json.dumps(result, ensure_ascii=False, default=str),
            }
            messages.append(tool_msg)
            _persist(tool_msg)

    if not finished and error_msg is None:
        # 触顶：给一个兜底 done
        final_content = final_content or "（达到最大工具迭代次数，未给出最终结论）"
        yield events.done(final_content)

    # 预估花费（输入/输出分开计价；无价表则为 0，不抛）
    cost = compute_cost(usage_total, model)

    # 回合调试包 + usage 事件（即便出错也落盘，便于排查）
    bundle = {
        "turn_id": turn_id,
        "ts": datetime.now().isoformat(timespec="seconds"),
        "model": model,
        "thinking": thinking,
        "system_prefix": system_prefix,
        "system_dynamic": system_dynamic,
        "user_text": user_text,
        "context": _redact_images(copy.deepcopy(messages)),
        "tool_calls": collected_tools,
        "iterations": iter_records,
        "usage_total": usage_total,
        "cost": cost,
        "compaction": compaction_info,
        "final_content": final_content,
        "error": error_msg,
    }
    if persist_turn is not None:
        try:
            persist_turn(bundle)
        except Exception as e:  # noqa: BLE001
            logger.warning("chat persist_turn 失败: %s", e)
    yield events.usage(turn_id, usage_total, cost, model)
