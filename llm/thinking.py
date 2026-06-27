"""async ReAct 循环。"""
from __future__ import annotations

import asyncio
import contextvars
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from config.schemas import model_needs_adaptive_thinking
from llm import LLMClient
from llm.openai_adapter import (
    _call_llm_streaming,
    _call_llm_with_retry,
    _client_base_url,
    _normalize_model_for_gateway,
    _strip_thinking_kwargs,
)
from tools.registry import execute_tool, get_openai_tools

logger = logging.getLogger(__name__)

# 跨协程透传"当前 agent 名字"，所有日志/工具调用都能拿到
current_agent_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "current_agent", default="-"
)


@dataclass
class AgentConfig:
    name: str
    system_prompt: str
    model: str
    # 可选「静态前缀块」。非空时作为独立的第一条 system message 发出（双块缓存）：
    # 跨同类并发实例字节一致 → 可被预热共享缓存；system_prompt 则放本实例动态内容。
    # 为空时退化为单块 system（向后兼容）。仅 anthropic 路径分块缓存，其它 provider 会拼回。
    system_prefix: str = ""
    tool_names: list[str] = field(default_factory=list)  # 空 = 无工具（如 Supervisor）
    temperature: float = 0.3
    max_iterations: int = 8
    tier: str = "standard"  # 日志/调试用；fast/standard/heavy 或 "custom"（具体模型名时）
    thinking: Literal["off", "low", "medium", "high"] = "medium"
    # ThinkingDefaults 实例，由 build 时注入；None 表示该 Agent 不开思考
    thinking_config: Any = None
    # 流式调用强制开关。True 时无条件走流式（含带 tool 的 agent，两条流式路径都支持
    # tool_use）。即使为 False，thinking 生效的 agent 也会在 run_agent 内自动流式
    # （见 stream_enabled），用于防代理长思考时 hold 住不返回。
    stream: bool = False


# ---------------------------------------------------------------------------
# 思考能力适配层
# ---------------------------------------------------------------------------
# 网关方言归一化 / LLM 调用执行已搬到 llm.openai_adapter（_client_base_url /
# _normalize_model_for_gateway / _call_llm_streaming / _call_llm_with_retry），
# 这里通过 from llm.openai_adapter import 形式继续暴露，避免外部调用点失效。


def _infer_dialect(model_name: str, base_url: str | None = None) -> str:
    """按模型名 / base_url 识别 thinking dialect。case-insensitive 子串/前缀匹配。

    返回：'anthropic' / 'openai' / 'openrouter' / 'none'

    匹配优先级（重要）：
    0. base_url 含 'openrouter.ai' → openrouter（最优先；OpenRouter 上的模型名
       是 'anthropic/claude-...' 不含 openrouter/，纯靠模型名识别不到）
    1. openrouter/ 子串 → openrouter（兼容显式带前缀的模型名写法）
    2. claude 或 anthropic 子串 → anthropic
    3. gpt 子串 或 o[1-9]- 前缀 → openai
    4. 其他 → none
    """
    url = (base_url or "").lower()
    if "openrouter.ai" in url:
        return "openrouter"
    name = (model_name or "").lower()
    if "openrouter/" in name:
        return "openrouter"
    if "claude" in name or "anthropic" in name:
        return "anthropic"
    if "gpt" in name or re.match(r"^o[1-9](-|$)", name):
        return "openai"
    return "none"


def _build_thinking_kwargs(
    thinking_config: Any,
    model: str,
    agent_thinking: str,
    base_url: str | None = None,
) -> dict:
    """根据 thinking_config + model + 该 Agent 的思考强度，构造要追加到
    chat.completions.create 的 kwargs。

    返回字典内容会被 .update() 到主 kwargs。
    若该 Agent 不开思考或后端不支持，返回空 dict。
    """
    if thinking_config is None or agent_thinking == "off":
        return {}

    # 解析方言（auto 时按 base_url + 模型名推断）
    dialect = getattr(thinking_config, "dialect", "auto")
    if dialect == "auto":
        dialect = _infer_dialect(model, base_url)
    if dialect == "none":
        return {}

    # 思考强度（low/medium/high）映射到 budget_tokens
    budget_map = {
        "low": getattr(thinking_config, "budget_low", 2000),
        "medium": getattr(thinking_config, "budget_medium", 8000),
        "high": getattr(thinking_config, "budget_high", 16000),
    }
    budget = budget_map.get(agent_thinking, budget_map["medium"])
    effort = agent_thinking  # "low" / "medium" / "high"

    if dialect == "anthropic":
        # Anthropic Messages API 要求 thinking 模式下 temperature=1.0。
        # Opus 4.7+（providers.yaml::adaptive_thinking_models 标记）display 默认 omitted 且
        # 废弃 budget_tokens → 必须 adaptive+summarized 才返回思考摘要；其余（sonnet-4.6 等）
        # 仍用 enabled+budget_tokens。注意：Poe 当前不接受 adaptive 的 effort，思考深度由模型自决，
        # low/medium/high 对这些模型实际等价（后续 Poe 若支持 effort 可在此补顶层 effort）。
        if model_needs_adaptive_thinking(model):
            thinking_block: dict[str, Any] = {"type": "adaptive", "display": "summarized"}
        else:
            thinking_block = {"type": "enabled", "budget_tokens": budget}
        return {
            "extra_body": {"thinking": thinking_block},
            "temperature": 1.0,
        }
    if dialect == "openai":
        # OpenAI o-系列的 reasoning_effort 走 extra_body 透传，
        # 不用顶层参数，避免 openai SDK <1.50 不识别此 kwarg 报 TypeError
        return {"extra_body": {"reasoning_effort": effort}}
    if dialect == "openrouter":
        return {"extra_body": {"reasoning": {"effort": effort}}}
    return {}


# _strip_thinking_kwargs 已搬到 llm.openai_adapter，那边自用即可，外部无需调用


async def health_check_thinking(
    llm: LLMClient, thinking_config: Any, standard_model: str
) -> None:
    """启动时一次最小调用，探测 thinking 是否生效。失败仅 log warning，不阻塞。"""
    if thinking_config is None or not getattr(thinking_config, "health_check", True):
        return

    base_url = llm.base_url
    dialect = getattr(thinking_config, "dialect", "auto")
    if dialect == "auto":
        dialect = _infer_dialect(standard_model, base_url)
    if dialect == "none":
        logger.info("🧪 Thinking health check: dialect=none，跳过探测")
        return

    # 用 standard 档 + low 思考做最小探测
    thinking_kwargs = _build_thinking_kwargs(
        thinking_config, standard_model, "low", base_url
    )
    # 注：LLMClient.create 内部已做 _normalize_model_for_gateway，这里无需重复
    kwargs = {
        "model": standard_model,
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 32,
        **thinking_kwargs,
    }
    try:
        resp = await llm.create(**kwargs)
        # 部分代理（如 code-cli.cn）异常时不抛而是返回 str；防御性兜底
        if not hasattr(resp, "choices") or not resp.choices:
            logger.warning(
                "🧪 Thinking health check: 代理返回非标准响应（type=%s），跳过探测",
                type(resp).__name__,
            )
            return
        msg = resp.choices[0].message
        raw = str(getattr(msg, "model_extra", {}) or {}) + str(getattr(resp, "model_extra", {}) or {})
        has_thinking = any(
            token in raw.lower() for token in ("thinking", "reasoning", "thinking_block")
        )
        if has_thinking:
            logger.info(
                "🧪 Thinking health check: dialect=%s, model=%s, thinking 字段已检测到 ✓",
                dialect, standard_model,
            )
        else:
            logger.warning(
                "🧪 Thinking health check: dialect=%s, model=%s — 响应中未检测到 thinking 字段，"
                "可能模型/代理不支持透传。pipeline 仍会继续，但思考可能未生效。",
                dialect, standard_model,
            )
    except Exception as e:
        logger.warning(
            "🧪 Thinking health check 失败（dialect=%s, model=%s）：%s — pipeline 继续",
            dialect, standard_model, e,
        )


@dataclass
class AgentResult:
    name: str
    content: str
    iterations: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    elapsed_sec: float = 0.0
    error: str | None = None
    # 完整 messages 历史（含 system / user / assistant / tool），调试用
    messages: list[dict] = field(default_factory=list)
    # tool_calls 记录：[{iteration, tool, args, result}]
    tool_trace: list[dict] = field(default_factory=list)
    # 是否来自缓存命中（True = 跳过了 LLM 推理直接复用 cache）
    cache_hit: bool = False
    # 推理参数快照（None = 未注入；通常由 run_agent 从 AgentConfig 写入）
    model: str | None = None
    thinking: str | None = None
    tier: str | None = None
    stream: bool | None = None
    # 单 agent 维度 prompt-cache 计费明细（token_stats 进程级累计的切片）
    cache_read: int = 0
    cache_write: int = 0


# _call_llm_streaming / _call_llm_with_retry 已搬到 llm.openai_adapter
# 本文件顶部通过 from llm.openai_adapter import 形式继续暴露，外部历史调用点不变


def assemble_assistant_message(msg) -> dict:
    """LLM 响应 message → 可回传的 OpenAI assistant message dict（单一真相源）。

    被 _run_loop（盘前 ReAct）与 orchestrator.intraday.chat_engine（盘中流式）共用，
    保证 reasoning_content 回传与 Anthropic thinking blocks（含 signature）严格透传逻辑
    只有一处实现，避免改一处漏一处破坏多轮签名校验。
    """
    assistant_msg: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
    # DeepSeek reasoner / v4 thinking 模式：API 强制要求把 reasoning_content 回传，
    # 否则下一轮 400 "The reasoning_content in the thinking mode must be passed back to the API"。
    # OpenAI SDK 把未知字段放在 model_extra；ChatCompletionMessage 也可能直接有属性。
    reasoning_content = getattr(msg, "reasoning_content", None)
    if reasoning_content is None:
        extra = getattr(msg, "model_extra", None) or {}
        reasoning_content = extra.get("reasoning_content")
    if reasoning_content:
        assistant_msg["reasoning_content"] = reasoning_content
    # Anthropic 多轮 thinking 严格回传：把完整 thinking blocks（含 signature）原样
    # 挂到 assistant message 私有字段，下一轮请求时 anthropic_adapter 会原样还原到
    # content blocks 头部。signature 是加密的，不能丢/不能伪造，否则下轮 400 校验失败。
    extra_for_thinking = getattr(msg, "model_extra", None) or {}
    anthropic_thinking_blocks = extra_for_thinking.get("_anthropic_thinking_blocks")
    if anthropic_thinking_blocks:
        assistant_msg["_anthropic_thinking_blocks"] = anthropic_thinking_blocks
    if msg.tool_calls:
        assistant_msg["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments or "{}",
                },
            }
            for tc in msg.tool_calls
        ]
    return assistant_msg


async def _exec_tool_calls(
    tool_calls,
    tool_trace: list[dict],
    iteration: int,
) -> list[dict]:
    """并行执行所有 tool_calls，按原顺序返回 tool message 列表，并记录调用轨迹。"""

    async def _one(tc):
        import json

        result = await execute_tool(tc.function.name, tc.function.arguments or "{}")
        try:
            args_obj = json.loads(tc.function.arguments or "{}")
        except Exception:
            args_obj = {"_raw": tc.function.arguments}
        tool_trace.append({
            "iteration": iteration,
            "tool": tc.function.name,
            "args": args_obj,
            "result": result,
        })
        return {
            "role": "tool",
            "tool_call_id": tc.id,
            "name": tc.function.name,
            "content": json.dumps(result, ensure_ascii=False, default=str),
        }

    return await asyncio.gather(*(_one(tc) for tc in tool_calls))


async def run_agent(
    llm: LLMClient,
    config: AgentConfig,
    task_prompt: str,
) -> AgentResult:
    """通用 ReAct 循环：LLM → tool_calls → 并发执行 → 拼接 → ... → final answer。"""
    # 设置当前 agent 上下文，让所有日志/工具调用都能携带 agent 标识
    token = current_agent_var.set(config.name)
    try:
        result = await _run_loop(llm, config, task_prompt)
    finally:
        current_agent_var.reset(token)
    # 注入推理参数快照 + per-agent prompt-cache 用量切片（前端展示用）
    result.model = config.model
    result.thinking = config.thinking
    result.tier = config.tier
    result.stream = bool(config.stream or _build_thinking_kwargs(
        config.thinking_config, config.model, config.thinking, llm.base_url,
    ))
    from llm import token_stats as _ts
    stats = _ts.get_agent_stats(config.name)
    result.cache_read = stats.get("cache_read", 0)
    result.cache_write = stats.get("cache_write", 0)
    return result


async def _run_loop(
    llm: LLMClient,
    config: AgentConfig,
    task_prompt: str,
) -> AgentResult:
    start = time.monotonic()
    task_preview = task_prompt[:80].replace("\n", " ")
    logger.info(
        "🤖 Agent starting | model=%s | tier=%s | thinking=%s | tools=%s | task=%s...",
        config.model,
        config.tier,
        config.thinking,
        config.tool_names or "none",
        task_preview,
    )

    # 双块缓存：system_prefix 非空时作为独立第一条 system message（静态、可共享前缀），
    # config.system_prompt 作为第二条（本实例动态）。anthropic adapter 会逐块打 cache_control。
    messages: list[dict[str, Any]] = []
    if config.system_prefix:
        messages.append({"role": "system", "content": config.system_prefix})
    messages.append({"role": "system", "content": config.system_prompt})
    messages.append({"role": "user", "content": task_prompt})
    tools_param = get_openai_tools(config.tool_names) if config.tool_names else None
    tool_trace: list[dict] = []

    # 构建思考相关 kwargs（在循环外一次性算好，每次迭代复用）
    thinking_kwargs = _build_thinking_kwargs(
        config.thinking_config, config.model, config.thinking,
        llm.base_url,
    )

    # 思考生效的 agent 自动走流式：长思考是代理（Poe 等）最容易 hold 住不返回的场景，
    # 流式 SSE 逐块推送 + 进度日志 + 断连立即失败重试，能把"远端吞请求"从 30min 黑屏
    # 降级为快速失败重试。两条流式路径都支持 tool_use（anthropic get_final_message /
    # openai tool_calls 按 index 累积）。无思考的快查保持非流式。也兼容显式 stream=True。
    stream_enabled = config.stream or bool(thinking_kwargs)

    prompt_tokens = completion_tokens = total_tokens = 0
    last_content = ""

    for i in range(config.max_iterations):
        kwargs: dict[str, Any] = {
            "model": config.model,
            "messages": messages,
            "temperature": config.temperature,
        }
        if tools_param:
            kwargs["tools"] = tools_param
            kwargs["tool_choice"] = "auto"
        # 注入思考参数（anthropic 方言下会覆盖 temperature 为 1.0）
        kwargs.update(thinking_kwargs)

        try:
            logger.debug(
                "iteration %d: calling LLM (model=%s, messages=%d)",
                i + 1,
                config.model,
                len(messages),
            )
            resp = await llm.create(stream=stream_enabled, **kwargs)
        except Exception as e:
            logger.error("LLM call failed after retries: %s", e)
            return AgentResult(
                name=config.name,
                content=last_content or f"⚠️ Agent {config.name} LLM 调用失败: {e}",
                iterations=i,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                elapsed_sec=time.monotonic() - start,
                error=str(e),
                messages=messages,
                tool_trace=tool_trace,
            )

        usage = getattr(resp, "usage", None)
        if usage:
            prompt_tokens += usage.prompt_tokens or 0
            completion_tokens += usage.completion_tokens or 0
            total_tokens += usage.total_tokens or 0

        msg = resp.choices[0].message
        assistant_msg = assemble_assistant_message(msg)
        messages.append(assistant_msg)
        last_content = msg.content or ""

        if not msg.tool_calls:
            logger.info(
                "✅ Agent finished | iterations=%d | tokens=%d | elapsed=%.1fs",
                i + 1,
                total_tokens,
                time.monotonic() - start,
            )
            return AgentResult(
                name=config.name,
                content=last_content,
                iterations=i + 1,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                elapsed_sec=time.monotonic() - start,
                messages=messages,
                tool_trace=tool_trace,
            )

        logger.debug("iteration %d: got %d tool calls", i + 1, len(msg.tool_calls))
        tool_messages = await _exec_tool_calls(msg.tool_calls, tool_trace, i + 1)
        messages.extend(tool_messages)

    # 达到上限
    return AgentResult(
        name=config.name,
        content=last_content or "⚠️ 达到最大迭代次数，无最终结论。",
        iterations=config.max_iterations,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        elapsed_sec=time.monotonic() - start,
        error="max_iterations_reached",
        messages=messages,
        tool_trace=tool_trace,
    )
