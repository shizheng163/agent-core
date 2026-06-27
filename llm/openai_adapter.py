"""OpenAI SDK 适配层。

从 agents/base.py 搬迁过来，保持原行为不变：
- _client_base_url / _normalize_model_for_gateway：网关方言归一化
- _call_llm_streaming：流式消费 → 拼成与非流式一致的 SimpleNamespace
- _call_llm_with_retry：指数退避重试 + 400 thinking 字段自动剥离

新签名接收 LLMClient（避免上层泄漏底层 client 类型），实现内部仍走 OpenAI SDK。
Phase A 阶段所有调用都走这里；Phase B 起 LLMClient.create 会按模型分流到
anthropic_adapter，本模块只服务非 Anthropic 模型。
"""
from __future__ import annotations

import asyncio
import logging
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING

from openai import APIError, APITimeoutError, AsyncOpenAI, BadRequestError, RateLimitError

if TYPE_CHECKING:
    from llm.client import LLMClient

logger = logging.getLogger(__name__)


def _client_base_url(client: AsyncOpenAI) -> str | None:
    """从 AsyncOpenAI 客户端安全地取出 base_url 字符串。

    用于 dialect 推断（如 OpenRouter 网关需要按 base_url 识别）。
    """
    try:
        url = getattr(client, "base_url", None)
        return str(url) if url else None
    except Exception:
        return None


def _extract_reasoning_delta(delta) -> str | None:
    """从流式 delta 中提取思考增量，兼容各网关字段名。

    - DeepSeek（reasoner / v4）：delta.reasoning_content（顶层属性，SDK 不识别会进 model_extra）
    - OpenRouter / 部分 Anthropic 透传网关：delta.reasoning（进 model_extra）
    历史上只抓了 `reasoning`，导致 DeepSeek 思考链拿不到（前端 <Think> 一直空/灰）。
    """
    direct = getattr(delta, "reasoning_content", None)
    if direct:
        return direct
    extra = getattr(delta, "model_extra", None) or {}
    return extra.get("reasoning_content") or extra.get("reasoning")


def _normalize_model_for_gateway(model: str, base_url: str | None) -> str:
    """按网关方言归一化模型名。

    不同网关对模型名命名约定不同：
    - OpenRouter：要求 `vendor/model` 全名（如 `anthropic/claude-sonnet-4.6`）
    - Poe：只接受不带 vendor 前缀的模型名（如 `claude-sonnet-4.6`）
    - OpenAI / Anthropic / DeepSeek 等原生 API：要求无前缀

    本项目 settings.yaml 统一用 `vendor/model` 命名。当 base_url 不是
    OpenRouter 时，自动剥掉首个 `xxx/` 前缀，让同一份配置可在多网关切换。
    """
    if not model or "/" not in model:
        return model
    url = (base_url or "").lower()
    if "openrouter.ai" in url:
        return model  # OpenRouter 需要完整 vendor/model
    # Poe / OpenAI / Anthropic / DeepSeek 等：去掉首段 vendor/
    return model.split("/", 1)[1]


def _strip_thinking_kwargs(kwargs: dict) -> dict:
    """从 kwargs 中剥掉所有 thinking 相关字段，用于 400 重试。

    包括顶层 reasoning_effort（向后兼容旧 SDK 行为）和 extra_body 里的
    thinking / reasoning / reasoning_effort 三个键。
    """
    cleaned = dict(kwargs)
    cleaned.pop("reasoning_effort", None)
    extra = cleaned.get("extra_body")
    if isinstance(extra, dict):
        new_extra = {
            k: v for k, v in extra.items()
            if k not in ("thinking", "reasoning", "reasoning_effort")
        }
        if new_extra:
            cleaned["extra_body"] = new_extra
        else:
            cleaned.pop("extra_body", None)
    return cleaned


def _flatten_image_content(kwargs: dict) -> dict:
    """把 messages 里的多模态块（image_url）拍平成纯文本，用于 400 降级重试。

    非视觉模型（如 deepseek）的 OpenAI-兼容接口不接受 image_url content part，
    会 400（unknown variant image_url）。盘中助手定为「照发不拦截」，故这里在
    400 后把图片块换成文字占位（保留 text 块），让回合仍能完成、模型答文本。
    """
    msgs = kwargs.get("messages")
    if not isinstance(msgs, list):
        return kwargs
    new_msgs: list = []
    for msg in msgs:
        content = isinstance(msg, dict) and msg.get("content")
        if not isinstance(content, list):
            new_msgs.append(msg)
            continue
        texts: list[str] = []
        n_img = 0
        for blk in content:
            if not isinstance(blk, dict):
                continue
            if blk.get("type") == "text":
                texts.append(blk.get("text", ""))
            elif blk.get("type") == "image_url":
                n_img += 1
        if n_img:
            texts.append(f"[已忽略 {n_img} 张图片：当前模型不支持图片输入，请换用视觉模型]")
        new_msgs.append({**msg, "content": "\n".join(t for t in texts if t)})
    return {**kwargs, "messages": new_msgs}


def _maybe_inject_openrouter_cache_control(kwargs: dict, base_url: str | None) -> dict:
    """OpenRouter→Anthropic 路径：给 system message 注入 cache_control: ephemeral。

    仅当 base_url 是 OpenRouter 且目标模型是 Anthropic(claude) 时生效；OpenRouter
    会把 cache_control 透传给 Anthropic 后端，命中后读价 = 原价 10%。其它 provider
    （OpenAI / DeepSeek 自动缓存、gemini）不注入，避免无效或报错。

    不原地修改 kwargs/messages（base.py 跨迭代复用同一个 messages list），返回浅拷贝。
    """
    url = (base_url or "").lower()
    if "openrouter.ai" not in url:
        return kwargs
    model = str(kwargs.get("model", "")).lower()
    if "claude" not in model and "anthropic" not in model:
        return kwargs
    messages = kwargs.get("messages")
    if not isinstance(messages, list) or not messages:
        return kwargs

    new_messages: list = []
    injected = False
    for msg in messages:
        if (
            not injected
            and isinstance(msg, dict)
            and msg.get("role") == "system"
            and isinstance(msg.get("content"), str)
            and msg["content"]
        ):
            new_msg = dict(msg)
            new_msg["content"] = [
                {
                    "type": "text",
                    "text": msg["content"],
                    "cache_control": {"type": "ephemeral"},
                }
            ]
            new_messages.append(new_msg)
            injected = True
        else:
            new_messages.append(msg)

    if not injected:
        return kwargs
    new_kwargs = dict(kwargs)
    new_kwargs["messages"] = new_messages
    return new_kwargs


def _extract_cached_tokens(usage) -> int:
    """跨 provider 取缓存命中的 input token 数。

    - OpenAI / OpenRouter：usage.prompt_tokens_details.cached_tokens
    - DeepSeek：usage.prompt_cache_hit_tokens
    取不到返回 0。
    """
    if usage is None:
        return 0
    details = getattr(usage, "prompt_tokens_details", None)
    if details is not None:
        c = getattr(details, "cached_tokens", None)
        if c is None and isinstance(details, dict):
            c = details.get("cached_tokens")
        if c:
            return int(c)
    c = getattr(usage, "prompt_cache_hit_tokens", None)
    if c:
        return int(c)
    return 0


def _log_cache_usage(resp, model: str) -> None:
    """打印单次 openai/openrouter/deepseek 调用的缓存命中情况 + 进程级累计。

    openai 路径的 usage.prompt_tokens 已含 cached_tokens，故全价部分 = prompt - cached。
    """
    import llm.token_stats as token_stats

    usage = getattr(resp, "usage", None)
    if usage is None:
        return
    prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
    completion = getattr(usage, "completion_tokens", 0) or 0
    cached = _extract_cached_tokens(usage)
    fresh = max(prompt_tokens - cached, 0)
    hit = (cached / prompt_tokens * 100) if prompt_tokens else 0.0
    logger.info(
        "openai usage | model=%s prompt=%d cached=%d completion=%d hit=%.0f%%",
        model, prompt_tokens, cached, completion, hit,
    )
    from llm.thinking import current_agent_var
    token_stats.record(
        model=model,
        prompt=fresh,
        cached=cached,
        completion=completion,
        agent_label=current_agent_var.get(),
    )


async def _call_llm_streaming(client: AsyncOpenAI, **kwargs):
    """流式消费 → 拼成与非流式 ChatCompletion 结构一致的对象返回。

    支持两种 streaming 场景：
      1. 纯文本 Agent（Supervisor / DevilsAdvocate）：tool_names=[]，只收 content delta
      2. Function calling 评测（eval/judge.py）：tools=[emit_eval]，收 tool_calls delta，
         按 index 累积 arguments JSON 片段，最终还原成完整 tool_calls 列表

    流式核心收益：
      - 防代理 hold 超时（Claude thinking 阶段无 OpenAI delta 推送，poe.com 代理易掐连接）
      - 每 5s 打进度日志，让用户看到"还在动"，不至于盯黑屏

    Usage 通过 stream_options={"include_usage": True} 从最终 chunk 取；
    若代理不支持该 option，usage 留空，下游 token 统计 fail-safe 为 0。

    流中途异常（APIConnectionError / APIError / 502 等）直接抛出，
    由外层 _call_llm_with_retry 接住走重试逻辑 — fail-fast 是流式的核心收益。

    注意：agents/_run_loop 里的 ReAct 循环禁止 stream=True + tool_names 非空
    （ValueError 防呆，避免一次 tool_call 完成后还要继续循环——流式不便中断），
    但 judge 是一次性调用，没这个问题。
    """
    kwargs = dict(kwargs)
    kwargs["stream"] = True
    kwargs["stream_options"] = {"include_usage": True}

    content_parts: list[str] = []
    # OpenRouter / 部分支持 reasoning 透传的网关会推 delta.reasoning（不是 content）
    # 收集后只用于进度日志 + total reasoning 字符数提示，不并入最终 content
    reasoning_parts: list[str] = []
    finish_reason: str | None = None
    usage = None
    first_token_at: float | None = None
    start = time.monotonic()
    last_progress_at = start
    chunk_count = 0
    # tool_calls 按 index 累积：{idx: {id, name, arguments(str)}}
    tool_calls_acc: dict[int, dict] = {}

    def _tool_args_chars() -> int:
        return sum(len(tc["arguments"]) for tc in tool_calls_acc.values())

    # messages 原样透传：多模态规范形态 = OpenAI 块（text + image_url），
    # OpenAI 协议即规范方言，content 列表无需转换即被 SDK 接受（恒等透传）。
    stream = await client.chat.completions.create(**kwargs)
    async for chunk in stream:
        chunk_count += 1
        if chunk.choices:
            delta = chunk.choices[0].delta
            # ── reasoning delta（DeepSeek reasoning_content / OpenRouter reasoning）──
            reasoning_delta = _extract_reasoning_delta(delta)
            if reasoning_delta:
                if first_token_at is None:
                    first_token_at = time.monotonic() - start
                reasoning_parts.append(reasoning_delta)
            # ── tool_calls delta（function calling）──
            tcs = getattr(delta, "tool_calls", None)
            if tcs:
                for tc in tcs:
                    idx = tc.index
                    if idx not in tool_calls_acc:
                        tool_calls_acc[idx] = {"id": "", "name": "", "arguments": ""}
                        if first_token_at is None:
                            first_token_at = time.monotonic() - start
                    if getattr(tc, "id", None):
                        tool_calls_acc[idx]["id"] = tc.id
                    fn = getattr(tc, "function", None)
                    if fn is not None:
                        if getattr(fn, "name", None):
                            tool_calls_acc[idx]["name"] = fn.name
                        if getattr(fn, "arguments", None):
                            tool_calls_acc[idx]["arguments"] += fn.arguments
            # ── content delta（纯文本）──
            if getattr(delta, "content", None):
                if first_token_at is None:
                    first_token_at = time.monotonic() - start
                content_parts.append(delta.content)
            if chunk.choices[0].finish_reason:
                finish_reason = chunk.choices[0].finish_reason
        if getattr(chunk, "usage", None):
            usage = chunk.usage

        # ── 进度日志：第一个数据 chunk 立刻打，之后每 5s 打一次 ──
        now = time.monotonic()
        if first_token_at is not None and (now - last_progress_at >= 5.0):
            content_chars = sum(len(p) for p in content_parts)
            reasoning_chars = sum(len(p) for p in reasoning_parts)
            tool_args_chars = _tool_args_chars()
            # 阶段优先级：tool_calls > content > reasoning（只看当前在推什么）
            if tool_calls_acc:
                phase, n = "tool_calls", tool_args_chars
            elif content_parts:
                phase, n = "content", content_chars
            else:
                phase, n = "reasoning", reasoning_chars
            logger.info(
                "📡 stream 进度 | 耗时=%.1fs | first_token=%.1fs | chunks=%d | %s=%d 字%s",
                now - start, first_token_at, chunk_count, phase, n,
                f" (reasoning={reasoning_chars})" if reasoning_chars and phase != "reasoning" else "",
            )
            last_progress_at = now

    full_content = "".join(content_parts)
    full_reasoning = "".join(reasoning_parts)
    full_reasoning_chars = len(full_reasoning)

    # 把累积的 tool_calls 还原成与非流式 ChatCompletion 一致的结构
    tool_calls_obj = None
    if tool_calls_acc:
        tool_calls_obj = []
        for idx in sorted(tool_calls_acc.keys()):
            tc = tool_calls_acc[idx]
            tool_calls_obj.append(SimpleNamespace(
                id=tc["id"],
                type="function",
                function=SimpleNamespace(
                    name=tc["name"],
                    arguments=tc["arguments"],
                ),
            ))

    total_elapsed = time.monotonic() - start
    reasoning_suffix = f" reasoning={full_reasoning_chars} 字" if full_reasoning_chars else ""
    if first_token_at is not None:
        if tool_calls_obj:
            logger.info(
                "📡 stream 完成 | first_token=%.1fs total=%.1fs chunks=%d tool_call=%d (args=%d 字)%s",
                first_token_at, total_elapsed, chunk_count,
                len(tool_calls_obj), _tool_args_chars(), reasoning_suffix,
            )
        else:
            logger.info(
                "📡 stream 完成 | first_token=%.1fs total=%.1fs chunks=%d content=%d 字%s",
                first_token_at, total_elapsed, chunk_count, len(full_content), reasoning_suffix,
            )
    else:
        logger.warning(
            "📡 stream finished without any content/tool delta (total=%.1fs, chunks=%d) — "
            "可能代理在 thinking 阶段掐了连接",
            total_elapsed, chunk_count,
        )

    # message 上挂 reasoning_content（即使流式 reasoning 是从 model_extra 累积来的，
    # 也要还原成与 anthropic adapter 一致的 .reasoning_content 字段，让下游统一读取）
    msg = SimpleNamespace(content=full_content, tool_calls=tool_calls_obj)
    if full_reasoning:
        msg.reasoning_content = full_reasoning
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg, finish_reason=finish_reason)],
        usage=usage,
    )


async def _stream_llm_events(llm: LLMClient | AsyncOpenAI, *, max_retries: int = 3, **kwargs):
    """流式生成器孪生：消费 OpenAI Chat Completions SSE 同时 yield StreamEvent。

    与 _call_llm_streaming 同源（复用其 tool_calls 按 index 累积逻辑），但在 content/
    reasoning delta 处即时 yield，末尾 yield done(组装好的 OpenAI-同构 SimpleNamespace)。
    覆盖 deepseek / openrouter / poe / openai 等所有 OpenAI 协议网关。

    重试：仅在尚未 yield 任何正文前才重试（400 剥 thinking / 瞬时错误退避）；已吐字则上抛。
    """
    from llm.events import StreamEvent

    client = getattr(llm, "openai", llm)
    base_url = _client_base_url(client)
    if "model" in kwargs:
        kwargs["model"] = _normalize_model_for_gateway(kwargs["model"], base_url)
    kwargs = _maybe_inject_openrouter_cache_control(kwargs, base_url)
    kwargs = dict(kwargs)
    kwargs["stream"] = True
    kwargs["stream_options"] = {"include_usage": True}

    delay = 1.0
    thinking_stripped = False
    images_flattened = False
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls_acc: dict[int, dict] = {}
        started_tool_names: set[str] = set()
        finish_reason: str | None = None
        usage = None
        text_emitted = False
        try:
            stream = await client.chat.completions.create(**kwargs)
            async for chunk in stream:
                if chunk.choices:
                    delta = chunk.choices[0].delta
                    reasoning_delta = _extract_reasoning_delta(delta)
                    if reasoning_delta:
                        reasoning_parts.append(reasoning_delta)
                        yield StreamEvent.reasoning_delta(reasoning_delta)
                    tcs = getattr(delta, "tool_calls", None)
                    if tcs:
                        for tc in tcs:
                            idx = tc.index
                            if idx not in tool_calls_acc:
                                tool_calls_acc[idx] = {"id": "", "name": "", "arguments": ""}
                            if getattr(tc, "id", None):
                                tool_calls_acc[idx]["id"] = tc.id
                            fn = getattr(tc, "function", None)
                            if fn is not None:
                                if getattr(fn, "name", None):
                                    tool_calls_acc[idx]["name"] = fn.name
                                    if fn.name not in started_tool_names:
                                        started_tool_names.add(fn.name)
                                        yield StreamEvent.tool_call_started(fn.name)
                                if getattr(fn, "arguments", None):
                                    tool_calls_acc[idx]["arguments"] += fn.arguments
                    if getattr(delta, "content", None):
                        text_emitted = True
                        content_parts.append(delta.content)
                        yield StreamEvent.text_delta(delta.content)
                    if chunk.choices[0].finish_reason:
                        finish_reason = chunk.choices[0].finish_reason
                if getattr(chunk, "usage", None):
                    usage = chunk.usage

            tool_calls_obj = None
            if tool_calls_acc:
                tool_calls_obj = []
                for idx in sorted(tool_calls_acc.keys()):
                    tc = tool_calls_acc[idx]
                    tool_calls_obj.append(SimpleNamespace(
                        id=tc["id"], type="function",
                        function=SimpleNamespace(name=tc["name"], arguments=tc["arguments"]),
                    ))
            msg = SimpleNamespace(content="".join(content_parts), tool_calls=tool_calls_obj)
            full_reasoning = "".join(reasoning_parts)
            if full_reasoning:
                msg.reasoning_content = full_reasoning
            resp = SimpleNamespace(
                choices=[SimpleNamespace(message=msg, finish_reason=finish_reason)],
                usage=usage,
            )
            try:
                _log_cache_usage(resp, kwargs.get("model", ""))
            except Exception:
                pass
            yield StreamEvent.done(resp)
            return

        except BadRequestError as e:
            err_body = str(getattr(e, "body", "") or e).lower()
            if not text_emitted and not thinking_stripped and (
                "thinking" in err_body or "reasoning_effort" in err_body or "reasoning" in err_body
            ):
                logger.warning("openai stream 400 含思考字段，剥离后重试：%s", err_body[:200])
                kwargs = _strip_thinking_kwargs(kwargs)
                kwargs["stream"] = True
                kwargs["stream_options"] = {"include_usage": True}
                thinking_stripped = True
                continue
            # 非视觉模型（deepseek 等）拒收 image_url content part → 降级：图换文字占位重试
            if not text_emitted and not images_flattened and "image_url" in err_body:
                logger.warning("openai stream 400 不支持图片，降级为文字占位后重试：%s", err_body[:200])
                kwargs = _flatten_image_content(kwargs)
                kwargs["stream"] = True
                kwargs["stream_options"] = {"include_usage": True}
                images_flattened = True
                continue
            raise
        except (RateLimitError, APITimeoutError, APIError, TimeoutError) as e:
            last_exc = e
            if text_emitted:
                raise  # 已吐字，不能重试
            status_code = getattr(e, "status_code", None)
            if status_code in (401, 403, 404):
                logger.error("openai stream 非瞬时错误 (status=%s): %s", status_code, e)
                raise
            retry_delay = 2.0 if status_code in (502, 503) else delay
            logger.warning(
                "openai stream 失败 (attempt %d/%d) delay=%.1fs: %s",
                attempt + 1, max_retries, retry_delay, e,
            )
            await asyncio.sleep(retry_delay)
            delay *= 2

    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"openai stream 重试 {max_retries} 次仍失败 | model={kwargs.get('model')}")


async def _call_llm_with_retry(
    llm: LLMClient | AsyncOpenAI,
    *,
    max_retries: int = 3,
    stream: bool = False,
    **kwargs,
):
    """指数退避重试。若 400 错误体含 'thinking' / 'reasoning_effort'，
    自动剥掉思考相关字段重试一次（兼容代理不支持思考的情况）。

    stream=True 时走 _call_llm_streaming（SSE 模式），代理断连可立刻感知，
    防止 502 等满全程；其余 retry / 异常处理逻辑与非流式完全一致。

    `llm` 兼容两种形态：
    - LLMClient：取 llm.openai 作为底层 client；后续 Phase B 起按 dialect 分流到
      anthropic adapter（届时在 LLMClient.create 层路由，不在此处）
    - AsyncOpenAI：直接使用（仅用于向后兼容老调用点；新代码应传 LLMClient）
    """
    # 兼容历史调用：传 AsyncOpenAI 时取它本身；传 LLMClient 时取内部 openai
    client = getattr(llm, "openai", llm)

    # 网关方言适配：Poe / OpenAI 等不接受 `vendor/model` 前缀，OpenRouter 必须保留
    base_url = _client_base_url(client)
    if "model" in kwargs:
        kwargs["model"] = _normalize_model_for_gateway(kwargs["model"], base_url)
    # OpenRouter→Anthropic：给 system message 注入 cache_control（仅 claude 模型）
    kwargs = _maybe_inject_openrouter_cache_control(kwargs, base_url)
    delay = 1.0
    last_exc: Exception | None = None
    thinking_stripped = False
    images_flattened = False
    for attempt in range(max_retries):
        try:
            if stream:
                resp = await _call_llm_streaming(client, **kwargs)
            else:
                resp = await client.chat.completions.create(**kwargs)
            # 防御：部分代理（如 code-cli.cn）upstream 错误时不抛而是返回 200 + 字符串
            # body。SDK 不解析失败，但下游 .choices 访问会 AttributeError。
            # 把这种"假成功"当作可重试瞬时故障处理，复用下面的指数退避路径。
            if not hasattr(resp, "choices") or not resp.choices:
                preview = str(resp)[:200]
                raise RuntimeError(
                    f"LLM 代理返回非标准响应（type={type(resp).__name__}, "
                    f"body={preview!r}），视为瞬时故障重试"
                )
            _log_cache_usage(resp, kwargs.get("model", ""))
            return resp
        except BadRequestError as e:
            err_body = str(getattr(e, "body", "") or e)
            if not thinking_stripped and (
                "thinking" in err_body.lower()
                or "reasoning_effort" in err_body.lower()
                or "reasoning" in err_body.lower()
            ):
                logger.warning(
                    "LLM 400 含思考相关字段，剥离 thinking 字段后重试一次：%s",
                    err_body[:200],
                )
                kwargs = _strip_thinking_kwargs(kwargs)
                thinking_stripped = True
                # 不计入 max_retries，立即重试
                continue
            # 非视觉模型拒收 image_url → 降级为文字占位重试（不计入 max_retries）
            if not images_flattened and "image_url" in err_body.lower():
                logger.warning("LLM 400 不支持图片，降级为文字占位后重试：%s", err_body[:200])
                kwargs = _flatten_image_content(kwargs)
                images_flattened = True
                continue
            # 其他 400 错误按常规走（不重试，直接抛）
            last_exc = e
            logger.error("LLM 400 BadRequest: %s", err_body[:300])
            raise
        except (RateLimitError, APITimeoutError, APIError, TimeoutError) as e:
            last_exc = e
            status_code = getattr(e, "status_code", None)
            # 502/503 是代理/网关瞬时波动，请求未到达 OpenAI，快速重试即可
            # 429 限速、5xx 服务异常才用指数退避
            retry_delay = 2.0 if status_code in (502, 503) else delay
            logger.warning(
                "LLM call failed (attempt %d/%d), delay(%d): %s\n"
                "  model=%s  base_url=%s\n"
                "  status=%s  headers=%s\n"
                "  body=%s",
                attempt + 1,
                max_retries,
                retry_delay,
                e,
                kwargs.get("model"),
                getattr(client, "base_url", "?"),
                status_code,
                dict(getattr(e, "response", None) and getattr(e.response, "headers", {}) or {}),
                getattr(e, "body", None),
                exc_info=True,
            )
            await asyncio.sleep(retry_delay)
            delay *= 2
        except Exception as e:
            last_exc = e
            logger.error(
                "LLM call unexpected error (attempt %d/%d), delay(%d): %r",
                attempt + 1,
                delay,
                max_retries,
                e,
                exc_info=True,
            )
            await asyncio.sleep(delay)
            delay *= 2
    assert last_exc is not None
    raise last_exc
