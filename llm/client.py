"""LLMClient facade：按模型路由到 OpenAI / Anthropic SDK。

设计要点：
- 输出契约统一为 SimpleNamespace（与 openai SDK ChatCompletion 同构），下游
  agents/base._run_loop / eval.judge / orchestrator.cache 无需感知底层 SDK
- 路由判别：dialect_override > _infer_dialect(model, base_url)；anthropic
  方言且 anthropic_client 已注入 → 走 anthropic_adapter，否则走 openai_adapter
- 暴露 `base_url` 属性（指向 openai client 的 base_url）供 _build_thinking_kwargs
  做 dialect 推断，保持现有逻辑不变
- 暴露 `openai` / `anthropic` 属性供 adapter 直接拿底层 client
"""
from __future__ import annotations

import logging
import os
import re
from typing import TYPE_CHECKING, Any

from openai import AsyncOpenAI

from config.schemas import resolve_provider_endpoints
from llm.openai_adapter import (
    _call_llm_with_retry,
    _client_base_url,
)

if TYPE_CHECKING:
    from anthropic import AsyncAnthropic
    from config.schemas import AppContext

logger = logging.getLogger(__name__)

# HTTP 超时（秒）。配合流式：SDK 把它当作「两次数据之间」的读超时，远端 hold 住不返回
# 时能在此秒数内快速失败 → 走 adapter 重试，而不是死等。重思考调用实测最慢 <50s，
# 300s 留 ~5x 余量；非流式只剩快查（秒回），同样安全。比原来的 1800s（30min 黑屏）稳得多。
_HTTP_TIMEOUT = 300.0


def _route_dialect(model: str, base_url: str | None) -> str:
    """路由判别：决定该次 LLM 调用走 anthropic_adapter 还是 openai_adapter。

    与 agents.base._infer_dialect 类似但更聚焦：只关心 anthropic vs openai 两种结果，
    不区分 openai / openrouter（openrouter 也走 openai adapter）。

    规则：
    - base_url 含 openrouter.ai → openai（openrouter 走 openai 协议）
    - 模型名含 `claude` 或 `anthropic` → anthropic
    - 其他 → openai
    """
    url = (base_url or "").lower()
    if "openrouter.ai" in url:
        return "openai"
    name = (model or "").lower()
    if "openrouter/" in name:
        return "openai"
    if "claude" in name or "anthropic" in name:
        return "anthropic"
    return "openai"


class LLMClient:
    """统一 LLM 客户端 facade。

    .create() 内部根据 model 名 / dialect_override 自动选择 openai 或 anthropic
    adapter；anthropic adapter 仅在 anthropic_client 注入时生效，否则回落到
    openai adapter（保留 Poe 等代理对 OpenAI 协议的兼容路径）。
    """

    def __init__(
        self,
        openai_client: AsyncOpenAI,
        *,
        anthropic_client: AsyncAnthropic | None = None,
        default_dialect_override: str | None = None,
    ) -> None:
        self._openai = openai_client
        self._anthropic = anthropic_client
        self._dialect_override = default_dialect_override

    # ----- 属性 -----

    @property
    def openai(self) -> AsyncOpenAI:
        """底层 OpenAI client，供需要直调 SDK 的场景使用（如 _call_llm_streaming）。"""
        return self._openai

    @property
    def anthropic(self) -> AsyncAnthropic | None:
        """底层 Anthropic client，未配置时为 None（自动降级到 openai 路径）。"""
        return self._anthropic

    @property
    def base_url(self) -> str | None:
        """OpenAI 网关的 base_url，供 _infer_dialect 等做识别使用。"""
        return _client_base_url(self._openai)

    # ----- 核心调用 -----

    async def create(
        self,
        *,
        stream: bool = False,
        max_retries: int = 3,
        dialect_override: str | None = None,
        **kwargs,
    ):
        """统一调用入口。

        路由优先级：dialect_override > 实例 default_dialect_override >
        基于 model + base_url 的自动判别。

        kwargs 透传：model / messages / tools / tool_choice / temperature /
        max_tokens / extra_body 等 OpenAI 风格形参；anthropic_adapter 内部完成
        协议翻译，调用方无需感知。

        anthropic 路径仅在 self._anthropic 已注入时启用；未注入时即使 model 是
        claude-* 也回落到 openai 路径（Phase A 兼容行为）。
        """
        dialect = (
            dialect_override
            or self._dialect_override
            or _route_dialect(kwargs.get("model", ""), self.base_url)
        )
        # cache_ttl：anthropic 专用缓存 TTL 偏好（"1h" 盘中 copilot 用）。此处 pop 掉，
        # 仅显式喂 anthropic 路径；绝不进 openai adapter（会原样发给 SDK 报未知参数）。
        cache_ttl = kwargs.pop("cache_ttl", None)

        if dialect == "anthropic" and self._anthropic is not None:
            from llm.anthropic_adapter import call_anthropic
            return await call_anthropic(
                self._anthropic,
                max_retries=max_retries,
                stream=stream,
                cache_ttl=cache_ttl,
                **kwargs,
            )

        # 默认 / fallback：openai adapter（cache_ttl 已 pop，不透传）
        return await _call_llm_with_retry(
            self,
            max_retries=max_retries,
            stream=stream,
            **kwargs,
        )

    async def stream(
        self,
        *,
        max_retries: int = 3,
        dialect_override: str | None = None,
        **kwargs,
    ):
        """provider 无关的流式入口：异步生成器，逐个 yield `llm.events.StreamEvent`。

        路由优先级同 create()。按 dialect 分派到对应 adapter 的生成器孪生
        （anthropic `_stream_anthropic_events` / openai `_stream_llm_events`），
        两者都吐 text_delta / reasoning_delta / tool_call_started，并以 done 事件
        携带组装好的 OpenAI-同构响应（供上层解析 tool_calls 续 ReAct 循环）。

        anthropic 路径仅在 self._anthropic 已注入时启用；否则即使 claude-* 也走
        openai 协议路径（Poe 等代理兼容）。
        """
        dialect = (
            dialect_override
            or self._dialect_override
            or _route_dialect(kwargs.get("model", ""), self.base_url)
        )
        # cache_ttl：见 create() —— pop 后仅喂 anthropic，openai 路径不透传。
        cache_ttl = kwargs.pop("cache_ttl", None)

        if dialect == "anthropic" and self._anthropic is not None:
            from llm.anthropic_adapter import _stream_anthropic_events
            async for ev in _stream_anthropic_events(
                self._anthropic, max_retries=max_retries, cache_ttl=cache_ttl, **kwargs
            ):
                yield ev
            return

        from llm.openai_adapter import _stream_llm_events
        async for ev in _stream_llm_events(self, max_retries=max_retries, **kwargs):
            yield ev


def _derive_anthropic_base_url(openai_base_url: str | None, anthropic_base_url: str | None) -> str | None:
    """从配置推导 anthropic 端点。

    优先用 anthropic_base_url 显式值；否则尝试从 openai_base_url 剥掉 `/v1` 后缀
    （适配 Poe：`https://api.poe.com/v1` → `https://api.poe.com`），其他网关
    若 base_url 不能简单推导则返回 None，由 anthropic SDK 走官方默认端点。
    """
    if anthropic_base_url:
        return anthropic_base_url
    if not openai_base_url:
        return None
    # Poe 特化：剥 /v1 后缀
    stripped = re.sub(r"/v1/?$", "", openai_base_url)
    if stripped != openai_base_url:
        return stripped
    return None


def build_llm_client(
    ctx: AppContext,
    *,
    extra_headers: dict | None = None,
    key_override: str | None = None,
    provider: str | None = None,
) -> LLMClient:
    """从AppContext + Key 池注入的 key 构造 LLMClient。

    v0.37：base_url 不再从 .env 读，改由 provider 决定。`provider` 缺省取
    `ctx.app.provider`；端点从 `config/providers.yaml` 解析（openai + anthropic）。
    盘中 chat 可按会话传入不同 `provider` 实现运行时切换。

    API key 必须由调用方从 Key 池 `acquire(provider)` 后作为 `key_override` 注入；
    `key_override is None` 直接报错。

    同时创建：
    - AsyncOpenAI（必有）：保留对所有 OpenAI-compatible 模型的支持
    - AsyncAnthropic（按需）：能推导出 anthropic_base_url 时创建，复用同一 key_override
    """
    if not key_override:
        raise ValueError(
            "build_llm_client: key_override 必填（API key 只能由 Key 池注入）"
        )

    prov = provider or ctx.app.provider
    openai_base_url, anthropic_base_url = resolve_provider_endpoints(prov)

    headers: dict[str, str] = dict(extra_headers or {})
    referer = os.getenv("OPENROUTER_HTTP_REFERER")
    title = os.getenv("OPENROUTER_APP_TITLE")
    if referer:
        headers["HTTP-Referer"] = referer
    if title:
        headers["X-Title"] = title

    openai_client = AsyncOpenAI(
        api_key=key_override,
        base_url=openai_base_url,
        timeout=_HTTP_TIMEOUT,
        default_headers=headers or None,
    )

    # Anthropic client：能推导出 base_url 就建（复用 key_override）；推导不出则不建
    anthropic_client: AsyncAnthropic | None = None
    anth_base_url = _derive_anthropic_base_url(
        openai_base_url, anthropic_base_url or None
    )
    if anth_base_url:
        try:
            from anthropic import AsyncAnthropic
            anthropic_client = AsyncAnthropic(
                api_key=key_override,
                base_url=anth_base_url,
                timeout=_HTTP_TIMEOUT,
            )
            logger.info(
                "🔗 LLMClient: anthropic adapter 启用 | base_url=%s",
                anth_base_url,
            )
        except ImportError:
            logger.warning(
                "anthropic SDK 未安装，跳过 anthropic adapter（claude 模型仍走 openai 路径）"
            )
        except Exception as e:
            logger.warning(
                "anthropic client 构造失败（%s），claude 模型回落到 openai 路径", e,
            )

    return LLMClient(openai_client=openai_client, anthropic_client=anthropic_client)
