"""LLM 客户端抽象层。

按 model 名 / base_url 路由到合适的底层 SDK：
- Anthropic 系列模型（claude-*）→ anthropic SDK，可拿到完整 thinking blocks，
  长思考不会被 Poe 等代理在协议层掐断
- 其他模型 → OpenAI SDK（保持现状）

外部统一通过 `LLMClient` 调用，输出契约与 openai SDK 的 ChatCompletion 一致
（SimpleNamespace 结构 + reasoning_content + tool_calls），下游 _run_loop /
eval.judge / orchestrator.cache 等无需感知底层差异。

注：顶层符号采用 PEP 562 懒加载，避免 webui 等仅依赖 `llm.key_pool` 的精简
环境（未装 openai/anthropic）触发 ImportError。
"""
from __future__ import annotations

__all__ = [
    "LLMClient",
    "build_llm_client",
    "_call_llm_with_retry",
    "_call_llm_streaming",
    "_client_base_url",
    "_normalize_model_for_gateway",
]


def __getattr__(name: str):
    if name in {"LLMClient", "build_llm_client"}:
        from llm.client import LLMClient, build_llm_client
        return {"LLMClient": LLMClient, "build_llm_client": build_llm_client}[name]
    if name in {
        "_call_llm_with_retry",
        "_call_llm_streaming",
        "_client_base_url",
        "_normalize_model_for_gateway",
    }:
        from llm import openai_adapter
        return getattr(openai_adapter, name)
    raise AttributeError(f"module 'llm' has no attribute {name!r}")
