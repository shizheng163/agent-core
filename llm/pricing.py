"""模型计价：从 config/providers.yaml 的 pricing 表估算一次调用的花费。

仅供盘中 chat 展示「token 旁的预估金额」。输入/输出分开计价，
同时给出美元与人民币（汇率取 providers.yaml::usd_to_rmb）。

无新增缓存层：复用 config.schemas.load_providers 的 lru_cache。
计价缺失（模型无价表）时返回 0，不抛——估算失败不该中断对话。
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from config.schemas import ModelPricing, load_providers

logger = logging.getLogger(__name__)


def _lookup_pricing(model: str, provider: Optional[str]) -> Optional[ModelPricing]:
    """按 (provider, model) 查计价；provider 缺省时全 provider 扫描首个命中。"""
    try:
        cfg = load_providers()
    except Exception as e:  # noqa: BLE001 — 配置缺失不应中断对话
        logger.debug("load_providers 失败，成本按 0 计：%s", e)
        return None
    if provider and provider in cfg.providers:
        pr = cfg.providers[provider].pricing.get(model)
        if pr is not None:
            return pr
    for entry in cfg.providers.values():
        pr = entry.pricing.get(model)
        if pr is not None:
            return pr
    return None


def _usd_to_rmb_rate() -> float:
    try:
        return load_providers().usd_to_rmb
    except Exception:  # noqa: BLE001
        return 6.8


# 缓存计价倍率（Anthropic 官方口径）：命中读 ~0.1x 输入价；写入按 TTL —— 5min ephemeral 1.25x、
# 1h ephemeral 2x。OpenAI/DeepSeek 命中读折扣相近、无单独写入溢价。
_CACHE_WRITE_5M_MULT = 1.25
_CACHE_WRITE_1H_MULT = 2.0
_CACHE_READ_MULT = 0.10


def normalize_usage(resp: Any) -> dict:
    """两套 provider usage 字段归一化为 {prompt/completion/total/cache_read/cache_write/cache_write_1h}。

    anthropic：cache_read_input_tokens / cache_creation_input_tokens / cache_creation_1h_input_tokens；
    openai/deepseek：prompt_tokens_details.cached_tokens（cache_read），无 cache_write。
    `resp` 为带 `.usage` 的响应对象（StreamEvent.done 的 response）；无 usage → 全 0。
    chat_engine 与记忆聚合共用此函数,避免重复实现字段差异。
    """
    u = getattr(resp, "usage", None)
    if u is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
                "cache_read": 0, "cache_write": 0, "cache_write_1h": 0}
    prompt = getattr(u, "prompt_tokens", 0) or 0
    completion = getattr(u, "completion_tokens", 0) or 0
    total = getattr(u, "total_tokens", 0) or (prompt + completion)
    cache_read = getattr(u, "cache_read_input_tokens", 0) or getattr(u, "cached_tokens", 0) or 0
    if not cache_read:
        details = getattr(u, "prompt_tokens_details", None)
        if details is not None:
            cache_read = getattr(details, "cached_tokens", 0) or 0
    cache_write = getattr(u, "cache_creation_input_tokens", 0) or 0
    # 1h ephemeral 写入（2x 计价），其余写入按 5min（1.25x）。openai 路径无此字段→0。
    cache_write_1h = getattr(u, "cache_creation_1h_input_tokens", 0) or 0
    return {"prompt_tokens": prompt, "completion_tokens": completion,
            "total_tokens": total, "cache_read": cache_read,
            "cache_write": cache_write, "cache_write_1h": cache_write_1h}


def _anthropic_usage_convention(model: str, cache_write: int) -> bool:
    """判断 usage 口径：Anthropic 的 prompt_tokens **不含**缓存读写（互斥另计），
    OpenAI/DeepSeek 的 prompt_tokens **含** cache_read（cache_read 是其子集）。

    cache_write>0 必为 Anthropic（OpenAI 不报 cache_creation）；否则按模型名兜底。
    """
    if cache_write > 0:
        return True
    m = (model or "").lower()
    return "claude" in m or "anthropic" in m


def compute_cost(
    usage: Any, model: str, provider: Optional[str] = None
) -> dict[str, float]:
    """从 usage（dict 或带属性对象）+ model 估算花费。

    输入分段计价：未缓存全价 + 缓存写入（5min 1.25x / 1h 2x，按 TTL）+ 缓存命中读 0.1x；
    输出按 completion 全价。usage 字段：prompt_tokens / completion_tokens / cache_read /
    cache_write / cache_write_1h（兼容原始别名 cache_read_input_tokens / cached_tokens /
    cache_creation_input_tokens / cache_creation_1h_input_tokens）。1h 写入取不到则全按 5min。
    返回 {"usd": float, "rmb": float}；无价表或无 usage 时返回 0。
    """
    if usage is None:
        return {"usd": 0.0, "rmb": 0.0}

    def _get(*keys: str) -> int:
        for key in keys:
            v = usage.get(key) if isinstance(usage, dict) else getattr(usage, key, None)
            if v:
                return int(v)
        return 0

    pricing = _lookup_pricing(model, provider)
    if pricing is None:
        return {"usd": 0.0, "rmb": 0.0}

    prompt = _get("prompt_tokens")
    completion = _get("completion_tokens")
    cache_read = _get("cache_read", "cache_read_input_tokens", "cached_tokens")
    cache_write = _get("cache_write", "cache_creation_input_tokens")
    # 写入按 TTL 拆分：1h 部分 2x，其余按 5min 1.25x（取不到 1h 拆分则全按 5min）。
    cache_write_1h = _get("cache_write_1h", "cache_creation_1h_input_tokens")
    cache_write_1h = min(cache_write_1h, cache_write)
    cache_write_5m = max(cache_write - cache_write_1h, 0)

    # 未缓存全价输入：Anthropic 口径 prompt 已不含缓存；OpenAI 口径 prompt 含 cache_read 需扣除。
    if _anthropic_usage_convention(model, cache_write):
        full_input = prompt
    else:
        full_input = max(prompt - cache_read, 0)

    inp = pricing.input_per_1m
    usd = (
        full_input / 1_000_000 * inp
        + cache_write_5m / 1_000_000 * inp * _CACHE_WRITE_5M_MULT
        + cache_write_1h / 1_000_000 * inp * _CACHE_WRITE_1H_MULT
        + cache_read / 1_000_000 * inp * _CACHE_READ_MULT
        + completion / 1_000_000 * pricing.output_per_1m
    )
    rmb = usd * _usd_to_rmb_rate()
    return {"usd": round(usd, 6), "rmb": round(rmb, 4)}
