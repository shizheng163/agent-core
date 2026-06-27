"""进程级 LLM token 用量累计器（Phase 1 prompt caching 可观测性）。

两个 adapter 在每次 LLM 调用后调 record(...)；main.py 跑完一次 pipeline 后调
summary() 打印汇总，方便观察缓存命中率。pipeline 是单事件循环 asyncio，无需线程锁。

口径统一：
- prompt = 未命中缓存、按全价计费的 input token（anthropic: input_tokens + cache_write；
  openai/openrouter: prompt_tokens - cached_tokens）
- cached = 命中缓存读取的 input token（约全价 10%）
这样 cache_hit% = cached / (prompt + cached) 可跨 provider 对比。
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass


@dataclass
class _ModelAgg:
    calls: int = 0
    prompt: int = 0
    cached: int = 0
    completion: int = 0


@dataclass
class _AgentAgg:
    calls: int = 0
    cache_read: int = 0
    cache_write: int = 0
    prompt: int = 0
    completion: int = 0


_STATS: dict[str, _ModelAgg] = defaultdict(_ModelAgg)
_AGENT_STATS: dict[str, _AgentAgg] = defaultdict(_AgentAgg)


def record(
    *,
    model: str,
    prompt: int = 0,
    cached: int = 0,
    completion: int = 0,
    cache_write: int = 0,
    agent_label: str | None = None,
) -> None:
    agg = _STATS[model or "<unknown>"]
    agg.calls += 1
    # 与历史口径保持一致：anthropic 把 cache_write 折进 prompt（按全价），openai/openrouter 不传 cache_write
    agg.prompt += int(prompt or 0)
    agg.cached += int(cached or 0)
    agg.completion += int(completion or 0)

    if agent_label and agent_label != "-":
        # 拆开 prompt / cache_write 以便 per-agent 维度区分
        net_prompt = int(prompt or 0) - int(cache_write or 0)
        if net_prompt < 0:
            net_prompt = int(prompt or 0)
            cache_write_eff = 0
        else:
            cache_write_eff = int(cache_write or 0)
        a = _AGENT_STATS[agent_label]
        a.calls += 1
        a.cache_read += int(cached or 0)
        a.cache_write += cache_write_eff
        a.prompt += net_prompt
        a.completion += int(completion or 0)


def reset() -> None:
    _STATS.clear()
    _AGENT_STATS.clear()


def get_agent_stats(agent_label: str) -> dict:
    """返回某 agent 在本次 pipeline 内累计的 LLM 调用情况，未记录则全 0。"""
    a = _AGENT_STATS.get(agent_label)
    if a is None:
        return {"calls": 0, "cache_read": 0, "cache_write": 0, "prompt": 0, "completion": 0}
    return {
        "calls": a.calls,
        "cache_read": a.cache_read,
        "cache_write": a.cache_write,
        "prompt": a.prompt,
        "completion": a.completion,
    }



def summary() -> str:
    if not _STATS:
        return "token usage summary | (no LLM calls recorded)"
    lines = ["token usage summary (prompt caching):"]
    tot_prompt = tot_cached = tot_completion = tot_calls = 0
    for model in sorted(_STATS):
        a = _STATS[model]
        total_in = a.prompt + a.cached
        hit = (a.cached / total_in * 100) if total_in else 0.0
        lines.append(
            f"  {model}: calls={a.calls} prompt={a.prompt} cached={a.cached} "
            f"completion={a.completion} cache_hit={hit:.0f}%"
        )
        tot_prompt += a.prompt
        tot_cached += a.cached
        tot_completion += a.completion
        tot_calls += a.calls
    total_in = tot_prompt + tot_cached
    hit = (tot_cached / total_in * 100) if total_in else 0.0
    lines.append(
        f"  TOTAL: calls={tot_calls} prompt={tot_prompt} cached={tot_cached} "
        f"completion={tot_completion} cache_hit={hit:.0f}%"
    )
    return "\n".join(lines)


def snapshot() -> dict:
    """返回当前进程级 prompt cache 累计的结构化数据，供 pipeline / 输出端消费。

    返回结构：
        {
          "calls": int,
          "prompt": int,        # 未命中、按全价计费的 input token
          "cached": int,        # 命中缓存读取的 input token（约全价 10%）
          "completion": int,
          "hit_pct": float,     # cached / (prompt + cached) * 100
          "by_model": [{"model": str, "calls": int, "prompt": int, "cached": int,
                        "completion": int, "hit_pct": float}, ...]  # 按 model 名升序
        }
    无任何记录时返回全 0（calls=0）。
    """
    by_model: list[dict] = []
    tot_prompt = tot_cached = tot_completion = tot_calls = 0
    for model in sorted(_STATS):
        a = _STATS[model]
        total_in = a.prompt + a.cached
        hit = (a.cached / total_in * 100) if total_in else 0.0
        by_model.append({
            "model": model,
            "calls": a.calls,
            "prompt": a.prompt,
            "cached": a.cached,
            "completion": a.completion,
            "hit_pct": round(hit, 1),
        })
        tot_prompt += a.prompt
        tot_cached += a.cached
        tot_completion += a.completion
        tot_calls += a.calls
    total_in = tot_prompt + tot_cached
    hit_pct = (tot_cached / total_in * 100) if total_in else 0.0
    return {
        "calls": tot_calls,
        "prompt": tot_prompt,
        "cached": tot_cached,
        "completion": tot_completion,
        "hit_pct": round(hit_pct, 1),
        "by_model": by_model,
    }

