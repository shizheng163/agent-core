"""工具注册中心。

每个 async tool 函数通过 @register_tool 装饰器注册：
- 维护 OpenAI function calling 所需的 JSON schema
- 提供按子集筛选的 get_openai_tools(names) 给各 Agent 用
- 提供 execute_tool(name, args_json) 给 Agent 循环调用
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Iterable, Optional

logger = logging.getLogger(__name__)

ToolFn = Callable[..., Awaitable[dict]]


@dataclass
class ToolSpec:
    name: str
    fn: ToolFn
    schema: dict  # OpenAI tool schema (function calling)


_REGISTRY: dict[str, ToolSpec] = {}

# ===== 全局 AppContext 单例 =====
# pipeline 入口 (run_morning_call) 调 set_global_ctx(ctx) 注入，tool 内部用
# get_global_ctx() 拿到当前 env 对应配置（含 tushare_token、模型等），避免 tool
# 反复 load_config() 且与主进程 env 不一致。仿 set_tool_cache 模式。
_GLOBAL_CTX: Any = None


def set_global_ctx(ctx: Any) -> None:
    global _GLOBAL_CTX
    _GLOBAL_CTX = ctx


# ===== 可选 tool 缓存 / snapshot 钩子（默认关，业务按需注入）=====
_TOOL_CACHE: Any = None
_SNAPSHOT_WRITER: Any = None


def set_tool_cache(cache: Any) -> None:
    """注入 tool 结果缓存（鸭子类型 load/save）。None=关闭。"""
    global _TOOL_CACHE
    _TOOL_CACHE = cache


def set_snapshot_writer(writer: Any) -> None:
    """注入 tool 调用快照记录器（鸭子类型 push）。None=关闭。"""
    global _SNAPSHOT_WRITER
    _SNAPSHOT_WRITER = writer


def get_global_ctx() -> Any:
    """返回 pipeline 注入的 AppContext；未注入时抛错（提示调用方先 set 或显式传 ctx）。"""
    if _GLOBAL_CTX is None:
        raise RuntimeError(
            "tools.registry.get_global_ctx(): 全局 ctx 未注入。"
            "pipeline 应在 run_morning_call 入口调 set_global_ctx(ctx)；"
            "脚本/测试场景请手动调 set_global_ctx(load_config(env=...))。"
        )
    return _GLOBAL_CTX


def register_tool(*, name: str, description: str, parameters: dict):
    """装饰器：注册一个 async tool。"""

    def deco(fn: ToolFn) -> ToolFn:
        if name in _REGISTRY:
            raise ValueError(f"tool already registered: {name}")
        schema = {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            },
        }
        _REGISTRY[name] = ToolSpec(name=name, fn=fn, schema=schema)
        return fn

    return deco


def get_openai_tools(names: Optional[Iterable[str]] = None) -> list[dict]:
    """返回 OpenAI Chat Completions 的 tools 参数。"""
    if names is None:
        return [s.schema for s in _REGISTRY.values()]
    out = []
    for n in names:
        if n not in _REGISTRY:
            raise KeyError(f"unknown tool: {n}")
        out.append(_REGISTRY[n].schema)
    return out


async def execute_tool(name: str, args_json: str | dict) -> dict:
    """根据名字执行工具。args_json 可以是 JSON 字符串或已解析 dict。

    若全局 ToolCache 单例（orchestrator.cache.set_tool_cache）已设置，则命中时
    跳过实际调用，返回结果会附加 _cache_hit=True 标记。

    若全局 SnapshotWriter（orchestrator.snapshot.set_snapshot_writer）已设置，
    每次调用（含 ToolCache 命中）都会被记录到快照，用于后续回测。
    agent 名字 / iteration 由 agents.base.current_agent_var 透传过来，
    snapshot 端用于 manifest 追溯。
    """
    if name not in _REGISTRY:
        return {"error": f"unknown tool: {name}", "fallback": True, "data": None}
    args: dict
    if isinstance(args_json, str):
        try:
            args = json.loads(args_json) if args_json.strip() else {}
        except json.JSONDecodeError as e:
            return {"error": f"invalid args json: {e}", "fallback": True, "data": None}
    else:
        args = args_json or {}

    # ===== Tool 缓存 / Snapshot 钩子（通用可选 seam，默认关）=====
    # 业务可调 set_tool_cache(...) / set_snapshot_writer(...) 注入实现（鸭子类型：
    # cache.load(name,args)->result|None / cache.save(name,args,result)；
    # writer.push(agent,iteration,tool,args,result,source)）。默认 None → 直通。
    from llm.thinking import current_agent_var

    cache = _TOOL_CACHE
    writer = _SNAPSHOT_WRITER
    agent_label = current_agent_var.get()

    if cache is not None:
        try:
            hit = cache.load(name, args)
        except Exception as e:
            logger.warning("[tool-cache] load 失败 tool=%s: %s", name, e)
            hit = None
        if hit is not None:
            logger.info("🟢 tool=%s [cache:HIT]", name)
            if isinstance(hit, dict):
                # 复制并标注命中，不污染缓存原 blob
                hit = dict(hit)
                hit["_cache_hit"] = True
            # 命中也要写入 snapshot，否则 replay 时缺这部分数据
            if writer is not None:
                try:
                    writer.push(
                        agent=agent_label, iteration=-1,
                        tool=name, args=args, result=hit,
                        source="tool_cache_hit",
                    )
                except Exception as e:
                    logger.warning("[snapshot] push 失败 tool=%s: %s", name, e)
            return hit

    args_preview = str(args)[:80].replace("\n", " ")
    logger.info("🔧 tool=%s args=%s", name, args_preview)

    try:
        result = await _REGISTRY[name].fn(**args)
        if not isinstance(result, dict):
            return {"error": "tool returned non-dict", "fallback": True, "data": None}
        # 缓存成功结果（失败由 ToolCache.save 内部判断不写）；save 本身也兜底
        if cache is not None:
            try:
                cache.save(name, args, result)
            except Exception as e:
                logger.warning("[tool-cache] save 兜底捕获 tool=%s: %s", name, e)
        # Snapshot 不论成功失败都记（失败也是回测时要还原的状态）
        if writer is not None:
            try:
                writer.push(
                    agent=agent_label, iteration=-1,
                    tool=name, args=args, result=result,
                    source="live",
                )
            except Exception as e:
                logger.warning("[snapshot] push 失败 tool=%s: %s", name, e)
        # 简要的成功/失败标记
        if result.get("error"):
            logger.warning("  ✗ tool=%s error=%s", name, str(result.get("error"))[:80])
        else:
            logger.debug("  ✓ tool=%s ok", name)
        return result
    except Exception as e:  # tool 不应抛异常给上层
        logger.exception("tool execution failed: %s", name)
        return {"error": f"{type(e).__name__}: {e}", "fallback": True, "data": None}


def list_tools() -> list[str]:
    return list(_REGISTRY.keys())


def reset_registry_for_tests() -> None:
    _REGISTRY.clear()
