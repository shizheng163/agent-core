"""盘中 ChatEngine 的对外事件（区别于 llm 层 StreamEvent）。

ChatEngine.stream_turn 是异步生成器，逐个 yield 这些 dict；后端 chat 路由把它们
序列化成 SSE 行推给前端。保持纯 dict 便于 json.dumps + 前端解析。
"""
from __future__ import annotations

from typing import Any


def accepted() -> dict[str, Any]:
    """服务器已收到本回合、开始准备（排队/获取 key/加载历史）；早于 turn_start。

    前端据此把连接阶段从「消息已发送」推进到「服务器已接收，准备中」——用于区分
    「SSE 压根没连上」与「连上了但模型/准备慢」。不持久化，仅实时事件。
    """
    return {"type": "accepted"}


def turn_start(turn_id: str) -> dict[str, Any]:
    """回合开始：携带 turn_id，前端把它挂到当前 assistant 气泡（用于调试钻取）。"""
    return {"type": "turn_start", "turn_id": turn_id}


def usage(turn_id: str, usage_total: dict, cost: dict | None = None,
          model: str = "") -> dict[str, Any]:
    """回合结束的 token 用量汇总（归一化：prompt/completion/total/cache_read/cache_write）。

    cost：预估花费 {"usd": float, "rmb": float}（无价表时为 0）。
    model：本回合所用模型（每轮可不同，前端 footer 展示）。
    """
    return {"type": "usage", "turn_id": turn_id, "usage": usage_total,
            "cost": cost or {"usd": 0.0, "rmb": 0.0}, "model": model}


def token(text: str) -> dict[str, Any]:
    """正文 token 增量（前端追加到当前 assistant 气泡）。"""
    return {"type": "token", "text": text}


def reasoning(text: str) -> dict[str, Any]:
    """思考/推理 token 增量（前端可折叠展示）。"""
    return {"type": "reasoning", "text": text}


def tool_call(name: str, args: dict | None = None) -> dict[str, Any]:
    """模型开始调用某工具（UI 工具活动指示）。"""
    return {"type": "tool_call", "name": name, "args": args or {}}


def tool_result(name: str, ok: bool, preview: str = "") -> dict[str, Any]:
    """工具执行完成。preview 为结果摘要（截断）。"""
    return {"type": "tool_result", "name": name, "ok": ok, "preview": preview}


def done(content: str) -> dict[str, Any]:
    """本轮回答结束，content 为最终完整正文。"""
    return {"type": "done", "content": content}


def title(text: str) -> dict[str, Any]:
    """会话标题已自动总结（自由对话首轮后），前端更新侧栏/顶栏标题。"""
    return {"type": "title", "title": text}


def error(message: str) -> dict[str, Any]:
    return {"type": "error", "message": message}
