"""demo 工具：读取本地文本文件（同步 I/O → asyncio.to_thread）。"""
from __future__ import annotations

import asyncio
from pathlib import Path

from .._common import fail, ok
from ..registry import register_tool

_MAX_BYTES = 200_000  # 单次读取上限，防超大文件爆 token


def _sync_read(path: str, max_bytes: int) -> dict:
    p = Path(path).expanduser()
    if not p.is_file():
        return fail(f"read_file: 文件不存在或不是普通文件: {path}")
    raw = p.read_bytes()
    truncated = len(raw) > max_bytes
    text = raw[:max_bytes].decode("utf-8", errors="replace")
    return ok(
        {"path": str(p), "content": text, "bytes": len(raw), "truncated": truncated},
        source="read_file",
    )


@register_tool(
    name="read_file",
    description="读取本地文本文件的内容（最多约 200KB，超出截断）。用于查看用户提到的文件。",
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "文件路径（支持 ~ 展开）"},
        },
        "required": ["path"],
    },
)
async def read_file(path: str) -> dict:
    try:
        return await asyncio.to_thread(_sync_read, path, _MAX_BYTES)
    except Exception as e:  # noqa: BLE001
        return fail(f"read_file: {e}")
