"""demo 工具：抓取一个 URL 的文本内容（同步 urllib → asyncio.to_thread）。

仅依赖标准库（不引第三方 http 依赖）。返回前若干 KB 文本；非文本/超大内容截断。
"""
from __future__ import annotations

import asyncio
import urllib.request

from .._common import fail, ok
from ..registry import register_tool

_MAX_BYTES = 100_000
_TIMEOUT = 15


def _sync_fetch(url: str, max_bytes: int) -> dict:
    if not (url.startswith("http://") or url.startswith("https://")):
        return fail("http_fetch: 仅支持 http(s) URL")
    req = urllib.request.Request(url, headers={"User-Agent": "agentcore-demo/0.1"})
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:  # noqa: S310 — demo
        status = getattr(resp, "status", 200)
        ctype = resp.headers.get("Content-Type", "")
        raw = resp.read(max_bytes + 1)
    truncated = len(raw) > max_bytes
    text = raw[:max_bytes].decode("utf-8", errors="replace")
    return ok(
        {"url": url, "status": status, "content_type": ctype,
         "text": text, "truncated": truncated},
        source="http_fetch",
    )


@register_tool(
    name="http_fetch",
    description="抓取一个 http(s) URL 的原始文本内容（最多约 100KB，超出截断）。用于查看网页/接口返回。",
    parameters={
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "要抓取的 http(s) URL"},
        },
        "required": ["url"],
    },
)
async def http_fetch(url: str) -> dict:
    try:
        return await asyncio.to_thread(_sync_fetch, url, _MAX_BYTES)
    except Exception as e:  # noqa: BLE001
        return fail(f"http_fetch: {e}")
