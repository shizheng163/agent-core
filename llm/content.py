"""多模态消息内容的**规范契约**（LLM 层，provider 无关）。

`LLMClient.create/stream` 的 `messages` content 有两种合法形态：
- **字符串**：纯文本（绝大多数调用，省 token、保持老形状）。
- **块列表**：多模态，块为 OpenAI 形状 —— `{"type":"text","text":..}` /
  `{"type":"image_url","image_url":{"url":..,"detail":..}}`。

**规范形态 = OpenAI 块**。各 provider 的方言转换由对应 adapter 负责：
openai_adapter 恒等透传（规范即 OpenAI），anthropic_adapter 把 `image_url`
转成 `{"type":"image","source":{"type":"base64",..}}`。任何调用方（对话助手、
将来其它）只需用本模块产出规范块即可获得视觉能力，无需感知底层是
Anthropic / OpenAI / Gemini。

纯标准库，无 SDK 依赖：精简环境（未装 openai/anthropic）亦可安全导入。
"""
from __future__ import annotations

from typing import Any

# 支持的图片 MIME（与前端校验一致；Anthropic/OpenAI 均接受）
SUPPORTED_IMAGE_MEDIA_TYPES = ("image/png", "image/jpeg", "image/webp", "image/gif")


def text_block(text: str) -> dict[str, Any]:
    """文本块（规范形态，OpenAI 与 Anthropic 同构）。"""
    return {"type": "text", "text": text}


def image_block(data_b64: str, media_type: str, detail: str = "auto") -> dict[str, Any]:
    """图片块（规范形态 = OpenAI `image_url`，内联 base64 data-url）。

    data_b64 为**不含** `data:...;base64,` 前缀的纯 base64；本函数拼成 data-url。
    detail: low / high / auto（OpenAI 语义；Anthropic 适配层忽略）。
    """
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{media_type};base64,{data_b64}", "detail": detail},
    }


def build_user_content(text: str, images: list[dict[str, Any]] | None = None) -> str | list[dict[str, Any]]:
    """组装一条 user 消息的 content。

    无图 → 返回字符串（保持老形状、省 token）；有图 → 返回 `[text_block?] + 图片块`。
    images 元素为规范图片块（见 `image_block`）。text 为空时省略 text 块。
    """
    if not images:
        return text
    blocks: list[dict[str, Any]] = []
    if text:
        blocks.append(text_block(text))
    blocks.extend(images)
    return blocks


def parse_data_url(url: str) -> tuple[str, str] | None:
    """`data:<media_type>;base64,<b64>` → (media_type, b64)；非该形态返回 None。"""
    if not isinstance(url, str) or not url.startswith("data:"):
        return None
    try:
        head, b64 = url.split(",", 1)
    except ValueError:
        return None
    if ";base64" not in head:
        return None
    media_type = head[len("data:"):].split(";", 1)[0] or "image/png"
    return media_type, b64
