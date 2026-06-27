"""会话标题自动总结（弱模型，廉价）。

首轮回答后调用，把对话主题概括成 ≤12 字短标题。
失败/无 key/空结果 → 返回 None（调用方降级保留默认名）。

默认用**会话自身 provider 的 fast 档**做标题（不引入额外 provider 依赖）；
调用方可显式传 provider/model 覆盖（如指定一个更便宜的小模型）。

**不计 token**：本调用独立于 ChatEngine 的 persist_turn / append_turn 流程，
用量不累加进 SessionMeta.total_*，标题生成对会话账单零影响。
"""
from __future__ import annotations

import logging

from llm import build_llm_client, key_pool

logger = logging.getLogger(__name__)

_SYSTEM = (
    "你是会话标题助手。根据用户提问与助手回答，用不超过 12 个汉字概括这次对话的主题。"
    "只输出标题本身：不要引号、书名号、标点、表情或任何前后缀。"
)


def _clean(raw: str) -> str:
    """清洗模型输出为干净短标题：去换行/引号，截断 16 字。"""
    t = (raw or "").strip()
    # 取首行，去常见包裹符号
    t = t.splitlines()[0] if t else ""
    for ch in ('"', "'", "“", "”", "‘", "’", "《", "》", "「", "」", "`", "：", ":"):
        t = t.replace(ch, "")
    t = t.strip()
    return t[:16]


async def summarize_title(
    ctx, first_user: str, first_answer: str,
    *, provider: str | None = None, model: str | None = None,
) -> str | None:
    """概括会话标题；任何异常都吞掉并返回 None（降级）。

    provider/model 不传时：provider 用 ctx.app.provider，model 用 fast 档。
    """
    if not (first_user or "").strip():
        return None
    prov = provider or ctx.app.provider
    mdl = model or ctx.app.models.fast
    lease = None
    try:
        try:
            lease = key_pool.acquire(prov)
        except (key_pool.KeyPoolExhausted, key_pool.KeyPoolConfigError) as e:
            logger.info("标题总结跳过：%s key 池不可用（%s），保留默认名", prov, e)
            return None
        llm = build_llm_client(ctx, key_override=lease.key, provider=prov)
        messages = [
            {"role": "system", "content": _SYSTEM},
            {
                "role": "user",
                "content": (
                    f"用户问：{(first_user or '').strip()[:500]}\n\n"
                    f"助手答（节选）：{(first_answer or '').strip()[:500]}\n\n"
                    "请给标题："
                ),
            },
        ]
        text = ""
        async for ev in llm.stream(model=mdl, messages=messages, temperature=0.3):
            if getattr(ev, "type", None) == "text_delta":
                text += ev.text or ""
        title = _clean(text)
        return title or None
    except Exception as e:  # noqa: BLE001 — 标题失败绝不影响对话主流程
        logger.warning("标题总结失败（降级保留默认名）: %s", e)
        return None
    finally:
        if lease is not None:
            lease.release()
