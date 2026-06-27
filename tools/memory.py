"""长期记忆读写工具（2 个）。

让助手在对话中把「值得长期记住」的事实落库、并在需要时检索回来：
- save_memory     存一条记忆候选（用户偏好 / 某主体的事实 / 可复用方法 / 全局画像等）
- search_memory   按维度/主体/关键词检索已有记忆

设计取舍（见 .claude/skills/using-memory-bank）：
- save_memory 落的是 **candidate**（候选），需经人工确认（或聚合）升 confirmed 后才会被
  search_memory 返回 / 注入对话；助手自主判断或用户显式「记住…」均可调，但只存
  **持久、可泛化**的事实，不存瞬时数据。
- 纯本地文件读写，仍用 asyncio.to_thread 包，避免阻塞事件循环。
"""
from __future__ import annotations

import asyncio

from memory.memory_store import (
    DIMENSIONS,
    KINDS,
    MemoryRecord,
    MemoryStore,
    make_memory_id,
)

from ._common import fail, ok
from .registry import register_tool

# 模块级 store（default_root，单用户本机）。与 chat 路由共用同一目录。
_STORE = MemoryStore()


def _normalize_tags(tags) -> list[str]:
    if not tags:
        return []
    if isinstance(tags, str):
        tags = [tags]
    out = []
    for t in tags:
        s = str(t).strip()
        if s and s not in out:
            out.append(s)
    return out


def _sync_save(
    dimension: str, title: str, content: str, subject: str, subject_name: str,
    tags, session_id: str, kind: str, as_of_date: str,
) -> dict:
    dim = dimension if dimension in DIMENSIONS else "global"
    if not (title or "").strip() and not (content or "").strip():
        return fail("save_memory: title 与 content 不能同时为空")
    k = kind if kind in KINDS else "rule"
    rec = MemoryRecord(
        id=make_memory_id(dim),
        dimension=dim,
        subject=(subject or "").strip(),
        subject_name=(subject_name or "").strip(),
        title=(title or "").strip(),
        content=(content or "").strip(),
        kind=k,
        as_of_date=(as_of_date or "").strip(),
        tags=_normalize_tags(tags),
        source="realtime",
        status="candidate",
        source_session_ids=[session_id] if session_id else [],
    )
    _STORE.add(rec)
    return ok(
        {
            "saved": True,
            "id": rec.id,
            "dimension": rec.dimension,
            "subject": rec.subject,
            "kind": rec.kind,
            "status": rec.status,
            "note": "已存为候选记忆，可在记忆库或「整理记忆」时确认/修改",
        },
        source="memory",
    )


def _sync_search(
    keyword: str, dimension: str, subject: str, tags, limit: int,
) -> dict:
    dim = dimension if dimension in DIMENSIONS else None
    tag_list = _normalize_tags(tags) or None
    # 只返回**已确认且未归档**的记忆：候选(机器抽取未经人工确认)与回收站绝不能被助手当事实用，
    # 否则人工确认闸形同虚设（候选只在 webui 记忆库可见、供人确认）。与块B 注入口径一致。
    recs = _STORE.search(
        keyword or "",
        dimension=dim,
        subject=(subject or "").strip() or None,
        status="confirmed",
        archived=False,
        tags=tag_list,
        limit=max(1, min(int(limit or 20), 50)),
    )
    items = [
        {
            "id": r.id,
            "dimension": r.dimension,
            "subject": r.subject,
            "subject_name": r.subject_name,
            "title": r.title,
            "content": r.content,
            "tags": r.tags,
            "kind": r.kind,
            "as_of_date": r.as_of_date,
            "status": r.status,
            "updated_at": r.updated_at,
        }
        for r in recs
    ]
    return ok({"count": len(items), "memories": items}, source="memory")


@register_tool(
    name="save_memory",
    description=(
        "把一条值得长期记住的事实存入记忆库（候选状态）。适用：用户的习惯/偏好、"
        "某个主体（人/项目/服务）的事实与约束、某个话题的规律、可复用的操作方法。"
        "维度 dimension：global=用户全局画像 / entity=某具体主体（subject 填其标识名）/ "
        "topic=某领域话题（subject 填话题名）/ tactic=可复用操作方法 / "
        "calibration=你对用户的理解偏差（被用户指出误解时存，content 写偏差+正确理解）/ "
        "error=你犯的客观错（机制/事实讲错、把推断当断言；title 写一行避坑 lesson、content 写完整背景与复现 case）。"
        "子类型 kind：rule=长期纪律/规律（默认）/ news=有时效消息·事件（必填 as_of_date 事件日期 YYYYMMDD）/ "
        "info=弱时效背景信息。"
        "不要存瞬时、易过期的数据。用户说「记住…/帮我记一下…」时应调用本工具。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "title": {"type": "string", "description": "一句话标题，概括这条记忆"},
            "content": {"type": "string", "description": "记忆正文（markdown），写清楚事实与原因"},
            "dimension": {
                "type": "string",
                "enum": list(DIMENSIONS),
                "description": "记忆维度（六类含义见上方工具描述）",
            },
            "subject": {
                "type": "string",
                "description": "所属主体标识：entity→主体名/ID；topic→话题名；tactic→方法名；global 留空",
            },
            "subject_name": {"type": "string", "description": "主体人读名（可选）"},
            "kind": {
                "type": "string",
                "enum": list(KINDS),
                "description": "子类型：rule=长期纪律规律（默认）/ news=有时效消息催化 / info=弱时效背景",
            },
            "as_of_date": {
                "type": "string",
                "description": "事件日期 YYYYMMDD（kind=news/info 应填，指消息发生/指向的那天，≠ 录入时间）",
            },
            "tags": {
                "type": "array",
                "items": {"type": "string"},
                "description": "多元标签，便于检索（如 支撑位/卖出纪律/光模块/举牌/政策）",
            },
            "session_id": {"type": "string", "description": "当前会话 id（来源追溯，可选）"},
        },
        "required": ["title", "dimension"],
    },
)
async def save_memory(
    title: str,
    dimension: str = "global",
    content: str = "",
    subject: str = "",
    subject_name: str = "",
    kind: str = "rule",
    as_of_date: str = "",
    tags=None,
    session_id: str = "",
) -> dict:
    try:
        return await asyncio.to_thread(
            _sync_save, dimension, title, content, subject, subject_name,
            tags, session_id, kind, as_of_date,
        )
    except Exception as e:  # noqa: BLE001
        return fail(f"save_memory: {e}")


@register_tool(
    name="search_memory",
    description=(
        "检索长期记忆库，把过往沉淀的用户习惯/主体事实/话题规律/操作方法/偏差校准/避坑案例调回来参考。"
        "**只返回已确认（confirmed）的记忆**——未确认候选不会出现（它们尚待人工核实，不可作为事实使用）。"
        "可按 dimension（global/entity/topic/tactic/calibration/error）、subject（主体/话题标识）、"
        "keyword（关键词子串）、tags（标签 AND 过滤）过滤。块B 的 L1 索引看到相关条目、或回答涉及某主体/话题时，先查该工具拉全文。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "keyword": {"type": "string", "description": "关键词子串（命中标题/正文/标签/主体名）"},
            "dimension": {
                "type": "string",
                "enum": list(DIMENSIONS),
                "description": "限定维度，可选",
            },
            "subject": {"type": "string", "description": "限定主体（个股代码/板块名），可选"},
            "tags": {
                "type": "array",
                "items": {"type": "string"},
                "description": "按标签过滤（AND，全部命中才返回），可选",
            },
            "limit": {"type": "integer", "description": "返回条数上限（默认 20，最大 50）"},
        },
    },
)
async def search_memory(
    keyword: str = "",
    dimension: str = "",
    subject: str = "",
    tags=None,
    limit: int = 20,
) -> dict:
    try:
        return await asyncio.to_thread(
            _sync_search, keyword, dimension, subject, tags, limit,
        )
    except Exception as e:  # noqa: BLE001
        return fail(f"search_memory: {e}")
