"""盘中对话助手的会话/历史存储（文件式 JSONL，持久跨天）。

对齐仓库既有 record=指针约定（agent_results_v2/_index.jsonl）：
    chat_sessions/<session_id>/meta.json       会话元数据（Pydantic SessionMeta）
    chat_sessions/<session_id>/messages.jsonl   每行一条消息（OpenAI message 形状 + _ts）
    chat_sessions/_index.jsonl                  列表/排序薄索引（每行一条 SessionMeta 摘要）

消息以 **OpenAI message 形状逐字存储**：重载历史 = 读取 → 去掉 `_ts`/`_ui_*`
前缀字段 → 直接喂回 ChatEngine（anthropic adapter 据 role/tool_calls/tool_call_id/
_anthropic_thinking_blocks 重建 tool_result 合并与思考块透传）。单用户本机，零外部依赖。
"""
from __future__ import annotations

import base64
import json
import logging
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]

# 图片 media_type ↔ 扩展名（多模态附件存盘用）
_MEDIA_EXT = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/webp": "webp",
    "image/gif": "gif",
}
_EXT_MEDIA = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
    "gif": "image/gif",
}


def default_root() -> Path:
    return _REPO_ROOT / "chat_sessions"


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _append_question_time(msg: dict) -> dict:
    """按消息冻结的 `_ts` 把「提问时刻」隐藏拼到 user 消息尾（喂模型用，浅拷贝、不改入参）。

    解析失败/无 _ts 则原样返回（不影响对话）。content 为字符串则追加文本，为多模态 block
    列表则补一个 text 块。格式与当前轮注入（chat 路由用 now）一致，保证跨轮字节对齐。
    """
    try:
        from prompt.assembly import format_question_time_hint
        dt = datetime.fromisoformat(msg["_ts"])
        hint = format_question_time_hint(dt)
    except Exception:  # noqa: BLE001 — 时间注入失败绝不影响对话
        return msg
    content = msg.get("content")
    if isinstance(content, str):
        return {**msg, "content": f"{content}\n\n{hint}"}
    if isinstance(content, list):
        return {**msg, "content": [*content, {"type": "text", "text": hint}]}
    return msg


class SessionMeta(BaseModel):
    id: str
    created_at: str
    updated_at: str
    env: str = "dev"
    provider: str = ""           # 会话级 LLM provider（空 → 用 ctx.app.provider）
    model: str = ""
    thinking: str = "low"        # 会话级思考强度：off/low/medium/high
    stock_code: str = ""
    stock_name: str = ""
    sector: str = ""
    report_id: str = ""          # 注入的盘前 report_id（可空 → 纯实时分析）
    cache_pin_key: str = ""      # key 池粘附键（空 → 回退用 id）。分叉会话写源会话 key 以复用缓存
    title: str = ""
    message_count: int = 0
    # 会话累计 token（每回合 append_turn 时累加）
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_cache_read: int = 0
    # 会话累计预估花费（每回合 append_turn 时累加）
    total_cost_usd: float = 0.0
    total_cost_rmb: float = 0.0


class ChatStore:
    """文件式会话存储。线程/协程安全性：单用户本机串行访问，未加锁。"""

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root else default_root()
        self.root.mkdir(parents=True, exist_ok=True)

    # ---------- 路径 ----------
    def _dir(self, session_id: str) -> Path:
        return self.root / session_id

    def _meta_path(self, session_id: str) -> Path:
        return self._dir(session_id) / "meta.json"

    def _messages_path(self, session_id: str) -> Path:
        return self._dir(session_id) / "messages.jsonl"

    def _turns_dir(self, session_id: str) -> Path:
        return self._dir(session_id) / "turns"

    def _turn_path(self, session_id: str, turn_id: str) -> Path:
        return self._turns_dir(session_id) / f"{turn_id}.json"

    def images_dir(self, session_id: str) -> Path:
        return self._dir(session_id) / "images"

    def image_path(self, session_id: str, img_id: str) -> Path | None:
        """按 img_id 找已存图片文件（扩展名由保存时的 media_type 决定）。无则 None。"""
        d = self.images_dir(session_id)
        if not d.is_dir():
            return None
        # img_id 是 hex，防御性地拒绝路径穿越
        if not img_id.isalnum():
            return None
        for p in d.glob(f"{img_id}.*"):
            if p.is_file():
                return p
        return None

    @property
    def _index_path(self) -> Path:
        return self.root / "_index.jsonl"

    # ---------- 会话 CRUD ----------
    def create_session(
        self,
        *,
        env: str = "dev",
        provider: str = "",
        model: str = "",
        thinking: str = "low",
        stock_code: str = "",
        stock_name: str = "",
        sector: str = "",
        report_id: str = "",
        title: str = "",
    ) -> SessionMeta:
        now = _now_iso()
        sid = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}_{stock_code or 'adhoc'}"
        meta = SessionMeta(
            id=sid, created_at=now, updated_at=now, env=env, provider=provider, model=model,
            thinking=thinking or "low",
            stock_code=stock_code, stock_name=stock_name, sector=sector,
            report_id=report_id,
            title=title
            or (f"{stock_name or stock_code}" if (stock_name or stock_code) else "自由对话"),
        )
        self._dir(sid).mkdir(parents=True, exist_ok=True)
        self._write_meta(meta)
        self._messages_path(sid).touch()
        self._append_index(meta)
        logger.info("chat session created | id=%s stock=%s report_id=%s", sid, stock_code, report_id)
        return meta

    def _write_meta(self, meta: SessionMeta) -> None:
        self._meta_path(meta.id).write_text(
            meta.model_dump_json(indent=2), encoding="utf-8"
        )

    def get_meta(self, session_id: str) -> SessionMeta | None:
        path = self._meta_path(session_id)
        if not path.is_file():
            return None
        try:
            return SessionMeta.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:
            logger.warning("会话 meta 解析失败 | id=%s", session_id)
            return None

    def update_meta(self, session_id: str, **fields) -> SessionMeta | None:
        meta = self.get_meta(session_id)
        if not meta:
            return None
        for k, v in fields.items():
            if hasattr(meta, k) and v is not None:
                setattr(meta, k, v)
        meta.updated_at = _now_iso()
        self._write_meta(meta)
        self._rewrite_index()
        return meta

    def list_sessions(self) -> list[SessionMeta]:
        """返回所有会话 meta，按 updated_at 倒序。以目录为真相源（_index 仅加速）。"""
        out: list[SessionMeta] = []
        if not self.root.is_dir():
            return out
        for d in self.root.iterdir():
            if d.is_dir():
                meta = self.get_meta(d.name)
                if meta:
                    out.append(meta)
        out.sort(key=lambda m: m.updated_at, reverse=True)
        return out

    def delete_session(self, session_id: str) -> bool:
        d = self._dir(session_id)
        if not d.is_dir():
            return False
        shutil.rmtree(d)
        self._rewrite_index()
        logger.info("chat session deleted | id=%s", session_id)
        return True

    def fork_session(self, source_id: str, *, up_to_msg_id: str) -> SessionMeta | None:
        """从源会话「某条消息（含）」分叉出一个新会话。

        消息**逐字节复制**（保留 `_anthropic_thinking_blocks`/`_ts`/`_turn_id`/`_msg_id`），
        使喂回引擎的前缀字节与源会话恒等；新 meta 的 `cache_pin_key` 写源会话的粘附键，
        分叉与源共用同一把 key → 不变前缀命中 Anthropic 缓存，只有分叉后新消息冷写。

        返回新 SessionMeta；源不存在返回 None；找不到 up_to_msg_id 抛 KeyError。
        """
        src = self.get_meta(source_id)
        if not src:
            return None
        # 原始逐行读（不 for_engine、不瘦身），定位截断点（含该条）
        raw = self.load_messages(source_id)
        cut = next(
            (i for i, m in enumerate(raw) if m.get("_msg_id") == up_to_msg_id),
            None,
        )
        if cut is None:
            raise KeyError(up_to_msg_id)
        kept = raw[: cut + 1]

        now = _now_iso()
        sid = (
            f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}_"
            f"{src.stock_code or 'adhoc'}"
        )
        meta = SessionMeta(
            id=sid, created_at=now, updated_at=now, env=src.env,
            provider=src.provider, model=src.model, thinking=src.thinking,
            stock_code=src.stock_code, stock_name=src.stock_name, sector=src.sector,
            report_id=src.report_id,
            cache_pin_key=src.cache_pin_key or src.id,
            title=f"{src.title}（分叉）",
            message_count=len(kept),
        )
        self._dir(sid).mkdir(parents=True, exist_ok=True)
        self._write_meta(meta)
        # 逐字节写入截取的消息
        with self._messages_path(sid).open("w", encoding="utf-8") as f:
            for m in kept:
                f.write(json.dumps(m, ensure_ascii=False, default=str) + "\n")
        # 多模态历史展开需要图片；整目录复制（简单稳妥）
        src_imgs = self.images_dir(source_id)
        if src_imgs.is_dir():
            shutil.copytree(src_imgs, self.images_dir(sid))
        # 调试连续性：复制截取范围内涉及的 turn 调试包（best-effort）
        kept_turn_ids = {m.get("_turn_id") for m in kept if m.get("_turn_id")}
        if kept_turn_ids:
            self._turns_dir(sid).mkdir(parents=True, exist_ok=True)
            for tid in kept_turn_ids:
                tp = self._turn_path(source_id, tid)
                if tp.is_file():
                    shutil.copy2(tp, self._turn_path(sid, tid))
        self._append_index(meta)
        logger.info(
            "chat session forked | src=%s -> id=%s msgs=%d pin=%s",
            source_id, sid, len(kept), meta.cache_pin_key,
        )
        return meta

    # ---------- 消息 ----------
    def append_message(self, session_id: str, message: dict) -> None:
        """追加一条消息（OpenAI message 形状）。自动补 `_ts`。"""
        record = dict(message)
        record.setdefault("_ts", _now_iso())
        with self._messages_path(session_id).open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        meta = self.get_meta(session_id)
        if meta:
            meta.message_count += 1
            meta.updated_at = _now_iso()
            self._write_meta(meta)
            self._rewrite_index()

    # ---------- 图片（多模态附件） ----------
    def save_image(self, session_id: str, *, data_b64: str, media_type: str) -> dict:
        """存一张图到 images/<img_id>.<ext>，返回**引用块**（落 messages.jsonl 用）。

        data_b64 可带或不带 `data:...;base64,` 前缀，统一剥掉再 decode。
        引用块形态 `{"type":"image_ref","img_id":..,"media_type":..}` —— 精简、不入 base64；
        喂模型时由 `load_messages(expand_images=True)` 读盘展开成规范 image_url 块。
        """
        if "," in data_b64 and data_b64.lstrip().startswith("data:"):
            data_b64 = data_b64.split(",", 1)[1]
        raw = base64.b64decode(data_b64)
        img_id = uuid.uuid4().hex
        ext = _MEDIA_EXT.get(media_type, "bin")
        d = self.images_dir(session_id)
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{img_id}.{ext}").write_bytes(raw)
        return {"type": "image_ref", "img_id": img_id, "media_type": media_type}

    def load_image_b64(self, session_id: str, img_id: str) -> tuple[str, str] | None:
        """读图为 (base64_无前缀, media_type)；无则 None。"""
        p = self.image_path(session_id, img_id)
        if p is None:
            return None
        media_type = _EXT_MEDIA.get(p.suffix.lstrip("."), "image/png")
        return base64.b64encode(p.read_bytes()).decode("ascii"), media_type

    def _expand_image_refs(self, session_id: str, content: Any) -> Any:
        """把 content 列表里的 image_ref 块展开成规范 image_url 块（读盘）；
        非列表 / 无引用则原样返回。无法读到的图降级为提示文本块（不中断回合）。"""
        if not isinstance(content, list):
            return content
        from llm.content import image_block, text_block

        out: list[dict] = []
        for blk in content:
            if isinstance(blk, dict) and blk.get("type") == "image_ref":
                loaded = self.load_image_b64(session_id, blk.get("img_id", ""))
                if loaded is None:
                    out.append(text_block("[图片缺失]"))
                    continue
                b64, mt = loaded
                out.append(image_block(b64, blk.get("media_type") or mt))
            else:
                out.append(blk)
        return out

    # 喂回引擎前要剥掉的存储/UI/调试字段（保留 _anthropic_thinking_blocks，适配器需要它做多轮签名透传）
    _ENGINE_STRIP_KEYS = {"_ts", "_turn_id", "_msg_id"}

    @staticmethod
    def _tool_preview(content: str, limit: int = 160) -> dict:
        """工具结果原始串 → UI 一行摘要（对齐 chat_engine._result_preview 的口径）。

        返回 `{ok, preview, full_len}`：error 字段→ok=False、preview 取 error；
        否则取 data（或整体）的 JSON 头 limit 字。非 JSON 原样截断。
        """
        full_len = len(content or "")
        try:
            r = json.loads(content)
        except (json.JSONDecodeError, TypeError):
            return {"ok": True, "preview": (content or "")[:limit], "full_len": full_len}
        if isinstance(r, dict):
            if r.get("error"):
                return {"ok": False, "preview": f"error: {r['error']}"[:limit], "full_len": full_len}
            data = r.get("data", r)
            return {
                "ok": True,
                "preview": json.dumps(data, ensure_ascii=False, default=str)[:limit],
                "full_len": full_len,
            }
        return {"ok": True, "preview": str(r)[:limit], "full_len": full_len}

    def _trim_for_ui(self, msg: dict) -> dict:
        """会话列表 UI 瘦身：剥引擎专用大字段、把工具结果/思考正文换成轻量摘要。

        UI 渲染只需：assistant 答案正文 + 思考字数 + 工具一行预览；完整思考/工具
        结果改由前端展开时按 `_msg_id` 经 GET messages/{msg_id} 懒取（见路由）。
        - 删 `_anthropic_thinking_blocks`（引擎专用、UI 永不读，是大会话主要体积来源）。
        - assistant.reasoning_content → 仅留 `reasoning_len`（字数），正文不下发。
        - tool.content → `{ok, preview, full_len, _ui_trimmed:true}`（前端 parseToolResult 识别）。
        保留 `_msg_id/_turn_id/_ts/_ui*` 等 UI/调试字段。
        """
        out = {k: v for k, v in msg.items() if k != "_anthropic_thinking_blocks"}
        if out.get("role") == "assistant" and isinstance(out.get("reasoning_content"), str):
            out["reasoning_len"] = len(out["reasoning_content"])
            out.pop("reasoning_content", None)
        if out.get("role") == "tool" and isinstance(out.get("content"), str):
            preview = self._tool_preview(out["content"])
            out["content"] = json.dumps({"_ui_trimmed": True, **preview}, ensure_ascii=False)
        return out

    def load_messages(
        self,
        session_id: str,
        *,
        for_engine: bool = False,
        expand_images: bool = False,
        for_ui: bool = False,
        inject_question_time: bool = False,
    ) -> list[dict]:
        """读取消息列表。

        for_engine=True 时剥离 `_ts`/`_turn_id`/`_msg_id`/`_ui*` 等存储/UI/调试专用字段，
        得到可直接喂回 ChatEngine 的纯 OpenAI message 列表（`_anthropic_thinking_blocks`
        保留）；否则原样返回（含 _ts/_turn_id 等，供前端展示与调试钻取）。

        for_ui=True 时（仅用于会话列表展示）做瘦身：剥 `_anthropic_thinking_blocks`、
        把思考正文换成字数、工具结果换成一行预览——大会话从几百 KB 降到几十 KB，完整内容
        前端展开时按 `_msg_id` 懒取。与 for_engine 互斥（for_engine 优先）。

        expand_images=True 时把 content 里的 `image_ref` 引用块读盘展开成规范
        `image_url` base64 块（喂模型用）；为 False 保持引用态（前端据 img_id 拼 serve URL）。

        inject_question_time=True 时（喂模型用）按每条 user 消息的冻结 `_ts` 隐藏注入「提问时刻」
        到消息尾（不入库、不在 UI 显示）。历史轮时间与首次发送一致 → history 跨轮命中缓存
        （当前时间已从块B 移出，否则块B 每请求变会毒化其后整段缓存）。须在剥 `_ts` 前做。
        """
        path = self._messages_path(session_id)
        if not path.is_file():
            return []
        out: list[dict] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if inject_question_time and msg.get("role") == "user" and msg.get("_ts"):
                msg = _append_question_time(msg)
            if for_engine:
                msg = {
                    k: v
                    for k, v in msg.items()
                    if k not in self._ENGINE_STRIP_KEYS and not k.startswith("_ui")
                }
            elif for_ui:
                msg = self._trim_for_ui(msg)
            if expand_images and isinstance(msg.get("content"), list):
                msg = {**msg, "content": self._expand_image_refs(session_id, msg["content"])}
            out.append(msg)
        return out

    def get_message(self, session_id: str, msg_id: str) -> dict | None:
        """按 `_msg_id` 取**单条完整消息**（含完整 reasoning_content / 工具结果原文）。

        供前端展开思考块时懒取全文——会话列表走 `load_messages(for_ui=True)` 已瘦身，
        这里按需补回单条原文。`_anthropic_thinking_blocks` 不下发（UI 不用）。
        """
        path = self._messages_path(session_id)
        if not path.is_file():
            return None
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("_msg_id") == msg_id:
                msg.pop("_anthropic_thinking_blocks", None)
                return msg
        return None

    # ---------- 回合调试包 ----------
    def append_turn(self, session_id: str, turn: dict) -> None:
        """落盘一个回合的调试包到 turns/<turn_id>.json，并累加会话级 token 总计。"""
        turn_id = turn.get("turn_id")
        if not turn_id:
            return
        self._turns_dir(session_id).mkdir(parents=True, exist_ok=True)
        self._turn_path(session_id, turn_id).write_text(
            json.dumps(turn, ensure_ascii=False, default=str, indent=2), encoding="utf-8"
        )
        usage = turn.get("usage_total") or {}
        cost = turn.get("cost") or {}
        meta = self.get_meta(session_id)
        if meta:
            meta.total_prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
            meta.total_completion_tokens += int(usage.get("completion_tokens", 0) or 0)
            meta.total_tokens += int(usage.get("total_tokens", 0) or 0)
            meta.total_cache_read += int(usage.get("cache_read", 0) or 0)
            meta.total_cost_usd = round(meta.total_cost_usd + float(cost.get("usd", 0) or 0), 6)
            meta.total_cost_rmb = round(meta.total_cost_rmb + float(cost.get("rmb", 0) or 0), 4)
            meta.updated_at = _now_iso()
            self._write_meta(meta)
            self._rewrite_index()

    def accumulate_usage(self, session_id: str, usage: dict, cost: dict) -> None:
        """把一次 LLM 调用的 usage/cost 累加进 SessionMeta.total_*（不写 turn 文件）。

        供「不产生回合」的辅助调用计入会话账单（如交接摘要生成）；累加口径与 append_turn 一致。
        """
        meta = self.get_meta(session_id)
        if not meta:
            return
        usage = usage or {}
        cost = cost or {}
        meta.total_prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
        meta.total_completion_tokens += int(usage.get("completion_tokens", 0) or 0)
        meta.total_tokens += int(usage.get("total_tokens", 0) or 0)
        meta.total_cache_read += int(usage.get("cache_read", 0) or 0)
        meta.total_cost_usd = round(meta.total_cost_usd + float(cost.get("usd", 0) or 0), 6)
        meta.total_cost_rmb = round(meta.total_cost_rmb + float(cost.get("rmb", 0) or 0), 4)
        meta.updated_at = _now_iso()
        self._write_meta(meta)
        self._rewrite_index()

    def get_turn(self, session_id: str, turn_id: str) -> dict | None:
        path = self._turn_path(session_id, turn_id)
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    # ---------- 索引 ----------
    def _index_line(self, meta: SessionMeta) -> str:
        return json.dumps(meta.model_dump(), ensure_ascii=False) + "\n"

    def _append_index(self, meta: SessionMeta) -> None:
        with self._index_path.open("a", encoding="utf-8") as f:
            f.write(self._index_line(meta))

    def _rewrite_index(self) -> None:
        metas = self.list_sessions()
        with self._index_path.open("w", encoding="utf-8") as f:
            for m in metas:
                f.write(self._index_line(m))
