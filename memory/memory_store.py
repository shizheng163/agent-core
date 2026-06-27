"""长期记忆库存储（文件式 JSON，持久跨天，无数据库）。

对齐仓库既有 record 约定（chat_sessions / agent_results_v2 / evals_v2）：
    memory_bank/records/<id>.json      单条记忆（Pydantic MemoryRecord）
    memory_bank/state/<session_id>.json  每会话「上次聚合」标记（增量聚合用）

六个维度（dimension）：global（用户全局画像）/ stock（个股）/ sector（板块）/ tactic（操作方法）/
calibration（AI 对用户的理解偏差，**读**——注入回去改善行为）/ error（AI 客观错误，**默认写不读**——
title 写一行 lesson、content 写完整 case 给人调提示词；仅 pinned 的 error 才把 lesson 露进 L1 索引）。
来源（source）：realtime（对话中 save_memory 落的候选）/ aggregation（聚合归纳）/ manual（前端手填）。
状态（status）：candidate（待确认）/ confirmed（已确认，可注入对话）。

注入分三层（按需展开，避免上下文膨胀）：
- L0 常驻（~500字预算）：pinned∩confirmed∩{global,tactic,calibration}，渲染「标题：正文」，每轮必带。
- L1 索引（~200字预算）：其余 confirmed 的极短目录行 + pinned error 的 lesson 一行；模型据此决定是否 search。
- L2 详情：search_memory 按需读全文（含 error 完整 case），同 read_skill 机制。

stock 主键统一用 **6 位代码**（与 meta.stock_code / portfolio.code 全系统口径一致）：
写入/查询两侧都过 normalize_subject 剖掉 .SZ/.SH/.BJ 后缀，避免「002475 vs 002475.SZ」割裂。
读端扫 records/ 目录为真相源（单用户低量级，O(n) 全扫可接受，不再维护没人读的索引）。
所有写盘走 .tmp→replace 原子替换。
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Iterable

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[1]

# 记忆维度（dimension，通用六类）：
#   global=用户全局画像/偏好 / entity=某个具体主体（人/项目/服务/对象，subject 填其标识）/
#   topic=某个领域/话题（subject 填话题名）/ tactic=可复用的操作方法 /
#   calibration=AI 对用户的理解偏差（被用户指出误解时存，注入回去改善行为）/
#   error=AI 犯的客观错（默认写不读；title 写一行 lesson、content 写完整 case，仅 pinned 露进 L1）。
DIMENSIONS = ("global", "entity", "topic", "tactic", "calibration", "error")
SOURCES = ("realtime", "aggregation", "manual")
STATUSES = ("candidate", "confirmed")
# 记忆子类型 kind（受控枚举，决定注入/清理行为；主题多样性靠 tags 自由打）：
#   rule=长期纪律/规律（可进 L0/L1 注入、不过期）；news=有时效消息/事件（不注入、可过期）；
#   info=弱时效背景信息（不注入、清理较宽）。news/info 靠 search_memory 按需拉。
KINDS = ("rule", "news", "info")

# L0 常驻注入维度：只放「对用户的理解」类（含 calibration 校准），不放 error/entity/topic。
_L0_DIMENSIONS = ("global", "tactic", "calibration")
# 三层注入字数预算（代码常量，MVP 不进 settings；按行累加，超预算截断并提示 search）。
L0_BUDGET = 500
L1_BUDGET = 200


def normalize_subject(subject: str) -> str:
    """归一化记忆主键：去首尾空白后原样返回（通用骨架不做领域特定改写）。

    写入与查询两侧都调，保证同主体记忆的注入与去重（按主键合并）口径一致。
    业务如需领域归一（如把带后缀的标识剖成统一形式），在此扩展即可。
    """
    return (subject or "").strip()


def normalize_kind(kind: str) -> str:
    """归一化记忆子类型：非法值回退 rule（受控枚举，写入两侧都调）。"""
    k = (kind or "").strip().lower()
    return k if k in KINDS else "rule"


def default_root() -> Path:
    return _REPO_ROOT / "memory_bank"


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


class MemoryRecord(BaseModel):
    """一条长期记忆。content 为 markdown 正文；subject 为该条所属主体。

    subject 语义按 dimension 区分：stock→ts_code（如 002475.SZ）；sector→板块名；
    tactic→操作方法名（可空）；global→空。subject_name 是人读名（个股名/板块名）。
    """

    id: str
    dimension: str = "global"
    subject: str = ""            # ts_code / 板块名 / 操作方法名；global 为空
    subject_name: str = ""       # 人读名（个股名等）
    title: str = ""
    content: str = ""            # markdown 正文
    tags: list[str] = Field(default_factory=list)
    source: str = "realtime"     # realtime / aggregation / manual
    status: str = "candidate"    # candidate / confirmed
    kind: str = "rule"           # rule（纪律规律）/ news（有时效消息）/ info（弱时效背景）
    as_of_date: str = ""         # 事件日期 YYYYMMDD（news/info 应填；≠ 录入时间 created_at）
    archived: bool = False       # 回收站：True → 不注入对话、前端仍可查/恢复
    pinned: bool = False         # True → 优先注入对话块B
    created_at: str = Field(default_factory=_now_iso)
    updated_at: str = Field(default_factory=_now_iso)
    last_seen_at: str = Field(default_factory=_now_iso)  # 最近一次被对话/聚合提及
    source_session_ids: list[str] = Field(default_factory=list)


def make_memory_id(dimension: str, *, now: datetime | None = None) -> str:
    """生成 memory_id：``<dimension>__<YYYYMMDD_HHMMSS>__<hex6>``。"""
    dim = dimension if dimension in DIMENSIONS else "global"
    ts = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    return f"{dim}__{ts}__{uuid.uuid4().hex[:6]}"


class MemoryStore:
    """文件式记忆库存储。单用户本机串行访问，未加锁。"""

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root else default_root()
        self._records_dir().mkdir(parents=True, exist_ok=True)
        self._state_dir().mkdir(parents=True, exist_ok=True)

    # ---------- 路径 ----------
    def _records_dir(self) -> Path:
        return self.root / "records"

    def _record_path(self, memory_id: str) -> Path:
        return self._records_dir() / f"{memory_id}.json"

    def _state_dir(self) -> Path:
        return self.root / "state"

    def _state_path(self, session_id: str) -> Path:
        return self._state_dir() / f"{session_id}.json"

    # ---------- 原子写 ----------
    @staticmethod
    def _atomic_write(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)

    def _scan_records(self) -> list[MemoryRecord]:
        out: list[MemoryRecord] = []
        for p in self._records_dir().glob("*.json"):
            try:
                out.append(MemoryRecord.model_validate_json(p.read_text(encoding="utf-8")))
            except Exception:  # noqa: BLE001 — 跳过坏文件，不影响整库
                logger.warning("记忆库：跳过无法解析的记录 %s", p.name, exc_info=True)
        return out

    # ---------- CRUD ----------
    def add(self, rec: MemoryRecord) -> MemoryRecord:
        """写入一条记忆（个股 subject 归一成 6 位，kind 非法回退 rule）。"""
        rec.subject = normalize_subject(rec.subject)
        rec.kind = normalize_kind(rec.kind)
        self._atomic_write(
            self._record_path(rec.id),
            rec.model_dump_json(indent=2),
        )
        logger.info("📝 记忆写入 %s（%s/%s, status=%s）",
                    rec.id, rec.dimension, rec.subject or "-", rec.status)
        return rec

    def get(self, memory_id: str) -> MemoryRecord | None:
        path = self._record_path(memory_id)
        if not path.exists():
            return None
        try:
            return MemoryRecord.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            logger.warning("记忆库：记录 %s 解析失败", memory_id, exc_info=True)
            return None

    def update(self, memory_id: str, patch: dict) -> MemoryRecord | None:
        """部分更新一条记忆（自动刷新 updated_at，个股 subject 归一）。"""
        rec = self.get(memory_id)
        if rec is None:
            return None
        data = rec.model_dump()
        for k, v in patch.items():
            if k in data and k not in ("id", "created_at"):
                data[k] = v
        data["subject"] = normalize_subject(data.get("subject", ""))
        data["kind"] = normalize_kind(data.get("kind", "rule"))
        data["updated_at"] = _now_iso()
        updated = MemoryRecord.model_validate(data)
        self._atomic_write(self._record_path(memory_id), updated.model_dump_json(indent=2))
        return updated

    def delete(self, memory_id: str) -> bool:
        path = self._record_path(memory_id)
        if not path.exists():
            return False
        path.unlink()
        logger.info("🗑️ 记忆删除 %s", memory_id)
        return True

    # ---------- 查询 ----------
    def list(
        self,
        *,
        dimension: str | None = None,
        subject: str | None = None,
        tags: Iterable[str] | None = None,
        status: str | None = None,
        kind: str | None = None,
        pinned: bool | None = None,
        archived: bool | None = None,
        limit: int | None = None,
    ) -> list[MemoryRecord]:
        """按条件过滤列出记忆（updated_at 倒序）。tags 为 AND 匹配。subject 自动归一。

        archived=None 时不按归档过滤（前端回收站需显式传 True/False）。
        """
        recs = self._scan_records()
        subj = normalize_subject(subject) if subject is not None else None
        tag_set = set(tags) if tags else None
        out = []
        for r in recs:
            if dimension is not None and r.dimension != dimension:
                continue
            if subj is not None and r.subject != subj:
                continue
            if status is not None and r.status != status:
                continue
            if kind is not None and r.kind != kind:
                continue
            if pinned is not None and r.pinned != pinned:
                continue
            if archived is not None and bool(r.archived) != archived:
                continue
            if tag_set is not None and not tag_set.issubset(set(r.tags)):
                continue
            out.append(r)
        out.sort(key=lambda r: r.updated_at, reverse=True)
        if limit is not None:
            out = out[:limit]
        return out

    def search(
        self,
        keyword: str = "",
        *,
        dimension: str | None = None,
        subject: str | None = None,
        status: str | None = None,
        tags: Iterable[str] | None = None,
        kind: str | None = None,
        archived: bool | None = None,
        limit: int = 20,
    ) -> list[MemoryRecord]:
        """关键词子串检索（命中 title/content/tags/subject_name，大小写不敏感）。tags 为 AND 过滤。

        所有结构化过滤（dimension/subject/status/tags/kind/archived）都先于关键词匹配施加，
        `limit` **最后**截断——避免「先截断再过滤」漏掉排在 limit 之后的命中项。
        """
        kw = (keyword or "").strip().lower()
        recs = self.list(
            dimension=dimension, subject=subject, status=status,
            tags=tags, kind=kind, archived=archived,
        )
        if not kw:
            return recs[:limit]
        out = []
        for r in recs:
            hay = " ".join([r.title, r.content, r.subject_name, " ".join(r.tags)]).lower()
            if kw in hay:
                out.append(r)
        return out[:limit]

    def find_by_subject(self, dimension: str, subject: str) -> list[MemoryRecord]:
        """同 (dimension, subject) 的已有记忆（聚合去重时找可合并目标；subject 自动归一）。"""
        return self.list(dimension=dimension, subject=subject)

    def curated_for_injection(self, limit: int = 8) -> list[MemoryRecord]:
        """对话块B 注入用的精选全局记忆：confirmed 的 global，pinned 优先，再按 updated_at。"""
        recs = self.list(dimension="global", status="confirmed")
        recs.sort(key=lambda r: (r.pinned, r.updated_at), reverse=True)
        return recs[:limit]

    def injection_context(
        self, subject: str = "", *, curated_limit: int = 8,
    ) -> tuple[list[MemoryRecord], int]:
        """块B 注入一次性取数：单次扫盘同时算「精选全局记忆」+「该主体记忆条数」。

        避免 curated_for_injection + find_by_subject 各跑一次全扫（热路径每回合 2×）。
        调用方应在 asyncio.to_thread 里调。返回 (精选全局记忆, 该主体记忆条数)。
        """
        recs = self._scan_records()
        subj = normalize_subject(subject)
        curated = [
            r for r in recs if r.dimension == "global" and r.status == "confirmed"
        ]
        curated.sort(key=lambda r: (r.pinned, r.updated_at), reverse=True)
        subject_count = (
            sum(1 for r in recs if r.dimension == "entity" and r.subject == subj)
            if subj else 0
        )
        return curated[:curated_limit], subject_count

    def tiered_injection(
        self, subject: str = "", *,
        l0_budget: int = L0_BUDGET, l1_budget: int = L1_BUDGET,
    ) -> tuple[list[str], list[str], int]:
        """块B 三层注入单扫取数：返回 (l0_lines, l1_lines, subject_count)。

        单次扫盘同时算三件套，避免热路径多次全扫；调用方应在 asyncio.to_thread 里调。

        L0（常驻，必读）：pinned∩confirmed∩{global,tactic,calibration}，渲染「标题：正文」，
          pinned 优先、再按 updated_at；按字数预算累加截断。
        L1（索引，按需 search）：其余 confirmed 的极短目录行 ``[维度·主体·tags] 标题``，
          外加 **pinned 的 error** 的 lesson 一行（标 ⚠避坑）。非 pinned 的 error 完全不出现。
          已进 L0 的不重复；按字数预算累加，超预算附「还有 N 条 search_memory 查」。
        **仅 kind=rule 进注入**：news/info（有时效消息/背景）不进 L0/L1，靠 search_memory 按需拉；
        archived（回收站）一律排除。
        subject_count：该主体（entity）已有记忆条数 > 0 时提示模型可 search_memory 拉细节。
        """
        recs = self._scan_records()
        subj = normalize_subject(subject)
        # 注入只看 rule、且排除归档；news/info 不进任何层（需要时模型自行 search_memory 拉）。
        confirmed = [
            r for r in recs
            if r.status == "confirmed" and r.kind == "rule" and not r.archived
        ]

        # ---- L0：核心维度的 pinned ----
        l0_recs = [
            r for r in confirmed
            if r.pinned and r.dimension in _L0_DIMENSIONS
        ]
        l0_recs.sort(key=lambda r: (r.pinned, r.updated_at), reverse=True)
        l0_ids: set[str] = set()
        l0_lines: list[str] = []
        used = 0
        for r in l0_recs:
            line = self._render_l0_line(r)
            if used + len(line) > l0_budget and l0_lines:
                break
            l0_lines.append(line)
            l0_ids.add(r.id)
            used += len(line)

        # ---- L1：其余 confirmed 目录 + pinned error 的 lesson ----
        l1_candidates = [
            r for r in confirmed
            if r.id not in l0_ids and (r.dimension != "error" or r.pinned)
        ]
        l1_candidates.sort(
            key=lambda r: (
                r.pinned,
                r.dimension in ("calibration", "error"),  # 校准/避坑优先
                r.updated_at,
            ),
            reverse=True,
        )
        l1_lines: list[str] = []
        used = 0
        overflow = 0
        for r in l1_candidates:
            line = self._render_l1_line(r)
            if used + len(line) > l1_budget and l1_lines:
                overflow += 1
                continue
            l1_lines.append(line)
            used += len(line)
        if overflow:
            l1_lines.append(f"…还有 {overflow} 条，需要时用 search_memory 查")
        # 时效消息（news/info）不进注入，靠模型按需拉——给一句固定提示。
        if l1_lines:
            l1_lines.append("（主体/话题的时效消息·背景未在上方列出，需要时用 search_memory 拉）")

        subject_count = (
            sum(1 for r in recs
                if r.dimension == "entity" and r.subject == subj and not r.archived)
            if subj else 0
        )
        return l0_lines, l1_lines, subject_count

    @staticmethod
    def _render_l0_line(r: MemoryRecord) -> str:
        body = (r.content or "").strip().replace("\n", " ")
        if len(body) > 80:
            body = body[:80] + "…"
        return f"{r.title}：{body}" if body else r.title

    @staticmethod
    def _render_l1_line(r: MemoryRecord) -> str:
        subj = r.subject_name or r.subject
        head_bits = [r.dimension]
        if subj:
            head_bits.append(subj)
        if r.tags:
            head_bits.append("/".join(r.tags[:3]))
        head = "·".join(head_bits)
        if r.dimension == "error":
            return f"⚠避坑 [{head}] {r.title}"
        return f"[{head}] {r.title}"

    # ---------- 聚合状态 ----------
    def get_state(self, session_id: str) -> dict:
        """读某会话「上次聚合」标记。

        {"last_ts": str, "last_msg_count": int, "last_meta_count": int}。无则空。
        - last_msg_count：上次已消费的**可加载消息数**（load_messages 长度，供增量切片 start_idx）。
        - last_meta_count：上次聚合时的 **meta.message_count**（供 scan 门控与 meta 同口径比较，
          避免 jsonl 有坏行时 load 长度 < message_count 导致每轮空转重扫，见 scan_sessions）。
        """
        path = self._state_path(session_id)
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return {}

    def set_state(
        self, session_id: str, *, last_ts: str, last_msg_count: int,
        last_meta_count: int = 0,
    ) -> None:
        self._atomic_write(
            self._state_path(session_id),
            json.dumps(
                {"last_ts": last_ts, "last_msg_count": last_msg_count,
                 "last_meta_count": last_meta_count},
                ensure_ascii=False, indent=2),
        )

    # ---------- 聚合成本台账（append-only JSONL） ----------
    def _agg_cost_path(self) -> Path:
        return self.root / "agg_costs.jsonl"

    def append_agg_cost(self, record: dict) -> None:
        """向 memory_bank/agg_costs.jsonl 追加一条聚合成本记录(自动补 ts)。

        调用点在 consolidate_session 的 consolidate_lock 持锁期内(按钮进程 + daemon 子进程都经此路)
        → 单行 append 天然串行、跨进程安全。单行 JSON 也短于 PIPE_BUF,普通 append 原子。
        """
        rec = {"ts": _now_iso(), **record}
        self.root.mkdir(parents=True, exist_ok=True)
        with self._agg_cost_path().open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def agg_cost_summary(self) -> dict:
        """汇总聚合成本台账：{runs, cost_usd, cost_rmb}。台账不存在/坏行 → 跳过,返回 0。"""
        path = self._agg_cost_path()
        runs = 0
        usd = 0.0
        rmb = 0.0
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:  # noqa: BLE001 — 坏行跳过
                    continue
                runs += 1
                usd += float(rec.get("usd", 0) or 0)
                rmb += float(rec.get("rmb", 0) or 0)
        return {"runs": runs, "cost_usd": round(usd, 6), "cost_rmb": round(rmb, 4)}

    # ---------- 聚合并发锁（跨进程） ----------
    def _consolidate_lock_path(self) -> Path:
        return self.root / ".consolidate.lock"

    @contextlib.contextmanager
    def consolidate_lock(self):
        """聚合独占锁（fcntl.flock 非阻塞）：串行化所有记忆聚合，跨进程生效。

        盘中助手「整理记忆」按钮（webui 后端进程）与后台扫描脚本（独立子进程）都会跑
        consolidate_session（读 state → LLM 抽取 → 合并写入 → 推进 state）。无锁时两者并发
        会对同一增量重复抽取、并发新建同标题记忆造成重复。本锁把整段串行化；聚合低频、
        每次仅持锁数秒（且按会话粒度获取/释放，扫描循环不会长期独占而饿死按钮）。

        yield True=抢到锁（调用方继续）；False=已被占（调用方应跳过本次、留待下次触发）。
        开锁文件失败 → 退化为直接 yield True（不阻断功能）。
        """
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self._consolidate_lock_path(), os.O_CREAT | os.O_RDWR, 0o644)
        except OSError:
            logger.warning("记忆聚合锁：开锁文件失败，退化为无锁", exc_info=True)
            yield True
            return
        acquired = False
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
            except OSError:
                acquired = False  # 已被另一进程/另一并发回合占用
            yield acquired
        finally:
            if acquired:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
            os.close(fd)


__all__ = [
    "MemoryRecord",
    "MemoryStore",
    "make_memory_id",
    "normalize_subject",
    "normalize_kind",
    "default_root",
    "DIMENSIONS",
    "SOURCES",
    "STATUSES",
    "KINDS",
    "L0_BUDGET",
    "L1_BUDGET",
]
