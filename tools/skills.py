"""运行时领域知识（skill）按需读取工具（2 个）。

让 LLM 在需要领域规则细节时自取,避免把所有规则都常驻塞进 system prompt:
- list_skills   列出可读 skill(name + 描述)
- read_skill    读取某个 skill 的正文(剥除 frontmatter)

知识 = 仓库 `.claude/skills/` 里 frontmatter 标 `runtime: true` 的技能(与 dev-time 技能同目录、
靠 runtime 标记区分受众;`.claude/skills/` 是 git 跟踪、随仓部署到生产的)。
dev-only 技能不暴露给运行时 LLM。纯本地文件读取,仍用 asyncio.to_thread 包。
"""
from __future__ import annotations

import asyncio
import re
from pathlib import Path

import yaml

from ._common import fail, ok
from .registry import register_tool

_SKILLS_DIR = Path(__file__).resolve().parents[1] / ".claude" / "skills"
_SLUG_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _split_frontmatter(text: str) -> tuple[dict, str]:
    """解析 SKILL.md 顶部 `---...---` frontmatter → (字段 dict, 正文)。

    用 yaml.safe_load 解析(pyyaml 本就是依赖),兼容多行/列表/转义等标准 YAML,
    与全仓 frontmatter 读法一致。无 frontmatter 或解析失败时返回 ({}, 原文)。
    """
    if not text.startswith("---"):
        return {}, text
    lines = text.splitlines()
    end = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end = i
            break
    if end is None:
        return {}, text
    try:
        meta = yaml.safe_load("\n".join(lines[1:end])) or {}
        if not isinstance(meta, dict):
            meta = {}
    except yaml.YAMLError:
        meta = {}
    body = "\n".join(lines[end + 1:]).lstrip("\n")
    return meta, body


def _is_runtime(meta: dict[str, str]) -> bool:
    return str(meta.get("runtime", "")).strip().lower() in ("true", "yes", "1")


def _skill_path(slug: str) -> Path:
    return _SKILLS_DIR / slug / "SKILL.md"


def _sync_list() -> dict:
    if not _SKILLS_DIR.is_dir():
        return {"skills": []}
    skills = []
    for d in sorted(_SKILLS_DIR.iterdir()):
        md = d / "SKILL.md"
        if not md.is_file():
            continue
        try:
            meta, _ = _split_frontmatter(md.read_text(encoding="utf-8"))
        except OSError:
            continue
        if not _is_runtime(meta):
            continue  # 只暴露标了 runtime:true 的技能,dev-only 不给交易 LLM
        skills.append({
            "name": meta.get("name") or d.name,
            "description": meta.get("description", ""),
        })
    return {"skills": skills}


def runtime_skill_catalog_lines() -> list[str]:
    """runtime skill 目录：每行 `- name：description`，注入系统提示让模型「知道有哪些 skill、何时该读」。

    复用 `_sync_list()`（已 sorted、字节稳定）。读盘解析 frontmatter，调用方应缓存（见 prompt.assembly）。
    """
    return [
        f"- {s['name']}：{s['description']}"
        for s in _sync_list()["skills"]
        if s.get("name")
    ]


def _sync_read(name: str) -> dict:
    slug = (name or "").strip()
    if not slug or not _SLUG_RE.match(slug):
        return fail(f"非法 skill 名:{name!r}(仅允许字母/数字/下划线/连字符)")
    path = _skill_path(slug)
    if not path.is_file():
        # 仅列子目录名拼提示，避免重读+解析全部 SKILL.md
        avail = ", ".join(sorted(
            d.name for d in _SKILLS_DIR.iterdir() if (d / "SKILL.md").is_file()
        )) if _SKILLS_DIR.is_dir() else ""
        return fail(f"未找到 skill '{slug}'。可用(含 dev-only，runtime 子集用 list_skills 查):{avail or '(无)'}")
    try:
        meta, body = _split_frontmatter(path.read_text(encoding="utf-8"))
    except OSError as e:
        return fail(f"read_skill: 读取失败 {e}")
    if not _is_runtime(meta):
        return fail(f"skill '{slug}' 非 runtime 技能(dev-time 专用),不对运行时助手开放")
    return ok({"name": slug, "content": body}, source="skills")


@register_tool(
    name="list_skills",
    description=(
        "列出可按需读取的领域知识(skill)清单:每项含 name / 描述。"
        "需要某领域规则细节时,先用本工具看有哪些,再用 read_skill 读全文。"
    ),
    parameters={"type": "object", "properties": {}},
)
async def list_skills() -> dict:
    try:
        data = await asyncio.to_thread(_sync_list)
        return ok(data, source="skills")
    except Exception as e:
        return fail(f"list_skills: {e}")


@register_tool(
    name="read_skill",
    description=(
        "读取某个领域知识(skill)的正文。name 取自 list_skills 返回的 name。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "skill 名(list_skills 里的 name)"},
        },
        "required": ["name"],
    },
)
async def read_skill(name: str) -> dict:
    return await asyncio.to_thread(_sync_read, name)
