#!/usr/bin/env python3
"""agent-core CLI：终端多轮对话内核。

复刻 WebUI 后端的回合编排到终端：load_config → set_global_ctx → key 池 acquire →
build_llm_client → 组装双块 system → load 历史 → stream_turn → 逐事件流式渲染 →
ChatStore 落盘 → footer 打 token/花费。支持多轮、工具调用、运行时 skill、长期记忆、
provider/模型切换、会话续接。

用法：
  python cli.py                         # 新会话，默认 env/provider/model
  python cli.py --env dev --thinking medium
  python cli.py --resume <session_id>   # 续接历史会话（缓存 pin 命中）
  python cli.py --list                  # 列出所有会话
会话内 slash：/model /provider /thinking /new /sessions /summary /exit
Ctrl-C 中断在途回合，Ctrl-D 或 /exit 退出。
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import os
import sys
from datetime import datetime
from typing import Any, Optional

from config.schemas import load_config, load_providers
from llm import build_llm_client, key_pool
from memory.memory_store import MemoryStore
from orchestrator.chat import chat_engine
from orchestrator.chat.store import ChatStore
from orchestrator.chat.title import summarize_title
from prompt.assembly import build_system_dynamic, build_system_prefix, format_question_time_hint
from tools.registry import set_global_ctx

import tools  # noqa: F401 — import 即触发 @register_tool 注册

logger = logging.getLogger("agentcore.cli")

# ----- ANSI（非 tty 自动关闭）-----
_COLOR = sys.stdout.isatty()


def _c(code: str, s: str) -> str:
    return f"\033[{code}m{s}\033[0m" if _COLOR else s


DIM = lambda s: _c("2", s)        # noqa: E731
CYAN = lambda s: _c("36", s)      # noqa: E731
GREEN = lambda s: _c("32", s)     # noqa: E731
RED = lambda s: _c("31", s)       # noqa: E731
YELLOW = lambda s: _c("33", s)    # noqa: E731


# ===========================================================================
# post-turn 扩展钩子（采信闸 / 离线评测的挂载点；v1 默认 no-op）
# bundle 即 stream_turn 落盘的回合调试包（system/context/tool_calls/usage/cost/...）。
# 业务可在此对模型输出做可信度标记、记录评测样本等——**不拦截**已展示的输出。
# ===========================================================================
def on_turn_complete(bundle: dict) -> None:
    pass


class ChatCLI:
    def __init__(self, ctx: Any, *, provider: str, model: str, thinking: str,
                 session_id: str, tool_names: list[str]) -> None:
        self.ctx = ctx
        self.store = ChatStore()
        self.mem = MemoryStore()
        self.provider = provider
        self.model = model
        self.thinking = thinking
        self.session_id = session_id
        self.tool_names = tool_names
        self.cache_ttl = "1h" if ctx.app.cache.conversation_cache_1h else None

    # ---------- 一个回合 ----------
    async def run_turn(self, text: str) -> None:
        now = datetime.now()
        meta = self.store.get_meta(self.session_id)
        first_turn = (meta.message_count == 0) if meta else False

        # 长期记忆三层注入（失败降级空）
        try:
            l0, l1, _cnt = await asyncio.to_thread(self.mem.tiered_injection, "")
        except Exception as e:  # noqa: BLE001
            logger.debug("记忆注入失败，降级空: %s", e)
            l0, l1 = [], []

        system_prefix = build_system_prefix(self.ctx.user_profile)
        system_dynamic = build_system_dynamic(now=now, l0_lines=l0, l1_lines=l1)

        history = self.store.load_messages(
            self.session_id, for_engine=True, expand_images=True, inject_question_time=True,
        )
        # 当前轮：喂模型态附「提问时刻」hint（落盘态保持干净，重载时按 _ts 再注入，跨轮字节对齐）
        hint = format_question_time_hint(now)
        engine_content = f"{text}\n\n{hint}"

        # 按会话粘同一把 key（Anthropic 缓存桶按 key 隔离；续接/分叉继承 pin 保命中）
        pin = (meta.cache_pin_key if meta and meta.cache_pin_key else self.session_id)
        try:
            lease = key_pool.acquire(self.provider, pin_key=pin)
        except (key_pool.KeyPoolExhausted, key_pool.KeyPoolConfigError) as e:
            print(RED(f"Key 池不可用：{e}"), file=sys.stderr)
            return

        try:
            llm = build_llm_client(self.ctx, key_override=lease.key, provider=self.provider)

            def _persist(m: dict) -> None:
                self.store.append_message(self.session_id, m)

            def _persist_turn(b: dict) -> None:
                self.store.append_turn(self.session_id, b)
                try:
                    on_turn_complete(b)
                except Exception as e:  # noqa: BLE001 — 钩子异常不影响对话
                    logger.warning("on_turn_complete 钩子异常: %s", e)

            await self._render_stream(chat_engine.stream_turn(
                llm,
                model=self.model,
                system_prefix=system_prefix,
                system_dynamic=system_dynamic,
                history=history,
                user_text=text,
                user_content=engine_content,
                persist_user_content=text,
                tool_names=self.tool_names,
                thinking_config=self.ctx.app.models.thinking,
                thinking=self.thinking,
                temperature=self.ctx.app.temperature,
                max_iterations=self.ctx.app.max_iterations,
                persist=_persist,
                persist_turn=_persist_turn,
                cache_ttl=self.cache_ttl,
            ))
        finally:
            lease.release()

        # 首轮后自动总结标题（best-effort，不计费）
        if first_turn:
            with contextlib.suppress(Exception):
                title = await summarize_title(self.ctx, text, "")
                if title:
                    self.store.update_meta(self.session_id, title=title)

    async def _render_stream(self, stream) -> None:
        """逐事件渲染到终端。mode 跟踪当前流（reasoning/answer）以正确换行。"""
        mode: Optional[str] = None

        def _switch(new: str) -> None:
            nonlocal mode
            if mode != new:
                if mode is not None:
                    sys.stdout.write("\n")
                if new == "reasoning":
                    sys.stdout.write(DIM("🤔 "))
                elif new == "answer":
                    sys.stdout.write(GREEN("🤖 "))
                mode = new

        async for ev in stream:
            t = ev.get("type")
            if t == "token":
                _switch("answer")
                sys.stdout.write(ev["text"])
                sys.stdout.flush()
            elif t == "reasoning":
                _switch("reasoning")
                sys.stdout.write(DIM(ev["text"]))
                sys.stdout.flush()
            elif t == "tool_call":
                if mode is not None:
                    sys.stdout.write("\n")
                    mode = None
                args = ev.get("args") or {}
                preview = ", ".join(f"{k}={v}" for k, v in args.items())[:120]
                print(CYAN(f"⚙ {ev['name']}({preview})"))
            elif t == "tool_result":
                ok = ev.get("ok")
                mark = GREEN("✓") if ok else RED("✗")
                print(f"  {mark} {ev['name']}: {DIM(ev.get('preview', ''))}")
            elif t == "done":
                if mode is not None:
                    sys.stdout.write("\n")
                    mode = None
            elif t == "usage":
                u = ev.get("usage") or {}
                cost = ev.get("cost") or {}
                footer = (
                    f"tokens: in={u.get('prompt_tokens', 0)} out={u.get('completion_tokens', 0)} "
                    f"cache_read={u.get('cache_read', 0)} cache_write={u.get('cache_write', 0)} | "
                    f"${cost.get('usd', 0):.4f} / ¥{cost.get('rmb', 0):.3f} | {ev.get('model', '')}"
                )
                print(DIM(footer))
            elif t == "error":
                print(RED(f"\n[error] {ev.get('message')}"), file=sys.stderr)


# ===========================================================================
# 会话引导 / slash / REPL
# ===========================================================================
def _default_model(ctx: Any, provider: str) -> str:
    """该 provider 的默认模型：优先用 fast 档（若它属于该 provider 的 models），否则取 models[0]。"""
    try:
        entry = load_providers().providers.get(provider)
        models = entry.models if entry else []
    except Exception:  # noqa: BLE001
        models = []
    heavy = ctx.app.models.heavy
    if heavy in models:
        return heavy
    return models[0] if models else heavy


def _print_sessions(store: ChatStore) -> None:
    sessions = store.list_sessions()
    if not sessions:
        print("（暂无会话）")
        return
    for m in sessions:
        print(
            f"  {m.id}  | {m.updated_at} | {m.title or '-'} | "
            f"{m.total_tokens} tok | ${m.total_cost_usd:.4f}"
        )


async def repl(cli: ChatCLI) -> None:
    print(DIM(
        f"agent-core | env={cli.ctx.env} provider={cli.provider} model={cli.model} "
        f"thinking={cli.thinking} | session={cli.session_id}"
    ))
    print(DIM("slash: /model /provider /thinking /new /sessions /summary /exit；Ctrl-C 中断本轮，Ctrl-D 退出"))
    while True:
        try:
            text = await asyncio.to_thread(input, CYAN("\n› "))
        except (EOFError, KeyboardInterrupt):
            print()
            break
        text = text.strip()
        if not text:
            continue
        if text.startswith("/"):
            if await _handle_slash(cli, text):
                break
            continue

        task = asyncio.create_task(cli.run_turn(text))
        try:
            await task
        except KeyboardInterrupt:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
            print(YELLOW("\n⟲ 已中断本轮"))


async def _handle_slash(cli: ChatCLI, text: str) -> bool:
    """处理 slash 命令。返回 True 表示退出 REPL。"""
    parts = text.split(maxsplit=1)
    cmd = parts[0]
    arg = parts[1].strip() if len(parts) > 1 else ""
    if cmd in ("/exit", "/quit", "/q"):
        return True
    if cmd == "/sessions":
        _print_sessions(cli.store)
    elif cmd == "/new":
        meta = cli.store.create_session(
            env=cli.ctx.env, provider=cli.provider, model=cli.model, thinking=cli.thinking,
        )
        cli.session_id = meta.id
        print(DIM(f"新会话：{meta.id}"))
    elif cmd == "/model":
        if arg:
            cli.model = arg
            cli.store.update_meta(cli.session_id, model=arg)
        print(DIM(f"model = {cli.model}"))
    elif cmd == "/provider":
        if arg:
            cli.provider = arg
            cli.store.update_meta(cli.session_id, provider=arg)
        print(DIM(f"provider = {cli.provider}"))
    elif cmd == "/thinking":
        if arg in ("off", "low", "medium", "high"):
            cli.thinking = arg
            cli.store.update_meta(cli.session_id, thinking=arg)
        print(DIM(f"thinking = {cli.thinking}"))
    elif cmd == "/summary":
        from orchestrator.chat.summary import stream_session_summary
        async for ev in stream_session_summary(
            cli.ctx, session_id=cli.session_id, store=cli.store,
            provider=cli.provider, model=cli.model,
        ):
            if ev.get("type") == "token":
                sys.stdout.write(ev["text"])
                sys.stdout.flush()
            elif ev.get("type") == "error":
                print(RED(f"\n{ev.get('message')}"), file=sys.stderr)
        print()
    else:
        print(DIM(f"未知命令：{cmd}"))
    return False


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="agent-core 终端多轮对话内核")
    p.add_argument("--env", default=os.getenv("AGENTCORE_ENV", "dev"), help="环境名（config/settings.<env>.yaml）")
    p.add_argument("--provider", default=None, help="LLM provider（默认取 settings.provider）")
    p.add_argument("--model", default=None, help="模型 id（默认取该 provider 的默认模型）")
    p.add_argument("--thinking", default="off", choices=["off", "low", "medium", "high"])
    p.add_argument("--resume", default=None, metavar="SESSION_ID", help="续接已有会话")
    p.add_argument("--list", action="store_true", help="列出所有会话后退出")
    p.add_argument("--tools", default=None, help="逗号分隔的工具名白名单（默认用内置 DEFAULT_TOOL_NAMES）")
    return p


async def _amain(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    ctx = load_config(env=args.env)
    set_global_ctx(ctx)

    store = ChatStore()
    if args.list:
        _print_sessions(store)
        return 0

    provider = args.provider or ctx.app.provider
    model = args.model or _default_model(ctx, provider)
    thinking = args.thinking

    if args.resume:
        meta = store.get_meta(args.resume)
        if meta is None:
            print(RED(f"找不到会话：{args.resume}"), file=sys.stderr)
            return 2
        session_id = meta.id
        provider = args.provider or meta.provider or provider
        model = args.model or meta.model or model
        thinking = meta.thinking or thinking
    else:
        meta = store.create_session(env=ctx.env, provider=provider, model=model, thinking=thinking)
        session_id = meta.id

    wanted = [t.strip() for t in args.tools.split(",")] if args.tools else None
    tool_names = chat_engine.resolve_tool_names(wanted)

    cli = ChatCLI(
        ctx, provider=provider, model=model, thinking=thinking,
        session_id=session_id, tool_names=tool_names,
    )
    await repl(cli)
    return 0


def main() -> None:
    args = _build_arg_parser().parse_args()
    try:
        rc = asyncio.run(_amain(args))
    except KeyboardInterrupt:
        rc = 130
    sys.exit(rc)


if __name__ == "__main__":
    main()
