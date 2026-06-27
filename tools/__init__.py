"""工具包：import 即触发各模块的 @register_tool 注册。

加新工具：在 tools/ 或 tools/demo/ 写 tools/<name>.py（含 @register_tool；外部 SDK 走
asyncio.to_thread），然后在此 import 一行；CLI 的 --tools / chat_engine.DEFAULT_TOOL_NAMES
里加上工具名即可被模型调用。详见 CLAUDE.md「加 tool」清单。
"""
from __future__ import annotations

# 基建工具（领域无关）
from . import memory as _memory  # noqa: F401  save_memory / search_memory
from . import skills as _skills  # noqa: F401  list_skills / read_skill

# demo 工具（通用示例，可删/替换为业务工具）
from .demo import calculator as _calculator  # noqa: F401
from .demo import http_fetch as _http_fetch  # noqa: F401
from .demo import read_file as _read_file  # noqa: F401
