"""统一工具返回辅助。"""
from __future__ import annotations

from datetime import datetime
from typing import Any


def ok(data: Any, *, source: str, data_date: str | None = None) -> dict:
    return {
        "data_date": data_date or datetime.now().strftime("%Y-%m-%d"),
        "source": source,
        "data": data,
    }


def fail(error: str) -> dict:
    return {"error": error, "fallback": True, "data": None}
