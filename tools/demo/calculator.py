"""demo 工具：安全算术计算器（纯计算，无 I/O）。"""
from __future__ import annotations

import ast
import operator as op

from .._common import fail, ok
from ..registry import register_tool

# 仅允许的二元/一元运算（防 eval 任意代码执行）。
_BINOPS = {
    ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
    ast.FloorDiv: op.floordiv, ast.Mod: op.mod, ast.Pow: op.pow,
}
_UNARYOPS = {ast.UAdd: op.pos, ast.USub: op.neg}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"不支持的常量: {node.value!r}")
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        return _BINOPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARYOPS:
        return _UNARYOPS[type(node.op)](_eval(node.operand))
    raise ValueError(f"不支持的表达式节点: {type(node).__name__}")


@register_tool(
    name="calculator",
    description="计算一个算术表达式（支持 + - * / // % ** 与括号），返回数值结果。纯计算，不联网。",
    parameters={
        "type": "object",
        "properties": {
            "expression": {"type": "string", "description": "算术表达式，如 (12+3)*4/2"},
        },
        "required": ["expression"],
    },
)
async def calculator(expression: str) -> dict:
    # 纯计算无阻塞 I/O，直接同步求值（不需 to_thread）。
    try:
        tree = ast.parse(expression, mode="eval")
        value = _eval(tree)
        return ok({"expression": expression, "result": value}, source="calculator")
    except Exception as e:  # noqa: BLE001
        return fail(f"calculator: {e}")
