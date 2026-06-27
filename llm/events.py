"""LLMClient.stream() 的归一化流式事件。

两个适配器（anthropic / openai）各自的生成器孪生都 yield 这个统一事件类型，
让上层 ChatEngine 与 dialect 无关：只认 StreamEvent，不碰底层 SDK。

事件语义：
- text_delta       正文 token 增量（拼接即最终答案）
- reasoning_delta  思考/推理 token 增量（thinking_delta 或 OpenRouter reasoning 透传）
- tool_call_started 模型开始产出一个 tool_use（仅用于 UI 工具活动指示，name 可能为空）
- done             一轮 LLM 调用结束；response 携带与非流式 create() 同构的
                   SimpleNamespace（choices[0].message.{content,tool_calls,...}），
                   供 ChatEngine 解析 tool_calls 决定是否续 ReAct 循环。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class StreamEvent:
    type: str
    text: str = ""          # text_delta / reasoning_delta
    tool_name: str = ""     # tool_call_started
    response: Any = None     # done：组装好的 OpenAI-同构 SimpleNamespace

    @classmethod
    def text_delta(cls, text: str) -> "StreamEvent":
        return cls(type="text_delta", text=text)

    @classmethod
    def reasoning_delta(cls, text: str) -> "StreamEvent":
        return cls(type="reasoning_delta", text=text)

    @classmethod
    def tool_call_started(cls, name: str) -> "StreamEvent":
        return cls(type="tool_call_started", tool_name=name)

    @classmethod
    def done(cls, response: Any) -> "StreamEvent":
        return cls(type="done", response=response)
