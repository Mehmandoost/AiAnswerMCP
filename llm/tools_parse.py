"""Parse OpenAI-style tool calls from chat completion responses."""

from __future__ import annotations

from typing import Any

from llm.base import ToolCall


def tool_calls_from_message(message: Any) -> list[ToolCall]:
    raw = getattr(message, "tool_calls", None) or []
    out: list[ToolCall] = []
    for item in raw:
        fn = getattr(item, "function", None)
        if fn is None:
            continue
        name = getattr(fn, "name", "") or ""
        arguments = getattr(fn, "arguments", "") or ""
        call_id = getattr(item, "id", "") or ""
        if not name or not call_id:
            continue
        out.append(
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        )
    return out
