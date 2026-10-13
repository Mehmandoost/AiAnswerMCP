"""Non-streaming LLM turns for tool calling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from llm.base import ChatMessage, ToolCall


@dataclass
class LlmTurnResult:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)
