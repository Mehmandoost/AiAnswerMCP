"""LLM client base class."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any, NotRequired, TypedDict


class ToolCallFunction(TypedDict):
    name: str
    arguments: str


class ToolCall(TypedDict):
    id: str
    type: str
    function: ToolCallFunction


class ChatMessage(TypedDict):
    role: str
    content: NotRequired[str | None]
    tool_calls: NotRequired[list[ToolCall]]
    tool_call_id: NotRequired[str]
    name: NotRequired[str]


class LlmClient(ABC):
    """Streams assistant text from a chat completion."""

    exposes_skills_as_functions: bool = False

    @abstractmethod
    def stream(
        self,
        messages: list[ChatMessage],
        cancel: threading.Event,
    ) -> Iterator[str]:
        """Yield assistant text chunks until completion or cancel."""

    def complete_turn(
        self,
        messages: list[ChatMessage],
        cancel: threading.Event,
        *,
        tools: list[dict[str, Any]] | None = None,
    ):
        """Return assistant content and optional tool calls (default: no tools)."""
        from llm.turn import LlmTurnResult

        _ = tools
        if cancel.is_set():
            return LlmTurnResult()
        parts: list[str] = []
        for chunk in self.stream(messages, cancel):
            parts.append(chunk)
        return LlmTurnResult(content="".join(parts).strip())

    def usage(self) -> dict[str, object]:
        """Return this call's LLM usage: provider, model, usage."""
        return {"provider": "", "model": "", "usage": {}}
