"""LLM client base class."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import NotRequired, TypedDict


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

    @abstractmethod
    def stream(
        self,
        messages: list[ChatMessage],
        cancel: threading.Event,
    ) -> Iterator[str]:
        """Yield assistant text chunks until completion or cancel."""

    def usage(self) -> dict[str, object]:
        """Return this call's LLM usage: provider, model, usage."""
        return {"provider": "", "model": "", "usage": {}}
