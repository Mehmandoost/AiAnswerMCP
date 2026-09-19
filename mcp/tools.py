"""Tool registry for OpenAI-style tools and server-pushed event tools."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from llm.base import ChatMessage

INSTRUCTION_EVENT_TOOL_NAME = "instruction"


def instruction_event_messages(
    notes: list[str],
    generation_id: int | None,
) -> list[ChatMessage]:
    """Build synthetic assistant tool_calls + tool results for operator inject notes."""
    messages: list[ChatMessage] = []
    gen = generation_id if generation_id is not None else 0
    for i, note in enumerate(notes):
        call_id = f"call_instruction_{gen}_{i}"
        messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": INSTRUCTION_EVENT_TOOL_NAME,
                            "arguments": "{}",
                        },
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call_id,
                "content": note,
            }
        )
    return messages


@dataclass
class ToolRegistry:
    """Callable tools for the LLM plus event tools the server pushes (not in openai_tools)."""

    tools: list[dict[str, Any]] = field(default_factory=list)
    event_tools: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.event_tools:
            self.event_tools = [
                {
                    "type": "function",
                    "function": {
                        "name": INSTRUCTION_EVENT_TOOL_NAME,
                        "description": (
                            "Mid-call operator instruction or context (server-pushed event; "
                            "not invoked by the model)."
                        ),
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ]

    def openai_tools(self) -> list[dict[str, Any]]:
        return list(self.tools)
