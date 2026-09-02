"""Tool registry stub for future MCP tool integration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolRegistry:
    """Placeholder for OpenAI-style tools the LLM may call later."""

    tools: list[dict[str, Any]] = field(default_factory=list)

    def openai_tools(self) -> list[dict[str, Any]]:
        return list(self.tools)
