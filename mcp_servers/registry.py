"""Registry of MCP servers mounted in the voice process."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from mcp_servers.caller_history_descriptions import (
    GET_CALL_TRANSCRIPT_TOOL,
    GET_CALLER_HISTORY_TOOL,
    SEARCH_CALLS_TOOL,
)
from mcp_servers.caller_history_handlers import (
    get_call_transcript,
    get_caller_history,
    search_calls,
)


ToolHandler = Callable[..., Any]


@dataclass(frozen=True)
class ToolSpec:
    server: str
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler


@dataclass(frozen=True)
class McpServerSpec:
    name: str
    mount_path: str
    tools: tuple[ToolSpec, ...]


def caller_history_tools() -> tuple[ToolSpec, ...]:
    return (
        ToolSpec(
            server="caller-history",
            name="get_caller_history",
            description=GET_CALLER_HISTORY_TOOL,
            parameters={"type": "object", "properties": {}},
            handler=lambda: get_caller_history(),
        ),
        ToolSpec(
            server="caller-history",
            name="get_call_transcript",
            description=GET_CALL_TRANSCRIPT_TOOL,
            parameters={
                "type": "object",
                "properties": {
                    "history_call_id": {
                        "type": "string",
                        "description": (
                            "call_id from aianswer://caller/calls or search_calls "
                            "results"
                        ),
                    }
                },
                "required": ["history_call_id"],
            },
            handler=get_call_transcript,
        ),
        ToolSpec(
            server="caller-history",
            name="search_calls",
            description=SEARCH_CALLS_TOOL,
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search text"},
                },
                "required": ["query"],
            },
            handler=search_calls,
        ),
    )


def registered_servers() -> tuple[McpServerSpec, ...]:
    return (
        McpServerSpec(
            name="caller-history",
            mount_path="/mcp/caller-history",
            tools=caller_history_tools(),
        ),
    )


def all_tool_specs() -> tuple[ToolSpec, ...]:
    specs: list[ToolSpec] = []
    for server in registered_servers():
        specs.extend(server.tools)
    return tuple(specs)
