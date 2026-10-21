"""In-process MCP tool hub (same handlers as the HTTP MCP servers)."""

from __future__ import annotations

import json
import logging
from typing import Any

from mcp_servers.caller_history_handlers import run_with_session
from mcp_servers.registry import ToolSpec, all_tool_specs
from mcp_servers.session import McpSession, SessionError

logger = logging.getLogger(__name__)


class CallMcpHub:
    def __init__(self, user_id: str, call_id: str) -> None:
        self._session = McpSession(user_id=user_id.strip(), call_id=call_id.strip())
        self._tools = {spec.name: spec for spec in all_tool_specs()}
        self._attached_openai_tools: dict[str, dict[str, Any]] = {}

    def attach_connection_tools(self, tools: list[dict[str, Any]]) -> None:
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            fn = tool.get("function")
            if not isinstance(fn, dict):
                continue
            name = str(fn.get("name") or "").strip()
            if not name or name in self._tools:
                continue
            if name in self._attached_openai_tools:
                continue
            self._attached_openai_tools[name] = tool

    def openai_tools(self, *, include_caller_history: bool = True) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        for spec in self._tools.values():
            if spec.name == "get_caller_history" and not include_caller_history:
                continue
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": spec.name,
                        "description": spec.description,
                        "parameters": spec.parameters,
                    },
                }
            )
        tools.extend(self._attached_openai_tools.values())
        return tools

    def call_tool(self, name: str, arguments: dict[str, Any] | None) -> str:
        if name in self._attached_openai_tools and name not in self._tools:
            return json.dumps(
                {
                    "error": "connection_tool_unavailable",
                    "name": name,
                    "detail": "Tool is registered but has no in-process handler.",
                }
            )
        spec = self._tools.get(name)
        if spec is None:
            return json.dumps({"error": "unknown_tool", "name": name})
        args = arguments or {}
        try:
            result = run_with_session(self._session, spec.handler, args)
        except SessionError as exc:
            return json.dumps({"error": exc.code, "detail": str(exc)})
        except TypeError as exc:
            logger.warning("Tool %s argument error: %s", name, exc)
            return json.dumps({"error": "invalid_arguments", "detail": str(exc)})
        return json.dumps(result, ensure_ascii=False, default=str)

    def fetch_caller_history_payload(self) -> dict[str, Any] | None:
        from internal_api import fetch_caller_history

        if not self._session.user_id.isdigit() or not self._session.call_id:
            return None
        return fetch_caller_history(self._session.user_id, self._session.call_id)

    def attached_resources(self) -> list[tuple[str, str]] | None:
        """Read the contact and calls resources once this caller is known.

        These two documents are what the voice model should use. The matching
        tool is hidden after they attach so the model does not fetch them again.
        """
        payload = self.fetch_caller_history_payload()
        if payload is None or not payload.get("caller_ready"):
            return None
        from mcp_servers.caller_history_handlers import (
            resource_caller_calls,
            resource_caller_contact,
            run_with_session,
        )

        contact = run_with_session(self._session, resource_caller_contact, {})
        calls = run_with_session(self._session, resource_caller_calls, {})
        return [
            ("aianswer://caller/contact", str(contact)),
            ("aianswer://caller/calls", str(calls)),
        ]
