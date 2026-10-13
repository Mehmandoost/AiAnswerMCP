"""Caller-history tool and resource logic (shared by HTTP MCP and in-process hub)."""

from __future__ import annotations

import json
from typing import Any

from mcp_servers.session import McpSession, SessionError, require_session


def get_caller_history() -> dict[str, Any]:
    from internal_api import fetch_caller_history

    session = require_session(require_call_id=True)
    payload = fetch_caller_history(session.user_id, session.call_id)
    if payload is None:
        return {
            "caller_ready": False,
            "phone": None,
            "contact": None,
            "calls": [],
        }
    return payload


def get_call_transcript(history_call_id: str) -> dict[str, Any]:
    from internal_api import fetch_caller_transcript

    session = require_session(require_call_id=True)
    hid = str(history_call_id or "").strip()
    if not hid:
        raise SessionError("history_call_id is required.", code="missing_history_call_id")
    payload = fetch_caller_transcript(session.user_id, session.call_id, hid)
    if payload is None:
        raise SessionError("Call not found.", code="call_not_found")
    return payload


def search_calls(query: str) -> dict[str, Any]:
    from internal_api import fetch_caller_call_search

    session = require_session(require_call_id=True)
    q = str(query or "").strip()
    if not q:
        raise SessionError("query is required.", code="missing_query")
    results = fetch_caller_call_search(session.user_id, session.call_id, q)
    return {"results": results or []}


def resource_caller_contact() -> str:
    payload = get_caller_history()
    contact = payload.get("contact")
    return json.dumps({"contact": contact, "phone": payload.get("phone")}, ensure_ascii=False)


def resource_caller_calls() -> str:
    payload = get_caller_history()
    return json.dumps({"calls": payload.get("calls") or []}, ensure_ascii=False)


def resource_call(history_call_id: str) -> str:
    from internal_api import fetch_caller_history

    session = require_session(require_call_id=True)
    hid = str(history_call_id or "").strip()
    history = fetch_caller_history(session.user_id, session.call_id)
    if history is None or not history.get("caller_ready"):
        return json.dumps({})
    for row in history.get("calls") or []:
        if row.get("call_id") == hid:
            return json.dumps(row, ensure_ascii=False, default=str)
    return json.dumps({})


def resource_call_transcript(history_call_id: str) -> str:
    try:
        payload = get_call_transcript(history_call_id)
    except SessionError:
        return json.dumps({})
    return json.dumps(payload, ensure_ascii=False, default=str)


def run_with_session(
    session: McpSession,
    handler: Any,
    arguments: dict[str, Any],
) -> Any:
    set_tokens = _bind_session(session)
    try:
        if not arguments:
            return handler()
        return handler(**arguments)
    finally:
        _unbind_session(set_tokens)


def _bind_session(session: McpSession) -> tuple[Any, Any]:
    from mcp_servers.session import _session_call_id, _session_user_id

    t1 = _session_user_id.set(session.user_id)
    t2 = _session_call_id.set(session.call_id)
    return t1, t2


def _unbind_session(tokens: tuple[Any, Any]) -> None:
    from mcp_servers.session import _session_call_id, _session_user_id

    _session_user_id.reset(tokens[0])
    _session_call_id.reset(tokens[1])
