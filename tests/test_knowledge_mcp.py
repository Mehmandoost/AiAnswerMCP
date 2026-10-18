"""Tests for user-knowledge MCP hub and tool schemas."""

from __future__ import annotations

import json
from unittest import mock

from mcp_servers.hub import CallMcpHub
from mcp_servers.registry import all_tool_specs
def test_tool_specs_have_no_user_id() -> None:
    for spec in all_tool_specs():
        if spec.server != "knowledge":
            continue
        props = spec.parameters.get("properties") or {}
        assert "user_id" not in props
        assert "phone" not in props


@mock.patch("internal_api.fetch_knowledge_catalog")
def test_hub_list_knowledge(mock_fetch: mock.Mock) -> None:
    mock_fetch.return_value = {
        "entries": [{"id": 1, "title": "Hours", "updated_at": "2026-01-01T00:00:00Z"}],
    }
    hub = CallMcpHub("7", "sip-k1")
    raw = hub.call_tool("list_knowledge", {})
    payload = json.loads(raw)
    assert payload["entries"][0]["title"] == "Hours"
    mock_fetch.assert_called_once_with("7", "sip-k1")


@mock.patch("internal_api.fetch_knowledge_search")
def test_hub_retrieve_forwards_scoring_args(mock_fetch: mock.Mock) -> None:
    mock_fetch.return_value = {
        "results": [],
        "pagination": {"page": 1, "page_size": 5, "total_entries": 0, "total_pages": 0},
        "query_info": {},
    }
    hub = CallMcpHub("7", "sip-k2")
    hub.call_tool(
        "retrieve_knowledge",
        {
            "question": "refund policy",
            "similarity_threshold": 0.25,
            "vector_similarity_weight": 0.5,
            "page": 2,
            "page_size": 10,
        },
    )
    mock_fetch.assert_called_once()
    kwargs = mock_fetch.call_args.kwargs
    assert kwargs["similarity_threshold"] == 0.25
    assert kwargs["vector_similarity_weight"] == 0.5
    assert kwargs["page"] == 2
    assert kwargs["page_size"] == 10


@mock.patch("internal_api.fetch_knowledge_catalog")
def test_concurrent_hubs_isolated(mock_fetch: mock.Mock) -> None:
    hub_a = CallMcpHub("1", "call-a")
    hub_b = CallMcpHub("2", "call-b")

    def _catalog(user_id: str, call_id: str):
        return {"entries": [{"id": int(user_id), "title": f"user-{user_id}"}]}

    mock_fetch.side_effect = _catalog
    a = json.loads(hub_a.call_tool("list_knowledge", {}))
    b = json.loads(hub_b.call_tool("list_knowledge", {}))
    assert a["entries"][0]["title"] == "user-1"
    assert b["entries"][0]["title"] == "user-2"
    assert mock_fetch.call_args_list[0][0] == ("1", "call-a")
    assert mock_fetch.call_args_list[1][0] == ("2", "call-b")


@mock.patch("internal_api.fetch_knowledge_entry")
def test_missing_entry_returns_empty_resource(mock_fetch: mock.Mock) -> None:
    mock_fetch.return_value = None
    from mcp_servers.knowledge_handlers import resource_knowledge_entry, run_with_session
    from mcp_servers.session import McpSession

    session = McpSession(user_id="7", call_id="sip-x")
    body = run_with_session(session, resource_knowledge_entry, {"knowledge_id": "99"})
    assert json.loads(body) == {}


def test_retrieve_requires_question() -> None:
    hub = CallMcpHub("7", "sip-q")
    raw = hub.call_tool("retrieve_knowledge", {"question": "  "})
    payload = json.loads(raw)
    assert payload["error"] == "missing_question"
