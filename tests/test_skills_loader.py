"""Tests for CallSkillLoader and CallMcpHub skill attachment."""

from __future__ import annotations

from unittest import mock

from mcp_servers.hub import CallMcpHub
from skills.loader import CallSkillLoader, USE_SKILL_TOOL_NAME


@mock.patch("skills.loader.fetch_skills_catalog")
def test_loader_builds_catalog_note(mock_catalog: mock.Mock) -> None:
    mock_catalog.return_value = {
        "skills": [
            {"name": "booking", "description": "Schedule appointments"},
            {"name": "faq", "description": "Answer common questions"},
        ]
    }
    loader = CallSkillLoader("7", "sip-1")
    loader.load_catalog()
    note = loader.catalog_note()
    assert "booking" in note
    assert "use_skill" in note
    assert loader.use_skill_tool_spec()["function"]["name"] == USE_SKILL_TOOL_NAME


@mock.patch("skills.loader.fetch_skills_catalog")
def test_catalog_note_hides_loaded_skills(mock_catalog: mock.Mock) -> None:
    mock_catalog.return_value = {
        "skills": [{"name": "booking", "description": "Schedule appointments"}],
    }
    loader = CallSkillLoader("7", "sip-1")
    loader.load_catalog()
    note = loader.catalog_note(loaded_slugs=frozenset({"booking"}))
    assert "Available skills:" not in note
    assert "do not call them again" in note


@mock.patch("skills.loader.fetch_skill_body")
def test_loader_caches_skill_body(mock_body: mock.Mock) -> None:
    mock_body.return_value = {
        "body": "Do the thing.",
        "connections": ["calendar"],
    }
    loader = CallSkillLoader("7", "sip-1")
    first = loader.load_skill("booking")
    second = loader.load_skill("booking")
    assert first is not None and second is first
    assert first.connections == ("calendar",)
    mock_body.assert_called_once()


@mock.patch("skills.loader.fetch_mcp_connection")
def test_loader_fetch_connection_tools(mock_conn: mock.Mock) -> None:
    mock_conn.return_value = {
        "tools": [
            {
                "type": "function",
                "function": {"name": "list_events", "parameters": {"type": "object"}},
            }
        ]
    }
    loader = CallSkillLoader("7", "sip-1")
    tools = loader.fetch_connection_tools("calendar")
    assert len(tools) == 1
    assert tools[0]["function"]["name"] == "list_events"


def test_hub_attach_connection_tools_dedupes() -> None:
    hub = CallMcpHub("7", "sip-1")
    tool = {
        "type": "function",
        "function": {
            "name": "list_events",
            "description": "List calendar events",
            "parameters": {"type": "object", "properties": {}},
        },
    }
    hub.attach_connection_tools([tool])
    hub.attach_connection_tools([tool])
    names = [t["function"]["name"] for t in hub.openai_tools()]
    assert names.count("list_events") == 1
