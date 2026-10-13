"""Tests for ToolRegistry and instruction event messages."""

from __future__ import annotations

from mcp.tools import (
    INSTRUCTION_EVENT_TOOL_NAME,
    RESOURCE_EVENT_TOOL_NAME,
    ToolRegistry,
    instruction_event_messages,
    resource_event_messages,
)


def test_instruction_not_in_openai_tools() -> None:
    registry = ToolRegistry()
    names = [
        t["function"]["name"]
        for t in registry.openai_tools()
        if t.get("type") == "function" and "function" in t
    ]
    assert INSTRUCTION_EVENT_TOOL_NAME not in names
    assert RESOURCE_EVENT_TOOL_NAME not in names
    assert registry.event_tools
    assert registry.event_tools[0]["function"]["name"] == INSTRUCTION_EVENT_TOOL_NAME
    assert registry.event_tools[1]["function"]["name"] == RESOURCE_EVENT_TOOL_NAME


def test_instruction_event_messages_one_note() -> None:
    msgs = instruction_event_messages(["Say goodbye now"], 7)
    assert len(msgs) == 2
    assert msgs[0]["role"] == "assistant"
    assert msgs[0]["content"] is None
    assert msgs[0]["tool_calls"][0]["id"] == "call_instruction_7_0"
    assert msgs[0]["tool_calls"][0]["function"]["name"] == "instruction"
    assert msgs[1] == {
        "role": "tool",
        "tool_call_id": "call_instruction_7_0",
        "content": "Say goodbye now",
    }


def test_instruction_event_messages_stacks_notes() -> None:
    msgs = instruction_event_messages(["A", "B"], 1)
    assert len(msgs) == 4
    assert msgs[1]["content"] == "A"
    assert msgs[3]["content"] == "B"


def test_resource_event_messages_carry_uri_and_body() -> None:
    msgs = resource_event_messages(
        [("aianswer://caller/contact", '{"contact":{"name":"Ali"}}')]
    )
    assert len(msgs) == 2
    assert msgs[0]["tool_calls"][0]["id"] == "call_resource_caller_contact"
    assert msgs[0]["tool_calls"][0]["function"]["name"] == "resource"
    assert msgs[0]["tool_calls"][0]["function"]["arguments"] == (
        '{"uri": "aianswer://caller/contact"}'
    )
    assert msgs[1]["role"] == "tool"
    assert msgs[1]["content"] == '{"contact":{"name":"Ali"}}'
