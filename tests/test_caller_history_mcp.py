"""Tests for caller-history MCP hub and tool rounds."""

from __future__ import annotations

import json
import threading
from unittest import mock

from llm.base import ChatMessage, LlmClient
from llm.turn import LlmTurnResult
from mcp.call_mcp import CallMcp
from mcp.tools import resource_event_messages
from mcp_servers.hub import CallMcpHub
from mcp_servers.registry import all_tool_specs
from tests.test_call_mcp import _RecordingSocket


class ToolThenSpeakLlm(LlmClient):
    def __init__(self) -> None:
        self.streamed_messages: list[list[ChatMessage]] = []
        self._phase = 0

    def stream(
        self,
        messages: list[ChatMessage],
        cancel: threading.Event,
    ):
        self.streamed_messages.append(list(messages))
        yield "Here is what I found."

    def complete_turn(
        self,
        messages: list[ChatMessage],
        cancel: threading.Event,
        *,
        tools=None,
    ) -> LlmTurnResult:
        if tools and self._phase == 0:
            self._phase += 1
            return LlmTurnResult(
                content="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_caller_history",
                            "arguments": "{}",
                        },
                    }
                ],
            )
        return LlmTurnResult(content="")


def test_tool_specs_have_no_user_id_or_phone() -> None:
    for spec in all_tool_specs():
        props = spec.parameters.get("properties") or {}
        assert "user_id" not in props
        assert "phone" not in props


@mock.patch("internal_api.fetch_caller_history")
def test_hub_routes_get_caller_history(mock_fetch: mock.Mock) -> None:
    mock_fetch.return_value = {
        "caller_ready": True,
        "phone": "+15551234567",
        "contact": {"name": "Ali"},
        "calls": [
            {
                "call_id": "c1",
                "summary": "Hi",
                "started_at": "2026-01-01T00:00:00Z",
            }
        ],
    }
    hub = CallMcpHub("7", "sip-1")
    raw = hub.call_tool("get_caller_history", {})
    payload = json.loads(raw)
    assert payload["contact"]["name"] == "Ali"
    assert payload["calls"][0]["started_at"]


@mock.patch("internal_api.fetch_caller_history")
def test_hub_reads_contact_and_calls_resources(mock_fetch: mock.Mock) -> None:
    mock_fetch.return_value = {
        "caller_ready": True,
        "phone": "+15551234567",
        "contact": {"name": "Ali"},
        "calls": [{"call_id": "c1", "summary": "Hi"}],
    }
    hub = CallMcpHub("7", "sip-1")
    reads = hub.attached_resources()
    assert reads is not None
    uris = [uri for uri, _body in reads]
    assert uris == ["aianswer://caller/contact", "aianswer://caller/calls"]
    contact = json.loads(reads[0][1])
    calls = json.loads(reads[1][1])
    assert contact["contact"]["name"] == "Ali"
    assert contact["phone"] == "+15551234567"
    assert calls["calls"][0]["call_id"] == "c1"


@mock.patch("internal_api.fetch_caller_history")
def test_hub_skips_resources_until_caller_ready(mock_fetch: mock.Mock) -> None:
    mock_fetch.return_value = {
        "caller_ready": False,
        "phone": None,
        "contact": None,
        "calls": [],
    }
    hub = CallMcpHub("7", "sip-1")
    assert hub.attached_resources() is None


@mock.patch("internal_api.fetch_caller_history")
def test_call_mcp_tool_round_before_speech(mock_history: mock.Mock) -> None:
    mock_history.return_value = {
        "caller_ready": True,
        "phone": "+1",
        "contact": None,
        "calls": [{"call_id": "c1", "summary": "s", "started_at": "t"}],
    }
    from audio.downlink import CallerAudioSender
    from tests.fakes import FakeTranscriber, FakeTtsSynthesizer

    llm = ToolThenSpeakLlm()
    sock = _RecordingSocket()
    stop = threading.Event()
    downlink = CallerAudioSender(sock, b"\x00" * 16, {"user_id": "7"}, stop)
    call_mcp = CallMcp(
        transcriber=FakeTranscriber(),
        llm=llm,
        tts=FakeTtsSynthesizer(),
        downlink=downlink,
        stop_event=stop,
        system_prompt="You are helpful.",
    )
    call_mcp._mcp_hub = CallMcpHub("7", "sip-tool")
    messages = [{"role": "system", "content": "You are helpful."}]
    messages, _speak = call_mcp._run_tool_rounds(messages, generation_id=0)
    roles = [m.get("role") for m in messages]
    assert "tool" in roles
    assert llm._phase == 1


class _ToolListLlm(LlmClient):
    def __init__(self) -> None:
        self.tool_names: list[str] = []

    def stream(self, messages: list[ChatMessage], cancel: threading.Event):
        yield ""

    def complete_turn(
        self,
        messages: list[ChatMessage],
        cancel: threading.Event,
        *,
        tools=None,
    ) -> LlmTurnResult:
        self.tool_names = [
            t["function"]["name"]
            for t in (tools or [])
            if t.get("type") == "function"
        ]
        return LlmTurnResult(content="")


@mock.patch("internal_api.fetch_caller_history")
def test_attached_resources_replace_history_tool(mock_history: mock.Mock) -> None:
    mock_history.return_value = {
        "caller_ready": True,
        "phone": "+1",
        "contact": {"name": "Ali"},
        "calls": [{"call_id": "c1", "summary": "s"}],
    }
    from audio.downlink import CallerAudioSender
    from tests.fakes import FakeTranscriber, FakeTtsSynthesizer

    llm = _ToolListLlm()
    sock = _RecordingSocket()
    stop = threading.Event()
    downlink = CallerAudioSender(sock, b"\x00" * 16, {"user_id": "7"}, stop)
    call_mcp = CallMcp(
        transcriber=FakeTranscriber(),
        llm=llm,
        tts=FakeTtsSynthesizer(),
        downlink=downlink,
        stop_event=stop,
        system_prompt="You are helpful.",
    )
    hub = CallMcpHub("7", "sip-res")
    call_mcp._mcp_hub = hub
    reads = hub.attached_resources()
    assert reads is not None
    call_mcp._caller_resource_messages = resource_event_messages(reads)
    built = call_mcp._build_messages()
    resource_bodies = [
        m.get("content") or ""
        for m in built
        if m.get("role") == "tool" and m.get("tool_call_id", "").startswith("call_resource_")
    ]
    assert any("Ali" in body for body in resource_bodies)
    assert "aianswer://caller/contact" in built[1]["tool_calls"][0]["function"]["arguments"]
    system = built[0]["content"]
    assert "Do not call get_caller_history" in system
    assert "Ali" not in system
    call_mcp._run_tool_rounds(built, generation_id=0)
    assert "get_caller_history" not in llm.tool_names
    assert "get_call_transcript" in llm.tool_names
    assert "search_calls" in llm.tool_names
