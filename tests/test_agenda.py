"""CallMcp integration tests for agenda and caller-context system prompts."""

from __future__ import annotations

import json
import threading
import time
from unittest import mock

from mcp.caller_context import CallerContext
from mcp.call_mcp import CallMcp
from tests.fakes import FakeLlmClient, FakeTranscriber, FakeTtsSynthesizer
from tests.test_call_mcp import _RecordingSocket
from tests.test_system_prompt import _AgendaContextStore, _PubSubFakeRedis
from audio.downlink import CallerAudioSender


def _caller_context(**overrides: object) -> CallerContext:
    base = {
        "user_id": 7,
        "call_id": "sip-test",
        "system_prompt": "Template {{agenda}} dir={{direction}}",
        "agenda": "API default agenda",
        "direction": "inbound",
        "language": "fa",
    }
    base.update(overrides)
    return CallerContext(**base)  # type: ignore[arg-type]


@mock.patch("mcp.system_prompt.fetch_caller_context")
def test_call_mcp_applies_language_to_tts_language_code(mock_fetch: mock.Mock) -> None:
    store = _AgendaContextStore()
    mock_fetch.return_value = _caller_context(
        call_id="sip-lang",
        system_prompt="{{agenda}}",
        language="en-US",
    )
    stop = threading.Event()
    tts = FakeTtsSynthesizer(b"\x01" * 160)
    tts._language_code = None  # type: ignore[attr-defined]
    call_mcp = CallMcp(
        transcriber=FakeTranscriber(),
        llm=FakeLlmClient(["Hi"]),
        tts=tts,
        downlink=CallerAudioSender(
            _RecordingSocket(), b"\x04" * 16, {"user_id": "9"}, stop
        ),
        stop_event=stop,
        context_store=store,  # type: ignore[arg-type]
    )
    ctx: dict[str, str] = {"user_id": "9", "sip_call_id": "sip-lang"}
    call_mcp.start(ctx)
    call_mcp.close()
    assert ctx["language"] == "en"
    assert tts._language_code == "en"  # type: ignore[attr-defined]


@mock.patch("mcp.system_prompt.fetch_caller_context")
def test_call_mcp_initial_uses_redis_agenda_over_api(mock_fetch: mock.Mock) -> None:
    store = _AgendaContextStore()
    store.agenda_fields["sip-agenda-start"] = {"agenda": "Offer a callback"}
    store._client = _PubSubFakeRedis(store)  # type: ignore[attr-defined]
    mock_fetch.return_value = _caller_context(
        call_id="sip-agenda-start",
        agenda="API default agenda",
        system_prompt="Agenda: {{agenda}} dir={{direction}}",
        direction="outbound",
    )
    stop = threading.Event()
    downlink = CallerAudioSender(
        _RecordingSocket(),
        b"\x01" * 16,
        {"user_id": "u1"},
        stop,
    )
    call_mcp = CallMcp(
        transcriber=FakeTranscriber(),
        llm=FakeLlmClient(["Hello"]),
        tts=FakeTtsSynthesizer(b"\x01" * 160),
        downlink=downlink,
        stop_event=stop,
        system_prompt="You are helpful.",
        context_store=store,  # type: ignore[arg-type]
    )
    start_context = {"user_id": "u1", "sip_call_id": "sip-agenda-start"}
    call_mcp.start(start_context)
    call_mcp.close()

    assert call_mcp._system_prompt == "Agenda: Offer a callback dir=outbound"
    assert start_context.get("language") == "fa"
    transcript = json.loads(store.transcript_fields["transcript"])
    assert transcript[0]["speaker"] == "system"
    assert "Offer a callback" in transcript[0]["text"]
    assert "API default agenda" not in transcript[0]["text"]


@mock.patch("mcp.system_prompt.fetch_caller_context")
def test_call_mcp_mid_call_agenda_restarts_when_idle(mock_fetch: mock.Mock) -> None:
    store = _AgendaContextStore()
    store._client = _PubSubFakeRedis(store)  # type: ignore[attr-defined]
    mock_fetch.side_effect = [
        _caller_context(
            call_id="sip-agenda-mid",
            system_prompt="Start {{agenda}}",
            agenda="initial",
            direction="inbound",
        ),
        _caller_context(
            call_id="sip-agenda-mid",
            system_prompt="Updated {{agenda}} dir={{direction}}",
            agenda="ignored api agenda",
            direction="outbound",
        ),
    ]
    stop = threading.Event()
    downlink = CallerAudioSender(
        _RecordingSocket(),
        b"\x02" * 16,
        {"user_id": "u2"},
        stop,
    )
    llm = FakeLlmClient(["Opening ", "Restart "])
    call_mcp = CallMcp(
        transcriber=FakeTranscriber(),
        llm=llm,
        tts=FakeTtsSynthesizer(b"\x01" * 160),
        downlink=downlink,
        stop_event=stop,
        system_prompt="You are helpful.",
        context_store=store,  # type: ignore[arg-type]
    )
    call_mcp.start({"user_id": "u2", "sip_call_id": "sip-agenda-mid"})
    call_mcp.on_greeting_finished()
    deadline = time.monotonic() + 2.0
    while call_mcp._busy and time.monotonic() < deadline:
        time.sleep(0.05)
    assert call_mcp._busy is False
    call_mcp._messages.append({"role": "user", "content": "Old topic"})

    call_mcp._on_agenda_update("Switch to billing topic")
    deadline = time.monotonic() + 2.0
    while call_mcp._busy and time.monotonic() < deadline:
        time.sleep(0.05)

    assert call_mcp._system_prompt == "Updated Switch to billing topic dir=outbound"
    assert "ignored api agenda" not in call_mcp._system_prompt
    assert not any(
        message.get("role") == "user" and message.get("content") == "Old topic"
        for message in call_mcp._messages
    )
    call_mcp.close()


@mock.patch("mcp.system_prompt.fetch_caller_context")
def test_call_mcp_mid_call_agenda_defers_when_busy(mock_fetch: mock.Mock) -> None:
    store = _AgendaContextStore()
    store._client = _PubSubFakeRedis(store)  # type: ignore[attr-defined]
    mock_fetch.side_effect = [
        _caller_context(call_id="sip-agenda-busy", system_prompt="{{agenda}}", agenda="x"),
        _caller_context(
            call_id="sip-agenda-busy",
            system_prompt="Formal {{agenda}}",
            agenda="api",
        ),
    ]
    stop = threading.Event()
    downlink = CallerAudioSender(
        _RecordingSocket(),
        b"\x03" * 16,
        {"user_id": "u3"},
        stop,
    )
    call_mcp = CallMcp(
        transcriber=FakeTranscriber(),
        llm=FakeLlmClient(["Long reply"]),
        tts=FakeTtsSynthesizer(b"\x01" * 160),
        downlink=downlink,
        stop_event=stop,
        system_prompt="You are helpful.",
        context_store=store,  # type: ignore[arg-type]
    )
    call_mcp.start({"user_id": "u3", "sip_call_id": "sip-agenda-busy"})
    call_mcp._busy = True
    call_mcp._messages.append({"role": "user", "content": "Hello"})

    call_mcp._on_agenda_update("Use formal tone")

    assert call_mcp._system_prompt == "Formal Use formal tone"
    assert len(call_mcp._messages) == 1
    call_mcp.close()
