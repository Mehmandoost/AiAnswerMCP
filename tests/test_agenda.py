"""Tests for agent agenda module."""

from __future__ import annotations

import json
import threading
import time
from mcp.agenda import (
    AGENDA_SECTION_HEADER,
    AgentAgendaManager,
    apply_to_system_prompt,
    extract_agenda_from_payload,
)
from mcp.call_mcp import CallMcp
from tests.fakes import FakeLlmClient, FakeTranscriber, FakeTtsSynthesizer
from tests.test_call_mcp import _FakeContextStore, _RecordingSocket
from audio.downlink import CallerAudioSender


def test_apply_to_system_prompt_appends_agenda_section() -> None:
    result = apply_to_system_prompt("You are helpful.", "Confirm delivery time")
    assert "You are helpful." in result
    assert AGENDA_SECTION_HEADER in result
    assert "Confirm delivery time" in result


def test_apply_to_system_prompt_noop_when_agenda_empty() -> None:
    assert apply_to_system_prompt("You are helpful.", "   ") == "You are helpful."
    assert apply_to_system_prompt("", "Only agenda") == f"{AGENDA_SECTION_HEADER}\nOnly agenda"


def test_extract_agenda_from_payload() -> None:
    assert extract_agenda_from_payload({"agenda": "  Book a table "}) == "Book a table"


class _AgendaContextStore(_FakeContextStore):
    def __init__(self) -> None:
        super().__init__()
        self.agenda_fields: dict[str, dict[str, str]] = {}
        self.deleted_agendas: list[str] = []

    def agenda_channel(self, call_id: str) -> str:
        return f"call:agenda:{call_id}"

    def get_agenda(self, call_id: str) -> dict[str, str]:
        return dict(self.agenda_fields.get(call_id, {}))

    def delete_agenda(self, call_id: str) -> None:
        self.deleted_agendas.append(call_id)
        self.agenda_fields.pop(call_id, None)


class _PubSubFakeRedis:
    def __init__(self, store: _AgendaContextStore) -> None:
        self._store = store
        self._messages: list[tuple[str, str]] = []

    def publish(self, channel: str, message: str) -> int:
        self._messages.append((channel, message))
        return 1

    def pubsub(self, ignore_subscribe_messages: bool = True) -> "_PubSub":
        return _PubSub(self._store, self._messages)


class _PubSub:
    def __init__(self, store: _AgendaContextStore, messages: list[tuple[str, str]]) -> None:
        self._store = store
        self._messages = messages
        self._channel: str | None = None
        self._index = 0

    def subscribe(self, channel: str) -> None:
        self._channel = channel

    def unsubscribe(self, channel: str) -> None:
        self._channel = None

    def close(self) -> None:
        return None

    def get_message(self, timeout: float = 1.0) -> dict[str, str] | None:
        if self._channel is None:
            time.sleep(min(timeout, 0.01))
            return None
        while self._index < len(self._messages):
            channel, message = self._messages[self._index]
            self._index += 1
            if channel == self._channel:
                return {"type": "message", "data": message}
        time.sleep(min(timeout, 0.01))
        return None


def test_agent_agenda_manager_wait_reads_stored_agenda() -> None:
    store = _AgendaContextStore()
    store.agenda_fields["call-1"] = {"agenda": "Ask about warranty"}
    store._client = _PubSubFakeRedis(store)  # type: ignore[attr-defined]
    manager = AgentAgendaManager(store)  # type: ignore[arg-type]

    agenda = manager.wait_for_agenda("call-1", timeout=0.1)

    assert agenda == "Ask about warranty"
    assert "call-1" in store.deleted_agendas


def test_call_mcp_applies_initial_agenda_to_system_prompt() -> None:
    store = _AgendaContextStore()
    store.agenda_fields["sip-agenda-start"] = {"agenda": "Offer a callback"}
    store._client = _PubSubFakeRedis(store)  # type: ignore[attr-defined]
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
    call_mcp.start({"user_id": "u1", "sip_call_id": "sip-agenda-start"})
    call_mcp.close()

    assert AGENDA_SECTION_HEADER in call_mcp._system_prompt
    assert "Offer a callback" in call_mcp._system_prompt
    transcript = json.loads(store.transcript_fields["transcript"])
    assert transcript[0]["speaker"] == "system"
    assert "Offer a callback" in transcript[0]["text"]


def test_call_mcp_mid_call_agenda_restarts_when_idle() -> None:
    store = _AgendaContextStore()
    store._client = _PubSubFakeRedis(store)  # type: ignore[attr-defined]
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

    assert "Switch to billing topic" in call_mcp._system_prompt
    assert not any(
        message.get("role") == "user" and message.get("content") == "Old topic"
        for message in call_mcp._messages
    )
    call_mcp.close()


def test_call_mcp_mid_call_agenda_defers_when_busy() -> None:
    store = _AgendaContextStore()
    store._client = _PubSubFakeRedis(store)  # type: ignore[attr-defined]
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

    assert "Use formal tone" in call_mcp._system_prompt
    assert len(call_mcp._messages) == 1
    call_mcp.close()
