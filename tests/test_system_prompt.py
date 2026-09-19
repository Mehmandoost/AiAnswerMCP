"""Tests for SystemPrompt resolution and Redis agenda."""

from __future__ import annotations

import threading
import time
from unittest import mock

from mcp.caller_context import CallerContext
from mcp.system_prompt import SystemPrompt, extract_agenda_from_payload
from tests.test_call_mcp import _FakeContextStore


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


def test_system_prompt_wait_reads_stored_agenda() -> None:
    store = _AgendaContextStore()
    store.agenda_fields["call-1"] = {"agenda": "Ask about warranty"}
    store._client = _PubSubFakeRedis(store)  # type: ignore[attr-defined]
    prompt = SystemPrompt("fallback", store)  # type: ignore[arg-type]

    with mock.patch(
        "mcp.system_prompt.fetch_caller_context",
        return_value=_caller_context(call_id="call-1", agenda="ignored"),
    ):
        update = prompt.load("7", "call-1")

    assert update is not None
    assert update.agenda == "Ask about warranty"
    assert update.text == "Template Ask about warranty dir=inbound"
    assert "call-1" in store.deleted_agendas


@mock.patch("mcp.system_prompt.fetch_caller_context")
def test_system_prompt_load_redis_over_api(mock_fetch: mock.Mock) -> None:
    store = _AgendaContextStore()
    store.agenda_fields["sip-1"] = {"agenda": "Redis wins"}
    store._client = _PubSubFakeRedis(store)  # type: ignore[attr-defined]
    mock_fetch.return_value = _caller_context(
        call_id="sip-1",
        agenda="API agenda",
        system_prompt="Agenda: {{agenda}}",
    )
    prompt = SystemPrompt("You are helpful.", store)  # type: ignore[arg-type]

    update = prompt.load("u1", "sip-1")

    assert update is not None
    assert update.text == "Agenda: Redis wins"
    assert "API agenda" not in update.text


@mock.patch("mcp.system_prompt.fetch_caller_context", return_value=None)
def test_system_prompt_load_fetch_failed_returns_none(mock_fetch: mock.Mock) -> None:
    prompt = SystemPrompt("Env fallback", None)
    assert prompt.load("1", "sip-x") is None
    assert prompt.text == "Env fallback"


@mock.patch("mcp.system_prompt.fetch_caller_context")
def test_system_prompt_apply_redis_agenda_rebuilds(mock_fetch: mock.Mock) -> None:
    store = _AgendaContextStore()
    mock_fetch.side_effect = [
        _caller_context(call_id="sip-mid", system_prompt="Start {{agenda}}", agenda="a"),
        _caller_context(
            call_id="sip-mid",
            system_prompt="New {{agenda}}",
            agenda="ignored",
        ),
    ]
    prompt = SystemPrompt("fallback", store)  # type: ignore[arg-type]
    prompt.load("u2", "sip-mid")

    update = prompt.apply_redis_agenda("Mid-call topic")

    assert update is not None
    assert update.text == "New Mid-call topic"
    assert update.agenda == "Mid-call topic"


@mock.patch("mcp.system_prompt.fetch_caller_context")
def test_system_prompt_listener_invokes_callback(mock_fetch: mock.Mock) -> None:
    store = _AgendaContextStore()
    store._client = _PubSubFakeRedis(store)  # type: ignore[attr-defined]
    mock_fetch.side_effect = [
        _caller_context(call_id="sip-listen", system_prompt="{{agenda}}", agenda="init"),
        _caller_context(call_id="sip-listen", system_prompt="Updated {{agenda}}", agenda="x"),
    ]
    prompt = SystemPrompt("fallback", store)  # type: ignore[arg-type]
    prompt.load("u3", "sip-listen")

    stop = threading.Event()
    updates: list[str] = []

    def on_update(update: object) -> None:
        from mcp.system_prompt import PromptUpdate

        assert isinstance(update, PromptUpdate)
        updates.append(update.text)
        stop.set()

    channel = store.agenda_channel("sip-listen")
    store._client._messages.append(  # type: ignore[attr-defined]
        (channel, '{"agenda": "Live update"}')
    )

    thread = threading.Thread(
        target=prompt.start_listener,
        args=("sip-listen", stop, on_update),
        daemon=True,
    )
    thread.start()
    thread.join(timeout=2.0)

    assert updates == ["Updated Live update"]
