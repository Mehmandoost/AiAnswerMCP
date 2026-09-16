"""Tests for CallMcp orchestrator."""

from __future__ import annotations

import json
import logging
import struct
import threading
import time
from typing import Mapping
from uuid import UUID

from audiosocket_protocol import AudioSocketType
from audio.downlink import CallerAudioSender
from mcp.call_mcp import CallMcp
from tests.fakes import FakeLlmClient, FakeTranscriber, FakeTtsSynthesizer


class _FakeContextStore:
    def __init__(self) -> None:
        self.transcript_updates: list[tuple[str, dict[str, str], int]] = []
        self.usage_updates: list[tuple[str, dict[str, str], int]] = []
        self.transcript_fields: dict[str, str] = {}
        self.usage_fields: dict[str, str] = {}

    @property
    def updates(self) -> list[tuple[str, dict[str, str], int]]:
        return self.transcript_updates + self.usage_updates

    @property
    def fields(self) -> dict[str, str]:
        return dict(self.transcript_fields)

    def publish_transcript_update(
        self,
        call_id: str,
        mapping: Mapping[str, str],
        ttl_seconds: int,
    ) -> None:
        snapshot = dict(mapping)
        self.transcript_updates.append((call_id, snapshot, ttl_seconds))
        self.transcript_fields.update(snapshot)

    def publish_usage_update(
        self,
        call_id: str,
        mapping: Mapping[str, str],
        ttl_seconds: int,
    ) -> None:
        snapshot = dict(mapping)
        self.usage_updates.append((call_id, snapshot, ttl_seconds))
        self.usage_fields.update(snapshot)

    def subscribe_inject(
        self,
        call_id: str,
        stop: threading.Event,
        on_message: object,
    ) -> None:
        while not stop.is_set():
            time.sleep(0.05)

    def agenda_channel(self, call_id: str) -> str:
        return f"call:agenda:{call_id}"

    def get_agenda(self, call_id: str) -> dict[str, str]:
        return {}

    def delete_agenda(self, call_id: str) -> None:
        return None


class _RecordingSocket:
    def __init__(self) -> None:
        self.sent: list[bytes] = []

    def sendall(self, data: bytes) -> None:
        self.sent.append(data)


def _decode_audio_payloads(messages: list[bytes]) -> list[bytes]:
    payloads: list[bytes] = []
    for message in messages:
        msg_type, length = struct.unpack(">BH", message[:3])
        assert msg_type == AudioSocketType.AUDIO_8K
        payloads.append(message[3 : 3 + length])
    return payloads


def test_call_mcp_pipeline_streams_tts_to_downlink() -> None:
    sock = _RecordingSocket()
    stop = threading.Event()
    downlink = CallerAudioSender(sock, b"\x01" * 16, {"user_id": "u1"}, stop)
    transcriber = FakeTranscriber()

    call_mcp = CallMcp(
        transcriber=transcriber,
        llm=FakeLlmClient(),
        tts=FakeTtsSynthesizer(b"\x03\x04" * 160),
        downlink=downlink,
        stop_event=stop,
    )
    call_mcp.start({"user_id": "u1"})
    call_mcp.on_greeting_finished()
    transcriber.emit_final("Hi there")
    time.sleep(0.3)
    call_mcp.close()

    payloads = _decode_audio_payloads(sock.sent)
    assert len(payloads) >= 1


def test_call_mcp_opening_turn_after_greeting() -> None:
    sock = _RecordingSocket()
    stop = threading.Event()
    downlink = CallerAudioSender(sock, b"\x04" * 16, {"user_id": "u3"}, stop)
    transcriber = FakeTranscriber()
    tts = FakeTtsSynthesizer(b"\x07\x08" * 160)
    llm = FakeLlmClient(["Hi, ", "how can I help?"])

    call_mcp = CallMcp(
        transcriber=transcriber,
        llm=llm,
        tts=tts,
        downlink=downlink,
        stop_event=stop,
        system_prompt="You are helpful.",
    )
    call_mcp.start({"user_id": "u3"})
    time.sleep(0.05)
    assert len(sock.sent) == 0
    call_mcp.on_greeting_finished()
    time.sleep(0.5)
    call_mcp.close()

    assert tts.warm_called
    assert tts.close_called
    payloads = _decode_audio_payloads(sock.sent)
    assert len(payloads) >= 1
    assert llm.streamed_messages
    assert llm.streamed_messages[0] == [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": ""},
    ]


def test_call_mcp_ignores_uplink_until_enabled() -> None:
    stop = threading.Event()
    downlink = CallerAudioSender(_RecordingSocket(), b"\x06" * 16, {"user_id": "u5"}, stop)
    transcriber = FakeTranscriber()
    call_mcp = CallMcp(
        transcriber=transcriber,
        llm=FakeLlmClient(),
        tts=FakeTtsSynthesizer(),
        downlink=downlink,
        stop_event=stop,
    )
    call_mcp.start({"user_id": "u5"})
    assert call_mcp.wait_until_ready()
    call_mcp.feed_uplink(b"\x00\x00" * 160)
    time.sleep(0.05)
    assert transcriber.fed_bytes == 0

    call_mcp.enable_uplink()
    call_mcp.feed_uplink(b"\x00\x00" * 160)
    time.sleep(0.05)
    call_mcp.close()
    assert transcriber.fed_bytes == 320


def test_call_mcp_skips_opening_when_caller_already_spoke() -> None:
    sock = _RecordingSocket()
    stop = threading.Event()
    downlink = CallerAudioSender(sock, b"\x05" * 16, {"user_id": "u4"}, stop)
    transcriber = FakeTranscriber()

    class _CountingLlm(FakeLlmClient):
        def __init__(self) -> None:
            super().__init__(["Reply"])
            self.calls = 0

        def stream(self, messages, cancel):  # type: ignore[no-untyped-def]
            self.calls += 1
            return super().stream(messages, cancel)

    llm = _CountingLlm()
    call_mcp = CallMcp(
        transcriber=transcriber,
        llm=llm,
        tts=FakeTtsSynthesizer(b"\x09\x0a" * 160),
        downlink=downlink,
        stop_event=stop,
    )
    call_mcp.start({"user_id": "u4"})
    transcriber.emit_final("سلام")
    time.sleep(0.3)
    call_mcp.on_greeting_finished()
    time.sleep(0.2)
    call_mcp.close()

    assert llm.calls >= 1
    payloads = _decode_audio_payloads(sock.sent)
    assert len(payloads) >= 1


def test_call_mcp_barge_in_publishes_interrupted_assistant_to_redis() -> None:
    store = _FakeContextStore()
    sip_call_id = "sip-call-barge-partial"
    sock = _RecordingSocket()
    stop = threading.Event()
    downlink = CallerAudioSender(sock, b"\x02" * 16, {"user_id": "u2"}, stop)
    transcriber = FakeTranscriber()
    llm = FakeLlmClient(["Long ", "partial ", "reply"])
    tts = FakeTtsSynthesizer(b"\x05\x06" * 8000)

    call_mcp = CallMcp(
        transcriber=transcriber,
        llm=llm,
        tts=tts,
        downlink=downlink,
        stop_event=stop,
        system_prompt="You are helpful.",
        context_store=store,
    )
    call_mcp.start({"user_id": "u2", "sip_call_id": sip_call_id})
    call_mcp.on_greeting_finished()
    transcriber.emit_final("First question")
    time.sleep(0.05)
    transcriber.emit_partial("Wait")
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        transcript = json.loads(store.fields.get("transcript", "[]"))
        if any(
            turn["speaker"] == "assistant" and "Long" in turn["text"]
            for turn in transcript
        ):
            break
        time.sleep(0.05)
    else:
        raise AssertionError(f"interrupted assistant not published: {store.fields}")

    transcript = json.loads(store.fields["transcript"])
    assert transcript[-1]["speaker"] == "assistant"
    assert "Long" in transcript[-1]["text"]
    assert "partial" in transcript[-1]["text"]
    call_mcp.close()


def test_call_mcp_barge_in_partial_cancels_playback() -> None:
    sock = _RecordingSocket()
    stop = threading.Event()
    downlink = CallerAudioSender(sock, b"\x02" * 16, {"user_id": "u2"}, stop)
    transcriber = FakeTranscriber()
    llm = FakeLlmClient(["Long ", "reply"] * 20)
    tts = FakeTtsSynthesizer(b"\x05\x06" * 8000)

    call_mcp = CallMcp(
        transcriber=transcriber,
        llm=llm,
        tts=tts,
        downlink=downlink,
        stop_event=stop,
    )
    call_mcp.start({"user_id": "u2"})
    call_mcp.on_greeting_finished()
    transcriber.emit_final("First question")
    time.sleep(0.05)
    streams_before = llm.stream_call_count
    sent_before = len(sock.sent)
    transcriber.emit_partial("Wait")
    time.sleep(0.2)

    # Partial only barges in — does not start a new reply turn.
    assert llm.stream_call_count == streams_before
    assert tts.close_called is False
    call_mcp.close()
    assert tts.close_called is True
    assert len(sock.sent) >= sent_before


def test_call_mcp_eager_llm_starts_before_tts_reads_text() -> None:
    llm = FakeLlmClient(["Hello"])
    tts = FakeTtsSynthesizer(text_read_delay=0.2)
    stop = threading.Event()
    call_mcp = CallMcp(
        transcriber=FakeTranscriber(),
        llm=llm,
        tts=tts,
        downlink=CallerAudioSender(_RecordingSocket(), b"\x08" * 16, {"user_id": "u6"}, stop),
        stop_event=stop,
    )
    call_mcp.start({"user_id": "u6"})
    call_mcp.on_greeting_finished()
    time.sleep(0.4)
    call_mcp.close()

    assert llm.stream_started_at is not None
    assert tts.text_read_at is not None
    assert llm.stream_started_at <= tts.text_read_at


class _UsageTranscriber(FakeTranscriber):
    def usage(self) -> dict[str, object]:
        return {
            "provider": "mock",
            "model": "mock",
            "usage": {"frames": 7, "bytes": 2240},
        }


def test_call_mcp_logs_stt_usage_on_close(caplog) -> None:
    caplog.set_level(logging.INFO)
    stop = threading.Event()
    call_mcp = CallMcp(
        transcriber=_UsageTranscriber(),
        llm=FakeLlmClient(),
        tts=FakeTtsSynthesizer(),
        downlink=CallerAudioSender(_RecordingSocket(), b"\x09" * 16, {"user_id": "u7"}, stop),
        stop_event=stop,
    )
    call_mcp.start({"user_id": "u7"})
    call_mcp.close()

    assert any(
        "CallMcp STT usage" in record.message
        and "'frames': 7" in record.message
        for record in caplog.records
    )


class _UsageTts(FakeTtsSynthesizer):
    def usage(self) -> dict[str, object]:
        return {
            "provider": "noop",
            "model": "noop",
            "usage": {"requests": 1, "characters": 42, "bytes": 320},
        }


def test_call_mcp_logs_tts_usage_on_close(caplog) -> None:
    caplog.set_level(logging.INFO)
    stop = threading.Event()
    call_mcp = CallMcp(
        transcriber=FakeTranscriber(),
        llm=FakeLlmClient(),
        tts=_UsageTts(),
        downlink=CallerAudioSender(_RecordingSocket(), b"\x09" * 16, {"user_id": "u8"}, stop),
        stop_event=stop,
    )
    call_mcp.start({"user_id": "u8"})
    call_mcp.close()

    assert any(
        "CallMcp TTS usage" in record.message
        and "'characters': 42" in record.message
        for record in caplog.records
    )


class _UsageLlm(FakeLlmClient):
    def usage(self) -> dict[str, object]:
        return {
            "provider": "openai",
            "model": "gpt-4o-mini",
            "usage": {"requests": 2, "prompt_tokens": 120, "total_tokens": 150},
        }


def test_call_mcp_logs_llm_usage_on_close(caplog) -> None:
    caplog.set_level(logging.INFO)
    stop = threading.Event()
    call_mcp = CallMcp(
        transcriber=FakeTranscriber(),
        llm=_UsageLlm(),
        tts=FakeTtsSynthesizer(),
        downlink=CallerAudioSender(_RecordingSocket(), b"\x09" * 16, {"user_id": "u9"}, stop),
        stop_event=stop,
    )
    call_mcp.start({"user_id": "u9"})
    call_mcp.close()

    assert any(
        "CallMcp LLM usage" in record.message
        and "'prompt_tokens': 120" in record.message
        for record in caplog.records
    )


def test_call_mcp_publishes_live_transcript_and_usage_to_redis() -> None:
    store = _FakeContextStore()
    call_uuid = UUID("12345678-1234-5678-1234-567812345678").bytes
    sip_call_id = "sip-call-live-123"
    sock = _RecordingSocket()
    stop = threading.Event()
    downlink = CallerAudioSender(sock, call_uuid, {"user_id": "u10"}, stop)
    transcriber = FakeTranscriber()

    call_mcp = CallMcp(
        transcriber=transcriber,
        llm=FakeLlmClient(["Hello ", "there"]),
        tts=FakeTtsSynthesizer(b"\x01\x02" * 160),
        downlink=downlink,
        stop_event=stop,
        system_prompt="You are helpful.",
        context_store=store,
        call_uuid=call_uuid,
    )
    # Do not finish greeting: opening turn stays deferred and is cancelled by
    # the caller final, so Redis only sees system → caller → assistant.
    call_mcp.start({"user_id": "u10", "sip_call_id": sip_call_id})
    assert store.fields["transcript"]
    assert store.fields["sip_call_id"] == sip_call_id
    assert store.fields["user_id"] == "u10"
    assert json.loads(store.fields["transcript"]) == [
        {"speaker": "system", "text": "You are helpful."}
    ]

    transcriber.emit_final("What's my balance?")
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        transcript = json.loads(store.fields.get("transcript", "[]"))
        if len(transcript) >= 3 and transcript[-1]["speaker"] == "assistant":
            break
        time.sleep(0.05)
    else:
        raise AssertionError(f"assistant turn not published: {store.fields}")

    transcript = json.loads(store.fields["transcript"])
    assert transcript[0] == {"speaker": "system", "text": "You are helpful."}
    assert transcript[1] == {"speaker": "caller", "text": "What's my balance?"}
    assert transcript[2]["speaker"] == "assistant"
    assert "Hello" in transcript[2]["text"]
    assert "usage" not in store.transcript_fields
    assert "usage" not in store.fields

    # Caller turn must have been published before the assistant completed.
    caller_seen_before_assistant = False
    for published_call_id, mapping, _ttl in store.transcript_updates:
        assert published_call_id == sip_call_id
        if "transcript" not in mapping:
            continue
        turns = json.loads(mapping["transcript"])
        if len(turns) == 2 and turns[1]["speaker"] == "caller":
            caller_seen_before_assistant = True
            break
    assert caller_seen_before_assistant

    call_mcp.close()
    usage = json.loads(store.usage_fields["usage"])
    assert set(usage) == {"stt", "tts", "llm"}
    assert "provider" in usage["stt"]
    assert "provider" in usage["tts"]
    assert "provider" in usage["llm"]
    assert "usage" not in store.transcript_fields


def test_call_mcp_skips_redis_when_sip_call_id_missing() -> None:
    store = _FakeContextStore()
    stop = threading.Event()
    call_mcp = CallMcp(
        transcriber=FakeTranscriber(),
        llm=FakeLlmClient(),
        tts=FakeTtsSynthesizer(),
        downlink=CallerAudioSender(_RecordingSocket(), b"\x0a" * 16, {"user_id": "u11"}, stop),
        stop_event=stop,
        system_prompt="System",
        context_store=store,
    )
    call_mcp.start({"user_id": "u11"})
    call_mcp.close()
    assert store.transcript_updates == []
    assert store.usage_updates == []


def test_call_mcp_transcript_isolated_between_calls() -> None:
    store = _FakeContextStore()
    stop_a = threading.Event()
    stop_b = threading.Event()
    call_mcp_a = CallMcp(
        transcriber=FakeTranscriber(),
        llm=FakeLlmClient(),
        tts=FakeTtsSynthesizer(),
        downlink=CallerAudioSender(_RecordingSocket(), b"\x0b" * 16, {"user_id": "a"}, stop_a),
        stop_event=stop_a,
        system_prompt="System A",
        context_store=store,
    )
    call_mcp_b = CallMcp(
        transcriber=FakeTranscriber(),
        llm=FakeLlmClient(),
        tts=FakeTtsSynthesizer(),
        downlink=CallerAudioSender(_RecordingSocket(), b"\x0c" * 16, {"user_id": "b"}, stop_b),
        stop_event=stop_b,
        system_prompt="System B",
        context_store=store,
    )
    call_mcp_a.start({"user_id": "a", "sip_call_id": "sip-call-a"})
    call_mcp_b.start({"user_id": "b", "sip_call_id": "sip-call-b"})

    call_ids = {call_id for call_id, _mapping, _ttl in store.transcript_updates}
    assert call_ids == {"sip-call-a", "sip-call-b"}
    assert all(call_id != "sip-call-b" for call_id, _mapping, _ttl in store.transcript_updates[:1])


def test_call_mcp_skips_redis_when_store_missing() -> None:
    stop = threading.Event()
    call_mcp = CallMcp(
        transcriber=FakeTranscriber(),
        llm=FakeLlmClient(),
        tts=FakeTtsSynthesizer(),
        downlink=CallerAudioSender(_RecordingSocket(), b"\x0a" * 16, {"user_id": "u11"}, stop),
        stop_event=stop,
        system_prompt="System",
    )
    call_mcp.start({"user_id": "u11"})
    call_mcp.close()


def test_call_mcp_inject_system_context_updates_history_and_transcript() -> None:
    store = _FakeContextStore()
    stop = threading.Event()
    call_mcp = CallMcp(
        transcriber=FakeTranscriber(),
        llm=FakeLlmClient(),
        tts=FakeTtsSynthesizer(),
        downlink=CallerAudioSender(_RecordingSocket(), b"\x0d" * 16, {"user_id": "u13"}, stop),
        stop_event=stop,
        system_prompt="You are helpful.",
        context_store=store,
    )
    call_mcp.start({"user_id": "u13", "sip_call_id": "sip-call-inject"})
    call_mcp.inject_system_context("Price is 50 dollars")

    assert call_mcp._inject_notes == ["Price is 50 dollars"]
    assert call_mcp._messages == []
    transcript = json.loads(store.fields["transcript"])
    assert transcript[-1] == {"speaker": "you", "text": "Price is 50 dollars"}
    call_mcp.close()


def test_call_mcp_inject_does_not_start_generation() -> None:
    store = _FakeContextStore()
    stop = threading.Event()
    llm = FakeLlmClient(["Should not run"])
    call_mcp = CallMcp(
        transcriber=FakeTranscriber(),
        llm=llm,
        tts=FakeTtsSynthesizer(),
        downlink=CallerAudioSender(_RecordingSocket(), b"\x0e" * 16, {"user_id": "u14"}, stop),
        stop_event=stop,
        context_store=store,
    )
    call_mcp.start({"user_id": "u14", "sip_call_id": "sip-call-no-gen"})
    generation_id_before = call_mcp._generation_id
    call_mcp.inject_system_context("Background note")

    assert call_mcp._generation_id == generation_id_before
    call_mcp.close()


def test_call_mcp_opening_messages_are_system_plus_empty_user() -> None:
    stop = threading.Event()
    call_mcp = CallMcp(
        transcriber=FakeTranscriber(),
        llm=FakeLlmClient(),
        tts=FakeTtsSynthesizer(),
        downlink=CallerAudioSender(_RecordingSocket(), b"\x0f" * 16, {"user_id": "u15"}, stop),
        stop_event=stop,
        system_prompt="You are helpful.",
    )

    messages = call_mcp._build_messages(opening=True)

    assert messages == [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": ""},
    ]
    call_mcp.close()


def test_call_mcp_inject_is_folded_into_leading_system_message() -> None:
    stop = threading.Event()
    call_mcp = CallMcp(
        transcriber=FakeTranscriber(),
        llm=FakeLlmClient(),
        tts=FakeTtsSynthesizer(),
        downlink=CallerAudioSender(_RecordingSocket(), b"\x10" * 16, {"user_id": "u16"}, stop),
        stop_event=stop,
        system_prompt="You are helpful.",
        inject_mode="system",
    )
    call_mcp._messages = [
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "How are you?"},
    ]
    call_mcp._inject_notes = ["Say goodbye now"]

    messages = call_mcp._build_messages()

    assert [msg["role"] for msg in messages] == ["system", "assistant", "user"]
    assert "You are helpful." in messages[0]["content"]
    assert "Say goodbye now" in messages[0]["content"]
    assert messages[1] == {"role": "assistant", "content": "Hello"}
    assert messages[2] == {"role": "user", "content": "How are you?"}
    call_mcp.close()


def test_call_mcp_inject_user_mode_wraps_latest_user_turn() -> None:
    stop = threading.Event()
    call_mcp = CallMcp(
        transcriber=FakeTranscriber(),
        llm=FakeLlmClient(),
        tts=FakeTtsSynthesizer(),
        downlink=CallerAudioSender(_RecordingSocket(), b"\x11" * 16, {"user_id": "u17"}, stop),
        stop_event=stop,
        system_prompt="You are helpful.",
        inject_mode="user",
    )
    call_mcp._messages = [
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "How are you?"},
    ]
    call_mcp._inject_notes = ["Say goodbye now"]

    messages = call_mcp._build_messages()

    assert [msg["role"] for msg in messages] == ["system", "assistant", "user"]
    assert messages[0]["content"] == "You are helpful."
    assert messages[1] == {"role": "assistant", "content": "Hello"}
    assert "Follow the instructions below" in messages[2]["content"]
    assert "- Say goodbye now" in messages[2]["content"]
    assert "Question: How are you?" in messages[2]["content"]
    assert call_mcp._messages[-1]["content"] == "How are you?"
    call_mcp.close()


def test_call_mcp_inject_user_mode_does_not_pollute_redis_caller_transcript() -> None:
    store = _FakeContextStore()
    stop = threading.Event()
    transcriber = FakeTranscriber()
    call_mcp = CallMcp(
        transcriber=transcriber,
        llm=FakeLlmClient(),
        tts=FakeTtsSynthesizer(),
        downlink=CallerAudioSender(_RecordingSocket(), b"\x12" * 16, {"user_id": "u18"}, stop),
        stop_event=stop,
        context_store=store,
        inject_mode="user",
    )
    call_mcp.start({"user_id": "u18", "sip_call_id": "sip-call-user-inject"})
    call_mcp.inject_system_context("Say goodbye now")
    transcriber.emit_final("How are you?")

    transcript = json.loads(store.fields["transcript"])
    assert transcript[-1] == {"speaker": "caller", "text": "How are you?"}
    assert transcript[-2] == {"speaker": "you", "text": "Say goodbye now"}

    messages = call_mcp._build_messages()
    assert "Question: How are you?" in messages[-1]["content"]
    assert "Follow the instructions below" in messages[-1]["content"]
    call_mcp.close()


def test_call_mcp_inject_user_mode_consumed_after_commit() -> None:
    stop = threading.Event()
    call_mcp = CallMcp(
        transcriber=FakeTranscriber(),
        llm=FakeLlmClient(),
        tts=FakeTtsSynthesizer(),
        downlink=CallerAudioSender(_RecordingSocket(), b"\x13" * 16, {"user_id": "u19"}, stop),
        stop_event=stop,
        system_prompt="You are helpful.",
        inject_mode="user",
    )
    call_mcp._messages = [
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "How are you?"},
    ]
    call_mcp._inject_notes = ["Say goodbye now"]

    wrapped = call_mcp._build_messages(generation_id=1)
    assert "Follow the instructions below" in wrapped[-1]["content"]

    call_mcp._commit_assistant_turn(1, "I'm fine, thanks.")
    assert call_mcp._inject_notes == []
    assert "Follow the instructions below" in call_mcp._messages[1]["content"]
    assert "Question: How are you?" in call_mcp._messages[1]["content"]

    call_mcp._messages.append({"role": "user", "content": "What's next?"})

    plain = call_mcp._build_messages(generation_id=2)
    assert plain[-1]["content"] == "What's next?"
    assert "Follow the instructions below" in plain[2]["content"]
    call_mcp.close()


def test_call_mcp_inject_user_mode_second_inject_wraps_only_next_turn() -> None:
    stop = threading.Event()
    call_mcp = CallMcp(
        transcriber=FakeTranscriber(),
        llm=FakeLlmClient(),
        tts=FakeTtsSynthesizer(),
        downlink=CallerAudioSender(_RecordingSocket(), b"\x14" * 16, {"user_id": "u20"}, stop),
        stop_event=stop,
        system_prompt="You are helpful.",
        inject_mode="user",
    )
    call_mcp._messages = [
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "First question"},
    ]
    call_mcp._inject_notes = ["First instruction"]
    call_mcp._build_messages(generation_id=1)
    call_mcp._commit_assistant_turn(1, "First reply")
    assert call_mcp._inject_notes == []
    assert "Question: First question" in call_mcp._messages[1]["content"]

    call_mcp._messages.append({"role": "user", "content": "Second question"})
    call_mcp.inject_system_context("Second instruction")

    wrapped = call_mcp._build_messages(generation_id=2)
    assert "- Second instruction" in wrapped[-1]["content"]
    assert "Question: Second question" in wrapped[-1]["content"]
    assert "First instruction" not in wrapped[-1]["content"]
    assert "Follow the instructions below" in wrapped[2]["content"]

    call_mcp._commit_assistant_turn(2, "Second reply")
    assert call_mcp._inject_notes == []
    assert "Question: Second question" in call_mcp._messages[3]["content"]

    call_mcp._messages.append({"role": "user", "content": "Third question"})
    plain = call_mcp._build_messages(generation_id=3)
    assert plain[-1]["content"] == "Third question"
    call_mcp.close()


def test_call_mcp_inject_user_mode_cancel_without_commit_keeps_notes() -> None:
    stop = threading.Event()
    call_mcp = CallMcp(
        transcriber=FakeTranscriber(),
        llm=FakeLlmClient(),
        tts=FakeTtsSynthesizer(),
        downlink=CallerAudioSender(_RecordingSocket(), b"\x15" * 16, {"user_id": "u21"}, stop),
        stop_event=stop,
        system_prompt="You are helpful.",
        inject_mode="user",
    )
    call_mcp._messages = [
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "How are you?"},
    ]
    call_mcp._inject_notes = ["Say goodbye now"]
    call_mcp._generation_id = 1

    call_mcp._build_messages(generation_id=1)
    assert call_mcp._inject_notes == ["Say goodbye now"]
    assert call_mcp._generation_user_inject_counts[1] == 1

    call_mcp._cancel_generation(commit_partial=False)
    assert call_mcp._inject_notes == ["Say goodbye now"]

    # Superseded without commit — same as _start_generation abandoning the prior turn.
    call_mcp._generation_user_inject_counts.pop(1, None)
    call_mcp._generation_user_inject_wrapped.pop(1, None)
    call_mcp._generation_id = 2

    wrapped = call_mcp._build_messages(generation_id=2)
    assert "Follow the instructions below" in wrapped[-1]["content"]
    assert call_mcp._inject_notes == ["Say goodbye now"]
    call_mcp.close()


def test_call_mcp_inject_user_mode_commit_partial_consumes_notes() -> None:
    stop = threading.Event()
    call_mcp = CallMcp(
        transcriber=FakeTranscriber(),
        llm=FakeLlmClient(),
        tts=FakeTtsSynthesizer(),
        downlink=CallerAudioSender(_RecordingSocket(), b"\x16" * 16, {"user_id": "u22"}, stop),
        stop_event=stop,
        system_prompt="You are helpful.",
        inject_mode="user",
    )
    call_mcp._messages = [
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "How are you?"},
    ]
    call_mcp._inject_notes = ["Say goodbye now"]

    call_mcp._build_messages(generation_id=1)
    call_mcp._generation_id = 1
    call_mcp._streaming_generation_id = 1
    call_mcp._streaming_assistant_text = "Partial reply"
    call_mcp._cancel_generation(commit_partial=True)

    assert call_mcp._inject_notes == []
    assert "Follow the instructions below" in call_mcp._messages[1]["content"]
    call_mcp.close()
