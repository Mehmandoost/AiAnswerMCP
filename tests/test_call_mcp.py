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
        self.updates: list[tuple[bytes, dict[str, str]]] = []
        self.fields: dict[str, str] = {}

    def update_fields(self, call_uuid: bytes, mapping: Mapping[str, str]) -> None:
        snapshot = dict(mapping)
        self.updates.append((call_uuid, snapshot))
        self.fields.update(snapshot)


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

    call_mcp = CallMcp(
        transcriber=transcriber,
        llm=FakeLlmClient(["Hi, ", "how can I help?"]),
        tts=tts,
        downlink=downlink,
        stop_event=stop,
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
    call_mcp.start({"user_id": "u10"})
    assert store.fields["transcript"]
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
    assert "usage" not in store.fields

    # Caller turn must have been published before the assistant completed.
    caller_seen_before_assistant = False
    for _uuid, mapping in store.updates:
        assert _uuid == call_uuid
        if "transcript" not in mapping:
            continue
        turns = json.loads(mapping["transcript"])
        if len(turns) == 2 and turns[1]["speaker"] == "caller":
            caller_seen_before_assistant = True
            break
    assert caller_seen_before_assistant

    call_mcp.close()
    usage = json.loads(store.fields["usage"])
    assert set(usage) == {"stt", "tts", "llm"}
    assert "provider" in usage["stt"]
    assert "provider" in usage["tts"]
    assert "provider" in usage["llm"]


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
