"""Tests for thinking-filler mode while waiting for LLM tokens."""

from __future__ import annotations

import threading
import time

from audio.downlink import CallerAudioSender
from mcp.call_mcp import CallMcp
from mcp.factory import CallMcpFactory, settings_from_env
from tests.fakes import FakeLlmClient, FakeTranscriber, FakeTtsSynthesizer
from tests.test_call_mcp import _RecordingSocket
from tests.test_factory import _settings


def _call_mcp(
    *,
    llm: FakeLlmClient,
    tts: FakeTtsSynthesizer | None = None,
    transcriber: FakeTranscriber | None = None,
    delay_ms: int = 50,
    filler_text: str = "hmmm",
    immediate: bool = False,
) -> tuple[CallMcp, threading.Event, FakeTtsSynthesizer, FakeTranscriber]:
    stop = threading.Event()
    tts = tts or FakeTtsSynthesizer()
    transcriber = transcriber or FakeTranscriber()
    call_mcp = CallMcp(
        transcriber=transcriber,
        llm=llm,
        tts=tts,
        downlink=CallerAudioSender(
            _RecordingSocket(), b"\x01" * 16, {"user_id": "u-filler"}, stop
        ),
        stop_event=stop,
        thinking_filler_enabled=True,
        thinking_filler_delay_ms=delay_ms,
        thinking_filler_immediate=immediate,
        thinking_filler_text=filler_text,
    )
    return call_mcp, stop, tts, transcriber


def test_opening_turn_skips_thinking_filler() -> None:
    llm = FakeLlmClient(first_token_delay=0.5)
    tts = FakeTtsSynthesizer()
    call_mcp, stop, tts, transcriber = _call_mcp(llm=llm, tts=tts, delay_ms=30)
    call_mcp.start({"user_id": "u-filler"})
    call_mcp.on_greeting_finished()
    time.sleep(0.7)
    call_mcp.close()

    assert llm.stream_call_count >= 1
    assert "hmmm" not in tts.streamed_texts
    assert any("Hello" in t or "there" in t for t in tts.streamed_texts)


def test_reply_turn_slow_llm_plays_filler_then_reply() -> None:
    llm = FakeLlmClient(first_token_delay=0.25)
    tts = FakeTtsSynthesizer()
    call_mcp, stop, tts, transcriber = _call_mcp(llm=llm, tts=tts, delay_ms=50)
    call_mcp.start({"user_id": "u-filler"})
    call_mcp.on_greeting_finished()
    time.sleep(1.0)
    texts_before_reply = len(tts.streamed_texts)
    transcriber.emit_final("What time is it?")
    time.sleep(1.0)
    call_mcp.close()

    reply_streams = tts.streamed_texts[texts_before_reply:]
    assert reply_streams[0] == "hmmm"
    assert any("Hello" in t or "there" in t for t in reply_streams[1:])


def test_reply_turn_fast_llm_skips_filler() -> None:
    llm = FakeLlmClient(first_token_delay=0.0)
    tts = FakeTtsSynthesizer()
    call_mcp, stop, tts, transcriber = _call_mcp(llm=llm, tts=tts, delay_ms=200)
    call_mcp.start({"user_id": "u-filler"})
    call_mcp.on_greeting_finished()
    time.sleep(0.5)
    transcriber.emit_final("Hi")
    time.sleep(0.5)
    call_mcp.close()

    assert "hmmm" not in tts.streamed_texts


def test_no_second_filler_after_first_playback() -> None:
    llm = FakeLlmClient(tokens=[], first_token_delay=0.0)
    tts = FakeTtsSynthesizer()
    call_mcp, stop, tts, transcriber = _call_mcp(llm=llm, tts=tts, delay_ms=30)
    call_mcp.start({"user_id": "u-filler"})
    call_mcp.on_greeting_finished()
    time.sleep(0.5)
    transcriber.emit_final("Hello?")
    time.sleep(0.5)
    call_mcp.close()

    assert tts.streamed_texts.count("hmmm") == 1


def test_vad_during_wait_skips_filler() -> None:
    llm = FakeLlmClient(first_token_delay=0.5)
    tts = FakeTtsSynthesizer()
    transcriber = FakeTranscriber()
    call_mcp, stop, tts, transcriber = _call_mcp(
        llm=llm, tts=tts, transcriber=transcriber, delay_ms=80
    )
    call_mcp.start({"user_id": "u-filler"})
    call_mcp.on_greeting_finished()
    time.sleep(0.3)
    transcriber.emit_final("First question")
    time.sleep(0.05)
    transcriber.emit_speech_start()
    time.sleep(0.6)
    call_mcp.close()

    assert "hmmm" not in tts.streamed_texts


def test_immediate_filler_ignores_delay() -> None:
    llm = FakeLlmClient(first_token_delay=0.4)
    tts = FakeTtsSynthesizer()
    call_mcp, stop, tts, transcriber = _call_mcp(
        llm=llm, tts=tts, delay_ms=5000, immediate=True
    )
    call_mcp.start({"user_id": "u-filler"})
    call_mcp.on_greeting_finished()
    time.sleep(0.3)
    transcriber.emit_final("What time is it?")
    time.sleep(0.8)
    call_mcp.close()

    reply_streams = [text for text in tts.streamed_texts if text == "hmmm"]
    assert reply_streams == ["hmmm"]


def test_factory_passes_thinking_filler_settings(monkeypatch) -> None:
    monkeypatch.setenv("THINKING_FILLER", "on")
    monkeypatch.setenv("THINKING_FILLER_DELAY_MS", "1500")
    monkeypatch.setenv("THINKING_FILLER_IMMEDIATE", "on")
    monkeypatch.setenv("THINKING_FILLER_TEXT", "well")
    settings = settings_from_env()
    assert settings.thinking_filler == "on"
    assert settings.thinking_filler_delay_ms == 1500
    assert settings.thinking_filler_immediate is True
    assert settings.thinking_filler_text == "well"

    factory = CallMcpFactory(
        _settings(
            thinking_filler="on",
            thinking_filler_delay_ms=999,
            thinking_filler_immediate=True,
        )
    )
    stop = threading.Event()
    downlink = CallerAudioSender(_RecordingSocket(), b"\x01" * 16, {}, stop)
    call_mcp = factory.create(downlink, stop)
    assert call_mcp._thinking_filler_enabled is True
    assert call_mcp._thinking_filler_delay_ms == 999
    assert call_mcp._thinking_filler_immediate is True
