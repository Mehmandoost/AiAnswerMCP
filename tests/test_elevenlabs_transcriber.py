"""Tests for ElevenLabs Scribe language pinning."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

import pytest
import wave

from transcription.barge_in import BargeInVad
from transcription.base import TranscriberCallbacks
from transcription.elevenlabs import (
    ElevenLabsTranscriber,
    UPLINK_RATE,
    _build_debug_audio_path,
    _build_sent_audio_path,
    _chunk_duration_secs,
    _error_event_name,
    _normalize_elevenlabs_language,
    _pcm_rms,
    _pop_send_chunks,
    _save_label_from_context,
    _session_error_message,
    _transcript_text,
)


class _DummyClient:
    pass


def test_normalize_language_strips_region_and_lowercases() -> None:
    assert _normalize_elevenlabs_language("fa") == "fa"
    assert _normalize_elevenlabs_language("FA") == "fa"
    assert _normalize_elevenlabs_language("fa-IR") == "fa"
    assert _normalize_elevenlabs_language("fas") == "fas"


def test_normalize_other_languages_keeps_base_code() -> None:
    assert _normalize_elevenlabs_language("en-US") == "en"
    assert _normalize_elevenlabs_language("por") == "por"
    assert _normalize_elevenlabs_language("") is None
    assert _normalize_elevenlabs_language(None) is None


def test_realtime_options_include_configured_language_code() -> None:
    transcriber = ElevenLabsTranscriber(
        _DummyClient(),  # type: ignore[arg-type]
        language_code="fas",
    )
    options = transcriber._realtime_options()
    assert options["language_code"] == "fas"


def test_realtime_options_omit_language_when_unset() -> None:
    transcriber = ElevenLabsTranscriber(_DummyClient())  # type: ignore[arg-type]
    options = transcriber._realtime_options()
    assert "language_code" not in options
    assert options["filter_background_audio"] is True


def test_realtime_options_can_disable_background_filter() -> None:
    transcriber = ElevenLabsTranscriber(
        _DummyClient(),  # type: ignore[arg-type]
        filter_background_audio=False,
    )
    options = transcriber._realtime_options()
    assert "filter_background_audio" not in options


def test_context_locale_overrides_configured_language() -> None:
    transcriber = ElevenLabsTranscriber(
        _DummyClient(),  # type: ignore[arg-type]
        language_code="eng",
    )
    transcriber._apply_context_language({"locale": "fa-IR"})
    assert transcriber._language_code == "fa"
    assert transcriber._realtime_options()["language_code"] == "fa"


def test_pop_send_chunks_batches_to_min_bytes() -> None:
    buffer = bytearray(b"a" * 500)
    chunks = _pop_send_chunks(buffer, 200)
    assert chunks == [b"a" * 200, b"a" * 200]
    assert bytes(buffer) == b"a" * 100
    flushed = _pop_send_chunks(buffer, 200, flush=True)
    assert flushed == [b"a" * 100]
    assert not buffer


def test_chunk_duration_matches_pcm16_mono() -> None:
    chunk = b"\x00\x00" * 800  # 100 ms at 8 kHz
    assert _chunk_duration_secs(chunk) == 0.1


def test_elevenlabs_transcriber_usage_reports_sent_audio() -> None:
    transcriber = ElevenLabsTranscriber(
        _DummyClient(),  # type: ignore[arg-type]
        model_id="scribe_v2_realtime",
    )
    transcriber._bytes_sent = UPLINK_RATE * 2 * 5
    assert transcriber.usage() == {
        "provider": "elevenlabs",
        "model": "scribe_v2_realtime",
        "usage": {
            "audio_secs": 5.0,
            "bytes_sent": UPLINK_RATE * 2 * 5,
        },
    }


def test_local_vad_barge_in_emits_speech_start_while_busy() -> None:
    speech_starts: list[int] = []

    class _Vad:
        def __init__(self) -> None:
            self.calls = 0

        def process(self, pcm: bytes) -> tuple[bool, bool]:
            _ = pcm
            self.calls += 1
            return (self.calls >= 2), False

        def reset(self) -> None:
            self.calls = 0

    transcriber = ElevenLabsTranscriber(
        _DummyClient(),  # type: ignore[arg-type]
        barge_in_vad=BargeInVad(engine=_Vad()),
    )
    transcriber.start(
        {"user_id": "u1"},
        TranscriberCallbacks(
            on_text=lambda _t, _f: None,
            on_speech_start=lambda: speech_starts.append(1),
        ),
    )
    try:
        frame = b"\x00\x80" * 160
        transcriber.feed(frame)
        assert speech_starts == []

        transcriber.set_assistant_busy(True)
        transcriber.feed(frame)
        assert speech_starts == []
        transcriber.feed(frame)
        assert speech_starts == [1]
        # Only once per busy period.
        transcriber.feed(frame)
        assert speech_starts == [1]
    finally:
        transcriber.close()


def test_pcm_rms_detects_silence_and_signal() -> None:
    assert _pcm_rms(b"\x00\x00" * 160) == 0.0
    loud = b"\x00\x80" * 160  # -32768 in LE int16
    assert _pcm_rms(loud) == pytest.approx(32768.0, rel=0.01)


def test_session_error_message_prefers_error_field() -> None:
    message = _session_error_message(
        "quota_exceeded",
        {"message_type": "quota_exceeded", "error": "You have exceeded your quota."},
    )
    assert message == "ElevenLabs quota_exceeded: You have exceeded your quota."


def test_error_event_name_reads_message_type() -> None:
    assert _error_event_name({"message_type": "auth_error"}) == "auth_error"
    assert _error_event_name({}) == "error"


def test_feed_blocks_until_queue_has_space() -> None:
    transcriber = ElevenLabsTranscriber(_DummyClient())  # type: ignore[arg-type]
    first = b"\x01" * 320
    second = b"\x02" * 320
    transcriber._audio_queue = __import__("queue").Queue(maxsize=1)
    transcriber.feed(first)

    def release() -> None:
        time.sleep(0.05)
        transcriber._audio_queue.get_nowait()

    threading.Thread(target=release, daemon=True).start()
    transcriber.feed(second)
    pending = transcriber._audio_queue.get_nowait()
    assert pending == second


def test_send_audio_drains_backlog_without_realtime_throttle() -> None:
    transcriber = ElevenLabsTranscriber(_DummyClient())  # type: ignore[arg-type]
    sent: list[bytes] = []

    class _Conn:
        async def send(self, data: dict[str, str]) -> None:
            import base64

            sent.append(base64.b64decode(data["audio_base_64"]))

    ready = asyncio.Event()
    failed = asyncio.Event()
    ready.set()
    for _ in range(10):
        transcriber.feed(b"\x03\x04" * 160)
    transcriber._audio_queue.put(None)

    async def _run() -> None:
        await transcriber._send_audio(_Conn(), ready, failed)

    asyncio.run(_run())
    assert sum(len(chunk) for chunk in sent) == 3200


def test_send_audio_keeps_live_frames_while_polling() -> None:
    """Live uplink must not vanish when the send loop polls an empty queue.

    The old wait_for(to_thread(queue.get)) path cancelled the await on timeout
    while the worker thread kept blocking on get(), so orphaned getters stole
    frames and _sent stayed nearly empty while _fed looked fine.
    """
    import base64

    transcriber = ElevenLabsTranscriber(_DummyClient())  # type: ignore[arg-type]
    sent: list[bytes] = []
    frame = b"\x05\x06" * 160
    n_frames = 40

    class _Conn:
        async def send(self, data: dict[str, str]) -> None:
            sent.append(base64.b64decode(data["audio_base_64"]))

    ready = asyncio.Event()
    failed = asyncio.Event()
    ready.set()

    def producer() -> None:
        for _ in range(n_frames):
            # Leave the queue empty often enough to force poll timeouts.
            time.sleep(0.03)
            transcriber.feed(frame)
        transcriber._audio_queue.put(None)

    async def _run() -> None:
        thread = threading.Thread(target=producer, daemon=True)
        thread.start()
        await transcriber._send_audio(_Conn(), ready, failed)
        thread.join(timeout=5)

    asyncio.run(_run())
    assert sum(len(chunk) for chunk in sent) == n_frames * len(frame)


def test_transcript_text_accepts_text_or_transcript_keys() -> None:
    assert _transcript_text({"text": " سلام "}) == "سلام"
    assert _transcript_text({"transcript": "hello"}) == "hello"
    assert _transcript_text({}) == ""


def test_save_label_from_context() -> None:
    label = _save_label_from_context(
        {
            "call_uuid": "abc123",
            "user_id": "42",
            "remote_user": "1001",
        }
    )
    assert label == "abc123_42_1001"


def test_build_sent_audio_path_uses_label() -> None:
    path = _build_sent_audio_path("/tmp/uplink", "uuid_user_remote")
    assert path.parent == Path("/tmp/uplink")
    assert path.name.endswith("_uuid_user_remote_sent.wav")


def test_build_debug_audio_path_uses_kind() -> None:
    path = _build_debug_audio_path("/tmp/uplink", "uuid_user_remote", "fed")
    assert path.parent == Path("/tmp/uplink")
    assert path.name.endswith("_uuid_user_remote_fed.wav")


def test_close_saves_fed_and_sent_audio_wav(tmp_path: Path) -> None:
    transcriber = ElevenLabsTranscriber(
        _DummyClient(),  # type: ignore[arg-type]
        save_sent_audio=True,
        save_sent_audio_dir=str(tmp_path),
    )
    transcriber._save_label = _save_label_from_context(
        {"call_uuid": "deadbeef", "user_id": "7", "remote_user": "1001"}
    )
    fed_chunk = b"\x01\x00" * 320
    sent_chunk = b"\x02\x00" * 800
    with transcriber._debug_pcm_lock:
        transcriber._fed_pcm.extend(fed_chunk)
        transcriber._sent_pcm.extend(sent_chunk)
    transcriber._persist_debug_audio()

    fed_files = list(tmp_path.glob("*_fed.wav"))
    sent_files = list(tmp_path.glob("*_sent.wav"))
    assert len(fed_files) == 1
    assert len(sent_files) == 1
    with wave.open(str(fed_files[0]), "rb") as wav:
        assert wav.getframerate() == UPLINK_RATE
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.readframes(wav.getnframes()) == fed_chunk
    with wave.open(str(sent_files[0]), "rb") as wav:
        assert wav.getframerate() == UPLINK_RATE
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.readframes(wav.getnframes()) == sent_chunk


class _DummyCallbacks:
    def on_text(self, text: str, is_final: bool) -> None:
        _ = (text, is_final)

    def on_speech_start(self) -> None:
        return


class _HangingRealtimeClient:
    class _SpeechToText:
        class _Realtime:
            async def connect(self, _options: object) -> object:
                await asyncio.Event().wait()

        realtime = _Realtime()

    speech_to_text = _SpeechToText()


def test_close_exits_background_thread_without_loop_stop_error() -> None:
    transcriber = ElevenLabsTranscriber(_HangingRealtimeClient())  # type: ignore[arg-type]
    errors: list[BaseException] = []

    def record_error(args: threading.ExceptHookArgs) -> None:
        if args.thread is transcriber._thread:
            errors.append(args.exc_value)

    previous_hook = threading.excepthook
    threading.excepthook = record_error
    try:
        transcriber.start({}, _DummyCallbacks())
        assert transcriber._thread is not None
        transcriber._thread.join(timeout=0.5)
        transcriber.close()
        assert transcriber._thread is not None
        assert not transcriber._thread.is_alive()
    finally:
        threading.excepthook = previous_hook

    assert errors == []
