"""Tests for OpenAI batch STT transcriber."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from transcription.base import TranscriberCallbacks
from transcription.openai import MIN_UTTERANCE_BYTES, OpenAiTranscriber


@dataclass
class _TokenUsageDetails:
    audio_tokens: int
    text_tokens: int


@dataclass
class _TokenUsage:
    type: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    input_token_details: _TokenUsageDetails | None = None


@dataclass
class _DurationUsage:
    type: str
    seconds: float


@dataclass
class _AsrResult:
    text: str
    usage: _TokenUsage | _DurationUsage | None = None


class _FakeTranscriptions:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> _AsrResult:
        self.requests.append(kwargs)
        return _AsrResult(text="hello world")


class _FakeAudio:
    def __init__(self) -> None:
        self.transcriptions = _FakeTranscriptions()


class _FakeOpenAiClient:
    def __init__(self) -> None:
        self.audio = _FakeAudio()


class _StubVad:
    """Deterministic VAD stand-in for transcriber unit tests."""

    def __init__(
        self,
        *,
        speech_threshold: float = 100.0,
        silence_frames: int = 3,
        min_speech_frames: int = 2,
    ) -> None:
        self._speech_threshold = speech_threshold
        self._silence_frames = silence_frames
        self._min_speech_frames = min_speech_frames
        self._in_speech = False
        self._speech_frame_count = 0
        self._silence_count = 0

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def process(self, pcm: bytes) -> tuple[bool, bool]:
        if not pcm:
            return False, False
        rms = max(
            abs(int.from_bytes(pcm[i : i + 2], "little", signed=True))
            for i in range(0, len(pcm), 2)
        )
        is_speech = rms >= self._speech_threshold

        speech_started = False
        speech_ended = False

        if is_speech:
            self._silence_count = 0
            if not self._in_speech:
                self._speech_frame_count += 1
                if self._speech_frame_count >= self._min_speech_frames:
                    self._in_speech = True
                    speech_started = True
            else:
                self._speech_frame_count = self._min_speech_frames
        else:
            self._speech_frame_count = 0
            if self._in_speech:
                self._silence_count += 1
                if self._silence_count >= self._silence_frames:
                    self._in_speech = False
                    self._silence_count = 0
                    speech_ended = True

        return speech_started, speech_ended

    def reset(self) -> None:
        self._in_speech = False
        self._speech_frame_count = 0
        self._silence_count = 0


def _test_vad() -> _StubVad:
    return _StubVad(speech_threshold=100.0, silence_frames=3, min_speech_frames=2)


def _speech_frame() -> bytes:
    return b"\xff\x7f" * 160


def _silence_frame() -> bytes:
    return b"\x00\x00" * 160


def _callbacks() -> tuple[list[tuple[str, bool]], TranscriberCallbacks]:
    transcripts: list[tuple[str, bool]] = []

    def on_text(text: str, is_final: bool) -> None:
        transcripts.append((text, is_final))

    return transcripts, TranscriberCallbacks(on_text=on_text, on_speech_start=lambda: None)


def _feed_utterance(transcriber: OpenAiTranscriber) -> None:
    for _ in range(5):
        transcriber.feed(_speech_frame())
    for _ in range(3):
        transcriber.feed(_silence_frame())


def test_openai_transcriber_emits_batch_result_after_speech_end() -> None:
    client = _FakeOpenAiClient()
    transcripts, callbacks = _callbacks()
    transcriber = OpenAiTranscriber(
        client,  # type: ignore[arg-type]
        vad=_test_vad(),
    )
    transcriber.start({}, callbacks)
    _feed_utterance(transcriber)

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if transcripts:
            break
        time.sleep(0.05)

    transcriber.close()
    assert transcripts == [("hello world", True)]
    assert len(client.audio.transcriptions.requests) == 1
    request = client.audio.transcriptions.requests[0]
    assert request["model"] == "gpt-4o-mini-transcribe"
    assert "language" not in request


def test_openai_transcriber_passes_language_hint() -> None:
    client = _FakeOpenAiClient()
    _, callbacks = _callbacks()
    transcriber = OpenAiTranscriber(
        client,  # type: ignore[arg-type]
        language="fa",
        vad=_test_vad(),
    )
    transcriber.start({}, callbacks)
    _feed_utterance(transcriber)

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if client.audio.transcriptions.requests:
            break
        time.sleep(0.05)

    transcriber.close()
    assert client.audio.transcriptions.requests[0]["language"] == "fa"


def test_openai_transcriber_context_language_overrides_hint() -> None:
    client = _FakeOpenAiClient()
    _, callbacks = _callbacks()
    transcriber = OpenAiTranscriber(
        client,  # type: ignore[arg-type]
        language="en",
        vad=_test_vad(),
    )
    transcriber.start({"locale": "fa-IR"}, callbacks)
    _feed_utterance(transcriber)

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if client.audio.transcriptions.requests:
            break
        time.sleep(0.05)

    transcriber.close()
    assert client.audio.transcriptions.requests[0]["language"] == "fa"


def test_openai_transcriber_buffers_only_during_speech() -> None:
    client = _FakeOpenAiClient()
    transcripts, callbacks = _callbacks()
    transcriber = OpenAiTranscriber(
        client,  # type: ignore[arg-type]
        vad=_test_vad(),
    )
    transcriber.start({}, callbacks)

    for _ in range(50):
        transcriber.feed(_silence_frame())
    for _ in range(5):
        transcriber.feed(_speech_frame())
    for _ in range(3):
        transcriber.feed(_silence_frame())

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if client.audio.transcriptions.requests:
            break
        time.sleep(0.05)

    transcriber.close()
    assert transcripts == [("hello world", True)]
    assert len(client.audio.transcriptions.requests) == 1
    audio_file = client.audio.transcriptions.requests[0]["file"]
    assert len(audio_file.getvalue()) < MIN_UTTERANCE_BYTES * 20


def test_openai_transcriber_usage_aggregates_token_usage() -> None:
    client = _FakeOpenAiClient()
    client.audio.transcriptions.create = lambda **kwargs: _AsrResult(  # type: ignore[method-assign]
        text="hello",
        usage=_TokenUsage(
            type="tokens",
            input_tokens=100,
            output_tokens=10,
            total_tokens=110,
            input_token_details=_TokenUsageDetails(audio_tokens=90, text_tokens=10),
        ),
    )
    _, callbacks = _callbacks()
    transcriber = OpenAiTranscriber(
        client,  # type: ignore[arg-type]
        model="gpt-4o-mini-transcribe",
        vad=_test_vad(),
    )
    transcriber.start({}, callbacks)
    _feed_utterance(transcriber)

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if transcriber.usage()["usage"].get("requests"):
            break
        time.sleep(0.05)

    transcriber.close()
    usage = transcriber.usage()
    assert usage["provider"] == "openai"
    assert usage["model"] == "gpt-4o-mini-transcribe"
    assert usage["usage"] == {
        "requests": 1,
        "type": "tokens",
        "input_tokens": 100.0,
        "output_tokens": 10.0,
        "total_tokens": 110.0,
        "audio_tokens": 90.0,
        "text_tokens": 10.0,
    }


def test_openai_transcriber_usage_aggregates_duration_usage() -> None:
    client = _FakeOpenAiClient()
    client.audio.transcriptions.create = lambda **kwargs: _AsrResult(  # type: ignore[method-assign]
        text="hello",
        usage=_DurationUsage(type="duration", seconds=4.2),
    )
    _, callbacks = _callbacks()
    transcriber = OpenAiTranscriber(
        client,  # type: ignore[arg-type]
        model="whisper-1",
        vad=_test_vad(),
    )
    transcriber.start({}, callbacks)
    _feed_utterance(transcriber)

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if transcriber.usage()["usage"].get("requests"):
            break
        time.sleep(0.05)

    transcriber.close()
    usage = transcriber.usage()
    assert usage["provider"] == "openai"
    assert usage["model"] == "whisper-1"
    assert usage["usage"] == {
        "requests": 1,
        "type": "duration",
        "seconds": 4.2,
    }
