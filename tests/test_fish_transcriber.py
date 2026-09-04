"""Tests for Fish batch STT transcriber."""

from __future__ import annotations

import time
from dataclasses import dataclass

from transcription.base import TranscriberCallbacks
from transcription.fish import FishAudioTranscriber, MIN_UTTERANCE_BYTES


@dataclass
class _AsrResult:
    text: str
    duration: float = 0.0
    credits_used: int | None = None


class _FakeAsrClient:
    def __init__(self) -> None:
        self.requests: list[bytes] = []
        self.last_language: str | None = None

    def transcribe(self, *, audio: bytes, language: str | None = None) -> _AsrResult:
        self.last_language = language
        self.requests.append(audio)
        return _AsrResult(text="hello world", duration=2.5, credits_used=3)


class _FakeFishClient:
    def __init__(self) -> None:
        self.asr = _FakeAsrClient()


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


def _feed_utterance(transcriber: FishAudioTranscriber) -> None:
    for _ in range(5):
        transcriber.feed(_speech_frame())
    for _ in range(3):
        transcriber.feed(_silence_frame())


def test_fish_transcriber_emits_batch_result_after_speech_end() -> None:
    fish = _FakeFishClient()
    transcripts, callbacks = _callbacks()
    transcriber = FishAudioTranscriber(
        api_key="test-key",
        fish_client=fish,  # type: ignore[arg-type]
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
    assert len(fish.asr.requests) == 1


def test_fish_transcriber_passes_asr_language_hint() -> None:
    fish = _FakeFishClient()
    _, callbacks = _callbacks()
    transcriber = FishAudioTranscriber(
        api_key="test-key",
        fish_client=fish,  # type: ignore[arg-type]
        language="fa",
        vad=_test_vad(),
    )
    transcriber.start({}, callbacks)
    _feed_utterance(transcriber)

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if fish.asr.requests:
            break
        time.sleep(0.05)

    transcriber.close()
    assert fish.asr.last_language == "fa"


def test_fish_transcriber_context_language_overrides_hint() -> None:
    fish = _FakeFishClient()
    _, callbacks = _callbacks()
    transcriber = FishAudioTranscriber(
        api_key="test-key",
        fish_client=fish,  # type: ignore[arg-type]
        language="en",
        vad=_test_vad(),
    )
    transcriber.start({"locale": "fa-IR"}, callbacks)
    _feed_utterance(transcriber)

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if fish.asr.requests:
            break
        time.sleep(0.05)

    transcriber.close()
    assert fish.asr.last_language == "fa"


def test_fish_transcriber_buffers_only_during_speech() -> None:
    fish = _FakeFishClient()
    transcripts, callbacks = _callbacks()
    transcriber = FishAudioTranscriber(
        api_key="test-key",
        fish_client=fish,  # type: ignore[arg-type]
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
        if fish.asr.requests:
            break
        time.sleep(0.05)

    transcriber.close()
    assert transcripts == [("hello world", True)]
    assert len(fish.asr.requests) == 1
    assert len(fish.asr.requests[0]) < MIN_UTTERANCE_BYTES * 20


def test_fish_transcriber_usage_aggregates_duration() -> None:
    fish = _FakeFishClient()
    transcripts, callbacks = _callbacks()
    transcriber = FishAudioTranscriber(
        api_key="test-key",
        fish_client=fish,  # type: ignore[arg-type]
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
    assert usage == {
        "provider": "fish",
        "model": "transcribe-1",
        "usage": {
            "requests": 1,
            "duration_secs": 2.5,
            "credits_used": 3,
        },
    }
    assert transcripts == [("hello world", True)]
