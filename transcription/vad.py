"""WebRTC voice-activity detection for telephony PCM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from audiosocket_protocol import AUDIO_8K_FRAME_BYTES

TELEPHONY_RATE = 8000
FRAME_MS = 20


@dataclass(frozen=True)
class VadSettings:
    """Tunable WebRTC VAD parameters for utterance segmentation or barge-in."""

    mode: int = 2
    sample_rate: int = TELEPHONY_RATE
    frame_ms: int = FRAME_MS
    silence_ms: int = 400
    min_speech_ms: int = 100

    @property
    def frame_bytes(self) -> int:
        return int(self.sample_rate * self.frame_ms / 1000) * 2

    @property
    def silence_frames(self) -> int:
        return max(1, self.silence_ms // self.frame_ms)

    @property
    def min_speech_frames(self) -> int:
        return max(1, self.min_speech_ms // self.frame_ms)


class WebRtcVad:
    """Detects speech/silence using Google's WebRTC VAD."""

    def __init__(self, settings: VadSettings | None = None) -> None:
        self._settings = settings or VadSettings()
        if self._settings.frame_ms not in (10, 20, 30):
            raise ValueError("WebRTC VAD frame_ms must be 10, 20, or 30")
        if self._settings.mode not in range(4):
            raise ValueError("WebRTC VAD mode must be 0-3")
        self._vad = _make_webrtc_vad(self._settings.mode)
        self._in_speech = False
        self._speech_frame_count = 0
        self._silence_count = 0
        self._pending = bytearray()

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def process(self, pcm: bytes) -> tuple[bool, bool]:
        """Return (speech_started, speech_ended) for this uplink chunk."""
        if not pcm:
            return False, False

        self._pending.extend(pcm)
        speech_started = False
        speech_ended = False
        frame_bytes = self._settings.frame_bytes

        while len(self._pending) >= frame_bytes:
            frame = bytes(self._pending[:frame_bytes])
            del self._pending[:frame_bytes]
            started, ended = self._process_frame(frame)
            speech_started = speech_started or started
            speech_ended = speech_ended or ended

        return speech_started, speech_ended

    def reset(self) -> None:
        self._in_speech = False
        self._speech_frame_count = 0
        self._silence_count = 0
        self._pending.clear()

    def _process_frame(self, frame: bytes) -> tuple[bool, bool]:
        is_speech = _is_speech_frame(self._vad, frame, self._settings.sample_rate)

        speech_started = False
        speech_ended = False

        if is_speech:
            self._silence_count = 0
            if not self._in_speech:
                self._speech_frame_count += 1
                if self._speech_frame_count >= self._settings.min_speech_frames:
                    self._in_speech = True
                    speech_started = True
            else:
                self._speech_frame_count = self._settings.min_speech_frames
        else:
            self._speech_frame_count = 0
            if self._in_speech:
                self._silence_count += 1
                if self._silence_count >= self._settings.silence_frames:
                    self._in_speech = False
                    self._silence_count = 0
                    speech_ended = True

        return speech_started, speech_ended


def _make_webrtc_vad(mode: int) -> Any:
    import webrtcvad

    return webrtcvad.Vad(mode)


def _is_speech_frame(vad: Any, frame: bytes, sample_rate: int) -> bool:
    if len(frame) != AUDIO_8K_FRAME_BYTES and len(frame) != int(sample_rate * 0.01) * 2:
        # Accept only valid WebRTC frame sizes; treat odd sizes as silence.
        return False
    try:
        return vad.is_speech(frame, sample_rate)
    except Exception:
        return False
