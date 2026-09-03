"""Local barge-in detection while the assistant is speaking."""

from __future__ import annotations

import logging
from typing import Any, Protocol

from transcription.vad import VadSettings, WebRtcVad

logger = logging.getLogger(__name__)


class VadEngine(Protocol):
    """Minimal VAD surface used for barge-in."""

    def process(self, pcm: bytes) -> tuple[bool, bool]:
        """Return (speech_started, speech_ended)."""

    def reset(self) -> None:
        """Clear in-progress speech state."""


class BargeInVad:
    """Fires once per busy period when local VAD hears fresh caller speech.

    Used by ``Transcriber`` so barge-in latency does not wait on cloud partials.
    Segmentation / turn-taking VAD stays provider-specific.
    """

    def __init__(
        self,
        settings: VadSettings | None = None,
        *,
        engine: VadEngine | None = None,
    ) -> None:
        self._vad: Any = engine if engine is not None else WebRtcVad(settings)
        self._busy = False
        self._emitted = False

    @property
    def busy(self) -> bool:
        return self._busy

    def set_assistant_busy(self, busy: bool) -> None:
        if busy and not self._busy:
            # New assistant utterance: ignore speech already in progress so we
            # only barge-in on fresh caller energy after TTS starts.
            self._emitted = False
            self._vad.reset()
        elif not busy:
            self._emitted = False
        self._busy = busy

    def process(self, pcm: bytes) -> bool:
        """Feed uplink PCM. Return True once when barge-in should fire."""
        if not pcm:
            return False
        if not self._busy:
            self._vad.process(pcm)
            return False
        speech_started, _speech_ended = self._vad.process(pcm)
        if speech_started and not self._emitted:
            self._emitted = True
            logger.info("BargeInVad speech detected")
            return True
        return False
