"""Speech-to-text transcriber base class."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Optional

from transcription.barge_in import BargeInVad


@dataclass(frozen=True)
class TranscriberCallbacks:
    """Callbacks invoked by a transcriber on a per-call basis."""

    on_text: Callable[[str, bool], None]
    on_speech_start: Callable[[], None]


class Transcriber(ABC):
    """Consumes uplink PCM and emits transcript events.

    Call-scoped lifecycle: start → wait_until_ready → feed → flush → close.
    Connection strategy and reconnect logic belong in each adapter implementation.

    Optional local ``BargeInVad`` is owned here so CallMcp only sees this base
    class for barge-in, regardless of which STT provider is selected.
    """

    def __init__(self, *, barge_in_vad: BargeInVad | None = None) -> None:
        self._barge_in_vad = barge_in_vad
        self._assistant_busy = False
        self._callbacks: Optional[TranscriberCallbacks] = None

    @abstractmethod
    def start(self, context: dict[str, str], callbacks: TranscriberCallbacks) -> None:
        """Begin transcription for one call."""

    @abstractmethod
    def feed(self, pcm: bytes) -> None:
        """Feed one AudioSocket uplink frame (8 kHz mono 16-bit PCM)."""

    @abstractmethod
    def flush(self) -> None:
        """Flush any buffered audio at end of call."""

    @abstractmethod
    def close(self) -> None:
        """Release resources for this call."""

    def usage(self) -> dict[str, object]:
        """Return this call's STT usage: provider, model, usage."""
        return {"provider": "", "model": "", "usage": {}}

    def set_assistant_busy(self, busy: bool) -> None:
        """Mark whether the assistant is generating or speaking (for barge-in)."""
        self._assistant_busy = busy
        if self._barge_in_vad is not None:
            self._barge_in_vad.set_assistant_busy(busy)

    def wait_until_ready(self, timeout: float = 10.0) -> bool:
        """Block until the transcriber can accept live uplink (e.g. WS connected)."""
        _ = timeout
        return True

    def _process_barge_in(self, pcm: bytes) -> bool:
        """Feed PCM to local barge-in VAD. True once when barge-in should fire."""
        if self._barge_in_vad is None:
            return False
        if self._barge_in_vad.process(pcm):
            self._emit_speech_start()
            return True
        return False

    def _emit_speech_start(self) -> None:
        if self._callbacks is not None:
            self._callbacks.on_speech_start()
