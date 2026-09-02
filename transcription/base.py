"""Speech-to-text transcriber base class."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TranscriberCallbacks:
    """Callbacks invoked by a transcriber on a per-call basis."""

    on_text: Callable[[str, bool], None]
    on_speech_start: Callable[[], None]


class Transcriber(ABC):
    """Consumes uplink PCM and emits transcript events.

    Call-scoped lifecycle: start → wait_until_ready → feed → flush → close.
    Connection strategy and reconnect logic belong in each adapter implementation.
    """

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

    def set_assistant_busy(self, busy: bool) -> None:
        """Optional hook: assistant started/stopped generating or speaking."""
        _ = busy

    def wait_until_ready(self, timeout: float = 10.0) -> bool:
        """Block until the transcriber can accept live uplink (e.g. WS connected)."""
        _ = timeout
        return True
