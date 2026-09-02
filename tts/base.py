"""TTS synthesizer base class."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Iterator


class TtsSynthesizer(ABC):
    """Streams 8 kHz 16-bit mono PCM from text chunks."""

    @abstractmethod
    def stream(
        self,
        text_chunks: Iterator[str],
        cancel: threading.Event,
    ) -> Iterator[bytes]:
        """Yield raw PCM bytes (8 kHz mono 16-bit) until done or cancelled."""

    def warm(self) -> None:
        """Begin connecting per-call resources (non-blocking)."""

    def wait_until_ready(self, timeout: float = 10.0) -> bool:
        """Block until warm() finished or timeout."""
        _ = timeout
        return True

    def close(self) -> None:
        """Release per-call resources."""
