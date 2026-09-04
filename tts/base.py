"""TTS synthesizer base class."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator


def count_text_chunks(
    text_chunks: Iterator[str],
    on_text: Callable[[str], None],
) -> Iterator[str]:
    """Yield text chunks; call on_text for each non-empty chunk as it is read."""
    for chunk in text_chunks:
        if chunk:
            on_text(chunk)
        yield chunk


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

    def usage(self) -> dict[str, object]:
        """Return this call's TTS usage: provider, model, usage."""
        return {"provider": "", "model": "", "usage": {}}
