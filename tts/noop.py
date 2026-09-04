"""No-op TTS for local development without API keys."""

from __future__ import annotations

import logging
import struct
import threading
from collections.abc import Iterator

from tts.base import TtsSynthesizer

logger = logging.getLogger(__name__)


class NoopTtsSynthesizer(TtsSynthesizer):
    def __init__(self) -> None:
        self._requests = 0
        self._characters = 0
        self._bytes = 0

    def stream(
        self,
        text_chunks: Iterator[str],
        cancel: threading.Event,
    ) -> Iterator[bytes]:
        text = "".join(text_chunks)
        self._characters += len(text)
        if cancel.is_set():
            return
        logger.info("NoopTtsSynthesizer synthesizing silence for text=%r", text)
        # ~200 ms silence at 8 kHz mono 16-bit
        silence = struct.pack("<160h", *([0] * 160))
        self._requests += 1
        self._bytes += len(silence)
        yield silence

    def usage(self) -> dict[str, object]:
        return {
            "provider": "noop",
            "model": "noop",
            "usage": {
                "requests": self._requests,
                "characters": self._characters,
                "bytes": self._bytes,
            },
        }
