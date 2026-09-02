"""No-op TTS for local development without API keys."""

from __future__ import annotations

import logging
import struct
import threading
from collections.abc import Iterator

from tts.base import TtsSynthesizer

logger = logging.getLogger(__name__)


class NoopTtsSynthesizer(TtsSynthesizer):
    def stream(
        self,
        text_chunks: Iterator[str],
        cancel: threading.Event,
    ) -> Iterator[bytes]:
        text = "".join(text_chunks)
        if cancel.is_set():
            return
        logger.info("NoopTtsSynthesizer synthesizing silence for text=%r", text)
        # ~200 ms silence at 8 kHz mono 16-bit
        yield struct.pack("<160h", *([0] * 160))
