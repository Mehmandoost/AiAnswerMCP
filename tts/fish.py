"""Fish Audio TTS via WebSocket streaming."""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator

from fishaudio import FishAudio
from fishaudio.types import TTSConfig

from tts.base import TtsSynthesizer, count_text_chunks
from tts.fish_live import FishLiveTtsSession

logger = logging.getLogger(__name__)

TELEPHONY_CONFIG = TTSConfig(
    format="pcm",
    sample_rate=8000,
    latency="balanced",
    # Keep Persian-specific letters (پ چ ژ گ …); normalization can push Arabic script.
    normalize=False,
)


class FishTtsSynthesizer(TtsSynthesizer):
    def __init__(
        self,
        client: FishAudio,
        *,
        reference_id: str | None = None,
        model: str = "s2.1-pro",
    ) -> None:
        self._model = model
        self._requests = 0
        self._utf8_bytes = 0
        self._characters = 0
        self._session = FishLiveTtsSession(
            client,
            reference_id=reference_id,
            model=model,
            config=TELEPHONY_CONFIG,
        )

    def warm(self) -> None:
        self._session.warm()

    def wait_until_ready(self, timeout: float = 10.0) -> bool:
        return self._session.wait_until_ready(timeout)

    def stream(
        self,
        text_chunks: Iterator[str],
        cancel: threading.Event,
    ) -> Iterator[bytes]:
        logger.info("FishTtsSynthesizer starting stream")
        chunk_count = 0
        byte_count = 0
        sent_any = False

        def _on_text(chunk: str) -> None:
            nonlocal sent_any
            sent_any = True
            self._characters += len(chunk)
            self._utf8_bytes += len(chunk.encode("utf-8"))

        counted = count_text_chunks(text_chunks, _on_text)
        try:
            for pcm_chunk in self._session.synthesize(counted, cancel):
                if cancel.is_set():
                    logger.debug("Fish TTS stream cancelled")
                    break
                if pcm_chunk:
                    chunk_count += 1
                    byte_count += len(pcm_chunk)
                    yield pcm_chunk
        except Exception as exc:
            logger.error("Fish TTS stream failed: %s", exc)
        if sent_any:
            self._requests += 1
        logger.info(
            "FishTtsSynthesizer finished chunks=%s bytes=%s",
            chunk_count,
            byte_count,
        )

    def close(self) -> None:
        self._session.close()

    def usage(self) -> dict[str, object]:
        return {
            "provider": "fish",
            "model": self._model,
            "usage": {
                "requests": self._requests,
                "utf8_bytes": self._utf8_bytes,
                "characters": self._characters,
            },
        }
