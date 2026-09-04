"""Mock transcription adapter for tests."""

from __future__ import annotations

import logging
from collections.abc import Callable

from transcription.base import Transcriber, TranscriberCallbacks

logger = logging.getLogger(__name__)


class MockTranscriber(Transcriber):
    """Accumulates uplink PCM and logs a summary on flush."""

    def __init__(
        self,
        *,
        on_feed_final: Callable[[], None] | None = None,
    ) -> None:
        super().__init__()
        self._frame_count = 0
        self._byte_count = 0
        self._context: dict[str, str] = {}
        self._on_feed_final = on_feed_final
        self._log_interval = 100

    def start(self, context: dict[str, str], callbacks: TranscriberCallbacks) -> None:
        self._context = dict(context)
        self._callbacks = callbacks
        logger.info(
            "MockTranscriber started user_id=%s remote=%s "
            "(mock STT does not emit transcripts automatically)",
            context.get("user_id", "-"),
            context.get("remote_user", "-"),
        )

    def feed(self, pcm: bytes) -> None:
        self._frame_count += 1
        self._byte_count += len(pcm)
        if self._frame_count == 1 or self._frame_count % self._log_interval == 0:
            logger.info(
                "MockTranscriber received uplink frames=%s bytes=%s",
                self._frame_count,
                self._byte_count,
            )
        if self._on_feed_final is not None:
            self._on_feed_final()

    def flush(self) -> None:
        logger.info(
            "MockTranscriber flush user_id=%s frames=%s bytes=%s",
            self._context.get("user_id", "-"),
            self._frame_count,
            self._byte_count,
        )

    def close(self) -> None:
        self.flush()

    def usage(self) -> dict[str, object]:
        return {
            "provider": "mock",
            "model": "mock",
            "usage": {
                "frames": self._frame_count,
                "bytes": self._byte_count,
            },
        }

    def emit_text(self, text: str, *, is_final: bool = True) -> None:
        """Test helper to simulate transcript events."""
        if self._callbacks is not None:
            self._callbacks.on_text(text, is_final)

    def emit_speech_start(self) -> None:
        self._emit_speech_start()
