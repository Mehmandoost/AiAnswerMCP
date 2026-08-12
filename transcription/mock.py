"""Mock transcription adapter — replace with MCP-backed STT later."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class MockTranscriber:
    """Accumulates uplink PCM and logs a summary on flush."""

    def __init__(self) -> None:
        self._frame_count = 0
        self._byte_count = 0
        self._context: dict[str, str] = {}

    def start(self, context: dict[str, str]) -> None:
        self._context = dict(context)
        logger.info(
            "MockTranscriber started user_id=%s remote=%s",
            context.get("user_id", "-"),
            context.get("remote_user", "-"),
        )

    def feed(self, pcm: bytes) -> None:
        self._frame_count += 1
        self._byte_count += len(pcm)

    def flush(self) -> None:
        logger.info(
            "MockTranscriber flush user_id=%s frames=%s bytes=%s",
            self._context.get("user_id", "-"),
            self._frame_count,
            self._byte_count,
        )
        self._frame_count = 0
        self._byte_count = 0
