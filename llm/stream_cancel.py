"""Helpers for cancelling OpenAI-compatible chat streams."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def close_chat_stream(stream: object) -> None:
    """Best-effort close of a provider stream to stop further generation."""
    close = getattr(stream, "close", None)
    if not callable(close):
        return
    try:
        close()
    except Exception as exc:
        logger.debug("chat stream close failed: %s", exc)
