"""No-op LLM for local development without API keys."""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator

from llm.base import ChatMessage, LlmClient

logger = logging.getLogger(__name__)


class NoopLlmClient(LlmClient):
    def __init__(self) -> None:
        self._usage_lock = threading.Lock()
        self._requests = 0
        self._characters = 0

    def stream(
        self,
        messages: list[ChatMessage],
        cancel: threading.Event,
    ) -> Iterator[str]:
        _ = messages
        if cancel.is_set():
            return
        reply = "I heard you. How can I help?"
        logger.info("NoopLlmClient returning canned reply: %r", reply)
        with self._usage_lock:
            self._requests += 1
            self._characters += len(reply)
        yield reply

    def usage(self) -> dict[str, object]:
        with self._usage_lock:
            return {
                "provider": "noop",
                "model": "noop",
                "usage": {
                    "requests": self._requests,
                    "characters": self._characters,
                },
            }
