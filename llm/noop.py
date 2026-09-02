"""No-op LLM for local development without API keys."""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator

from llm.base import ChatMessage, LlmClient

logger = logging.getLogger(__name__)


class NoopLlmClient(LlmClient):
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
        yield reply
