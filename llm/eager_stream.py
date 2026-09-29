"""Provider-agnostic eager LLM token streaming."""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Iterator

from llm.base import ChatMessage, LlmClient

logger = logging.getLogger(__name__)

_SENTINEL = object()
_QUEUE_POLL_SECS = 0.05


class EagerTokenStream:
    """Wraps any LlmClient and starts consuming it immediately in a background thread."""

    def __init__(
        self,
        llm: LlmClient,
        messages: list[ChatMessage],
        cancel: threading.Event,
    ) -> None:
        self.first_token = threading.Event()
        self.done = threading.Event()
        self._queue: queue.Queue[object] = queue.Queue()
        self._thread = threading.Thread(
            target=self._producer,
            args=(llm, messages, cancel),
            name="eager-llm-stream",
            daemon=True,
        )
        self._thread.start()

    def tokens(self) -> Iterator[str]:
        while True:
            if self._thread.is_alive():
                try:
                    item = self._queue.get(timeout=_QUEUE_POLL_SECS)
                except queue.Empty:
                    continue
            else:
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    break

            if item is _SENTINEL:
                break
            if isinstance(item, BaseException):
                logger.error("EagerTokenStream producer failed: %s", item)
                break
            yield str(item)

    def _producer(
        self,
        llm: LlmClient,
        messages: list[ChatMessage],
        cancel: threading.Event,
    ) -> None:
        try:
            for token in llm.stream(messages, cancel):
                if cancel.is_set():
                    if getattr(llm, "abort_on_cancel", False):
                        # Stop consuming so the provider stream can close and
                        # cut further generation / billing.
                        break
                    # Drain mode: keep consuming so trailing usage is recorded.
                    continue
                if token:
                    if not self.first_token.is_set():
                        self.first_token.set()
                    self._queue.put(token)
        except Exception as exc:
            logger.exception("EagerTokenStream producer error: %s", exc)
            self._queue.put(exc)
        finally:
            self.done.set()
            self._queue.put(_SENTINEL)
