"""OpenAI chat completions LLM client."""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator

from openai import OpenAI

from llm.base import ChatMessage, LlmClient

logger = logging.getLogger(__name__)


class OpenAiClient(LlmClient):
    def __init__(
        self,
        client: OpenAI,
        *,
        model: str = "gpt-4o-mini",
    ) -> None:
        self._client = client
        self._model = model

    def stream(
        self,
        messages: list[ChatMessage],
        cancel: threading.Event,
    ) -> Iterator[str]:
        logger.info(
            "OpenAI stream starting model=%s messages=%s",
            self._model,
            len(messages),
        )
        try:
            stream = self._client.chat.completions.create(
                model=self._model,
                messages=messages,  # type: ignore[arg-type]
                stream=True,
            )
        except Exception as exc:
            logger.error("OpenAI stream request failed: %s", exc)
            return

        for chunk in stream:
            if cancel.is_set():
                logger.debug("OpenAI stream cancelled")
                break
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content
        logger.info("OpenAI stream finished")
