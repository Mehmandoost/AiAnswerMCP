"""DeepSeek LLM client via OpenAI-compatible API."""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from typing import Any

from openai import OpenAI

from llm.base import ChatMessage, LlmClient
from llm.tools_parse import tool_calls_from_message
from llm.turn import LlmTurnResult
from llm.request_log import log_chat_request
from llm.stream_cancel import close_chat_stream
from llm.usage import merge_api_usage

logger = logging.getLogger(__name__)

# V4 thinking is on by default; phone replies should skip the CoT.
_THINKING_DISABLED: dict[str, object] = {"thinking": {"type": "disabled"}}


class DeepSeekClient(LlmClient):
    def __init__(
        self,
        client: OpenAI,
        *,
        model: str = "deepseek-chat",
        abort_on_cancel: bool = False,
    ) -> None:
        self._client = client
        self._model = model
        self.abort_on_cancel = abort_on_cancel
        self._usage_lock = threading.Lock()
        self._usage_totals: dict[str, object] = {}

    def stream(
        self,
        messages: list[ChatMessage],
        cancel: threading.Event,
    ) -> Iterator[str]:
        logger.info(
            "DeepSeek stream starting model=%s messages=%s abort_on_cancel=%s",
            self._model,
            len(messages),
            self.abort_on_cancel,
        )
        stream_options = {"include_usage": True}
        log_chat_request(
            "DeepSeek",
            model=self._model,
            messages=messages,
            stream=True,
            stream_options=stream_options,
            extra_body=_THINKING_DISABLED,
        )
        try:
            stream = self._client.chat.completions.create(
                model=self._model,
                messages=messages,  # type: ignore[arg-type]
                stream=True,
                stream_options=stream_options,
                extra_body=_THINKING_DISABLED,
            )
        except Exception as exc:
            logger.error("DeepSeek stream request failed: %s", exc)
            return

        try:
            cancelled = False
            for chunk in stream:
                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    with self._usage_lock:
                        merge_api_usage(self._usage_totals, usage)

                if cancel.is_set():
                    if not cancelled:
                        logger.debug(
                            "DeepSeek stream cancelled abort=%s",
                            self.abort_on_cancel,
                        )
                        cancelled = True
                    if self.abort_on_cancel:
                        break
                    continue

                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content:
                    yield delta.content
        finally:
            if self.abort_on_cancel and cancel.is_set():
                close_chat_stream(stream)
        logger.info("DeepSeek stream finished")

    def complete_turn(
        self,
        messages: list[ChatMessage],
        cancel: threading.Event,
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> LlmTurnResult:
        if cancel.is_set():
            return LlmTurnResult()
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "extra_body": _THINKING_DISABLED,
        }
        if tools:
            kwargs["tools"] = tools
        log_chat_request(
            "DeepSeek",
            model=self._model,
            messages=messages,
            stream=False,
            extra_body=_THINKING_DISABLED,
        )
        try:
            response = self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            logger.error("DeepSeek completion failed: %s", exc)
            return LlmTurnResult()
        usage = getattr(response, "usage", None)
        if usage is not None:
            with self._usage_lock:
                merge_api_usage(self._usage_totals, usage)
        if not response.choices:
            return LlmTurnResult()
        message = response.choices[0].message
        content = (message.content or "").strip() if message.content else ""
        return LlmTurnResult(
            content=content,
            tool_calls=tool_calls_from_message(message),
        )

    def usage(self) -> dict[str, object]:
        with self._usage_lock:
            inner = dict(self._usage_totals)
        return {
            "provider": "deepseek",
            "model": self._model,
            "usage": inner,
        }
