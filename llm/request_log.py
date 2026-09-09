"""Logging helpers for outbound chat completion requests."""

from __future__ import annotations

import json
import logging

from llm.base import ChatMessage

logger = logging.getLogger(__name__)


def log_chat_request(
    provider: str,
    *,
    model: str,
    messages: list[ChatMessage],
    stream: bool,
    stream_options: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
) -> None:
    """Log the exact JSON body sent to chat.completions.create."""
    body: dict[str, object] = {
        "model": model,
        "messages": messages,
        "stream": stream,
    }
    if stream_options is not None:
        body["stream_options"] = stream_options
    if extra_body:
        body.update(extra_body)
    logger.info(
        "%s API request %s",
        provider,
        json.dumps(body, ensure_ascii=False),
    )
