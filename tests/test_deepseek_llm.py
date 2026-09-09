"""Tests for DeepSeek LLM streaming client."""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from typing import Any

import pytest

from llm.deepseek import DeepSeekClient


@dataclass
class _Delta:
    content: str | None


@dataclass
class _Choice:
    delta: _Delta


@dataclass
class _Usage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    prompt_cache_hit_tokens: int = 0
    prompt_cache_miss_tokens: int = 0


@dataclass
class _Chunk:
    choices: list[_Choice] = field(default_factory=list)
    usage: _Usage | None = None


class _FakeCompletions:
    def __init__(self, responses: list[list[_Chunk]]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> list[_Chunk]:
        self.calls.append(kwargs)
        if not self.responses:
            return []
        return self.responses.pop(0)


class _FakeChat:
    def __init__(self, completions: _FakeCompletions) -> None:
        self.completions = completions


class _FakeOpenAiClient:
    def __init__(self, *responses: list[_Chunk]) -> None:
        self.chat = _FakeChat(_FakeCompletions(list(responses)))


def test_deepseek_client_usage_aggregates_cache_tokens() -> None:
    client = _FakeOpenAiClient(
        [
            _Chunk(choices=[_Choice(delta=_Delta(content="Hi"))]),
            _Chunk(
                usage=_Usage(
                    prompt_tokens=400,
                    completion_tokens=30,
                    total_tokens=430,
                    prompt_cache_hit_tokens=200,
                    prompt_cache_miss_tokens=200,
                )
            ),
        ]
    )
    llm = DeepSeekClient(client, model="deepseek-chat")  # type: ignore[arg-type]
    cancel = threading.Event()
    assert list(llm.stream([{"role": "user", "content": "hi"}], cancel)) == ["Hi"]

    assert client.chat.completions.calls[0]["stream_options"] == {
        "include_usage": True
    }
    assert client.chat.completions.calls[0]["extra_body"] == {
        "thinking": {"type": "disabled"}
    }
    usage = llm.usage()
    assert usage == {
        "provider": "deepseek",
        "model": "deepseek-chat",
        "usage": {
            "requests": 1,
            "prompt_tokens": 400.0,
            "completion_tokens": 30.0,
            "total_tokens": 430.0,
            "prompt_cache_hit_tokens": 200.0,
            "prompt_cache_miss_tokens": 200.0,
        },
    }


def test_deepseek_client_cancel_still_records_trailing_usage() -> None:
    client = _FakeOpenAiClient(
        [
            _Chunk(choices=[_Choice(delta=_Delta(content="Hello"))]),
            _Chunk(choices=[_Choice(delta=_Delta(content=" world"))]),
            _Chunk(
                usage=_Usage(
                    prompt_tokens=50,
                    completion_tokens=5,
                    total_tokens=55,
                    prompt_cache_hit_tokens=10,
                    prompt_cache_miss_tokens=40,
                )
            ),
        ]
    )
    llm = DeepSeekClient(client, model="deepseek-reasoner")  # type: ignore[arg-type]
    cancel = threading.Event()
    gen = llm.stream([{"role": "user", "content": "hi"}], cancel)
    assert next(gen) == "Hello"
    cancel.set()
    assert list(gen) == []

    usage = llm.usage()
    assert usage["provider"] == "deepseek"
    assert usage["model"] == "deepseek-reasoner"
    assert usage["usage"]["requests"] == 1
    assert usage["usage"]["total_tokens"] == 55.0
    assert usage["usage"]["prompt_cache_hit_tokens"] == 10.0


def test_deepseek_client_logs_complete_api_request(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _FakeOpenAiClient(
        [_Chunk(choices=[_Choice(delta=_Delta(content="Hi"))])]
    )
    llm = DeepSeekClient(client, model="deepseek-chat")  # type: ignore[arg-type]
    messages = [{"role": "user", "content": "سلام"}]
    with caplog.at_level(logging.INFO, logger="llm.request_log"):
        list(llm.stream(messages, threading.Event()))

    assert any("DeepSeek API request" in record.message for record in caplog.records)
    logged = next(
        record.message for record in caplog.records if "DeepSeek API request" in record.message
    )
    payload = json.loads(logged.split("DeepSeek API request ", 1)[1])
    assert payload == {
        "model": "deepseek-chat",
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "thinking": {"type": "disabled"},
    }
