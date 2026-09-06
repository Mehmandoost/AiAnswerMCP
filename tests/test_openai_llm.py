"""Tests for OpenAI LLM streaming client."""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from typing import Any

import pytest

from llm.openai import OpenAiClient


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


@dataclass
class _Chunk:
    choices: list[_Choice] = field(default_factory=list)
    usage: _Usage | None = None


class _ClosableStream:
    def __init__(self, chunks: list[_Chunk]) -> None:
        self._chunks = list(chunks)
        self._index = 0
        self.closed = False

    def __iter__(self) -> _ClosableStream:
        return self

    def __next__(self) -> _Chunk:
        if self.closed or self._index >= len(self._chunks):
            raise StopIteration
        chunk = self._chunks[self._index]
        self._index += 1
        return chunk

    def close(self) -> None:
        self.closed = True


class _FakeCompletions:
    def __init__(self, responses: list[list[_Chunk]]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.streams: list[_ClosableStream] = []

    def create(self, **kwargs: Any) -> _ClosableStream:
        self.calls.append(kwargs)
        chunks = self.responses.pop(0) if self.responses else []
        stream = _ClosableStream(chunks)
        self.streams.append(stream)
        return stream


class _FakeChat:
    def __init__(self, completions: _FakeCompletions) -> None:
        self.completions = completions


class _FakeOpenAiClient:
    def __init__(self, *responses: list[_Chunk]) -> None:
        self.chat = _FakeChat(_FakeCompletions(list(responses)))


def test_openai_client_streams_delta_content() -> None:
    client = _FakeOpenAiClient(
        [
            _Chunk(choices=[_Choice(delta=_Delta(content="Hello"))]),
            _Chunk(choices=[_Choice(delta=_Delta(content=" world"))]),
            _Chunk(choices=[_Choice(delta=_Delta(content=None))]),
            _Chunk(choices=[]),
        ]
    )
    llm = OpenAiClient(client, model="gpt-4o-mini")  # type: ignore[arg-type]
    cancel = threading.Event()
    tokens = list(
        llm.stream(
            [{"role": "user", "content": "hi"}],
            cancel,
        )
    )
    assert tokens == ["Hello", " world"]
    assert client.chat.completions.calls[0]["model"] == "gpt-4o-mini"
    assert client.chat.completions.calls[0]["stream"] is True
    assert client.chat.completions.calls[0]["stream_options"] == {
        "include_usage": True
    }


def test_openai_client_stops_yielding_on_cancel() -> None:
    client = _FakeOpenAiClient(
        [
            _Chunk(choices=[_Choice(delta=_Delta(content="Hello"))]),
            _Chunk(choices=[_Choice(delta=_Delta(content=" world"))]),
        ]
    )
    llm = OpenAiClient(client, model="gpt-4o-mini")  # type: ignore[arg-type]
    cancel = threading.Event()
    cancel.set()
    tokens = list(
        llm.stream(
            [{"role": "user", "content": "hi"}],
            cancel,
        )
    )
    assert tokens == []


def test_openai_client_usage_aggregates_across_streams() -> None:
    client = _FakeOpenAiClient(
        [
            _Chunk(choices=[_Choice(delta=_Delta(content="Hi"))]),
            _Chunk(
                usage=_Usage(prompt_tokens=10, completion_tokens=2, total_tokens=12)
            ),
        ],
        [
            _Chunk(choices=[_Choice(delta=_Delta(content="There"))]),
            _Chunk(
                usage=_Usage(prompt_tokens=20, completion_tokens=3, total_tokens=23)
            ),
        ],
    )
    llm = OpenAiClient(client, model="gpt-4o-mini")  # type: ignore[arg-type]
    cancel = threading.Event()
    assert list(llm.stream([{"role": "user", "content": "a"}], cancel)) == ["Hi"]
    assert list(llm.stream([{"role": "user", "content": "b"}], cancel)) == ["There"]

    usage = llm.usage()
    assert usage["provider"] == "openai"
    assert usage["model"] == "gpt-4o-mini"
    assert usage["usage"] == {
        "requests": 2,
        "prompt_tokens": 30.0,
        "completion_tokens": 5.0,
        "total_tokens": 35.0,
    }


def test_openai_client_cancel_still_records_trailing_usage() -> None:
    client = _FakeOpenAiClient(
        [
            _Chunk(choices=[_Choice(delta=_Delta(content="Hello"))]),
            _Chunk(choices=[_Choice(delta=_Delta(content=" world"))]),
            _Chunk(
                usage=_Usage(prompt_tokens=15, completion_tokens=4, total_tokens=19)
            ),
        ]
    )
    llm = OpenAiClient(client, model="gpt-4.1-mini")  # type: ignore[arg-type]
    cancel = threading.Event()
    gen = llm.stream([{"role": "user", "content": "hi"}], cancel)
    assert next(gen) == "Hello"
    cancel.set()
    assert list(gen) == []

    usage = llm.usage()
    assert usage["provider"] == "openai"
    assert usage["model"] == "gpt-4.1-mini"
    assert usage["usage"] == {
        "requests": 1,
        "prompt_tokens": 15.0,
        "completion_tokens": 4.0,
        "total_tokens": 19.0,
    }
    assert client.chat.completions.streams[0].closed is False


def test_openai_client_abort_on_cancel_closes_without_trailing_usage() -> None:
    client = _FakeOpenAiClient(
        [
            _Chunk(choices=[_Choice(delta=_Delta(content="Hello"))]),
            _Chunk(choices=[_Choice(delta=_Delta(content=" world"))]),
            _Chunk(
                usage=_Usage(prompt_tokens=15, completion_tokens=4, total_tokens=19)
            ),
        ]
    )
    llm = OpenAiClient(
        client,
        model="gpt-4o-mini",
        abort_on_cancel=True,
    )  # type: ignore[arg-type]
    cancel = threading.Event()
    gen = llm.stream([{"role": "user", "content": "hi"}], cancel)
    assert next(gen) == "Hello"
    cancel.set()
    assert list(gen) == []

    assert client.chat.completions.streams[0].closed is True
    assert llm.usage()["usage"] == {}


def test_openai_client_logs_complete_api_request(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _FakeOpenAiClient(
        [_Chunk(choices=[_Choice(delta=_Delta(content="Hi"))])]
    )
    llm = OpenAiClient(client, model="gpt-4o-mini")  # type: ignore[arg-type]
    messages = [{"role": "user", "content": "hello"}]
    with caplog.at_level(logging.INFO, logger="llm.request_log"):
        list(llm.stream(messages, threading.Event()))

    logged = next(
        record.message for record in caplog.records if "OpenAI API request" in record.message
    )
    payload = json.loads(logged.split("OpenAI API request ", 1)[1])
    assert payload == {
        "model": "gpt-4o-mini",
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
