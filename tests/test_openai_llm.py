"""Tests for OpenAI LLM streaming client."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

from llm.openai import OpenAiClient


@dataclass
class _Delta:
    content: str | None


@dataclass
class _Choice:
    delta: _Delta


@dataclass
class _Chunk:
    choices: list[_Choice]


class _FakeCompletions:
    def __init__(self, chunks: list[_Chunk]) -> None:
        self.chunks = chunks
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> list[_Chunk]:
        self.calls.append(kwargs)
        return self.chunks


class _FakeChat:
    def __init__(self, completions: _FakeCompletions) -> None:
        self.completions = completions


class _FakeOpenAiClient:
    def __init__(self, chunks: list[_Chunk]) -> None:
        self.chat = _FakeChat(_FakeCompletions(chunks))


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


def test_openai_client_stops_on_cancel() -> None:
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
