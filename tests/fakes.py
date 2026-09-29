"""Test doubles for CallMcp integration tests."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator

from llm.base import ChatMessage, LlmClient
from transcription.base import Transcriber, TranscriberCallbacks
from tts.base import TtsSynthesizer


class FakeLlmClient(LlmClient):
    def __init__(
        self,
        tokens: list[str] | None = None,
        *,
        first_token_delay: float = 0.0,
    ) -> None:
        self._tokens = tokens if tokens is not None else ["Hello", " ", "there", "."]
        self._first_token_delay = first_token_delay
        self.stream_started_at: float | None = None
        self.stream_call_count = 0
        self.streamed_messages: list[list[ChatMessage]] = []

    def stream(
        self,
        messages: list[ChatMessage],
        cancel: threading.Event,
    ) -> Iterator[str]:
        self.stream_call_count += 1
        self.streamed_messages.append(list(messages))
        self.stream_started_at = time.monotonic()
        if self._first_token_delay > 0:
            time.sleep(self._first_token_delay)
        for token in self._tokens:
            if cancel.is_set():
                break
            yield token


class FakeTtsSynthesizer(TtsSynthesizer):
    def __init__(
        self,
        pcm: bytes | None = None,
        *,
        text_read_delay: float = 0.0,
    ) -> None:
        self._pcm = pcm or (b"\x01\x02" * 160)
        self._text_read_delay = text_read_delay
        self.warm_called = False
        self.close_called = False
        self.text_read_at: float | None = None
        self.stream_call_count = 0
        self.streamed_texts: list[str] = []

    def warm(self) -> None:
        self.warm_called = True

    def stream(
        self,
        text_chunks: Iterator[str],
        cancel: threading.Event,
    ) -> Iterator[bytes]:
        self.stream_call_count += 1
        if self._text_read_delay:
            time.sleep(self._text_read_delay)
        self.text_read_at = time.monotonic()
        text = "".join(text_chunks)
        self.streamed_texts.append(text)
        if cancel.is_set():
            return
        yield self._pcm

    def close(self) -> None:
        self.close_called = True


class FakeTranscriber(Transcriber):
    def __init__(self) -> None:
        super().__init__()
        self.fed_bytes = 0

    def start(self, context: dict[str, str], callbacks: TranscriberCallbacks) -> None:
        _ = context
        self._callbacks = callbacks

    def feed(self, pcm: bytes) -> None:
        _ = pcm
        self.fed_bytes += len(pcm)

    def flush(self) -> None:
        return

    def close(self) -> None:
        return

    @property
    def assistant_busy(self) -> bool:
        return self._assistant_busy

    def emit_partial(self, text: str) -> None:
        if self._callbacks is not None:
            self._callbacks.on_text(text, False)

    def emit_final(self, text: str) -> None:
        if self._callbacks is not None:
            self._callbacks.on_text(text, True)

    def emit_speech_start(self) -> None:
        self._emit_speech_start()
