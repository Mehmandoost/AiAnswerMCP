"""Tests for local barge-in VAD."""

from __future__ import annotations

from transcription.barge_in import BargeInVad


class _StubEngine:
    def __init__(self) -> None:
        self.calls = 0
        self.resets = 0

    def process(self, pcm: bytes) -> tuple[bool, bool]:
        _ = pcm
        self.calls += 1
        return (self.calls >= 2), False

    def reset(self) -> None:
        self.resets += 1
        self.calls = 0


def test_barge_in_fires_once_while_busy() -> None:
    engine = _StubEngine()
    barge_in = BargeInVad(engine=engine)
    frame = b"\x00\x00" * 160

    assert barge_in.process(frame) is False
    barge_in.set_assistant_busy(True)
    assert engine.resets == 1
    assert barge_in.process(frame) is False
    assert barge_in.process(frame) is True
    assert barge_in.process(frame) is False


def test_barge_in_ignores_speech_when_idle() -> None:
    engine = _StubEngine()
    barge_in = BargeInVad(engine=engine)
    frame = b"\x00\x00" * 160

    assert barge_in.process(frame) is False
    assert barge_in.process(frame) is False
    assert engine.calls == 2
