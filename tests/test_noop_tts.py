"""Tests for Noop TTS usage tracking."""

from __future__ import annotations

import threading

from tts.noop import NoopTtsSynthesizer


def test_noop_tts_accumulates_and_reports_usage() -> None:
    synthesizer = NoopTtsSynthesizer()
    chunks = list(synthesizer.stream(iter(["hello", " world"]), threading.Event()))

    assert len(chunks) == 1
    assert len(chunks[0]) == 320
    assert synthesizer.usage() == {
        "provider": "noop",
        "model": "noop",
        "usage": {
            "requests": 1,
            "characters": 11,
            "bytes": 320,
        },
    }

    synthesizer.close()
    assert synthesizer.usage()["usage"] == {
        "requests": 1,
        "characters": 11,
        "bytes": 320,
    }
