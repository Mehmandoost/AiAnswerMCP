"""Tests for Noop LLM usage tracking."""

from __future__ import annotations

import threading

from llm.noop import NoopLlmClient


def test_noop_llm_accumulates_and_reports_usage() -> None:
    llm = NoopLlmClient()
    cancel = threading.Event()
    tokens = list(llm.stream([{"role": "user", "content": "hi"}], cancel))

    assert tokens == ["I heard you. How can I help?"]
    assert llm.usage() == {
        "provider": "noop",
        "model": "noop",
        "usage": {
            "requests": 1,
            "characters": 28,
        },
    }

    list(llm.stream([{"role": "user", "content": "again"}], cancel))
    assert llm.usage()["usage"] == {
        "requests": 2,
        "characters": 56,
    }
