"""Tests for LLM usage aggregation helpers."""

from __future__ import annotations

from dataclasses import dataclass

from llm.usage import merge_api_usage


@dataclass
class _PromptDetails:
    cached_tokens: int


@dataclass
class _CompletionDetails:
    reasoning_tokens: int


@dataclass
class _Usage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    prompt_tokens_details: _PromptDetails
    completion_tokens_details: _CompletionDetails


def test_merge_api_usage_sums_tokens_and_flattens_details() -> None:
    totals: dict[str, object] = {}
    merge_api_usage(
        totals,
        _Usage(
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
            prompt_tokens_details=_PromptDetails(cached_tokens=40),
            completion_tokens_details=_CompletionDetails(reasoning_tokens=5),
        ),
    )
    merge_api_usage(
        totals,
        _Usage(
            prompt_tokens=50,
            completion_tokens=10,
            total_tokens=60,
            prompt_tokens_details=_PromptDetails(cached_tokens=10),
            completion_tokens_details=_CompletionDetails(reasoning_tokens=2),
        ),
    )
    assert totals == {
        "requests": 2,
        "prompt_tokens": 150.0,
        "completion_tokens": 30.0,
        "total_tokens": 180.0,
        "cached_tokens": 50.0,
        "reasoning_tokens": 7.0,
    }
