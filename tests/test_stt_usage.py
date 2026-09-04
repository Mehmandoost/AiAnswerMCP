"""Tests for STT usage aggregation helpers."""

from __future__ import annotations

from dataclasses import dataclass

from transcription.usage import merge_api_usage


@dataclass
class _TokenUsageDetails:
    audio_tokens: int
    text_tokens: int


@dataclass
class _TokenUsage:
    type: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    input_token_details: _TokenUsageDetails


def test_merge_api_usage_sums_token_fields() -> None:
    totals: dict[str, object] = {}
    merge_api_usage(
        totals,
        _TokenUsage(
            type="tokens",
            input_tokens=100,
            output_tokens=10,
            total_tokens=110,
            input_token_details=_TokenUsageDetails(audio_tokens=90, text_tokens=10),
        ),
    )
    merge_api_usage(
        totals,
        _TokenUsage(
            type="tokens",
            input_tokens=50,
            output_tokens=5,
            total_tokens=55,
            input_token_details=_TokenUsageDetails(audio_tokens=40, text_tokens=10),
        ),
    )
    assert totals == {
        "requests": 2,
        "type": "tokens",
        "input_tokens": 150.0,
        "output_tokens": 15.0,
        "total_tokens": 165.0,
        "audio_tokens": 130.0,
        "text_tokens": 20.0,
    }
