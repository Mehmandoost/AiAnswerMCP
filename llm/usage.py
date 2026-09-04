"""Helpers for aggregating provider-reported LLM usage."""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from typing import Any


def merge_api_usage(totals: dict[str, object], usage: object) -> None:
    """Merge one provider usage object into running call totals."""
    if usage is None:
        return

    data = _usage_to_dict(usage)
    totals["requests"] = int(totals.get("requests", 0)) + 1

    for key, value in data.items():
        if key.endswith("_details"):
            details = _usage_to_dict(value)
            for detail_key, detail_value in details.items():
                if _is_numeric(detail_value):
                    totals[detail_key] = float(totals.get(detail_key, 0)) + float(
                        detail_value
                    )
            continue
        if _is_numeric(value):
            totals[key] = float(totals.get(key, 0)) + float(value)
        elif key not in totals:
            totals[key] = value


def _usage_to_dict(value: object) -> dict[str, object]:
    if isinstance(value, dict):
        return dict(value)
    if hasattr(value, "model_dump"):
        dumped = value.model_dump()  # type: ignore[attr-defined]
        if isinstance(dumped, dict):
            return dumped
    if hasattr(value, "to_dict"):
        dumped = value.to_dict()  # type: ignore[attr-defined]
        if isinstance(dumped, dict):
            return dumped
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: getattr(value, field.name) for field in fields(value)}

    result: dict[str, object] = {}
    for key in (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "prompt_cache_hit_tokens",
        "prompt_cache_miss_tokens",
        "prompt_tokens_details",
        "completion_tokens_details",
        "cached_tokens",
        "reasoning_tokens",
    ):
        if hasattr(value, key):
            result[key] = getattr(value, key)
    return result


def _is_numeric(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)
