"""Per-call handling mode selected by the mobile client."""

from __future__ import annotations

AI = "ai"
RECORD = "record"
TRANSCRIPT = "transcript"

ALL = frozenset({AI, RECORD, TRANSCRIPT})


def normalize_call_mode(raw: str | None) -> str:
    value = str(raw or AI).strip().lower()
    if value in ALL:
        return value
    return AI
