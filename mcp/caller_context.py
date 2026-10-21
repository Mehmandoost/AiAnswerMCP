"""Caller context types and system prompt template substitution."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CallerContext:
    user_id: int
    call_id: str
    system_prompt: str
    agenda: str
    direction: str | None
    language: str | None
    caller_phone: str | None = None
    skill: str | None = None
    skill_source: str | None = None


def build_system_prompt(
    template: str,
    *,
    agenda: str,
    direction: str | None,
) -> str:
    """Substitute {{agenda}} and {{direction}} in the server system_prompt template."""
    return (
        template.replace("{{agenda}}", agenda or "")
        .replace("{{direction}}", direction or "")
    )
