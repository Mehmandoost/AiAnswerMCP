"""Per-call system prompt: caller context, Redis agenda, and template substitution."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from internal_api import fetch_caller_context
from mcp.caller_context import build_system_prompt

if TYPE_CHECKING:
    from redis_context import RedisContextStore

logger = logging.getLogger(__name__)

DEFAULT_AGENDA_WAIT_SECONDS = 3.0


def agenda_wait_seconds_from_env() -> float:
    raw = os.getenv("AGENDA_WAIT_SECONDS", str(DEFAULT_AGENDA_WAIT_SECONDS)).strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        return DEFAULT_AGENDA_WAIT_SECONDS


def extract_agenda_from_payload(payload: dict[str, str]) -> str:
    return str(payload.get("agenda") or "").strip()


def extract_skill_from_payload(payload: dict[str, str]) -> str:
    return str(payload.get("skill") or "").strip()


@dataclass(frozen=True)
class PromptUpdate:
    text: str
    language: str | None
    direction: str | None
    agenda: str
    resolved_skill: str | None = None
    agenda_skill: str | None = None


class SystemPrompt:
    """Resolves system prompt text from env fallback, API caller context, and Redis agenda."""

    def __init__(
        self,
        fallback: str,
        store: RedisContextStore | None = None,
    ) -> None:
        self._store = store
        self._fallback = fallback.strip()
        self._template = self._fallback
        self._text = self._fallback
        self._user_id: str | None = None
        self._call_id: str | None = None
        self._redis_agenda_skill: str | None = None

    @property
    def text(self) -> str:
        return self._text

    def load(self, user_id: str, call_id: str) -> PromptUpdate | None:
        """Wait for initial Redis agenda, fetch caller context, and resolve prompt."""
        self._user_id = user_id.strip() or None
        self._call_id = call_id.strip() or None
        if not self._user_id or not self._call_id:
            return None

        redis_agenda = ""
        redis_skill = ""
        if self._store is not None:
            redis_agenda, redis_skill = self._wait_for_agenda(self._call_id)
        return self._fetch_and_apply(redis_agenda, redis_skill=redis_skill)

    def apply_redis_agenda(
        self,
        redis_agenda: str,
        *,
        redis_skill: str = "",
    ) -> PromptUpdate | None:
        """Re-fetch caller context after a mid-call Redis agenda update."""
        if not self._user_id or not self._call_id:
            return None
        return self._fetch_and_apply(redis_agenda, redis_skill=redis_skill)

    def start_listener(
        self,
        call_id: str,
        stop: threading.Event,
        on_update: Callable[[PromptUpdate], None],
    ) -> None:
        """Block until stop is set; invoke on_update after each Redis agenda payload."""
        if self._store is None:
            return

        client = getattr(self._store, "_client", None)
        if client is None:
            return

        channel = self._store.agenda_channel(call_id)
        pubsub = client.pubsub(ignore_subscribe_messages=True)
        pubsub.subscribe(channel)
        try:
            while not stop.is_set():
                message = pubsub.get_message(timeout=1.0)
                if message is None or message.get("type") != "message":
                    continue
                payload = self._parse_payload(message.get("data"))
                if payload is None:
                    continue
                agenda = extract_agenda_from_payload(payload)
                skill = extract_skill_from_payload(payload)
                if not agenda and not skill:
                    continue
                self._store.delete_agenda(call_id)
                update = self.apply_redis_agenda(agenda, redis_skill=skill)
                if update is not None:
                    on_update(update)
        finally:
            pubsub.unsubscribe(channel)
            pubsub.close()

    def _fetch_and_apply(
        self,
        redis_agenda: str,
        *,
        redis_skill: str = "",
    ) -> PromptUpdate | None:
        assert self._user_id is not None and self._call_id is not None
        caller_ctx = fetch_caller_context(self._user_id, self._call_id)
        if caller_ctx is None:
            return None

        agenda_text = (
            redis_agenda.strip() if redis_agenda.strip() else caller_ctx.agenda
        )
        template = caller_ctx.system_prompt.strip() or self._template
        self._template = template
        self._text = build_system_prompt(
            template,
            agenda=agenda_text,
            direction=caller_ctx.direction,
        )
        logger.info(
            "SystemPrompt applied redis_agenda=%s agenda=%r direction=%s",
            bool(redis_agenda.strip()),
            agenda_text,
            caller_ctx.direction or "-",
        )
        agenda_skill = redis_skill.strip() or None
        return PromptUpdate(
            text=self._text,
            language=caller_ctx.language,
            direction=caller_ctx.direction,
            agenda=agenda_text,
            resolved_skill=caller_ctx.skill,
            agenda_skill=agenda_skill,
        )

    def _wait_for_agenda(
        self,
        call_id: str,
        timeout: float | None = None,
    ) -> tuple[str, str]:
        """Block until agenda arrives or timeout. Consumes and deletes stored agenda."""
        if self._store is None:
            return "", ""
        if timeout is None:
            timeout = agenda_wait_seconds_from_env()
        if timeout <= 0:
            return "", ""

        existing = self._consume_stored_agenda(call_id)
        if existing[0] or existing[1]:
            return existing

        client = getattr(self._store, "_client", None)
        if client is None:
            return "", ""

        channel = self._store.agenda_channel(call_id)
        pubsub = client.pubsub(ignore_subscribe_messages=True)
        pubsub.subscribe(channel)
        deadline = time.monotonic() + timeout
        agenda = ""
        skill = ""
        try:
            while time.monotonic() < deadline:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                message = pubsub.get_message(timeout=min(1.0, remaining))
                if message is None or message.get("type") != "message":
                    continue
                payload = self._parse_payload(message.get("data"))
                if payload is None:
                    continue
                agenda = extract_agenda_from_payload(payload)
                skill = extract_skill_from_payload(payload)
                if agenda or skill:
                    self._store.delete_agenda(call_id)
                    break
        finally:
            pubsub.unsubscribe(channel)
            pubsub.close()

        if agenda or skill:
            logger.info("SystemPrompt received agenda call_id=%s", call_id)
        else:
            logger.info(
                "SystemPrompt agenda wait timed out call_id=%s timeout=%.1fs",
                call_id,
                timeout,
            )
        return agenda, skill

    def _consume_stored_agenda(self, call_id: str) -> tuple[str, str]:
        if self._store is None:
            return "", ""
        fields = self._store.get_agenda(call_id)
        if not fields:
            return "", ""
        agenda = extract_agenda_from_payload(fields)
        skill = extract_skill_from_payload(fields)
        if agenda or skill:
            self._store.delete_agenda(call_id)
        return agenda, skill

    @staticmethod
    def _parse_payload(data: object) -> dict[str, str] | None:
        if isinstance(data, bytes):
            data = data.decode("utf-8")
        if not isinstance(data, str):
            return None
        try:
            payload = json.loads(data)
        except json.JSONDecodeError:
            logger.warning("Invalid agenda payload")
            return None
        if not isinstance(payload, dict):
            return None
        return {str(k): str(v) for k, v in payload.items()}
