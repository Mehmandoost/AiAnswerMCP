"""Per-call agent agenda: fetch, subscribe, and apply to system prompts."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from redis_context import RedisContextStore

logger = logging.getLogger(__name__)

AGENDA_KEY_PREFIX = "call:agenda:"
AGENDA_CHANNEL_PREFIX = "call:agenda:"
AGENDA_SECTION_HEADER = "## Agent agenda"
DEFAULT_AGENDA_WAIT_SECONDS = 3.0


def agenda_wait_seconds_from_env() -> float:
    raw = os.getenv("AGENDA_WAIT_SECONDS", str(DEFAULT_AGENDA_WAIT_SECONDS)).strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        return DEFAULT_AGENDA_WAIT_SECONDS


def apply_to_system_prompt(base_prompt: str, agenda: str) -> str:
    """Append agenda section to the base system prompt."""
    base = base_prompt.strip()
    agenda_text = agenda.strip()
    if not agenda_text:
        return base
    section = f"{AGENDA_SECTION_HEADER}\n{agenda_text}"
    if not base:
        return section
    return f"{base}\n\n{section}"


def extract_agenda_from_payload(payload: dict[str, str]) -> str:
    return str(payload.get("agenda") or "").strip()


class AgentAgendaManager:
    """Redis-backed agenda wait/subscribe helpers for one call."""

    def __init__(self, context_store: RedisContextStore) -> None:
        self._store = context_store

    def wait_for_agenda(self, call_id: str, timeout: float | None = None) -> str:
        """Block until agenda arrives or timeout. Consumes and deletes stored agenda."""
        if timeout is None:
            timeout = agenda_wait_seconds_from_env()
        if timeout <= 0:
            return ""

        existing = self._consume_stored_agenda(call_id)
        if existing:
            return existing

        client = getattr(self._store, "_client", None)
        if client is None:
            return ""

        channel = self._store.agenda_channel(call_id)
        pubsub = client.pubsub(ignore_subscribe_messages=True)
        pubsub.subscribe(channel)
        deadline = time.monotonic() + timeout
        agenda = ""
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
                if agenda:
                    self._store.delete_agenda(call_id)
                    break
        finally:
            pubsub.unsubscribe(channel)
            pubsub.close()

        if agenda:
            logger.info("AgentAgendaManager received agenda call_id=%s", call_id)
        else:
            logger.info(
                "AgentAgendaManager agenda wait timed out call_id=%s timeout=%.1fs",
                call_id,
                timeout,
            )
        return agenda

    def subscribe_agenda(
        self,
        call_id: str,
        stop: threading.Event,
        on_agenda: Callable[[str], None],
    ) -> None:
        """Block until stop is set, invoking on_agenda for each agenda payload."""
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
                if not agenda:
                    continue
                self._store.delete_agenda(call_id)
                on_agenda(agenda)
        finally:
            pubsub.unsubscribe(channel)
            pubsub.close()

    def _consume_stored_agenda(self, call_id: str) -> str:
        fields = self._store.get_agenda(call_id)
        if not fields:
            return ""
        agenda = extract_agenda_from_payload(fields)
        if agenda:
            self._store.delete_agenda(call_id)
        return agenda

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
