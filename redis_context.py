"""Load call context from Redis and publish live transcript updates."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Mapping, Optional

import redis

from audiosocket_protocol import uuid_hex

logger = logging.getLogger(__name__)

KEY_PREFIX = "audiosocket:session:"
TRANSCRIPT_KEY_PREFIX = "call:transcript:"
USAGE_KEY_PREFIX = "call:usage:"
INJECT_CHANNEL_PREFIX = "call:inject:"
AGENDA_KEY_PREFIX = "call:agenda:"
AGENDA_CHANNEL_PREFIX = "call:agenda:"
ACTION_KEY_PREFIX = "call:action:"
ACTION_CHANNEL_PREFIX = "call:action:"
SESSION_TTL_BUFFER_SECONDS = 300
MIN_TRANSCRIPT_TTL_SECONDS = 600
DEFAULT_TRANSCRIPT_TTL_SECONDS = 3600

_INVALID_CALL_ID = re.compile(r"[\x00-\x1f\x7f/\\*]")


def is_valid_call_id(call_id: str) -> bool:
    """Return True when call_id is safe to use as a Redis key suffix."""
    normalized = call_id.strip()
    return bool(normalized) and _INVALID_CALL_ID.search(normalized) is None


def transcript_ttl_seconds(context: Mapping[str, str]) -> int:
    """TTL for call:transcript keys based on handshake max_hangup_at."""
    raw = context.get("max_hangup_at", "").strip()
    if raw:
        try:
            deadline = datetime.fromisoformat(raw)
            if deadline.tzinfo is None:
                deadline = deadline.replace(tzinfo=timezone.utc)
            remaining = (deadline - datetime.now(timezone.utc)).total_seconds()
            return max(MIN_TRANSCRIPT_TTL_SECONDS, int(remaining) + SESSION_TTL_BUFFER_SECONDS)
        except ValueError:
            logger.warning("Invalid max_hangup_at=%r; using default transcript TTL", raw)
    return DEFAULT_TRANSCRIPT_TTL_SECONDS


class RedisContextStore:
    def __init__(self, redis_url: str) -> None:
        self._client = redis.Redis.from_url(redis_url, decode_responses=True)

    def _session_key(self, call_uuid: bytes) -> str:
        return f"{KEY_PREFIX}{uuid_hex(call_uuid)}"

    def _transcript_key(self, call_id: str) -> str:
        return f"{TRANSCRIPT_KEY_PREFIX}{call_id}"

    def _usage_key(self, call_id: str) -> str:
        return f"{USAGE_KEY_PREFIX}{call_id}"

    def inject_channel(self, call_id: str) -> str:
        return f"{INJECT_CHANNEL_PREFIX}{call_id}"

    def agenda_key(self, call_id: str) -> str:
        return f"{AGENDA_KEY_PREFIX}{call_id}"

    def agenda_channel(self, call_id: str) -> str:
        return f"{AGENDA_CHANNEL_PREFIX}{call_id}"

    def action_channel(self, call_id: str) -> str:
        return f"{ACTION_CHANNEL_PREFIX}{call_id}"

    def subscribe_action(
        self,
        call_id: str,
        stop: threading.Event,
        on_message: Callable[[dict[str, str]], None],
    ) -> None:
        """Block until stop is set, invoking on_message for each action payload."""
        if not is_valid_call_id(call_id):
            return
        channel = self.action_channel(call_id)
        pubsub = self._client.pubsub(ignore_subscribe_messages=True)
        pubsub.subscribe(channel)
        try:
            while not stop.is_set():
                message = pubsub.get_message(timeout=1.0)
                if message is None or message.get("type") != "message":
                    continue
                data = message.get("data")
                if isinstance(data, bytes):
                    data = data.decode("utf-8")
                if not isinstance(data, str):
                    continue
                try:
                    payload = json.loads(data)
                except json.JSONDecodeError:
                    logger.warning("Invalid action payload on %s", channel)
                    continue
                if not isinstance(payload, dict):
                    continue
                action = str(payload.get("action") or "").strip()
                if not action:
                    continue
                on_message(payload)
        finally:
            pubsub.unsubscribe(channel)
            pubsub.close()

    def get_agenda(self, call_id: str) -> dict[str, str]:
        if not is_valid_call_id(call_id):
            return {}
        data = self._client.hgetall(self.agenda_key(call_id))
        return dict(data) if data else {}

    def delete_agenda(self, call_id: str) -> None:
        if not is_valid_call_id(call_id):
            return
        self._client.delete(self.agenda_key(call_id))

    def subscribe_inject(
        self,
        call_id: str,
        stop: threading.Event,
        on_message: Callable[[dict[str, str]], None],
    ) -> None:
        """Block until stop is set, invoking on_message for each inject payload."""
        if not is_valid_call_id(call_id):
            return
        channel = self.inject_channel(call_id)
        pubsub = self._client.pubsub(ignore_subscribe_messages=True)
        pubsub.subscribe(channel)
        try:
            while not stop.is_set():
                message = pubsub.get_message(timeout=1.0)
                if message is None or message.get("type") != "message":
                    continue
                data = message.get("data")
                if isinstance(data, bytes):
                    data = data.decode("utf-8")
                if not isinstance(data, str):
                    continue
                try:
                    payload = json.loads(data)
                except json.JSONDecodeError:
                    logger.warning("Invalid inject payload on %s", channel)
                    continue
                if not isinstance(payload, dict):
                    continue
                text = str(payload.get("text") or "").strip()
                skill = str(payload.get("skill") or "").strip()
                if not text and not skill:
                    continue
                on_message(payload)
        finally:
            pubsub.unsubscribe(channel)
            pubsub.close()

    def get(self, call_uuid: bytes) -> Optional[dict[str, str]]:
        data = self._client.hgetall(self._session_key(call_uuid))
        return dict(data) if data else None

    def publish_transcript_update(
        self,
        call_id: str,
        mapping: Mapping[str, str],
        ttl_seconds: int,
    ) -> None:
        """HSET + EXPIRE transcript hash and PUBLISH live update for Server consumers."""
        self._publish_hash(self._transcript_key(call_id), call_id, mapping, ttl_seconds)

    def publish_usage_update(
        self,
        call_id: str,
        mapping: Mapping[str, str],
        ttl_seconds: int,
    ) -> None:
        """HSET + EXPIRE usage hash and PUBLISH final usage for Server consumers."""
        self._publish_hash(self._usage_key(call_id), call_id, mapping, ttl_seconds)

    def _publish_hash(
        self,
        key: str,
        call_id: str,
        mapping: Mapping[str, str],
        ttl_seconds: int,
    ) -> None:
        if not mapping:
            return
        if not is_valid_call_id(call_id):
            raise ValueError(f"Invalid call_id for Redis publish: {call_id!r}")
        if ttl_seconds < MIN_TRANSCRIPT_TTL_SECONDS:
            ttl_seconds = MIN_TRANSCRIPT_TTL_SECONDS

        fields = {str(k): str(v) for k, v in mapping.items()}
        self._client.hset(key, mapping=fields)
        self._client.expire(key, ttl_seconds)
        self._client.publish(key, json.dumps(_publish_payload(fields), ensure_ascii=False))

    def delete(self, call_uuid: bytes) -> None:
        self._client.delete(self._session_key(call_uuid))


def _publish_payload(fields: Mapping[str, str]) -> dict[str, object]:
    payload: dict[str, object] = {}
    for key, value in fields.items():
        if key in ("transcript", "usage"):
            try:
                payload[key] = json.loads(value)
            except json.JSONDecodeError:
                payload[key] = value
        else:
            payload[key] = value
    return payload


def redis_url_from_env() -> str:
    return os.getenv("REDIS_URL", "redis://localhost:6379/1")
