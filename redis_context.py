"""Load and update call context in Redis by AudioSocket UUID."""

from __future__ import annotations

import logging
import os
from typing import Mapping, Optional

import redis

from audiosocket_protocol import uuid_hex

logger = logging.getLogger(__name__)

KEY_PREFIX = "audiosocket:session:"


class RedisContextStore:
    def __init__(self, redis_url: str) -> None:
        self._client = redis.Redis.from_url(redis_url, decode_responses=True)

    def _key(self, call_uuid: bytes) -> str:
        return f"{KEY_PREFIX}{uuid_hex(call_uuid)}"

    def get(self, call_uuid: bytes) -> Optional[dict[str, str]]:
        data = self._client.hgetall(self._key(call_uuid))
        return dict(data) if data else None

    def update_fields(self, call_uuid: bytes, mapping: Mapping[str, str]) -> None:
        """HSET fields onto the existing session hash (e.g. transcript, usage)."""
        if not mapping:
            return
        self._client.hset(self._key(call_uuid), mapping=dict(mapping))

    def delete(self, call_uuid: bytes) -> None:
        self._client.delete(self._key(call_uuid))


def redis_url_from_env() -> str:
    return os.getenv("REDIS_URL", "redis://localhost:6379/1")
