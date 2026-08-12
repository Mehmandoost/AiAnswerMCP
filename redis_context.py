"""Load call context from Redis by AudioSocket UUID."""

from __future__ import annotations

import logging
import os
from typing import Optional

import redis

from audiosocket_protocol import uuid_hex

logger = logging.getLogger(__name__)

KEY_PREFIX = "audiosocket:session:"


class RedisContextStore:
    def __init__(self, redis_url: str) -> None:
        self._client = redis.Redis.from_url(redis_url, decode_responses=True)

    def get(self, call_uuid: bytes) -> Optional[dict[str, str]]:
        key = f"{KEY_PREFIX}{uuid_hex(call_uuid)}"
        data = self._client.hgetall(key)
        return dict(data) if data else None

    def delete(self, call_uuid: bytes) -> None:
        self._client.delete(f"{KEY_PREFIX}{uuid_hex(call_uuid)}")


def redis_url_from_env() -> str:
    return os.getenv("REDIS_URL", "redis://localhost:6379/1")
