"""Tests for RedisContextStore."""

from __future__ import annotations

from typing import Any, Mapping
from uuid import UUID

from audiosocket_protocol import uuid_hex
from redis_context import KEY_PREFIX, RedisContextStore


class _FakeRedis:
    def __init__(self) -> None:
        self.hashes: dict[str, dict[str, str]] = {}

    def hgetall(self, key: str) -> dict[str, str]:
        return dict(self.hashes.get(key, {}))

    def hset(self, key: str, mapping: Mapping[str, Any] | None = None, **kwargs: Any) -> int:
        data = dict(mapping or {})
        data.update({str(k): str(v) for k, v in kwargs.items()})
        bucket = self.hashes.setdefault(key, {})
        bucket.update({str(k): str(v) for k, v in data.items()})
        return len(data)

    def delete(self, key: str) -> int:
        return 1 if self.hashes.pop(key, None) is not None else 0


def test_update_fields_hsets_onto_session_hash() -> None:
    store = RedisContextStore.__new__(RedisContextStore)
    fake = _FakeRedis()
    store._client = fake  # type: ignore[attr-defined]
    call_uuid = UUID("12345678-1234-5678-1234-567812345678").bytes
    key = f"{KEY_PREFIX}{uuid_hex(call_uuid)}"
    fake.hashes[key] = {"user_id": "42", "remote_user": "caller"}

    store.update_fields(
        call_uuid,
        {"transcript": '[{"speaker":"caller","text":"hi"}]', "usage": "{}"},
    )

    assert fake.hashes[key]["user_id"] == "42"
    assert fake.hashes[key]["transcript"] == '[{"speaker":"caller","text":"hi"}]'
    assert fake.hashes[key]["usage"] == "{}"


def test_update_fields_noop_on_empty_mapping() -> None:
    store = RedisContextStore.__new__(RedisContextStore)
    fake = _FakeRedis()
    store._client = fake  # type: ignore[attr-defined]
    call_uuid = UUID("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee").bytes

    store.update_fields(call_uuid, {})

    assert fake.hashes == {}
