"""Tests for RedisContextStore."""

from __future__ import annotations

import json
from typing import Any, Mapping
from uuid import UUID

from audiosocket_protocol import uuid_hex
from redis_context import (
    INJECT_CHANNEL_PREFIX,
    KEY_PREFIX,
    TRANSCRIPT_KEY_PREFIX,
    USAGE_KEY_PREFIX,
    RedisContextStore,
    is_valid_call_id,
    transcript_ttl_seconds,
)


class _FakeRedis:
    def __init__(self) -> None:
        self.hashes: dict[str, dict[str, str]] = {}
        self.expires: dict[str, int] = {}
        self.published: list[tuple[str, str]] = []

    def hgetall(self, key: str) -> dict[str, str]:
        return dict(self.hashes.get(key, {}))

    def hset(self, key: str, mapping: Mapping[str, Any] | None = None, **kwargs: Any) -> int:
        data = dict(mapping or {})
        data.update({str(k): str(v) for k, v in kwargs.items()})
        bucket = self.hashes.setdefault(key, {})
        bucket.update({str(k): str(v) for k, v in data.items()})
        return len(data)

    def expire(self, key: str, ttl_seconds: int) -> bool:
        self.expires[key] = ttl_seconds
        return True

    def publish(self, channel: str, message: str) -> int:
        self.published.append((channel, message))
        return 1

    def delete(self, key: str) -> int:
        self.expires.pop(key, None)
        return 1 if self.hashes.pop(key, None) is not None else 0


def test_publish_transcript_update_hsets_and_publishes_transcript_key() -> None:
    store = RedisContextStore.__new__(RedisContextStore)
    fake = _FakeRedis()
    store._client = fake  # type: ignore[attr-defined]
    call_id = "sip-call-abc123"
    key = f"{TRANSCRIPT_KEY_PREFIX}{call_id}"
    usage_key = f"{USAGE_KEY_PREFIX}{call_id}"

    store.publish_transcript_update(
        call_id,
        {
            "user_id": "42",
            "sip_call_id": call_id,
            "transcript": '[{"speaker":"caller","text":"hi"}]',
        },
        ttl_seconds=900,
    )

    assert fake.hashes[key]["user_id"] == "42"
    assert fake.hashes[key]["sip_call_id"] == call_id
    assert fake.hashes[key]["transcript"] == '[{"speaker":"caller","text":"hi"}]'
    assert usage_key not in fake.hashes
    assert fake.expires[key] == 900
    assert len(fake.published) == 1
    channel, message = fake.published[0]
    assert channel == key
    payload = json.loads(message)
    assert payload["user_id"] == "42"
    assert payload["sip_call_id"] == call_id
    assert payload["transcript"] == [{"speaker": "caller", "text": "hi"}]


def test_publish_usage_update_hsets_and_publishes_usage_key() -> None:
    store = RedisContextStore.__new__(RedisContextStore)
    fake = _FakeRedis()
    store._client = fake  # type: ignore[attr-defined]
    call_id = "sip-call-abc123"
    transcript_key = f"{TRANSCRIPT_KEY_PREFIX}{call_id}"
    usage_key = f"{USAGE_KEY_PREFIX}{call_id}"
    usage_json = '{"stt":{"provider":"mock","model":"","usage":{}}}'

    store.publish_usage_update(
        call_id,
        {
            "user_id": "42",
            "sip_call_id": call_id,
            "usage": usage_json,
        },
        ttl_seconds=900,
    )

    assert transcript_key not in fake.hashes
    assert fake.hashes[usage_key]["user_id"] == "42"
    assert fake.hashes[usage_key]["sip_call_id"] == call_id
    assert fake.hashes[usage_key]["usage"] == usage_json
    assert fake.expires[usage_key] == 900
    assert len(fake.published) == 1
    channel, message = fake.published[0]
    assert channel == usage_key
    payload = json.loads(message)
    assert payload["user_id"] == "42"
    assert payload["sip_call_id"] == call_id
    assert payload["usage"] == {"stt": {"provider": "mock", "model": "", "usage": {}}}


def test_publish_transcript_update_noop_on_empty_mapping() -> None:
    store = RedisContextStore.__new__(RedisContextStore)
    fake = _FakeRedis()
    store._client = fake  # type: ignore[attr-defined]

    store.publish_transcript_update("sip-call-1", {}, ttl_seconds=900)

    assert fake.hashes == {}
    assert fake.published == []


def test_publish_transcript_update_rejects_invalid_call_id() -> None:
    store = RedisContextStore.__new__(RedisContextStore)
    fake = _FakeRedis()
    store._client = fake  # type: ignore[attr-defined]

    try:
        store.publish_transcript_update("", {"transcript": "[]"}, ttl_seconds=900)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for empty call_id")

    assert fake.hashes == {}
    assert fake.published == []


def test_get_reads_audiosocket_session_only() -> None:
    store = RedisContextStore.__new__(RedisContextStore)
    fake = _FakeRedis()
    store._client = fake  # type: ignore[attr-defined]
    call_uuid = UUID("12345678-1234-5678-1234-567812345678").bytes
    session_key = f"{KEY_PREFIX}{uuid_hex(call_uuid)}"
    fake.hashes[session_key] = {
        "user_id": "42",
        "sip_call_id": "sip-call-xyz",
        "remote_user": "caller",
    }

    context = store.get(call_uuid)

    assert context == fake.hashes[session_key]
    assert f"{TRANSCRIPT_KEY_PREFIX}sip-call-xyz" not in fake.hashes


def test_is_valid_call_id() -> None:
    assert is_valid_call_id("sip-call-abc123")
    assert not is_valid_call_id("")
    assert not is_valid_call_id("call/with/slash")
    assert not is_valid_call_id("call*glob")


def test_transcript_ttl_seconds_defaults_without_deadline() -> None:
    assert transcript_ttl_seconds({}) == 3600


def test_transcript_ttl_seconds_uses_max_hangup_at() -> None:
    from datetime import datetime, timedelta, timezone

    deadline = datetime.now(timezone.utc) + timedelta(minutes=10)
    ttl = transcript_ttl_seconds({"max_hangup_at": deadline.isoformat()})
    assert 600 <= ttl <= 900 + 300


def test_inject_channel_prefix() -> None:
    store = RedisContextStore.__new__(RedisContextStore)
    assert store.inject_channel("sip-call-abc123") == f"{INJECT_CHANNEL_PREFIX}sip-call-abc123"
