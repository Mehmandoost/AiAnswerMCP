"""Tests for AudioSocket wire protocol."""

from __future__ import annotations

import io

from audiosocket_protocol import (
    AudioSocketType,
    decode_message,
    encode_audio_message,
    encode_hangup_message,
    encode_message,
    read_message,
)


def test_encode_decode_roundtrip() -> None:
    payload = b"\x00" * 320
    encoded = encode_audio_message(payload)
    message = decode_message(encoded)
    assert message.msg_type == AudioSocketType.AUDIO_8K
    assert message.payload == payload


def test_hangup_message() -> None:
    assert encode_hangup_message() == encode_message(AudioSocketType.HANGUP)


class _FakeSocket:
    def __init__(self, data: bytes) -> None:
        self._buffer = io.BytesIO(data)

    def recv(self, size: int) -> bytes:
        return self._buffer.read(size)


def test_read_message_from_socket() -> None:
    pcm = b"\x01" * 320
    data = encode_audio_message(pcm)
    message = read_message(_FakeSocket(data))
    assert message is not None
    assert message.msg_type == AudioSocketType.AUDIO_8K
    assert message.payload == pcm
