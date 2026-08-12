"""Asterisk AudioSocket wire protocol."""

from __future__ import annotations

import struct
import uuid
from dataclasses import dataclass
from enum import IntEnum

AUDIO_8K_FRAME_BYTES = 320


class AudioSocketType(IntEnum):
    HANGUP = 0x00
    UUID = 0x01
    DTMF = 0x03
    AUDIO_8K = 0x10
    ERROR = 0xFF


@dataclass(frozen=True)
class AudioSocketMessage:
    msg_type: int
    payload: bytes


def uuid_hex(call_uuid: bytes) -> str:
    return uuid.UUID(bytes=call_uuid).hex


def encode_message(msg_type: int, payload: bytes = b"") -> bytes:
    return struct.pack(">BH", msg_type, len(payload)) + payload


def encode_audio_message(pcm: bytes) -> bytes:
    return encode_message(AudioSocketType.AUDIO_8K, pcm)


def encode_hangup_message() -> bytes:
    return encode_message(AudioSocketType.HANGUP)


def encode_error_message(code: bytes = b"") -> bytes:
    return encode_message(AudioSocketType.ERROR, code)


def decode_message(data: bytes) -> AudioSocketMessage:
    if len(data) < 3:
        raise ValueError("AudioSocket message too short")
    msg_type, length = struct.unpack(">BH", data[:3])
    payload = data[3 : 3 + length]
    if len(payload) != length:
        raise ValueError("AudioSocket payload length mismatch")
    return AudioSocketMessage(msg_type=msg_type, payload=payload)


def read_message(sock) -> AudioSocketMessage | None:
    header = _recv_exact(sock, 3)
    if header is None:
        return None
    msg_type, length = struct.unpack(">BH", header)
    payload = _recv_exact(sock, length) if length else b""
    if length and payload is None:
        return None
    return AudioSocketMessage(msg_type=msg_type, payload=payload or b"")


def _recv_exact(sock, size: int) -> bytes | None:
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)
