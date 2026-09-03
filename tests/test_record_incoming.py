"""Tests for incoming call recording helpers and record-only session mode."""

from __future__ import annotations

import io
import uuid
import wave
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from audiosocket_protocol import (
    AudioSocketType,
    encode_hangup_message,
    encode_message,
)
from audio.record import (
    UPLINK_RATE,
    build_incoming_audio_path,
    pcm16_to_wav,
    save_label_from_context,
)
from session import CallSession


def test_save_label_from_context() -> None:
    label = save_label_from_context(
        {
            "call_uuid": "abc123",
            "user_id": "42",
            "remote_user": "1001",
        }
    )
    assert label == "abc123_42_1001"


def test_build_incoming_audio_path_uses_incoming_kind() -> None:
    path = build_incoming_audio_path("/tmp/incoming", "uuid_user_remote")
    assert path.parent == Path("/tmp/incoming")
    assert path.name.endswith("_uuid_user_remote_incoming.wav")


def test_pcm16_to_wav_roundtrip() -> None:
    pcm = b"\x01\x00" * 320
    wav_bytes = pcm16_to_wav(pcm, UPLINK_RATE)
    with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
        assert wav.getframerate() == UPLINK_RATE
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.readframes(wav.getnframes()) == pcm


class _RecordingSocket:
    def __init__(self, data: bytes) -> None:
        self._buffer = io.BytesIO(data)
        self.sent: list[bytes] = []

    def recv(self, size: int) -> bytes:
        return self._buffer.read(size)

    def settimeout(self, _timeout: float) -> None:
        return

    def sendall(self, data: bytes) -> None:
        self.sent.append(data)

    def close(self) -> None:
        return


@pytest.fixture
def call_uuid() -> bytes:
    return uuid.UUID("01234567-89ab-cdef-0123-456789abcdef").bytes


def test_record_only_session_saves_incoming_wav(
    call_uuid: bytes,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pcm = b"\x03\x00" * 320
    audio = encode_message(AudioSocketType.AUDIO_8K, pcm)
    sock = _RecordingSocket(
        encode_message(AudioSocketType.UUID, call_uuid) + audio + encode_hangup_message()
    )
    store = MagicMock()
    store.get.return_value = {"user_id": "7", "remote_user": "1001"}
    monkeypatch.setenv("RECORD_INCOMING_CALL", "true")
    monkeypatch.setenv("RECORD_INCOMING_DIR", str(tmp_path))

    session = CallSession(sock, ("127.0.0.1", 12345), store, "/greeting.wav", MagicMock())
    session.run()

    store.delete.assert_called_once_with(call_uuid)
    wav_files = list(tmp_path.glob("*_incoming.wav"))
    assert len(wav_files) == 1
    with wave.open(str(wav_files[0]), "rb") as wav:
        assert wav.readframes(wav.getnframes()) == pcm
    assert not any(
        payload.startswith(bytes([AudioSocketType.AUDIO_8K]))
        for payload in sock.sent
    )
