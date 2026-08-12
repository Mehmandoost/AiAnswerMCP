"""Tests for per-call downlink audio sender."""

from __future__ import annotations

import struct
import threading
import wave
from pathlib import Path

import pytest

from audiosocket_protocol import AudioSocketType, AUDIO_8K_FRAME_BYTES
from audio.downlink import CallerAudioSender


class _RecordingSocket:
    def __init__(self) -> None:
        self.sent: list[bytes] = []

    def sendall(self, data: bytes) -> None:
        self.sent.append(data)


def _decode_audio_payloads(messages: list[bytes]) -> list[bytes]:
    payloads: list[bytes] = []
    for message in messages:
        msg_type, length = struct.unpack(">BH", message[:3])
        assert msg_type == AudioSocketType.AUDIO_8K
        payloads.append(message[3 : 3 + length])
    return payloads


def test_send_wav_resamples_and_frames(tmp_path: Path) -> None:
    path = tmp_path / "reply.wav"
    pcm = b"\x05\x06" * 800
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(pcm)

    sock = _RecordingSocket()
    stop = threading.Event()
    sender = CallerAudioSender(sock, b"\x01" * 16, {"user_id": "u1"}, stop)
    assert sender.send_wav(path, realtime=False) is True

    payloads = _decode_audio_payloads(sock.sent)
    assert len(payloads) >= 1
    assert all(len(payload) == AUDIO_8K_FRAME_BYTES for payload in payloads)


def test_send_from_source_logs_and_skips_unknown_api(caplog: pytest.LogCaptureFixture) -> None:
    sock = _RecordingSocket()
    stop = threading.Event()
    sender = CallerAudioSender(sock, b"\x02" * 16, {"user_id": "u2"}, stop)

    with caplog.at_level("INFO"):
        assert sender.send_from_source("openai_tts", text="hello") is False

    assert sock.sent == []
    assert "MCP would fetch downlink audio source='openai_tts'" in caplog.text
    assert "MCP placeholder: source='openai_tts' is not wired yet" in caplog.text


def test_concurrent_senders_are_isolated(tmp_path: Path) -> None:
    paths = []
    for index in range(2):
        path = tmp_path / f"call_{index}.wav"
        pcm = bytes([index + 1, index + 2]) * 400
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(8000)
            wav.writeframes(pcm)
        paths.append(path)

    sockets = [_RecordingSocket(), _RecordingSocket()]
    stops = [threading.Event(), threading.Event()]
    senders = [
        CallerAudioSender(sockets[0], b"\x0a" * 16, {"user_id": "a"}, stops[0]),
        CallerAudioSender(sockets[1], b"\x0b" * 16, {"user_id": "b"}, stops[1]),
    ]

    errors: list[Exception] = []

    def _send(sender: CallerAudioSender, path: Path) -> None:
        try:
            sender.send_wav(path, realtime=False)
        except Exception as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=_send, args=(senders[0], paths[0])),
        threading.Thread(target=_send, args=(senders[1], paths[1])),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors
    assert len(sockets[0].sent) >= 1
    assert len(sockets[1].sent) >= 1
    assert sockets[0].sent != sockets[1].sent
