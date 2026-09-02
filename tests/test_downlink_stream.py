"""Tests for downlink interrupt and PCM streaming."""

from __future__ import annotations

import struct
import threading
import time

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


def test_send_pcm_stream_frames_chunks() -> None:
    sock = _RecordingSocket()
    stop = threading.Event()
    sender = CallerAudioSender(sock, b"\x01" * 16, {"user_id": "u1"}, stop)

    def _chunks():
        yield b"\x07\x08" * 200
        yield b"\x09\x0a" * 200

    assert sender.send_pcm_stream(_chunks(), realtime=False) is True
    payloads = _decode_audio_payloads(sock.sent)
    assert len(payloads) >= 2
    assert all(len(payload) == AUDIO_8K_FRAME_BYTES for payload in payloads)


def test_interrupt_playback_stops_stream() -> None:
    sock = _RecordingSocket()
    stop = threading.Event()
    sender = CallerAudioSender(sock, b"\x02" * 16, {"user_id": "u2"}, stop)

    def _slow_stream():
        for _ in range(50):
            if stop.is_set():
                break
            yield b"\x01\x02" * 160
            time.sleep(0.01)

    thread = threading.Thread(
        target=lambda: sender.send_pcm_stream(_slow_stream(), realtime=True),
        daemon=True,
    )
    thread.start()
    time.sleep(0.05)
    sender.interrupt_playback()
    thread.join(timeout=2)
    assert len(sock.sent) < 50 * 2
