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


def test_delayed_first_chunk_does_not_burst_catch_up() -> None:
    """Waiting on TTS must not dump a backlog of frames into the socket."""
    sock = _RecordingSocket()
    stop = threading.Event()
    sender = CallerAudioSender(sock, b"\x05" * 16, {"user_id": "u5"}, stop)
    started = threading.Event()
    result: list[bool] = []

    def _delayed_chunks():
        started.set()
        time.sleep(0.25)  # simulate LLM/TTS time-to-first-audio
        # ~1s of audio in one chunk
        yield b"\x01\x02" * 160 * 50

    def _run() -> None:
        result.append(
            sender.send_pcm_stream(_delayed_chunks(), realtime=True)
        )

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    assert started.wait(timeout=1)
    time.sleep(0.35)  # 0.25 delay + ~0.1s of paced playback
    sender.interrupt_playback()
    thread.join(timeout=2)
    assert result == [False]
    # ~0.1s of realtime audio ≈ 5 frames; allow some slack, never ~50.
    assert len(sock.sent) < 20


def test_interrupt_stops_within_large_chunk() -> None:
    """Interrupt must cut in during frame pacing of one large PCM chunk."""
    sock = _RecordingSocket()
    stop = threading.Event()
    sender = CallerAudioSender(sock, b"\x04" * 16, {"user_id": "u4"}, stop)
    # ~2s of audio in a single chunk (100 frames * 20ms).
    large_chunk = b"\x01\x02" * 160 * 100
    result: list[bool] = []

    def _run() -> None:
        result.append(
            sender.send_pcm_stream(iter([large_chunk]), realtime=True)
        )

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    time.sleep(0.08)
    sender.interrupt_playback()
    thread.join(timeout=2)
    assert result == [False]
    # Should stop well before draining all 100 frames.
    assert len(sock.sent) < 40


def test_newer_stream_does_not_revive_interrupted_playback() -> None:
    """A queued sender must not clear interrupt for the stream still holding the lock."""
    sock = _RecordingSocket()
    stop = threading.Event()
    sender = CallerAudioSender(sock, b"\x03" * 16, {"user_id": "u3"}, stop)
    first_done = threading.Event()
    first_result: list[bool] = []

    def _long_stream():
        for _ in range(200):
            yield b"\x01\x02" * 160
            time.sleep(0.01)

    def _run_first() -> None:
        first_result.append(sender.send_pcm_stream(_long_stream(), realtime=True))
        first_done.set()

    first = threading.Thread(target=_run_first, daemon=True)
    first.start()
    time.sleep(0.05)
    sent_before = len(sock.sent)
    assert sent_before > 0

    sender.interrupt_playback()

    # Mimic a barge-in restart: new generation enters send_pcm_stream while the
    # previous one still holds the send lock.
    second_started = threading.Event()
    second_result: list[bool] = []

    def _short_stream():
        second_started.set()
        yield b"\x03\x04" * 160

    def _run_second() -> None:
        second_result.append(sender.send_pcm_stream(_short_stream(), realtime=False))

    second = threading.Thread(target=_run_second, daemon=True)
    second.start()
    assert second_started.wait(timeout=2)

    first.join(timeout=2)
    second.join(timeout=2)
    assert first_done.is_set()
    assert first_result == [False]
    # First stream must stop soon after interrupt, not drain the full 200 frames.
    assert len(sock.sent) < sent_before + 30
