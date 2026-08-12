"""Tests for greeting WAV loader."""

from __future__ import annotations

import wave
from pathlib import Path

import pytest

from audiosocket_protocol import AUDIO_8K_FRAME_BYTES
from audio.greeting import load_greeting_frames


def test_load_greeting_frames_8k_mono(tmp_path: Path) -> None:
    path = tmp_path / "greeting.wav"
    pcm = b"\x01\x02" * 400
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(8000)
        wav.writeframes(pcm)

    frames = load_greeting_frames(path)
    assert len(frames) >= 1
    assert all(len(frame) == AUDIO_8K_FRAME_BYTES for frame in frames)
    assert frames[0].startswith(b"\x01\x02")


def test_load_greeting_frames_resamples(tmp_path: Path) -> None:
    path = tmp_path / "greeting.wav"
    pcm = b"\x03\x04" * 800
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(pcm)

    frames = load_greeting_frames(path)
    assert len(frames) >= 1
    assert all(len(frame) == AUDIO_8K_FRAME_BYTES for frame in frames)


def test_load_greeting_frames_24bit_stereo(tmp_path: Path) -> None:
    path = tmp_path / "greeting.wav"
    # Two 24-bit little-endian samples per frame (stereo).
    pcm = bytes(
        [
            0x00,
            0x10,
            0x00,  # ch0 -> 0x001000 >> 8 = 16
            0x00,
            0x20,
            0x00,  # ch1 -> 0x002000 >> 8 = 32
        ]
        * 400
    )
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(3)
        wav.setframerate(44100)
        wav.writeframes(pcm)

    frames = load_greeting_frames(path)
    assert len(frames) >= 1
    assert all(len(frame) == AUDIO_8K_FRAME_BYTES for frame in frames)


def test_missing_greeting_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_greeting_frames(tmp_path / "missing.wav")
