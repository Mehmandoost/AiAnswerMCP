"""Tests for WebRTC VAD."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from transcription.vad import VadSettings, WebRtcVad


def test_vad_detects_speech_and_end() -> None:
    vad_engine = MagicMock()
    vad_engine.is_speech.side_effect = [False, True, True, False, False, False]
    settings = VadSettings(
        silence_ms=60,
        min_speech_ms=40,
        frame_ms=20,
    )
    with patch("transcription.vad._make_webrtc_vad", return_value=vad_engine):
        vad = WebRtcVad(settings)

    silence = b"\x00\x00" * 160
    speech = b"\x01\x00" * 160

    assert vad.process(silence) == (False, False)
    started, _ = vad.process(speech)
    assert not started
    started, _ = vad.process(speech)
    assert started
    assert vad.in_speech

    ended = False
    for _ in range(3):
        _, ended = vad.process(silence)
    assert ended
    assert not vad.in_speech


def test_vad_buffers_partial_frames() -> None:
    vad_engine = MagicMock()
    vad_engine.is_speech.return_value = True
    settings = VadSettings(min_speech_ms=20, silence_ms=20, frame_ms=20)
    with patch("transcription.vad._make_webrtc_vad", return_value=vad_engine):
        vad = WebRtcVad(settings)

    half = b"\x01\x00" * 80
    started, _ = vad.process(half)
    assert not started
    started, _ = vad.process(half)
    assert started
    assert vad_engine.is_speech.call_count == 1
