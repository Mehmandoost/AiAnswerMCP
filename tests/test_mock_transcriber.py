"""Tests for mock transcription adapter."""

from __future__ import annotations

from transcription.mock import MockTranscriber


def test_mock_transcriber_accumulates_and_resets() -> None:
    transcriber = MockTranscriber()
    transcriber.start({"user_id": "42", "remote_user": "1001"})
    transcriber.feed(b"\x00" * 320)
    transcriber.feed(b"\x00" * 320)
    transcriber.flush()
    assert transcriber._frame_count == 0
    assert transcriber._byte_count == 0
