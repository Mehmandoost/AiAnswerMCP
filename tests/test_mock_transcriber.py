"""Tests for mock transcription adapter."""

from __future__ import annotations

from transcription.mock import MockTranscriber


def test_mock_transcriber_accumulates_and_reports_usage() -> None:
    transcriber = MockTranscriber()
    transcriber.start({"user_id": "42", "remote_user": "1001"}, callbacks=_noop_callbacks())
    transcriber.feed(b"\x00" * 320)
    transcriber.feed(b"\x00" * 320)
    transcriber.flush()
    assert transcriber._frame_count == 2
    assert transcriber._byte_count == 640
    usage = transcriber.usage()
    assert usage == {
        "provider": "mock",
        "model": "mock",
        "usage": {"frames": 2, "bytes": 640},
    }
    transcriber.close()
    assert transcriber.usage()["usage"] == {"frames": 2, "bytes": 640}


def _noop_callbacks():
    from transcription.base import TranscriberCallbacks

    return TranscriberCallbacks(on_text=lambda _t, _f: None, on_speech_start=lambda: None)
