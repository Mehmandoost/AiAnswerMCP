"""Tests for Fish live TTS session (adapter-internal)."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from unittest.mock import MagicMock, patch

from fishaudio.types import TTSConfig

from tts.fish import FishTtsSynthesizer
from tts.fish_live import FishLiveTtsSession


def _session() -> FishLiveTtsSession:
    client = MagicMock()
    client.tts._client.client = MagicMock()
    client.tts._client.get_headers.return_value = {"Authorization": "Bearer test"}
    return FishLiveTtsSession(
        client,
        reference_id="voice-1",
        model="s2.1-pro",
        config=TTSConfig(format="pcm", sample_rate=8000),
    )


def test_fish_live_session_falls_back_when_not_connected() -> None:
    session = _session()
    session._ready.set()
    session._connected = False
    cancel = threading.Event()

    def _text() -> Iterator[str]:
        yield "hello"

    client = session._client
    client.tts.stream_websocket.return_value = iter([b"\x01\x02", b"\x03\x04"])

    chunks = list(session.synthesize(_text(), cancel))

    assert chunks == [b"\x01\x02", b"\x03\x04"]
    client.tts.stream_websocket.assert_called_once()


def test_fish_live_session_reconnect_on_live_failure() -> None:
    session = _session()
    session._ready.set()
    session._connected = True
    session._ws = MagicMock()
    cancel = threading.Event()

    with patch.object(session, "_synthesize_live", side_effect=RuntimeError("ws dead")):
        with patch.object(session, "_reconnect") as reconnect:
            chunks = list(session.synthesize(iter(["hi"]), cancel))

    reconnect.assert_called_once_with(force=True)
    assert chunks == []


def test_fish_live_session_close_disconnects() -> None:
    session = _session()
    ws_cm = MagicMock()
    session._ws_cm = ws_cm
    session._ws = MagicMock()
    session._connected = True

    session.close()

    assert session._closed
    assert not session._connected
    ws_cm.__exit__.assert_called_once()


def test_fish_tts_usage_aggregates_utf8_bytes_across_streams() -> None:
    client = MagicMock()
    client.tts._client.client = MagicMock()
    client.tts._client.get_headers.return_value = {"Authorization": "Bearer test"}

    def _stream_websocket(text: Iterator[str], **_kwargs: object) -> Iterator[bytes]:
        list(text)
        yield b"\x01\x02"

    client.tts.stream_websocket.side_effect = _stream_websocket

    synthesizer = FishTtsSynthesizer(client, reference_id="voice-1", model="s2.1-pro")
    synthesizer._session._ready.set()
    synthesizer._session._connected = False
    cancel = threading.Event()

    # "سلام" is 4 chars / 8 UTF-8 bytes; "hi" is 2 chars / 2 bytes
    list(synthesizer.stream(iter(["سلام", "", "hi"]), cancel))
    list(synthesizer.stream(iter(["x"]), cancel))
    synthesizer.close()

    assert synthesizer.usage() == {
        "provider": "fish",
        "model": "s2.1-pro",
        "usage": {
            "requests": 2,
            "utf8_bytes": 11,
            "characters": 7,
        },
    }
