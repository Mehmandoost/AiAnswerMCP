"""Tests for ElevenLabs TTS adapter."""

from __future__ import annotations

import base64
import json
import struct
import threading
from collections.abc import Iterator
from unittest.mock import MagicMock, patch

from tts.elevenlabs import ElevenLabsTtsSynthesizer, _is_v3_dialogue_model


def _pcm16(*samples: int) -> bytes:
    return struct.pack(f"<{len(samples)}h", *samples)


def _synthesizer(client: MagicMock | None = None) -> ElevenLabsTtsSynthesizer:
    if client is None:
        client = MagicMock()
    return ElevenLabsTtsSynthesizer(client, voice_id="voice-1")


def test_stream_resamples_pcm_16000_to_8000() -> None:
    client = MagicMock()
    pcm_16k = _pcm16(1, 2, 3, 4, 5, 6, 7, 8)
    client.text_to_speech.convert_realtime.return_value = iter([pcm_16k])

    chunks = list(_synthesizer(client).stream(iter(["hello"]), threading.Event()))

    assert len(chunks) == 1
    assert len(chunks[0]) == 8
    client.text_to_speech.convert_realtime.assert_called_once()
    _, kwargs = client.text_to_speech.convert_realtime.call_args
    assert kwargs["output_format"] == "pcm_16000"
    assert kwargs["model_id"] == "eleven_turbo_v2_5"
    assert kwargs["voice_settings"] is None


def test_stream_skips_empty_chunks() -> None:
    client = MagicMock()
    pcm_16k = _pcm16(1, 2, 3, 4)
    client.text_to_speech.convert_realtime.return_value = iter([b"", pcm_16k])

    chunks = list(_synthesizer(client).stream(iter(["hi"]), threading.Event()))

    assert len(chunks) == 1
    assert len(chunks[0]) == 4


def test_stream_error_yields_nothing() -> None:
    client = MagicMock()
    client.text_to_speech.convert_realtime.side_effect = RuntimeError("boom")

    chunks = list(_synthesizer(client).stream(iter(["hi"]), threading.Event()))

    assert chunks == []


def test_stream_cancel_stops_text_and_audio() -> None:
    client = MagicMock()
    cancel = threading.Event()
    consumed: list[str] = []

    def _convert_realtime(
        voice_id: str,
        *,
        text: Iterator[str],
        **_kwargs: object,
    ) -> Iterator[bytes]:
        _ = voice_id
        for chunk in text:
            consumed.append(chunk)
        yield _pcm16(1, 2, 3, 4)
        cancel.set()
        yield _pcm16(5, 6, 7, 8)

    client.text_to_speech.convert_realtime.side_effect = _convert_realtime
    cancel.set()

    chunks = list(
        _synthesizer(client).stream(iter(["one", "two"]), cancel)
    )

    assert consumed == []
    assert chunks == []


def test_stream_cancel_mid_audio_stops_yielding() -> None:
    client = MagicMock()
    cancel = threading.Event()

    def _convert_realtime(
        voice_id: str,
        *,
        text: Iterator[str],
        **_kwargs: object,
    ) -> Iterator[bytes]:
        _ = voice_id
        list(text)
        yield _pcm16(1, 2, 3, 4)
        cancel.set()
        yield _pcm16(5, 6, 7, 8)

    client.text_to_speech.convert_realtime.side_effect = _convert_realtime

    chunks = list(_synthesizer(client).stream(iter(["hello"]), cancel))

    assert len(chunks) == 1
    assert len(chunks[0]) == 4


def test_v3_model_uses_dialogue_websocket_not_tts_stream() -> None:
    assert _is_v3_dialogue_model("eleven_v3")
    assert _is_v3_dialogue_model("eleven_v3_conversational")
    assert not _is_v3_dialogue_model("eleven_turbo_v2_5")
    assert not _is_v3_dialogue_model("eleven_flash_v2_5")


class _FakeDialogueSocket:
    def __init__(self, audio: bytes) -> None:
        self.sent: list[dict] = []
        self._audio = audio
        self._stage = 0

    def send(self, payload: str) -> None:
        self.sent.append(json.loads(payload))

    def recv(self, timeout: float | None = None) -> str:
        _ = timeout
        if not any(message.get("close_socket") for message in self.sent):
            raise TimeoutError()
        if self._stage == 0:
            self._stage = 1
            return json.dumps({"audio": base64.b64encode(self._audio).decode()})
        if self._stage == 1:
            self._stage = 2
            return json.dumps({"is_final": True})
        raise TimeoutError()

    def __enter__(self) -> _FakeDialogueSocket:
        return self

    def __exit__(self, *args: object) -> bool:
        _ = args
        return False


def _v3_synthesizer(client: MagicMock | None = None) -> ElevenLabsTtsSynthesizer:
    if client is None:
        client = MagicMock()
        client._client_wrapper = None
    return ElevenLabsTtsSynthesizer(
        client,
        voice_id="voice-1",
        model_id="eleven_v3_conversational",
        api_key="sk-test",
        language_code="fa",
    )


def test_v3_stream_sends_dialogue_protocol_and_resamples() -> None:
    client = MagicMock()
    client._client_wrapper = None
    client.text_to_speech.convert_realtime.side_effect = AssertionError(
        "v3 must not use TTS stream-input"
    )
    pcm_16k = _pcm16(1, 2, 3, 4, 5, 6, 7, 8)
    socket = _FakeDialogueSocket(pcm_16k)

    with patch("tts.elevenlabs.websocket_connect", return_value=socket) as connect:
        chunks = list(
            _v3_synthesizer(client).stream(iter(["سلام "]), threading.Event())
        )

    assert len(chunks) == 1
    assert len(chunks[0]) == 8
    client.text_to_speech.convert_realtime.assert_not_called()
    url = connect.call_args[0][0]
    assert "/v1/text-to-dialogue/stream-input" in url
    assert "model_id=eleven_v3_conversational" in url
    assert "output_format=pcm_16000" in url
    assert "language_code=fa" in url
    assert connect.call_args[1]["additional_headers"]["xi-api-key"] == "sk-test"
    assert socket.sent[0]["voices"] == ["voice-1"]
    assert socket.sent[0]["xi_api_key"] == "sk-test"
    assert socket.sent[1]["inputs"] == [
        {"text": "سلام ", "voice_id": "voice-1"}
    ]
    assert socket.sent[2] == {"flush": True, "close_socket": True}


def test_v3_stream_error_yields_nothing() -> None:
    socket = _FakeDialogueSocket(_pcm16(1, 2, 3, 4))

    def _recv(timeout: float | None = None) -> str:
        _ = timeout
        return json.dumps(
            {"error": "authentication_required", "message": "denied", "code": 403}
        )

    socket.recv = _recv  # type: ignore[method-assign]

    with patch("tts.elevenlabs.websocket_connect", return_value=socket):
        chunks = list(_v3_synthesizer().stream(iter(["hi"]), threading.Event()))

    assert chunks == []


def test_v3_missing_api_key_yields_nothing() -> None:
    client = MagicMock()
    client._client_wrapper = None
    synthesizer = ElevenLabsTtsSynthesizer(
        client,
        voice_id="voice-1",
        model_id="eleven_v3_conversational",
    )
    chunks = list(synthesizer.stream(iter(["hi"]), threading.Event()))
    assert chunks == []
    client.text_to_speech.convert_realtime.assert_not_called()


def test_elevenlabs_tts_usage_aggregates_characters_and_audio() -> None:
    client = MagicMock()
    pcm_16k = _pcm16(1, 2, 3, 4, 5, 6, 7, 8)

    def _convert_realtime(
        voice_id: str,
        *,
        text: Iterator[str],
        **_kwargs: object,
    ) -> Iterator[bytes]:
        _ = voice_id
        list(text)
        yield pcm_16k

    client.text_to_speech.convert_realtime.side_effect = _convert_realtime

    synthesizer = ElevenLabsTtsSynthesizer(
        client,
        voice_id="voice-1",
        model_id="eleven_flash_v2_5",
    )
    list(synthesizer.stream(iter(["hello", "!", ""]), threading.Event()))
    list(synthesizer.stream(iter(["ab"]), threading.Event()))

    usage = synthesizer.usage()
    assert usage["provider"] == "elevenlabs"
    assert usage["model"] == "eleven_flash_v2_5"
    assert usage["usage"]["requests"] == 2
    assert usage["usage"]["characters"] == 8  # hello! + ab
    assert usage["usage"]["bytes"] == 16  # two 8-byte 8 kHz frames
    assert usage["usage"]["audio_secs"] == 16 / (8000 * 2)
