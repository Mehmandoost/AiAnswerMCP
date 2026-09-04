"""ElevenLabs TTS: realtime TTS WebSocket, or Text-to-Dialogue for v3 models."""

from __future__ import annotations

import base64
import json
import logging
import queue
import threading
import urllib.parse
from collections.abc import Iterator
from typing import Any

from elevenlabs import ElevenLabs
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect as websocket_connect

from audio.resample import resample_pcm
from tts.base import TtsSynthesizer, count_text_chunks

logger = logging.getLogger(__name__)

SOURCE_RATE = 16000
TARGET_RATE = 8000
DEFAULT_MODEL = "eleven_turbo_v2_5"
OUTPUT_FORMAT = "pcm_16000"
_RECV_TIMEOUT_SECS = 0.05
_TEXT_SENTINEL = object()


def _until_cancelled(
    text_chunks: Iterator[str],
    cancel: threading.Event,
) -> Iterator[str]:
    for chunk in text_chunks:
        if cancel.is_set():
            return
        yield chunk


def _is_v3_dialogue_model(model_id: str) -> bool:
    return model_id.startswith("eleven_v3")


def _client_api_key(client: ElevenLabs) -> str | None:
    wrapper = getattr(client, "_client_wrapper", None)
    if wrapper is None:
        return None
    key = getattr(wrapper, "_api_key", None)
    return key if isinstance(key, str) and key else None


def _ws_origin(client: ElevenLabs) -> str:
    wrapper = getattr(client, "_client_wrapper", None)
    if wrapper is None:
        return "wss://api.elevenlabs.io"
    parsed = urllib.parse.urlparse(wrapper.get_base_url())
    scheme = "wss" if parsed.scheme in ("https", "wss") else "ws"
    return urllib.parse.urlunparse((scheme, parsed.netloc, "", "", "", "")).rstrip(
        "/"
    )


def _dialogue_ws_url(
    client: ElevenLabs,
    *,
    model_id: str,
    language_code: str | None,
) -> str:
    params = {"model_id": model_id, "output_format": OUTPUT_FORMAT}
    if language_code:
        params["language_code"] = language_code
    return f"{_ws_origin(client)}/v1/text-to-dialogue/stream-input?{urllib.parse.urlencode(params)}"


class ElevenLabsTtsSynthesizer(TtsSynthesizer):
    def __init__(
        self,
        client: ElevenLabs,
        *,
        voice_id: str,
        model_id: str = DEFAULT_MODEL,
        api_key: str | None = None,
        language_code: str | None = None,
    ) -> None:
        self._client = client
        self._voice_id = voice_id
        self._model_id = model_id
        self._api_key = api_key or _client_api_key(client)
        stripped = language_code.strip() if language_code else ""
        self._language_code = stripped or None
        self._requests = 0
        self._characters = 0
        self._bytes = 0

    def stream(
        self,
        text_chunks: Iterator[str],
        cancel: threading.Event,
    ) -> Iterator[bytes]:
        protocol = (
            "text-to-dialogue" if _is_v3_dialogue_model(self._model_id) else "text-to-speech"
        )
        logger.info(
            "ElevenLabsTtsSynthesizer starting stream model=%s protocol=%s",
            self._model_id,
            protocol,
        )
        chunk_count = 0
        byte_count = 0
        sent_any = False

        def _on_text(chunk: str) -> None:
            nonlocal sent_any
            sent_any = True
            self._characters += len(chunk)

        counted = count_text_chunks(text_chunks, _on_text)
        try:
            audio = (
                self._stream_dialogue(counted, cancel)
                if _is_v3_dialogue_model(self._model_id)
                else self._stream_tts(counted, cancel)
            )
            for pcm_chunk in audio:
                if cancel.is_set():
                    logger.debug("ElevenLabs TTS stream cancelled")
                    break
                if not pcm_chunk:
                    continue
                pcm_8k = resample_pcm(pcm_chunk, SOURCE_RATE, TARGET_RATE)
                if pcm_8k:
                    chunk_count += 1
                    byte_count += len(pcm_8k)
                    self._bytes += len(pcm_8k)
                    yield pcm_8k
        except Exception as exc:
            logger.error("ElevenLabs TTS stream failed: %s", exc)
        if sent_any:
            self._requests += 1
        logger.info(
            "ElevenLabsTtsSynthesizer finished chunks=%s bytes=%s",
            chunk_count,
            byte_count,
        )

    def usage(self) -> dict[str, object]:
        audio_secs = self._bytes / (TARGET_RATE * 2)
        return {
            "provider": "elevenlabs",
            "model": self._model_id,
            "usage": {
                "requests": self._requests,
                "characters": self._characters,
                "audio_secs": audio_secs,
                "bytes": self._bytes,
            },
        }

    def _stream_tts(
        self,
        text_chunks: Iterator[str],
        cancel: threading.Event,
    ) -> Iterator[bytes]:
        # Pass voice_settings=None: SDK default is Ellipsis, which breaks .dict().
        return self._client.text_to_speech.convert_realtime(
            voice_id=self._voice_id,
            text=_until_cancelled(text_chunks, cancel),
            model_id=self._model_id,
            output_format=OUTPUT_FORMAT,
            voice_settings=None,
        )

    def _stream_dialogue(
        self,
        text_chunks: Iterator[str],
        cancel: threading.Event,
    ) -> Iterator[bytes]:
        if not self._api_key:
            raise RuntimeError("ElevenLabs API key is required for text-to-dialogue TTS")

        url = _dialogue_ws_url(
            self._client,
            model_id=self._model_id,
            language_code=self._language_code,
        )
        logger.info("ElevenLabs TTS dialogue websocket url=%s", url)
        text_queue: queue.Queue[object] = queue.Queue()

        def _pump_text() -> None:
            try:
                for chunk in _until_cancelled(text_chunks, cancel):
                    text_queue.put(chunk)
            finally:
                text_queue.put(_TEXT_SENTINEL)

        pump = threading.Thread(
            target=_pump_text,
            name="elevenlabs-ttd-text",
            daemon=True,
        )
        pump.start()

        headers = {"xi-api-key": self._api_key}
        with websocket_connect(url, additional_headers=headers) as socket:
            socket.send(
                json.dumps(
                    {
                        "voices": [self._voice_id],
                        "xi_api_key": self._api_key,
                    }
                )
            )
            text_closed = False
            while not cancel.is_set():
                if not text_closed:
                    text_closed = _send_pending_dialogue_text(
                        socket,
                        text_queue,
                        voice_id=self._voice_id,
                    )
                try:
                    raw = socket.recv(_RECV_TIMEOUT_SECS)
                except TimeoutError:
                    continue
                except ConnectionClosed:
                    break
                msg = _parse_dialogue_message(raw)
                error = msg.get("error")
                if error and not msg.get("audio"):
                    detail = msg.get("message") or error
                    raise RuntimeError(f"ElevenLabs text-to-dialogue error: {detail}")
                audio = msg.get("audio")
                if isinstance(audio, str) and audio:
                    yield base64.b64decode(audio)
                if msg.get("is_final"):
                    break


def _send_pending_dialogue_text(
    socket: Any,
    text_queue: queue.Queue[object],
    *,
    voice_id: str,
) -> bool:
    while True:
        try:
            item = text_queue.get_nowait()
        except queue.Empty:
            return False
        if item is _TEXT_SENTINEL:
            socket.send(json.dumps({"flush": True, "close_socket": True}))
            return True
        if isinstance(item, str) and item:
            socket.send(
                json.dumps(
                    {
                        "inputs": [
                            {
                                "text": item,
                                "voice_id": voice_id,
                            }
                        ]
                    }
                )
            )


def _parse_dialogue_message(raw: str | bytes) -> dict[str, Any]:
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Unexpected ElevenLabs dialogue payload: {parsed!r}")
    return parsed
