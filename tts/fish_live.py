"""Fish Audio persistent WebSocket TTS session (adapter-internal)."""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import ormsgpack
from fishaudio import FishAudio
from fishaudio.resources.realtime import iter_websocket_audio
from fishaudio.types import (
    CloseEvent,
    FlushEvent,
    StartEvent,
    TextEvent,
    TTSConfig,
    TTSRequest,
)
from httpx_ws import WebSocketSession, connect_ws

logger = logging.getLogger(__name__)

_WS_PATH = "/v1/tts/live"


def _config_to_request(config: TTSConfig, *, reference_id: str | None) -> TTSRequest:
    return TTSRequest(
        text="",
        chunk_length=config.chunk_length,
        format=config.format,
        sample_rate=config.sample_rate,
        mp3_bitrate=config.mp3_bitrate,
        opus_bitrate=config.opus_bitrate,
        references=config.references,
        reference_id=reference_id or config.reference_id,
        normalize=config.normalize,
        latency=config.latency,
        prosody=config.prosody,
        top_p=config.top_p,
        temperature=config.temperature,
        max_new_tokens=config.max_new_tokens,
        repetition_penalty=config.repetition_penalty,
        min_chunk_length=config.min_chunk_length,
        condition_on_previous_chunks=config.condition_on_previous_chunks,
        early_stop_threshold=config.early_stop_threshold,
    )


class FishLiveTtsSession:
    """One WebSocket per call; Start/Text/Close cycle per synthesis turn."""

    def __init__(
        self,
        client: FishAudio,
        *,
        reference_id: str | None,
        model: str,
        config: TTSConfig,
    ) -> None:
        self._client = client
        self._wrapper = client.tts._client
        self._reference_id = reference_id
        self._model = model
        self._config = config
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._closed = False
        self._ws: WebSocketSession | None = None
        self._ws_cm: Any = None
        self._connected = False

    def warm(self) -> None:
        thread = threading.Thread(
            target=self._warm_worker,
            name="fish-tts-warm",
            daemon=True,
        )
        thread.start()

    def wait_until_ready(self, timeout: float = 10.0) -> bool:
        if not self._ready.wait(timeout):
            logger.warning("FishLiveTtsSession not ready within %.1fs", timeout)
            return False
        if self._closed:
            return False
        if not self._connected:
            logger.warning(
                "FishLiveTtsSession warm finished without live connection; "
                "will use one-shot fallback per turn"
            )
        return True

    def synthesize(
        self,
        text_chunks: Iterator[str],
        cancel: threading.Event,
    ) -> Iterator[bytes]:
        if self._closed:
            return

        if not self._connected and not self._ready.is_set():
            self._ready.wait(timeout=10.0)

        if self._connected:
            try:
                yield from self._synthesize_live(text_chunks, cancel)
                return
            except Exception as exc:
                logger.warning(
                    "FishLiveTtsSession live turn failed: %s; reconnecting",
                    exc,
                )
                self._reconnect(force=True)
                return

        yield from self._fallback_stream(text_chunks, cancel)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._disconnect()

    def _warm_worker(self) -> None:
        try:
            self._ensure_connected()
        except Exception as exc:
            logger.error("FishLiveTtsSession warm failed: %s", exc)
        finally:
            self._ready.set()

    def _ensure_connected(self) -> None:
        with self._lock:
            if self._closed or self._ws is not None:
                return
            self._ws_cm = connect_ws(
                _WS_PATH,
                client=self._wrapper.client,
                headers=self._wrapper.get_headers({"model": self._model}),
            )
            self._ws = self._ws_cm.__enter__()
            self._connected = True
            logger.info(
                "FishLiveTtsSession websocket connected model=%s reference_id=%s",
                self._model,
                self._reference_id,
            )

    def _disconnect(self) -> None:
        self._connected = False
        if self._ws_cm is not None:
            try:
                self._ws_cm.__exit__(None, None, None)
            except Exception as exc:
                logger.debug("FishLiveTtsSession disconnect: %s", exc)
            self._ws_cm = None
            self._ws = None

    def _reconnect(self, *, force: bool = False) -> None:
        with self._lock:
            if self._closed:
                return
            if force:
                self._disconnect()
            try:
                self._ensure_connected()
            except Exception as exc:
                logger.error("FishLiveTtsSession reconnect failed: %s", exc)
                self._connected = False

    def _synthesize_live(
        self,
        text_chunks: Iterator[str],
        cancel: threading.Event,
    ) -> Iterator[bytes]:
        with self._lock:
            if self._ws is None:
                raise RuntimeError("Fish live websocket not connected")
            ws = self._ws

        request = _config_to_request(self._config, reference_id=self._reference_id)

        def _sender() -> None:
            ws.send_bytes(
                ormsgpack.packb(StartEvent(request=request).model_dump())
            )
            for chunk in text_chunks:
                if cancel.is_set():
                    break
                if not chunk:
                    continue
                ws.send_bytes(ormsgpack.packb(TextEvent(text=chunk).model_dump()))
            ws.send_bytes(ormsgpack.packb(FlushEvent().model_dump()))
            ws.send_bytes(ormsgpack.packb(CloseEvent().model_dump()))

        executor = ThreadPoolExecutor(max_workers=1)
        try:
            sender_future = executor.submit(_sender)
            yield from iter_websocket_audio(ws)
            sender_future.result()
        finally:
            executor.shutdown(wait=False)

    def _fallback_stream(
        self,
        text_chunks: Iterator[str],
        cancel: threading.Event,
    ) -> Iterator[bytes]:
        def _guarded_chunks() -> Iterator[str]:
            for chunk in text_chunks:
                if cancel.is_set():
                    break
                if chunk:
                    yield chunk

        logger.info(
            "FishLiveTtsSession using one-shot stream_websocket model=%s",
            self._model,
        )
        audio_stream = self._client.tts.stream_websocket(
            _guarded_chunks(),
            reference_id=self._reference_id,
            config=self._config,
            latency="balanced",
            model=self._model,  # type: ignore[arg-type]
        )
        for pcm_chunk in audio_stream:
            if cancel.is_set():
                break
            if pcm_chunk:
                yield pcm_chunk
