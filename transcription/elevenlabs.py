"""ElevenLabs Scribe realtime STT with server-side VAD."""

from __future__ import annotations

import asyncio
import base64
import logging
import queue
import re
import struct
import threading
import time
import wave
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Optional

from elevenlabs import AudioFormat, CommitStrategy, ElevenLabs, RealtimeAudioOptions

from transcription.base import Transcriber, TranscriberCallbacks
from transcription.vad import VadSettings, WebRtcVad

logger = logging.getLogger(__name__)

_INITIAL_RETRY_DELAY_SECS = 1.0
_MAX_RETRY_DELAY_SECS = 30.0
_SESSION_START_TIMEOUT_SECS = 10.0
_SEND_POLL_INTERVAL_SECS = 0.02
_FEED_BACKPRESSURE_SECS = 0.05
_UPLINK_RMS_LOG_INTERVAL = 100
_SILENT_UPLINK_RMS = 100.0

# Scribe wants 100ms–1s chunks; AudioSocket frames are 20ms / 320 bytes at 8 kHz.
_SEND_CHUNK_BYTES = 1600  # 100ms of 8 kHz 16-bit mono
_SEND_LOG_INTERVAL = 25
UPLINK_RATE = 8000
# ~60 s of 20 ms AudioSocket frames; avoid dropping caller speech when EL send lags.
_UPLINK_QUEUE_MAX_FRAMES = 3000
_DEFAULT_SAVE_AUDIO_DIR = "debug/elevenlabs-uplink"

_FATAL_SESSION_EVENTS: tuple[str, ...] = (
    "auth_error",
    "quota_exceeded",
    "unaccepted_terms",
    "unaccepted_terms_error",
    "rate_limited",
    "resource_exhausted",
    "invalid_request",
)


class _FatalSessionError(RuntimeError):
    """ElevenLabs rejected the session; retrying will not help."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.retryable = False


class ElevenLabsTranscriber(Transcriber):
    """Native ElevenLabs Scribe realtime transcription."""

    def __init__(
        self,
        client: ElevenLabs,
        *,
        model_id: str = "scribe_v2_realtime",
        vad_silence_threshold_secs: float = 0.8,
        vad_threshold: float = 0.4,
        min_speech_duration_ms: int = 100,
        min_silence_duration_ms: int = 100,
        language_code: str | None = None,
        filter_background_audio: bool = True,
        save_sent_audio: bool = False,
        save_sent_audio_dir: str = _DEFAULT_SAVE_AUDIO_DIR,
        barge_in_vad: VadSettings | WebRtcVad | None = None,
    ) -> None:
        self._client = client
        self._model_id = model_id
        self._vad_silence_threshold_secs = vad_silence_threshold_secs
        self._vad_threshold = vad_threshold
        self._min_speech_duration_ms = min_speech_duration_ms
        self._min_silence_duration_ms = min_silence_duration_ms
        self._language_code = _normalize_elevenlabs_language(language_code)
        self._filter_background_audio = filter_background_audio
        self._save_sent_audio = save_sent_audio
        self._save_sent_audio_dir = save_sent_audio_dir
        self._callbacks: Optional[TranscriberCallbacks] = None
        self._assistant_busy = False
        self._barge_in_emitted = False
        if barge_in_vad is None:
            self._barge_in_vad: Any = WebRtcVad()
        elif isinstance(barge_in_vad, VadSettings):
            self._barge_in_vad = WebRtcVad(barge_in_vad)
        else:
            self._barge_in_vad = barge_in_vad
        self._stop = threading.Event()
        self._audio_queue: queue.Queue[Optional[bytes]] = queue.Queue(
            maxsize=_UPLINK_QUEUE_MAX_FRAMES
        )
        self._fed_pcm = bytearray()
        self._sent_pcm = bytearray()
        self._debug_pcm_lock = threading.Lock()
        self._save_label = "call"
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._async_stop: Optional[asyncio.Event] = None
        self._ready_event = threading.Event()
        self._had_connected_session = False
        self._thread: Optional[threading.Thread] = None
        self._connection: Any = None
        self._fatal_error: Optional[str] = None
        self._fed_frames = 0
        self._fed_bytes = 0

    def set_assistant_busy(self, busy: bool) -> None:
        was_busy = self._assistant_busy
        self._assistant_busy = busy
        if busy and not was_busy:
            # New assistant utterance: ignore speech already in progress so we
            # only barge-in on fresh caller energy after TTS starts.
            self._barge_in_emitted = False
            self._barge_in_vad.reset()
        elif not busy:
            self._barge_in_emitted = False

    def start(self, context: dict[str, str], callbacks: TranscriberCallbacks) -> None:
        self._apply_context_language(context)
        self._callbacks = callbacks
        self._fatal_error = None
        self._stop.clear()
        self._ready_event.clear()
        with self._debug_pcm_lock:
            self._fed_pcm.clear()
            self._sent_pcm.clear()
        self._save_label = _save_label_from_context(context)
        logger.info(
            "ElevenLabsTranscriber starting model=%s language=%s save_audio=%s",
            self._model_id,
            self._language_code or "auto",
            self._save_sent_audio,
        )
        self._thread = threading.Thread(
            target=self._run_loop,
            name="elevenlabs-stt",
            daemon=True,
        )
        self._thread.start()

    def wait_until_ready(self, timeout: float = 10.0) -> bool:
        return self._ready_event.wait(timeout=timeout)

    def feed(self, pcm: bytes) -> None:
        if self._stop.is_set() or not pcm:
            logger.warning(
                "ElevenLabsTranscriber feed ignored; stopped=%s pcm_len=%s",
                self._stop.is_set(),
                len(pcm),
            )
            return
        self._fed_frames += 1
        self._fed_bytes += len(pcm)
        if self._save_sent_audio:
            with self._debug_pcm_lock:
                self._fed_pcm.extend(pcm)
        self._maybe_local_barge_in(pcm)
        if self._fed_frames == 1 or self._fed_frames % _UPLINK_RMS_LOG_INTERVAL == 0:
            rms = _pcm_rms(pcm)
            level = "silent" if rms < _SILENT_UPLINK_RMS else "active"
            logger.info(
                "ElevenLabsTranscriber uplink fed frames=%s bytes=%s rms=%.0f %s",
                self._fed_frames,
                self._fed_bytes,
                rms,
                level,
            )
        deadline = time.monotonic() + 1.0
        while not self._stop.is_set():
            try:
                self._audio_queue.put(pcm, timeout=_FEED_BACKPRESSURE_SECS)
                return
            except queue.Full:
                if time.monotonic() >= deadline:
                    logger.warning(
                        "ElevenLabsTranscriber uplink queue full for 1s; dropping frame"
                    )
                    return

    def _maybe_local_barge_in(self, pcm: bytes) -> None:
        """Stop TTS as soon as local VAD hears speech; don't wait on cloud partials."""
        if not self._assistant_busy:
            self._barge_in_vad.process(pcm)
            return
        speech_started, _speech_ended = self._barge_in_vad.process(pcm)
        if speech_started and not self._barge_in_emitted:
            self._barge_in_emitted = True
            logger.info("ElevenLabsTranscriber local VAD barge-in")
            self._emit_speech_start()

    def flush(self) -> None:
        return

    def close(self) -> None:
        self._stop.set()
        self._audio_queue.put(None)
        if self._loop is not None and self._async_stop is not None:
            self._loop.call_soon_threadsafe(self._async_stop.set)
        if self._thread is not None:
            self._thread.join(timeout=3)
        self._persist_debug_audio()

    def _persist_debug_audio(self) -> None:
        if not self._save_sent_audio:
            return
        with self._debug_pcm_lock:
            fed_pcm = bytes(self._fed_pcm)
            sent_pcm = bytes(self._sent_pcm)
        if not fed_pcm and not sent_pcm:
            logger.info(
                "ElevenLabsTranscriber no debug audio to save label=%s",
                self._save_label,
            )
            return
        for kind, pcm in (("fed", fed_pcm), ("sent", sent_pcm)):
            if not pcm:
                logger.info(
                    "ElevenLabsTranscriber no %s audio to save label=%s",
                    kind,
                    self._save_label,
                )
                continue
            path = _build_debug_audio_path(self._save_sent_audio_dir, self._save_label, kind)
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(_pcm16_to_wav(pcm, UPLINK_RATE))
            except OSError as exc:
                logger.error(
                    "ElevenLabsTranscriber failed to save %s audio path=%s: %s",
                    kind,
                    path,
                    exc,
                )
                continue
            logger.info(
                "ElevenLabsTranscriber saved %s audio path=%s bytes=%s duration_ms=%s",
                kind,
                path,
                len(pcm),
                int(len(pcm) / 2 / UPLINK_RATE * 1000),
            )

    def _run_loop(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._async_stop = asyncio.Event()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._session_main())
        except RuntimeError as exc:
            if not self._stop.is_set() or "Event loop stopped" not in str(exc):
                raise
        finally:
            pending = asyncio.all_tasks(self._loop)
            for task in pending:
                task.cancel()
            if pending:
                self._loop.run_until_complete(
                    asyncio.gather(*pending, return_exceptions=True)
                )
            self._loop.close()

    async def _session_main(self) -> None:
        retry_delay = _INITIAL_RETRY_DELAY_SECS
        while not self._stop.is_set():
            if self._fatal_error is not None:
                logger.error(
                    "ElevenLabsTranscriber giving up: %s",
                    self._fatal_error,
                )
                return
            try:
                await self._run_connected_session()
                if self._stop.is_set():
                    return
                if self._fatal_error is not None:
                    return
                logger.warning("ElevenLabsTranscriber session ended; reconnecting.")
                if await self._wait_stop_or_timeout(retry_delay):
                    return
                retry_delay = min(retry_delay * 2, _MAX_RETRY_DELAY_SECS)
            except _FatalSessionError as exc:
                self._fatal_error = str(exc)
                logger.error(
                    "ElevenLabsTranscriber fatal session error: %s",
                    exc,
                )
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if self._stop.is_set():
                    return
                logger.error(
                    "ElevenLabsTranscriber connection failed: %s. Retrying in %.1fs.",
                    exc,
                    retry_delay,
                    exc_info=True,
                )
                if await self._wait_stop_or_timeout(retry_delay):
                    return
                retry_delay = min(retry_delay * 2, _MAX_RETRY_DELAY_SECS)

    async def _wait_stop_or_timeout(self, timeout: float) -> bool:
        """Wait up to timeout seconds. Return True if shutdown was requested."""
        if self._async_stop is None:
            await asyncio.sleep(timeout)
            return self._stop.is_set()
        try:
            await asyncio.wait_for(self._async_stop.wait(), timeout=timeout)
            return True
        except asyncio.TimeoutError:
            return self._stop.is_set()

    def _apply_context_language(self, context: dict[str, str]) -> None:
        override = _normalize_elevenlabs_language(
            context.get("language") or context.get("locale")
        )
        if override:
            self._language_code = override

    def _realtime_options(self) -> RealtimeAudioOptions:
        options = RealtimeAudioOptions(
            model_id=self._model_id,
            audio_format=AudioFormat.PCM_8000,
            sample_rate=8000,
            commit_strategy=CommitStrategy.VAD,
            vad_silence_threshold_secs=self._vad_silence_threshold_secs,
            vad_threshold=self._vad_threshold,
            min_speech_duration_ms=self._min_speech_duration_ms,
            min_silence_duration_ms=self._min_silence_duration_ms,
        )
        if self._language_code:
            options["language_code"] = self._language_code
        if self._filter_background_audio:
            options["filter_background_audio"] = True
        return options

    async def _run_connected_session(self) -> None:
        if self._stop.is_set():
            return
        options = self._realtime_options()
        closed = asyncio.Event()
        session_ready = asyncio.Event()
        session_failed = asyncio.Event()
        connection = await self._connect_realtime(
            options,
            closed,
            session_ready,
            session_failed,
        )
        if connection is None:
            return
        self._connection = connection
        if self._had_connected_session:
            dropped = self._clear_uplink_queue()
            if dropped:
                logger.warning(
                    "ElevenLabsTranscriber dropped %s stale uplink bytes on reconnect",
                    dropped,
                )
        else:
            self._had_connected_session = True
        logger.info(
            "ElevenLabsTranscriber connected language=%s",
            self._language_code or "auto",
        )
        sender = asyncio.create_task(
            self._send_audio(connection, session_ready, session_failed)
        )
        try:
            while not self._stop.is_set() and not closed.is_set():
                if sender.done():
                    exc = sender.exception()
                    if exc is not None:
                        raise exc
                    break
                await asyncio.sleep(0.05)
            if closed.is_set() and not self._stop.is_set():
                if self._fatal_error is not None:
                    raise _FatalSessionError(self._fatal_error)
                raise RuntimeError("ElevenLabs websocket closed")
        finally:
            sender.cancel()
            try:
                await sender
            except (asyncio.CancelledError, Exception):
                pass
            try:
                await connection.close()
            except Exception:
                pass
            self._connection = None

    async def _connect_realtime(
        self,
        options: RealtimeAudioOptions,
        closed: asyncio.Event,
        session_ready: asyncio.Event,
        session_failed: asyncio.Event,
    ) -> Any | None:
        """Open a realtime session with handlers registered before reads begin.

        The ElevenLabs SDK starts its websocket reader inside ``connect()`` and
        can emit ``session_started`` immediately. Register handlers first so we
        never miss that event (``_race_stop`` used to yield before registration).
        """
        from elevenlabs.realtime import RealtimeEvents
        from elevenlabs.realtime.connection import RealtimeConnection

        try:
            from websockets.asyncio.client import connect as websocket_connect
        except ImportError as exc:
            raise RuntimeError(
                "websockets is required for ElevenLabs realtime STT"
            ) from exc

        realtime = self._client.speech_to_text.realtime
        model_id = options["model_id"]
        audio_format = options["audio_format"]
        sample_rate = options["sample_rate"]
        commit_strategy = options.get("commit_strategy", CommitStrategy.MANUAL)
        if audio_format is None or sample_rate is None:
            raise ValueError("audio_format and sample_rate are required")

        headers = realtime._connection_headers(options)
        ws_url = realtime._build_websocket_url(
            model_id=model_id,
            audio_format=audio_format.value,
            commit_strategy=commit_strategy.value,
            **realtime._shared_url_kwargs(options),
        )

        async def _open_websocket() -> Any:
            return await websocket_connect(ws_url, additional_headers=headers)

        connect_task = asyncio.create_task(_open_websocket())
        wait_set: set[asyncio.Task[Any]] = {connect_task}
        stop_task: asyncio.Task[None] | None = None
        if self._async_stop is not None:
            stop_task = asyncio.create_task(self._async_stop.wait())
            wait_set.add(stop_task)
        done, pending = await asyncio.wait(
            wait_set,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if stop_task is not None and stop_task in done:
            connect_task.cancel()
            await asyncio.gather(connect_task, return_exceptions=True)
            return None
        for task in pending:
            task.cancel()

        if self._stop.is_set():
            websocket = await connect_task
            await websocket.close()
            return None

        websocket = await connect_task
        connection = RealtimeConnection(
            websocket=websocket,
            current_sample_rate=sample_rate,
            ffmpeg_process=None,
        )
        self._register_handlers(
            connection,
            closed,
            session_ready,
            session_failed,
        )
        connection._message_task = asyncio.create_task(
            connection._start_message_handler()
        )
        connection._emit(RealtimeEvents.OPEN)
        return connection

    def _register_handlers(
        self,
        connection: Any,
        closed: asyncio.Event,
        session_ready: asyncio.Event,
        session_failed: asyncio.Event,
    ) -> None:
        from elevenlabs.realtime import RealtimeEvents

        def on_open(*_args: Any) -> None:
            logger.info("ElevenLabsTranscriber websocket open")

        def on_session_started(data: Any) -> None:
            logger.info("ElevenLabsTranscriber session started %s", data)
            session_ready.set()
            self._ready_event.set()

        def on_partial(data: Any) -> None:
            text = _transcript_text(data)
            if not text:
                return
            logger.info("ElevenLabsTranscriber partial: %r", text)
            if self._assistant_busy:
                self._emit_speech_start()
            self._emit_text(text, is_final=False)

        def on_committed(data: Any) -> None:
            text = _transcript_text(data)
            if text:
                logger.info("ElevenLabsTranscriber final: %r", text)
                self._emit_text(text, is_final=True)

        def on_session_error(event_name: str, data: Any) -> None:
            message = _session_error_message(event_name, data)
            logger.error(
                "ElevenLabsTranscriber error event=%s payload=%s",
                event_name,
                data,
            )
            if event_name in _FATAL_SESSION_EVENTS:
                self._fatal_error = message
            if not session_ready.is_set():
                session_failed.set()

        def on_error(data: Any) -> None:
            event_name = _error_event_name(data)
            on_session_error(event_name, data)

        def on_close(*_args: Any) -> None:
            logger.info("ElevenLabsTranscriber websocket closed")
            closed.set()
            if not session_ready.is_set():
                session_failed.set()

        connection.on(RealtimeEvents.OPEN, on_open)
        connection.on(RealtimeEvents.SESSION_STARTED, on_session_started)
        connection.on(RealtimeEvents.PARTIAL_TRANSCRIPT, on_partial)
        connection.on(RealtimeEvents.COMMITTED_TRANSCRIPT, on_committed)
        connection.on(RealtimeEvents.FINAL_TRANSCRIPT, on_committed)
        connection.on(RealtimeEvents.ERROR, on_error)
        connection.on(RealtimeEvents.CLOSE, on_close)
        for event in (
            RealtimeEvents.AUTH_ERROR,
            RealtimeEvents.QUOTA_EXCEEDED,
            RealtimeEvents.UNACCEPTED_TERMS,
            RealtimeEvents.UNACCEPTED_TERMS_ERROR,
            RealtimeEvents.RATE_LIMITED,
            RealtimeEvents.RESOURCE_EXHAUSTED,
            RealtimeEvents.INVALID_REQUEST,
        ):
            connection.on(
                event,
                lambda data, event_name=event.value: on_session_error(
                    event_name, data
                ),
            )
        for event in (
            RealtimeEvents.INSUFFICIENT_AUDIO_ACTIVITY,
            RealtimeEvents.QUEUE_OVERFLOW,
            RealtimeEvents.CHUNK_SIZE_EXCEEDED,
            RealtimeEvents.COMMIT_THROTTLED,
            RealtimeEvents.INPUT_ERROR,
            RealtimeEvents.TRANSCRIBER_ERROR,
            RealtimeEvents.SESSION_TIME_LIMIT_EXCEEDED,
        ):
            connection.on(
                event,
                lambda data, event_name=event.value: logger.warning(
                    "ElevenLabsTranscriber server event=%s payload=%s",
                    event_name,
                    data,
                ),
            )

    async def _send_audio(
        self,
        connection: Any,
        session_ready: asyncio.Event,
        session_failed: asyncio.Event,
    ) -> None:
        await self._wait_for_session_ready(session_ready, session_failed)

        buffer = bytearray()
        chunks_sent = 0
        bytes_sent = 0
        try:
            while not self._stop.is_set():
                # Never wrap a blocking queue.get in wait_for/to_thread: on timeout
                # the worker keeps waiting and steals frames whose results are dropped.
                try:
                    pcm = self._audio_queue.get_nowait()
                except queue.Empty:
                    await asyncio.sleep(_SEND_POLL_INTERVAL_SECS)
                    continue

                if pcm is None:
                    break
                buffer.extend(pcm)
                if chunks_sent == 0:
                    logger.info("ElevenLabsTranscriber uplink stream started")

                for chunk in _pop_send_chunks(buffer, _SEND_CHUNK_BYTES):
                    await self._send_chunk(connection, chunk)
                    chunks_sent += 1
                    bytes_sent += len(chunk)
                    if chunks_sent == 1 or chunks_sent % _SEND_LOG_INTERVAL == 0:
                        logger.info(
                            "ElevenLabsTranscriber sent chunks=%s bytes=%s",
                            chunks_sent,
                            bytes_sent,
                        )

            for chunk in _pop_send_chunks(buffer, _SEND_CHUNK_BYTES, flush=True):
                await self._send_chunk(connection, chunk)
                chunks_sent += 1
                bytes_sent += len(chunk)
        except Exception as exc:
            logger.error("ElevenLabsTranscriber send failed: %s", exc)
            raise

    async def _wait_for_session_ready(
        self,
        session_ready: asyncio.Event,
        session_failed: asyncio.Event,
    ) -> None:
        ready_task = asyncio.create_task(session_ready.wait())
        failed_task = asyncio.create_task(session_failed.wait())
        try:
            done, pending = await asyncio.wait(
                {ready_task, failed_task},
                timeout=_SESSION_START_TIMEOUT_SECS,
                return_when=asyncio.FIRST_COMPLETED,
            )
        except asyncio.CancelledError:
            ready_task.cancel()
            failed_task.cancel()
            await asyncio.gather(ready_task, failed_task, return_exceptions=True)
            raise

        for task in pending:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        if session_ready.is_set():
            return
        if session_failed.is_set():
            if self._fatal_error is not None:
                raise _FatalSessionError(self._fatal_error)
            raise RuntimeError(
                "ElevenLabs websocket closed or rejected before session_started"
            )
        raise RuntimeError(
            "ElevenLabs session_started not received within "
            f"{_SESSION_START_TIMEOUT_SECS}s; check API key and quota"
        )

    async def _send_chunk(self, connection: Any, chunk: bytes) -> None:
        if not chunk:
            return
        if self._save_sent_audio:
            with self._debug_pcm_lock:
                self._sent_pcm.extend(chunk)
        await connection.send(
            {
                "audio_base_64": base64.b64encode(chunk).decode("ascii"),
            }
        )

    def _clear_uplink_queue(self) -> int:
        dropped_bytes = 0
        while True:
            try:
                item = self._audio_queue.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                dropped_bytes += len(item)
        return dropped_bytes

    def _emit_speech_start(self) -> None:
        if self._callbacks is not None:
            self._callbacks.on_speech_start()

    def _emit_text(self, text: str, *, is_final: bool) -> None:
        if self._callbacks is not None:
            self._callbacks.on_text(text, is_final)


def _error_event_name(data: Any) -> str:
    if isinstance(data, dict):
        message_type = data.get("message_type")
        if isinstance(message_type, str) and message_type:
            return message_type
    return "error"


def _session_error_message(event_name: str, data: Any) -> str:
    if isinstance(data, dict):
        for key in ("error", "message", "detail"):
            value = data.get(key)
            if isinstance(value, str) and value.strip():
                return f"ElevenLabs {event_name}: {value.strip()}"
    return f"ElevenLabs {event_name}"


def _normalize_elevenlabs_language(raw: str | None) -> str | None:
    if not raw:
        return None
    code = raw.strip().split("-", maxsplit=1)[0].lower()
    if not code:
        return None
    return code


def _transcript_text(data: Any) -> str:
    if isinstance(data, dict):
        text = data.get("text") or data.get("transcript") or ""
    else:
        text = getattr(data, "text", None) or getattr(data, "transcript", "") or ""
    return str(text).strip()


def _chunk_duration_secs(chunk: bytes) -> float:
    """Wall-clock duration of PCM16 mono audio at telephony rate."""
    return len(chunk) / (UPLINK_RATE * 2)


def _pcm_rms(pcm: bytes) -> float:
    """Root-mean-square of PCM16 mono samples (0 for silence)."""
    sample_count = len(pcm) // 2
    if sample_count == 0:
        return 0.0
    samples = struct.unpack(f"<{sample_count}h", pcm[: sample_count * 2])
    mean_sq = sum(value * value for value in samples) / sample_count
    return mean_sq**0.5


def _pop_send_chunks(
    buffer: bytearray,
    min_bytes: int,
    *,
    flush: bool = False,
) -> list[bytes]:
    chunks: list[bytes] = []
    while len(buffer) >= min_bytes:
        chunks.append(bytes(buffer[:min_bytes]))
        del buffer[:min_bytes]
    if flush and buffer:
        chunks.append(bytes(buffer))
        buffer.clear()
    return chunks


def _save_label_from_context(context: dict[str, str]) -> str:
    call_uuid = _slug(context.get("call_uuid") or "unknown")
    user_id = _slug(context.get("user_id") or "unknown")
    remote_user = _slug(context.get("remote_user") or "unknown")
    return f"{call_uuid}_{user_id}_{remote_user}"


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return cleaned[:64] or "unknown"


def _build_debug_audio_path(output_dir: str, label: str, kind: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    filename = f"{timestamp}_{label}_{kind}.wav"
    return Path(output_dir) / filename


def _build_sent_audio_path(output_dir: str, label: str) -> Path:
    return _build_debug_audio_path(output_dir, label, "sent")


def _pcm16_to_wav(pcm: bytes, sample_rate: int) -> bytes:
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    return buffer.getvalue()
