"""Fish Audio STT via local VAD segmentation and HTTP batch ASR."""

from __future__ import annotations

import logging
import threading
import wave
from io import BytesIO
from typing import Optional

from fishaudio import FishAudio

from audio.resample import resample_pcm
from transcription.base import Transcriber, TranscriberCallbacks
from transcription.vad import VadSettings, WebRtcVad

logger = logging.getLogger(__name__)

TARGET_STT_RATE = 16000
UPLINK_RATE = 8000
# ~100 ms at 16 kHz mono 16-bit; skip noise blips.
MIN_UTTERANCE_BYTES = 3200


class FishAudioTranscriber(Transcriber):
    """Segments uplink audio with local VAD and transcribes via Fish HTTP ASR."""

    def __init__(
        self,
        *,
        api_key: str,
        fish_client: FishAudio | None = None,
        language: str | None = None,
        vad: WebRtcVad | None = None,
        vad_settings: VadSettings | None = None,
    ) -> None:
        _ = api_key
        self._fish_client = fish_client
        self._language = language
        self._vad = vad or WebRtcVad(vad_settings)
        self._callbacks: Optional[TranscriberCallbacks] = None
        self._assistant_busy = False
        self._stop = threading.Event()
        self._utterance_buffer = bytearray()
        self._pending_lock = threading.Lock()
        self._pending_threads: list[threading.Thread] = []

    def set_assistant_busy(self, busy: bool) -> None:
        self._assistant_busy = busy

    def start(self, context: dict[str, str], callbacks: TranscriberCallbacks) -> None:
        self._callbacks = callbacks
        self._stop.clear()
        context_language = _normalize_language_code(
            context.get("language") or context.get("locale")
        )
        if context_language:
            self._language = context_language
        logger.info(
            "FishAudioTranscriber starting batch ASR rate=%sHz language=%s",
            TARGET_STT_RATE,
            self._language or "auto",
        )

    def feed(self, pcm: bytes) -> None:
        if self._stop.is_set() or not pcm:
            return

        speech_started, speech_ended = self._vad.process(pcm)
        if speech_started:
            logger.info("FishAudioTranscriber VAD speech started")
            if self._assistant_busy:
                self._emit_speech_start()

        if self._vad.in_speech:
            self._utterance_buffer.extend(
                resample_pcm(pcm, UPLINK_RATE, TARGET_STT_RATE)
            )

        if speech_ended:
            logger.info(
                "FishAudioTranscriber VAD speech ended buffer_bytes=%s",
                len(self._utterance_buffer),
            )
            self._finalize_utterance()

    def flush(self) -> None:
        if self._vad.in_speech and self._utterance_buffer:
            self._finalize_utterance()
        self._join_pending(timeout=10.0)

    def close(self) -> None:
        self._stop.set()
        self._join_pending(timeout=10.0)

    def _finalize_utterance(self) -> None:
        pcm = bytes(self._utterance_buffer)
        self._utterance_buffer.clear()
        self._vad.reset()
        if len(pcm) < MIN_UTTERANCE_BYTES:
            logger.info(
                "FishAudioTranscriber skipping short utterance bytes=%s",
                len(pcm),
            )
            return
        logger.info("FishAudioTranscriber transcribing utterance bytes=%s", len(pcm))
        thread = threading.Thread(
            target=self._batch_transcribe,
            args=(pcm,),
            name="fish-asr",
            daemon=True,
        )
        with self._pending_lock:
            self._pending_threads = [
                pending for pending in self._pending_threads if pending.is_alive()
            ]
            self._pending_threads.append(thread)
        thread.start()

    def _join_pending(self, timeout: float) -> None:
        with self._pending_lock:
            threads = list(self._pending_threads)
        if not threads:
            return
        per_thread = timeout / len(threads)
        for thread in threads:
            thread.join(timeout=per_thread)

    def _batch_transcribe(self, pcm_16k: bytes) -> None:
        if self._stop.is_set():
            return
        if not pcm_16k or self._fish_client is None:
            logger.warning(
                "FishAudioTranscriber batch ASR skipped bytes=%s client=%s",
                len(pcm_16k),
                self._fish_client is not None,
            )
            return
        wav = _pcm16_to_wav(pcm_16k, TARGET_STT_RATE)
        try:
            result = self._fish_client.asr.transcribe(
                audio=wav,
                language=self._language,
            )
        except Exception as exc:
            logger.error("Fish batch ASR failed: %s", exc)
            return
        text = (result.text or "").strip()
        logger.info(
            "FishAudioTranscriber batch ASR result language=%s text=%r",
            self._language or "auto",
            text,
        )
        if text:
            self._emit_text(text, is_final=True)

    def _emit_speech_start(self) -> None:
        logger.info("FishAudioTranscriber emitting speech_start")
        if self._callbacks is not None:
            self._callbacks.on_speech_start()

    def _emit_text(self, text: str, *, is_final: bool) -> None:
        if self._callbacks is not None and text.strip():
            logger.info(
                "FishAudioTranscriber transcript is_final=%s text=%r",
                is_final,
                text.strip(),
            )
            self._callbacks.on_text(text.strip(), is_final)


def _normalize_language_code(raw: str | None) -> str | None:
    if not raw:
        return None
    code = raw.strip().split("-", maxsplit=1)[0].lower()
    return code or None


def _pcm16_to_wav(pcm: bytes, sample_rate: int) -> bytes:
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    return buffer.getvalue()
