"""Per-call downlink audio sender for AudioSocket."""

from __future__ import annotations

import logging
import threading
import time
import wave
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from audiosocket_protocol import AUDIO_8K_FRAME_BYTES, encode_audio_message
from audio.pcm import frame_pcm, prepare_8k_mono_frames

logger = logging.getLogger(__name__)

TARGET_RATE = 8000
FRAME_INTERVAL_SECONDS = AUDIO_8K_FRAME_BYTES / (TARGET_RATE * 2)


class CallerAudioSender:
    """Sends downlink audio to one caller. Create one instance per call session."""

    def __init__(
        self,
        conn,
        call_uuid: bytes,
        context: dict[str, str],
        stop_event: threading.Event,
    ) -> None:
        self._conn = conn
        self._call_uuid_hex = call_uuid.hex()
        self._context = dict(context)
        self._stop = stop_event
        self._send_lock = threading.Lock()
        self._playback_interrupt = threading.Event()
        self._playback_epoch = 0
        self._playback_epoch_lock = threading.Lock()

    @property
    def call_uuid_hex(self) -> str:
        return self._call_uuid_hex

    def interrupt_playback(self) -> None:
        """Stop the current downlink stream without ending the call."""
        with self._playback_epoch_lock:
            self._playback_epoch += 1
        self._playback_interrupt.set()

    def _capture_playback_epoch(self) -> int:
        with self._playback_epoch_lock:
            return self._playback_epoch

    def _playback_superseded(self, epoch: int) -> bool:
        return self._stop.is_set() or self._playback_epoch != epoch

    def send_from_source(self, source: str, *, realtime: bool = True, **params: Any) -> bool:
        """MCP seam: log the API/source that would supply audio, then send if resolved."""
        logger.info(
            "CallerAudioSender call=%s user_id=%s MCP would fetch downlink audio "
            "source=%r params=%s",
            self._call_uuid_hex,
            self._context.get("user_id", "-"),
            source,
            params,
        )
        pcm, sample_rate, channels, sample_width = self._resolve_source(source, params)
        if not pcm:
            logger.info(
                "CallerAudioSender call=%s source=%r returned no audio; nothing sent",
                self._call_uuid_hex,
                source,
            )
            return False
        return self.send_pcm(
            pcm,
            sample_rate,
            channels,
            sample_width,
            realtime=realtime,
        )

    def send_wav(self, path: str | Path, *, realtime: bool = True) -> bool:
        """Load a WAV file, convert to telephony format, and send to the caller."""
        wav_path = Path(path)
        logger.info(
            "CallerAudioSender call=%s loading wav path=%s",
            self._call_uuid_hex,
            wav_path,
        )
        try:
            pcm, sample_rate, channels, sample_width = self._read_wav(wav_path)
        except OSError as exc:
            logger.error(
                "CallerAudioSender call=%s failed to load wav path=%s error=%s",
                self._call_uuid_hex,
                wav_path,
                exc,
            )
            return False
        return self.send_pcm(pcm, sample_rate, channels, sample_width, realtime=realtime)

    def send_pcm(
        self,
        pcm: bytes,
        sample_rate: int,
        channels: int = 1,
        sample_width: int = 2,
        *,
        realtime: bool = True,
    ) -> bool:
        """Resample/convert PCM and stream it to the caller as AudioSocket frames."""
        logger.info(
            "CallerAudioSender call=%s converting pcm bytes=%s rate=%s channels=%s "
            "width=%s -> 8kHz mono",
            self._call_uuid_hex,
            len(pcm),
            sample_rate,
            channels,
            sample_width,
        )
        frames = prepare_8k_mono_frames(pcm, sample_rate, channels, sample_width)
        if not frames:
            logger.info(
                "CallerAudioSender call=%s pcm produced no frames; nothing sent",
                self._call_uuid_hex,
            )
            return False
        return self.send_frames(frames, realtime=realtime)

    def send_pcm_stream(
        self,
        pcm_chunks: Iterator[bytes],
        *,
        sample_rate: int = TARGET_RATE,
        sample_width: int = 2,
        realtime: bool = True,
    ) -> bool:
        """Stream arbitrary-sized PCM chunks as realtime AudioSocket frames."""
        if sample_rate != TARGET_RATE or sample_width != 2:
            buffered = b"".join(pcm_chunks)
            return self.send_pcm(
                buffered,
                sample_rate,
                1,
                sample_width,
                realtime=realtime,
            )

        # Capture before waiting on the send lock so a newer interrupt while we
        # queue does not get wiped by clearing the flag for a stale sender.
        epoch = self._capture_playback_epoch()
        buffer = bytearray()
        frames_sent = 0
        with self._send_lock:
            if self._playback_superseded(epoch):
                logger.info(
                    "CallerAudioSender call=%s pcm stream superseded before send",
                    self._call_uuid_hex,
                )
                return False
            self._playback_interrupt.clear()
            # Start pacing when the first frame is actually sent—not when we begin
            # waiting on TTS—so LLM/TTS latency does not cause a catch-up burst
            # into the telephony buffer (which barge-in cannot un-send).
            deadline: float | None = None
            for chunk in pcm_chunks:
                if self._is_interrupted(epoch):
                    logger.info(
                        "CallerAudioSender call=%s pcm stream interrupted "
                        "after frames=%s",
                        self._call_uuid_hex,
                        frames_sent,
                    )
                    return False
                if not chunk:
                    continue
                buffer.extend(chunk)
                while len(buffer) >= AUDIO_8K_FRAME_BYTES:
                    if self._is_interrupted(epoch):
                        logger.info(
                            "CallerAudioSender call=%s pcm stream interrupted "
                            "after frames=%s",
                            self._call_uuid_hex,
                            frames_sent,
                        )
                        return False
                    frame = bytes(buffer[:AUDIO_8K_FRAME_BYTES])
                    del buffer[:AUDIO_8K_FRAME_BYTES]
                    if frames_sent == 0:
                        logger.info(
                            "CallerAudioSender call=%s pcm stream playback started",
                            self._call_uuid_hex,
                        )
                    deadline = self._next_frame_deadline(deadline, realtime=realtime)
                    if not self._send_frame(
                        frame,
                        deadline if deadline is not None else time.monotonic(),
                        realtime,
                        epoch=epoch,
                    ):
                        return False
                    frames_sent += 1
                    if realtime and deadline is not None:
                        deadline += FRAME_INTERVAL_SECONDS

            if self._is_interrupted(epoch):
                logger.info(
                    "CallerAudioSender call=%s pcm stream interrupted "
                    "after frames=%s",
                    self._call_uuid_hex,
                    frames_sent,
                )
                return False

            if buffer:
                frames = frame_pcm(bytes(buffer))
                for index, frame in enumerate(frames):
                    if self._is_interrupted(epoch):
                        return False
                    if frames_sent == 0:
                        logger.info(
                            "CallerAudioSender call=%s pcm stream playback started",
                            self._call_uuid_hex,
                        )
                    deadline = self._next_frame_deadline(deadline, realtime=realtime)
                    if not self._send_frame(
                        frame,
                        deadline if deadline is not None else time.monotonic(),
                        realtime,
                        epoch=epoch,
                    ):
                        return False
                    frames_sent += 1
                    if realtime and deadline is not None and index < len(frames) - 1:
                        deadline += FRAME_INTERVAL_SECONDS
        if frames_sent:
            logger.info(
                "CallerAudioSender call=%s pcm stream finished frames=%s",
                self._call_uuid_hex,
                frames_sent,
            )
        return True

    def send_frames(self, frames: list[bytes], *, realtime: bool = True) -> bool:
        """Send pre-framed 8 kHz mono PCM to the caller."""
        logger.info(
            "CallerAudioSender call=%s sending frames=%s realtime=%s",
            self._call_uuid_hex,
            len(frames),
            realtime,
        )
        epoch = self._capture_playback_epoch()
        with self._send_lock:
            if self._playback_superseded(epoch):
                logger.info(
                    "CallerAudioSender call=%s send superseded before start",
                    self._call_uuid_hex,
                )
                return False
            self._playback_interrupt.clear()
            deadline: float | None = None
            for frame in frames:
                if self._is_interrupted(epoch):
                    logger.info(
                        "CallerAudioSender call=%s send interrupted",
                        self._call_uuid_hex,
                    )
                    return False
                deadline = self._next_frame_deadline(deadline, realtime=realtime)
                if not self._send_frame(
                    frame,
                    deadline if deadline is not None else time.monotonic(),
                    realtime,
                    epoch=epoch,
                ):
                    return False
                if realtime and deadline is not None:
                    deadline += FRAME_INTERVAL_SECONDS
        return True

    @staticmethod
    def _next_frame_deadline(
        deadline: float | None,
        *,
        realtime: bool,
    ) -> float | None:
        if not realtime:
            return deadline
        now = time.monotonic()
        # If we stalled waiting for the next TTS chunk, do not burst to catch up.
        if deadline is None or deadline < now - FRAME_INTERVAL_SECONDS:
            return now
        return deadline

    def _is_interrupted(self, epoch: int) -> bool:
        return self._playback_superseded(epoch) or self._playback_interrupt.is_set()

    def _send_frame(
        self,
        frame: bytes,
        deadline: float,
        realtime: bool,
        *,
        epoch: int | None = None,
    ) -> bool:
        try:
            self._conn.sendall(encode_audio_message(frame))
        except OSError as exc:
            logger.warning(
                "CallerAudioSender call=%s send failed error=%s",
                self._call_uuid_hex,
                exc,
            )
            return False
        if realtime:
            return self._sleep_until(deadline, epoch=epoch)
        return True

    def _sleep_until(self, deadline: float, *, epoch: int | None = None) -> bool:
        """Sleep until deadline, returning False if playback is interrupted."""
        while True:
            if epoch is not None and self._is_interrupted(epoch):
                return False
            if self._stop.is_set():
                return False
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return True
            time.sleep(min(remaining, 0.005))

    def _resolve_source(
        self,
        source: str,
        params: dict[str, Any],
    ) -> tuple[bytes, int, int, int]:
        if source in ("file", "wav", "greeting"):
            path = params.get("path")
            if not path:
                logger.warning(
                    "CallerAudioSender call=%s source=%r missing path param",
                    self._call_uuid_hex,
                    source,
                )
                return b"", 8000, 1, 2
            return self._read_wav(Path(path))

        logger.info(
            "CallerAudioSender call=%s MCP placeholder: source=%r is not wired yet; "
            "would call external API with params=%s",
            self._call_uuid_hex,
            source,
            params,
        )
        return b"", 8000, 1, 2

    @staticmethod
    def _read_wav(path: Path) -> tuple[bytes, int, int, int]:
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")
        with wave.open(str(path), "rb") as wav:
            channels = wav.getnchannels()
            sample_width = wav.getsampwidth()
            sample_rate = wav.getframerate()
            pcm = wav.readframes(wav.getnframes())
        return pcm, sample_rate, channels, sample_width
