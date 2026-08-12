"""Per-call downlink audio sender for AudioSocket."""

from __future__ import annotations

import logging
import threading
import time
import wave
from pathlib import Path
from typing import Any

from audiosocket_protocol import AUDIO_8K_FRAME_BYTES, encode_audio_message
from audio.pcm import prepare_8k_mono_frames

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

    @property
    def call_uuid_hex(self) -> str:
        return self._call_uuid_hex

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

    def send_frames(self, frames: list[bytes], *, realtime: bool = True) -> bool:
        """Send pre-framed 8 kHz mono PCM to the caller."""
        logger.info(
            "CallerAudioSender call=%s sending frames=%s realtime=%s",
            self._call_uuid_hex,
            len(frames),
            realtime,
        )
        with self._send_lock:
            deadline = time.monotonic()
            for frame in frames:
                if self._stop.is_set():
                    logger.info(
                        "CallerAudioSender call=%s send interrupted",
                        self._call_uuid_hex,
                    )
                    return False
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
                    deadline += FRAME_INTERVAL_SECONDS
                    sleep_for = deadline - time.monotonic()
                    if sleep_for > 0:
                        time.sleep(sleep_for)
        return True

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
