"""PCM conversion helpers for AudioSocket downlink."""

from __future__ import annotations

from audiosocket_protocol import AUDIO_8K_FRAME_BYTES
from audio.resample import resample_pcm, to_mono_16bit

TARGET_RATE = 8000


def frame_pcm(pcm: bytes) -> list[bytes]:
    """Split 8 kHz mono PCM into fixed-size AudioSocket frames."""
    frames: list[bytes] = []
    offset = 0
    while offset < len(pcm):
        chunk = pcm[offset : offset + AUDIO_8K_FRAME_BYTES]
        if len(chunk) < AUDIO_8K_FRAME_BYTES:
            chunk = chunk + b"\x00" * (AUDIO_8K_FRAME_BYTES - len(chunk))
        frames.append(chunk)
        offset += AUDIO_8K_FRAME_BYTES
    return frames


def prepare_8k_mono_frames(
    pcm: bytes,
    sample_rate: int,
    channels: int,
    sample_width: int,
) -> list[bytes]:
    """Convert raw PCM to 8 kHz mono and split into AudioSocket frames."""
    pcm = to_mono_16bit(pcm, channels, sample_width)
    pcm = resample_pcm(pcm, sample_rate, TARGET_RATE)
    return frame_pcm(pcm)
