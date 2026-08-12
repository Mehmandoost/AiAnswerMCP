"""Load greeting WAV and split into AudioSocket frames."""

from __future__ import annotations

import wave
from pathlib import Path

from audio.pcm import prepare_8k_mono_frames


def load_greeting_frames(path: str | Path) -> list[bytes]:
    """Load a WAV file and return 8 kHz mono PCM frames."""
    wav_path = Path(path)
    if not wav_path.is_file():
        raise FileNotFoundError(f"Greeting audio not found: {wav_path}")

    with wave.open(str(wav_path), "rb") as wav:
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        sample_rate = wav.getframerate()
        pcm = wav.readframes(wav.getnframes())

    return prepare_8k_mono_frames(pcm, sample_rate, channels, sample_width)
