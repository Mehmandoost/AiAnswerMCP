"""Save raw incoming call uplink audio for debugging."""

from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
import wave

UPLINK_RATE = 8000


def record_incoming_from_env() -> bool:
    return os.getenv("RECORD_INCOMING_CALL", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def record_incoming_dir_from_env() -> str:
    return os.getenv("RECORD_INCOMING_DIR", "debug/incoming-calls").strip()


def save_label_from_context(context: dict[str, str]) -> str:
    call_uuid = _slug(context.get("call_uuid") or "unknown")
    user_id = _slug(context.get("user_id") or "unknown")
    remote_user = _slug(context.get("remote_user") or "unknown")
    return f"{call_uuid}_{user_id}_{remote_user}"


def build_incoming_audio_path(output_dir: str, label: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    filename = f"{timestamp}_{label}_incoming.wav"
    return Path(output_dir) / filename


def pcm16_to_wav(pcm: bytes, sample_rate: int) -> bytes:
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    return buffer.getvalue()


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return cleaned[:64] or "unknown"
