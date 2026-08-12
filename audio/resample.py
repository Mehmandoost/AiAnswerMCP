"""Resampling helpers for telephony PCM."""

from __future__ import annotations

import struct


def _unpack_signed_samples(pcm: bytes, sample_width: int) -> list[int]:
    if sample_width == 1:
        raw = struct.unpack(f"<{len(pcm)}B", pcm)
        return [((value - 128) << 8) for value in raw]

    if sample_width == 2:
        return list(struct.unpack(f"<{len(pcm) // 2}h", pcm))

    if sample_width == 3:
        samples: list[int] = []
        for offset in range(0, len(pcm), 3):
            value = pcm[offset] | (pcm[offset + 1] << 8) | (pcm[offset + 2] << 16)
            if value & 0x800000:
                value -= 0x1000000
            samples.append(value >> 8)
        return samples

    if sample_width == 4:
        raw = struct.unpack(f"<{len(pcm) // 4}i", pcm)
        return [value >> 16 for value in raw]

    raise ValueError(f"Unsupported sample width: {sample_width}")


def to_mono_16bit(pcm: bytes, channels: int, sample_width: int) -> bytes:
    if sample_width == 2 and channels == 1:
        return pcm

    samples = _unpack_signed_samples(pcm, sample_width)
    if channels == 1:
        mono = samples
    else:
        mono = []
        for index in range(0, len(samples), channels):
            chunk = samples[index : index + channels]
            mono.append(int(sum(chunk) / len(chunk)))

    clamped = [max(-32768, min(32767, value)) for value in mono]
    return struct.pack(f"<{len(clamped)}h", *clamped)


def resample_pcm(pcm: bytes, sample_rate: int, target_rate: int = 8000) -> bytes:
    if sample_rate == target_rate:
        return pcm

    samples = struct.unpack(f"<{len(pcm) // 2}h", pcm)
    if not samples:
        return b""

    ratio = sample_rate / target_rate
    target_length = max(1, int(len(samples) / ratio))
    resampled: list[int] = []
    for index in range(target_length):
        source_index = index * ratio
        left = int(source_index)
        right = min(left + 1, len(samples) - 1)
        weight = source_index - left
        value = int(samples[left] * (1 - weight) + samples[right] * weight)
        resampled.append(value)
    return struct.pack(f"<{len(resampled)}h", *resampled)
