"""Per-user voice config types and merge with env defaults."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Any

from mcp.providers import (
    LLM_PROVIDERS,
    STT_PROVIDERS,
    TTS_PROVIDERS,
    ProviderSettings,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VoiceConfig:
    user_id: int
    package_id: int
    stt_provider: str
    stt_model: str
    tts_provider: str
    tts_model: str
    llm_provider: str
    llm_model: str


def _resolve_provider(
    server_value: str,
    env_value: str,
    registry: dict[str, object],
) -> str:
    if server_value and server_value in registry:
        return server_value
    if server_value and server_value not in registry:
        logger.warning(
            "Invalid server provider=%r; falling back to env provider=%r",
            server_value,
            env_value,
        )
    return env_value


def merge_voice_config(
    base: ProviderSettings,
    server: VoiceConfig,
) -> ProviderSettings:
    stt_provider = _resolve_provider(
        server.stt_provider,
        base.stt_provider,
        STT_PROVIDERS,
    )
    tts_provider = _resolve_provider(
        server.tts_provider,
        base.tts_provider,
        TTS_PROVIDERS,
    )
    llm_provider = _resolve_provider(
        server.llm_provider,
        base.llm_provider,
        LLM_PROVIDERS,
    )

    updates: dict[str, Any] = {
        "stt_provider": stt_provider,
        "tts_provider": tts_provider,
        "llm_provider": llm_provider,
    }

    if server.stt_model:
        if stt_provider == "elevenlabs":
            updates["elevenlabs_stt_model"] = server.stt_model
        elif stt_provider == "openai":
            updates["openai_stt_model"] = server.stt_model

    if server.tts_model:
        if tts_provider == "fish":
            updates["fish_tts_model"] = server.tts_model
        elif tts_provider == "elevenlabs":
            updates["elevenlabs_tts_model"] = server.tts_model

    if server.llm_model:
        if llm_provider == "deepseek":
            updates["deepseek_model"] = server.llm_model
        elif llm_provider == "openai":
            updates["openai_llm_model"] = server.llm_model

    return replace(base, **updates)
