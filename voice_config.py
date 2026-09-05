"""Fetch per-user voice config from AiAnswerServer and merge with env defaults."""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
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


def server_url_from_env() -> str | None:
    url = os.getenv("AIANSWER_SERVER_URL", "").strip().rstrip("/")
    return url or None


def internal_api_key_from_env() -> str:
    return os.getenv("AIANSWER_INTERNAL_API_KEY", "").strip()


def _normalize(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def fetch_voice_config(user_id: str, *, timeout: float = 3.0) -> VoiceConfig | None:
    base_url = server_url_from_env()
    api_key = internal_api_key_from_env()
    if not base_url or not api_key:
        return None

    normalized_user_id = user_id.strip()
    if not normalized_user_id.isdigit():
        logger.warning("Invalid user_id=%r for voice config fetch", user_id)
        return None

    url = f"{base_url}/api/v1/internal/voice-config/{normalized_user_id}/"
    request = urllib.request.Request(
        url,
        headers={"X-Internal-Key": api_key, "Accept": "application/json"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            logger.info("No voice config for user_id=%s (404)", normalized_user_id)
        else:
            logger.warning(
                "Voice config fetch failed user_id=%s status=%s",
                normalized_user_id,
                exc.code,
            )
        return None
    except (urllib.error.URLError, json.JSONDecodeError, TimeoutError, ValueError) as exc:
        logger.warning(
            "Voice config fetch failed user_id=%s: %s",
            normalized_user_id,
            exc,
        )
        return None

    try:
        config = VoiceConfig(
            user_id=int(payload["user_id"]),
            package_id=int(payload["package_id"]),
            stt_provider=_normalize(payload.get("stt_provider")).lower(),
            stt_model=_normalize(payload.get("stt_model")),
            tts_provider=_normalize(payload.get("tts_provider")).lower(),
            tts_model=_normalize(payload.get("tts_model")),
            llm_provider=_normalize(payload.get("llm_provider")).lower(),
            llm_model=_normalize(payload.get("llm_model")),
        )
    except (KeyError, TypeError, ValueError) as exc:
        logger.warning(
            "Invalid voice config payload for user_id=%s: %s",
            normalized_user_id,
            exc,
        )
        return None

    logger.info(
        "Voice config API fetched user_id=%s package_id=%s "
        "stt=%s/%s tts=%s/%s llm=%s/%s payload=%s",
        config.user_id,
        config.package_id,
        config.stt_provider or "-",
        config.stt_model or "-",
        config.tts_provider or "-",
        config.tts_model or "-",
        config.llm_provider or "-",
        config.llm_model or "-",
        payload,
    )
    return config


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
