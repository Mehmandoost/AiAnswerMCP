"""Build per-call MCP components from environment configuration."""

from __future__ import annotations

import logging
import os
import threading

from fishaudio import FishAudio
from elevenlabs import ElevenLabs
from openai import OpenAI

from audio.downlink import CallerAudioSender
from mcp.call_mcp import CallMcp
from mcp.providers import (
    ProviderSettings,
    SharedClients,
    create_llm,
    create_stt,
    create_tts,
)
from mcp.tools import ToolRegistry
from redis_context import RedisContextStore

logger = logging.getLogger(__name__)


def settings_from_env() -> ProviderSettings:
    return ProviderSettings(
        stt_provider=os.getenv("STT_PROVIDER", "elevenlabs").strip().lower(),
        tts_provider=os.getenv("TTS_PROVIDER", "fish").strip().lower(),
        llm_provider=os.getenv("LLM_PROVIDER", "deepseek").strip().lower(),
        deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", "").strip(),
        deepseek_model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip(),
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_llm_model=os.getenv("OPENAI_LLM_MODEL", "gpt-4o-mini").strip()
        or "gpt-4o-mini",
        openai_stt_model=os.getenv(
            "OPENAI_STT_MODEL", "gpt-4o-mini-transcribe"
        ).strip()
        or "gpt-4o-mini-transcribe",
        openai_stt_language=os.getenv("OPENAI_STT_LANGUAGE", "").strip() or None,
        openai_vad_mode=int(os.getenv("OPENAI_VAD_MODE", "2")),
        openai_vad_silence_ms=int(os.getenv("OPENAI_VAD_SILENCE_MS", "400")),
        openai_vad_min_speech_ms=int(os.getenv("OPENAI_VAD_MIN_SPEECH_MS", "100")),
        fish_api_key=os.getenv("FISH_API_KEY", "").strip(),
        fish_voice_id=os.getenv("FISH_VOICE_ID", "").strip() or None,
        fish_asr_language=os.getenv("FISH_ASR_LANGUAGE", "").strip() or None,
        fish_tts_model=os.getenv("FISH_TTS_MODEL", "s2.1-pro").strip() or "s2.1-pro",
        fish_vad_mode=int(os.getenv("FISH_VAD_MODE", "2")),
        fish_vad_silence_ms=int(os.getenv("FISH_VAD_SILENCE_MS", "400")),
        fish_vad_min_speech_ms=int(os.getenv("FISH_VAD_MIN_SPEECH_MS", "100")),
        barge_in_vad_enabled=os.getenv("BARGE_IN_VAD_ENABLED", "true")
        .strip()
        .lower()
        in ("1", "true", "yes", "on"),
        barge_in_vad_mode=int(os.getenv("BARGE_IN_VAD_MODE", "2")),
        barge_in_vad_silence_ms=int(os.getenv("BARGE_IN_VAD_SILENCE_MS", "400")),
        barge_in_vad_min_speech_ms=int(os.getenv("BARGE_IN_VAD_MIN_SPEECH_MS", "100")),
        elevenlabs_api_key=os.getenv("ELEVENLABS_API_KEY", "").strip(),
        elevenlabs_stt_model=os.getenv(
            "ELEVENLABS_STT_MODEL", "scribe_v2_realtime"
        ).strip(),
        elevenlabs_vad_silence_secs=float(
            os.getenv("ELEVENLABS_VAD_SILENCE_SECS", "0.8")
        ),
        elevenlabs_vad_threshold=float(os.getenv("ELEVENLABS_VAD_THRESHOLD", "0.4")),
        elevenlabs_min_speech_ms=int(os.getenv("ELEVENLABS_MIN_SPEECH_MS", "100")),
        elevenlabs_min_silence_ms=int(os.getenv("ELEVENLABS_MIN_SILENCE_MS", "100")),
        elevenlabs_stt_language=os.getenv("ELEVENLABS_STT_LANGUAGE", "").strip()
        or None,
        elevenlabs_filter_background_audio=os.getenv(
            "ELEVENLABS_FILTER_BACKGROUND_AUDIO", "true"
        ).strip().lower()
        in ("1", "true", "yes", "on"),
        elevenlabs_save_sent_audio=os.getenv(
            "ELEVENLABS_SAVE_AUDIO", "false"
        ).strip().lower()
        in ("1", "true", "yes", "on"),
        elevenlabs_save_sent_audio_dir=os.getenv(
            "ELEVENLABS_SAVE_AUDIO_DIR", "debug/elevenlabs-uplink"
        ).strip()
        or "debug/elevenlabs-uplink",
        elevenlabs_voice_id=os.getenv("ELEVENLABS_VOICE_ID", "").strip() or None,
        elevenlabs_tts_model=os.getenv(
            "ELEVENLABS_TTS_MODEL", "eleven_turbo_v2_5"
        ).strip()
        or "eleven_turbo_v2_5",
        llm_system_prompt=os.getenv("LLM_SYSTEM_PROMPT", "").strip(),
        llm_opening_prompt=os.getenv("LLM_OPENING_PROMPT", "").strip(),
        llm_stream_cancel_mode=_llm_stream_cancel_mode_from_env(),
    )


def _llm_stream_cancel_mode_from_env() -> str:
    raw = os.getenv("LLM_STREAM_CANCEL_MODE", "drain").strip().lower()
    if raw in ("drain", "abort"):
        return raw
    logger.warning(
        "Invalid LLM_STREAM_CANCEL_MODE=%r; expected drain|abort. Using drain.",
        raw,
    )
    return "drain"


class CallMcpFactory:
    """Creates isolated CallMcp instances for concurrent calls."""

    def __init__(self, settings: ProviderSettings) -> None:
        self._settings = settings
        self._clients = SharedClients()
        self._tools = ToolRegistry()

        if settings.fish_api_key:
            self._clients.fish = FishAudio(api_key=settings.fish_api_key)
        if settings.deepseek_api_key:
            self._clients.deepseek = OpenAI(
                api_key=settings.deepseek_api_key,
                base_url="https://api.deepseek.com",
            )
        if settings.openai_api_key:
            self._clients.openai = OpenAI(api_key=settings.openai_api_key)
        if settings.elevenlabs_api_key:
            self._clients.elevenlabs = ElevenLabs(api_key=settings.elevenlabs_api_key)

        logger.info(
            "CallMcpFactory providers stt=%s tts=%s llm=%s fish_key=%s "
            "deepseek_key=%s openai_key=%s elevenlabs_key=%s",
            settings.stt_provider,
            settings.tts_provider,
            settings.llm_provider,
            bool(settings.fish_api_key),
            bool(settings.deepseek_api_key),
            bool(settings.openai_api_key),
            bool(settings.elevenlabs_api_key),
        )

    def create(
        self,
        downlink: CallerAudioSender,
        stop_event: threading.Event,
        *,
        context_store: RedisContextStore | None = None,
        call_uuid: bytes | None = None,
    ) -> CallMcp:
        return CallMcp(
            transcriber=create_stt(self._settings, self._clients),
            llm=create_llm(self._settings, self._clients),
            tts=create_tts(self._settings, self._clients),
            downlink=downlink,
            stop_event=stop_event,
            system_prompt=self._settings.llm_system_prompt,
            opening_prompt=self._settings.llm_opening_prompt,
            tools=self._tools,
            context_store=context_store,
            call_uuid=call_uuid,
        )


def factory_from_env() -> CallMcpFactory:
    return CallMcpFactory(settings_from_env())
