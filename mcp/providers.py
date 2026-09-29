"""Provider registries for LLM, STT, and TTS adapters."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

from fishaudio import FishAudio
from elevenlabs import ElevenLabs
from openai import OpenAI

from llm.base import LlmClient
from llm.deepseek import DeepSeekClient
from llm.noop import NoopLlmClient
from llm.openai import OpenAiClient
from transcription.base import Transcriber
from transcription.barge_in import BargeInVad
from transcription.elevenlabs import ElevenLabsTranscriber
from transcription.fish import FishAudioTranscriber
from transcription.mock import MockTranscriber
from transcription.openai import OpenAiTranscriber
from transcription.vad import VadSettings
from tts.base import TtsSynthesizer
from tts.elevenlabs import ElevenLabsTtsSynthesizer
from tts.fish import FishTtsSynthesizer
from tts.noop import NoopTtsSynthesizer

logger = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass
class SharedClients:
    """Long-lived SDK clients shared across calls."""

    fish: FishAudio | None = None
    deepseek: OpenAI | None = None
    openai: OpenAI | None = None
    elevenlabs: ElevenLabs | None = None


@dataclass(frozen=True)
class ProviderSettings:
    """Environment-backed settings passed to provider factories."""

    stt_provider: str
    tts_provider: str
    llm_provider: str
    deepseek_api_key: str
    deepseek_model: str
    openai_api_key: str
    openai_llm_model: str
    openai_stt_model: str
    openai_stt_language: str | None
    openai_vad_mode: int
    openai_vad_silence_ms: int
    openai_vad_min_speech_ms: int
    fish_api_key: str
    fish_voice_id: str | None
    fish_asr_language: str | None
    fish_tts_model: str
    fish_vad_mode: int
    fish_vad_silence_ms: int
    fish_vad_min_speech_ms: int
    barge_in_vad_enabled: bool
    barge_in_vad_mode: int
    barge_in_vad_silence_ms: int
    barge_in_vad_min_speech_ms: int
    elevenlabs_api_key: str
    elevenlabs_stt_model: str
    elevenlabs_vad_silence_secs: float
    elevenlabs_vad_threshold: float
    elevenlabs_min_speech_ms: int
    elevenlabs_min_silence_ms: int
    elevenlabs_stt_language: str | None
    elevenlabs_filter_background_audio: bool
    elevenlabs_save_sent_audio: bool
    elevenlabs_save_sent_audio_dir: str
    elevenlabs_voice_id: str | None
    elevenlabs_tts_model: str
    llm_system_prompt: str
    # drain = finish stream to capture usage; abort = close early to cut cost
    llm_stream_cancel_mode: str
    # next_turn = attach inject on next LLM request; immediate = LLM turn when inject arrives
    llm_inject_timing: str
    thinking_filler: str
    thinking_filler_delay_ms: int
    thinking_filler_immediate: bool
    thinking_filler_text: str


SttFactory = Callable[[ProviderSettings, SharedClients], Transcriber]
TtsFactory = Callable[[ProviderSettings, SharedClients], TtsSynthesizer]
LlmFactory = Callable[[ProviderSettings, SharedClients], LlmClient]

STT_PROVIDERS: dict[str, SttFactory] = {}
TTS_PROVIDERS: dict[str, TtsFactory] = {}
LLM_PROVIDERS: dict[str, LlmFactory] = {}


def register_stt(name: str, factory: SttFactory) -> None:
    STT_PROVIDERS[name] = factory


def register_tts(name: str, factory: TtsFactory) -> None:
    TTS_PROVIDERS[name] = factory


def register_llm(name: str, factory: LlmFactory) -> None:
    LLM_PROVIDERS[name] = factory


def create_stt(settings: ProviderSettings, clients: SharedClients) -> Transcriber:
    return _create(STT_PROVIDERS, settings.stt_provider, "mock", settings, clients)


def create_tts(settings: ProviderSettings, clients: SharedClients) -> TtsSynthesizer:
    return _create(TTS_PROVIDERS, settings.tts_provider, "noop", settings, clients)


def create_llm(settings: ProviderSettings, clients: SharedClients) -> LlmClient:
    return _create(LLM_PROVIDERS, settings.llm_provider, "noop", settings, clients)


def _create(
    registry: dict[str, Callable[[ProviderSettings, SharedClients], T]],
    name: str,
    fallback: str,
    settings: ProviderSettings,
    clients: SharedClients,
) -> T:
    factory = registry.get(name)
    if factory is None:
        logger.warning("Unknown provider %r; falling back to %r", name, fallback)
        factory = registry[fallback]
    instance = factory(settings, clients)
    logger.info("Created provider %r -> %s", name, type(instance).__name__)
    return instance


def _barge_in_vad(settings: ProviderSettings) -> BargeInVad | None:
    if not settings.barge_in_vad_enabled:
        return None
    return BargeInVad(
        VadSettings(
            mode=settings.barge_in_vad_mode,
            silence_ms=settings.barge_in_vad_silence_ms,
            min_speech_ms=settings.barge_in_vad_min_speech_ms,
        )
    )


def _stt_mock(_settings: ProviderSettings, _clients: SharedClients) -> Transcriber:
    return MockTranscriber()


def _stt_fish(settings: ProviderSettings, clients: SharedClients) -> Transcriber:
    if not settings.fish_api_key:
        logger.warning("FISH_API_KEY not set; falling back to mock STT")
        return MockTranscriber()
    return FishAudioTranscriber(
        api_key=settings.fish_api_key,
        fish_client=clients.fish,
        language=settings.fish_asr_language,
        vad_settings=VadSettings(
            mode=settings.fish_vad_mode,
            silence_ms=settings.fish_vad_silence_ms,
            min_speech_ms=settings.fish_vad_min_speech_ms,
        ),
        barge_in_vad=_barge_in_vad(settings),
    )


def _stt_elevenlabs(settings: ProviderSettings, clients: SharedClients) -> Transcriber:
    if clients.elevenlabs is None:
        logger.warning("ELEVENLABS_API_KEY not set; falling back to mock STT")
        return MockTranscriber()
    return ElevenLabsTranscriber(
        clients.elevenlabs,
        model_id=settings.elevenlabs_stt_model,
        vad_silence_threshold_secs=settings.elevenlabs_vad_silence_secs,
        vad_threshold=settings.elevenlabs_vad_threshold,
        min_speech_duration_ms=settings.elevenlabs_min_speech_ms,
        min_silence_duration_ms=settings.elevenlabs_min_silence_ms,
        language_code=settings.elevenlabs_stt_language,
        filter_background_audio=settings.elevenlabs_filter_background_audio,
        save_sent_audio=settings.elevenlabs_save_sent_audio,
        save_sent_audio_dir=settings.elevenlabs_save_sent_audio_dir,
        barge_in_vad=_barge_in_vad(settings),
    )


def _stt_openai(settings: ProviderSettings, clients: SharedClients) -> Transcriber:
    if clients.openai is None:
        logger.warning("OPENAI_API_KEY not set; falling back to mock STT")
        return MockTranscriber()
    return OpenAiTranscriber(
        clients.openai,
        model=settings.openai_stt_model,
        language=settings.openai_stt_language,
        vad_settings=VadSettings(
            mode=settings.openai_vad_mode,
            silence_ms=settings.openai_vad_silence_ms,
            min_speech_ms=settings.openai_vad_min_speech_ms,
        ),
        barge_in_vad=_barge_in_vad(settings),
    )


def _tts_noop(_settings: ProviderSettings, _clients: SharedClients) -> TtsSynthesizer:
    return NoopTtsSynthesizer()


def _tts_fish(settings: ProviderSettings, clients: SharedClients) -> TtsSynthesizer:
    if clients.fish is None:
        logger.warning("FISH_API_KEY not set; falling back to noop TTS")
        return NoopTtsSynthesizer()
    return FishTtsSynthesizer(
        clients.fish,
        reference_id=settings.fish_voice_id,
        model=settings.fish_tts_model,
    )


def _tts_elevenlabs(settings: ProviderSettings, clients: SharedClients) -> TtsSynthesizer:
    if clients.elevenlabs is None:
        logger.warning("ELEVENLABS_API_KEY not set; falling back to noop TTS")
        return NoopTtsSynthesizer()
    if not settings.elevenlabs_voice_id:
        logger.warning("ELEVENLABS_VOICE_ID not set; falling back to noop TTS")
        return NoopTtsSynthesizer()
    return ElevenLabsTtsSynthesizer(
        clients.elevenlabs,
        voice_id=settings.elevenlabs_voice_id,
        model_id=settings.elevenlabs_tts_model,
        api_key=settings.elevenlabs_api_key,
        language_code=settings.elevenlabs_stt_language,
    )


def _llm_noop(_settings: ProviderSettings, _clients: SharedClients) -> LlmClient:
    return NoopLlmClient()


def _llm_deepseek(settings: ProviderSettings, clients: SharedClients) -> LlmClient:
    if clients.deepseek is None:
        logger.warning("DEEPSEEK_API_KEY not set; falling back to noop LLM")
        return NoopLlmClient()
    return DeepSeekClient(
        clients.deepseek,
        model=settings.deepseek_model,
        abort_on_cancel=settings.llm_stream_cancel_mode == "abort",
    )


def _llm_openai(settings: ProviderSettings, clients: SharedClients) -> LlmClient:
    if clients.openai is None:
        logger.warning("OPENAI_API_KEY not set; falling back to noop LLM")
        return NoopLlmClient()
    return OpenAiClient(
        clients.openai,
        model=settings.openai_llm_model,
        abort_on_cancel=settings.llm_stream_cancel_mode == "abort",
    )


def register_builtin_providers() -> None:
    """Register built-in provider implementations. Call once at startup."""
    register_stt("mock", _stt_mock)
    register_stt("fish", _stt_fish)
    register_stt("elevenlabs", _stt_elevenlabs)
    register_stt("openai", _stt_openai)

    register_tts("noop", _tts_noop)
    register_tts("fish", _tts_fish)
    register_tts("elevenlabs", _tts_elevenlabs)

    register_llm("noop", _llm_noop)
    register_llm("deepseek", _llm_deepseek)
    register_llm("openai", _llm_openai)


register_builtin_providers()
