"""Tests for MCP factory provider selection."""

from __future__ import annotations

import threading

from audio.downlink import CallerAudioSender
from llm.deepseek import DeepSeekClient
from llm.noop import NoopLlmClient
from llm.openai import OpenAiClient
from mcp.factory import CallMcpFactory
from mcp.providers import ProviderSettings
from transcription.elevenlabs import ElevenLabsTranscriber
from transcription.fish import FishAudioTranscriber
from transcription.mock import MockTranscriber
from transcription.openai import OpenAiTranscriber
from tts.elevenlabs import ElevenLabsTtsSynthesizer
from tts.fish import FishTtsSynthesizer
from tts.noop import NoopTtsSynthesizer


class _DummySocket:
    def sendall(self, data: bytes) -> None:
        _ = data


def _settings(**overrides: object) -> ProviderSettings:
    base = {
        "stt_provider": "mock",
        "tts_provider": "noop",
        "llm_provider": "noop",
        "deepseek_api_key": "",
        "deepseek_model": "deepseek-chat",
        "openai_api_key": "",
        "openai_llm_model": "gpt-4o-mini",
        "openai_stt_model": "gpt-4o-mini-transcribe",
        "openai_stt_language": None,
        "openai_vad_mode": 2,
        "openai_vad_silence_ms": 400,
        "openai_vad_min_speech_ms": 100,
        "fish_api_key": "",
        "fish_voice_id": None,
        "fish_asr_language": None,
        "fish_tts_model": "s2.1-pro",
        "fish_vad_mode": 2,
        "fish_vad_silence_ms": 400,
        "fish_vad_min_speech_ms": 100,
        "barge_in_vad_enabled": True,
        "barge_in_vad_mode": 2,
        "barge_in_vad_silence_ms": 400,
        "barge_in_vad_min_speech_ms": 100,
        "elevenlabs_api_key": "",
        "elevenlabs_stt_model": "scribe_v2_realtime",
        "elevenlabs_vad_silence_secs": 0.8,
        "elevenlabs_vad_threshold": 0.4,
        "elevenlabs_min_speech_ms": 100,
        "elevenlabs_min_silence_ms": 100,
        "elevenlabs_stt_language": None,
        "elevenlabs_filter_background_audio": True,
        "elevenlabs_save_sent_audio": False,
        "elevenlabs_save_sent_audio_dir": "debug/elevenlabs-uplink",
        "elevenlabs_voice_id": None,
        "elevenlabs_tts_model": "eleven_turbo_v2_5",
        "llm_system_prompt": "",
        "llm_stream_cancel_mode": "drain",
        "llm_inject_timing": "next_turn",
        "thinking_filler": "off",
        "thinking_filler_delay_ms": 2000,
        "thinking_filler_immediate": False,
        "thinking_filler_text": "hmmm",
    }
    base.update(overrides)
    return ProviderSettings(**base)  # type: ignore[arg-type]


def _create(**overrides: object):
    factory = CallMcpFactory(_settings(**overrides))
    stop = threading.Event()
    downlink = CallerAudioSender(_DummySocket(), b"\x01" * 16, {}, stop)
    return factory.create(downlink, stop), stop


def test_factory_mock_stt_provider() -> None:
    call_mcp, stop = _create(stt_provider="mock")
    assert isinstance(call_mcp._transcriber, MockTranscriber)
    stop.set()
    call_mcp.close()


def test_factory_fish_stt_without_key_falls_back_to_mock() -> None:
    call_mcp, stop = _create(stt_provider="fish", fish_api_key="")
    assert isinstance(call_mcp._transcriber, MockTranscriber)
    stop.set()
    call_mcp.close()


def test_factory_fish_stt_with_key() -> None:
    call_mcp, stop = _create(stt_provider="fish", fish_api_key="test-key")
    assert isinstance(call_mcp._transcriber, FishAudioTranscriber)
    stop.set()
    call_mcp.close()


def test_factory_elevenlabs_stt_without_key_falls_back_to_mock() -> None:
    call_mcp, stop = _create(stt_provider="elevenlabs", elevenlabs_api_key="")
    assert isinstance(call_mcp._transcriber, MockTranscriber)
    stop.set()
    call_mcp.close()


def test_factory_elevenlabs_stt_with_key() -> None:
    call_mcp, stop = _create(
        stt_provider="elevenlabs",
        elevenlabs_api_key="test-key",
    )
    assert isinstance(call_mcp._transcriber, ElevenLabsTranscriber)
    assert call_mcp._transcriber._language_code is None
    assert call_mcp._transcriber._barge_in_vad is not None
    stop.set()
    call_mcp.close()


def test_factory_elevenlabs_stt_disables_barge_in_vad() -> None:
    call_mcp, stop = _create(
        stt_provider="elevenlabs",
        elevenlabs_api_key="test-key",
        barge_in_vad_enabled=False,
    )
    assert isinstance(call_mcp._transcriber, ElevenLabsTranscriber)
    assert call_mcp._transcriber._barge_in_vad is None
    stop.set()
    call_mcp.close()


def test_factory_elevenlabs_stt_language_passthrough() -> None:
    call_mcp, stop = _create(
        stt_provider="elevenlabs",
        elevenlabs_api_key="test-key",
        elevenlabs_stt_language="en",
    )
    assert isinstance(call_mcp._transcriber, ElevenLabsTranscriber)
    assert call_mcp._transcriber._language_code == "en"
    stop.set()
    call_mcp.close()


def test_factory_fish_tts_with_key() -> None:
    call_mcp, stop = _create(tts_provider="fish", fish_api_key="test-key")
    assert isinstance(call_mcp._tts, FishTtsSynthesizer)
    stop.set()
    call_mcp.close()


def test_factory_fish_tts_without_key_falls_back_to_noop() -> None:
    call_mcp, stop = _create(tts_provider="fish", fish_api_key="")
    assert isinstance(call_mcp._tts, NoopTtsSynthesizer)
    stop.set()
    call_mcp.close()


def test_factory_elevenlabs_tts_with_key_and_voice() -> None:
    call_mcp, stop = _create(
        tts_provider="elevenlabs",
        elevenlabs_api_key="test-key",
        elevenlabs_voice_id="voice-1",
    )
    assert isinstance(call_mcp._tts, ElevenLabsTtsSynthesizer)
    assert call_mcp._tts._voice_id == "voice-1"
    assert call_mcp._tts._model_id == "eleven_turbo_v2_5"
    assert call_mcp._tts._api_key == "test-key"
    assert call_mcp._tts._language_code is None
    stop.set()
    call_mcp.close()


def test_factory_elevenlabs_tts_v3_conversational_model() -> None:
    call_mcp, stop = _create(
        tts_provider="elevenlabs",
        elevenlabs_api_key="test-key",
        elevenlabs_voice_id="voice-1",
        elevenlabs_tts_model="eleven_v3_conversational",
    )
    assert isinstance(call_mcp._tts, ElevenLabsTtsSynthesizer)
    assert call_mcp._tts._model_id == "eleven_v3_conversational"
    stop.set()
    call_mcp.close()


def test_factory_elevenlabs_tts_without_key_falls_back_to_noop() -> None:
    call_mcp, stop = _create(
        tts_provider="elevenlabs",
        elevenlabs_api_key="",
        elevenlabs_voice_id="voice-1",
    )
    assert isinstance(call_mcp._tts, NoopTtsSynthesizer)
    stop.set()
    call_mcp.close()


def test_factory_elevenlabs_tts_without_voice_falls_back_to_noop() -> None:
    call_mcp, stop = _create(
        tts_provider="elevenlabs",
        elevenlabs_api_key="test-key",
        elevenlabs_voice_id=None,
    )
    assert isinstance(call_mcp._tts, NoopTtsSynthesizer)
    stop.set()
    call_mcp.close()


def test_factory_deepseek_llm_with_key() -> None:
    call_mcp, stop = _create(llm_provider="deepseek", deepseek_api_key="test-key")
    assert isinstance(call_mcp._llm, DeepSeekClient)
    stop.set()
    call_mcp.close()


def test_factory_deepseek_llm_without_key_falls_back_to_noop() -> None:
    call_mcp, stop = _create(llm_provider="deepseek", deepseek_api_key="")
    assert isinstance(call_mcp._llm, NoopLlmClient)
    stop.set()
    call_mcp.close()


def test_factory_openai_stt_without_key_falls_back_to_mock() -> None:
    call_mcp, stop = _create(stt_provider="openai", openai_api_key="")
    assert isinstance(call_mcp._transcriber, MockTranscriber)
    stop.set()
    call_mcp.close()


def test_factory_openai_stt_with_key() -> None:
    call_mcp, stop = _create(
        stt_provider="openai",
        openai_api_key="test-key",
        openai_stt_language="fa",
    )
    assert isinstance(call_mcp._transcriber, OpenAiTranscriber)
    assert call_mcp._transcriber._model == "gpt-4o-mini-transcribe"
    assert call_mcp._transcriber._language == "fa"
    assert call_mcp._transcriber._barge_in_vad is not None
    stop.set()
    call_mcp.close()


def test_factory_openai_llm_with_key() -> None:
    call_mcp, stop = _create(
        llm_provider="openai",
        openai_api_key="test-key",
        openai_llm_model="gpt-4o",
    )
    assert isinstance(call_mcp._llm, OpenAiClient)
    assert call_mcp._llm._model == "gpt-4o"
    assert call_mcp._llm.abort_on_cancel is False
    stop.set()
    call_mcp.close()


def test_factory_openai_llm_abort_cancel_mode() -> None:
    call_mcp, stop = _create(
        llm_provider="openai",
        openai_api_key="test-key",
        llm_stream_cancel_mode="abort",
    )
    assert isinstance(call_mcp._llm, OpenAiClient)
    assert call_mcp._llm.abort_on_cancel is True
    stop.set()
    call_mcp.close()


def test_factory_deepseek_llm_abort_cancel_mode() -> None:
    call_mcp, stop = _create(
        llm_provider="deepseek",
        deepseek_api_key="test-key",
        llm_stream_cancel_mode="abort",
    )
    assert isinstance(call_mcp._llm, DeepSeekClient)
    assert call_mcp._llm.abort_on_cancel is True
    stop.set()
    call_mcp.close()


def test_factory_inject_timing_immediate() -> None:
    call_mcp, stop = _create(llm_inject_timing="immediate")
    assert call_mcp._inject_timing == "immediate"
    stop.set()
    call_mcp.close()


def test_factory_openai_llm_without_key_falls_back_to_noop() -> None:
    call_mcp, stop = _create(llm_provider="openai", openai_api_key="")
    assert isinstance(call_mcp._llm, NoopLlmClient)
    stop.set()
    call_mcp.close()


def test_factory_unknown_provider_falls_back() -> None:
    call_mcp, stop = _create(stt_provider="unknown-vendor")
    assert isinstance(call_mcp._transcriber, MockTranscriber)
    stop.set()
    call_mcp.close()
