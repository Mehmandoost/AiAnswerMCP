"""Tests for server voice config fetch and env merge."""

from __future__ import annotations

import json
import threading
from io import BytesIO
from unittest import mock

from audio.downlink import CallerAudioSender
from llm.openai import OpenAiClient
from mcp.factory import CallMcpFactory
from mcp.providers import ProviderSettings
from transcription.openai import OpenAiTranscriber
from internal_api import fetch_voice_config
from voice_config import VoiceConfig, merge_voice_config


class _DummySocket:
    def sendall(self, data: bytes) -> None:
        _ = data


def _settings(**overrides: object) -> ProviderSettings:
    base = {
        "stt_provider": "elevenlabs",
        "tts_provider": "fish",
        "llm_provider": "deepseek",
        "deepseek_api_key": "",
        "deepseek_model": "deepseek-chat",
        "openai_api_key": "test-key",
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


def _voice_config(**overrides: object) -> VoiceConfig:
    base = {
        "user_id": 7,
        "package_id": 2,
        "stt_provider": "openai",
        "stt_model": "gpt-4o-transcribe",
        "tts_provider": "fish",
        "tts_model": "s2.1-pro",
        "llm_provider": "openai",
        "llm_model": "gpt-4o",
    }
    base.update(overrides)
    return VoiceConfig(**base)  # type: ignore[arg-type]


def test_merge_voice_config_overrides_all_legs() -> None:
    merged = merge_voice_config(_settings(), _voice_config())
    assert merged.stt_provider == "openai"
    assert merged.openai_stt_model == "gpt-4o-transcribe"
    assert merged.tts_provider == "fish"
    assert merged.fish_tts_model == "s2.1-pro"
    assert merged.llm_provider == "openai"
    assert merged.openai_llm_model == "gpt-4o"


def test_merge_voice_config_blank_fields_keep_env() -> None:
    merged = merge_voice_config(
        _settings(),
        _voice_config(
            stt_provider="",
            stt_model="",
            tts_provider="",
            tts_model="",
            llm_provider="",
            llm_model="",
        ),
    )
    assert merged.stt_provider == "elevenlabs"
    assert merged.elevenlabs_stt_model == "scribe_v2_realtime"
    assert merged.tts_provider == "fish"
    assert merged.llm_provider == "deepseek"
    assert merged.deepseek_model == "deepseek-chat"


def test_merge_voice_config_invalid_provider_keeps_env() -> None:
    merged = merge_voice_config(
        _settings(),
        _voice_config(stt_provider="unknown-vendor"),
    )
    assert merged.stt_provider == "elevenlabs"


def test_merge_voice_config_blank_model_keeps_env_model() -> None:
    merged = merge_voice_config(
        _settings(),
        _voice_config(llm_provider="openai", llm_model=""),
    )
    assert merged.llm_provider == "openai"
    assert merged.openai_llm_model == "gpt-4o-mini"


@mock.patch.dict(
    "os.environ",
    {
        "AIANSWER_SERVER_URL": "http://server.test",
        "AIANSWER_INTERNAL_API_KEY": "secret-key",
    },
    clear=False,
)
@mock.patch("internal_api.urllib.request.urlopen")
def test_fetch_voice_config_success(mock_urlopen: mock.Mock) -> None:
    payload = {
        "user_id": 7,
        "package_id": 2,
        "stt_provider": "openai",
        "stt_model": "gpt-4o-mini-transcribe",
        "tts_provider": "fish",
        "tts_model": "s2.1-pro",
        "llm_provider": "deepseek",
        "llm_model": "deepseek-chat",
    }
    response = mock.Mock()
    response.read.return_value = json.dumps(payload).encode("utf-8")
    response.__enter__ = mock.Mock(return_value=response)
    response.__exit__ = mock.Mock(return_value=False)
    mock_urlopen.return_value = response

    config = fetch_voice_config("7")
    assert config is not None
    assert config.user_id == 7
    assert config.stt_provider == "openai"


@mock.patch.dict("os.environ", {}, clear=True)
def test_fetch_voice_config_missing_env_returns_none() -> None:
    assert fetch_voice_config("7") is None


def test_factory_applies_voice_config_per_call() -> None:
    factory = CallMcpFactory(_settings())
    stop = threading.Event()
    downlink = CallerAudioSender(_DummySocket(), b"\x01" * 16, {}, stop)
    call_mcp = factory.create(
        downlink,
        stop,
        voice_config=_voice_config(
            stt_provider="openai",
            stt_model="gpt-4o-transcribe",
            llm_provider="openai",
            llm_model="gpt-4o",
        ),
    )
    assert isinstance(call_mcp._transcriber, OpenAiTranscriber)
    assert call_mcp._transcriber._model == "gpt-4o-transcribe"
    assert isinstance(call_mcp._llm, OpenAiClient)
    assert call_mcp._llm._model == "gpt-4o"
    stop.set()
    call_mcp.close()
