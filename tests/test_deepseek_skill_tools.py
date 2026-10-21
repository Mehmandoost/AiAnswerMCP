"""DeepSeek per-skill function tools and CallMcp dispatch."""

from __future__ import annotations

import json
import threading
from unittest import mock

from llm.base import ChatMessage, LlmClient
from llm.deepseek import DeepSeekClient
from llm.turn import LlmTurnResult
from mcp.call_mcp import CallMcp
from mcp.skill_tools import skill_event_messages
from mcp_servers.hub import CallMcpHub
from skills.loader import USE_SKILL_TOOL_NAME, CallSkillLoader, SkillLoadResult
from tests.fakes import FakeTranscriber, FakeTtsSynthesizer
from tests.test_call_mcp import _RecordingSocket


def test_skill_event_messages_use_slug_as_function_name() -> None:
    msgs = skill_event_messages(
        "appointment-booking",
        "Bye",
        0,
        skill_as_function=True,
    )
    assert msgs[0]["tool_calls"][0]["function"]["name"] == "appointment-booking"
    assert msgs[0]["tool_calls"][0]["function"]["arguments"] == "{}"


def test_skill_function_tools_use_slug_and_required_empty() -> None:
    catalog = [{"name": "booking", "description": "Schedule appointments"}]
    tools = DeepSeekClient.skill_function_tools(catalog)
    assert len(tools) == 1
    fn = tools[0]["function"]
    assert fn["name"] == "booking"
    assert fn["parameters"]["required"] == []
    assert "Schedule appointments" in fn["description"]


def test_skill_function_tools_skip_reserved_names() -> None:
    catalog = [
        {"name": "booking", "description": "Skill"},
        {"name": "get_call_transcript", "description": "Also a skill slug"},
    ]
    tools = DeepSeekClient.skill_function_tools(
        catalog,
        reserved_names={"get_call_transcript"},
    )
    names = [t["function"]["name"] for t in tools]
    assert names == ["booking"]


@mock.patch("skills.loader.fetch_skills_catalog")
def test_catalog_note_deepseek_wording(mock_catalog: mock.Mock) -> None:
    mock_catalog.return_value = {
        "skills": [{"name": "booking", "description": "Book"}],
    }
    loader = CallSkillLoader("7", "sip-1")
    loader.load_catalog()
    note = loader.catalog_note(skills_as_functions=True)
    assert "call that skill's function" in note
    assert "use_skill" not in note


class _SkillSlugToolLlm(LlmClient):
    exposes_skills_as_functions = True

    def __init__(self) -> None:
        self._phase = 0

    def stream(self, messages: list[ChatMessage], cancel: threading.Event):
        yield ""

    def complete_turn(
        self,
        messages: list[ChatMessage],
        cancel: threading.Event,
        *,
        tools=None,
    ) -> LlmTurnResult:
        if self._phase == 0:
            self._phase += 1
            return LlmTurnResult(
                content="",
                tool_calls=[
                    {
                        "id": "call_booking",
                        "type": "function",
                        "function": {"name": "booking", "arguments": "{}"},
                    }
                ],
            )
        return LlmTurnResult(content="")


class _ToolNamesLlm(LlmClient):
    def __init__(self) -> None:
        self.tool_names: list[str] = []

    def stream(self, messages: list[ChatMessage], cancel: threading.Event):
        yield ""

    def complete_turn(
        self,
        messages: list[ChatMessage],
        cancel: threading.Event,
        *,
        tools=None,
    ) -> LlmTurnResult:
        self.tool_names = [
            t["function"]["name"]
            for t in (tools or [])
            if isinstance(t, dict) and t.get("type") == "function"
        ]
        return LlmTurnResult(content="")


@mock.patch("mcp.call_mcp.CallSkillLoader")
def test_deepseek_skill_function_call_loads_body(mock_loader_cls: mock.Mock) -> None:
    from audio.downlink import CallerAudioSender

    loader = mock_loader_cls.return_value
    loader.has_catalog = True
    loader.catalog = [{"name": "booking", "description": "Book"}]
    loader.skill_slugs.return_value = frozenset({"booking"})
    loader.load_skill.return_value = SkillLoadResult(
        name="booking",
        body="Booking skill body",
        connections=(),
    )

    stop = threading.Event()
    call_mcp = CallMcp(
        transcriber=FakeTranscriber(),
        llm=_SkillSlugToolLlm(),
        tts=FakeTtsSynthesizer(),
        downlink=CallerAudioSender(
            _RecordingSocket(), b"\x01" * 16, {"user_id": "1"}, stop
        ),
        stop_event=stop,
        system_prompt="You are helpful.",
    )
    call_mcp._skills = loader
    call_mcp._mcp_hub = CallMcpHub("7", "sip-ds-skill")
    messages = [{"role": "system", "content": "sys"}]
    out, _speak = call_mcp._run_tool_rounds(messages, generation_id=0)
    tool_contents = [
        m.get("content")
        for m in out
        if m.get("role") == "tool" and m.get("tool_call_id") == "call_booking"
    ]
    assert tool_contents == ["Booking skill body"]
    loader.load_skill.assert_called_with("booking")


@mock.patch("mcp.call_mcp.CallSkillLoader")
def test_non_deepseek_offers_use_skill_not_slug_tools(mock_loader_cls: mock.Mock) -> None:
    from audio.downlink import CallerAudioSender

    loader = mock_loader_cls.return_value
    loader.has_catalog = True
    loader.catalog = [{"name": "booking", "description": "Book"}]
    loader.skill_slugs.return_value = frozenset({"booking"})
    loader.use_skill_tool_spec.return_value = {
        "type": "function",
        "function": {"name": USE_SKILL_TOOL_NAME, "parameters": {}},
    }

    stop = threading.Event()
    llm = _ToolNamesLlm()
    call_mcp = CallMcp(
        transcriber=FakeTranscriber(),
        llm=llm,
        tts=FakeTtsSynthesizer(),
        downlink=CallerAudioSender(
            _RecordingSocket(), b"\x01" * 16, {"user_id": "1"}, stop
        ),
        stop_event=stop,
        system_prompt="You are helpful.",
    )
    call_mcp._skills = loader
    call_mcp._mcp_hub = CallMcpHub("7", "sip-openai")
    call_mcp._run_tool_rounds([{"role": "user", "content": "hi"}], generation_id=0)
    assert USE_SKILL_TOOL_NAME in llm.tool_names
    assert "booking" not in llm.tool_names


@mock.patch("mcp.call_mcp.CallSkillLoader")
def test_non_deepseek_booking_name_is_not_skill_load(mock_loader_cls: mock.Mock) -> None:
    from audio.downlink import CallerAudioSender

    loader = mock_loader_cls.return_value
    loader.has_catalog = True
    loader.skill_slugs.return_value = frozenset({"booking"})

    class _CallsBooking(LlmClient):
        def stream(self, messages, cancel):
            yield ""

        def complete_turn(self, messages, cancel, *, tools=None):
            return LlmTurnResult(
                content="",
                tool_calls=[
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "booking", "arguments": "{}"},
                    }
                ],
            )

    stop = threading.Event()
    call_mcp = CallMcp(
        transcriber=FakeTranscriber(),
        llm=_CallsBooking(),
        tts=FakeTtsSynthesizer(),
        downlink=CallerAudioSender(
            _RecordingSocket(), b"\x01" * 16, {"user_id": "1"}, stop
        ),
        stop_event=stop,
        system_prompt="You are helpful.",
    )
    call_mcp._skills = loader
    hub = CallMcpHub("7", "sip-no-ds")
    call_mcp._mcp_hub = hub
    out, _speak = call_mcp._run_tool_rounds(
        [{"role": "user", "content": "hi"}], generation_id=0
    )
    loader.load_skill.assert_not_called()
    tool_msg = next(m for m in out if m.get("role") == "tool")
    payload = json.loads(tool_msg["content"])
    assert payload.get("error") == "unknown_tool"


@mock.patch("mcp.call_mcp.CallSkillLoader")
def test_loaded_skill_omitted_from_deepseek_tool_list(mock_loader_cls: mock.Mock) -> None:
    from audio.downlink import CallerAudioSender

    loader = mock_loader_cls.return_value
    loader.has_catalog = True
    loader.catalog = [{"name": "booking", "description": "Book"}]
    loader.skill_slugs.return_value = frozenset({"booking"})

    stop = threading.Event()
    llm = _ToolNamesLlm()
    llm.exposes_skills_as_functions = True
    call_mcp = CallMcp(
        transcriber=FakeTranscriber(),
        llm=llm,
        tts=FakeTtsSynthesizer(),
        downlink=CallerAudioSender(
            _RecordingSocket(), b"\x01" * 16, {"user_id": "1"}, stop
        ),
        stop_event=stop,
        system_prompt="You are helpful.",
    )
    call_mcp._skills = loader
    call_mcp._mcp_hub = CallMcpHub("7", "sip-ds-loaded")
    call_mcp._register_skill_loaded("booking")
    call_mcp._run_tool_rounds([{"role": "user", "content": "hi"}], generation_id=0)
    assert "booking" not in llm.tool_names


class _SpeakAfterToolsLlm(LlmClient):
    exposes_skills_as_functions = True

    def __init__(self) -> None:
        self._phase = 0

    def stream(self, messages: list[ChatMessage], cancel: threading.Event):
        yield ""

    def complete_turn(
        self,
        messages: list[ChatMessage],
        cancel: threading.Event,
        *,
        tools=None,
    ) -> LlmTurnResult:
        if self._phase == 0:
            self._phase += 1
            return LlmTurnResult(content="Hello there.")
        return LlmTurnResult(content="")


@mock.patch("mcp.call_mcp.CallSkillLoader")
def test_tool_round_speak_text_not_duplicated_in_messages(
    mock_loader_cls: mock.Mock,
) -> None:
    from audio.downlink import CallerAudioSender

    loader = mock_loader_cls.return_value
    loader.has_catalog = False

    stop = threading.Event()
    call_mcp = CallMcp(
        transcriber=FakeTranscriber(),
        llm=_SpeakAfterToolsLlm(),
        tts=FakeTtsSynthesizer(),
        downlink=CallerAudioSender(
            _RecordingSocket(), b"\x01" * 16, {"user_id": "1"}, stop
        ),
        stop_event=stop,
        system_prompt="You are helpful.",
    )
    call_mcp._skills = loader
    call_mcp._mcp_hub = CallMcpHub("7", "sip-speak")
    _out, speak = call_mcp._run_tool_rounds(
        [{"role": "user", "content": "hi"}], generation_id=0
    )
    assert speak == "Hello there."
    assistant_in_messages = [
        m for m in call_mcp._messages if m.get("role") == "assistant"
    ]
    assert assistant_in_messages == []
