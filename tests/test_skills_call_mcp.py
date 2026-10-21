"""CallMcp tests for forced and injected skills."""

from __future__ import annotations

import threading
from unittest import mock

from mcp.call_mcp import CallMcp
from mcp.system_prompt import PromptUpdate
from skills.loader import SkillLoadResult
from tests.fakes import FakeLlmClient, FakeTranscriber, FakeTtsSynthesizer
from tests.test_call_mcp import _RecordingSocket
from audio.downlink import CallerAudioSender


def _prompt_update(**kwargs: object) -> PromptUpdate:
    base = {
        "text": "System",
        "language": "en",
        "direction": "inbound",
        "agenda": "Help the caller",
        "resolved_skill": None,
        "agenda_skill": None,
    }
    base.update(kwargs)
    return PromptUpdate(**base)  # type: ignore[arg-type]


@mock.patch("mcp.call_mcp.CallMcpHub", None)
@mock.patch("mcp.call_mcp.CallSkillLoader")
@mock.patch("mcp.system_prompt.fetch_caller_context")
def test_opening_uses_agenda_skill_over_resolved(
    mock_fetch: mock.Mock,
    mock_loader_cls: mock.Mock,
) -> None:
    from mcp.caller_context import CallerContext
    from tests.test_system_prompt import _AgendaContextStore

    store = _AgendaContextStore()
    store.agenda_fields["sip-skill"] = {
        "agenda": "Help the caller",
        "skill": "agenda-skill",
    }
    mock_fetch.return_value = CallerContext(
        user_id=1,
        call_id="sip-skill",
        system_prompt="Hi",
        agenda="A",
        direction="inbound",
        language="en",
        skill="contact-skill",
        skill_source="contact",
    )
    loader = mock_loader_cls.return_value
    loader.load_catalog.return_value = None
    loader.load_skill.return_value = SkillLoadResult(
        name="agenda-skill",
        body="Agenda skill body",
        connections=(),
    )

    stop = threading.Event()
    call_mcp = CallMcp(
        transcriber=FakeTranscriber(),
        llm=FakeLlmClient(["Hello"]),
        tts=FakeTtsSynthesizer(b"\x01" * 160),
        downlink=CallerAudioSender(
            _RecordingSocket(), b"\x01" * 16, {"user_id": "1"}, stop
        ),
        stop_event=stop,
        system_prompt="fallback",
        context_store=store,  # type: ignore[arg-type]
    )
    call_mcp.start({"user_id": "1", "sip_call_id": "sip-skill"})
    loader.load_skill.assert_called_with("agenda-skill")
    messages = call_mcp._build_messages(opening=True, generation_id=1)
    tool_msgs = [m for m in messages if m.get("role") == "tool"]
    assert any("Agenda skill body" in str(m.get("content")) for m in tool_msgs)
    call_mcp.close()


@mock.patch("mcp.call_mcp.CallMcpHub", None)
@mock.patch("mcp.call_mcp.CallSkillLoader")
def test_inject_skill_next_turn(
    mock_loader_cls: mock.Mock,
) -> None:
    loader = mock_loader_cls.return_value
    loader.load_catalog.return_value = None
    loader.load_skill.return_value = SkillLoadResult(
        name="inject-skill",
        body="Injected skill",
        connections=(),
    )

    stop = threading.Event()
    call_mcp = CallMcp(
        transcriber=FakeTranscriber(),
        llm=FakeLlmClient(),
        tts=FakeTtsSynthesizer(),
        downlink=CallerAudioSender(
            _RecordingSocket(), b"\x01" * 16, {"user_id": "1"}, stop
        ),
        stop_event=stop,
        system_prompt="You are helpful.",
    )
    call_mcp.start({"user_id": "1", "sip_call_id": "sip-inject"})
    call_mcp._messages.append({"role": "user", "content": "Hi"})
    call_mcp.inject_system_context(skill="inject-skill")
    messages = call_mcp._build_messages(generation_id=2)
    assert any(
        m.get("role") == "tool" and m.get("content") == "Injected skill"
        for m in messages
    )
    call_mcp.close()
