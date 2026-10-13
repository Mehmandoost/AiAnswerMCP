"""Tests for caller-context fetch and system prompt building."""

from __future__ import annotations

import json
from unittest import mock

from internal_api import fetch_caller_context
from mcp.caller_context import CallerContext, build_system_prompt


def test_build_system_prompt_substitutes_placeholders() -> None:
    template = "Dir={{direction}} Agenda={{agenda}} end"
    result = build_system_prompt(
        template,
        agenda="Book a table",
        direction="inbound",
    )
    assert result == "Dir=inbound Agenda=Book a table end"


def test_build_system_prompt_empty_direction_and_agenda() -> None:
    assert build_system_prompt("A={{agenda}} D={{direction}}", agenda="", direction=None) == "A= D="


@mock.patch.dict(
    "os.environ",
    {
        "AIANSWER_SERVER_URL": "http://server.test",
        "AIANSWER_INTERNAL_API_KEY": "secret-key",
    },
    clear=False,
)
@mock.patch("internal_api.urllib.request.urlopen")
def test_fetch_caller_context_success(mock_urlopen: mock.Mock) -> None:
    payload = {
        "user_id": 7,
        "call_id": "sip-abc-123",
        "system_prompt": "Hello {{agenda}} {{direction}}",
        "agenda": "API agenda",
        "direction": "outbound",
        "language": "fa",
    }
    response = mock.Mock()
    response.read.return_value = json.dumps(payload).encode("utf-8")
    response.__enter__ = mock.Mock(return_value=response)
    response.__exit__ = mock.Mock(return_value=False)
    mock_urlopen.return_value = response

    ctx = fetch_caller_context("7", "sip-abc-123")

    assert ctx == CallerContext(
        user_id=7,
        call_id="sip-abc-123",
        system_prompt="Hello {{agenda}} {{direction}}",
        agenda="API agenda",
        direction="outbound",
        language="fa",
        caller_phone=None,
    )
    request = mock_urlopen.call_args[0][0]
    assert request.get_full_url().endswith(
        "/api/v1/internal/caller-context/7/?call_id=sip-abc-123"
    )
    assert request.headers["X-internal-key"] == "secret-key"


@mock.patch.dict("os.environ", {}, clear=True)
def test_fetch_caller_context_missing_config_returns_none() -> None:
    assert fetch_caller_context("7", "sip-1") is None
