"""Tests for DeepSeek DSML tool-call parsing."""

from llm.dsml_parse import (
    dsml_tool_calls_from_content,
    is_dsml_markup,
    strip_dsml_markup,
)


def test_dsml_invoke_parses_tool_name() -> None:
    text = (
        '<｜｜DSML｜｜ calls>\n'
        '<｜｜DSML｜｜ invoke name="list_knowledge">\n\n'
        '</｜｜DSML｜｜ invoke>\n'
        '</｜｜DSML｜｜ calls>'
    )
    assert is_dsml_markup(text)
    calls = dsml_tool_calls_from_content(text)
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "list_knowledge"
    assert strip_dsml_markup(text) == ""
