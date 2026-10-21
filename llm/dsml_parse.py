"""Parse DeepSeek DSML tool-call markup embedded in response text."""

from __future__ import annotations

import re
import uuid

from llm.base import ToolCall

_INVOKE_NAME = re.compile(
    r"invoke\s+name\s*=\s*[\"'](?P<name>[^\"']+)[\"']",
    re.IGNORECASE,
)


def is_dsml_markup(text: str) -> bool:
    stripped = (text or "").strip()
    if not stripped:
        return False
    lower = stripped.lower()
    if "dsml" in lower and "invoke" in lower:
        return True
    return "invoke name=" in lower and "<" in stripped


def dsml_tool_calls_from_content(content: str) -> list[ToolCall]:
    if not is_dsml_markup(content):
        return []
    calls: list[ToolCall] = []
    seen: set[str] = set()
    for match in _INVOKE_NAME.finditer(content):
        name = match.group("name").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        calls.append(
            {
                "id": f"call_dsml_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {"name": name, "arguments": "{}"},
            }
        )
    return calls


def strip_dsml_markup(content: str) -> str:
    if not content or not is_dsml_markup(content):
        return content
    cleaned = re.sub(r"<[^>]*DSML[^>]*>.*?</[^>]*DSML[^>]*>", "", content, flags=re.I | re.S)
    cleaned = re.sub(r"<[^>]*DSML[^>]*>.*", "", cleaned, flags=re.I | re.S)
    return cleaned.strip()
