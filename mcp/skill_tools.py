"""Synthetic tool messages for loaded skills."""

from __future__ import annotations

import json

from llm.base import ChatMessage
from skills.loader import USE_SKILL_TOOL_NAME


def skill_event_messages(
    skill_name: str,
    body: str,
    generation_id: int | None,
    *,
    skill_as_function: bool = False,
) -> list[ChatMessage]:
    gen = generation_id if generation_id is not None else 0
    call_id = f"call_skill_{gen}_{skill_name}"
    if skill_as_function:
        fn_name = skill_name
        fn_args = "{}"
    else:
        fn_name = USE_SKILL_TOOL_NAME
        fn_args = json.dumps({"name": skill_name}, ensure_ascii=False)
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": fn_name,
                        "arguments": fn_args,
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "content": body,
        },
    ]
