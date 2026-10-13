"""Build the caller-history FastMCP app (import only when official ``mcp`` SDK is first on sys.path)."""

from __future__ import annotations

from mcp_servers.caller_history_descriptions import (
    GET_CALL_TRANSCRIPT_TOOL,
    GET_CALLER_HISTORY_TOOL,
    RESOURCE_CALL,
    RESOURCE_CALL_TRANSCRIPT,
    RESOURCE_CALLS,
    RESOURCE_CONTACT,
    SEARCH_CALLS_TOOL,
)
from mcp_servers.caller_history_handlers import (
    get_call_transcript,
    get_caller_history,
    resource_call,
    resource_call_transcript,
    resource_caller_calls,
    resource_caller_contact,
    search_calls,
)


def build_caller_history_mcp():
    from mcp_servers.sdk import get_fastmcp_class

    FastMCP = get_fastmcp_class()
    mcp = FastMCP("caller-history", json_response=True)
    mcp.settings.streamable_http_path = "/"

    @mcp.tool(name="get_caller_history")
    def get_caller_history_tool() -> dict:
        f"""{GET_CALLER_HISTORY_TOOL}"""
        return get_caller_history()

    @mcp.tool(name="get_call_transcript")
    def get_call_transcript_tool(history_call_id: str) -> dict:
        f"""{GET_CALL_TRANSCRIPT_TOOL}"""
        return get_call_transcript(history_call_id)

    @mcp.tool(name="search_calls")
    def search_calls_tool(query: str) -> dict:
        f"""{SEARCH_CALLS_TOOL}"""
        return search_calls(query)

    @mcp.resource("aianswer://caller/contact")
    def caller_contact_resource() -> str:
        f"""{RESOURCE_CONTACT}"""
        return resource_caller_contact()

    @mcp.resource("aianswer://caller/calls")
    def caller_calls_resource() -> str:
        f"""{RESOURCE_CALLS}"""
        return resource_caller_calls()

    @mcp.resource("aianswer://caller/call/{history_call_id}")
    def caller_call_resource(history_call_id: str) -> str:
        f"""{RESOURCE_CALL}"""
        return resource_call(history_call_id)

    @mcp.resource("aianswer://caller/call/{history_call_id}/transcript")
    def caller_call_transcript_resource(history_call_id: str) -> str:
        f"""{RESOURCE_CALL_TRANSCRIPT}"""
        return resource_call_transcript(history_call_id)

    @mcp.prompt()
    def who_is_this() -> str:
        return (
            "Using the caller contact resource, summarize who is calling: name, "
            "language, and saved details."
        )

    @mcp.prompt()
    def last_conversation() -> str:
        return (
            "From the caller calls resource, summarize the latest call. Use "
            "get_call_transcript only if the user asks what was actually said."
        )

    @mcp.prompt()
    def find_a_past_talk() -> str:
        return "Use search_calls, then summarize the matching calls."

    @mcp.prompt()
    def prepare_a_callback() -> str:
        return (
            "From the contact and recent call summaries, list open points for a "
            "callback."
        )

    return mcp
