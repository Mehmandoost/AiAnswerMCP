"""LLM-facing text for caller-history tools and MCP resources."""

GET_CALLER_HISTORY_TOOL = (
    "Whether this caller is identified, their phone number, saved contact "
    "card (name, email, website, language, tags, phone numbers, group, "
    "linked people) or null, and up to eight recent past calls with id, "
    "direction, start/end time, duration, and summary. Skip if contact and "
    "calls resources are already in the thread."
)

GET_CALL_TRANSCRIPT_TOOL = (
    "Full transcript for one past call: id, caller number, direction, "
    "summary, and turn-by-turn speaker lines. Pass history_call_id from the "
    "calls list or search. Use when the summary is not enough."
)

SEARCH_CALLS_TOOL = (
    "Past calls with this caller whose summary or transcript contains the "
    "query. Each hit: call id, caller number, started_at, summary."
)

RESOURCE_CONTACT = (
    "This call's phone number and saved contact card, or null if none."
)

RESOURCE_CALLS = (
    "Recent past calls with this caller: id, direction, times, duration, "
    "summary per call."
)

RESOURCE_CALL = (
    "One past call's metadata and summary for the given id, or empty if "
    "not found."
)

RESOURCE_CALL_TRANSCRIPT = (
    "One past call's metadata, summary, and full speaker transcript."
)

CALLER_RESOURCES_SYSTEM_NOTE = (
    "Contact and recent calls are already loaded (see resource tool results). "
    "Do not call get_caller_history. Transcript and search tools still apply "
    "only to this caller."
)

RESOURCE_EVENT_TOOL = (
    "Preloaded caller contact or recent calls resource; not called by the "
    "model."
)
