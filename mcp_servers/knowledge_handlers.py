"""User-knowledge tool and resource logic (shared by HTTP MCP and in-process hub)."""

from __future__ import annotations

import json
from typing import Any

from mcp_servers.caller_history_handlers import run_with_session
from mcp_servers.session import SessionError, require_session


def list_knowledge() -> dict[str, Any]:
    from internal_api import fetch_knowledge_catalog

    session = require_session(require_call_id=True)
    payload = fetch_knowledge_catalog(session.user_id, session.call_id)
    if payload is None:
        return {"entries": []}
    return payload


def _normalize_knowledge_ids(raw: list[str] | list[int] | None) -> list[str] | None:
    if not raw:
        return None
    out: list[str] = []
    for item in raw:
        s = str(item).strip()
        if s.isdigit():
            out.append(s)
    return out or None


def retrieve_knowledge(
    question: str,
    knowledge_ids: list[str] | list[int] | None = None,
    page: int | None = None,
    page_size: int | None = None,
    similarity_threshold: float | None = None,
    vector_similarity_weight: float | None = None,
    rerank_id: str | None = None,
) -> dict[str, Any]:
    from internal_api import fetch_knowledge_search

    session = require_session(require_call_id=True)
    q = str(question or "").strip()
    if not q:
        raise SessionError("question is required.", code="missing_question")
    payload = fetch_knowledge_search(
        session.user_id,
        session.call_id,
        q,
        knowledge_ids=_normalize_knowledge_ids(knowledge_ids),
        page=page,
        page_size=page_size,
        similarity_threshold=similarity_threshold,
        vector_similarity_weight=vector_similarity_weight,
        rerank_id=rerank_id,
    )
    if payload is None:
        return {
            "results": [],
            "pagination": {
                "page": page or 1,
                "page_size": page_size or 5,
                "total_entries": 0,
                "total_pages": 0,
            },
            "query_info": {"question": q},
        }
    return payload


def resource_knowledge_catalog() -> str:
    payload = list_knowledge()
    return json.dumps(payload, ensure_ascii=False, default=str)


def resource_knowledge_entry(knowledge_id: str) -> str:
    from internal_api import fetch_knowledge_entry

    session = require_session(require_call_id=True)
    kid = str(knowledge_id or "").strip()
    if not kid:
        return json.dumps({})
    payload = fetch_knowledge_entry(session.user_id, session.call_id, kid)
    if payload is None:
        return json.dumps({})
    return json.dumps(payload, ensure_ascii=False, default=str)


__all__ = [
    "list_knowledge",
    "retrieve_knowledge",
    "resource_knowledge_catalog",
    "resource_knowledge_entry",
    "run_with_session",
]
