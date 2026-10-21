"""AiAnswerServer internal API: env, shared GET transport, and endpoint fetchers."""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import TYPE_CHECKING, Any

from voice_config import VoiceConfig

if TYPE_CHECKING:
    from mcp.caller_context import CallerContext

logger = logging.getLogger(__name__)


def server_url_from_env() -> str | None:
    url = os.getenv("AIANSWER_SERVER_URL", "").strip().rstrip("/")
    return url or None


def internal_api_key_from_env() -> str:
    return os.getenv("AIANSWER_INTERNAL_API_KEY", "").strip()


def _normalize(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _internal_get_json(
    path: str,
    *,
    timeout: float,
) -> tuple[int | None, Any]:
    base_url = server_url_from_env()
    api_key = internal_api_key_from_env()
    if not base_url or not api_key:
        return None, None

    url = f"{base_url}{path}"
    request = urllib.request.Request(
        url,
        headers={"X-Internal-Key": api_key, "Accept": "application/json"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, None
    except (urllib.error.URLError, json.JSONDecodeError, TimeoutError, ValueError):
        return 0, None

    return 200, payload


def fetch_voice_config(user_id: str, *, timeout: float = 3.0) -> VoiceConfig | None:
    normalized_user_id = user_id.strip()
    if not normalized_user_id.isdigit():
        logger.warning("Invalid user_id=%r for voice config fetch", user_id)
        return None

    path = f"/api/v1/internal/voice-config/{normalized_user_id}/"
    status, payload = _internal_get_json(path, timeout=timeout)
    if status is None:
        return None
    if status == 404:
        logger.info("No voice config for user_id=%s (404)", normalized_user_id)
        return None
    if status != 200 or payload is None:
        if status and status != 0:
            logger.warning(
                "Voice config fetch failed user_id=%s status=%s",
                normalized_user_id,
                status,
            )
        else:
            logger.warning(
                "Voice config fetch failed user_id=%s: network or parse error",
                normalized_user_id,
            )
        return None

    try:
        config = VoiceConfig(
            user_id=int(payload["user_id"]),
            package_id=int(payload["package_id"]),
            stt_provider=_normalize(payload.get("stt_provider")).lower(),
            stt_model=_normalize(payload.get("stt_model")),
            tts_provider=_normalize(payload.get("tts_provider")).lower(),
            tts_model=_normalize(payload.get("tts_model")),
            llm_provider=_normalize(payload.get("llm_provider")).lower(),
            llm_model=_normalize(payload.get("llm_model")),
        )
    except (KeyError, TypeError, ValueError) as exc:
        logger.warning(
            "Invalid voice config payload for user_id=%s: %s",
            normalized_user_id,
            exc,
        )
        return None

    logger.info(
        "Voice config API fetched user_id=%s package_id=%s "
        "stt=%s/%s tts=%s/%s llm=%s/%s payload=%s",
        config.user_id,
        config.package_id,
        config.stt_provider or "-",
        config.stt_model or "-",
        config.tts_provider or "-",
        config.tts_model or "-",
        config.llm_provider or "-",
        config.llm_model or "-",
        payload,
    )
    return config


def fetch_caller_context(
    user_id: str,
    call_id: str,
    *,
    timeout: float = 3.0,
) -> CallerContext | None:
    from mcp.caller_context import CallerContext

    normalized_user_id = user_id.strip()
    normalized_call_id = call_id.strip()
    if not normalized_user_id.isdigit() or not normalized_call_id:
        logger.warning(
            "Invalid caller-context params user_id=%r call_id=%r",
            user_id,
            call_id,
        )
        return None

    query = urllib.parse.urlencode({"call_id": normalized_call_id})
    path = f"/api/v1/internal/caller-context/{normalized_user_id}/?{query}"
    status, payload = _internal_get_json(path, timeout=timeout)
    if status is None:
        return None
    if status == 404:
        logger.info(
            "No caller context for user_id=%s call_id=%s (404)",
            normalized_user_id,
            normalized_call_id,
        )
        return None
    if status != 200 or payload is None:
        if status and status != 0:
            logger.warning(
                "Caller context fetch failed user_id=%s call_id=%s status=%s",
                normalized_user_id,
                normalized_call_id,
                status,
            )
        else:
            logger.warning(
                "Caller context fetch failed user_id=%s call_id=%s: %s",
                normalized_user_id,
                normalized_call_id,
                "network or parse error",
            )
        return None

    try:
        direction_raw = payload.get("direction")
        direction = str(direction_raw).strip() if direction_raw is not None else None
        if direction == "":
            direction = None
        language_raw = payload.get("language")
        language = str(language_raw).strip() if language_raw is not None else None
        if language == "":
            language = None
        caller_phone_raw = payload.get("caller_phone")
        caller_phone = (
            str(caller_phone_raw).strip() if caller_phone_raw is not None else None
        )
        if caller_phone == "":
            caller_phone = None
        skill_raw = payload.get("skill")
        skill = str(skill_raw).strip() if skill_raw is not None else None
        if skill == "":
            skill = None
        skill_source_raw = payload.get("skill_source")
        skill_source = (
            str(skill_source_raw).strip() if skill_source_raw is not None else None
        )
        if skill_source == "":
            skill_source = None
        ctx = CallerContext(
            user_id=int(payload["user_id"]),
            call_id=str(payload.get("call_id") or normalized_call_id),
            system_prompt=str(payload.get("system_prompt") or ""),
            agenda=str(payload.get("agenda") or "").strip(),
            direction=direction,
            language=language,
            caller_phone=caller_phone,
            skill=skill,
            skill_source=skill_source,
        )
    except (KeyError, TypeError, ValueError) as exc:
        logger.warning(
            "Invalid caller context payload user_id=%s call_id=%s: %s",
            normalized_user_id,
            normalized_call_id,
            exc,
        )
        return None

    logger.info(
        "Caller context fetched user_id=%s call_id=%s language=%s direction=%s",
        ctx.user_id,
        ctx.call_id,
        ctx.language or "-",
        ctx.direction or "-",
    )
    return ctx


def fetch_skills_catalog(
    user_id: str,
    call_id: str,
    *,
    timeout: float = 3.0,
) -> dict[str, Any] | None:
    normalized_user_id = user_id.strip()
    normalized_call_id = call_id.strip()
    if not normalized_user_id.isdigit() or not normalized_call_id:
        return None
    query = urllib.parse.urlencode({"call_id": normalized_call_id})
    path = f"/api/v1/internal/skills/{normalized_user_id}/?{query}"
    status, payload = _internal_get_json(path, timeout=timeout)
    if status != 200 or not isinstance(payload, dict):
        return None
    return payload


def fetch_skill_body(
    user_id: str,
    call_id: str,
    skill_name: str,
    *,
    timeout: float = 3.0,
) -> dict[str, Any] | None:
    normalized_user_id = user_id.strip()
    normalized_call_id = call_id.strip()
    slug = skill_name.strip().lower()
    if not normalized_user_id.isdigit() or not normalized_call_id or not slug:
        return None
    query = urllib.parse.urlencode({"call_id": normalized_call_id})
    path = f"/api/v1/internal/skills/{normalized_user_id}/{slug}/?{query}"
    status, payload = _internal_get_json(path, timeout=timeout)
    if status == 404:
        return None
    if status != 200 or not isinstance(payload, dict):
        return None
    return payload


def fetch_mcp_connection(
    user_id: str,
    call_id: str,
    connection_name: str,
    *,
    timeout: float = 3.0,
) -> dict[str, Any] | None:
    normalized_user_id = user_id.strip()
    normalized_call_id = call_id.strip()
    slug = connection_name.strip().lower()
    if not normalized_user_id.isdigit() or not normalized_call_id or not slug:
        return None
    query = urllib.parse.urlencode({"call_id": normalized_call_id})
    path = f"/api/v1/internal/mcp-connections/{normalized_user_id}/{slug}/?{query}"
    status, payload = _internal_get_json(path, timeout=timeout)
    if status == 404:
        return None
    if status != 200 or not isinstance(payload, dict):
        return None
    return payload


def fetch_caller_history(
    user_id: str,
    call_id: str,
    *,
    timeout: float = 3.0,
) -> dict[str, Any] | None:
    normalized_user_id = user_id.strip()
    normalized_call_id = call_id.strip()
    if not normalized_user_id.isdigit() or not normalized_call_id:
        return None
    query = urllib.parse.urlencode({"call_id": normalized_call_id})
    path = f"/api/v1/internal/caller-history/{normalized_user_id}/?{query}"
    status, payload = _internal_get_json(path, timeout=timeout)
    if status != 200 or not isinstance(payload, dict):
        return None
    return payload


def fetch_caller_transcript(
    user_id: str,
    call_id: str,
    history_call_id: str,
    *,
    timeout: float = 3.0,
) -> dict[str, Any] | None:
    normalized_user_id = user_id.strip()
    normalized_call_id = call_id.strip()
    hid = history_call_id.strip()
    if not normalized_user_id.isdigit() or not normalized_call_id or not hid:
        return None
    query = urllib.parse.urlencode(
        {"call_id": normalized_call_id, "history_call_id": hid}
    )
    path = f"/api/v1/internal/caller-transcript/{normalized_user_id}/?{query}"
    status, payload = _internal_get_json(path, timeout=timeout)
    if status == 404:
        return None
    if status != 200 or not isinstance(payload, dict):
        return None
    return payload


def fetch_caller_call_search(
    user_id: str,
    call_id: str,
    query: str,
    *,
    timeout: float = 3.0,
) -> list[dict[str, Any]] | None:
    normalized_user_id = user_id.strip()
    normalized_call_id = call_id.strip()
    q = query.strip()
    if not normalized_user_id.isdigit() or not normalized_call_id or not q:
        return None
    params = urllib.parse.urlencode({"call_id": normalized_call_id, "q": q})
    path = f"/api/v1/internal/caller-call-search/{normalized_user_id}/?{params}"
    status, payload = _internal_get_json(path, timeout=timeout)
    if status != 200 or not isinstance(payload, dict):
        return None
    results = payload.get("results")
    if not isinstance(results, list):
        return []
    return [row for row in results if isinstance(row, dict)]


def fetch_knowledge_catalog(
    user_id: str,
    call_id: str,
    *,
    timeout: float = 3.0,
) -> dict[str, Any] | None:
    normalized_user_id = user_id.strip()
    normalized_call_id = call_id.strip()
    if not normalized_user_id.isdigit() or not normalized_call_id:
        return None
    query = urllib.parse.urlencode({"call_id": normalized_call_id})
    path = f"/api/v1/internal/knowledge/{normalized_user_id}/?{query}"
    status, payload = _internal_get_json(path, timeout=timeout)
    if status != 200 or not isinstance(payload, dict):
        return None
    return payload


def fetch_knowledge_entry(
    user_id: str,
    call_id: str,
    knowledge_id: str,
    *,
    timeout: float = 3.0,
) -> dict[str, Any] | None:
    normalized_user_id = user_id.strip()
    normalized_call_id = call_id.strip()
    kid = knowledge_id.strip()
    if not normalized_user_id.isdigit() or not normalized_call_id or not kid.isdigit():
        return None
    query = urllib.parse.urlencode({"call_id": normalized_call_id})
    path = f"/api/v1/internal/knowledge/{normalized_user_id}/{kid}/?{query}"
    status, payload = _internal_get_json(path, timeout=timeout)
    if status == 404:
        return None
    if status != 200 or not isinstance(payload, dict):
        return None
    return payload


def fetch_knowledge_search(
    user_id: str,
    call_id: str,
    question: str,
    *,
    knowledge_ids: list[str] | None = None,
    page: int | None = None,
    page_size: int | None = None,
    similarity_threshold: float | None = None,
    vector_similarity_weight: float | None = None,
    rerank_id: str | None = None,
    timeout: float = 5.0,
) -> dict[str, Any] | None:
    normalized_user_id = user_id.strip()
    normalized_call_id = call_id.strip()
    q = question.strip()
    if not normalized_user_id.isdigit() or not normalized_call_id or not q:
        return None
    params: list[tuple[str, str]] = [
        ("call_id", normalized_call_id),
        ("q", q),
    ]
    if page is not None:
        params.append(("page", str(page)))
    if page_size is not None:
        params.append(("page_size", str(page_size)))
    if similarity_threshold is not None:
        params.append(("similarity_threshold", str(similarity_threshold)))
    if vector_similarity_weight is not None:
        params.append(("vector_similarity_weight", str(vector_similarity_weight)))
    if rerank_id:
        params.append(("rerank_id", rerank_id.strip()))
    for kid in knowledge_ids or []:
        k = str(kid).strip()
        if k.isdigit():
            params.append(("knowledge_id", k))
    query = urllib.parse.urlencode(params)
    path = f"/api/v1/internal/knowledge-search/{normalized_user_id}/?{query}"
    status, payload = _internal_get_json(path, timeout=timeout)
    if status != 200 or not isinstance(payload, dict):
        return None
    return payload
