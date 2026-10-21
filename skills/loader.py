"""Per-call skill catalog and body loading from AiAnswerServer."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from internal_api import fetch_mcp_connection, fetch_skill_body, fetch_skills_catalog

logger = logging.getLogger(__name__)

_SKILL_SLUG_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$")
_MAX_BODY_CHARS = 8000
USE_SKILL_TOOL_NAME = "use_skill"


@dataclass(frozen=True)
class SkillLoadResult:
    name: str
    body: str
    connections: tuple[str, ...]


class CallSkillLoader:
    def __init__(self, user_id: str, call_id: str) -> None:
        self._user_id = user_id.strip()
        self._call_id = call_id.strip()
        self._catalog: list[dict[str, str]] = []
        self._body_cache: dict[str, SkillLoadResult] = {}

    def load_catalog(self) -> None:
        payload = fetch_skills_catalog(self._user_id, self._call_id)
        if not payload:
            self._catalog = []
            return
        rows = payload.get("skills")
        if not isinstance(rows, list):
            self._catalog = []
            return
        catalog: list[dict[str, str]] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            name = str(row.get("name") or "").strip().lower()
            if not _SKILL_SLUG_RE.match(name):
                continue
            description = str(row.get("description") or "").strip()
            if not description:
                continue
            catalog.append({"name": name, "description": description})
        self._catalog = catalog

    @property
    def has_catalog(self) -> bool:
        return bool(self._catalog)

    @property
    def catalog(self) -> list[dict[str, str]]:
        return list(self._catalog)

    def skill_slugs(self) -> frozenset[str]:
        return frozenset(row["name"] for row in self._catalog)

    def catalog_note(
        self,
        *,
        skills_as_functions: bool = False,
        loaded_slugs: frozenset[str] | None = None,
    ) -> str:
        loaded = loaded_slugs or frozenset()
        pending = [row for row in self._catalog if row["name"] not in loaded]
        if not pending and not loaded:
            return ""
        lines: list[str] = []
        if pending:
            lines.append("Available skills:")
            for row in pending:
                lines.append(f"- {row['name']}: {row['description']}")
        if loaded:
            lines.append(
                "Skills already active in this conversation are loaded above; "
                "follow those instructions and do not call them again."
            )
        if pending:
            if skills_as_functions:
                lines.append(
                    "If the caller's request matches a skill, call that skill's function "
                    "by name before acting. Do not mention skills to the caller."
                )
            else:
                lines.append(
                    "If the caller's request matches a skill, call use_skill with that name "
                    "before acting. Do not mention skills to the caller."
                )
        return "\n".join(lines)

    def use_skill_tool_spec(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": USE_SKILL_TOOL_NAME,
                "description": (
                    "Load full instructions for a named skill. Call when the "
                    "conversation matches a skill in the catalog."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Skill slug from the catalog",
                        }
                    },
                    "required": ["name"],
                },
            },
        }

    def load_skill(self, name: str) -> SkillLoadResult | None:
        slug = str(name or "").strip().lower()
        if not _SKILL_SLUG_RE.match(slug):
            return None
        cached = self._body_cache.get(slug)
        if cached is not None:
            return cached
        payload = fetch_skill_body(self._user_id, self._call_id, slug)
        if not payload:
            return None
        body = str(payload.get("body") or "").strip()
        if not body:
            return None
        if len(body) > _MAX_BODY_CHARS:
            body = body[:_MAX_BODY_CHARS]
        connections_raw = payload.get("connections")
        connections: list[str] = []
        if isinstance(connections_raw, list):
            for item in connections_raw:
                conn = str(item or "").strip().lower()
                if _SKILL_SLUG_RE.match(conn):
                    connections.append(conn)
        result = SkillLoadResult(
            name=slug,
            body=body,
            connections=tuple(connections),
        )
        self._body_cache[slug] = result
        return result

    def fetch_connection_tools(self, connection_slug: str) -> list[dict]:
        payload = fetch_mcp_connection(
            self._user_id,
            self._call_id,
            connection_slug,
        )
        if not payload:
            return []
        tools = payload.get("tools")
        if not isinstance(tools, list):
            return []
        return [t for t in tools if isinstance(t, dict)]

    def tool_error(self, name: str, detail: str) -> str:
        return json.dumps({"error": detail, "name": name}, ensure_ascii=False)
