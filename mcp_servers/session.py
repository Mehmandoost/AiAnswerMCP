"""Per-request session identity for MCP tool handlers."""

from __future__ import annotations

import hmac
import os
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

_session_user_id: ContextVar[str | None] = ContextVar("mcp_user_id", default=None)
_session_call_id: ContextVar[str | None] = ContextVar("mcp_call_id", default=None)


@dataclass(frozen=True)
class McpSession:
    user_id: str
    call_id: str


class SessionError(Exception):
    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


def internal_api_key_from_env() -> str:
    return os.getenv("AIANSWER_INTERNAL_API_KEY", "").strip()


def require_session(*, require_call_id: bool = True) -> McpSession:
    user_id = (_session_user_id.get() or "").strip()
    call_id = (_session_call_id.get() or "").strip()
    if not user_id or not user_id.isdigit():
        raise SessionError("X-User-Id is required.", code="missing_user_id")
    if require_call_id and not call_id:
        raise SessionError("X-Call-Id is required.", code="missing_call_id")
    return McpSession(user_id=user_id, call_id=call_id)


def set_session_context(user_id: str, call_id: str) -> None:
    _session_user_id.set(user_id)
    _session_call_id.set(call_id)


class McpSessionMiddleware(BaseHTTPMiddleware):
    """Validate internal key and bind user/call headers for MCP HTTP requests."""

    async def dispatch(self, request: Request, call_next):
        expected = internal_api_key_from_env()
        provided = request.headers.get("X-Internal-Key", "")
        if not expected or not hmac.compare_digest(provided, expected):
            return JSONResponse(
                {"detail": "Forbidden", "code": "forbidden"},
                status_code=403,
            )

        user_id = request.headers.get("X-User-Id", "").strip()
        call_id = request.headers.get("X-Call-Id", "").strip()
        token_user = _session_user_id.set(user_id)
        token_call = _session_call_id.set(call_id)
        try:
            return await call_next(request)
        finally:
            _session_user_id.reset(token_user)
            _session_call_id.reset(token_call)
