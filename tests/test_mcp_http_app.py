"""Smoke-test MCP HTTP app creation (official SDK + local call-loop package)."""

from __future__ import annotations

from mcp_servers.http_app import create_starlette_app


def test_create_starlette_app() -> None:
    app = create_starlette_app()
    assert app is not None
