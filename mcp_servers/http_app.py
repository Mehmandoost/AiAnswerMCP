"""ASGI app mounting every registered MCP server."""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.routing import Mount

from mcp_servers.registry import registered_servers
from mcp_servers.session import McpSessionMiddleware


def create_starlette_app() -> Starlette:
    from mcp_servers.caller_history_server import build_caller_history_mcp

    from mcp_servers.knowledge_server import build_knowledge_mcp

    builders = {
        "caller-history": build_caller_history_mcp,
        "knowledge": build_knowledge_mcp,
    }
    mounts = []
    managers = []

    for spec in registered_servers():
        factory = builders.get(spec.name)
        if factory is None:
            continue
        mcp_app = factory()
        asgi_app = mcp_app.streamable_http_app()
        managers.append(mcp_app.session_manager)
        mounts.append(Mount(spec.mount_path, app=asgi_app))

    @contextlib.asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        async with contextlib.AsyncExitStack() as stack:
            for manager in managers:
                await stack.enter_async_context(manager.run())
            yield

    return Starlette(
        routes=mounts,
        lifespan=lifespan,
        middleware=[Middleware(McpSessionMiddleware)],
    )
