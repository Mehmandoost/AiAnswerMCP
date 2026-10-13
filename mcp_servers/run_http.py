"""Start MCP HTTP servers (separate process so SDK import stays isolated from the call loop)."""

from __future__ import annotations

import os


def main() -> None:
    import uvicorn

    from mcp_servers.http_app import create_starlette_app

    host = os.getenv("MCP_HTTP_HOST", "127.0.0.1")
    port = int(os.getenv("MCP_HTTP_PORT", "8765"))
    app = create_starlette_app()
    uvicorn.run(app, host=host, port=port, log_level=os.getenv("LOG_LEVEL", "info").lower())


if __name__ == "__main__":
    main()
