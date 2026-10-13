"""Manage the MCP HTTP subprocess from the voice process."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

_process: subprocess.Popen[bytes] | None = None


def mcp_http_base_url() -> str:
    host = os.getenv("MCP_HTTP_HOST", "127.0.0.1")
    port = os.getenv("MCP_HTTP_PORT", "8765")
    return f"http://{host}:{port}"


def start_mcp_http_server() -> None:
    global _process
    if _process is not None and _process.poll() is None:
        return
    if not os.getenv("AIANSWER_SERVER_URL") or not os.getenv("AIANSWER_INTERNAL_API_KEY"):
        logger.info("MCP HTTP server not started: internal API not configured")
        return
    root = Path(__file__).resolve().parents[1]
    python = sys.executable
    env = os.environ.copy()
    _process = subprocess.Popen(
        [python, "-m", "mcp_servers.run_http"],
        cwd=str(root),
        env=env,
    )
    logger.info("MCP HTTP server subprocess started pid=%s", _process.pid)


def stop_mcp_http_server() -> None:
    global _process
    if _process is None:
        return
    if _process.poll() is None:
        _process.terminate()
        try:
            _process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _process.kill()
    _process = None
