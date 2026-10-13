"""Load the official MCP SDK without shadowing the local ``mcp`` call-loop package."""

from __future__ import annotations

import importlib
import site
import sys
import sysconfig
from pathlib import Path
from typing import Any

_fastmcp_cls: type[Any] | None = None


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _site_packages() -> Path:
    """Site-packages for the running interpreter (never the repo ``.venv`` tree)."""
    purelib = sysconfig.get_path("purelib")
    if purelib:
        path = Path(purelib).resolve()
        if path.is_dir():
            return path
    for entry in site.getsitepackages():
        if entry:
            path = Path(entry).resolve()
            if path.is_dir():
                return path
    raise RuntimeError("Could not locate site-packages for the MCP SDK")


def get_fastmcp_class() -> type[Any]:
    """Return ``FastMCP`` from the installed ``mcp`` package (not ``./mcp``)."""
    global _fastmcp_cls
    if _fastmcp_cls is not None:
        return _fastmcp_cls

    root = _repo_root()
    sp = str(_site_packages())
    mcp_keys = [k for k in sys.modules if k == "mcp" or k.startswith("mcp.")]
    saved_modules = {k: sys.modules.pop(k) for k in mcp_keys}
    old_path = sys.path[:]
    sys.path = [sp] + [
        p for p in old_path if p and Path(p).resolve() != root.resolve()
    ]
    try:
        mod = importlib.import_module("mcp.server.fastmcp")
        _fastmcp_cls = mod.FastMCP
    finally:
        sys.path = old_path
        sys.modules.update(saved_modules)

    return _fastmcp_cls
