"""Pytest hooks shared across the suite."""

from __future__ import annotations

import sys
from unittest.mock import MagicMock


def _ensure_webrtcvad_stub() -> None:
    try:
        import webrtcvad  # noqa: F401
    except Exception:
        stub = MagicMock()
        stub.Vad.return_value = MagicMock()
        sys.modules["webrtcvad"] = stub


_ensure_webrtcvad_stub()
