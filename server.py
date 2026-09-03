"""AudioSocket TCP server."""

from __future__ import annotations

import logging
import os
import socket
import threading
from typing import Optional

from audio.record import record_incoming_from_env
from mcp.factory import CallMcpFactory, factory_from_env
from redis_context import RedisContextStore
from session import CallSession

logger = logging.getLogger(__name__)


class AudioSocketServer:
    def __init__(
        self,
        host: str,
        port: int,
        context_store: RedisContextStore,
        greeting_path: str,
        mcp_factory: CallMcpFactory | None = None,
    ) -> None:
        self._host = host
        self._port = port
        self._context_store = context_store
        self._greeting_path = greeting_path
        self._mcp_factory = mcp_factory or factory_from_env()
        self._sock: Optional[socket.socket] = None
        self._stop = threading.Event()

    def serve_forever(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self._host, self._port))
        sock.listen(32)
        sock.settimeout(1.0)
        self._sock = sock
        record_only = record_incoming_from_env()
        logger.info(
            "AudioSocket server listening on %s:%s greeting=%s record_incoming=%s",
            self._host,
            self._port,
            self._greeting_path,
            record_only,
        )

        while not self._stop.is_set():
            try:
                conn, addr = sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            thread = threading.Thread(
                target=self._handle_connection,
                args=(conn, addr),
                daemon=True,
            )
            thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass

    def _handle_connection(self, conn: socket.socket, addr: tuple[str, int]) -> None:
        try:
            CallSession(
                conn,
                addr,
                self._context_store,
                self._greeting_path,
                self._mcp_factory,
            ).run()
        except Exception as exc:
            logger.exception("Call session error from %s: %s", addr, exc)
        finally:
            try:
                conn.close()
            except OSError:
                pass


def greeting_path_from_env() -> str:
    return os.getenv("GREETING_AUDIO_PATH", "/greeting/greeting.wav")
