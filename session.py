"""Per-call AudioSocket session handler."""

from __future__ import annotations

import logging
import queue
import socket
import threading
from typing import Optional

from audiosocket_protocol import (
    AudioSocketType,
    encode_error_message,
    encode_hangup_message,
    read_message,
)
from audio.downlink import CallerAudioSender
from redis_context import RedisContextStore
from transcription.mock import MockTranscriber

logger = logging.getLogger(__name__)


class CallSession:
    """Handles one AudioSocket TCP connection."""

    def __init__(
        self,
        conn: socket.socket,
        addr: tuple[str, int],
        context_store: RedisContextStore,
        greeting_path: str,
    ) -> None:
        self._conn = conn
        self._addr = addr
        self._context_store = context_store
        self._greeting_path = greeting_path
        self._call_uuid: Optional[bytes] = None
        self._context: Optional[dict[str, str]] = None
        self._audio_queue: queue.Queue[Optional[bytes]] = queue.Queue()
        self._stop = threading.Event()
        self._downlink: Optional[CallerAudioSender] = None

    def run(self) -> None:
        transcriber = MockTranscriber()
        worker: Optional[threading.Thread] = None
        try:
            self._handshake()
            if self._context is None or self._call_uuid is None:
                return

            self._downlink = CallerAudioSender(
                self._conn,
                self._call_uuid,
                self._context,
                self._stop,
            )

            transcriber.start(self._context)
            worker = threading.Thread(
                target=self._transcription_worker,
                args=(transcriber,),
                daemon=True,
            )
            worker.start()

            self._play_greeting()
            self._uplink_loop()
        finally:
            self._stop.set()
            self._audio_queue.put(None)
            if worker is not None:
                worker.join(timeout=2)
            transcriber.flush()
            if self._call_uuid is not None:
                try:
                    self._context_store.delete(self._call_uuid)
                except Exception as exc:
                    logger.warning("Failed to delete Redis context: %s", exc)
            try:
                self._conn.close()
            except OSError:
                pass

    def _handshake(self) -> None:
        message = read_message(self._conn)
        if message is None or message.msg_type != AudioSocketType.UUID:
            logger.warning("Invalid AudioSocket handshake from %s", self._addr)
            return
        if len(message.payload) != 16:
            logger.warning("Invalid UUID length from %s", self._addr)
            self._conn.sendall(encode_error_message())
            return

        self._call_uuid = message.payload
        self._context = self._context_store.get(self._call_uuid)
        if self._context is None:
            logger.warning(
                "No Redis context for uuid=%s from %s",
                self._call_uuid.hex(),
                self._addr,
            )
            self._conn.sendall(encode_error_message())
            return

        logger.info(
            "Call session started uuid=%s user_id=%s remote=%s",
            self._call_uuid.hex(),
            self._context.get("user_id", "-"),
            self._context.get("remote_user", "-"),
        )

    def _play_greeting(self) -> None:
        if self._downlink is None:
            return
        self._downlink.send_from_source("greeting", path=self._greeting_path)

    def _uplink_loop(self) -> None:
        self._conn.settimeout(0.1)
        while not self._stop.is_set():
            message = read_message(self._conn)
            if message is None:
                return
            if message.msg_type == AudioSocketType.HANGUP:
                return
            if message.msg_type == AudioSocketType.ERROR:
                return
            if message.msg_type == AudioSocketType.AUDIO_8K:
                self._audio_queue.put(message.payload)

    def _transcription_worker(self, transcriber: MockTranscriber) -> None:
        while True:
            try:
                pcm = self._audio_queue.get(timeout=0.2)
            except queue.Empty:
                if self._stop.is_set():
                    break
                continue
            if pcm is None:
                break
            transcriber.feed(pcm)

    def close(self) -> None:
        try:
            self._conn.sendall(encode_hangup_message())
        except OSError:
            pass
