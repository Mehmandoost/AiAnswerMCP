"""Per-call AudioSocket session handler."""

from __future__ import annotations

import logging
import socket
import threading
from typing import Optional

_UPLINK_LOG_INTERVAL = 100
_STT_READY_TIMEOUT_SECS = 15.0

from audiosocket_protocol import (
    AudioSocketType,
    encode_error_message,
    encode_hangup_message,
    read_message,
)
from audio.downlink import CallerAudioSender
from audio.record import (
    build_incoming_audio_path,
    pcm16_to_wav,
    record_incoming_dir_from_env,
    record_incoming_from_env,
    save_label_from_context,
    UPLINK_RATE,
)
from mcp.call_mcp import CallMcp
from mcp.factory import CallMcpFactory
from redis_context import RedisContextStore
from internal_api import fetch_voice_config

logger = logging.getLogger(__name__)


class CallSession:
    """Handles one AudioSocket TCP connection."""

    def __init__(
        self,
        conn: socket.socket,
        addr: tuple[str, int],
        context_store: RedisContextStore,
        greeting_path: str,
        mcp_factory: CallMcpFactory,
    ) -> None:
        self._conn = conn
        self._addr = addr
        self._context_store = context_store
        self._greeting_path = greeting_path
        self._mcp_factory = mcp_factory
        self._call_uuid: Optional[bytes] = None
        self._context: Optional[dict[str, str]] = None
        self._stop = threading.Event()
        self._downlink: Optional[CallerAudioSender] = None
        self._call_mcp: Optional[CallMcp] = None
        self._uplink_frame_count = 0
        self._uplink_byte_count = 0
        self._record_buffer: Optional[bytearray] = None

    def run(self) -> None:
        try:
            self._handshake()
            if self._context is None or self._call_uuid is None:
                return

            if record_incoming_from_env():
                self._run_record_only()
                return

            self._downlink = CallerAudioSender(
                self._conn,
                self._call_uuid,
                self._context,
                self._stop,
            )
            voice_config = None
            user_id = self._context.get("user_id", "").strip()
            if user_id:
                voice_config = fetch_voice_config(user_id)
            self._call_mcp = self._mcp_factory.create(
                self._downlink,
                self._stop,
                context_store=self._context_store,
                call_uuid=self._call_uuid,
                voice_config=voice_config,
            )
            logger.info(
                "Call session uuid=%s starting MCP pipeline",
                self._call_uuid.hex(),
            )
            self._call_mcp.start({**self._context, "call_uuid": self._call_uuid.hex()})
            if not self._call_mcp.wait_until_ready(timeout=_STT_READY_TIMEOUT_SECS):
                logger.error(
                    "Call session uuid=%s STT not ready; rejecting call",
                    self._call_uuid.hex(),
                )
                self._conn.sendall(encode_error_message())
                return

            self._call_mcp.enable_uplink()

            uplink_thread = threading.Thread(
                target=self._uplink_loop,
                name=f"uplink-{self._call_uuid.hex()}",
                daemon=True,
            )
            uplink_thread.start()
            logger.info(
                "Call session uuid=%s uplink reader started",
                self._call_uuid.hex(),
            )

            self._play_greeting()
            if self._call_mcp is not None:
                self._call_mcp.on_greeting_finished()
            logger.info(
                "Call session uuid=%s greeting finished, waiting for call end",
                self._call_uuid.hex(),
            )
            uplink_thread.join()
        finally:
            logger.info(
                "Call session uuid=%s ending uplink_frames=%s uplink_bytes=%s",
                self._call_uuid.hex() if self._call_uuid else "-",
                self._uplink_frame_count,
                self._uplink_byte_count,
            )
            self._stop.set()
            if self._call_mcp is not None:
                self._call_mcp.close()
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

    def _run_record_only(self) -> None:
        self._record_buffer = bytearray()
        logger.info(
            "Call session uuid=%s record-only mode (no downlink/MCP/STT/TTS/LLM)",
            self._call_uuid.hex(),
        )
        self._uplink_loop()
        self._persist_incoming_recording()

    def _persist_incoming_recording(self) -> None:
        if (
            self._record_buffer is None
            or not self._record_buffer
            or self._context is None
            or self._call_uuid is None
        ):
            return
        label = save_label_from_context(
            {**self._context, "call_uuid": self._call_uuid.hex()}
        )
        path = build_incoming_audio_path(record_incoming_dir_from_env(), label)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pcm16_to_wav(bytes(self._record_buffer), UPLINK_RATE))
        logger.info(
            "Call session uuid=%s saved incoming recording path=%s bytes=%s",
            self._call_uuid.hex(),
            path,
            len(self._record_buffer),
        )

    def _uplink_loop(self) -> None:
        self._conn.settimeout(0.1)
        while not self._stop.is_set():
            try:
                message = read_message(self._conn)
            except socket.timeout:
                continue
            except OSError as exc:
                logger.warning(
                    "Call session uuid=%s uplink read failed: %s",
                    self._call_uuid.hex() if self._call_uuid else "-",
                    exc,
                )
                return
            if message is None:
                logger.info(
                    "Call session uuid=%s uplink closed by peer",
                    self._call_uuid.hex() if self._call_uuid else "-",
                )
                return
            if message.msg_type == AudioSocketType.HANGUP:
                logger.info(
                    "Call session uuid=%s received hangup",
                    self._call_uuid.hex() if self._call_uuid else "-",
                )
                return
            if message.msg_type == AudioSocketType.ERROR:
                logger.warning(
                    "Call session uuid=%s received AudioSocket error payload=%r",
                    self._call_uuid.hex() if self._call_uuid else "-",
                    message.payload,
                )
                return
            if message.msg_type == AudioSocketType.DTMF:
                logger.info(
                    "Call session uuid=%s DTMF digit=%r",
                    self._call_uuid.hex() if self._call_uuid else "-",
                    message.payload,
                )
                continue
            if message.msg_type == AudioSocketType.AUDIO_8K:
                self._uplink_frame_count += 1
                self._uplink_byte_count += len(message.payload)
                if (
                    self._uplink_frame_count == 1
                    or self._uplink_frame_count % _UPLINK_LOG_INTERVAL == 0
                ):
                    logger.info(
                        "Call session uuid=%s uplink audio frames=%s bytes=%s "
                        "last_frame_bytes=%s",
                        self._call_uuid.hex() if self._call_uuid else "-",
                        self._uplink_frame_count,
                        self._uplink_byte_count,
                        len(message.payload),
                    )
                if self._record_buffer is not None:
                    self._record_buffer.extend(message.payload)
                elif self._call_mcp is not None:
                    self._call_mcp.feed_uplink(message.payload)
            elif message.msg_type != AudioSocketType.AUDIO_8K:
                logger.debug(
                    "Call session uuid=%s ignoring message type=0x%02x len=%s",
                    self._call_uuid.hex() if self._call_uuid else "-",
                    message.msg_type,
                    len(message.payload),
                )

    def close(self) -> None:
        try:
            self._conn.sendall(encode_hangup_message())
        except OSError:
            pass
