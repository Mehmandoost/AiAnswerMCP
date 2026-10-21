"""Per-call STT → LLM → TTS orchestrator."""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from collections.abc import Iterator
from typing import TYPE_CHECKING

from audio.downlink import CallerAudioSender
from llm.base import ChatMessage, LlmClient
from llm.deepseek import DeepSeekClient
from llm.dsml_parse import dsml_tool_calls_from_content, is_dsml_markup
from llm.eager_stream import EagerTokenStream
from mcp.call_mode import AI, RECORD, TRANSCRIPT, normalize_call_mode
from mcp.system_prompt import PromptUpdate, SystemPrompt
from transcription.elevenlabs import _normalize_elevenlabs_language
from mcp.skill_tools import skill_event_messages
from mcp.tools import ToolRegistry, instruction_event_messages, resource_event_messages
from skills.loader import USE_SKILL_TOOL_NAME, CallSkillLoader

try:
    from mcp_servers.hub import CallMcpHub
except ImportError:  # pragma: no cover
    CallMcpHub = None  # type: ignore[misc, assignment]
from redis_context import is_valid_call_id, transcript_ttl_seconds
from transcription.base import Transcriber, TranscriberCallbacks
from tts.base import TtsSynthesizer

if TYPE_CHECKING:
    from redis_context import RedisContextStore

logger = logging.getLogger(__name__)

# ~30s of 8 kHz mono 16-bit PCM
_MAX_DEFERRED_PCM_BYTES = 8000 * 2 * 30
_PCM_QUEUE_POLL_SECS = 0.05
_PCM_SENTINEL = object()
_MAX_MCP_TOOL_ROUNDS = 3
_CALLER_HISTORY_POLL_SECS = 0.5
# Let STT hear caller audio before opening downlink playback (telephony echo).
_DOWNLINK_HEADSTART_SECS = 0.4


class CallMcp:
    """Wires one call's STT, LLM, and TTS with barge-in support."""

    def __init__(
        self,
        *,
        transcriber: Transcriber,
        llm: LlmClient,
        tts: TtsSynthesizer,
        downlink: CallerAudioSender,
        stop_event: threading.Event,
        system_prompt: str = "",
        inject_timing: str = "next_turn",
        thinking_filler_enabled: bool = False,
        thinking_filler_delay_ms: int = 2000,
        thinking_filler_immediate: bool = False,
        thinking_filler_text: str = "hmmm",
        tools: ToolRegistry | None = None,
        context_store: RedisContextStore | None = None,
        call_uuid: bytes | None = None,
    ) -> None:
        self._transcriber = transcriber
        self._llm = llm
        self._tts = tts
        self._downlink = downlink
        self._stop = stop_event
        self._prompt = SystemPrompt(system_prompt, context_store)
        self._inject_timing = (
            inject_timing if inject_timing in ("next_turn", "immediate") else "next_turn"
        )
        self._thinking_filler_enabled = thinking_filler_enabled
        self._thinking_filler_delay_ms = max(0, thinking_filler_delay_ms)
        self._thinking_filler_immediate = thinking_filler_immediate
        self._thinking_filler_text = thinking_filler_text.strip() or "hmmm"
        self._inject_event_seq = 0
        self._tools = tools or ToolRegistry()
        self._context_store = context_store
        self._call_uuid = call_uuid
        self._messages: list[ChatMessage] = []
        self._inject_notes: list[str] = []
        # user inject mode: generation_id -> count of notes snapshotted for that LLM call
        self._generation_user_inject_counts: dict[int, int] = {}
        # generation_id -> (user message index to insert after, synthetic tool messages)
        self._generation_user_inject_tool_messages: dict[
            int, tuple[int | None, list[ChatMessage]]
        ] = {}
        self._transcript: list[dict[str, str]] = []
        self._transcript_lock = threading.Lock()
        self._generation_lock = threading.Lock()
        self._generation_id = 0
        self._cancel = threading.Event()
        self._streaming_assistant_lock = threading.Lock()
        self._streaming_assistant_text = ""
        self._streaming_generation_id = 0
        self._committed_assistant_generations: set[int] = set()
        self._busy = False
        self._started = False
        self._accept_uplink = False
        self._accept_downlink = threading.Event()
        self._downlink_gate_thread: threading.Thread | None = None
        self._opening_generation_started = False
        self._result_call_id: str | None = None
        self._result_user_id: str | None = None
        self._result_ttl_seconds = 3600
        self._inject_stop = threading.Event()
        self._inject_thread: threading.Thread | None = None
        self._agenda_stop = threading.Event()
        self._agenda_thread: threading.Thread | None = None
        self._action_stop = threading.Event()
        self._action_thread: threading.Thread | None = None
        self._mode = AI
        self._mcp_hub: CallMcpHub | None = None
        self._caller_resource_messages: list[ChatMessage] = []
        self._caller_history_attached = False
        self._skills: CallSkillLoader | None = None
        self._opening_skill_messages: list[ChatMessage] = []
        self._opening_skill_persisted = False
        self._loaded_skill_slugs: set[str] = set()
        self._inject_skill_slugs: list[str] = []
        self._pending_agenda_skill: str | None = None

    def start(self, context: dict[str, str]) -> None:
        if self._started:
            return
        self._started = True
        self._accept_uplink = False
        self._accept_downlink.clear()
        sip_call_id = context.get("sip_call_id", "").strip()
        if is_valid_call_id(sip_call_id):
            self._result_call_id = sip_call_id
            self._result_user_id = context.get("user_id", "").strip() or None
            self._result_ttl_seconds = transcript_ttl_seconds(context)
        else:
            logger.warning(
                "CallMcp missing or invalid sip_call_id=%r; transcript will not publish",
                sip_call_id or None,
            )
        logger.info(
            "CallMcp starting user_id=%s remote=%s sip_call_id=%s "
            "transcriber=%s llm=%s tts=%s",
            context.get("user_id", "-"),
            context.get("remote_user", "-"),
            self._result_call_id or "-",
            type(self._transcriber).__name__,
            type(self._llm).__name__,
            type(self._tts).__name__,
        )
        if self._result_user_id and self._result_call_id:
            update = self._prompt.load(self._result_user_id, self._result_call_id)
            if update is not None:
                self._apply_language(update.language, context=context)
            self._start_mcp_hub()
            self._init_skills(update)
        if self._prompt.text:
            self._append_transcript("system", self._prompt.text)
        self._start_inject_listener()
        self._start_agenda_listener()
        self._start_action_listener()
        callbacks = TranscriberCallbacks(
            on_text=self._on_text,
            on_speech_start=self._on_speech_start,
        )
        self._transcriber.start(context, callbacks)
        self._tts.warm()
        self._warm_opening()

    def wait_until_ready(self, timeout: float = 15.0) -> bool:
        stt_ready = self._transcriber.wait_until_ready(timeout)
        tts_ready = self._tts.wait_until_ready(timeout)
        ready = stt_ready and tts_ready
        if ready:
            logger.info("CallMcp pipeline ready")
        else:
            logger.error(
                "CallMcp pipeline not ready within %.1fs stt=%s tts=%s",
                timeout,
                stt_ready,
                tts_ready,
            )
        return ready

    def enable_uplink(self) -> None:
        """Start forwarding caller audio to STT (safe during greeting playback)."""
        if not self._started or self._stop.is_set():
            return
        if self._accept_uplink:
            return
        self._accept_uplink = True
        logger.info("CallMcp uplink enabled")

    def on_greeting_finished(self) -> None:
        """Open downlink and opening turn after the greeting clip finishes."""
        if not self._started or self._stop.is_set():
            return
        self.enable_uplink()
        if self._messages:
            logger.info(
                "CallMcp skipping opening turn; caller already spoke turns=%s",
                len(self._messages),
            )
            self._cancel_generation()
            self._accept_downlink.set()
            return
        if self._mode == AI and not self._opening_generation_started:
            logger.info("CallMcp starting opening turn after greeting")
            self._start_generation(opening=True)
        self._schedule_downlink_gate()

    def feed_uplink(self, pcm: bytes) -> None:
        if not self._started:
            logger.warning("CallMcp feed_uplink ignored: pipeline not started")
            return
        if self._stop.is_set() or not self._accept_uplink or not pcm:
            return
        if self._mode == RECORD:
            return
        self._transcriber.feed(pcm)

    def close(self) -> None:
        logger.info("CallMcp closing")
        self._inject_stop.set()
        self._agenda_stop.set()
        self._action_stop.set()
        if self._inject_thread is not None:
            self._inject_thread.join(timeout=2.0)
        if self._agenda_thread is not None:
            self._agenda_thread.join(timeout=2.0)
        if self._action_thread is not None:
            self._action_thread.join(timeout=2.0)
        self._accept_downlink.set()
        self._cancel_generation()
        self._stop.set()
        self._transcriber.flush()
        self._transcriber.close()
        stt_usage = self._transcriber.usage()
        logger.info("CallMcp STT usage %s", stt_usage)
        self._tts.close()
        tts_usage = self._tts.usage()
        logger.info("CallMcp TTS usage %s", tts_usage)
        llm_usage = self._llm.usage()
        logger.info("CallMcp LLM usage %s", llm_usage)
        logger.info("CallMcp closed messages=%s", len(self._messages))
        self._publish_usage(
            {
                "usage": json.dumps(
                    {"stt": stt_usage, "tts": tts_usage, "llm": llm_usage}
                )
            }
        )

    @property
    def _system_prompt(self) -> str:
        return self._prompt.text

    def _apply_language(
        self,
        language: str | None,
        *,
        context: dict[str, str] | None = None,
    ) -> None:
        if not language or not str(language).strip():
            return
        code = str(language).strip().split("-", maxsplit=1)[0].lower()
        if not code:
            return
        if context is not None:
            context["language"] = code
        if hasattr(self._transcriber, "_language"):
            self._transcriber._language = code
        if hasattr(self._transcriber, "_language_code"):
            normalized = _normalize_elevenlabs_language(code)
            if normalized:
                self._transcriber._language_code = normalized
        if hasattr(self._tts, "_language_code"):
            self._tts._language_code = code

    def _start_agenda_listener(self) -> None:
        if self._context_store is None or self._result_call_id is None:
            return
        self._agenda_stop.clear()
        thread = threading.Thread(
            target=self._agenda_worker,
            name=f"call-mcp-agenda-{self._result_call_id}",
            daemon=True,
        )
        self._agenda_thread = thread
        thread.start()

    def _agenda_worker(self) -> None:
        if self._context_store is None or self._result_call_id is None:
            return
        try:
            self._prompt.start_listener(
                self._result_call_id,
                self._agenda_stop,
                self._on_prompt_update,
            )
        except Exception as exc:
            if not self._agenda_stop.is_set():
                logger.warning("CallMcp agenda listener failed: %s", exc)

    def _on_prompt_update(self, update: PromptUpdate) -> None:
        if self._stop.is_set():
            return
        self._apply_language(update.language)
        self._append_transcript("system", update.text)
        if self._mode != AI:
            return
        if update.agenda_skill:
            self._pending_agenda_skill = update.agenda_skill
        if self._busy:
            logger.info(
                "CallMcp agenda received while busy; updated system prompt for later turns"
            )
            return
        self._restart_chat_after_agenda()

    def _on_agenda_update(self, redis_agenda: str) -> None:
        """Apply a Redis agenda payload (used by tests and listener path)."""
        if self._stop.is_set():
            return
        update = self._prompt.apply_redis_agenda(redis_agenda)
        if update is None:
            logger.warning(
                "CallMcp agenda update ignored; caller context re-fetch failed"
            )
            return
        self._on_prompt_update(update)

    def _restart_chat_after_agenda(self) -> None:
        logger.info("CallMcp restarting chat after mid-call agenda update")
        self._cancel_generation()
        self._messages.clear()
        self._inject_notes.clear()
        self._inject_skill_slugs.clear()
        self._generation_user_inject_counts.clear()
        self._generation_user_inject_tool_messages.clear()
        self._opening_generation_started = False
        self._opening_skill_messages.clear()
        if self._pending_agenda_skill:
            self._prepare_opening_skill(self._pending_agenda_skill)
        if not self._accept_downlink.is_set():
            self._accept_downlink.set()
        self._start_generation(opening=True)

    def inject_system_context(self, text: str = "", skill: str | None = None) -> None:
        """Add a coach note and/or forced skill without interrupting."""
        text = text.strip()
        skill_slug = str(skill or "").strip().lower() or None
        if not text and not skill_slug:
            return
        if text:
            logger.info("CallMcp injecting operator note text=%r", text)
            self._append_transcript("you", text)
        if skill_slug:
            logger.info("CallMcp injecting skill slug=%r", skill_slug)
        if self._mode != AI:
            return
        if self._inject_timing == "immediate":
            self._deliver_inject_immediately(text, skill_slug=skill_slug)
        else:
            if text:
                self._inject_notes.append(text)
            if skill_slug:
                self._inject_skill_slugs.append(skill_slug)

    def _deliver_inject_immediately(
        self,
        text: str,
        *,
        skill_slug: str | None = None,
    ) -> None:
        if not self._started or self._stop.is_set():
            if text:
                self._inject_notes.append(text)
            if skill_slug:
                self._inject_skill_slugs.append(skill_slug)
            return
        self._inject_event_seq += 1
        if text:
            tool_msgs = instruction_event_messages([text], self._inject_event_seq)
            for tool_msg in tool_msgs:
                self._messages.append(dict(tool_msg))
        if skill_slug:
            self._apply_forced_skill(skill_slug, generation_id=self._inject_event_seq)
        logger.info("CallMcp immediate inject starting generation")
        self._start_generation(
            inject_immediate=True,
            defer_downlink=not self._accept_downlink.is_set(),
        )

    def _start_inject_listener(self) -> None:
        if self._context_store is None or self._result_call_id is None:
            return
        self._inject_stop.clear()
        thread = threading.Thread(
            target=self._inject_worker,
            name=f"call-mcp-inject-{self._result_call_id}",
            daemon=True,
        )
        self._inject_thread = thread
        thread.start()

    def _inject_worker(self) -> None:
        if self._context_store is None or self._result_call_id is None:
            return
        try:
            self._context_store.subscribe_inject(
                self._result_call_id,
                self._inject_stop,
                self._on_inject_message,
            )
        except Exception as exc:
            if not self._inject_stop.is_set():
                logger.warning("CallMcp inject listener failed: %s", exc)

    def _on_inject_message(self, payload: dict[str, str]) -> None:
        if self._stop.is_set():
            return
        user_id = str(payload.get("user_id") or "").strip()
        if self._result_user_id and user_id and user_id != self._result_user_id:
            logger.warning(
                "CallMcp ignoring inject for user_id=%s expected=%s",
                user_id,
                self._result_user_id,
            )
            return
        skill_raw = str(payload.get("skill") or "").strip()
        self.inject_system_context(
            str(payload.get("text") or ""),
            skill=skill_raw or None,
        )

    def _start_action_listener(self) -> None:
        if self._context_store is None or self._result_call_id is None:
            return
        self._action_stop.clear()
        thread = threading.Thread(
            target=self._action_worker,
            name=f"call-mcp-action-{self._result_call_id}",
            daemon=True,
        )
        self._action_thread = thread
        thread.start()

    def _action_worker(self) -> None:
        if self._context_store is None or self._result_call_id is None:
            return
        try:
            self._context_store.subscribe_action(
                self._result_call_id,
                self._action_stop,
                self._on_action_message,
            )
        except Exception as exc:
            if not self._action_stop.is_set():
                logger.warning("CallMcp action listener failed: %s", exc)

    def _on_action_message(self, payload: dict[str, str]) -> None:
        if self._stop.is_set():
            return
        user_id = str(payload.get("user_id") or "").strip()
        if self._result_user_id and user_id and user_id != self._result_user_id:
            logger.warning(
                "CallMcp ignoring action for user_id=%s expected=%s",
                user_id,
                self._result_user_id,
            )
            return
        self._apply_call_action(str(payload.get("action") or AI))

    def _apply_call_action(self, action: str) -> None:
        mode = normalize_call_mode(action)
        logger.info("CallMcp applying call action mode=%s", mode)
        self._mode = mode
        if mode in (RECORD, TRANSCRIPT):
            self._cancel_generation()
            self._downlink.interrupt_playback()
            with self._generation_lock:
                self._generation_id += 1
            self._opening_generation_started = True
        if mode == RECORD:
            self._accept_uplink = False
        elif mode in (AI, TRANSCRIPT):
            if self._started and not self._stop.is_set():
                self._accept_uplink = True
        if mode == AI and self._messages:
            self._opening_generation_started = True

    def _append_transcript(self, speaker: str, text: str) -> None:
        with self._transcript_lock:
            self._transcript.append({"speaker": speaker, "text": text})
            snapshot = list(self._transcript)
        self._publish_transcript(
            {"transcript": json.dumps(snapshot, ensure_ascii=False)}
        )

    def _publish_metadata(self, mapping: dict[str, str]) -> dict[str, str]:
        payload = dict(mapping)
        if self._result_user_id:
            payload.setdefault("user_id", self._result_user_id)
        payload.setdefault("sip_call_id", self._result_call_id or "")
        return payload

    def _publish_transcript(self, mapping: dict[str, str]) -> None:
        if self._context_store is None or self._result_call_id is None:
            return
        try:
            self._context_store.publish_transcript_update(
                self._result_call_id,
                self._publish_metadata(mapping),
                self._result_ttl_seconds,
            )
        except Exception as exc:
            logger.warning("CallMcp failed to publish transcript: %s", exc)

    def _publish_usage(self, mapping: dict[str, str]) -> None:
        if self._context_store is None or self._result_call_id is None:
            return
        try:
            self._context_store.publish_usage_update(
                self._result_call_id,
                self._publish_metadata(mapping),
                self._result_ttl_seconds,
            )
        except Exception as exc:
            logger.warning("CallMcp failed to publish usage: %s", exc)

    def _warm_opening(self) -> None:
        if self._mode != AI:
            return
        if self._opening_generation_started or self._messages:
            return
        self._opening_generation_started = True
        logger.info("CallMcp pre-warming opening turn")
        self._start_generation(
            opening=True,
            defer_downlink=True,
        )

    def _schedule_downlink_gate(self) -> None:
        if self._accept_downlink.is_set():
            return
        thread = threading.Thread(
            target=self._open_downlink_gate,
            name="call-mcp-downlink-gate",
            daemon=True,
        )
        self._downlink_gate_thread = thread
        thread.start()

    def _open_downlink_gate(self) -> None:
        if _DOWNLINK_HEADSTART_SECS > 0:
            deadline = time.monotonic() + _DOWNLINK_HEADSTART_SECS
            while time.monotonic() < deadline:
                if self._stop.is_set() or self._accept_downlink.is_set():
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(_PCM_QUEUE_POLL_SECS, remaining))
        if self._stop.is_set() or self._accept_downlink.is_set():
            return
        self._accept_downlink.set()
        logger.info("CallMcp downlink enabled after STT head start")

    def _on_speech_start(self) -> None:
        logger.info("CallMcp caller speech detected busy=%s", self._busy)
        if self._busy:
            self._cancel_generation(commit_partial=True)

    def _on_text(self, text: str, is_final: bool) -> None:
        text = text.strip()
        if not text:
            return
        if not is_final:
            logger.info("CallMcp transcript partial: %r", text)
            if self._busy:
                self._cancel_generation(commit_partial=True)
            return
        logger.info("CallMcp transcript final: %r", text)
        self._messages.append({"role": "user", "content": text})
        self._append_transcript("caller", text)
        if self._mode == AI:
            self._start_generation()

    def _start_generation(
        self,
        *,
        opening: bool = False,
        inject_immediate: bool = False,
        defer_downlink: bool = False,
    ) -> None:
        if self._mode != AI:
            return
        with self._generation_lock:
            self._cancel.set()
            self._downlink.interrupt_playback()
            prev_generation_id = self._generation_id
            self._generation_id += 1
            generation_id = self._generation_id
            # Abandoned generation never commits; drop its snapshot so notes stay pending.
            self._generation_user_inject_counts.pop(prev_generation_id, None)
            self._generation_user_inject_tool_messages.pop(prev_generation_id, None)
            self._cancel.clear()
            with self._streaming_assistant_lock:
                self._streaming_assistant_text = ""
                self._streaming_generation_id = generation_id
        if inject_immediate:
            label = "inject_immediate"
        elif opening:
            label = "opening"
        else:
            label = "reply"
        logger.info(
            "CallMcp starting generation id=%s kind=%s defer_downlink=%s",
            generation_id,
            label,
            defer_downlink,
        )
        thread = threading.Thread(
            target=self._generation_worker,
            args=(generation_id, opening, defer_downlink, inject_immediate),
            name=f"call-mcp-gen-{generation_id}",
            daemon=True,
        )
        thread.start()

    def _cancel_generation(self, *, commit_partial: bool = False) -> None:
        logger.info("CallMcp cancelling generation commit_partial=%s", commit_partial)
        self._cancel.set()
        self._downlink.interrupt_playback()
        if commit_partial:
            self._flush_interrupted_assistant()
        self._set_busy(False)

    def _update_streaming_assistant(self, generation_id: int, text: str) -> None:
        with self._streaming_assistant_lock:
            if generation_id != self._generation_id:
                return
            self._streaming_generation_id = generation_id
            self._streaming_assistant_text = text

    def _commit_assistant_turn(self, generation_id: int, text: str) -> bool:
        assistant_text = text.strip()
        if not assistant_text:
            return False
        with self._streaming_assistant_lock:
            if generation_id in self._committed_assistant_generations:
                return False
            self._committed_assistant_generations.add(generation_id)
        self._messages.append({"role": "assistant", "content": assistant_text})
        self._append_transcript("assistant", assistant_text)
        logger.info(
            "CallMcp committed assistant turn generation_id=%s text=%r",
            generation_id,
            assistant_text,
        )
        self._consume_user_inject_notes(generation_id)
        return True

    def _flush_interrupted_assistant(self) -> None:
        with self._streaming_assistant_lock:
            generation_id = self._streaming_generation_id
            text = self._streaming_assistant_text
        if generation_id != self._generation_id:
            return
        self._commit_assistant_turn(generation_id, text)

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._transcriber.set_assistant_busy(busy)

    def _generation_worker(
        self,
        generation_id: int,
        opening: bool = False,
        defer_downlink: bool = False,
        inject_immediate: bool = False,
    ) -> None:
        assistant_parts: list[str] = []
        try:
            if self._cancel.is_set() or self._generation_id != generation_id:
                logger.info(
                    "CallMcp generation id=%s skipped before LLM (cancelled or stale)",
                    generation_id,
                )
                return

            self._set_busy(True)
            messages = self._build_messages(
                opening=opening,
                generation_id=generation_id,
                inject_immediate=inject_immediate,
            )
            messages, speak_text = self._run_tool_rounds(
                messages, generation_id=generation_id
            )
            if speak_text:
                logger.info(
                    "CallMcp generation id=%s speaking tool-round reply len=%s",
                    generation_id,
                    len(speak_text),
                )
                completed = self._speak_fixed_text(
                    speak_text,
                    generation_id=generation_id,
                    defer_downlink=defer_downlink,
                )
                if completed and not self._cancel.is_set():
                    if opening:
                        self._persist_opening_skill_to_history()
                    self._commit_assistant_turn(generation_id, speak_text)
                return
            logger.info(
                "CallMcp generation id=%s calling LLM messages=%s",
                generation_id,
                len(messages),
            )
            token_stream = EagerTokenStream(self._llm, messages, self._cancel)
            if (
                self._thinking_filler_enabled
                and not opening
                and not self._cancel.is_set()
                and self._generation_id == generation_id
            ):
                self._run_thinking_filler_wait_and_play(
                    token_stream,
                    generation_id=generation_id,
                    defer_downlink=defer_downlink,
                )

            if self._cancel.is_set() or self._generation_id != generation_id:
                logger.info(
                    "CallMcp generation id=%s cancelled after thinking filler",
                    generation_id,
                )
                return

            token_count = 0

            def _tracked_tokens() -> Iterator[str]:
                nonlocal token_count
                for token in token_stream.tokens():
                    if self._cancel.is_set() or self._generation_id != generation_id:
                        break
                    token_count += 1
                    if token_count == 1:
                        logger.info(
                            "CallMcp generation id=%s LLM first token: %r",
                            generation_id,
                            token,
                        )
                    assistant_parts.append(token)
                    self._update_streaming_assistant(
                        generation_id, "".join(assistant_parts)
                    )
                    yield token

            logger.info("CallMcp generation id=%s starting TTS stream", generation_id)
            pcm_iter = self._tts.stream(_tracked_tokens(), self._cancel)

            if self._cancel.is_set() or self._generation_id != generation_id:
                logger.info(
                    "CallMcp generation id=%s cancelled before downlink "
                    "(tokens=%s)",
                    generation_id,
                    token_count,
                )
                return

            logger.info(
                "CallMcp generation id=%s sending TTS audio to caller tokens=%s",
                generation_id,
                token_count,
            )
            completed = self._send_pcm_to_downlink(
                pcm_iter,
                generation_id=generation_id,
                defer_downlink=defer_downlink,
            )

            assistant_text = "".join(assistant_parts).strip()
            if is_dsml_markup(assistant_text):
                logger.warning(
                    "CallMcp generation id=%s dropping DSML-only stream output",
                    generation_id,
                )
                recovered = self._recover_dsml_stream(
                    messages,
                    assistant_text,
                    generation_id=generation_id,
                    defer_downlink=defer_downlink,
                )
                if recovered:
                    return
                assistant_text = ""
            logger.info(
                "CallMcp generation id=%s finished completed=%s assistant_text=%r",
                generation_id,
                completed,
                assistant_text,
            )
            if (
                completed
                and assistant_text
                and not self._cancel.is_set()
                and self._generation_id == generation_id
            ):
                if opening:
                    self._persist_opening_skill_to_history()
                self._commit_assistant_turn(generation_id, assistant_text)
        except Exception as exc:
            logger.exception("CallMcp generation failed: %s", exc)
        finally:
            with self._generation_lock:
                if self._generation_id == generation_id:
                    self._set_busy(False)

    def _run_thinking_filler_wait_and_play(
        self,
        token_stream: EagerTokenStream,
        *,
        generation_id: int,
        defer_downlink: bool,
    ) -> None:
        if not self._thinking_filler_immediate:
            deadline = time.monotonic() + self._thinking_filler_delay_ms / 1000.0
            while time.monotonic() < deadline:
                if self._cancel.is_set() or self._generation_id != generation_id:
                    return
                if token_stream.first_token.is_set():
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                token_stream.first_token.wait(timeout=min(_PCM_QUEUE_POLL_SECS, remaining))

        if (
            self._cancel.is_set()
            or self._generation_id != generation_id
            or token_stream.first_token.is_set()
        ):
            return

        logger.info(
            "CallMcp generation id=%s playing thinking filler %s",
            generation_id,
            "immediately"
            if self._thinking_filler_immediate
            else f"after {self._thinking_filler_delay_ms} ms",
        )
        filler_cancel = threading.Event()

        def _watch_first_token() -> None:
            token_stream.first_token.wait()
            filler_cancel.set()
            self._downlink.interrupt_playback()

        watcher = threading.Thread(
            target=_watch_first_token,
            name=f"call-mcp-filler-watch-{generation_id}",
            daemon=True,
        )
        watcher.start()
        try:
            pcm_iter = self._tts.stream(
                iter([self._thinking_filler_text]),
                filler_cancel,
            )
            self._send_pcm_to_downlink(
                pcm_iter,
                generation_id=generation_id,
                defer_downlink=defer_downlink,
            )
        finally:
            filler_cancel.set()
            watcher.join(timeout=0.1)

    def _send_pcm_to_downlink(
        self,
        pcm_iter: Iterator[bytes],
        *,
        generation_id: int,
        defer_downlink: bool,
    ) -> bool:
        pcm_queue: queue.Queue[object] = queue.Queue()
        producer_error: list[BaseException] = []

        def _stale() -> bool:
            return (
                self._cancel.is_set() or self._generation_id != generation_id
            )

        def _producer() -> None:
            deferred_bytes = 0
            try:
                for chunk in pcm_iter:
                    if _stale():
                        break
                    if not chunk:
                        continue
                    if defer_downlink and not self._accept_downlink.is_set():
                        deferred_bytes += len(chunk)
                        if deferred_bytes > _MAX_DEFERRED_PCM_BYTES:
                            logger.warning(
                                "CallMcp deferred PCM exceeded %s bytes; "
                                "opening downlink early",
                                _MAX_DEFERRED_PCM_BYTES,
                            )
                            self._accept_downlink.set()
                    pcm_queue.put(chunk)
            except BaseException as exc:
                producer_error.append(exc)
            finally:
                pcm_queue.put(_PCM_SENTINEL)

        producer = threading.Thread(
            target=_producer,
            name="call-mcp-pcm-producer",
            daemon=True,
        )
        producer.start()

        if defer_downlink:
            while not self._accept_downlink.is_set():
                if _stale():
                    return False
                self._accept_downlink.wait(timeout=_PCM_QUEUE_POLL_SECS)

        if _stale():
            return False

        self._set_busy(True)
        return self._downlink.send_pcm_stream(
            self._playback_chunks(
                pcm_queue,
                producer,
                producer_error,
                generation_id=generation_id,
            ),
            sample_rate=8000,
            sample_width=2,
        )

    def _playback_chunks(
        self,
        pcm_queue: queue.Queue[object],
        producer: threading.Thread,
        producer_error: list[BaseException],
        *,
        generation_id: int,
    ) -> Iterator[bytes]:
        while True:
            if self._generation_id != generation_id or self._cancel.is_set():
                return
            if producer_error:
                raise producer_error[0]
            try:
                item = pcm_queue.get(timeout=_PCM_QUEUE_POLL_SECS)
            except queue.Empty:
                if not producer.is_alive():
                    break
                continue
            if item is _PCM_SENTINEL:
                break
            yield bytes(item)

    def _consume_user_inject_notes(self, generation_id: int) -> None:
        consume_count = self._generation_user_inject_counts.pop(generation_id, 0)
        pending = self._generation_user_inject_tool_messages.pop(generation_id, None)
        if pending is not None:
            insert_after_index, tool_messages = pending
            if (
                insert_after_index is not None
                and tool_messages
                and 0 <= insert_after_index < len(self._messages)
                and self._messages[insert_after_index].get("role") == "user"
            ):
                pos = insert_after_index + 1
                for offset, tool_msg in enumerate(tool_messages):
                    self._messages.insert(pos + offset, dict(tool_msg))
        if consume_count <= 0:
            return
        del self._inject_notes[:consume_count]
        logger.info(
            "CallMcp consumed %s user inject note(s) after generation_id=%s",
            consume_count,
            generation_id,
        )

    def _record_user_inject_snapshot(
        self,
        generation_id: int | None,
        notes: list[str],
        tool_messages: list[ChatMessage],
        *,
        user_message_index: int | None = None,
    ) -> None:
        if generation_id is None or not notes:
            return
        self._generation_user_inject_counts[generation_id] = len(notes)
        self._generation_user_inject_tool_messages[generation_id] = (
            user_message_index,
            list(tool_messages),
        )

    def _init_skills(self, update: PromptUpdate | None) -> None:
        if not self._result_user_id or not self._result_call_id:
            return
        self._skills = CallSkillLoader(self._result_user_id, self._result_call_id)
        self._skills.load_catalog()
        slug: str | None = None
        if update is not None and update.agenda_skill:
            slug = update.agenda_skill
        elif update is not None and update.resolved_skill:
            slug = update.resolved_skill
        if slug:
            self._prepare_opening_skill(slug)

    def _prepare_opening_skill(self, slug: str) -> None:
        if self._skills is None:
            return
        loaded = self._skills.load_skill(slug)
        if loaded is None:
            return
        self._opening_skill_messages = skill_event_messages(
            slug,
            loaded.body,
            0,
            skill_as_function=self._skills_as_functions(),
        )
        self._register_skill_loaded(slug)
        self._attach_skill_connections(loaded)

    def _apply_forced_skill(self, slug: str, generation_id: int) -> None:
        if self._skills is None:
            return
        loaded = self._skills.load_skill(slug)
        if loaded is None:
            return
        for msg in skill_event_messages(
            slug,
            loaded.body,
            generation_id,
            skill_as_function=self._skills_as_functions(),
        ):
            self._messages.append(dict(msg))
        self._register_skill_loaded(slug)
        self._attach_skill_connections(loaded)

    def _attach_skill_connections(self, loaded) -> None:
        if self._mcp_hub is None or self._skills is None:
            return
        for conn_slug in loaded.connections:
            tools = self._skills.fetch_connection_tools(conn_slug)
            if tools:
                self._mcp_hub.attach_connection_tools(tools)

    def _skills_as_functions(self) -> bool:
        return bool(getattr(self._llm, "exposes_skills_as_functions", False))

    def _register_skill_loaded(self, slug: str) -> None:
        normalized = str(slug or "").strip().lower()
        if normalized:
            self._loaded_skill_slugs.add(normalized)

    def _persist_opening_skill_to_history(self) -> None:
        if self._opening_skill_persisted or not self._opening_skill_messages:
            return
        for msg in self._opening_skill_messages:
            self._messages.append(self._copy_chat_message(msg))
        self._opening_skill_persisted = True

    def _hub_tool_specs(self) -> list[dict]:
        if self._mcp_hub is None:
            return []
        base = self._mcp_hub.openai_tools(
            include_caller_history=not self._caller_resource_messages
        )
        if self._skills and self._skills.has_catalog:
            if self._skills_as_functions():
                reserved = {
                    str(t["function"]["name"])
                    for t in base
                    if isinstance(t, dict)
                    and isinstance(t.get("function"), dict)
                    and t["function"].get("name")
                }
                pending = [
                    row
                    for row in self._skills.catalog
                    if row["name"] not in self._loaded_skill_slugs
                ]
                return list(base) + DeepSeekClient.skill_function_tools(
                    pending,
                    reserved_names=reserved,
                )
            return list(base) + [self._skills.use_skill_tool_spec()]
        return base

    def _skill_call_slug(self, name: str, args: dict) -> str | None:
        if self._skills is None:
            return None
        if name == USE_SKILL_TOOL_NAME and not self._skills_as_functions():
            slug = str(args.get("name") or "").strip().lower()
            return slug or None
        if self._skills_as_functions() and name in self._skills.skill_slugs():
            return name.strip().lower()
        return None

    def _start_mcp_hub(self) -> None:
        if CallMcpHub is None or self._mcp_hub is not None:
            return
        from internal_api import internal_api_key_from_env, server_url_from_env

        if not server_url_from_env() or not internal_api_key_from_env():
            return
        if not self._result_user_id or not self._result_call_id:
            return
        self._mcp_hub = CallMcpHub(self._result_user_id, self._result_call_id)
        threading.Thread(
            target=self._wait_for_caller_history,
            name="call-mcp-caller-history",
            daemon=True,
        ).start()

    def _wait_for_caller_history(self) -> None:
        if self._mcp_hub is None:
            return
        while not self._stop.is_set() and not self._caller_history_attached:
            reads = self._mcp_hub.attached_resources()
            if reads:
                self._caller_resource_messages = resource_event_messages(reads)
                self._caller_history_attached = True
                logger.info("CallMcp attached caller history resources")
                return
            time.sleep(_CALLER_HISTORY_POLL_SECS)

    def _speak_fixed_text(
        self,
        text: str,
        *,
        generation_id: int,
        defer_downlink: bool,
    ) -> bool:
        if self._cancel.is_set() or self._generation_id != generation_id:
            return False
        self._update_streaming_assistant(generation_id, text)

        def _once() -> Iterator[str]:
            yield text

        pcm_iter = self._tts.stream(_once(), self._cancel)
        return self._send_pcm_to_downlink(
            pcm_iter,
            generation_id=generation_id,
            defer_downlink=defer_downlink,
        )

    def _recover_dsml_stream(
        self,
        messages: list[ChatMessage],
        dsml_text: str,
        *,
        generation_id: int,
        defer_downlink: bool,
    ) -> bool:
        if self._mcp_hub is None:
            return False
        calls = dsml_tool_calls_from_content(dsml_text)
        if not calls:
            return False
        working = list(messages)
        assistant_msg: ChatMessage = {
            "role": "assistant",
            "content": None,
            "tool_calls": calls,
        }
        working.append(assistant_msg)
        self._messages.append(dict(assistant_msg))
        working = self._resolve_tool_calls(working, calls, generation_id=generation_id)
        working, speak_text = self._run_tool_rounds(
            working, generation_id=generation_id
        )
        if not speak_text:
            return False
        completed = self._speak_fixed_text(
            speak_text,
            generation_id=generation_id,
            defer_downlink=defer_downlink,
        )
        if completed:
            self._commit_assistant_turn(generation_id, speak_text)
        return completed

    def _resolve_tool_calls(
        self,
        working: list[ChatMessage],
        tool_calls: list,
        *,
        generation_id: int,
    ) -> list[ChatMessage]:
        if self._mcp_hub is None:
            return working

        for tool_call in tool_calls:
            if self._cancel.is_set() or self._generation_id != generation_id:
                return working
            fn = tool_call["function"]
            name = fn["name"]
            raw_args = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if raw_args else {}
            except json.JSONDecodeError:
                args = {}
            if not isinstance(args, dict):
                args = {}
            skill_slug = self._skill_call_slug(name, args)
            if skill_slug is not None and self._skills is not None:
                if skill_slug in self._loaded_skill_slugs:
                    result = json.dumps(
                        {
                            "status": "already_loaded",
                            "hint": (
                                "Skill instructions are already in the conversation; "
                                "follow them and use any attached tools."
                            ),
                        }
                    )
                else:
                    loaded = self._skills.load_skill(skill_slug)
                    if loaded is None:
                        result = json.dumps(
                            {"error": "skill_not_found", "name": skill_slug}
                        )
                    else:
                        self._register_skill_loaded(skill_slug)
                        self._attach_skill_connections(loaded)
                        result = loaded.body
            else:
                result = self._mcp_hub.call_tool(name, args)
            tool_msg: ChatMessage = {
                "role": "tool",
                "tool_call_id": tool_call["id"],
                "content": result,
            }
            working.append(tool_msg)
            self._messages.append(dict(tool_msg))
        return working

    def _run_tool_rounds(
        self,
        messages: list[ChatMessage],
        *,
        generation_id: int,
    ) -> tuple[list[ChatMessage], str | None]:
        if self._mcp_hub is None:
            return messages, None
        tools = self._hub_tool_specs()
        if not tools:
            return messages, None

        working = list(messages)
        for _round in range(_MAX_MCP_TOOL_ROUNDS):
            if self._cancel.is_set() or self._generation_id != generation_id:
                return working, None
            turn = self._llm.complete_turn(working, self._cancel, tools=tools)
            if not turn.has_tool_calls:
                spoken = (turn.content or "").strip()
                if spoken and not is_dsml_markup(spoken):
                    assistant_msg: ChatMessage = {
                        "role": "assistant",
                        "content": spoken,
                    }
                    working.append(assistant_msg)
                    return working, spoken
                return working, None
            assistant_msg: ChatMessage = {
                "role": "assistant",
                "content": turn.content or None,
                "tool_calls": turn.tool_calls,
            }
            working.append(assistant_msg)
            self._messages.append(dict(assistant_msg))
            working = self._resolve_tool_calls(
                working,
                turn.tool_calls,
                generation_id=generation_id,
            )
            tools = self._hub_tool_specs()

        return working, None

    def _copy_chat_message(self, msg: ChatMessage) -> ChatMessage:
        copied: ChatMessage = {"role": msg["role"]}
        if "content" in msg:
            copied["content"] = msg.get("content")
        if "tool_calls" in msg:
            copied["tool_calls"] = [
                {
                    "id": tc["id"],
                    "type": tc["type"],
                    "function": {
                        "name": tc["function"]["name"],
                        "arguments": tc["function"]["arguments"],
                    },
                }
                for tc in msg["tool_calls"]
            ]
        if "tool_call_id" in msg:
            copied["tool_call_id"] = msg["tool_call_id"]
        if "name" in msg:
            copied["name"] = msg["name"]
        return copied

    def _build_messages(
        self,
        *,
        opening: bool = False,
        generation_id: int | None = None,
        inject_immediate: bool = False,
    ) -> list[ChatMessage]:
        messages: list[ChatMessage] = []
        notes = [note for note in self._inject_notes if note]

        system_text = self._prompt.text
        resource_messages = list(self._caller_resource_messages)
        if resource_messages:
            from mcp_servers.caller_history_descriptions import (
                CALLER_RESOURCES_SYSTEM_NOTE,
            )

            note = CALLER_RESOURCES_SYSTEM_NOTE
            system_text = f"{system_text}\n\n{note}".strip() if system_text else note
        if self._skills and self._skills.has_catalog:
            catalog_note = self._skills.catalog_note(
                skills_as_functions=self._skills_as_functions(),
                loaded_slugs=frozenset(self._loaded_skill_slugs),
            )
            if catalog_note:
                system_text = (
                    f"{system_text}\n\n{catalog_note}".strip()
                    if system_text
                    else catalog_note
                )
        if system_text:
            messages.append({"role": "system", "content": system_text})
        for resource_msg in resource_messages:
            messages.append(self._copy_chat_message(resource_msg))

        if inject_immediate:
            for msg in self._messages:
                messages.append(self._copy_chat_message(msg))
            return messages

        if opening:
            messages.append({"role": "user", "content": ""})
            for skill_msg in self._opening_skill_messages:
                messages.append(self._copy_chat_message(skill_msg))
            if notes:
                event_msgs = instruction_event_messages(notes, generation_id)
                messages.extend(event_msgs)
                self._record_user_inject_snapshot(
                    generation_id,
                    notes,
                    event_msgs,
                )
            return messages

        last_index = len(self._messages) - 1
        for index, msg in enumerate(self._messages):
            messages.append(self._copy_chat_message(msg))
            role = msg.get("role", "")
            if role == "user" and index == last_index:
                if notes:
                    event_msgs = instruction_event_messages(notes, generation_id)
                    messages.extend(event_msgs)
                    self._record_user_inject_snapshot(
                        generation_id,
                        notes,
                        event_msgs,
                        user_message_index=index,
                    )
                skill_slugs = list(self._inject_skill_slugs)
                if skill_slugs:
                    self._inject_skill_slugs.clear()
                    for slug in skill_slugs:
                        if self._skills is None:
                            continue
                        loaded = self._skills.load_skill(slug)
                        if loaded is None:
                            continue
                        self._register_skill_loaded(slug)
                        self._attach_skill_connections(loaded)
                        event_msgs = skill_event_messages(
                            slug,
                            loaded.body,
                            generation_id,
                            skill_as_function=self._skills_as_functions(),
                        )
                        messages.extend(event_msgs)
        return messages
