# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""L4-Application: Single-queue full-duplex voice session actor.

Orchestrates:
- `AdaptiveRoomFloor` + `PartitionedFdafEchoCanceller` (TF-2)
- `PauseOverlapTurnMachine` (TF-3: 120 ms early decode, 260/340/520/1280 ms endpointing)
- Speculative `controller.prewarm_current_screen()` on `SPEECH_STARTED`
- Mid-TTS barge-in via `strip_tts_self_echo` + instant TTS epoch bump (< 20 ms) + stop-word cancel
- Spoken Challenge Security (`22..=99`, TTS digit lock, self-echo rejection, hint `21`/`35` rejection)

Zero direct Gtk, gi, or Xlib imports.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import queue
import re
import struct
import threading
import time
from typing import Any, Callable, Protocol

from .audio_dsp import (
    AdaptiveRoomFloor,
    PCM_SAMPLE_RATE,
    PartitionedFdafEchoCanceller,
    compute_rms,
    detect_stop_word,
    is_only_hiss,
    is_voiced_pitch,
    pcm16_to_floats,
    strip_tts_self_echo,
)
from .models import ApprovalChallenge, SafetyState
from .turn_detector import PauseOverlapTurnMachine, TurnEventKind

SPOKEN_CHALLENGE_MIN: int = 22
SPOKEN_CHALLENGE_MAX: int = 99
FORBIDDEN_HINT_NUMBERS: frozenset[int] = frozenset({21, 35})

_SPOKEN_APPROVE_RE = re.compile(r"(?:승인|허용|allow)\s*([0-9]{2})\b", re.IGNORECASE)


class DuplexControllerPort(Protocol):
    safety_state: SafetyState
    pending_challenge: ApprovalChallenge | None
    def prewarm_current_screen(self) -> Any: ...
    def submit_goal(
        self,
        goal: str,
        solace_window_bounds: tuple[int, int, int, int] | None = None,
        *,
        source: str = "text",
    ) -> Any: ...
    def trigger_estop(self, reason: str = "voice_barge_in") -> None: ...
    def approve_spoken_challenge(self, code: int, transcript: str) -> Any: ...


def extract_spoken_approval_code(transcript: str) -> int | None:
    """Extract spoken approval code (`22..=99`, rejecting hint numbers `21` and `35`)."""
    m = _SPOKEN_APPROVE_RE.search(transcript.strip())
    if not m:
        return None
    code = int(m.group(1))
    if code in FORBIDDEN_HINT_NUMBERS or (code % 10 == 0):
        return None
    if not (SPOKEN_CHALLENGE_MIN <= code <= SPOKEN_CHALLENGE_MAX):
        return None
    return code


def sanitize_tts_for_spoken_challenge(text: str, active_challenge_code: int | None) -> str:
    """Prevent TTS from ever vocalizing the active spoken challenge digits."""
    if active_challenge_code is None:
        return text
    code_str = str(int(active_challenge_code))
    if code_str not in text:
        return text
    return text.replace(code_str, "화면에 표시된 번호")


@dataclass
class DuplexEventRecord:
    kind: str
    detail: str = ""
    code: int | None = None


@dataclass
class DuplexAudioItem:
    mic_pcm16: bytes
    ref_pcm16: bytes | None = None


class DuplexVoiceSession:
    """Single-queue event actor for full-duplex hands-free voice control."""

    def __init__(
        self,
        controller: DuplexControllerPort,
        *,
        stt_fn: Callable[[bytes], str],
        tts_speak_fn: Callable[[str, int], bool] | None = None,
        tts_stop_fn: Callable[[], None] | None = None,
        on_partial_transcript: Callable[[str], None] | None = None,
        aec: PartitionedFdafEchoCanceller | None = None,
        room_floor: AdaptiveRoomFloor | None = None,
        turn_machine: PauseOverlapTurnMachine | None = None,
        block_samples: int = 320,
    ) -> None:
        self._controller = controller
        self._stt_fn = stt_fn
        self._tts_speak_fn = tts_speak_fn
        self._tts_stop_fn = tts_stop_fn
        self._on_partial = on_partial_transcript
        self.aec = aec if aec is not None else PartitionedFdafEchoCanceller(block_size=256, partitions=25, step=0.5)
        self.room_floor = room_floor if room_floor is not None else AdaptiveRoomFloor()
        self.turn_machine = turn_machine if turn_machine is not None else PauseOverlapTurnMachine(block_ms=20)
        self._block_samples = max(64, int(block_samples))

        self._queue: queue.Queue[DuplexAudioItem | None] = queue.Queue(maxsize=256)
        self._thread: threading.Thread | None = None
        self._running = threading.Event()
        self._lock = threading.Lock()
        self._tts_epoch: int = 0
        self._tts_active: bool = False
        self._active_tts_text: str = ""
        self._utterance_pcm = bytearray()
        self._early_text: str = ""
        self.events: list[DuplexEventRecord] = []
        self.prewarm_count: int = 0
        self.barge_in_count: int = 0
        self.dispatched_goals: list[str] = []
        self.rejected_echo_count: int = 0

    @property
    def is_running(self) -> bool:
        return self._running.is_set()

    @property
    def tts_epoch(self) -> int:
        with self._lock:
            return self._tts_epoch

    @property
    def tts_active(self) -> bool:
        with self._lock:
            return self._tts_active

    @property
    def active_tts_text(self) -> str:
        with self._lock:
            return self._active_tts_text if self._tts_active else ""

    def start(self) -> None:
        if self._running.is_set():
            return
        self._running.set()
        self._thread = threading.Thread(target=self._actor_loop, name="solace-duplex-actor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if not self._running.is_set():
            return
        self._running.clear()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        self.bump_tts_epoch()

    def enqueue_audio(self, mic_pcm16: bytes, ref_pcm16: bytes | None = None) -> bool:
        try:
            self._queue.put_nowait(DuplexAudioItem(mic_pcm16=mic_pcm16, ref_pcm16=ref_pcm16))
            return True
        except queue.Full:
            return False

    def _actor_loop(self) -> None:
        while self._running.is_set():
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                break
            self.process_frame_sync(item.mic_pcm16, item.ref_pcm16)

    def bump_tts_epoch(self) -> int:
        with self._lock:
            self._tts_epoch += 1
            ep = self._tts_epoch
            self._tts_active = False
            self._active_tts_text = ""
        if self._tts_stop_fn is not None:
            self._tts_stop_fn()
        return ep

    def begin_tts(self, text: str) -> tuple[bool, str]:
        """Speak text with spoken-challenge digit lock; returns `(accepted, spoken_text)`."""
        ch = self._controller.pending_challenge
        code = ch.spoken_challenge_code if (ch is not None and self._controller.safety_state is SafetyState.AWAITING_APPROVAL) else None
        safe_text = sanitize_tts_for_spoken_challenge(text.strip(), code)
        if not safe_text:
            return (False, "")
        with self._lock:
            self._tts_active = True
            self._active_tts_text = safe_text
            ep = self._tts_epoch
        self.events.append(DuplexEventRecord("tts_started", safe_text, code=code))
        if self._tts_speak_fn is not None:
            self._tts_speak_fn(safe_text, ep)
        return (True, safe_text)

    def end_tts(self) -> None:
        with self._lock:
            self._tts_active = False
            self._last_tts_ended_mono = time.monotonic()
            self._last_tts_text = self._active_tts_text
            self._active_tts_text = ""

    def _is_within_echo_tail(self, max_tail_sec: float = 0.45) -> bool:
        last_end = getattr(self, "_last_tts_ended_mono", 0.0)
        return last_end > 0.0 and (time.monotonic() - last_end) <= max_tail_sec

    def _apply_aec(self, mic_pcm16: bytes, ref_pcm16: bytes | None) -> tuple[list[float], bytes]:
        mic_f = pcm16_to_floats(mic_pcm16)
        if ref_pcm16 is None or not self.tts_active:
            return (mic_f, mic_pcm16)
        ref_f = pcm16_to_floats(ref_pcm16)
        b = self.aec.block_size
        if len(mic_f) == b and len(ref_f) == b:
            cleaned = self.aec.process_block(mic_f, ref_f)
        elif len(mic_f) >= b and len(ref_f) >= b:
            cleaned = list(mic_f)
            for off in range(0, min(len(mic_f), len(ref_f)) - b + 1, b):
                cleaned[off : off + b] = self.aec.process_block(mic_f[off : off + b], ref_f[off : off + b])
        else:
            cleaned = mic_f
        pcm_out = struct.pack(f"<{len(cleaned)}h", *[max(-32768, min(32767, int(v * 32767.0))) for v in cleaned])
        return (cleaned, pcm_out)

    def _is_frame_voiced(self, cleaned_f: list[float], cleaned_pcm: bytes) -> bool:
        rms = compute_rms(cleaned_f)
        voiced = (
            self.room_floor.is_above_floor(rms)
            and (not is_only_hiss(cleaned_f, sample_rate=PCM_SAMPLE_RATE))
            and is_voiced_pitch(cleaned_pcm, sample_rate=PCM_SAMPLE_RATE)
        )
        if not voiced:
            self.room_floor.update(rms)
        return voiced

    def process_frame_sync(self, mic_pcm16: bytes, ref_pcm16: bytes | None = None) -> list[DuplexEventRecord]:
        """Synchronously process one 20 ms audio frame through the full-duplex pipeline."""
        emitted: list[DuplexEventRecord] = []
        cleaned_f, cleaned_pcm = self._apply_aec(mic_pcm16, ref_pcm16)
        voiced = self._is_frame_voiced(cleaned_f, cleaned_pcm)
        if voiced or self.turn_machine.in_speech:
            self._utterance_pcm.extend(cleaned_pcm)

        step = self.turn_machine.step(voiced)
        if step.kind is TurnEventKind.SPEECH_STARTED:
            self._early_text = ""
            self.prewarm_count += 1
            self._controller.prewarm_current_screen()
            rec = DuplexEventRecord("speech_started")
            self.events.append(rec)
            emitted.append(rec)
        elif step.kind is TurnEventKind.EARLY_DECODE:
            raw_text = (self._stt_fn(bytes(self._utterance_pcm)) or "").strip()
            cleaned_text, aborted = self._filter_barge_in_and_echo(raw_text, emitted)
            if aborted:
                self._utterance_pcm.clear()
                self.turn_machine.reset()
                return emitted
            self._early_text = cleaned_text
            if cleaned_text:
                wait_ms = self.turn_machine.update_partial_transcript(cleaned_text)
                if self._on_partial is not None:
                    self._on_partial(cleaned_text)
                rec = DuplexEventRecord("early_decode", f"{cleaned_text} (wait={wait_ms}ms)")
                self.events.append(rec)
                emitted.append(rec)
        elif step.kind is TurnEventKind.SPEECH_END:
            final_raw = (self._stt_fn(bytes(self._utterance_pcm)) or self._early_text).strip()
            self._utterance_pcm.clear()
            self._early_text = ""
            cleaned_text, aborted = self._filter_barge_in_and_echo(final_raw, emitted)
            if aborted or not cleaned_text:
                return emitted
            if self._on_partial is not None:
                self._on_partial(cleaned_text)
            if self._handle_spoken_challenge_if_awaiting(cleaned_text, emitted):
                return emitted
            self.dispatched_goals.append(cleaned_text)
            rec = DuplexEventRecord("goal_dispatched", cleaned_text)
            self.events.append(rec)
            emitted.append(rec)
            self._controller.submit_goal(cleaned_text, source="voice")
        return emitted

    def _filter_barge_in_and_echo(self, heard_text: str, emitted: list[DuplexEventRecord]) -> tuple[str, bool]:
        if not heard_text:
            return ("", False)
        # Never strip spoken approval phrases containing valid challenge digits (digits are scrubbed from TTS).
        if (
            self._controller.safety_state is SafetyState.AWAITING_APPROVAL
            and extract_spoken_approval_code(heard_text) is not None
        ):
            return (heard_text, False)
        live_tts = self.active_tts_text
        if live_tts:
            stripped = strip_tts_self_echo(heard_text, live_tts, share_threshold=0.60)
            if stripped.is_self_echo:
                self.rejected_echo_count += 1
                rec = DuplexEventRecord("self_echo_rejected", heard_text)
                self.events.append(rec)
                emitted.append(rec)
                return ("", True)
            # Genuine user barge-in during TTS -> bump epoch immediately (< 20 ms)
            self.barge_in_count += 1
            self.bump_tts_epoch()
            b_rec = DuplexEventRecord("barge_in", stripped.cleaned_text)
            self.events.append(b_rec)
            emitted.append(b_rec)
            if stripped.stop_word_detected:
                self._controller.trigger_estop(reason=f"voice_stop:{stripped.matched_stop_word}")
                s_rec = DuplexEventRecord("stop_word_cancel", stripped.matched_stop_word or "")
                self.events.append(s_rec)
                emitted.append(s_rec)
                return ("", True)
            return (stripped.cleaned_text, False)

        if self._is_within_echo_tail():
            tail_tts = getattr(self, "_last_tts_text", "")
            if tail_tts:
                stripped = strip_tts_self_echo(heard_text, tail_tts, share_threshold=0.60)
                if stripped.is_self_echo:
                    self.rejected_echo_count += 1
                    rec = DuplexEventRecord("self_echo_rejected", heard_text)
                    self.events.append(rec)
                    emitted.append(rec)
                    return ("", True)

        sw = detect_stop_word(heard_text)
        if sw is not None and self._controller.safety_state is not SafetyState.AWAITING_APPROVAL:
            self._controller.trigger_estop(reason=f"voice_stop:{sw}")
            s_rec = DuplexEventRecord("stop_word_cancel", sw)
            self.events.append(s_rec)
            emitted.append(s_rec)
            return ("", True)
        return (heard_text, False)

    def _handle_spoken_challenge_if_awaiting(self, transcript: str, emitted: list[DuplexEventRecord]) -> bool:
        ch = self._controller.pending_challenge
        if self._controller.safety_state is not SafetyState.AWAITING_APPROVAL or ch is None or ch.spoken_challenge_code is None:
            return False
        code = extract_spoken_approval_code(transcript)
        if code is None:
            rec = DuplexEventRecord("spoken_challenge_rejected", transcript)
            self.events.append(rec)
            emitted.append(rec)
            return True
        if code != ch.spoken_challenge_code:
            rec = DuplexEventRecord("spoken_challenge_mismatch", transcript, code=code)
            self.events.append(rec)
            emitted.append(rec)
            return True
        self._controller.approve_spoken_challenge(code, transcript)
        rec = DuplexEventRecord("spoken_challenge_approved", transcript, code=code)
        self.events.append(rec)
        emitted.append(rec)
        return True
