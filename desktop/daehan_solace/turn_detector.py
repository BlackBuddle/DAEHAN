# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""L4-Core: Hazard-rate KO/EN adaptive turn endpointing (TF-3) and online ScreenPrewarmGate.

Zero OS, UI, HTTP, mmap, socket, ctypes, or subprocess imports.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

BLOCK_MS: int = 20
EARLY_DECODE_MS: int = 120
EARLY_DECODE_BLOCKS: int = 6
INSTANT_ENDPOINT_MS: int = 260
TERMINAL_ENDPOINT_MS: int = 340
NEUTRAL_ENDPOINT_MS: int = 520
EXTENDED_ENDPOINT_MS: int = 1_280

TRAILING_TOKENS: tuple[str, ...] = (
    "그리고", "근데", "그래서", "또는", "음", "어", "저기", "그",
    "and", "or", "but", "so", "then", "um", "uh", "er", ",", "...",
)
TERMINAL_KO_SUFFIXES: tuple[str, ...] = (
    "다", "요", "해", "줘", "야", "까", "줘요", "하세요", "열어", "눌러", "내려", "올려",
)
CONNECTIVE_KO_SUFFIXES: tuple[str, ...] = ("고", "서", "면", "는데", "니까", "지만")
INSTANT_COMMANDS: frozenset[str] = frozenset({
    "아래로 스크롤", "위로 스크롤", "스크롤 내려", "스크롤 올려",
    "뒤로 가", "앞으로 가", "새로고침", "복사", "붙여넣기",
    "잠깐", "멈춰", "중지", "취소", "그만", "stop", "wait", "cancel",
})


def is_complete_instant_command(text: str) -> bool:
    """Return True for short self-contained instant commands (260 ms fast endpoint)."""
    norm = " ".join(text.strip().lower().split())
    return norm in INSTANT_COMMANDS


def endpoint_wait_ms(text: str, is_complete_instant: bool = False) -> int:
    """TF-3 hazard-rate KO/EN adaptive endpoint wait duration in milliseconds."""
    t = text.strip().lower()
    if is_complete_instant:
        return INSTANT_ENDPOINT_MS
    if not t:
        return TERMINAL_ENDPOINT_MS
    if t.endswith((",", "...", "…", "-")):
        return EXTENDED_ENDPOINT_MS
    last = t.split()[-1]
    if last in TRAILING_TOKENS:
        return EXTENDED_ENDPOINT_MS
    if len(last) >= 2 and last.endswith(CONNECTIVE_KO_SUFFIXES):
        return EXTENDED_ENDPOINT_MS
    if any(last.endswith(suf) for suf in TERMINAL_KO_SUFFIXES):
        return TERMINAL_ENDPOINT_MS
    return NEUTRAL_ENDPOINT_MS


class TurnEventKind(str, Enum):
    NONE = "none"
    SPEECH_STARTED = "speech_started"
    EARLY_DECODE = "early_decode"
    SPEECH_END = "speech_end"


@dataclass(frozen=True)
class TurnStepEvent:
    kind: TurnEventKind
    quiet_blocks: int
    quiet_ms: int
    target_wait_ms: int
    transcript: str = ""


class PauseOverlapTurnMachine:
    """20 ms block turn endpointing state machine with 120 ms early decode & KO/EN extension."""

    def __init__(self, block_ms: int = BLOCK_MS, onset_blocks: int = 2) -> None:
        self._block_ms = max(5, int(block_ms))
        self._onset_blocks = max(1, int(onset_blocks))
        self.reset()

    def reset(self) -> None:
        self._in_speech: bool = False
        self._speech_blocks: int = 0
        self._quiet_blocks: int = 0
        self._early_emitted: bool = False
        self._partial_text: str = ""
        self._target_wait_ms: int = TERMINAL_ENDPOINT_MS

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    @property
    def quiet_ms(self) -> int:
        return self._quiet_blocks * self._block_ms

    @property
    def target_wait_ms(self) -> int:
        return self._target_wait_ms

    def update_partial_transcript(self, text: str, *, is_complete_instant: bool | None = None) -> int:
        """Update partial STT transcript after EARLY_DECODE to adapt commit wait window."""
        self._partial_text = text.strip()
        inst = is_complete_instant_command(self._partial_text) if is_complete_instant is None else bool(is_complete_instant)
        self._target_wait_ms = endpoint_wait_ms(self._partial_text, is_complete_instant=inst)
        return self._target_wait_ms

    def step(self, is_voiced: bool) -> TurnStepEvent:
        """Advance turn detector by one 20 ms frame."""
        if is_voiced:
            self._speech_blocks += 1
            self._quiet_blocks = 0
            self._early_emitted = False
            if not self._in_speech and self._speech_blocks >= self._onset_blocks:
                self._in_speech = True
                self._partial_text = ""
                self._target_wait_ms = TERMINAL_ENDPOINT_MS
                return TurnStepEvent(TurnEventKind.SPEECH_STARTED, 0, 0, self._target_wait_ms)
            return TurnStepEvent(TurnEventKind.NONE, 0, 0, self._target_wait_ms, self._partial_text)

        if not self._in_speech:
            self._speech_blocks = 0
            return TurnStepEvent(TurnEventKind.NONE, 0, 0, self._target_wait_ms)

        self._quiet_blocks += 1
        q_ms = self._quiet_blocks * self._block_ms
        if not self._early_emitted and q_ms >= EARLY_DECODE_MS:
            self._early_emitted = True
            return TurnStepEvent(
                TurnEventKind.EARLY_DECODE,
                self._quiet_blocks,
                q_ms,
                self._target_wait_ms,
                self._partial_text,
            )

        if q_ms >= self._target_wait_ms:
            committed = self._partial_text
            wait_used = self._target_wait_ms
            q_blocks = self._quiet_blocks
            self.reset()
            return TurnStepEvent(TurnEventKind.SPEECH_END, q_blocks, q_ms, wait_used, committed)

        return TurnStepEvent(
            TurnEventKind.NONE,
            self._quiet_blocks,
            q_ms,
            self._target_wait_ms,
            self._partial_text,
        )


class ScreenPrewarmGate:
    """Online EMA screen-stability cost-ratio gate: prewarm iff p_stable * vit_cost > prewarm_cost."""

    def __init__(
        self,
        alpha: float = 0.25,
        init_p_stable: float = 0.85,
        vit_cost_ms: float = 280.0,
        prewarm_cost_ms: float = 35.0,
    ) -> None:
        self._alpha = max(0.01, min(1.0, float(alpha)))
        self._p_stable = max(0.0, min(1.0, float(init_p_stable)))
        self._vit_cost_ms = max(1.0, float(vit_cost_ms))
        self._prewarm_cost_ms = max(0.1, float(prewarm_cost_ms))

    @property
    def p_stable(self) -> float:
        return self._p_stable

    def should_prewarm(
        self,
        vit_cost_ms: float | None = None,
        prewarm_cost_ms: float | None = None,
    ) -> bool:
        vc = self._vit_cost_ms if vit_cost_ms is None else max(0.0, float(vit_cost_ms))
        pc = self._prewarm_cost_ms if prewarm_cost_ms is None else max(0.0, float(prewarm_cost_ms))
        if not (math.isfinite(vc) and math.isfinite(pc)):
            return False
        return (self._p_stable * vc) > pc

    def observe_outcome(self, screen_stayed_stable: bool) -> float:
        sample = 1.0 if screen_stayed_stable else 0.0
        self._p_stable = (1.0 - self._alpha) * self._p_stable + self._alpha * sample
        return self._p_stable
