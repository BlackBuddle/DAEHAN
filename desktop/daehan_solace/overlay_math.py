# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""L4-Core: OverlayCore, OverlaySlotPool, S-01/S-02 redaction rules, sprite clipping,
collision-avoidance callout layout, and Solace window overlap auto-parking predicate.

Pure Python math only — zero OS, UI, HTTP, mmap, socket, or subprocess imports.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import math
from typing import Any

from .models import SOLACE_REDACTED_MASK, validate_actor_id
from .motion_core import GhostSample, MOTION_BLUR_SAMPLES, SpringCursor

REDACTED_MASK: str = SOLACE_REDACTED_MASK
MIN_OVERLAY_SLOTS, DEFAULT_OVERLAY_SLOTS, HARD_MAX_SLOTS = 1, 4, 16
DEFAULT_ACTOR_ID, MAX_QUEUED_EVENTS = "primary", 64
CLICK_SQUASH_MIN, CLICK_SQUASH_MS = 0.84, 140.0
RIPPLE_DURATION_MS, RIPPLE_INNER_DELAY_MS = 340.0, 32.0
TYPING_DOT_STEP_MS, THINKING_DOT_STEP_MS = 260, 450
THINKING_BREATH_PERIOD_MS, THINKING_BREATH_ALPHA_MIN, THINKING_BREATH_ALPHA_MAX = 1800.0, 0.55, 1.0
DEFAULT_THINKING_LABEL, MAX_BADGE_CHARS = "생각 중", 28
IDLE_HOLD_MS, THINKING_HOLD_MS, IDLE_FADE_MS = 1400.0, 12_000.0, 300.0


class OverlayKind(str, Enum):
    MOVE, CLICK, TYPING, KEY, READ, THINKING, HIDE = "move", "click", "typing", "key", "read", "thinking", "hide"

    @classmethod
    def parse(cls, raw: str | None) -> "OverlayKind | None":
        norm = (raw or "").strip().lower()
        return next((k for k in cls if k.value == norm), None) if norm else None


class LifecyclePhase(str, Enum):
    INACTIVE, ACTIVE, FADING = "Inactive", "Active", "Fading"


class PillMode(str, Enum):
    TYPING, KEY, READ, THINKING = "Typing", "Key", "Read", "Thinking"


def clamp_max_slots(raw: int) -> int:
    return max(MIN_OVERLAY_SLOTS, min(HARD_MAX_SLOTS, int(raw)))


def sanitize_badge(raw: str | None) -> str | None:
    if raw is None or not raw.strip():
        return None
    cleaned = "".join(ch for ch in raw.strip() if ord(ch) >= 0x20 and ord(ch) != 0x7F and not (0x80 <= ord(ch) <= 0x9F))[:MAX_BADGE_CHARS].strip()
    return cleaned or None


def sanitize_thinking_base(raw: str | None) -> str:
    clean = sanitize_badge(raw)
    if clean is None:
        return DEFAULT_THINKING_LABEL
    stripped = clean.rstrip(".").strip()
    return (stripped[: max(0, MAX_BADGE_CHARS - 3)].rstrip() or DEFAULT_THINKING_LABEL) if stripped else DEFAULT_THINKING_LABEL


def thinking_breath_alpha_at(anim_ms: float) -> float:
    phase = (max(0.0, anim_ms) / THINKING_BREATH_PERIOD_MS) * math.tau
    val = THINKING_BREATH_ALPHA_MIN + (THINKING_BREATH_ALPHA_MAX - THINKING_BREATH_ALPHA_MIN) * (0.5 * (1.0 + math.cos(phase)))
    return max(THINKING_BREATH_ALPHA_MIN, min(THINKING_BREATH_ALPHA_MAX, val))


def clip_sprite_to_window(
    sprite_rect: tuple[int, int, int, int], window_bounds: tuple[int, int, int, int]
) -> tuple[int, int, int, int] | None:
    sx, sy, sw, sh = int(sprite_rect[0]), int(sprite_rect[1]), int(sprite_rect[2]), int(sprite_rect[3])
    wx, wy, ww, wh = int(window_bounds[0]), int(window_bounds[1]), int(window_bounds[2]), int(window_bounds[3])
    if sw <= 0 or sh <= 0 or ww <= 0 or wh <= 0:
        return None
    x0, y0, x1, y1 = max(sx, wx), max(sy, wy), min(sx + sw, wx + ww), min(sy + sh, wy + wh)
    return (x0, y0, x1 - x0, y1 - y0) if (x1 > x0 and y1 > y0) else None


def _rects_overlap_area(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    return max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])) * max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))


def layout_callout_avoiding_collisions(
    anchor_rect: tuple[int, int, int, int], box_size: tuple[int, int],
    obstacles: list[tuple[int, int, int, int]], viewport_bounds: tuple[int, int, int, int], gap: int = 10,
) -> tuple[int, int, int, int]:
    ax, ay, aw, ah = anchor_rect
    bw, bh = max(1, int(box_size[0])), max(1, int(box_size[1]))
    vx, vy, vw, vh = viewport_bounds
    candidates = [(ax, ay - bh - gap), (ax, ay + ah + gap), (ax + aw + gap, ay), (ax - bw - gap, ay), (ax + aw - bw, ay - bh - gap), (ax + aw - bw, ay + ah + gap)]
    best_rect, best_cost = (vx, vy, bw, bh), 1 << 60
    for cx, cy in candidates:
        rect = (max(vx, min(vx + max(0, vw - bw), int(cx))), max(vy, min(vy + max(0, vh - bh), int(cy))), bw, bh)
        cost = _rects_overlap_area(rect, anchor_rect) * 4 + sum(_rects_overlap_area(rect, obs) for obs in obstacles)
        if cost < best_cost:
            best_cost, best_rect = cost, rect
            if cost == 0:
                break
    return best_rect


def should_park_window(
    window_bounds: tuple[int, int, int, int] | None, target_xy: tuple[int, int], margin: int = 4
) -> bool:
    if window_bounds is None or len(window_bounds) != 4:
        return False
    wx, wy, ww, wh = int(window_bounds[0]), int(window_bounds[1]), int(window_bounds[2]), int(window_bounds[3])
    m, tx, ty = max(0, int(margin)), int(target_xy[0]), int(target_xy[1])
    return ww > 0 and wh > 0 and (wx - m <= tx < wx + ww + m) and (wy - m <= ty < wy + wh + m)


@dataclass(frozen=True)
class RingVisual:
    radius: float
    alpha: float
    stroke_width: float


@dataclass(frozen=True)
class DualRippleSample:
    x: float
    y: float
    outer: RingVisual
    inner: RingVisual | None


@dataclass
class PillVisual:
    mode: PillMode
    text: str
    locked: bool


def format_slot_pill_text(ordinal: int, pill: PillVisual) -> str:
    return REDACTED_MASK if pill.locked else f"#{max(1, min(HARD_MAX_SLOTS, int(ordinal)))} {pill.text}"


@dataclass
class OverlayEvent:
    kind: OverlayKind
    actor_id: str | None = None
    max_slots: int | None = None
    target_hwnd: int | None = None
    bounds: tuple[int, int, int, int] | None = None
    coord: tuple[int, int] | None = None
    label: str | None = None
    password: bool = False
    enabled: bool | None = None

    def effective_actor_id(self) -> str:
        return self.actor_id if self.actor_id is not None else DEFAULT_ACTOR_ID

    @classmethod
    def hide(cls) -> "OverlayEvent":
        return cls(kind=OverlayKind.HIDE)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OverlayEvent":
        enabled = bool(data["enabled"]) if data.get("enabled") is not None else None
        max_slots = clamp_max_slots(int(round(data["max_slots"]))) if data.get("max_slots") is not None else None
        actor_id = validate_actor_id(data["actor_id"]) if data.get("actor_id") is not None else None
        kind_raw = data.get("kind")
        if kind_raw is None:
            if enabled is not None or max_slots is not None:
                kind = OverlayKind.HIDE
            else:
                raise ValueError("overlay_event requires kind")
        else:
            parsed = OverlayKind.parse(str(kind_raw))
            if parsed is None:
                raise ValueError(f"unknown overlay_event kind: {kind_raw!r}")
            kind = parsed
        rb, rc = data.get("bounds"), data.get("coord")
        bounds = (int(round(rb[0])), int(round(rb[1])), int(round(rb[2])), int(round(rb[3]))) if isinstance(rb, (list, tuple)) and len(rb) == 4 else None
        coord = (int(round(rc[0])), int(round(rc[1]))) if isinstance(rc, (list, tuple)) and len(rc) == 2 else None
        password = bool(data.get("password", False))
        label = None if (password or kind is OverlayKind.TYPING) else (sanitize_badge(str(data["label"])) if isinstance(data.get("label"), str) else None)
        rh = data.get("target_hwnd")
        return cls(kind, actor_id, max_slots, int(rh) if isinstance(rh, (int, float)) and rh > 0 else None, bounds, coord, label, password, enabled)


def enqueue_overlay_event(queue: deque[OverlayEvent], event: OverlayEvent, max_queue: int = MAX_QUEUED_EVENTS) -> None:
    if event.kind in (OverlayKind.MOVE, OverlayKind.THINKING) and not event.password and event.enabled is None and event.max_slots is None and queue:
        last = queue[-1]
        if last.kind is event.kind and not last.password and last.enabled is None and last.max_slots is None and last.target_hwnd == event.target_hwnd and last.effective_actor_id() == event.effective_actor_id():
            queue[-1] = event
            return
    cap = max(1, int(max_queue))
    while len(queue) >= cap:
        queue.popleft()
    queue.append(event)


@dataclass
class _RippleInstance:
    x: float
    y: float
    elapsed_ms: float = 0.0


@dataclass
class _PillState:
    mode: PillMode
    base_label: str
    locked: bool
    anim_ms: float
    ttl_ms: float


class OverlayCore:
    """Pure state machine for one AI cursor + ripples + status pill + idle auto-hide."""

    def __init__(self) -> None:
        self.enabled: bool = True
        self.phase: LifecyclePhase = LifecyclePhase.INACTIVE
        self.target_hwnd: int | None = None
        self.target_bounds: tuple[int, int, int, int] | None = None
        self.cursor: SpringCursor = SpringCursor()
        self._squash_elapsed_ms: float | None = None
        self._ripples: list[_RippleInstance] = []
        self._pill: _PillState | None = None
        self._hold_ms: float = IDLE_HOLD_MS
        self._idle_ms: float = 0.0
        self._master_alpha: float = 0.0

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        if not self.enabled:
            self.force_hide()

    def apply(self, ev: OverlayEvent) -> None:
        if ev.enabled is not None:
            self.enabled = ev.enabled
            if not ev.enabled:
                self.force_hide()
                return
        if not self.enabled or ev.kind is OverlayKind.HIDE:
            self.force_hide()
            return
        if ev.target_hwnd is not None and self.target_hwnd != ev.target_hwnd:
            self.target_hwnd, self.target_bounds = ev.target_hwnd, None
        elif ev.target_hwnd is None and ev.bounds is not None and self.target_bounds is None:
            self.target_bounds = ev.bounds

        point: tuple[int, int] | None = ev.coord
        for rect in (ev.bounds, self.target_bounds):
            if point is None and rect is not None and rect[2] > 0 and rect[3] > 0:
                point = (rect[0] + rect[2] // 2, rect[1] + rect[3] // 2)
        if point is not None:
            self.cursor.set_target(float(point[0]), float(point[1]))
        elif not self.cursor.initialized and ev.kind not in (OverlayKind.TYPING, OverlayKind.KEY, OverlayKind.THINKING, OverlayKind.READ):
            return

        self._idle_ms, self.phase, self._master_alpha = 0.0, LifecyclePhase.ACTIVE, 1.0
        self._hold_ms = THINKING_HOLD_MS if ev.kind is OverlayKind.THINKING else IDLE_HOLD_MS
        if ev.kind is OverlayKind.MOVE:
            if ev.password:
                self._pill = _PillState(PillMode.READ, REDACTED_MASK, True, 0.0, 1000.0)
            elif self._pill is not None and self._pill.mode is PillMode.THINKING:
                self._pill = None
        elif ev.kind is OverlayKind.CLICK:
            self._squash_elapsed_ms = 0.0
            rx, ry = (float(point[0]), float(point[1])) if point is not None else (self.cursor.target_x, self.cursor.target_y)
            if len(self._ripples) >= 4:
                self._ripples.pop(0)
            self._ripples.append(_RippleInstance(rx, ry, 0.0))
            if ev.password:
                self._pill = _PillState(PillMode.KEY, REDACTED_MASK, True, 0.0, 1450.0)
            else:
                lbl = sanitize_badge(ev.label)
                if lbl is not None:
                    self._pill = _PillState(PillMode.KEY, lbl, False, 0.0, 1350.0)
                elif self._pill is not None and self._pill.mode is PillMode.THINKING:
                    self._pill = None
        elif ev.kind is OverlayKind.TYPING:
            base, locked = (REDACTED_MASK, True) if ev.password else ("typing", False)
            prev_anim = self._pill.anim_ms if (self._pill is not None and self._pill.mode is PillMode.TYPING and self._pill.locked == locked) else 0.0
            self._pill = _PillState(PillMode.TYPING, base, locked, prev_anim, 1500.0)
        elif ev.kind is OverlayKind.KEY:
            base, locked = (REDACTED_MASK, True) if ev.password else (sanitize_badge(ev.label) or "키 입력", False)
            self._pill = _PillState(PillMode.KEY, base, locked, 0.0, 1500.0)
        elif ev.kind is OverlayKind.READ:
            base, locked = (REDACTED_MASK, True) if ev.password else (sanitize_badge(ev.label) or "화면 확인", False)
            self._pill = _PillState(PillMode.READ, base, locked, 0.0, 1200.0)
        elif ev.kind is OverlayKind.THINKING:
            self._squash_elapsed_ms = None
            self._ripples.clear()
            base, locked = (REDACTED_MASK, True) if ev.password else (sanitize_thinking_base(ev.label), False)
            prev_anim = self._pill.anim_ms if (self._pill is not None and self._pill.mode is PillMode.THINKING and self._pill.locked == locked) else 0.0
            self._pill = _PillState(PillMode.THINKING, base, locked, prev_anim, THINKING_HOLD_MS + IDLE_FADE_MS)

    def force_hide(self) -> None:
        self.phase, self._master_alpha, self._pill, self._squash_elapsed_ms = LifecyclePhase.INACTIVE, 0.0, None, None
        self._ripples.clear()
        self._hold_ms, self._idle_ms = IDLE_HOLD_MS, IDLE_HOLD_MS + IDLE_FADE_MS

    def step(self, dt_ms: float) -> None:
        if self.phase is LifecyclePhase.INACTIVE or not self.enabled:
            return
        dt = max(0.0, float(dt_ms))
        self.cursor.step(dt / 1000.0)
        if self._squash_elapsed_ms is not None:
            self._squash_elapsed_ms += dt
            if self._squash_elapsed_ms >= CLICK_SQUASH_MS:
                self._squash_elapsed_ms = None
        for r in self._ripples:
            r.elapsed_ms += dt
        self._ripples = [r for r in self._ripples if r.elapsed_ms < RIPPLE_DURATION_MS]
        if self._pill is not None:
            self._pill.anim_ms += dt
            self._pill.ttl_ms -= dt
            if self._pill.ttl_ms <= 0.0:
                self._pill = None
        self._idle_ms += dt
        if self._idle_ms < self._hold_ms:
            self.phase, self._master_alpha = LifecyclePhase.ACTIVE, 1.0
        elif self._idle_ms < self._hold_ms + IDLE_FADE_MS:
            self.phase, self._master_alpha = LifecyclePhase.FADING, max(0.0, min(1.0, 1.0 - (self._idle_ms - self._hold_ms) / IDLE_FADE_MS))
        else:
            self.force_hide()

    def needs_tick(self) -> bool: return self.enabled and self.phase is not LifecyclePhase.INACTIVE
    def master_alpha(self) -> float: return self._master_alpha
    def is_thinking(self) -> bool: return self._pill is not None and self._pill.mode is PillMode.THINKING
    def thinking_breath_alpha(self) -> float:
        return thinking_breath_alpha_at(self._pill.anim_ms) if (self._pill is not None and self._pill.mode is PillMode.THINKING and not self._pill.locked) else 1.0
    def cursor_scale(self) -> float:
        if self._squash_elapsed_ms is None:
            return 1.0
        u = max(0.0, min(1.0, self._squash_elapsed_ms / CLICK_SQUASH_MS))
        return CLICK_SQUASH_MIN + (1.0 - CLICK_SQUASH_MIN) * (1.0 - (1.0 - u) * (1.0 - u))
    def motion_blur(self) -> list[GhostSample]: return self.cursor.motion_blur_samples(MOTION_BLUR_SAMPLES)

    def active_ripples(self) -> list[DualRippleSample]:
        out: list[DualRippleSample] = []
        for r in self._ripples:
            u = max(0.0, min(1.0, r.elapsed_ms / RIPPLE_DURATION_MS))
            outer = RingVisual(6.0 + 22.0 * (1.0 - (1.0 - u) ** 3), max(0.0, min(1.0, 0.85 * ((1.0 - u) ** 1.4))), 2.0)
            inner: RingVisual | None = None
            if r.elapsed_ms >= RIPPLE_INNER_DELAY_MS:
                u_in = max(0.0, min(1.0, (r.elapsed_ms - RIPPLE_INNER_DELAY_MS) / (RIPPLE_DURATION_MS - RIPPLE_INNER_DELAY_MS)))
                inner = RingVisual(3.5 + 14.5 * (1.0 - (1.0 - u_in) ** 3), max(0.0, min(1.0, 0.65 * ((1.0 - u_in) ** 1.4))), 1.5)
            out.append(DualRippleSample(r.x, r.y, outer, inner))
        return out

    def active_pill(self) -> PillVisual | None:
        if self._pill is None:
            return None
        p = self._pill
        if p.locked:
            return PillVisual(p.mode, REDACTED_MASK, True)
        if p.mode is PillMode.TYPING:
            return PillVisual(p.mode, f"{p.base_label}{'.' * ((int(p.anim_ms) // TYPING_DOT_STEP_MS) % 3 + 1)}", False)
        if p.mode is PillMode.THINKING:
            return PillVisual(p.mode, f"{p.base_label}{'.' * ((int(p.anim_ms) // THINKING_DOT_STEP_MS) % 3 + 1)}", False)
        return PillVisual(p.mode, p.base_label, False)

    def active_pill_for_slot(self, ordinal: int) -> PillVisual | None:
        pill = self.active_pill()
        return None if pill is None else PillVisual(pill.mode, format_slot_pill_text(ordinal, pill), pill.locked)


@dataclass
class PureSlot:
    actor_id: str
    ordinal: int
    core: OverlayCore
    last_used_seq: int


class OverlaySlotPool:
    """Multi-pointer slot pool (1..=16, default 4) for concurrent cursor overlays."""

    def __init__(self, max_slots: int = DEFAULT_OVERLAY_SLOTS) -> None:
        self._enabled: bool = True
        self._active_max_slots: int = clamp_max_slots(max_slots)
        self._seq: int = 0
        self._slots: list[PureSlot | None] = [None] * HARD_MAX_SLOTS

    @property
    def active_max_slots(self) -> int: return self._active_max_slots
    @property
    def enabled(self) -> bool: return self._enabled
    def active_slots(self) -> list[PureSlot]:
        return [s for s in self._slots[: self._active_max_slots] if s is not None and s.core.needs_tick()]
    def all_slots(self) -> list[PureSlot]:
        return [s for s in self._slots[: self._active_max_slots] if s is not None]
    def any_needs_tick(self) -> bool:
        return self._enabled and any(s is not None and s.core.needs_tick() for s in self._slots[: self._active_max_slots])
    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)
        for slot in self._slots:
            if slot is not None:
                slot.core.set_enabled(self._enabled)
    def set_max_slots(self, max_slots: int) -> list[int]:
        clamped = clamp_max_slots(max_slots)
        self._active_max_slots, dropped = clamped, []
        for idx in range(clamped, HARD_MAX_SLOTS):
            if self._slots[idx] is not None:
                self._slots[idx].core.force_hide()  # type: ignore[union-attr]
                self._slots[idx] = None
                dropped.append(idx)
        return dropped
    def force_hide_all(self) -> None:
        for slot in self._slots:
            if slot is not None:
                slot.core.force_hide()
    def step(self, dt_ms: float) -> None:
        if self._enabled:
            for slot in self._slots[: self._active_max_slots]:
                if slot is not None:
                    slot.core.step(dt_ms)

    def apply(self, ev: OverlayEvent) -> int | None:
        if ev.max_slots is not None:
            self.set_max_slots(ev.max_slots)
        if ev.enabled is not None:
            self.set_enabled(ev.enabled)
            if not ev.enabled:
                return None
        if ev.kind is OverlayKind.HIDE:
            if ev.actor_id is None:
                self.force_hide_all()
            else:
                for slot in self._slots[: self._active_max_slots]:
                    if slot is not None and slot.actor_id == ev.actor_id:
                        slot.core.force_hide()
                        break
            return None
        if not self._enabled:
            return None
        actor_id = ev.effective_actor_id()
        idx, evicted = self._select_slot_index(actor_id)
        self._seq += 1
        existing = self._slots[idx]
        if existing is not None:
            if evicted:
                existing.core = OverlayCore()
                existing.core.set_enabled(self._enabled)
                existing.actor_id = actor_id
            existing.last_used_seq = self._seq
            slot = existing
        else:
            core = OverlayCore()
            core.set_enabled(self._enabled)
            slot = PureSlot(actor_id, idx + 1, core, self._seq)
            self._slots[idx] = slot
        slot.core.apply(ev)
        return idx

    def _select_slot_index(self, actor_id: str) -> tuple[int, bool]:
        cap = self._active_max_slots
        for i in range(cap):
            if self._slots[i] is not None and self._slots[i].actor_id == actor_id:  # type: ignore[union-attr]
                return (i, False)
        if actor_id == DEFAULT_ACTOR_ID:
            return (0, self._slots[0] is not None)
        order = list(range(1, cap)) + [0]
        for i in order:
            if self._slots[i] is None:
                return (i, False)
        for target_phase in (LifecyclePhase.INACTIVE, LifecyclePhase.FADING, LifecyclePhase.ACTIVE):
            best: tuple[tuple[int, bool], int] | None = None
            for i in order:
                slot = self._slots[i]
                if slot is not None and slot.core.phase is target_phase:
                    key = (slot.last_used_seq, i == 0)
                    if best is None or key < best[0]:
                        best = (key, i)
            if best is not None:
                return (best[1], True)
        return (0, self._slots[0] is not None)
