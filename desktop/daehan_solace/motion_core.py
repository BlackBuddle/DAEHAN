# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""L4-Core: Deterministic PointerMotionPacer, HumanPointerGuard, and SpringCursor physics.

Pure Python math only — zero OS, UI, HTTP, mmap, socket, or subprocess imports.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import threading
import time
from typing import Callable

from .models import MotionProfile

SKIP_GLIDE_DISTANCE: float = 0.005


class PacerStatus(str, Enum):
    OK = "OK"
    ABORTED = "ABORTED"
    FAILED = "FAILED"


@dataclass(frozen=True)
class MotionProfileTimings:
    wire_id: str
    glide_min_ms: int
    glide_max_ms: int
    glide_min_steps: int
    glide_max_steps: int
    click_settle_ms: int
    click_hold_ms: int
    double_click_gap_ms: int
    drag_pre_glide_min_ms: int
    drag_pre_glide_max_ms: int
    drag_pre_glide_min_steps: int
    drag_pre_glide_max_steps: int
    drag_start_settle_ms: int
    drag_post_down_hold_ms: int
    drag_min_ms: int
    drag_max_ms: int
    drag_min_steps: int
    drag_max_steps: int
    drag_end_settle_ms: int
    inter_step_breath_ms: int

    @classmethod
    def for_profile(cls, profile: MotionProfile | None) -> "MotionProfileTimings":
        return PROFILE_TIMINGS[profile if profile is not None else MotionProfile.NATURAL]


PROFILE_TIMINGS: dict[MotionProfile, MotionProfileTimings] = {
    MotionProfile.NATURAL: MotionProfileTimings("natural", 100, 260, 6, 16, 35, 40, 75, 90, 220, 6, 14, 40, 45, 180, 450, 12, 30, 40, 50),
    MotionProfile.FAST: MotionProfileTimings("fast", 50, 130, 4, 8, 20, 25, 45, 50, 120, 4, 8, 20, 25, 100, 220, 8, 16, 20, 20),
    MotionProfile.INSTANT: MotionProfileTimings("instant", 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0),
}


def _java_round(value: float) -> int:
    return int(math.floor(value + 0.5))


def clamp01(v: float) -> float:
    return 0.5 if not math.isfinite(v) else (0.0 if v < 0.0 else (1.0 if v > 1.0 else float(v)))


def cubic_ease_out(t: float) -> float:
    inv = 1.0 - clamp01(t)
    return 1.0 - (inv * inv * inv)


def smoothstep(t: float) -> float:
    c = clamp01(t)
    return c * c * (3.0 - 2.0 * c)


def interpolate_steps(min_steps: int, max_steps: int, dist_frac: float) -> int:
    lo = max(1, int(min_steps))
    return lo + _java_round((max(lo, int(max_steps)) - lo) * clamp01(dist_frac))


def interpolate_duration(min_ms: int, max_ms: int, dist_frac: float) -> int:
    lo = max(0, int(min_ms))
    return lo + _java_round((max(lo, int(max_ms)) - lo) * clamp01(dist_frac))


def _default_sleep_ms(ms: int) -> None:
    if ms > 0:
        time.sleep(ms / 1000.0)


class PointerMotionPacer:
    """Deterministic pointer motion pacer with injectable sleeper and abort check."""

    def __init__(self, sleeper: Callable[[int], None] | None = None) -> None:
        self._custom_sleeper = sleeper is not None
        self._sleeper = sleeper if sleeper is not None else _default_sleep_ms
        self._lock = threading.Lock()
        self._last_norm_x: float = math.nan
        self._last_norm_y: float = math.nan

    def has_last_position(self) -> bool:
        with self._lock:
            return math.isfinite(self._last_norm_x) and math.isfinite(self._last_norm_y)

    @property
    def last_norm_x(self) -> float:
        with self._lock:
            return self._last_norm_x

    @property
    def last_norm_y(self) -> float:
        with self._lock:
            return self._last_norm_y

    def set_last_position(self, nx: float, ny: float) -> None:
        with self._lock:
            self._last_norm_x, self._last_norm_y = clamp01(nx), clamp01(ny)

    def reset_position(self) -> None:
        with self._lock:
            self._last_norm_x = self._last_norm_y = math.nan

    def glide_to(
        self, profile: MotionProfile | None, target_x: float, target_y: float,
        move_sink: Callable[[float, float], bool], abort_check: Callable[[], bool] | None = None,
    ) -> PacerStatus:
        p = profile if profile is not None else MotionProfile.NATURAL
        t = MotionProfileTimings.for_profile(p)
        return self._glide_with_timing(p, target_x, target_y, t.glide_min_ms, t.glide_max_ms, t.glide_min_steps, t.glide_max_steps, move_sink, abort_check)

    def click(
        self, profile: MotionProfile | None, target_x: float, target_y: float, tap_count: int,
        move_sink: Callable[[float, float], bool], on_mouse_down: Callable[[int], bool],
        on_mouse_up: Callable[[], None] | None, abort_check: Callable[[], bool] | None = None,
    ) -> PacerStatus:
        p = profile if profile is not None else MotionProfile.NATURAL
        t, taps = MotionProfileTimings.for_profile(p), max(1, min(3, int(tap_count)))
        st = self.glide_to(p, target_x, target_y, move_sink, abort_check)
        if st is not PacerStatus.OK:
            return st
        if t.click_settle_ms > 0 and not self._sleep_checked(t.click_settle_ms, abort_check):
            return PacerStatus.ABORTED
        for tap in range(taps):
            if tap > 0 and t.double_click_gap_ms > 0 and not self._sleep_checked(t.double_click_gap_ms, abort_check):
                return PacerStatus.ABORTED
            if self._is_aborted(abort_check):
                return PacerStatus.ABORTED
            pressed = False
            try:
                if not on_mouse_down(tap):
                    return PacerStatus.ABORTED if self._is_aborted(abort_check) else PacerStatus.FAILED
                pressed = True
                if on_mouse_up is not None and t.click_hold_ms > 0 and not self._sleep_checked(t.click_hold_ms, abort_check):
                    return PacerStatus.ABORTED
            finally:
                if pressed and on_mouse_up is not None:
                    on_mouse_up()
        return PacerStatus.OK

    def drag(
        self, profile: MotionProfile | None, start_x: float, start_y: float, end_x: float, end_y: float,
        move_sink: Callable[[float, float], bool], on_mouse_down: Callable[[], bool],
        on_mouse_up: Callable[[], None] | None, abort_check: Callable[[], bool] | None = None,
    ) -> PacerStatus:
        p = profile if profile is not None else MotionProfile.NATURAL
        t = MotionProfileTimings.for_profile(p)
        sx, sy, ex, ey = clamp01(start_x), clamp01(start_y), clamp01(end_x), clamp01(end_y)
        pre = self._glide_with_timing(p, sx, sy, t.drag_pre_glide_min_ms, t.drag_pre_glide_max_ms, t.drag_pre_glide_min_steps, t.drag_pre_glide_max_steps, move_sink, abort_check)
        if pre is not PacerStatus.OK:
            return pre
        if (t.drag_start_settle_ms > 0 and not self._sleep_checked(t.drag_start_settle_ms, abort_check)) or self._is_aborted(abort_check):
            return PacerStatus.ABORTED
        pressed = False
        try:
            if not on_mouse_down():
                return PacerStatus.ABORTED if self._is_aborted(abort_check) else PacerStatus.FAILED
            pressed = True
            if t.drag_post_down_hold_ms > 0 and not self._sleep_checked(t.drag_post_down_hold_ms, abort_check):
                return PacerStatus.ABORTED
            if p is MotionProfile.INSTANT:
                if self._is_aborted(abort_check):
                    return PacerStatus.ABORTED
                if not move_sink(ex, ey):
                    return PacerStatus.ABORTED if self._is_aborted(abort_check) else PacerStatus.FAILED
                self.set_last_position(ex, ey)
            else:
                frac = min(1.0, math.hypot(ex - sx, ey - sy))
                steps = interpolate_steps(t.drag_min_steps, t.drag_max_steps, frac)
                step_ms = max(1, _java_round(interpolate_duration(t.drag_min_ms, t.drag_max_ms, frac) / float(steps))) if steps > 0 else 0
                for i in range(1, steps + 1):
                    if self._is_aborted(abort_check):
                        return PacerStatus.ABORTED
                    eased = smoothstep(i / float(steps))
                    cx = ex if i == steps else clamp01(sx + (ex - sx) * eased)
                    cy = ey if i == steps else clamp01(sy + (ey - sy) * eased)
                    if not move_sink(cx, cy):
                        return PacerStatus.ABORTED if self._is_aborted(abort_check) else PacerStatus.FAILED
                    self.set_last_position(cx, cy)
                    if i < steps and step_ms > 0 and not self._sleep_checked(step_ms, abort_check):
                        return PacerStatus.ABORTED
            if t.drag_end_settle_ms > 0 and not self._sleep_checked(t.drag_end_settle_ms, abort_check):
                return PacerStatus.ABORTED
            return PacerStatus.ABORTED if self._is_aborted(abort_check) else PacerStatus.OK
        finally:
            if pressed and on_mouse_up is not None:
                on_mouse_up()

    def _glide_with_timing(
        self, profile: MotionProfile, target_x: float, target_y: float,
        min_ms: int, max_ms: int, min_steps: int, max_steps: int,
        move_sink: Callable[[float, float], bool], abort_check: Callable[[], bool] | None,
    ) -> PacerStatus:
        tx, ty = clamp01(target_x), clamp01(target_y)
        if self._is_aborted(abort_check):
            return PacerStatus.ABORTED
        with self._lock:
            sx, sy = self._last_norm_x, self._last_norm_y
            has_prev = math.isfinite(sx) and math.isfinite(sy)
        dist = math.hypot(tx - sx, ty - sy) if has_prev else 0.0
        if profile is MotionProfile.INSTANT or not has_prev or dist < SKIP_GLIDE_DISTANCE or max_steps <= 1:
            if not move_sink(tx, ty):
                return PacerStatus.ABORTED if self._is_aborted(abort_check) else PacerStatus.FAILED
            self.set_last_position(tx, ty)
            return PacerStatus.ABORTED if self._is_aborted(abort_check) else PacerStatus.OK
        frac = min(1.0, dist)
        steps = interpolate_steps(min_steps, max_steps, frac)
        step_ms = max(1, _java_round(interpolate_duration(min_ms, max_ms, frac) / float(steps))) if steps > 0 else 0
        for i in range(1, steps + 1):
            if self._is_aborted(abort_check):
                return PacerStatus.ABORTED
            eased = cubic_ease_out(i / float(steps))
            cx = tx if i == steps else clamp01(sx + (tx - sx) * eased)
            cy = ty if i == steps else clamp01(sy + (ty - sy) * eased)
            if not move_sink(cx, cy):
                return PacerStatus.ABORTED if self._is_aborted(abort_check) else PacerStatus.FAILED
            self.set_last_position(cx, cy)
            if i < steps and step_ms > 0 and not self._sleep_checked(step_ms, abort_check):
                return PacerStatus.ABORTED
        return PacerStatus.ABORTED if self._is_aborted(abort_check) else PacerStatus.OK

    def _sleep_checked(self, ms: int, abort_check: Callable[[], bool] | None) -> bool:
        if self._is_aborted(abort_check):
            return False
        if ms <= 0:
            return True
        if self._custom_sleeper:
            self._sleeper(ms)
            return not self._is_aborted(abort_check)
        remaining = int(ms)
        while remaining > 0:
            chunk = min(10, remaining)
            self._sleeper(chunk)
            remaining -= chunk
            if self._is_aborted(abort_check):
                return False
        return True

    @staticmethod
    def _is_aborted(abort_check: Callable[[], bool] | None) -> bool:
        return abort_check is not None and bool(abort_check())


DEFAULT_MID_ACTION_THRESHOLD_PX: int = 12
DEFAULT_BETWEEN_ACTION_THRESHOLD_PX: int = 20
DEFAULT_RAPID_SEQUENCE_WINDOW_MS: int = 3_000
DEFAULT_YIELD_COOLDOWN_MS: int = 2_500
DEFAULT_CO_USE_FAST_WINDOW_MS: int = 15_000


@dataclass(frozen=True)
class YieldDecision:
    yielded: bool
    retry_after_ms: int
    reason: str | None


def _default_clock_ms() -> int:
    return int(time.monotonic() * 1000.0)


class HumanPointerGuard:
    """Human-Yield & co-use INSTANT auto-switch state detector."""

    def __init__(
        self, clock: Callable[[], int] | None = None,
        mid_action_threshold_px: int = DEFAULT_MID_ACTION_THRESHOLD_PX,
        between_action_threshold_px: int = DEFAULT_BETWEEN_ACTION_THRESHOLD_PX,
        rapid_sequence_window_ms: int = DEFAULT_RAPID_SEQUENCE_WINDOW_MS,
        yield_cooldown_ms: int = DEFAULT_YIELD_COOLDOWN_MS,
        co_use_fast_window_ms: int = DEFAULT_CO_USE_FAST_WINDOW_MS,
    ) -> None:
        self._clock = clock if clock is not None else _default_clock_ms
        self._mid_action_threshold_px = max(1, int(mid_action_threshold_px))
        self._between_action_threshold_px = max(1, int(between_action_threshold_px))
        self._rapid_sequence_window_ms = max(0, int(rapid_sequence_window_ms))
        self._yield_cooldown_ms = max(100, int(yield_cooldown_ms))
        self._co_use_fast_window_ms = max(0, int(co_use_fast_window_ms))
        self._lock = threading.Lock()
        self._yield_until_ms = self._last_human_active_at_ms = self._last_action_ended_at_ms = 0
        self._last_ai_obs_x = self._last_ai_obs_y = self._last_ended_x = self._last_ended_y = 0
        self._has_last_ai_observed = self._has_last_ended_pos = False

    @property
    def yield_cooldown_ms(self) -> int:
        return self._yield_cooldown_ms

    def set_yield_cooldown_ms(self, cooldown_ms: int) -> None:
        with self._lock:
            self._yield_cooldown_ms = max(100, min(10_000, int(cooldown_ms)))

    def check_before_action(
        self, cur_x: int, cur_y: int, has_cur: bool, external_human_input_at_ms: int = 0, now_ms: int | None = None
    ) -> YieldDecision:
        with self._lock:
            now = int(now_ms) if now_ms is not None else int(self._clock())
            if external_human_input_at_ms > 0 and now >= external_human_input_at_ms and (now - external_human_input_at_ms) < self._yield_cooldown_ms:
                self._last_human_active_at_ms = max(self._last_human_active_at_ms, external_human_input_at_ms)
                self._yield_until_ms = max(self._yield_until_ms, external_human_input_at_ms + self._yield_cooldown_ms)
            if now < self._yield_until_ms:
                return YieldDecision(True, self._yield_until_ms - now, "cooldown")
            if has_cur and self._has_last_ended_pos and now >= self._last_action_ended_at_ms and (now - self._last_action_ended_at_ms) <= self._rapid_sequence_window_ms:
                if (cur_x - self._last_ended_x) ** 2 + (cur_y - self._last_ended_y) ** 2 >= self._between_action_threshold_px ** 2:
                    self._last_human_active_at_ms, self._yield_until_ms = now, now + self._yield_cooldown_ms
                    self._has_last_ended_pos = self._has_last_ai_observed = False
                    return YieldDecision(True, self._yield_cooldown_ms, "moved_between_actions")
            self._has_last_ai_observed = False
            return YieldDecision(False, 0, None)

    def record_ai_move_observed(self, obs_x: int, obs_y: int, has_obs: bool = True) -> None:
        with self._lock:
            self._last_ai_obs_x, self._last_ai_obs_y, self._has_last_ai_observed = int(obs_x), int(obs_y), bool(has_obs)

    def check_mid_action_yield(
        self, cur_x: int, cur_y: int, has_cur: bool, external_human_input_at_ms: int = 0, now_ms: int | None = None
    ) -> YieldDecision:
        with self._lock:
            now = int(now_ms) if now_ms is not None else int(self._clock())
            if external_human_input_at_ms > 0 and now >= external_human_input_at_ms and (now - external_human_input_at_ms) < self._yield_cooldown_ms:
                self._last_human_active_at_ms = max(self._last_human_active_at_ms, external_human_input_at_ms)
                self._yield_until_ms = max(self._yield_until_ms, external_human_input_at_ms + self._yield_cooldown_ms)
                self._has_last_ai_observed = self._has_last_ended_pos = False
                return YieldDecision(True, self._yield_until_ms - now, "external_human_input")
            if now < self._yield_until_ms:
                return YieldDecision(True, self._yield_until_ms - now, "cooldown")
            if has_cur and self._has_last_ai_observed and ((cur_x - self._last_ai_obs_x) ** 2 + (cur_y - self._last_ai_obs_y) ** 2) >= self._mid_action_threshold_px ** 2:
                self._last_human_active_at_ms, self._yield_until_ms = now, now + self._yield_cooldown_ms
                self._has_last_ai_observed = self._has_last_ended_pos = False
                return YieldDecision(True, self._yield_cooldown_ms, "moved_during_action")
            return YieldDecision(False, 0, None)

    def on_action_finished(self, end_x: int, end_y: int, has_end: bool, yielded_by_human: bool, now_ms: int | None = None) -> None:
        with self._lock:
            now = int(now_ms) if now_ms is not None else int(self._clock())
            self._has_last_ai_observed = False
            if not yielded_by_human and has_end:
                self._last_ended_x, self._last_ended_y, self._has_last_ended_pos, self._last_action_ended_at_ms = int(end_x), int(end_y), True, now
            else:
                self._has_last_ended_pos = False

    def trigger_external_yield(self, now_ms: int | None = None) -> None:
        with self._lock:
            now = int(now_ms) if now_ms is not None else int(self._clock())
            self._last_human_active_at_ms = now
            self._yield_until_ms = max(self._yield_until_ms, now + self._yield_cooldown_ms)
            self._has_last_ai_observed = self._has_last_ended_pos = False

    def effective_profile(self, configured: MotionProfile | None, now_ms: int | None = None) -> MotionProfile:
        base = configured if configured is not None else MotionProfile.NATURAL
        if base is MotionProfile.INSTANT:
            return MotionProfile.INSTANT
        with self._lock:
            now = int(now_ms) if now_ms is not None else int(self._clock())
            if self._last_human_active_at_ms > 0 and now >= self._last_human_active_at_ms and (now - self._last_human_active_at_ms) <= self._co_use_fast_window_ms:
                return MotionProfile.INSTANT
            return base

    def remaining_cooldown_ms(self, now_ms: int | None = None) -> int:
        with self._lock:
            return max(0, self._yield_until_ms - (int(now_ms) if now_ms is not None else int(self._clock())))

    def co_use_remaining_ms(self, now_ms: int | None = None) -> int:
        with self._lock:
            now = int(now_ms) if now_ms is not None else int(self._clock())
            return 0 if (self._last_human_active_at_ms <= 0 or now < self._last_human_active_at_ms) else max(0, self._co_use_fast_window_ms - (now - self._last_human_active_at_ms))

    def reset(self) -> None:
        with self._lock:
            self._yield_until_ms = self._last_human_active_at_ms = self._last_action_ended_at_ms = 0
            self._has_last_ai_observed = self._has_last_ended_pos = False


DEFAULT_SPRING_OMEGA: float = 30.0
MOTION_BLUR_SPEED_THRESHOLD: float = 420.0
MOTION_BLUR_SAMPLES: int = 5
MOTION_BLUR_SHUTTER_SEC: float = 0.022
MOTION_BLUR_MAX_TRAIL_PX: float = 46.0


@dataclass(frozen=True)
class GhostSample:
    dx: float
    dy: float
    alpha: float
    scale: float


@dataclass
class SpringCursor:
    """Analytical critically damped 2D harmonic oscillator (zeta = 1.0, 0% overshoot)."""

    x: float = 0.0
    y: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    target_x: float = 0.0
    target_y: float = 0.0
    omega: float = DEFAULT_SPRING_OMEGA
    initialized: bool = False

    def set_target(self, tx: float, ty: float) -> None:
        self.target_x, self.target_y = float(tx), float(ty)
        if not self.initialized:
            self.x, self.y, self.vx, self.vy, self.initialized = float(tx), float(ty), 0.0, 0.0, True

    def step(self, dt_sec: float) -> None:
        if not self.initialized:
            return
        dt = max(0.0, min(0.1, float(dt_sec)))
        if dt <= 0.0:
            return
        w, e = self.omega, math.exp(-self.omega * dt)
        dx, dy = self.x - self.target_x, self.y - self.target_y
        c2x, c2y = self.vx + w * dx, self.vy + w * dy
        self.x, self.vx = self.target_x + (dx + c2x * dt) * e, (c2x - w * (dx + c2x * dt)) * e
        self.y, self.vy = self.target_y + (dy + c2y * dt) * e, (c2y - w * (dy + c2y * dt)) * e
        if self.distance_to_target() < 0.25 and self.speed() < 8.0:
            self.x, self.y, self.vx, self.vy = self.target_x, self.target_y, 0.0, 0.0

    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)

    def distance_to_target(self) -> float:
        return math.hypot(self.x - self.target_x, self.y - self.target_y)

    def motion_blur_samples(self, count: int = MOTION_BLUR_SAMPLES) -> list[GhostSample]:
        speed = self.speed()
        if speed <= MOTION_BLUR_SPEED_THRESHOLD:
            return []
        n = max(4, min(6, int(count)))
        trail = max(2.5, min(MOTION_BLUR_MAX_TRAIL_PX, (speed - MOTION_BLUR_SPEED_THRESHOLD) * MOTION_BLUR_SHUTTER_SEC))
        intensity = max(0.12, min(1.0, (speed - MOTION_BLUR_SPEED_THRESHOLD) / 1400.0))
        ux, uy = -self.vx / speed, -self.vy / speed
        return [
            GhostSample(ux * trail * (i / n), uy * trail * (i / n), max(0.02, min(0.40, 0.36 * intensity * (1.0 - 0.15 * (i - 1)))), 1.0 - 0.04 * (i / n))
            for i in range(1, n + 1)
        ]
