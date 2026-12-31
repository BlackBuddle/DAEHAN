# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""L4-Adapter: Bounded X11/Wayland/AT-SPI GUI actuator driven by PointerMotionPacer + HumanPointerGuard.

v3.7 capabilities:
- Semantic AT-SPI2 actuation (`atspi_dbus.py`) & GNOME Wayland portal (`wayland_portal.py`).
- `PathStroke` (8 px smooth interpolation), bounded `KeyHold` (<= 5s + Esc/HumanGuard release),
  `WindowManage`, and `PasswordHandoff`.
- Pre-click `roi_diff` TOCTOU abort + 35 ms Solace-window overlap auto-park/restore hook.
- Preserves all public symbols & fail-closed `GuideOnly` / monitor-union invariants.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import shutil
import subprocess
import threading
import time
from typing import Any, Callable, Protocol, Sequence

from .atspi_dbus import AtspiDbusActuator
from .frame_diff import roi_diff
from .models import (
    ALLOWED_MODIFIER_KEYCODES,
    DesktopExecOp,
    MonitorRect,
    MotionProfile,
    SOLACE_MAX_BOUNDED_OPS,
    SOLACE_MAX_KEY_HOLD_MS,
    SOLACE_MAX_KEY_MODIFIERS,
    SOLACE_MAX_SCROLL_DELTA,
    SOLACE_MAX_TYPE_TEXT_CHARS,
    SolaceMode,
    clamp_to_monitor_union,
    is_valid_keycode,
    point_in_monitor_union,
    point_in_rect,
    virtual_bounds,
)
from .motion_core import HumanPointerGuard, PacerStatus, PointerMotionPacer
from .overlay import OverlayController
from .overlay_math import should_park_window
from .x11_backend import (
    X11Backend,
    X11_ESC_KEYCODE,
    X11_EVDEV_KEYCODE_OFFSET,
    probe_x11_libraries,
)

DOUBLE_ESC_WINDOW_MS: int = 450
OVERLAP_PARK_SETTLE_MS: int = 35
PATH_STROKE_STEP_PX: int = 8


class ActuatorBackend(Protocol):
    def query_pointer(self) -> tuple[int, int] | None: ...
    def is_escape_pressed(self) -> bool: ...
    def move_pointer(self, x: int, y: int) -> bool: ...
    def mouse_button(self, button: int, is_press: bool) -> bool: ...
    def key_event(self, linux_keycode: int, is_press: bool) -> bool: ...
    def type_char(self, ch: str) -> bool: ...
    def release_all(self) -> None: ...
    def close(self) -> None: ...


class SimBackend:
    """In-memory simulation backend (`--sim`) with zero OS input injection."""

    def __init__(self, initial_pos: tuple[int, int] = (1500, 500)) -> None:
        self.cursor_x: int = int(initial_pos[0])
        self.cursor_y: int = int(initial_pos[1])
        self.escape_pressed: bool = False
        self.events: list[tuple[str, Any]] = []
        self.pressed_buttons: set[int] = set()
        self.pressed_keys: set[int] = set()
        self.release_all_count: int = 0

    def query_pointer(self) -> tuple[int, int] | None:
        return (self.cursor_x, self.cursor_y)

    def is_escape_pressed(self) -> bool:
        return self.escape_pressed

    def move_pointer(self, x: int, y: int) -> bool:
        self.cursor_x, self.cursor_y = int(x), int(y)
        self.events.append(("move", (self.cursor_x, self.cursor_y)))
        return True

    def mouse_button(self, button: int, is_press: bool) -> bool:
        b = int(button)
        (self.pressed_buttons.add if is_press else self.pressed_buttons.discard)(b)
        self.events.append(("button_down" if is_press else "button_up", b))
        return True

    def key_event(self, linux_keycode: int, is_press: bool) -> bool:
        if not is_valid_keycode(linux_keycode):
            return False
        (self.pressed_keys.add if is_press else self.pressed_keys.discard)(linux_keycode)
        self.events.append(("key_down" if is_press else "key_up", linux_keycode))
        return True

    def type_char(self, ch: str) -> bool:
        self.events.append(("type_char", len(ch)))
        return True

    def release_all(self) -> None:
        self.pressed_buttons.clear()
        self.pressed_keys.clear()
        self.release_all_count += 1
        self.events.append(("release_all", self.release_all_count))

    def close(self) -> None:
        pass


class DoubleEscDetector:
    """Rising-edge Double-Esc detector triggering within DOUBLE_ESC_WINDOW_MS (450 ms)."""

    def __init__(self, window_ms: int = DOUBLE_ESC_WINDOW_MS) -> None:
        self._window_ms = max(100, int(window_ms))
        self._was_down: bool = False
        self._last_press_ms: int = 0

    def update(self, is_down: bool, now_ms: int) -> bool:
        triggered = False
        if is_down and not self._was_down:
            if self._last_press_ms > 0 and (now_ms - self._last_press_ms) <= self._window_ms:
                triggered, self._last_press_ms = True, 0
            else:
                self._last_press_ms = now_ms
        self._was_down = bool(is_down)
        return triggered

    def reset(self) -> None:
        self._was_down = False
        self._last_press_ms = 0


def _coerce_int(val: Any) -> int:
    if val is None or isinstance(val, bool):
        raise ValueError(f"Expected integer, got {val!r}")
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float: {val!r}")
        return int(round(val))
    return int(val)


def _coerce_opt_int(val: Any, default: int) -> int:
    return default if val is None else _coerce_int(val)


def interpolate_stroke_points(points: Sequence[tuple[int, int]], spacing_px: int = PATH_STROKE_STEP_PX) -> list[tuple[int, int]]:
    """Interpolate polyline into evenly spaced (~8 px) smooth stroke waypoints."""
    if not points:
        return []
    step = max(2, int(spacing_px))
    out: list[tuple[int, int]] = [(int(points[0][0]), int(points[0][1]))]
    for i in range(1, len(points)):
        x0, y0 = out[-1]
        x1, y1 = int(points[i][0]), int(points[i][1])
        dist = math.hypot(x1 - x0, y1 - y0)
        n_segs = max(1, int(math.ceil(dist / float(step))))
        for s in range(1, n_segs + 1):
            u = s / float(n_segs)
            out.append((int(round(x0 + (x1 - x0) * u)), int(round(y0 + (y1 - y0) * u))))
    return out


@dataclass
class ActuationReport:
    status: str  # "OK" | "BLOCKED_GUIDE_ONLY" | "BLOCKED_INVALID" | "PREEMPTED" | "ABORTED_TOCTOU_STALE" | "PASSWORD_HANDOFF" | "FAILED"
    executed_ops: int = 0
    preempt_reason: str | None = None
    error: str | None = None
    effective_profile: MotionProfile = MotionProfile.NATURAL
    release_all_invoked: bool = False
    parked_window_count: int = 0
    log_entries: list[str] = field(default_factory=list)


class SolaceActuator:
    """High-level bounded GUI executor combining PointerMotionPacer, HumanPointerGuard,
    double-Esc preemption, AT-SPI2 semantic actuation, ROI TOCTOU check, and overlap auto-parking.
    """

    def __init__(
        self,
        monitors: list[MonitorRect] | None = None,
        backend: ActuatorBackend | None = None,
        guard: HumanPointerGuard | None = None,
        pacer: PointerMotionPacer | None = None,
        overlay: OverlayController | None = None,
        atspi_actuator: AtspiDbusActuator | None = None,
        sim: bool = False,
        on_preempt: Callable[[str], None] | None = None,
        clock_ms: Callable[[], int] | None = None,
        sleeper_ms: Callable[[int], None] | None = None,
        park_window_cb: Callable[[], None] | None = None,
        restore_window_cb: Callable[[], None] | None = None,
    ) -> None:
        self.monitors: list[MonitorRect] = monitors if monitors else MonitorRect.reference_dual()
        self.sim: bool = bool(sim)
        self._backend_lock = threading.Lock()
        self._backend: ActuatorBackend | None = backend if backend is not None else (SimBackend() if self.sim else None)
        self._clock_ms = clock_ms if clock_ms is not None else (lambda: int(time.monotonic() * 1000.0))
        self._sleeper_ms = sleeper_ms if sleeper_ms is not None else (
            (lambda _ms: None) if self.sim else (lambda ms: time.sleep(ms / 1000.0) if ms > 0 else None)
        )
        self.guard: HumanPointerGuard = guard if guard is not None else HumanPointerGuard(clock=self._clock_ms)
        self.pacer: PointerMotionPacer = pacer if pacer is not None else PointerMotionPacer(
            sleeper=(lambda _ms: None) if self.sim else None
        )
        self.overlay: OverlayController | None = overlay
        self.atspi_actuator: AtspiDbusActuator | None = atspi_actuator
        self._on_preempt = on_preempt
        self._park_window_cb = park_window_cb
        self._restore_window_cb = restore_window_cb
        self._abort_event = threading.Event()
        self._abort_reason: str | None = None
        self._double_esc = DoubleEscDetector()
        self._solace_bounds: tuple[int, int, int, int] | None = None
        self._actuating = threading.Event()

    @property
    def is_actuating(self) -> bool:
        return self._actuating.is_set()

    @property
    def backend(self) -> ActuatorBackend:
        return self._ensure_backend()

    @backend.setter
    def backend(self, value: ActuatorBackend | None) -> None:
        with self._backend_lock:
            self._backend = value

    def set_window_park_hooks(
        self, park_cb: Callable[[], None] | None, restore_cb: Callable[[], None] | None
    ) -> None:
        self._park_window_cb = park_cb
        self._restore_window_cb = restore_cb

    def _ensure_backend(self) -> ActuatorBackend:
        with self._backend_lock:
            if self._backend is None:
                self._backend = SimBackend() if self.sim else X11Backend()
            return self._backend

    def release_all(self) -> None:
        with self._backend_lock:
            b = self._backend
        if b is not None:
            b.release_all()

    def close(self) -> None:
        with self._backend_lock:
            b = self._backend
            self._backend = None
        if b is not None:
            b.close()
        if self.atspi_actuator is not None:
            self.atspi_actuator.close()

    def set_solace_window_bounds(self, bounds: tuple[int, int, int, int] | None) -> None:
        self._solace_bounds = bounds

    def request_abort(self, reason: str = "estop", notify_preempt: bool = True) -> None:
        self._abort_reason = reason
        self._abort_event.set()
        self.guard.trigger_external_yield(now_ms=self._clock_ms())
        self.release_all()
        if self.overlay is not None:
            self.overlay.clear_all()
        if notify_preempt and self._on_preempt is not None:
            self._on_preempt(reason)

    def clear_abort(self) -> None:
        self._abort_event.clear()
        self._abort_reason = None
        self._double_esc.reset()

    def _to_norm(self, x: int, y: int) -> tuple[float, float]:
        vx, vy, vw, vh = virtual_bounds(self.monitors)
        return (max(0.0, min(1.0, (x - vx) / float(max(1, vw - 1)))), max(0.0, min(1.0, (y - vy) / float(max(1, vh - 1)))))

    def _from_norm_clamped(self, nx: float, ny: float) -> tuple[int, int]:
        vx, vy, vw, vh = virtual_bounds(self.monitors)
        rx, ry = vx + int(round(nx * max(1, vw - 1))), vy + int(round(ny * max(1, vh - 1)))
        clamped = clamp_to_monitor_union(self.monitors, rx, ry)
        return (clamped[0], clamped[1]) if clamped is not None else (rx, ry)

    def _validate_target_point(self, x: int, y: int) -> tuple[str | None, bool]:
        """Return `(error_or_none, needs_park)`. Fail-closed if inside Solace window without park hooks."""
        if not point_in_monitor_union(self.monitors, x, y):
            return (f"좌표 ({x}, {y})가 활성 모니터 합집합 범위를 벗어났습니다", False)
        if should_park_window(self._solace_bounds, (x, y), margin=4):
            if self._park_window_cb is not None and self._restore_window_cb is not None:
                return (None, True)
            if point_in_rect(self._solace_bounds, x, y):
                return (f"좌표 ({x}, {y})가 Solace 자체 창 내부여서 차단되었습니다", False)
        return (None, False)

    def _check_preemption_mid_action(self) -> bool:
        if self._abort_event.is_set():
            return True
        with self._backend_lock:
            backend = self._backend
        if backend is None:
            return False
        now = self._clock_ms()
        if self._double_esc.update(backend.is_escape_pressed(), now):
            self.request_abort("double_esc")
            return True
        cur = backend.query_pointer()
        if cur is not None:
            decision = self.guard.check_mid_action_yield(cur[0], cur[1], True, now_ms=now)
            if decision.yielded:
                self.request_abort(decision.reason or "human_pointer_yield")
                return True
        return False

    def _check_pre_click_roi_toctou(
        self,
        x: int,
        y: int,
        baseline_luma: Sequence[int] | None,
        live_luma_fn: Callable[[], Sequence[int] | None] | None,
    ) -> bool:
        if baseline_luma is None or live_luma_fn is None:
            return False
        curr_luma = live_luma_fn()
        if curr_luma is None:
            return False
        nx, ny = self._to_norm(x, y)
        res = roi_diff(baseline_luma, curr_luma, int(round(nx * 1000)), int(round(ny * 1000)))
        return res.stale

    def execute_ops(
        self,
        ops: list[DesktopExecOp],
        mode: SolaceMode,
        configured_profile: MotionProfile = MotionProfile.NATURAL,
        *,
        baseline_luma: Sequence[int] | None = None,
        live_luma_fn: Callable[[], Sequence[int] | None] | None = None,
    ) -> ActuationReport:
        """Execute validated DesktopExecOp sequence with strict safety, TOCTOU, park/restore & preemption checks."""
        if mode is SolaceMode.GUIDE_ONLY:
            return ActuationReport("BLOCKED_GUIDE_ONLY", 0, error="보기만 (안내) 모드에서는 OS 입력 조작이 구조적으로 차단됩니다")
        if len(ops) > SOLACE_MAX_BOUNDED_OPS:
            return ActuationReport("BLOCKED_INVALID", 0, error=f"단일 실행 한도({SOLACE_MAX_BOUNDED_OPS}) 초과")
        try:
            backend = self._ensure_backend()
        except (OSError, RuntimeError) as exc:
            return ActuationReport("FAILED", 0, error=f"백엔드 초기화 실패: {exc}", effective_profile=configured_profile)

        self.clear_abort()
        now = self._clock_ms()
        cur = backend.query_pointer()
        if cur is not None:
            pre = self.guard.check_before_action(cur[0], cur[1], True, now_ms=now)
            if pre.yielded:
                return ActuationReport("PREEMPTED", 0, preempt_reason=pre.reason, effective_profile=MotionProfile.INSTANT)
            self.pacer.set_last_position(*self._to_norm(cur[0], cur[1]))

        eff_profile = self.guard.effective_profile(configured_profile, now_ms=now)
        executed = 0
        parked_count = 0
        logs: list[str] = []

        def _move_norm(nx: float, ny: float) -> bool:
            if self._check_preemption_mid_action():
                return False
            px, py = self._from_norm_clamped(nx, ny)
            ok = backend.move_pointer(px, py)
            if ok:
                obs = backend.query_pointer() or (px, py)
                self.guard.record_ai_move_observed(obs[0], obs[1], True)
                if self.overlay is not None:
                    self.overlay.send_cursor_event("move", coord=obs)
            return ok

        def _with_optional_park(needs_park: bool, fn: Callable[[], PacerStatus]) -> PacerStatus:
            nonlocal parked_count
            if not needs_park or self._park_window_cb is None or self._restore_window_cb is None:
                return fn()
            self._park_window_cb()
            parked_count += 1
            try:
                self._sleeper_ms(OVERLAP_PARK_SETTLE_MS)
                return fn()
            finally:
                self._restore_window_cb()

        self._actuating.set()
        try:
            for op in ops:
                if self._check_preemption_mid_action():
                    return ActuationReport("PREEMPTED", executed, self._abort_reason or "human_pointer_yield", effective_profile=eff_profile, release_all_invoked=True, parked_window_count=parked_count, log_entries=logs)
                kind = op.op
                p = op.params if isinstance(op.params, dict) else {}

                if kind == "ReleaseAll":
                    backend.release_all()
                    executed += 1
                    logs.append("모든 입력 해제 (ReleaseAll)")
                elif kind == "PasswordHandoff":
                    backend.release_all()
                    reason = str(p.get("reason_ko") or "비밀번호 입력을 사용자에게 인계합니다.")
                    return ActuationReport("PASSWORD_HANDOFF", executed, error=reason, effective_profile=eff_profile, release_all_invoked=True, parked_window_count=parked_count, log_entries=logs)
                elif kind == "SemanticAtspi":
                    if self.atspi_actuator is not None:
                        act = str(p.get("action") or "do_action").strip().lower()
                        svc, dpath = str(p.get("dbus_service") or ""), str(p.get("dbus_path") or "")
                        if act == "set_text":
                            sres = self.atspi_actuator.set_text_contents(svc, dpath, str(p.get("text_utf8") or ""))
                        elif act == "set_value":
                            sres = self.atspi_actuator.set_current_value(svc, dpath, float(p.get("value", 0.0)))
                        else:
                            sres = self.atspi_actuator.do_action(svc, dpath, _coerce_opt_int(p.get("action_index"), 0))
                        if sres.ok:
                            executed += 1
                            logs.append(f"AT-SPI 의미 동작 ({act})")
                            continue
                    return ActuationReport("FAILED", executed, error="AT-SPI 의미 동작 실패", effective_profile=eff_profile, parked_window_count=parked_count, log_entries=logs)
                elif kind == "PointerMove":
                    try:
                        x = _coerce_int(p["x_px"] if "x_px" in p else p.get("x"))
                        y = _coerce_int(p["y_px"] if "y_px" in p else p.get("y"))
                    except (TypeError, ValueError) as exc:
                        return ActuationReport("BLOCKED_INVALID", executed, error=f"잘못된 PointerMove 좌표: {exc}", effective_profile=eff_profile)
                    err, needs_park = self._validate_target_point(x, y)
                    if err:
                        return ActuationReport("BLOCKED_INVALID", executed, error=err, effective_profile=eff_profile)
                    tx, ty = self._to_norm(x, y)
                    st = _with_optional_park(needs_park, lambda: self.pacer.glide_to(eff_profile, tx, ty, _move_norm, self._check_preemption_mid_action))
                    if st is not PacerStatus.OK:
                        return ActuationReport("PREEMPTED" if st is PacerStatus.ABORTED else "FAILED", executed, self._abort_reason, error=None if st is PacerStatus.ABORTED else "PointerMove 실패", effective_profile=eff_profile, release_all_invoked=(st is PacerStatus.ABORTED), parked_window_count=parked_count)
                    executed += 1
                    logs.append(f"포인터 이동 ({x}, {y})")
                elif kind in ("ButtonClick", "Click"):
                    try:
                        btn = max(1, min(3, _coerce_opt_int(p.get("button"), 1)))
                        taps = max(1, min(3, _coerce_opt_int(p.get("tap_count"), 1)))
                    except (TypeError, ValueError) as exc:
                        return ActuationReport("BLOCKED_INVALID", executed, error=f"잘못된 Click 매개변수: {exc}", effective_profile=eff_profile)
                    has_explicit = any(p.get(k) is not None for k in ("x_px", "x", "y_px", "y"))
                    if has_explicit:
                        try:
                            x = _coerce_int(p["x_px"] if p.get("x_px") is not None else p.get("x"))
                            y = _coerce_int(p["y_px"] if p.get("y_px") is not None else p.get("y"))
                        except (TypeError, ValueError) as exc:
                            return ActuationReport("BLOCKED_INVALID", executed, error=f"잘못된 Click 좌표: {exc}", effective_profile=eff_profile)
                    else:
                        c = backend.query_pointer()
                        if c is None:
                            return ActuationReport("FAILED", executed, error="현재 포인터 좌표 조회 실패", effective_profile=eff_profile)
                        x, y = c
                    err, needs_park = self._validate_target_point(x, y)
                    if err:
                        return ActuationReport("BLOCKED_INVALID", executed, error=err, effective_profile=eff_profile)
                    if self._check_pre_click_roi_toctou(x, y, baseline_luma, live_luma_fn):
                        return ActuationReport("ABORTED_TOCTOU_STALE", executed, error=f"클릭 직전 화면 영역 변경(TOCTOU) 감지 ({x}, {y})", effective_profile=eff_profile, parked_window_count=parked_count, log_entries=logs)
                    tx, ty = self._to_norm(x, y)

                    def _on_down(tap_idx: int, _btn: int = btn, _x: int = x, _y: int = y) -> bool:
                        if tap_idx == 0 and self.overlay is not None:
                            self.overlay.send_cursor_event("click", coord=(_x, _y))
                        return backend.mouse_button(_btn, True)

                    st = _with_optional_park(
                        needs_park,
                        lambda: self.pacer.click(eff_profile, tx, ty, taps, _move_norm, _on_down, lambda _btn=btn: backend.mouse_button(_btn, False), self._check_preemption_mid_action),
                    )
                    if st is not PacerStatus.OK:
                        return ActuationReport("PREEMPTED" if st is PacerStatus.ABORTED else "FAILED", executed, self._abort_reason, error=None if st is PacerStatus.ABORTED else "Click 실패", effective_profile=eff_profile, release_all_invoked=(st is PacerStatus.ABORTED), parked_window_count=parked_count)
                    executed += 1
                    logs.append(f"클릭 ({x}, {y}) button={btn} x{taps}")
                elif kind == "Drag":
                    try:
                        sx, sy = _coerce_int(p.get("start_x_px")), _coerce_int(p.get("start_y_px"))
                        ex, ey = _coerce_int(p.get("end_x_px")), _coerce_int(p.get("end_y_px"))
                        btn = max(1, min(3, _coerce_opt_int(p.get("button"), 1)))
                    except (TypeError, ValueError) as exc:
                        return ActuationReport("BLOCKED_INVALID", executed, error=f"잘못된 Drag 매개변수: {exc}", effective_profile=eff_profile)
                    need_park_any = False
                    for cx, cy in ((sx, sy), (ex, ey)):
                        err, np_flag = self._validate_target_point(cx, cy)
                        if err:
                            return ActuationReport("BLOCKED_INVALID", executed, error=err, effective_profile=eff_profile)
                        need_park_any = need_park_any or np_flag
                    nsx, nsy = self._to_norm(sx, sy)
                    nex, ney = self._to_norm(ex, ey)
                    st = _with_optional_park(
                        need_park_any,
                        lambda: self.pacer.drag(eff_profile, nsx, nsy, nex, ney, _move_norm, lambda _b=btn: backend.mouse_button(_b, True), lambda _b=btn: backend.mouse_button(_b, False), self._check_preemption_mid_action),
                    )
                    if st is not PacerStatus.OK:
                        return ActuationReport("PREEMPTED" if st is PacerStatus.ABORTED else "FAILED", executed, self._abort_reason, error=None if st is PacerStatus.ABORTED else "Drag 실패", effective_profile=eff_profile, release_all_invoked=(st is PacerStatus.ABORTED), parked_window_count=parked_count)
                    executed += 1
                    logs.append(f"드래그 ({sx},{sy}) -> ({ex},{ey})")
                elif kind == "PathStroke":
                    raw_pts = p.get("points")
                    if not isinstance(raw_pts, (list, tuple)) or len(raw_pts) < 2:
                        return ActuationReport("BLOCKED_INVALID", executed, error="PathStroke는 최소 2개 좌표 필요", effective_profile=eff_profile)
                    try:
                        pts = [(_coerce_int(pt[0]), _coerce_int(pt[1])) for pt in raw_pts]
                        btn = max(1, min(3, _coerce_opt_int(p.get("button"), 1)))
                        spacing = max(2, _coerce_opt_int(p.get("spacing_px"), PATH_STROKE_STEP_PX))
                    except (TypeError, ValueError, IndexError) as exc:
                        return ActuationReport("BLOCKED_INVALID", executed, error=f"잘못된 PathStroke 좌표: {exc}", effective_profile=eff_profile)
                    for cx, cy in pts:
                        err, _ = self._validate_target_point(cx, cy)
                        if err:
                            return ActuationReport("BLOCKED_INVALID", executed, error=err, effective_profile=eff_profile)
                    dense = interpolate_stroke_points(pts, spacing_px=spacing)
                    pressed = False
                    try:
                        if not _move_norm(*self._to_norm(dense[0][0], dense[0][1])):
                            return ActuationReport("PREEMPTED", executed, self._abort_reason, effective_profile=eff_profile, release_all_invoked=True)
                        if not backend.mouse_button(btn, True):
                            return ActuationReport("FAILED", executed, error="PathStroke press 실패", effective_profile=eff_profile)
                        pressed = True
                        for px, py in dense[1:]:
                            if not _move_norm(*self._to_norm(px, py)):
                                return ActuationReport("PREEMPTED", executed, self._abort_reason, effective_profile=eff_profile, release_all_invoked=True)
                    finally:
                        if pressed:
                            backend.mouse_button(btn, False)
                    executed += 1
                    logs.append(f"경로 스트로크 ({len(dense)} pts)")
                elif kind == "KeyTap":
                    try:
                        kc = _coerce_int(p.get("keycode"))
                    except (TypeError, ValueError) as exc:
                        return ActuationReport("BLOCKED_INVALID", executed, error=f"잘못된 KeyTap 키코드: {exc}", effective_profile=eff_profile)
                    if not is_valid_keycode(kc):
                        return ActuationReport("BLOCKED_INVALID", executed, error=f"차단된 키코드: {kc}", effective_profile=eff_profile)
                    if hasattr(backend, "restore_external_window_focus"):
                        backend.restore_external_window_focus()
                    if self.overlay is not None:
                        self.overlay.send_cursor_event("key", coord=backend.query_pointer(), label=f"key:{kc}")
                    pressed = False
                    try:
                        if not backend.key_event(kc, True):
                            return ActuationReport("FAILED", executed, error="KeyTap 실패", effective_profile=eff_profile)
                        pressed = True
                    finally:
                        if pressed:
                            backend.key_event(kc, False)
                    executed += 1
                    logs.append(f"키 입력 (keycode={kc})")
                elif kind == "KeyHold":
                    try:
                        kc = _coerce_int(p.get("keycode"))
                        dur_ms = _coerce_int(p.get("duration_ms"))
                    except (TypeError, ValueError) as exc:
                        return ActuationReport("BLOCKED_INVALID", executed, error=f"잘못된 KeyHold 매개변수: {exc}", effective_profile=eff_profile)
                    if not is_valid_keycode(kc) or dur_ms <= 0 or dur_ms > SOLACE_MAX_KEY_HOLD_MS:
                        return ActuationReport("BLOCKED_INVALID", executed, error=f"허용 범위 초과 KeyHold (<= {SOLACE_MAX_KEY_HOLD_MS} ms)", effective_profile=eff_profile)
                    if hasattr(backend, "restore_external_window_focus"):
                        backend.restore_external_window_focus()
                    pressed = False
                    try:
                        if not backend.key_event(kc, True):
                            return ActuationReport("FAILED", executed, error="KeyHold 시작 실패", effective_profile=eff_profile)
                        pressed = True
                        rem = dur_ms
                        while rem > 0:
                            if self._check_preemption_mid_action():
                                return ActuationReport("PREEMPTED", executed, self._abort_reason, effective_profile=eff_profile, release_all_invoked=True)
                            step_ms = min(20, rem)
                            self._sleeper_ms(step_ms)
                            rem -= step_ms
                    finally:
                        if pressed:
                            backend.key_event(kc, False)
                    executed += 1
                    logs.append(f"키 길게 누르기 (keycode={kc}, {dur_ms} ms)")
                elif kind == "KeyCombo":
                    try:
                        raw_mods = p.get("modifiers")
                        if not isinstance(raw_mods, (list, tuple)):
                            raise ValueError("modifiers must be a list")
                        mods = [_coerce_int(m) for m in raw_mods]
                        kc = _coerce_int(p.get("keycode"))
                    except (TypeError, ValueError) as exc:
                        return ActuationReport("BLOCKED_INVALID", executed, error=f"잘못된 조합키 매개변수: {exc}", effective_profile=eff_profile)
                    if not mods or len(mods) > SOLACE_MAX_KEY_MODIFIERS or any(m not in ALLOWED_MODIFIER_KEYCODES for m in mods) or not is_valid_keycode(kc):
                        return ActuationReport("BLOCKED_INVALID", executed, error="허용되지 않은 조합키", effective_profile=eff_profile)
                    if hasattr(backend, "restore_external_window_focus"):
                        backend.restore_external_window_focus()
                    pressed_mods: list[int] = []
                    kc_pressed = False
                    try:
                        for m in mods:
                            if not backend.key_event(m, True):
                                return ActuationReport("FAILED", executed, error="조합키 modifier 실패", effective_profile=eff_profile)
                            pressed_mods.append(m)
                        if not backend.key_event(kc, True):
                            return ActuationReport("FAILED", executed, error="조합키 실행 실패", effective_profile=eff_profile)
                        kc_pressed = True
                    finally:
                        if kc_pressed:
                            backend.key_event(kc, False)
                        for m in reversed(pressed_mods):
                            backend.key_event(m, False)
                    executed += 1
                    logs.append(f"조합키 ({len(mods)} mods + {kc})")
                elif kind == "TypeText":
                    if "text_utf8" in p and p["text_utf8"] is None:
                        return ActuationReport("BLOCKED_INVALID", executed, error="잘못된 TypeText 값: None", effective_profile=eff_profile)
                    text, pw = str(p.get("text_utf8", "")), bool(p.get("password_field", False))
                    if len(text) > SOLACE_MAX_TYPE_TEXT_CHARS:
                        return ActuationReport("BLOCKED_INVALID", executed, error="TypeText 최대 길이(512) 초과", effective_profile=eff_profile)
                    if hasattr(backend, "restore_external_window_focus"):
                        backend.restore_external_window_focus()
                    if self.overlay is not None:
                        self.overlay.send_cursor_event("typing", coord=backend.query_pointer(), password=pw)
                    if hasattr(backend, "type_text"):
                        if self._check_preemption_mid_action():
                            return ActuationReport("PREEMPTED", executed, self._abort_reason, effective_profile=eff_profile, release_all_invoked=True)
                        if not backend.type_text(text, password_field=pw):
                            return ActuationReport("FAILED", executed, error="문자 입력 실패", effective_profile=eff_profile)
                    else:
                        for ch in text:
                            if self._check_preemption_mid_action():
                                return ActuationReport("PREEMPTED", executed, self._abort_reason, effective_profile=eff_profile, release_all_invoked=True)
                            if not backend.type_char(ch):
                                return ActuationReport("FAILED", executed, error="문자 입력 실패", effective_profile=eff_profile)
                    executed += 1
                    logs.append("비밀번호 입력 (••••)" if pw else f"텍스트 입력 ({len(text)}자)")
                elif kind == "Scroll":
                    try:
                        x = _coerce_int(p["x_px"] if "x_px" in p else p.get("x"))
                        y = _coerce_int(p["y_px"] if "y_px" in p else p.get("y"))
                        dx, dy = _coerce_opt_int(p.get("delta_x"), 0), _coerce_opt_int(p.get("delta_y"), 0)
                    except (TypeError, ValueError) as exc:
                        return ActuationReport("BLOCKED_INVALID", executed, error=f"잘못된 Scroll 매개변수: {exc}", effective_profile=eff_profile)
                    err, needs_park = self._validate_target_point(x, y)
                    if err:
                        return ActuationReport("BLOCKED_INVALID", executed, error=err, effective_profile=eff_profile)
                    if abs(dx) > SOLACE_MAX_SCROLL_DELTA or abs(dy) > SOLACE_MAX_SCROLL_DELTA:
                        return ActuationReport("BLOCKED_INVALID", executed, error="Scroll delta 한도(12) 초과", effective_profile=eff_profile)
                    tx, ty = self._to_norm(x, y)
                    st = _with_optional_park(needs_park, lambda: self.pacer.glide_to(eff_profile, tx, ty, _move_norm, self._check_preemption_mid_action))
                    if st is not PacerStatus.OK:
                        return ActuationReport("PREEMPTED" if st is PacerStatus.ABORTED else "FAILED", executed, self._abort_reason, effective_profile=eff_profile)
                    for button, count in ((4 if dy > 0 else 5, abs(dy)), (6 if dx < 0 else 7, abs(dx))):
                        for _ in range(count):
                            if self._check_preemption_mid_action():
                                return ActuationReport("PREEMPTED", executed, self._abort_reason, effective_profile=eff_profile, release_all_invoked=True)
                            pressed = False
                            try:
                                if not backend.mouse_button(button, True):
                                    return ActuationReport("FAILED", executed, error="Scroll 실패", effective_profile=eff_profile)
                                pressed = True
                            finally:
                                if pressed:
                                    backend.mouse_button(button, False)
                    executed += 1
                    logs.append(f"스크롤 ({x}, {y}) dx={dx} dy={dy}")
                elif kind == "WindowManage":
                    act = str(p.get("action") or "").strip().lower()
                    if act not in ("focus", "minimize", "maximize", "restore", "close", "move"):
                        return ActuationReport("BLOCKED_INVALID", executed, error=f"알 수 없는 WindowManage 동작: {act}", effective_profile=eff_profile)
                    if not self.sim:
                        wmctrl = shutil.which("wmctrl")
                        title = str(p.get("title_pattern") or "").strip()
                        if wmctrl and title and act == "focus":
                            subprocess.run([wmctrl, "-a", title], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2.0, check=False)
                    executed += 1
                    logs.append(f"창 제어 ({act})")
                else:
                    return ActuationReport("BLOCKED_INVALID", executed, error=f"알 수 없는 동작: {kind}", effective_profile=eff_profile)

            end_cur = backend.query_pointer()
            if end_cur is not None:
                self.guard.on_action_finished(end_cur[0], end_cur[1], True, yielded_by_human=False, now_ms=self._clock_ms())
            return ActuationReport("OK", executed, effective_profile=eff_profile, parked_window_count=parked_count, log_entries=logs)
        finally:
            self._actuating.clear()
            if self._abort_event.is_set():
                self.release_all()
