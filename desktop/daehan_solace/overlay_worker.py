# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Isolated GTK3 + Cairo click-through multi-monitor overlay worker for DAEHAN Solace.

CRITICAL ISOLATION INVARIANT:
- This module imports ONLY `Gtk 3.0` + `cairo` (NEVER `Gtk 4.0`).
- Runs as a dedicated child process communicating via UTF-8 JSON-lines over stdin/stdout.
- Also provides pure-Python `OverlaySceneState` and `--headless` mode for deterministic
  cross-platform tests on Windows and headless Linux.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
import queue
import signal
import sys
import threading
import time
from typing import Any

from .models import (
    MonitorRect,
    REDACTED_MASK,
    clamp_to_monitor_union,
    virtual_bounds,
)
from .overlay_cairo import OpticalReticleState, render_cairo_scene
from .pointer_motion import (
    OverlayEvent,
    OverlaySlotPool,
    sanitize_badge,
)

MAX_JSON_LINE_BYTES: int = 65_536
TICK_INTERVAL_MS: int = 16  # 60 Hz active animation loop; stopped at 0% idle CPU when inactive


class _Gtk3InitError(RuntimeError):
    """Raised ONLY before emitting `ready` so main() can safely fall back to headless."""


def _safe_round_int(val: Any) -> int:
    if val is None or isinstance(val, bool):
        raise ValueError(f"Expected finite number, got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite number rejected: {val!r}")
    return int(round(f))


def _read_bounded_stdin_line(stream: Any, max_bytes: int = MAX_JSON_LINE_BYTES) -> bytes | None:
    """Read one UTF-8 line bounded to `max_bytes` bytes without buffering unbounded lines in RAM."""
    chunk = stream.readline(max_bytes + 1)
    if not chunk:
        return None
    if len(chunk) > max_bytes:
        if not chunk.endswith(b"\n"):
            while True:
                discard = stream.readline(max_bytes)
                if not discard or discard.endswith(b"\n"):
                    break
        return b""
    return chunk


@dataclass
class SomMarkVisual:
    mark_id: int
    bounds: tuple[int, int, int, int]
    label: str
    is_password: bool = False


@dataclass
class SpotlightVisual:
    mark_id: int | None
    bounds: tuple[int, int, int, int]
    caption: str
    step_ordinal: int = 1


@dataclass
class ArrowVisual:
    from_px: tuple[int, int]
    to_px: tuple[int, int]
    label: str | None = None


class OverlaySceneState:
    """Pure scene & JSON-lines command processor shared by GTK3/Cairo and headless modes."""

    def __init__(self, monitors: list[MonitorRect] | None = None) -> None:
        self.monitors: list[MonitorRect] = monitors if monitors else MonitorRect.reference_dual()
        self.pool: OverlaySlotPool = OverlaySlotPool()
        self.reticle: OpticalReticleState = OpticalReticleState()
        self.marks: list[SomMarkVisual] = []
        self.spotlights: list[SpotlightVisual] = []
        self.arrows: list[ArrowVisual] = []
        self.hud_mode: str = "GUIDE"
        self.hud_visible: bool = False
        self.shutdown_requested: bool = False

    def bounding_rect(self) -> tuple[int, int, int, int]:
        return virtual_bounds(self.monitors)

    def primary_monitor(self) -> MonitorRect:
        for m in self.monitors:
            if m.is_primary:
                return m
        return self.monitors[0]

    def has_visuals(self) -> bool:
        return (
            self.pool.any_needs_tick()
            or bool(self.marks)
            or bool(self.spotlights)
            or bool(self.arrows)
            or self.hud_visible
        )

    def needs_tick(self) -> bool:
        """Return True ONLY when spring/ripple/fade/breath animations require 60 Hz timer ticks."""
        return self.pool.any_needs_tick()

    def step(self, dt_ms: float) -> None:
        self.pool.step(dt_ms)
        self.reticle.step(dt_ms)
        slots = self.pool.active_slots()
        if slots and slots[0].core.cursor.initialized:
            self.reticle.record_pointer(slots[0].core.cursor.x, slots[0].core.cursor.y)

    def clear_all(self) -> None:
        self.pool.force_hide_all()
        self.reticle.reset()
        self.marks.clear()
        self.spotlights.clear()
        self.arrows.clear()
        self.hud_visible = False

    def _clamp_point(self, px: int, py: int) -> tuple[int, int]:
        clamped = clamp_to_monitor_union(self.monitors, int(px), int(py))
        if clamped is not None:
            return (clamped[0], clamped[1])
        m = self.primary_monitor()
        return m.clamp_px(int(px), int(py))

    def _clamp_bounds(self, raw: list[Any] | tuple[Any, ...]) -> tuple[int, int, int, int]:
        bx = _safe_round_int(raw[0])
        by = _safe_round_int(raw[1])
        bw = max(4, _safe_round_int(raw[2]))
        bh = max(4, _safe_round_int(raw[3]))
        cx, cy = self._clamp_point(bx + bw // 2, by + bh // 2)
        return (cx - bw // 2, cy - bh // 2, bw, bh)

    def process_command(self, cmd: dict[str, Any]) -> dict[str, Any] | None:
        op = str(cmd.get("op", "")).strip().lower()
        if op == "ping":
            return {
                "event": "pong",
                "seq": _safe_round_int(cmd.get("seq", 0)),
                "active_slots": len(self.pool.active_slots()),
                "needs_tick": self.needs_tick(),
                "marks": len(self.marks),
                "spotlights": len(self.spotlights),
            }
        if op == "set_monitors":
            raw_mons = cmd.get("monitors")
            if not isinstance(raw_mons, list):
                return None
            parsed = [MonitorRect.from_dict(m) for m in raw_mons if isinstance(m, dict)]
            if parsed:
                self.monitors = parsed
            return None
        if op == "set_hud":
            self.hud_mode = str(cmd.get("mode", "GUIDE"))[:24]
            self.hud_visible = bool(cmd.get("visible", True))
            return None
        if op == "cursor_event":
            ev_dict = dict(cmd)
            if isinstance(ev_dict.get("coord"), (list, tuple)) and len(ev_dict["coord"]) == 2:
                cx, cy = self._clamp_point(
                    _safe_round_int(ev_dict["coord"][0]),
                    _safe_round_int(ev_dict["coord"][1]),
                )
                ev_dict["coord"] = [cx, cy]
            if isinstance(ev_dict.get("bounds"), (list, tuple)) and len(ev_dict["bounds"]) == 4:
                ev_dict["bounds"] = list(self._clamp_bounds(ev_dict["bounds"]))
            ev = OverlayEvent.from_dict(ev_dict)
            if ev.coord is None and ev.bounds is None and ev.kind.value in ("typing", "key", "thinking", "read"):
                pm = self.primary_monitor()
                ev_dict["coord"] = [pm.x + pm.width // 2, pm.y + pm.height // 2]
                ev = OverlayEvent.from_dict(ev_dict)
            self.pool.apply(ev)
            if ev.coord is not None:
                self.reticle.record_pointer(float(ev.coord[0]), float(ev.coord[1]))
            if ev.kind.value != "hide":
                self.hud_visible = True
            return None
        if op == "show_marks":
            raw_marks = cmd.get("marks")
            if not isinstance(raw_marks, list):
                return None
            new_marks: list[SomMarkVisual] = []
            for item in raw_marks[:64]:
                if not isinstance(item, dict):
                    continue
                raw_b = item.get("bounds")
                if not isinstance(raw_b, (list, tuple)) or len(raw_b) != 4:
                    continue
                is_pw = bool(item.get("is_password", False))
                lbl = REDACTED_MASK if is_pw else (sanitize_badge(str(item.get("label", ""))) or "")
                new_marks.append(
                    SomMarkVisual(
                        mark_id=max(1, min(64, _safe_round_int(item.get("mark_id", len(new_marks) + 1)))),
                        bounds=self._clamp_bounds(raw_b),
                        label=lbl,
                        is_password=is_pw,
                    )
                )
            self.marks = new_marks
            if self.marks:
                self.hud_visible = True
            return None
        if op == "spotlight":
            raw_b = cmd.get("bounds")
            if isinstance(raw_b, (list, tuple)) and len(raw_b) == 4:
                cap = sanitize_badge(str(cmd.get("caption", ""))) or ""
                if len(self.spotlights) >= 8:
                    self.spotlights.pop(0)
                self.spotlights.append(
                    SpotlightVisual(
                        mark_id=_safe_round_int(cmd["mark_id"]) if cmd.get("mark_id") is not None else None,
                        bounds=self._clamp_bounds(raw_b),
                        caption=cap,
                        step_ordinal=max(1, _safe_round_int(cmd.get("step_ordinal", 1))),
                    )
                )
                self.hud_visible = True
            return None
        if op == "arrow":
            raw_from = cmd.get("from_px")
            raw_to = cmd.get("to_px")
            if (
                isinstance(raw_from, (list, tuple))
                and len(raw_from) == 2
                and isinstance(raw_to, (list, tuple))
                and len(raw_to) == 2
            ):
                fx, fy = self._clamp_point(_safe_round_int(raw_from[0]), _safe_round_int(raw_from[1]))
                tx, ty = self._clamp_point(_safe_round_int(raw_to[0]), _safe_round_int(raw_to[1]))
                lbl = sanitize_badge(cmd.get("label")) if isinstance(cmd.get("label"), str) else None
                if len(self.arrows) >= 8:
                    self.arrows.pop(0)
                self.arrows.append(ArrowVisual(from_px=(fx, fy), to_px=(tx, ty), label=lbl))
                self.hud_visible = True
            return None
        if op == "clear_all":
            self.clear_all()
            return None
        if op == "shutdown":
            self.clear_all()
            self.shutdown_requested = True
            return {"event": "exiting", "reason": "shutdown"}
        return None


def _emit_json(obj: dict[str, Any]) -> None:
    try:
        sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    except OSError:
        pass


def _parent_exited(initial_ppid: int) -> bool:
    if os.name == "posix":
        ppid = os.getppid()
        return ppid == 1 or (initial_ppid > 1 and ppid != initial_ppid)
    return False


def _run_headless_worker() -> int:
    scene = OverlaySceneState()
    initial_ppid = os.getppid()
    _emit_json(
        {
            "event": "ready",
            "pid": os.getpid(),
            "gtk_version": "headless",
            "click_through": True,
            "monitors": len(scene.monitors),
        }
    )

    last_t = time.monotonic()
    stdin_buf = sys.stdin.buffer
    while True:
        raw_bytes = _read_bounded_stdin_line(stdin_buf, MAX_JSON_LINE_BYTES)
        if raw_bytes is None:
            break
        if _parent_exited(initial_ppid):
            _emit_json({"event": "exiting", "reason": "ppid_lost"})
            return 0
        if not raw_bytes:
            continue
        line = raw_bytes.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        now = time.monotonic()
        scene.step((now - last_t) * 1000.0)
        last_t = now
        try:
            cmd = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(cmd, dict):
            continue
        try:
            reply = scene.process_command(cmd)
        except (ValueError, TypeError, KeyError, OverflowError):
            continue
        if reply is not None:
            _emit_json(reply)
        if scene.shutdown_requested:
            return 0

    _emit_json({"event": "exiting", "reason": "eof"})
    return 0


def _run_gtk3_worker() -> int:
    try:
        import gi  # type: ignore[import-not-found]

        gi.require_version("Gtk", "3.0")
        gi.require_version("Gdk", "3.0")
        from gi.repository import GLib, Gtk  # type: ignore[import-not-found]
        import cairo  # type: ignore[import-not-found]
    except Exception as exc:
        raise _Gtk3InitError(f"GTK3/Cairo unavailable: {exc}") from exc

    scene = OverlaySceneState()
    initial_ppid = os.getppid()
    cmd_queue: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=128)
    drain_lock = threading.Lock()
    drain_scheduled: list[bool] = [False]
    quit_requested: list[bool] = [False]
    in_main: list[bool] = [False]

    try:
        window = Gtk.Window(type=Gtk.WindowType.POPUP)
        window.set_title("DAEHAN Solace Overlay")
        window.set_decorated(False)
        window.set_keep_above(True)
        window.set_skip_taskbar_hint(True)
        window.set_skip_pager_hint(True)
        window.set_accept_focus(False)
        window.set_app_paintable(True)
        window.stick()

        screen = window.get_screen()
        visual = screen.get_rgba_visual() if screen is not None else None
        if visual is None:
            window.destroy()
            raise _Gtk3InitError("RGBA visual unavailable; refusing opaque fullscreen popup")
        window.set_visual(visual)
    except _Gtk3InitError:
        raise
    except Exception as exc:
        raise _Gtk3InitError(f"GTK3 window setup failed: {exc}") from exc

    def _apply_click_through(widget: Any, *_args: Any) -> None:
        empty_region = cairo.Region()
        widget.input_shape_combine_region(empty_region)
        gdk_win = widget.get_window()
        if gdk_win is not None:
            gdk_win.input_shape_combine_region(empty_region, 0, 0)

    def _sync_geometry() -> None:
        vx, vy, vw, vh = scene.bounding_rect()
        window.move(vx, vy)
        window.resize(vw, vh)
        _apply_click_through(window)

    def _request_quit(*_args: Any) -> bool:
        quit_requested[0] = True
        if in_main[0]:
            Gtk.main_quit()
        return False

    window.connect("realize", _apply_click_through)
    window.connect("size-allocate", _apply_click_through)

    drawing = Gtk.DrawingArea()
    drawing.connect("draw", lambda _w, ctx: (render_cairo_scene(ctx, scene), False)[1])
    window.add(drawing)
    _sync_geometry()
    window.show_all()
    _apply_click_through(window)

    tick_source_id: list[int | None] = [None]
    last_tick: list[float] = [time.monotonic()]

    def _ensure_tick() -> None:
        if scene.needs_tick() and tick_source_id[0] is None:
            last_tick[0] = time.monotonic()
            tick_source_id[0] = GLib.timeout_add(TICK_INTERVAL_MS, _on_tick)

    def _on_tick() -> bool:
        now = time.monotonic()
        dt_ms = (now - last_tick[0]) * 1000.0
        last_tick[0] = now
        scene.step(dt_ms)
        drawing.queue_draw()
        if not scene.needs_tick():
            tick_source_id[0] = None
            return False
        return True

    def _schedule_drain() -> None:
        with drain_lock:
            if drain_scheduled[0]:
                return
            drain_scheduled[0] = True
        GLib.idle_add(_drain_commands)

    def _drain_commands() -> bool:
        with drain_lock:
            drain_scheduled[0] = False
        dirty = False
        while True:
            try:
                item = cmd_queue.get_nowait()
            except queue.Empty:
                break
            if item is None:
                _emit_json({"event": "exiting", "reason": "eof"})
                _request_quit()
                return False
            op = str(item.get("op", "")).lower()
            try:
                reply = scene.process_command(item)
            except (ValueError, TypeError, KeyError, OverflowError):
                continue
            if op == "set_monitors":
                _sync_geometry()
            if reply is not None:
                _emit_json(reply)
            if scene.shutdown_requested:
                _request_quit()
                return False
            dirty = True
        if dirty:
            drawing.queue_draw()
            _ensure_tick()
        return False

    def _enqueue_nonblocking(item: dict[str, Any] | None) -> None:
        is_move = (
            isinstance(item, dict)
            and str(item.get("op", "")).lower() == "cursor_event"
            and str(item.get("kind", "")).lower() == "move"
        )
        try:
            cmd_queue.put_nowait(item)
            return
        except queue.Full:
            if is_move:
                return
            try:
                cmd_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                cmd_queue.put_nowait(item)
            except queue.Full:
                pass

    def _stdin_reader() -> None:
        stdin_buf = sys.stdin.buffer
        try:
            while True:
                raw_bytes = _read_bounded_stdin_line(stdin_buf, MAX_JSON_LINE_BYTES)
                if raw_bytes is None:
                    break
                if not raw_bytes:
                    continue
                line = raw_bytes.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    cmd = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(cmd, dict):
                    _enqueue_nonblocking(cmd)
                    _schedule_drain()
        finally:
            _enqueue_nonblocking(None)
            _schedule_drain()

    def _check_parent() -> bool:
        if _parent_exited(initial_ppid):
            _emit_json({"event": "exiting", "reason": "ppid_lost"})
            _request_quit()
            return False
        return True

    if hasattr(GLib, "unix_signal_add"):
        GLib.unix_signal_add(GLib.PRIORITY_HIGH, signal.SIGTERM, _request_quit)
        GLib.unix_signal_add(GLib.PRIORITY_HIGH, signal.SIGINT, _request_quit)
    GLib.timeout_add(1000, _check_parent)
    threading.Thread(target=_stdin_reader, name="solace-overlay-stdin", daemon=True).start()

    gtk_ver = f"{Gtk.get_major_version()}.{Gtk.get_minor_version()}"
    _emit_json(
        {
            "event": "ready",
            "pid": os.getpid(),
            "gtk_version": gtk_ver,
            "click_through": True,
            "monitors": len(scene.monitors),
        }
    )

    if not quit_requested[0]:
        in_main[0] = True
        try:
            Gtk.main()
        finally:
            in_main[0] = False
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DAEHAN Solace GTK3/Cairo Click-Through Overlay Worker")
    parser.add_argument("--headless", action="store_true", help="Run pure-Python headless JSON-lines worker")
    args = parser.parse_args(argv)
    if args.headless:
        return _run_headless_worker()
    try:
        return _run_gtk3_worker()
    except _Gtk3InitError:
        return _run_headless_worker()


if __name__ == "__main__":
    raise SystemExit(main())
