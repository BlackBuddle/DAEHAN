# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Perception module (`eye.py`): multi-monitor discovery, bounded AT-SPI2 harvesting,
prompt-injection sanitization, X11 capture, and perceptual static-screen suppression.
"""
from __future__ import annotations

from collections import deque
import ctypes
from dataclasses import dataclass
import os
import re
import subprocess
import sys
import time
from typing import Any, Mapping

from . import APP_ID
from .models import (
    DisplayServerKind,
    ElementRef,
    MonitorRect,
    SOLACE_MAX_ELEMENTS,
    SOLACE_MAX_LABEL_CHARS,
    SOLACE_MAX_MONITORS,
    SOLACE_REDACTED_MASK,
    is_headless_monitors,
    point_in_monitor_union,
    point_in_rect,
)

# xrandr output line matching e.g.:
#   DP-4 connected 1080x1920+0+0 left (normal left inverted right x axis y axis)
#   HDMI-0 connected primary 1920x1080+1080+0 (normal left inverted right x axis y axis)
_XRANDR_CONN_RE = re.compile(
    r"^(?P<name>\S+)\s+connected\s+(?:(?P<primary>primary)\s+)?(?P<w>\d+)x(?P<h>\d+)\+(?P<x>-?\d+)\+(?P<y>-?\d+)"
)

_BIDI_CODEPOINTS: frozenset[int] = frozenset(
    list(range(0x202A, 0x202F))
    + list(range(0x2066, 0x206A))
    + [0x200E, 0x200F, 0x061C]
)

_FENCE_TAG_RE = re.compile(
    r"(?:</?(?:tool_call|untrusted_screen_state|system|user|assistant|think)>|<\|/?(?:tool_call|im_start|im_end|endoftext)\|>|<[^>]*>|[<>])",
    re.IGNORECASE,
)

_UNTRUSTED_SURFACE_KEYWORDS: tuple[str, ...] = (
    "firefox",
    "chrome",
    "chromium",
    "brave",
    "edge",
    "thunderbird",
    "evolution",
    "slack",
    "discord",
    "telegram",
    "code",
    "evince",
    "okular",
    "libreoffice",
)

_INTERACTIVE_ROLES: frozenset[str] = frozenset(
    {
        "push button",
        "toggle button",
        "check box",
        "radio button",
        "menu item",
        "combo box",
        "text",
        "entry",
        "password text",
        "password-text",
        "link",
        "page tab",
        "list item",
        "table cell",
        "slider",
        "spin button",
        "icon",
    }
)

_SOLACE_SELF_TOKENS: tuple[str, ...] = (
    APP_ID.lower(),
    "daehan-solace",
    "daehan solace",
)


def parse_xrandr_output(text: str) -> list[MonitorRect]:
    """Parse `xrandr --query` stdout into active MonitorRects."""
    monitors: list[MonitorRect] = []
    for raw_line in text.splitlines():
        m = _XRANDR_CONN_RE.match(raw_line.strip())
        if not m:
            continue
        w = int(m.group("w"))
        h = int(m.group("h"))
        if w <= 0 or h <= 0:
            continue
        monitors.append(
            MonitorRect(
                name=m.group("name"),
                x=int(m.group("x")),
                y=int(m.group("y")),
                width=w,
                height=h,
                is_primary=bool(m.group("primary")),
            )
        )
        if len(monitors) >= SOLACE_MAX_MONITORS:
            break
    return monitors


def detect_display_server(env: Mapping[str, str] | None = None) -> tuple[DisplayServerKind, str]:
    """Detect active display server topology (Wayland -> X11 -> Headless)."""
    source = os.environ if env is None else env
    wayland_disp = (source.get("WAYLAND_DISPLAY") or "").strip()
    if wayland_disp:
        compositor = (
            source.get("XDG_CURRENT_DESKTOP")
            or source.get("DESKTOP_SESSION")
            or wayland_disp
        ).strip()
        return (DisplayServerKind.WAYLAND, compositor)
    x11_disp = (source.get("DISPLAY") or "").strip()
    if x11_disp:
        return (DisplayServerKind.X11, x11_disp)
    return (DisplayServerKind.HEADLESS, "")


def _probe_gdk_monitors() -> list[MonitorRect]:
    """Probe active Wayland/Gdk monitors ONLY when gi.repository.Gdk is already loaded."""
    try:
        gdk_mod = sys.modules.get("gi.repository.Gdk")
        if gdk_mod is None:
            return []
        display = gdk_mod.Display.get_default()
        if display is None or not hasattr(display, "get_monitors"):
            return []
        mons: list[MonitorRect] = []
        model = display.get_monitors()
        for idx in range(min(model.get_n_items(), SOLACE_MAX_MONITORS)):
            mon = model.get_item(idx)
            geom = mon.get_geometry()
            w, h = int(geom.width), int(geom.height)
            if w <= 0 or h <= 0:
                continue
            name = mon.get_connector() or f"monitor-{idx}"
            mons.append(
                MonitorRect(
                    name=str(name),
                    x=int(geom.x),
                    y=int(geom.y),
                    width=w,
                    height=h,
                    is_primary=(idx == 0),
                )
            )
        return mons
    except Exception:
        return []


def _probe_xrandr_monitors() -> list[MonitorRect]:
    """Probe active X11 monitors via `xrandr --query` (`0` shell)."""
    try:
        res = subprocess.run(
            ["xrandr", "--query"],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        if res.returncode == 0 and res.stdout:
            return parse_xrandr_output(res.stdout)
    except (OSError, subprocess.SubprocessError):
        pass
    return []


def discover_monitors(sim: bool = False) -> list[MonitorRect]:
    """Discover multi-monitor geometry via Wayland/Gdk -> X11 `xrandr --query` -> Headless (`[]`).

    `reference_dual()` is strictly quarantined to `sim=True` / test fixtures and is NEVER
    emitted as a fallback on live hosts.
    """
    if sim:
        return MonitorRect.reference_dual(sim=True)

    # 1. Wayland / Gdk.Display monitor probe first (reconcile primary flag via xrandr)
    gdk_mons = _probe_gdk_monitors()
    if gdk_mons:
        xrandr_mons = _probe_xrandr_monitors()
        prim = next((m for m in xrandr_mons if m.is_primary), None)
        if prim is not None:
            matched = [
                (m.name == prim.name) or (m.x, m.y, m.width, m.height) == (prim.x, prim.y, prim.width, prim.height)
                for m in gdk_mons
            ]
            if any(matched):
                gdk_mons = [
                    MonitorRect(name=m.name, x=m.x, y=m.y, width=m.width, height=m.height, is_primary=is_p)
                    for m, is_p in zip(gdk_mons, matched)
                ]
        return gdk_mons

    # 2. X11 xrandr probe
    xrandr_mons = _probe_xrandr_monitors()
    if xrandr_mons:
        return xrandr_mons

    # 3. Fail-closed Headless (`[]`): NEVER target phantom DP-4 / HDMI-0 coordinates
    return []


def discover_display_topology(
    sim: bool = False,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Return structured display topology (`monitors=[]`, `headless=True` when headless)."""
    monitors = discover_monitors(sim=sim)
    if sim:
        kind = DisplayServerKind.X11
        detail = "sim"
    elif is_headless_monitors(monitors):
        kind = DisplayServerKind.HEADLESS
        detail = ""
    else:
        kind, detail = detect_display_server(env=env)
        if kind is DisplayServerKind.HEADLESS:
            kind = DisplayServerKind.X11
    return {
        "display_server": kind.value,
        "display_detail": detail,
        "monitors": [m.to_dict() for m in monitors],
        "headless": is_headless_monitors(monitors),
    }


def can_actuate_pointer(monitors: list[MonitorRect], x_px: int, y_px: int) -> bool:
    """Fail-closed coordinate actuation gate: blocks blind pointer actuation on headless hosts (`[]`)."""
    if is_headless_monitors(monitors):
        return False
    return point_in_monitor_union(monitors, x_px, y_px)


def sanitize_atspi_text(raw: str, max_chars: int = SOLACE_MAX_LABEL_CHARS) -> tuple[str, bool]:
    """Strip control chars, Unicode Bidi overrides, and XML/ChatML fence tags.

    Returns (cleaned_text, injection_or_control_detected).
    """
    detected = False
    chars: list[str] = []
    for ch in raw:
        cp = ord(ch)
        if (cp < 0x20 and cp != 0x20) or cp == 0x7F or (0x80 <= cp <= 0x9F) or cp in _BIDI_CODEPOINTS:
            detected = True
            continue
        chars.append(ch)
    no_ctrl = "".join(chars)
    stripped, sub_count = _FENCE_TAG_RE.subn("", no_ctrl)
    if sub_count > 0:
        detected = True
    cleaned = " ".join(stripped.split())[:max_chars].strip()
    return (cleaned, detected)


def _is_untrusted_app(app_name: str) -> bool:
    low = app_name.lower()
    return any(tok in low for tok in _UNTRUSTED_SURFACE_KEYWORDS)


def _is_solace_self(app_name: str, _label: str = "", app_pid: int | None = None) -> bool:
    """Exclude Solace's own process by app name or PID only (never prune unrelated apps by label)."""
    if app_pid is not None and app_pid == os.getpid():
        return True
    low_app = app_name.lower()
    return any(tok in low_app for tok in _SOLACE_SELF_TOKENS)


def synthetic_sim_elements() -> list[ElementRef]:
    """Deterministic AT-SPI2 fixtures spanning DP-4 (portrait) and HDMI-0 (primary landscape)."""
    return [
        ElementRef(
            mark_id=1,
            app_name="gnome-control-center",
            role="push button",
            label="디스플레이 해상도",
            bounds=(1480, 320, 220, 44),
            focused=True,
            enabled=True,
            is_password=False,
            tainted=False,
        ),
        ElementRef(
            mark_id=2,
            app_name="org.gnome.Nautilus",
            role="push button",
            label="문서 폴더 열기",
            bounds=(1240, 220, 180, 40),
            focused=False,
            enabled=True,
            is_password=False,
            tainted=False,
        ),
        ElementRef(
            mark_id=3,
            app_name="firefox",
            role="text",
            label="주소 검색창",
            bounds=(240, 120, 560, 38),
            focused=False,
            enabled=True,
            is_password=False,
            tainted=True,
        ),
        ElementRef(
            mark_id=4,
            app_name="org.gnome.Settings",
            role="password text",
            label="super-secret-should-be-masked",
            bounds=(1520, 520, 240, 36),
            focused=False,
            enabled=True,
            is_password=True,
            tainted=False,
        ),
    ]


def harvest_atspi_elements(
    monitors: list[MonitorRect],
    solace_window_bounds: tuple[int, int, int, int] | None = None,
    max_elements: int = SOLACE_MAX_ELEMENTS,
    max_nodes: int = 512,
    timeout_ms: float = 250.0,
    sim: bool = False,
) -> tuple[list[ElementRef], bool]:
    """Harvest bounded interactive AT-SPI2 widgets across active monitors.

    Returns `(elements, atspi_bus_available)`.
    """
    if is_headless_monitors(monitors):
        return ([], False)

    if sim:
        elems = [
            e
            for e in synthetic_sim_elements()
            if point_in_monitor_union(monitors, *e.center_px())
            and not point_in_rect(solace_window_bounds, *e.center_px())
        ]
        for idx, e in enumerate(elems[:max_elements], start=1):
            e.mark_id = idx
        return (elems[:max_elements], True)

    try:
        import gi  # type: ignore[import-not-found]

        gi.require_version("Atspi", "2.0")
        from gi.repository import Atspi  # type: ignore[import-not-found]
    except Exception:
        return ([], False)

    deadline = time.monotonic() + max(0.005, timeout_ms / 1000.0)
    visited = 0
    cap = max(1, min(SOLACE_MAX_ELEMENTS, int(max_elements)))
    collected: list[ElementRef] = []

    try:
        if hasattr(Atspi, "set_timeout"):
            t_ms = max(50, int(timeout_ms))
            Atspi.set_timeout(t_ms, t_ms)
        desktop = Atspi.get_desktop(0)
    except Exception:
        return ([], False)

    if desktop is None:
        return ([], False)

    # Collect apps and prioritize ACTIVE/FOCUSED top-level windows via BFS
    active_roots: list[tuple[Any, str, int, int]] = []
    other_roots: list[tuple[Any, str, int, int]] = []
    app_seen = 0
    try:
        app_count = min(desktop.get_child_count(), 32)
        for i in range(app_count):
            if time.monotonic() >= deadline:
                break
            app = desktop.get_child_at_index(i)
            if app is None:
                continue
            app_pid: int | None = None
            try:
                if hasattr(app, "get_process_id"):
                    pid_val = int(app.get_process_id())
                    if pid_val > 0:
                        app_pid = pid_val
            except Exception:
                app_pid = None
            app_name_raw = app.get_name() or ""
            app_name, _ = sanitize_atspi_text(app_name_raw, SOLACE_MAX_LABEL_CHARS)
            if _is_solace_self(app_name, app_pid=app_pid):
                continue
            app_seen += 1
            win_count = min(app.get_child_count(), 16)
            if win_count == 0:
                other_roots.append((app, app_name, 0, i))
                continue
            for w_idx in range(win_count):
                win = app.get_child_at_index(w_idx)
                if win is None:
                    continue
                is_active = False
                try:
                    w_state = win.get_state_set()
                    if w_state is not None:
                        if not (
                            w_state.contains(Atspi.StateType.VISIBLE)
                            and w_state.contains(Atspi.StateType.SHOWING)
                        ):
                            continue
                        is_active = bool(
                            w_state.contains(Atspi.StateType.ACTIVE)
                            or w_state.contains(Atspi.StateType.FOCUSED)
                        )
                except Exception:
                    pass
                entry = (win, app_name, 1, i)
                if is_active:
                    active_roots.append(entry)
                else:
                    other_roots.append(entry)
    except Exception:
        return ([], True)

    bfs_queue: deque[tuple[Any, str, int, int]] = deque(active_roots + other_roots)
    per_app_budget = max(64, int(max_nodes) // max(1, min(app_seen, 4)))
    per_app_visited: dict[int, int] = {}

    while bfs_queue and visited < max_nodes and len(collected) < cap:
        if time.monotonic() >= deadline:
            break
        node, app_name, depth, app_idx = bfs_queue.popleft()
        if per_app_visited.get(app_idx, 0) >= per_app_budget:
            continue
        per_app_visited[app_idx] = per_app_visited.get(app_idx, 0) + 1
        visited += 1
        if depth > 14:
            continue

        try:
            state_set = node.get_state_set()
            if state_set is not None:
                is_visible = bool(state_set.contains(Atspi.StateType.VISIBLE))
                is_showing = bool(state_set.contains(Atspi.StateType.SHOWING))
                if not (is_visible and is_showing):
                    continue
            role_raw = (node.get_role_name() or "").strip().lower()
            role_clean, role_inj = sanitize_atspi_text(role_raw, 32)
            is_password = "password" in role_clean
            name_raw = node.get_name() or ""
            label_clean, lbl_inj = sanitize_atspi_text(name_raw, SOLACE_MAX_LABEL_CHARS)

            if role_clean in _INTERACTIVE_ROLES or is_password:
                comp = node.get_component_iface() if hasattr(node, "get_component_iface") else None
                if comp is not None:
                    ext = comp.get_extents(Atspi.CoordType.SCREEN)
                    bx, by, bw, bh = int(ext.x), int(ext.y), int(ext.width), int(ext.height)
                    cx, cy = bx + bw // 2, by + bh // 2
                    if bw > 2 and bh > 2 and point_in_monitor_union(monitors, cx, cy):
                        if not point_in_rect(solace_window_bounds, cx, cy):
                            focused = bool(state_set.contains(Atspi.StateType.FOCUSED)) if state_set else False
                            enabled = bool(state_set.contains(Atspi.StateType.ENABLED)) if state_set else True
                            tainted = role_inj or lbl_inj or _is_untrusted_app(app_name)
                            collected.append(
                                ElementRef(
                                    mark_id=len(collected) + 1,
                                    app_name=app_name,
                                    role=role_clean,
                                    label=SOLACE_REDACTED_MASK if is_password else (label_clean or role_clean),
                                    bounds=(bx, by, bw, bh),
                                    focused=focused,
                                    enabled=enabled,
                                    is_password=is_password,
                                    tainted=tainted,
                                )
                            )

            child_count = min(node.get_child_count(), 48)
            for idx in range(child_count):
                child = node.get_child_at_index(idx)
                if child is not None:
                    bfs_queue.append((child, app_name, depth + 1, app_idx))
        except Exception:
            continue

    return (collected, True)


# ---------------------------------------------------------------------------
# Perceptual Downsampled Frame-Hash Static-Screen Suppression
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PerceptualFrameSignature:
    dhash64: int
    luma_grid: tuple[int, ...]  # 8x8 downsampled 0..255 luma values


def compute_perceptual_signature(
    pixel_bytes: bytes | bytearray | memoryview,
    width: int,
    height: int,
    channels: int = 4,
) -> PerceptualFrameSignature:
    """Compute 64-bit difference hash (dHash) + 8x8 downsampled luma grid using pure Python stdlib."""
    if width <= 0 or height <= 0 or channels < 1:
        return PerceptualFrameSignature(dhash64=0, luma_grid=(0,) * 64)
    expected_min = width * height * channels
    buf = memoryview(pixel_bytes)
    if len(buf) < expected_min:
        raise ValueError(f"Frame buffer too small: {len(buf)} < {expected_min}")

    # Sample 9x8 grid (9 cols for 8 horizontal differences per row -> 64-bit dHash)
    cols = 9
    rows = 8
    grid_9x8: list[int] = []
    for r in range(rows):
        sy = min(height - 1, (r * height) // rows)
        row_off = sy * width * channels
        for c in range(cols):
            sx = min(width - 1, (c * width) // cols)
            off = row_off + sx * channels
            if channels >= 3:
                # BT.601 integer luma approximation
                luma = (77 * buf[off] + 150 * buf[off + 1] + 29 * buf[off + 2]) >> 8
            else:
                luma = int(buf[off])
            grid_9x8.append(luma)

    dhash = 0
    luma_8x8: list[int] = []
    bit = 0
    for r in range(rows):
        base = r * cols
        for c in range(8):
            left = grid_9x8[base + c]
            right = grid_9x8[base + c + 1]
            luma_8x8.append(left)
            if left > right:
                dhash |= 1 << bit
            bit += 1
    return PerceptualFrameSignature(dhash64=dhash, luma_grid=tuple(luma_8x8))


class FrameChangeDetector:
    """Static-screen suppression gate: 0 spurious changes on identical/static frames."""

    def __init__(self, hamming_threshold: int = 2, mean_luma_delta_threshold: float = 1.5) -> None:
        self._hamming_threshold = max(1, int(hamming_threshold))
        self._mean_luma_delta_threshold = max(0.1, float(mean_luma_delta_threshold))
        self._last_sig: PerceptualFrameSignature | None = None
        self.last_vlm_uri: str | None = None
        self.last_vlm_monitor_idx: int | None = None
        self.last_pw_rects: list[tuple[int, int, int, int]] | None = None

    def reset(self) -> None:
        self._last_sig = None
        self.last_vlm_uri = None
        self.last_vlm_monitor_idx = None
        self.last_pw_rects = None

    def has_changed(
        self,
        pixel_bytes: bytes | bytearray | memoryview,
        width: int,
        height: int,
        channels: int = 4,
    ) -> bool:
        sig = compute_perceptual_signature(pixel_bytes, width, height, channels)
        if self._last_sig is None:
            self._last_sig = sig
            return True
        prev = self._last_sig
        hamming = (sig.dhash64 ^ prev.dhash64).bit_count()
        mean_diff = sum(abs(a - b) for a, b in zip(sig.luma_grid, prev.luma_grid)) / float(len(sig.luma_grid))
        changed = (hamming >= self._hamming_threshold) or (mean_diff >= self._mean_luma_delta_threshold)
        if changed:
            self._last_sig = sig
        return changed


class _XImageStruct(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("xoffset", ctypes.c_int),
        ("format", ctypes.c_int),
        ("data", ctypes.c_void_p),
        ("byte_order", ctypes.c_int),
        ("bitmap_unit", ctypes.c_int),
        ("bitmap_bit_order", ctypes.c_int),
        ("bitmap_pad", ctypes.c_int),
        ("depth", ctypes.c_int),
        ("bytes_per_line", ctypes.c_int),
        ("bits_per_pixel", ctypes.c_int),
        ("red_mask", ctypes.c_ulong),
        ("green_mask", ctypes.c_ulong),
        ("blue_mask", ctypes.c_ulong),
    ]


def capture_x11_root_frame(sim: bool = False) -> tuple[bytes, int, int, int] | None:
    """Capture X11 root screenshot via ctypes libX11 `XGetImage` (zero GTK3 dependency)."""
    if sim:
        # Deterministic 32x18 synthetic RGBA frame (Obsidian Lacquer #0B0E11)
        w, h = 32, 18
        frame = bytes([0x0B, 0x0E, 0x11, 0xFF]) * (w * h)
        return (frame, w, h, 4)

    if os.name != "posix":
        return None

    dpy = None
    img = None
    x11 = None
    try:
        x11 = ctypes.CDLL("libX11.so.6")
        x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        x11.XOpenDisplay.restype = ctypes.c_void_p
        x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
        x11.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
        x11.XDefaultRootWindow.restype = ctypes.c_ulong
        x11.XGetGeometry.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint),
            ctypes.POINTER(ctypes.c_uint),
            ctypes.POINTER(ctypes.c_uint),
            ctypes.POINTER(ctypes.c_uint),
        ]
        x11.XGetGeometry.restype = ctypes.c_int
        x11.XGetImage.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_ulong,
            ctypes.c_int,
        ]
        x11.XGetImage.restype = ctypes.POINTER(_XImageStruct)
        x11.XDestroyImage.argtypes = [ctypes.POINTER(_XImageStruct)]
        x11.XDestroyImage.restype = ctypes.c_int

        dpy = x11.XOpenDisplay(None)
        if not dpy:
            return None
        root = x11.XDefaultRootWindow(dpy)
        r_ret = ctypes.c_ulong()
        rx = ctypes.c_int()
        ry = ctypes.c_int()
        rw = ctypes.c_uint()
        rh = ctypes.c_uint()
        rb = ctypes.c_uint()
        rd = ctypes.c_uint()
        if not x11.XGetGeometry(
            dpy,
            root,
            ctypes.byref(r_ret),
            ctypes.byref(rx),
            ctypes.byref(ry),
            ctypes.byref(rw),
            ctypes.byref(rh),
            ctypes.byref(rb),
            ctypes.byref(rd),
        ):
            return None
        w, h = int(rw.value), int(rh.value)
        if w <= 0 or h <= 0 or w > 16_384 or h > 16_384:
            return None

        # ZPixmap = 2, AllPlanes = 0xFFFFFFFFFFFFFFFF
        img = x11.XGetImage(dpy, root, 0, 0, w, h, ctypes.c_ulong(-1).value, 2)
        if not img or not img.contents.data:
            return None
        bpp = int(img.contents.bits_per_pixel)
        bpl = int(img.contents.bytes_per_line)
        channels = bpp // 8
        if channels not in (3, 4) or bpl < w * channels:
            return None
        row_bytes = w * channels
        if bpl == row_bytes:
            pixels = ctypes.string_at(img.contents.data, row_bytes * h)
        else:
            raw_all = ctypes.string_at(img.contents.data, bpl * h)
            pixels = b"".join(raw_all[r * bpl : r * bpl + row_bytes] for r in range(h))
        return (pixels, w, h, channels)
    except Exception:
        return None
    finally:
        if img and x11 is not None:
            try:
                x11.XDestroyImage(img)
            except Exception:
                pass
        if dpy and x11 is not None:
            try:
                x11.XCloseDisplay(dpy)
            except Exception:
                pass
