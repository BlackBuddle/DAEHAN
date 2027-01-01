# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""GTK4 Frosted-Obsidian Stylesheet & X11 Window Geometry Helper for DAEHAN Solace.

CRITICAL ISOLATION INVARIANT:
- Imports ONLY `Gtk 4.0` lazily inside GTK4 entrypoints (NEVER `Gtk 3.0`).
- NEVER exports or relies on `GTK_THEME`.
"""
from __future__ import annotations

import ctypes
import logging
import os
from typing import Any

from .models import (
    ACCENT_FG, ACCENT_GOLD, ACCENT_JADE, ACCENT_JADE_DEEP, BG_0, BG_1, BG_2, BG_3,
    BORDER_HAIRLINE, BORDER_INTERACTIVE, FG_1, FG_2, MonitorRect, SPECULAR_RIM,
    STATUS_ERR, STATUS_OK, STATUS_STALE, STATUS_WARN,
)

_LOG = logging.getLogger(__name__)

SURFACE_FROST_1 = BG_1  # #10151B
SURFACE_FROST_2 = BG_2  # #151C24
SURFACE_FROST_3 = BG_3  # #1B2430

# ---------------------------------------------------------------------------
# DESIGN.md Couture Ottchil & Optical Nacre GTK4 Stylesheet
# - Mandatory #080B0E abyssal ink on #4FD1BE / #D8C292 / #E6BE6A / #E26D67
# - Specular inset rim `inset 0 1px 0 rgba(239, 246, 244, 0.06)`
# - Scoped `font-feature-settings: "tnum" 1` ONLY on `.numeric`
# - ZERO purple/magenta gradients, ZERO neon glows, ZERO emoji icons
# ---------------------------------------------------------------------------
NAJEON_GTK4_CSS: str = f"""
window.solace-window {{
    background-color: {BG_0};
    color: {FG_1};
    font-family: "Noto Sans CJK KR", "Ubuntu Sans", "Cantarell", sans-serif;
}}

headerbar.solace-header {{
    background-color: {SURFACE_FROST_2};
    color: {FG_1};
    border-bottom: 1px solid rgba(79, 209, 190, 0.24);
    box-shadow: inset 0 1px 0 {SPECULAR_RIM};
    padding: 6px 10px;
}}

.solace-title {{
    color: {FG_1};
    font-weight: 700;
    font-size: 14px;
}}

.solace-hanja-badge {{
    background-color: {SURFACE_FROST_1};
    color: {ACCENT_GOLD};
    border: 1px solid {ACCENT_GOLD};
    border-radius: 6px;
    padding: 2px 7px;
    font-weight: 700;
    font-size: 11px;
}}

.solace-telemetry-pill {{
    background-color: {BG_1};
    color: {FG_2};
    border: 1px solid {BORDER_HAIRLINE};
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
}}

.solace-telemetry-pill.ok {{ border-color: {STATUS_OK}; color: {FG_1}; }}
.solace-telemetry-pill.stale {{ border-color: {STATUS_STALE}; color: {STATUS_STALE}; }}

.solace-telemetry-deck {{
    background-color: {SURFACE_FROST_1};
    border: 1px solid {BORDER_HAIRLINE};
    border-radius: 10px;
    box-shadow: inset 0 1px 0 {SPECULAR_RIM};
    padding: 8px;
}}

.solace-gauge-cell {{
    background-color: {SURFACE_FROST_2};
    border: 1px solid {BORDER_HAIRLINE};
    border-radius: 8px;
    box-shadow: inset 0 1px 0 {SPECULAR_RIM};
    padding: 6px 8px;
}}

.solace-gauge-name {{ color: {FG_2}; font-size: 10.5px; font-weight: 600; }}
.solace-gauge-val {{ color: {FG_1}; font-size: 11px; font-weight: 700; }}

.solace-status-pill {{
    background-color: {SURFACE_FROST_3};
    color: {FG_1};
    border: 1px solid {BORDER_HAIRLINE};
    border-radius: 99px;
    padding: 2px 8px;
    font-size: 10.5px;
    font-weight: 700;
}}
.solace-status-pill.sev-ok {{ border-color: {STATUS_OK}; color: {STATUS_OK}; }}
.solace-status-pill.sev-warn {{ border-color: {STATUS_WARN}; color: {STATUS_WARN}; }}
.solace-status-pill.sev-err {{ border-color: {STATUS_ERR}; color: {STATUS_ERR}; }}
.solace-status-pill.sev-stale {{ border-color: {STATUS_STALE}; color: {STATUS_STALE}; }}

.numeric {{
    font-family: "JetBrains Mono", "Ubuntu Mono", monospace;
    font-feature-settings: "tnum" 1;
}}

.solace-card {{
    background-color: {SURFACE_FROST_2};
    color: {FG_1};
    border: 1px solid {BORDER_HAIRLINE};
    border-radius: 10px;
    box-shadow: inset 0 1px 0 {SPECULAR_RIM};
    padding: 12px;
}}
.solace-card.state-warn {{ border-color: {STATUS_WARN}; }}
.solace-card.state-err {{ border-color: {STATUS_ERR}; }}
.solace-card.state-stale {{ border-color: {STATUS_STALE}; }}

.solace-muted {{ color: {FG_2}; font-size: 12px; }}
.solace-section-label {{ color: {FG_2}; font-size: 11px; font-weight: 700; }}

button.solace-seg {{
    background-color: {SURFACE_FROST_2};
    color: {FG_1};
    border: 1px solid {BORDER_INTERACTIVE};
    border-radius: 6px;
    box-shadow: inset 0 1px 0 {SPECULAR_RIM};
    padding: 6px 10px;
    font-size: 12px;
    transition: background-color 120ms ease-out, border-color 120ms ease-out;
}}
button.solace-seg:hover {{ background-color: {SURFACE_FROST_3}; border-color: {ACCENT_JADE}; }}
button.solace-seg:focus-visible,
button.solace-btn:focus-visible,
entry.solace-entry:focus-visible {{ outline: 2px solid {ACCENT_JADE}; outline-offset: 1px; }}
button.solace-seg.active {{
    background-color: {ACCENT_JADE};
    color: {ACCENT_FG};
    border-color: {ACCENT_JADE};
    font-weight: 700;
}}

button.solace-primary {{
    background-color: {ACCENT_JADE};
    color: {ACCENT_FG};
    border: 1px solid {ACCENT_JADE};
    border-radius: 6px;
    padding: 6px 14px;
    font-weight: 700;
}}
button.solace-primary:hover {{ background-color: {ACCENT_JADE_DEEP}; color: {ACCENT_FG}; }}

button.solace-estop {{
    background-color: {STATUS_ERR};
    color: {ACCENT_FG};
    border: 1px solid {STATUS_ERR};
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 700;
}}

button.solace-secondary {{
    background-color: {SURFACE_FROST_3};
    color: {FG_1};
    border: 1px solid {BORDER_INTERACTIVE};
    border-radius: 6px;
    box-shadow: inset 0 1px 0 {SPECULAR_RIM};
    padding: 6px 10px;
}}

button.solace-vlm-toggle {{
    background-color: {SURFACE_FROST_2};
    color: {FG_2};
    border: 1px solid {BORDER_INTERACTIVE};
    border-radius: 99px;
    box-shadow: inset 0 1px 0 {SPECULAR_RIM};
    padding: 4px 12px;
    font-size: 11px;
    font-weight: 700;
}}
button.solace-vlm-toggle.active {{
    background-color: {ACCENT_JADE};
    color: {ACCENT_FG};
    border-color: {ACCENT_JADE};
}}

.solace-think-summary {{
    background-color: {SURFACE_FROST_1};
    color: {FG_2};
    border: 1px solid {BORDER_HAIRLINE};
    border-left: 2px solid {ACCENT_GOLD};
    border-radius: 6px;
    padding: 6px 8px;
    font-size: 11px;
}}

.solace-badge-warn {{ background-color: {STATUS_WARN}; color: {ACCENT_FG}; border-radius: 6px; padding: 2px 8px; font-weight: 700; font-size: 11px; }}
.solace-badge-err {{ background-color: {STATUS_ERR}; color: {ACCENT_FG}; border-radius: 6px; padding: 2px 8px; font-weight: 700; font-size: 11px; }}
.solace-badge-ok {{ background-color: {STATUS_OK}; color: {ACCENT_FG}; border-radius: 6px; padding: 2px 8px; font-weight: 700; font-size: 11px; }}
.solace-error-text {{ color: {STATUS_ERR}; font-size: 12px; font-weight: 600; }}

entry.solace-entry {{
    background-color: {SURFACE_FROST_1};
    color: {FG_1};
    border: 1px solid {BORDER_INTERACTIVE};
    border-radius: 6px;
    padding: 7px 10px;
}}

progressbar.solace-progress trough {{ background-color: {BG_0}; border-radius: 4px; min-height: 4px; }}
progressbar.solace-progress progress {{
    background-image: linear-gradient(90deg, {ACCENT_JADE_DEEP}, {ACCENT_JADE} 78%, {ACCENT_GOLD});
    border-radius: 4px;
    min-height: 4px;
}}

.solace-yield-strip {{
    background-color: {SURFACE_FROST_1};
    color: {FG_2};
    border: 1px solid {BORDER_HAIRLINE};
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 11px;
}}

.solace-log-row {{ color: {FG_2}; font-size: 11px; padding: 2px 4px; }}
expander.solace-advanced title {{ background-color: {SURFACE_FROST_3}; color: {FG_1}; border-radius: 6px; padding: 6px 8px; }}

window.solace-floating-bar {{
    background-color: {BG_0};
    color: {FG_1};
    font-family: "Noto Sans CJK KR", "Ubuntu Sans", "Cantarell", sans-serif;
    border-radius: 12px;
}}

.solace-floating-shell {{
    background-color: {SURFACE_FROST_2};
    border: 1px solid rgba(79, 209, 190, 0.36);
    border-radius: 12px;
    box-shadow: inset 0 1px 0 {SPECULAR_RIM};
    padding: 6px 10px;
}}

button.solace-daemon-cta {{
    background-color: {STATUS_WARN};
    color: {ACCENT_FG};
    border: 1px solid {STATUS_WARN};
    font-weight: 700;
    border-radius: 6px;
    padding: 5px 10px;
}}
"""


def validate_gtk4_css() -> tuple[bool, list[str]]:
    """Verify `NAJEON_GTK4_CSS` loads with 0 parsing errors when GTK4 is available."""
    try:
        import gi  # type: ignore[import-not-found]

        gi.require_version("Gtk", "4.0")
        from gi.repository import Gtk  # type: ignore[import-not-found]
    except Exception as exc:
        return (False, [f"GTK4 unavailable: {exc}"])

    errors: list[str] = []
    provider = Gtk.CssProvider()
    provider.connect("parsing-error", lambda _p, sec, err: errors.append(f"{sec}: {err}"))
    provider.load_from_data(NAJEON_GTK4_CSS.encode("utf-8"))
    return (len(errors) == 0, errors)


def get_gtk4_window_xid(win: Any) -> int | None:
    """Return the X11 window ID (XID) of a realized GTK4 window, or None on Wayland/non-POSIX."""
    if os.name != "posix" or win is None:
        return None
    try:
        native = win.get_native() if hasattr(win, "get_native") else None
        surface = native.get_surface() if native is not None and hasattr(native, "get_surface") else None
        if surface is None:
            return None
        import gi  # type: ignore[import-not-found]

        gi.require_version("GdkX11", "4.0")
        from gi.repository import GdkX11  # type: ignore[import-not-found]

        if not isinstance(surface, GdkX11.X11Surface):
            return None
        xid = int(surface.get_xid())
        return xid if xid > 0 else None
    except Exception as exc:
        _LOG.debug("Unable to resolve GTK4 X11 window XID: %s", exc)
        return None


def _open_x11_display() -> tuple[Any, Any] | tuple[None, None]:
    x11 = ctypes.CDLL("libX11.so.6")
    x11.XOpenDisplay.argtypes, x11.XOpenDisplay.restype = [ctypes.c_char_p], ctypes.c_void_p
    x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
    x11.XDefaultRootWindow.argtypes, x11.XDefaultRootWindow.restype = [ctypes.c_void_p], ctypes.c_ulong
    dpy = x11.XOpenDisplay(None)
    return (x11, dpy) if dpy else (None, None)


def query_gtk4_window_bounds(win: Any) -> tuple[int, int, int, int] | None:
    """Query the GTK4 window root-space rectangle (x, y, w, h) on X11 for self-click protection."""
    xid = get_gtk4_window_xid(win)
    if xid is None:
        return None
    x11 = dpy = None
    try:
        x11, dpy = _open_x11_display()
        if not dpy or x11 is None:
            return None
        x11.XGetGeometry.argtypes = [
            ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint),
            ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint),
        ]
        x11.XGetGeometry.restype = ctypes.c_int
        x11.XTranslateCoordinates.argtypes = [
            ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_ulong),
        ]
        x11.XTranslateCoordinates.restype = ctypes.c_int
        root = x11.XDefaultRootWindow(dpy)
        r_ret, gx, gy = ctypes.c_ulong(), ctypes.c_int(), ctypes.c_int()
        gw, gh, gb, gd = ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint()
        if not x11.XGetGeometry(
            dpy, ctypes.c_ulong(xid), ctypes.byref(r_ret), ctypes.byref(gx), ctypes.byref(gy),
            ctypes.byref(gw), ctypes.byref(gh), ctypes.byref(gb), ctypes.byref(gd),
        ):
            return None
        dest_x, dest_y, child_ret = ctypes.c_int(), ctypes.c_int(), ctypes.c_ulong()
        if not x11.XTranslateCoordinates(
            dpy, ctypes.c_ulong(xid), root, 0, 0,
            ctypes.byref(dest_x), ctypes.byref(dest_y), ctypes.byref(child_ret),
        ):
            return None
        w, h = int(gw.value), int(gh.value)
        return (int(dest_x.value), int(dest_y.value), w, h) if (w > 0 and h > 0) else None
    except Exception as exc:
        _LOG.debug("Unable to query GTK4 X11 window bounds: %s", exc)
        return None
    finally:
        if dpy and x11 is not None:
            try:
                x11.XCloseDisplay(dpy)
            except Exception as exc:
                _LOG.debug("Failed closing X11 display handle: %s", exc)


class _XClientMessageEvent(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int), ("serial", ctypes.c_ulong), ("send_event", ctypes.c_int),
        ("display", ctypes.c_void_p), ("window", ctypes.c_ulong), ("message_type", ctypes.c_ulong),
        ("format", ctypes.c_int), ("data", ctypes.c_long * 5),
    ]


class _XEvent(ctypes.Union):
    _fields_ = [("xclient", _XClientMessageEvent), ("pad", ctypes.c_long * 24)]


def position_gtk4_floating_bar_on_x11(
    win: Any, mon: MonitorRect, bar_width: int = 640, bar_height: int = 52, bottom_margin: int = 28,
) -> bool:
    """Move a GTK4 floating bar to bottom-center of `mon` and keep it above on X11."""
    xid = get_gtk4_window_xid(win)
    if xid is None:
        return False
    x11 = dpy = None
    try:
        x11, dpy = _open_x11_display()
        if not dpy or x11 is None:
            return False
        x11.XMoveWindow.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int, ctypes.c_int]
        x11.XInternAtom.argtypes, x11.XInternAtom.restype = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int], ctypes.c_ulong
        x11.XSendEvent.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int, ctypes.c_long, ctypes.c_void_p]
        x11.XSendEvent.restype = ctypes.c_int
        x11.XFlush.argtypes = [ctypes.c_void_p]

        tx = int(mon.x + max(0, (mon.width - bar_width) // 2))
        ty = int(mon.y + max(0, mon.height - bar_height - bottom_margin))
        x11.XMoveWindow(dpy, ctypes.c_ulong(xid), tx, ty)
        wm_state = x11.XInternAtom(dpy, b"_NET_WM_STATE", 0)
        wm_above = x11.XInternAtom(dpy, b"_NET_WM_STATE_ABOVE", 0)
        if wm_state and wm_above:
            ev = _XEvent()
            ev.xclient.type, ev.xclient.send_event, ev.xclient.display = 33, 1, dpy
            ev.xclient.window, ev.xclient.message_type, ev.xclient.format = ctypes.c_ulong(xid), wm_state, 32
            ev.xclient.data[0], ev.xclient.data[1], ev.xclient.data[3] = 1, int(wm_above), 1
            x11.XSendEvent(dpy, x11.XDefaultRootWindow(dpy), 0, (1 << 20) | (1 << 19), ctypes.byref(ev))
        x11.XFlush(dpy)
        return True
    except Exception as exc:
        _LOG.debug("Unable to position GTK4 floating bar on X11: %s", exc)
        return False
    finally:
        if dpy and x11 is not None:
            try:
                x11.XCloseDisplay(dpy)
            except Exception as exc:
                _LOG.debug("Failed closing X11 display handle: %s", exc)
