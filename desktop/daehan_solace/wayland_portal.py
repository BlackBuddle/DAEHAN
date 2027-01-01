# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""L4-Adapter: Ubuntu 24.04 GNOME Wayland unified XDG ScreenCast + RemoteDesktop portal.

Implements:
- `persist_mode = 2` (`0o600` `restore_token` file persistence).
- `(granted_devices & 3) == 3` bitmask verification (Keyboard | Pointer).
- Automatic 1-time cleared-token retry when a stale `restore_token` grants only partial devices.
- `NotifyPointerMotionAbsolute`, `NotifyPointerButton`, `NotifyPointerAxis`, `NotifyKeyboardKeycode`.
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import stat
from typing import Any, Protocol

from .models import is_valid_keycode

PORTAL_BUS_NAME: str = "org.freedesktop.portal.Desktop"
PORTAL_OBJECT_PATH: str = "/org/freedesktop/portal/desktop"
REMOTE_DESKTOP_IFACE: str = "org.freedesktop.portal.RemoteDesktop"
SCREENCAST_IFACE: str = "org.freedesktop.portal.ScreenCast"

DEVICE_KEYBOARD: int = 1
DEVICE_POINTER: int = 2
DEVICE_REQUIRED_MASK: int = DEVICE_KEYBOARD | DEVICE_POINTER  # 3
PERSIST_MODE_UNTIL_REVOKED: int = 2
DEFAULT_RESTORE_TOKEN_PATH: str = "~/.config/daehan/wayland_portal.token"

BTN_LEFT: int = 0x110
BTN_RIGHT: int = 0x111
BTN_MIDDLE: int = 0x112
_X11_TO_LINUX_BTN: dict[int, int] = {1: BTN_LEFT, 2: BTN_MIDDLE, 3: BTN_RIGHT}


@dataclass(frozen=True)
class PortalStartResult:
    session_handle: str
    granted_devices: int
    restore_token: str | None = None
    stream_node_id: int | None = None


class WaylandPortalTransport(Protocol):
    def create_session(self) -> str: ...
    def select_devices(self, session_handle: str, types: int, persist_mode: int, restore_token: str | None) -> bool: ...
    def select_sources(self, session_handle: str, persist_mode: int, restore_token: str | None) -> bool: ...
    def start_session(self, session_handle: str) -> PortalStartResult: ...
    def notify_pointer_motion_absolute(self, session_handle: str, stream: int, x: float, y: float) -> bool: ...
    def notify_pointer_button(self, session_handle: str, linux_button: int, state: int) -> bool: ...
    def notify_pointer_axis(self, session_handle: str, dx: float, dy: float) -> bool: ...
    def notify_keyboard_keycode(self, session_handle: str, linux_keycode: int, state: int) -> bool: ...
    def close_session(self, session_handle: str) -> None: ...


class _GioWaylandPortalTransport:
    """Lazy Gio D-Bus transport for XDG RemoteDesktop + ScreenCast portals."""

    def __init__(self) -> None:
        import importlib
        gi = importlib.import_module("gi")
        gi.require_version("Gio", "2.0")
        gi_repo = importlib.import_module("gi.repository")
        Gio = gi_repo.Gio
        GLib = gi_repo.GLib

        self._Gio = Gio
        self._GLib = GLib
        self._bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
        self._req_seq = 0

    def _next_token(self, prefix: str) -> str:
        self._req_seq += 1
        return f"daehan_{os.getpid()}_{prefix}_{self._req_seq}"

    def _call_portal(self, iface: str, method: str, args: Any) -> Any:
        return self._bus.call_sync(
            PORTAL_BUS_NAME, PORTAL_OBJECT_PATH, iface, method, args,
            None, self._Gio.DBusCallFlags.NONE, 10_000, None,
        )

    def create_session(self) -> str:
        GLib = self._GLib
        opts = {
            "handle_token": GLib.Variant("s", self._next_token("create")),
            "session_handle_token": GLib.Variant("s", self._next_token("sess")),
        }
        res = self._call_portal(REMOTE_DESKTOP_IFACE, "CreateSession", GLib.Variant("(a{sv})", (opts,)))
        return str(res.unpack()[0])

    def select_devices(self, session_handle: str, types: int, persist_mode: int, restore_token: str | None) -> bool:
        GLib = self._GLib
        opts: dict[str, Any] = {
            "handle_token": GLib.Variant("s", self._next_token("dev")),
            "types": GLib.Variant("u", int(types)),
            "persist_mode": GLib.Variant("u", int(persist_mode)),
        }
        if restore_token:
            opts["restore_token"] = GLib.Variant("s", restore_token)
        self._call_portal(REMOTE_DESKTOP_IFACE, "SelectDevices", GLib.Variant("(oa{sv})", (session_handle, opts)))
        return True

    def select_sources(self, session_handle: str, persist_mode: int, restore_token: str | None) -> bool:
        GLib = self._GLib
        opts: dict[str, Any] = {
            "handle_token": GLib.Variant("s", self._next_token("src")),
            "types": GLib.Variant("u", 1),  # Monitor
            "persist_mode": GLib.Variant("u", int(persist_mode)),
        }
        if restore_token:
            opts["restore_token"] = GLib.Variant("s", restore_token)
        self._call_portal(SCREENCAST_IFACE, "SelectSources", GLib.Variant("(oa{sv})", (session_handle, opts)))
        return True

    def start_session(self, session_handle: str) -> PortalStartResult:
        GLib = self._GLib
        opts = {"handle_token": GLib.Variant("s", self._next_token("start"))}
        res = self._call_portal(REMOTE_DESKTOP_IFACE, "Start", GLib.Variant("(osa{sv})", (session_handle, "", opts)))
        unpacked = res.unpack()
        results = unpacked[1] if len(unpacked) > 1 and isinstance(unpacked[1], dict) else {}
        devices = int(results.get("devices", 0))
        token = str(results["restore_token"]) if isinstance(results.get("restore_token"), str) else None
        streams = results.get("streams") or []
        node_id = int(streams[0][0]) if streams and isinstance(streams[0], (list, tuple)) else 0
        return PortalStartResult(session_handle=session_handle, granted_devices=devices, restore_token=token, stream_node_id=node_id)

    def notify_pointer_motion_absolute(self, session_handle: str, stream: int, x: float, y: float) -> bool:
        GLib = self._GLib
        self._call_portal(
            REMOTE_DESKTOP_IFACE, "NotifyPointerMotionAbsolute",
            GLib.Variant("(oa{sv}udd)", (session_handle, {}, int(stream), float(x), float(y))),
        )
        return True

    def notify_pointer_button(self, session_handle: str, linux_button: int, state: int) -> bool:
        GLib = self._GLib
        self._call_portal(
            REMOTE_DESKTOP_IFACE, "NotifyPointerButton",
            GLib.Variant("(oa{sv}iu)", (session_handle, {}, int(linux_button), int(state))),
        )
        return True

    def notify_pointer_axis(self, session_handle: str, dx: float, dy: float) -> bool:
        GLib = self._GLib
        self._call_portal(
            REMOTE_DESKTOP_IFACE, "NotifyPointerAxis",
            GLib.Variant("(oa{sv}dd)", (session_handle, {}, float(dx), float(dy))),
        )
        return True

    def notify_keyboard_keycode(self, session_handle: str, linux_keycode: int, state: int) -> bool:
        GLib = self._GLib
        _ = self._call_portal(
            REMOTE_DESKTOP_IFACE, "NotifyKeyboardKeycode",
            GLib.Variant("(oa{sv}iu)", (session_handle, {}, int(linux_keycode), int(state))),
        )
        return True

    def close_session(self, session_handle: str) -> None:
        try:
            self._bus.call_sync(
                PORTAL_BUS_NAME, session_handle, "org.freedesktop.portal.Session", "Close",
                None, None, self._Gio.DBusCallFlags.NONE, 2000, None,
            )
        except Exception as exc:
            logging.getLogger(__name__).debug("Wayland portal Close ignored: %s", exc)


def load_restore_token(path: str | Path) -> str | None:
    p = Path(os.path.expanduser(str(path)))
    try:
        st = os.lstat(p)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            return None
        tok = p.read_text(encoding="utf-8").strip()
        return tok if tok else None
    except OSError:
        return None


def save_restore_token_0600(path: str | Path, token: str) -> None:
    p = Path(os.path.expanduser(str(path)))
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.parent / f".{p.name}.{os.getpid()}"
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        if os.name == "posix":
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fd = -1
            fh.write(token.strip())
    finally:
        if fd >= 0:
            os.close(fd)
    os.replace(tmp, p)
    if os.name == "posix":
        try:
            os.chmod(p, 0o600)
        except OSError:
            pass


def clear_restore_token(path: str | Path) -> None:
    p = Path(os.path.expanduser(str(path)))
    try:
        if p.exists() or p.is_symlink():
            p.unlink()
    except OSError:
        pass


class WaylandPortalBackend:
    """Unified XDG ScreenCast + RemoteDesktop portal backend matching `ActuatorBackend`."""

    def __init__(
        self,
        *,
        transport: WaylandPortalTransport | None = None,
        token_path: str | Path = DEFAULT_RESTORE_TOKEN_PATH,
    ) -> None:
        self._transport = transport if transport is not None else _GioWaylandPortalTransport()
        self._token_path = Path(os.path.expanduser(str(token_path)))
        self.session_handle: str | None = None
        self.stream_node_id: int = 0
        self.granted_devices: int = 0
        self.retry_count: int = 0
        self._cursor: tuple[int, int] = (0, 0)
        self._pressed_buttons: set[int] = set()
        self._pressed_keys: set[int] = set()

    def diagnostics_snapshot(self) -> dict[str, Any]:
        return {"retry_count": self.retry_count, "granted_devices": self.granted_devices, "stream_node_id": self.stream_node_id}

    def connect(self) -> PortalStartResult:
        """Establish unified session enforcing `(granted_devices & 3) == 3` with 1-time cleared-token retry."""
        saved = load_restore_token(self._token_path)
        for attempt in range(2):
            use_token = saved if attempt == 0 else None
            handle = self._transport.create_session()
            _ = self._transport.select_devices(handle, DEVICE_REQUIRED_MASK, PERSIST_MODE_UNTIL_REVOKED, use_token)
            _ = self._transport.select_sources(handle, PERSIST_MODE_UNTIL_REVOKED, use_token)
            res = self._transport.start_session(handle)
            if (res.granted_devices & DEVICE_REQUIRED_MASK) == DEVICE_REQUIRED_MASK:
                self.session_handle = res.session_handle
                self.granted_devices = res.granted_devices
                self.stream_node_id = int(res.stream_node_id or 0)
                if res.restore_token:
                    save_restore_token_0600(self._token_path, res.restore_token)
                return res
            self._transport.close_session(handle)
            if attempt == 0 and saved is not None:
                clear_restore_token(self._token_path)
                self.retry_count += 1
                continue
            raise PermissionError(
                f"Wayland portal granted incomplete devices bitmask 0x{res.granted_devices:x} (required 0x3)"
            )
        raise PermissionError("Wayland portal session negotiation failed")

    def query_pointer(self) -> tuple[int, int] | None:
        return self._cursor

    def is_escape_pressed(self) -> bool:
        return False

    def move_pointer(self, x: int, y: int) -> bool:
        if not self.session_handle:
            return False
        ok = self._transport.notify_pointer_motion_absolute(self.session_handle, self.stream_node_id, float(x), float(y))
        if ok:
            self._cursor = (int(x), int(y))
        return ok

    def mouse_button(self, button: int, is_press: bool) -> bool:
        if not self.session_handle:
            return False
        if button in (4, 5, 6, 7):
            if not is_press:
                return True
            dx = -1.0 if button == 6 else (1.0 if button == 7 else 0.0)
            dy = -1.0 if button == 4 else (1.0 if button == 5 else 0.0)
            return self._transport.notify_pointer_axis(self.session_handle, dx, dy)
        linux_btn = _X11_TO_LINUX_BTN.get(int(button), BTN_LEFT)
        ok = self._transport.notify_pointer_button(self.session_handle, linux_btn, 1 if is_press else 0)
        if ok:
            (self._pressed_buttons.add if is_press else self._pressed_buttons.discard)(linux_btn)
        return ok

    def key_event(self, linux_keycode: int, is_press: bool) -> bool:
        if not self.session_handle or not is_valid_keycode(linux_keycode):
            return False
        ok = self._transport.notify_keyboard_keycode(self.session_handle, int(linux_keycode), 1 if is_press else 0)
        if ok:
            (self._pressed_keys.add if is_press else self._pressed_keys.discard)(int(linux_keycode))
        return ok

    def type_char(self, ch: str) -> bool:
        _ = ch
        return False

    def release_all(self) -> None:
        if not self.session_handle:
            return
        for b in list(self._pressed_buttons):
            self._transport.notify_pointer_button(self.session_handle, b, 0)
        self._pressed_buttons.clear()
        for k in list(self._pressed_keys):
            self._transport.notify_keyboard_keycode(self.session_handle, k, 0)
        self._pressed_keys.clear()

    def close(self) -> None:
        self.release_all()
        if self.session_handle:
            self._transport.close_session(self.session_handle)
            self.session_handle = None
