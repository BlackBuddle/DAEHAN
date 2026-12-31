# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""L4-Adapter: ctypes libX11.so.6 + libXtst.so.6 input backend (Linux X11 only)."""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
import os
import shutil
import subprocess
import threading
import time
from typing import Any, Iterator

from .models import ALLOWED_MODIFIER_KEYCODES, is_valid_keycode

X11_EVDEV_KEYCODE_OFFSET: int = 8
X11_ESC_KEYCODE: int = 9  # Linux KEY_ESC (1) + 8
_SHIFTED_ASCII_SYMBOLS: frozenset[str] = frozenset('~!@#$%^&*()_+{}|:"<>?')
_X_ERROR_HANDLER_TYPE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
_NOOP_X_ERROR_HANDLER = _X_ERROR_HANDLER_TYPE(lambda _dpy, _err: 0)
_X_ERR_LOCK = threading.Lock()


def probe_x11_libraries() -> dict[str, Any]:
    """Check whether libX11.so.6 and libXtst.so.6 are loadable without injecting any input."""
    if os.name != "posix":
        return {"libX11": False, "libXtst": False, "display_openable": False, "platform": os.name}
    libx11_ok = libxtst_ok = display_ok = False
    try:
        x11 = ctypes.CDLL("libX11.so.6")
        libx11_ok = True
        try:
            ctypes.CDLL("libXtst.so.6")
            libxtst_ok = True
        except OSError:
            pass
        x11.XOpenDisplay.argtypes, x11.XOpenDisplay.restype = [ctypes.c_char_p], ctypes.c_void_p
        x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
        dpy = x11.XOpenDisplay(None)
        if dpy:
            display_ok = True
            x11.XCloseDisplay(dpy)
    except OSError:
        pass
    return {"libX11": libx11_ok, "libXtst": libxtst_ok, "display_openable": display_ok, "platform": os.name}


class X11Backend:
    """ctypes libX11.so.6 + libXtst.so.6 backend (Linux X11 only)."""

    def __init__(self) -> None:
        self._x11 = ctypes.CDLL("libX11.so.6")
        self._xtst = ctypes.CDLL("libXtst.so.6")
        x11, xtst = self._x11, self._xtst
        x11.XOpenDisplay.argtypes, x11.XOpenDisplay.restype = [ctypes.c_char_p], ctypes.c_void_p
        x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
        x11.XDefaultRootWindow.argtypes, x11.XDefaultRootWindow.restype = [ctypes.c_void_p], ctypes.c_ulong
        x11.XFlush.argtypes = [ctypes.c_void_p]
        x11.XSync.argtypes, x11.XSync.restype = [ctypes.c_void_p, ctypes.c_int], ctypes.c_int
        x11.XFree.argtypes, x11.XFree.restype = [ctypes.c_void_p], ctypes.c_int
        x11.XQueryKeymap.argtypes = [ctypes.c_void_p, ctypes.c_char * 32]
        x11.XStringToKeysym.argtypes, x11.XStringToKeysym.restype = [ctypes.c_char_p], ctypes.c_ulong
        x11.XKeysymToKeycode.argtypes, x11.XKeysymToKeycode.restype = [ctypes.c_void_p, ctypes.c_ulong], ctypes.c_ubyte
        x11.XKeycodeToKeysym.argtypes, x11.XKeycodeToKeysym.restype = [ctypes.c_void_p, ctypes.c_ubyte, ctypes.c_int], ctypes.c_ulong
        x11.XQueryPointer.argtypes = [
            ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong), ctypes.POINTER(ctypes.c_ulong),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint),
        ]
        x11.XQueryPointer.restype = ctypes.c_int
        x11.XInternAtom.argtypes, x11.XInternAtom.restype = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int], ctypes.c_ulong
        x11.XGetWindowProperty.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_long, ctypes.c_long, ctypes.c_int, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_ulong), ctypes.POINTER(ctypes.c_ulong), ctypes.POINTER(ctypes.c_void_p)]
        x11.XGetWindowProperty.restype = ctypes.c_int
        x11.XGetInputFocus.argtypes, x11.XGetInputFocus.restype = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong), ctypes.POINTER(ctypes.c_int)], ctypes.c_int
        x11.XSetInputFocus.argtypes, x11.XSetInputFocus.restype = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong], ctypes.c_int
        x11.XGetGeometry.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint)]
        x11.XGetGeometry.restype = ctypes.c_int
        x11.XTranslateCoordinates.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_ulong)]
        x11.XTranslateCoordinates.restype = ctypes.c_int
        x11.XSetErrorHandler.argtypes, x11.XSetErrorHandler.restype = [ctypes.c_void_p], ctypes.c_void_p
        xtst.XTestFakeMotionEvent.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_ulong]
        xtst.XTestFakeButtonEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_ulong]
        xtst.XTestFakeKeyEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_ulong]
        self._dpy = x11.XOpenDisplay(None)
        if not self._dpy:
            raise RuntimeError("XOpenDisplay(None) failed")
        self._root = x11.XDefaultRootWindow(self._dpy)
        self._lock = threading.Lock()
        self._pressed_keys: set[int] = set()
        self._pressed_buttons: set[int] = set()
        self._own_pid: int = os.getpid()
        self._own_xids: set[int] = set()
        self._last_external_window: int = 0
        self._last_external_bounds: tuple[int, int, int, int] | None = None
        self._atom_active_window: int = int(x11.XInternAtom(self._dpy, b"_NET_ACTIVE_WINDOW", 0))
        self._atom_wm_pid: int = int(x11.XInternAtom(self._dpy, b"_NET_WM_PID", 0))

    @contextmanager
    def _ignore_x11_errors(self) -> Iterator[None]:
        if not hasattr(self._x11, "XSetErrorHandler"):
            yield
            return
        with _X_ERR_LOCK:
            prev = self._x11.XSetErrorHandler(_NOOP_X_ERROR_HANDLER)
            try:
                yield
            finally:
                if self._dpy and hasattr(self._x11, "XSync"):
                    self._x11.XSync(self._dpy, 0)
                self._x11.XSetErrorHandler(prev)

    def register_own_window_xid(self, xid: int) -> None:
        if int(xid) > 0:
            with self._lock:
                self._own_xids.add(int(xid))

    def _get_window_ulong_prop_locked(self, win: int, atom: int) -> int:
        if not atom or win <= 0:
            return 0
        actual_type, actual_fmt = ctypes.c_ulong(), ctypes.c_int()
        nitems, bytes_after, prop = ctypes.c_ulong(), ctypes.c_ulong(), ctypes.c_void_p()
        rc = self._x11.XGetWindowProperty(
            self._dpy, int(win), int(atom), 0, 1, 0, 0,
            ctypes.byref(actual_type), ctypes.byref(actual_fmt),
            ctypes.byref(nitems), ctypes.byref(bytes_after), ctypes.byref(prop),
        )
        val = 0
        if rc == 0 and prop.value and actual_fmt.value == 32 and nitems.value >= 1:
            val = int(ctypes.c_ulong.from_address(prop.value).value)
        if prop.value:
            self._x11.XFree(prop)
        return val

    def _query_active_window_locked(self) -> int:
        win = self._get_window_ulong_prop_locked(self._root, getattr(self, "_atom_active_window", 0))
        if win > 1:
            return win
        focus_win, revert = ctypes.c_ulong(), ctypes.c_int()
        if self._x11.XGetInputFocus(self._dpy, ctypes.byref(focus_win), ctypes.byref(revert)):
            return int(focus_win.value)
        return 0

    def _is_own_window_locked(self, win_id: int) -> bool:
        if win_id in getattr(self, "_own_xids", set()):
            return True
        pid = self._get_window_ulong_prop_locked(win_id, getattr(self, "_atom_wm_pid", 0))
        return pid > 0 and pid == getattr(self, "_own_pid", os.getpid())

    def _query_window_root_bounds_locked(self, win_id: int) -> tuple[int, int, int, int] | None:
        r_ret, child = ctypes.c_ulong(), ctypes.c_ulong()
        gx, gy, rx, ry = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        gw, gh, gb, gd = ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint()
        if not self._x11.XGetGeometry(
            self._dpy, int(win_id), ctypes.byref(r_ret), ctypes.byref(gx), ctypes.byref(gy),
            ctypes.byref(gw), ctypes.byref(gh), ctypes.byref(gb), ctypes.byref(gd),
        ):
            return None
        if gw.value <= 0 or gh.value <= 0:
            return None
        if not self._x11.XTranslateCoordinates(
            self._dpy, int(win_id), self._root, 0, 0, ctypes.byref(rx), ctypes.byref(ry), ctypes.byref(child),
        ):
            return None
        return (int(rx.value), int(ry.value), int(gw.value), int(gh.value))

    def poll_external_active_window(self) -> tuple[int, tuple[int, int, int, int] | None]:
        with self._lock:
            if not self._dpy:
                return (self._last_external_window, self._last_external_bounds)
            with self._ignore_x11_errors():
                win_id = self._query_active_window_locked()
                if win_id > 1 and not self._is_own_window_locked(win_id):
                    self._last_external_window = win_id
                    bounds = self._query_window_root_bounds_locked(win_id)
                    if bounds is not None:
                        self._last_external_bounds = bounds
            return (self._last_external_window, self._last_external_bounds)

    def restore_external_window_focus(self) -> bool:
        target_win, _bounds = self.poll_external_active_window()
        if target_win <= 1:
            return False
        restored = False
        with self._lock:
            if self._dpy and target_win > 1:
                with self._ignore_x11_errors():
                    cur_win = self._query_active_window_locked()
                    if cur_win > 1 and self._is_own_window_locked(cur_win):
                        self._x11.XSetInputFocus(self._dpy, int(target_win), 2, 0)
                        self._x11.XSync(self._dpy, 0)
                        restored = True
        if restored:
            time.sleep(0.03)
        return restored

    def query_pointer(self) -> tuple[int, int] | None:
        with self._lock:
            if not self._dpy:
                return None
            rr, cr, rx, ry, wx, wy, mask = (
                ctypes.c_ulong(), ctypes.c_ulong(), ctypes.c_int(), ctypes.c_int(),
                ctypes.c_int(), ctypes.c_int(), ctypes.c_uint(),
            )
            ok = self._x11.XQueryPointer(
                self._dpy, self._root, ctypes.byref(rr), ctypes.byref(cr),
                ctypes.byref(rx), ctypes.byref(ry), ctypes.byref(wx), ctypes.byref(wy), ctypes.byref(mask),
            )
            return (int(rx.value), int(ry.value)) if ok else None

    def is_escape_pressed(self) -> bool:
        with self._lock:
            if not self._dpy:
                return False
            keys = (ctypes.c_char * 32)()
            self._x11.XQueryKeymap(self._dpy, keys)
            return bool(keys[X11_ESC_KEYCODE // 8][0] & (1 << (X11_ESC_KEYCODE % 8)))

    def move_pointer(self, x: int, y: int) -> bool:
        with self._lock:
            if not self._dpy:
                return False
            self._xtst.XTestFakeMotionEvent(self._dpy, -1, int(x), int(y), 0)
            self._x11.XSync(self._dpy, 0)
            return True

    def mouse_button(self, button: int, is_press: bool) -> bool:
        with self._lock:
            if not self._dpy:
                return False
            b = int(button)
            self._xtst.XTestFakeButtonEvent(self._dpy, b, 1 if is_press else 0, 0)
            self._x11.XFlush(self._dpy)
            (self._pressed_buttons.add if is_press else self._pressed_buttons.discard)(b)
            return True

    def key_event(self, linux_keycode: int, is_press: bool) -> bool:
        if not is_valid_keycode(linux_keycode):
            return False
        x_kc = int(linux_keycode) + X11_EVDEV_KEYCODE_OFFSET
        with self._lock:
            if not self._dpy:
                return False
            self._xtst.XTestFakeKeyEvent(self._dpy, x_kc, 1 if is_press else 0, 0)
            self._x11.XFlush(self._dpy)
            (self._pressed_keys.add if is_press else self._pressed_keys.discard)(x_kc)
            return True

    def type_char(self, ch: str) -> bool:
        if not ch:
            return False
        cp = ord(ch)
        sym_name = b"Return" if cp in (0x0A, 0x0D) else (b"Tab" if cp == 0x09 else (b"space" if cp == 0x20 else f"U{cp:04X}".encode("ascii")))
        with self._lock:
            if not self._dpy:
                return False
            keysym = int(self._x11.XStringToKeysym(sym_name)) or (0x01000000 | cp if cp > 0x7E else 0)
            if not keysym:
                return False
            kc = int(self._x11.XKeysymToKeycode(self._dpy, keysym))
            if kc == 0:
                return False
            shift_kc = 42 + X11_EVDEV_KEYCODE_OFFSET
            if hasattr(self._x11, "XKeycodeToKeysym"):
                unshifted_ks = int(self._x11.XKeycodeToKeysym(self._dpy, kc, 0))
                shifted_ks = int(self._x11.XKeycodeToKeysym(self._dpy, kc, 1))
                need_shift = (keysym != unshifted_ks and keysym == shifted_ks) or ch.isupper() or (ch in _SHIFTED_ASCII_SYMBOLS)
            else:
                need_shift = ch.isupper() or (ch in _SHIFTED_ASCII_SYMBOLS)
            try:
                if need_shift:
                    self._xtst.XTestFakeKeyEvent(self._dpy, shift_kc, 1, 0)
                    self._x11.XSync(self._dpy, 0)
                self._xtst.XTestFakeKeyEvent(self._dpy, kc, 1, 0)
                self._x11.XSync(self._dpy, 0)
                time.sleep(0.004)
                self._xtst.XTestFakeKeyEvent(self._dpy, kc, 0, 0)
            finally:
                if need_shift:
                    self._xtst.XTestFakeKeyEvent(self._dpy, shift_kc, 0, 0)
                self._x11.XSync(self._dpy, 0)
            time.sleep(0.006)
            return True

    def _paste_utf8_via_clipboard(self, text: str) -> bool:
        xclip, xsel = shutil.which("xclip"), shutil.which("xsel")
        if xclip:
            read_cmd, write_cmd = [xclip, "-selection", "clipboard", "-o"], [xclip, "-selection", "clipboard", "-i"]
        elif xsel:
            read_cmd, write_cmd = [xsel, "--clipboard", "--output"], [xsel, "--clipboard", "--input"]
        else:
            return False
        prior_clip: bytes | None = None
        try:
            prev = subprocess.run(read_cmd, capture_output=True, timeout=1.0, check=False)
            if prev.returncode == 0:
                prior_clip = prev.stdout
        except (OSError, subprocess.SubprocessError):
            pass
        try:
            wr = subprocess.run(write_cmd, input=text.encode("utf-8"), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1.5, check=False)
            if wr.returncode != 0:
                return False
            c_dn = v_dn = False
            try:
                if not self.key_event(29, True):
                    return False
                c_dn = True
                if not self.key_event(47, True):
                    return False
                v_dn = True
            finally:
                if v_dn:
                    self.key_event(47, False)
                if c_dn:
                    self.key_event(29, False)
            time.sleep(0.04)
            return True
        except (OSError, subprocess.SubprocessError):
            return False
        finally:
            if prior_clip is not None:
                try:
                    subprocess.run(write_cmd, input=prior_clip, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1.0, check=False)
                except (OSError, subprocess.SubprocessError):
                    pass

    @contextmanager
    def _ascii_ime_guard(self, text: str, password_field: bool) -> Iterator[None]:
        if password_field or len(text) < 2 or not all(ord(ch) <= 0x7E for ch in text):
            yield
            return
        ibus_bin = shutil.which("ibus")
        if not ibus_bin:
            yield
            return
        prev_engine = ""
        try:
            res = subprocess.run([ibus_bin, "engine"], capture_output=True, text=True, timeout=0.8, check=False)
            if res.returncode == 0:
                prev_engine = res.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            yield
            return
        if "hangul" not in prev_engine.lower():
            yield
            return
        switched = False
        try:
            sw = subprocess.run(
                [ibus_bin, "engine", "xkb:us::eng"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=0.8,
                check=False,
            )
            switched = sw.returncode == 0
            if switched:
                deadline = time.monotonic() + 0.2
                while time.monotonic() < deadline:
                    try:
                        chk = subprocess.run([ibus_bin, "engine"], capture_output=True, text=True, timeout=0.4, check=False)
                        if chk.returncode == 0 and "eng" in chk.stdout.strip().lower():
                            break
                    except (OSError, subprocess.SubprocessError):
                        break
                    time.sleep(0.02)
                time.sleep(0.10)
        except (OSError, subprocess.SubprocessError):
            switched = False
        try:
            yield
        finally:
            if switched:
                time.sleep(0.08)
                try:
                    subprocess.run(
                        [ibus_bin, "engine", prev_engine],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=0.8,
                        check=False,
                    )
                    time.sleep(0.03)
                except (OSError, subprocess.SubprocessError):
                    pass

    def type_text(self, text: str, password_field: bool = False) -> bool:
        if not text:
            return True
        if any(ord(ch) > 0x7E for ch in text) and not password_field and self._paste_utf8_via_clipboard(text):
            return True
        with self._ascii_ime_guard(text, password_field):
            return all(self.type_char(ch) for ch in text)

    def release_all(self) -> None:
        with self._lock:
            if not self._dpy:
                return
            for b in list(self._pressed_buttons) + [1, 2, 3]:
                self._xtst.XTestFakeButtonEvent(self._dpy, int(b), 0, 0)
            self._pressed_buttons.clear()
            for kc in set(self._pressed_keys) | {k + X11_EVDEV_KEYCODE_OFFSET for k in ALLOWED_MODIFIER_KEYCODES}:
                self._xtst.XTestFakeKeyEvent(self._dpy, int(kc), 0, 0)
            self._pressed_keys.clear()
            self._x11.XFlush(self._dpy)

    def close(self) -> None:
        with self._lock:
            if self._dpy:
                self._x11.XCloseDisplay(self._dpy)
                self._dpy = None
