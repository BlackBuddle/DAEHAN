# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""GTK4 Undecorated Floating Command Bar for DAEHAN Solace v3.7.

CRITICAL ISOLATION INVARIANT:
- Uses ONLY the caller-provided `Gtk 4.0` module (NEVER imports `Gtk 3.0`).
- NEVER exports or relies on `GTK_THEME`.
"""
from __future__ import annotations

import logging
from typing import Any, Callable

from .controller import SolaceAppController
from .gtk_theme import get_gtk4_window_xid, position_gtk4_floating_bar_on_x11
from .models import SafetyState, UiState

_LOG = logging.getLogger(__name__)

FLOATING_BAR_WIDTH: int = 640
FLOATING_BAR_HEIGHT: int = 52
FLOATING_BAR_BOTTOM_MARGIN: int = 28


class DaehanFloatingBar:
    """Undecorated slim GTK4 floating command bar positioned at active-monitor bottom-center."""

    def __init__(
        self,
        app: Any,
        controller: SolaceAppController,
        gtk_mod: Any,
        gdk_mod: Any,
        glib_mod: Any,
        pango_mod: Any,
        *,
        on_submit_goal: Callable[[str], None],
        on_toggle_voice: Callable[[], None],
        on_estop: Callable[[], None],
        on_start_daemon: Callable[[], None],
        on_toggle_studio: Callable[[], None],
        on_open_os_control: Callable[[], None] | None = None,
        on_open_web_console: Callable[[], None] | None = None,
        os_control_controller: Any | None = None,
    ) -> None:
        self.controller = controller
        self.Gtk = gtk_mod
        self.Gdk = gdk_mod
        self.GLib = glib_mod
        self.Pango = pango_mod
        self._on_submit_goal = on_submit_goal
        self._on_toggle_voice = on_toggle_voice
        self._on_estop = on_estop
        self._on_start_daemon = on_start_daemon
        self._on_toggle_studio = on_toggle_studio
        self._on_open_os_control = on_open_os_control
        self._on_open_web_console = on_open_web_console
        self._os_control_controller = os_control_controller
        self._closed: bool = False
        self._last_monitor_key: tuple[str, int, int, int, int] | None = None
        self._registered_xid: int | None = None
        self._bar_width: int = FLOATING_BAR_WIDTH
        self._bar_height: int = FLOATING_BAR_HEIGHT

        self.win = self._build_window(app)

    def _build_window(self, app: Any) -> Any:
        Gtk, Pango = self.Gtk, self.Pango
        win = Gtk.Window(application=app)
        win.set_decorated(False)
        win.set_resizable(False)
        win.set_default_size(self._bar_width, self._bar_height)
        win.set_title("DAEHAN Solace Bar")
        win.add_css_class("solace-floating-bar")

        shell = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        shell.add_css_class("solace-floating-shell")
        win.set_child(shell)

        self.status_pill = Gtk.Label(label="DRIVE 대기")
        self.status_pill.add_css_class("solace-status-pill")
        self.status_pill.set_ellipsize(Pango.EllipsizeMode.END)
        self.status_pill.set_max_width_chars(22)

        self.btn_voice = Gtk.Button(label="음성")
        self.btn_voice.add_css_class("solace-secondary")
        self.btn_voice.connect("clicked", lambda _b: self._on_toggle_voice())

        self.cmd_entry = Gtk.Entry()
        self.cmd_entry.add_css_class("solace-entry")
        self.cmd_entry.set_hexpand(True)
        self.cmd_entry.set_placeholder_text("빠른 명령 입력 (Enter)...")

        self.btn_run = Gtk.Button(label="실행")
        self.btn_run.add_css_class("solace-primary")

        self.btn_start_daemon = Gtk.Button(label="데몬 바로 시작")
        self.btn_start_daemon.add_css_class("solace-daemon-cta")
        self.btn_start_daemon.set_visible(bool(self.controller.is_daemon_offline()))
        self.btn_start_daemon.connect("clicked", lambda _b: self._on_start_daemon())

        self.btn_estop = Gtk.Button(label="중단")
        self.btn_estop.add_css_class("solace-estop")
        self.btn_estop.connect("clicked", lambda _b: self._on_estop())

        self.btn_os_control = Gtk.Button(label="OS 관제")
        self.btn_os_control.add_css_class("solace-secondary")
        self.btn_os_control.add_css_class("numeric")

        def _on_os_pill_clicked(_b: Any) -> None:
            if self._on_open_os_control is not None:
                self._on_open_os_control()
            elif self._on_open_web_console is not None:
                self._on_open_web_console()
            else:
                self._on_toggle_studio()

        self.btn_os_control.connect("clicked", _on_os_pill_clicked)

        self.btn_toggle_studio = Gtk.Button(label="창 접기 ▾")
        self.btn_toggle_studio.add_css_class("solace-secondary")
        self.btn_toggle_studio.connect("clicked", lambda _b: self._on_toggle_studio())

        def _submit_from_bar(_w: Any) -> None:
            text = self.cmd_entry.get_text().strip()
            if not text:
                return
            self.cmd_entry.set_text("")
            self._on_submit_goal(text)

        self.cmd_entry.connect("activate", _submit_from_bar)
        self.btn_run.connect("clicked", _submit_from_bar)

        for widget in (
            self.status_pill,
            self.btn_voice,
            self.cmd_entry,
            self.btn_run,
            self.btn_start_daemon,
            self.btn_estop,
            self.btn_os_control,
            self.btn_toggle_studio,
        ):
            shell.append(widget)

        win.connect("map", lambda _w: self.reposition_to_active_monitor(force=True))
        return win

    def present(self) -> None:
        if not self._closed:
            self.win.present()

    def register_own_xid(self) -> int | None:
        """Register this floating bar's X11 XID with the actuator backend for focus restoration."""
        if self._closed:
            return None
        xid = get_gtk4_window_xid(self.win)
        if xid is not None and xid != self._registered_xid:
            backend = getattr(self.controller.actuator, "backend", None)
            if backend is not None and hasattr(backend, "register_own_window_xid"):
                try:
                    backend.register_own_window_xid(xid)
                    self._registered_xid = xid
                except Exception as exc:
                    _LOG.debug("Floating bar XID registration skipped: %s", exc)
        return xid

    def _status_text_and_severity(self) -> tuple[str, str]:
        ctrl = self.controller
        pt = ctrl.partial_transcript.strip()
        if pt:
            return (f"음성 · {pt}", "sev-ok")
        if ctrl.is_daemon_offline():
            return ("데몬 오프라인", "sev-stale")
        if ctrl.safety_state is SafetyState.E_STOP:
            return ("비상 중단", "sev-err")
        if ctrl.safety_state is SafetyState.AWAITING_APPROVAL:
            return ("승인 대기", "sev-warn")
        if ctrl.safety_state is SafetyState.PASSWORD_HANDOFF:
            return ("비밀번호 입력", "sev-warn")
        if ctrl.safety_state is SafetyState.PREEMPTED:
            return ("사람 입력 양보", "sev-warn")
        if ctrl.ui_state is UiState.LOADING:
            return ("작업 수행 중", "sev-ok")
        return (f"{ctrl.mode.hud_tag()} 대기", "sev-ok")

    def sync_ui(self, studio_visible: bool) -> None:
        """Refresh status pill, voice toggle, daemon CTA visibility, and studio toggle label."""
        if self._closed:
            return
        text, sev = self._status_text_and_severity()
        self.status_pill.set_text(text)
        for cls in ("sev-ok", "sev-warn", "sev-err", "sev-stale"):
            self.status_pill.remove_css_class(cls)
        self.status_pill.add_css_class(sev)

        duplex_on = self.controller.duplex_session is not None and self.controller.duplex_session.is_running
        self.btn_voice.set_label("음성 ●" if duplex_on else "음성")
        (self.btn_voice.add_css_class if duplex_on else self.btn_voice.remove_css_class)("active")

        self.btn_start_daemon.set_visible(bool(self.controller.is_daemon_offline()))
        if self._os_control_controller is not None:
            self.btn_os_control.set_label(self._os_control_controller.state.compact_idle_pill_text())
        self.btn_toggle_studio.set_label("창 접기 ▾" if studio_visible else "창 펼치기 ▴")

    def reposition_to_active_monitor(self, force: bool = False) -> bool:
        """Move the floating bar to bottom-center of the active monitor on X11."""
        if self._closed:
            return False
        self.register_own_xid()
        mon = self.controller.active_monitor_rect()
        if mon is None:
            return False
        key = (mon.name, mon.x, mon.y, mon.width, mon.height)
        if not force and key == self._last_monitor_key:
            return False
        moved = position_gtk4_floating_bar_on_x11(
            self.win,
            mon,
            bar_width=self._bar_width,
            bar_height=self._bar_height,
            bottom_margin=FLOATING_BAR_BOTTOM_MARGIN,
        )
        self.register_own_xid()
        if moved:
            self._last_monitor_key = key
        return moved

    def set_sensitive(self, sensitive: bool) -> None:
        if self._closed:
            return
        for widget in (self.cmd_entry, self.btn_run, self.btn_start_daemon):
            widget.set_sensitive(sensitive)
        self.btn_estop.set_sensitive(True)

    def set_opacity(self, alpha: float) -> None:
        if self._closed:
            return
        self.win.set_opacity(max(0.0, min(1.0, float(alpha))))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.win.close()
        except Exception as exc:
            _LOG.debug("Floating bar close skipped: %s", exc)
