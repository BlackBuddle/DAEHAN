# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""GTK4 Window Runner for DAEHAN Solace (撫民) v3.7.

CRITICAL ISOLATION INVARIANT:
- Imports ONLY `Gtk 4.0` lazily inside `run_gtk4_app` (NEVER `Gtk 3.0`).
- NEVER exports or relies on `GTK_THEME`.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable

from . import APP_ID, APP_SUBTITLE, APP_TITLE, DEFAULT_BRIDGE_URL, DEFAULT_HMAC_KEY_PATH
from .client import inspect_hmac_key_status
from .controller import SolaceAppController
from .floating_bar import DaehanFloatingBar
from .gtk_theme import NAJEON_GTK4_CSS, get_gtk4_window_xid, query_gtk4_window_bounds
from .models import MotionProfile, SafetyState, SolaceMode, UiState
from .motion_core import DEFAULT_YIELD_COOLDOWN_MS
from .os_control_panel import OsControlPanelController, build_os_control_panel_gtk
from .widgets import build_telemetry_deck_widget

_LOG = logging.getLogger(__name__)


class DaehanSolaceWindow:
    """GTK4 companion window wiring SolaceAppController + live duplex voice + v3.7 badges."""

    def __init__(
        self, app: Any, controller: SolaceAppController, gtk_mod: Any, gdk_mod: Any, glib_mod: Any, pango_mod: Any
    ) -> None:
        self.controller = controller
        self.Gtk = gtk_mod
        self.Gdk = gdk_mod
        self.GLib = glib_mod
        self.Pango = pango_mod
        self.win = self._build_window(app)

    def _build_window(self, app: Any) -> Any:
        Gtk, Gdk, GLib, Pango = self.Gtk, self.Gdk, self.GLib, self.Pango
        controller = self.controller

        win = Gtk.ApplicationWindow(application=app)
        win.set_title(f"{APP_TITLE} ({APP_SUBTITLE})")
        win.set_default_size(500, 740)
        win.set_size_request(430, 560)
        win.add_css_class("solace-window")

        hb = Gtk.HeaderBar()
        hb.add_css_class("solace-header")
        title_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        icon_path = Path(__file__).resolve().parent.parent / "assets" / "daehan-solace.png"
        if icon_path.is_file():
            icon_img = Gtk.Image.new_from_file(str(icon_path))
            icon_img.set_pixel_size(24)
            title_box.append(icon_img)
        lbl_title = Gtk.Label(label=APP_TITLE)
        lbl_title.add_css_class("solace-title")
        lbl_hanja = Gtk.Label(label=APP_SUBTITLE)
        lbl_hanja.add_css_class("solace-hanja-badge")
        tier_badge_lbl = Gtk.Label(label="L0")
        tier_badge_lbl.add_css_class("solace-badge-ok")
        tier_badge_lbl.add_css_class("numeric")
        tier_badge_lbl.set_visible(False)
        for w in (lbl_title, lbl_hanja, tier_badge_lbl):
            title_box.append(w)
        hb.set_title_widget(title_box)

        telemetry_lbl = Gtk.Label(label=controller.telemetry_pill_text())
        telemetry_lbl.add_css_class("solace-telemetry-pill")
        telemetry_lbl.add_css_class("numeric")
        telemetry_lbl.set_ellipsize(Pango.EllipsizeMode.END)
        telemetry_lbl.set_max_width_chars(30)
        btn_collapse_bar = Gtk.Button(label="하단 바 ▾")
        btn_collapse_bar.add_css_class("solace-secondary")
        hb.pack_end(btn_collapse_bar)
        hb.pack_end(telemetry_lbl)
        win.set_titlebar(hb)

        root_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        for edge in ("top", "bottom", "start", "end"):
            getattr(root_box, f"set_margin_{edge}")(12)
        win.set_child(root_box)

        deck_widget, refresh_deck = build_telemetry_deck_widget(Gtk, controller.telemetry_deck)
        root_box.append(deck_widget)

        mode_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        mode_box.set_homogeneous(True)
        mode_buttons: dict[SolaceMode, Any] = {}
        for m in (SolaceMode.GUIDE_ONLY, SolaceMode.CO_PILOT, SolaceMode.AUTONOMOUS):
            btn = Gtk.Button(label=m.label_ko())
            btn.add_css_class("solace-seg")
            mode_buttons[m] = btn
            mode_box.append(btn)
        root_box.append(mode_box)

        speed_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        speed_lbl = Gtk.Label(label="포인터 속도")
        speed_lbl.add_css_class("solace-section-label")
        speed_box.append(speed_lbl)
        speed_buttons: dict[MotionProfile, Any] = {}
        for p in (MotionProfile.NATURAL, MotionProfile.FAST, MotionProfile.INSTANT):
            btn = Gtk.Button(label=p.label_ko())
            btn.add_css_class("solace-seg")
            btn.set_hexpand(True)
            speed_buttons[p] = btn
            speed_box.append(btn)
        root_box.append(speed_box)

        util_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        btn_estop = Gtk.Button(label="즉시 중단 (Esc×2)")
        btn_estop.add_css_class("solace-estop")
        btn_rollback = Gtk.Button(label="되돌리기 (20.6 ms)")
        btn_rollback.add_css_class("solace-secondary")
        btn_marks = Gtk.Button(label="번호 표시 [1..N]")
        btn_marks.add_css_class("solace-secondary")
        btn_voice = Gtk.Button(label="음성 대기")
        btn_voice.add_css_class("solace-secondary")
        for b in (btn_estop, btn_rollback, btn_marks, btn_voice):
            util_box.append(b)
        root_box.append(util_box)

        partial_lbl = Gtk.Label(label="")
        partial_lbl.add_css_class("solace-muted")
        partial_lbl.set_xalign(0.0)
        partial_lbl.set_ellipsize(Pango.EllipsizeMode.END)
        partial_lbl.set_visible(False)
        root_box.append(partial_lbl)

        vlm_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        btn_vlm = Gtk.Button(label="시각 그라운딩 (27L ViT)")
        btn_vlm.add_css_class("solace-vlm-toggle")
        vlm_status_lbl = Gtk.Label(label="27L ViT 시각 그라운딩 대기 · 비밀번호 영역 자동 차단")
        vlm_status_lbl.add_css_class("solace-muted")
        vlm_status_lbl.set_xalign(0.0)
        vlm_status_lbl.set_hexpand(True)
        vlm_status_lbl.set_ellipsize(Pango.EllipsizeMode.END)
        vlm_row.append(btn_vlm)
        vlm_row.append(vlm_status_lbl)
        root_box.append(vlm_row)

        cmd_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        cmd_entry = Gtk.Entry()
        cmd_entry.add_css_class("solace-entry")
        cmd_entry.set_hexpand(True)
        cmd_entry.set_placeholder_text("무엇을 도와드릴까요? (음성 또는 텍스트 입력)")
        btn_run = Gtk.Button(label="실행")
        btn_run.add_css_class("solace-primary")
        cmd_box.append(cmd_entry)
        cmd_box.append(btn_run)
        root_box.append(cmd_box)

        handoff_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        handoff_box.add_css_class("solace-card")
        handoff_box.add_css_class("state-warn")
        handoff_lbl = Gtk.Label(label="비밀번호 직접 입력 후 '계속'을 누르십시오.")
        handoff_lbl.set_xalign(0.0)
        handoff_lbl.set_hexpand(True)
        handoff_lbl.set_wrap(True)
        btn_handoff_resume = Gtk.Button(label="계속")
        btn_handoff_resume.add_css_class("solace-primary")
        handoff_box.append(handoff_lbl)
        handoff_box.append(btn_handoff_resume)
        handoff_box.set_visible(False)
        root_box.append(handoff_box)

        status_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        status_card.add_css_class("solace-card")
        status_head = Gtk.Label(label=controller.status_headline_ko)
        status_head.set_xalign(0.0)
        status_head.set_wrap(True)
        status_scroll = Gtk.ScrolledWindow()
        status_scroll.set_min_content_height(64)
        status_scroll.set_max_content_height(130)
        status_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        status_detail = Gtk.Label(label=controller.status_detail_ko)
        status_detail.add_css_class("solace-muted")
        status_detail.set_xalign(0.0)
        status_detail.set_yalign(0.0)
        status_detail.set_wrap(True)
        status_scroll.set_child(status_detail)

        progress = Gtk.ProgressBar()
        progress.add_css_class("solace-progress")
        progress.set_visible(False)

        approval_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        approval_digest_lbl = Gtk.Label(label="")
        approval_digest_lbl.add_css_class("solace-badge-warn")
        approval_digest_lbl.add_css_class("numeric")
        spoken_code_badge = Gtk.Label(label="")
        spoken_code_badge.add_css_class("solace-badge-warn")
        spoken_code_badge.add_css_class("solace-capture-excluded")
        spoken_code_badge.add_css_class("numeric")
        spoken_code_badge.set_visible(False)
        btn_approve = Gtk.Button(label="승인 실행")
        btn_approve.add_css_class("solace-primary")
        btn_reject = Gtk.Button(label="거절")
        btn_reject.add_css_class("solace-secondary")
        for w in (approval_digest_lbl, spoken_code_badge, btn_approve, btn_reject):
            approval_box.append(w)
        approval_box.set_visible(False)

        think_summary_lbl = Gtk.Label(label="")
        think_summary_lbl.add_css_class("solace-think-summary")
        think_summary_lbl.set_xalign(0.0)
        think_summary_lbl.set_wrap(True)
        think_summary_lbl.set_visible(False)

        btn_start_daemon = Gtk.Button(label="데몬 바로 시작")
        btn_start_daemon.add_css_class("solace-daemon-cta")
        btn_start_daemon.set_visible(bool(controller.is_daemon_offline()))

        for w in (status_head, progress, think_summary_lbl, status_scroll, btn_start_daemon, approval_box):
            status_card.append(w)
        root_box.append(status_card)

        yield_lbl = Gtk.Label(label=controller.human_yield_status_text())
        yield_lbl.add_css_class("solace-yield-strip")
        yield_lbl.add_css_class("numeric")
        yield_lbl.set_xalign(0.0)
        root_box.append(yield_lbl)

        log_scroll = Gtk.ScrolledWindow()
        log_scroll.set_vexpand(True)
        log_scroll.set_min_content_height(88)
        log_list = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        log_scroll.set_child(log_list)
        root_box.append(log_scroll)

        self.os_control = OsControlPanelController(client=controller.client.os_control_client(), sim=controller.sim)
        os_panel_built = build_os_control_panel_gtk(self.os_control, Gtk, glib_mod=GLib, pango_mod=Pango)
        refresh_os_panel = os_panel_built[1] if os_panel_built is not None else None
        os_exp = Gtk.Expander(label="OS 관제 및 설정 ▾")
        os_exp.add_css_class("solace-advanced")
        os_exp.set_expanded(False)
        if os_panel_built is not None:
            os_exp.set_child(os_panel_built[0])
        btn_open_console = Gtk.Button(label="OS 관제 콘솔 열기")
        btn_open_console.add_css_class("solace-secondary")
        btn_open_console.connect("clicked", lambda _b: (self.os_control.open_web_console(), _sync_ui()))
        os_bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        os_bar_lbl = Gtk.Label(label="OS 관제 버스 (/v1/os)")
        os_bar_lbl.add_css_class("solace-section-label")
        os_bar_lbl.set_xalign(0.0)
        os_bar_lbl.set_hexpand(True)
        os_bar.append(os_bar_lbl)
        os_bar.append(btn_open_console)
        root_box.append(os_bar)
        root_box.append(os_exp)

        adv_exp = Gtk.Expander(label="고급 설정 ▾")
        adv_exp.add_css_class("solace-advanced")
        adv_exp.set_expanded(False)
        adv_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        adv_box.set_margin_top(6)

        url_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        url_entry = Gtk.Entry()
        url_entry.add_css_class("solace-entry")
        url_entry.set_hexpand(True)
        url_entry.set_text(controller.client.bridge_url)
        btn_apply_url = Gtk.Button(label="적용")
        btn_apply_url.add_css_class("solace-secondary")
        url_row.append(url_entry)
        url_row.append(btn_apply_url)
        adv_box.append(Gtk.Label(label="로컬 브리지 URL (루프백 전용)", xalign=0.0))
        adv_box.append(url_row)

        holdoff_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        holdoff_row.append(Gtk.Label(label="사람 입력 양보 쿨다운 (ms):", xalign=0.0))
        holdoff_spin = Gtk.SpinButton.new_with_range(500, 10000, 100)
        holdoff_spin.add_css_class("numeric")
        holdoff_spin.set_value(float(DEFAULT_YIELD_COOLDOWN_MS))
        holdoff_row.append(holdoff_spin)
        adv_box.append(holdoff_row)

        hmac_info = inspect_hmac_key_status(controller.hmac_key_file)
        adv_box.append(Gtk.Label(label=f"승인 키 상태: {hmac_info['status_ko']} ({hmac_info['path']})", xalign=0.0))
        hybrid_lbl = Gtk.Label(label=controller.diagnostics_summary(), xalign=0.0)
        adv_box.append(hybrid_lbl)
        voice_caps = controller.voice.probe_capabilities()
        adv_box.append(Gtk.Label(label=f"음성 파이프라인: {voice_caps.status_summary_ko()}", xalign=0.0))
        adv_exp.set_child(adv_box)
        root_box.append(adv_exp)

        busy_lock = threading.Lock()
        busy_flag, refresh_inflight, closed_flag = [False], [False], [False]
        timeout_id: list[int | None] = [None]
        cursor_timeout_id: list[int | None] = [None]
        verified_approve_ts = [0.0]

        def _register_win_xid(target_win: Any) -> None:
            xid = get_gtk4_window_xid(target_win)
            backend = getattr(controller.actuator, "backend", None)
            if xid is not None and backend is not None and hasattr(backend, "register_own_window_xid"):
                try:
                    backend.register_own_window_xid(xid)
                except Exception as exc:
                    _LOG.debug("Window XID registration skipped: %s", exc)

        win.connect("map", lambda _w: _register_win_xid(win))

        def _set_sensitive(sensitive: bool) -> None:
            for w in (btn_run, cmd_entry, btn_approve, btn_reject, btn_rollback, btn_marks, btn_start_daemon):
                w.set_sensitive(sensitive)
            btn_estop.set_sensitive(True)
            if hasattr(self, "floating_bar"):
                self.floating_bar.set_sensitive(sensitive)

        def _sync_ui() -> None:
            if closed_flag[0]:
                return
            for m, b in mode_buttons.items():
                (b.add_css_class if m is controller.mode else b.remove_css_class)("active")
            for p, b in speed_buttons.items():
                (b.add_css_class if p is controller.motion_profile else b.remove_css_class)("active")
            (btn_vlm.add_css_class if controller.vlm_grounding_enabled else btn_vlm.remove_css_class)("active")
            duplex_on = controller.duplex_session is not None and controller.duplex_session.is_running
            btn_voice.set_label("음성 활성 ●" if duplex_on else "음성 대기")
            (btn_voice.add_css_class if duplex_on else btn_voice.remove_css_class)("active")
            pt = controller.partial_transcript.strip()
            partial_lbl.set_visible(bool(pt))
            if pt:
                partial_lbl.set_text(f"🎙 {pt}")
            tier = controller.last_decision_tier.strip()
            tier_badge_lbl.set_visible(bool(tier))
            if tier:
                tier_badge_lbl.set_text(tier)
            handoff_box.set_visible(controller.password_handoff_active)
            if controller.password_handoff_active:
                handoff_lbl.set_text(controller.password_handoff_reason_ko or "비밀번호 직접 입력 후 '계속'을 누르십시오.")
            vlm_status_lbl.set_text(
                f"시각 그라운딩: {'활성' if controller.vlm_grounding_enabled else '비활성'} ({controller.last_vlm_capture_status})"
            )
            telemetry_lbl.set_text(controller.telemetry_pill_text())
            refresh_deck()
            hybrid_lbl.set_text(controller.diagnostics_summary())
            status_head.set_text(controller.status_headline_ko)
            status_detail.set_text(controller.status_detail_ko)
            btn_start_daemon.set_visible(bool(controller.is_daemon_offline()))
            think_txt = controller.last_reasoning_summary.strip()
            think_summary_lbl.set_visible(bool(think_txt))
            if think_txt:
                think_summary_lbl.set_text(f"<think> {think_txt}")
            progress.set_visible(controller.ui_state is UiState.LOADING)
            if controller.ui_state is UiState.LOADING:
                progress.pulse()
            yield_lbl.set_text(controller.human_yield_status_text())
            for cls_name in ("state-warn", "state-err", "state-stale"):
                status_card.remove_css_class(cls_name)
            if controller.safety_state in (SafetyState.AWAITING_APPROVAL, SafetyState.PREEMPTED, SafetyState.PASSWORD_HANDOFF):
                status_card.add_css_class("state-warn")
            elif controller.safety_state is SafetyState.E_STOP or controller.ui_state is UiState.ERROR:
                status_card.add_css_class("state-err")
            elif controller.safety_state is SafetyState.DISCONNECTED:
                status_card.add_css_class("state-stale")
            ch = controller.pending_challenge
            approval_box.set_visible(ch is not None)
            if ch is not None:
                approval_digest_lbl.set_text(f"SHA256 {ch.short_digest()}")
                has_spoken = ch.spoken_challenge_code is not None
                spoken_code_badge.set_visible(has_spoken)
                if has_spoken:
                    spoken_code_badge.set_text(f"승인 {ch.spoken_challenge_code}")
            else:
                spoken_code_badge.set_visible(False)
            child = log_list.get_first_child()
            while child is not None:
                nxt = child.get_next_sibling()
                log_list.remove(child)
                child = nxt
            for entry in reversed(controller.logs):
                row = Gtk.Label(label=f"[{entry.timestamp}] {entry.message_ko}")
                row.add_css_class("solace-log-row")
                row.add_css_class("numeric")
                row.set_xalign(0.0)
                row.set_ellipsize(Pango.EllipsizeMode.END)
                log_list.append(row)
            if refresh_os_panel is not None:
                refresh_os_panel()
            if hasattr(self, "floating_bar"):
                self.floating_bar.sync_ui(studio_visible=bool(win.get_visible()))

        def _schedule_sync(restore: bool = False) -> None:
            def _on_idle() -> bool:
                if closed_flag[0]:
                    return False
                if restore:
                    _set_sensitive(True)
                _sync_ui()
                return False

            GLib.idle_add(_on_idle)

        def _run_worker(work: Callable[[], Any], *, loading_headline: str | None = None) -> bool:
            with busy_lock:
                if busy_flag[0] or closed_flag[0]:
                    controller.append_log("이전 작업 진행 중 · 완료 후 다시 시도하십시오.")
                    _sync_ui()
                    return False
                busy_flag[0] = True
            if loading_headline is not None:
                controller.ui_state = UiState.LOADING
                controller.status_headline_ko = loading_headline
            _set_sensitive(False)
            _sync_ui()

            def _thread_main() -> None:
                try:
                    work()
                except Exception as exc:
                    controller.ui_state = UiState.ERROR
                    controller.status_headline_ko = "작업 처리 오류"
                    controller.status_detail_ko = str(exc)
                    controller.append_log(f"오류: {str(exc)[:80]}")
                finally:
                    with busy_lock:
                        busy_flag[0] = False
                    _schedule_sync(restore=True)

            threading.Thread(target=_thread_main, name="solace-ui-worker", daemon=True).start()
            return True

        for m, btn in mode_buttons.items():
            btn.connect("clicked", lambda _b, _m=m: (controller.set_mode(_m), _sync_ui()))
        for p, btn in speed_buttons.items():
            btn.connect("clicked", lambda _b, _p=p: (controller.set_motion_profile(_p), _sync_ui()))

        def _on_estop(_b: Any) -> None:
            if controller.sim:
                controller.trigger_estop("user_button")
                _sync_ui()
                return
            controller.trigger_estop_local("user_button")
            _sync_ui()
            threading.Thread(
                target=lambda: controller.client.post_cancel(controller.session_id, reason="user_button"),
                name="solace-estop-cancel", daemon=True,
            ).start()

        def _on_voice_clicked(_b: Any = None) -> None:
            controller.toggle_voice_duplex()
            _sync_ui()

        def _on_start_daemon(_b: Any = None) -> None:
            _run_worker(
                controller.start_daemon_service,
                loading_headline="추론 데몬(daehand) 기동 및 VRAM 점검 중...",
            )

        def _on_collapse_to_bar(_b: Any = None) -> None:
            win.set_visible(False)
            self.floating_bar.present()
            self.floating_bar.reposition_to_active_monitor(force=True)
            _sync_ui()

        def _on_toggle_studio() -> None:
            show_studio = not bool(win.get_visible())
            win.set_visible(show_studio)
            if show_studio:
                win.present()
            _sync_ui()

        btn_collapse_bar.connect("clicked", _on_collapse_to_bar)
        btn_start_daemon.connect("clicked", _on_start_daemon)
        btn_estop.connect("clicked", _on_estop)
        btn_rollback.connect("clicked", lambda _b: _run_worker(controller.trigger_rollback, loading_headline="되돌리기 실행 중..."))
        btn_marks.connect("clicked", lambda _b: _run_worker(lambda: controller.toggle_marks(solace_window_bounds=query_gtk4_window_bounds(win))))
        btn_voice.connect("clicked", _on_voice_clicked)
        btn_vlm.connect("clicked", lambda _b: (controller.set_vlm_grounding(not controller.vlm_grounding_enabled), _sync_ui()))
        btn_handoff_resume.connect("clicked", lambda _b: (controller.resume_from_password_handoff(), _sync_ui()))

        def _submit_text_goal(goal_text: str) -> None:
            if not goal_text.strip():
                return
            bounds = query_gtk4_window_bounds(win) if win.get_visible() else query_gtk4_window_bounds(self.floating_bar.win)
            _run_worker(
                lambda: controller.submit_goal(goal_text, solace_window_bounds=bounds, source="text"),
                loading_headline="화면 요소 분석 및 계획 수립 중...",
            )

        def _on_submit_goal(_w: Any) -> None:
            _submit_text_goal(cmd_entry.get_text())

        btn_run.connect("clicked", _on_submit_goal)
        cmd_entry.connect("activate", _on_submit_goal)

        def _on_open_os_control() -> None:
            win.set_visible(True)
            os_exp.set_expanded(True)
            win.present()
            _sync_ui()

        self.floating_bar = DaehanFloatingBar(
            app,
            controller,
            Gtk,
            Gdk,
            GLib,
            Pango,
            on_submit_goal=_submit_text_goal,
            on_toggle_voice=_on_voice_clicked,
            on_estop=lambda: _on_estop(None),
            on_start_daemon=_on_start_daemon,
            on_toggle_studio=_on_toggle_studio,
            on_open_os_control=_on_open_os_control,
            on_open_web_console=self.os_control.open_web_console,
            os_control_controller=self.os_control,
        )

        def _set_both_opacity(alpha: float) -> bool:
            if not closed_flag[0]:
                win.set_opacity(alpha)
                self.floating_bar.set_opacity(alpha)
            return False

        controller.bind_window_park_hooks(
            lambda: GLib.idle_add(_set_both_opacity, 0.0),
            lambda: GLib.idle_add(_set_both_opacity, 1.0),
        )

        approve_gesture = Gtk.GestureClick.new()
        approve_gesture.set_button(1)
        approve_gesture.set_propagation_phase(Gtk.PropagationPhase.CAPTURE)

        def _on_approve_released(_g: Any, n_press: int, x: float, y: float) -> None:
            verified_approve_ts[0] = 0.0
            if n_press < 1 or controller.actuator.is_actuating:
                return
            if not (0.0 <= x <= float(btn_approve.get_width()) and 0.0 <= y <= float(btn_approve.get_height())):
                return
            ev = approve_gesture.get_last_event(approve_gesture.get_current_sequence())
            if ev is None or ev.get_event_type() != Gdk.EventType.BUTTON_RELEASE or int(ev.get_time()) <= 0:
                return
            if hasattr(ev, "get_pointer_emulated") and ev.get_pointer_emulated():
                return
            dev = ev.get_device()
            if dev is None or dev.get_source() not in (
                Gdk.InputSource.MOUSE, Gdk.InputSource.TOUCHPAD, Gdk.InputSource.TOUCHSCREEN, Gdk.InputSource.PEN,
            ):
                return
            verified_approve_ts[0] = time.monotonic()

        approve_gesture.connect("released", _on_approve_released)
        btn_approve.add_controller(approve_gesture)

        def _on_approve_clicked(_b: Any) -> None:
            ts = verified_approve_ts[0]
            verified_approve_ts[0] = 0.0
            is_human = (ts > 0.0) and ((time.monotonic() - ts) <= 0.25) and (not controller.actuator.is_actuating)
            if not is_human:
                controller.approve_pending_on_human_click(is_physical_human_click=False)
                _sync_ui()
                return
            bounds = query_gtk4_window_bounds(win)
            _run_worker(
                lambda: controller.approve_pending_on_human_click(is_physical_human_click=True, solace_window_bounds=bounds),
                loading_headline="승인 서명 및 동작 실행 중...",
            )

        btn_approve.connect("clicked", _on_approve_clicked)
        btn_reject.connect("clicked", lambda _b: _run_worker(controller.reject_pending))

        def _on_apply_url(_b: Any) -> None:
            try:
                controller.client.set_bridge_url(url_entry.get_text())
                self.os_control.set_base_url(controller.client.bridge_url)
                controller.append_log(f"브리지 URL 변경: {controller.client.bridge_url}")
            except ValueError as exc:
                controller.append_log(f"루프백 URL 오류: {exc}")
                _sync_ui()
                return
            _run_worker(lambda: (controller.refresh_status(), self.os_control.refresh_all()))

        btn_apply_url.connect("clicked", _on_apply_url)
        holdoff_spin.connect("value-changed", lambda sp: (controller.set_holdoff_cooldown_ms(int(sp.get_value())), _sync_ui()))

        def _trigger_bg_refresh() -> bool:
            if closed_flag[0]:
                return False
            yield_lbl.set_text(controller.human_yield_status_text())
            if controller.ui_state is UiState.LOADING:
                progress.pulse()
            with busy_lock:
                if busy_flag[0] or refresh_inflight[0]:
                    return True
                refresh_inflight[0] = True

            def _poll_thread() -> None:
                try:
                    controller.refresh_status()
                    self.os_control.refresh_all()
                except Exception as exc:
                    _LOG.debug("Background status poll skipped: %s", exc)
                finally:
                    with busy_lock:
                        refresh_inflight[0] = False
                    _schedule_sync()

            threading.Thread(target=_poll_thread, name="solace-status-poll", daemon=True).start()
            return True

        try:
            controller.overlay.start()
            controller.overlay.set_hud(controller.mode.hud_tag(), visible=True)
            controller.sync_cursor_overlay(force=True)
        except Exception as exc:
            controller.append_log(f"오버레이 비활성 상태로 계속합니다: {str(exc)[:80]}")

        def _tick_cursor_and_bar() -> bool:
            if closed_flag[0]:
                return False
            controller.sync_cursor_overlay()
            self.floating_bar.reposition_to_active_monitor()
            pt = controller.partial_transcript.strip()
            partial_lbl.set_visible(bool(pt))
            if pt:
                partial_lbl.set_text(f"🎙 {pt}")
            self.floating_bar.sync_ui(studio_visible=bool(win.get_visible()))
            return True

        _sync_ui()
        _trigger_bg_refresh()
        timeout_id[0] = GLib.timeout_add(1500, _trigger_bg_refresh)
        cursor_timeout_id[0] = GLib.timeout_add(150, _tick_cursor_and_bar)

        def _on_close(_w: Any) -> bool:
            closed_flag[0] = True
            for tid_box in (timeout_id, cursor_timeout_id):
                if tid_box[0] is not None:
                    try:
                        GLib.source_remove(tid_box[0])
                    except Exception as exc:
                        _LOG.debug("Timer removal skipped during close: %s", exc)
                    tid_box[0] = None
            self.floating_bar.close()
            controller.close()
            return False

        win.connect("close-request", _on_close)
        return win


def run_gtk4_app(
    bridge_url: str = DEFAULT_BRIDGE_URL,
    hmac_key_file: str | Path = DEFAULT_HMAC_KEY_PATH,
    sim: bool = False,
    voice_duplex: bool = False,
) -> int:
    """Launch the GTK4 DAEHAN Solace companion window (imports Gtk 4.0 exclusively)."""
    os.environ.pop("GTK_THEME", None)
    import gi  # type: ignore[import-not-found]

    gi.require_version("Gtk", "4.0")
    gi.require_version("Gdk", "4.0")
    gi.require_version("Pango", "1.0")
    from gi.repository import Gdk, Gio, GLib, Gtk, Pango  # type: ignore[import-not-found]

    controller = SolaceAppController(bridge_url=bridge_url, hmac_key_file=hmac_key_file, sim=sim)
    if voice_duplex:
        controller.toggle_voice_duplex()
    app = Gtk.Application(application_id=APP_ID, flags=Gio.ApplicationFlags.FLAGS_NONE)
    active_win: list[DaehanSolaceWindow | None] = [None]

    def _on_activate(gtk_app: Any) -> None:
        if active_win[0] is not None:
            active_win[0].win.present()
            active_win[0].floating_bar.present()
            return
        provider = Gtk.CssProvider()
        provider.load_from_data(NAJEON_GTK4_CSS.encode("utf-8"))
        display = Gdk.Display.get_default()
        if display is not None:
            Gtk.StyleContext.add_provider_for_display(display, provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
        active_win[0] = DaehanSolaceWindow(gtk_app, controller, Gtk, Gdk, GLib, Pango)
        active_win[0].win.present()
        active_win[0].floating_bar.present()

    app.connect("activate", _on_activate)
    try:
        return int(app.run([]))
    finally:
        controller.close()
