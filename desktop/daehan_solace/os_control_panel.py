# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Headless/sim-safe OS Control & Settings state controller + optional GTK4 panel builder.

Hard invariants:
- Pure Python state & controller work with zero GTK/gi dependency (headless test safe).
- Optional GTK4 builder (`build_os_control_panel_gtk`) imports ONLY `Gtk 4.0` lazily
  (NEVER `Gtk 3.0`), matches `DESIGN.md` Couture Ottchil CSS classes, and never crashes
  when `gi`/GTK4 is absent.
- Honest offline telemetry (`connected=False` -> `--` / `미연결`, never synthetic live VRAM).
- `webbrowser.open` is invoked ONLY on explicit user click in non-sim mode.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import threading
from typing import Any, Callable
import webbrowser

from .os_control_client import (
    DEFAULT_FONT_SCALE_PCT, DEFAULT_IDLE_TIMEOUT_SECS, DEFAULT_OS_CONTROL_TIMEOUT_S,
    DEFAULT_OS_CONTROL_URL, DEFAULT_RESERVE_PCT, MAX_FONT_SCALE_PCT, MAX_PARALLEL_WORKSPACES,
    MIN_FONT_SCALE_PCT, OsControlClient, OsControlResponse, OsSettings,
    console_models_url, console_ui_url,
)
from .os_control_ext import (
    apply_panel_a11y_css, build_a11y_settings_gtk, build_path_pickers_gtk,
    open_native_or_api_picker, run_ubuntu_a11y_sync,
)

IDLE_DIAL_PRESETS: tuple[tuple[str, str, float], ...] = (
    ("max_speed", "최대 속도 12%", 12.0), ("balanced", "균형 공존 45%", 45.0), ("low_mem", "저메모리 60%", 60.0),
)
GUARD_MODE_SPECS: tuple[tuple[str, str], ...] = (("off", "해제 (Off)"), ("audit", "감사 (Audit)"), ("enforce", "강제 (Enforce)"))


def _opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _opt_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return None if (isinstance(val, float) and not math.isfinite(val)) else int(val)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class WorkspaceCard:
    """Snapshot of a single parallel OS workspace (`WS1..WS8`)."""

    id: int
    label: str
    backend: str = "piped_interactive"
    seat_id: str = ""
    wayland_display: str = ""
    pid: int = 0
    alive: bool = False
    seat0_isolated: bool = True
    inputs_dispatched: int = 0
    last_output_preview: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkspaceCard":
        ws_id = _opt_int(data.get("id")) or 0
        return cls(
            id=ws_id, label=str(data.get("label") or f"WS{ws_id}"),
            backend=str(data.get("backend") or "piped_interactive"),
            seat_id=str(data.get("seat_id") or f"seat-ws{ws_id}"),
            wayland_display=str(data.get("wayland_display") or ""),
            pid=_opt_int(data.get("pid")) or 0, alive=bool(data.get("alive", False)),
            seat0_isolated=bool(data.get("seat0_isolated", True)),
            inputs_dispatched=_opt_int(data.get("inputs_dispatched")) or 0,
            last_output_preview=str(data.get("last_output_preview") or ""),
        )


@dataclass
class OsControlState:
    """Pure-Python snapshot for the OS Control & Settings surface."""

    connected: bool = False
    offline_reason: str | None = None
    profile: str = "desktop"
    guard_mode: str = "audit"
    guard_audit_count: int = 0
    reserve_pct: float = DEFAULT_RESERVE_PCT
    idle_timeout_secs: int = DEFAULT_IDLE_TIMEOUT_SECS
    lease_pinned: bool = False
    seat0_human_preempt: bool = True
    cpu_ai_core_pct: int | None = None
    live_vram_free_mib: float | None = None
    target_vram_free_mib: float | None = None
    active_vq_chunks: int | None = None
    target_vq_chunks: int | None = None
    target_ple_budget_mib: float | None = None
    ssd_tier3_prefetch_active: bool = False
    ssd_tier3_attached: bool = False
    estimated_speed_ratio: float | None = None
    max_parallel_workspaces: int = MAX_PARALLEL_WORKSPACES
    settings: dict[str, Any] = field(default_factory=dict)
    workspaces: list[WorkspaceCard] = field(default_factory=list)
    ports: list[dict[str, Any]] = field(default_factory=list)
    apps: list[dict[str, Any]] = field(default_factory=list)
    active_model_id: str | None = None
    active_model_quant: str = ""
    pinned_model_id: str | None = None
    registry_models: list[dict[str, Any]] = field(default_factory=list)
    model_jobs: list[dict[str, Any]] = field(default_factory=list)
    model_job_busy: bool = False
    game_mode_active: bool = False
    saved_pre_game_reserve_pct: float = DEFAULT_RESERVE_PCT
    events: list[dict[str, Any]] = field(default_factory=list)
    font_scale_pct: int = DEFAULT_FONT_SCALE_PCT
    high_contrast: bool = False
    reduce_motion: bool = False
    screen_reader_hints: bool = True
    keyboard_hints: bool = True
    ubuntu_a11y_sync: bool = True
    sleep_excluded_apps: list[str] = field(default_factory=list)
    scan_dir_path: str = ""
    import_source_path: str = ""
    export_output_path: str = ""
    last_error: str | None = None
    last_error_code: str | None = None
    last_status_ko: str = "OS 관제 버스 미연결 (오프라인)"

    def parsed_settings(self) -> OsSettings:
        merged = dict(self.settings)
        merged.update({
            "reserve_pct": self.reserve_pct, "idle_timeout_secs": self.idle_timeout_secs,
            "lease_pinned": self.lease_pinned, "guard_mode": self.guard_mode,
            "max_parallel_workspaces": self.max_parallel_workspaces, "seat0_human_preempt": self.seat0_human_preempt,
            "font_scale_pct": self.font_scale_pct, "high_contrast": self.high_contrast,
            "reduce_motion": self.reduce_motion, "screen_reader_hints": self.screen_reader_hints,
            "keyboard_hints": self.keyboard_hints, "ubuntu_a11y_sync": self.ubuntu_a11y_sync,
            "sleep_excluded_apps": list(self.sleep_excluded_apps),
        })
        return OsSettings.from_dict(merged)

    def a11y_summary_ko(self) -> str:
        hc = "ON" if self.high_contrast else "OFF"
        rm = "ON" if self.reduce_motion else "OFF"
        ub = "ON" if self.ubuntu_a11y_sync else "OFF"
        return f"글꼴 {self.font_scale_pct}% · 고대비 {hc} · 동작 줄이기 {rm} · 우분투 연동 {ub}"

    def is_saebyeok_locked(self) -> bool:
        return self.profile.strip().lower() == "saebyeok"

    def active_idle_preset_key(self) -> str | None:
        return next((k for k, _l, pct in IDLE_DIAL_PRESETS if abs(self.reserve_pct - pct) <= 0.5), None)

    def compact_idle_pill_text(self) -> str:
        if not self.connected:
            return "OS 미연결"
        tag = "게임" if self.game_mode_active else "여유"
        return f"{tag} {self.reserve_pct:.0f}% · {self.guard_mode.upper()}"

    def game_mode_button_label(self) -> str:
        return f"게임 모드 ON ({self.saved_pre_game_reserve_pct:.0f}% 복원)" if self.game_mode_active else "게임 모드 (80%)"

    def model_summary_ko(self) -> str:
        if not self.connected:
            return "모델: 미연결 (--)"
        active = self.active_model_id or "언로드됨"
        quant = f" ({self.active_model_quant})" if self.active_model_id and self.active_model_quant else ""
        job_tag = " · 변환 중" if self.model_job_busy else ""
        return f"활성 모델: {active}{quant} · 등록 {len(self.registry_models)}개{job_tag}"

    def summary_ko(self) -> str:
        if not self.connected:
            return "OS 관제 버스 미연결 · VRAM -- · VQ -- · 작업장 --"
        vram = f"{self.live_vram_free_mib:.0f} MiB" if self.live_vram_free_mib is not None else "--"
        vq = f"{self.active_vq_chunks}" if self.active_vq_chunks is not None else "--"
        spd = f"{self.estimated_speed_ratio * 100.0:.0f}%" if self.estimated_speed_ratio is not None else "--"
        tier3 = "연결" if self.ssd_tier3_attached else "미연결"
        return (
            f"여유 {self.reserve_pct:.0f}% · VRAM {vram} · VQ {vq} · 속도 {spd} "
            f"· Tier-3 {tier3} · WS {len(self.workspaces)}/{self.max_parallel_workspaces}"
        )


class OsControlPanelController:
    """Headless/sim-safe controller syncing `OsControlState` against `OsControlClient`."""

    def __init__(
        self, client: OsControlClient | None = None, *, base_url: str = DEFAULT_OS_CONTROL_URL,
        timeout_s: float = DEFAULT_OS_CONTROL_TIMEOUT_S, bearer_token: str | None = None,
        sim: bool = False, url_opener: Callable[[str], bool] | None = None,
    ) -> None:
        self.client: OsControlClient = (
            client if client is not None else OsControlClient(base_url=base_url, timeout_s=timeout_s, bearer_token=bearer_token)
        )
        self.sim, self._url_opener, self.state = bool(sim), url_opener, OsControlState()

    def console_url(self) -> str: return console_ui_url(self.client.base_url)
    def models_hub_url(self) -> str: return console_models_url(self.client.base_url)
    def set_base_url(self, url: str) -> None: self.client.set_base_url(url)
    def can_disable_guard(self) -> bool: return not self.state.is_saebyeok_locked()

    def _mark_offline(self, reason: str | None) -> OsControlState:
        st = self.state
        st.connected, st.offline_reason = False, (reason or "OS 관제 버스 미연결")
        st.cpu_ai_core_pct = st.active_vq_chunks = st.target_vq_chunks = None
        st.live_vram_free_mib = st.target_vram_free_mib = st.target_ple_budget_mib = st.estimated_speed_ratio = None
        st.ssd_tier3_attached = st.model_job_busy = st.game_mode_active = False
        st.saved_pre_game_reserve_pct = DEFAULT_RESERVE_PCT
        st.active_model_id, st.pinned_model_id, st.active_model_quant = None, None, ""
        st.workspaces, st.ports, st.apps, st.registry_models, st.model_jobs, st.events = [], [], [], [], [], []
        st.last_error, st.last_error_code = reason, "unreachable"
        st.last_status_ko = "OS 관제 버스 미연결 (오프라인)"
        return st

    def _apply_arbiter_data(self, data: dict[str, Any]) -> None:
        st = self.state
        if (rp := _opt_float(data.get("reserve_pct"))) is not None: st.reserve_pct = rp
        if (to := _opt_int(data.get("idle_timeout_secs"))) is not None: st.idle_timeout_secs = to
        if isinstance(data.get("lease_pinned"), bool): st.lease_pinned = bool(data["lease_pinned"])
        st.cpu_ai_core_pct = _opt_int(data.get("cpu_ai_core_pct"))
        st.live_vram_free_mib = _opt_float(data.get("live_vram_free_mib"))
        st.target_vram_free_mib = _opt_float(data.get("target_vram_free_mib"))
        st.active_vq_chunks, st.target_vq_chunks = _opt_int(data.get("active_vq_chunks")), _opt_int(data.get("target_vq_chunks"))
        st.target_ple_budget_mib = _opt_float(data.get("target_ple_budget_mib"))
        st.ssd_tier3_prefetch_active = bool(data.get("ssd_tier3_prefetch_active", False))
        st.ssd_tier3_attached = bool(data.get("ssd_tier3_attached", False))
        st.estimated_speed_ratio = _opt_float(data.get("estimated_speed_ratio"))

    def _apply_guard_data(self, data: dict[str, Any]) -> None:
        mode = str(data.get("mode") or "").strip().lower()
        if mode in ("off", "audit", "enforce"): self.state.guard_mode = mode
        prof = str(data.get("profile") or "").strip().lower()
        if prof: self.state.profile = prof
        if (cnt := _opt_int(data.get("audit_count"))) is not None: self.state.guard_audit_count = cnt

    def _apply_settings_data(self, data: dict[str, Any]) -> None:
        raw_settings = data.get("settings")
        if isinstance(raw_settings, dict):
            parsed = OsSettings.from_dict(raw_settings)
            st = self.state
            st.settings = {**raw_settings, **parsed.to_dict()}
            st.reserve_pct, st.idle_timeout_secs = parsed.reserve_pct, parsed.idle_timeout_secs
            st.lease_pinned, st.seat0_human_preempt = parsed.lease_pinned, parsed.seat0_human_preempt
            if parsed.guard_mode in ("off", "audit", "enforce"): st.guard_mode = parsed.guard_mode
            if 1 <= parsed.max_parallel_workspaces <= MAX_PARALLEL_WORKSPACES: st.max_parallel_workspaces = parsed.max_parallel_workspaces
            st.font_scale_pct, st.high_contrast, st.reduce_motion = parsed.font_scale_pct, parsed.high_contrast, parsed.reduce_motion
            st.screen_reader_hints, st.keyboard_hints = parsed.screen_reader_hints, parsed.keyboard_hints
            st.ubuntu_a11y_sync, st.sleep_excluded_apps = parsed.ubuntu_a11y_sync, list(parsed.sleep_excluded_apps)
        prof = str(data.get("profile") or "").strip().lower()
        if prof: self.state.profile = prof
        live = data.get("live")
        if isinstance(live, dict):
            if isinstance(live.get("arbiter"), dict): self._apply_arbiter_data(live["arbiter"])
            if isinstance(live.get("guard"), dict): self._apply_guard_data(live["guard"])

    def _apply_workspaces_data(self, data: dict[str, Any]) -> None:
        raw = data.get("workspaces")
        if isinstance(raw, list):
            cards = [WorkspaceCard.from_dict(item) for item in raw if isinstance(item, dict)]
            cards.sort(key=lambda c: c.id)
            self.state.workspaces = cards
        mx = _opt_int(data.get("max_workspaces"))
        if mx is not None and 1 <= mx <= MAX_PARALLEL_WORKSPACES:
            self.state.max_parallel_workspaces = mx

    def _apply_loaded_models_data(self, data: dict[str, Any]) -> None:
        items = data.get("data")
        if isinstance(items, list) and items and isinstance(items[0], dict):
            self.state.active_model_id = str(items[0].get("id") or "") or None
            self.state.active_model_quant = str(items[0].get("quantization") or "")
        elif isinstance(items, list):
            self.state.active_model_id = None
            self.state.active_model_quant = ""

    def _apply_registry_models_data(self, data: dict[str, Any]) -> None:
        if isinstance(data.get("entries"), list):
            self.state.registry_models = [e for e in data["entries"] if isinstance(e, dict)]
        pinned = data.get("pinned_model_id")
        self.state.pinned_model_id = str(pinned) if isinstance(pinned, str) and pinned.strip() else None
        jobs = data.get("active_jobs")
        if isinstance(jobs, list):
            self.state.model_jobs = [j for j in jobs if isinstance(j, dict)]
            self.state.model_job_busy = any(j.get("status") == "running" for j in self.state.model_jobs)

    def _apply_game_mode_data(self, data: dict[str, Any]) -> None:
        if isinstance(data.get("enabled"), bool):
            self.state.game_mode_active = bool(data["enabled"])
        saved = _opt_float(data.get("saved_pre_game_reserve_pct"))
        if saved is not None:
            self.state.saved_pre_game_reserve_pct = saved
        active_rp = _opt_float(data.get("active_reserve_pct"))
        if active_rp is None:
            active_rp = _opt_float(data.get("reserve_pct"))
        if active_rp is not None:
            self.state.reserve_pct = active_rp

    def _apply_events_data(self, data: dict[str, Any]) -> None:
        raw = data.get("events")
        if isinstance(raw, list):
            self.state.events = [dict(e) for e in raw if isinstance(e, dict)]

    def refresh_all(self) -> OsControlState:
        """Refresh settings, arbiter, guard, workspaces, ports, apps, models, game mode, and events."""
        arb = self.client.get_arbiter()
        if not arb.connected:
            return self._mark_offline(arb.error)

        self.state.connected, self.state.offline_reason = True, None
        if arb.ok:
            self._apply_arbiter_data(arb.data)
        for resp, fn in (
            (self.client.get_settings(), self._apply_settings_data),
            (self.client.get_guard(), self._apply_guard_data),
            (self.client.list_workspaces(), self._apply_workspaces_data),
            (self.client.list_loaded_models(), self._apply_loaded_models_data),
            (self.client.list_registry_models(), self._apply_registry_models_data),
            (self.client.get_game_mode(), self._apply_game_mode_data),
            (self.client.list_os_events(), self._apply_events_data),
        ):
            if resp.ok:
                fn(resp.data)
        ports_resp = self.client.list_ports()
        if ports_resp.ok and isinstance(ports_resp.data.get("ports"), list):
            self.state.ports = [p for p in ports_resp.data["ports"] if isinstance(p, dict)]
        apps_resp = self.client.list_apps()
        if apps_resp.ok:
            raw_apps = apps_resp.data.get("surfaces") if isinstance(apps_resp.data.get("surfaces"), list) else apps_resp.data.get("apps")
            if isinstance(raw_apps, list):
                self.state.apps = [a for a in raw_apps if isinstance(a, dict)]
        self.state.last_error = self.state.last_error_code = None
        self.state.last_status_ko = self.state.summary_ko()
        return self.state

    def _record_failure(self, resp: OsControlResponse, prefix_ko: str) -> OsControlResponse:
        if not resp.connected and resp.status == 0:
            self._mark_offline(resp.error)
            return resp
        if resp.error_code == "saebyeok_guard_off_forbidden" or (
            resp.status == 403 and "saebyeok" in str(resp.error or "").lower()
        ):
            self.state.profile = "saebyeok"
        self.state.last_error = resp.error
        self.state.last_error_code = resp.error_code
        self.state.last_status_ko = f"{prefix_ko}: {resp.error or '오류'}"
        return resp

    def _record_ok(self, status_ko: str | None = None) -> None:
        self.state.connected = True
        self.state.offline_reason = self.state.last_error = self.state.last_error_code = None
        if status_ko is not None:
            self.state.last_status_ko = status_ko

    def apply_idle_preset(self, reserve_pct: float, idle_timeout_secs: int | None = None) -> OsControlResponse:
        resp = self.client.set_idle_dial(reserve_pct, idle_timeout_secs=idle_timeout_secs)
        if not resp.ok:
            return self._record_failure(resp, "자원 다이얼 적용 실패")
        self._apply_arbiter_data(resp.data)
        self._record_ok(f"자원 여유 다이얼 적용: {self.state.reserve_pct:.0f}%")
        return resp

    def cycle_idle_preset(self) -> OsControlResponse:
        """Cycle through `12% -> 45% -> 60% -> 12%` presets cleanly."""
        pcts = [pct for _k, _l, pct in IDLE_DIAL_PRESETS]
        next_pct = next((pcts[(i + 1) % len(pcts)] for i, p in enumerate(pcts) if abs(self.state.reserve_pct - p) <= 0.5), pcts[0])
        return self.apply_idle_preset(next_pct)

    def set_guard_mode(self, mode: str) -> OsControlResponse:
        norm = str(mode or "").strip().lower()
        if norm == "off" and self.state.is_saebyeok_locked() and not self.state.connected:
            msg = "saebyeok_guard_off_forbidden: saebyeok 프로파일에서는 가드 해제(Off)가 금지됩니다."
            return self._record_failure(OsControlResponse(False, False, 403, {"error": {"code": "saebyeok_guard_off_forbidden", "message": msg}}, msg, "saebyeok_guard_off_forbidden"), "가드 모드 변경 거부")
        resp = self.client.set_guard_mode(norm)
        if not resp.ok:
            return self._record_failure(resp, "가드 모드 변경 거부")
        self._apply_guard_data(resp.data)
        self._record_ok(f"가드 모드 변경: {self.state.guard_mode.upper()}")
        return resp

    def update_settings(self, patch: dict[str, Any]) -> OsControlResponse:
        resp = self.client.update_settings(patch)
        if not resp.ok:
            return self._record_failure(resp, "설정 저장 실패")
        self._apply_settings_data(resp.data)
        self._record_ok("통합 OS 설정 저장 완료")
        return resp

    patch_settings = update_settings

    def update_a11y_settings(self, **kwargs: Any) -> OsControlResponse:
        allowed = {"font_scale_pct", "high_contrast", "reduce_motion", "screen_reader_hints", "keyboard_hints", "ubuntu_a11y_sync", "sleep_excluded_apps"}
        patch = {k: v for k, v in kwargs.items() if k in allowed}
        if "font_scale_pct" in patch:
            pct = patch["font_scale_pct"]
            if isinstance(pct, bool) or not isinstance(pct, int) or not (MIN_FONT_SCALE_PCT <= pct <= MAX_FONT_SCALE_PCT):
                return self._record_failure(OsControlResponse(False, self.state.connected, 422, {}, f"font_scale_pct={pct!r} out of bounds (100..=150)", "invalid_font_scale_pct"), "접근성 설정 오류")
        resp = self.patch_settings(patch)
        if resp.ok and self.state.ubuntu_a11y_sync and not self.sim:
            run_ubuntu_a11y_sync(self.state.parsed_settings(), dry_run=False)
        return resp

    def get_path_value(self, role: str) -> str:
        return str({"scan": self.state.scan_dir_path, "import": self.state.import_source_path, "export": self.state.export_output_path}.get(role, ""))

    def set_path_value(self, role: str, value: str) -> None:
        cleaned = str(value or "").strip()
        if role == "scan": self.state.scan_dir_path = cleaned
        elif role == "import": self.state.import_source_path = cleaned
        elif role == "export": self.state.export_output_path = cleaned

    def browse_fs(self, path: str = "", filter_mode: str = "all") -> OsControlResponse:
        return self.client.browse_fs(path=path, filter_mode=filter_mode)

    def mkdir_fs(self, parent: str, name: str) -> OsControlResponse:
        return self.client.mkdir_fs(parent, name)

    def pick_path(self, role: str, parent_window: Any = None, *, gtk_mod: Any | None = None, gio_mod: Any | None = None) -> dict[str, Any]:
        mode = "model" if role == "import" else "dir"
        return open_native_or_api_picker(
            parent_window, mode, self.get_path_value(role), self.client,
            lambda picked: self.set_path_value(role, picked), gtk_mod=gtk_mod, gio_mod=gio_mod,
        )

    def reset_settings(self) -> OsControlResponse:
        resp = self.client.reset_settings()
        if not resp.ok:
            return self._record_failure(resp, "기본값 복원 실패")
        self._apply_settings_data(resp.data)
        self._record_ok("통합 OS 설정 기본값 복원 완료")
        return resp

    def refresh_workspaces(self) -> OsControlResponse:
        resp = self.client.list_workspaces()
        if not resp.ok:
            return self._record_failure(resp, "작업장 목록 조회 실패")
        self._apply_workspaces_data(resp.data)
        self._record_ok()
        return resp

    def create_workspace(
        self, label: str, *, ws_id: int | None = None,
        program: str = "/bin/cat", backend: str = "piped_interactive",
    ) -> OsControlResponse:
        resp = self.client.create_workspace(label, ws_id=ws_id, program=program, backend=backend)
        if not resp.ok:
            return self._record_failure(resp, "작업장 생성 실패")
        self.refresh_workspaces()
        self._record_ok(f"작업장 생성 완료: {label}")
        return resp

    def close_workspace(self, ws_id: int) -> OsControlResponse:
        resp = self.client.close_workspace(ws_id)
        if not resp.ok:
            return self._record_failure(resp, "작업장 종료 실패")
        self.state.workspaces = [w for w in self.state.workspaces if w.id != ws_id]
        self._record_ok(f"작업장 종료 완료: WS{ws_id}")
        return resp

    def send_parallel_input(self, ops: list[dict[str, Any]], *, seat0_human_active: bool = False) -> OsControlResponse:
        resp = self.client.send_parallel_input(ops, seat0_human_active=seat0_human_active)
        if not resp.ok:
            return self._record_failure(resp, "병렬 입력 실패")
        self.refresh_workspaces()
        self._record_ok(f"병렬 입력 {len(ops)}건 전송 완료")
        return resp

    def refresh_models(self) -> OsControlResponse:
        reg = self.client.list_registry_models()
        if not reg.connected and reg.status == 0:
            self._mark_offline(reg.error)
            return reg
        if reg.ok:
            self.state.connected = True
            self._apply_registry_models_data(reg.data)
        loaded = self.client.list_loaded_models()
        if loaded.ok:
            self._apply_loaded_models_data(loaded.data)
        jobs = self.client.list_model_jobs()
        if jobs.ok:
            if isinstance(jobs.data.get("jobs"), list):
                self.state.model_jobs = [j for j in jobs.data["jobs"] if isinstance(j, dict)]
            if isinstance(jobs.data.get("busy"), bool):
                self.state.model_job_busy = bool(jobs.data["busy"])
        return reg

    def switch_model(self, model_dir: str, *, timeout_s: float | None = None) -> OsControlResponse:
        resp = self.client.load_model(model_dir, timeout_s=timeout_s)
        if not resp.ok:
            return self._record_failure(resp, "모델 전환 실패")
        self.state.active_model_id = str(resp.data.get("id") or model_dir)
        self.state.active_model_quant = str(resp.data.get("quantization") or "")
        self._record_ok(f"모델 전환 완료: {self.state.active_model_id}")
        return resp

    def unload_active_model(self) -> OsControlResponse:
        resp = self.client.unload_model()
        if not resp.ok:
            return self._record_failure(resp, "모델 언로드 실패")
        self.state.active_model_id, self.state.active_model_quant = None, ""
        self._record_ok("활성 모델 언로드 완료")
        return resp

    def _open_loopback_url(self, url: str, label_ko: str, *, force: bool = False) -> tuple[bool, str]:
        if self.sim and not force:
            self.state.last_status_ko = f"시뮬레이션 모드: {label_ko} URL 준비됨 ({url})"
            return (False, url)
        opener = self._url_opener if self._url_opener is not None else webbrowser.open
        try:
            opened = bool(opener(url))
            self.state.last_status_ko = f"{label_ko} 열기: {url}" if opened else f"브라우저 열기 실패: {url}"
            return (opened, url)
        except Exception as exc:
            self.state.last_error = str(exc)
            self.state.last_status_ko = f"브라우저 열기 오류: {exc}"
            return (False, url)

    def toggle_game_mode(self, enabled: bool | None = None) -> OsControlResponse:
        target = (not self.state.game_mode_active) if enabled is None else enabled
        resp = self.client.set_game_mode(target)
        if not resp.ok:
            return self._record_failure(resp, "게임 모드 전환 실패")
        self._apply_game_mode_data(resp.data)
        arb = self.client.get_arbiter()
        if arb.ok:
            self._apply_arbiter_data(arb.data)
        msg = (
            f"게임 모드 활성화: 여유 {self.state.reserve_pct:.0f}% (이전 {self.state.saved_pre_game_reserve_pct:.0f}%)"
            if self.state.game_mode_active
            else f"게임 모드 해제: 여유 {self.state.reserve_pct:.0f}% 복원"
        )
        self._record_ok(msg)
        return resp

    def refresh_events(self) -> OsControlResponse:
        resp = self.client.list_os_events()
        if not resp.ok:
            return self._record_failure(resp, "OS 이벤트 조회 실패")
        self._apply_events_data(resp.data)
        self._record_ok()
        return resp

    def open_web_console(self, *, force: bool = False) -> tuple[bool, str]:
        """Launch loopback `/ui` web console via `webbrowser.open` ONLY when explicitly invoked in non-sim UI."""
        return self._open_loopback_url(self.console_url(), "OS 관제 콘솔", force=force)

    def open_models_hub(self, *, force: bool = False) -> tuple[bool, str]:
        """Launch loopback `/ui#models` Model Hub view ONLY when explicitly invoked in non-sim UI."""
        return self._open_loopback_url(self.models_hub_url(), "모델 허브", force=force)


def _try_load_gtk4() -> tuple[Any, Any, Any] | None:
    try:
        import gi  # type: ignore[import-not-found]
        gi.require_version("Gtk", "4.0")
        from gi.repository import GLib, Gtk, Pango  # type: ignore[import-not-found]
        return (Gtk, GLib, Pango)
    except Exception:
        return None


def is_gtk4_available() -> bool:
    """Return True iff GTK 4.0 bindings can be imported cleanly."""
    return _try_load_gtk4() is not None


def build_os_control_panel_gtk(
    controller: OsControlPanelController, gtk_mod: Any | None = None, *,
    glib_mod: Any | None = None, pango_mod: Any | None = None,
    on_state_updated: Callable[[OsControlState], None] | None = None,
) -> tuple[Any, Callable[[], None]] | None:
    """Build optional Couture Ottchil GTK4 OS Control panel; returns `None` when GTK4 is absent."""
    Gtk, GLib, Pango = gtk_mod, glib_mod, pango_mod
    if Gtk is None:
        loaded = _try_load_gtk4()
        if loaded is None:
            return None
        Gtk, loaded_glib, loaded_pango = loaded
        GLib, Pango = (GLib or loaded_glib), (Pango or loaded_pango)

    panel = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
    panel.add_css_class("solace-card")

    hdr = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
    conn_pill = Gtk.Label(label="OS 미연결")
    conn_pill.add_css_class("solace-status-pill"); conn_pill.add_css_class("numeric")
    btn_refresh = Gtk.Button(label="새로고침"); btn_refresh.add_css_class("solace-secondary")
    btn_models_hub = Gtk.Button(label="모델 허브"); btn_models_hub.add_css_class("solace-secondary")
    btn_console = Gtk.Button(label="OS 관제 콘솔 열기"); btn_console.add_css_class("solace-primary"); btn_console.set_hexpand(True)
    for w in (conn_pill, btn_refresh, btn_models_hub, btn_console):
        hdr.append(w)
    panel.append(hdr)

    summary_lbl = Gtk.Label(label=controller.state.summary_ko())
    summary_lbl.add_css_class("solace-muted"); summary_lbl.add_css_class("numeric"); summary_lbl.set_xalign(0.0)
    if Pango is not None and hasattr(summary_lbl, "set_ellipsize"):
        summary_lbl.set_ellipsize(Pango.EllipsizeMode.END)
    panel.append(summary_lbl)

    model_lbl = Gtk.Label(label=controller.state.model_summary_ko())
    model_lbl.add_css_class("solace-muted"); model_lbl.add_css_class("numeric"); model_lbl.set_xalign(0.0)
    panel.append(model_lbl)

    dial_hdr = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
    dial_title = Gtk.Label(label="유휴·여유 자원 다이얼 (VRAM / RAM / Tier-3 연동)")
    dial_title.add_css_class("solace-section-label"); dial_title.set_xalign(0.0); dial_title.set_hexpand(True)
    btn_game_mode = Gtk.Button(label=controller.state.game_mode_button_label())
    btn_game_mode.add_css_class("solace-seg")
    dial_hdr.append(dial_title); dial_hdr.append(btn_game_mode)
    panel.append(dial_hdr)

    dial_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
    dial_row.set_homogeneous(True)
    dial_buttons: dict[str, Any] = {}
    for key, label, _pct in IDLE_DIAL_PRESETS:
        btn = Gtk.Button(label=label); btn.add_css_class("solace-seg")
        dial_buttons[key] = btn; dial_row.append(btn)
    panel.append(dial_row)

    guard_title = Gtk.Label(label="보안 가드 모드 (seat0 물리 중단 상시 활성)")
    guard_title.add_css_class("solace-section-label"); guard_title.set_xalign(0.0)
    panel.append(guard_title)

    guard_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
    guard_row.set_homogeneous(True)
    guard_buttons: dict[str, Any] = {}
    for mode_key, label in GUARD_MODE_SPECS:
        btn = Gtk.Button(label=label); btn.add_css_class("solace-seg")
        guard_buttons[mode_key] = btn; guard_row.append(btn)
    panel.append(guard_row)

    ws_hdr = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
    ws_entry = Gtk.Entry(); ws_entry.add_css_class("solace-entry"); ws_entry.set_hexpand(True)
    ws_entry.set_placeholder_text("새 작업장 이름 (WS1..WS8)")
    btn_ws_add = Gtk.Button(label="작업장 생성"); btn_ws_add.add_css_class("solace-secondary")
    ws_hdr.append(ws_entry); ws_hdr.append(btn_ws_add)
    panel.append(ws_hdr)

    ws_list = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
    panel.append(ws_list)

    def _run_async(fn: Callable[[], Any]) -> None:
        if GLib is None:
            fn(); _sync_ui(); return
        def _worker() -> None:
            try: fn()
            finally: GLib.idle_add(lambda: (_sync_ui(), False)[1])
        threading.Thread(target=_worker, name="solace-os-ctrl", daemon=True).start()

    _parent_win = lambda: (panel.get_root() if hasattr(panel, "get_root") else None)
    path_box, sync_paths = build_path_pickers_gtk(Gtk, controller, _parent_win, _run_async, lambda: _sync_ui())
    a11y_box, sync_a11y = build_a11y_settings_gtk(Gtk, controller, _run_async)
    panel.append(path_box); panel.append(a11y_box)
    err_lbl = Gtk.Label(label="")
    err_lbl.add_css_class("solace-error-text"); err_lbl.set_xalign(0.0); err_lbl.set_wrap(True); err_lbl.set_visible(False)
    panel.append(err_lbl)

    def _sync_ui() -> None:
        st = controller.state
        conn_pill.set_text(st.compact_idle_pill_text())
        for cls_name in ("sev-ok", "sev-warn", "sev-err", "sev-stale"): conn_pill.remove_css_class(cls_name)
        conn_pill.add_css_class("sev-ok" if st.connected else "sev-stale")
        summary_lbl.set_text(st.summary_ko()); model_lbl.set_text(st.model_summary_ko())
        btn_game_mode.set_label(st.game_mode_button_label())
        (btn_game_mode.add_css_class if st.game_mode_active else btn_game_mode.remove_css_class)("active")
        active_preset = st.active_idle_preset_key()
        for key, btn in dial_buttons.items():
            (btn.add_css_class if key == active_preset else btn.remove_css_class)("active")
        locked = st.is_saebyeok_locked()
        for mode_key, btn in guard_buttons.items():
            (btn.add_css_class if mode_key == st.guard_mode else btn.remove_css_class)("active")
            if mode_key == "off": btn.set_sensitive(not locked)
        child = ws_list.get_first_child()
        while child is not None:
            nxt = child.get_next_sibling(); ws_list.remove(child); child = nxt
        if not st.workspaces:
            empty_lbl = Gtk.Label(label="활성 병렬 작업장 없음 (WS1..WS8 대기)")
            empty_lbl.add_css_class("solace-muted"); empty_lbl.set_xalign(0.0); ws_list.append(empty_lbl)
        else:
            for ws in st.workspaces:
                row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
                info = Gtk.Label(label=f"WS{ws.id} · {ws.label} ({ws.seat_id})")
                info.add_css_class("solace-log-row"); info.add_css_class("numeric"); info.set_xalign(0.0); info.set_hexpand(True)
                btn_close = Gtk.Button(label="종료"); btn_close.add_css_class("solace-secondary")
                btn_close.connect("clicked", lambda _b, _wid=ws.id: _run_async(lambda: controller.close_workspace(_wid)))
                row.append(info); row.append(btn_close); ws_list.append(row)
        sync_paths(); sync_a11y()
        a11y_cfg = st.parsed_settings()
        apply_panel_a11y_css(panel, a11y_cfg, gtk_mod=Gtk)
        root_win = _parent_win()
        if root_win is not None and root_win is not panel:
            apply_panel_a11y_css(root_win, a11y_cfg, gtk_mod=Gtk)
        has_err = bool(st.last_error)
        err_lbl.set_visible(has_err)
        if has_err: err_lbl.set_text(str(st.last_error))
        if on_state_updated is not None: on_state_updated(st)

    btn_refresh.connect("clicked", lambda _b: _run_async(controller.refresh_all))
    btn_models_hub.connect("clicked", lambda _b: (controller.open_models_hub(), _sync_ui()))
    btn_console.connect("clicked", lambda _b: (controller.open_web_console(), _sync_ui()))
    btn_game_mode.connect("clicked", lambda _b: _run_async(controller.toggle_game_mode))
    for key, _label, pct in IDLE_DIAL_PRESETS:
        dial_buttons[key].connect("clicked", lambda _b, _p=pct: _run_async(lambda: controller.apply_idle_preset(_p)))
    for mode_key, _label in GUARD_MODE_SPECS:
        guard_buttons[mode_key].connect("clicked", lambda _b, _m=mode_key: _run_async(lambda: controller.set_guard_mode(_m)))
    def _on_create_ws(_w: Any) -> None:
        name = ws_entry.get_text().strip() or f"ws-{len(controller.state.workspaces) + 1}"
        ws_entry.set_text(""); _run_async(lambda: controller.create_workspace(name))
    btn_ws_add.connect("clicked", _on_create_ws); ws_entry.connect("activate", _on_create_ws)
    _sync_ui()
    return (panel, _sync_ui)
