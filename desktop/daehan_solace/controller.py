# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""L4-Application: Headless-testable controller owning Solace v3.7 UI states,
live telemetry deck, Drive-default autonomy, DHSENS02 sensory auto-discovery,
speculative screen prewarm, Password Hand-off, Spoken Challenge approval,
pre-click TOCTOU + 35 ms overlap auto-park, and post-action OutcomeVerifier.

Zero direct Gtk, gi, or Xlib imports.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
import hmac
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable
import uuid

from . import DEFAULT_BRIDGE_URL, DEFAULT_HMAC_KEY_PATH
from .actuator import ActuationReport, SolaceActuator
from .client import SolaceBridgeClient, sign_approval_challenge_from_key_file
from .daemon_ctl import (
    DaemonStartResult, cursor_overlay_state_label, format_friendly_daemon_error_ko,
    is_daemon_offline_error, select_active_monitor_index, start_daehand_user_service,
)
from .duplex_session import DuplexVoiceSession, FORBIDDEN_HINT_NUMBERS, SPOKEN_CHALLENGE_MAX, SPOKEN_CHALLENGE_MIN
from .eye import FrameChangeDetector, discover_monitors, harvest_atspi_elements
from .models import (
    ApprovalChallenge, DEFAULT_MODEL_ID, ElementRef, MonitorRect, MotionProfile, OutcomeVerdict,
    PlanRequest, PlanResponse, PrewarmResult, SOLACE_VERSION, SafetyState, SolaceMode,
    SolaceRiskTier, SolaceSessionState, SolaceStatus, UiState,
)
from .motion_core import HumanPointerGuard
from .outcome_verifier import ActionSnapshot, OutcomeVerifier
from .overlay import OverlayController
from .sensory_ring_writer import discover_sensory_dir
from .turn_detector import ScreenPrewarmGate
from .vision_capture import capture_screen_luma_160x90, prepare_vlm_screen_attachment
from .voice import PipeWireVoicePipeline
from .widgets import TelemetryDeckModel
from .workflow_slots import CompactContextFolder, WorkflowLessonStore

_LOG = logging.getLogger(__name__)


@dataclass
class ActivityLogEntry:
    timestamp: str
    message_ko: str


class SolaceAppController:
    """Headless-testable controller for DAEHAN Solace v3.7 companion window & CLI."""

    MAX_LOG_ROWS: int = 50

    def __init__(
        self, bridge_url: str = DEFAULT_BRIDGE_URL, hmac_key_file: str | Path = DEFAULT_HMAC_KEY_PATH,
        sim: bool = False, client: SolaceBridgeClient | None = None, overlay: OverlayController | None = None,
        actuator: SolaceActuator | None = None, voice: PipeWireVoicePipeline | None = None,
        sensory_dir: Path | None = None,
    ) -> None:
        self.sim = bool(sim)
        self.session_id: str = f"solace-{uuid.uuid4().hex[:10]}"
        self.hmac_key_file: Path = Path(os.path.expanduser(str(hmac_key_file)))
        self.client: SolaceBridgeClient = client if client is not None else SolaceBridgeClient(bridge_url)
        self.monitors: list[MonitorRect] = discover_monitors(sim=self.sim)
        self.guard: HumanPointerGuard = HumanPointerGuard()
        self.overlay: OverlayController = overlay if overlay is not None else OverlayController(self.monitors, sim=self.sim)
        self._park_window_cb: Callable[[], None] | None = None
        self._restore_window_cb: Callable[[], None] | None = None
        self.actuator: SolaceActuator = actuator if actuator is not None else SolaceActuator(
            monitors=self.monitors, guard=self.guard, overlay=self.overlay,
            sim=self.sim, on_preempt=self.on_physical_preemption,
        )
        self.voice: PipeWireVoicePipeline = voice if voice is not None else PipeWireVoicePipeline()
        self.telemetry_deck: TelemetryDeckModel = TelemetryDeckModel()
        self.prewarm_gate: ScreenPrewarmGate = ScreenPrewarmGate()
        self.outcome_verifier: OutcomeVerifier = OutcomeVerifier()
        self.workflow_store: WorkflowLessonStore = WorkflowLessonStore()
        self.context_folder: CompactContextFolder = CompactContextFolder()
        self.mode: SolaceMode = SolaceMode.AUTONOMOUS
        self.motion_profile: MotionProfile = MotionProfile.NATURAL
        self.ui_state: UiState = UiState.DEFAULT
        self.safety_state: SafetyState = SafetyState.DISCONNECTED
        self.status_headline_ko: str = "준비 완료 · 자율 주행 (Drive) 모드로 대기 중입니다."
        self.status_detail_ko: str = "원하는 작업을 말하거나 입력하면 화면을 인식해 즉시 수행합니다."
        self.last_status: SolaceStatus = SolaceStatus(connected=False)
        self.pending_challenge: ApprovalChallenge | None = None
        self.pending_plan_response: PlanResponse | None = None
        self.last_elements: list[ElementRef] = []
        self.marks_visible: bool = False
        self.hybrid_backend_enabled: bool = False
        self.vlm_grounding_enabled: bool = True
        self.vision_frame_detector: FrameChangeDetector = FrameChangeDetector()
        self.sensory_dir: Path | None = sensory_dir if sensory_dir is not None else (None if self.sim else discover_sensory_dir())
        self.last_vlm_capture_status: str = "idle"
        self.last_reasoning_summary: str = ""
        self.last_decision_tier: str = ""
        self.last_screen_luma: list[int] | None = None
        self.last_screen_luma_hash: str | None = None
        self.previous_goal: str | None = None
        self.last_outcome_verdict: OutcomeVerdict | None = None
        self.password_handoff_active: bool = False
        self.password_handoff_reason_ko: str = ""
        self.partial_transcript: str = ""
        self.duplex_session: DuplexVoiceSession | None = None
        self._luma_capture_fn: Callable[[], tuple[bytes, int, int, int] | None] | None = None
        self._epoch_lock = threading.Lock()
        self._estop_epoch: int = 0
        self._last_overlay_cursor: tuple[str, str, tuple[int, int] | None, float] = ("", "", None, 0.0)
        self.logs: deque[ActivityLogEntry] = deque(maxlen=self.MAX_LOG_ROWS)

    def _ensure_sensory_dir(self) -> Path | None:
        if not self.sim and (self.sensory_dir is None or not self.sensory_dir.is_dir()):
            self.sensory_dir = discover_sensory_dir()
        return self.sensory_dir

    def is_daemon_offline(self) -> bool:
        return (not self.last_status.connected) or (not self.last_status.ready)

    def start_daemon_service(self) -> DaemonStartResult:
        res = start_daehand_user_service()
        self.status_headline_ko, self.status_detail_ko = res.headline_ko, res.detail_ko
        self.append_log(res.headline_ko)
        self._ensure_sensory_dir()
        self.refresh_status()
        return res

    def _active_monitor_index(self) -> int:
        bounds: tuple[int, int, int, int] | None = None
        if not self.sim and hasattr(self.actuator.backend, "poll_external_active_window"):
            try:
                _wid, bounds = self.actuator.backend.poll_external_active_window()
            except Exception:
                bounds = None
        return select_active_monitor_index(self.monitors, active_window_bounds=bounds, cursor_pos=self._live_cursor_pos())

    def active_monitor_rect(self) -> MonitorRect | None:
        if not self.monitors:
            return None
        idx = self._active_monitor_index()
        return self.monitors[idx] if 0 <= idx < len(self.monitors) else self.monitors[0]

    def sync_cursor_overlay(self, force: bool = False) -> None:
        if not self.sim and hasattr(self.actuator.backend, "poll_external_active_window"):
            try:
                _ext_win, _ext_bounds = self.actuator.backend.poll_external_active_window()
                if _ext_win > 1 and _ext_bounds is not None:
                    self._last_ext_bounds = _ext_bounds
            except Exception as exc:
                _LOG.debug("External window poll skipped during cursor overlay sync: %s", exc)
        if self.actuator.is_actuating:
            return
        kind, label = cursor_overlay_state_label(
            self.ui_state, self.safety_state,
            bool(self.duplex_session and self.duplex_session.is_running), self.partial_transcript,
        )
        coord, now = self._live_cursor_pos(), time.monotonic()
        pk, pl, pc, pts = self._last_overlay_cursor
        if not force and kind == pk and label == pl and (now - pts) < 0.8:
            if coord == pc or (coord is not None and pc is not None and abs(coord[0] - pc[0]) < 4 and abs(coord[1] - pc[1]) < 4):
                return
        self._last_overlay_cursor = (kind, label, coord, now)
        self.overlay.send_cursor_event(kind, coord=coord, label=label)

    def bind_window_park_hooks(self, park_cb: Callable[[], None] | None, restore_cb: Callable[[], None] | None) -> None:
        self._park_window_cb, self._restore_window_cb = park_cb, restore_cb
        self.actuator.set_window_park_hooks(self._park_own_window, self._restore_own_window)

    def diagnostics_snapshot(self) -> dict[str, Any]:
        return {
            "version": SOLACE_VERSION, "mode": self.mode.value, "decision_tier": self.last_decision_tier,
            "workflow_lessons": len(self.workflow_store.lessons),
            "last_outcome_verdict": self.last_outcome_verdict.verdict if self.last_outcome_verdict else None,
            "duplex_running": bool(self.duplex_session and self.duplex_session.is_running),
        }

    def _park_own_window(self) -> None:
        if self._park_window_cb is not None:
            self._park_window_cb()

    def _restore_own_window(self) -> None:
        if self._restore_window_cb is not None:
            self._restore_window_cb()

    def _read_estop_epoch(self) -> int:
        with self._epoch_lock:
            return self._estop_epoch

    def _bump_estop_epoch(self) -> int:
        with self._epoch_lock:
            self._estop_epoch += 1
            return self._estop_epoch

    def append_log(self, message_ko: str) -> None:
        self.logs.append(ActivityLogEntry(timestamp=datetime.now().strftime("%H:%M:%S"), message_ko=message_ko))

    def _sync_telemetry_deck(self) -> None:
        self.telemetry_deck.ingest_status(self.last_status, mode=self.mode, safety_state=self.safety_state)

    def set_window_park_hooks(self, park_cb: Callable[[], None] | None, restore_cb: Callable[[], None] | None) -> None:
        self.actuator.set_window_park_hooks(park_cb, restore_cb)

    def set_mode(self, mode: SolaceMode) -> None:
        self.mode = mode
        self.overlay.set_hud(mode.hud_tag(), visible=self.marks_visible)
        self._sync_telemetry_deck()
        self.append_log(f"모드 전환: {mode.label_ko()}")

    def set_motion_profile(self, profile: MotionProfile) -> None:
        self.motion_profile = profile
        self.append_log(f"포인터 속도 변경: {profile.label_ko()}")

    def set_holdoff_cooldown_ms(self, cooldown_ms: int) -> None:
        self.guard.set_yield_cooldown_ms(cooldown_ms)
        self.append_log(f"사람 입력 양보 대기 시간: {self.guard.yield_cooldown_ms} ms")

    def set_vlm_grounding(self, enabled: bool) -> None:
        self.vlm_grounding_enabled = bool(enabled)
        self.vision_frame_detector.reset()
        self.last_screen_luma = self.last_screen_luma_hash = None
        self.last_vlm_capture_status = "enabled" if self.vlm_grounding_enabled else "disabled"
        self.append_log(f"시각 그라운딩 (27L ViT) {'활성화' if self.vlm_grounding_enabled else '비활성화'}")

    def _live_cursor_pos(self) -> tuple[int, int] | None:
        try:
            return self.actuator.backend.query_pointer()
        except Exception:
            return None

    def _capture_luma_snapshot(self) -> tuple[list[int] | None, str | None]:
        res = capture_screen_luma_160x90(sim=self.sim, capture_fn=self._luma_capture_fn)
        if res is None:
            return (None, None)
        self.last_screen_luma, self.last_screen_luma_hash = res
        return res

    def prewarm_current_screen(self) -> PrewarmResult | None:
        """Speculatively capture + publish DHSENS02 screen frame and invoke `/v1/solace/prewarm`."""
        if (not self.sim) and self.last_status.connected and (not self.last_status.ready):
            return None
        if not self.vlm_grounding_enabled or not self.prewarm_gate.should_prewarm():
            return None
        self._ensure_sensory_dir()
        self.monitors = discover_monitors(sim=self.sim)
        elems, _ = harvest_atspi_elements(self.monitors, sim=self.sim)
        self.last_elements = elems
        _luma, luma_hash = self._capture_luma_snapshot()
        screen_image, screen_mon, vlm_status = prepare_vlm_screen_attachment(
            self.monitors, elems, enabled=self.vlm_grounding_enabled, sim=self.sim,
            sensory_dir=self.sensory_dir, capture_fn=self._luma_capture_fn,
            allow_blackout_instead_of_suppress=True, target_monitor_idx=self._active_monitor_index(),
        )
        self.last_vlm_capture_status = f"prewarm:{vlm_status}"
        if screen_image is None:
            return PrewarmResult(ok=False, screen_luma_hash=luma_hash or "", reason=vlm_status)
        try:
            res = self.client.post_prewarm(
                self.session_id, screen_image=screen_image, screen_monitor=screen_mon,
                screen_luma_hash=luma_hash, elements_count=len(elems),
            )
            self.append_log(f"화면 사전 예열 완료 ({res.elapsed_ms:.0f} ms)")
            return res
        except Exception as exc:
            _LOG.debug("Prewarm skipped: %s", exc)
            return PrewarmResult(ok=False, screen_luma_hash=luma_hash or "", reason=str(exc))

    def get_or_create_duplex_session(self) -> DuplexVoiceSession:
        if self.duplex_session is None:
            def _speak_async(text: str, ep: int) -> bool:
                def _worker() -> None:
                    try:
                        self.voice.speak(text, sim=self.sim)
                    finally:
                        sess = self.duplex_session
                        if sess is not None and sess.tts_epoch == ep:
                            sess.end_tts()
                threading.Thread(target=_worker, name="solace-tts-speak", daemon=True).start()
                return True

            self.duplex_session = DuplexVoiceSession(
                self,
                stt_fn=lambda pcm: self.voice.transcribe_pcm(pcm) or "",
                tts_speak_fn=_speak_async,
                tts_stop_fn=self.voice.barge_in,
                on_partial_transcript=self._on_partial_transcript,
            )
        return self.duplex_session

    def _on_partial_transcript(self, text: str) -> None:
        self.partial_transcript = text

    def _maybe_speak_voice_reply(self, source: str, reply_text: str) -> None:
        if source == "voice" and self.duplex_session is not None and reply_text.strip():
            self.duplex_session.begin_tts(reply_text)

    def toggle_voice_duplex(self) -> bool:
        """Start or stop live full-duplex voice session."""
        sess = self.get_or_create_duplex_session()
        if sess.is_running:
            self.voice.stop_live_stream()
            sess.stop()
            self.partial_transcript = ""
            self.append_log("실시간 양방향 음성 세션 중지")
            return False
        sess.start()
        if not self.sim:
            self.voice.start_live_stream(sess.enqueue_audio)
        self.append_log("실시간 양방향 음성 세션 시작 (0 MiB VRAM)")
        return True

    def enter_password_handoff(self, reason_ko: str = "비밀번호 입력이 필요합니다. 직접 입력 후 '계속'을 눌러 주십시오.") -> None:
        self.password_handoff_active, self.password_handoff_reason_ko = True, reason_ko
        self.safety_state, self.ui_state = SafetyState.PASSWORD_HANDOFF, UiState.DEFAULT
        self.status_headline_ko, self.status_detail_ko = "비밀번호 직접 입력 인계 중", reason_ko
        self._sync_telemetry_deck()
        self.append_log("비밀번호 직접 입력 인계 대기")

    def resume_from_password_handoff(self) -> None:
        """Resume after user password entry, invalidating cached screen luma hash cleanly."""
        self.password_handoff_active, self.password_handoff_reason_ko = False, ""
        self.last_screen_luma = self.last_screen_luma_hash = None
        self.vision_frame_detector.reset()
        self.safety_state, self.ui_state = SafetyState.NORMAL, UiState.DEFAULT
        self.status_headline_ko = "비밀번호 인계 해제 · 작업 재개 준비 완료"
        self.status_detail_ko = "화면 캐시를 무효화하고 최신 상태로 계속 진행합니다."
        self._sync_telemetry_deck()
        self.append_log("비밀번호 인계 해제 (화면 해시 캐시 무효화)")

    def refresh_status(self) -> SolaceStatus:
        self._ensure_sensory_dir()
        st = self.client.get_status()
        self.last_status = st
        if not st.connected:
            if self.safety_state is not SafetyState.E_STOP:
                self.safety_state = SafetyState.DISCONNECTED
                self.status_headline_ko, self.status_detail_ko = "브리지 연결 안 됨 · 로컬 화면 점검만 가능", st.error or "daehanctl serve-openai가 127.0.0.1에서 실행 중인지 확인하십시오."
        elif not st.ready:
            if self.safety_state is not SafetyState.E_STOP:
                self.safety_state = SafetyState.DISCONNECTED
                self.status_headline_ko = "추론 데몬(daehand) 오프라인 또는 모델 적재 중"
                self.status_detail_ko = st.error or "데몬이 중지되었거나 모델을 적재 중입니다. 자동 재연결을 기다리거나 '데몬 바로 시작'을 누르십시오."
        elif self.safety_state is SafetyState.DISCONNECTED:
            self.safety_state, self.status_headline_ko = SafetyState.NORMAL, "브리지 연결됨 · 작업 입력 대기 중"
        self._sync_telemetry_deck()
        return st

    def telemetry_pill_text(self) -> str:
        st = self.last_status
        if not st.connected:
            return "브리지 오프라인 · 로컬 대기"
        parts = [st.model_id or DEFAULT_MODEL_ID]
        eff_tps = st.decode_tok_s if st.decode_tok_s is not None else st.tokens_per_sec
        if eff_tps is not None:
            parts.append(f"{eff_tps:.1f} tok/s")
        parts.append(f"VRAM {st.vram_free_pct:.1f}% 여유" if st.vram_free_pct is not None else "VRAM 여유")
        if self.last_decision_tier:
            parts.append(self.last_decision_tier)
        if st.vlm_capable:
            parts.append("27L ViT")
        return " · ".join(parts)

    def diagnostics_summary(self) -> str:
        plan_id = self.pending_plan_response.plan.plan_id if self.pending_plan_response is not None else "없음"
        hybrid_mode = "하이브리드 활성" if self.hybrid_backend_enabled else "로컬 우선"
        vlm_tag = f"VLM {'ON' if self.vlm_grounding_enabled else 'OFF'} ({self.last_vlm_capture_status})"
        tier_tag = f" · 티어: {self.last_decision_tier}" if self.last_decision_tier else ""
        return f"백엔드: {self.last_status.backend_kind} ({hybrid_mode}) · {vlm_tag}{tier_tag} · 감지 요소: {len(self.last_elements)}개 · 최근 계획: {plan_id}"

    def human_yield_status_text(self) -> str:
        cd, couse = self.guard.remaining_cooldown_ms(), self.guard.co_use_remaining_ms()
        if cd > 0:
            return f"사람 입력 감지 양보 중 ({cd / 1000.0:.1f}초 남음) · 동시작업 즉시전환 활성"
        if couse > 0:
            return f"동시작업 즉시전환 활성 ({couse / 1000.0:.1f}초 남음) · 사람 입력 시 2.5초 양보"
        return "사람 입력 감지 시 2.5초 양보 · 15초 동시작업 즉시전환"

    def toggle_marks(self, solace_window_bounds: tuple[int, int, int, int] | None = None) -> list[ElementRef]:
        self.marks_visible = not self.marks_visible
        if not self.marks_visible:
            self.overlay.clear_all()
            self.append_log("화면 번호 표시 [1..N] 숨김")
            return []
        self.monitors = discover_monitors(sim=self.sim)
        elems, _ = harvest_atspi_elements(self.monitors, solace_window_bounds=solace_window_bounds, sim=self.sim)
        self.last_elements = elems
        if not elems:
            self.ui_state, self.marks_visible = UiState.EMPTY, False
            self.status_headline_ko, self.status_detail_ko = "감지된 조작 가능 요소 없음", "현재 화면에서 접근성(AT-SPI2) 요소를 찾지 못했습니다."
            return []
        self.overlay.set_monitors(self.monitors)
        self.overlay.set_hud(self.mode.hud_tag(), visible=True)
        self.overlay.show_marks(elems)
        self.ui_state = UiState.DEFAULT
        self.append_log(f"번호 표시 [1..{len(elems)}] 활성화")
        return elems

    def submit_goal(
        self, goal: str, solace_window_bounds: tuple[int, int, int, int] | None = None, *, source: str = "text"
    ) -> PlanResponse | None:
        clean_goal = goal.strip()
        if not clean_goal:
            return None
        estop_epoch = self._read_estop_epoch()
        self.ui_state = UiState.LOADING
        self.status_headline_ko, self.status_detail_ko = "화면 요소 분석 및 계획 수립 중...", clean_goal
        self.pending_challenge = self.pending_plan_response = None
        self._ensure_sensory_dir()
        self.sync_cursor_overlay(force=True)
        self.context_folder.add_turn("user", clean_goal)

        self.monitors = discover_monitors(sim=self.sim)
        elems, _ = harvest_atspi_elements(self.monitors, solace_window_bounds=solace_window_bounds, sim=self.sim)
        self.last_elements = elems
        self.actuator.set_solace_window_bounds(solace_window_bounds)

        prev_hash = self.last_screen_luma_hash
        pre_luma, luma_hash = self._capture_luma_snapshot()
        screen_image, screen_monitor, vlm_status = prepare_vlm_screen_attachment(
            self.monitors, elems, enabled=self.vlm_grounding_enabled, sim=self.sim,
            detector=self.vision_frame_detector, sensory_dir=self.sensory_dir, capture_fn=self._luma_capture_fn,
            target_monitor_idx=self._active_monitor_index(), preserve_static_uri=True,
        )
        self.last_vlm_capture_status = vlm_status
        if vlm_status == "suppressed_sensitive":
            self.append_log("비밀번호/민감 요소 감지 · 27L ViT 화면 캡처 자동 차단")

        req = PlanRequest(
            session_id=self.session_id, goal=clean_goal, mode=self.mode,
            motion_profile=self.guard.effective_profile(self.motion_profile),
            monitors=self.monitors, elements=elems, solace_window_bounds=solace_window_bounds,
            screen_image=screen_image, screen_monitor=screen_monitor,
            cursor_pos_px=self._live_cursor_pos(), screen_luma_hash=luma_hash, previous_goal=self.previous_goal,
        )
        try:
            resp = self.client.post_plan(req)
        except ConnectionError as exc:
            if self._read_estop_epoch() != estop_epoch:
                return self._discard_late_estop()
            self.safety_state, self.ui_state = SafetyState.DISCONNECTED, UiState.ERROR
            self.status_headline_ko, self.status_detail_ko = "브리지 연결 안 됨 · 로컬 화면 점검만 가능", str(exc)
            self._sync_telemetry_deck()
            self.append_log("계획 요청 실패: 브리지 오프라인")
            return None
        except Exception as exc:
            if self._read_estop_epoch() != estop_epoch:
                return self._discard_late_estop()
            err_s = str(exc)
            if is_daemon_offline_error(err_s):
                self.safety_state = SafetyState.DISCONNECTED
            self.ui_state = UiState.ERROR
            self.status_headline_ko, self.status_detail_ko = format_friendly_daemon_error_ko(err_s)
            self._sync_telemetry_deck()
            self.append_log(f"계획 오류: {err_s[:80]}")
            return None

        if self._read_estop_epoch() != estop_epoch:
            self.append_log("비상 중단 이후 도착한 지연 계획 응답 폐기")
            return self._discard_late_estop()
        if prev_hash is not None and luma_hash is not None:
            _p_stable = self.prewarm_gate.observe_outcome(prev_hash == luma_hash)
            self.append_log(f"프리웜 안정성 확률 EMA: {_p_stable:.2f}")

        self.previous_goal = clean_goal
        self.pending_plan_response = resp
        self.last_reasoning_summary = resp.reasoning_summary
        self.last_decision_tier = resp.decision_tier or resp.plan.decision_tier or ""
        live_tps = resp.decode_tok_s if (resp.decode_tok_s is not None and resp.decode_tok_s > 0.0) else resp.tokens_per_sec
        if live_tps > 0.0:
            self.telemetry_deck.tps_gauge.update(live_tps)
            self.telemetry_deck.tps_spark.push(live_tps)
        if resp.plan.overlay_ops:
            self.overlay.set_hud(self.mode.hud_tag(), visible=True)
            self.overlay.apply_overlay_ops(resp.plan.overlay_ops)

        if resp.password_handoff_required or resp.plan.password_handoff_required:
            self.enter_password_handoff(resp.plan.assistant_message_ko or "비밀번호 입력을 사용자에게 인계합니다.")
            self._maybe_speak_voice_reply(source, resp.plan.assistant_message_ko or self.status_detail_ko)
            return resp

        if resp.plan.risk_tier is SolaceRiskTier.BLOCKED:
            self.pending_challenge, self.safety_state, self.ui_state = None, SafetyState.NORMAL, UiState.ERROR
            self.status_headline_ko, self.status_detail_ko = "안전 정책에 의해 차단된 계획", resp.plan.assistant_message_ko or "Blocked 위험 등급 계획은 실행할 수 없습니다."
            self._sync_telemetry_deck()
            self.append_log("차단: Blocked 위험 등급")
            return resp

        if resp.state is SolaceSessionState.AWAITING_APPROVAL:
            challenge = resp.approval_challenge()
            if challenge is None:
                self.pending_challenge, self.safety_state, self.ui_state = None, SafetyState.NORMAL, UiState.ERROR
                self.status_headline_ko, self.status_detail_ko = "승인 챌린지 정보 누락으로 실행 차단", "브리지 승인 응답에 nonce/digest/만료 정보가 없어 안전하게 차단했습니다."
                self._sync_telemetry_deck()
                self.append_log("차단: 승인 챌린지 누락")
                return resp
            if self._read_estop_epoch() != estop_epoch:
                return self._discard_late_estop()
            self.pending_challenge, self.safety_state, self.ui_state = challenge, SafetyState.AWAITING_APPROVAL, UiState.DEFAULT
            code_tag = f" · 음성 '승인 {challenge.spoken_challenge_code}'" if challenge.spoken_challenge_code else ""
            hijack_tag = " [목표 변조 경고]" if (resp.goal_hijack_flagged or resp.plan.goal_hijack_flagged) else ""
            self.status_headline_ko = f"승인 대기{hijack_tag} · 해시 {challenge.short_digest()}{code_tag}"
            self.status_detail_ko = resp.plan.assistant_message_ko or "아래 승인 실행 버튼을 클릭하거나 화면 코드를 말해 승인하십시오."
            self._sync_telemetry_deck()
            self.append_log(f"승인 대기: {challenge.short_digest()}{code_tag}")
            self._maybe_speak_voice_reply(source, resp.plan.assistant_message_ko or self.status_detail_ko)
            return resp

        if resp.state is SolaceSessionState.E_STOP:
            self.pending_challenge, self.safety_state, self.ui_state = None, SafetyState.E_STOP, UiState.ERROR
            self.status_headline_ko, self.status_detail_ko = "브리지 비상 중단 상태", resp.plan.assistant_message_ko or "비상 중단됨"
            self._sync_telemetry_deck()
            return resp
        if resp.state is SolaceSessionState.PREEMPTED:
            self.pending_challenge, self.safety_state, self.ui_state = None, SafetyState.PREEMPTED, UiState.DEFAULT
            self.status_headline_ko, self.status_detail_ko = "사람 입력 양보로 중단됨", resp.plan.assistant_message_ko or "선점 중단"
            self._sync_telemetry_deck()
            return resp
        if resp.state not in (SolaceSessionState.EXECUTING, SolaceSessionState.GUIDING):
            self.pending_challenge, self.ui_state = None, UiState.ERROR
            self.status_headline_ko = f"실행 불가 상태 ({resp.state.value})"
            self.status_detail_ko = resp.plan.assistant_message_ko or "비실행 상태 반환"
            return resp
        if self._read_estop_epoch() != estop_epoch:
            return self._discard_late_estop()

        self.safety_state, msg = SafetyState.NORMAL, resp.plan.assistant_message_ko or "안내가 완료되었습니다."
        self.ui_state = UiState.OVERFLOW if len(msg) > 220 else UiState.DEFAULT
        self.status_headline_ko, self.status_detail_ko = ("안내 완료" if self.mode is SolaceMode.GUIDE_ONLY else "계획 실행"), msg

        if self.mode is not SolaceMode.GUIDE_ONLY and resp.plan.desktop_exec_ops and not resp.plan.requires_approval:
            if self._read_estop_epoch() != estop_epoch:
                return self._discard_late_estop()
            pre_snap = ActionSnapshot.capture(elems, pre_luma)
            report = self.actuator.execute_ops(
                resp.plan.desktop_exec_ops, self.mode, self.motion_profile,
                baseline_luma=pre_luma, live_luma_fn=lambda: self._capture_luma_snapshot()[0],
            )
            self._apply_actuation_report(report, estop_epoch=estop_epoch, pre_snapshot=pre_snap)
        self._sync_telemetry_deck()
        self.append_log(f"완료 ({resp.elapsed_ms:.0f} ms)")
        self._maybe_speak_voice_reply(source, msg)
        return resp

    def _discard_late_estop(self) -> None:
        self.pending_challenge = self.pending_plan_response = None
        self.safety_state, self.ui_state = SafetyState.E_STOP, UiState.ERROR
        self._sync_telemetry_deck()
        return None

    def approve_spoken_challenge(self, code: int, transcript: str, enforce_0600: bool = True) -> ActuationReport | None:
        """Approve pending challenge via spoken code (`22..=99`, excluding `21`/`35`)."""
        ch = self.pending_challenge
        if ch is None or ch.spoken_challenge_code is None:
            return None
        if code in FORBIDDEN_HINT_NUMBERS or (int(code) % 10 == 0) or not (SPOKEN_CHALLENGE_MIN <= int(code) <= SPOKEN_CHALLENGE_MAX):
            self.append_log(f"음성 승인 코드 거부: {code}")
            return None
        if int(code) != int(ch.spoken_challenge_code):
            tries = getattr(self, "_spoken_wrong_tries", 0) + 1
            self._spoken_wrong_tries = tries
            if tries >= 3:
                self.pending_challenge = self.pending_plan_response = None
                self.safety_state, self._spoken_wrong_tries = SafetyState.NORMAL, 0
                self.append_log("음성 승인 3회 오답 · 챌린지 폐기")
            else:
                self.append_log(f"음성 승인 코드 불일치 ({tries}/3)")
            return None
        self._spoken_wrong_tries = 0
        return self._execute_approval(ch, enforce_0600=enforce_0600, spoken_code=int(code), spoken_transcript=transcript)

    def approve_pending_on_human_click(
        self, is_physical_human_click: bool, enforce_0600: bool = True,
        solace_window_bounds: tuple[int, int, int, int] | None = None,
    ) -> ActuationReport | None:
        """Read `gate_hmac.key` and approve ONLY when triggered by a physical human click."""
        if not is_physical_human_click:
            self.ui_state, self.status_headline_ko = UiState.ERROR, "비인간/합성 클릭 승인 차단"
            self.status_detail_ko = "승인 실행은 물리적 사용자 클릭으로만 허용됩니다."
            self.append_log("합성 클릭 승인 시도 차단")
            return None
        if self.pending_challenge is None:
            return None
        if solace_window_bounds is not None:
            self.actuator.set_solace_window_bounds(solace_window_bounds)
        return self._execute_approval(self.pending_challenge, enforce_0600=enforce_0600)

    def _execute_approval(
        self, challenge: ApprovalChallenge, *, enforce_0600: bool = True,
        spoken_code: int | None = None, spoken_transcript: str | None = None,
    ) -> ActuationReport | None:
        estop_epoch = self._read_estop_epoch()
        try:
            approve_req = sign_approval_challenge_from_key_file(challenge, hmac_key_file=self.hmac_key_file, enforce_0600=enforce_0600)
            approve_req.spoken_code, approve_req.spoken_transcript = spoken_code, spoken_transcript
            approve_resp = self.client.post_approve(approve_req)
        except Exception as exc:
            if self._read_estop_epoch() != estop_epoch:
                return self._discard_late_estop()
            self.ui_state, self.status_headline_ko, self.status_detail_ko = UiState.ERROR, "승인 서명/검증 실패", str(exc)
            self.append_log(f"승인 실패: {str(exc)[:80]}")
            return None

        self.pending_challenge = None
        if self._read_estop_epoch() != estop_epoch:
            self.append_log("비상 중단 이후 도착한 지연 승인 응답 폐기")
            return self._discard_late_estop()
        if (
            approve_resp.state is not SolaceSessionState.EXECUTING
            or not approve_resp.action_digest_hex
            or not hmac.compare_digest(approve_resp.action_digest_hex, challenge.action_digest_hex)
        ):
            self.safety_state, self.ui_state = SafetyState.NORMAL, UiState.ERROR
            self.status_headline_ko = "승인 응답 무결성 검증 실패"
            self.status_detail_ko = f"승인 응답 상태({approve_resp.state.value}) 또는 액션 다이제스트 불일치"
            self._sync_telemetry_deck()
            self.append_log("차단: 승인 응답 상태/다이제스트 불일치")
            return None

        self.safety_state = SafetyState.NORMAL
        if approve_resp.overlay_ops:
            self.overlay.apply_overlay_ops(approve_resp.overlay_ops)
        if self._read_estop_epoch() != estop_epoch:
            self.overlay.clear_all()
            return self._discard_late_estop()

        pre_snap = ActionSnapshot.capture(self.last_elements, self.last_screen_luma)
        report = self.actuator.execute_ops(
            approve_resp.desktop_exec_ops, mode=self.mode, configured_profile=self.motion_profile,
            baseline_luma=self.last_screen_luma, live_luma_fn=lambda: self._capture_luma_snapshot()[0],
        )
        self._apply_actuation_report(report, estop_epoch=estop_epoch, pre_snapshot=pre_snap)
        return report

    def reject_pending(self) -> None:
        self.pending_challenge = self.pending_plan_response = None
        self.safety_state, self.ui_state = SafetyState.NORMAL, UiState.DEFAULT
        self.status_headline_ko, self.status_detail_ko = "요청이 거절되었습니다.", "계획이 폐기되었으며 키 파일에 접근하지 않았습니다."
        self.overlay.clear_all()
        self._sync_telemetry_deck()
        try:
            self.client.post_cancel(self.session_id, reason="operator_reject")
        except Exception as exc:
            _LOG.debug("Bridge cancel skipped on reject: %s", exc)
        self.append_log("사용자 거절 (operator_reject)")

    def trigger_estop_local(self, reason: str = "estop") -> None:
        self._bump_estop_epoch()
        self.pending_challenge = self.pending_plan_response = None
        self.password_handoff_active = False
        self.actuator.request_abort(reason=reason, notify_preempt=False)
        self.voice.barge_in()
        self.safety_state, self.ui_state = SafetyState.E_STOP, UiState.ERROR
        self.status_headline_ko, self.status_detail_ko = "비상 중단됨 · 모든 버튼/키 해제 완료", f"즉시 중단 사유: {reason}"
        self._sync_telemetry_deck()
        self.append_log(f"비상 중단 (ReleaseAll · {reason})")

    def trigger_estop(self, reason: str = "estop") -> None:
        self.trigger_estop_local(reason=reason)
        try:
            self.client.post_cancel(self.session_id, reason=reason)
        except Exception as exc:
            _LOG.debug("Bridge cancel skipped on estop: %s", exc)

    def trigger_rollback(self) -> dict[str, Any] | None:
        self.pending_challenge = None
        self.actuator.release_all()
        self.overlay.clear_all()
        try:
            res = self.client.post_rollback(self.session_id, reason="user_rollback")
            elapsed = float(res.get("elapsed_ms") or 0.0)
            self.safety_state, self.ui_state = SafetyState.NORMAL, UiState.DEFAULT
            self.status_headline_ko, self.status_detail_ko = f"되돌리기 완료 ({elapsed:.1f} ms)", "TxJournal 원자적 롤백 및 입력 해제가 완료되었습니다."
            self._sync_telemetry_deck()
            self.append_log(f"되돌리기 완료 ({elapsed:.1f} ms)")
            return res
        except Exception as exc:
            self.ui_state, self.status_headline_ko, self.status_detail_ko = UiState.ERROR, "되돌리기 실패", str(exc)
            self.append_log(f"되돌리기 실패: {str(exc)[:80]}")
            return None

    def on_physical_preemption(self, reason: str) -> None:
        if self.safety_state is SafetyState.E_STOP:
            return
        self.safety_state = SafetyState.PREEMPTED
        self.status_headline_ko, self.status_detail_ko = "사람 입력 감지로 즉시 양보됨", f"사유: {reason} · 2.5초 양보 및 15초 동시작업 즉시전환 적용"
        self._sync_telemetry_deck()
        try:
            self.client.post_cancel(self.session_id, reason=reason)
        except Exception as exc:
            _LOG.debug("Bridge cancel skipped on preemption: %s", exc)
        self.append_log(f"사람 입력 양보 ({reason})")

    def _apply_actuation_report(
        self, report: ActuationReport, estop_epoch: int | None = None, pre_snapshot: ActionSnapshot | None = None
    ) -> None:
        if self.safety_state is SafetyState.E_STOP or (estop_epoch is not None and self._read_estop_epoch() != estop_epoch):
            self.safety_state, self.ui_state = SafetyState.E_STOP, UiState.ERROR
            self._sync_telemetry_deck()
            return
        if report.status == "PASSWORD_HANDOFF":
            self.enter_password_handoff(report.error or "비밀번호 입력을 사용자에게 인계합니다.")
            return
        if report.status == "ABORTED_TOCTOU_STALE":
            self.safety_state, self.ui_state = SafetyState.NORMAL, UiState.ERROR
            self.status_headline_ko, self.status_detail_ko = "화면 변경 감지로 클릭 안전 중단 (TOCTOU)", report.error or "대상 영역이 변경되어 클릭을 중단했습니다."
            self.append_log("중단: 클릭 직전 ROI 변경 감지")
            self._sync_telemetry_deck()
            return
        if report.status == "OK":
            self.safety_state, self.ui_state = SafetyState.NORMAL, UiState.DEFAULT
            self.status_headline_ko = f"실행 완료 ({report.executed_ops}개 동작)"
            for line in report.log_entries:
                self.append_log(line)
            if pre_snapshot is not None and report.executed_ops > 0:
                post_elems, _ = harvest_atspi_elements(self.monitors, sim=self.sim)
                post_luma, _ = self._capture_luma_snapshot()
                verdict = self.outcome_verifier.verify(pre_snapshot, ActionSnapshot.capture(post_elems, post_luma), executed_ops=report.executed_ops)
                self.last_outcome_verdict = verdict
                if verdict.verdict == "claimed_done_but_wrong":
                    self.append_log("검증 경고: 화면·AT-SPI 변화 미감지 (claimed_done_but_wrong)")
        elif report.status == "PREEMPTED":
            self.safety_state, self.status_headline_ko, self.status_detail_ko = SafetyState.PREEMPTED, "사람 입력 감지로 즉시 양보됨", f"사유: {report.preempt_reason or 'human_pointer_yield'}"
        elif report.status.startswith("BLOCKED"):
            self.ui_state, self.status_headline_ko, self.status_detail_ko = UiState.ERROR, "안전 정책에 의해 차단됨", report.error or report.status
            self.append_log(f"차단: {report.error or report.status}")
        else:
            self.ui_state, self.status_headline_ko, self.status_detail_ko = UiState.ERROR, "실행 오류", report.error or "알 수 없는 오류"
            self.append_log(f"오류: {report.error or report.status}")
        self._sync_telemetry_deck()

    def close(self) -> None:
        self.voice.stop_live_stream()
        if self.duplex_session is not None:
            self.duplex_session.stop()
        self.voice.close()
        self.overlay.close()
        self.actuator.close()
