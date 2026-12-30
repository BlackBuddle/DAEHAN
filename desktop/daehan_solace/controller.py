# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Headless-testable controller owning Solace UI states, live telemetry deck,
safety states, and human-click-only operator HMAC approval signing.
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
from typing import Any
import uuid

from . import DEFAULT_BRIDGE_URL, DEFAULT_HMAC_KEY_PATH
from .actuator import ActuationReport, SolaceActuator
from .client import SolaceBridgeClient, sign_approval_challenge_from_key_file
from .eye import FrameChangeDetector, discover_monitors, harvest_atspi_elements
from .models import (
    ApprovalChallenge,
    DEFAULT_MODEL_ID,
    ElementRef,
    MonitorRect,
    MotionProfile,
    PlanRequest,
    PlanResponse,
    SafetyState,
    SolaceMode,
    SolaceRiskTier,
    SolaceSessionState,
    SolaceStatus,
    UiState,
)
from .overlay import OverlayController
from .pointer_motion import HumanPointerGuard
from .vision_capture import prepare_vlm_screen_attachment
from .voice import PipeWireVoicePipeline
from .widgets import TelemetryDeckModel

_LOG = logging.getLogger(__name__)


@dataclass
class ActivityLogEntry:
    timestamp: str
    message_ko: str


class SolaceAppController:
    """Headless-testable controller for DAEHAN Solace companion window & CLI."""

    MAX_LOG_ROWS: int = 50

    def __init__(
        self,
        bridge_url: str = DEFAULT_BRIDGE_URL,
        hmac_key_file: str | Path = DEFAULT_HMAC_KEY_PATH,
        sim: bool = False,
        client: SolaceBridgeClient | None = None,
        overlay: OverlayController | None = None,
        actuator: SolaceActuator | None = None,
        voice: PipeWireVoicePipeline | None = None,
    ) -> None:
        self.sim = bool(sim)
        self.session_id: str = f"solace-{uuid.uuid4().hex[:10]}"
        self.hmac_key_file: Path = Path(os.path.expanduser(str(hmac_key_file)))
        self.client: SolaceBridgeClient = client if client is not None else SolaceBridgeClient(bridge_url)
        self.monitors: list[MonitorRect] = discover_monitors(sim=self.sim)
        self.guard: HumanPointerGuard = HumanPointerGuard()
        self.overlay: OverlayController = overlay if overlay is not None else OverlayController(self.monitors, sim=self.sim)
        self.actuator: SolaceActuator = (
            actuator
            if actuator is not None
            else SolaceActuator(
                monitors=self.monitors,
                guard=self.guard,
                overlay=self.overlay,
                sim=self.sim,
                on_preempt=self.on_physical_preemption,
            )
        )
        self.voice: PipeWireVoicePipeline = (
            voice
            if voice is not None
            else PipeWireVoicePipeline(
                asr_hook=PipeWireVoicePipeline.default_asr_hook,
                tts_hook=PipeWireVoicePipeline.default_tts_hook,
            )
        )
        self.telemetry_deck: TelemetryDeckModel = TelemetryDeckModel()

        self.mode: SolaceMode = SolaceMode.GUIDE_ONLY
        self.motion_profile: MotionProfile = MotionProfile.NATURAL
        self.ui_state: UiState = UiState.DEFAULT
        self.safety_state: SafetyState = SafetyState.DISCONNECTED
        self.status_headline_ko: str = "준비 완료 · 원하는 작업을 입력하면 화면을 안내합니다."
        self.status_detail_ko: str = "기본값은 보기만 (안내) 모드이며 OS 입력 조작이 차단됩니다."
        self.last_status: SolaceStatus = SolaceStatus(connected=False)
        self.pending_challenge: ApprovalChallenge | None = None
        self.pending_plan_response: PlanResponse | None = None
        self.last_elements: list[ElementRef] = []
        self.marks_visible: bool = False
        self.hybrid_backend_enabled: bool = False
        self.vlm_grounding_enabled: bool = True
        self.vision_frame_detector: FrameChangeDetector = FrameChangeDetector()
        self.sensory_dir: Path | None = None
        self.last_vlm_capture_status: str = "idle"
        self.last_reasoning_summary: str = ""
        self._epoch_lock = threading.Lock()
        self._estop_epoch: int = 0
        self.logs: deque[ActivityLogEntry] = deque(maxlen=self.MAX_LOG_ROWS)

    def _read_estop_epoch(self) -> int:
        with self._epoch_lock:
            return self._estop_epoch

    def _bump_estop_epoch(self) -> int:
        with self._epoch_lock:
            self._estop_epoch += 1
            return self._estop_epoch

    def append_log(self, message_ko: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.logs.append(ActivityLogEntry(timestamp=ts, message_ko=message_ko))

    def _sync_telemetry_deck(self) -> None:
        self.telemetry_deck.ingest_status(
            self.last_status,
            mode=self.mode,
            safety_state=self.safety_state,
        )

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
        self.last_vlm_capture_status = "enabled" if self.vlm_grounding_enabled else "disabled"
        state_ko = "활성화" if self.vlm_grounding_enabled else "비활성화"
        self.append_log(f"시각 그라운딩 (27L ViT) {state_ko}")

    def refresh_status(self) -> SolaceStatus:
        st = self.client.get_status()
        self.last_status = st
        if not st.connected:
            if self.safety_state is not SafetyState.E_STOP:
                self.safety_state = SafetyState.DISCONNECTED
                self.status_headline_ko = "브리지 연결 안 됨 · 로컬 화면 점검만 가능"
                self.status_detail_ko = st.error or "daehanctl serve-openai가 127.0.0.1에서 실행 중인지 확인하십시오."
        else:
            if self.safety_state is SafetyState.DISCONNECTED:
                self.safety_state = SafetyState.NORMAL
                self.status_headline_ko = "브리지 연결됨 · 작업 입력 대기 중"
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
        if st.vram_free_pct is not None:
            parts.append(f"VRAM {st.vram_free_pct:.1f}% 여유")
        else:
            parts.append("VRAM 여유")
        if st.vlm_capable:
            parts.append("27L ViT")
        return " · ".join(parts)

    def diagnostics_summary(self) -> str:
        plan_id = self.pending_plan_response.plan.plan_id if self.pending_plan_response is not None else "없음"
        hybrid_mode = "하이브리드 활성" if self.hybrid_backend_enabled else "로컬 우선"
        vlm_tag = f"VLM {'ON' if self.vlm_grounding_enabled else 'OFF'} ({self.last_vlm_capture_status})"
        return (
            f"백엔드: {self.last_status.backend_kind} ({hybrid_mode}) · "
            f"{vlm_tag} · 감지 요소: {len(self.last_elements)}개 · 최근 계획: {plan_id}"
        )

    def human_yield_status_text(self) -> str:
        cd = self.guard.remaining_cooldown_ms()
        couse = self.guard.co_use_remaining_ms()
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
        elems, _bus_ok = harvest_atspi_elements(
            self.monitors,
            solace_window_bounds=solace_window_bounds,
            sim=self.sim,
        )
        self.last_elements = elems
        if not elems:
            self.ui_state = UiState.EMPTY
            self.status_headline_ko = "감지된 조작 가능 요소 없음"
            self.status_detail_ko = "현재 화면에서 접근성(AT-SPI2) 요소를 찾지 못했습니다."
            self.marks_visible = False
            return []
        self.overlay.set_monitors(self.monitors)
        self.overlay.set_hud(self.mode.hud_tag(), visible=True)
        self.overlay.show_marks(elems)
        self.ui_state = UiState.DEFAULT
        self.append_log(f"번호 표시 [1..{len(elems)}] 활성화")
        return elems

    def submit_goal(
        self,
        goal: str,
        solace_window_bounds: tuple[int, int, int, int] | None = None,
    ) -> PlanResponse | None:
        clean_goal = goal.strip()
        if not clean_goal:
            return None
        estop_epoch = self._read_estop_epoch()
        self.ui_state = UiState.LOADING
        self.status_headline_ko = "화면 요소 분석 및 계획 수립 중..."
        self.status_detail_ko = clean_goal
        self.pending_challenge = None
        self.pending_plan_response = None

        self.monitors = discover_monitors(sim=self.sim)
        elems, _ = harvest_atspi_elements(
            self.monitors,
            solace_window_bounds=solace_window_bounds,
            sim=self.sim,
        )
        self.last_elements = elems
        self.actuator.set_solace_window_bounds(solace_window_bounds)

        screen_image, screen_monitor, vlm_status = prepare_vlm_screen_attachment(
            self.monitors,
            elems,
            enabled=self.vlm_grounding_enabled,
            sim=self.sim,
            detector=self.vision_frame_detector,
            sensory_dir=self.sensory_dir,
        )
        self.last_vlm_capture_status = vlm_status
        if vlm_status == "suppressed_sensitive":
            self.append_log("비밀번호/민감 요소 감지 · 27L ViT 화면 캡처 자동 차단")

        req = PlanRequest(
            session_id=self.session_id,
            goal=clean_goal,
            mode=self.mode,
            motion_profile=self.guard.effective_profile(self.motion_profile),
            monitors=self.monitors,
            elements=elems,
            solace_window_bounds=solace_window_bounds,
            screen_image=screen_image,
            screen_monitor=screen_monitor,
        )
        try:
            resp = self.client.post_plan(req)
        except ConnectionError as exc:
            if self._read_estop_epoch() != estop_epoch:
                self.pending_challenge = None
                self.pending_plan_response = None
                self.safety_state = SafetyState.E_STOP
                self.ui_state = UiState.ERROR
                self._sync_telemetry_deck()
                return None
            self.safety_state = SafetyState.DISCONNECTED
            self.ui_state = UiState.ERROR
            self.status_headline_ko = "브리지 연결 안 됨 · 로컬 화면 점검만 가능"
            self.status_detail_ko = str(exc)
            self._sync_telemetry_deck()
            self.append_log("계획 요청 실패: 브리지 오프라인")
            return None
        except Exception as exc:
            if self._read_estop_epoch() != estop_epoch:
                self.pending_challenge = None
                self.pending_plan_response = None
                self.safety_state = SafetyState.E_STOP
                self.ui_state = UiState.ERROR
                self._sync_telemetry_deck()
                return None
            self.ui_state = UiState.ERROR
            self.status_headline_ko = "계획 수립 오류"
            self.status_detail_ko = str(exc)
            self.append_log(f"계획 오류: {str(exc)[:80]}")
            return None

        if self._read_estop_epoch() != estop_epoch:
            self.pending_challenge = None
            self.pending_plan_response = None
            self.safety_state = SafetyState.E_STOP
            self.ui_state = UiState.ERROR
            self._sync_telemetry_deck()
            self.append_log("비상 중단 이후 도착한 지연 계획 응답 폐기")
            return None

        self.pending_plan_response = resp
        self.last_reasoning_summary = resp.reasoning_summary
        live_tps = resp.decode_tok_s if (resp.decode_tok_s is not None and resp.decode_tok_s > 0.0) else resp.tokens_per_sec
        if live_tps > 0.0:
            self.telemetry_deck.tps_gauge.update(live_tps)
            self.telemetry_deck.tps_spark.push(live_tps)
        if resp.plan.overlay_ops:
            self.overlay.set_hud(self.mode.hud_tag(), visible=True)
            self.overlay.apply_overlay_ops(resp.plan.overlay_ops)

        if resp.plan.risk_tier is SolaceRiskTier.BLOCKED:
            self.pending_challenge = None
            self.safety_state = SafetyState.NORMAL
            self.ui_state = UiState.ERROR
            self.status_headline_ko = "안전 정책에 의해 차단된 계획"
            self.status_detail_ko = resp.plan.assistant_message_ko or "Blocked 위험 등급 계획은 실행할 수 없습니다."
            self._sync_telemetry_deck()
            self.append_log("차단: Blocked 위험 등급")
            return resp

        if resp.state is SolaceSessionState.AWAITING_APPROVAL:
            challenge = resp.approval_challenge()
            if challenge is None:
                self.pending_challenge = None
                self.safety_state = SafetyState.NORMAL
                self.ui_state = UiState.ERROR
                self.status_headline_ko = "승인 챌린지 정보 누락으로 실행 차단"
                self.status_detail_ko = "브리지 승인 응답에 nonce/digest/만료 정보가 없어 안전하게 차단했습니다."
                self._sync_telemetry_deck()
                self.append_log("차단: 승인 챌린지 누락")
                return resp
            if self._read_estop_epoch() != estop_epoch:
                self.pending_challenge = None
                self.pending_plan_response = None
                self.safety_state = SafetyState.E_STOP
                self.ui_state = UiState.ERROR
                self._sync_telemetry_deck()
                return None
            self.pending_challenge = challenge
            self.safety_state = SafetyState.AWAITING_APPROVAL
            self.ui_state = UiState.DEFAULT
            self.status_headline_ko = f"승인 대기 · 해시 {challenge.short_digest()} ({resp.plan.risk_tier.value})"
            self.status_detail_ko = resp.plan.assistant_message_ko or "아래 승인 실행 버튼을 직접 클릭하면 실행됩니다."
            self._sync_telemetry_deck()
            self.append_log(f"승인 대기: {challenge.short_digest()}")
            return resp

        if resp.state is SolaceSessionState.E_STOP:
            self.pending_challenge = None
            self.safety_state = SafetyState.E_STOP
            self.ui_state = UiState.ERROR
            self.status_headline_ko = "브리지 비상 중단 상태"
            self.status_detail_ko = resp.plan.assistant_message_ko or "브리지 세션이 비상 중단 상태입니다."
            self._sync_telemetry_deck()
            self.append_log("차단: 브리지 E_STOP 상태")
            return resp

        if resp.state is SolaceSessionState.PREEMPTED:
            self.pending_challenge = None
            self.safety_state = SafetyState.PREEMPTED
            self.ui_state = UiState.DEFAULT
            self.status_headline_ko = "사람 입력 양보로 중단됨"
            self.status_detail_ko = resp.plan.assistant_message_ko or "세션이 선점되어 중단되었습니다."
            self._sync_telemetry_deck()
            self.append_log("중단: 브리지 Preempted 상태")
            return resp

        if resp.state not in (SolaceSessionState.EXECUTING, SolaceSessionState.GUIDING):
            self.pending_challenge = None
            self.ui_state = UiState.ERROR
            self.status_headline_ko = f"실행 불가 상태 ({resp.state.value})"
            self.status_detail_ko = resp.plan.assistant_message_ko or "브리지가 실행/안내 가능 상태를 반환하지 않았습니다."
            self.append_log(f"차단: 비실행 상태 ({resp.state.value})")
            return resp

        if self._read_estop_epoch() != estop_epoch:
            self.pending_challenge = None
            self.pending_plan_response = None
            self.safety_state = SafetyState.E_STOP
            self.ui_state = UiState.ERROR
            self._sync_telemetry_deck()
            return None

        self.safety_state = SafetyState.NORMAL
        msg = resp.plan.assistant_message_ko or "안내가 완료되었습니다."
        self.ui_state = UiState.OVERFLOW if len(msg) > 220 else UiState.DEFAULT
        self.status_headline_ko = "안내 완료" if self.mode is SolaceMode.GUIDE_ONLY else "계획 실행"
        self.status_detail_ko = msg

        if (
            self.mode is not SolaceMode.GUIDE_ONLY
            and resp.state in (SolaceSessionState.EXECUTING, SolaceSessionState.GUIDING)
            and resp.plan.risk_tier is not SolaceRiskTier.BLOCKED
            and resp.plan.desktop_exec_ops
            and not resp.plan.requires_approval
        ):
            if self._read_estop_epoch() != estop_epoch:
                self.pending_challenge = None
                self.pending_plan_response = None
                self.safety_state = SafetyState.E_STOP
                self.ui_state = UiState.ERROR
                self._sync_telemetry_deck()
                return None
            report = self.actuator.execute_ops(resp.plan.desktop_exec_ops, self.mode, self.motion_profile)
            self._apply_actuation_report(report, estop_epoch=estop_epoch)
        self._sync_telemetry_deck()
        self.append_log(f"완료 ({resp.elapsed_ms:.0f} ms)")
        return resp

    def approve_pending_on_human_click(
        self,
        is_physical_human_click: bool,
        enforce_0600: bool = True,
        solace_window_bounds: tuple[int, int, int, int] | None = None,
    ) -> ActuationReport | None:
        """Read `gate_hmac.key` and approve ONLY when triggered by a physical human click."""
        if not is_physical_human_click:
            self.ui_state = UiState.ERROR
            self.status_headline_ko = "비인간/합성 클릭 승인 차단"
            self.status_detail_ko = "승인 실행은 물리적 사용자 클릭으로만 허용됩니다."
            self.append_log("합성 클릭 승인 시도 차단")
            return None

        challenge = self.pending_challenge
        if challenge is None:
            return None

        estop_epoch = self._read_estop_epoch()
        if solace_window_bounds is not None:
            self.actuator.set_solace_window_bounds(solace_window_bounds)

        try:
            approve_req = sign_approval_challenge_from_key_file(
                challenge,
                hmac_key_file=self.hmac_key_file,
                enforce_0600=enforce_0600,
            )
            approve_resp = self.client.post_approve(approve_req)
        except Exception as exc:
            if self._read_estop_epoch() != estop_epoch:
                self.pending_challenge = None
                self.safety_state = SafetyState.E_STOP
                self.ui_state = UiState.ERROR
                self._sync_telemetry_deck()
                return None
            self.ui_state = UiState.ERROR
            self.status_headline_ko = "승인 서명/검증 실패"
            self.status_detail_ko = str(exc)
            self.append_log(f"승인 실패: {str(exc)[:80]}")
            return None

        self.pending_challenge = None
        if self._read_estop_epoch() != estop_epoch:
            self.safety_state = SafetyState.E_STOP
            self.ui_state = UiState.ERROR
            self._sync_telemetry_deck()
            self.append_log("비상 중단 이후 도착한 지연 승인 응답 폐기")
            return None

        if (
            approve_resp.state is not SolaceSessionState.EXECUTING
            or not approve_resp.action_digest_hex
            or not hmac.compare_digest(approve_resp.action_digest_hex, challenge.action_digest_hex)
        ):
            self.safety_state = SafetyState.NORMAL
            self.ui_state = UiState.ERROR
            self.status_headline_ko = "승인 응답 무결성 검증 실패"
            self.status_detail_ko = (
                f"승인 응답 상태({approve_resp.state.value}) 또는 액션 다이제스트가 일치하지 않아 차단했습니다."
            )
            self._sync_telemetry_deck()
            self.append_log("차단: 승인 응답 상태/다이제스트 불일치")
            return None

        if self._read_estop_epoch() != estop_epoch:
            self.safety_state = SafetyState.E_STOP
            self.ui_state = UiState.ERROR
            self._sync_telemetry_deck()
            return None

        self.safety_state = SafetyState.NORMAL
        if approve_resp.overlay_ops:
            self.overlay.apply_overlay_ops(approve_resp.overlay_ops)

        if self._read_estop_epoch() != estop_epoch:
            self.overlay.clear_all()
            self.safety_state = SafetyState.E_STOP
            self.ui_state = UiState.ERROR
            self._sync_telemetry_deck()
            return None

        report = self.actuator.execute_ops(
            approve_resp.desktop_exec_ops,
            mode=self.mode,
            configured_profile=self.motion_profile,
        )
        self._apply_actuation_report(report, estop_epoch=estop_epoch)
        return report

    def reject_pending(self) -> None:
        """Reject pending plan via `/v1/solace/cancel` (`operator_reject`) WITHOUT reading HMAC key."""
        self.pending_challenge = None
        self.pending_plan_response = None
        self.safety_state = SafetyState.NORMAL
        self.ui_state = UiState.DEFAULT
        self.status_headline_ko = "요청이 거절되었습니다."
        self.status_detail_ko = "계획이 폐기되었으며 키 파일에 접근하지 않았습니다."
        self.overlay.clear_all()
        self._sync_telemetry_deck()
        try:
            self.client.post_cancel(self.session_id, reason="operator_reject")
        except Exception as exc:
            _LOG.debug("Bridge cancel notification skipped on reject: %s", exc)
        self.append_log("사용자 거절 (operator_reject)")

    def trigger_estop_local(self, reason: str = "estop") -> None:
        """Non-blocking immediate local E-Stop (abort + ReleaseAll + voice barge-in + state update)."""
        self._bump_estop_epoch()
        self.pending_challenge = None
        self.pending_plan_response = None
        self.actuator.request_abort(reason=reason, notify_preempt=False)
        self.voice.barge_in()
        self.safety_state = SafetyState.E_STOP
        self.ui_state = UiState.ERROR
        self.status_headline_ko = "비상 중단됨 · 모든 버튼/키 해제 완료"
        self.status_detail_ko = f"즉시 중단 사유: {reason}"
        self._sync_telemetry_deck()
        self.append_log(f"비상 중단 (ReleaseAll · {reason})")

    def trigger_estop(self, reason: str = "estop") -> None:
        self.trigger_estop_local(reason=reason)
        try:
            self.client.post_cancel(self.session_id, reason=reason)
        except Exception as exc:
            _LOG.debug("Bridge cancel notification skipped on estop: %s", exc)

    def trigger_rollback(self) -> dict[str, Any] | None:
        self.pending_challenge = None
        self.actuator.release_all()
        self.overlay.clear_all()
        try:
            res = self.client.post_rollback(self.session_id, reason="user_rollback")
            raw_elapsed = res.get("elapsed_ms")
            elapsed = float(raw_elapsed if raw_elapsed is not None else 0.0)
            self.safety_state = SafetyState.NORMAL
            self.ui_state = UiState.DEFAULT
            self.status_headline_ko = f"되돌리기 완료 ({elapsed:.1f} ms)"
            self.status_detail_ko = "TxJournal 원자적 롤백 및 입력 해제가 완료되었습니다."
            self._sync_telemetry_deck()
            self.append_log(f"되돌리기 완료 ({elapsed:.1f} ms)")
            return res
        except Exception as exc:
            self.ui_state = UiState.ERROR
            self.status_headline_ko = "되돌리기 실패"
            self.status_detail_ko = str(exc)
            self.append_log(f"되돌리기 실패: {str(exc)[:80]}")
            return None

    def on_physical_preemption(self, reason: str) -> None:
        if self.safety_state is SafetyState.E_STOP:
            return
        self.safety_state = SafetyState.PREEMPTED
        self.status_headline_ko = "사람 입력 감지로 즉시 양보됨"
        self.status_detail_ko = f"사유: {reason} · 2.5초 양보 및 15초 동시작업 즉시전환 적용"
        self._sync_telemetry_deck()
        try:
            self.client.post_cancel(self.session_id, reason=reason)
        except Exception as exc:
            _LOG.debug("Bridge cancel notification skipped on preemption: %s", exc)
        self.append_log(f"사람 입력 양보 ({reason})")

    def _apply_actuation_report(
        self,
        report: ActuationReport,
        estop_epoch: int | None = None,
    ) -> None:
        if self.safety_state is SafetyState.E_STOP or (
            estop_epoch is not None and self._read_estop_epoch() != estop_epoch
        ):
            self.safety_state = SafetyState.E_STOP
            self.ui_state = UiState.ERROR
            self._sync_telemetry_deck()
            return
        if report.status == "OK":
            self.safety_state = SafetyState.NORMAL
            self.ui_state = UiState.DEFAULT
            self.status_headline_ko = f"실행 완료 ({report.executed_ops}개 동작)"
            for line in report.log_entries:
                self.append_log(line)
        elif report.status == "PREEMPTED":
            self.safety_state = SafetyState.PREEMPTED
            self.status_headline_ko = "사람 입력 감지로 즉시 양보됨"
            self.status_detail_ko = f"사유: {report.preempt_reason or 'human_pointer_yield'}"
        elif report.status.startswith("BLOCKED"):
            self.ui_state = UiState.ERROR
            self.status_headline_ko = "안전 정책에 의해 차단됨"
            self.status_detail_ko = report.error or report.status
            self.append_log(f"차단: {report.error or report.status}")
        else:
            self.ui_state = UiState.ERROR
            self.status_headline_ko = "실행 오류"
            self.status_detail_ko = report.error or "알 수 없는 오류"
            self.append_log(f"오류: {report.error or report.status}")
        self._sync_telemetry_deck()

    def close(self) -> None:
        self.voice.close()
        self.overlay.close()
        self.actuator.close()
