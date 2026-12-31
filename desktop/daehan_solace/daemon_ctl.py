# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""L4-Adapter: Headless daemon availability classification, GPU VRAM gate,
systemd user service starter, and active monitor selection for DAEHAN Solace v3.7.

Zero direct Gtk, gi, or Xlib imports.
"""
from __future__ import annotations

from dataclasses import dataclass
import subprocess
from typing import Any, Callable

from .models import MonitorRect, SafetyState, UiState


@dataclass(frozen=True)
class DaemonStartResult:
    ok: bool
    headline_ko: str
    detail_ko: str
    vram_free_mib: int | None = None


def _is_genuine_insecure_path(err_text: str) -> bool:
    low = (err_text or "").lower()
    if "insecure_path" not in low:
        return False
    return ("no such file" not in low) and ("os error 2" not in low)


def is_daemon_offline_error(err_text: str) -> bool:
    """Classify whether an error string indicates `daehand` is offline or still loading."""
    if _is_genuine_insecure_path(err_text):
        return False
    low = (err_text or "").lower()
    if any(
        tok in low
        for tok in (
            "daemon_unavailable",
            "daehand_offline",
            "daehand_starting",
            "http 503",
            "backend unavailable",
        )
    ):
        return True
    if "ipc.ring" in low and ("no such file" in low or "os error 2" in low):
        return True
    return False


def format_friendly_daemon_error_ko(err_text: str) -> tuple[str, str]:
    """Return user-friendly Korean `(headline_ko, detail_ko)` for daemon/IPC errors."""
    if _is_genuine_insecure_path(err_text):
        return (
            "공유 메모리 경로 보안 검증 실패",
            "IPC 링 경로 권한 또는 심볼릭 링크 정책에 위배되었습니다. 데몬 설정을 확인하십시오.",
        )
    if is_daemon_offline_error(err_text):
        return (
            "추론 데몬(daehand) 오프라인 또는 모델 적재 중",
            "데몬이 중지되었거나 모델을 적재 중입니다. 자동 재연결을 기다리거나 '데몬 바로 시작'을 누르십시오.",
        )
    return ("계획 수립 오류", (err_text or "")[:200])


def probe_nvidia_free_vram_mib(
    timeout_sec: float = 0.5,
    runner: Callable[..., Any] | None = None,
) -> tuple[int | None, int | None]:
    """Query `(free_mib, total_mib)` via `nvidia-smi` (0 shell)."""
    run_fn = runner if runner is not None else subprocess.run
    cmd = [
        "nvidia-smi",
        "--query-gpu=memory.free,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        res = run_fn(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return (None, None)
    if getattr(res, "returncode", 1) != 0:
        return (None, None)
    stdout = getattr(res, "stdout", "") or ""
    for line in stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            try:
                return (int(float(parts[0])), int(float(parts[1])))
            except ValueError:
                continue
    return (None, None)


def start_daehand_user_service(
    min_free_vram_mib: int = 8000,
    runner: Callable[..., Any] | None = None,
) -> DaemonStartResult:
    """Start `daehand.service` under systemd user scope after checking free GPU VRAM."""
    free_mib, _total_mib = probe_nvidia_free_vram_mib(runner=runner)
    if free_mib is not None and free_mib < min_free_vram_mib:
        return DaemonStartResult(
            ok=False,
            headline_ko="GPU VRAM 여유 부족으로 데몬 시작 보류",
            detail_ko=(
                f"현재 여유 VRAM {free_mib} MiB (최소 {min_free_vram_mib} MiB 필요). "
                "다른 GPU 작업 종료 후 다시 시도하십시오."
            ),
            vram_free_mib=free_mib,
        )

    run_fn = runner if runner is not None else subprocess.run
    cmd = ["systemctl", "--user", "start", "daehand.service"]
    try:
        res = run_fn(
            cmd,
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return DaemonStartResult(
            ok=False,
            headline_ko="추론 데몬(daehand) 시작 실패",
            detail_ko=str(exc)[:200],
            vram_free_mib=free_mib,
        )

    rc = int(getattr(res, "returncode", 1))
    if rc == 0:
        return DaemonStartResult(
            ok=True,
            headline_ko="추론 데몬(daehand) 시작 요청됨",
            detail_ko="모델 적재 완료 후 자동으로 브리지에 재연결됩니다.",
            vram_free_mib=free_mib,
        )
    err_detail = (getattr(res, "stderr", "") or getattr(res, "stdout", "") or "").strip()
    return DaemonStartResult(
        ok=False,
        headline_ko="추론 데몬(daehand) 시작 실패",
        detail_ko=err_detail[:200] if err_detail else f"systemctl 종료 코드 {rc}",
        vram_free_mib=free_mib,
    )


def _point_in_monitor(mon: MonitorRect, px: int, py: int) -> bool:
    return mon.x <= px < (mon.x + mon.width) and mon.y <= py < (mon.y + mon.height)


def select_active_monitor_index(
    monitors: list[MonitorRect],
    active_window_bounds: tuple[int, int, int, int] | None = None,
    cursor_pos: tuple[int, int] | None = None,
) -> int:
    """Select active monitor index: active window center -> cursor position -> primary -> 0."""
    if not monitors:
        return 0
    if active_window_bounds is not None:
        wx, wy, ww, wh = active_window_bounds
        if ww > 0 and wh > 0:
            cx, cy = wx + ww // 2, wy + wh // 2
            for idx, mon in enumerate(monitors):
                if _point_in_monitor(mon, cx, cy):
                    return idx
    if cursor_pos is not None:
        px, py = cursor_pos
        for idx, mon in enumerate(monitors):
            if _point_in_monitor(mon, px, py):
                return idx
    return next((idx for idx, mon in enumerate(monitors) if mon.is_primary), 0)


def cursor_overlay_state_label(
    ui_state: UiState,
    safety_state: SafetyState,
    duplex_running: bool,
    partial_transcript: str = "",
) -> tuple[str, str]:
    """Map current Solace UI/safety/voice state to `(overlay_kind, badge_label_ko)`."""
    if ui_state is UiState.LOADING:
        return ("thinking", "계획 수립 중")
    if safety_state is SafetyState.AWAITING_APPROVAL:
        return ("read", "승인 대기")
    if safety_state is SafetyState.PASSWORD_HANDOFF:
        return ("read", "비밀번호 직접 입력")
    if safety_state is SafetyState.E_STOP:
        return ("read", "비상 중단됨")
    if safety_state is SafetyState.DISCONNECTED:
        return ("read", "데몬 오프라인")
    if duplex_running:
        return ("read", partial_transcript.strip()[:24] or "음성 청취 중")
    return ("read", "대한 · 자율")
