# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Domain models, constants, coordinate union guards, and DESIGN.md tokens for DAEHAN Solace."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
import re
from typing import Any

from . import REDACTED_MASK

# ---------------------------------------------------------------------------
# Layer-1 Contract Limits (mirroring crates/daehan-contract/src/solace.rs)
# ---------------------------------------------------------------------------
SOLACE_MAX_MONITORS: int = 8
SOLACE_MAX_ELEMENTS: int = 64
SOLACE_MAX_PLAN_STEPS: int = 16
SOLACE_MAX_BOUNDED_OPS: int = 64
SOLACE_MAX_GOAL_BYTES: int = 4096
SOLACE_MAX_LABEL_CHARS: int = 64
SOLACE_MAX_TYPE_TEXT_CHARS: int = 512
SOLACE_MAX_KEY_MODIFIERS: int = 4
SOLACE_MAX_SCROLL_DELTA: int = 12
SOLACE_MAX_ACTOR_ID_LEN: int = 24
SOLACE_COORD_MAX_PX: int = 16_384
SOLACE_APPROVAL_TTL_MS: int = 60_000
SOLACE_REDACTED_MASK: str = REDACTED_MASK
DEFAULT_MODEL_ID: str = "Qwen3.6-35B-A3B"

# Linux input-event-codes.h keycode invariants
FORBIDDEN_LINUX_KEYCODES: frozenset[int] = frozenset({99, 116, 142})  # SYSRQ, POWER, SLEEP
ALLOWED_MODIFIER_KEYCODES: frozenset[int] = frozenset({29, 97, 42, 54, 56, 100, 125, 126})

_ACTOR_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,24}$")

# ---------------------------------------------------------------------------
# Visual SSOT (DESIGN.md — 시안 A Frosted-Obsidian & Celadon Najeon)
# ---------------------------------------------------------------------------
BG_0 = "#0B0E11"
BG_1 = "#10151B"
BG_2 = "#151C24"
BG_3 = "#1B2430"
SPECULAR_RIM = "rgba(230,242,238,0.10)"
SQUIRCLE_BG = "#141A21"
SQUIRCLE_RIM = "#2A3B45"
FG_1 = "#E6F2EE"
FG_2 = "#93A3B1"
BORDER_HAIRLINE = "#26323D"
BORDER_INTERACTIVE = "#4A5D6E"
ACCENT_JADE = "#3EC9B0"
ACCENT_JADE_DEEP = "#2A9D8F"
ACCENT_FG = "#0B0E11"  # Mandatory dark ink on jade/gold/warn/err (B-01)
ACCENT_GOLD = "#C9B27C"
STATUS_OK = "#3EC9B0"
STATUS_WARN = "#E0B866"
STATUS_ERR = "#E26D67"
STATUS_STALE = "#7E919B"

NAJEON_COLORS: dict[str, str] = {
    "bg-0": BG_0, "bg-1": BG_1, "bg-2": BG_2, "bg-3": BG_3,
    "specular-rim": SPECULAR_RIM, "squircle-bg": SQUIRCLE_BG, "squircle-rim": SQUIRCLE_RIM,
    "fg-1": FG_1, "fg-2": FG_2, "border-hairline": BORDER_HAIRLINE, "border-interactive": BORDER_INTERACTIVE,
    "accent-jade": ACCENT_JADE, "accent-jade-deep": ACCENT_JADE_DEEP, "accent-fg": ACCENT_FG,
    "accent-gold": ACCENT_GOLD, "status-ok": STATUS_OK, "status-warn": STATUS_WARN,
    "status-err": STATUS_ERR, "status-stale": STATUS_STALE,
}


def truncate_utf8_bytes(text: str, max_bytes: int) -> str:
    """Truncate `text` to at most `max_bytes` UTF-8 bytes on a valid codepoint boundary."""
    limit = max(0, int(max_bytes))
    raw = text.encode("utf-8")
    if len(raw) <= limit:
        return text
    return raw[:limit].decode("utf-8", errors="ignore")


def _safe_str(val: Any, default: str = "") -> str:
    return default if val is None else str(val)


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        if isinstance(val, float) and not math.isfinite(val):
            return default
        return int(val)
    except (TypeError, ValueError):
        return default


def _safe_opt_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        if isinstance(val, float) and not math.isfinite(val):
            return None
        return int(val)
    except (TypeError, ValueError):
        return None


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _safe_opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def hex_to_rgb_float(color_hex: str) -> tuple[float, float, float]:
    """Convert '#RRGGBB' to normalized Cairo RGB tuple in [0.0, 1.0]."""
    raw = color_hex.lstrip("#")
    if len(raw) != 6:
        raise ValueError(f"Expected 6-digit hex color, got {color_hex!r}")
    return (
        int(raw[0:2], 16) / 255.0,
        int(raw[2:4], 16) / 255.0,
        int(raw[4:6], 16) / 255.0,
    )


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------
class SolaceMode(str, Enum):
    GUIDE_ONLY = "GuideOnly"
    CO_PILOT = "CoPilot"
    AUTONOMOUS = "Autonomous"

    @classmethod
    def from_str(cls, raw: str | None) -> "SolaceMode":
        if not raw:
            return cls.GUIDE_ONLY
        norm = raw.strip().lower().replace("_", "").replace("-", "")
        if norm in ("copilot", "approve", "approval"):
            return cls.CO_PILOT
        if norm in ("autonomous", "auto"):
            return cls.AUTONOMOUS
        return cls.GUIDE_ONLY

    def label_ko(self) -> str:
        return {SolaceMode.GUIDE_ONLY: "보기만 (안내)", SolaceMode.CO_PILOT: "승인 후 조작"}.get(self, "자율 조작 (즉시 선점)")

    def hud_tag(self) -> str:
        return {SolaceMode.GUIDE_ONLY: "GUIDE", SolaceMode.CO_PILOT: "CO-PILOT"}.get(self, "AUTO")


class MotionProfile(str, Enum):
    NATURAL = "natural"
    FAST = "fast"
    INSTANT = "instant"

    @classmethod
    def from_str(cls, raw: str | None) -> "MotionProfile":
        norm = (raw or "").strip().lower()
        return cls.FAST if norm == "fast" else (cls.INSTANT if norm == "instant" else cls.NATURAL)

    def wire_rust_name(self) -> str:
        return "Fast" if self is MotionProfile.FAST else ("Instant" if self is MotionProfile.INSTANT else "Natural")

    def label_ko(self) -> str:
        return "빠르게" if self is MotionProfile.FAST else ("즉시" if self is MotionProfile.INSTANT else "자연스럽게")


class SolaceRiskTier(str, Enum):
    READ_ONLY = "ReadOnly"
    LOW_GUI = "LowGui"
    SENSITIVE_REQUIRES_APPROVAL = "SensitiveRequiresApproval"
    BLOCKED = "Blocked"

    @classmethod
    def from_str(cls, raw: str | None) -> "SolaceRiskTier":
        norm = (raw or "").strip().lower().replace("_", "").replace("-", "")
        return {"readonly": cls.READ_ONLY, "lowgui": cls.LOW_GUI, "sensitiverequiresapproval": cls.SENSITIVE_REQUIRES_APPROVAL, "sensitive": cls.SENSITIVE_REQUIRES_APPROVAL, "blocked": cls.BLOCKED}.get(norm, cls.BLOCKED)


class SolaceSessionState(str, Enum):
    IDLE = "Idle"
    PLANNING = "Planning"
    GUIDING = "Guiding"
    AWAITING_APPROVAL = "AwaitingApproval"
    EXECUTING = "Executing"
    PREEMPTED = "Preempted"
    E_STOP = "EStop"
    ERROR = "Error"

    @classmethod
    def from_str(cls, raw: str | None) -> "SolaceSessionState":
        norm = (raw or "").strip().lower().replace("_", "").replace("-", "")
        return {"idle": cls.IDLE, "planning": cls.PLANNING, "guiding": cls.GUIDING, "awaitingapproval": cls.AWAITING_APPROVAL, "executing": cls.EXECUTING, "preempted": cls.PREEMPTED, "estop": cls.E_STOP, "error": cls.ERROR}.get(norm, cls.IDLE)


class UiState(str, Enum):
    DEFAULT = "Default"
    LOADING = "Loading"
    EMPTY = "Empty"
    ERROR = "Error"
    OVERFLOW = "Overflow"


class SafetyState(str, Enum):
    NORMAL = "Normal"
    DISCONNECTED = "Disconnected"
    PREEMPTED = "Preempted"
    AWAITING_APPROVAL = "AwaitingApproval"
    E_STOP = "EStop"


class DisplayServerKind(str, Enum):
    WAYLAND = "Wayland"
    X11 = "X11"
    HEADLESS = "Headless"


# ---------------------------------------------------------------------------
# Geometry & Multi-Monitor Union Guards
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MonitorRect:
    name: str
    x: int
    y: int
    width: int
    height: int
    is_primary: bool = False

    @classmethod
    def reference_dual(cls, *, sim: bool = True) -> list["MonitorRect"]:
        """Quarantined reference asymmetric dual-monitor fixture (sim=True / tests ONLY)."""
        if not sim:
            raise RuntimeError(
                "MonitorRect.reference_dual() is strictly quarantined to sim=True / test fixtures"
            )
        return [
            cls(name="DP-4", x=0, y=0, width=1080, height=1920, is_primary=False),
            cls(name="HDMI-0", x=1080, y=0, width=1920, height=1080, is_primary=True),
        ]

    def contains_px(self, px: int, py: int) -> bool:
        if self.width <= 0 or self.height <= 0:
            return False
        return (self.x <= px < self.x + self.width) and (self.y <= py < self.y + self.height)

    def clamp_px(self, px: int, py: int) -> tuple[int, int]:
        max_x = self.x + max(0, self.width - 1)
        max_y = self.y + max(0, self.height - 1)
        return (
            max(self.x, min(max_x, px)),
            max(self.y, min(max_y, py)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "is_primary": self.is_primary,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MonitorRect":
        return cls(
            name=_safe_str(data.get("name"), "unknown"),
            x=_safe_int(data.get("x"), 0),
            y=_safe_int(data.get("y"), 0),
            width=max(0, _safe_int(data.get("width"), 0)),
            height=max(0, _safe_int(data.get("height"), 0)),
            is_primary=bool(data.get("is_primary", False)),
        )


def is_headless_monitors(monitors: list[MonitorRect]) -> bool:
    """Return True when no live active monitor geometry exists (Headless host)."""
    return not any(m.width > 0 and m.height > 0 for m in monitors)


def point_in_monitor_union(monitors: list[MonitorRect], x_px: int, y_px: int) -> bool:
    """Strict actuation coordinate validation: rejects headless ([]), negative, >16384, off-screen, or dead-zone coords."""
    if is_headless_monitors(monitors):
        return False
    if x_px < 0 or x_px > SOLACE_COORD_MAX_PX or y_px < 0 or y_px > SOLACE_COORD_MAX_PX:
        return False
    return any(m.contains_px(x_px, y_px) for m in monitors)


def clamp_to_monitor_union(
    monitors: list[MonitorRect],
    x_px: int,
    y_px: int,
) -> tuple[int, int, int] | None:
    """Project (x_px, y_px) onto nearest active MonitorRect interior.

    STRICTLY for non-actuating overlay annotations and intermediate glide waypoints.
    Raw coordinates < 0 or > SOLACE_COORD_MAX_PX still return None.
    """
    if not monitors:
        return None
    if x_px < 0 or x_px > SOLACE_COORD_MAX_PX or y_px < 0 or y_px > SOLACE_COORD_MAX_PX:
        return None
    for idx, m in enumerate(monitors):
        if m.contains_px(x_px, y_px):
            return (x_px, y_px, idx)
    best: tuple[int, int, int, int] | None = None
    for idx, m in enumerate(monitors):
        if m.width <= 0 or m.height <= 0:
            continue
        cx, cy = m.clamp_px(x_px, y_px)
        dx = x_px - cx
        dy = y_px - cy
        dist2 = dx * dx + dy * dy
        if best is None or dist2 < best[0]:
            best = (dist2, cx, cy, idx)
    if best is None:
        return None
    return (best[1], best[2], best[3])


def virtual_bounds(monitors: list[MonitorRect]) -> tuple[int, int, int, int]:
    """Return bounding box (min_x, min_y, width, height) covering all monitors."""
    valid = [m for m in monitors if m.width > 0 and m.height > 0]
    if not valid:
        return (0, 0, 1920, 1080)
    min_x = min(m.x for m in valid)
    min_y = min(m.y for m in valid)
    max_x = max(m.x + m.width for m in valid)
    max_y = max(m.y + m.height for m in valid)
    return (min_x, min_y, max(1, max_x - min_x), max(1, max_y - min_y))


def point_in_rect(rect: tuple[int, int, int, int] | list[int] | None, x_px: int, y_px: int) -> bool:
    """Return True if (x_px, y_px) falls inside [x, y, width, height]."""
    if rect is None or len(rect) != 4:
        return False
    rx, ry, rw, rh = int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])
    if rw <= 0 or rh <= 0:
        return False
    return (rx <= x_px < rx + rw) and (ry <= y_px < ry + rh)


def validate_actor_id(actor_id: str | None) -> str:
    """Validate actor_id in 1..=24 ASCII [A-Za-z0-9_-], defaulting None to 'primary'."""
    if actor_id is None:
        return "primary"
    if not isinstance(actor_id, str) or not _ACTOR_ID_RE.match(actor_id):
        raise ValueError(f"Invalid actor_id: {actor_id!r}")
    return actor_id


def is_valid_keycode(keycode: int) -> bool:
    """Return True iff keycode is a permitted Linux input keycode (1..=248 excluding SYSRQ/POWER/SLEEP)."""
    return 1 <= keycode <= 248 and keycode not in FORBIDDEN_LINUX_KEYCODES


# ---------------------------------------------------------------------------
# Wire & Domain Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class ElementRef:
    mark_id: int
    app_name: str
    role: str
    label: str
    bounds: tuple[int, int, int, int]
    focused: bool = False
    enabled: bool = True
    is_password: bool = False
    tainted: bool = False

    def __post_init__(self) -> None:
        self.bounds = (
            int(self.bounds[0]),
            int(self.bounds[1]),
            int(self.bounds[2]),
            int(self.bounds[3]),
        )
        if self.is_password:
            self.label = SOLACE_REDACTED_MASK

    def center_px(self) -> tuple[int, int]:
        x, y, w, h = self.bounds
        return (x + w // 2, y + h // 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mark_id": self.mark_id,
            "app_name": self.app_name,
            "role": self.role,
            "label": SOLACE_REDACTED_MASK if self.is_password else self.label,
            "bounds": list(self.bounds),
            "focused": self.focused,
            "enabled": self.enabled,
            "is_password": self.is_password,
            "tainted": self.tainted,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ElementRef":
        raw_bounds = data.get("bounds")
        if isinstance(raw_bounds, (list, tuple)) and len(raw_bounds) >= 4:
            bounds = (
                _safe_int(raw_bounds[0], 0),
                _safe_int(raw_bounds[1], 0),
                _safe_int(raw_bounds[2], 0),
                _safe_int(raw_bounds[3], 0),
            )
        else:
            bounds = (0, 0, 0, 0)
        is_pw = bool(data.get("is_password", False))
        return cls(
            mark_id=_safe_int(data.get("mark_id"), 0),
            app_name=_safe_str(data.get("app_name"), ""),
            role=_safe_str(data.get("role"), ""),
            label=SOLACE_REDACTED_MASK if is_pw else _safe_str(data.get("label"), ""),
            bounds=bounds,
            focused=bool(data.get("focused", False)),
            enabled=True if data.get("enabled") is None else bool(data.get("enabled")),
            is_password=is_pw,
            tainted=bool(data.get("tainted", False)),
        )


@dataclass
class OverlayOp:
    op: str  # "clear_all" | "show_marks" | "spotlight" | "arrow" | "cursor_event"
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = dict(self.payload)
        out["op"] = self.op
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OverlayOp":
        op_raw = str(data.get("op") or data.get("type") or "clear_all")
        norm = op_raw.strip()
        op_map = {
            "ClearAll": "clear_all",
            "clear_all": "clear_all",
            "ShowMarks": "show_marks",
            "show_marks": "show_marks",
            "Spotlight": "spotlight",
            "spotlight": "spotlight",
            "Arrow": "arrow",
            "arrow": "arrow",
            "CursorEvent": "cursor_event",
            "cursor_event": "cursor_event",
        }
        op_name = op_map.get(norm, norm.lower())
        payload = {k: v for k, v in data.items() if k not in ("op", "type")}
        return cls(op=op_name, payload=payload)


@dataclass
class DesktopExecOp:
    op: str  # "PointerMove" | "ButtonClick" | "Click" | "Drag" | "KeyTap" | "KeyCombo" | "TypeText" | "Scroll" | "ReleaseAll"
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = dict(self.params)
        out["op"] = self.op
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DesktopExecOp":
        if "Spinal" in data and isinstance(data["Spinal"], dict):
            return cls.from_dict(data["Spinal"])
        op = str(data.get("op") or data.get("kind") or "ReleaseAll")
        params = {k: v for k, v in data.items() if k not in ("op", "kind")}
        return cls(op=op, params=params)


@dataclass
class ApprovalChallenge:
    session_id: str
    nonce_hex: str
    action_digest_hex: str
    expires_unix_ms: int

    def short_digest(self) -> str:
        return self.action_digest_hex[:8]


@dataclass
class ActionPlan:
    plan_id: str
    session_id: str
    mode: SolaceMode
    motion_profile: MotionProfile
    risk_tier: SolaceRiskTier
    requires_approval: bool
    tainted_context: bool
    assistant_message_ko: str
    intents: list[dict[str, Any]] = field(default_factory=list)
    overlay_ops: list[OverlayOp] = field(default_factory=list)
    bounded_gui_ops: list[dict[str, Any]] = field(default_factory=list)
    desktop_exec_ops: list[DesktopExecOp] = field(default_factory=list)
    plan_sha256_hex: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ActionPlan":
        raw_intents = data.get("intents")
        raw_overlay = data.get("overlay_ops")
        raw_bounded = data.get("bounded_gui_ops")
        raw_exec = data.get("desktop_exec_ops")
        return cls(
            plan_id=_safe_str(data.get("plan_id"), ""),
            session_id=_safe_str(data.get("session_id"), ""),
            mode=SolaceMode.from_str(_safe_str(data.get("mode"), "GuideOnly")),
            motion_profile=MotionProfile.from_str(_safe_str(data.get("motion_profile"), "natural")),
            risk_tier=SolaceRiskTier.from_str(_safe_str(data.get("risk_tier"), "")),
            requires_approval=bool(data.get("requires_approval", False)),
            tainted_context=bool(data.get("tainted_context", False)),
            assistant_message_ko=_safe_str(data.get("assistant_message_ko"), ""),
            intents=list(raw_intents) if isinstance(raw_intents, list) else [],
            overlay_ops=[OverlayOp.from_dict(x) for x in raw_overlay if isinstance(x, dict)] if isinstance(raw_overlay, list) else [],
            bounded_gui_ops=list(raw_bounded) if isinstance(raw_bounded, list) else [],
            desktop_exec_ops=[
                DesktopExecOp.from_dict(x) for x in raw_exec if isinstance(x, dict)
            ] if isinstance(raw_exec, list) else [],
            plan_sha256_hex=_safe_str(data.get("plan_sha256_hex") or data.get("action_digest_hex"), ""),
        )


@dataclass
class PlanRequest:
    session_id: str
    goal: str
    mode: SolaceMode
    motion_profile: MotionProfile
    monitors: list[MonitorRect]
    elements: list[ElementRef]
    solace_window_bounds: tuple[int, int, int, int] | None = None
    screen_image: str | None = None
    screen_monitor: int | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "session_id": self.session_id,
            "goal": truncate_utf8_bytes(self.goal, SOLACE_MAX_GOAL_BYTES),
            "mode": self.mode.value,
            "motion_profile": self.motion_profile.wire_rust_name(),
            "monitors": [m.to_dict() for m in self.monitors[:SOLACE_MAX_MONITORS]],
            "elements": [e.to_dict() for e in self.elements[:SOLACE_MAX_ELEMENTS]],
        }
        if self.solace_window_bounds is not None:
            payload["solace_window_bounds"] = list(self.solace_window_bounds)
        if self.screen_image is not None:
            payload["screen_image"] = self.screen_image
        if self.screen_monitor is not None:
            payload["screen_monitor"] = int(self.screen_monitor)
        return payload


@dataclass
class PlanResponse:
    state: SolaceSessionState
    plan: ActionPlan
    approval_nonce_hex: str | None = None
    approval_session_id: str | None = None
    action_digest_hex: str | None = None
    approval_expires_unix_ms: int | None = None
    model_id: str = ""
    elapsed_ms: float = 0.0
    tokens_per_sec: float = 0.0
    reasoning_summary: str = ""
    ttft_ms: float | None = None
    decode_tok_s: float | None = None
    vlm_used: bool = False

    def approval_challenge(self) -> ApprovalChallenge | None:
        if (
            self.state is SolaceSessionState.AWAITING_APPROVAL
            and self.approval_nonce_hex
            and self.action_digest_hex
            and self.approval_expires_unix_ms is not None
        ):
            return ApprovalChallenge(
                session_id=self.approval_session_id or self.plan.session_id,
                nonce_hex=self.approval_nonce_hex,
                action_digest_hex=self.action_digest_hex,
                expires_unix_ms=int(self.approval_expires_unix_ms),
            )
        return None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PlanResponse":
        plan_dict = data.get("plan") if isinstance(data.get("plan"), dict) else data
        nonce, appr_sid, digest = data.get("approval_nonce_hex"), data.get("approval_session_id"), data.get("action_digest_hex")
        decode_tps = _safe_opt_float(data.get("decode_tok_s"))
        tps = _safe_float(data.get("tokens_per_sec"), decode_tps if decode_tps is not None else 0.0)
        return cls(
            state=SolaceSessionState.from_str(_safe_str(data.get("state"), "Idle")),
            plan=ActionPlan.from_dict(plan_dict),
            approval_nonce_hex=nonce if isinstance(nonce, str) else None,
            approval_session_id=appr_sid if isinstance(appr_sid, str) else None,
            action_digest_hex=digest if isinstance(digest, str) else None,
            approval_expires_unix_ms=_safe_opt_int(data.get("approval_expires_unix_ms")),
            model_id=_safe_str(data.get("model_id"), ""),
            elapsed_ms=_safe_float(data.get("elapsed_ms"), 0.0),
            tokens_per_sec=tps,
            reasoning_summary=_safe_str(data.get("reasoning_summary"), ""),
            ttft_ms=_safe_opt_float(data.get("ttft_ms")),
            decode_tok_s=decode_tps,
            vlm_used=bool(data.get("vlm_used", False)),
        )


@dataclass
class ApproveRequest:
    session_id: str
    nonce_hex: str
    action_digest_hex: str
    provided_hmac_hex: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "nonce_hex": self.nonce_hex,
            "action_digest_hex": self.action_digest_hex,
            "provided_hmac_hex": self.provided_hmac_hex,
        }


@dataclass
class ApproveResponse:
    state: SolaceSessionState
    plan_id: str
    action_digest_hex: str
    bounded_gui_ops: list[dict[str, Any]] = field(default_factory=list)
    desktop_exec_ops: list[DesktopExecOp] = field(default_factory=list)
    overlay_ops: list[OverlayOp] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ApproveResponse":
        raw_bounded, raw_exec, raw_overlay = data.get("bounded_gui_ops"), data.get("desktop_exec_ops"), data.get("overlay_ops")
        return cls(
            state=SolaceSessionState.from_str(_safe_str(data.get("state"), "Error")),
            plan_id=_safe_str(data.get("plan_id"), ""),
            action_digest_hex=_safe_str(data.get("action_digest_hex"), ""),
            bounded_gui_ops=list(raw_bounded) if isinstance(raw_bounded, list) else [],
            desktop_exec_ops=[DesktopExecOp.from_dict(x) for x in raw_exec if isinstance(x, dict)] if isinstance(raw_exec, list) else [],
            overlay_ops=[OverlayOp.from_dict(x) for x in raw_overlay if isinstance(x, dict)] if isinstance(raw_overlay, list) else [],
        )


@dataclass
class SolaceStatus:
    connected: bool
    state: SolaceSessionState = SolaceSessionState.IDLE
    mode: SolaceMode = SolaceMode.GUIDE_ONLY
    motion_profile: MotionProfile = MotionProfile.NATURAL
    effective_motion_profile: MotionProfile = MotionProfile.NATURAL
    human_yield_remaining_ms: int = 0
    model_id: str = DEFAULT_MODEL_ID
    backend_kind: str = "offline"
    vram_free_pct: float | None = None
    tokens_per_sec: float | None = None
    ready: bool = False
    kv_free_pct: float | None = None
    psi_10ms_pct: float | None = None
    decode_tok_s: float | None = None
    free_slots: int = 0
    queued_requests: int = 0
    generation_epoch: int = 0
    vlm_capable: bool = False
    solace_version: str = ""
    error: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SolaceStatus":
        mp_raw = _safe_str(data.get("motion_profile"), "natural")
        eff_raw = _safe_str(data.get("effective_motion_profile"), mp_raw)
        raw_tps = _safe_opt_float(data.get("tokens_per_sec"))
        raw_decode = _safe_opt_float(data.get("decode_tok_s"))
        return cls(
            connected=True,
            state=SolaceSessionState.from_str(_safe_str(data.get("state"), "Idle")),
            mode=SolaceMode.from_str(_safe_str(data.get("mode"), "GuideOnly")),
            motion_profile=MotionProfile.from_str(mp_raw),
            effective_motion_profile=MotionProfile.from_str(eff_raw),
            human_yield_remaining_ms=_safe_int(data.get("human_yield_remaining_ms"), 0),
            model_id=_safe_str(data.get("model_id"), DEFAULT_MODEL_ID),
            backend_kind=_safe_str(data.get("backend_kind"), "local"),
            vram_free_pct=_safe_opt_float(data.get("vram_free_pct")),
            tokens_per_sec=raw_tps if raw_tps is not None else raw_decode,
            ready=True if data.get("ready") is None else bool(data.get("ready")),
            kv_free_pct=_safe_opt_float(data.get("kv_free_pct")),
            psi_10ms_pct=_safe_opt_float(data.get("psi_10ms_pct")),
            decode_tok_s=raw_decode if raw_decode is not None else raw_tps,
            free_slots=_safe_int(data.get("free_slots"), 0),
            queued_requests=_safe_int(data.get("queued_requests"), 0),
            generation_epoch=_safe_int(data.get("generation_epoch"), 0),
            vlm_capable=bool(data.get("vlm_capable", False)),
            solace_version=_safe_str(data.get("solace_version"), ""),
        )
