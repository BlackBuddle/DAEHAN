# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""L4-Contract: Pure domain models, DHSENS02 ABI constants, coordinate union guards,
and DESIGN.md tokens for DAEHAN Solace v3.7 (0 OS/UI/HTTP/subprocess imports).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
import re
from typing import Any

from . import REDACTED_MASK

# Layer-1 Contract Limits (mirroring crates/daehan-contract/src/solace.rs)
SOLACE_VERSION: str = "3.7.0"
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
SOLACE_MAX_KEY_HOLD_MS: int = 5_000
SOLACE_COORD_MAX_PX: int = 16_384
SOLACE_APPROVAL_TTL_MS: int = 60_000
SOLACE_REDACTED_MASK: str = REDACTED_MASK
DEFAULT_MODEL_ID: str = "Qwen3.6-35B-A3B"

# DHSENS02 Multi-Slot Sensory Ring ABI (crates/daehan-slab/src/sensory_multi_ring.rs)
SENSORY_MULTI_MAGIC: bytes = b"DHSENS02"
SENSORY_MULTI_VERSION: int = 2
SENSORY_GLOBAL_HEADER_BYTES: int = 64
SENSORY_SLOT_DESC_BYTES: int = 128
SENSORY_SLOT_SCREEN: str = "screen"
SENSORY_SLOT_NAME_MAX_BYTES: int = 64
SENSORY_MULTI_MAX_SLOTS: int = 16
SENSORY_MAX_SLOT_PAYLOAD_BYTES: int = 16 * 1024 * 1024
SENSORY_OFF_VERSION: int = 8
SENSORY_OFF_SLOT_COUNT: int = 12
SENSORY_OFF_SLOT_PAYLOAD_CAP: int = 16
SENSORY_OFF_KILL_SWITCH: int = 20
SENSORY_OFF_GLOBAL_EPOCH: int = 24
SENSORY_SLOT_OFF_SEQ: int = 0
SENSORY_SLOT_OFF_WIDTH: int = 8
SENSORY_SLOT_OFF_HEIGHT: int = 12
SENSORY_SLOT_OFF_BYTE_LEN: int = 16
SENSORY_SLOT_OFF_CRC32C: int = 20
SENSORY_SLOT_OFF_TIMESTAMP_NS: int = 24
SENSORY_SLOT_OFF_NAME_LEN: int = 32
SENSORY_SLOT_OFF_FLAGS: int = 36
SENSORY_SLOT_OFF_NAME_BYTES: int = 64

FORBIDDEN_LINUX_KEYCODES: frozenset[int] = frozenset({99, 116, 142})
ALLOWED_MODIFIER_KEYCODES: frozenset[int] = frozenset({29, 97, 42, 54, 56, 100, 125, 126})
_ACTOR_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,24}$")

# Visual SSOT (DESIGN.md — Couture Ottchil & Optical Nacre; BG_0..BG_3 preserved for v3.6/v3.7 contract parity)
BG_0, BG_1, BG_2, BG_3 = "#0B0E11", "#10151B", "#151C24", "#1B2430"
COUTURE_BG_0, COUTURE_BG_1, COUTURE_BG_2, COUTURE_BG_3 = "#080B0E", "#10161D", "#17202A", "#1F2B38"
SPECULAR_RIM, SQUIRCLE_BG, SQUIRCLE_RIM = "rgba(239, 246, 244, 0.06)", "#141A21", "#2A3B45"
FG_1, FG_2 = "#EFF6F4", "#9BAAB8"
BORDER_HAIRLINE, BORDER_INTERACTIVE = "#253240", "#4A5D6E"
ACCENT_JADE, ACCENT_JADE_DEEP, ACCENT_FG, ACCENT_GOLD = "#4FD1BE", "#2FA89A", "#080B0E", "#D8C292"
STATUS_OK, STATUS_WARN, STATUS_ERR, STATUS_STALE = "#4FD1BE", "#E6BE6A", "#E26D67", "#7D8F9D"

NAJEON_COLORS: dict[str, str] = {
    "bg-0": BG_0, "bg-1": BG_1, "bg-2": BG_2, "bg-3": BG_3,
    "couture-bg-0": COUTURE_BG_0, "couture-bg-1": COUTURE_BG_1,
    "couture-bg-2": COUTURE_BG_2, "couture-bg-3": COUTURE_BG_3,
    "specular-rim": SPECULAR_RIM, "squircle-bg": SQUIRCLE_BG, "squircle-rim": SQUIRCLE_RIM,
    "fg-1": FG_1, "fg-2": FG_2, "border-hairline": BORDER_HAIRLINE, "border-interactive": BORDER_INTERACTIVE,
    "accent-jade": ACCENT_JADE, "accent-jade-deep": ACCENT_JADE_DEEP, "accent-fg": ACCENT_FG,
    "accent-gold": ACCENT_GOLD, "status-ok": STATUS_OK, "status-warn": STATUS_WARN,
    "status-err": STATUS_ERR, "status-stale": STATUS_STALE,
}


def truncate_utf8_bytes(text: str, max_bytes: int) -> str:
    limit = max(0, int(max_bytes))
    raw = text.encode("utf-8")
    return text if len(raw) <= limit else raw[:limit].decode("utf-8", errors="ignore")


def _safe_str(val: Any, default: str = "") -> str:
    return default if val is None else str(val)


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return default if (isinstance(val, float) and not math.isfinite(val)) else int(val)
    except (TypeError, ValueError):
        return default


def _safe_opt_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return None if (isinstance(val, float) and not math.isfinite(val)) else int(val)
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
    raw = color_hex.lstrip("#")
    if len(raw) != 6:
        raise ValueError(f"Expected 6-digit hex color, got {color_hex!r}")
    return (int(raw[0:2], 16) / 255.0, int(raw[2:4], 16) / 255.0, int(raw[4:6], 16) / 255.0)


class SolaceMode(str, Enum):
    GUIDE_ONLY = "GuideOnly"
    CO_PILOT = "CoPilot"
    AUTONOMOUS = "Autonomous"

    @classmethod
    def from_str(cls, raw: str | None) -> "SolaceMode":
        if not raw:
            return cls.AUTONOMOUS
        norm = raw.strip().lower().replace("_", "").replace("-", "")
        if norm in ("guideonly", "guide", "readonly"):
            return cls.GUIDE_ONLY
        if norm in ("copilot", "approve", "approval"):
            return cls.CO_PILOT
        return cls.AUTONOMOUS

    def label_ko(self) -> str:
        return {SolaceMode.GUIDE_ONLY: "보기만 (안내)", SolaceMode.CO_PILOT: "승인 후 조작", SolaceMode.AUTONOMOUS: "자율 주행 (Drive)"}[self]

    def hud_tag(self) -> str:
        return {SolaceMode.GUIDE_ONLY: "GUIDE", SolaceMode.CO_PILOT: "CO-PILOT", SolaceMode.AUTONOMOUS: "DRIVE"}[self]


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
        return {
            "readonly": cls.READ_ONLY, "lowgui": cls.LOW_GUI,
            "sensitiverequiresapproval": cls.SENSITIVE_REQUIRES_APPROVAL,
            "sensitive": cls.SENSITIVE_REQUIRES_APPROVAL, "blocked": cls.BLOCKED,
        }.get(norm, cls.BLOCKED)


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
        return {
            "idle": cls.IDLE, "planning": cls.PLANNING, "guiding": cls.GUIDING,
            "awaitingapproval": cls.AWAITING_APPROVAL, "executing": cls.EXECUTING,
            "preempted": cls.PREEMPTED, "estop": cls.E_STOP, "error": cls.ERROR,
        }.get(norm, cls.IDLE)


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
    PASSWORD_HANDOFF = "PasswordHandoff"
    E_STOP = "EStop"


class DisplayServerKind(str, Enum):
    WAYLAND = "Wayland"
    X11 = "X11"
    HEADLESS = "Headless"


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
        if not sim:
            raise RuntimeError("MonitorRect.reference_dual() is strictly quarantined to sim=True / test fixtures")
        return [
            cls(name="DP-4", x=0, y=0, width=1080, height=1920, is_primary=False),
            cls(name="HDMI-0", x=1080, y=0, width=1920, height=1080, is_primary=True),
        ]

    def contains_px(self, px: int, py: int) -> bool:
        return self.width > 0 and self.height > 0 and (self.x <= px < self.x + self.width) and (self.y <= py < self.y + self.height)

    def clamp_px(self, px: int, py: int) -> tuple[int, int]:
        return (max(self.x, min(self.x + max(0, self.width - 1), px)), max(self.y, min(self.y + max(0, self.height - 1), py)))

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "x": self.x, "y": self.y, "width": self.width, "height": self.height, "is_primary": self.is_primary}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MonitorRect":
        return cls(_safe_str(data.get("name"), "unknown"), _safe_int(data.get("x"), 0), _safe_int(data.get("y"), 0), max(0, _safe_int(data.get("width"), 0)), max(0, _safe_int(data.get("height"), 0)), bool(data.get("is_primary", False)))


def is_headless_monitors(monitors: list[MonitorRect]) -> bool:
    return not any(m.width > 0 and m.height > 0 for m in monitors)


def point_in_monitor_union(monitors: list[MonitorRect], x_px: int, y_px: int) -> bool:
    if is_headless_monitors(monitors) or x_px < 0 or x_px > SOLACE_COORD_MAX_PX or y_px < 0 or y_px > SOLACE_COORD_MAX_PX:
        return False
    return any(m.contains_px(x_px, y_px) for m in monitors)


def clamp_to_monitor_union(monitors: list[MonitorRect], x_px: int, y_px: int) -> tuple[int, int, int] | None:
    if not monitors or x_px < 0 or x_px > SOLACE_COORD_MAX_PX or y_px < 0 or y_px > SOLACE_COORD_MAX_PX:
        return None
    for idx, m in enumerate(monitors):
        if m.contains_px(x_px, y_px):
            return (x_px, y_px, idx)
    best: tuple[int, int, int, int] | None = None
    for idx, m in enumerate(monitors):
        if m.width <= 0 or m.height <= 0:
            continue
        cx, cy = m.clamp_px(x_px, y_px)
        d2 = (x_px - cx) ** 2 + (y_px - cy) ** 2
        if best is None or d2 < best[0]:
            best = (d2, cx, cy, idx)
    return None if best is None else (best[1], best[2], best[3])


def virtual_bounds(monitors: list[MonitorRect]) -> tuple[int, int, int, int]:
    valid = [m for m in monitors if m.width > 0 and m.height > 0]
    if not valid:
        return (0, 0, 1920, 1080)
    min_x, min_y = min(m.x for m in valid), min(m.y for m in valid)
    return (min_x, min_y, max(1, max(m.x + m.width for m in valid) - min_x), max(1, max(m.y + m.height for m in valid) - min_y))


def point_in_rect(rect: tuple[int, int, int, int] | list[int] | None, x_px: int, y_px: int) -> bool:
    if rect is None or len(rect) != 4:
        return False
    rx, ry, rw, rh = int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])
    return rw > 0 and rh > 0 and (rx <= x_px < rx + rw) and (ry <= y_px < ry + rh)


def validate_actor_id(actor_id: str | None) -> str:
    if actor_id is None:
        return "primary"
    if not isinstance(actor_id, str) or not _ACTOR_ID_RE.match(actor_id):
        raise ValueError(f"Invalid actor_id: {actor_id!r}")
    return actor_id


def is_valid_keycode(keycode: int) -> bool:
    return 1 <= keycode <= 248 and keycode not in FORBIDDEN_LINUX_KEYCODES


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
    dbus_path: str | None = None
    dbus_service: str | None = None

    def __post_init__(self) -> None:
        self.bounds = (int(self.bounds[0]), int(self.bounds[1]), int(self.bounds[2]), int(self.bounds[3]))
        if self.is_password:
            self.label = SOLACE_REDACTED_MASK

    def center_px(self) -> tuple[int, int]:
        x, y, w, h = self.bounds
        return (x + w // 2, y + h // 2)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "mark_id": self.mark_id, "app_name": self.app_name, "role": self.role,
            "label": SOLACE_REDACTED_MASK if self.is_password else self.label,
            "bounds": list(self.bounds), "focused": self.focused, "enabled": self.enabled,
            "is_password": self.is_password, "tainted": self.tainted,
        }
        if self.dbus_path:
            out["dbus_path"] = self.dbus_path
        if self.dbus_service:
            out["dbus_service"] = self.dbus_service
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ElementRef":
        rb = data.get("bounds")
        bounds = (_safe_int(rb[0]), _safe_int(rb[1]), _safe_int(rb[2]), _safe_int(rb[3])) if isinstance(rb, (list, tuple)) and len(rb) >= 4 else (0, 0, 0, 0)
        is_pw = bool(data.get("is_password", False))
        return cls(
            mark_id=_safe_int(data.get("mark_id"), 0), app_name=_safe_str(data.get("app_name"), ""),
            role=_safe_str(data.get("role"), ""), label=SOLACE_REDACTED_MASK if is_pw else _safe_str(data.get("label"), ""),
            bounds=bounds, focused=bool(data.get("focused", False)),
            enabled=True if data.get("enabled") is None else bool(data.get("enabled")),
            is_password=is_pw, tainted=bool(data.get("tainted", False)),
            dbus_path=str(data["dbus_path"]) if isinstance(data.get("dbus_path"), str) else None,
            dbus_service=str(data["dbus_service"]) if isinstance(data.get("dbus_service"), str) else None,
        )


@dataclass
class OverlayOp:
    op: str
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = dict(self.payload)
        out["op"] = self.op
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OverlayOp":
        norm = str(data.get("op") or data.get("type") or "clear_all").strip()
        op_map = {
            "ClearAll": "clear_all", "clear_all": "clear_all", "ShowMarks": "show_marks", "show_marks": "show_marks",
            "Spotlight": "spotlight", "spotlight": "spotlight", "Arrow": "arrow", "arrow": "arrow",
            "CursorEvent": "cursor_event", "cursor_event": "cursor_event",
        }
        return cls(op=op_map.get(norm, norm.lower()), payload={k: v for k, v in data.items() if k not in ("op", "type")})


_EXEC_OP_CANONICAL: dict[str, str] = {
    "pointer_move": "PointerMove", "pointermove": "PointerMove",
    "button_click": "ButtonClick", "buttonclick": "ButtonClick",
    "click": "Click", "drag": "Drag", "key_tap": "KeyTap", "keytap": "KeyTap",
    "key_combo": "KeyCombo", "keycombo": "KeyCombo", "key_hold": "KeyHold", "keyhold": "KeyHold",
    "type_text": "TypeText", "typetext": "TypeText", "scroll": "Scroll",
    "release_all": "ReleaseAll", "releaseall": "ReleaseAll",
    "semantic_atspi": "SemanticAtspi", "semanticatspi": "SemanticAtspi",
    "path_stroke": "PathStroke", "pathstroke": "PathStroke",
    "window_manage": "WindowManage", "windowmanage": "WindowManage",
    "password_handoff": "PasswordHandoff", "passwordhandoff": "PasswordHandoff",
}


@dataclass(frozen=True)
class SemanticAtspiOp:
    action: str
    mark_id: int | None = None
    dbus_service: str = ""
    dbus_path: str = ""
    text_utf8: str = ""
    value: float | None = None
    fallback_x_px: int | None = None
    fallback_y_px: int | None = None


@dataclass(frozen=True)
class PathStrokeOp:
    points: tuple[tuple[int, int], ...]
    button: int = 1
    spacing_px: int = 8


@dataclass(frozen=True)
class KeyHoldOp:
    keycode: int
    duration_ms: int


@dataclass(frozen=True)
class WindowManageOp:
    action: str
    title_pattern: str = ""
    x_px: int | None = None
    y_px: int | None = None


@dataclass(frozen=True)
class PasswordHandoffOp:
    reason_ko: str = "비밀번호 입력이 필요합니다. 직접 입력 후 '계속'을 눌러 주십시오."
    field_label: str = SOLACE_REDACTED_MASK


@dataclass
class DesktopExecOp:
    op: str
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = dict(self.params)
        out["op"] = self.op
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DesktopExecOp":
        if "Spinal" in data and isinstance(data["Spinal"], dict):
            return cls.from_dict(data["Spinal"])
        raw_op = str(data.get("op") or data.get("kind") or "ReleaseAll").strip()
        return cls(op=_EXEC_OP_CANONICAL.get(raw_op.lower(), raw_op), params={k: v for k, v in data.items() if k not in ("op", "kind")})


@dataclass
class ApprovalChallenge:
    session_id: str
    nonce_hex: str
    action_digest_hex: str
    expires_unix_ms: int
    spoken_challenge_code: int | None = None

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
    decision_tier: str | None = None
    goal_hijack_flagged: bool = False
    password_handoff_required: bool = False
    spoken_challenge_code: int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ActionPlan":
        ri, ro, rb, re_ops = data.get("intents"), data.get("overlay_ops"), data.get("bounded_gui_ops"), data.get("desktop_exec_ops")
        return cls(
            plan_id=_safe_str(data.get("plan_id"), ""), session_id=_safe_str(data.get("session_id"), ""),
            mode=SolaceMode.from_str(_safe_str(data.get("mode"), "Autonomous")),
            motion_profile=MotionProfile.from_str(_safe_str(data.get("motion_profile"), "natural")),
            risk_tier=SolaceRiskTier.from_str(_safe_str(data.get("risk_tier"), "")),
            requires_approval=bool(data.get("requires_approval", False)),
            tainted_context=bool(data.get("tainted_context", False)),
            assistant_message_ko=_safe_str(data.get("assistant_message_ko"), ""),
            intents=list(ri) if isinstance(ri, list) else [],
            overlay_ops=[OverlayOp.from_dict(x) for x in ro if isinstance(x, dict)] if isinstance(ro, list) else [],
            bounded_gui_ops=list(rb) if isinstance(rb, list) else [],
            desktop_exec_ops=[DesktopExecOp.from_dict(x) for x in re_ops if isinstance(x, dict)] if isinstance(re_ops, list) else [],
            plan_sha256_hex=_safe_str(data.get("plan_sha256_hex") or data.get("action_digest_hex"), ""),
            decision_tier=str(data["decision_tier"]) if isinstance(data.get("decision_tier"), str) else None,
            goal_hijack_flagged=bool(data.get("goal_hijack_flagged", False)),
            password_handoff_required=bool(data.get("password_handoff_required", False)),
            spoken_challenge_code=_safe_opt_int(data.get("spoken_challenge_code")),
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
    cursor_pos_px: tuple[int, int] | None = None
    screen_luma_hash: str | None = None
    previous_goal: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "session_id": self.session_id, "goal": truncate_utf8_bytes(self.goal, SOLACE_MAX_GOAL_BYTES),
            "mode": self.mode.value, "motion_profile": self.motion_profile.wire_rust_name(),
            "monitors": [m.to_dict() for m in self.monitors[:SOLACE_MAX_MONITORS]],
            "elements": [e.to_dict() for e in self.elements[:SOLACE_MAX_ELEMENTS]],
        }
        if self.solace_window_bounds is not None:
            payload["solace_window_bounds"] = list(self.solace_window_bounds)
        if self.screen_image is not None:
            payload["screen_image"] = self.screen_image
        if self.screen_monitor is not None:
            payload["screen_monitor"] = int(self.screen_monitor)
        if self.cursor_pos_px is not None:
            payload["cursor_pos_px"] = [int(self.cursor_pos_px[0]), int(self.cursor_pos_px[1])]
        if self.screen_luma_hash is not None:
            payload["screen_luma_hash"] = self.screen_luma_hash
        if self.previous_goal is not None:
            payload["previous_goal"] = truncate_utf8_bytes(self.previous_goal, SOLACE_MAX_GOAL_BYTES)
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
    decision_tier: str | None = None
    goal_hijack_flagged: bool = False
    password_handoff_required: bool = False
    spoken_challenge_code: int | None = None

    def approval_challenge(self) -> ApprovalChallenge | None:
        if self.state is SolaceSessionState.AWAITING_APPROVAL and self.approval_nonce_hex and self.action_digest_hex and self.approval_expires_unix_ms is not None:
            code = self.spoken_challenge_code if self.spoken_challenge_code is not None else self.plan.spoken_challenge_code
            return ApprovalChallenge(self.approval_session_id or self.plan.session_id, self.approval_nonce_hex, self.action_digest_hex, int(self.approval_expires_unix_ms), spoken_challenge_code=code)
        return None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PlanResponse":
        plan = ActionPlan.from_dict(data["plan"] if isinstance(data.get("plan"), dict) else data)
        decode_tps = _safe_opt_float(data.get("decode_tok_s"))
        tps = _safe_float(data.get("tokens_per_sec"), decode_tps if decode_tps is not None else 0.0)
        code = _safe_opt_int(data.get("spoken_challenge_code"))
        return cls(
            state=SolaceSessionState.from_str(_safe_str(data.get("state"), "Idle")), plan=plan,
            approval_nonce_hex=data["approval_nonce_hex"] if isinstance(data.get("approval_nonce_hex"), str) else None,
            approval_session_id=data["approval_session_id"] if isinstance(data.get("approval_session_id"), str) else None,
            action_digest_hex=data["action_digest_hex"] if isinstance(data.get("action_digest_hex"), str) else None,
            approval_expires_unix_ms=_safe_opt_int(data.get("approval_expires_unix_ms")),
            model_id=_safe_str(data.get("model_id"), ""), elapsed_ms=_safe_float(data.get("elapsed_ms"), 0.0),
            tokens_per_sec=tps, reasoning_summary=_safe_str(data.get("reasoning_summary"), ""),
            ttft_ms=_safe_opt_float(data.get("ttft_ms")), decode_tok_s=decode_tps, vlm_used=bool(data.get("vlm_used", False)),
            decision_tier=str(data["decision_tier"]) if isinstance(data.get("decision_tier"), str) else plan.decision_tier,
            goal_hijack_flagged=bool(data.get("goal_hijack_flagged", plan.goal_hijack_flagged)),
            password_handoff_required=bool(data.get("password_handoff_required", plan.password_handoff_required)),
            spoken_challenge_code=code if code is not None else plan.spoken_challenge_code,
        )


@dataclass
class ApproveRequest:
    session_id: str
    nonce_hex: str
    action_digest_hex: str
    provided_hmac_hex: str
    spoken_code: int | None = None
    spoken_transcript: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"session_id": self.session_id, "nonce_hex": self.nonce_hex, "action_digest_hex": self.action_digest_hex, "provided_hmac_hex": self.provided_hmac_hex}
        if self.spoken_code is not None:
            out["spoken_code"] = int(self.spoken_code)
        if self.spoken_transcript is not None:
            out["spoken_transcript"] = self.spoken_transcript
        return out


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
        rb, re_ops, ro = data.get("bounded_gui_ops"), data.get("desktop_exec_ops"), data.get("overlay_ops")
        return cls(
            state=SolaceSessionState.from_str(_safe_str(data.get("state"), "Error")),
            plan_id=_safe_str(data.get("plan_id"), ""), action_digest_hex=_safe_str(data.get("action_digest_hex"), ""),
            bounded_gui_ops=list(rb) if isinstance(rb, list) else [],
            desktop_exec_ops=[DesktopExecOp.from_dict(x) for x in re_ops if isinstance(x, dict)] if isinstance(re_ops, list) else [],
            overlay_ops=[OverlayOp.from_dict(x) for x in ro if isinstance(x, dict)] if isinstance(ro, list) else [],
        )


@dataclass
class PrewarmResult:
    ok: bool
    cache_hit: bool = False
    screen_luma_hash: str = ""
    elapsed_ms: float = 0.0
    reason: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PrewarmResult":
        return cls(bool(data.get("ok", True)), bool(data.get("cache_hit", False)), _safe_str(data.get("screen_luma_hash"), ""), _safe_float(data.get("elapsed_ms"), 0.0), _safe_str(data.get("reason"), ""))


@dataclass(frozen=True)
class OutcomeVerdict:
    verdict: str
    screen_changed: bool
    atspi_changed: bool
    luma_mean_diff: float = 0.0
    luma_changed_frac: float = 0.0
    detail_ko: str = ""


@dataclass
class SolaceStatus:
    connected: bool
    state: SolaceSessionState = SolaceSessionState.IDLE
    mode: SolaceMode = SolaceMode.AUTONOMOUS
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
    solace_version: str = SOLACE_VERSION
    error: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SolaceStatus":
        mp_raw = _safe_str(data.get("motion_profile"), "natural")
        eff_raw = _safe_str(data.get("effective_motion_profile"), mp_raw)
        raw_tps, raw_decode = _safe_opt_float(data.get("tokens_per_sec")), _safe_opt_float(data.get("decode_tok_s"))
        return cls(
            connected=True, state=SolaceSessionState.from_str(_safe_str(data.get("state"), "Idle")),
            mode=SolaceMode.from_str(_safe_str(data.get("mode"), "Autonomous")),
            motion_profile=MotionProfile.from_str(mp_raw), effective_motion_profile=MotionProfile.from_str(eff_raw),
            human_yield_remaining_ms=_safe_int(data.get("human_yield_remaining_ms"), 0),
            model_id=_safe_str(data.get("model_id"), DEFAULT_MODEL_ID), backend_kind=_safe_str(data.get("backend_kind"), "local"),
            vram_free_pct=_safe_opt_float(data.get("vram_free_pct")), tokens_per_sec=raw_tps if raw_tps is not None else raw_decode,
            ready=True if data.get("ready") is None else bool(data.get("ready")),
            kv_free_pct=_safe_opt_float(data.get("kv_free_pct")), psi_10ms_pct=_safe_opt_float(data.get("psi_10ms_pct")),
            decode_tok_s=raw_decode if raw_decode is not None else raw_tps, free_slots=_safe_int(data.get("free_slots"), 0),
            queued_requests=_safe_int(data.get("queued_requests"), 0), generation_epoch=_safe_int(data.get("generation_epoch"), 0),
            vlm_capable=bool(data.get("vlm_capable", False)), solace_version=_safe_str(data.get("solace_version"), SOLACE_VERSION),
        )
