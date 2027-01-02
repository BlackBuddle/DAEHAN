# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Stdlib loopback-only HTTP client for DAEHAN v4.2 `/v1/os/*` Control Bus & Settings.

Hard invariants:
- Stdlib-only HTTP (`urllib.request`, bypassing `HTTP_PROXY`/`HTTPS_PROXY`).
- Loopback-only (`127.0.0.1`, `::1`, `localhost`) URL enforcement.
- Short bounded timeout & bounded response reads; NEVER raises on connection refused,
  timeout, HTTP error status, or malformed JSON (returns honest `connected=False`/`ok=False`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import http.client
import json
import math
from typing import Any
from urllib import error as urlerror
from urllib import parse as urlparse
from urllib import request as urlrequest

from . import DEFAULT_BRIDGE_URL, __version__
from .client import validate_loopback_url

MIN_RESERVE_PCT: float = 12.0
MAX_RESERVE_PCT: float = 80.0
DEFAULT_RESERVE_PCT: float = 12.0
MIN_IDLE_TIMEOUT_SECS: int = 5
MAX_IDLE_TIMEOUT_SECS: int = 86_400
DEFAULT_IDLE_TIMEOUT_SECS: int = 180
MAX_PARALLEL_WORKSPACES: int = 8
MIN_FONT_SCALE_PCT: int = 100
MAX_FONT_SCALE_PCT: int = 150
DEFAULT_FONT_SCALE_PCT: int = 100
MAX_SLEEP_EXCLUDED_APPS: int = 32
MAX_SLEEP_EXCLUDED_APP_LEN: int = 64
VALID_GUARD_MODES: tuple[str, ...] = ("off", "audit", "enforce")
VALID_WORKSPACE_BACKENDS: tuple[str, ...] = ("piped_interactive", "pty", "headless_wayland")
VALID_FS_FILTERS: tuple[str, ...] = ("all", "dir", "model")
VALID_KV_QUANT_MODES: tuple[str, ...] = ("rht_int8", "f32")
VALID_THEME_ORIENTATIONS: tuple[str, ...] = ("landscape", "portrait")
VALID_LANGUAGES: tuple[str, ...] = ("ko", "en")

DEFAULT_OS_CONTROL_URL: str = DEFAULT_BRIDGE_URL
DEFAULT_OS_CONTROL_TIMEOUT_S: float = 2.0
MAX_OS_RESPONSE_BYTES: int = 2 * 1024 * 1024
MAX_OS_ERROR_BYTES: int = 8 * 1024


@dataclass(frozen=True)
class OsControlResponse:
    """Honest, non-throwing response envelope for `/v1/os/*` control bus calls."""

    ok: bool
    connected: bool
    status: int
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    error_code: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "connected": self.connected,
            "status": self.status,
            "data": dict(self.data),
            "error": self.error,
            "error_code": self.error_code,
        }


def _client_error(code: str, message: str, status: int = 422) -> OsControlResponse:
    return OsControlResponse(ok=False, connected=False, status=status, data={}, error=message, error_code=code)


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


@dataclass
class OsSettings:
    """Typed DAEHAN OS settings contract matching `daehan-contract::OsSettings`."""

    reserve_pct: float = DEFAULT_RESERVE_PCT
    idle_timeout_secs: int = DEFAULT_IDLE_TIMEOUT_SECS
    lease_pinned: bool = False
    power_deepsleep_sec: int = 600
    guard_mode: str = "audit"
    max_parallel_workspaces: int = MAX_PARALLEL_WORKSPACES
    seat0_human_preempt: bool = True
    fovea_diff_threshold: int = 12
    fovea_max_tiles: int = 48
    auto_sleep_enabled: bool = True
    sleep_tbw_cap_gb: int = 16
    kv_quant_mode: str = "rht_int8"
    theme_orientation: str = "landscape"
    language: str = "ko"
    font_scale_pct: int = DEFAULT_FONT_SCALE_PCT
    high_contrast: bool = False
    reduce_motion: bool = False
    screen_reader_hints: bool = True
    keyboard_hints: bool = True
    ubuntu_a11y_sync: bool = True
    sleep_excluded_apps: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "OsSettings":
        """Parse settings dict backward-compatibly, applying canonical defaults for omitted fields."""
        src = raw if isinstance(raw, dict) else {}
        nf = lambda k, d: float(src[k]) if not isinstance(src.get(k), bool) and isinstance(src.get(k), (int, float)) and math.isfinite(float(src[k])) else d
        ni = lambda k, d: int(src[k]) if not isinstance(src.get(k), bool) and isinstance(src.get(k), int) else d
        nb = lambda k, d: bool(src[k]) if isinstance(src.get(k), bool) else d
        ns = lambda k, d: src[k].strip() if isinstance(src.get(k), str) and src[k].strip() else d
        raw_apps = src.get("sleep_excluded_apps")
        excluded = [item.strip() for item in raw_apps if isinstance(item, str) and item.strip()] if isinstance(raw_apps, list) else []
        return cls(
            reserve_pct=nf("reserve_pct", DEFAULT_RESERVE_PCT), idle_timeout_secs=ni("idle_timeout_secs", DEFAULT_IDLE_TIMEOUT_SECS),
            lease_pinned=nb("lease_pinned", False), power_deepsleep_sec=ni("power_deepsleep_sec", 600),
            guard_mode=ns("guard_mode", "audit").lower(), max_parallel_workspaces=ni("max_parallel_workspaces", MAX_PARALLEL_WORKSPACES),
            seat0_human_preempt=nb("seat0_human_preempt", True), fovea_diff_threshold=ni("fovea_diff_threshold", 12),
            fovea_max_tiles=ni("fovea_max_tiles", 48), auto_sleep_enabled=nb("auto_sleep_enabled", True),
            sleep_tbw_cap_gb=ni("sleep_tbw_cap_gb", 16), kv_quant_mode=ns("kv_quant_mode", "rht_int8"),
            theme_orientation=ns("theme_orientation", "landscape"), language=ns("language", "ko"),
            font_scale_pct=ni("font_scale_pct", DEFAULT_FONT_SCALE_PCT), high_contrast=nb("high_contrast", False),
            reduce_motion=nb("reduce_motion", False), screen_reader_hints=nb("screen_reader_hints", True),
            keyboard_hints=nb("keyboard_hints", True), ubuntu_a11y_sync=nb("ubuntu_a11y_sync", True),
            sleep_excluded_apps=excluded,
        )

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["reserve_pct"] = float(self.reserve_pct)
        return out

    def a11y_patch(self) -> dict[str, Any]:
        return {
            "font_scale_pct": int(self.font_scale_pct), "high_contrast": bool(self.high_contrast),
            "reduce_motion": bool(self.reduce_motion), "screen_reader_hints": bool(self.screen_reader_hints),
            "keyboard_hints": bool(self.keyboard_hints), "ubuntu_a11y_sync": bool(self.ubuntu_a11y_sync),
            "sleep_excluded_apps": list(self.sleep_excluded_apps),
        }

    def validate(self) -> tuple[bool, str | None]:
        ok, err = validate_idle_dial_bounds(self.reserve_pct, self.idle_timeout_secs)
        if not ok:
            return (False, err)
        if not self.seat0_human_preempt:
            return (False, "seat0_human_preempt invariant must remain true")
        if self.guard_mode not in VALID_GUARD_MODES:
            return (False, f"guard_mode={self.guard_mode!r} invalid (expected off|audit|enforce)")
        if isinstance(self.font_scale_pct, bool) or not isinstance(self.font_scale_pct, int):
            return (False, "font_scale_pct must be an integer in 100..=150")
        if not (MIN_FONT_SCALE_PCT <= self.font_scale_pct <= MAX_FONT_SCALE_PCT):
            return (False, f"font_scale_pct={self.font_scale_pct} out of bounds (100..=150)")
        if self.kv_quant_mode not in VALID_KV_QUANT_MODES:
            return (False, f"kv_quant_mode={self.kv_quant_mode!r} invalid")
        if self.theme_orientation not in VALID_THEME_ORIENTATIONS:
            return (False, f"theme_orientation={self.theme_orientation!r} invalid")
        if self.language not in VALID_LANGUAGES:
            return (False, f"language={self.language!r} invalid")
        if not isinstance(self.sleep_excluded_apps, list) or len(self.sleep_excluded_apps) > MAX_SLEEP_EXCLUDED_APPS:
            return (False, f"sleep_excluded_apps must be a list of <= {MAX_SLEEP_EXCLUDED_APPS} entries")
        for app in self.sleep_excluded_apps:
            if not isinstance(app, str) or not app.strip() or len(app) > MAX_SLEEP_EXCLUDED_APP_LEN or _has_control_chars(app):
                return (False, f"invalid sleep_excluded_apps entry: {app!r}")
        return (True, None)


def validate_idle_dial_bounds(
    reserve_pct: float,
    idle_timeout_secs: int | None = None,
) -> tuple[bool, str | None]:
    """Validate coupled idle dial bounds matching `daehan-core::idle_budget` (`12..=80%`, `5..=86400s`)."""
    if isinstance(reserve_pct, bool) or not isinstance(reserve_pct, (int, float)):
        return (False, "reserve_pct must be a finite number in 12.0..=80.0")
    rp = float(reserve_pct)
    if not math.isfinite(rp) or rp < MIN_RESERVE_PCT or rp > MAX_RESERVE_PCT:
        return (
            False,
            f"reserve_pct={reserve_pct!r} out of bounds ({MIN_RESERVE_PCT:.1f}..={MAX_RESERVE_PCT:.1f})",
        )
    if idle_timeout_secs is not None:
        if isinstance(idle_timeout_secs, bool) or not isinstance(idle_timeout_secs, int):
            return (False, "idle_timeout_secs must be an integer in 5..=86400")
        if idle_timeout_secs < MIN_IDLE_TIMEOUT_SECS or idle_timeout_secs > MAX_IDLE_TIMEOUT_SECS:
            return (
                False,
                f"idle_timeout_secs={idle_timeout_secs} out of bounds "
                f"({MIN_IDLE_TIMEOUT_SECS}..={MAX_IDLE_TIMEOUT_SECS})",
            )
    return (True, None)


def console_ui_url(base_url: str = DEFAULT_OS_CONTROL_URL) -> str:
    """Return canonical loopback OS Control Console URL (e.g. `http://127.0.0.1:8080/ui`)."""
    return f"{validate_loopback_url(base_url)}/ui"


def console_models_url(base_url: str = DEFAULT_OS_CONTROL_URL) -> str:
    """Return canonical loopback Model Hub URL (e.g. `http://127.0.0.1:8080/ui#models`)."""
    return f"{console_ui_url(base_url)}#models"


def _extract_error_info(parsed: dict[str, Any], raw_body: str, status: int) -> tuple[str | None, str]:
    err_obj = parsed.get("error")
    if isinstance(err_obj, dict):
        code = str(err_obj.get("code") or "").strip() or None
        msg = str(err_obj.get("message") or "").strip()
        if code and msg:
            return (code, f"{code}: {msg}")
        return (code, msg or code or f"HTTP {status}")
    if isinstance(err_obj, str) and err_obj.strip():
        txt = err_obj.strip()
        return (txt, txt)
    snippet = raw_body.strip()[:240]
    return (None, snippet or f"HTTP {status}")


def _normalize_bearer_token(token: str | None) -> str | None:
    if token is None:
        return None
    cleaned = str(token).strip()
    if not cleaned:
        return None
    if "\r" in cleaned or "\n" in cleaned:
        raise ValueError("Bearer token must not contain CR/LF characters")
    if cleaned.lower().startswith("bearer "):
        cleaned = cleaned[7:].strip()
    return cleaned or None


class OsControlClient:
    """Non-throwing stdlib loopback HTTP client for DAEHAN v4.2 `/v1/os/*` endpoints."""

    def __init__(
        self,
        base_url: str = DEFAULT_OS_CONTROL_URL,
        timeout_s: float = DEFAULT_OS_CONTROL_TIMEOUT_S,
        bearer_token: str | None = None,
    ) -> None:
        self._base_url = validate_loopback_url(base_url)
        self._timeout_s = max(0.1, min(30.0, float(timeout_s)))
        self._bearer_token: str | None = _normalize_bearer_token(bearer_token)
        self._opener = urlrequest.build_opener(urlrequest.ProxyHandler({}))

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def timeout_s(self) -> float:
        return self._timeout_s

    @property
    def has_bearer_token(self) -> bool:
        return self._bearer_token is not None

    def set_base_url(self, url: str) -> None:
        self._base_url = validate_loopback_url(url)

    def set_bearer_token(self, token: str | None) -> None:
        self._bearer_token = _normalize_bearer_token(token)

    def console_url(self) -> str:
        return console_ui_url(self._base_url)

    def models_hub_url(self) -> str:
        return console_models_url(self._base_url)

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> OsControlResponse:
        url = f"{self._base_url}{path}"
        eff_timeout = self._timeout_s if timeout_s is None else max(0.1, min(30.0, float(timeout_s)))
        data: bytes | None = None
        if payload is not None:
            try:
                data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            except (TypeError, ValueError) as exc:
                return _client_error("invalid_payload", f"Invalid JSON payload for {path}: {exc}")
        headers = {"Accept": "application/json", "X-Solace-Version": __version__}
        if self._bearer_token is not None:
            headers["Authorization"] = f"Bearer {self._bearer_token}"
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urlrequest.Request(url, data=data, headers=headers, method=method)
        try:
            with self._opener.open(req, timeout=eff_timeout) as resp:
                status_code = int(getattr(resp, "status", 200))
                raw = resp.read(MAX_OS_RESPONSE_BYTES + 1)
                if len(raw) > MAX_OS_RESPONSE_BYTES:
                    return OsControlResponse(False, True, status_code, {}, f"Response on {path} exceeded {MAX_OS_RESPONSE_BYTES} bytes", "response_too_large")
                body = raw.decode("utf-8", errors="replace").strip()
                if not body:
                    return OsControlResponse(ok=(200 <= status_code < 300), connected=True, status=status_code, data={})
                try:
                    parsed = json.loads(body)
                except json.JSONDecodeError as exc:
                    return OsControlResponse(False, True, status_code, {}, f"Invalid JSON response on {path}: {exc}", "invalid_json")
                if not isinstance(parsed, dict):
                    return OsControlResponse(False, True, status_code, {}, f"Expected JSON object on {path}, got {type(parsed).__name__}", "invalid_json_type")
                return OsControlResponse(ok=(200 <= status_code < 300), connected=True, status=status_code, data=parsed, error=None)
        except urlerror.HTTPError as exc:
            err_body = ""
            try:
                raw_err = exc.read(MAX_OS_ERROR_BYTES)
                if isinstance(raw_err, (bytes, bytearray)):
                    err_body = raw_err.decode("utf-8", errors="replace")
            except Exception:
                err_body = ""
            finally:
                try:
                    exc.close()
                except Exception:
                    pass
            parsed_err: dict[str, Any] = {}
            if err_body.strip():
                try:
                    cand = json.loads(err_body)
                    if isinstance(cand, dict):
                        parsed_err = cand
                except json.JSONDecodeError:
                    parsed_err = {}
            code, msg = _extract_error_info(parsed_err, err_body, int(exc.code))
            return OsControlResponse(False, True, int(exc.code), parsed_err, msg, code)
        except (urlerror.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
            return OsControlResponse(False, False, 0, {}, f"OS control bus unreachable ({url}): {exc}", "unreachable")

    # --- Settings (`/v1/os/settings`, `/v1/os/settings/reset`) ---

    def get_settings(self) -> OsControlResponse:
        return self._request("GET", "/v1/os/settings")

    def update_settings(self, patch: dict[str, Any]) -> OsControlResponse:
        if not isinstance(patch, dict):
            return _client_error("invalid_patch", "Settings patch must be a JSON object")
        return self._request("POST", "/v1/os/settings", payload=patch)

    patch_settings = update_settings

    def reset_settings(self) -> OsControlResponse:
        return self._request("POST", "/v1/os/settings/reset", payload={})

    # --- Coupled Arbiter & Idle Reserve Dial (`/v1/os/arbiter`) ---

    def get_arbiter(self) -> OsControlResponse:
        return self._request("GET", "/v1/os/arbiter")

    def set_idle_dial(
        self,
        reserve_pct: float,
        idle_timeout_secs: int | None = None,
    ) -> OsControlResponse:
        valid, err = validate_idle_dial_bounds(reserve_pct, idle_timeout_secs)
        if not valid:
            return _client_error("invalid_idle_dial", err or "invalid idle dial bounds")
        body: dict[str, Any] = {"reserve_pct": float(reserve_pct)}
        if idle_timeout_secs is not None:
            body["idle_timeout_secs"] = int(idle_timeout_secs)
        return self._request("POST", "/v1/os/arbiter", payload=body)

    # --- Guard Harness (`/v1/os/guard`) ---

    def get_guard(self) -> OsControlResponse:
        return self._request("GET", "/v1/os/guard")

    def set_guard_mode(self, mode: str, *, drain: bool = False) -> OsControlResponse:
        norm = str(mode or "").strip().lower()
        if norm not in VALID_GUARD_MODES:
            return _client_error("invalid_guard_mode", f"Invalid guard mode {mode!r} (expected off|audit|enforce)")
        payload: dict[str, Any] = {"mode": norm}
        if drain:
            payload["drain"] = True
        return self._request("POST", "/v1/os/guard", payload=payload)

    # --- Parallel Workspaces & Concurrent Input (`/v1/os/workspaces`, `/v1/os/input/parallel`) ---

    def list_workspaces(self) -> OsControlResponse:
        return self._request("GET", "/v1/os/workspaces")

    def create_workspace(
        self,
        label: str,
        *,
        ws_id: int | None = None,
        program: str = "/bin/cat",
        backend: str = "piped_interactive",
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        wayland_display: str | None = None,
    ) -> OsControlResponse:
        clean_label = str(label or "").strip()
        if not clean_label:
            return _client_error("invalid_label", "Workspace label must be non-empty")
        norm_backend = str(backend or "piped_interactive").strip().lower()
        if norm_backend not in VALID_WORKSPACE_BACKENDS:
            return _client_error("invalid_backend", f"Invalid workspace backend {backend!r}")
        chosen_id = ws_id
        if chosen_id is None:
            probe = self.list_workspaces()
            if not probe.connected:
                return probe
            used_ids = {
                int(item["id"])
                for item in (probe.data.get("workspaces") or [])
                if isinstance(item, dict) and isinstance(item.get("id"), int)
            }
            chosen_id = next((c for c in range(1, MAX_PARALLEL_WORKSPACES + 1) if c not in used_ids), None)
            if chosen_id is None:
                return OsControlResponse(
                    ok=False, connected=True, status=422, data={},
                    error=f"All {MAX_PARALLEL_WORKSPACES} parallel workspace slots (WS1..WS8) are occupied",
                    error_code="workspace_limit_reached",
                )
        if isinstance(chosen_id, bool) or not isinstance(chosen_id, int) or not (1 <= chosen_id <= MAX_PARALLEL_WORKSPACES):
            return _client_error("invalid_workspace_id", f"Workspace id must be 1..={MAX_PARALLEL_WORKSPACES}, got {chosen_id!r}")
        payload: dict[str, Any] = {
            "id": int(chosen_id),
            "label": clean_label,
            "program": str(program or "/bin/cat").strip() or "/bin/cat",
            "backend": norm_backend,
        }
        if args:
            payload["args"] = [str(a) for a in args]
        if env:
            payload["env"] = {str(k): str(v) for k, v in env.items()}
        if wayland_display:
            payload["wayland_display"] = str(wayland_display)
        return self._request("POST", "/v1/os/workspaces", payload=payload)

    def close_workspace(self, ws_id: int) -> OsControlResponse:
        if isinstance(ws_id, bool) or not isinstance(ws_id, int) or not (1 <= ws_id <= MAX_PARALLEL_WORKSPACES):
            return _client_error("invalid_workspace_id", f"Workspace id must be 1..={MAX_PARALLEL_WORKSPACES}, got {ws_id!r}")
        return self._request("DELETE", f"/v1/os/workspaces?id={int(ws_id)}")

    def send_parallel_input(
        self,
        ops: list[dict[str, Any]],
        *,
        seat0_human_active: bool = False,
    ) -> OsControlResponse:
        if not isinstance(ops, list) or not ops:
            return _client_error("missing_ops", "Parallel input requires a non-empty ops list")
        return self._request(
            "POST",
            "/v1/os/input/parallel",
            payload={"ops": ops, "seat0_human_active": bool(seat0_human_active)},
        )

    # --- Ports, Apps, and v4.2 Telemetry (`/v1/os/ports`, `/v1/os/apps`, ...) ---

    def list_ports(self) -> OsControlResponse:
        return self._request("GET", "/v1/os/ports")

    def list_apps(self) -> OsControlResponse:
        return self._request("GET", "/v1/os/apps")

    def get_kv_hub(self) -> OsControlResponse:
        return self._request("GET", "/v1/os/kv-hub")

    def get_vision_fovea(self) -> OsControlResponse:
        return self._request("GET", "/v1/os/vision/fovea")

    def get_tier3(self) -> OsControlResponse:
        return self._request("GET", "/v1/os/tier3")

    # --- Model Hub & Hot-Swap (`/v1/models*`, `/v1/os/models*`) ---

    @staticmethod
    def _clean_nonempty_str(val: Any, field_name: str) -> tuple[str | None, OsControlResponse | None]:
        cleaned = str(val or "").strip() if isinstance(val, str) else ""
        if not cleaned or "\x00" in cleaned:
            return (None, _client_error(f"invalid_{field_name}", f"Field '{field_name}' must be a non-empty string without null bytes"))
        return (cleaned, None)

    def list_loaded_models(self) -> OsControlResponse:
        return self._request("GET", "/v1/models")

    def load_model(self, model_dir: str, *, timeout_s: float | None = None) -> OsControlResponse:
        cleaned, err = self._clean_nonempty_str(model_dir, "model_dir")
        if err is not None:
            return err
        return self._request("POST", "/v1/models/load", payload={"model_dir": cleaned}, timeout_s=timeout_s)

    def unload_model(self) -> OsControlResponse:
        return self._request("POST", "/v1/models/unload", payload={})

    def list_registry_models(self) -> OsControlResponse:
        return self._request("GET", "/v1/os/models")

    def scan_models(self, dir_path: str) -> OsControlResponse:
        cleaned, err = self._clean_nonempty_str(dir_path, "dir")
        if err is not None:
            return err
        return self._request("POST", "/v1/os/models/scan", payload={"dir": cleaned})

    def inspect_model(self, path: str) -> OsControlResponse:
        cleaned, err = self._clean_nonempty_str(path, "path")
        if err is not None:
            return err
        return self._request("POST", "/v1/os/models/inspect", payload={"path": cleaned})

    def start_model_import(self, payload: dict[str, Any]) -> OsControlResponse:
        if not isinstance(payload, dict):
            return OsControlResponse(
                ok=False, connected=False, status=422, data={},
                error="Import payload must be a JSON object", error_code="invalid_payload",
            )
        for req_key in ("input_path", "output_dir"):
            _val, err = self._clean_nonempty_str(payload.get(req_key), req_key)
            if err is not None:
                return err
        return self._request("POST", "/v1/os/models/import", payload=payload)

    def list_model_jobs(self) -> OsControlResponse:
        return self._request("GET", "/v1/os/models/jobs")

    def pin_model(self, model_id: str) -> OsControlResponse:
        cleaned, err = self._clean_nonempty_str(model_id, "id")
        if err is not None:
            return err
        return self._request("POST", "/v1/os/models/pin", payload={"id": cleaned})

    def remove_model_entry(self, model_id: str) -> OsControlResponse:
        cleaned, err = self._clean_nonempty_str(model_id, "id")
        if err is not None:
            return err
        encoded = urlparse.quote(cleaned, safe="")
        return self._request("DELETE", f"/v1/os/models?id={encoded}")

    def delete_model_files(self, model_id: str, confirm_id: str) -> OsControlResponse:
        """Physically delete unmounted model files via 4-layer guarded DELETE endpoint."""
        mid = model_id.strip() if isinstance(model_id, str) else ""
        cid = confirm_id if isinstance(confirm_id, str) else ""
        if not mid or not cid.strip() or "\x00" in mid or "\x00" in cid or cid != mid:
            return _client_error("confirm_id_mismatch", "confirm_id must be non-empty and match model_id exactly")
        enc_id = urlparse.quote(mid, safe="")
        enc_confirm = urlparse.quote(cid, safe="")
        return self._request("DELETE", f"/v1/os/models?id={enc_id}&delete_files=true&confirm_id={enc_confirm}")

    # --- Game Mode & OS Event Feed (`/v1/os/game-mode`, `/v1/os/events`) ---

    def get_game_mode(self) -> OsControlResponse:
        return self._request("GET", "/v1/os/game-mode")

    def set_game_mode(self, enabled: bool) -> OsControlResponse:
        if not isinstance(enabled, bool):
            return _client_error("invalid_enabled", "enabled must be a boolean")
        return self._request("POST", "/v1/os/game-mode", payload={"enabled": enabled})

    def list_os_events(self) -> OsControlResponse:
        return self._request("GET", "/v1/os/events")

    # --- Loopback File/Folder Explorer (`/v1/os/fs/browse`, `/v1/os/fs/mkdir`) ---

    def browse_fs(self, path: str = "", filter_mode: str = "all") -> OsControlResponse:
        """Browse directories/models via `GET /v1/os/fs/browse?path=...&filter=...`."""
        if not isinstance(path, str) or "\x00" in path or "\r" in path or "\n" in path:
            return _client_error("invalid_path", "Field 'path' must be a string without null/CR/LF bytes")
        norm_filter = str(filter_mode or "all").strip().lower()
        if norm_filter not in VALID_FS_FILTERS:
            return _client_error("invalid_filter", f"Invalid filter_mode {filter_mode!r} (expected all|dir|model)")
        enc_path = urlparse.quote(path.strip(), safe="")
        enc_filter = urlparse.quote(norm_filter, safe="")
        return self._request("GET", f"/v1/os/fs/browse?path={enc_path}&filter={enc_filter}")

    def mkdir_fs(self, parent: str, name: str) -> OsControlResponse:
        """Create a single non-recursive directory via `POST /v1/os/fs/mkdir`."""
        clean_parent, err = self._clean_nonempty_str(parent, "parent")
        if err is not None:
            return err
        clean_name = name.strip() if isinstance(name, str) else ""
        if (
            not clean_name
            or clean_name in (".", "..")
            or "/" in clean_name
            or "\\" in clean_name
            or _has_control_chars(clean_name)
        ):
            return _client_error(
                "invalid_name",
                "Directory 'name' must be non-empty without path separators, '.', '..', or control chars",
            )
        return self._request("POST", "/v1/os/fs/mkdir", payload={"parent": clean_parent, "name": clean_name})
