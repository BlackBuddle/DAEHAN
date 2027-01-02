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

from dataclasses import dataclass, field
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
VALID_GUARD_MODES: tuple[str, ...] = ("off", "audit", "enforce")
VALID_WORKSPACE_BACKENDS: tuple[str, ...] = ("piped_interactive", "pty", "headless_wayland")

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
                return OsControlResponse(
                    ok=False,
                    connected=False,
                    status=422,
                    data={},
                    error=f"Invalid JSON payload for {path}: {exc}",
                    error_code="invalid_payload",
                )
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
                    return OsControlResponse(
                        ok=False,
                        connected=True,
                        status=status_code,
                        data={},
                        error=f"Response on {path} exceeded {MAX_OS_RESPONSE_BYTES} bytes",
                        error_code="response_too_large",
                    )
                body = raw.decode("utf-8", errors="replace").strip()
                if not body:
                    return OsControlResponse(ok=(200 <= status_code < 300), connected=True, status=status_code, data={})
                try:
                    parsed = json.loads(body)
                except json.JSONDecodeError as exc:
                    return OsControlResponse(
                        ok=False,
                        connected=True,
                        status=status_code,
                        data={},
                        error=f"Invalid JSON response on {path}: {exc}",
                        error_code="invalid_json",
                    )
                if not isinstance(parsed, dict):
                    return OsControlResponse(
                        ok=False,
                        connected=True,
                        status=status_code,
                        data={},
                        error=f"Expected JSON object on {path}, got {type(parsed).__name__}",
                        error_code="invalid_json_type",
                    )
                return OsControlResponse(
                    ok=(200 <= status_code < 300),
                    connected=True,
                    status=status_code,
                    data=parsed,
                    error=None,
                )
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
            return OsControlResponse(
                ok=False,
                connected=True,
                status=int(exc.code),
                data=parsed_err,
                error=msg,
                error_code=code,
            )
        except (urlerror.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
            return OsControlResponse(
                ok=False,
                connected=False,
                status=0,
                data={},
                error=f"OS control bus unreachable ({url}): {exc}",
                error_code="unreachable",
            )

    # --- Settings (`/v1/os/settings`, `/v1/os/settings/reset`) ---

    def get_settings(self) -> OsControlResponse:
        return self._request("GET", "/v1/os/settings")

    def update_settings(self, patch: dict[str, Any]) -> OsControlResponse:
        if not isinstance(patch, dict):
            return OsControlResponse(
                ok=False,
                connected=False,
                status=422,
                data={},
                error="Settings patch must be a JSON object",
                error_code="invalid_patch",
            )
        return self._request("POST", "/v1/os/settings", payload=patch)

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
            return OsControlResponse(
                ok=False,
                connected=False,
                status=422,
                data={},
                error=err,
                error_code="invalid_idle_dial",
            )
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
            return OsControlResponse(
                ok=False,
                connected=False,
                status=422,
                data={},
                error=f"Invalid guard mode {mode!r} (expected off|audit|enforce)",
                error_code="invalid_guard_mode",
            )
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
            return OsControlResponse(
                ok=False,
                connected=False,
                status=422,
                data={},
                error="Workspace label must be non-empty",
                error_code="invalid_label",
            )
        norm_backend = str(backend or "piped_interactive").strip().lower()
        if norm_backend not in VALID_WORKSPACE_BACKENDS:
            return OsControlResponse(
                ok=False,
                connected=False,
                status=422,
                data={},
                error=f"Invalid workspace backend {backend!r}",
                error_code="invalid_backend",
            )
        chosen_id = ws_id
        if chosen_id is None:
            probe = self.list_workspaces()
            if not probe.connected:
                return probe
            used_ids: set[int] = set()
            raw_ws = probe.data.get("workspaces")
            if isinstance(raw_ws, list):
                for item in raw_ws:
                    if isinstance(item, dict) and isinstance(item.get("id"), int):
                        used_ids.add(int(item["id"]))
            for cand in range(1, MAX_PARALLEL_WORKSPACES + 1):
                if cand not in used_ids:
                    chosen_id = cand
                    break
            if chosen_id is None:
                return OsControlResponse(
                    ok=False,
                    connected=True,
                    status=422,
                    data={},
                    error=f"All {MAX_PARALLEL_WORKSPACES} parallel workspace slots (WS1..WS8) are occupied",
                    error_code="workspace_limit_reached",
                )
        if isinstance(chosen_id, bool) or not isinstance(chosen_id, int) or not (1 <= chosen_id <= MAX_PARALLEL_WORKSPACES):
            return OsControlResponse(
                ok=False,
                connected=False,
                status=422,
                data={},
                error=f"Workspace id must be 1..={MAX_PARALLEL_WORKSPACES}, got {chosen_id!r}",
                error_code="invalid_workspace_id",
            )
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
            return OsControlResponse(
                ok=False,
                connected=False,
                status=422,
                data={},
                error=f"Workspace id must be 1..={MAX_PARALLEL_WORKSPACES}, got {ws_id!r}",
                error_code="invalid_workspace_id",
            )
        return self._request("DELETE", f"/v1/os/workspaces?id={int(ws_id)}")

    def send_parallel_input(
        self,
        ops: list[dict[str, Any]],
        *,
        seat0_human_active: bool = False,
    ) -> OsControlResponse:
        if not isinstance(ops, list) or not ops:
            return OsControlResponse(
                ok=False,
                connected=False,
                status=422,
                data={},
                error="Parallel input requires a non-empty ops list",
                error_code="missing_ops",
            )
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
            return (
                None,
                OsControlResponse(
                    ok=False, connected=False, status=422, data={},
                    error=f"Field '{field_name}' must be a non-empty string without null bytes",
                    error_code=f"invalid_{field_name}",
                ),
            )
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
            return OsControlResponse(
                ok=False,
                connected=False,
                status=422,
                data={},
                error="confirm_id must be non-empty and match model_id exactly",
                error_code="confirm_id_mismatch",
            )
        enc_id = urlparse.quote(mid, safe="")
        enc_confirm = urlparse.quote(cid, safe="")
        return self._request(
            "DELETE",
            f"/v1/os/models?id={enc_id}&delete_files=true&confirm_id={enc_confirm}",
        )

    # --- Game Mode & OS Event Feed (`/v1/os/game-mode`, `/v1/os/events`) ---

    def get_game_mode(self) -> OsControlResponse:
        return self._request("GET", "/v1/os/game-mode")

    def set_game_mode(self, enabled: bool) -> OsControlResponse:
        if not isinstance(enabled, bool):
            return OsControlResponse(
                ok=False,
                connected=False,
                status=422,
                data={},
                error="enabled must be a boolean",
                error_code="invalid_enabled",
            )
        return self._request("POST", "/v1/os/game-mode", payload={"enabled": enabled})

    def list_os_events(self) -> OsControlResponse:
        return self._request("GET", "/v1/os/events")
