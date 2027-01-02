# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Real-loopback integration & headless UI verification for DAEHAN v4.2 OS Control surfaces.

Covers:
1. `OsControlClient` against a real `http.server.ThreadingHTTPServer` implementing the
   exact `/v1/os/{settings,settings/reset,arbiter,guard,workspaces,input/parallel,ports,apps}`
   wire schema (including proxy isolation and bounds validation).
2. `OsControlPanelController` full snapshot sync, coupled idle dial presets (`12%/45%/60%`),
   `WS1..WS8` workspace lifecycle + parallel input dispatch, and non-sim web console launch guard.
3. Honest offline fallback (`connected=False`) against a guaranteed unbound loopback port.
4. `saebyeok` profile `GuardMode::Off` `403 saebyeok_guard_off_forbidden` error surfacing.
5. Headless GTK4 absence safety, fake-GTK4 builder/floating-bar wiring, and LOC/palette/leak gates.
"""
from __future__ import annotations

import ast
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import socket
import threading
from typing import Any
import unittest
from unittest import mock
from urllib import parse as urlparse

from desktop.daehan_solace.client import SolaceBridgeClient
from desktop.daehan_solace.controller import SolaceAppController
from desktop.daehan_solace.floating_bar import DaehanFloatingBar
from desktop.daehan_solace.os_control_client import (
    MAX_IDLE_TIMEOUT_SECS, MAX_RESERVE_PCT, MIN_IDLE_TIMEOUT_SECS, MIN_RESERVE_PCT,
    OsControlClient, OsSettings, console_models_url, console_ui_url, validate_idle_dial_bounds,
)
from desktop.daehan_solace.os_control_ext import (
    apply_panel_a11y_css, build_ubuntu_a11y_sync_command, open_native_or_api_picker, run_ubuntu_a11y_sync,
)
from desktop.daehan_solace.os_control_panel import IDLE_DIAL_PRESETS, OsControlPanelController, build_os_control_panel_gtk

REPO_ROOT = Path(__file__).resolve().parent.parent
OWNED_FILES = tuple(REPO_ROOT / p for p in (
    "desktop/daehan_solace/os_control_client.py", "desktop/daehan_solace/os_control_ext.py",
    "desktop/daehan_solace/os_control_panel.py", "desktop/daehan_solace/client.py",
    "desktop/daehan_solace/gtk_window.py", "desktop/daehan_solace/floating_bar.py",
    "tests/test_os_control_ui.py",
))
PROD_LOC_CAPS: dict[str, int] = {
    "os_control_client.py": 680, "os_control_ext.py": 340, "os_control_panel.py": 730,
    "client.py": 700, "gtk_window.py": 700, "floating_bar.py": 700,
}


def _default_settings(profile: str) -> dict[str, Any]:
    return {
        "reserve_pct": 12.0, "idle_timeout_secs": 180, "lease_pinned": False, "power_deepsleep_sec": 600,
        "guard_mode": "enforce" if profile == "saebyeok" else "audit", "max_parallel_workspaces": 8,
        "seat0_human_preempt": True, "fovea_diff_threshold": 12, "fovea_max_tiles": 48,
        "auto_sleep_enabled": True, "sleep_tbw_cap_gb": 16, "kv_quant_mode": "rht_int8",
        "theme_orientation": "landscape", "language": "ko",
        "font_scale_pct": 100, "high_contrast": False, "reduce_motion": False,
        "screen_reader_hints": True, "keyboard_hints": True, "ubuntu_a11y_sync": True,
        "sleep_excluded_apps": [],
    }


class _OsBusServerState:
    """Stateful in-memory loopback server twin mirroring Rust `OsBusState` contracts."""

    def __init__(self, profile: str = "desktop", required_bearer_token: str | None = None) -> None:
        self.lock, self.profile, self.required_bearer_token = threading.Lock(), profile, required_bearer_token
        self.seen_auth_headers: list[str | None] = []
        self.settings = _default_settings(profile)
        self.guard_mode, self.guard_audit_count = self.settings["guard_mode"], 2
        self.workspaces: dict[int, dict[str, Any]] = {}
        self.ports = [{"proto": "tcp", "local_addr": "127.0.0.1", "local_port": 8080, "state": "LISTEN", "pid": 4242, "managed_by_daehan": True}]
        self.apps = [{"id": "app-term-1", "kind": "wayland_toplevel", "title": "Ghostty", "wayland_display": "wayland-0", "pid": 5100, "affordances": ["focus", "type_text"]}]
        self.loaded_models = [{"id": "Qwen4-35B-A3B", "object": "model", "owned_by": "daehan", "backend": "NativeDaehan", "quantization": "IQ4_XS"}]
        self.registry_entries: dict[str, dict[str, Any]] = {"qwen4-35b": {"id": "qwen4-35b", "path": "/models/qwen4", "format": "DHHOT002", "quantization": "IQ4_XS", "model_size_bytes": 21_474_836_480}}
        self.pinned_model_id: str | None = "qwen4-35b"
        self.model_jobs: list[dict[str, Any]] = []
        self.model_job_busy = self.game_mode_active = False
        self.saved_pre_game_reserve_pct: float = 12.0
        self.events: list[dict[str, Any]] = [
            {"seq": 1, "ts_unix_s": 1_770_000_000, "level": "info", "category": "boot", "message_ko": "OS 관제 버스 초기화 완료", "recovery_hint_ko": ""}
        ]
        self.seen_browse_queries: list[tuple[str, str, str]] = []
        self.fs_entries: list[dict[str, Any]] = [
            {"name": "exports", "path": "/models/inbox/exports", "kind": "dir", "size_bytes": 0, "is_symlink": False, "is_model_hint": False},
            {"name": "qwen4-iq4xs.gguf", "path": "/models/inbox/qwen4-iq4xs.gguf", "kind": "file", "size_bytes": 21_474_836_480, "is_symlink": False, "is_model_hint": True},
            {"name": "README.txt", "path": "/models/inbox/README.txt", "kind": "file", "size_bytes": 128, "is_symlink": False, "is_model_hint": False},
        ]

    def push_event(self, level: str, category: str, message_ko: str, recovery_hint_ko: str = "") -> None:
        self.events.append({"seq": len(self.events) + 1, "ts_unix_s": 1_770_000_000 + len(self.events), "level": level, "category": category, "message_ko": message_ko, "recovery_hint_ko": recovery_hint_ko})
        self.events = self.events[-64:]

    def arbiter_snapshot(self) -> dict[str, Any]:
        rp = float(self.settings["reserve_pct"])
        target_vram = round(12282.0 * (rp / 100.0), 1)
        vq = max(0, int(110.0 * (1.0 - (rp - 12.0) / 72.0)))
        ple = 2048.0 if rp < 50.0 else round(2048.0 * (1.0 - 0.75 * ((rp - 50.0) / 30.0)), 1)
        speed = round(max(0.25, 1.0 - ((rp - 12.0) / 110.0)), 3)
        return {
            "lease_pinned": bool(self.settings["lease_pinned"]), "lease_ttl_ms": 0, "seat0_human_active": False,
            "rt_robot_active": self.profile == "saebyeok", "hard_floor_active": False, "policy_override_active": False,
            "cpu_ai_core_pct": 85 if rp < 30.0 else (60 if rp < 55.0 else 35), "vram_target_delta_chunks": 0,
            "evicted_bytes_last_tick": 0, "pin_reason": "", "reserve_pct": rp,
            "idle_timeout_secs": int(self.settings["idle_timeout_secs"]), "is_idle_expired": False,
            "target_vram_free_mib": target_vram, "live_vram_free_mib": target_vram,
            "active_vq_chunks": vq, "target_vq_chunks": vq, "target_ram_slab_reclaim": rp >= 50.0,
            "target_ple_budget_mib": ple, "ssd_tier3_prefetch_active": rp >= 50.0,
            "ssd_tier3_attached": False, "ssd_lookahead_layers": 3 if rp >= 50.0 else 0, "estimated_speed_ratio": speed,
        }


def _start_os_bus_server(state: _OsBusServerState) -> tuple[ThreadingHTTPServer, str]:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: object) -> None:
            pass

        def _send(self, code: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _err(self, code: int, err_code: str, message: str) -> None:
            self._send(code, {"error": {"code": err_code, "message": message}})

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n).decode("utf-8") if n > 0 else "{}"
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}

        def _check_auth(self) -> bool:
            auth = self.headers.get("Authorization")
            state.seen_auth_headers.append(auth)
            if state.required_bearer_token is not None and auth != f"Bearer {state.required_bearer_token}":
                self._err(401, "unauthorized", "valid Bearer token required")
                return False
            return True

        def do_GET(self) -> None:
            if not self._check_auth(): return
            parsed_url = urlparse.urlsplit(self.path)
            route = parsed_url.path
            with state.lock:
                if route == "/v1/os/settings":
                    self._send(200, {
                        "settings": dict(state.settings), "profile": state.profile,
                        "schema_bounds": {"reserve_pct": [12.0, 80.0], "idle_timeout_secs": [5, 86400], "font_scale_pct": [100, 150]},
                        "live": {"arbiter": state.arbiter_snapshot(), "guard": {"mode": state.guard_mode, "profile": state.profile, "audit_count": state.guard_audit_count}, "workspaces_count": len(state.workspaces), "ports_count": len(state.ports)},
                    })
                elif route == "/v1/os/arbiter": self._send(200, state.arbiter_snapshot())
                elif route == "/v1/os/guard": self._send(200, {"mode": state.guard_mode, "profile": state.profile, "audit_count": state.guard_audit_count, "audit_events": []})
                elif route == "/v1/os/workspaces":
                    items = [dict(state.workspaces[k]) for k in sorted(state.workspaces)]
                    self._send(200, {"workspaces": items, "count": len(items), "max_workspaces": 8})
                elif route == "/v1/os/ports": self._send(200, {"ports": list(state.ports), "count": len(state.ports)})
                elif route == "/v1/os/apps": self._send(200, {"surfaces": list(state.apps), "count": len(state.apps)})
                elif route == "/v1/models": self._send(200, {"object": "list", "data": list(state.loaded_models)})
                elif route == "/v1/os/models": self._send(200, {"registry_path": ".tmp/registry.json", "pinned_model_id": state.pinned_model_id, "entries": list(state.registry_entries.values()), "active_jobs": list(state.model_jobs)})
                elif route == "/v1/os/models/jobs": self._send(200, {"busy": state.model_job_busy, "jobs": list(state.model_jobs)})
                elif route == "/v1/os/game-mode": self._send(200, {"enabled": state.game_mode_active, "active_reserve_pct": float(state.settings["reserve_pct"]), "saved_pre_game_reserve_pct": float(state.saved_pre_game_reserve_pct)})
                elif route == "/v1/os/events": self._send(200, {"events": list(state.events), "count": len(state.events)})
                elif route == "/v1/os/fs/browse":
                    qs = urlparse.parse_qs(parsed_url.query, keep_blank_values=True)
                    raw_path = (qs.get("path") or [""])[0]
                    flt = (qs.get("filter") or ["all"])[0]
                    state.seen_browse_queries.append((parsed_url.query, raw_path, flt))
                    if flt not in ("all", "dir", "model"):
                        return self._err(422, "invalid_filter", "filter must be all|dir|model")
                    if raw_path == "/models/symlink_trap":
                        return self._err(403, "symlink_traversal_forbidden", "symlink target directory forbidden")
                    cur = raw_path or "/models/inbox"
                    entries = [dict(e) for e in state.fs_entries if flt == "all" or (flt == "dir" and e["kind"] == "dir") or (flt == "model" and (e["kind"] == "dir" or e["is_model_hint"]))]
                    self._send(200, {
                        "current_path": cur, "parent_path": "/models" if cur != "/" else None,
                        "quick_roots": [{"label": "모델 디렉터리", "path": "/models/inbox"}],
                        "entries": entries, "truncated": False,
                    })
                else: self._err(404, "not_found", f"unknown route {route}")

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            route = urlparse.urlsplit(self.path).path
            body = self._read_json()
            with state.lock:
                if route == "/v1/os/settings":
                    if body.get("seat0_human_preempt") is False:
                        return self._err(422, "seat0_preempt_required", "seat0_human_preempt must remain true")
                    if body.get("guard_mode") == "off" and state.profile == "saebyeok":
                        return self._err(403, "saebyeok_guard_off_forbidden", "GuardMode::Off is forbidden in saebyeok robotics profile")
                    if "reserve_pct" in body:
                        ok, err = validate_idle_dial_bounds(body["reserve_pct"])
                        if not ok: return self._err(422, "invalid_reserve_pct", err or "invalid")
                        state.settings["reserve_pct"] = float(body["reserve_pct"])
                    if "idle_timeout_secs" in body:
                        ok, err = validate_idle_dial_bounds(state.settings["reserve_pct"], body["idle_timeout_secs"])
                        if not ok: return self._err(422, "invalid_idle_timeout_secs", err or "invalid")
                        state.settings["idle_timeout_secs"] = int(body["idle_timeout_secs"])
                    if "font_scale_pct" in body:
                        fs_val = body["font_scale_pct"]
                        if isinstance(fs_val, bool) or not isinstance(fs_val, int) or not (100 <= fs_val <= 150):
                            return self._err(422, "invalid_font_scale_pct", "font_scale_pct must be in 100..=150")
                        state.settings["font_scale_pct"] = int(fs_val)
                    if "sleep_excluded_apps" in body:
                        apps = body["sleep_excluded_apps"]
                        if not isinstance(apps, list) or len(apps) > 32 or any((not isinstance(a, str) or not a.strip() or len(a) > 64) for a in apps):
                            return self._err(422, "invalid_sleep_excluded_apps", "invalid sleep_excluded_apps")
                        state.settings["sleep_excluded_apps"] = list(apps)
                    for k in ("lease_pinned", "power_deepsleep_sec", "max_parallel_workspaces", "fovea_diff_threshold", "fovea_max_tiles", "auto_sleep_enabled", "sleep_tbw_cap_gb", "kv_quant_mode", "theme_orientation", "language", "high_contrast", "reduce_motion", "screen_reader_hints", "keyboard_hints", "ubuntu_a11y_sync"):
                        if k in body: state.settings[k] = body[k]
                    if "guard_mode" in body:
                        state.settings["guard_mode"] = state.guard_mode = str(body["guard_mode"])
                    self._send(200, {"settings": dict(state.settings), "profile": state.profile})
                elif route == "/v1/os/settings/reset":
                    state.settings = _default_settings(state.profile)
                    state.guard_mode = state.settings["guard_mode"]
                    self._send(200, {"settings": dict(state.settings), "profile": state.profile})
                elif route == "/v1/os/arbiter":
                    if "reserve_pct" in body:
                        ok, err = validate_idle_dial_bounds(body["reserve_pct"])
                        if not ok: return self._err(422, "invalid_reserve_pct", err or "invalid")
                        state.settings["reserve_pct"] = float(body["reserve_pct"])
                    if "idle_timeout_secs" in body:
                        ok, err = validate_idle_dial_bounds(state.settings["reserve_pct"], body["idle_timeout_secs"])
                        if not ok: return self._err(422, "invalid_idle_timeout_secs", err or "invalid")
                        state.settings["idle_timeout_secs"] = int(body["idle_timeout_secs"])
                    if isinstance(body.get("lease_pinned"), bool):
                        state.settings["lease_pinned"] = bool(body["lease_pinned"])
                    self._send(200, state.arbiter_snapshot())
                elif route == "/v1/os/guard":
                    mode = str(body.get("mode") or "").lower()
                    if mode not in ("off", "audit", "enforce"): return self._err(422, "invalid_guard_mode", "expected off|audit|enforce")
                    if state.profile == "saebyeok" and mode == "off": return self._err(403, "saebyeok_guard_off_forbidden", "GuardMode::Off is forbidden in saebyeok robotics profile")
                    state.guard_mode = state.settings["guard_mode"] = mode
                    self._send(200, {"mode": state.guard_mode, "profile": state.profile, "audit_count": state.guard_audit_count})
                elif route == "/v1/os/workspaces":
                    ws_id = int(body.get("id") or 0)
                    if not (1 <= ws_id <= 8): return self._err(422, "invalid_workspace_id", "id must be 1..=8")
                    card = {"id": ws_id, "label": str(body.get("label") or f"ws-{ws_id}"), "backend": str(body.get("backend") or "piped_interactive"), "wayland_display": f"wayland-ws{ws_id}", "seat_id": f"seat-ws{ws_id}", "pid": 9000 + ws_id, "alive": True, "seat0_isolated": True, "inputs_dispatched": 0, "last_output_preview": ""}
                    state.workspaces[ws_id] = card
                    self._send(201, card)
                elif route == "/v1/os/input/parallel":
                    ops = body.get("ops")
                    if not isinstance(ops, list):
                        self._err(422, "missing_ops", "ops array required")
                        return
                    results = []
                    for item in ops:
                        wid = int(item.get("workspace_id") or item.get("id") or 0)
                        ws = state.workspaces.get(wid)
                        if ws is None:
                            results.append({"workspace_id": wid, "ok": False, "output": "", "error": "workspace_not_found", "elapsed_us": 5})
                        else:
                            txt = str(item.get("text") or "")
                            ws["inputs_dispatched"] = int(ws["inputs_dispatched"]) + 1
                            ws["last_output_preview"] = f"echo:{txt}"
                            results.append({"workspace_id": wid, "ok": True, "output": ws["last_output_preview"], "error": None, "elapsed_us": 18})
                    self._send(200, {"seat0_human_active": bool(body.get("seat0_human_active", False)), "results": results})
                elif route == "/v1/models/load":
                    mdir = str(body.get("model_dir") or "").strip()
                    if not mdir:
                        self._err(400, "missing_model_dir", "missing model_dir")
                        return
                    mid = Path(mdir).name or mdir
                    state.loaded_models = [{"id": mid, "object": "model", "owned_by": "daehan", "backend": "NativeDaehan", "quantization": "IQ4_XS"}]
                    self._send(200, {"loaded": True, "id": mid, "display_name": mid, "backend": "NativeDaehan", "quantization": "IQ4_XS", "generation_epoch": 2})
                elif route == "/v1/models/unload":
                    state.loaded_models = []
                    self._send(200, {"unloaded": True})
                elif route == "/v1/os/models/scan":
                    sdir = str(body.get("dir") or "").strip()
                    state.registry_entries["scanned/gguf model"] = {"id": "scanned/gguf model", "path": f"{sdir}/demo.gguf", "format": "GGUF", "quantization": "Q4_K", "model_size_bytes": 4_294_967_296}
                    self._send(200, {"scanned_dir": sdir, "discovered_count": 1, "entries": list(state.registry_entries.values())})
                elif route == "/v1/os/models/inspect":
                    self._send(200, {"path": str(body.get("path") or ""), "format": "GGUF", "arch_family": "qwen3moe", "num_layers": 40, "experts_per_layer": 128, "quantization": "IQ4_XS", "valid": True, "detail": "ok"})
                elif route == "/v1/os/models/import":
                    if state.model_job_busy: return self._err(409, "conversion_busy", "a model conversion job is already running")
                    state.model_job_busy = True
                    job = {"job_id": len(state.model_jobs) + 1, "status": "running", "kind": str(body.get("kind") or "llm"), "mode": str(body.get("mode") or "mmap"), "input_path": str(body.get("input_path") or ""), "output_dir": str(body.get("output_dir") or ""), "elapsed_ms": 12, "summary": "", "error": None}
                    state.model_jobs.append(job)
                    self._send(202, job)
                elif route == "/v1/os/models/pin":
                    mid = str(body.get("id") or "")
                    if mid not in state.registry_entries: return self._err(404, "model_not_found", f"unknown model {mid}")
                    state.pinned_model_id = mid
                    self._send(200, {"pinned_model_id": mid})
                elif route == "/v1/os/game-mode":
                    if not isinstance(body.get("enabled"), bool): return self._err(422, "invalid_enabled", "enabled boolean required")
                    want = bool(body["enabled"])
                    if want:
                        if not state.game_mode_active: state.saved_pre_game_reserve_pct = float(state.settings["reserve_pct"])
                        state.game_mode_active, state.settings["reserve_pct"] = True, 80.0
                        state.push_event("info", "game_mode", "게임 모드 활성화 (80% VRAM 확보)")
                    else:
                        state.game_mode_active, state.settings["reserve_pct"] = False, float(state.saved_pre_game_reserve_pct)
                        state.push_event("info", "game_mode", f"게임 모드 해제 ({state.saved_pre_game_reserve_pct:.0f}% 복원)")
                    self._send(200, {"enabled": state.game_mode_active, "active_reserve_pct": float(state.settings["reserve_pct"]), "saved_pre_game_reserve_pct": float(state.saved_pre_game_reserve_pct)})
                elif route == "/v1/os/fs/mkdir":
                    parent = str(body.get("parent") or "").strip()
                    name = str(body.get("name") or "").strip()
                    if not parent or not name or name in (".", "..") or "/" in name or "\\" in name:
                        return self._err(422, "invalid_name", "invalid parent or directory name")
                    if parent.startswith("/etc"):
                        return self._err(403, "path_outside_authorized_root", "parent outside authorized root")
                    created = f"{parent.rstrip('/')}/{name}"
                    state.fs_entries.insert(0, {"name": name, "path": created, "kind": "dir", "size_bytes": 0, "is_symlink": False, "is_model_hint": False})
                    self._send(201, {"ok": True, "created_path": created})
                else: self._err(404, "not_found", f"unknown route {route}")

        def do_DELETE(self) -> None:
            if not self._check_auth(): return
            parsed = urlparse.urlsplit(self.path)
            qs = urlparse.parse_qs(parsed.query)
            if parsed.path == "/v1/os/models":
                mid = (qs.get("id") or [""])[0]
                if not mid: return self._err(422, "missing_id", "query id required")
                del_files = ((qs.get("delete_files") or ["false"])[0]).lower() == "true"
                confirm_id = (qs.get("confirm_id") or [""])[0]
                with state.lock:
                    if del_files:
                        if not confirm_id or confirm_id != mid: return self._err(422, "confirm_id_mismatch", "confirm_id must match model id")
                        if any(m.get("id") == mid for m in state.loaded_models): return self._err(409, "model_currently_loaded", "unload active model first")
                        entry = state.registry_entries.pop(mid, None)
                        if entry is None: return self._err(404, "model_not_found", f"unknown model {mid}")
                        if state.pinned_model_id == mid: state.pinned_model_id = None
                        freed = int(entry.get("model_size_bytes") or 0)
                        state.push_event("warn", "models", f"모델 디스크 삭제 완료: {mid} ({freed}B 회수)")
                        return self._send(200, {"removed": True, "id": mid, "files_deleted": True, "disk_deleted": True, "freed_bytes": freed, "remaining_entries": len(state.registry_entries)})
                    removed = state.registry_entries.pop(mid, None) is not None
                    if removed and state.pinned_model_id == mid: state.pinned_model_id = None
                return self._send(200 if removed else 404, {"removed": removed, "id": mid, "files_deleted": False, "disk_deleted": False, "freed_bytes": 0, "remaining_entries": len(state.registry_entries)})
            if parsed.path != "/v1/os/workspaces": return self._err(404, "not_found", "unknown route")
            ws_id = int((qs.get("id") or ["0"])[0])
            with state.lock:
                closed, rem = state.workspaces.pop(ws_id, None) is not None, len(state.workspaces)
            self._send(200 if closed else 404, {"closed": closed, "id": ws_id, "remaining_workspaces": rem})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = int(srv.server_address[1])
    threading.Thread(target=srv.serve_forever, name="os-control-test-http", daemon=True).start()
    return srv, f"http://127.0.0.1:{port}"


def _allocate_unbound_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _FakeWidget:
    def __init__(self, label: str = "", **_kw: Any) -> None:
        self.label, self.text, self.css_classes, self.children, self.callbacks = label, label, set(), [], {}
        self.visible, self.sensitive, self.expanded, self.opacity = True, True, False, 1.0

    def add_css_class(self, c: str) -> None: self.css_classes.add(c)
    def remove_css_class(self, c: str) -> None: self.css_classes.discard(c)
    def append(self, ch: "_FakeWidget") -> None: self.children.append(ch)
    def remove(self, ch: "_FakeWidget") -> None:
        if ch in self.children: self.children.remove(ch)
    def get_first_child(self) -> "_FakeWidget | None": return self.children[0] if self.children else None
    def get_next_sibling(self) -> "_FakeWidget | None": return None
    def set_child(self, ch: "_FakeWidget") -> None: self.children = [ch]
    def set_label(self, t: str) -> None: self.label = t
    def set_text(self, t: str) -> None: self.text = t
    def get_text(self) -> str: return self.text
    def set_visible(self, v: bool) -> None: self.visible = bool(v)
    def set_sensitive(self, s: bool) -> None: self.sensitive = bool(s)
    def set_opacity(self, a: float) -> None: self.opacity = a
    def connect(self, sig: str, cb: Any) -> None: self.callbacks.setdefault(sig, []).append(cb)
    def emit(self, sig: str) -> None:
        for cb in list(self.callbacks.get(sig, [])): cb(self)
    def __getattr__(self, _name: str) -> Any: return lambda *_a, **_k: None


class _FakeGtkModule:
    class Orientation: HORIZONTAL, VERTICAL = 0, 1
    Box = Label = Button = Entry = Window = _FakeWidget


class _FakePangoModule:
    class EllipsizeMode: END = 3


def _walk_widgets(root: _FakeWidget) -> list[_FakeWidget]:
    out = [root]
    for child in root.children:
        out.extend(_walk_widgets(child))
    return out


class TestOsControlClientAndUi(unittest.TestCase):
    """Unmocked real-loopback integration & headless UI verification."""

    def test_1_bounds_console_url_and_bridge_helper(self) -> None:
        self.assertEqual(validate_idle_dial_bounds(MIN_RESERVE_PCT, MIN_IDLE_TIMEOUT_SECS), (True, None))
        self.assertEqual(validate_idle_dial_bounds(45.0, 180), (True, None))
        self.assertEqual(validate_idle_dial_bounds(MAX_RESERVE_PCT, MAX_IDLE_TIMEOUT_SECS), (True, None))
        self.assertEqual(validate_idle_dial_bounds(60.0, None), (True, None))

        for bad_rp, bad_to in ((11.9, None), (80.1, None), (float("nan"), 180), (float("inf"), 180), (True, 180), (45.0, 4), (45.0, 86_401), (45.0, False)):
            ok, err = validate_idle_dial_bounds(bad_rp, bad_to)  # type: ignore[arg-type]
            self.assertFalse(ok, f"expected invalid for {(bad_rp, bad_to)}")
            self.assertIsNotNone(err)

        self.assertEqual(console_ui_url("http://127.0.0.1:8080"), "http://127.0.0.1:8080/ui")
        self.assertEqual(console_ui_url("http://127.0.0.1:8080/v1/os/settings"), "http://127.0.0.1:8080/ui")
        self.assertEqual(console_ui_url("http://[::1]:8088/"), "http://[::1]:8088/ui")
        with self.assertRaises(ValueError):
            console_ui_url("http://192.168.1.50:8080")

        bridge = SolaceBridgeClient("http://127.0.0.1:8099")
        os_cli = bridge.os_control_client(timeout_s=1.5)
        self.assertIsInstance(os_cli, OsControlClient)
        self.assertEqual((os_cli.base_url, os_cli.timeout_s, os_cli.console_url()), ("http://127.0.0.1:8099", 1.5, "http://127.0.0.1:8099/ui"))

    def test_2_real_loopback_client_full_roundtrip_and_proxy_isolation(self) -> None:
        bus_state = _OsBusServerState(profile="desktop")
        srv, url = _start_os_bus_server(bus_state)
        try:
            with mock.patch.dict(os.environ, {"HTTP_PROXY": "http://192.0.2.1:9999", "HTTPS_PROXY": "http://192.0.2.1:9999"}):
                client = OsControlClient(base_url=url, timeout_s=2.0)
                r_get = client.get_settings()
                self.assertTrue(r_get.ok and r_get.connected and r_get.status == 200)
                self.assertEqual((r_get.data["settings"]["reserve_pct"], r_get.data["profile"]), (12.0, "desktop"))
                r_upd = client.update_settings({"reserve_pct": 45.0, "idle_timeout_secs": 90, "fovea_max_tiles": 32})
                self.assertTrue(r_upd.ok and r_upd.status == 200)
                self.assertEqual((r_upd.data["settings"]["reserve_pct"], r_upd.data["settings"]["fovea_max_tiles"]), (45.0, 32))
                self.assertTrue(client.reset_settings().data["settings"]["reserve_pct"] == 12.0)
                self.assertTrue(client.get_arbiter().data["reserve_pct"] == 12.0)
                r_dial = client.set_idle_dial(60.0, idle_timeout_secs=120)
                self.assertTrue(r_dial.ok and r_dial.connected and r_dial.data["ssd_tier3_prefetch_active"] and not r_dial.data["ssd_tier3_attached"])
                self.assertEqual((r_dial.data["reserve_pct"], r_dial.data["idle_timeout_secs"]), (60.0, 120))
                self.assertEqual((client.set_idle_dial(5.0).ok, client.set_idle_dial(5.0).status), (False, 422))
                self.assertEqual(client.get_guard().data["mode"], "audit")
                self.assertEqual(client.set_guard_mode("enforce").data["mode"], "enforce")
                self.assertEqual(client.set_guard_mode("off").data["mode"], "off")
                self.assertEqual(client.list_workspaces().data["count"], 0)
                r_w1, r_w2 = client.create_workspace("build-runner"), client.create_workspace("test-runner")
                self.assertEqual((r_w1.status, r_w1.data["id"], r_w2.status, r_w2.data["id"]), (201, 1, 201, 2))
                r_pin = client.send_parallel_input([{"workspace_id": 1, "op": "send_line", "text": "cargo check"}, {"workspace_id": 2, "op": "send_line", "text": "pytest"}], seat0_human_active=True)
                self.assertTrue(r_pin.ok and r_pin.data["seat0_human_active"] and len(r_pin.data["results"]) == 2)
                self.assertEqual(r_pin.data["results"][0]["output"], "echo:cargo check")
                r_cl = client.close_workspace(1)
                self.assertTrue(r_cl.ok and r_cl.data["closed"] and r_cl.data["remaining_workspaces"] == 1)
                self.assertEqual(client.list_ports().data["ports"][0]["local_port"], 8080)
                self.assertEqual(client.list_apps().data["surfaces"][0]["title"], "Ghostty")
        finally:
            srv.shutdown(); srv.server_close()

    def test_3_controller_state_sync_presets_workspaces_and_console_launch(self) -> None:
        bus_state = _OsBusServerState(profile="desktop")
        srv, url = _start_os_bus_server(bus_state)
        opened_urls: list[str] = []
        try:
            sim_ctrl = OsControlPanelController(base_url=url, timeout_s=2.0, sim=True, url_opener=lambda u: (opened_urls.append(u), True)[1])
            st = sim_ctrl.refresh_all()
            self.assertTrue(st.connected)
            self.assertEqual((st.reserve_pct, st.guard_mode, st.profile), (12.0, "audit", "desktop"))
            self.assertEqual(st.active_idle_preset_key(), "max_speed")
            self.assertIn("Tier-3 미연결", st.summary_ko())

            # Sim mode MUST NOT launch webbrowser automatically
            opened_sim, sim_url = sim_ctrl.open_web_console()
            self.assertFalse(opened_sim)
            self.assertEqual(sim_url, f"{url}/ui")
            self.assertEqual(opened_urls, [])

            # Non-sim explicit user click opens loopback /ui
            live_ctrl = OsControlPanelController(base_url=url, timeout_s=2.0, sim=False, url_opener=lambda u: (opened_urls.append(u), True)[1])
            live_ctrl.refresh_all()
            for expected_pct, expected_key in ((45.0, "balanced"), (60.0, "low_mem"), (12.0, "max_speed")):
                res = live_ctrl.apply_idle_preset(expected_pct)
                self.assertTrue(res.ok)
                self.assertEqual(live_ctrl.state.reserve_pct, expected_pct)
                self.assertEqual(live_ctrl.state.active_idle_preset_key(), expected_key)

            self.assertTrue(live_ctrl.cycle_idle_preset().ok)
            self.assertEqual(live_ctrl.state.reserve_pct, 45.0)
            self.assertIn("45%", live_ctrl.state.compact_idle_pill_text())

            self.assertTrue(live_ctrl.create_workspace("ws-alpha").ok)
            self.assertEqual(len(live_ctrl.state.workspaces), 1)
            self.assertEqual(live_ctrl.state.workspaces[0].label, "ws-alpha")
            self.assertTrue(live_ctrl.send_parallel_input([{"workspace_id": 1, "op": "send_line", "text": "ping"}]).ok)
            self.assertEqual(live_ctrl.state.workspaces[0].last_output_preview, "echo:ping")
            self.assertTrue(live_ctrl.close_workspace(1).ok)
            self.assertEqual(live_ctrl.state.workspaces, [])

            opened_live, live_url = live_ctrl.open_web_console()
            self.assertTrue(opened_live)
            self.assertEqual(opened_urls, [f"{url}/ui"])
            self.assertEqual(live_url, f"{url}/ui")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_4_saebyeok_guard_off_error_surfacing_and_seat0_lock(self) -> None:
        bus_state = _OsBusServerState(profile="saebyeok", required_bearer_token="sbt_admin_demo")
        srv, url = _start_os_bus_server(bus_state)
        try:
            with self.assertRaises(ValueError):
                OsControlClient(base_url=url, bearer_token="bad\r\nX-Inject: 1")
            unauth = OsControlClient(base_url=url, timeout_s=2.0)
            self.assertFalse(unauth.has_bearer_token)
            r_401 = unauth.get_guard()
            self.assertEqual((r_401.ok, r_401.connected, r_401.status, r_401.error_code), (False, True, 401, "unauthorized"))
            self.assertIsNone(bus_state.seen_auth_headers[-1])

            ctrl = OsControlPanelController(base_url=url, timeout_s=2.0, bearer_token="Bearer sbt_admin_demo", sim=True)
            self.assertTrue(ctrl.client.has_bearer_token)
            st = ctrl.refresh_all()
            self.assertEqual(bus_state.seen_auth_headers[-1], "Bearer sbt_admin_demo")
            self.assertTrue(st.connected and st.is_saebyeok_locked())
            self.assertFalse(ctrl.can_disable_guard())
            self.assertEqual(st.guard_mode, "enforce")

            resp_off = ctrl.set_guard_mode("off")
            self.assertFalse(resp_off.ok)
            self.assertTrue(resp_off.connected)
            self.assertEqual(resp_off.status, 403)
            self.assertEqual(resp_off.error_code, "saebyeok_guard_off_forbidden")
            self.assertEqual(ctrl.state.guard_mode, "enforce")
            self.assertEqual(ctrl.state.last_error_code, "saebyeok_guard_off_forbidden")
            self.assertIn("saebyeok", (ctrl.state.last_error or "").lower())

            resp_set_off = ctrl.update_settings({"guard_mode": "off"})
            self.assertFalse(resp_set_off.ok)
            self.assertEqual(resp_set_off.status, 403)
            self.assertEqual(ctrl.state.last_error_code, "saebyeok_guard_off_forbidden")

            resp_seat0 = ctrl.update_settings({"seat0_human_preempt": False})
            self.assertFalse(resp_seat0.ok)
            self.assertEqual(resp_seat0.status, 422)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_5_offline_honest_fallback_against_unbound_port(self) -> None:
        dead_port = _allocate_unbound_loopback_port()
        dead_url = f"http://127.0.0.1:{dead_port}"
        client = OsControlClient(base_url=dead_url, timeout_s=0.35)
        for resp in (
            client.get_settings(), client.update_settings({"reserve_pct": 45.0}), client.reset_settings(),
            client.get_arbiter(), client.set_idle_dial(45.0), client.get_guard(), client.set_guard_mode("audit"),
            client.list_workspaces(), client.create_workspace("offline-ws"), client.close_workspace(1),
            client.send_parallel_input([{"workspace_id": 1, "op": "send_line", "text": "x"}]),
            client.list_ports(), client.list_apps(), client.delete_model_files("qwen4-35b", "qwen4-35b"),
            client.get_game_mode(), client.set_game_mode(True), client.list_os_events(),
            client.browse_fs("/models", "dir"), client.mkdir_fs("/models", "sub"),
        ):
            self.assertEqual((resp.ok, resp.connected, resp.status), (False, False, 0))
            self.assertIsNotNone(resp.error)

        ctrl = OsControlPanelController(client=client, sim=True)
        st = ctrl.refresh_all()
        self.assertFalse(st.connected or st.game_mode_active)
        self.assertEqual((st.live_vram_free_mib, st.active_vq_chunks, st.events), (None, None, []))
        self.assertIn("미연결", st.summary_ko())
        self.assertEqual(st.compact_idle_pill_text(), "OS 미연결")

    def test_6_headless_gtk_safety_fake_gtk_wiring_and_invariants(self) -> None:
        bus_state = _OsBusServerState(profile="saebyeok")
        srv, url = _start_os_bus_server(bus_state)
        opened_urls: list[str] = []
        try:
            ctrl = OsControlPanelController(base_url=url, timeout_s=2.0, sim=False, url_opener=lambda u: (opened_urls.append(u), True)[1])
            ctrl.refresh_all()

            # Headless GTK4 absence must return None cleanly with zero crash
            with mock.patch("desktop.daehan_solace.os_control_panel._try_load_gtk4", return_value=None):
                self.assertIsNone(build_os_control_panel_gtk(ctrl))

            # Fake GTK4 smoke check: presets, saebyeok Off lock, console launch, floating bar OS pill
            built = build_os_control_panel_gtk(ctrl, gtk_mod=_FakeGtkModule, glib_mod=None, pango_mod=_FakePangoModule)
            self.assertIsNotNone(built)
            assert built is not None
            panel, refresh_fn = built
            widgets = _walk_widgets(panel)
            btn_console = next(w for w in widgets if w.label == "OS 관제 콘솔 열기")
            btn_models = next(w for w in widgets if w.label == "모델 허브")
            btn_game = next(w for w in widgets if w.label == "게임 모드 (80%)")
            btn_off = next(w for w in widgets if w.label == "해제 (Off)")
            btn_45 = next(w for w in widgets if w.label == IDLE_DIAL_PRESETS[1][1])
            self.assertFalse(btn_off.sensitive)
            btn_45.emit("clicked")
            self.assertEqual(ctrl.state.reserve_pct, 45.0); self.assertIn("active", btn_45.css_classes)
            btn_game.emit("clicked")
            self.assertTrue(ctrl.state.game_mode_active and ctrl.state.reserve_pct == 80.0 and ctrl.state.saved_pre_game_reserve_pct == 45.0)
            self.assertIn("active", btn_game.css_classes); self.assertIn("45%", btn_game.label)
            btn_game.emit("clicked")
            self.assertFalse(ctrl.state.game_mode_active); self.assertEqual(ctrl.state.reserve_pct, 45.0); self.assertNotIn("active", btn_game.css_classes)
            btn_console.emit("clicked"); btn_models.emit("clicked")
            self.assertEqual(opened_urls, [f"{url}/ui", f"{url}/ui#models"])

            # Floating bar backward compatibility + OS control pill wiring
            solace_ctrl = SolaceAppController(bridge_url=url, sim=True)
            os_panel_clicks: list[int] = []
            try:
                bar = DaehanFloatingBar(
                    None, solace_ctrl, _FakeGtkModule, None, None, _FakePangoModule,
                    on_submit_goal=lambda _g: None, on_toggle_voice=lambda: None,
                    on_estop=lambda: None, on_start_daemon=lambda: None, on_toggle_studio=lambda: None,
                    on_open_os_control=lambda: os_panel_clicks.append(1),
                    os_control_controller=ctrl,
                )
                bar.sync_ui(studio_visible=True)
                self.assertIn("45%", bar.btn_os_control.label)
                bar.btn_os_control.emit("clicked")
                self.assertEqual(os_panel_clicks, [1])
                bar.close()
            finally:
                solace_ctrl.close()
            refresh_fn()
        finally:
            srv.shutdown()
            srv.server_close()

        # Hard invariants on all owned files: per-file LOC caps, zero shell=True, zero leaks, zero purple hexes, zero Gtk 3.0
        banned_purple = ("#a855f7", "#d946ef", "#ec4899", "#ff00ff", "#8b5cf6", "#9333ea")
        leak_pats = (
            re.compile(r"A" + r"GPL", re.IGNORECASE),
            re.compile(r"C:\\Us" + r"ers\\[A-Za-z0-9_.-]+\\"),
            re.compile(r"/ho" + r"me/[a-z0-9_-]{3,}/"),
            re.compile(r"/dev/nvme\d+n\d+p\d+"),
        )
        for path in OWNED_FILES:
            txt = path.read_text(encoding="utf-8")
            cap = PROD_LOC_CAPS.get(path.name)
            if cap is not None:
                self.assertLessEqual(len(txt.splitlines()), cap, f"{path.name} exceeds {cap} LOC")
            tree = ast.parse(txt, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Attribute) and node.func.attr == "require_version":
                        args = [a.value for a in node.args if isinstance(a, ast.Constant)]
                        self.assertNotEqual(args, ["Gtk", "3.0"], f"Gtk 3.0 forbidden in {path.name}")
                    for kw in node.keywords:
                        if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                            self.fail(f"shell=True forbidden in {path.name}")
            low = txt.lower()
            if path.name != "test_os_control_ui.py":
                for bad_hex in banned_purple:
                    self.assertNotIn(bad_hex, low, f"Banned purple {bad_hex} in {path.name}")
            for pat in leak_pats:
                self.assertIsNone(pat.search(txt), f"Leak pattern {pat.pattern} found in {path.name}")
        gtk_win_src = (REPO_ROOT / "desktop" / "daehan_solace" / "gtk_window.py").read_text(encoding="utf-8")
        self.assertIn("OS 관제 콘솔 열기", gtk_win_src)
        self.assertIn("OS 관제 및 설정", gtk_win_src)

    def test_7_model_hub_endpoints_and_controller_switch(self) -> None:
        self.assertEqual(console_models_url("http://127.0.0.1:8080/"), "http://127.0.0.1:8080/ui#models")
        bus_state = _OsBusServerState(profile="desktop")
        srv, url = _start_os_bus_server(bus_state)
        opened: list[str] = []
        try:
            cli = OsControlClient(base_url=url, timeout_s=2.0)
            self.assertEqual(cli.models_hub_url(), f"{url}/ui#models")
            r_l = cli.list_loaded_models()
            self.assertTrue(r_l.ok and r_l.data["data"][0]["id"] == "Qwen4-35B-A3B")
            r_reg = cli.list_registry_models()
            self.assertTrue(r_reg.ok and r_reg.data["pinned_model_id"] == "qwen4-35b")
            r_scan = cli.scan_models("/models/inbox")
            self.assertTrue(r_scan.ok and r_scan.data["discovered_count"] == 1)
            r_ins = cli.inspect_model("/models/inbox/demo.gguf")
            self.assertTrue(r_ins.ok and r_ins.data["valid"] and r_ins.data["format"] == "GGUF")
            r_imp = cli.start_model_import({"input_path": "/models/inbox/demo.gguf", "output_dir": "/models/out", "mode": "mmap"})
            self.assertTrue(r_imp.ok and r_imp.status == 202 and r_imp.data["status"] == "running")
            r_busy = cli.start_model_import({"input_path": "/models/inbox/demo.gguf", "output_dir": "/models/out2"})
            self.assertEqual((r_busy.ok, r_busy.status, r_busy.error_code), (False, 409, "conversion_busy"))
            r_jobs = cli.list_model_jobs()
            self.assertTrue(r_jobs.ok and r_jobs.data["busy"] and len(r_jobs.data["jobs"]) == 1)
            r_pin = cli.pin_model("scanned/gguf model")
            self.assertTrue(r_pin.ok and r_pin.data["pinned_model_id"] == "scanned/gguf model")
            r_rm = cli.remove_model_entry("scanned/gguf model")
            self.assertTrue(r_rm.ok and r_rm.data["removed"] and r_rm.data["disk_deleted"] is False)
            self.assertEqual(cli.scan_models("").status, 422)

            ctrl = OsControlPanelController(client=cli, sim=False, url_opener=lambda u: (opened.append(u), True)[1])
            st = ctrl.refresh_all()
            self.assertEqual((st.active_model_id, len(st.registry_models)), ("Qwen4-35B-A3B", 1))
            self.assertTrue(ctrl.switch_model("/models/qwen4-next").ok and ctrl.state.active_model_id == "qwen4-next")
            self.assertIn("qwen4-next", ctrl.state.model_summary_ko())
            self.assertTrue(ctrl.unload_active_model().ok and ctrl.state.active_model_id is None)
            self.assertEqual(ctrl.open_models_hub(), (True, f"{url}/ui#models"))
            self.assertEqual(opened, [f"{url}/ui#models"])
        finally:
            srv.shutdown(); srv.server_close()

    def test_8_wave1_delete_files_game_mode_and_os_events(self) -> None:
        bus_state = _OsBusServerState(profile="desktop")
        srv, url = _start_os_bus_server(bus_state)
        try:
            cli = OsControlClient(base_url=url, timeout_s=2.0)
            self.assertTrue(cli.scan_models("/models/inbox").ok)
            for bad_id, bad_confirm in (("", ""), ("qwen4-35b", ""), ("qwen4-35b", "   "), ("qwen4-35b", "wrong"), ("qwen4-35b", "qwen4-35b ")):
                r_mis = cli.delete_model_files(bad_id, bad_confirm)
                self.assertEqual((r_mis.ok, r_mis.connected, r_mis.status, r_mis.error_code), (False, False, 422, "confirm_id_mismatch"))
            self.assertIn("qwen4-35b", bus_state.registry_entries)

            bus_state.registry_entries["Qwen4-35B-A3B"] = {"id": "Qwen4-35B-A3B", "path": "/models/active", "format": "DHHOT002", "model_size_bytes": 1024}
            r_loaded = cli.delete_model_files("Qwen4-35B-A3B", "Qwen4-35B-A3B")
            self.assertEqual((r_loaded.ok, r_loaded.status, r_loaded.error_code), (False, 409, "model_currently_loaded"))
            r_del = cli.delete_model_files("scanned/gguf model", "scanned/gguf model")
            self.assertTrue(r_del.ok and r_del.data["removed"] and r_del.data["files_deleted"])
            self.assertEqual(r_del.data["freed_bytes"], 4_294_967_296)
            self.assertNotIn("scanned/gguf model", bus_state.registry_entries)

            self.assertEqual(cli.set_game_mode("true").error_code, "invalid_enabled")  # type: ignore[arg-type]
            r_gm0 = cli.get_game_mode()
            self.assertTrue(r_gm0.ok and r_gm0.data["enabled"] is False and r_gm0.data["active_reserve_pct"] == 12.0)
            self.assertTrue(cli.set_idle_dial(45.0).ok)
            r_gm_on = cli.set_game_mode(True)
            self.assertTrue(r_gm_on.ok and r_gm_on.data["enabled"] is True)
            self.assertEqual((r_gm_on.data["active_reserve_pct"], r_gm_on.data["saved_pre_game_reserve_pct"]), (80.0, 45.0))
            r_gm_off = cli.set_game_mode(False)
            self.assertTrue(r_gm_off.ok and r_gm_off.data["enabled"] is False and r_gm_off.data["active_reserve_pct"] == 45.0)

            r_ev = cli.list_os_events()
            self.assertTrue(r_ev.ok and r_ev.data["count"] >= 4)
            self.assertTrue(any(e["category"] == "game_mode" and "80%" in e["message_ko"] for e in r_ev.data["events"]))
            ctrl = OsControlPanelController(client=cli, sim=True)
            st = ctrl.refresh_all()
            self.assertTrue(st.connected and not st.game_mode_active and st.saved_pre_game_reserve_pct == 45.0 and len(st.events) >= 4)
            self.assertTrue(ctrl.toggle_game_mode().ok)
            self.assertTrue(ctrl.state.game_mode_active and ctrl.state.reserve_pct == 80.0 and "게임 80%" in ctrl.state.compact_idle_pill_text())
            self.assertTrue(ctrl.refresh_events().ok and len(ctrl.state.events) >= 5)
            self.assertTrue(ctrl.toggle_game_mode().ok and not ctrl.state.game_mode_active and ctrl.state.reserve_pct == 45.0)
        finally:
            srv.shutdown(); srv.server_close()

    def test_9_wave15_os_settings_and_fs_browse_mkdir(self) -> None:
        # 1. OsSettings defaults, backward-compatible parsing, serialization, and validation
        legacy = {"reserve_pct": 45.0, "idle_timeout_secs": 120, "guard_mode": "audit", "language": "en"}
        parsed = OsSettings.from_dict(legacy)
        self.assertEqual((parsed.font_scale_pct, parsed.high_contrast, parsed.reduce_motion), (100, False, False))
        self.assertEqual((parsed.screen_reader_hints, parsed.keyboard_hints, parsed.ubuntu_a11y_sync), (True, True, True))
        self.assertEqual(parsed.sleep_excluded_apps, [])
        self.assertEqual(parsed.validate(), (True, None))
        dumped = parsed.to_dict()
        self.assertEqual((dumped["font_scale_pct"], dumped["ubuntu_a11y_sync"], dumped["language"]), (100, True, "en"))

        for bad_cfg in (
            OsSettings(font_scale_pct=99),
            OsSettings(font_scale_pct=151),
            OsSettings(font_scale_pct=True),  # type: ignore[arg-type]
            OsSettings(sleep_excluded_apps=[f"app-{i}" for i in range(33)]),
            OsSettings(sleep_excluded_apps=["x" * 65]),
            OsSettings(sleep_excluded_apps=["bad\x07app"]),
        ):
            self.assertFalse(bad_cfg.validate()[0], f"expected invalid OsSettings: {bad_cfg}")

        # 2. Loopback browse_fs + URL-encoding + filter semantics + mkdir_fs guards
        bus_state = _OsBusServerState(profile="desktop")
        srv, url = _start_os_bus_server(bus_state)
        try:
            cli = OsControlClient(base_url=url, timeout_s=2.0)
            self.assertEqual(cli.browse_fs("/models", "bogus").error_code, "invalid_filter")
            self.assertEqual(cli.browse_fs("/models/\x00bad", "all").error_code, "invalid_path")

            r_all = cli.browse_fs("", "all")
            self.assertTrue(r_all.ok and r_all.data["current_path"] == "/models/inbox" and len(r_all.data["entries"]) == 3)
            r_dir = cli.browse_fs("/models/내 모델 폴더", "dir")
            self.assertTrue(r_dir.ok and all(e["kind"] == "dir" for e in r_dir.data["entries"]))
            raw_qs, dec_path, dec_flt = bus_state.seen_browse_queries[-1]
            self.assertIn("%20", raw_qs)
            self.assertEqual((dec_path, dec_flt), ("/models/내 모델 폴더", "dir"))

            r_mod = cli.browse_fs("/models/inbox", "model")
            self.assertTrue(r_mod.ok and all(e["kind"] == "dir" or e["is_model_hint"] for e in r_mod.data["entries"]))
            r_sym = cli.browse_fs("/models/symlink_trap", "all")
            self.assertEqual((r_sym.ok, r_sym.connected, r_sym.status, r_sym.error_code), (False, True, 403, "symlink_traversal_forbidden"))

            for bad_name in ("", ".", "..", "a/b", "a\\b", "bad\x1fname"):
                r_bad = cli.mkdir_fs("/models/inbox", bad_name)
                self.assertEqual((r_bad.ok, r_bad.status, r_bad.error_code), (False, 422, "invalid_name"))
            r_denied = cli.mkdir_fs("/etc", "nope")
            self.assertEqual((r_denied.ok, r_denied.status, r_denied.error_code), (False, 403, "path_outside_authorized_root"))
            r_mk = cli.mkdir_fs("/models/inbox", "qwen_out")
            self.assertTrue(r_mk.ok and r_mk.status == 201 and r_mk.data["created_path"] == "/models/inbox/qwen_out")
            r_after = cli.browse_fs("/models/inbox", "dir")
            self.assertTrue(any(e["path"] == "/models/inbox/qwen_out" for e in r_after.data["entries"]))
        finally:
            srv.shutdown(); srv.server_close()

    def test_10_wave15_ext_picker_a11y_sync_css_and_gtk4_panel(self) -> None:
        # 1. Native GTK4 FileDialog path (select_folder / open / cancel)
        class _FakeGFile:
            def __init__(self, path: str) -> None: self._path = path
            def get_path(self) -> str: return self._path

        class _FakeGio:
            class File:
                @staticmethod
                def new_for_path(p: str) -> _FakeGFile: return _FakeGFile(p)

        dialog_log: list[tuple[str, str | None]] = []

        class _FakeFileDialog:
            def __init__(self) -> None: self.init_dir: str | None = None; self.cancel = False
            def set_title(self, _t: str) -> None: pass
            def set_initial_folder(self, gfile: _FakeGFile) -> None: self.init_dir = gfile.get_path()
            def select_folder(self, _parent: Any, _cancellable: Any, cb: Any) -> None:
                dialog_log.append(("select_folder", self.init_dir)); cb(self, "res-dir")
            def select_folder_finish(self, _res: Any) -> _FakeGFile:
                if self.cancel: raise RuntimeError("Dismissed")
                return _FakeGFile("/models/picked-dir")
            def open(self, _parent: Any, _cancellable: Any, cb: Any) -> None:
                dialog_log.append(("open", self.init_dir)); cb(self, "res-file")
            def open_finish(self, _res: Any) -> _FakeGFile:
                return _FakeGFile("/models/picked.gguf")

        class _FakeGtkWithDialog(_FakeGtkModule):
            FileDialog = _FakeFileDialog

        picked: list[str] = []
        r_nat_dir = open_native_or_api_picker(None, "dir", "/models/start", None, picked.append, gtk_mod=_FakeGtkWithDialog, gio_mod=_FakeGio)
        r_nat_file = open_native_or_api_picker(None, "model", "/models/start/a.gguf", None, picked.append, gtk_mod=_FakeGtkWithDialog, gio_mod=_FakeGio)
        self.assertEqual((r_nat_dir["backend"], r_nat_dir["mode"], r_nat_dir["selected"]), ("gtk4_file_dialog", "select_folder", "/models/picked-dir"))
        self.assertEqual((r_nat_file["backend"], r_nat_file["mode"], r_nat_file["selected"]), ("gtk4_file_dialog", "open", "/models/picked.gguf"))
        self.assertEqual(picked, ["/models/picked-dir", "/models/picked.gguf"])
        self.assertEqual(dialog_log[0][0], "select_folder"); self.assertEqual(dialog_log[1][0], "open")

        class _CancelDialog(_FakeFileDialog):
            def __init__(self) -> None: super().__init__(); self.cancel = True
        class _CancelGtk(_FakeGtkModule):
            FileDialog = _CancelDialog
        cancel_picks: list[str] = []
        r_cancel = open_native_or_api_picker(None, "dir", "", None, cancel_picks.append, gtk_mod=_CancelGtk)
        self.assertTrue(r_cancel["ok"] and r_cancel["selected"] is None and cancel_picks == [])
        self.assertFalse(open_native_or_api_picker(None, "dir", "", None, None, gtk_mod=_FakeGtkModule)["ok"])

        # 2. Ubuntu a11y sync command builder (zero sudo, zero shell=True)
        cfg = OsSettings(font_scale_pct=125, high_contrast=True, reduce_motion=True)
        cmd_dry = build_ubuntu_a11y_sync_command(cfg, "theme/ubuntu-defaults/apply_ubuntu_defaults.sh", dry_run=True)
        self.assertEqual(cmd_dry, [
            "bash", "theme/ubuntu-defaults/apply_ubuntu_defaults.sh", "--a11y-only",
            "--font-scale", "1.25", "--high-contrast", "1", "--reduce-motion", "1", "--dry-run",
        ])
        cmd_live = build_ubuntu_a11y_sync_command({"font_scale_pct": 100, "high_contrast": False, "reduce_motion": False}, "apply.sh", dry_run=False)
        self.assertEqual(cmd_live, ["bash", "apply.sh", "--a11y-only", "--font-scale", "1.00", "--high-contrast", "0", "--reduce-motion", "0"])
        self.assertNotIn("sudo", cmd_dry); self.assertNotIn("sudo", cmd_live)
        with self.assertRaises(ValueError):
            build_ubuntu_a11y_sync_command({"font_scale_pct": 200}, "apply.sh")
        with self.assertRaises(ValueError):
            build_ubuntu_a11y_sync_command(cfg, "")
        skip_res = run_ubuntu_a11y_sync(cfg, script_path="__nonexistent__/apply_ubuntu_defaults.sh", dry_run=True)
        self.assertTrue(skip_res["skipped"] and not skip_res["ok"])

        # 3. apply_panel_a11y_css class transitions + None safety
        w = _FakeWidget()
        applied = apply_panel_a11y_css(w, cfg)
        self.assertEqual(set(applied), {"daehan-scale-125", "daehan-high-contrast", "daehan-reduce-motion"})
        self.assertTrue({"daehan-scale-125", "daehan-high-contrast", "daehan-reduce-motion"}.issubset(w.css_classes))
        apply_panel_a11y_css(w, OsSettings(font_scale_pct=100, high_contrast=False, reduce_motion=False))
        self.assertIn("daehan-scale-100", w.css_classes)
        for removed in ("daehan-scale-125", "daehan-high-contrast", "daehan-reduce-motion"):
            self.assertNotIn(removed, w.css_classes)
        self.assertIn("daehan-scale-125", apply_panel_a11y_css(None, cfg))

        # 4. Full GTK4 panel wiring: 3x 찾아보기 fallback + 접근성 및 우분투 연동 persistence + CSS sync
        bus_state = _OsBusServerState(profile="desktop")
        srv, url = _start_os_bus_server(bus_state)
        try:
            ctrl = OsControlPanelController(base_url=url, timeout_s=2.0, sim=True)
            ctrl.refresh_all()
            self.assertEqual(ctrl.update_a11y_settings(font_scale_pct=200).error_code, "invalid_font_scale_pct")
            built = build_os_control_panel_gtk(ctrl, gtk_mod=_FakeGtkModule, glib_mod=None, pango_mod=_FakePangoModule)
            self.assertIsNotNone(built)
            assert built is not None
            panel, _refresh = built
            widgets = _walk_widgets(panel)
            browse_btns = [wd for wd in widgets if wd.label == "찾아보기"]
            self.assertEqual(len(browse_btns), 3)
            for b in browse_btns:
                b.emit("clicked")
            self.assertEqual(ctrl.state.scan_dir_path, "/models/inbox")
            self.assertEqual(ctrl.state.import_source_path, "/models/inbox/qwen4-iq4xs.gguf")
            self.assertEqual(ctrl.state.export_output_path, "/models/inbox")

            self.assertTrue(any(wd.label == "접근성 및 우분투 연동" for wd in widgets))
            btn_125 = next(wd for wd in widgets if wd.label == "125%")
            btn_hc = next(wd for wd in widgets if wd.label == "고대비")
            btn_rm = next(wd for wd in widgets if wd.label == "동작 줄이기")
            btn_sr = next(wd for wd in widgets if wd.label == "스크린 리더 힌트")
            btn_kb = next(wd for wd in widgets if wd.label == "키보드 힌트")
            btn_ub = next(wd for wd in widgets if wd.label == "우분투 접근성 연동")

            btn_125.emit("clicked"); btn_hc.emit("clicked"); btn_rm.emit("clicked")
            btn_sr.emit("clicked"); btn_kb.emit("clicked"); btn_ub.emit("clicked")
            self.assertEqual((ctrl.state.font_scale_pct, ctrl.state.high_contrast, ctrl.state.reduce_motion), (125, True, True))
            self.assertEqual((ctrl.state.screen_reader_hints, ctrl.state.keyboard_hints, ctrl.state.ubuntu_a11y_sync), (False, False, False))
            self.assertEqual(bus_state.settings["font_scale_pct"], 125)
            self.assertTrue(bus_state.settings["high_contrast"] and bus_state.settings["reduce_motion"])
            self.assertTrue({"daehan-scale-125", "daehan-high-contrast", "daehan-reduce-motion"}.issubset(panel.css_classes))
            self.assertIn("active", btn_125.css_classes); self.assertIn("active", btn_hc.css_classes)
            self.assertNotIn("active", btn_ub.css_classes)
        finally:
            srv.shutdown(); srv.server_close()


if __name__ == "__main__":
    unittest.main()
