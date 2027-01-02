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
    MAX_IDLE_TIMEOUT_SECS,
    MAX_RESERVE_PCT,
    MIN_IDLE_TIMEOUT_SECS,
    MIN_RESERVE_PCT,
    OsControlClient,
    console_models_url,
    console_ui_url,
    validate_idle_dial_bounds,
)
from desktop.daehan_solace.os_control_panel import (
    IDLE_DIAL_PRESETS,
    OsControlPanelController,
    build_os_control_panel_gtk,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OWNED_FILES = (
    REPO_ROOT / "desktop" / "daehan_solace" / "os_control_client.py",
    REPO_ROOT / "desktop" / "daehan_solace" / "os_control_panel.py",
    REPO_ROOT / "desktop" / "daehan_solace" / "client.py",
    REPO_ROOT / "desktop" / "daehan_solace" / "gtk_window.py",
    REPO_ROOT / "desktop" / "daehan_solace" / "floating_bar.py",
    REPO_ROOT / "tests" / "test_os_control_ui.py",
)


def _default_settings(profile: str) -> dict[str, Any]:
    return {
        "reserve_pct": 12.0, "idle_timeout_secs": 180, "lease_pinned": False, "power_deepsleep_sec": 600,
        "guard_mode": "enforce" if profile == "saebyeok" else "audit", "max_parallel_workspaces": 8,
        "seat0_human_preempt": True, "fovea_diff_threshold": 12, "fovea_max_tiles": 48,
        "auto_sleep_enabled": True, "sleep_tbw_cap_gb": 16, "kv_quant_mode": "rht_int8",
        "theme_orientation": "landscape", "language": "ko",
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
        self.registry_entries: dict[str, dict[str, Any]] = {"qwen4-35b": {"id": "qwen4-35b", "path": "/models/qwen4", "format": "DHHOT002", "quantization": "IQ4_XS"}}
        self.pinned_model_id: str | None = "qwen4-35b"
        self.model_jobs: list[dict[str, Any]] = []
        self.model_job_busy: bool = False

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
            if not self._check_auth():
                return
            route = urlparse.urlsplit(self.path).path
            with state.lock:
                if route == "/v1/os/settings":
                    self._send(200, {
                        "settings": dict(state.settings),
                        "profile": state.profile,
                        "schema_bounds": {"reserve_pct": [12.0, 80.0], "idle_timeout_secs": [5, 86400]},
                        "live": {
                            "arbiter": state.arbiter_snapshot(),
                            "guard": {"mode": state.guard_mode, "profile": state.profile, "audit_count": state.guard_audit_count},
                            "workspaces_count": len(state.workspaces),
                            "ports_count": len(state.ports),
                        },
                    })
                elif route == "/v1/os/arbiter":
                    self._send(200, state.arbiter_snapshot())
                elif route == "/v1/os/guard":
                    self._send(200, {"mode": state.guard_mode, "profile": state.profile, "audit_count": state.guard_audit_count, "audit_events": []})
                elif route == "/v1/os/workspaces":
                    items = [dict(state.workspaces[k]) for k in sorted(state.workspaces)]
                    self._send(200, {"workspaces": items, "count": len(items), "max_workspaces": 8})
                elif route == "/v1/os/ports":
                    self._send(200, {"ports": list(state.ports), "count": len(state.ports)})
                elif route == "/v1/os/apps":
                    self._send(200, {"surfaces": list(state.apps), "count": len(state.apps)})
                elif route == "/v1/models":
                    self._send(200, {"object": "list", "data": list(state.loaded_models)})
                elif route == "/v1/os/models":
                    self._send(200, {"registry_path": ".tmp/registry.json", "pinned_model_id": state.pinned_model_id, "entries": list(state.registry_entries.values()), "active_jobs": list(state.model_jobs)})
                elif route == "/v1/os/models/jobs":
                    self._send(200, {"busy": state.model_job_busy, "jobs": list(state.model_jobs)})
                else:
                    self._err(404, "not_found", f"unknown route {route}")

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
                    for k in ("lease_pinned", "power_deepsleep_sec", "max_parallel_workspaces", "fovea_diff_threshold", "fovea_max_tiles", "auto_sleep_enabled", "sleep_tbw_cap_gb", "kv_quant_mode", "theme_orientation", "language"):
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
                    state.registry_entries["scanned/gguf model"] = {"id": "scanned/gguf model", "path": f"{sdir}/demo.gguf", "format": "GGUF", "quantization": "Q4_K"}
                    self._send(200, {"scanned_dir": sdir, "discovered_count": 1, "entries": list(state.registry_entries.values())})
                elif route == "/v1/os/models/inspect":
                    self._send(200, {"path": str(body.get("path") or ""), "format": "GGUF", "arch_family": "qwen3moe", "num_layers": 40, "experts_per_layer": 128, "quantization": "IQ4_XS", "valid": True, "detail": "ok"})
                elif route == "/v1/os/models/import":
                    if state.model_job_busy:
                        self._err(409, "conversion_busy", "a model conversion job is already running")
                        return
                    state.model_job_busy = True
                    job = {"job_id": len(state.model_jobs) + 1, "status": "running", "kind": str(body.get("kind") or "llm"), "mode": str(body.get("mode") or "mmap"), "input_path": str(body.get("input_path") or ""), "output_dir": str(body.get("output_dir") or ""), "elapsed_ms": 12, "summary": "", "error": None}
                    state.model_jobs.append(job)
                    self._send(202, job)
                elif route == "/v1/os/models/pin":
                    mid = str(body.get("id") or "")
                    if mid not in state.registry_entries:
                        self._err(404, "model_not_found", f"unknown model {mid}")
                        return
                    state.pinned_model_id = mid
                    self._send(200, {"pinned_model_id": mid})
                else:
                    self._err(404, "not_found", f"unknown route {route}")

        def do_DELETE(self) -> None:
            if not self._check_auth():
                return
            parsed = urlparse.urlsplit(self.path)
            qs = urlparse.parse_qs(parsed.query)
            if parsed.path == "/v1/os/models":
                mid = (qs.get("id") or [""])[0]
                if not mid:
                    self._err(422, "missing_id", "query id required")
                    return
                with state.lock:
                    removed = state.registry_entries.pop(mid, None) is not None
                    if removed and state.pinned_model_id == mid:
                        state.pinned_model_id = None
                self._send(200 if removed else 404, {"removed": removed, "id": mid, "disk_deleted": False})
                return
            if parsed.path != "/v1/os/workspaces":
                self._err(404, "not_found", "unknown route")
                return
            ws_id = int((qs.get("id") or ["0"])[0])
            with state.lock:
                closed = state.workspaces.pop(ws_id, None) is not None
                rem = len(state.workspaces)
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

        for bad_rp, bad_to in (
            (11.9, None),
            (80.1, None),
            (float("nan"), 180),
            (float("inf"), 180),
            (True, 180),
            (45.0, 4),
            (45.0, 86_401),
            (45.0, False),
        ):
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
                self.assertEqual(r_get.data["settings"]["reserve_pct"], 12.0)
                self.assertEqual(r_get.data["profile"], "desktop")

                r_upd = client.update_settings({"reserve_pct": 45.0, "idle_timeout_secs": 90, "fovea_max_tiles": 32})
                self.assertTrue(r_upd.ok and r_upd.status == 200)
                self.assertEqual(r_upd.data["settings"]["reserve_pct"], 45.0)
                self.assertEqual(r_upd.data["settings"]["fovea_max_tiles"], 32)

                r_rst = client.reset_settings()
                self.assertTrue(r_rst.ok and r_rst.data["settings"]["reserve_pct"] == 12.0)

                r_arb0 = client.get_arbiter()
                self.assertTrue(r_arb0.ok and r_arb0.data["reserve_pct"] == 12.0)

                r_dial = client.set_idle_dial(60.0, idle_timeout_secs=120)
                self.assertTrue(r_dial.ok and r_dial.connected)
                self.assertEqual(r_dial.data["reserve_pct"], 60.0)
                self.assertEqual(r_dial.data["idle_timeout_secs"], 120)
                self.assertTrue(r_dial.data["ssd_tier3_prefetch_active"])
                self.assertFalse(r_dial.data["ssd_tier3_attached"])

                r_bad_dial = client.set_idle_dial(5.0)
                self.assertFalse(r_bad_dial.ok)
                self.assertEqual(r_bad_dial.status, 422)

                r_g0 = client.get_guard()
                self.assertTrue(r_g0.ok and r_g0.data["mode"] == "audit")
                r_g1 = client.set_guard_mode("enforce")
                self.assertTrue(r_g1.ok and r_g1.data["mode"] == "enforce")
                r_g2 = client.set_guard_mode("off")
                self.assertTrue(r_g2.ok and r_g2.data["mode"] == "off")

                r_ws0 = client.list_workspaces()
                self.assertTrue(r_ws0.ok and r_ws0.data["count"] == 0)
                r_w1 = client.create_workspace("build-runner")
                r_w2 = client.create_workspace("test-runner")
                self.assertTrue(r_w1.ok and r_w1.status == 201 and r_w1.data["id"] == 1)
                self.assertTrue(r_w2.ok and r_w2.status == 201 and r_w2.data["id"] == 2)

                r_pin = client.send_parallel_input(
                    [
                        {"workspace_id": 1, "op": "send_line", "text": "cargo check"},
                        {"workspace_id": 2, "op": "send_line", "text": "pytest"},
                    ],
                    seat0_human_active=True,
                )
                self.assertTrue(r_pin.ok and r_pin.data["seat0_human_active"])
                self.assertEqual(len(r_pin.data["results"]), 2)
                self.assertEqual(r_pin.data["results"][0]["output"], "echo:cargo check")

                r_cl = client.close_workspace(1)
                self.assertTrue(r_cl.ok and r_cl.data["closed"] and r_cl.data["remaining_workspaces"] == 1)

                r_ports = client.list_ports()
                self.assertTrue(r_ports.ok and r_ports.data["count"] == 1 and r_ports.data["ports"][0]["local_port"] == 8080)
                r_apps = client.list_apps()
                self.assertTrue(r_apps.ok and r_apps.data["count"] == 1 and r_apps.data["surfaces"][0]["title"] == "Ghostty")
        finally:
            srv.shutdown()
            srv.server_close()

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
            client.get_settings(),
            client.update_settings({"reserve_pct": 45.0}),
            client.reset_settings(),
            client.get_arbiter(),
            client.set_idle_dial(45.0),
            client.get_guard(),
            client.set_guard_mode("audit"),
            client.list_workspaces(),
            client.create_workspace("offline-ws"),
            client.close_workspace(1),
            client.send_parallel_input([{"workspace_id": 1, "op": "send_line", "text": "x"}]),
            client.list_ports(),
            client.list_apps(),
        ):
            self.assertFalse(resp.ok)
            self.assertFalse(resp.connected)
            self.assertEqual(resp.status, 0)
            self.assertIsNotNone(resp.error)

        ctrl = OsControlPanelController(client=client, sim=True)
        st = ctrl.refresh_all()
        self.assertFalse(st.connected)
        self.assertIsNone(st.live_vram_free_mib)
        self.assertIsNone(st.active_vq_chunks)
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
            btn_off = next(w for w in widgets if w.label == "해제 (Off)")
            btn_45 = next(w for w in widgets if w.label == IDLE_DIAL_PRESETS[1][1])
            self.assertFalse(btn_off.sensitive)
            btn_45.emit("clicked")
            self.assertEqual(ctrl.state.reserve_pct, 45.0)
            self.assertIn("active", btn_45.css_classes)
            btn_console.emit("clicked")
            btn_models.emit("clicked")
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

        # Hard invariants on all owned files: <= 700 LOC, zero leaks, zero purple hexes, zero Gtk 3.0
        banned_purple = ("#a855f7", "#d946ef", "#ec4899", "#ff00ff", "#8b5cf6", "#9333ea")
        leak_pats = (
            re.compile(r"A" + r"GPL", re.IGNORECASE),
            re.compile(r"C:\\Us" + r"ers\\[A-Za-z0-9_.-]+\\"),
            re.compile(r"/ho" + r"me/[a-z0-9_-]{3,}/"),
            re.compile(r"/dev/nvme\d+n\d+p\d+"),
        )
        for path in OWNED_FILES:
            txt = path.read_text(encoding="utf-8")
            self.assertLessEqual(len(txt.splitlines()), 700, f"{path.name} exceeds 700 LOC")
            tree = ast.parse(txt, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "require_version":
                    args = [a.value for a in node.args if isinstance(a, ast.Constant)]
                    self.assertNotEqual(args, ["Gtk", "3.0"], f"Gtk 3.0 forbidden in {path.name}")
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
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
