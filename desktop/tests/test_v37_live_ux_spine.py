# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Unmocked E2-Spine tests for DAEHAN Solace v3.7 Live UX:
1. Daemon offline classification, VRAM guard, and auto-recovery.
2. Multi-monitor active selection, static-frame DHSENS02 caching, and monitor-switch re-crop.
3. Single-path ASCII URL TypeText routing + external window focus restoration.
4. Voice vs text TTS reply policy + spoken-challenge digit scrubbing.
5. Cursor overlay state synchronization + GTK4 floating bar/theme isolation.
"""
from __future__ import annotations

import ast
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest

from desktop.daehan_solace.actuator import SimBackend, SolaceActuator
from desktop.daehan_solace.controller import SolaceAppController
from desktop.daehan_solace.daemon_ctl import select_active_monitor_index, start_daehand_user_service
from desktop.daehan_solace.eye import FrameChangeDetector
from desktop.daehan_solace.gtk_theme import (
    NAJEON_GTK4_CSS,
    get_gtk4_window_xid,
    position_gtk4_floating_bar_on_x11,
)
from desktop.daehan_solace.models import (
    DesktopExecOp,
    ElementRef,
    MonitorRect,
    MotionProfile,
    SafetyState,
    SolaceMode,
    SolaceStatus,
    UiState,
)
from desktop.daehan_solace.overlay import OverlayController
from desktop.daehan_solace.overlay_math import format_slot_pill_text
from desktop.daehan_solace.sensory_ring_writer import SENSORY_MULTI_RING_FILENAME
from desktop.daehan_solace.vision_capture import prepare_vlm_screen_attachment
from desktop.daehan_solace.voice import PipeWireVoicePipeline

DESKTOP_PKG = Path(__file__).resolve().parent.parent / "daehan_solace"


class _RecordingFocusBackend(SimBackend):
    """SimBackend with single-path `type_text` and external focus restoration tracking."""

    def __init__(self) -> None:
        super().__init__(initial_pos=(960, 540))
        self.typed_texts: list[tuple[str, bool]] = []
        self.focus_restore_count: int = 0

    def restore_external_window_focus(self) -> bool:
        self.focus_restore_count += 1
        self.events.append(("restore_focus", self.focus_restore_count))
        return True

    def type_text(self, text: str, password_field: bool = False) -> bool:
        self.typed_texts.append((text, password_field))
        self.events.append(("type_text", text))
        return True


def _start_loopback_server(handler_cls: type[BaseHTTPRequestHandler]) -> tuple[ThreadingHTTPServer, str]:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = int(srv.server_address[1])
    threading.Thread(target=srv.serve_forever, name="solace-test-http", daemon=True).start()
    return srv, f"http://127.0.0.1:{port}"


class TestV37LiveUxSpine(unittest.TestCase):
    """Cross-platform unmocked E2-Spine verification for DAEHAN Solace v3.7 Live UX."""

    def test_1_daemon_offline_vram_guard_and_auto_recovery(self) -> None:
        state: dict[str, object] = {"ready": False, "sensory_dir": "", "prewarm_hits": 0}

        class _OfflineBridge(BaseHTTPRequestHandler):
            def log_message(self, _f: str, *_a: object) -> None:
                pass

            def _send(self, code: int, obj: dict[str, object]) -> None:
                body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/v1/solace/status":
                    ready = bool(state["ready"])
                    self._send(200, {
                        "connected": True,
                        "ready": ready,
                        "model_id": "Qwen3.6-35B-A3B",
                        "vlm_capable": True,
                        "sensory_dir": state["sensory_dir"],
                        "error": "" if ready else "DAEMON_UNAVAILABLE",
                    })
                else:
                    self._send(404, {"error": "not_found"})

            def do_POST(self) -> None:
                _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                if self.path == "/v1/solace/prewarm":
                    state["prewarm_hits"] = int(state["prewarm_hits"]) + 1
                    self._send(503, {"error": "DAEMON_UNAVAILABLE"})
                elif self.path == "/v1/solace/plan":
                    self._send(503, {
                        "error": "DAEMON_UNAVAILABLE: INSECURE_PATH /tmp/daehan/ipc.ring (os error 2: No such file or directory)"
                    })
                else:
                    self._send(404, {"error": "not_found"})

        srv, url = _start_loopback_server(_OfflineBridge)
        prev_sensory_env = os.environ.get("DAEHAN_SENSORY_DIR")
        try:
            with tempfile.TemporaryDirectory() as td:
                sensory_path = Path(td) / "sensory"
                os.environ["DAEHAN_SENSORY_DIR"] = str(sensory_path)
                mons = MonitorRect.reference_dual(sim=True)
                ctrl = SolaceAppController(
                    bridge_url=url,
                    sim=False,
                    overlay=OverlayController(mons, sim=True),
                    actuator=SolaceActuator(monitors=mons, sim=True),
                    voice=PipeWireVoicePipeline(),
                )
                ctrl.monitors = mons
                ctrl._luma_capture_fn = lambda: (bytes([80, 90, 100]) * (16 * 9), 16, 9, 3)
                try:
                    st = ctrl.refresh_status()
                    self.assertTrue(st.connected)
                    self.assertEqual(ctrl.safety_state, SafetyState.DISCONNECTED)
                    self.assertTrue(ctrl.is_daemon_offline())

                    self.assertIsNone(ctrl.prewarm_current_screen())
                    self.assertEqual(state["prewarm_hits"], 0)

                    p_before = ctrl.prewarm_gate.p_stable
                    self.assertIsNone(ctrl.submit_goal("크롬 열어줘"))
                    combined = f"{ctrl.status_headline_ko} {ctrl.status_detail_ko}"
                    self.assertNotIn("INSECURE_PATH", combined)
                    self.assertIn("데몬", combined)
                    self.assertAlmostEqual(ctrl.prewarm_gate.p_stable, p_before, places=6)

                    called_cmds: list[list[str]] = []

                    def _low_vram_runner(cmd: list[str], **_kw: object) -> SimpleNamespace:
                        called_cmds.append(list(cmd))
                        return SimpleNamespace(returncode=0, stdout="4096, 12288\n", stderr="")

                    vram_res = start_daehand_user_service(min_free_vram_mib=8000, runner=_low_vram_runner)
                    self.assertFalse(vram_res.ok)
                    self.assertEqual(vram_res.vram_free_mib, 4096)
                    self.assertIn("VRAM", vram_res.headline_ko)
                    self.assertTrue(all(cmd[0] == "nvidia-smi" for cmd in called_cmds))

                    sensory_path.mkdir()
                    state["ready"] = True
                    state["sensory_dir"] = str(sensory_path)
                    ctrl.refresh_status()
                    self.assertEqual(ctrl.safety_state, SafetyState.NORMAL)
                    self.assertFalse(ctrl.is_daemon_offline())
                    self.assertEqual(ctrl.sensory_dir, sensory_path)
                finally:
                    ctrl.close()
        finally:
            if prev_sensory_env is None:
                os.environ.pop("DAEHAN_SENSORY_DIR", None)
            else:
                os.environ["DAEHAN_SENSORY_DIR"] = prev_sensory_env
            srv.shutdown()
            srv.server_close()

    def test_2_multimonitor_selection_static_cache_and_recrop(self) -> None:
        dual_hd = [
            MonitorRect("DP-4", 0, 0, 1920, 1080, is_primary=True),
            MonitorRect("HDMI-0", 1920, 0, 1920, 1080, is_primary=False),
        ]
        self.assertEqual(select_active_monitor_index(dual_hd, active_window_bounds=(2100, 100, 800, 600)), 1)
        self.assertEqual(select_active_monitor_index(dual_hd, active_window_bounds=(100, 120, 800, 600)), 0)
        self.assertEqual(select_active_monitor_index(dual_hd, cursor_pos=(2500, 400)), 1)

        mons = [
            MonitorRect("DP-4", 0, 0, 64, 36, is_primary=True),
            MonitorRect("HDMI-0", 64, 0, 64, 36, is_primary=False),
        ]
        full_w, full_h = 128, 36
        frame = bytearray(full_w * full_h * 3)
        for y in range(full_h):
            for x in range(full_w):
                off = (y * full_w + x) * 3
                frame[off : off + 3] = b"\x10\xc8\x20" if x < 64 else b"\xdc\x28\x10"
        static_capture = lambda: (bytes(frame), full_w, full_h, 3)

        safe_elems = [ElementRef(1, "chrome", "push button", "새 탭", (12, 8, 24, 16))]
        detector = FrameChangeDetector()
        with tempfile.TemporaryDirectory() as td:
            sdir = Path(td)
            t1 = prepare_vlm_screen_attachment(
                mons, safe_elems, enabled=True, sim=True, detector=detector,
                sensory_dir=sdir, capture_fn=static_capture, target_monitor_idx=0,
            )
            self.assertEqual(t1, ("sensory://screen", 0, "sensory://screen"))
            self.assertTrue((sdir / SENSORY_MULTI_RING_FILENAME).is_file())

            t2 = prepare_vlm_screen_attachment(
                mons, safe_elems, enabled=True, sim=True, detector=detector,
                sensory_dir=sdir, capture_fn=static_capture, target_monitor_idx=0,
            )
            self.assertEqual(t2, ("sensory://screen", 0, "sensory://screen_cached"))

            t3 = prepare_vlm_screen_attachment(
                mons, safe_elems, enabled=True, sim=True, detector=detector,
                sensory_dir=sdir, capture_fn=static_capture, target_monitor_idx=1,
            )
            self.assertEqual(t3, ("sensory://screen", 1, "sensory://screen"))

    def test_3_single_path_ascii_url_typetext_and_focus_restore(self) -> None:
        backend = _RecordingFocusBackend()
        mons = [MonitorRect("DP-4", 0, 0, 1920, 1080, is_primary=True)]
        actuator = SolaceActuator(
            monitors=mons, backend=backend, sim=True, sleeper_ms=lambda _ms: None,
        )
        try:
            url_text = "https://example.com/search?q=solace_v37"
            ops = [
                DesktopExecOp(op="TypeText", params={"text_utf8": url_text, "password_field": False}),
                DesktopExecOp(op="KeyCombo", params={"modifiers": [29], "keycode": 38}),
                DesktopExecOp(op="KeyTap", params={"keycode": 28}),
            ]
            rep = actuator.execute_ops(ops, SolaceMode.AUTONOMOUS, MotionProfile.INSTANT)
            self.assertEqual(rep.status, "OK")
            self.assertEqual(rep.executed_ops, 3)
            self.assertEqual(backend.typed_texts, [(url_text, False)])
            self.assertEqual(sum(1 for k, _ in backend.events if k == "type_char"), 0)
            self.assertEqual(backend.focus_restore_count, 3)

            ev_kinds = [k for k, _ in backend.events]
            for action_kind in ("type_text", "key_down"):
                idx = ev_kinds.index(action_kind)
                self.assertEqual(ev_kinds[idx - 1], "restore_focus")
        finally:
            actuator.close()

    def test_4_voice_vs_text_tts_reply_and_spoken_challenge_scrub(self) -> None:
        target_code = 73
        nonce_hex = "ab" * 16
        digest_hex = hashlib.sha256(b"voice-del").hexdigest()

        class _VoiceBridge(BaseHTTPRequestHandler):
            def log_message(self, _f: str, *_a: object) -> None:
                pass

            def _send(self, code: int, obj: dict[str, object]) -> None:
                body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
                if self.path != "/v1/solace/plan":
                    self._send(200, {"ok": True})
                    return
                if "삭제" in str(req.get("goal", "")):
                    self._send(200, {
                        "state": "AwaitingApproval",
                        "decision_tier": "L2",
                        "spoken_challenge_code": target_code,
                        "approval_nonce_hex": nonce_hex,
                        "approval_session_id": req["session_id"],
                        "action_digest_hex": digest_hex,
                        "approval_expires_unix_ms": 9_999_999_999_000,
                        "elapsed_ms": 12.0,
                        "plan": {
                            "plan_id": "p-del",
                            "session_id": req["session_id"],
                            "mode": "Autonomous",
                            "motion_profile": "Natural",
                            "risk_tier": "SensitiveRequiresApproval",
                            "requires_approval": True,
                            "tainted_context": False,
                            "assistant_message_ko": f"삭제 승인 {target_code} 번호를 말해 주세요.",
                            "spoken_challenge_code": target_code,
                        },
                    })
                else:
                    self._send(200, {
                        "state": "Executing",
                        "decision_tier": "L0",
                        "elapsed_ms": 6.0,
                        "plan": {
                            "plan_id": "p-open",
                            "session_id": req["session_id"],
                            "mode": "Autonomous",
                            "motion_profile": "Natural",
                            "risk_tier": "LowGui",
                            "requires_approval": False,
                            "tainted_context": False,
                            "assistant_message_ko": "브라우저를 열었습니다.",
                            "desktop_exec_ops": [],
                        },
                    })

        srv, url = _start_loopback_server(_VoiceBridge)
        spoken: list[str] = []
        tts_evt = threading.Event()

        class _RecordingVoicePipeline(PipeWireVoicePipeline):
            def speak(self, text: str, sim: bool = False) -> bool:
                spoken.append(text)
                tts_evt.set()
                return True

        try:
            voice = _RecordingVoicePipeline()
            ctrl = SolaceAppController(bridge_url=url, sim=True, voice=voice)
            try:
                _ = ctrl.get_or_create_duplex_session()
                ctrl.submit_goal("브라우저 열어줘", source="text")
                self.assertEqual(spoken, [])

                tts_evt.clear()
                ctrl.submit_goal("브라우저 열어줘", source="voice")
                self.assertTrue(tts_evt.wait(timeout=2.0))
                self.assertTrue(any("브라우저를 열었습니다" in s for s in spoken))

                spoken.clear()
                tts_evt.clear()
                ctrl.submit_goal("파일 삭제해줘", source="voice")
                self.assertTrue(tts_evt.wait(timeout=2.0))
                self.assertGreaterEqual(len(spoken), 1)
                self.assertTrue(all(str(target_code) not in s for s in spoken))
            finally:
                ctrl.close()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_5_sync_cursor_overlay_across_states(self) -> None:
        ctrl = SolaceAppController(sim=True)
        try:
            ctrl.overlay.start()
            scene = ctrl.overlay.local_scene
            assert scene is not None

            def _active_pill() -> str:
                slots = scene.pool.active_slots()
                self.assertGreaterEqual(len(slots), 1)
                pill = slots[0].core.active_pill()
                self.assertIsNotNone(pill)
                assert pill is not None
                return format_slot_pill_text(slots[0].ordinal, pill)

            ctrl.ui_state = UiState.LOADING
            ctrl.safety_state = SafetyState.NORMAL
            ctrl.last_status = SolaceStatus(connected=True, ready=True)
            ctrl.sync_cursor_overlay(force=True)
            pill_loading = _active_pill()
            self.assertTrue(bool(pill_loading))

            ctrl.ui_state = UiState.DEFAULT
            ctrl.safety_state = SafetyState.AWAITING_APPROVAL
            ctrl.sync_cursor_overlay(force=True)
            pill_approval = _active_pill()
            self.assertNotEqual(pill_approval, pill_loading)

            ctrl.safety_state = SafetyState.DISCONNECTED
            ctrl.last_status = SolaceStatus(connected=False, ready=False)
            ctrl.sync_cursor_overlay(force=True)
            pill_offline = _active_pill()
            self.assertNotEqual(pill_offline, pill_approval)

            ctrl.safety_state = SafetyState.NORMAL
            ctrl.last_status = SolaceStatus(connected=True, ready=True)
            ctrl.partial_transcript = "유튜브 열어줘"
            ctrl.sync_cursor_overlay(force=True)
            pill_voice = _active_pill()
            self.assertTrue(bool(pill_voice))

            ctrl.partial_transcript = ""
            ctrl.sync_cursor_overlay(force=True)
            pill_standby = _active_pill()
            self.assertTrue(bool(pill_standby))
        finally:
            ctrl.close()

    def test_6_gtk4_theme_and_floating_bar_isolation(self) -> None:
        for selector in ("window.solace-floating-bar", ".solace-floating-shell", "button.solace-daemon-cta"):
            self.assertIn(selector, NAJEON_GTK4_CSS)
        self.assertIn("#0B0E11", NAJEON_GTK4_CSS)
        self.assertIsNone(get_gtk4_window_xid(None))
        mon = MonitorRect("DP-4", 0, 0, 1920, 1080, is_primary=True)
        self.assertFalse(position_gtk4_floating_bar_on_x11(None, mon))

        for name in ("floating_bar.py", "gtk_theme.py", "gtk_window.py"):
            src = (DESKTOP_PKG / name).read_text(encoding="utf-8")
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "require_version":
                    args = [a.value for a in node.args if isinstance(a, ast.Constant)]
                    self.assertNotEqual(args, ["Gtk", "3.0"], f"Gtk 3.0 forbidden in {name}")


if __name__ == "__main__":
    unittest.main()
