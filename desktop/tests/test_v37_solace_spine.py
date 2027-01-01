# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Unmocked E2-Spine & /theory-forge golden equivalence test suite for DAEHAN Solace v3.7.

Zero live host OS mouse/keyboard injection (SimBackend / loopback HTTP / temp mmap rings only).
"""
from __future__ import annotations

import ast
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock
import wave

from desktop.daehan_solace import __version__
from desktop.daehan_solace.actuator import SimBackend, SolaceActuator
from desktop.daehan_solace.atspi_dbus import (
    AtspiDbusActuator, CHROME_A11Y_HINT, detect_chrome_missing_a11y_hint, parse_tesseract_tsv,
)
from desktop.daehan_solace.audio_dsp import (
    AdaptiveRoomFloor, PartitionedFdafEchoCanceller, is_only_hiss, is_voiced_pitch,
)
from desktop.daehan_solace.client import compute_approval_hmac_hex
from desktop.daehan_solace.controller import SolaceAppController
from desktop.daehan_solace.duplex_session import (
    DuplexVoiceSession, extract_spoken_approval_code, sanitize_tts_for_spoken_challenge,
)
from desktop.daehan_solace.frame_diff import (
    GRID_H, GRID_W, diff_gray, rgb24_to_luma_160x90, roi_diff, screen_luma_hash64, screen_luma_hash_hex,
)
from desktop.daehan_solace.main import main as solace_cli_main, run_self_check
from desktop.daehan_solace.models import (
    DesktopExecOp, ElementRef, MonitorRect, SENSORY_GLOBAL_HEADER_BYTES, SENSORY_MULTI_MAGIC,
    SENSORY_MULTI_VERSION, SENSORY_OFF_VERSION, SENSORY_SLOT_DESC_BYTES, SENSORY_SLOT_OFF_CRC32C,
    SENSORY_SLOT_OFF_NAME_BYTES, SENSORY_SLOT_OFF_NAME_LEN, SENSORY_SLOT_OFF_SEQ,
    SENSORY_SLOT_SCREEN, SOLACE_VERSION, SafetyState, SolaceMode,
)
from desktop.daehan_solace.outcome_verifier import ActionSnapshot, OutcomeVerifier
from desktop.daehan_solace.overlay_math import (
    clip_sprite_to_window, layout_callout_avoiding_collisions, should_park_window,
)
from desktop.daehan_solace.sensory_ring_writer import (
    KillSwitchEngagedError, MultiSlotSensoryRingWriter, SENSORY_MULTI_RING_FILENAME,
    blackout_rgb24_rects, crc32c,
)
from desktop.daehan_solace.turn_detector import ScreenPrewarmGate, endpoint_wait_ms
from desktop.daehan_solace.vision_capture import prepare_vlm_screen_attachment
from desktop.daehan_solace.voice_onnx_adapter import (
    ResidentSttAdapter, SnapKoreanOnnxVoice, StreamingTtsAdapter, cpu_only_env, encode_snap_korean_tokens,
)
from desktop.daehan_solace.wayland_portal import (
    DEVICE_KEYBOARD, DEVICE_REQUIRED_MASK, PortalStartResult, WaylandPortalBackend, load_restore_token,
)
from desktop.daehan_solace.workflow_slots import CompactContextFolder, WorkflowLessonStore
from desktop.daehan_solace.x11_backend import X11Backend

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TF_DIR = REPO_ROOT / ".tmp" / "tf_20261230_solace_v37"
DESKTOP_PKG = REPO_ROOT / "desktop" / "daehan_solace"
DESKTOP_TESTS = REPO_ROOT / "desktop" / "tests"


def _voiced_20ms(freq_hz: float = 180.0, amp: int = 12000) -> bytes:
    return struct.pack("<320h", *[int(amp * math.sin(2.0 * math.pi * freq_hz * i / 16000.0)) for i in range(320)])


def _quiet_20ms() -> bytes:
    return bytes(320 * 2)


class TestTheoryForgeGoldenEquivalence(unittest.TestCase):
    """Exact numeric parity against /theory-forge golden JSONL vectors + target JSONL emission."""

    def test_tf2_fdaf_aec_golden_parity_and_dsp_primitives(self) -> None:
        golden_rows = [json.loads(line) for line in (TF_DIR / "golden_fdaf_aec.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        rng = random.Random(2000)
        block, parts, rir_len, n_blocks = 64, 8, 160, 56
        rir = [0.55 * math.exp(-i / 40.0) * rng.gauss(0.0, 1.0) for i in range(rir_len)]
        ref_stream = [0.35 * math.sin(2.0 * math.pi * 240.0 * n / 16000.0) + 0.25 * rng.gauss(0.0, 1.0) for n in range(n_blocks * block)]
        echo_stream = [sum(rir[k] * ref_stream[n - k] for k in range(min(n + 1, rir_len))) for n in range(n_blocks * block)]
        near_stream = [0.50 * math.sin(2.0 * math.pi * 620.0 * n / 16000.0) if n >= 44 * block else 0.0 for n in range(n_blocks * block)]

        aec = PartitionedFdafEchoCanceller(block_size=block, partitions=parts, step=0.25)
        target_rows: list[dict[str, object]] = []
        golden_by_bi = {row["input"]["block_idx"]: row for row in golden_rows}
        for bi in range(n_blocks):
            s, e = bi * block, (bi + 1) * block
            out_c = aec.process_block([echo_stream[i] + near_stream[i] for i in range(s, e)], ref_stream[s:e])
            if bi in golden_by_bi:
                exp = golden_by_bi[bi]["expected"]["out"]
                self.assertLessEqual(max(abs(out_c[i] - exp[i]) for i in range(len(exp))), 1e-5)
                target_rows.append({"id": f"tf2_b{bi}", "out": [round(v, 6) for v in out_c]})
        (TF_DIR / "target_fdaf_aec.jsonl").write_text("\n".join(json.dumps(r) for r in target_rows) + "\n", encoding="utf-8")

        nan_out = aec.process_block([float("nan")] * block, [0.0] * block)
        self.assertTrue(all(math.isfinite(v) for v in nan_out) and aec.nan_trips >= 1)
        floor = AdaptiveRoomFloor(window_blocks=150, percentile_rank=7)
        for i in range(30):
            floor.update(0.005 + (0.0005 * (i % 4)))
        self.assertTrue(floor.floor_rms >= 0.005 and floor.is_above_floor(0.15))
        voiced_pcm = _voiced_20ms(180.0)
        self.assertFalse(is_only_hiss(voiced_pcm))
        self.assertTrue(is_voiced_pitch(voiced_pcm))
        rng_h = random.Random(77)
        hiss_pcm = struct.pack("<320h", *[rng_h.randint(-6000, 6000) for _ in range(320)])
        self.assertTrue(is_only_hiss(hiss_pcm) and not is_voiced_pitch(hiss_pcm))

    def test_tf3_endpoint_gate_golden_parity_and_prewarm_gate(self) -> None:
        golden_rows = [json.loads(line) for line in (TF_DIR / "golden_endpoint_gate.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        target_rows: list[dict[str, object]] = []
        for row in golden_rows:
            actual = endpoint_wait_ms(row["input"]["text"], is_complete_instant=row["input"]["is_complete_instant"])
            self.assertEqual(actual, row["expected"]["wait_ms"])
            target_rows.append({"id": row["id"], "wait_ms": actual})
        (TF_DIR / "target_endpoint_gate.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in target_rows) + "\n", encoding="utf-8")
        gate = ScreenPrewarmGate(alpha=0.5, init_p_stable=0.9, vit_cost_ms=280.0, prewarm_cost_ms=35.0)
        self.assertTrue(gate.should_prewarm())
        for _ in range(8):
            gate.observe_outcome(False)
        self.assertFalse(gate.should_prewarm())

    def test_tf4_frame_diff_golden_parity_and_bt601_hash(self) -> None:
        golden_rows = [json.loads(line) for line in (TF_DIR / "golden_frame_diff.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        rng = random.Random(4000)
        target_rows: list[dict[str, object]] = []
        for ti in range(4):
            base = [rng.randint(40, 120) for _ in range(GRID_W * GRID_H)]
            curr = list(base)
            kind = rng.randrange(4)
            if kind == 0:
                for gx in range(70, 88):
                    curr[1 * GRID_W + gx] = 240
            elif kind == 1:
                for gy in range(40, 44):
                    curr[gy * GRID_W + 50] = 250
            elif kind == 2:
                for i in range(0, len(curr), rng.randint(5, 9)):
                    curr[i] = max(0, min(255, curr[i] + rng.randint(-11, 11)))
            else:
                for gy in range(30, 50):
                    for gx in range(60, 100):
                        curr[gy * GRID_W + gx] = rng.randint(215, 250)
            gd, rd, exp = diff_gray(base, curr), roi_diff(base, curr, 500, 450, 40), golden_rows[ti]["expected"]
            self.assertEqual((gd.changed, rd.stale), (exp["changed"], exp["roi_stale"]))
            self.assertAlmostEqual(gd.mean, exp["mean"], places=6)
            self.assertAlmostEqual(gd.frac, exp["frac"], places=6)
            self.assertAlmostEqual(rd.mean, exp["roi_mean"], places=6)
            target_rows.append({"id": golden_rows[ti]["id"], "changed": gd.changed, "mean": round(gd.mean, 8), "frac": round(gd.frac, 8), "roi_stale": rd.stale, "roi_mean": round(rd.mean, 8)})
        (TF_DIR / "target_frame_diff.jsonl").write_text("\n".join(json.dumps(r) for r in target_rows) + "\n", encoding="utf-8")
        luma = rgb24_to_luma_160x90(bytes([100, 150, 200]) * (16 * 9), 16, 9)
        self.assertEqual(luma[0], (77 * 100 + 150 * 150 + 29 * 200) >> 8)
        self.assertEqual((screen_luma_hash64(luma), len(screen_luma_hash_hex(luma))), (screen_luma_hash64(list(luma)), 16))


class TestDhsens02SensoryRingAndZeroLegacy(unittest.TestCase):
    """Bit-exact DHSENS02 mmap seqlock + CRC32C + password blackout + kill-switch refusal."""

    def test_dhsens02_write_read_blackout_and_kill_switch(self) -> None:
        self.assertEqual(crc32c(b"123456789"), 0xE3069283)
        w, h = 64, 36
        blacked = blackout_rgb24_rects(bytearray([0x40, 0x80, 0xC0] * (w * h)), w, h, [(20, 10, 10, 8)], margin_px=8)
        self.assertEqual(blacked[(14 * w + 24) * 3 : (14 * w + 24) * 3 + 3], b"\x00\x00\x00")
        self.assertEqual(blacked[0:3], b"\x40\x80\xC0")

        with tempfile.TemporaryDirectory() as td:
            ring_path = Path(td) / SENSORY_MULTI_RING_FILENAME
            with MultiSlotSensoryRingWriter(ring_path, slot_names=("ext", "wrist", "screen"), max_frame_bytes=w * h * 3) as ring:
                self.assertEqual(ring.publish_rgb24(w, h, blacked, slot_name=SENSORY_SLOT_SCREEN, timestamp_ns=123456789), 2)
                snap = ring.read_rgb24(SENSORY_SLOT_SCREEN)
                self.assertEqual((snap.width, snap.height, snap.seq, snap.timestamp_ns, snap.rgb24), (w, h, 2, 123456789, blacked))
                raw = ring_path.read_bytes()
                self.assertEqual(raw[0:8], SENSORY_MULTI_MAGIC)
                ver, cnt, cap = struct.unpack_from("<III", raw, SENSORY_OFF_VERSION)
                self.assertEqual((ver, cnt, cap % 64), (SENSORY_MULTI_VERSION, 3, 0))
                sdesc = SENSORY_GLOBAL_HEADER_BYTES + 2 * SENSORY_SLOT_DESC_BYTES
                self.assertEqual(struct.unpack_from("<Q", raw, sdesc + SENSORY_SLOT_OFF_SEQ)[0], 2)
                self.assertEqual(struct.unpack_from("<I", raw, sdesc + SENSORY_SLOT_OFF_CRC32C)[0], crc32c(blacked))
                nlen = struct.unpack_from("<I", raw, sdesc + SENSORY_SLOT_OFF_NAME_LEN)[0]
                self.assertEqual(raw[sdesc + SENSORY_SLOT_OFF_NAME_BYTES : sdesc + SENSORY_SLOT_OFF_NAME_BYTES + nlen], b"screen")
                ring.engage_kill_switch()
                with self.assertRaises(KillSwitchEngagedError):
                    ring.publish_rgb24(w, h, blacked, slot_name=SENSORY_SLOT_SCREEN)
                with self.assertRaises(KillSwitchEngagedError):
                    ring.read_rgb24(SENSORY_SLOT_SCREEN)

            mons = MonitorRect.reference_dual(sim=True)
            safe = [ElementRef(1, "nautilus", "push button", "열기", (1200, 200, 120, 32))]
            out_dir = Path(td) / "pub"
            out_dir.mkdir()
            self.assertEqual(prepare_vlm_screen_attachment(mons, safe, enabled=True, sim=True, sensory_dir=out_dir), ("sensory://screen", 1, "sensory://screen"))
            self.assertTrue((out_dir / SENSORY_MULTI_RING_FILENAME).is_file())
            self.assertFalse((out_dir / "screen.ring").exists())


class TestDuplexThreeActStatefulJourney(unittest.TestCase):
    """Unmocked E2-Spine 3-act DuplexVoiceSession + SolaceAppController + loopback HTTP bridge."""

    def test_three_act_duplex_prewarm_extend_bargein_and_spoken_challenge(self) -> None:
        secret, nonce_hex = b"0123456789abcdef0123456789abcdef", "cd" * 16
        digest_hex, expires_ms, target_code = hashlib.sha256(b"spoken-plan").hexdigest(), 9_999_999_999_000, 73
        blog: dict[str, list[dict[str, object]]] = {"prewarm": [], "plan": [], "approve": [], "cancel": []}

        class _V37Bridge(BaseHTTPRequestHandler):
            def log_message(self, _f: str, *_a: object) -> None: pass
            def _send(self, code: int, obj: dict[str, object]) -> None:
                body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            def do_POST(self) -> None:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
                if self.path == "/v1/solace/prewarm":
                    blog["prewarm"].append(req)
                    self._send(200, {"ok": True, "cache_hit": False, "screen_luma_hash": req.get("screen_luma_hash", ""), "elapsed_ms": 14.2})
                elif self.path == "/v1/solace/plan":
                    blog["plan"].append(req)
                    if "삭제" in str(req.get("goal", "")):
                        self._send(200, {
                            "state": "AwaitingApproval", "decision_tier": "L2", "spoken_challenge_code": target_code,
                            "approval_nonce_hex": nonce_hex, "approval_session_id": req["session_id"],
                            "action_digest_hex": digest_hex, "approval_expires_unix_ms": expires_ms, "elapsed_ms": 19.0,
                            "plan": {"plan_id": "p-del", "session_id": req["session_id"], "mode": "Autonomous", "motion_profile": "Natural", "risk_tier": "SensitiveRequiresApproval", "requires_approval": True, "tainted_context": False, "assistant_message_ko": "삭제 승인 필요", "decision_tier": "L2", "spoken_challenge_code": target_code},
                        })
                    else:
                        self._send(200, {
                            "state": "Executing", "decision_tier": "L0", "elapsed_ms": 8.4,
                            "plan": {"plan_id": "p-ok", "session_id": req["session_id"], "mode": "Autonomous", "motion_profile": "Natural", "risk_tier": "LowGui", "requires_approval": False, "tainted_context": False, "assistant_message_ko": "확인 클릭", "decision_tier": "L0", "desktop_exec_ops": [{"op": "Click", "x_px": 1550, "y_px": 340, "button": 1, "tap_count": 1}]},
                        })
                elif self.path == "/v1/solace/approve":
                    blog["approve"].append(req)
                    if req.get("provided_hmac_hex") != compute_approval_hmac_hex(secret, req["session_id"], nonce_hex, digest_hex, expires_ms) or req.get("spoken_code") != target_code:
                        self._send(403, {"error": "invalid"})
                        return
                    self._send(200, {"state": "Executing", "plan_id": "p-del", "action_digest_hex": digest_hex, "desktop_exec_ops": [{"op": "Click", "x_px": 1600, "y_px": 400, "button": 1, "tap_count": 1}]})
                elif self.path == "/v1/solace/cancel":
                    blog["cancel"].append(req)
                    self._send(200, {"state": "Preempted", "release_all": True})
                else:
                    self._send(404, {"error": "not_found"})

        server = ThreadingHTTPServer(("127.0.0.1", 0), _V37Bridge)
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}"
            with tempfile.TemporaryDirectory() as td:
                kp = Path(td) / "gate_hmac.key"
                kp.write_bytes(secret)
                if os.name == "posix":
                    os.chmod(kp, 0o600)
                ctrl = SolaceAppController(bridge_url=url, hmac_key_file=kp, sim=True)
                self.assertEqual((ctrl.mode, ctrl.mode.label_ko()), (SolaceMode.AUTONOMOUS, "자율 주행 (Drive)"))
                voiced, quiet, stt_reply, tts_stopped = _voiced_20ms(), _quiet_20ms(), ["확인 버튼 눌러줘"], [0]
                session = DuplexVoiceSession(ctrl, stt_fn=lambda _p: stt_reply[0], tts_speak_fn=lambda _t, _e: True, tts_stop_fn=lambda: tts_stopped.__setitem__(0, tts_stopped[0] + 1))
                try:
                    # Act t0: speech_started -> prewarm, 120ms early decode, 340ms KO terminal dispatch
                    for _ in range(3):
                        session.process_frame_sync(voiced)
                    self.assertEqual((session.prewarm_count, len(blog["prewarm"])), (1, 1))
                    early_seen = False
                    for _ in range(17):
                        if any(e.kind == "early_decode" for e in session.process_frame_sync(quiet)):
                            early_seen = True
                    self.assertTrue(early_seen and len(blog["plan"]) == 1 and "cursor_pos_px" in blog["plan"][0] and "screen_luma_hash" in blog["plan"][0])
                    self.assertEqual(ctrl.last_decision_tier, "L0")

                    # Act t1: trailing "-고" extends pause past 520ms without premature cut
                    stt_reply[0] = "설정 열고"
                    for _ in range(3):
                        session.process_frame_sync(voiced)
                    for _ in range(28):
                        session.process_frame_sync(quiet)
                    self.assertEqual(len(blog["plan"]), 1)
                    stt_reply[0] = "설정 열고 해상도 변경해줘"
                    for _ in range(3):
                        session.process_frame_sync(voiced)
                    for _ in range(17):
                        session.process_frame_sync(quiet)
                    self.assertEqual(len(blog["plan"]), 2)

                    # Act t2: Mid-TTS self-echo rejected; genuine "잠깐, 취소" bumps epoch & cancels
                    self.assertTrue(session.begin_tts("현재 화면의 해상도 설정을 확인하고 있습니다.")[0])
                    ep0 = session.tts_epoch
                    stt_reply[0] = "현재 화면의 해상도 설정을 확인하고 있습니다"
                    for _ in range(3):
                        session.process_frame_sync(voiced)
                    for _ in range(6):
                        session.process_frame_sync(quiet)
                    self.assertTrue(session.rejected_echo_count >= 1 and session.tts_epoch == ep0)
                    stt_reply[0] = "확인하고 있습니다 잠깐 취소"
                    for _ in range(3):
                        session.process_frame_sync(voiced)
                    for _ in range(6):
                        session.process_frame_sync(quiet)
                    self.assertTrue(session.tts_epoch > ep0 and tts_stopped[0] >= 1 and len(blog["cancel"]) >= 1)

                    # Act t3: Spoken Challenge security (73): TTS lock, hint 21/35 rejected, "승인 73" approved
                    ctrl.safety_state = SafetyState.NORMAL
                    ctrl.submit_goal("임시 파일 전체 삭제해줘")
                    self.assertEqual(ctrl.safety_state, SafetyState.AWAITING_APPROVAL)
                    assert ctrl.pending_challenge is not None and ctrl.pending_challenge.spoken_challenge_code == target_code
                    self.assertNotIn("73", session.begin_tts("승인 코드 73 말씀해 주세요")[1])
                    self.assertNotIn("73", sanitize_tts_for_spoken_challenge("코드 73", 73))
                    session.end_tts()
                    self.assertEqual((extract_spoken_approval_code("승인 21"), extract_spoken_approval_code("승인 35"), extract_spoken_approval_code("승인 73")), (None, None, 73))
                    for phrase in ("승인 35", "승인 73"):
                        stt_reply[0] = phrase
                        for _ in range(3):
                            session.process_frame_sync(voiced)
                        for _ in range(26):
                            session.process_frame_sync(quiet)
                    self.assertEqual(len(blog["approve"]), 1)
                    self.assertEqual((blog["approve"][0]["spoken_code"], blog["approve"][0]["spoken_transcript"]), (73, "승인 73"))
                finally:
                    session.stop()
                    ctrl.close()
        finally:
            server.shutdown(); server.server_close(); th.join(timeout=2.0)


class TestActuatorAtspiWaylandWorkflowAndVerifier(unittest.TestCase):
    """TOCTOU abort, 35ms auto-park, AT-SPI timeout reset, Wayland retry, Workflow PII, OutcomeVerifier."""

    def test_pre_click_toctou_abort_35ms_autopark_and_new_ops(self) -> None:
        base_luma, mut_luma = [80] * (GRID_W * GRID_H), [220] * (GRID_W * GRID_H)
        park_log, sleeps = [], []
        act = SolaceActuator(
            monitors=MonitorRect.reference_dual(sim=True), backend=SimBackend((1500, 500)), sim=True,
            sleeper_ms=sleeps.append, park_window_cb=lambda: park_log.append("park"), restore_window_cb=lambda: park_log.append("restore"),
        )
        act.set_solace_window_bounds((1480, 480, 200, 200))
        self.assertTrue(should_park_window((1480, 480, 200, 200), (1500, 500), margin=4))
        rep_stale = act.execute_ops([DesktopExecOp("Click", {"x_px": 1520, "y_px": 520, "button": 1})], SolaceMode.AUTONOMOUS, baseline_luma=base_luma, live_luma_fn=lambda: mut_luma)
        self.assertEqual((rep_stale.status, rep_stale.executed_ops), ("ABORTED_TOCTOU_STALE", 0))
        rep_park = act.execute_ops([DesktopExecOp("Click", {"x_px": 1520, "y_px": 520, "button": 1})], SolaceMode.AUTONOMOUS, baseline_luma=base_luma, live_luma_fn=lambda: base_luma)
        self.assertEqual((rep_park.status, park_log, rep_park.parked_window_count), ("OK", ["park", "restore"], 1))
        self.assertIn(35, sleeps)
        rep_ops = act.execute_ops([
            DesktopExecOp("PathStroke", {"points": [[2000, 300], [2040, 300]], "button": 1, "spacing_px": 8}),
            DesktopExecOp("KeyHold", {"keycode": 30, "duration_ms": 60}),
            DesktopExecOp("WindowManage", {"action": "focus", "title_pattern": "Terminal"}),
        ], SolaceMode.AUTONOMOUS)
        self.assertEqual((rep_ops.status, rep_ops.executed_ops), ("OK", 3))
        self.assertEqual(act.execute_ops([DesktopExecOp("KeyHold", {"keycode": 30, "duration_ms": 9000})], SolaceMode.AUTONOMOUS).status, "BLOCKED_INVALID")
        self.assertEqual(act.execute_ops([DesktopExecOp("PasswordHandoff", {"reason_ko": "직접 입력"})], SolaceMode.AUTONOMOUS).status, "PASSWORD_HANDOFF")

        ctrl = SolaceAppController(sim=True)
        try:
            ctrl.last_screen_luma_hash = "deadbeef12345678"
            ctrl.enter_password_handoff("직접 입력")
            self.assertEqual(ctrl.safety_state, SafetyState.PASSWORD_HANDOFF)
            ctrl.resume_from_password_handoff()
            self.assertTrue(not ctrl.password_handoff_active and ctrl.last_screen_luma_hash is None)
        finally:
            ctrl.close()

    def test_atspi_modal_timeout_reset_chrome_hint_and_ocr_tsv(self) -> None:
        instances: list[object] = []

        class _TimeoutThenOk:
            def __init__(self, fail: bool) -> None: self.fail = fail
            def enable_a11y_status(self, _t: float) -> bool: return True
            def do_action(self, _s: str, _p: str, _i: int, _t: float) -> bool:
                if self.fail:
                    raise TimeoutError("0.5s modal timeout")
                return True
            def set_text_contents(self, _s: str, _p: str, _txt: str, _t: float) -> bool: return True
            def set_current_value(self, _s: str, _p: str, _v: float, _t: float) -> bool: return True
            def close(self) -> None: pass

        atspi = AtspiDbusActuator(deadline_sec=0.5, bus_factory=lambda: (instances.append(_TimeoutThenOk(len(instances) == 0)), instances[-1])[1])
        r1 = atspi.do_action(":1.42", "/org/a11y/atspi/accessible/1")
        self.assertTrue(r1.timed_out and r1.bus_reset and not r1.ok and atspi._bus is None)
        self.assertTrue(atspi.do_action(":1.42", "/org/a11y/atspi/accessible/1").ok and len(instances) == 2)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "1234"
            p.mkdir()
            (p / "cmdline").write_bytes(b"/usr/bin/google-chrome\x00--new-window\x00")
            self.assertEqual(detect_chrome_missing_a11y_hint(td), CHROME_A11Y_HINT)
            (p / "cmdline").write_bytes(b"/usr/bin/google-chrome\x00--force-renderer-accessibility\x00")
            self.assertIsNone(detect_chrome_missing_a11y_hint(td))
        tsv = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n5\t1\t1\t1\t1\t1\t100\t200\t80\t24\t91\t저장\n5\t1\t1\t1\t1\t2\t200\t200\t80\t24\t12\t노이즈\n"
        elems = parse_tesseract_tsv(tsv, min_conf=25)
        self.assertEqual((len(elems), elems[0].label), (1, "저장"))

    def test_wayland_portal_restore_token_retry_state_machine(self) -> None:
        calls: list[tuple[str, object]] = []

        class _PartialThenFull:
            def __init__(self) -> None: self.n = 0
            def create_session(self) -> str: self.n += 1; return f"/sess/{self.n}"
            def select_devices(self, h: str, t: int, p: int, tok: str | None) -> bool: calls.append(("select_devices", (h, t, p, tok))); return True
            def select_sources(self, h: str, p: int, tok: str | None) -> bool: calls.append(("select_sources", (h, p, tok))); return True
            def start_session(self, h: str) -> PortalStartResult:
                return PortalStartResult(h, DEVICE_KEYBOARD, None, 1) if self.n == 1 else PortalStartResult(h, DEVICE_REQUIRED_MASK, "fresh-token-v37", 7)
            def notify_pointer_motion_absolute(self, _h: str, _s: int, _x: float, _y: float) -> bool: return True
            def notify_pointer_button(self, _h: str, _b: int, _st: int) -> bool: return True
            def notify_pointer_axis(self, _h: str, _dx: float, _dy: float) -> bool: return True
            def notify_keyboard_keycode(self, _h: str, _k: int, _st: int) -> bool: return True
            def close_session(self, h: str) -> None: calls.append(("close", h))

        with tempfile.TemporaryDirectory() as td:
            tok_file = Path(td) / "portal.token"
            tok_file.write_text("stale-partial-token", encoding="utf-8")
            wp = WaylandPortalBackend(transport=_PartialThenFull(), token_path=tok_file)
            res = wp.connect()
            self.assertEqual((res.granted_devices & 3, wp.retry_count, load_restore_token(tok_file)), (3, 1, "fresh-token-v37"))
            self.assertEqual((calls[0][1][3], calls[2], calls[3][1][3]), ("stale-partial-token", ("close", "/sess/1"), None))
            wp.close()

    def test_workflow_zero_pii_outcome_verifier_overlay_math_and_voice_cpu_env(self) -> None:
        store = WorkflowLessonStore()
        lesson = store.record("Firefox", "user@example.com 1550,340 password=TopSecret99 저장해줘", [
            {"op": "Click", "x_px": 1550, "y_px": 340}, {"op": "TypeText", "text_utf8": "secret", "password_field": True},
            {"op": "TypeText", "text_utf8": "보고서"}, {"op": "KeyCombo", "shortcut": "ctrl+s"}, {"op": "KeyCombo", "shortcut": "ctrl+alt+del"},
        ])
        assert lesson is not None
        self.assertTrue(all(x not in lesson.goal_template for x in ("user@example.com", "TopSecret99", "1550,340")))
        self.assertEqual([s.slot for s in lesson.steps], ["{{control}}", "{{text}}", "ctrl+s"])
        self.assertIsNotNone(store.match("firefox", "저장해줘"))

        folder = CompactContextFolder(keep_turns=4, budget_chars=6000)
        for i in range(6):
            folder.add_turn("user", f"작업 {i} user@example.com")
        folded = folder.fold()
        self.assertTrue("[이전 요약]" in folded and "user@example.com" not in folded)

        elems = [ElementRef(1, "app", "push button", "저장", (100, 100, 80, 30), focused=True)]
        luma_same, luma_diff = [90] * (GRID_W * GRID_H), [200] * (GRID_W * GRID_H)
        verifier = OutcomeVerifier()
        self.assertEqual(verifier.verify(ActionSnapshot.capture(elems, luma_same), ActionSnapshot.capture(elems, luma_same), executed_ops=1).verdict, "claimed_done_but_wrong")
        self.assertEqual(verifier.verify(ActionSnapshot.capture(elems, luma_same), ActionSnapshot.capture(elems, luma_diff), executed_ops=1).verdict, "verified_changed")

        self.assertEqual(clip_sprite_to_window((90, 90, 40, 40), (100, 100, 200, 200)), (100, 100, 30, 30))
        self.assertEqual(layout_callout_avoiding_collisions((200, 200, 80, 30), (120, 40), [(200, 140, 120, 50)], (0, 0, 1920, 1080))[2:], (120, 40))
        self.assertEqual((cpu_only_env()["CUDA_VISIBLE_DEVICES"], ResidentSttAdapter().transcribe(b""), StreamingTtsAdapter().speak_streaming("")), ("", "", False))
        self.assertEqual((__version__, SOLACE_VERSION), ("3.7.0", "3.7.0"))
        rc, report = run_self_check(sim=True)
        self.assertEqual((rc, report["dhsens02_crc32c_ok"], solace_cli_main(["--voice-duplex", "--sim"])), (0, True, 0))


class TestImeGuardAndResidentPiperTts(unittest.TestCase):
    """Side-effect-free Korean IME guard and resident CPU-only 22.05 kHz piper-tts adapter tests."""

    def _make_stub_x11(self, typed: list[str], fail_on: str | None = None) -> X11Backend:
        backend = X11Backend.__new__(X11Backend)

        def _fake_type_char(ch: str) -> bool:
            if fail_on is not None and ch == fail_on:
                raise RuntimeError("injected typing failure")
            typed.append(ch)
            return True

        backend.type_char = _fake_type_char  # type: ignore[method-assign]
        return backend

    def test_ascii_ime_guard_switches_and_restores_hangul_and_exception(self) -> None:
        calls: list[list[str]] = []
        active = ["hangul"]

        def _fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
            calls.append(cmd)
            if cmd == ["/usr/bin/ibus", "engine"]:
                return subprocess.CompletedProcess(cmd, 0, stdout=f"{active[0]}\n", stderr="")
            if len(cmd) == 3 and cmd[:2] == ["/usr/bin/ibus", "engine"]:
                active[0] = cmd[2]
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        typed: list[str] = []
        backend = self._make_stub_x11(typed)
        with mock.patch("desktop.daehan_solace.x11_backend.shutil.which", return_value="/usr/bin/ibus"), \
             mock.patch("desktop.daehan_solace.x11_backend.subprocess.run", side_effect=_fake_run), \
             mock.patch("desktop.daehan_solace.x11_backend.time.sleep"):
            self.assertTrue(backend.type_text("hello", password_field=False))
        self.assertEqual("".join(typed), "hello")
        self.assertEqual(calls[:2], [["/usr/bin/ibus", "engine"], ["/usr/bin/ibus", "engine", "xkb:us::eng"]])
        self.assertEqual(calls[-1], ["/usr/bin/ibus", "engine", "hangul"])
        self.assertEqual(active[0], "hangul")

        calls.clear()
        typed.clear()
        backend_err = self._make_stub_x11(typed, fail_on="l")
        with mock.patch("desktop.daehan_solace.x11_backend.shutil.which", return_value="/usr/bin/ibus"), \
             mock.patch("desktop.daehan_solace.x11_backend.subprocess.run", side_effect=_fake_run), \
             mock.patch("desktop.daehan_solace.x11_backend.time.sleep"):
            with self.assertRaises(RuntimeError):
                backend_err.type_text("hello", password_field=False)
        self.assertEqual(calls[:2], [["/usr/bin/ibus", "engine"], ["/usr/bin/ibus", "engine", "xkb:us::eng"]])
        self.assertEqual(calls[-1], ["/usr/bin/ibus", "engine", "hangul"])
        self.assertEqual(active[0], "hangul")

    def test_type_char_shifted_ascii_symbols_and_snap_korean_onnx(self) -> None:
        key_events: list[tuple[int, int]] = []
        char_to_kc = {":": 47, "?": 61, "+": 21, "_": 20, "/": 61, ".": 60, "-": 20, "a": 38}
        kc_to_pair = {
            47: (ord(";"), ord(":")), 61: (ord("/"), ord("?")),
            21: (ord("="), ord("+")), 20: (ord("-"), ord("_")),
            60: (ord("."), ord(">")), 38: (ord("a"), ord("A")),
        }

        class _FakeX11:
            def XStringToKeysym(self, sym: bytes) -> int:
                return int(sym[1:].decode("ascii"), 16)
            def XKeysymToKeycode(self, _dpy: int, ks: int) -> int:
                return char_to_kc.get(chr(ks), 0)
            def XKeycodeToKeysym(self, _dpy: int, kc: int, idx: int) -> int:
                return kc_to_pair.get(kc, (0, 0))[idx]
            def XSync(self, _dpy: int, _discard: int) -> int:
                return 1

        class _FakeXtst:
            def XTestFakeKeyEvent(self, _dpy: int, kc: int, is_press: int, _delay: int) -> int:
                key_events.append((kc, is_press))
                return 1

        b = X11Backend.__new__(X11Backend)
        b._x11, b._xtst, b._dpy, b._lock = _FakeX11(), _FakeXtst(), 1, threading.Lock()
        with mock.patch("desktop.daehan_solace.x11_backend.time.sleep"):
            for ch in (":", "?", "+", "_"):
                key_events.clear()
                self.assertTrue(b.type_char(ch))
                self.assertEqual((key_events[0], key_events[-1]), ((50, 1), (50, 0)), ch)
            for ch in ("/", ".", "-", "a"):
                key_events.clear()
                self.assertTrue(b.type_char(ch))
                self.assertFalse(any(kc == 50 for kc, _ in key_events), ch)

        tok_map = {"^": 1, "$": 2, " ": 3, ".": 6, ",": 5}
        next_id = 10
        for ch in "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣㄳㄵㄶㄺㄻㄼㄽㄾㄿㅀㅄ":
            if ch not in tok_map:
                tok_map[ch] = next_id
                next_id += 1
        t_num, p_num = encode_snap_korean_tokens("47", tok_map)
        t_sino, p_sino = encode_snap_korean_tokens("사십칠", tok_map)
        self.assertEqual((t_num, p_num), (t_sino, p_sino))
        self.assertEqual(encode_snap_korean_tokens("번을", tok_map), encode_snap_korean_tokens("버늘", tok_map))
        self.assertEqual(len(t_num), len(p_num))
        self.assertEqual(t_num[::2], [0] * (len(t_num[::2])))
        self.assertEqual(p_num[::2], [0] * (len(p_num[::2])))

        seen_feeds: dict[str, object] = {}

        class _FakeSession:
            def run(self, _outs: object, feeds: dict[str, object]) -> list[object]:
                seen_feeds.update(feeds)
                return [[0.5, -0.5, 1.5, -1.5]]

        cfg = {"phoneme_id_map": tok_map, "audio": {"sample_rate": 22_050}, "num_speakers": 5, "inference": {"noise_scale": 0.2, "length_scale": 1.0, "noise_w": 0.4}}
        voice = SnapKoreanOnnxVoice(_FakeSession(), cfg, speaker_id=3)
        pcm, sr = voice.synthesize_pcm("승인 코드 47번.")
        self.assertEqual(sr, 22_050)
        self.assertEqual(struct.unpack("<4h", pcm), (16383, -16383, 32767, -32767))
        self.assertTrue({"input", "pos", "input_lengths", "scales", "sid"}.issubset(seen_feeds.keys()))
        played: list[tuple[bytes, int]] = []
        tts = StreamingTtsAdapter(piper_voice=voice, pcm_sink=lambda p, r: (played.append((p, r)), True)[1])
        self.assertTrue(tts.speak_streaming("승인 코드 47번."))
        self.assertEqual((tts.last_tier, played), ("piper_onnx_resident", [(pcm, 22_050)]))

    def test_ascii_ime_guard_skips_english_and_password_fields(self) -> None:
        calls: list[list[str]] = []

        def _fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout="xkb:us::eng\n", stderr="")

        typed: list[str] = []
        backend = self._make_stub_x11(typed)
        with mock.patch("desktop.daehan_solace.x11_backend.shutil.which", return_value="/usr/bin/ibus"), \
             mock.patch("desktop.daehan_solace.x11_backend.subprocess.run", side_effect=_fake_run), \
             mock.patch("desktop.daehan_solace.x11_backend.time.sleep"):
            self.assertTrue(backend.type_text("abc", password_field=False))
        self.assertEqual(calls, [["/usr/bin/ibus", "engine"]])
        self.assertEqual("".join(typed), "abc")

        calls.clear()
        typed.clear()
        with mock.patch("desktop.daehan_solace.x11_backend.shutil.which", return_value="/usr/bin/ibus"), \
             mock.patch("desktop.daehan_solace.x11_backend.subprocess.run", side_effect=_fake_run):
            self.assertTrue(backend.type_text("secret123", password_field=True))
        self.assertEqual(calls, [])
        self.assertEqual("".join(typed), "secret123")

    def test_piper_onnx_resident_variants_barge_in_and_cpu_env(self) -> None:
        env = cpu_only_env()
        self.assertEqual(
            (env["CUDA_VISIBLE_DEVICES"], env["HIP_VISIBLE_DEVICES"], env["ORT_DISABLE_CUDA"]),
            ("", "", "1"),
        )
        raw_pcm = struct.pack("<4h", 100, -200, 300, -400)

        class _PiperStreamRaw:
            config = SimpleNamespace(sample_rate=22_050)
            def synthesize_stream_raw(self, _text: str) -> list[bytes]:
                return [raw_pcm[:4], raw_pcm[4:]]

        class _PiperSynthesize:
            config = SimpleNamespace(sample_rate=22_050)
            def synthesize(self, _text: str) -> list[object]:
                return [SimpleNamespace(audio_int16_bytes=raw_pcm[:4]), raw_pcm[4:]]

        class _PiperWav:
            config = SimpleNamespace(sample_rate=22_050)
            def synthesize_wav(self, _text: str, wf: wave.Wave_write) -> None:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(22_050)
                wf.writeframes(raw_pcm)

        for voice in (_PiperStreamRaw(), _PiperSynthesize(), _PiperWav()):
            played: list[tuple[bytes, int]] = []
            tts = StreamingTtsAdapter(piper_voice=voice, pcm_sink=lambda p, sr: (played.append((p, sr)), True)[1])
            self.assertTrue(tts.speak_streaming("안녕하세요."))
            self.assertEqual(tts.last_tier, "piper_onnx_resident")
            self.assertEqual(played, [(raw_pcm, 22_050)])

        synth_calls: list[str] = []

        class _PiperTwoClause:
            config = SimpleNamespace(sample_rate=22_050)
            def synthesize_stream_raw(self, text: str) -> list[bytes]:
                synth_calls.append(text)
                return [raw_pcm]

        tts_abort: StreamingTtsAdapter
        played_abort: list[tuple[bytes, int]] = []

        def _abort_sink(p: bytes, sr: int) -> bool:
            played_abort.append((p, sr))
            tts_abort.bump_epoch()
            return True

        tts_abort = StreamingTtsAdapter(piper_voice=_PiperTwoClause(), pcm_sink=_abort_sink)
        self.assertFalse(tts_abort.speak_streaming("첫 번째 문장. 두 번째 문장."))
        self.assertEqual(len(synth_calls), 1)
        self.assertEqual(len(played_abort), 1)
        self.assertFalse(tts_abort.diagnostics_snapshot()["speaking"])


class TestV37StructuralInvariants(unittest.TestCase):
    """Automated <= 750 LOC budget, micro 4-layer DAG purity, GTK4/3 split, and 0 legacy ring magic."""

    def _imports_of(self, path: Path) -> set[str]:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        mods: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods.add(node.module.split(".")[0])
        return mods

    def test_loc_ceiling_layer_isolation_and_zero_legacy_ring(self) -> None:
        retired_magic = "DHSCRN" + "01"
        for p in sorted(list(DESKTOP_PKG.glob("*.py")) + list(DESKTOP_TESTS.glob("*.py"))):
            txt = p.read_text(encoding="utf-8")
            self.assertLessEqual(len(txt.splitlines()), 750, f"{p.name} exceeded 750 LOC")
            self.assertNotIn(retired_magic, txt, f"Retired legacy ring magic found in {p}")
        self.assertEqual(self._imports_of(DESKTOP_PKG / "models.py") & {"os", "subprocess", "urllib", "http", "socket", "mmap", "ctypes", "gi", "Gtk", "Xlib"}, set())
        banned_core = {"gi", "Gtk", "dbus", "Xlib", "ctypes", "subprocess", "urllib", "mmap", "socket", "os"}
        for name in ("motion_core.py", "overlay_math.py", "pointer_motion.py", "audio_dsp.py", "turn_detector.py", "frame_diff.py", "workflow_slots.py"):
            self.assertEqual(self._imports_of(DESKTOP_PKG / name) & banned_core, set(), f"Forbidden import in L4-Core {name}")
        for name in ("outcome_verifier.py", "duplex_session.py", "controller.py"):
            self.assertEqual(self._imports_of(DESKTOP_PKG / name) & {"gi", "Gtk", "Xlib"}, set(), f"Forbidden import in L4-Application {name}")
        self.assertNotIn('require_version("Gtk", "3.0")', (DESKTOP_PKG / "gtk_window.py").read_text(encoding="utf-8"))
        self.assertNotIn('require_version("Gtk", "4.0")', (DESKTOP_PKG / "overlay_worker.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
