# SPDX-License-Identifier: Apache-2.0
"""Security hardening & regression tests for saebyeok-edge (:8444 /v1/infer)."""
from __future__ import annotations

import ast
import base64
import http.client
import json
import os
from pathlib import Path
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
from typing import Any
import zlib

import pytest

from saebyeok_edge.auth import verify_constant_time_token
from saebyeok_edge.protocol import (
    DEFAULT_MODEL_ID,
    EdgeInferRequest,
    EdgeObject,
    ModelPinError,
    VerifiedModelPin,
    load_and_verify_manifest,
    verify_onnx_sha256_pin,
)
from saebyeok_edge.server import (
    EXIT_PIN_MISMATCH,
    EdgeServerConfig,
    create_edge_server,
    main as edge_cli_main,
)
from test_edge_server import (
    _RunningServer,
    _create_pinned_onnx,
    _http_post,
    _runtime_secret,
    _sample_object,
    _start_test_server,
    _valid_request_dict,
)


def test_6_sha256_pin_mismatch_fails_closed_at_startup(tmp_path: Path) -> None:
    onnx_file, manifest_file, valid_sha = _create_pinned_onnx(tmp_path, b"CLEAN_RFDETR_NANO_ONNX")

    pin = load_and_verify_manifest(manifest_file)
    assert isinstance(pin, VerifiedModelPin)
    assert pin.onnx_sha256 == valid_sha

    tampered = bytearray(onnx_file.read_bytes())
    tampered[0] ^= 0x01
    onnx_file.write_bytes(bytes(tampered))

    with pytest.raises(ModelPinError):
        load_and_verify_manifest(manifest_file)

    with pytest.raises(ModelPinError):
        verify_onnx_sha256_pin(onnx_file, valid_sha)

    forged_pin = VerifiedModelPin(
        model_id=DEFAULT_MODEL_ID,
        onnx_path=onnx_file,
        onnx_sha256=valid_sha,
    )
    cfg = EdgeServerConfig(
        host="127.0.0.1",
        port=0,
        session_id="nova-sess-01",
        bearer_token=_runtime_secret("b"),
        server_token=_runtime_secret("s"),
        model_pin=forged_pin,
    )
    with pytest.raises(ModelPinError):
        create_edge_server(cfg)

    onnx_file.write_bytes(b"CLEAN_RFDETR_NANO_ONNX")
    sym_onnx = tmp_path / "symlink_model.onnx"
    try:
        sym_onnx.symlink_to(onnx_file)
    except OSError:
        pass
    else:
        with pytest.raises(ModelPinError):
            verify_onnx_sha256_pin(sym_onnx, valid_sha)

    tampered_bytes = bytearray(onnx_file.read_bytes())
    tampered_bytes[-1] ^= 0xFF
    onnx_file.write_bytes(bytes(tampered_bytes))
    rc = edge_cli_main(["--manifest", str(manifest_file), "--session-id", "nova-sess-01"])
    assert rc == EXIT_PIN_MISMATCH == 79


def test_7_burst_10_concurrent_requests_and_outbound_shield_e2e(tmp_path: Path) -> None:
    fixed_now = 1_700_000_600.0
    entered = threading.Event()
    release = threading.Event()

    class _SlowThenPoisonBackend:
        def infer(self, req: EdgeInferRequest) -> list[Any]:
            if req.frame_seq == 1:
                entered.set()
                release.wait(timeout=2.0)
                return [_sample_object()]
            return [
                {
                    "class_id": "person",
                    "confidence": 0.9,
                    "footprint": [[1.0, 0.0], [1.2, 0.2], [1.0, 0.2]],
                    "track_id": 1,
                    "vx": 0.0,
                    "vy": 0.0,
                    "cov_xy": [0.0, 0.0, 0.0, 0.0],
                    "bbox_px": [10, 10, 20, 20],
                    "override": True,
                }
            ]

    with _start_test_server(tmp_path, backend=_SlowThenPoisonBackend(), clock_fn=lambda: fixed_now) as env:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {env.bearer_token}",
            "X-Edge-Session-Id": env.session_id,
        }
        req1 = json.dumps(
            _valid_request_dict(session_id=env.session_id, frame_seq=1, capture_stamp_s=fixed_now)
        ).encode("utf-8")

        res_first: list[int] = []
        t_holder = threading.Thread(
            target=lambda: res_first.append(_http_post(env.host, env.port, "/v1/infer", req1, headers)[0]),
            daemon=True,
        )
        t_holder.start()
        assert entered.wait(timeout=1.5)

        barrier = threading.Barrier(9)
        burst_results: list[tuple[int, str | None]] = []
        burst_lock = threading.Lock()

        def _burst_worker(idx: int) -> None:
            payload = json.dumps(
                _valid_request_dict(session_id=env.session_id, frame_seq=10 + idx, capture_stamp_s=fixed_now)
            ).encode("utf-8")
            barrier.wait(timeout=1.5)
            st, hdrs, _ = _http_post(env.host, env.port, "/v1/infer", payload, headers)
            with burst_lock:
                burst_results.append((st, hdrs.get("retry-after")))

        workers = [threading.Thread(target=_burst_worker, args=(i,), daemon=True) for i in range(9)]
        for w in workers:
            w.start()
        for w in workers:
            w.join(timeout=2.0)

        release.set()
        t_holder.join(timeout=2.0)
        assert res_first == [200]
        assert len(burst_results) == 9
        assert all(st == 503 and ra == "0" for st, ra in burst_results)

        poison_req = json.dumps(
            _valid_request_dict(session_id=env.session_id, frame_seq=100, capture_stamp_s=fixed_now)
        ).encode("utf-8")
        st_p, _, body_p = _http_post(env.host, env.port, "/v1/infer", poison_req, headers)
        assert st_p == 500
        assert b"override" not in body_p


def test_8_nova_edge_client_full_transport_interoperability(tmp_path: Path) -> None:
    nova_proto_root = Path(
        os.environ.get("NOVA_EDGE_SRC", str(Path.home() / "nova_station_v21/nova/src/nova_edge"))
    )
    if not (nova_proto_root / "nova_edge" / "edge_client.py").is_file():
        return

    if str(nova_proto_root) not in sys.path:
        sys.path.insert(0, str(nova_proto_root))
    from nova_edge.edge_client import EdgeClientConfig, EdgeOffloadClient
    from nova_edge.edge_encoding import ENCODING_JPEG, EncodedFrame
    from nova_edge.edge_protocol import build_edge_request_bytes

    now_wall = time.time()
    with _start_test_server(tmp_path) as env:
        client_cfg = EdgeClientConfig(
            endpoint_url=f"http://{env.host}:{env.port}/v1/infer",
            session_id=env.session_id,
            allowed_model_sha256=frozenset({env.model_sha256}),
            allow_insecure_loopback=True,
            bearer_token=env.bearer_token,
            expected_server_token=env.server_token,
            timeout_ms=200.0,
        )
        client = EdgeOffloadClient(client_cfg)
        enc_frame = EncodedFrame(
            data=b"\xff\xd8\xff\xd9",
            encoding=ENCODING_JPEG,
            width=320,
            height=240,
            source_width=640,
            source_height=480,
        )
        req_bytes = build_edge_request_bytes(
            session_id=env.session_id,
            frame_seq=1,
            capture_stamp_s=now_wall,
            frame=enc_frame,
            depth_stamp_s=now_wall,
        )
        outcome = client.infer_once(
            req_bytes,
            now_mono=time.monotonic(),
            now_stamp_s=now_wall,
            capture_stamp_s=now_wall,
        )
        assert outcome.ok is True, f"EdgeOffloadClient failed: {outcome.reason}"
        assert outcome.result is not None
        assert outcome.result.source_id == "saebyeok-l3-4070s"
        assert outcome.result.model_id == "rfdetr_nano_trt_fp16"
        assert outcome.result.seq == 1


def _generate_ephemeral_tls_cert(tmp_path: Path) -> tuple[Path, Path] | None:
    if shutil.which("openssl") is None:
        return None
    cert_path = tmp_path / "ephemeral_edge.crt"
    key_path = tmp_path / "ephemeral_edge.key"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(key_path),
            "-out",
            str(cert_path),
            "-days",
            "1",
            "-subj",
            "/CN=127.0.0.1",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
        ],
        check=True,
        capture_output=True,
    )
    return cert_path, key_path


def test_9_protocol_split_into_5_layered_modules_with_clean_dag() -> None:
    from saebyeok_edge import codec, contract, model_pin, protocol, shield

    assert contract.FORBIDDEN_COMMAND_KEYS is protocol.FORBIDDEN_COMMAND_KEYS
    assert model_pin.verify_onnx_sha256_pin is protocol.verify_onnx_sha256_pin
    assert shield.serialize_infer_response is protocol.serialize_infer_response
    assert codec.parse_infer_request_bytes is protocol.parse_infer_request_bytes

    pkg_dir = Path(contract.__file__).resolve().parent
    contract_tree = ast.parse((pkg_dir / "contract.py").read_text(encoding="utf-8"))
    for node in ast.walk(contract_tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("saebyeok_edge"), (
                f"contract.py must not depend on sibling module {node.module}"
            )
            assert node.level == 0, "contract.py must not use relative sibling imports"


def test_10_stalled_tls_clients_do_not_block_healthy_https_requests(tmp_path: Path) -> None:
    cert_pair = _generate_ephemeral_tls_cert(tmp_path)
    if cert_pair is None:
        return
    cert_p, key_p = cert_pair
    _, manifest_path, _ = _create_pinned_onnx(tmp_path)
    pin = load_and_verify_manifest(manifest_path)
    bearer_tok = _runtime_secret("tls_cli")
    srv_tok = _runtime_secret("tls_srv")
    session_id = "nova-tls-sess-01"

    class _FastBackend:
        def infer(self, req: EdgeInferRequest) -> list[EdgeObject]:
            del req
            return [_sample_object()]

    cfg = EdgeServerConfig(
        host="127.0.0.1",
        port=0,
        session_id=session_id,
        bearer_token=bearer_tok,
        server_token=srv_tok,
        model_pin=pin,
        enforce_stamp_ttl=False,
        tls_cert_path=cert_p,
        tls_key_path=key_p,
    )
    srv = create_edge_server(cfg, backend=_FastBackend())
    with _RunningServer(
        srv,
        bearer_token=bearer_tok,
        server_token=srv_tok,
        session_id=session_id,
        model_sha256=pin.onnx_sha256,
    ) as env:
        stalled_socks = [socket.create_connection((env.host, env.port), timeout=1.0) for _ in range(4)]
        try:
            time.sleep(0.05)
            cli_ctx = ssl.create_default_context(cafile=str(cert_p))
            req_bytes = json.dumps(
                _valid_request_dict(session_id=session_id, frame_seq=1, capture_stamp_s=1000.0)
            ).encode("utf-8")
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {bearer_tok}",
                "X-Edge-Session-Id": session_id,
            }
            t0 = time.perf_counter()
            conn = http.client.HTTPSConnection(env.host, env.port, timeout=1.0, context=cli_ctx)
            try:
                conn.request("POST", "/v1/infer", body=req_bytes, headers=headers)
                resp = conn.getresponse()
                resp.read()
                status = resp.status
            finally:
                conn.close()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            assert status == 200
            assert elapsed_ms < 400.0, f"Stalled TLS peers delayed healthy request: {elapsed_ms:.2f} ms"
        finally:
            for s in stalled_socks:
                s.close()


def test_11_slow_body_sender_does_not_hold_max_inflight_inference_slot(tmp_path: Path) -> None:
    fixed_now = 1_700_000_700.0
    with _start_test_server(tmp_path, clock_fn=lambda: fixed_now) as env:
        slow_body = json.dumps(
            _valid_request_dict(session_id=env.session_id, frame_seq=1, capture_stamp_s=fixed_now)
        ).encode("utf-8")

        slow_sock = socket.create_connection((env.host, env.port), timeout=2.0)
        try:
            raw_hdr = (
                "POST /v1/infer HTTP/1.1\r\n"
                f"Host: {env.host}:{env.port}\r\n"
                f"Authorization: Bearer {env.bearer_token}\r\n"
                f"X-Edge-Session-Id: {env.session_id}\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(slow_body)}\r\n"
                "\r\n"
            ).encode("ascii")
            slow_sock.sendall(raw_hdr + slow_body[:20])
            time.sleep(0.08)

            fast_headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {env.bearer_token}",
                "X-Edge-Session-Id": env.session_id,
            }
            fast_body = json.dumps(
                _valid_request_dict(session_id=env.session_id, frame_seq=2, capture_stamp_s=fixed_now)
            ).encode("utf-8")
            st_fast, _, _ = _http_post(env.host, env.port, "/v1/infer", fast_body, fast_headers, timeout=1.0)
            assert st_fast == 200
        finally:
            slow_sock.close()


def test_12_valid_bearer_token_is_immune_during_loopback_bruteforce_lockout(tmp_path: Path) -> None:
    fixed_now = 1_700_000_800.0
    with _start_test_server(tmp_path, clock_fn=lambda: fixed_now) as env:
        bad_headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {_runtime_secret('attacker')}",
            "X-Edge-Session-Id": env.session_id,
        }
        for _ in range(10):
            st_fail, _, _ = _http_post(env.host, env.port, "/v1/infer", b"{}", bad_headers)
            assert st_fail == 401
        st_locked, _, _ = _http_post(env.host, env.port, "/v1/infer", b"{}", bad_headers)
        assert st_locked == 429

        good_headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {env.bearer_token}",
            "X-Edge-Session-Id": env.session_id,
        }
        good_body = json.dumps(
            _valid_request_dict(session_id=env.session_id, frame_seq=1, capture_stamp_s=fixed_now)
        ).encode("utf-8")
        st_good, _, _ = _http_post(env.host, env.port, "/v1/infer", good_body, good_headers)
        assert st_good == 200

        st_still_locked, _, _ = _http_post(env.host, env.port, "/v1/infer", b"{}", bad_headers)
        assert st_still_locked == 429


def test_13_non_loopback_without_tls_refused_and_backend_exception_returns_503(tmp_path: Path) -> None:
    _, manifest_path, _ = _create_pinned_onnx(tmp_path)
    pin = load_and_verify_manifest(manifest_path)

    insecure_cfg = EdgeServerConfig(
        host="192.0.2.10",
        port=8444,
        session_id="nova-sess-01",
        bearer_token=_runtime_secret("b"),
        server_token=_runtime_secret("s"),
        model_pin=pin,
    )
    with pytest.raises(ValueError, match="TLS"):
        create_edge_server(insecure_cfg)

    null_cfg = EdgeServerConfig(
        host="127.0.0.1",
        port=0,
        session_id="nova-sess-01",
        bearer_token=_runtime_secret("b2"),
        server_token=_runtime_secret("s2"),
        model_pin=pin,
    )
    null_srv = create_edge_server(null_cfg)
    with _RunningServer(
        null_srv,
        bearer_token=null_cfg.bearer_token,
        server_token=null_cfg.server_token,
        session_id=null_cfg.session_id,
        model_sha256=pin.onnx_sha256,
    ) as null_env:
        conn = http.client.HTTPConnection(null_env.host, null_env.port, timeout=1.0)
        try:
            conn.request("GET", "/readyz")
            r = conn.getresponse()
            ready_payload = json.loads(r.read().decode("utf-8"))
            assert r.status == 503
            assert ready_payload["ready"] is False
        finally:
            conn.close()

    should_crash = True

    class _FlakyBackend:
        def infer(self, req: EdgeInferRequest) -> list[EdgeObject]:
            del req
            if should_crash:
                raise RuntimeError("simulated CUDA execution failure")
            return [_sample_object()]

    fixed_now = 1_700_000_900.0
    with _start_test_server(tmp_path, backend=_FlakyBackend(), clock_fn=lambda: fixed_now) as env:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {env.bearer_token}",
            "X-Edge-Session-Id": env.session_id,
        }
        req1 = json.dumps(
            _valid_request_dict(session_id=env.session_id, frame_seq=1, capture_stamp_s=fixed_now)
        ).encode("utf-8")
        st_err, hdrs_err, body_err = _http_post(env.host, env.port, "/v1/infer", req1, headers)
        assert st_err == 503
        assert json.loads(body_err.decode("utf-8"))["error"] == "backend_error"
        assert verify_constant_time_token(hdrs_err.get("x-edge-server-token"), env.server_token)

        should_crash = False
        req2 = json.dumps(
            _valid_request_dict(session_id=env.session_id, frame_seq=2, capture_stamp_s=fixed_now)
        ).encode("utf-8")
        st_ok, _, _ = _http_post(env.host, env.port, "/v1/infer", req2, headers)
        assert st_ok == 200


def test_14_client_boot_id_resets_frame_seq_and_truncated_zlib_400(tmp_path: Path) -> None:
    fixed_now = 1_700_000_950.0
    with _start_test_server(tmp_path, clock_fn=lambda: fixed_now) as env:
        base_headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {env.bearer_token}",
            "X-Edge-Session-Id": env.session_id,
            "X-Edge-Client-Boot-Id": "pi-boot-alpha-1",
        }
        req_high = json.dumps(
            _valid_request_dict(session_id=env.session_id, frame_seq=10, capture_stamp_s=fixed_now)
        ).encode("utf-8")
        st1, _, raw1 = _http_post(env.host, env.port, "/v1/infer", req_high, base_headers)
        assert st1 == 200
        resp1_seq = json.loads(raw1.decode("utf-8"))["seq"]

        req_low = json.dumps(
            _valid_request_dict(session_id=env.session_id, frame_seq=1, capture_stamp_s=fixed_now)
        ).encode("utf-8")
        st_same_boot, _, _ = _http_post(env.host, env.port, "/v1/infer", req_low, base_headers)
        assert st_same_boot == 422

        restarted_headers = dict(base_headers, **{"X-Edge-Client-Boot-Id": "pi-boot-beta-2"})
        st_new_boot, _, raw_new = _http_post(env.host, env.port, "/v1/infer", req_low, restarted_headers)
        assert st_new_boot == 200
        resp2_seq = json.loads(raw_new.decode("utf-8"))["seq"]
        assert resp2_seq > resp1_seq

        valid_zlib = zlib.compress(b"\x7f" * (16 * 12 * 3), level=1)
        truncated_zlib = valid_zlib[:-3]
        trunc_req = _valid_request_dict(session_id=env.session_id, frame_seq=2, capture_stamp_s=fixed_now)
        trunc_req["encoding"] = "rgb8+zlib"
        trunc_req["rgb_b64"] = base64.b64encode(truncated_zlib).decode("ascii")
        st_trunc, _, _ = _http_post(
            env.host, env.port, "/v1/infer", json.dumps(trunc_req).encode(), restarted_headers
        )
        assert st_trunc == 400
