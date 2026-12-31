# SPDX-License-Identifier: Apache-2.0
"""Unit and contract verification suite for saebyeok-edge (:8444 /v1/infer)."""
from __future__ import annotations

import base64
import hashlib
import http.client
import json
import os
from pathlib import Path
import secrets
import socket
import sys
import threading
import time
from typing import Any
import zlib

import pytest

from saebyeok_edge.auth import verify_constant_time_token
from saebyeok_edge.protocol import (
    DEFAULT_MODEL_ID,
    DEFAULT_SOURCE_ID,
    FORBIDDEN_COMMAND_KEYS,
    MAX_REQUEST_BYTES,
    MAX_RESPONSE_BYTES,
    EdgeInferRequest,
    EdgeObject,
    ModelPinError,
    ResponseShieldError,
    VerifiedModelPin,
    load_and_verify_manifest,
    serialize_infer_response,
    validate_edge_wire_response,
    verify_onnx_sha256_pin,
)
from saebyeok_edge.server import (
    EXIT_PIN_MISMATCH,
    MAX_INFLIGHT,
    EdgeServerConfig,
    EdgeVisionHTTPServer,
    create_edge_server,
    main as edge_cli_main,
)

EXPECTED_FORBIDDEN_15 = frozenset(
    {
        "cmd",
        "command",
        "commands",
        "twist",
        "linear_x",
        "angular_z",
        "clear_stop",
        "reset_estop",
        "estop_reset",
        "speed_override",
        "clear_obstacles",
        "unlock",
        "goal",
        "goal_pose",
        "override",
    }
)


def _runtime_secret(label: str) -> str:
    return f"test_{label}_{secrets.token_hex(16)}"


def _create_pinned_onnx(tmp_path: Path, payload: bytes = b"ONNX_DUMMY_WEIGHTS_V1") -> tuple[Path, Path, str]:
    onnx_file = tmp_path / "rfdetr_nano.onnx"
    onnx_file.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(
        json.dumps(
            {
                "model_id": DEFAULT_MODEL_ID,
                "onnx_path": onnx_file.name,
                "onnx_sha256": digest,
            }
        ),
        encoding="utf-8",
    )
    return onnx_file, manifest_file, digest


def _sample_object() -> EdgeObject:
    return EdgeObject(
        class_id="person",
        confidence=0.94,
        footprint=((1.1, 0.25), (1.5, 0.25), (1.5, -0.25), (1.1, -0.25)),
        track_id=12,
        vx=0.15,
        vy=-0.04,
        cov_xy=(0.01, 0.0, 0.0, 0.01),
        bbox_px=(100, 60, 80, 180),
    )


class _RunningServer:
    def __init__(
        self,
        server: EdgeVisionHTTPServer,
        *,
        bearer_token: str,
        server_token: str,
        session_id: str,
        model_sha256: str,
    ) -> None:
        self.server = server
        self.bearer_token = bearer_token
        self.server_token = server_token
        self.session_id = session_id
        self.model_sha256 = model_sha256
        self.host, self.port = server.server_address[:2]
        self._thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)

    def __enter__(self) -> _RunningServer:
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=2.0)


def _start_test_server(
    tmp_path: Path,
    *,
    backend: Any = None,
    clock_fn: Any = None,
    enforce_stamp_ttl: bool = True,
) -> _RunningServer:
    _, manifest_path, digest = _create_pinned_onnx(tmp_path)
    pin = load_and_verify_manifest(manifest_path)
    bearer_tok = _runtime_secret("client")
    srv_tok = _runtime_secret("server")
    session_id = "nova-sess-01"

    if backend is None:
        class _DefaultDetBackend:
            def infer(self, req: EdgeInferRequest) -> list[EdgeObject]:
                del req
                return [_sample_object()]

        backend = _DefaultDetBackend()

    cfg = EdgeServerConfig(
        host="127.0.0.1",
        port=0,
        session_id=session_id,
        bearer_token=bearer_tok,
        server_token=srv_tok,
        model_pin=pin,
        enforce_stamp_ttl=enforce_stamp_ttl,
        clock_fn=clock_fn or time.time,
    )
    srv = create_edge_server(cfg, backend=backend)
    return _RunningServer(
        srv,
        bearer_token=bearer_tok,
        server_token=srv_tok,
        session_id=session_id,
        model_sha256=digest,
    )


def _valid_request_dict(
    *,
    session_id: str = "nova-sess-01",
    frame_seq: int | None = 1,
    capture_stamp_s: float = 1000.0,
    encoding: str = "jpeg",
    width: int = 16,
    height: int = 12,
) -> dict[str, Any]:
    if encoding == "jpeg":
        raw_img = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"
    elif encoding == "rgb8+zlib":
        raw_img = zlib.compress(b"\x7f" * (width * height * 3), level=1)
    elif encoding == "mono8+zlib":
        raw_img = zlib.compress(b"\x7f" * (width * height), level=1)
    else:
        raw_img = b"invalid"

    payload: dict[str, Any] = {
        "session_id": session_id,
        "capture_stamp_s": capture_stamp_s,
        "encoding": encoding,
        "width": width,
        "height": height,
        "source_width": width * 2,
        "source_height": height * 2,
        "rgb_b64": base64.b64encode(raw_img).decode("ascii"),
        "depth_matched": True,
        "depth_stamp_s": capture_stamp_s,
    }
    if frame_seq is not None:
        payload["frame_seq"] = frame_seq
    return payload


def _http_post(
    host: str,
    port: int,
    path: str,
    body: bytes,
    headers: dict[str, str],
    *,
    timeout: float = 2.0,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        try:
            conn.request("POST", path, body=body, headers=headers)
        except (BrokenPipeError, ConnectionResetError):
            # Pre-body rejection (e.g. 401/411/413) may close the socket while large body is still sending.
            pass
        resp = conn.getresponse()
        raw = resp.read()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, hdrs, raw
    finally:
        conn.close()


def test_1_roundtrip_all_edge_protocol_fields_and_aliases(tmp_path: Path) -> None:
    fixed_now = 1_700_000_100.0
    with _start_test_server(tmp_path, clock_fn=lambda: fixed_now) as env:
        auth_headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {env.bearer_token}",
            "X-Edge-Session-Id": env.session_id,
        }

        # Frame 0 (jpeg) -> response seq must be >= 1 (> last_seq=0), followed by seq alias and zlib encodings
        encodings = [("jpeg", "frame_seq", 0), ("rgb8+zlib", "frame_seq", 1), ("mono8+zlib", "seq", 2)]
        last_resp_seq = 0
        nova_proto_root = Path(
            os.environ.get("NOVA_EDGE_SRC", str(Path.home() / "nova_station_v21/nova/src/nova_edge"))
        )
        nova_guard = None
        if (nova_proto_root / "nova_edge" / "edge_protocol.py").is_file():
            if str(nova_proto_root) not in sys.path:
                sys.path.insert(0, str(nova_proto_root))
            from nova_edge.edge_protocol import EdgeResultGuard

            nova_guard = EdgeResultGuard(
                session_id=env.session_id,
                allowed_model_sha256=frozenset({env.model_sha256}),
            )

        for enc, seq_key, f_seq in encodings:
            stamp_s = fixed_now - 0.025
            req_dict = _valid_request_dict(
                session_id=env.session_id,
                frame_seq=None,
                capture_stamp_s=stamp_s,
                encoding=enc,
            )
            req_dict[seq_key] = f_seq
            raw_req = json.dumps(req_dict, separators=(",", ":"), allow_nan=False).encode("utf-8")

            status, hdrs, raw_resp = _http_post(env.host, env.port, "/v1/infer", raw_req, auth_headers)
            assert status == 200
            assert status not in {301, 302, 303, 307, 308}
            assert "location" not in hdrs
            assert verify_constant_time_token(hdrs.get("x-edge-server-token"), env.server_token)
            assert len(raw_resp) <= MAX_RESPONSE_BYTES

            parsed = validate_edge_wire_response(
                raw_resp,
                expected_session_id=env.session_id,
                allowed_model_sha256=frozenset({env.model_sha256}),
                last_seq=last_resp_seq,
                expected_capture_stamp_s=stamp_s,
            )
            assert parsed.source_id == DEFAULT_SOURCE_ID == "saebyeok-l3-4070s"
            assert parsed.session_id == env.session_id
            assert parsed.seq > last_resp_seq
            assert abs(parsed.capture_stamp_s - stamp_s) <= 0.001
            assert parsed.model_id == DEFAULT_MODEL_ID == "rfdetr_nano_trt_fp16"
            assert parsed.model_sha256 == env.model_sha256
            assert 0.0 <= parsed.server_infer_ms <= 80.0
            assert len(parsed.objects) == 1

            obj = parsed.objects[0]
            assert obj.class_id == "person"
            assert 0.0 <= obj.confidence <= 1.0
            assert 3 <= len(obj.footprint) <= 16
            for x, y in obj.footprint:
                assert -10.0 <= x <= 10.0 and -10.0 <= y <= 10.0
            assert obj.track_id == 12
            assert isinstance(obj.vx, float) and isinstance(obj.vy, float)
            assert len(obj.cov_xy) == 4
            assert obj.bbox_px == (100, 60, 80, 180)
            assert all(isinstance(v, int) and not isinstance(v, bool) for v in obj.bbox_px)

            if nova_guard is not None:
                val = nova_guard.validate_bytes(
                    raw_resp,
                    now_stamp_s=fixed_now,
                    expected_capture_stamp_s=stamp_s,
                )
                assert val.ok is True, f"nova_edge guard failed: {val.reason}"

            last_resp_seq = parsed.seq

        # Regressed frame_seq (<= 2) must be rejected with 422
        regressed = _valid_request_dict(session_id=env.session_id, frame_seq=2, capture_stamp_s=fixed_now - 0.01)
        st_reg, _, _ = _http_post(env.host, env.port, "/v1/infer", json.dumps(regressed).encode(), auth_headers)
        assert st_reg == 422

        # Stale capture_stamp_s (> 0.300s TTL) must be rejected with 422
        stale = _valid_request_dict(session_id=env.session_id, frame_seq=3, capture_stamp_s=fixed_now - 0.450)
        st_stale, _, _ = _http_post(env.host, env.port, "/v1/infer", json.dumps(stale).encode(), auth_headers)
        assert st_stale == 422

        # X-Edge-Session-Id header mismatch must return 422 without body read
        reads_before = env.server.stats.body_read_calls
        bad_sess_headers = dict(auth_headers, **{"X-Edge-Session-Id": "wrong-session"})
        valid_next = _valid_request_dict(session_id=env.session_id, frame_seq=4, capture_stamp_s=fixed_now)
        st_sess, _, _ = _http_post(env.host, env.port, "/v1/infer", json.dumps(valid_next).encode(), bad_sess_headers)
        assert st_sess == 422
        assert env.server.stats.body_read_calls == reads_before

        # Trailing slash must return 404 (0 redirects)
        st_slash, hdrs_slash, _ = _http_post(
            env.host, env.port, "/v1/infer/", json.dumps(valid_next).encode(), auth_headers
        )
        assert st_slash == 404
        assert "location" not in hdrs_slash


def test_2_unauthenticated_401_without_reading_body_and_bruteforce_429(tmp_path: Path) -> None:
    with _start_test_server(tmp_path) as env:
        assert env.server.stats.body_read_calls == 0
        assert env.server.stats.body_bytes_read == 0

        # Physical proof that rfile.read() is never called before auth:
        # Declare Content-Length: 1048576 (1 MiB) over raw TCP and send ZERO body bytes.
        # If the server attempted to read even 1 byte of body, this socket would block until timeout.
        with socket.create_connection((env.host, env.port), timeout=1.0) as sock:
            raw_headers = (
                "POST /v1/infer HTTP/1.1\r\n"
                f"Host: {env.host}:{env.port}\r\n"
                "Content-Type: application/json\r\n"
                f"X-Edge-Session-Id: {env.session_id}\r\n"
                "Content-Length: 1048576\r\n"
                "\r\n"
            ).encode("ascii")
            t0 = time.monotonic()
            sock.sendall(raw_headers)
            resp_chunk = sock.recv(4096)
            elapsed = time.monotonic() - t0

        assert elapsed < 0.5
        status_line = resp_chunk.split(b"\r\n", 1)[0]
        assert b"401" in status_line
        assert b"x-edge-server-token" not in resp_chunk.lower()
        assert env.server.stats.body_read_calls == 0
        assert env.server.stats.body_bytes_read == 0

        # Invalid bearer token via standard HTTP client -> 401 and still 0 body bytes read
        wrong_tok = _runtime_secret("wrong")
        bad_headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {wrong_tok}",
            "X-Edge-Session-Id": env.session_id,
        }
        st, hdrs, _ = _http_post(env.host, env.port, "/v1/infer", b'{"test":1}', bad_headers)
        assert st == 401
        assert "x-edge-server-token" not in hdrs
        assert env.server.stats.body_read_calls == 0
        assert env.server.stats.body_bytes_read == 0

        # Query token (?key=...) forbidden -> 400 before reading body
        st_q, _, _ = _http_post(
            env.host,
            env.port,
            f"/v1/infer?key={env.bearer_token}",
            b"{}",
            {"Authorization": f"Bearer {env.bearer_token}", "X-Edge-Session-Id": env.session_id},
        )
        assert st_q == 400
        assert env.server.stats.body_read_calls == 0

        # Exhaust remaining brute-force attempts (10 total invalid auths) -> 429 Retry-After: 300
        for _ in range(9):
            _http_post(env.host, env.port, "/v1/infer", b"{}", bad_headers)
        st_429, hdrs_429, _ = _http_post(env.host, env.port, "/v1/infer", b"{}", bad_headers)
        assert st_429 == 429
        assert hdrs_429.get("retry-after") == "300"
        assert env.server.stats.body_read_calls == 0


def test_3_payload_over_2mib_rejected_with_413_and_zlib_bomb_blocked(tmp_path: Path) -> None:
    fixed_now = 1_700_000_200.0
    with _start_test_server(tmp_path, clock_fn=lambda: fixed_now) as env:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {env.bearer_token}",
            "X-Edge-Session-Id": env.session_id,
        }

        # 1) Header declares 2 MiB + 1 byte with zero body bytes sent -> instant 413 without body read
        with socket.create_connection((env.host, env.port), timeout=1.0) as sock:
            req_hdr = (
                "POST /v1/infer HTTP/1.1\r\n"
                f"Host: {env.host}:{env.port}\r\n"
                f"Authorization: Bearer {env.bearer_token}\r\n"
                f"X-Edge-Session-Id: {env.session_id}\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {MAX_REQUEST_BYTES + 1}\r\n"
                "\r\n"
            ).encode("ascii")
            sock.sendall(req_hdr)
            resp_raw = sock.recv(4096)
        assert b"413" in resp_raw.split(b"\r\n", 1)[0]
        assert env.server.stats.body_read_calls == 0

        # 2) Full HTTP client sending > 2 MiB payload -> 413
        oversized_body = b"A" * (MAX_REQUEST_BYTES + 128)
        st_big, _, _ = _http_post(env.host, env.port, "/v1/infer", oversized_body, headers)
        assert st_big == 413
        assert env.server.stats.body_read_calls == 0

        # 3) Transfer-Encoding: chunked rejected with 411 before body read
        with socket.create_connection((env.host, env.port), timeout=1.0) as sock:
            te_req = (
                "POST /v1/infer HTTP/1.1\r\n"
                f"Host: {env.host}:{env.port}\r\n"
                f"Authorization: Bearer {env.bearer_token}\r\n"
                f"X-Edge-Session-Id: {env.session_id}\r\n"
                "Transfer-Encoding: chunked\r\n"
                "\r\n"
            ).encode("ascii")
            sock.sendall(te_req)
            te_resp = sock.recv(4096)
        assert b"411" in te_resp.split(b"\r\n", 1)[0]
        assert env.server.stats.body_read_calls == 0

        # 4) Compressed < 2 MiB body that expands > 16 MiB via rgb8+zlib -> 413 bomb shield
        bomb_zlib = zlib.compress(b"\x00" * (17 * 1024 * 1024), level=9)
        assert len(bomb_zlib) < 100_000
        bomb_req = _valid_request_dict(session_id=env.session_id, frame_seq=1, capture_stamp_s=fixed_now)
        bomb_req["encoding"] = "rgb8+zlib"
        bomb_req["rgb_b64"] = base64.b64encode(bomb_zlib).decode("ascii")
        st_bomb, _, _ = _http_post(env.host, env.port, "/v1/infer", json.dumps(bomb_req).encode(), headers)
        assert st_bomb == 413


def test_4_max_inflight_1_rejects_concurrent_requests_with_503_retry_after_0(tmp_path: Path) -> None:
    assert MAX_INFLIGHT == 1
    fixed_now = 1_700_000_300.0
    entered = threading.Event()
    release = threading.Event()

    class _BlockingBackend:
        def infer(self, req: EdgeInferRequest) -> list[EdgeObject]:
            if req.frame_seq == 1:
                entered.set()
                release.wait(timeout=2.0)
            return [_sample_object()]

    with _start_test_server(tmp_path, backend=_BlockingBackend(), clock_fn=lambda: fixed_now) as env:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {env.bearer_token}",
            "X-Edge-Session-Id": env.session_id,
        }
        req1 = json.dumps(
            _valid_request_dict(session_id=env.session_id, frame_seq=1, capture_stamp_s=fixed_now)
        ).encode("utf-8")
        req2 = json.dumps(
            _valid_request_dict(session_id=env.session_id, frame_seq=2, capture_stamp_s=fixed_now)
        ).encode("utf-8")

        first_outcome: list[tuple[int, dict[str, str], bytes]] = []

        def _run_first() -> None:
            first_outcome.append(_http_post(env.host, env.port, "/v1/infer", req1, headers, timeout=3.0))

        t1 = threading.Thread(target=_run_first, daemon=True)
        t1.start()
        assert entered.wait(timeout=1.5), "First request did not enter inference backend"

        # While request 1 is in flight, concurrent requests must return 503 + Retry-After: 0 immediately
        t_start = time.monotonic()
        st2, hdrs2, _ = _http_post(env.host, env.port, "/v1/infer", req2, headers, timeout=1.0)
        reject_ms = (time.monotonic() - t_start) * 1000.0
        assert st2 == 503
        assert hdrs2.get("retry-after") == "0"
        assert reject_ms < 150.0

        # Release request 1 -> completes with 200, semaphore is freed, subsequent request 3 succeeds with 200
        release.set()
        t1.join(timeout=2.0)
        assert len(first_outcome) == 1
        assert first_outcome[0][0] == 200

        req3 = json.dumps(
            _valid_request_dict(session_id=env.session_id, frame_seq=3, capture_stamp_s=fixed_now)
        ).encode("utf-8")
        st3, _, _ = _http_post(env.host, env.port, "/v1/infer", req3, headers)
        assert st3 == 200


@pytest.mark.parametrize("forbidden_key", sorted(EXPECTED_FORBIDDEN_15))
def test_5_all_15_forbidden_command_keys_and_nan_blocked(tmp_path: Path, forbidden_key: str) -> None:
    assert FORBIDDEN_COMMAND_KEYS == EXPECTED_FORBIDDEN_15
    assert len(FORBIDDEN_COMMAND_KEYS) == 15

    fixed_now = 1_700_000_400.0
    with _start_test_server(tmp_path, clock_fn=lambda: fixed_now) as env:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {env.bearer_token}",
            "X-Edge-Session-Id": env.session_id,
        }

        # Top-level forbidden command key in request -> 422
        bad_req = _valid_request_dict(session_id=env.session_id, frame_seq=1, capture_stamp_s=fixed_now)
        bad_req[forbidden_key] = 0.5
        st_top, _, _ = _http_post(env.host, env.port, "/v1/infer", json.dumps(bad_req).encode(), headers)
        assert st_top == 422

        # Outbound response shield must also block forbidden key injection with ResponseShieldError
        poisoned_resp = {
            "source_id": DEFAULT_SOURCE_ID,
            "session_id": env.session_id,
            "seq": 1,
            "capture_stamp_s": fixed_now,
            "model_id": DEFAULT_MODEL_ID,
            "model_sha256": env.model_sha256,
            "server_infer_ms": 4.2,
            "objects": [
                {
                    "class_id": "person",
                    "confidence": 0.9,
                    "footprint": [[1.0, 0.0], [1.2, 0.2], [1.0, 0.2]],
                    "track_id": 1,
                    "vx": 0.0,
                    "vy": 0.0,
                    "cov_xy": [0.0, 0.0, 0.0, 0.0],
                    "bbox_px": [10, 10, 20, 20],
                    forbidden_key: True,
                }
            ],
        }
        with pytest.raises(ResponseShieldError):
            serialize_infer_response(
                poisoned_resp,
                expected_session_id=env.session_id,
                pinned_model_sha256=env.model_sha256,
                last_seq=0,
            )


def test_5b_nan_inf_and_response_bounds_rejected(tmp_path: Path) -> None:
    fixed_now = 1_700_000_450.0
    with _start_test_server(tmp_path, clock_fn=lambda: fixed_now) as env:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {env.bearer_token}",
            "X-Edge-Session-Id": env.session_id,
        }
        for literal in ("NaN", "Infinity", "-Infinity"):
            raw_nan = (
                '{"session_id":"' + env.session_id + '","frame_seq":1,"capture_stamp_s":' + literal + ","
                '"encoding":"jpeg","width":16,"height":12,"source_width":16,"source_height":12,'
                '"rgb_b64":"//j/2Q==","depth_matched":false}'
            ).encode("utf-8")
            st, _, _ = _http_post(env.host, env.port, "/v1/infer", raw_nan, headers)
            assert st == 422

        # Outbound response NaN and > 80ms SLA violation must fail closed
        base_resp = {
            "source_id": DEFAULT_SOURCE_ID,
            "session_id": env.session_id,
            "seq": 1,
            "capture_stamp_s": fixed_now,
            "model_id": DEFAULT_MODEL_ID,
            "model_sha256": env.model_sha256,
            "server_infer_ms": 85.0,
            "objects": [],
        }
        with pytest.raises(ResponseShieldError):
            serialize_infer_response(
                base_resp,
                expected_session_id=env.session_id,
                pinned_model_sha256=env.model_sha256,
                last_seq=0,
            )

        nan_resp = dict(base_resp, server_infer_ms=float("nan"))
        with pytest.raises(ResponseShieldError):
            serialize_infer_response(
                nan_resp,
                expected_session_id=env.session_id,
                pinned_model_sha256=env.model_sha256,
                last_seq=0,
            )



