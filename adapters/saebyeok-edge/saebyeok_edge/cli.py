# SPDX-License-Identifier: Apache-2.0
"""CLI entrypoint for `saebyeok-edge.service` (`:8444 /v1/infer`)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Callable

from saebyeok_edge.protocol import (
    BackendUnavailableError,
    ModelPinError,
    load_and_verify_manifest,
)

DEFAULT_BIND_HOST = "127.0.0.1"
DEFAULT_BIND_PORT = 8444
EXIT_PIN_MISMATCH = 79
EXIT_BIND_FORBIDDEN = 78


def _read_secret_from_file_or_env(file_path: str | None, env_key: str, *, label: str) -> str:
    if file_path:
        p = Path(file_path)
        val = p.read_text(encoding="utf-8").strip()
        if not val:
            raise ValueError(f"{label} file is empty: {p}")
        return val
    env_val = os.environ.get(env_key, "").strip()
    if not env_val:
        raise ValueError(f"missing {label}: provide --{label.replace('_', '-')}-file or {env_key}")
    return env_val


def run_cli(
    argv: list[str] | None,
    *,
    config_cls: Callable[..., object],
    create_server_fn: Callable[[object], object],
) -> int:
    """Parse CLI arguments, verify ONNX SHA-256 pin (Fail-Closed), and serve forever."""
    parser = argparse.ArgumentParser(description="Saebyeok NOVA L3 /v1/infer vision contract server")
    parser.add_argument("--host", default=os.environ.get("SAEBYEOK_EDGE_HOST", DEFAULT_BIND_HOST))
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("SAEBYEOK_EDGE_PORT", str(DEFAULT_BIND_PORT))),
    )
    parser.add_argument("--manifest", required=True, help="Path to ONNX model manifest JSON with SHA-256 pin")
    parser.add_argument("--session-id", default=os.environ.get("SAEBYEOK_EDGE_SESSION_ID", ""))
    parser.add_argument("--bearer-token-file", default=os.environ.get("SAEBYEOK_EDGE_BEARER_TOKEN_FILE"))
    parser.add_argument("--server-token-file", default=os.environ.get("SAEBYEOK_EDGE_SERVER_TOKEN_FILE"))
    parser.add_argument("--tls-cert", default=os.environ.get("SAEBYEOK_EDGE_TLS_CERT"))
    parser.add_argument("--tls-key", default=os.environ.get("SAEBYEOK_EDGE_TLS_KEY"))
    parser.add_argument("--tls-client-ca", default=os.environ.get("SAEBYEOK_EDGE_TLS_CLIENT_CA"))
    parser.add_argument(
        "--backend",
        choices=("null", "ort", "trt"),
        default=os.environ.get("SAEBYEOK_EDGE_BACKEND", "null"),
        help="Inference backend selection (default: null contract harness; /readyz is 503 unless --allow-null-ready)",
    )
    parser.add_argument(
        "--allow-null-ready",
        action="store_true",
        help="Explicitly allow /readyz HTTP 200 when running the null test backend",
    )
    parser.add_argument("--disable-stamp-ttl", action="store_true", help="Disable 300ms capture_stamp_s TTL check")
    args = parser.parse_args(argv)

    try:
        verified_pin = load_and_verify_manifest(args.manifest)
    except ModelPinError as exc:
        sys.stderr.write(f"FATAL [ModelPinError]: {exc}\n")
        return EXIT_PIN_MISMATCH

    try:
        if args.backend != "null":
            raise BackendUnavailableError(
                f"backend {args.backend!r} requires a configured vision pipeline module"
            )
        bearer_tok = _read_secret_from_file_or_env(
            args.bearer_token_file,
            "SAEBYEOK_EDGE_BEARER_TOKEN",
            label="bearer_token",
        )
        server_tok = _read_secret_from_file_or_env(
            args.server_token_file,
            "SAEBYEOK_EDGE_SERVER_TOKEN",
            label="server_token",
        )
        cfg = config_cls(
            host=args.host,
            port=args.port,
            session_id=args.session_id,
            bearer_token=bearer_tok,
            server_token=server_tok,
            model_pin=verified_pin,
            enforce_stamp_ttl=not args.disable_stamp_ttl,
            allow_null_ready=bool(args.allow_null_ready),
            tls_cert_path=Path(args.tls_cert) if args.tls_cert else None,
            tls_key_path=Path(args.tls_key) if args.tls_key else None,
            tls_client_ca_path=Path(args.tls_client_ca) if args.tls_client_ca else None,
        )
        srv = create_server_fn(cfg)
    except ModelPinError as exc:
        sys.stderr.write(f"FATAL [ModelPinError]: {exc}\n")
        return EXIT_PIN_MISMATCH
    except (ValueError, BackendUnavailableError, OSError) as exc:
        sys.stderr.write(f"FATAL [StartupError]: {exc}\n")
        return EXIT_BIND_FORBIDDEN

    try:
        getattr(srv, "serve_forever")()
    except KeyboardInterrupt:
        pass
    finally:
        getattr(srv, "server_close")()
    return 0
