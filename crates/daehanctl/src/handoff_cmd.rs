// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Portable `DHHAND01` state handoff CLI (`daehanctl handoff export|import|verify`) and
//! loopback HTTP handlers (`POST /v1/handoff/export`, `POST /v1/handoff/import`)
//! (`#![forbid(unsafe_code)]`, `0` external crates).

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::time::Duration;

use daehan_contract::{to_hex_lower, IpcControlOp, IpcControlPacket, KvQuantMode, OpenAiErrorCode};
use daehan_core::{json_escape_str, parse_json, BackendError, JsonValue};
use daehand::radix_store::{
    read_handoff_packet_verified, validate_confined_handoff_path, RadixStoreError,
};
use daehand::{send_control_over_shared_ipc, NativeDaehanBackend, DEFAULT_IPC_RING_PATH};

use crate::apps::saebyeok::validate_loopback_bind_addr;
use crate::http_gateway_util::{unix_epoch_secs, write_http_json};
use crate::openai_server::SaebyeokGatewaySecurity;
use crate::openai_wire::{
    check_json_nesting_depth, format_wire_error_json, http_status_text, map_backend_error_to_wire,
    probe_tcp_peer_disconnected, GatewayAdmissionControl,
};

const MAX_HANDOFF_HTTP_BODY_BYTES: usize = 64 * 1024;
const MAX_HANDOFF_JSON_DEPTH: usize = 16;

/// Runtime dependencies passed from `openai_server` into `/v1/handoff/{export,import}`.
pub struct HandoffHttpContext<'a> {
    pub is_loopback_peer: bool,
    pub security: &'a SaebyeokGatewaySecurity,
    pub native_backend: Option<&'a NativeDaehanBackend>,
    pub ipc_ring_path: Option<&'a Path>,
    pub workspace_root: Option<&'a Path>,
    pub admission: &'a GatewayAdmissionControl,
    pub queue_timeout: Duration,
}

#[derive(Debug)]
struct ParsedHandoffHttpBody {
    path: PathBuf,
    tainted: bool,
    source_session_hash: u64,
}

fn parse_handoff_http_body(
    body_str: &str,
    allowed_root: Option<&Path>,
) -> Result<ParsedHandoffHttpBody, (u16, &'static str, String)> {
    if body_str.len() > MAX_HANDOFF_HTTP_BODY_BYTES {
        return Err((
            413,
            "Payload Too Large",
            format_wire_error_json(
                OpenAiErrorCode::InvalidRequest,
                "handoff request body exceeds 64 KiB limit",
            ),
        ));
    }
    if let Err(e) = check_json_nesting_depth(body_str, MAX_HANDOFF_JSON_DEPTH) {
        return Err((400, "Bad Request", e.to_json()));
    }
    let root = parse_json(body_str).map_err(|e| {
        (
            400,
            "Bad Request",
            format_wire_error_json(
                OpenAiErrorCode::InvalidRequest,
                &format!("invalid handoff JSON body: {e}"),
            ),
        )
    })?;
    let raw_path = root
        .get("path")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            (
                400,
                "Bad Request",
                format_wire_error_json(
                    OpenAiErrorCode::InvalidRequest,
                    "missing non-empty 'path' string in handoff request body",
                ),
            )
        })?;
    let confined = validate_confined_handoff_path(Path::new(raw_path), allowed_root).map_err(
        |e| match e {
            RadixStoreError::ConfinedPathRejected(msg) => (
                403,
                "Forbidden",
                format!(
                    "{{\"error\":{{\"code\":\"confined_path_rejected\",\"message\":{}}}}}",
                    json_escape_str(&msg)
                ),
            ),
            other => (
                400,
                "Bad Request",
                format_wire_error_json(OpenAiErrorCode::InvalidRequest, &other.to_string()),
            ),
        },
    )?;
    let tainted = matches!(root.get("tainted"), Some(JsonValue::Bool(true)));
    let source_session_hash = root
        .get("source_session_hash")
        .and_then(JsonValue::as_u64)
        .unwrap_or(0);
    Ok(ParsedHandoffHttpBody {
        path: confined,
        tainted,
        source_session_hash,
    })
}

fn check_handoff_http_access(
    stream: &mut TcpStream,
    ctx: &HandoffHttpContext<'_>,
) -> Result<(), ()> {
    if ctx.security.profile.is_saebyeok() {
        let _ = write_http_json(
            stream,
            404,
            "Not Found",
            "{\"error\":{\"code\":\"endpoint_removed\",\"message\":\"handoff endpoint is disabled in saebyeok profile\"}}",
        );
        return Err(());
    }
    if !ctx.is_loopback_peer {
        let _ = write_http_json(
            stream,
            403,
            "Forbidden",
            "{\"error\":{\"code\":\"loopback_required\",\"message\":\"/v1/handoff/* restricted to loopback peers (127.0.0.1 / ::1)\"}}",
        );
        return Err(());
    }
    Ok(())
}

/// Handle `POST /v1/handoff/export` using confined JSON `{"path": "..."}` transport.
pub fn handle_http_handoff_export(
    stream: &mut TcpStream,
    body_str: &str,
    ctx: &HandoffHttpContext<'_>,
) -> Result<(), String> {
    if check_handoff_http_access(stream, ctx).is_err() {
        return Ok(());
    }
    let parsed = match parse_handoff_http_body(body_str, ctx.workspace_root) {
        Ok(p) => p,
        Err((code, status, json)) => {
            let _ = write_http_json(stream, code, status, &json);
            return Ok(());
        }
    };

    let wait_stream_clone = stream.try_clone().ok();
    let disconnected_fn = || {
        wait_stream_clone
            .as_ref()
            .is_some_and(probe_tcp_peer_disconnected)
    };
    let _slot_guard = match ctx
        .admission
        .try_acquire_infer(ctx.queue_timeout, &disconnected_fn)
    {
        Ok(g) => g,
        Err(wire_err) => {
            let _ = write_http_json(
                stream,
                wire_err.http_status,
                http_status_text(wire_err.http_status),
                &wire_err.to_json(),
            );
            return Ok(());
        }
    };

    if let Some(nb) = ctx.native_backend {
        match nb.export_session_handoff(&parsed.path, parsed.tainted, parsed.source_session_hash) {
            Ok(sum) => {
                let json = format!(
                    "{{\"status\":\"ok\",\"exported\":true,\"path\":{},\"seq_len\":{},\"model_fingerprint_crc32c\":{},\"kv_quant\":{},\"cold_kv_bits\":{},\"gqa_layer_count\":{},\"deltanet_layer_count\":{},\"tainted\":{},\"bytes_written\":{},\"payload_sha256\":{},\"deltanet_digest_sha256\":{}}}",
                    json_escape_str(&sum.path.to_string_lossy()),
                    sum.seq_len,
                    sum.model_fingerprint_crc32c,
                    json_escape_str(sum.kv_quant_mode.as_str()),
                    sum.cold_kv_bits,
                    sum.gqa_layer_count,
                    sum.deltanet_layer_count,
                    sum.tainted,
                    sum.bytes_written,
                    json_escape_str(&sum.payload_sha256_hex),
                    json_escape_str(&sum.deltanet_digest_sha256_hex),
                );
                let _ = write_http_json(stream, 200, "OK", &json);
            }
            Err(err) => {
                let (_, code, text, json) = map_backend_error_to_wire(&err);
                let _ = write_http_json(stream, code, text, &json);
            }
        }
        return Ok(());
    }

    if let Some(ipc_ring) = ctx.ipc_ring_path {
        let pkt = IpcControlPacket {
            op: IpcControlOp::ExportHandoffState,
            request_id: unix_epoch_secs().max(1),
            max_new_tokens: 0,
            temperature_milli: 0,
            tainted: parsed.tainted,
            use_sensory_ring: false,
            prompt_utf8: parsed.path.to_string_lossy().into_owned(),
            image_path_utf8: String::new(),
        };
        match send_control_over_shared_ipc(ipc_ring, &pkt, Duration::from_secs(60)) {
            Ok((resp, _)) => {
                if let Some(err_msg) = resp.text_utf8.strip_prefix("ERROR:") {
                    let msg = err_msg.trim();
                    let err = if msg.contains("path") || msg.contains("snapshot") {
                        BackendError::InvalidRequest(msg.to_owned())
                    } else {
                        BackendError::InferenceFailed(msg.to_owned())
                    };
                    let (_, code, text, json) = map_backend_error_to_wire(&err);
                    let _ = write_http_json(stream, code, text, &json);
                } else {
                    let _ = write_http_json(stream, 200, "OK", &resp.text_utf8);
                }
            }
            Err(e) => {
                let (_, code, text, json) =
                    map_backend_error_to_wire(&BackendError::BackendUnavailable(e));
                let _ = write_http_json(stream, code, text, &json);
            }
        }
        return Ok(());
    }

    let json = format_wire_error_json(
        OpenAiErrorCode::InvalidRequest,
        "handoff export requires native --model-dir or --ipc-ring backend",
    );
    let _ = write_http_json(stream, 501, "Not Implemented", &json);
    Ok(())
}

/// Handle `POST /v1/handoff/import` using confined JSON `{"path": "..."}` transport.
pub fn handle_http_handoff_import(
    stream: &mut TcpStream,
    body_str: &str,
    ctx: &HandoffHttpContext<'_>,
) -> Result<(), String> {
    if check_handoff_http_access(stream, ctx).is_err() {
        return Ok(());
    }
    let parsed = match parse_handoff_http_body(body_str, ctx.workspace_root) {
        Ok(p) => p,
        Err((code, status, json)) => {
            let _ = write_http_json(stream, code, status, &json);
            return Ok(());
        }
    };

    let wait_stream_clone = stream.try_clone().ok();
    let disconnected_fn = || {
        wait_stream_clone
            .as_ref()
            .is_some_and(probe_tcp_peer_disconnected)
    };
    let _slot_guard = match ctx
        .admission
        .try_acquire_infer(ctx.queue_timeout, &disconnected_fn)
    {
        Ok(g) => g,
        Err(wire_err) => {
            let _ = write_http_json(
                stream,
                wire_err.http_status,
                http_status_text(wire_err.http_status),
                &wire_err.to_json(),
            );
            return Ok(());
        }
    };

    if let Some(nb) = ctx.native_backend {
        match nb.import_session_handoff_with_taint(&parsed.path, parsed.tainted) {
            Ok(sum) => {
                let json = format!(
                    "{{\"status\":\"ok\",\"imported\":true,\"path\":{},\"seq_len\":{},\"model_fingerprint_crc32c\":{},\"kv_quant\":{},\"cold_kv_bits\":{},\"gqa_layer_count\":{},\"deltanet_layer_count\":{},\"tainted\":{},\"payload_sha256\":{},\"deltanet_digest_sha256\":{}}}",
                    json_escape_str(&sum.path.to_string_lossy()),
                    sum.seq_len,
                    sum.model_fingerprint_crc32c,
                    json_escape_str(sum.kv_quant_mode.as_str()),
                    sum.cold_kv_bits,
                    sum.gqa_layer_count,
                    sum.deltanet_layer_count,
                    sum.tainted,
                    json_escape_str(&sum.payload_sha256_hex),
                    json_escape_str(&sum.deltanet_digest_sha256_hex),
                );
                let _ = write_http_json(stream, 200, "OK", &json);
            }
            Err(err) => {
                let (_, code, text, json) = map_backend_error_to_wire(&err);
                let _ = write_http_json(stream, code, text, &json);
            }
        }
        return Ok(());
    }

    if let Some(ipc_ring) = ctx.ipc_ring_path {
        let pkt = IpcControlPacket {
            op: IpcControlOp::ImportHandoffState,
            request_id: unix_epoch_secs().max(1),
            max_new_tokens: 0,
            temperature_milli: 0,
            tainted: parsed.tainted,
            use_sensory_ring: false,
            prompt_utf8: parsed.path.to_string_lossy().into_owned(),
            image_path_utf8: String::new(),
        };
        match send_control_over_shared_ipc(ipc_ring, &pkt, Duration::from_secs(60)) {
            Ok((resp, _)) => {
                if let Some(err_msg) = resp.text_utf8.strip_prefix("ERROR:") {
                    let msg = err_msg.trim();
                    let err = if msg.contains("verification")
                        || msg.contains("mismatch")
                        || msg.contains("path")
                    {
                        BackendError::InvalidRequest(msg.to_owned())
                    } else {
                        BackendError::InferenceFailed(msg.to_owned())
                    };
                    let (_, code, text, json) = map_backend_error_to_wire(&err);
                    let _ = write_http_json(stream, code, text, &json);
                } else {
                    let _ = write_http_json(stream, 200, "OK", &resp.text_utf8);
                }
            }
            Err(e) => {
                let (_, code, text, json) =
                    map_backend_error_to_wire(&BackendError::BackendUnavailable(e));
                let _ = write_http_json(stream, code, text, &json);
            }
        }
        return Ok(());
    }

    let json = format_wire_error_json(
        OpenAiErrorCode::InvalidRequest,
        "handoff import requires native --model-dir or --ipc-ring backend",
    );
    let _ = write_http_json(stream, 501, "Not Implemented", &json);
    Ok(())
}

fn post_loopback_handoff_http(
    endpoint: &str,
    route: &str,
    body_json: &str,
) -> Result<String, String> {
    let trimmed = endpoint.trim().trim_end_matches('/');
    let host_port = trimmed
        .strip_prefix("http://")
        .ok_or_else(|| "handoff --endpoint only supports loopback http:// URLs".to_owned())?;
    let addr: SocketAddr = validate_loopback_bind_addr(host_port)?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(5))
        .map_err(|e| format!("failed to connect to {addr}: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    let req = format!(
        "POST {route} HTTP/1.1\r\n\
         Host: {host_port}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n{}",
        body_json.len(),
        body_json
    );
    stream
        .write_all(req.as_bytes())
        .and_then(|()| stream.flush())
        .map_err(|e| format!("write HTTP request failed: {e}"))?;
    let mut resp = String::new();
    stream
        .read_to_string(&mut resp)
        .map_err(|e| format!("read HTTP response failed: {e}"))?;
    let (head, body) = resp
        .split_once("\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response from handoff endpoint".to_owned())?;
    let status_line = head.lines().next().unwrap_or("");
    if !status_line.contains(" 200 ") {
        return Err(format!("HTTP {status_line}: {body}"));
    }
    Ok(body.to_owned())
}

fn parse_u32_hex_or_dec(raw: &str) -> Result<u32, String> {
    let s = raw.trim();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16)
            .map_err(|e| format!("invalid hex u32 '{raw}': {e}"))
    } else {
        s.parse::<u32>()
            .map_err(|e| format!("invalid u32 '{raw}': {e}"))
    }
}

fn print_handoff_usage() {
    println!(
        "usage: daehanctl handoff <export|import|verify> --path <FILE> [--ipc-ring <PATH> | --model-dir <DIR> | --endpoint <URL>] [--sim] [--max-seq-len <N>] [--tainted] [--expected-fp <U32|0xHEX>] [--kv-quant <MODE>]"
    );
}

/// CLI entrypoint for `daehanctl handoff <export|import|verify> ...`.
pub fn cmd_handoff(args: &[String]) -> Result<(), String> {
    let Some(sub) = args.first().map(String::as_str) else {
        print_handoff_usage();
        return Ok(());
    };
    if matches!(sub, "--help" | "-h" | "help") {
        print_handoff_usage();
        return Ok(());
    }
    let rest = &args[1..];
    if rest.iter().any(|a| a == "--help" || a == "-h") {
        print_handoff_usage();
        return Ok(());
    }
    let mut path: Option<PathBuf> = None;
    let mut ipc_ring: Option<PathBuf> = None;
    let mut model_dir: Option<PathBuf> = None;
    let mut endpoint: Option<String> = None;
    let mut prefer_sim = false;
    let mut max_seq_len: usize = 32_768;
    let mut tainted = false;
    let mut expected_fp: Option<u32> = None;
    let mut pinned_kv: Option<KvQuantMode> = None;

    let mut i = 0usize;
    while i < rest.len() {
        match rest[i].as_str() {
            "--path" => {
                i += 1;
                path = Some(PathBuf::from(
                    rest.get(i).ok_or("--path requires a file path")?,
                ));
            }
            "--ipc-ring" => {
                i += 1;
                ipc_ring = Some(PathBuf::from(
                    rest.get(i).ok_or("--ipc-ring requires a file path")?,
                ));
            }
            "--model-dir" => {
                i += 1;
                model_dir = Some(PathBuf::from(
                    rest.get(i).ok_or("--model-dir requires a directory path")?,
                ));
            }
            "--endpoint" => {
                i += 1;
                endpoint = Some(
                    rest.get(i)
                        .ok_or("--endpoint requires a loopback http:// URL")?
                        .clone(),
                );
            }
            "--sim" => prefer_sim = true,
            "--max-seq-len" => {
                i += 1;
                let v = rest.get(i).ok_or("--max-seq-len requires an integer")?;
                max_seq_len = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --max-seq-len '{v}'"))?;
            }
            "--tainted" => tainted = true,
            "--expected-fp" => {
                i += 1;
                let v = rest.get(i).ok_or("--expected-fp requires u32 or 0xHEX")?;
                expected_fp = Some(parse_u32_hex_or_dec(v)?);
            }
            "--kv-quant" => {
                i += 1;
                let v = rest.get(i).ok_or("--kv-quant requires a mode")?;
                pinned_kv = Some(KvQuantMode::parse_str(v)?);
            }
            other => return Err(format!("unknown handoff option '{other}'")),
        }
        i += 1;
    }

    let target_path = path.ok_or("handoff requires --path <FILE>")?;
    let confined_path = validate_confined_handoff_path(&target_path, None)
        .map_err(|e| format!("invalid handoff path: {e}"))?;

    match sub {
        "verify" => {
            let decoded = read_handoff_packet_verified(&confined_path, expected_fp, pinned_kv)
                .map_err(|e| format!("DHHAND01 verification failed: {e}"))?;
            let kv_str = decoded
                .header
                .kv_quant_mode_enum()
                .map_or("unknown", KvQuantMode::as_str);
            println!(
                "daehanctl handoff verify ok: path={} seq_len={} fp=0x{:08x} kv_quant={} cold_bits={} gqa_layers={} deltanet_layers={} tainted={} payload_sha256={} deltanet_digest_sha256={}",
                confined_path.display(),
                decoded.header.seq_len,
                decoded.header.model_fingerprint_crc32c,
                kv_str,
                decoded.header.cold_kv_bits,
                decoded.header.gqa_layer_count,
                decoded.header.deltanet_layer_count,
                decoded.header.is_tainted(),
                to_hex_lower(&decoded.header.payload_sha256),
                to_hex_lower(&decoded.header.deltanet_digest_sha256),
            );
            Ok(())
        }
        "export" => {
            if let Some(ep) = endpoint {
                let body = format!(
                    "{{\"path\":{},\"tainted\":{}}}",
                    json_escape_str(&confined_path.to_string_lossy()),
                    tainted
                );
                let resp = post_loopback_handoff_http(&ep, "/v1/handoff/export", &body)?;
                println!("daehanctl handoff export ok (endpoint={ep}): {resp}");
                return Ok(());
            }
            if let Some(mdir) = model_dir {
                let backend = NativeDaehanBackend::load(&mdir, prefer_sim, max_seq_len)?;
                let sum = backend
                    .export_session_handoff(&confined_path, tainted, 0)
                    .map_err(|e| e.to_string())?;
                println!(
                    "daehanctl handoff export ok: path={} seq_len={} bytes={} payload_sha256={}",
                    sum.path.display(),
                    sum.seq_len,
                    sum.bytes_written,
                    sum.payload_sha256_hex
                );
                return Ok(());
            }
            let ring = ipc_ring.unwrap_or_else(|| PathBuf::from(DEFAULT_IPC_RING_PATH));
            let pkt = IpcControlPacket {
                op: IpcControlOp::ExportHandoffState,
                request_id: unix_epoch_secs().max(1),
                max_new_tokens: 0,
                temperature_milli: 0,
                tainted,
                use_sensory_ring: false,
                prompt_utf8: confined_path.to_string_lossy().into_owned(),
                image_path_utf8: String::new(),
            };
            let (resp, rtt_ms) =
                send_control_over_shared_ipc(&ring, &pkt, Duration::from_secs(60))?;
            if resp.text_utf8.starts_with("ERROR:") {
                return Err(resp.text_utf8);
            }
            println!(
                "daehanctl handoff export ok (ipc_ring={}, ipc_rtt_ms={:.3}): {}",
                ring.display(),
                rtt_ms,
                resp.text_utf8
            );
            Ok(())
        }
        "import" => {
            if let Some(ep) = endpoint {
                let body = format!(
                    "{{\"path\":{}}}",
                    json_escape_str(&confined_path.to_string_lossy())
                );
                let resp = post_loopback_handoff_http(&ep, "/v1/handoff/import", &body)?;
                println!("daehanctl handoff import ok (endpoint={ep}): {resp}");
                return Ok(());
            }
            if let Some(mdir) = model_dir {
                let backend = NativeDaehanBackend::load(&mdir, prefer_sim, max_seq_len)?;
                let sum = backend
                    .import_session_handoff(&confined_path)
                    .map_err(|e| e.to_string())?;
                println!(
                    "daehanctl handoff import ok: path={} seq_len={} kv_quant={} tainted={} payload_sha256={}",
                    sum.path.display(),
                    sum.seq_len,
                    sum.kv_quant_mode.as_str(),
                    sum.tainted,
                    sum.payload_sha256_hex
                );
                return Ok(());
            }
            let ring = ipc_ring.unwrap_or_else(|| PathBuf::from(DEFAULT_IPC_RING_PATH));
            let pkt = IpcControlPacket {
                op: IpcControlOp::ImportHandoffState,
                request_id: unix_epoch_secs().max(1),
                max_new_tokens: 0,
                temperature_milli: 0,
                tainted,
                use_sensory_ring: false,
                prompt_utf8: confined_path.to_string_lossy().into_owned(),
                image_path_utf8: String::new(),
            };
            let (resp, rtt_ms) =
                send_control_over_shared_ipc(&ring, &pkt, Duration::from_secs(60))?;
            if resp.text_utf8.starts_with("ERROR:") {
                return Err(resp.text_utf8);
            }
            println!(
                "daehanctl handoff import ok (ipc_ring={}, ipc_rtt_ms={:.3}): {}",
                ring.display(),
                rtt_ms,
                resp.text_utf8
            );
            Ok(())
        }
        other => Err(format!(
            "unknown handoff subcommand '{other}': expected export, import, or verify"
        )),
    }
}
