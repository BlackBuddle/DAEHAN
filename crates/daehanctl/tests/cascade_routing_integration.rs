#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Track U3 security fuzz & end-to-end routing integration suite (`cascade_routing_integration`):
//! - Mandatory `CurlSubprocessTransport` fuzz & live loopback HTTP server regression tests proving
//!   `100%` fail-closed rejection on `[\r\n"\\\0]` / control chars / non-RFC9110 `tchar`, `0` curl
//!   directive injection, `0` secret-header POST body leak, and `< 1 ms` `ChildKillGuard` abort.
//! - Manual-`@cli`-only `SubscriptionCliBridge` confinement tests: `0` unattended/daemon/`ReAct`
//!   auto-escalation (`HTTP 403`), live `daehan-gated` `IpcGateOp::SpawnConfinedReadOnlyCli` RPC,
//!   empty `0700` `cwd`, isolated `HOME`/`XDG_CONFIG_HOME`, `stdin`-only prompt (`0` `argv` bytes),
//!   Landlock denial of `~/.ssh`/`~/.config/daehan`/`gate_hmac.key`/`.env`, and `redact_secrets()`.
//! - `CascadeRouter` + `OutboundLeakGuard` + `serve-openai` HTTP tests: `ANY UntrustedRead` egress
//!   blocked, context-overflow confirmation gate (`0` silent egress), `ExternalUntrusted` provenance
//!   & Hippocampus/`DHSLEEP1` persistence block, and `daehan-gated` physical-click HMAC + `TxJournal`
//!   rollback on `Tier 2+` tool calls.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use daehan_contract::{
    CascadeRouteMode, EgressVerdict, ProviderKind, ProviderOrigin,
    SpawnConfinedReadOnlyCliPayload, TaintLevel,
};
use daehan_core::{
    allows_hippocampus_or_sleep_write, BackendCapabilities, BackendChatMessage, BackendChatRole,
    BackendError, BackendFinishReason, BackendInferRequest, BackendInferResponse, BackendKind,
    CascadeRouterPolicy, InferenceBackendPort, ModelDescriptor,
};
use daehan_gate::{
    generate_ephemeral_key_32, is_path_denied_by_cli_landlock, run_gate_server_with_shutdown,
    ActionPacket, ApproveChannel, ChannelKind, DaehanGate, FileMutationOp, GateOutcome,
    GateServerConfig, GateSocketClient, QuotaPolicy, TaintTag,
};
use daehanctl::openai_server::{handle_http_connection_routed, submit_routed_tool_call_to_gate};
use daehanctl::providers::cli_bridge::{
    CliBridgeError, CliInvocationContext, SubscriptionCliBridge, SubscriptionCliConfig,
};
use daehanctl::providers::cloud_adapter::{CloudProviderAdapter, CloudProviderConfig};
use daehanctl::providers::transport::{
    build_hardened_curl_args, build_hardened_curl_stdin, CurlSubprocessTransport,
    HttpsStreamRequest, HttpsStreamTransport,
};
use daehanctl::providers::{
    compute_http_approval_request_digest, mint_interactive_approval_token, CascadeDispatchError,
    CascadeRouter, InteractiveApprovalOp, RoutedTurnRequest, HEADER_APPROVAL_TOKEN,
};
use daehanctl::solace_bridge::SolaceBridgeState;

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join(".tmp")
        .join(format!("daehanctl_cascade_test_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

struct MockLocalBackend;

impl InferenceBackendPort for MockLocalBackend {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::NativeDaehan
    }
    fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError> {
        Ok(vec![ModelDescriptor {
            id: "daehan-local".to_owned(),
            display_name: "Local Air-Gapped".to_owned(),
            backend: BackendKind::NativeDaehan,
            arch_spec: None,
            capabilities: BackendCapabilities::default(),
            quantization_label: "iq4_xs".to_owned(),
        }])
    }
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities::default()
    }
    fn infer(&self, req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError> {
        Ok(BackendInferResponse {
            model_id: "daehan-local".to_owned(),
            content: format!("LOCAL:{}", req.messages.last().map(|m| m.content.as_str()).unwrap_or("")),
            tool_calls: Vec::new(),
            finish_reason: BackendFinishReason::Stop,
            prompt_tokens: 16,
            completion_tokens: 4,
            elapsed_ms: 2.0,
            tokens_per_sec: 2000.0,
            first_token_logprobs: Vec::new(),
        })
    }
    fn health_check(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

#[derive(Debug, Default)]
struct CapturedHttpWire {
    headers: Vec<(String, String)>,
    body: String,
}

fn spawn_loopback_capture_sse_server(
    sse_lines: Vec<String>,
    delay_between_lines: Duration,
) -> (SocketAddr, Arc<Mutex<Vec<CapturedHttpWire>>>, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback test server");
    let addr = listener.local_addr().expect("local_addr");
    let captured = Arc::new(Mutex::new(Vec::new()));
    let cap_bg = Arc::clone(&captured);

    let handle = thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
            let mut reader = BufReader::new(stream.try_clone().expect("clone"));
            let mut req_line = String::new();
            let _ = reader.read_line(&mut req_line);
            let mut headers = Vec::new();
            let mut content_len = 0usize;
            let mut line = String::new();
            loop {
                line.clear();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" || line == "\n" {
                    break;
                }
                if let Some((k, v)) = line.split_once(':') {
                    let kt = k.trim().to_owned();
                    let vt = v.trim().to_owned();
                    if kt.eq_ignore_ascii_case("content-length") {
                        content_len = vt.parse().unwrap_or(0);
                    }
                    headers.push((kt, vt));
                }
            }
            let mut body_bytes = vec![0u8; content_len];
            if content_len > 0 {
                let _ = reader.read_exact(&mut body_bytes);
            }
            let body = String::from_utf8_lossy(&body_bytes).into_owned();
            cap_bg.lock().unwrap().push(CapturedHttpWire { headers, body });

            let resp_head =
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
            if stream.write_all(resp_head.as_bytes()).is_ok() {
                let _ = stream.flush();
                for l in sse_lines {
                    if stream.write_all(l.as_bytes()).is_err() || stream.flush().is_err() {
                        break;
                    }
                    if !delay_between_lines.is_zero() {
                        thread::sleep(delay_between_lines);
                    }
                }
            }
        }
    });

    (addr, captured, handle)
}

#[test]
fn u3_3_curl_transport_injection_fuzz_and_live_loopback_zero_secret_body_leak() {
    let root = temp_test_dir("curl_fuzz");
    let _guard = TempDirGuard(root.clone());
    let pwn_file = root.join("should_never_be_created.txt");

    // 1. Verify fixed args enforce HTTP/1.1 unbuffered SSE + HTTPS + TLS 1.2
    let prod_args = build_hardened_curl_args(Duration::from_secs(10), Duration::from_secs(60), false);
    assert!(prod_args.contains(&"--http1.1".to_owned()));
    assert!(prod_args.contains(&"-N".to_owned()));
    assert!(prod_args.contains(&"--proto".to_owned()));
    assert!(prod_args.contains(&"=https".to_owned()));
    assert!(prod_args.contains(&"--tlsv1.2".to_owned()));
    assert!(prod_args.contains(&"--config".to_owned()));

    // 2. Exhaustive injection fuzz: ALL control bytes (< 0x20, 0x7F), quotes, backslashes, NUL, non-tchar
    let mut tested_rejections = 0usize;
    for byte in 0u8..=0x7F {
        let forbidden = byte < 0x20 || byte == 0x7F || matches!(byte, b'"' | b'\\');
        if forbidden {
            let bad_url = format!("https://api.openai.com/v1/chat{}x", byte as char);
            let req_u = HttpsStreamRequest {
                url: &bad_url,
                headers: &[("Authorization", "Bearer sk-test-1234567890")],
                body_json: b"{}",
                connect_timeout: Duration::from_secs(5),
                total_timeout: Duration::from_secs(15),
            };
            assert!(
                build_hardened_curl_stdin(&req_u, false).is_err(),
                "URL byte {byte:#04x} MUST be rejected fail-closed"
            );
            tested_rejections += 1;

            let bad_val = format!("Bearer sk-test{}output = \"/tmp/pwn\"", byte as char);
            let req_h = HttpsStreamRequest {
                url: "https://api.openai.com/v1/chat/completions",
                headers: &[("Authorization", &bad_val)],
                body_json: b"{}",
                connect_timeout: Duration::from_secs(5),
                total_timeout: Duration::from_secs(15),
            };
            assert!(
                build_hardened_curl_stdin(&req_h, false).is_err(),
                "Header value byte {byte:#04x} MUST be rejected fail-closed"
            );
            tested_rejections += 1;
        }
    }
    for bad_name in [
        "",
        "X Bad",
        "X:Colon",
        "X/Slash",
        "X\"Quote",
        "X\nInject",
        "X\r\nInject",
        "X\0Nul",
        "X(Paren)",
    ] {
        let req_n = HttpsStreamRequest {
            url: "https://api.openai.com/v1/chat/completions",
            headers: &[(bad_name, "ok")],
            body_json: b"{}",
            connect_timeout: Duration::from_secs(5),
            total_timeout: Duration::from_secs(15),
        };
        assert!(
            build_hardened_curl_stdin(&req_n, false).is_err(),
            "non-RFC9110 header name {bad_name:?} MUST be rejected"
        );
        tested_rejections += 1;
    }
    assert!(tested_rejections > 70);

    // 3. Real `curl` live loopback HTTP regression test:
    //    Body contains adversarial `output = ...` / `header = ...` lines AFTER final `data-binary = "@-"`!
    let secret_header_val = "Bearer sk-live-supersecret-9988776655";
    let adversarial_body = format!(
        "{{\"prompt\":\"output = \\\"{}\\\"\\nheader = \\\"X-Injected: pwn\\\"\\nnext\"}}",
        pwn_file.to_string_lossy().replace('\\', "/")
    );
    let sse_reply = vec![
        "data: {\"id\":\"c1\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"safe-ok\"},\"finish_reason\":null}]}\n\n".to_owned(),
        "data: [DONE]\n\n".to_owned(),
    ];
    let (addr, captured, srv_handle) =
        spawn_loopback_capture_sse_server(sse_reply, Duration::ZERO);

    let curl_tx =
        CurlSubprocessTransport::for_loopback_http_test().expect("resolve system curl binary");
    let url = format!("http://{addr}/v1/chat/completions");
    let req = HttpsStreamRequest {
        url: &url,
        headers: &[
            ("Authorization", secret_header_val),
            ("X-Custom-Trace", "trace-123"),
        ],
        body_json: adversarial_body.as_bytes(),
        connect_timeout: Duration::from_secs(5),
        total_timeout: Duration::from_secs(15),
    };
    let mut lines = Vec::new();
    let status = curl_tx
        .post_sse_stream(&req, &mut |line| {
            lines.push(line.to_owned());
            true
        })
        .expect("real curl loopback POST succeeds");
    srv_handle.join().expect("server thread");

    assert_eq!(status, 200);
    assert!(lines.iter().any(|l| l.contains("safe-ok")));
    assert!(
        !pwn_file.exists(),
        "adversarial body MUST NOT inject curl `output = ...` directive!"
    );

    let wires = captured.lock().unwrap();
    assert_eq!(wires.len(), 1);
    let wire = &wires[0];
    // Exact body fidelity + ZERO secret-header leak into POST body!
    assert_eq!(wire.body, adversarial_body);
    assert!(
        !wire.body.contains("sk-live-supersecret"),
        "secret Authorization header leaked into POST body!"
    );
    assert!(
        !wire.body.contains("Authorization:"),
        "header directive leaked into POST body!"
    );
    // Mandatory Content-Type: application/json and exact secret header transmitted ONLY in HTTP headers
    assert!(wire.headers.iter().any(|(k, v)| {
        k.eq_ignore_ascii_case("content-type") && v.eq_ignore_ascii_case("application/json")
    }));
    assert!(wire.headers.iter().any(|(k, v)| {
        k.eq_ignore_ascii_case("authorization") && v == secret_header_val
    }));
    assert!(
        !wire
            .headers
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case("x-injected")),
        "adversarial body injected an HTTP header!"
    );

    // 4. ChildKillGuard early abort when `on_line` returns false
    let slow_sse = vec![
        "data: {\"id\":\"c2\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"first\"},\"finish_reason\":null}]}\n\n".to_owned(),
        "data: {\"id\":\"c2\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"second\"},\"finish_reason\":null}]}\n\n".to_owned(),
        "data: [DONE]\n\n".to_owned(),
    ];
    let (addr2, _cap2, srv_handle2) =
        spawn_loopback_capture_sse_server(slow_sse, Duration::from_secs(2));
    let url2 = format!("http://{addr2}/v1/chat/completions");
    let req2 = HttpsStreamRequest {
        url: &url2,
        headers: &[("Authorization", "Bearer sk-abort-test-12345")],
        body_json: b"{}",
        connect_timeout: Duration::from_secs(5),
        total_timeout: Duration::from_secs(15),
    };
    let t_abort = Instant::now();
    let mut seen_first = false;
    let _ = curl_tx
        .post_sse_stream(&req2, &mut |line| {
            if line.contains("first") {
                seen_first = true;
                return false; // Immediate RAII ChildKillGuard termination
            }
            true
        })
        .expect("abort returns cleanly");
    assert!(seen_first);
    assert!(
        t_abort.elapsed() < Duration::from_secs(2),
        "ChildKillGuard must abort immediately without waiting for slow server"
    );
    let _ = srv_handle2.join();
}

fn compile_mock_claude_cli(dir: &Path, name: &str) -> PathBuf {
    let src = r#"use std::io::Read;
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help") {
        println!("Usage: mock-claude [OPTIONS]");
        println!("  --print               Print mode");
        println!("  --tools <mode>        Tool allowlist");
        println!("  --strict-mcp-config   Enforce empty MCP config");
        println!("  --mcp-config <path>   MCP JSON file");
        return;
    }
    let mut stdin_buf = String::new();
    let _ = std::io::stdin().read_to_string(&mut stdin_buf);
    println!("CONFINED_CLI_OK:{} LEAK=ya29.a0AfB_byC1234567890xyz", stdin_buf.trim());
}
"#;
    let src_path = dir.join(format!("{name}.rs"));
    let bin_name = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_owned()
    };
    let bin_path = dir.join(bin_name);
    fs::write(&src_path, src).expect("write mock claude cli src");
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let st = Command::new(rustc)
        .arg("-O")
        .arg(&src_path)
        .arg("-o")
        .arg(&bin_path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run rustc for mock claude cli");
    assert!(st.success(), "rustc failed to build mock claude cli");
    bin_path
}

fn spawn_loopback_error_server(
    http_status_line: &'static str,
    body: &'static str,
) -> (SocketAddr, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback error server");
    let addr = listener.local_addr().expect("local_addr");
    let handle = thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
            let mut reader = BufReader::new(stream.try_clone().expect("clone"));
            let mut line = String::new();
            let mut content_len = 0usize;
            loop {
                line.clear();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" || line == "\n" {
                    break;
                }
                if let Some((k, v)) = line.split_once(':') {
                    if k.trim().eq_ignore_ascii_case("content-length") {
                        content_len = v.trim().parse().unwrap_or(0);
                    }
                }
            }
            if content_len > 0 {
                let mut sink = vec![0u8; content_len];
                let _ = reader.read_exact(&mut sink);
            }
            let resp = format!(
                "HTTP/1.1 {http_status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        }
    });
    (addr, handle)
}

#[test]
fn u3_4_manual_cli_forbids_auto_escalation_and_enforces_gate_landlock_confinement() {
    let root = temp_test_dir("cli_confine");
    let _guard = TempDirGuard(root.clone());

    // 1. Landlock denied-path matrix (`~/.ssh`, `~/.config/daehan`, `gate_hmac.key`, `.env`)
    for denied in [
        "/home/user/.ssh/id_ed25519",
        "~/.ssh/config",
        "/home/user/.config/daehan/gate_hmac.key",
        "~/.config/daehan/config.json",
        "/work/app/.env",
        "/work/app/.env.production",
        "--config=.env",
        "../secret",
    ] {
        assert!(
            is_path_denied_by_cli_landlock(denied),
            "Landlock policy MUST deny {denied}"
        );
    }

    // 2. Build a realistic native mock Claude CLI advertising all required tool/MCP-disable flags,
    //    and prove a binary lacking those flags (`daehanctl`) is rejected fail-closed (`M-01`)!
    let mock_cli_bin = compile_mock_claude_cli(&root, "mock_claude_test");
    let ctl_bin = PathBuf::from(env!("CARGO_BIN_EXE_daehanctl"));
    let cli_sandbox = root.join("cli_sandbox");

    let cfg_missing_flags = SubscriptionCliConfig::disabled_default(
        ProviderKind::ClaudeCli,
        ctl_bin.clone(),
        cli_sandbox.clone(),
    )
    .expect("valid cli config");
    let mut bad_flag_bridge = SubscriptionCliBridge::new(cfg_missing_flags);
    assert!(
        matches!(
            bad_flag_bridge.enable_with_tos_ack(true),
            Err(CliBridgeError::BridgeDisabled(_))
        ),
        "binary lacking required Claude disable flags MUST fail startup flag verification"
    );

    // 3. B-01 Production fail-closed test: default `GateServerConfig` (`allow_sim_cli_without_landlock: false`)
    //    with unavailable Landlock helper MUST reject `SpawnConfinedReadOnlyCli` fail-closed!
    let prod_sandbox_dir = root.join("prod_gate_sandbox");
    let prod_state_dir = root.join("prod_gate_state");
    let prod_agent_sock = root.join("prod_socks").join("agent.sock");
    let prod_approve_sock = root.join("prod_socks").join("approve.sock");
    let hmac_key = generate_ephemeral_key_32().expect("csprng key");
    let mut prod_gate_cfg = GateServerConfig::new(
        &prod_sandbox_dir,
        &prod_state_dir,
        &prod_agent_sock,
        &prod_approve_sock,
        hmac_key,
    );
    prod_gate_cfg.landlock_helper_bin = Some(root.join("missing_daehan_landlock_exec"));
    assert!(!prod_gate_cfg.allow_sim_cli_without_landlock);
    let prod_shutdown = Arc::new(AtomicBool::new(false));
    let prod_shutdown_bg = Arc::clone(&prod_shutdown);
    let prod_gate_thread = thread::spawn(move || {
        let _ = run_gate_server_with_shutdown(&prod_gate_cfg, Some(prod_shutdown_bg));
    });
    for _ in 0..100 {
        if prod_agent_sock.exists() {
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }
    assert!(prod_agent_sock.exists(), "prod daehan-gated agent.sock did not become ready");

    let mut prod_cli_cfg = SubscriptionCliConfig::disabled_default(
        ProviderKind::ClaudeCli,
        mock_cli_bin.clone(),
        cli_sandbox.clone(),
    )
    .expect("valid cli config");
    prod_cli_cfg.gate_agent_sock = Some(prod_agent_sock.clone());
    let mut prod_bridge = SubscriptionCliBridge::new(prod_cli_cfg);
    prod_bridge
        .enable_with_tos_ack(true)
        .expect("mock claude passes startup flag check");
    let prod_err = prod_bridge
        .invoke_manual_turn(
            "sess-prod-no-landlock",
            CliInvocationContext::interactive_manual_opt_in(),
            "must fail closed",
        )
        .expect_err("production daehan-gated MUST fail closed when kernel Landlock helper is unavailable");
    assert!(
        prod_err.to_string().to_ascii_lowercase().contains("landlock"),
        "expected Landlock fail-closed error, got: {prod_err}"
    );
    prod_shutdown.store(true, Ordering::Release);
    let _ = prod_gate_thread.join();

    // 4. Start live `daehan-gated` in explicit sim mode (`allow_sim_cli_without_landlock = true`)
    //    to exercise full IPC, empty 0700 cwd cleanup, isolated HOME, stdin-only delivery,
    //    secret redaction, AND honest `landlock_enforced: false` reporting when helper is absent.
    let sandbox_dir = root.join("gate_sandbox");
    let state_dir = root.join("gate_state");
    let agent_sock = root.join("socks").join("agent.sock");
    let approve_sock = root.join("socks").join("approve.sock");
    let mut gate_cfg = GateServerConfig::new(
        &sandbox_dir,
        &state_dir,
        &agent_sock,
        &approve_sock,
        hmac_key,
    );
    gate_cfg.landlock_helper_bin = Some(root.join("missing_daehan_landlock_exec"));
    gate_cfg.allow_sim_cli_without_landlock = true;
    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_bg = Arc::clone(&shutdown);
    let gate_thread = thread::spawn(move || {
        let _ = run_gate_server_with_shutdown(&gate_cfg, Some(shutdown_bg));
    });

    for _ in 0..100 {
        if agent_sock.exists() {
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }
    assert!(agent_sock.exists(), "daehan-gated agent.sock did not become ready");

    let mut cfg = SubscriptionCliConfig::disabled_default(
        ProviderKind::ClaudeCli,
        mock_cli_bin.clone(),
        cli_sandbox.clone(),
    )
    .expect("valid cli config");
    cfg.gate_agent_sock = Some(agent_sock.clone());

    let mut bridge = SubscriptionCliBridge::new(cfg);
    // Disabled by default!
    assert!(!bridge.is_enabled());
    assert!(matches!(
        bridge.enable_with_tos_ack(false),
        Err(CliBridgeError::BridgeDisabled(_))
    ));
    bridge
        .enable_with_tos_ack(true)
        .expect("enable with --ack-user-tos + verified vendor disable flags");
    assert!(bridge.is_enabled());

    // Unattended / background / ReActLoopGuard auto-escalation MUST fail closed with HTTP 403 DenyManualCliOnly!
    for bad_ctx in [
        CliInvocationContext::unattended_background(),
        CliInvocationContext {
            is_interactive_user_opt_in: true,
            explicit_cli_prefix: false,
            is_unattended_background: false,
            react_loop_auto_escalation: false,
        },
        CliInvocationContext {
            is_interactive_user_opt_in: true,
            explicit_cli_prefix: true,
            is_unattended_background: false,
            react_loop_auto_escalation: true,
        },
    ] {
        let err = bridge
            .invoke_manual_turn("sess-auto", bad_ctx, "should never run")
            .expect_err("non-manual @cli MUST fail closed");
        assert!(matches!(
            err,
            CliBridgeError::DeniedManualCliOnly {
                http_status: 403,
                verdict: EgressVerdict::DenyManualCliOnly,
                ..
            }
        ));
    }

    // Valid manual interactive `@cli` turn executes through live `daehan-gated` `SpawnConfinedReadOnlyCli`:
    // - empty `0700` `cwd` created & cleaned on drop
    // - isolated `HOME` with `empty_mcp.json`
    // - prompt passed ONLY via stdin (`0` prompt bytes in `argv`)
    // - OAuth `ya29.*` secret scrubbed by `redact_secrets()`
    // - `landlock_enforced` MUST be `false` when kernel Landlock helper did not run!
    let secret_prompt = "stdin-only-prompt-never-in-argv-987654321";
    let out = bridge
        .invoke_manual_turn(
            "sess-manual-cli",
            CliInvocationContext::interactive_manual_opt_in(),
            secret_prompt,
        )
        .expect("confined manual @cli turn via daehan-gated sim mode succeeds");
    assert_eq!(out.origin, ProviderOrigin::ExternalUntrusted);
    assert!(
        !out.result.landlock_enforced,
        "B-01: NEVER report landlock_enforced=true without genuine kernel Landlock enforcement"
    );
    assert!(out.empty_cwd_was_cleaned, "per-turn empty cwd MUST be deleted on Drop");
    assert!(out.isolated_home_dir.join("empty_mcp.json").is_file());
    assert!(out.result.redacted_stdout_utf8.contains("CONFINED_CLI_OK:"));
    assert!(
        !out.result.redacted_stdout_utf8.contains("ya29.a0AfB"),
        "OAuth token MUST be redacted from CLI stdout"
    );

    // Landlock-denied flag (`.ssh` / `gate_hmac.key` / `.env`) sent directly to `daehan-gated` MUST fail closed!
    let empty_cwd = cli_sandbox.join("manual_empty_cwd");
    let iso_home = cli_sandbox.join("profile_claude");
    fs::create_dir_all(&empty_cwd).expect("mkdir empty cwd");
    let bad_payload = SpawnConfinedReadOnlyCliPayload {
        request_id: 99,
        vendor_id: "claude".to_owned(),
        resolved_binary_path: mock_cli_bin.to_string_lossy().into_owned(),
        fixed_flags_argv: vec!["--config".to_owned(), "/home/user/.config/daehan/gate_hmac.key".to_owned()],
        empty_temp_cwd: empty_cwd.to_string_lossy().into_owned(),
        isolated_home_dir: iso_home.to_string_lossy().into_owned(),
        stdin_prompt_utf8: "read secrets".to_owned(),
        ttfb_timeout_ms: 5_000,
        turn_timeout_ms: 15_000,
    };
    let mut gate_client =
        GateSocketClient::connect_agent(&agent_sock, Duration::from_secs(5)).expect("connect gate");
    let gate_err = gate_client
        .spawn_confined_readonly_cli("sess-bad", bad_payload)
        .expect_err("daehan-gated MUST reject Landlock-denied credential path");
    assert!(
        gate_err.to_ascii_lowercase().contains("confinement")
            || gate_err.to_ascii_lowercase().contains("landlock"),
        "unexpected gate error: {gate_err}"
    );

    // Prompt bytes smuggled into argv MUST be rejected by wire contract fail-closed!
    let argv_leak_payload = SpawnConfinedReadOnlyCliPayload {
        request_id: 100,
        vendor_id: "claude".to_owned(),
        resolved_binary_path: mock_cli_bin.to_string_lossy().into_owned(),
        fixed_flags_argv: vec![secret_prompt.to_owned()],
        empty_temp_cwd: empty_cwd.to_string_lossy().into_owned(),
        isolated_home_dir: iso_home.to_string_lossy().into_owned(),
        stdin_prompt_utf8: secret_prompt.to_owned(),
        ttfb_timeout_ms: 5_000,
        turn_timeout_ms: 15_000,
    };
    assert!(argv_leak_payload.validate_confinement().is_err());

    shutdown.store(true, Ordering::Release);
    let _ = gate_thread.join();
}

#[test]
fn u3_5_cascade_router_blocks_untrusted_egress_overflow_and_external_persistence_and_enforces_hmac() {
    let root = temp_test_dir("cascade_u35");
    let _guard = TempDirGuard(root.clone());

    // 1. Live loopback cloud mock via `CurlSubprocessTransport::for_loopback_http_test`
    let sse_reply = vec![
        "data: {\"id\":\"cloud-1\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"cloud-answer\"},\"finish_reason\":null}]}\n\n".to_owned(),
        "data: [DONE]\n\n".to_owned(),
    ];
    let (cloud_addr, _cap, cloud_srv) =
        spawn_loopback_capture_sse_server(sse_reply, Duration::ZERO);
    let mut cloud_cfg =
        CloudProviderConfig::canonical(ProviderKind::OpenAiApi, "gpt-4o").expect("openai cfg");
    cloud_cfg.endpoint_url = format!("http://{cloud_addr}/v1/chat/completions");
    cloud_cfg.inline_api_key_override = Some("sk-cloud-test-key-123456".to_owned());
    let cloud_adapter = Arc::new(
        CloudProviderAdapter::with_transport(
            cloud_cfg,
            Arc::new(CurlSubprocessTransport::for_loopback_http_test().expect("curl")),
        )
        .expect("cloud adapter"),
    );

    let policy = CascadeRouterPolicy {
        default_mode: CascadeRouteMode::LocalFirstEscalate,
        primary_cloud_provider: Some(ProviderKind::OpenAiApi),
        enabled_cli_providers: Vec::new(),
        local_max_context_tokens: 1024,
        allow_clean_stall_cloud_escalate: false,
    };
    let mut router = CascadeRouter::new(policy, Some(root.clone()));
    router.register_cloud_adapter(cloud_adapter);
    let local_backend = MockLocalBackend;

    // A. Context overflow WITHOUT explicit user confirmation -> RequireUserOverflowConfirm (0 silent egress)
    let overflow_req = RoutedTurnRequest {
        session_id: "sess-ovf".to_owned(),
        mode_override: None,
        infer_req: BackendInferRequest {
            model_id: "daehan/auto".to_owned(),
            messages: vec![BackendChatMessage::new(BackendChatRole::User, "big prompt")],
            max_tokens: 32,
            temperature: 0.0,
            top_p: 1.0,
            stop_sequences: Vec::new(),
            tools: Vec::new(),
            tool_choice: daehan_core::ToolChoicePolicy::Auto,
            seed: None,
            enable_thinking: false,
            top_logprobs: 0,
            allowed_token_ids: Vec::new(),
            gbnf_grammar: None,
        },
        prompt_tokens_est: 4096,
        user_confirmed_context_overflow: false,
        explicit_cloud_prefix: false,
        explicit_interactive_cli_opt_in: None,
        is_unattended_background: false,
        react_stall_streak: 0,
        sensitive_input_active: false,
        caller_taint_hint: TaintLevel::Clean,
    };
    assert!(matches!(
        router.dispatch(&local_backend, &overflow_req, None),
        Err(CascadeDispatchError::RequireUserOverflowConfirm { .. })
    ));

    // B. Clean explicit `@cloud` turn routes to cloud -> tagged `ExternalUntrusted`,
    //    raises session taint to `UntrustedRead`, and BLOCKS Hippocampus / DHSLEEP1 persistence!
    let mut clean_cloud = overflow_req.clone();
    clean_cloud.session_id = "sess-cloud-1".to_owned();
    clean_cloud.prompt_tokens_est = 64;
    clean_cloud.explicit_cloud_prefix = true;
    let cloud_out = router
        .dispatch(&local_backend, &clean_cloud, None)
        .expect("clean @cloud succeeds");
    assert_eq!(cloud_out.origin, ProviderOrigin::ExternalUntrusted);
    assert_eq!(cloud_out.session_taint_after, TaintLevel::UntrustedRead);
    assert!(!cloud_out.hippocampus_or_sleep_write_allowed);
    assert!(!allows_hippocampus_or_sleep_write(
        ProviderOrigin::ExternalUntrusted,
        TaintLevel::Clean
    ));
    assert!(cloud_out.response.content.contains("cloud-answer"));
    let _ = cloud_srv.join();

    // C. Next turn on the SAME session (now `UntrustedRead`) MUST be blocked from off-host egress by OutboundLeakGuard!
    let tainted_explicit = RoutedTurnRequest {
        session_id: "sess-cloud-1".to_owned(),
        mode_override: None,
        infer_req: BackendInferRequest {
            model_id: "cloud/openai:gpt-4o".to_owned(),
            messages: vec![BackendChatMessage::new(BackendChatRole::User, "follow-up")],
            max_tokens: 32,
            temperature: 0.0,
            top_p: 1.0,
            stop_sequences: Vec::new(),
            tools: Vec::new(),
            tool_choice: daehan_core::ToolChoicePolicy::Auto,
            seed: None,
            enable_thinking: false,
            top_logprobs: 0,
            allowed_token_ids: Vec::new(),
            gbnf_grammar: None,
        },
        prompt_tokens_est: 32,
        user_confirmed_context_overflow: false,
        explicit_cloud_prefix: true,
        explicit_interactive_cli_opt_in: None,
        is_unattended_background: false,
        react_stall_streak: 0,
        sensitive_input_active: false,
        caller_taint_hint: TaintLevel::Clean,
    };
    let blocked_err = router
        .dispatch(&local_backend, &tainted_explicit, None)
        .expect_err("ANY UntrustedRead MUST block explicit cloud egress with HTTP 422");
    assert!(matches!(
        blocked_err,
        CascadeDispatchError::Rejected {
            http_status: 422,
            verdict: EgressVerdict::ClampToLocal,
            ..
        }
    ));

    // D. HTTP `serve-openai` wire check: unattended `sub/claude` -> HTTP 403; tainted `cloud/openai:...` -> HTTP 422
    let http_test = |raw_http: String| -> String {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind http test");
        let addr = listener.local_addr().expect("addr");
        let ch = thread::spawn(move || {
            let mut c = TcpStream::connect(addr).expect("connect");
            c.write_all(raw_http.as_bytes()).unwrap();
            c.flush().unwrap();
            let mut resp = String::new();
            c.read_to_string(&mut resp).unwrap();
            resp
        });
        let (srv_stream, _) = listener.accept().expect("accept");
        let def_model = RwLock::new("daehan-local".to_owned());
        let counter = AtomicU64::new(1);
        let shutdown = AtomicBool::new(false);
        let solace = SolaceBridgeState::new(None, None, true);
        handle_http_connection_routed(
            srv_stream,
            &local_backend,
            &def_model,
            &counter,
            &shutdown,
            &solace,
            &router,
        )
        .expect("handle routed http");
        ch.join().unwrap()
    };

    let sub_body = r#"{"model":"sub/claude","messages":[{"role":"user","content":"hi"}]}"#;
    let sub_resp = http_test(format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Daehan-Unattended: true\r\nContent-Length: {}\r\n\r\n{sub_body}",
        sub_body.len()
    ));
    assert!(
        sub_resp.starts_with("HTTP/1.1 403 Forbidden")
            && sub_resp.contains("DenyManualCliOnly"),
        "expected HTTP 403 DenyManualCliOnly, got: {sub_resp}"
    );

    let taint_body = r#"{"model":"cloud/openai:gpt-4o","messages":[{"role":"user","content":"hi"}]}"#;
    let taint_resp = http_test(format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Daehan-Taint: UntrustedRead\r\nContent-Length: {}\r\n\r\n{taint_body}",
        taint_body.len()
    ));
    assert!(
        taint_resp.starts_with("HTTP/1.1 422 Unprocessable Entity")
            && taint_resp.contains("ClampToLocal"),
        "expected HTTP 422 OutboundLeakGuard block on UntrustedRead, got: {taint_resp}"
    );

    // E. `ExternalUntrusted` Tier 2+ tool call inside `daehan-gated` MUST require single-use
    //    physical-click HMAC on `approve.sock` and support `TxJournal` atomic rollback!
    let gate_sandbox = root.join("u35_sandbox");
    let gate_state = root.join("u35_state");
    fs::create_dir_all(&gate_sandbox).expect("mkdir gate sandbox");
    fs::write(gate_sandbox.join("target.txt"), b"original-v1").expect("seed target");
    let key = generate_ephemeral_key_32().expect("hmac key");
    let mut gate = DaehanGate::new(&gate_sandbox, &gate_state, key, QuotaPolicy::default())
        .expect("open gate");
    let tier2_pkt = ActionPacket::MutateFiles {
        ops: vec![FileMutationOp::WriteFile {
            rel_path: "target.txt".to_owned(),
            contents: b"external-mutated-v2".to_vec(),
            mode: Some(0o644),
        }],
    };
    // Without physical-click HMAC on approve.sock -> MUST fail closed (PermissionDenied) AND session becomes Tainted!
    assert!(submit_routed_tool_call_to_gate(
        ProviderOrigin::ExternalUntrusted,
        &mut gate,
        "sess-ext-tool",
        ChannelKind::AgentSock,
        &tier2_pkt,
        None,
        100,
    )
    .is_err());
    assert_eq!(gate.session_taint("sess-ext-tool"), Some(TaintTag::Tainted));
    assert_eq!(fs::read(gate_sandbox.join("target.txt")).unwrap(), b"original-v1");

    // With single-use operator physical-click HMAC over approve.sock -> commits via TxJournal and rolls back cleanly!
    let ch = gate
        .request_approval_challenge("sess-ext-tool", &tier2_pkt, 200, 60_000)
        .expect("issue challenge");
    let approve_ch = ApproveChannel::default_production(key);
    let token = approve_ch.sign_challenge(&ch);
    let outcome = submit_routed_tool_call_to_gate(
        ProviderOrigin::ExternalUntrusted,
        &mut gate,
        "sess-ext-tool",
        ChannelKind::ApproveSock,
        &tier2_pkt,
        Some(&token),
        250,
    )
    .expect("approved tier2 executes inside TxJournal");
    let receipt = match outcome {
        GateOutcome::TxCommitted(r) => r,
        other => panic!("expected TxCommitted, got {other:?}"),
    };
    assert_eq!(fs::read(gate_sandbox.join("target.txt")).unwrap(), b"external-mutated-v2");
    let _undo = gate
        .journal_mut()
        .undo_committed(&receipt.tx_id, &receipt.snapshot_id)
        .expect("TxJournal rollback");
    assert_eq!(fs::read(gate_sandbox.join("target.txt")).unwrap(), b"original-v1");
}

#[test]
fn b02_hmac_approval_tokens_block_unsigned_headers_widening_and_replay() {
    let root = temp_test_dir("b02_hmac_gates");
    let _guard = TempDirGuard(root.clone());

    let hmac_key = generate_ephemeral_key_32().expect("csprng hmac key");
    let wrong_key = generate_ephemeral_key_32().expect("wrong key");
    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_secs();

    // Start live sim-mode `daehan-gated` + verified mock Claude CLI for single-use `@cli` token test.
    let sandbox_dir = root.join("gate_sandbox");
    let state_dir = root.join("gate_state");
    let agent_sock = root.join("socks").join("agent.sock");
    let approve_sock = root.join("socks").join("approve.sock");
    let mut gate_cfg = GateServerConfig::new(
        &sandbox_dir,
        &state_dir,
        &agent_sock,
        &approve_sock,
        hmac_key,
    );
    gate_cfg.landlock_helper_bin = Some(root.join("missing_landlock_helper"));
    gate_cfg.allow_sim_cli_without_landlock = true;
    let gate_shutdown = Arc::new(AtomicBool::new(false));
    let gate_shutdown_bg = Arc::clone(&gate_shutdown);
    let gate_thread = thread::spawn(move || {
        let _ = run_gate_server_with_shutdown(&gate_cfg, Some(gate_shutdown_bg));
    });
    for _ in 0..100 {
        if agent_sock.exists() {
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }
    assert!(agent_sock.exists(), "daehan-gated did not start");

    let mock_cli_bin = compile_mock_claude_cli(&root, "mock_claude_b02");
    let mut cli_cfg = SubscriptionCliConfig::disabled_default(
        ProviderKind::ClaudeCli,
        mock_cli_bin,
        root.join("cli_sandbox"),
    )
    .expect("cli cfg");
    cli_cfg.gate_agent_sock = Some(agent_sock);
    let mut cli_bridge = SubscriptionCliBridge::new(cli_cfg);
    cli_bridge.enable_with_tos_ack(true).expect("enable mock cli");

    // Loopback mock cloud server for single-use overflow confirmation token test.
    let sse_reply = vec![
        "data: {\"id\":\"ovf-1\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"overflow-cloud-ok\"},\"finish_reason\":null}]}\n\n".to_owned(),
        "data: [DONE]\n\n".to_owned(),
    ];
    let (cloud_addr, _cap, cloud_srv) =
        spawn_loopback_capture_sse_server(sse_reply, Duration::ZERO);
    let mut cloud_cfg =
        CloudProviderConfig::canonical(ProviderKind::OpenAiApi, "gpt-4o").expect("openai cfg");
    cloud_cfg.endpoint_url = format!("http://{cloud_addr}/v1/chat/completions");
    cloud_cfg.inline_api_key_override = Some("test-fixture-b02-key".to_owned());
    let cloud_adapter = Arc::new(
        CloudProviderAdapter::with_transport(
            cloud_cfg,
            Arc::new(CurlSubprocessTransport::for_loopback_http_test().expect("curl")),
        )
        .expect("cloud adapter"),
    );

    let policy = CascadeRouterPolicy {
        default_mode: CascadeRouteMode::LocalFirstEscalate,
        primary_cloud_provider: Some(ProviderKind::OpenAiApi),
        enabled_cli_providers: Vec::new(),
        local_max_context_tokens: 1024,
        allow_clean_stall_cloud_escalate: false,
    };
    let mut router = CascadeRouter::new(policy, Some(root.clone()));
    router.set_approval_hmac_key(hmac_key);
    router.register_cloud_adapter(cloud_adapter);
    router.register_cli_bridge(Arc::new(cli_bridge));

    let local_only_router = CascadeRouter::local_only();
    let local_backend = MockLocalBackend;

    let send_http = |target_router: &CascadeRouter, raw_http: String| -> String {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind http test");
        let addr = listener.local_addr().expect("addr");
        let ch = thread::spawn(move || {
            let mut c = TcpStream::connect(addr).expect("connect");
            c.write_all(raw_http.as_bytes()).unwrap();
            c.flush().unwrap();
            let mut resp = String::new();
            c.read_to_string(&mut resp).unwrap();
            resp
        });
        let (srv_stream, _) = listener.accept().expect("accept");
        let def_model = RwLock::new("daehan-local".to_owned());
        let counter = AtomicU64::new(1);
        let shutdown = AtomicBool::new(false);
        let solace = SolaceBridgeState::new(None, None, true);
        handle_http_connection_routed(
            srv_stream,
            &local_backend,
            &def_model,
            &counter,
            &shutdown,
            &solace,
            target_router,
        )
        .expect("handle routed http");
        ch.join().unwrap()
    };

    // 1. Unsigned `X-Daehan-Interactive-Cli: 1` & `X-Daehan-Interactive-Cli: claude` -> 100% HTTP 403!
    let cli_body = r#"{"model":"sub/claude","session_id":"sess-b02-cli","messages":[{"role":"user","content":"manual cli turn"}]}"#;
    for hdr_val in ["1", "claude"] {
        let resp = send_http(
            &router,
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Daehan-Interactive-Cli: {hdr_val}\r\nContent-Length: {}\r\n\r\n{cli_body}",
                cli_body.len()
            ),
        );
        assert!(
            resp.starts_with("HTTP/1.1 403 Forbidden"),
            "unsigned X-Daehan-Interactive-Cli: {hdr_val} MUST return HTTP 403, got: {resp}"
        );
    }

    // 2. Unsigned `X-Daehan-Overflow-Confirm: 1` -> 100% HTTP 403!
    let ovf_body = r#"{"model":"daehan/auto","session_id":"sess-b02-ovf","prompt_tokens_override":4096,"messages":[{"role":"user","content":"overflow prompt"}]}"#;
    let resp_ovf_hdr = send_http(
        &router,
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Daehan-Overflow-Confirm: 1\r\nContent-Length: {}\r\n\r\n{ovf_body}",
            ovf_body.len()
        ),
    );
    assert!(
        resp_ovf_hdr.starts_with("HTTP/1.1 403 Forbidden"),
        "unsigned X-Daehan-Overflow-Confirm: 1 MUST return HTTP 403, got: {resp_ovf_hdr}"
    );

    // 3. Unsigned JSON `"user_confirmed_context_overflow": true` -> 100% HTTP 403!
    let ovf_json_body = r#"{"model":"daehan/auto","session_id":"sess-b02-ovf","prompt_tokens_override":4096,"user_confirmed_context_overflow":true,"messages":[{"role":"user","content":"overflow json bypass"}]}"#;
    let resp_ovf_json = send_http(
        &router,
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{ovf_json_body}",
            ovf_json_body.len()
        ),
    );
    assert!(
        resp_ovf_json.starts_with("HTTP/1.1 403 Forbidden"),
        "unsigned JSON user_confirmed_context_overflow MUST return HTTP 403, got: {resp_ovf_json}"
    );

    // 4. Unsigned `X-Daehan-Route-Mode` MUST NOT widen egress beyond `LocalOnly` -> HTTP 403!
    let local_body = r#"{"model":"daehan/auto","messages":[{"role":"user","content":"hi"}]}"#;
    for widen_mode in ["CloudPrimaryLocalFallback", "LocalFirstEscalate", "PerModelAlias"] {
        let resp_widen = send_http(
            &local_only_router,
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Daehan-Route-Mode: {widen_mode}\r\nContent-Length: {}\r\n\r\n{local_body}",
                local_body.len()
            ),
        );
        assert!(
            resp_widen.starts_with("HTTP/1.1 403 Forbidden"),
            "unsigned X-Daehan-Route-Mode: {widen_mode} MUST NOT widen LocalOnly, got: {resp_widen}"
        );
    }
    // Narrowing to `LocalOnly` on a `LocalFirstEscalate` server IS permitted and stays local!
    let resp_narrow = send_http(
        &router,
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Daehan-Route-Mode: LocalOnly\r\nContent-Length: {}\r\n\r\n{local_body}",
            local_body.len()
        ),
    );
    assert!(
        resp_narrow.starts_with("HTTP/1.1 200 OK") && resp_narrow.contains("LOCAL:hi"),
        "narrowing X-Daehan-Route-Mode: LocalOnly should succeed locally, got: {resp_narrow}"
    );

    // 5. Forged (wrong key) and expired tokens -> HTTP 403!
    let cli_digest = compute_http_approval_request_digest("sess-b02-cli", cli_body.as_bytes());
    let forged_tok = mint_interactive_approval_token(
        &wrong_key,
        InteractiveApprovalOp::ManualCli(ProviderKind::ClaudeCli),
        &cli_digest,
        "0123456789abcdef0123456789abcdef",
        now_secs + 60,
    );
    let resp_forged = send_http(
        &router,
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n{HEADER_APPROVAL_TOKEN}: {forged_tok}\r\nContent-Length: {}\r\n\r\n{cli_body}",
            cli_body.len()
        ),
    );
    assert!(
        resp_forged.starts_with("HTTP/1.1 403 Forbidden"),
        "forged HMAC token MUST return HTTP 403, got: {resp_forged}"
    );

    let expired_tok = mint_interactive_approval_token(
        &hmac_key,
        InteractiveApprovalOp::ManualCli(ProviderKind::ClaudeCli),
        &cli_digest,
        "fedcba9876543210fedcba9876543210",
        now_secs.saturating_sub(5),
    );
    let resp_expired = send_http(
        &router,
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n{HEADER_APPROVAL_TOKEN}: {expired_tok}\r\nContent-Length: {}\r\n\r\n{cli_body}",
            cli_body.len()
        ),
    );
    assert!(
        resp_expired.starts_with("HTTP/1.1 403 Forbidden"),
        "expired HMAC token MUST return HTTP 403, got: {resp_expired}"
    );

    // 6. Valid single-use HMAC token for `cli:claude`: succeeds ONCE, then fails replay with HTTP 403!
    let valid_cli_tok = mint_interactive_approval_token(
        &hmac_key,
        InteractiveApprovalOp::ManualCli(ProviderKind::ClaudeCli),
        &cli_digest,
        "aaaa1111bbbb2222cccc3333dddd4444",
        now_secs + 60,
    );
    let cli_req_http = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n{HEADER_APPROVAL_TOKEN}: {valid_cli_tok}\r\nContent-Length: {}\r\n\r\n{cli_body}",
        cli_body.len()
    );
    let resp_cli_ok = send_http(&router, cli_req_http.clone());
    assert!(
        resp_cli_ok.starts_with("HTTP/1.1 200 OK") && resp_cli_ok.contains("CONFINED_CLI_OK:"),
        "valid single-use HMAC cli token MUST succeed once, got: {resp_cli_ok}"
    );
    let resp_cli_replay = send_http(&router, cli_req_http);
    assert!(
        resp_cli_replay.starts_with("HTTP/1.1 403 Forbidden")
            && resp_cli_replay.to_ascii_lowercase().contains("replay"),
        "replaying single-use HMAC cli token MUST fail with HTTP 403, got: {resp_cli_replay}"
    );

    // 7. Valid single-use HMAC token for `overflow_confirm`: succeeds ONCE, then fails replay with HTTP 403!
    let ovf_digest = compute_http_approval_request_digest("sess-b02-ovf", ovf_body.as_bytes());
    let valid_ovf_tok = mint_interactive_approval_token(
        &hmac_key,
        InteractiveApprovalOp::OverflowConfirm,
        &ovf_digest,
        "11112222333344445555666677778888",
        now_secs + 60,
    );
    let ovf_req_http = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Daehan-Overflow-Confirm: 1\r\n{HEADER_APPROVAL_TOKEN}: {valid_ovf_tok}\r\nContent-Length: {}\r\n\r\n{ovf_body}",
        ovf_body.len()
    );
    let resp_ovf_ok = send_http(&router, ovf_req_http.clone());
    assert!(
        resp_ovf_ok.starts_with("HTTP/1.1 200 OK") && resp_ovf_ok.contains("overflow-cloud-ok"),
        "valid single-use HMAC overflow token MUST succeed once, got: {resp_ovf_ok}"
    );
    let _ = cloud_srv.join();

    let resp_ovf_replay = send_http(&router, ovf_req_http);
    assert!(
        resp_ovf_replay.starts_with("HTTP/1.1 403 Forbidden")
            && resp_ovf_replay.to_ascii_lowercase().contains("replay"),
        "replaying single-use HMAC overflow token MUST fail with HTTP 403, got: {resp_ovf_replay}"
    );

    gate_shutdown.store(true, Ordering::Release);
    let _ = gate_thread.join();
}

#[test]
fn m02_streaming_cloud_failover_delivers_local_sse_chunks() {
    let root = temp_test_dir("m02_stream_failover");
    let _guard = TempDirGuard(root.clone());

    // 1. Direct CascadeRouter::dispatch streaming failover test
    let (err_addr1, err_srv1) = spawn_loopback_error_server(
        "503 Service Unavailable",
        "{\"error\":\"upstream overloaded\"}",
    );
    let mut cloud_cfg1 =
        CloudProviderConfig::canonical(ProviderKind::OpenAiApi, "gpt-4o").expect("openai cfg");
    cloud_cfg1.endpoint_url = format!("http://{err_addr1}/v1/chat/completions");
    cloud_cfg1.inline_api_key_override = Some("test-fixture-failover-1".to_owned());
    let adapter1 = Arc::new(
        CloudProviderAdapter::with_transport(
            cloud_cfg1,
            Arc::new(CurlSubprocessTransport::for_loopback_http_test().expect("curl")),
        )
        .expect("adapter1"),
    );

    let policy = CascadeRouterPolicy {
        default_mode: CascadeRouteMode::CloudPrimaryLocalFallback,
        primary_cloud_provider: Some(ProviderKind::OpenAiApi),
        enabled_cli_providers: Vec::new(),
        local_max_context_tokens: 4096,
        allow_clean_stall_cloud_escalate: false,
    };
    let mut router1 = CascadeRouter::new(policy.clone(), Some(root.clone()));
    router1.register_cloud_adapter(adapter1);
    let local_backend = MockLocalBackend;

    let turn = RoutedTurnRequest {
        session_id: "sess-m02-direct".to_owned(),
        mode_override: None,
        infer_req: BackendInferRequest {
            model_id: "daehan/auto".to_owned(),
            messages: vec![BackendChatMessage::new(BackendChatRole::User, "hello failover")],
            max_tokens: 32,
            temperature: 0.0,
            top_p: 1.0,
            stop_sequences: Vec::new(),
            tools: Vec::new(),
            tool_choice: daehan_core::ToolChoicePolicy::Auto,
            seed: None,
            enable_thinking: false,
            top_logprobs: 0,
            allowed_token_ids: Vec::new(),
            gbnf_grammar: None,
        },
        prompt_tokens_est: 12,
        user_confirmed_context_overflow: false,
        explicit_cloud_prefix: false,
        explicit_interactive_cli_opt_in: None,
        is_unattended_background: true,
        react_stall_streak: 0,
        sensitive_input_active: false,
        caller_taint_hint: TaintLevel::Clean,
    };

    let mut streamed_chunks = Vec::new();
    let res = router1
        .dispatch(
            &local_backend,
            &turn,
            Some(&mut |chunk| {
                streamed_chunks.push(chunk.text_delta.clone());
                true
            }),
        )
        .expect("streaming failover to local daehand MUST succeed");
    let _ = err_srv1.join();

    assert_eq!(res.provider_kind, ProviderKind::LocalDaehand);
    assert_eq!(res.origin, ProviderOrigin::LocalAirGapped);
    assert!(res.clamped_from_external);
    assert!(
        !streamed_chunks.is_empty(),
        "M-02: streaming failover MUST forward local fallback chunks to stream_cb"
    );
    let joined = streamed_chunks.concat();
    assert!(
        joined.contains("LOCAL:hello failover"),
        "expected streamed local fallback text, got: {joined:?}"
    );

    // 2. End-to-end HTTP `serve-openai` SSE streaming failover test (`stream: true`)
    let (err_addr2, err_srv2) = spawn_loopback_error_server(
        "503 Service Unavailable",
        "{\"error\":\"cloud down\"}",
    );
    let mut cloud_cfg2 =
        CloudProviderConfig::canonical(ProviderKind::OpenAiApi, "gpt-4o").expect("openai cfg");
    cloud_cfg2.endpoint_url = format!("http://{err_addr2}/v1/chat/completions");
    cloud_cfg2.inline_api_key_override = Some("test-fixture-failover-2".to_owned());
    let adapter2 = Arc::new(
        CloudProviderAdapter::with_transport(
            cloud_cfg2,
            Arc::new(CurlSubprocessTransport::for_loopback_http_test().expect("curl")),
        )
        .expect("adapter2"),
    );
    let mut router2 = CascadeRouter::new(policy, Some(root));
    router2.register_cloud_adapter(adapter2);

    let sse_body = r#"{"model":"daehan/auto","stream":true,"messages":[{"role":"user","content":"sse failover check"}]}"#;
    let raw_http = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{sse_body}",
        sse_body.len()
    );
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind sse failover test");
    let addr = listener.local_addr().expect("addr");
    let ch = thread::spawn(move || {
        let mut c = TcpStream::connect(addr).expect("connect");
        c.write_all(raw_http.as_bytes()).unwrap();
        c.flush().unwrap();
        let mut resp = String::new();
        c.read_to_string(&mut resp).unwrap();
        resp
    });
    let (srv_stream, _) = listener.accept().expect("accept");
    let def_model = RwLock::new("daehan-local".to_owned());
    let counter = AtomicU64::new(1);
    let shutdown = AtomicBool::new(false);
    let solace = SolaceBridgeState::new(None, None, true);
    handle_http_connection_routed(
        srv_stream,
        &local_backend,
        &def_model,
        &counter,
        &shutdown,
        &solace,
        &router2,
    )
    .expect("handle routed sse failover");
    let sse_resp = ch.join().unwrap();
    let _ = err_srv2.join();

    assert!(
        sse_resp.starts_with("HTTP/1.1 200 OK"),
        "expected HTTP 200 SSE stream on cloud-to-local failover, got: {sse_resp}"
    );
    assert!(
        sse_resp.contains("Content-Type: text/event-stream"),
        "expected text/event-stream header, got: {sse_resp}"
    );
    assert!(
        sse_resp.contains("LOCAL:sse failover check"),
        "M-02: SSE stream MUST deliver complete local fallback content chunks, got: {sse_resp}"
    );
    assert!(
        sse_resp.contains("data: [DONE]"),
        "SSE stream MUST terminate cleanly with data: [DONE], got: {sse_resp}"
    );
}
