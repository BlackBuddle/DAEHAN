// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unmocked E2-Spine integration verification for L4 `apps::saebyeok` (`v3.8`):
//! - Real `daehanctl openai-serve` / `serve-openai` on ephemeral `127.0.0.1:0` in BOTH
//!   `--profile desktop` and `--profile saebyeok` modes
//! - Always-on Pre-Body HTTP shield (`411`, `421`, `403`, `400` zero-secret-echo)
//! - `--profile desktop`: zero-config loopback UX, `Solace` coexistence, `/v1/shutdown -> 200`
//! - `--profile saebyeok`: `dht_`/`sbt_` Bearer RBAC (`401`/`403`/`429`), per-token sliding-window
//!   rate limit, `/v1/shutdown -> 404`, hard-disabled cloud fallback, `--models-pin` SHA-256 check,
//!   `/healthz?n=<nonce>` HMAC proof, `GET /v1/ros2/state` (valid, symlink/dir reject, `>2 MiB`),
//!   `"daehan-saebyeok"` / `"saebyeok-resident"` wire aliases, MCP `daehan_ros2_state` &
//!   `saebyeok_ros2_state`, and `daehanctl acp` JSON-RPC 2.0 stdio round-trip.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread;
use std::time::{Duration, Instant};

use daehan_contract::KvQuantMode;
use daehan_core::{
    encode_base64, json_escape_str, parse_json, BackendCapabilities, BackendError,
    BackendFinishReason, BackendInferRequest, BackendInferResponse, BackendKind,
    InferenceBackendPort, JsonValue, ModelDescriptor, RgbImage,
};
use daehan_gate::{hmac_sha256, to_hex};
use daehan_slab::emit_synthetic_dense_hf_fixture;
use daehanctl::apps::saebyeok::{
    build_initialize_result_json, candidate_ros2_state_paths,
    convert_acp_prompt_blocks_to_openai_content, ct_eq_32_xor_fold, generate_model_pin_toml_entry,
    is_saebyeok_model_alias, load_or_create_health_hmac_key, now_unix_secs,
    query_contains_forbidden_secret_param, read_ros2_state_http_response, resolve_wire_model_alias,
    scrub_token_secrets, validate_device_label, validate_loopback_bind_addr, AuthFailure,
    AuthFailureLimiter, GatewayProfile, ModelPinRegistry, PerTokenRateLimiter, ScopeMask,
    TokenStore, TokenStoreSnapshot, ACP_CLI_VERSION_BANNER, MAX_ROS2_STATE_BYTES, SCOPE_ADMIN,
    SCOPE_INFER, SCOPE_READ, TOKEN_PREFIX_DAEHAN, TOKEN_PREFIX_SAEBYEOK,
};
use daehanctl::apps::solace::SolaceBridgeState;
use daehanctl::apps::vlm::decode_wire_image_url;
use daehanctl::openai_server::{
    handle_http_connection_v38, run_openai_server, OpenAiServerBackendMode, OpenAiServerConfig,
    SaebyeokGatewaySecurity,
};
use daehanctl::openai_wire::GatewayAdmissionControl;
use daehanctl::providers::CascadeRouter;

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct MockStopGuard {
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl Drop for MockStopGuard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_daehanctl")
}

fn tmp_dir(tag: &str) -> TempDirGuard {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join(".tmp")
        .join(format!("saebyeok_l4_e2_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create test tmp dir");
    TempDirGuard(dir)
}

fn spawn_local_companion_upstream(model_name: &'static str, reply_text: &'static str) -> (String, MockStopGuard) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind companion mock");
    let addr = listener.local_addr().expect("local_addr");
    listener.set_nonblocking(true).expect("nonblocking");
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);

    let handle = thread::spawn(move || {
        while !stop_bg.load(Ordering::Acquire) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                    let mut raw = Vec::new();
                    let mut buf = [0u8; 4096];
                    loop {
                        match stream.read(&mut buf) {
                            Ok(0) => break,
                            Ok(n) => {
                                raw.extend_from_slice(&buf[..n]);
                                if let Some(sep) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                                    let head = String::from_utf8_lossy(&raw[..sep]);
                                    let cl = head
                                        .lines()
                                        .find_map(|l| {
                                            let (k, v) = l.split_once(':')?;
                                            if k.trim().eq_ignore_ascii_case("content-length") {
                                                v.trim().parse::<usize>().ok()
                                            } else {
                                                None
                                            }
                                        })
                                        .unwrap_or(0);
                                    if raw.len() >= sep + 4 + cl {
                                        break;
                                    }
                                }
                            }
                            Err(_) => break,
                        }
                    }
                    let req_str = String::from_utf8_lossy(&raw);
                    let req_line = req_str.lines().next().unwrap_or("");
                    if req_line.starts_with("GET /v1/models") {
                        let body = format!(
                            "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\"}}]}}",
                            json_escape_str(model_name)
                        );
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = stream.write_all(resp.as_bytes());
                    } else if req_line.starts_with("GET /health") || req_line.starts_with("GET /v1/health") {
                        let body = r#"{"status":"ok"}"#;
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = stream.write_all(resp.as_bytes());
                    } else if req_str.contains("\"stream\":true") {
                        let c1 = format!(
                            "data: {{\"id\":\"cmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
                            json_escape_str(model_name),
                            json_escape_str(reply_text)
                        );
                        let c2 = format!(
                            "data: {{\"id\":\"cmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":5,\"completion_tokens\":3}}}}\n\ndata: [DONE]\n\n",
                            json_escape_str(model_name)
                        );
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{c1}{c2}"
                        );
                        let _ = stream.write_all(resp.as_bytes());
                    } else {
                        let body = format!(
                            "{{\"id\":\"cmpl-1\",\"object\":\"chat.completion\",\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":5,\"completion_tokens\":3,\"total_tokens\":8}}}}",
                            json_escape_str(model_name),
                            json_escape_str(reply_text)
                        );
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = stream.write_all(resp.as_bytes());
                    }
                    let _ = stream.flush();
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
    });

    (format!("http://{addr}"), MockStopGuard { stop, handle: Some(handle) })
}

fn spawn_gateway(subcmd: &str, extra_args: &[&str]) -> (String, ChildGuard) {
    let mut cmd = Command::new(bin_path());
    cmd.arg(subcmd)
        .args(["--bind", "127.0.0.1:0"])
        .args(extra_args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().expect("spawn daehanctl gateway");
    let stdout = child.stdout.take().expect("gateway stdout");
    let mut reader = BufReader::new(stdout);
    let mut ready_line = String::new();
    let t0 = Instant::now();
    loop {
        ready_line.clear();
        let n = reader.read_line(&mut ready_line).expect("read ready line");
        if n == 0 {
            let mut err_s = String::new();
            if let Some(mut se) = child.stderr.take() {
                let _ = se.read_to_string(&mut err_s);
            }
            panic!("gateway exited before listening: {err_s}");
        }
        if let Some(pos) = ready_line.find("http://") {
            let after = &ready_line[pos + 7..];
            let addr = after
                .split(|c: char| c.is_whitespace() || c == ')' || c == ',')
                .next()
                .expect("listen addr")
                .to_owned();
            // Drain stdout in background so child never blocks on pipe full.
            thread::spawn(move || {
                let mut sink = String::new();
                while reader.read_line(&mut sink).unwrap_or(0) > 0 {
                    sink.clear();
                }
            });
            return (addr, ChildGuard(child));
        }
        assert!(t0.elapsed() < Duration::from_secs(10), "gateway startup timeout");
    }
}

fn send_raw_http(addr: &str, raw_req: &str) -> (u16, String, String) {
    let mut stream = TcpStream::connect(addr).expect("connect gateway");
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    stream.write_all(raw_req.as_bytes()).expect("write raw req");
    stream.flush().expect("flush");
    let mut resp = String::new();
    stream.read_to_string(&mut resp).expect("read resp");
    let (head, body) = resp.split_once("\r\n\r\n").unwrap_or((resp.as_str(), ""));
    let code = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    (code, head.to_owned(), body.to_owned())
}

fn http_json(
    addr: &str,
    method: &str,
    target: &str,
    extra_headers: &[(&str, &str)],
    body: &str,
) -> (u16, String, String) {
    let mut req = format!("{method} {target} HTTP/1.1\r\n");
    let has_host = extra_headers
        .iter()
        .any(|(k, _)| k.eq_ignore_ascii_case("host"));
    if !has_host {
        req.push_str(&format!("Host: {addr}\r\n"));
    }
    for (k, v) in extra_headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    if !body.is_empty() || method == "POST" {
        req.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            body.len()
        ));
    }
    req.push_str("Connection: close\r\n\r\n");
    req.push_str(body);
    send_raw_http(addr, &req)
}

fn import_synthetic_native_model(root: &Path, tag: &str) -> PathBuf {
    let hf_dir = root.join(format!("hf_{tag}"));
    let out_dir = root.join(format!("native_{tag}"));
    emit_synthetic_dense_hf_fixture(&hf_dir, false).expect("emit synthetic dense hf fixture");
    let imp = Command::new(bin_path())
        .args([
            "import",
            "--input",
            hf_dir.to_str().unwrap(),
            "--output",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run daehanctl import");
    assert!(
        imp.status.success(),
        "daehanctl import failed: {}",
        String::from_utf8_lossy(&imp.stderr)
    );
    out_dir
}

fn write_file_0600(path: &Path, content: &str) {
    fs::write(path, content).expect("write 0600 fixture file");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o600)).expect("chmod 0600");
    }
}

fn write_token_file_0600(path: &Path, token: &str) {
    write_file_0600(path, &format!("{token}\n"));
}

#[test]
fn e2_desktop_profile_prebody_shield_solace_alias_and_loopback_ux() {
    let (mock_url, _mock) = spawn_local_companion_upstream("desktop-local", "Desktop OK");
    let (addr, mut child_guard) = spawn_gateway(
        "openai-serve",
        &[
            "--backend",
            "openai",
            "--openai-endpoint",
            &mock_url,
            "--openai-model",
            "desktop-local",
            "--sim",
        ],
    );

    // 1. Always-on Pre-Body Shield active even in default --profile desktop!
    let (c_te, _, _) = send_raw_http(
        &addr,
        &format!("POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"),
    );
    assert_eq!(c_te, 411, "Transfer-Encoding must return 411 Length Required");

    let (c_host, _, _) = http_json(&addr, "GET", "/v1/models", &[("Host", "evil.example.com")], "");
    assert_eq!(c_host, 421, "Untrusted Host must return 421 Misdirected Request");

    let (c_orig, _, _) = http_json(
        &addr,
        "GET",
        "/v1/models",
        &[("Origin", "https://attacker.example.com")],
        "",
    );
    assert_eq!(c_orig, 403, "Cross-origin Origin must return 403 Forbidden");

    let (c_sfs, _, _) = http_json(
        &addr,
        "GET",
        "/v1/models",
        &[("Sec-Fetch-Site", "cross-site")],
        "",
    );
    assert_eq!(c_sfs, 403, "Sec-Fetch-Site: cross-site must return 403 Forbidden");

    for qk in ["api_key", "token", "access_token", "key"] {
        let secret = "SUPER_SECRET_SENTINEL_999";
        let (c_q, _, b_q) = http_json(&addr, "GET", &format!("/v1/models?{qk}={secret}"), &[], "");
        assert_eq!(c_q, 400, "Query secret '{qk}' must return 400 Bad Request");
        assert!(!b_q.contains(secret), "Error response MUST NEVER echo query secret: {b_q}");
    }

    // 2. Zero-config loopback UX + Solace coexistence + wire model aliases intact!
    let (c_hz, _, b_hz) = http_json(&addr, "GET", "/healthz", &[], "");
    assert_eq!(c_hz, 200);
    assert!(b_hz.contains("\"profile\":\"desktop\""));

    let (c_mod, _, b_mod) = http_json(&addr, "GET", "/v1/models", &[], "");
    assert_eq!(c_mod, 200);
    assert!(b_mod.contains("desktop-local"));

    let (c_sol, _, b_sol) = http_json(&addr, "GET", "/v1/solace/status", &[], "");
    assert_eq!(c_sol, 200, "Solace status must remain intact in desktop profile: {b_sol}");

    for alias in ["daehan-saebyeok", "saebyeok-resident"] {
        let body = format!(
            "{{\"model\":{},\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}],\"max_tokens\":8,\"stream\":false}}",
            json_escape_str(alias)
        );
        let (c_inf, _, b_inf) = http_json(&addr, "POST", "/v1/chat/completions", &[], &body);
        assert_eq!(c_inf, 200, "alias '{alias}' failed: {b_inf}");
        assert!(b_inf.contains("Desktop OK"), "unexpected reply: {b_inf}");
    }

    // 3. Loopback /v1/shutdown succeeds cleanly in desktop profile
    let (c_sd, _, _) = http_json(&addr, "POST", "/v1/shutdown", &[], "");
    assert_eq!(c_sd, 200);
    let status = child_guard.0.wait().expect("wait clean exit");
    assert!(status.success(), "desktop server did not exit cleanly");
}

#[test]
fn e2_saebyeok_profile_rbac_rate_limit_shutdown_404_ros2_models_pin_mcp_and_acp() {
    let dir = tmp_dir("saebyeok_full");
    let store_path = dir.0.join("tokens.json");
    let store = TokenStore::load_from_file(&store_path, true).expect("create token store");
    let now = now_unix_secs();

    let (tok_read_dht, _) = store
        .issue_token_with_prefix(
            TOKEN_PREFIX_DAEHAN,
            "reader-node",
            ScopeMask::parse("read").unwrap(),
            Some(30),
            None,
            now,
        )
        .expect("issue dht read token");
    let (tok_infer_sbt, _) = store
        .issue_token_with_prefix(
            TOKEN_PREFIX_SAEBYEOK,
            "robot-planner",
            ScopeMask::parse("infer").unwrap(),
            Some(30),
            Some(3), // 3 requests per 60 s window -> 4th returns 429!
            now,
        )
        .expect("issue sbt infer token");
    let (tok_parity_sbt, _) = store
        .issue_token_with_prefix(
            TOKEN_PREFIX_SAEBYEOK,
            "robot-parity",
            ScopeMask::parse("infer").unwrap(),
            Some(30),
            None,
            now,
        )
        .expect("issue sbt parity token");
    let (tok_admin_dht, _) = store
        .issue_token_with_prefix(
            TOKEN_PREFIX_DAEHAN,
            "admin-console",
            ScopeMask::parse("admin").unwrap(),
            None,
            None,
            now,
        )
        .expect("issue dht admin token");

    // Import real synthetic native model + generate models.toml pin fixture
    let model_dir = import_synthetic_native_model(&dir.0, "saebyeok_v38");
    let (pinned_meta, pin_toml) =
        generate_model_pin_toml_entry("resident-v38", &model_dir, Some("model.daehan-hot"))
            .expect("generate pin toml");
    let pins_path = dir.0.join("models.toml");
    write_file_0600(&pins_path, &pin_toml);

    // Tampered pin check -> startup must fail closed!
    let bad_pins_path = dir.0.join("bad_models.toml");
    let bad_toml = pin_toml.replace(&to_hex(&pinned_meta.sha256), &"0".repeat(64));
    write_file_0600(&bad_pins_path, &bad_toml);

    let bad_start = Command::new(bin_path())
        .args([
            "serve-openai",
            "--bind",
            "127.0.0.1:0",
            "--profile",
            "saebyeok",
            "--token-store",
            store_path.to_str().unwrap(),
            "--models-pin",
            bad_pins_path.to_str().unwrap(),
            "--model-dir",
            model_dir.to_str().unwrap(),
            "--sim",
            "--max-seq-len",
            "256",
        ])
        .output()
        .expect("run bad models-pin");
    assert!(
        !bad_start.status.success(),
        "tampered --models-pin MUST fail startup fail-closed"
    );

    // Prepare /healthz HMAC key & ros2_state.json
    let hmac_key_path = dir.0.join("health_hmac.key");
    let hmac_key = load_or_create_health_hmac_key(&hmac_key_path).expect("create health hmac key");
    let ros2_path = dir.0.join("ros2_state.json");
    fs::write(
        &ros2_path,
        r#"{"domain_id":96,"joint_states":{"j1":0.42},"publishers_count":0}"#,
    )
    .unwrap();

    // Boot hardened --profile saebyeok gateway on real native --model-dir + --models-pin
    // (even with --route-mode CloudPrimaryLocalFallback, cloud fallback MUST be hard-off!)
    let (addr, _gw_guard) = spawn_gateway(
        "serve-openai",
        &[
            "--profile",
            "saebyeok",
            "--token-store",
            store_path.to_str().unwrap(),
            "--models-pin",
            pins_path.to_str().unwrap(),
            "--ros2-state-file",
            ros2_path.to_str().unwrap(),
            "--health-hmac-key-file",
            hmac_key_path.to_str().unwrap(),
            "--allow-host",
            "robot.local",
            "--route-mode",
            "CloudPrimaryLocalFallback",
            "--model-dir",
            model_dir.to_str().unwrap(),
            "--sim",
            "--max-seq-len",
            "256",
        ],
    );

    // 1. /v1/shutdown -> 404 Not Found in saebyeok profile!
    let (c_sd, _, b_sd) = http_json(&addr, "POST", "/v1/shutdown", &[], "");
    assert_eq!(c_sd, 404, "/v1/shutdown must return 404 in saebyeok profile: {b_sd}");

    // 2. /healthz?n=<nonce> HMAC-SHA256 proof works unauthenticated
    let nonce = "0123456789abcdef0123456789abcdef";
    let (c_hz, _, b_hz) = http_json(&addr, "GET", &format!("/healthz?n={nonce}"), &[], "");
    assert_eq!(c_hz, 200, "healthz HMAC failed: {b_hz}");
    let expected_mac = to_hex(&hmac_sha256(
        &hmac_key,
        format!("saebyeok-healthz-v1:{nonce}").as_bytes(),
    ));
    assert!(b_hz.contains(&expected_mac), "healthz HMAC mismatch: {b_hz}");

    // 3. --allow-host robot.local passes Host shield (reaches 401 auth instead of 421!)
    let (c_ah, _, _) = http_json(&addr, "GET", "/v1/models", &[("Host", "robot.local")], "");
    assert_eq!(c_ah, 401, "allowed host should pass 421 shield and hit 401 auth");

    // 4. Missing/invalid Bearer -> 401 Unauthorized
    let (c_noauth, h_noauth, _) = http_json(&addr, "GET", "/v1/models", &[], "");
    assert_eq!(c_noauth, 401);
    assert!(h_noauth.contains("WWW-Authenticate: Bearer"));

    // 5. dht_ SCOPE_READ token: /v1/models & /v1/ros2/state -> 200; /v1/chat/completions -> 403
    let auth_read = format!("Bearer {tok_read_dht}");
    let (c_rm, _, _) = http_json(&addr, "GET", "/v1/models", &[("Authorization", &auth_read)], "");
    assert_eq!(c_rm, 200);
    let (c_ros, _, b_ros) =
        http_json(&addr, "GET", "/v1/ros2/state", &[("Authorization", &auth_read)], "");
    assert_eq!(c_ros, 200, "GET /v1/ros2/state failed: {b_ros}");
    assert!(b_ros.contains("\"domain_id\":96"));
    let chat_req = r#"{"model":"daehan-saebyeok","messages":[{"role":"user","content":"hello"}],"max_tokens":8,"stream":false}"#;
    let (c_forb, _, b_forb) = http_json(
        &addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", &auth_read)],
        chat_req,
    );
    assert_eq!(c_forb, 403, "read-only token must get 403 on infer: {b_forb}");

    // 6. sbt_ SCOPE_INFER token: alias "daehan-saebyeok" works, cloud fallback hard-blocked, 4th call -> 429!
    let auth_infer = format!("Bearer {tok_infer_sbt}");
    let (c_inf1, _, b_inf1) = http_json(
        &addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", &auth_infer)],
        chat_req,
    );
    assert_eq!(c_inf1, 200, "sbt_ infer failed: {b_inf1}");
    assert!(b_inf1.contains("\"choices\""), "unexpected chat reply: {b_inf1}");

    // Cloud escalation attempt MUST be hard-disabled (0 cloud escalation!)
    let cloud_req = r#"{"model":"cloud/openai:gpt-4o","explicit_cloud_prefix":true,"messages":[{"role":"user","content":"@cloud leak"}],"max_tokens":8,"stream":false}"#;
    let (c_cld, _, b_cld) = http_json(
        &addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", &auth_infer)],
        cloud_req,
    );
    assert_eq!(
        c_cld, 403,
        "cloud fallback MUST be hard-blocked with 403 in saebyeok profile (got {c_cld}: {b_cld})"
    );

    // 3rd request allowed, 4th request exceeds per-token rate_limit_per_window=3 -> 429!
    let (c_inf3, _, _) = http_json(
        &addr,
        "GET",
        "/v1/models",
        &[("Authorization", &auth_infer)],
        "",
    );
    assert_eq!(c_inf3, 200);
    let (c_rl, h_rl, b_rl) = http_json(
        &addr,
        "GET",
        "/v1/models",
        &[("Authorization", &auth_infer)],
        "",
    );
    assert_eq!(c_rl, 429, "4th request must hit per-token 429 rate limit: {b_rl}");
    assert!(h_rl.contains("Retry-After:"), "429 must include Retry-After: {h_rl}");

    // 6b. Major 2 parity: /v1/messages & /v1/responses enforce cloud/ 403 & saebyeok alias resolution!
    let auth_parity = format!("Bearer {tok_parity_sbt}");
    let msg_cloud = r#"{"model":"cloud/openai:gpt-4o","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#;
    let (c_mc, _, b_mc) = http_json(
        &addr,
        "POST",
        "/v1/messages",
        &[("Authorization", &auth_parity)],
        msg_cloud,
    );
    assert_eq!(c_mc, 403, "/v1/messages cloud/ must be 403 in saebyeok: {b_mc}");
    let msg_alias = r#"{"model":"daehan-saebyeok","max_tokens":4,"messages":[{"role":"user","content":"hi"}]}"#;
    let (c_ma, _, b_ma) = http_json(
        &addr,
        "POST",
        "/v1/messages",
        &[("Authorization", &auth_parity)],
        msg_alias,
    );
    assert_eq!(c_ma, 200, "/v1/messages daehan-saebyeok alias failed: {b_ma}");

    let resp_cloud = r#"{"model":"cloud/openai:gpt-4o","input":"hi","max_output_tokens":8}"#;
    let (c_rc, _, b_rc) = http_json(
        &addr,
        "POST",
        "/v1/responses",
        &[("Authorization", &auth_parity)],
        resp_cloud,
    );
    assert_eq!(c_rc, 403, "/v1/responses cloud/ must be 403 in saebyeok: {b_rc}");
    let resp_alias = r#"{"model":"saebyeok-resident","input":"hi","max_output_tokens":4}"#;
    let (c_ra, _, b_ra) = http_json(
        &addr,
        "POST",
        "/v1/responses",
        &[("Authorization", &auth_parity)],
        resp_alias,
    );
    assert_eq!(c_ra, 200, "/v1/responses saebyeok-resident alias failed: {b_ra}");

    // 7. Admin token + models.toml unpinned load -> 403 without leaking digest
    let auth_admin = format!("Bearer {tok_admin_dht}");
    let (c_unp, _, b_unp) = http_json(
        &addr,
        "POST",
        "/v1/models/load",
        &[("Authorization", &auth_admin)],
        r#"{"model_id":"unallowlisted-model"}"#,
    );
    assert_eq!(c_unp, 403, "unallowlisted model load must be 403: {b_unp}");

    // 8. MCP serve (--profile saebyeok) exposes daehan_ros2_state + alias saebyeok_ros2_state!
    let read_tok_file = dir.0.join("read_tok.txt");
    write_token_file_0600(&read_tok_file, &tok_read_dht);
    let mut mcp = Command::new(bin_path())
        .args([
            "mcp-serve",
            "--profile",
            "saebyeok",
            "--bridge-url",
            &format!("http://{addr}"),
            "--token-file",
            read_tok_file.to_str().unwrap(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn mcp-serve saebyeok");
    {
        let mut sin = mcp.stdin.take().unwrap();
        let script = concat!(
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/list\",\"params\":{}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"daehan_ros2_state\",\"arguments\":{}}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"saebyeok_ros2_state\",\"arguments\":{}}}\n"
        );
        sin.write_all(script.as_bytes()).unwrap();
    }
    let mcp_out = mcp.wait_with_output().expect("wait mcp-serve");
    assert!(mcp_out.status.success(), "mcp-serve failed: {}", String::from_utf8_lossy(&mcp_out.stderr));
    let mcp_stdout = String::from_utf8_lossy(&mcp_out.stdout);
    let mcp_lines: Vec<&str> = mcp_stdout.lines().collect();
    assert_eq!(mcp_lines.len(), 3, "mcp lines: {mcp_stdout}");
    assert!(mcp_lines[0].contains("daehan_ros2_state"));
    assert!(mcp_lines[1].contains("domain_id") && mcp_lines[1].contains("\"isError\":false"));
    assert!(mcp_lines[2].contains("domain_id") && mcp_lines[2].contains("\"isError\":false"));

    // 9. daehanctl acp stdio JSON-RPC 2.0 round-trip against authenticated saebyeok gateway!
    let (tok_acp_sbt, _) = store
        .issue_token_with_prefix(
            TOKEN_PREFIX_SAEBYEOK,
            "acp-client",
            ScopeMask::parse("infer").unwrap(),
            None,
            None,
            now,
        )
        .expect("issue acp token");
    let acp_tok_file = dir.0.join("acp_tok.txt");
    write_token_file_0600(&acp_tok_file, &tok_acp_sbt);

    let acp_ver = Command::new(bin_path())
        .args(["acp", "--version"])
        .output()
        .expect("run acp --version");
    assert!(acp_ver.status.success());
    assert!(String::from_utf8_lossy(&acp_ver.stdout).contains(ACP_CLI_VERSION_BANNER));

    let acp_bad_cli = Command::new(bin_path())
        .args(["acp", "--token", "forbidden_argv_secret"])
        .output()
        .expect("run acp --token");
    assert!(!acp_bad_cli.status.success(), "argv --token must fail closed");

    let mut acp = Command::new(bin_path())
        .args([
            "acp",
            "--endpoint",
            &format!("http://{addr}"),
            "--token-file",
            acp_tok_file.to_str().unwrap(),
            "--model",
            "daehan-saebyeok",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn daehanctl acp");
    {
        let mut sin = acp.stdin.take().unwrap();
        let reqs = concat!(
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":1}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"session/new\",\"params\":{\"cwd\":\".\"}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"session/prompt\",\"params\":{\"sessionId\":\"sess_e2\",\"prompt\":[{\"type\":\"text\",\"text\":\"hello acp\"}]}}\n"
        );
        sin.write_all(reqs.as_bytes()).unwrap();
    }
    let acp_out = acp.wait_with_output().expect("wait acp");
    assert!(acp_out.status.success(), "acp failed: {}", String::from_utf8_lossy(&acp_out.stderr));
    let acp_stdout = String::from_utf8_lossy(&acp_out.stdout);
    let acp_lines: Vec<&str> = acp_stdout.lines().collect();
    assert!(acp_lines.len() >= 4, "expected init + session/new + update + prompt result, got: {acp_stdout}");
    let init_v = parse_json(acp_lines[0]).unwrap();
    assert_eq!(init_v.get("result").and_then(|r| r.get("protocolVersion")).and_then(JsonValue::as_u64), Some(1));
    assert!(acp_stdout.contains("\"agent_message_chunk\""));
    assert!(
        acp_stdout.contains("\"stopReason\":\"end_turn\"")
            || acp_stdout.contains("\"stopReason\":\"max_tokens\""),
        "unexpected acp stopReason: {acp_stdout}"
    );
}

#[test]
fn e2_ros2_state_reader_token_store_model_pin_and_protocol_invariants() {
    let dir = tmp_dir("invariants");

    // 1. ros2_state.rs: missing, valid, oversized (>2 MiB), corrupt, non-regular/symlink
    let missing = dir.0.join("missing.json");
    assert_eq!(read_ros2_state_http_response(Some(&missing)).0, 503);

    let valid = dir.0.join("valid_ros2.json");
    fs::write(&valid, r#"{"domain_id":42,"ok":true}"#).unwrap();
    let (c_ok, _, b_ok) = read_ros2_state_http_response(Some(&valid));
    assert_eq!(c_ok, 200);
    assert!(b_ok.contains("\"domain_id\":42"));

    let huge = dir.0.join("huge_ros2.json");
    fs::write(&huge, format!("{{\"pad\":\"{}\"}}", "a".repeat(MAX_ROS2_STATE_BYTES + 32))).unwrap();
    let (c_huge, _, b_huge) = read_ros2_state_http_response(Some(&huge));
    assert_eq!(c_huge, 503);
    assert!(b_huge.contains("ros2_state_oversized"));

    let corrupt = dir.0.join("corrupt_ros2.json");
    fs::write(&corrupt, b"[1,2,3]").unwrap();
    assert_eq!(read_ros2_state_http_response(Some(&corrupt)).0, 503);

    let subdir = dir.0.join("not_a_file");
    fs::create_dir_all(&subdir).unwrap();
    assert_eq!(read_ros2_state_http_response(Some(&subdir)).0, 403);

    #[cfg(unix)]
    {
        let sym = dir.0.join("sym_ros2.json");
        std::os::unix::fs::symlink(&valid, &sym).unwrap();
        let (c_sym, _, b_sym) = read_ros2_state_http_response(Some(&sym));
        assert_eq!(c_sym, 403);
        assert!(b_sym.contains("symlink"));
    }
    #[cfg(windows)]
    {
        let sym = dir.0.join("sym_ros2.json");
        if std::os::windows::fs::symlink_file(&valid, &sym).is_ok() {
            let (c_sym, _, b_sym) = read_ros2_state_http_response(Some(&sym));
            assert_eq!(c_sym, 403);
            assert!(b_sym.contains("symlink"));
        }
    }
    assert!(!candidate_ros2_state_paths(None).is_empty());

    // 2. token_store.rs: XOR-fold CT eq, revoke, Self-DoS resistant limiter, secret scrubbing
    assert!(ct_eq_32_xor_fold(&[0x5Au8; 32], &[0x5Au8; 32]));
    assert!(!ct_eq_32_xor_fold(&[0x5Au8; 32], &[0x5Bu8; 32]));
    assert!(validate_device_label("robot-arm-01").is_ok());
    assert!(validate_device_label("bad@email.com").is_err());

    let mem = TokenStore::in_memory(TokenStoreSnapshot::default());
    let now = 1_800_000_000u64;
    let (tok_dht, rec_dht) = mem
        .issue_token_with_prefix(TOKEN_PREFIX_DAEHAN, "unit-dht", ScopeMask::new(SCOPE_INFER | SCOPE_READ), None, None, now)
        .unwrap();
    let (tok_sbt, _) = mem
        .issue_token_with_prefix(TOKEN_PREFIX_SAEBYEOK, "unit-sbt", ScopeMask::new(SCOPE_ADMIN), None, None, now)
        .unwrap();
    assert!(mem.verify_raw_token(&tok_dht, now + 1).is_ok());
    assert!(mem.verify_raw_token(&tok_sbt, now + 1).is_ok());

    let limiter = AuthFailureLimiter::new(60, 2, 120);
    let bad = format!("Bearer {}deadbeef_{}", TOKEN_PREFIX_SAEBYEOK, "0".repeat(64));
    assert_eq!(mem.authenticate_headers(&limiter, Some(&bad), None, None, now), Err(AuthFailure::InvalidToken));
    assert!(matches!(
        mem.authenticate_headers(&limiter, Some(&bad), None, None, now + 1),
        Err(AuthFailure::RateLimited { retry_after_s: 120 })
    ));
    // Valid token bypasses lockout (Self-DoS resistant)
    let good_hdr = format!("Bearer {tok_sbt}");
    assert!(mem.authenticate_headers(&limiter, Some(&good_hdr), None, None, now + 2).is_ok());

    assert!(mem.revoke_token(&rec_dht.token_id, now + 3).unwrap());
    assert_eq!(mem.verify_raw_token(&tok_dht, now + 4), Err(AuthFailure::TokenRevoked));

    let scrubbed = scrub_token_secrets(&format!("a={tok_dht} b={tok_sbt}"));
    assert!(!scrubbed.contains(&tok_dht[13..]));
    assert!(!scrubbed.contains(&tok_sbt[13..]));
    assert!(scrubbed.contains("[REDACTED]"));

    // 3. model_pin.rs + http_shield.rs + acp_protocol.rs helpers
    assert_eq!(GatewayProfile::parse_str("desktop").unwrap(), GatewayProfile::Desktop);
    assert_eq!(GatewayProfile::parse_str("saebyeok").unwrap(), GatewayProfile::Saebyeok);
    assert!(validate_loopback_bind_addr("127.0.0.1:8088").is_ok());
    assert!(validate_loopback_bind_addr("0.0.0.0:8088").is_err());
    assert!(is_saebyeok_model_alias("daehan-saebyeok"));
    assert!(is_saebyeok_model_alias("saebyeok-resident"));
    assert_eq!(resolve_wire_model_alias("daehan-saebyeok", "qwen4"), "qwen4");

    let dup_toml = "[[models]]\nid = \"a\"\npath = \"/p\"\nsha256 = \"0000000000000000000000000000000000000000000000000000000000000000\"\n[[models]]\nid = \"a\"\npath = \"/p\"\nsha256 = \"0000000000000000000000000000000000000000000000000000000000000000\"\n";
    assert!(ModelPinRegistry::parse_toml(dup_toml).is_err());

    let init_p = parse_json(&build_initialize_result_json()).unwrap();
    assert_eq!(init_p.get("protocolVersion").and_then(JsonValue::as_u64), Some(1));
    let mm_prompt = parse_json(r#"[{"type":"text","text":"inspect"},{"type":"image","mimeType":"image/jpeg","data":"/9j/4AAQ"}]"#).unwrap();
    let mm_wire = convert_acp_prompt_blocks_to_openai_content(&mm_prompt).unwrap();
    assert!(mm_wire.contains("data:image/jpeg;base64,/9j/4AAQ"));
}

struct VisionStubBackend {
    infer_calls: Arc<AtomicUsize>,
}

impl InferenceBackendPort for VisionStubBackend {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::NativeDaehan
    }
    fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError> {
        Ok(vec![ModelDescriptor {
            id: "vision-stub".to_owned(),
            display_name: "Vision Stub".to_owned(),
            backend: BackendKind::NativeDaehan,
            arch_spec: None,
            capabilities: self.capabilities(),
            quantization_label: "test".to_owned(),
        }])
    }
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            supports_streaming: true,
            supports_tools: true,
            supports_vision: true,
            supports_speculative: false,
            supports_ple: false,
            max_context_tokens: 4096,
        }
    }
    fn infer(&self, req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError> {
        self.infer_calls.fetch_add(1, Ordering::AcqRel);
        Ok(BackendInferResponse {
            model_id: req.model_id.clone(),
            content: "vision-ok".to_owned(),
            tool_calls: Vec::new(),
            finish_reason: BackendFinishReason::Stop,
            prompt_tokens: 4,
            completion_tokens: 2,
            elapsed_ms: 1.0,
            tokens_per_sec: 100.0,
            first_token_logprobs: Vec::new(),
        })
    }
    fn health_check(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

fn dispatch_single_http_v38(
    raw_req: &str,
    backend: &dyn InferenceBackendPort,
    security: &SaebyeokGatewaySecurity,
) -> (u16, String, String) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local_addr");
    let req_owned = raw_req.replace("{ADDR}", &addr.to_string());
    let client_h = thread::spawn(move || {
        let mut c = TcpStream::connect(addr).expect("connect");
        let _ = c.set_read_timeout(Some(Duration::from_secs(5)));
        c.write_all(req_owned.as_bytes()).expect("write");
        c.flush().expect("flush");
        let mut resp = String::new();
        c.read_to_string(&mut resp).expect("read");
        resp
    });
    let (srv_stream, _) = listener.accept().expect("accept");
    let def_model = RwLock::new("vision-stub".to_owned());
    let req_counter = AtomicU64::new(1);
    let shutdown = AtomicBool::new(false);
    let solace = SolaceBridgeState::new(None, None, true);
    let router = CascadeRouter::local_only();
    let admission = GatewayAdmissionControl::new(1, KvQuantMode::RhtInt8);
    handle_http_connection_v38(
        srv_stream,
        backend,
        None,
        None,
        None,
        &def_model,
        &req_counter,
        &shutdown,
        &solace,
        &router,
        &admission,
        Duration::from_secs(5),
        security,
    )
    .expect("handle_http_connection_v38");
    let resp = client_h.join().expect("join client");
    let (head, body) = resp.split_once("\r\n\r\n").unwrap_or((resp.as_str(), ""));
    let code = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    (code, head.to_owned(), body.to_owned())
}

#[test]
fn e2_sec_redteam_regressions_blockers_majors_nit() {
    let dir = tmp_dir("sec_redteam");
    let model_a = import_synthetic_native_model(&dir.0, "model_a");
    let model_b = import_synthetic_native_model(&dir.0, "model_b");
    let store_path = dir.0.join("tokens.json");
    let store = TokenStore::load_from_file(&store_path, true).expect("create token store");
    let now = now_unix_secs();
    let (tok_infer, _) = store
        .issue_token_with_prefix(
            TOKEN_PREFIX_DAEHAN,
            "redteam-infer",
            ScopeMask::new(SCOPE_INFER | SCOPE_READ),
            None,
            None,
            now,
        )
        .expect("issue token");

    // --- Blocker 1: --profile saebyeok without --token-store MUST fail closed in CLI, run_openai_server, AND HTTP handler ---
    let cli_no_ts = Command::new(bin_path())
        .args([
            "serve-openai",
            "--bind",
            "127.0.0.1:0",
            "--profile",
            "saebyeok",
            "--model-dir",
            model_a.to_str().unwrap(),
            "--sim",
        ])
        .output()
        .expect("run saebyeok without token-store");
    assert!(!cli_no_ts.status.success(), "CLI must reject saebyeok without --token-store");
    let cli_no_ts_err = String::from_utf8_lossy(&cli_no_ts.stderr);
    assert!(
        cli_no_ts_err.contains("saebyeok profile requires --token-store"),
        "unexpected stderr: {cli_no_ts_err}"
    );

    let cfg_no_ts = OpenAiServerConfig {
        bind_addr: "127.0.0.1:0".to_owned(),
        profile: GatewayProfile::Saebyeok,
        token_store_path: None,
        model_dir: Some(model_a.clone()),
        prefer_sim: true,
        ..OpenAiServerConfig::default()
    };
    let srv_no_ts = run_openai_server(&cfg_no_ts, Arc::new(AtomicBool::new(false)));
    assert!(
        srv_no_ts
            .as_ref()
            .is_err_and(|e| e.contains("saebyeok profile requires --token-store")),
        "run_openai_server must reject saebyeok without token_store: {srv_no_ts:?}"
    );

    let calls = Arc::new(AtomicUsize::new(0));
    let backend = VisionStubBackend {
        infer_calls: Arc::clone(&calls),
    };
    let sec_no_store = SaebyeokGatewaySecurity {
        profile: GatewayProfile::Saebyeok,
        allowed_hosts: Vec::new(),
        token_store: None,
        auth_limiter: Arc::new(AuthFailureLimiter::default_config()),
        token_rate_limiter: Arc::new(PerTokenRateLimiter::default_config()),
        model_pins: None,
        health_hmac_key: None,
        ros2_state_file: None,
        multimodal_stage_lock: Arc::new(Mutex::new(())),
    };
    let (c_def401, h_def401, _) = dispatch_single_http_v38(
        "GET /v1/models HTTP/1.1\r\nHost: {ADDR}\r\nConnection: close\r\n\r\n",
        &backend,
        &sec_no_store,
    );
    assert_eq!(c_def401, 401, "defensive handler must return 401 when token_store is None");
    assert!(h_def401.contains("WWW-Authenticate: Bearer"));

    // --- Blocker 2: Startup models.toml verify_model_load() on cfg.model_dir & --backend openai rejection in saebyeok ---
    let (_meta_a, pin_toml_a) =
        generate_model_pin_toml_entry("model-a", &model_a, Some("model.daehan-hot"))
            .expect("pin model_a");
    let pins_a_path = dir.0.join("pins_a.toml");
    write_file_0600(&pins_a_path, &pin_toml_a);

    // Unpinned model_b with pins_a.toml MUST fail closed at startup!
    let cfg_unpinned = OpenAiServerConfig {
        bind_addr: "127.0.0.1:0".to_owned(),
        profile: GatewayProfile::Saebyeok,
        token_store_path: Some(store_path.clone()),
        models_pin_path: Some(pins_a_path.clone()),
        model_dir: Some(model_b.clone()),
        prefer_sim: true,
        ..OpenAiServerConfig::default()
    };
    let err_unpinned = run_openai_server(&cfg_unpinned, Arc::new(AtomicBool::new(false)))
        .expect_err("unpinned --model-dir MUST fail closed at startup");
    assert!(
        err_unpinned.contains("models-pin startup verification failed"),
        "unexpected unpinned err: {err_unpinned}"
    );

    // --backend openai MUST be rejected fail-closed in saebyeok profile (both CLI and run_openai_server)!
    let cli_openai = Command::new(bin_path())
        .args([
            "serve-openai",
            "--bind",
            "127.0.0.1:0",
            "--profile",
            "saebyeok",
            "--token-store",
            store_path.to_str().unwrap(),
            "--backend",
            "openai",
            "--openai-endpoint",
            "http://127.0.0.1:19999",
            "--openai-model",
            "gpt-external",
        ])
        .output()
        .expect("run saebyeok with --backend openai");
    assert!(
        !cli_openai.status.success(),
        "CLI must reject --backend openai in saebyeok profile"
    );

    let cfg_openai = OpenAiServerConfig {
        bind_addr: "127.0.0.1:0".to_owned(),
        profile: GatewayProfile::Saebyeok,
        token_store_path: Some(store_path.clone()),
        backend_mode: OpenAiServerBackendMode::LocalCompanion,
        openai_endpoint: Some("http://127.0.0.1:19999".to_owned()),
        openai_model: Some("gpt-external".to_owned()),
        ..OpenAiServerConfig::default()
    };
    assert!(
        run_openai_server(&cfg_openai, Arc::new(AtomicBool::new(false))).is_err(),
        "run_openai_server must reject --backend openai in saebyeok profile"
    );

    // --- Major 2: Poisoned multimodal_stage_lock returns 503 across /v1/chat/completions, /v1/messages, AND /v1/responses ---
    let poisoned_lock = Arc::new(Mutex::new(()));
    let lock_clone = Arc::clone(&poisoned_lock);
    let _ = thread::spawn(move || {
        let _g = lock_clone.lock().unwrap();
        panic!("intentional poison for regression test");
    })
    .join();
    assert!(poisoned_lock.lock().is_err(), "mutex must be poisoned");

    let sec_poisoned = SaebyeokGatewaySecurity {
        profile: GatewayProfile::Saebyeok,
        allowed_hosts: Vec::new(),
        token_store: Some(Arc::new(TokenStore::load_from_file(&store_path, false).unwrap())),
        auth_limiter: Arc::new(AuthFailureLimiter::default_config()),
        token_rate_limiter: Arc::new(PerTokenRateLimiter::default_config()),
        model_pins: None,
        health_hmac_key: None,
        ros2_state_file: None,
        multimodal_stage_lock: poisoned_lock,
    };

    let img = RgbImage::deterministic_test_pattern(4, 4, 7);
    let png_b64 = encode_base64(&img.to_png_rgb8_bytes());
    let png_uri = format!("data:image/png;base64,{png_b64}");

    let chat_mm_body = format!(
        "{{\"model\":\"daehan-saebyeok\",\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"text\",\"text\":\"see\"}},{{\"type\":\"image_url\",\"image_url\":{{\"url\":{}}}}}]}}],\"max_tokens\":8}}",
        json_escape_str(&png_uri)
    );
    let msg_mm_body = format!(
        "{{\"model\":\"daehan-saebyeok\",\"max_tokens\":8,\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"image\",\"source\":{{\"type\":\"base64\",\"media_type\":\"image/png\",\"data\":{}}}}},{{\"type\":\"text\",\"text\":\"see\"}}]}}]}}",
        json_escape_str(&png_b64)
    );
    let resp_mm_body = format!(
        "{{\"model\":\"saebyeok-resident\",\"input\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"input_image\",\"image_url\":{}}},{{\"type\":\"input_text\",\"text\":\"see\"}}]}}],\"max_output_tokens\":8}}",
        json_escape_str(&png_uri)
    );

    for (endpoint, body) in [
        ("/v1/chat/completions", chat_mm_body),
        ("/v1/messages", msg_mm_body),
        ("/v1/responses", resp_mm_body),
    ] {
        let raw = format!(
            "POST {endpoint} HTTP/1.1\r\nHost: {{ADDR}}\r\nAuthorization: Bearer {tok_infer}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let (code, _, resp_body) = dispatch_single_http_v38(&raw, &backend, &sec_poisoned);
        assert_eq!(
            code, 503,
            "poisoned multimodal_stage_lock on {endpoint} MUST return 503: {resp_body}"
        );
    }
    assert_eq!(
        calls.load(Ordering::Acquire),
        0,
        "backend MUST NOT be invoked when multimodal_stage_lock is poisoned"
    );

    // --- Major 3: Strict MIME-to-magic verification for ALL allowed image MIMEs ---
    let png_bytes = img.to_png_rgb8_bytes();
    let bmp_bytes = img.to_bmp_24_bytes();
    let ppm_p6_bytes = img.to_ppm_p6_bytes();
    let ppm_p3_bytes = b"P3\n1 1\n255\n255 0 0\n".to_vec();
    let jpeg_magic_bytes = vec![0xFFu8, 0xD8, 0xFF, 0xE0, 0x00, 0x10];

    assert_eq!(
        decode_wire_image_url(&format!("data:image/png;base64,{}", encode_base64(&png_bytes)), true, None).unwrap(),
        img
    );
    assert_eq!(
        decode_wire_image_url(&format!("data:image/bmp;base64,{}", encode_base64(&bmp_bytes)), true, None).unwrap(),
        img
    );
    assert_eq!(
        decode_wire_image_url(&format!("data:image/ppm;base64,{}", encode_base64(&ppm_p6_bytes)), true, None).unwrap(),
        img
    );
    assert!(
        decode_wire_image_url(&format!("data:image/ppm;base64,{}", encode_base64(&ppm_p3_bytes)), true, None).is_ok()
    );

    for (label, bad_uri) in [
        ("ppm_with_png", format!("data:image/ppm;base64,{}", encode_base64(&png_bytes))),
        ("ppm_with_jpeg", format!("data:image/ppm;base64,{}", encode_base64(&jpeg_magic_bytes))),
        ("png_with_bmp", format!("data:image/png;base64,{}", encode_base64(&bmp_bytes))),
        ("bmp_with_png", format!("data:image/bmp;base64,{}", encode_base64(&png_bytes))),
        ("jpeg_with_png", format!("data:image/jpeg;base64,{}", encode_base64(&png_bytes))),
    ] {
        let err = decode_wire_image_url(&bad_uri, true, None)
            .expect_err(&format!("{label} MUST fail closed with 400"));
        assert_eq!(err.http_status, 400, "{label}: {err:?}");
    }

    // Also verify HTTP 400 end-to-end on data:image/ppm;base64,<png_bytes>
    let sec_ok = SaebyeokGatewaySecurity {
        profile: GatewayProfile::Saebyeok,
        allowed_hosts: Vec::new(),
        token_store: Some(Arc::new(TokenStore::load_from_file(&store_path, false).unwrap())),
        auth_limiter: Arc::new(AuthFailureLimiter::default_config()),
        token_rate_limiter: Arc::new(PerTokenRateLimiter::default_config()),
        model_pins: None,
        health_hmac_key: None,
        ros2_state_file: None,
        multimodal_stage_lock: Arc::new(Mutex::new(())),
    };
    let spoof_ppm_uri = format!("data:image/ppm;base64,{}", encode_base64(&png_bytes));
    let spoof_body = format!(
        "{{\"model\":\"daehan-saebyeok\",\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":{}}}}}]}}],\"max_tokens\":4}}",
        json_escape_str(&spoof_ppm_uri)
    );
    let spoof_raw = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {{ADDR}}\r\nAuthorization: Bearer {tok_infer}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{spoof_body}",
        spoof_body.len()
    );
    let (c_spoof, _, b_spoof) = dispatch_single_http_v38(&spoof_raw, &backend, &sec_ok);
    assert_eq!(c_spoof, 400, "spoofed image/ppm with PNG payload must return HTTP 400: {b_spoof}");

    // --- Nit 1: Duplicate Sec-Fetch-Site -> 403 & Query secret ';' / '%XX' normalization -> 400 ---
    let dup_sfs_req = "GET /v1/models HTTP/1.1\r\nHost: {ADDR}\r\nSec-Fetch-Site: same-origin\r\nSec-Fetch-Site: none\r\nConnection: close\r\n\r\n";
    let (c_dsfs, _, b_dsfs) = dispatch_single_http_v38(dup_sfs_req, &backend, &sec_ok);
    assert_eq!(c_dsfs, 403, "duplicate Sec-Fetch-Site must return 403: {b_dsfs}");

    for (target, sentinel) in [
        ("/v1/models?foo=1;token=SEMI_SECRET_111", "SEMI_SECRET_111"),
        ("/v1/models?%74oken=PCT_SECRET_222", "PCT_SECRET_222"),
        ("/v1/models?a=1;api%5Fkey=API_SECRET_333", "API_SECRET_333"),
        ("/v1/models?access%5ftoken=ACC_SECRET_444", "ACC_SECRET_444"),
        ("/v1/models?x=1;%4B%45%59=KEY_SECRET_555", "KEY_SECRET_555"),
    ] {
        let q_req = format!("GET {target} HTTP/1.1\r\nHost: {{ADDR}}\r\nConnection: close\r\n\r\n");
        let (c_q, _, b_q) = dispatch_single_http_v38(&q_req, &backend, &sec_ok);
        assert_eq!(c_q, 400, "query secret '{target}' must return 400: {b_q}");
        assert!(!b_q.contains(sentinel), "response MUST NOT echo secret: {b_q}");
    }
    assert!(query_contains_forbidden_secret_param("a=1;api%5fkey=secret"));
    assert!(query_contains_forbidden_secret_param("%74%6f%6b%65%6e=secret"));
    assert!(!query_contains_forbidden_secret_param("foo=1;bar=2&baz=3"));
}
