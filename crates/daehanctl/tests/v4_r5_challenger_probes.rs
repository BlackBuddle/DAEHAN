#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Gate 2 Empirical Challenger probes for R3 HTTP `--workspace-root` / CLI and R5 SSE/wire edge cases.

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::Duration;

use daehan_contract::KvQuantMode;
use daehan_core::{
    parse_json, BackendCapabilities, BackendError, BackendFinishReason, BackendInferRequest,
    BackendInferResponse, BackendKind, BackendToolCall, InferenceBackendPort, JsonValue,
    ModelDescriptor, StreamTokenChunk,
};
use daehan_slab::{convert_safetensors_to_daehan, emit_deterministic_4l_fixture};
use daehanctl::apps::saebyeok::{
    now_unix_secs, ScopeMask, TokenStore, TokenStoreSnapshot, SCOPE_ADMIN, TOKEN_PREFIX_DAEHAN,
};
use daehanctl::apps::solace::SolaceBridgeState;
use daehanctl::openai_server::{
    handle_http_connection_v4_with_workspace, run_openai_server, OpenAiServerBackendMode,
    OpenAiServerConfig, SaebyeokGatewaySecurity,
};
use daehanctl::openai_wire::{
    format_tool_call_sse_delta_chunks, GatewayAdmissionControl, SseReasoningAndToolSplitter,
    DEFAULT_QUEUE_TIMEOUT_SECS,
};
use daehanctl::providers::CascadeRouter;
use daehand::NativeDaehanBackend;

struct MockChunkBackend {
    chunks: Vec<String>,
}

impl InferenceBackendPort for MockChunkBackend {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::NativeDaehan
    }
    fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError> {
        Ok(vec![ModelDescriptor {
            id: "qwen4-35b-a3b".to_owned(),
            display_name: "Qwen4".to_owned(),
            backend: BackendKind::NativeDaehan,
            arch_spec: None,
            capabilities: self.capabilities(),
            quantization_label: "rht_int8".to_owned(),
        }])
    }
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            supports_streaming: true,
            supports_tools: true,
            supports_vision: false,
            supports_speculative: true,
            supports_ple: false,
            max_context_tokens: 32768,
        }
    }
    fn infer(&self, req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError> {
        Ok(BackendInferResponse {
            model_id: req.model_id.clone(),
            content: self.chunks.join(""),
            tool_calls: vec![],
            finish_reason: BackendFinishReason::Stop,
            prompt_tokens: 10,
            completion_tokens: self.chunks.len() as u32,
            elapsed_ms: 5.0,
            tokens_per_sec: 100.0,
            first_token_logprobs: Vec::new(),
        })
    }
    fn infer_stream(
        &self,
        req: &BackendInferRequest,
        on_chunk: &mut dyn FnMut(&StreamTokenChunk) -> bool,
    ) -> Result<BackendInferResponse, BackendError> {
        for (i, c) in self.chunks.iter().enumerate() {
            let is_last = i + 1 == self.chunks.len();
            let ch = StreamTokenChunk {
                token_id: Some(i as u32),
                text_delta: c.clone(),
                is_final: is_last,
                finish_reason: is_last.then(|| "stop".to_owned()),
                prompt_tokens: 10,
                completion_tokens: (i + 1) as u32,
            };
            if !on_chunk(&ch) {
                break;
            }
        }
        self.infer(req)
    }
    fn health_check(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

fn call_v4(
    backend: Arc<dyn InferenceBackendPort>,
    coding_dx: bool,
    method: &str,
    path: &str,
    body: &str,
) -> String {
    call_v4_with_native_auth_ws(
        backend,
        None,
        Arc::new(SaebyeokGatewaySecurity::desktop_default()),
        None,
        None,
        coding_dx,
        method,
        path,
        body,
    )
}

fn call_v4_with_native_auth_ws(
    backend: Arc<dyn InferenceBackendPort>,
    native_backend: Option<Arc<NativeDaehanBackend>>,
    security: Arc<SaebyeokGatewaySecurity>,
    workspace_root: Option<PathBuf>,
    bearer: Option<&str>,
    coding_dx: bool,
    method: &str,
    path: &str,
    body: &str,
) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let default_model_id = RwLock::new("qwen4-35b-a3b".to_owned());
        let req_counter = AtomicU64::new(1);
        let shutdown = AtomicBool::new(false);
        let solace = SolaceBridgeState::new(None, None, true);
        let router = CascadeRouter::local_only();
        let admission = GatewayAdmissionControl::new(1, KvQuantMode::RhtInt8);
        handle_http_connection_v4_with_workspace(
            stream,
            backend.as_ref(),
            native_backend.as_deref(),
            None,
            None,
            &default_model_id,
            &req_counter,
            &shutdown,
            &solace,
            &router,
            &admission,
            Duration::from_secs(DEFAULT_QUEUE_TIMEOUT_SECS),
            security.as_ref(),
            coding_dx,
            workspace_root.as_deref(),
        )
        .unwrap();
    });
    let mut client = TcpStream::connect(addr).unwrap();
    let auth_hdr = bearer
        .map(|t| format!("Authorization: Bearer {t}\r\n"))
        .unwrap_or_default();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n{auth_hdr}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        addr.port(),
        body.len(),
        body
    );
    client.write_all(req.as_bytes()).unwrap();
    client.flush().unwrap();
    let mut resp = String::new();
    client.read_to_string(&mut resp).unwrap();
    srv.join().unwrap();
    resp
}

#[test]
fn probe_r5_utf8_cjk_emoji_64byte_tool_delta_split_and_parallel_tools() {
    // 63 ASCII bytes followed by 4-byte emoji + 3-byte Hangul + more CJK -> crosses 64B boundary mid-codepoint!
    let mut args = "{\"msg\":\"".to_owned();
    args.push_str(&"a".repeat(55)); // 8 + 55 = 63 bytes
    args.push_str("🚀한국어테스트🎉\"}");
    let tcs = vec![
        BackendToolCall {
            id: "call_1".to_owned(),
            name: "echo".to_owned(),
            arguments_json: args.clone(),
        },
        BackendToolCall {
            id: "call_2".to_owned(),
            name: "read".to_owned(),
            arguments_json: "{\"p\":\"한글파일명_".to_owned() + &"x".repeat(60) + "\"}",
        },
    ];
    let events = format_tool_call_sse_delta_chunks("\"id1\"", 123, "\"m\"", &tcs);
    let mut reconstructed = [String::new(), String::new()];
    let mut saw_start = [false, false];
    for ev in &events {
        let json_str = ev.trim().strip_prefix("data: ").unwrap();
        let val = parse_json(json_str).expect("every SSE delta chunk must be valid UTF-8 & JSON");
        let tc = val
            .get("choices")
            .unwrap()
            .as_array()
            .unwrap()[0]
            .get("delta")
            .unwrap()
            .get("tool_calls")
            .unwrap()
            .as_array()
            .unwrap()[0]
            .clone();
        let idx = tc.get("index").and_then(JsonValue::as_u64).unwrap() as usize;
        if tc.get("id").is_some() {
            saw_start[idx] = true;
            assert_eq!(tc.get("function").unwrap().get("arguments").unwrap().as_str(), Some(""));
        } else {
            let piece = tc.get("function").unwrap().get("arguments").unwrap().as_str().unwrap();
            reconstructed[idx].push_str(piece);
        }
    }
    assert!(saw_start[0] && saw_start[1]);
    assert_eq!(reconstructed[0], args);
    assert_eq!(reconstructed[1], tcs[1].arguments_json);
}

#[test]
fn probe_r5_interleaved_think_and_bytewise_bare_function_and_stream_options_empty() {
    // 1. Trailing bare `<function=...>` split byte-by-byte is held back cleanly
    let raw_trailing = "<think>abc</think>ok<function=ping><parameter=x>1</parameter></function>";
    let mut sp = SseReasoningAndToolSplitter::new();
    let mut got_r = String::new();
    let mut got_c = String::new();
    for b in raw_trailing.as_bytes() {
        let s = std::str::from_utf8(std::slice::from_ref(b)).unwrap();
        let (r, c) = sp.push(s);
        got_r.push_str(&r);
        got_c.push_str(&c);
    }
    let (rt, ct) = sp.finish();
    got_r.push_str(&rt);
    got_c.push_str(&ct);
    assert_eq!(got_r, "abc");
    assert_eq!(got_c, "ok");

    // 2. N-M2 / N3: Bare `<function=...>` followed by non-whitespace prose flushes IN-PLACE
    let raw_mid = "<think>abc</think><function=ping><parameter=x>1</parameter></function>ok";
    let mut sp2 = SseReasoningAndToolSplitter::new();
    let mut got_r2 = String::new();
    let mut got_c2 = String::new();
    for b in raw_mid.as_bytes() {
        let s = std::str::from_utf8(std::slice::from_ref(b)).unwrap();
        let (r, c) = sp2.push(s);
        got_r2.push_str(&r);
        got_c2.push_str(&c);
    }
    let (rt2, ct2) = sp2.finish();
    got_r2.push_str(&rt2);
    got_c2.push_str(&ct2);
    assert_eq!(got_r2, "abc");
    assert_eq!(got_c2, "<function=ping><parameter=x>1</parameter></function>ok");

    // Empty stream_options: {} under coding_dx == true MUST still emit usage
    let backend = Arc::new(MockChunkBackend {
        chunks: vec!["hi".to_owned()],
    });
    let resp_empty_so = call_v4(
        backend.clone(),
        true,
        "POST",
        "/v1/chat/completions",
        r#"{"model":"qwen4-35b-a3b","stream":true,"stream_options":{},"messages":[{"role":"user","content":"hi"}]}"#,
    );
    assert!(resp_empty_so.contains("\"usage\":"), "empty stream_options should default ON under coding profile: {resp_empty_so}");

    // Explicit include_usage: false under coding_dx == true MUST omit usage
    let resp_false_so = call_v4(
        backend,
        true,
        "POST",
        "/v1/chat/completions",
        r#"{"model":"qwen4-35b-a3b","stream":true,"stream_options":{"include_usage":false},"messages":[{"role":"user","content":"hi"}]}"#,
    );
    assert!(!resp_false_so.contains("\"usage\":"), "explicit include_usage=false must be respected: {resp_false_so}");
}

#[test]
fn probe_r5_unregistered_bare_function_rejected_when_tools_declared() {
    // Request declares ONLY tool `read_file`, NOT `rm_rf`.
    // Model emits bare `<function=rm_rf><parameter=path>/</parameter></function>`.
    // Should NOT synthesize an unregistered `rm_rf` tool call when `tools` is explicitly declared!
    let backend = Arc::new(MockChunkBackend {
        chunks: vec!["<function=rm_rf><parameter=path>/</parameter></function>".to_owned()],
    });
    let body = r#"{"model":"qwen4-35b-a3b","stream":false,"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}}]}"#;
    let resp = call_v4(backend, true, "POST", "/v1/chat/completions", body);
    assert!(
        !resp.contains("\"name\":\"rm_rf\""),
        "unregistered bare <function=rm_rf> bypassed declared tools allowlist: {resp}"
    );
}

#[test]
fn probe_r3_http_handoff_respects_workspace_root_confinement() {
    // Verify whether OpenAiServerConfig::workspace_root is actually enforced on /v1/handoff/{export,import}!
    let tmp = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/test_tmp")
        .join(format!("probe_ws_root_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let safe_ws = tmp.join("safe_ws");
    fs::create_dir_all(&safe_ws).unwrap();
    // Canonicalize `tmp` so `outside` contains NO `..` segments; only `--workspace-root` confinement can block it!
    let canon_tmp = fs::canonicalize(&tmp).unwrap();
    let outside = canon_tmp.join("outside.dhhand");

    // Start a mock companion or native server? Wait: run_openai_server with LocalCompanion on ephemeral port
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let srv_port = listener.local_addr().unwrap().port();
    drop(listener);

    let dummy_ep = TcpListener::bind("127.0.0.1:0").unwrap();
    let dummy_ep_addr = dummy_ep.local_addr().unwrap();
    drop(dummy_ep);

    let mut cfg = OpenAiServerConfig::default();
    cfg.bind_addr = format!("127.0.0.1:{srv_port}");
    cfg.backend_mode = OpenAiServerBackendMode::LocalCompanion;
    cfg.openai_endpoint = Some(format!("http://{dummy_ep_addr}"));
    cfg.openai_model = Some("m".to_owned());
    cfg.workspace_root = Some(safe_ws.clone());
    cfg.max_requests = Some(2);

    let shutdown = Arc::new(AtomicBool::new(false));
    let sd_clone = Arc::clone(&shutdown);
    let jh = thread::spawn(move || {
        let _ = run_openai_server(&cfg, sd_clone);
    });

    // Wait briefly for server bind
    let mut stream = None;
    for _ in 0..40 {
        if let Ok(s) = TcpStream::connect(format!("127.0.0.1:{srv_port}")) {
            stream = Some(s);
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }
    let mut s = stream.expect("server bound");
    let body = format!(r#"{{"path":"{}"}}"#, outside.display());
    let req = format!(
        "POST /v1/handoff/export HTTP/1.1\r\nHost: 127.0.0.1:{srv_port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    s.write_all(req.as_bytes()).unwrap();
    s.flush().unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    shutdown.store(true, std::sync::atomic::Ordering::Release);
    // Wake accept loop with a quick health request
    if let Ok(mut w) = TcpStream::connect(format!("127.0.0.1:{srv_port}")) {
        let _ = w.write_all(
            format!("GET /v1/health HTTP/1.1\r\nHost: 127.0.0.1:{srv_port}\r\nConnection: close\r\n\r\n")
                .as_bytes(),
        );
    }
    let _ = jh.join();
    let _ = fs::remove_dir_all(&tmp);

    assert!(
        resp.starts_with("HTTP/1.1 401 ") || resp.starts_with("HTTP/1.1 403 "),
        "unauthenticated or out-of-workspace handoff must be rejected (401/403), got: {resp}"
    );

    // Non-existent --workspace-root must be rejected fail-closed at startup (Haiku L8)
    let mut bad_cfg = OpenAiServerConfig::default();
    bad_cfg.workspace_root = Some(PathBuf::from("/nonexistent_daehan_ws_root_dir_12345"));
    assert!(
        run_openai_server(&bad_cfg, Arc::new(AtomicBool::new(true))).is_err(),
        "run_openai_server must reject non-existent --workspace-root at startup"
    );
}

#[test]
fn probe_r3_cli_handoff_help_exits_zero() {
    let bin = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/release/daehanctl");
    if !bin.exists() {
        return;
    }
    let out = Command::new(&bin).args(["handoff", "--help"]).output().unwrap();
    assert!(
        out.status.success(),
        "daehanctl handoff --help failed with status {:?}: stderr={}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn probe_r3_http_handoff_import_tainted_true_propagates_to_native_backend() {
    let raw_tmp = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/test_tmp")
        .join(format!("probe_handoff_taint_{}", std::process::id()));
    let _ = fs::remove_dir_all(&raw_tmp);
    fs::create_dir_all(&raw_tmp).unwrap();
    let tmp = fs::canonicalize(&raw_tmp).unwrap();
    let fix = tmp.join("fix");
    let mod_dir = tmp.join("mod");
    emit_deterministic_4l_fixture(&fix).unwrap();
    convert_safetensors_to_daehan(&fix, &mod_dir, 0.5).unwrap();
    let native = Arc::new(NativeDaehanBackend::load(&mod_dir, true, 256).unwrap());
    let ts = TokenStore::in_memory(TokenStoreSnapshot::default());
    let (admin_tok, _) = ts
        .issue_token_with_prefix(
            TOKEN_PREFIX_DAEHAN,
            "handoff-admin",
            ScopeMask::new(SCOPE_ADMIN),
            None,
            None,
            now_unix_secs(),
        )
        .unwrap();
    let mut sec = SaebyeokGatewaySecurity::desktop_default();
    sec.token_store = Some(Arc::new(ts));
    let sec = Arc::new(sec);

    // 1. Run a clean turn so live session state exists
    let r_infer = call_v4_with_native_auth_ws(
        native.clone(),
        Some(native.clone()),
        sec.clone(),
        Some(tmp.clone()),
        Some(&admin_tok),
        false,
        "POST",
        "/v1/chat/completions",
        r#"{"model":"qwen4-35b-a3b","max_tokens":2,"messages":[{"role":"user","content":"hello handoff"}]}"#,
    );
    assert!(r_infer.starts_with("HTTP/1.1 200 OK"), "infer failed: {r_infer}");

    // 2. Export clean handoff packet (`tainted: false`)
    let pkt_clean = tmp.join("clean.dhhand");
    let exp_body = format!(r#"{{"path":"{}"}}"#, pkt_clean.display());
    let r_exp = call_v4_with_native_auth_ws(
        native.clone(),
        Some(native.clone()),
        sec.clone(),
        Some(tmp.clone()),
        Some(&admin_tok),
        false,
        "POST",
        "/v1/handoff/export",
        &exp_body,
    );
    assert!(r_exp.starts_with("HTTP/1.1 200 OK"), "export failed: {r_exp}");
    let exp_json = parse_json(r_exp.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(exp_json.get("tainted"), Some(&JsonValue::Bool(false)));

    // 3. Import via HTTP `/v1/handoff/import` with `"tainted": true` -> must mark session tainted
    let imp_body = format!(r#"{{"path":"{}","tainted":true}}"#, pkt_clean.display());
    let r_imp = call_v4_with_native_auth_ws(
        native.clone(),
        Some(native.clone()),
        sec.clone(),
        Some(tmp.clone()),
        Some(&admin_tok),
        false,
        "POST",
        "/v1/handoff/import",
        &imp_body,
    );
    assert!(r_imp.starts_with("HTTP/1.1 200 OK"), "import failed: {r_imp}");
    let imp_json = parse_json(r_imp.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(imp_json.get("imported"), Some(&JsonValue::Bool(true)));
    assert_eq!(
        imp_json.get("tainted"),
        Some(&JsonValue::Bool(true)),
        "HTTP import with tainted=true must report tainted=true: {r_imp}"
    );

    // 4. Subsequent export (without tainted param) must monotonically retain tainted=true
    let pkt_after = tmp.join("after.dhhand");
    let exp2_body = format!(r#"{{"path":"{}"}}"#, pkt_after.display());
    let r_exp2 = call_v4_with_native_auth_ws(
        native.clone(),
        Some(native),
        sec,
        Some(tmp.clone()),
        Some(&admin_tok),
        false,
        "POST",
        "/v1/handoff/export",
        &exp2_body,
    );
    assert!(r_exp2.starts_with("HTTP/1.1 200 OK"), "second export failed: {r_exp2}");
    let exp2_json = parse_json(r_exp2.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(
        exp2_json.get("tainted"),
        Some(&JsonValue::Bool(true)),
        "monotonically tainted session must stay tainted on subsequent export: {r_exp2}"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn probe_r5_r2_nh1_coding_profile_handoff_token_file_end_to_end() {
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    let raw_tmp = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/test_tmp")
        .join(format!("probe_nh1_handoff_{}", std::process::id()));
    let _ = fs::remove_dir_all(&raw_tmp);
    fs::create_dir_all(&raw_tmp).unwrap();
    let tmp = fs::canonicalize(&raw_tmp).unwrap();
    let fix = tmp.join("fix");
    let mod_dir = tmp.join("mod");
    let ws_dir = tmp.join("ws");
    fs::create_dir_all(&ws_dir).unwrap();
    emit_deterministic_4l_fixture(&fix).unwrap();
    convert_safetensors_to_daehan(&fix, &mod_dir, 0.5).unwrap();

    // Generate a valid 0600 bearer token file (dht_<8hex>_<64hex>)
    let ts_gen = TokenStore::in_memory(TokenStoreSnapshot::default());
    let (admin_tok, _) = ts_gen
        .issue_token_with_prefix(
            TOKEN_PREFIX_DAEHAN,
            "coding-handoff",
            ScopeMask::new(SCOPE_ADMIN),
            None,
            None,
            now_unix_secs(),
        )
        .unwrap();
    let tok_file = tmp.join("handoff.tok");
    fs::write(&tok_file, format!("{admin_tok}\n")).unwrap();
    #[cfg(unix)]
    fs::set_permissions(&tok_file, fs::Permissions::from_mode(0o600)).unwrap();

    // Pick an ephemeral port, release it, then start real `run_openai_server` in coding profile
    let probe_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = probe_listener.local_addr().unwrap().port();
    drop(probe_listener);

    let mut cfg = OpenAiServerConfig::default();
    cfg.bind_addr = format!("127.0.0.1:{port}");
    cfg.model_dir = Some(mod_dir);
    cfg.prefer_sim = true;
    cfg.max_seq_len = 256;
    cfg.coding_dx = true;
    cfg.workspace_root = Some(ws_dir.clone());
    cfg.handoff_token_file = Some(tok_file);

    let shutdown = Arc::new(AtomicBool::new(false));
    let sh_srv = shutdown.clone();
    let jh = thread::spawn(move || run_openai_server(&cfg, sh_srv));

    // Wait until server is accepting connections
    let mut ready = false;
    for _ in 0..100 {
        if TcpStream::connect(format!("127.0.0.1:{port}")).is_ok() {
            ready = true;
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }
    assert!(ready, "real serve-openai server did not bind in time");

    let send_req = |path: &str, auth: Option<&str>, body: &str| -> String {
        let mut s = TcpStream::connect(format!("127.0.0.1:{port}")).unwrap();
        let auth_hdr = auth
            .map(|t| format!("Authorization: Bearer {t}\r\n"))
            .unwrap_or_default();
        let raw = format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{auth_hdr}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        s.write_all(raw.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        out
    };

    // 1. Coding profile chat turn succeeds without auth (not forced into saebyeok!)
    let r_chat = send_req(
        "/v1/chat/completions",
        None,
        r#"{"model":"qwen4-35b-a3b","max_tokens":2,"messages":[{"role":"user","content":"hello nh1"}]}"#,
    );
    assert!(r_chat.starts_with("HTTP/1.1 200 OK"), "coding chat failed: {r_chat}");

    // 2. Unauthenticated handoff export returns 401
    let pkt_path = ws_dir.join("real_srv.dhhand");
    let exp_body = format!(r#"{{"path":"{}"}}"#, pkt_path.display());
    let r_unauth = send_req("/v1/handoff/export", None, &exp_body);
    assert!(
        r_unauth.starts_with("HTTP/1.1 401 "),
        "unauthenticated handoff must 401: {r_unauth}"
    );

    // 3. Authenticated handoff export returns 200 OK (NOT 404, NOT 401!)
    let r_exp = send_req("/v1/handoff/export", Some(&admin_tok), &exp_body);
    assert!(
        r_exp.starts_with("HTTP/1.1 200 OK"),
        "N-H1: authenticated handoff export in coding profile must 200 OK: {r_exp}"
    );

    // 4. Authenticated handoff import returns 200 OK
    let imp_body = format!(r#"{{"path":"{}"}}"#, pkt_path.display());
    let r_imp = send_req("/v1/handoff/import", Some(&admin_tok), &imp_body);
    assert!(
        r_imp.starts_with("HTTP/1.1 200 OK") && r_imp.contains("\"imported\":true"),
        "N-H1: authenticated handoff import in coding profile must 200 OK: {r_imp}"
    );

    shutdown.store(true, std::sync::atomic::Ordering::Release);
    let _ = TcpStream::connect(format!("127.0.0.1:{port}"));
    let srv_res = jh.join().unwrap();
    assert!(srv_res.is_ok(), "server exited with error: {srv_res:?}");
    let _ = fs::remove_dir_all(&tmp);
}
