#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Black-box acceptance suite for DAEHAN v4.0 R5 (Coding Agent One-Click DX) + R3 HTTP Security:
//! - `/v1/chat/completions` incremental SSE `tool_calls` deltas & bare `<function=` XML holdback
//! - `include_usage` opt-in under `Desktop` vs default ON under `coding_dx == true`
//! - `/v1/messages` SSE real `input_tokens`, `<think>` -> `thinking` block indices, `cache_read_input_tokens`
//! - `/v1/responses` SSE `<think>` -> `reasoning` item + `input_tokens_details.cached_tokens` &
//!   `output_tokens_details.reasoning_tokens`
//! - `resolve_coding_model_alias` + `NativeDaehanBackend::accepts_model_id` (`daehan-resident` +
//!   aliases, disabled under `set_strict_model_pin(true)`)
//! - `ConnectTarget::Cline` config generation & exclusion from `connect all`
//! - `/v1/handoff/{export,import}` HTTP security (`Saebyeok` 404, `SCOPE_ADMIN`, non-loopback 403, `..` 403)

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::Duration;

use daehan_contract::KvQuantMode;
use daehan_core::{
    parse_json, BackendCapabilities, BackendError, BackendFinishReason, BackendInferRequest,
    BackendInferResponse, BackendKind, InferenceBackendPort, JsonValue, ModelDescriptor,
    StreamTokenChunk,
};
use daehan_slab::{convert_safetensors_to_daehan, emit_deterministic_4l_fixture};
use daehanctl::agent_connect::run_connect;
use daehanctl::apps::saebyeok::{
    now_unix_secs, required_scope_for_route, AuthFailureLimiter, GatewayProfile,
    PerTokenRateLimiter, RouteScopeRequirement, ScopeMask, TokenStore, TokenStoreSnapshot,
    SCOPE_ADMIN, SCOPE_INFER, TOKEN_PREFIX_DAEHAN,
};
use daehanctl::apps::solace::SolaceBridgeState;
use daehanctl::connect_targets::{ConnectOptions, ConnectTarget};
use daehanctl::handoff_cmd::{
    handle_http_handoff_export, handle_http_handoff_import, HandoffHttpContext,
};
use daehanctl::openai_server::{handle_http_connection_v4, SaebyeokGatewaySecurity};
use daehanctl::openai_wire::{
    resolve_coding_model_alias, GatewayAdmissionControl, DEFAULT_QUEUE_TIMEOUT_SECS,
};
use daehanctl::providers::CascadeRouter;
use daehand::NativeDaehanBackend;

struct TempDirGuard(PathBuf);
impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/test_tmp")
            .join(format!("v4_r5_dx_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct MockStreamBackend {
    chunks: Vec<String>,
    prompt_tokens: u32,
}

impl InferenceBackendPort for MockStreamBackend {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::NativeDaehan
    }

    fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError> {
        Ok(vec![ModelDescriptor {
            id: "qwen4-35b-a3b".to_owned(),
            display_name: "Qwen4-35B-A3B".to_owned(),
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
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.chunks.len() as u32,
            elapsed_ms: 12.0,
            tokens_per_sec: 120.0,
            first_token_logprobs: Vec::new(),
        })
    }

    fn infer_stream(
        &self,
        req: &BackendInferRequest,
        on_chunk: &mut dyn FnMut(&StreamTokenChunk) -> bool,
    ) -> Result<BackendInferResponse, BackendError> {
        for (idx, piece) in self.chunks.iter().enumerate() {
            let is_last = idx + 1 == self.chunks.len();
            let chunk = StreamTokenChunk {
                token_id: Some(idx as u32 + 1),
                text_delta: piece.clone(),
                is_final: is_last,
                finish_reason: if is_last {
                    Some("stop".to_owned())
                } else {
                    None
                },
                prompt_tokens: self.prompt_tokens,
                completion_tokens: (idx + 1) as u32,
            };
            if !on_chunk(&chunk) {
                break;
            }
        }
        self.infer(req)
    }

    fn health_check(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

fn send_http_over_v4(
    backend: Arc<dyn InferenceBackendPort>,
    native: Option<Arc<NativeDaehanBackend>>,
    coding_dx: bool,
    security: Arc<SaebyeokGatewaySecurity>,
    method: &str,
    path: &str,
    body: &str,
) -> String {
    send_http_over_v4_with_auth(backend, native, coding_dx, security, method, path, body, None)
}

#[allow(clippy::too_many_arguments)]
fn send_http_over_v4_with_auth(
    backend: Arc<dyn InferenceBackendPort>,
    native: Option<Arc<NativeDaehanBackend>>,
    coding_dx: bool,
    security: Arc<SaebyeokGatewaySecurity>,
    method: &str,
    path: &str,
    body: &str,
    bearer: Option<&str>,
) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
    let addr = listener.local_addr().expect("local_addr");
    let srv = thread::spawn(move || {
        let (stream, _) = listener.accept().expect("accept");
        let default_model_id = RwLock::new("qwen4-35b-a3b".to_owned());
        let req_counter = AtomicU64::new(1);
        let shutdown = AtomicBool::new(false);
        let solace = SolaceBridgeState::new(None, None, true);
        let router = CascadeRouter::local_only();
        let admission = GatewayAdmissionControl::new(1, KvQuantMode::RhtInt8);
        handle_http_connection_v4(
            stream,
            backend.as_ref(),
            native.as_deref(),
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
        )
        .expect("handle_http_connection_v4");
    });

    let mut client = TcpStream::connect(addr).expect("connect");
    let auth_hdr = bearer
        .map(|t| format!("Authorization: Bearer {t}\r\n"))
        .unwrap_or_default();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n{auth_hdr}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        addr.port(),
        body.len(),
        body
    );
    client.write_all(req.as_bytes()).expect("write");
    client.flush().expect("flush");
    let mut resp = String::new();
    client.read_to_string(&mut resp).expect("read");
    srv.join().expect("server join");
    resp
}

fn sse_data_jsons(http_resp: &str) -> Vec<JsonValue> {
    let body = http_resp.split_once("\r\n\r\n").map_or("", |(_, b)| b);
    body.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .filter_map(|d| parse_json(d).ok())
        .collect()
}

fn choice0(chunk: &JsonValue) -> Option<&JsonValue> {
    chunk
        .get("choices")
        .and_then(JsonValue::as_array)
        .and_then(|a| a.first())
}

#[test]
fn r5_chat_completions_sse_tool_calls_deltas_and_bare_function_holdback() {
    let backend = Arc::new(MockStreamBackend {
        chunks: vec![
            "<think>plan</think>".to_owned(),
            "Hello ".to_owned(),
            "<function=read_file><parameter=path>Cargo.toml</parameter></function>".to_owned(),
        ],
        prompt_tokens: 42,
    });
    let sec = Arc::new(SaebyeokGatewaySecurity::desktop_default());

    let body_with_tools = r#"{"model":"qwen4-35b-a3b","stream":true,"messages":[{"role":"user","content":"read Cargo.toml"}],"tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}]}"#;
    let resp = send_http_over_v4(
        backend.clone(),
        None,
        true,
        sec.clone(),
        "POST",
        "/v1/chat/completions",
        body_with_tools,
    );
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let chunks = sse_data_jsons(&resp);
    let visible_text: String = chunks
        .iter()
        .filter_map(|c| {
            choice0(c)
                .and_then(|ch| ch.get("delta"))
                .and_then(|d| d.get("content"))
                .and_then(JsonValue::as_str)
        })
        .collect();
    assert!(
        !visible_text.contains("<function=") && !visible_text.contains("Cargo.toml"),
        "bare <function= XML leaked into content SSE: {visible_text}"
    );
    assert_eq!(visible_text, "Hello ");

    let mut saw_tc_start = false;
    let mut saw_tc_args_delta = false;
    let mut saw_finish_tool_calls = false;
    for c in &chunks {
        let Some(ch0) = choice0(c) else {
            continue;
        };
        if let Some(tcs) = ch0
            .get("delta")
            .and_then(|d| d.get("tool_calls"))
            .and_then(JsonValue::as_array)
        {
            if let Some(tc0) = tcs.first() {
                let func = tc0.get("function");
                if tc0.get("id").and_then(JsonValue::as_str).is_some() {
                    assert_eq!(tc0.get("type").and_then(JsonValue::as_str), Some("function"));
                    assert_eq!(
                        func.and_then(|f| f.get("name")).and_then(JsonValue::as_str),
                        Some("read_file")
                    );
                    assert_eq!(
                        func.and_then(|f| f.get("arguments"))
                            .and_then(JsonValue::as_str),
                        Some("")
                    );
                    saw_tc_start = true;
                } else if let Some(args_piece) = func
                    .and_then(|f| f.get("arguments"))
                    .and_then(JsonValue::as_str)
                {
                    if args_piece.contains("Cargo.toml") {
                        saw_tc_args_delta = true;
                    }
                }
            }
        }
        if ch0.get("finish_reason").and_then(JsonValue::as_str) == Some("tool_calls") {
            saw_finish_tool_calls = true;
        }
    }
    assert!(saw_tc_start, "missing initial tool_calls start delta");
    assert!(saw_tc_args_delta, "missing incremental function.arguments delta");
    assert!(saw_finish_tool_calls, "missing finish_reason: tool_calls");

    // Empty tools[] still holds back bare <function=...> from delta.content
    let body_no_tools = r#"{"model":"qwen4-35b-a3b","stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
    let resp_no_tools = send_http_over_v4(
        backend,
        None,
        true,
        sec,
        "POST",
        "/v1/chat/completions",
        body_no_tools,
    );
    let chunks2 = sse_data_jsons(&resp_no_tools);
    let vis2: String = chunks2
        .iter()
        .filter_map(|c| {
            choice0(c)
                .and_then(|ch| ch.get("delta"))
                .and_then(|d| d.get("content"))
                .and_then(JsonValue::as_str)
        })
        .collect();
    assert!(
        !vis2.contains("<function="),
        "bare <function= leaked with empty tools: {vis2}"
    );
}

#[test]
fn r5_chat_completions_usage_desktop_optin_vs_coding_default() {
    let backend = Arc::new(MockStreamBackend {
        chunks: vec!["ok".to_owned()],
        prompt_tokens: 20,
    });
    let sec = Arc::new(SaebyeokGatewaySecurity::desktop_default());
    let req_default = r#"{"model":"qwen4-35b-a3b","stream":true,"messages":[{"role":"user","content":"hi"}]}"#;

    let desktop_no_opt = send_http_over_v4(
        backend.clone(),
        None,
        false,
        sec.clone(),
        "POST",
        "/v1/chat/completions",
        req_default,
    );
    assert!(
        sse_data_jsons(&desktop_no_opt)
            .iter()
            .all(|c| c.get("usage").is_none()),
        "Desktop profile must keep include_usage opt-in"
    );

    let req_opt_in = r#"{"model":"qwen4-35b-a3b","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"hi"}]}"#;
    let desktop_opt_in = send_http_over_v4(
        backend.clone(),
        None,
        false,
        sec.clone(),
        "POST",
        "/v1/chat/completions",
        req_opt_in,
    );
    assert!(
        sse_data_jsons(&desktop_opt_in)
            .iter()
            .any(|c| c.get("usage").is_some()),
        "Desktop profile must emit usage when stream_options.include_usage=true"
    );

    let coding_default = send_http_over_v4(
        backend.clone(),
        None,
        true,
        sec.clone(),
        "POST",
        "/v1/chat/completions",
        req_default,
    );
    assert!(
        sse_data_jsons(&coding_default)
            .iter()
            .any(|c| c.get("usage").is_some()),
        "Coding DX must emit usage by default"
    );

    let req_opt_out = r#"{"model":"qwen4-35b-a3b","stream":true,"stream_options":{"include_usage":false},"messages":[{"role":"user","content":"hi"}]}"#;
    let coding_opt_out = send_http_over_v4(
        backend,
        None,
        true,
        sec,
        "POST",
        "/v1/chat/completions",
        req_opt_out,
    );
    assert!(
        sse_data_jsons(&coding_opt_out)
            .iter()
            .all(|c| c.get("usage").is_none()),
        "Coding DX must respect explicit include_usage: false"
    );
}

#[test]
fn r5_anthropic_messages_and_openai_responses_sse_reasoning_and_usage() {
    let backend = Arc::new(MockStreamBackend {
        chunks: vec![
            "<think>deep thought</think>".to_owned(),
            "Final answer.".to_owned(),
        ],
        prompt_tokens: 77,
    });
    let sec = Arc::new(SaebyeokGatewaySecurity::desktop_default());

    // 1. /v1/messages (Claude Code)
    let anthropic_body = r#"{"model":"claude-sonnet-4-20250514","stream":true,"max_tokens":64,"messages":[{"role":"user","content":"hi"}]}"#;
    let anth_resp = send_http_over_v4(
        backend.clone(),
        None,
        true,
        sec.clone(),
        "POST",
        "/v1/messages",
        anthropic_body,
    );
    assert!(anth_resp.starts_with("HTTP/1.1 200 OK"), "{anth_resp}");
    let anth_evs = sse_data_jsons(&anth_resp);
    let msg_start = anth_evs
        .iter()
        .find(|e| e.get("type").and_then(JsonValue::as_str) == Some("message_start"))
        .expect("message_start");
    assert_eq!(
        msg_start
            .get("message")
            .and_then(|m| m.get("usage"))
            .and_then(|u| u.get("input_tokens"))
            .and_then(JsonValue::as_i64),
        Some(77)
    );

    let block_starts: Vec<_> = anth_evs
        .iter()
        .filter(|e| e.get("type").and_then(JsonValue::as_str) == Some("content_block_start"))
        .collect();
    assert!(block_starts.len() >= 2, "expected thinking + text blocks");
    assert_eq!(
        block_starts[0].get("index").and_then(JsonValue::as_i64),
        Some(0)
    );
    assert_eq!(
        block_starts[0]
            .get("content_block")
            .and_then(|b| b.get("type"))
            .and_then(JsonValue::as_str),
        Some("thinking")
    );
    assert_eq!(
        block_starts[1].get("index").and_then(JsonValue::as_i64),
        Some(1)
    );
    assert_eq!(
        block_starts[1]
            .get("content_block")
            .and_then(|b| b.get("type"))
            .and_then(JsonValue::as_str),
        Some("text")
    );
    assert!(anth_evs.iter().any(|e| {
        e.get("type").and_then(JsonValue::as_str) == Some("content_block_delta")
            && e.get("delta")
                .and_then(|d| d.get("type"))
                .and_then(JsonValue::as_str)
                == Some("thinking_delta")
    }));
    let msg_delta = anth_evs
        .iter()
        .find(|e| e.get("type").and_then(JsonValue::as_str) == Some("message_delta"))
        .expect("message_delta");
    assert!(
        msg_delta
            .get("usage")
            .and_then(|u| u.get("cache_read_input_tokens"))
            .and_then(JsonValue::as_i64)
            .is_some(),
        "message_delta must include cache_read_input_tokens"
    );

    // 2. /v1/responses (Codex CLI)
    let resp_body = r#"{"model":"codex-mini","stream":true,"input":"hi"}"#;
    let codex_resp = send_http_over_v4(
        backend,
        None,
        true,
        sec,
        "POST",
        "/v1/responses",
        resp_body,
    );
    assert!(codex_resp.starts_with("HTTP/1.1 200 OK"), "{codex_resp}");
    let codex_evs = sse_data_jsons(&codex_resp);
    assert!(codex_evs.iter().any(|e| {
        e.get("type").and_then(JsonValue::as_str) == Some("response.output_item.added")
            && e.get("item")
                .and_then(|i| i.get("type"))
                .and_then(JsonValue::as_str)
                == Some("reasoning")
    }));
    let completed = codex_evs
        .iter()
        .find(|e| e.get("type").and_then(JsonValue::as_str) == Some("response.completed"))
        .expect("response.completed");
    let usage = completed
        .get("response")
        .and_then(|r| r.get("usage"))
        .expect("response.usage");
    assert!(
        usage
            .get("input_tokens_details")
            .and_then(|d| d.get("cached_tokens"))
            .and_then(JsonValue::as_i64)
            .is_some(),
        "missing input_tokens_details.cached_tokens"
    );
    assert!(
        usage
            .get("output_tokens_details")
            .and_then(|d| d.get("reasoning_tokens"))
            .and_then(JsonValue::as_i64)
            .is_some_and(|n| n > 0),
        "expected output_tokens_details.reasoning_tokens > 0 for <think> content"
    );
}

#[test]
fn r5_model_aliases_native_backend_pin_and_cline_connect() {
    for alias in [
        "",
        "default",
        "daehan",
        "local",
        "auto",
        "qwen4",
        "qwen4-35b-a3b",
        "daehan-coding",
        "claude-sonnet-4-20250514",
        "gpt-4o",
        "o3-mini",
        "o4-mini",
        "codex-mini",
    ] {
        assert_eq!(
            resolve_coding_model_alias(alias, "my-resident-model"),
            "my-resident-model",
            "alias={alias}"
        );
    }
    assert_eq!(
        resolve_coding_model_alias("custom-unaliased-model", "my-resident-model"),
        "custom-unaliased-model"
    );

    let tmp = TempDirGuard::new("aliases_cline");
    let fix = tmp.path().join("fix");
    let mod_dir = tmp.path().join("mod");
    emit_deterministic_4l_fixture(&fix).unwrap();
    convert_safetensors_to_daehan(&fix, &mod_dir, 0.5).unwrap();
    let native = Arc::new(NativeDaehanBackend::load(&mod_dir, true, 256).unwrap());
    let sec = Arc::new(SaebyeokGatewaySecurity::desktop_default());

    for req_model in ["daehan-resident", "claude-3-5-sonnet", "gpt-4o"] {
        let body = format!(
            r#"{{"model":"{req_model}","max_tokens":2,"messages":[{{"role":"user","content":"hi"}}]}}"#
        );
        let r = send_http_over_v4(
            native.clone(),
            Some(native.clone()),
            true,
            sec.clone(),
            "POST",
            "/v1/chat/completions",
            &body,
        );
        assert!(r.starts_with("HTTP/1.1 200 OK"), "model={req_model} resp={r}");
    }

    native.set_strict_model_pin(true);
    let r_pinned = send_http_over_v4(
        native.clone(),
        Some(native),
        false,
        sec,
        "POST",
        "/v1/chat/completions",
        r#"{"model":"gpt-4o","max_tokens":2,"messages":[{"role":"user","content":"hi"}]}"#,
    );
    assert!(
        r_pinned.starts_with("HTTP/1.1 404 "),
        "strict_model_pin must reject gpt-4o alias: {r_pinned}"
    );

    let home_all = tmp.path().join("home_all");
    fs::create_dir_all(&home_all).unwrap();
    run_connect(&ConnectOptions {
        target: ConnectTarget::All,
        apply: true,
        workspace_dir: None,
        endpoint: "http://127.0.0.1:8080".to_owned(),
        model: "qwen4-35b-a3b".to_owned(),
        daehanctl_bin: "daehanctl".to_owned(),
        ssh_host: None,
        home_dir: home_all.clone(),
    })
    .unwrap();
    let cline_rel = Path::new(
        ".config/Code/User/globalStorage/saoudrizwan.claude-dev/settings/cline_mcp_settings.json",
    );
    assert!(
        !home_all.join(cline_rel).exists(),
        "connect all must exclude cline"
    );

    let home_cline = tmp.path().join("home_cline");
    let ws_cline = tmp.path().join("ws_cline");
    fs::create_dir_all(&home_cline).unwrap();
    fs::create_dir_all(&ws_cline).unwrap();
    run_connect(&ConnectOptions {
        target: ConnectTarget::Cline,
        apply: true,
        workspace_dir: Some(ws_cline.clone()),
        endpoint: "http://127.0.0.1:8080".to_owned(),
        model: "qwen4-35b-a3b".to_owned(),
        daehanctl_bin: "daehanctl".to_owned(),
        ssh_host: None,
        home_dir: home_cline.clone(),
    })
    .unwrap();
    let cline_cfg = fs::read_to_string(home_cline.join(cline_rel)).unwrap();
    assert!(cline_cfg.contains("\"daehan\"") && cline_cfg.contains("mcp-serve"));
    let clinerules = fs::read_to_string(ws_cline.join(".clinerules")).unwrap();
    assert!(clinerules.contains("qwen4-35b-a3b"));
}

#[test]
fn r3_http_handoff_security_saebyeok_404_scope_admin_loopback_and_traversal() {
    assert_eq!(
        required_scope_for_route("POST", "/v1/handoff/export"),
        RouteScopeRequirement::AllOf(SCOPE_ADMIN)
    );
    assert_eq!(
        required_scope_for_route("POST", "/v1/handoff/import"),
        RouteScopeRequirement::AllOf(SCOPE_ADMIN)
    );

    let backend = Arc::new(MockStreamBackend {
        chunks: vec!["ok".to_owned()],
        prompt_tokens: 1,
    });
    let token_store = TokenStore::in_memory(TokenStoreSnapshot::default());
    let now = now_unix_secs();
    let (tok_infer, _) = token_store
        .issue_token_with_prefix(
            TOKEN_PREFIX_DAEHAN,
            "infer-only",
            ScopeMask::new(SCOPE_INFER),
            None,
            None,
            now,
        )
        .unwrap();
    let (tok_admin, _) = token_store
        .issue_token_with_prefix(
            TOKEN_PREFIX_DAEHAN,
            "admin-user",
            ScopeMask::new(SCOPE_ADMIN),
            None,
            None,
            now,
        )
        .unwrap();

    let mut saebyeok_sec = SaebyeokGatewaySecurity::desktop_default();
    saebyeok_sec.profile = GatewayProfile::Saebyeok;
    saebyeok_sec.token_store = Some(Arc::new(token_store));
    saebyeok_sec.auth_limiter = Arc::new(AuthFailureLimiter::default_config());
    saebyeok_sec.token_rate_limiter = Arc::new(PerTokenRateLimiter::default_config());
    let saebyeok_sec = Arc::new(saebyeok_sec);

    // Infer-only token rejected with 403 by SCOPE_ADMIN gate
    let r_scope_deny = send_http_over_v4_with_auth(
        backend.clone(),
        None,
        true,
        saebyeok_sec.clone(),
        "POST",
        "/v1/handoff/export",
        r#"{"path":"state.dhhand"}"#,
        Some(&tok_infer),
    );
    assert!(
        r_scope_deny.starts_with("HTTP/1.1 403 "),
        "infer-only token must 403: {r_scope_deny}"
    );

    // Admin token reaches handler in Saebyeok profile -> hard-disabled 404
    for route in ["/v1/handoff/export", "/v1/handoff/import"] {
        let r = send_http_over_v4_with_auth(
            backend.clone(),
            None,
            true,
            saebyeok_sec.clone(),
            "POST",
            route,
            r#"{"path":"state.dhhand"}"#,
            Some(&tok_admin),
        );
        assert!(r.starts_with("HTTP/1.1 404 "), "route={route} resp={r}");
    }

    let desktop_sec = Arc::new(SaebyeokGatewaySecurity::desktop_default());
    let admission = Arc::new(GatewayAdmissionControl::new(1, KvQuantMode::RhtInt8));
    for is_export in [true, false] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let sec_c = Arc::clone(&desktop_sec);
        let adm_c = Arc::clone(&admission);
        let srv = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let ctx = HandoffHttpContext {
                is_loopback_peer: false,
                security: sec_c.as_ref(),
                native_backend: None,
                ipc_ring_path: None,
                workspace_root: None,
                admission: adm_c.as_ref(),
                queue_timeout: Duration::from_secs(1),
            };
            if is_export {
                handle_http_handoff_export(&mut stream, r#"{"path":"s.dhhand"}"#, &ctx).unwrap();
            } else {
                handle_http_handoff_import(&mut stream, r#"{"path":"s.dhhand"}"#, &ctx).unwrap();
            }
        });
        let mut client = TcpStream::connect(addr).unwrap();
        let mut resp = String::new();
        client.read_to_string(&mut resp).unwrap();
        srv.join().unwrap();
        assert!(
            resp.starts_with("HTTP/1.1 403 "),
            "non-loopback must 403: {resp}"
        );
    }

    let trav = send_http_over_v4(
        backend,
        None,
        true,
        desktop_sec,
        "POST",
        "/v1/handoff/export",
        r#"{"path":"../escape.dhhand"}"#,
    );
    assert!(
        trav.starts_with("HTTP/1.1 403 "),
        "traversal must 403: {trav}"
    );
}
