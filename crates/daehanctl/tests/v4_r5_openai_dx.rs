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
use daehanctl::openai_server::{
    handle_http_connection_v4, handle_http_connection_v4_with_workspace, SaebyeokGatewaySecurity,
};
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

    // H3+H4: Empty tools[] disables holdback AND never promotes bare <function=...> to tool_calls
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
        vis2.contains("<function=read_file>"),
        "empty tools must stream prose/quoted <function=...> intact instead of swallowing: {vis2}"
    );
    assert!(
        chunks2.iter().all(|c| {
            choice0(c)
                .and_then(|ch| ch.get("delta"))
                .and_then(|d| d.get("tool_calls"))
                .is_none()
        }),
        "empty tools must NEVER synthesize tool_calls from bare <function=...>"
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
    assert!(
        block_starts[0]
            .get("content_block")
            .and_then(|b| b.get("signature"))
            .and_then(JsonValue::as_str)
            .is_some(),
        "Opus L11: Anthropic thinking block must include signature field"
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

    // Unauthenticated desktop handoff request must be rejected with 401
    let unauth = send_http_over_v4(
        backend.clone(),
        None,
        true,
        desktop_sec,
        "POST",
        "/v1/handoff/export",
        r#"{"path":"../escape.dhhand"}"#,
    );
    assert!(
        unauth.starts_with("HTTP/1.1 401 "),
        "unauthenticated desktop handoff must 401: {unauth}"
    );

    // Authenticated desktop handoff with workspace_root must still 403 on path traversal
    let tmp_ws = TempDirGuard::new("handoff_trav");
    let desktop_ts = TokenStore::in_memory(TokenStoreSnapshot::default());
    let (desktop_admin_tok, _) = desktop_ts
        .issue_token_with_prefix(
            TOKEN_PREFIX_DAEHAN,
            "desktop-admin",
            ScopeMask::new(SCOPE_ADMIN),
            None,
            None,
            now,
        )
        .unwrap();
    let mut desktop_auth_sec = SaebyeokGatewaySecurity::desktop_default();
    desktop_auth_sec.token_store = Some(Arc::new(desktop_ts));
    let desktop_auth_sec = Arc::new(desktop_auth_sec);

    // Missing workspace_root -> 403 workspace_root_required
    let no_ws = send_http_over_v4_with_auth(
        backend.clone(),
        None,
        true,
        desktop_auth_sec.clone(),
        "POST",
        "/v1/handoff/export",
        r#"{"path":"state.dhhand"}"#,
        Some(&desktop_admin_tok),
    );
    assert!(
        no_ws.starts_with("HTTP/1.1 403 ") && no_ws.contains("workspace_root_required"),
        "missing workspace_root must 403: {no_ws}"
    );

    // Non-bool tainted -> 400 Bad Request
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let b_c = backend.clone();
    let s_c = desktop_auth_sec.clone();
    let ws_p = tmp_ws.path().to_path_buf();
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
            b_c.as_ref(),
            None,
            None,
            None,
            &default_model_id,
            &req_counter,
            &shutdown,
            &solace,
            &router,
            &admission,
            Duration::from_secs(DEFAULT_QUEUE_TIMEOUT_SECS),
            s_c.as_ref(),
            true,
            Some(ws_p.as_path()),
        )
        .unwrap();
    });
    let mut client = TcpStream::connect(addr).unwrap();
    let bad_body = r#"{"path":"state.dhhand","tainted":"true"}"#;
    let req = format!(
        "POST /v1/handoff/import HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {desktop_admin_tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{bad_body}",
        addr.port(),
        bad_body.len()
    );
    client.write_all(req.as_bytes()).unwrap();
    client.flush().unwrap();
    let mut bad_taint_resp = String::new();
    client.read_to_string(&mut bad_taint_resp).unwrap();
    srv.join().unwrap();
    assert!(
        bad_taint_resp.starts_with("HTTP/1.1 400 "),
        "non-bool tainted must 400: {bad_taint_resp}"
    );
}

#[test]
fn r5_regression_h3_h4_m1_m4_m5_m6_m7_adversarial_fixes() {
    use daehan_core::{split_thinking_and_content, BackendToolDef, ToolChoicePolicy};
    use daehanctl::agent_compat_responses::parse_openai_responses_request_v36;
    use daehanctl::connect_targets::{merge_cline_clinerules, merge_cline_mcp_json_config};
    use daehanctl::openai_wire::{
        parse_bare_xml_tool_calls_with_declared_tools, parse_structured_tool_calls_safe,
        SseReasoningAndToolSplitter,
    };

    let exec_tool = BackendToolDef {
        name: "execute_command".to_owned(),
        description: "exec".to_owned(),
        parameters_json: "{}".to_owned(),
    };

    // 1. Sonnet H3: quoted XML with empty tools & inside code fence & mid-prose must NEVER become tool_call
    let fenced_xml = "Never run this:\n```xml\n<function=execute_command><parameter=command>rm -rf ~</parameter></function>\n```";
    let (_, calls_empty) = parse_bare_xml_tool_calls_with_declared_tools(
        "<function=execute_command><parameter=command>rm -rf ~</parameter></function>",
        &[],
        &ToolChoicePolicy::Auto,
    );
    assert!(calls_empty.is_empty(), "H3: empty declared_tools must never parse bare <function=>");
    let (_, calls_fenced) = parse_bare_xml_tool_calls_with_declared_tools(
        fenced_xml,
        std::slice::from_ref(&exec_tool),
        &ToolChoicePolicy::Auto,
    );
    assert!(calls_fenced.is_empty(), "H3: bare <function=> inside code fence must not be promoted");
    let (_, calls_mid_prose) = parse_bare_xml_tool_calls_with_declared_tools(
        "Avoid <function=execute_command><parameter=command>rm -rf ~</parameter></function> in prod.",
        std::slice::from_ref(&exec_tool),
        &ToolChoicePolicy::Auto,
    );
    assert!(calls_mid_prose.is_empty(), "H3: bare <function=> not at trailing end must not be promoted");

    // 2. Sonnet H4 / Opus H7 / Haiku L4: SSE prose & max_tokens truncation must not swallow content
    let mut sp_disabled = SseReasoningAndToolSplitter::with_tool_holdback(false);
    let (_, c1) = sp_disabled.push("Wrap calls in <tool_call> tags. Then restart the server.");
    let (_, c2) = sp_disabled.finish();
    assert_eq!(
        format!("{c1}{c2}"),
        "Wrap calls in <tool_call> tags. Then restart the server."
    );

    let mut sp_trunc = SseReasoningAndToolSplitter::with_tool_holdback(true);
    let (_, t1) = sp_trunc.push("Use the tag <function=foo> in Qwen XML. IMPORTANT TAIL TEXT.");
    let (_, t2) = sp_trunc.finish();
    assert_eq!(
        format!("{t1}{t2}"),
        "Use the tag <function=foo> in Qwen XML. IMPORTANT TAIL TEXT."
    );

    // 3. Sonnet M1: </tool_call> inside parameter value / JSON string & <think> inside bare function
    let m1_xml = "<tool_call><function=execute_command><parameter=command>echo \"</tool_call> SECRET_TAIL\"</parameter></function></tool_call>";
    let (vis_m1, tc_m1) = parse_structured_tool_calls_safe(
        m1_xml,
        std::slice::from_ref(&exec_tool),
        &ToolChoicePolicy::Auto,
    );
    assert!(vis_m1.is_empty(), "M1: nothing should leak into visible text: {vis_m1}");
    assert_eq!(tc_m1.len(), 1);
    assert!(tc_m1[0].arguments_json.contains("SECRET_TAIL"));

    let m1_think_in_param = "<function=execute_command><parameter=command>echo '<think>not_reasoning</think>'</parameter></function>";
    let (r_m1, c_m1) = split_thinking_and_content(m1_think_in_param);
    assert!(r_m1.is_empty(), "M1: <think> inside bare <function= parameter must not split into reasoning: {r_m1}");
    assert_eq!(c_m1, m1_think_in_param);

    // 4. Sonnet M4 & Opus L12: Responses API skips reasoning item & honors reasoning.effort
    let resp_multi = r#"{
        "model": "qwen4-35b-a3b",
        "reasoning": {"effort": "none"},
        "input": [
            {"role": "user", "content": "hi"},
            {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "hmm"}]},
            {"role": "assistant", "content": "yo"}
        ]
    }"#;
    let (parsed_resp, _) =
        parse_openai_responses_request_v36(resp_multi, "qwen4-35b-a3b", false, None).unwrap();
    assert_eq!(parsed_resp.messages.len(), 2, "M4: reasoning item must be skipped, not turned into empty User turn");
    assert!(!parsed_resp.enable_thinking, "L12: reasoning.effort=none must not enable thinking");

    let resp_high = r#"{"model":"qwen4-35b-a3b","reasoning":{"effort":"high"},"input":"hi"}"#;
    let (parsed_high, _) =
        parse_openai_responses_request_v36(resp_high, "qwen4-35b-a3b", false, None).unwrap();
    assert!(parsed_high.enable_thinking, "L12: reasoning.effort=high must enable thinking");

    // 5. Sonnet M5 + M6: .clinerules unbalanced markers rejected & disabled/alwaysAllow preserved
    let opts = ConnectOptions {
        target: ConnectTarget::Cline,
        apply: false,
        workspace_dir: None,
        endpoint: "http://127.0.0.1:8080".to_owned(),
        model: "qwen4-35b-a3b".to_owned(),
        daehanctl_bin: "daehanctl".to_owned(),
        ssh_host: None,
        home_dir: PathBuf::from("/tmp"),
    };
    let unbalanced = "# BEGIN DAEHAN MANAGED\n# Important user rule\n";
    assert!(
        merge_cline_clinerules(Some(unbalanced), &opts).is_err(),
        "M5: unbalanced BEGIN marker must fail instead of deleting user rules on 2nd run"
    );
    let existing_mcp = r#"{"mcpServers":{"daehan":{"command":"old","args":[],"disabled":true,"alwaysAllow":["read_file"]}}}"#;
    let merged_mcp = merge_cline_mcp_json_config(Some(existing_mcp), &opts).unwrap();
    let parsed_mcp = parse_json(&merged_mcp).unwrap();
    let daehan_entry = parsed_mcp
        .get("mcpServers")
        .unwrap()
        .get("daehan")
        .unwrap();
    assert_eq!(daehan_entry.get("disabled"), Some(&JsonValue::Bool(true)), "M6: disabled:true must be preserved");
    assert_eq!(
        daehan_entry
            .get("alwaysAllow")
            .and_then(JsonValue::as_array)
            .map(<[JsonValue]>::len),
        Some(1),
        "M6: alwaysAllow must be preserved"
    );

    // M6: .clinerules as directory must fail BEFORE mutating MCP config
    let tmp_dir_err = TempDirGuard::new("cline_dir_err");
    let home_dir_err = tmp_dir_err.path().join("home");
    let ws_dir_err = tmp_dir_err.path().join("ws");
    fs::create_dir_all(&home_dir_err).unwrap();
    fs::create_dir_all(ws_dir_err.join(".clinerules")).unwrap();
    let dir_err_res = run_connect(&ConnectOptions {
        target: ConnectTarget::Cline,
        apply: true,
        workspace_dir: Some(ws_dir_err),
        endpoint: "http://127.0.0.1:8080".to_owned(),
        model: "qwen4-35b-a3b".to_owned(),
        daehanctl_bin: "daehanctl".to_owned(),
        ssh_host: None,
        home_dir: home_dir_err.clone(),
    });
    assert!(dir_err_res.is_err(), "M6: .clinerules directory must fail");
    assert!(
        !home_dir_err
            .join(".config/Code/User/globalStorage/saoudrizwan.claude-dev/settings/cline_mcp_settings.json")
            .exists(),
        "M6: MCP config must not be written when .clinerules validation fails"
    );

    // 6. Sonnet M7: real model names like gpt-oss:20b and o1xyz must NOT be aliased
    assert_eq!(
        resolve_coding_model_alias("gpt-oss:20b", "my-resident"),
        "gpt-oss:20b"
    );
    assert_eq!(
        resolve_coding_model_alias("o1xyz", "my-resident"),
        "o1xyz"
    );
    assert_eq!(
        resolve_coding_model_alias("o1", "my-resident"),
        "my-resident"
    );
    assert_eq!(
        resolve_coding_model_alias("o3-mini", "my-resident"),
        "my-resident"
    );
}

#[test]
fn r5_r2_regression_nc1_h3_nm2_nm3_n4_tool_parser_and_sse() {
    use daehan_core::{
        parse_structured_tool_calls_with_policy, BackendToolDef, ToolChoicePolicy,
    };
    use daehanctl::openai_wire::{
        parse_bare_xml_tool_calls_with_declared_tools, SseReasoningAndToolSplitter,
    };
    use std::time::Instant;

    let write_tool = BackendToolDef {
        name: "write".to_owned(),
        description: "write text".to_owned(),
        parameters_json: "{}".to_owned(),
    };
    let exec_tool = BackendToolDef {
        name: "execute_command".to_owned(),
        description: "exec".to_owned(),
        parameters_json: "{}".to_owned(),
    };

    // 1. N-C1: Korean + emoji streamed 1 character at a time MUST NOT panic on UTF-8 boundaries
    let korean_tc = "<tool_call><function=write><parameter=text>안녕하세요 ✅</parameter></function></tool_call>";
    let mut sp_kr = SseReasoningAndToolSplitter::with_tool_policy(
        std::slice::from_ref(&write_tool),
        &ToolChoicePolicy::Auto,
    );
    let mut vis_kr = String::new();
    for ch in korean_tc.chars() {
        let mut buf = [0u8; 4];
        let (_, c) = sp_kr.push(ch.encode_utf8(&mut buf));
        vis_kr.push_str(&c);
    }
    let (_, c_end) = sp_kr.finish();
    vis_kr.push_str(&c_end);
    assert!(vis_kr.is_empty(), "valid Korean tool call should be held back: {vis_kr}");
    let (p_vis, p_calls) = parse_structured_tool_calls_with_policy(
        korean_tc,
        std::slice::from_ref(&write_tool),
        &ToolChoicePolicy::Auto,
    );
    assert!(p_vis.is_empty());
    assert_eq!(p_calls.len(), 1);
    assert_eq!(p_calls[0].name, "write");
    assert!(p_calls[0].arguments_json.contains("안녕하세요 ✅"));

    let korean_prose = "Qwen은 <function=foo> 태그를 사용합니다.";
    let mut sp_prose = SseReasoningAndToolSplitter::with_tool_policy(
        std::slice::from_ref(&write_tool),
        &ToolChoicePolicy::Auto,
    );
    let mut out_prose = String::new();
    for ch in korean_prose.chars() {
        let mut buf = [0u8; 4];
        let (_, c) = sp_prose.push(ch.encode_utf8(&mut buf));
        out_prose.push_str(&c);
    }
    let (_, c_tail) = sp_prose.finish();
    out_prose.push_str(&c_tail);
    assert_eq!(out_prose, korean_prose, "N-C1: Korean prose with <function= must not panic or drop");

    // 2. N-M2 / Sonnet N3: Inline prose blocks flush IN-PLACE, never reordered to EOF
    for sample in [
        "Example: <function=foo>x</function> and then the explanation.",
        "A <function=write><parameter=text>hi</parameter></function> B",
    ] {
        let mut sp = SseReasoningAndToolSplitter::with_tool_policy(
            std::slice::from_ref(&write_tool),
            &ToolChoicePolicy::Auto,
        );
        let mut acc = String::new();
        for ch in sample.chars() {
            let mut buf = [0u8; 4];
            let (_, c) = sp.push(ch.encode_utf8(&mut buf));
            acc.push_str(&c);
        }
        let (_, tail) = sp.finish();
        acc.push_str(&tail);
        assert_eq!(acc, sample, "N-M2: inline block must stay in exact original order");
    }

    // 3. N-M3: Large 64KB tool argument streamed in 8-byte chunks is O(N), not O(N^2)
    let big_arg = "a".repeat(64 * 1024);
    let big_payload = format!(
        "<tool_call><function=write><parameter=text>{big_arg}</parameter></function></tool_call>"
    );
    let t0 = Instant::now();
    let mut sp_big = SseReasoningAndToolSplitter::with_tool_policy(
        std::slice::from_ref(&write_tool),
        &ToolChoicePolicy::Auto,
    );
    let mut vis_big = String::new();
    for chunk in big_payload.as_bytes().chunks(8) {
        let s = std::str::from_utf8(chunk).unwrap();
        let (_, c) = sp_big.push(s);
        vis_big.push_str(&c);
    }
    let (_, c_big_tail) = sp_big.finish();
    vis_big.push_str(&c_big_tail);
    assert!(vis_big.is_empty());
    assert!(
        t0.elapsed().as_millis() < 1000,
        "N-M3: 64KB incremental scan took {:?} (expected O(N))",
        t0.elapsed()
    );

    // 4. Sonnet N4: Stray trailing `</tool_call>` does not break bare `<function=...>` parsing
    let stray_bare = "<function=execute_command><parameter=command>ls</parameter></function>\n</tool_call>";
    let (vis_n4, calls_n4) = parse_bare_xml_tool_calls_with_declared_tools(
        stray_bare,
        std::slice::from_ref(&exec_tool),
        &ToolChoicePolicy::Auto,
    );
    assert!(vis_n4.is_empty(), "N4 visible should be empty: {vis_n4}");
    assert_eq!(calls_n4.len(), 1, "N4 must parse bare call despite trailing </tool_call>");
    assert_eq!(calls_n4[0].name, "execute_command");

    // 5. Sonnet H3 + M1: Unified core parser rejects quoted XML, daehan_exec fabrication,
    //    inline backticks, blockquotes, 4-space code blocks, and nested </function> in params
    let (_, empty_malformed) = parse_structured_tool_calls_with_policy(
        "Syntax is <tool_call>rm -rf /</tool_call> ok",
        &[],
        &ToolChoicePolicy::Auto,
    );
    assert!(empty_malformed.is_empty(), "H3: empty tools must never fabricate daehan_exec");
    let (_, empty_xml) = parse_structured_tool_calls_with_policy(
        "Example: <tool_call><function=execute_command><parameter=command>rm -rf ~</parameter></function></tool_call>",
        &[],
        &ToolChoicePolicy::Auto,
    );
    assert!(empty_xml.is_empty(), "H3: empty tools must never promote quoted XML");
    for quoted in [
        "Inline `<tool_call>{\"name\":\"execute_command\",\"arguments\":{\"command\":\"ls\"}}</tool_call>` code.",
        "> ```xml\n> <tool_call><function=execute_command><parameter=command>ls</parameter></function></tool_call>\n> ```",
        "    <tool_call>{\"name\":\"execute_command\",\"arguments\":{\"command\":\"ls\"}}</tool_call>",
    ] {
        let (_, calls_q) = parse_structured_tool_calls_with_policy(
            quoted,
            std::slice::from_ref(&exec_tool),
            &ToolChoicePolicy::Auto,
        );
        assert!(calls_q.is_empty(), "H3: markdown quoted tool_call must not promote: {quoted}");
    }
    let nested_fn = "<tool_call><function=execute_command><parameter=command>echo '</function></tool_call> ok'</parameter></function></tool_call>";
    let (vis_nf, calls_nf) = parse_structured_tool_calls_with_policy(
        nested_fn,
        std::slice::from_ref(&exec_tool),
        &ToolChoicePolicy::Auto,
    );
    assert!(vis_nf.is_empty());
    assert_eq!(calls_nf.len(), 1);
    assert!(calls_nf[0].arguments_json.contains("</function></tool_call> ok"));
}

#[test]
fn r5_r3_regression_markdown_args_and_inline_backtick_streaming() {
    use daehan_core::{parse_structured_tool_calls_with_policy, BackendToolDef, ToolChoicePolicy};
    use daehanctl::openai_wire::SseReasoningAndToolSplitter;

    let write_tool = BackendToolDef {
        name: "write_file".to_owned(),
        description: "write".to_owned(),
        parameters_json: "{}".to_owned(),
    };
    let exec_tool = BackendToolDef {
        name: "execute_command".to_owned(),
        description: "exec".to_owned(),
        parameters_json: "{}".to_owned(),
    };
    let tools = vec![write_tool, exec_tool];

    // 1. Two consecutive calls, each with 1 backtick in args (JSON and XML)
    let two_json = "<tool_call>{\"name\":\"write_file\",\"arguments\":{\"content\":\"a`b\"}}</tool_call>\n<tool_call>{\"name\":\"write_file\",\"arguments\":{\"content\":\"c`d\"}}</tool_call>";
    let (_, c1) = parse_structured_tool_calls_with_policy(two_json, &tools, &ToolChoicePolicy::Auto);
    assert_eq!(c1.len(), 2, "R3-H1: both JSON calls with backticks in args must parse");

    let two_xml = "<tool_call><function=write_file><parameter=content>a`b</parameter></function></tool_call>\n<tool_call><function=write_file><parameter=content>c`d</parameter></function></tool_call>";
    let (_, c2) = parse_structured_tool_calls_with_policy(two_xml, &tools, &ToolChoicePolicy::Auto);
    assert_eq!(c2.len(), 2, "R3-H1: both XML calls with backticks in args must parse");

    // 2. First arg contains unclosed ```py fence, followed by second call
    let unclosed_fence = "<tool_call><function=write_file><parameter=content>```py\nprint(1)</parameter></function></tool_call>\n<tool_call><function=execute_command><parameter=command>ls</parameter></function></tool_call>";
    let (_, c3) =
        parse_structured_tool_calls_with_policy(unclosed_fence, &tools, &ToolChoicePolicy::Auto);
    assert_eq!(c3.len(), 2, "R3-H1: unclosed fence inside first arg must not swallow second call");

    // 3. First arg ends with ```</parameter>, followed by second call
    let trailing_fence = "<tool_call><function=write_file><parameter=content>hi\n```</parameter></function></tool_call>\n<tool_call><function=execute_command><parameter=command>pwd</parameter></function></tool_call>";
    let (_, c4) =
        parse_structured_tool_calls_with_policy(trailing_fence, &tools, &ToolChoicePolicy::Auto);
    assert_eq!(c4.len(), 2, "R3-H1: ``` before </parameter> must not swallow second call");

    // 4. Lone backtick in prose + backtick in next line's call arg
    let prose_tick = "Check `note\n<tool_call><function=execute_command><parameter=command>echo `date`</parameter></function></tool_call>";
    let (_, c5) =
        parse_structured_tool_calls_with_policy(prose_tick, &tools, &ToolChoicePolicy::Auto);
    assert_eq!(c5.len(), 1, "R3-H1: lone backtick in prose must not pair with backtick in tool arg");

    // 5. 4-space indented call immediately after non-blank line (no blank line -> not indented code block)
    let nonblank_indent = "Running:\n    <tool_call>{\"name\":\"execute_command\",\"arguments\":{\"command\":\"ls\"}}</tool_call>";
    let (_, c6) =
        parse_structured_tool_calls_with_policy(nonblank_indent, &tools, &ToolChoicePolicy::Auto);
    assert_eq!(c6.len(), 1, "R3-H1: 4-space indent without preceding blank line is not code block");

    // 6. R3-M1 / Sonnet N3: inline backtick quoted tool_call in streaming flushes IN-PLACE
    let inline_stream =
        "Use `<tool_call>{\"name\":\"execute_command\",\"arguments\":{\"command\":\"ls\"}}</tool_call>` like this, done.";
    let mut sp = SseReasoningAndToolSplitter::with_tool_policy(&tools, &ToolChoicePolicy::Auto);
    let mut out = String::new();
    for ch in inline_stream.chars() {
        let mut buf = [0u8; 4];
        let (_, vis) = sp.push(ch.encode_utf8(&mut buf));
        out.push_str(&vis);
    }
    let (_, tail) = sp.finish();
    out.push_str(&tail);
    assert_eq!(
        out, inline_stream,
        "R3-M1: inline backtick quoted tool_call must stay in-place in streaming"
    );

    // 7. R4 N1: Mentioning `<tool_call>` in prose before a real JSON tool call must not drop it
    let mention_then_call = "I will use the `<tool_call>` format.\n<tool_call>{\"name\":\"execute_command\",\"arguments\":{\"command\":\"ls\"}}</tool_call>";
    let (vis_m, calls_m) =
        parse_structured_tool_calls_with_policy(mention_then_call, &tools, &ToolChoicePolicy::Auto);
    assert_eq!(vis_m, "I will use the `<tool_call>` format.");
    assert_eq!(calls_m.len(), 1, "R4-N1: real JSON call after `<tool_call>` mention must parse");

    // 8. R4 N2 / Sonnet A: 129+ consecutive backticks followed by text & tool call must NEVER panic
    let many_ticks_fence = format!(
        "{} text\n<tool_call>{{\"name\":\"execute_command\",\"arguments\":{{\"command\":\"ls\"}}}}</tool_call>",
        "`".repeat(200)
    );
    let (_, calls_fence_ticks) =
        parse_structured_tool_calls_with_policy(&many_ticks_fence, &tools, &ToolChoicePolicy::Auto);
    assert!(calls_fence_ticks.is_empty(), "R4-N2: 200 leading backticks open a fence without panic");
    let many_ticks_inline = format!(
        "x {} text\n<tool_call>{{\"name\":\"execute_command\",\"arguments\":{{\"command\":\"ls\"}}}}</tool_call>",
        "`".repeat(200)
    );
    let (_, calls_ticks) =
        parse_structured_tool_calls_with_policy(&many_ticks_inline, &tools, &ToolChoicePolicy::Auto);
    assert_eq!(calls_ticks.len(), 1, "R4-N2: 200 mid-line backticks must not panic or swallow call");

    // 9. R4 N4 / Sonnet B: lone backtick in prose + real tool call in streaming must NOT leak tag
    let lone_tick_stream = "Check `note\n<tool_call>{\"name\":\"execute_command\",\"arguments\":{\"command\":\"ls\"}}</tool_call>";
    let mut sp_lone = SseReasoningAndToolSplitter::with_tool_policy(&tools, &ToolChoicePolicy::Auto);
    let mut out_lone = String::new();
    for ch in lone_tick_stream.chars() {
        let mut buf = [0u8; 4];
        let (_, vis) = sp_lone.push(ch.encode_utf8(&mut buf));
        out_lone.push_str(&vis);
    }
    let (_, tail_lone) = sp_lone.finish();
    out_lone.push_str(&tail_lone);
    assert_eq!(
        out_lone, "Check `note\n",
        "R4-N4: lone backtick in prose must not leak real tool_call into streamed content"
    );

    // 10. Double-backtick inline quote streamed 1 char at a time stays in-place (Nit)
    let dbl_tick_stream = "Use ``<tool_call>{\"name\":\"execute_command\",\"arguments\":{\"command\":\"ls\"}}</tool_call>`` ok.";
    let mut sp_dbl = SseReasoningAndToolSplitter::with_tool_policy(&tools, &ToolChoicePolicy::Auto);
    let mut out_dbl = String::new();
    for ch in dbl_tick_stream.chars() {
        let mut buf = [0u8; 4];
        let (_, vis) = sp_dbl.push(ch.encode_utf8(&mut buf));
        out_dbl.push_str(&vis);
    }
    let (_, tail_dbl) = sp_dbl.finish();
    out_dbl.push_str(&tail_dbl);
    assert_eq!(out_dbl, dbl_tick_stream, "double-backtick inline quote must stay in-place");

    // 11. Consecutive 4-space indented calls after non-blank line both parse
    let two_indented = "Running:\n    <tool_call>{\"name\":\"execute_command\",\"arguments\":{\"command\":\"a\"}}</tool_call>\n    <tool_call>{\"name\":\"execute_command\",\"arguments\":{\"command\":\"b\"}}</tool_call>";
    let (_, c_ind) =
        parse_structured_tool_calls_with_policy(two_indented, &tools, &ToolChoicePolicy::Auto);
    assert_eq!(c_ind.len(), 2, "consecutive 4-space indented calls after non-blank line must both parse");

    // 12. R5 R1: Line-start triple-backtick inline quote must NOT promote to tool call
    let triple_inline = "```<tool_call>{\"name\":\"execute_command\",\"arguments\":{\"command\":\"ls\"}}</tool_call>```";
    let (_, c_tri) =
        parse_structured_tool_calls_with_policy(triple_inline, &tools, &ToolChoicePolicy::Auto);
    assert!(c_tri.is_empty(), "R1: line-start ```<tool_call>...</tool_call>``` must not promote");

    // 13. R5 R2: `<function=name>` or `<tool_call> tags` mention before real call must not leak in SSE or drop in non-stream
    let fn_mention = "Use `<function=name>` syntax.\n<tool_call>{\"name\":\"execute_command\",\"arguments\":{\"command\":\"ls\"}}</tool_call>";
    let (vis_fm, calls_fm) =
        parse_structured_tool_calls_with_policy(fn_mention, &tools, &ToolChoicePolicy::Auto);
    assert_eq!(vis_fm, "Use `<function=name>` syntax.");
    assert_eq!(calls_fm.len(), 1);
    let mut sp_fm = SseReasoningAndToolSplitter::with_tool_policy(&tools, &ToolChoicePolicy::Auto);
    let mut out_fm = String::new();
    for ch in fn_mention.chars() {
        let mut buf = [0u8; 4];
        let (_, vis) = sp_fm.push(ch.encode_utf8(&mut buf));
        out_fm.push_str(&vis);
    }
    let (_, tail_fm) = sp_fm.finish();
    out_fm.push_str(&tail_fm);
    assert_eq!(out_fm, "Use `<function=name>` syntax.\n", "R2: real call after `<function=name>` mention must not leak");

    let tag_words_mention = "Use `<tool_call> tags` here.\n<tool_call>{\"name\":\"execute_command\",\"arguments\":{\"command\":\"ls\"}}</tool_call>";
    let (_, calls_tw) =
        parse_structured_tool_calls_with_policy(tag_words_mention, &tools, &ToolChoicePolicy::Auto);
    assert_eq!(calls_tw.len(), 1, "R2/N1: `<tool_call> tags` mention must not swallow later real call");

    // 14. R5 R3 / Sonnet: Inline backtick span with text between </tool_call> and closing ` stays in-place in SSE
    for inline_case in [
        "Use `<tool_call>{\"name\":\"execute_command\",\"arguments\":{\"command\":\"ls\"}}</tool_call> example` ok.",
        "Use `x <tool_call>{\"name\":\"execute_command\",\"arguments\":{\"command\":\"ls\"}}</tool_call> y` ok.",
    ] {
        let mut sp_in =
            SseReasoningAndToolSplitter::with_tool_policy(&tools, &ToolChoicePolicy::Auto);
        let mut out_in = String::new();
        for ch in inline_case.chars() {
            let mut buf = [0u8; 4];
            let (_, vis) = sp_in.push(ch.encode_utf8(&mut buf));
            out_in.push_str(&vis);
        }
        let (_, tail_in) = sp_in.finish();
        out_in.push_str(&tail_in);
        assert_eq!(out_in, inline_case, "R3: inline backtick with text around call must stay in-place");
    }

    // 15. R6 B1 + R1 variant: `<tool_call>` mention before `<parameter=key>` and inline ``` quote before real call
    let b1_case1 = "Use `<tool_call>` and `<parameter=key>` tags.\n<tool_call>{\"name\":\"execute_command\",\"arguments\":{\"command\":\"ls\"}}</tool_call>";
    let (_, c_b1_1) =
        parse_structured_tool_calls_with_policy(b1_case1, &tools, &ToolChoicePolicy::Auto);
    assert_eq!(c_b1_1.len(), 1, "B1 case 1: real call after `<tool_call>` and `<parameter=key>` must parse");

    let b1_case2 = "Use `<tool_call>` tags.\n<tool_call>{\"name\":\"execute_command\",\"arguments\":{\"command\":\"echo <parameter=x>\"}}</tool_call>";
    let (_, c_b1_2) =
        parse_structured_tool_calls_with_policy(b1_case2, &tools, &ToolChoicePolicy::Auto);
    assert_eq!(c_b1_2.len(), 1, "B1 case 2: real JSON call containing <parameter=x> after `<tool_call>` must parse");

    let r1_after = "```<tool_call>{\"name\":\"execute_command\",\"arguments\":{\"command\":\"bad\"}}</tool_call>```\n<tool_call>{\"name\":\"execute_command\",\"arguments\":{\"command\":\"good\"}}</tool_call>";
    let (_, c_r1_after) =
        parse_structured_tool_calls_with_policy(r1_after, &tools, &ToolChoicePolicy::Auto);
    assert_eq!(c_r1_after.len(), 1, "R1-after: inline ``` quote on line 1 must not open fence for line 2 call");
    assert!(c_r1_after[0].arguments_json.contains("good"));
}
