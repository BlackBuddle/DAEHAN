#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unmocked integration tests for DAEHAN v3.6 Agent Fleet Harness (`<= 750 LOC`, `.tmp/` only):
//! 1. Large `SKILL.md` + multi-MCP `tools[]` -> Turn 1 SSE `<tool_call>` (`index == 0`,
//!    `finish_reason == "tool_calls"`) -> Turn 2 `assistant(content: null, tool_calls)` + `tool`
//!    ChatML boundary preservation + Qwen XML parsing + `"daehan_exec"` block + `tool_choice`.
//! 2. Unified single-slot `GatewayAdmissionControl` FIFO queue, `503` timeout, `Drain`, depth>64,
//!    and `CascadeRouter` across `/v1/chat/completions`, `/v1/messages`, and `/v1/responses`.
//! 3. `.tmp/` isolated 5-agent idempotent connectors (`antigravity`, `opencode`, `codex`, `herdr`,
//!    `orca`, `all` excluding `.claude.json`) + `.bak` preservation + `32K` default + MCP version.

use std::fs;
use std::io::{BufReader, Cursor, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread;
use std::time::Duration;

use daehan_contract::{CascadeRouteMode, KvQuantMode};
use daehan_core::{
    format_multiturn_chatml_messages, json_escape_str, parse_json, BackendCapabilities,
    BackendChatRole, BackendError, BackendFinishReason, BackendInferRequest, BackendInferResponse,
    BackendKind, CascadeRouterPolicy, InferenceBackendPort, JsonValue, ModelDescriptor,
    StreamTokenChunk, ToolChoicePolicy,
};
use daehanctl::apps::solace::SolaceBridgeState;
use daehanctl::mcp_server::{run_mcp_stdio_loop, LocalBridgeClient};
use daehanctl::openai_server::{
    handle_http_connection_v36, IpcRingOpenAiBackend, OpenAiServerConfig,
};
use daehanctl::openai_wire::GatewayAdmissionControl;
use daehanctl::providers::CascadeRouter;

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn workspace_tmp_dir(tag: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../.tmp")
        .join(format!("v36_fleet_test_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create .tmp test dir");
    dir
}

struct RecordingHarnessBackend {
    responses: Mutex<Vec<String>>,
    recorded_reqs: Mutex<Vec<BackendInferRequest>>,
    infer_delay: Duration,
}

impl RecordingHarnessBackend {
    fn new(responses: Vec<String>, infer_delay: Duration) -> Self {
        Self {
            responses: Mutex::new(responses),
            recorded_reqs: Mutex::new(Vec::new()),
            infer_delay,
        }
    }

    fn next_reply(&self) -> String {
        let mut q = self.responses.lock().unwrap();
        if q.len() > 1 {
            q.remove(0)
        } else {
            q.first().cloned().unwrap_or_else(|| "ok".to_owned())
        }
    }
}

impl InferenceBackendPort for RecordingHarnessBackend {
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
            supports_ple: true,
            max_context_tokens: 32_768,
        }
    }

    fn infer(&self, req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError> {
        self.recorded_reqs.lock().unwrap().push(req.clone());
        if !self.infer_delay.is_zero() {
            thread::sleep(self.infer_delay);
        }
        let reply = self.next_reply();
        Ok(BackendInferResponse {
            model_id: req.model_id.clone(),
            content: reply,
            tool_calls: Vec::new(),
            finish_reason: BackendFinishReason::Stop,
            prompt_tokens: 64,
            completion_tokens: 16,
            elapsed_ms: 8.0,
            tokens_per_sec: 2000.0,
            first_token_logprobs: Vec::new(),
        })
    }

    fn infer_stream(
        &self,
        req: &BackendInferRequest,
        on_chunk: &mut dyn FnMut(&StreamTokenChunk) -> bool,
    ) -> Result<BackendInferResponse, BackendError> {
        self.recorded_reqs.lock().unwrap().push(req.clone());
        if !self.infer_delay.is_zero() {
            thread::sleep(self.infer_delay);
        }
        let reply = self.next_reply();
        for piece in [reply.as_str()] {
            let _ = on_chunk(&StreamTokenChunk {
                token_id: Some(1),
                text_delta: piece.to_owned(),
                is_final: true,
                finish_reason: Some("stop".to_owned()),
                prompt_tokens: 64,
                completion_tokens: 16,
            });
        }
        Ok(BackendInferResponse {
            model_id: req.model_id.clone(),
            content: reply,
            tool_calls: Vec::new(),
            finish_reason: BackendFinishReason::Stop,
            prompt_tokens: 64,
            completion_tokens: 16,
            elapsed_ms: 8.0,
            tokens_per_sec: 2000.0,
            first_token_logprobs: Vec::new(),
        })
    }

    fn hot_swap_model(&self, model_dir: &str) -> Result<ModelDescriptor, BackendError> {
        let mut desc = self.list_models()?[0].clone();
        desc.id = model_dir.to_owned();
        Ok(desc)
    }

    fn health_check(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

struct LoopbackHarnessServer {
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl LoopbackHarnessServer {
    fn spawn(
        backend: Arc<dyn InferenceBackendPort>,
        admission: Arc<GatewayAdmissionControl>,
        router: Arc<CascadeRouter>,
        queue_timeout: Duration,
    ) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1:0");
        listener.set_nonblocking(true).expect("nonblocking");
        let addr = listener.local_addr().expect("local_addr");
        let shutdown = Arc::new(AtomicBool::new(false));
        let default_model = Arc::new(RwLock::new("qwen4-35b-a3b".to_owned()));
        let req_counter = Arc::new(AtomicU64::new(1));
        let solace = Arc::new(SolaceBridgeState::new(None, None, true));

        let sd = Arc::clone(&shutdown);
        let handle = thread::spawn(move || {
            let mut workers = Vec::new();
            while !sd.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let b = Arc::clone(&backend);
                        let dm = Arc::clone(&default_model);
                        let rc = Arc::clone(&req_counter);
                        let sdf = Arc::clone(&sd);
                        let sl = Arc::clone(&solace);
                        let rt = Arc::clone(&router);
                        let adm = Arc::clone(&admission);
                        workers.push(thread::spawn(move || {
                            let _ = handle_http_connection_v36(
                                stream,
                                b.as_ref(),
                                None,
                                None,
                                None,
                                dm.as_ref(),
                                rc.as_ref(),
                                sdf.as_ref(),
                                sl.as_ref(),
                                rt.as_ref(),
                                adm.as_ref(),
                                queue_timeout,
                            );
                        }));
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
            for w in workers {
                let _ = w.join();
            }
        });

        Self { addr, shutdown, handle: Some(handle) }
    }
}

impl Drop for LoopbackHarnessServer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn post_json(addr: SocketAddr, path: &str, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).expect("connect");
    let _ = s.set_read_timeout(Some(Duration::from_secs(10)));
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).expect("write");
    let mut raw = String::new();
    s.read_to_string(&mut raw).expect("read");
    let (hdr, resp_body) = raw.split_once("\r\n\r\n").expect("split");
    let code = hdr
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .expect("status");
    (code, resp_body.to_owned())
}

fn get_json(addr: SocketAddr, path: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).expect("connect");
    let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
    let req = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    s.write_all(req.as_bytes()).expect("write");
    let mut raw = String::new();
    s.read_to_string(&mut raw).expect("read");
    let (hdr, resp_body) = raw.split_once("\r\n\r\n").expect("split");
    let code = hdr
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .expect("status");
    (code, resp_body.to_owned())
}

#[test]
fn v36_multiturn_skill_catalog_sse_tool_call_xml_policy_and_chatml_preservation() {
    assert_eq!(OpenAiServerConfig::default().max_seq_len, 32_768);

    // Build a large SKILL.md catalog (>12 KiB) + multiple MCP tools[]
    let mut skill_catalog = String::from("# SKILL.md Catalog\n");
    for i in 0..80 {
        skill_catalog.push_str(&format!(
            "## skill-{i:02}\nUse tool `mcp_read_file` or `mcp_search` to inspect module_{i:02}.\n"
        ));
    }

    let backend = Arc::new(RecordingHarnessBackend::new(
        vec![
            // Turn 1: Qwen3.6 XML tool_call emitted over SSE
            "Inspecting Cargo.toml.<tool_call><function=mcp_read_file><parameter=path>Cargo.toml</parameter><parameter=limit>20</parameter></function></tool_call>".to_owned(),
            // Turn 2: final answer after tool_response
            "Workspace version is 0.3.6.".to_owned(),
            // Turn 3: malformed non-JSON/XML <tool_call> with declared tools -> MUST NOT fabricate daehan_exec
            "Checking <tool_call>rm -rf /tmp/fake</tool_call>".to_owned(),
            // Turn 4: tool_choice="none" -> suppress tool_call parsing
            "Literal <tool_call><function=mcp_read_file><parameter=path>a</parameter></function></tool_call>".to_owned(),
            // Turn 5: tool_choice named="mcp_search" rejects "mcp_read_file"
            "<tool_call><function=mcp_read_file><parameter=path>a</parameter></function></tool_call>".to_owned(),
        ],
        Duration::ZERO,
    ));
    let adm = Arc::new(GatewayAdmissionControl::new(1, KvQuantMode::RhtInt8));
    let srv = LoopbackHarnessServer::spawn(
        backend.clone(),
        adm,
        Arc::new(CascadeRouter::local_only()),
        Duration::from_secs(5),
    );

    let tools_json = r#"[
        {"type":"function","function":{"name":"mcp_read_file","description":"Read file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}},
        {"type":"function","function":{"name":"mcp_search","description":"Search code","parameters":{"type":"object","properties":{"query":{"type":"string"}}}}}
    ]"#;

    // 1. Turn 1: SSE streaming Qwen XML tool call
    let turn1_body = format!(
        "{{\"model\":\"qwen4-35b-a3b\",\"stream\":true,\"tools\":{tools_json},\"messages\":[{{\"role\":\"system\",\"content\":{}}},{{\"role\":\"user\",\"content\":\"Read Cargo.toml\"}}]}}",
        json_escape_str(&skill_catalog),
    );
    let (c1, sse1) = post_json(srv.addr, "/v1/chat/completions", &turn1_body);
    assert_eq!(c1, 200, "sse1={sse1}");
    let mut saw_index_0 = false;
    let mut saw_tool_name = false;
    let mut saw_finish_tool_calls = false;
    let mut captured_call_id = String::new();
    let mut captured_args = String::new();
    for line in sse1.lines() {
        let Some(data) = line.strip_prefix("data: ") else { continue };
        if data == "[DONE]" { continue; }
        let v = parse_json(data).expect("valid SSE json");
        let choice = &v.get("choices").unwrap().as_array().unwrap()[0];
        if let Some(tcs) = choice.get("delta").and_then(|d| d.get("tool_calls")).and_then(JsonValue::as_array) {
            assert_eq!(tcs[0].get("index").and_then(JsonValue::as_u64), Some(0));
            saw_index_0 = true;
            if let Some(id) = tcs[0].get("id").and_then(JsonValue::as_str) {
                captured_call_id = id.to_owned();
            }
            let func = tcs[0].get("function").unwrap();
            if let Some(name) = func.get("name").and_then(JsonValue::as_str) {
                assert_eq!(name, "mcp_read_file");
                saw_tool_name = true;
            }
            if let Some(args_piece) = func.get("arguments").and_then(JsonValue::as_str) {
                captured_args.push_str(args_piece);
            }
        }
        if choice.get("finish_reason").and_then(JsonValue::as_str) == Some("tool_calls") {
            saw_finish_tool_calls = true;
        }
    }
    assert!(saw_index_0, "SSE delta.tool_calls[0].index == 0 missing: {sse1}");
    assert!(saw_tool_name, "SSE delta.tool_calls[0].function.name missing: {sse1}");
    assert!(!captured_call_id.is_empty(), "SSE delta.tool_calls[0].id missing: {sse1}");
    assert!(saw_finish_tool_calls, "finish_reason == tool_calls missing: {sse1}");
    assert!(captured_args.contains("\"path\":\"Cargo.toml\""));

    // 2. Turn 2: Reinject assistant(content: null, tool_calls: [...]) + tool(tool_call_id)
    let turn2_body = format!(
        "{{\"model\":\"qwen4-35b-a3b\",\"stream\":false,\"tools\":{tools_json},\"messages\":[\
            {{\"role\":\"system\",\"content\":{}}},\
            {{\"role\":\"user\",\"content\":\"Read Cargo.toml\"}},\
            {{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{{\"id\":{},\"type\":\"function\",\"function\":{{\"name\":\"mcp_read_file\",\"arguments\":{}}}}}]}},\
            {{\"role\":\"tool\",\"tool_call_id\":{},\"content\":\"version = \\\"0.3.6\\\"\"}}]}}",
        json_escape_str(&skill_catalog),
        json_escape_str(&captured_call_id),
        json_escape_str(&captured_args),
        json_escape_str(&captured_call_id),
    );
    let (c2, b2) = post_json(srv.addr, "/v1/chat/completions", &turn2_body);
    assert_eq!(c2, 200, "b2={b2}");
    let req2 = backend.recorded_reqs.lock().unwrap()[1].clone();
    assert_eq!(req2.messages[2].role, BackendChatRole::Assistant);
    assert!(
        req2.messages[2].content.contains("<tool_call>")
            && req2.messages[2].content.contains(&captured_call_id)
            && req2.messages[2].content.contains("mcp_read_file"),
        "assistant.tool_calls must be restored into content even when content is null: {}",
        req2.messages[2].content
    );
    let (_, chatml_body) = format_multiturn_chatml_messages(&req2.messages);
    assert!(chatml_body.contains("<|im_start|>assistant\n<tool_call>"));
    assert!(chatml_body.contains(&format!("<tool_response tool_call_id=\"{captured_call_id}\">")));
    let ipc_backend = IpcRingOpenAiBackend::new(PathBuf::from("unused.ring"), "qwen4-35b-a3b");
    let ipc_payload = ipc_backend.build_large_prompt(&req2, false, Vec::new());
    assert!(!ipc_payload.prompt_utf8.contains("[assistant]:"));
    assert!(!ipc_payload.prompt_utf8.contains("[tool]:"));
    assert!(ipc_payload.prompt_utf8.contains("<tool_call>"));
    assert!(ipc_payload.prompt_utf8.contains("<tool_response"));

    // 3. Turn 3: Malformed <tool_call> with declared tools MUST NOT fabricate "daehan_exec"
    let turn3_body = format!(
        "{{\"model\":\"qwen4-35b-a3b\",\"tools\":{tools_json},\"messages\":[{{\"role\":\"user\",\"content\":\"check\"}}]}}"
    );
    let (c3, b3) = post_json(srv.addr, "/v1/chat/completions", &turn3_body);
    assert_eq!(c3, 200);
    assert!(!b3.contains("daehan_exec"), "fabricated daehan_exec leaked: {b3}");
    assert!(!b3.contains("\"tool_calls\""), "malformed tool call must not emit tool_calls: {b3}");

    // 4. Turn 4: tool_choice="none" suppresses tool parsing
    let turn4_body = format!(
        "{{\"model\":\"qwen4-35b-a3b\",\"tools\":{tools_json},\"tool_choice\":\"none\",\"messages\":[{{\"role\":\"user\",\"content\":\"none\"}}]}}"
    );
    let (c4, b4) = post_json(srv.addr, "/v1/chat/completions", &turn4_body);
    assert_eq!(c4, 200);
    assert!(!b4.contains("\"tool_calls\""), "tool_choice=none leaked tool_calls: {b4}");
    assert_eq!(backend.recorded_reqs.lock().unwrap()[3].tool_choice, ToolChoicePolicy::None);

    // 5. Turn 5: tool_choice named="mcp_search" filters out "mcp_read_file"
    let turn5_body = format!(
        "{{\"model\":\"qwen4-35b-a3b\",\"tools\":{tools_json},\"tool_choice\":{{\"type\":\"function\",\"function\":{{\"name\":\"mcp_search\"}}}},\"messages\":[{{\"role\":\"user\",\"content\":\"named\"}}]}}"
    );
    let (c5, b5) = post_json(srv.addr, "/v1/chat/completions", &turn5_body);
    assert_eq!(c5, 200);
    assert!(!b5.contains("\"tool_calls\""), "named tool_choice failed to filter wrong tool: {b5}");
    assert_eq!(
        backend.recorded_reqs.lock().unwrap()[4].tool_choice,
        ToolChoicePolicy::Named("mcp_search".to_owned())
    );

    // 6. Verify MCP initialize reports env!("CARGO_PKG_VERSION") (not hardcoded 0.3.2)
    let bridge = LocalBridgeClient::from_url("http://127.0.0.1:1").unwrap();
    let init_req = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}\n";
    let mut r = BufReader::new(Cursor::new(init_req.as_bytes()));
    let mut out = Vec::new();
    run_mcp_stdio_loop(&mut r, &mut out, &bridge).expect("mcp init");
    let init_json = parse_json(std::str::from_utf8(&out).unwrap().trim()).unwrap();
    assert_eq!(
        init_json
            .get("result").unwrap().get("serverInfo").unwrap().get("version")
            .and_then(JsonValue::as_str),
        Some(env!("CARGO_PKG_VERSION"))
    );
}

#[test]
fn v36_three_routes_unified_fifo_queue_drain_depth_guard_and_cascade_router() {
    // 1. FIFO queuing across /v1/chat/completions + /v1/responses + /v1/messages + /v1/models/load Drain
    let backend = Arc::new(RecordingHarnessBackend::new(
        vec!["ok".to_owned()],
        Duration::from_millis(180),
    ));
    let adm = Arc::new(GatewayAdmissionControl::new(1, KvQuantMode::RhtInt8));
    let policy = CascadeRouterPolicy {
        default_mode: CascadeRouteMode::LocalOnly,
        ..CascadeRouterPolicy::default()
    };
    let srv = LoopbackHarnessServer::spawn(
        backend.clone(),
        Arc::clone(&adm),
        Arc::new(CascadeRouter::new(policy, None)),
        Duration::from_secs(3),
    );
    let addr = srv.addr;

    let t_chat = thread::spawn(move || {
        post_json(
            addr,
            "/v1/chat/completions",
            r#"{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"slot-1"}]}"#,
        )
    });
    thread::sleep(Duration::from_millis(35));

    // Fire concurrent /v1/responses and /v1/messages while slot is occupied -> enter FIFO queue
    let t_resp = thread::spawn(move || {
        post_json(addr, "/v1/responses", r#"{"model":"qwen4-35b-a3b","input":"slot-2"}"#)
    });
    let t_msg = thread::spawn(move || {
        post_json(
            addr,
            "/v1/messages",
            r#"{"model":"qwen4-35b-a3b","max_tokens":16,"messages":[{"role":"user","content":"slot-3"}]}"#,
        )
    });
    thread::sleep(Duration::from_millis(35));

    let (hc, hb) = get_json(addr, "/v1/health");
    assert_eq!(hc, 200);
    let hv = parse_json(&hb).unwrap();
    assert_eq!(hv.get("free_slots").and_then(JsonValue::as_u64), Some(0));
    assert!(
        hv.get("queued_requests").and_then(JsonValue::as_u64).unwrap_or(0) >= 1,
        "expected queued_requests >= 1 while /v1/responses and /v1/messages wait: {hb}"
    );

    assert_eq!(t_chat.join().unwrap().0, 200);
    assert_eq!(t_resp.join().unwrap().0, 200);
    assert_eq!(t_msg.join().unwrap().0, 200);

    // Verify 503 timeout on /v1/responses when queue_timeout == 0 and slot is busy
    let adm_zero = Arc::new(GatewayAdmissionControl::new(1, KvQuantMode::RhtInt8));
    let srv_zero = LoopbackHarnessServer::spawn(
        backend.clone(),
        Arc::clone(&adm_zero),
        Arc::new(CascadeRouter::local_only()),
        Duration::ZERO,
    );
    let z_addr = srv_zero.addr;
    let t_hold = thread::spawn(move || {
        post_json(
            z_addr,
            "/v1/chat/completions",
            r#"{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"hold"}]}"#,
        )
    });
    thread::sleep(Duration::from_millis(35));
    let (r503, b503) = post_json(z_addr, "/v1/responses", r#"{"model":"qwen4-35b-a3b","input":"busy"}"#);
    assert_eq!(r503, 503, "expected 503 on saturated /v1/responses: {b503}");
    let (m503, bm503) = post_json(
        z_addr,
        "/v1/messages",
        r#"{"model":"qwen4-35b-a3b","max_tokens":16,"messages":[{"role":"user","content":"busy"}]}"#,
    );
    assert_eq!(m503, 503, "expected 503 on saturated /v1/messages: {bm503}");
    // Concurrent /v1/models/load Drain waits cleanly for t_hold and bumps generation_epoch
    let (sw_code, sw_body) = post_json(z_addr, "/v1/models/load", r#"{"model_dir":"qwen4-v2"}"#);
    assert_eq!(sw_code, 200, "swap failed: {sw_body}");
    assert_eq!(t_hold.join().unwrap().0, 200);
    assert_eq!(parse_json(&sw_body).unwrap().get("generation_epoch").and_then(JsonValue::as_u64), Some(2));

    // Deep nesting JSON DoS (depth > 64) rejected with 400 on /v1/messages and /v1/responses
    let deep_msg = format!(
        "{{\"model\":\"qwen4-35b-a3b\",\"max_tokens\":8,\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}],\"metadata\":{}1{}}}",
        "[".repeat(70),
        "]".repeat(70)
    );
    assert_eq!(post_json(addr, "/v1/messages", &deep_msg).0, 400);
    let deep_resp = format!(
        "{{\"model\":\"qwen4-35b-a3b\",\"input\":\"hi\",\"metadata\":{}1{}}}",
        "[".repeat(70),
        "]".repeat(70)
    );
    assert_eq!(post_json(addr, "/v1/responses", &deep_resp).0, 400);

    // CascadeRouter enforces manual-@cli HTTP 403 on /v1/messages and /v1/responses too
    assert_eq!(
        post_json(addr, "/v1/messages", r#"{"model":"sub/claude","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#).0,
        403
    );
    assert_eq!(
        post_json(addr, "/v1/responses", r#"{"model":"sub/codex","input":"hi"}"#).0,
        403
    );
}

#[test]
fn v36_five_agent_connectors_idempotent_in_isolated_tmp_and_excludes_claude_from_all() {
    let root = workspace_tmp_dir("connect_fleet");
    let _guard = TempDirGuard(root.clone());
    let home = root.join("home");
    let ws = root.join("workspace");
    fs::create_dir_all(&home).unwrap();
    fs::create_dir_all(&ws).unwrap();

    // Seed pre-existing user configs to verify 100% preservation + original .bak integrity
    let ag_path = home.join(".gemini/config/mcp_config.json");
    fs::create_dir_all(ag_path.parent().unwrap()).unwrap();
    let orig_ag = "{\"mcpServers\":{\"obsidian\":{\"command\":\"obs\",\"args\":[]}}}\n";
    fs::write(&ag_path, orig_ag).unwrap();

    let oc_path = home.join(".config/opencode/opencode.json");
    fs::create_dir_all(oc_path.parent().unwrap()).unwrap();
    let orig_oc = "{\"plugin\":[\"oh-my-opencode\"],\"instructions\":[\"AGENTS.md\"],\"mcp\":{\"obsidian\":{\"type\":\"local\",\"command\":[\"obs\"],\"enabled\":true}}}\n";
    fs::write(&oc_path, orig_oc).unwrap();

    let bin = env!("CARGO_BIN_EXE_daehanctl");

    // 1. Orca without --workspace MUST fail closed with guidance
    let orca_err = Command::new(bin)
        .args(["connect", "orca", "--home-dir", home.to_str().unwrap()])
        .output()
        .expect("run orca");
    assert!(!orca_err.status.success(), "orca without --workspace must fail closed");

    // 2. Run `connect all --apply --workspace <ws>` TWICE consecutively
    let run_all = || {
        Command::new(bin)
            .args([
                "connect",
                "all",
                "--apply",
                "--workspace",
                ws.to_str().unwrap(),
                "--endpoint",
                "http://127.0.0.1:8080",
                "--model",
                "qwen4-35b-a3b",
                "--daehanctl-bin",
                "/usr/local/bin/daehanctl",
                "--home-dir",
                home.to_str().unwrap(),
            ])
            .output()
            .expect("run connect all")
    };
    let out1 = run_all();
    assert!(out1.status.success(), "stderr: {}", String::from_utf8_lossy(&out1.stderr));
    let stdout1 = String::from_utf8_lossy(&out1.stdout);
    assert!(stdout1.contains("herdr server reload-agent-manifests"));
    assert!(stdout1.contains("herdr integration install opencode"));
    assert!(stdout1.contains("herdr agent start daehan-worker --kind opencode --pane w1:p1"));
    assert!(stdout1.contains("OPENAI_BASE_URL=http://127.0.0.1:8080/v1"));

    // Verify all 5 targets created/merged and `.claude.json` NOT created!
    assert!(!home.join(".claude.json").exists(), "connect all MUST NOT create .claude.json");
    let ag_1 = fs::read_to_string(&ag_path).unwrap();
    let ws_ag_1 = fs::read_to_string(ws.join(".agents/mcp_config.json")).unwrap();
    let oc_1 = fs::read_to_string(&oc_path).unwrap();
    let ws_oc_1 = fs::read_to_string(ws.join("opencode.json")).unwrap();
    let codex_1 = fs::read_to_string(home.join(".codex/config.toml")).unwrap();
    let herdr_1 = fs::read_to_string(home.join(".config/herdr/agent-detection/daehan.toml")).unwrap();

    // Verify OpenCode schema preservation & array command
    let oc_v = parse_json(&oc_1).unwrap();
    assert_eq!(oc_v.get("$schema").and_then(JsonValue::as_str), Some("https://opencode.ai/config.json"));
    assert!(oc_v.get("plugin").is_some());
    assert!(oc_v.get("instructions").is_some());
    assert!(oc_v.get("mcp").unwrap().get("obsidian").is_some());
    assert!(oc_v.get("mcp").unwrap().get("daehan").unwrap().get("command").unwrap().as_array().is_some());
    assert!(herdr_1.contains("daehanctl") && herdr_1.contains("idle") && herdr_1.contains("working") && herdr_1.contains("blocked"));

    // Second apply MUST be 100% idempotent and preserve original .bak untouched
    let out2 = run_all();
    assert!(out2.status.success());
    assert_eq!(fs::read_to_string(&ag_path).unwrap(), ag_1);
    assert_eq!(fs::read_to_string(ws.join(".agents/mcp_config.json")).unwrap(), ws_ag_1);
    assert_eq!(fs::read_to_string(&oc_path).unwrap(), oc_1);
    assert_eq!(fs::read_to_string(ws.join("opencode.json")).unwrap(), ws_oc_1);
    assert_eq!(fs::read_to_string(home.join(".codex/config.toml")).unwrap(), codex_1);
    assert_eq!(fs::read_to_string(home.join(".config/herdr/agent-detection/daehan.toml")).unwrap(), herdr_1);
    assert_eq!(fs::read_to_string(home.join(".gemini/config/mcp_config.json.bak")).unwrap(), orig_ag);
    assert_eq!(fs::read_to_string(home.join(".config/opencode/opencode.json.bak")).unwrap(), orig_oc);
}

#[test]
fn v36_connect_target_safety_ssh_injection_conflicts_and_explicit_claude_bak() {
    use daehanctl::agent_connect::{run_connect, ConnectOptions, ConnectTarget};
    use daehanctl::connect_targets::{merge_codex_toml, merge_opencode_json_config, TOML_BEGIN_MARKER};

    let bad_ssh = ConnectOptions {
        target: ConnectTarget::Codex,
        apply: false,
        workspace_dir: None,
        endpoint: "http://127.0.0.1:8080".to_owned(),
        model: "qwen4-35b-a3b".to_owned(),
        daehanctl_bin: "daehanctl".to_owned(),
        ssh_host: Some("-oProxyCommand=id".to_owned()),
        home_dir: PathBuf::from("unused"),
    };
    assert!(run_connect(&bad_ssh).is_err());

    let ok_opts = ConnectOptions { ssh_host: None, ..bad_ssh };
    assert!(merge_codex_toml(Some("[mcp_servers.daehan]\ncommand = \"x\"\n"), &ok_opts).is_err());
    assert!(merge_codex_toml(
        Some(&format!("{TOML_BEGIN_MARKER}\n[profiles.daehan]\nmodel=\"x\"\n# END DAEHAN MANAGED\nfoo=1\n")),
        &ok_opts
    )
    .is_err());

    let merged_oc = merge_opencode_json_config(Some(r#"{"plugin":["a"]}"#), &ok_opts).unwrap();
    let v = parse_json(&merged_oc).unwrap();
    assert_eq!(
        v.get("provider").unwrap().get("daehan").unwrap().get("models").unwrap()
            .get("qwen4-35b-a3b").unwrap().get("limit").unwrap().get("context")
            .and_then(JsonValue::as_u64),
        Some(32768)
    );

    let work = workspace_tmp_dir("connect_claude_bak");
    let _guard = TempDirGuard(work.clone());
    let claude_path = work.join(".claude.json");
    let orig = "{\"secret\":true}\n";
    fs::write(&claude_path, orig).unwrap();
    let mut opts = ConnectOptions {
        target: ConnectTarget::ClaudeCode,
        apply: true,
        home_dir: work.clone(),
        ..ok_opts
    };
    run_connect(&opts).expect("first claude apply");
    let bak_path = work.join(".claude.json.bak");
    assert_eq!(fs::read_to_string(&bak_path).unwrap(), orig);
    opts.endpoint = "http://127.0.0.1:8088".to_owned();
    run_connect(&opts).expect("second claude apply");
    assert_eq!(fs::read_to_string(&bak_path).unwrap(), orig);
}
