#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unmocked loopback TCP (`127.0.0.1:0`) integration tests for DAEHAN v3.5 Track 4:
//! - Lenient SDK parsing, `developer` role -> system, content-part arrays
//! - Fail-Closed `unsupported_modality` (`400`), deep JSON nesting DoS (`> 64`), and `> 4 MiB` (`413`)
//! - `<think>...</think>` + `<tool_call>...</tool_call>` SSE split & non-streaming split
//! - 4-field `usage` (`cached_tokens`, `reasoning_tokens`) + `timings` + canonical string `error.code`
//! - Non-blocking `/v1/health` capacity snapshot, `--queue-timeout` saturation & disconnect reclaim
//! - Concurrent `/v1/models/load` / `/v1/models/unload` graceful `Drain` + `generation_epoch` bump

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::{Duration, Instant};

use daehan_contract::{KvQuantMode, OpenAiErrorCode};
use daehan_core::{
    parse_json, BackendCapabilities, BackendChatRole, BackendError,
    BackendFinishReason, BackendInferRequest, BackendInferResponse, BackendKind,
    InferenceBackendPort, JsonValue, ModelDescriptor, StreamTokenChunk,
};
use daehanctl::openai_server::handle_http_connection_v35;
use daehanctl::openai_wire::{
    GatewayAdmissionControl, DEFAULT_QUEUE_TIMEOUT_SECS, MAX_OPENAI_BODY_BYTES,
};
use daehanctl::providers::CascadeRouter;
use daehanctl::solace_bridge::SolaceBridgeState;

struct WireTestBackend {
    active_calls: AtomicUsize,
    swap_delay: Duration,
    infer_delay: Duration,
    swap_count: AtomicU64,
    last_system: RwLock<String>,
    chunks: Vec<String>,
}

impl WireTestBackend {
    fn new(chunks: Vec<String>, infer_delay: Duration, swap_delay: Duration) -> Self {
        Self {
            active_calls: AtomicUsize::new(0),
            swap_delay,
            infer_delay,
            swap_count: AtomicU64::new(0),
            last_system: RwLock::new(String::new()),
            chunks,
        }
    }
}

impl InferenceBackendPort for WireTestBackend {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::NativeDaehan
    }

    fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError> {
        Ok(vec![ModelDescriptor {
            id: "wire-test".to_owned(),
            display_name: "Wire Test".to_owned(),
            backend: BackendKind::NativeDaehan,
            arch_spec: None,
            capabilities: BackendCapabilities {
                supports_streaming: true,
                supports_tools: true,
                supports_vision: false,
                supports_speculative: true,
                supports_ple: false,
                max_context_tokens: 4096,
            },
            quantization_label: "rht_int8".to_owned(),
        }])
    }

    fn capabilities(&self) -> BackendCapabilities {
        self.list_models().unwrap()[0].capabilities
    }

    fn infer(&self, req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError> {
        self.active_calls.fetch_add(1, Ordering::AcqRel);
        if let Some(sys) = req.messages.iter().find(|m| m.role == BackendChatRole::System) {
            if let Ok(mut g) = self.last_system.write() {
                *g = sys.content.clone();
            }
        }
        if !self.infer_delay.is_zero() {
            thread::sleep(self.infer_delay);
        }
        let content = self.chunks.join("");
        self.active_calls.fetch_sub(1, Ordering::AcqRel);
        Ok(BackendInferResponse {
            model_id: req.model_id.clone(),
            content,
            tool_calls: vec![],
            finish_reason: BackendFinishReason::Stop,
            prompt_tokens: 16,
            completion_tokens: 12,
            elapsed_ms: 10.0,
            tokens_per_sec: 120.0,
            first_token_logprobs: Vec::new(),
        })
    }

    fn infer_stream(
        &self,
        req: &BackendInferRequest,
        on_chunk: &mut dyn FnMut(&StreamTokenChunk) -> bool,
    ) -> Result<BackendInferResponse, BackendError> {
        self.active_calls.fetch_add(1, Ordering::AcqRel);
        let mut full = String::new();
        for (idx, piece) in self.chunks.iter().enumerate() {
            if !self.infer_delay.is_zero() {
                thread::sleep(self.infer_delay);
            }
            full.push_str(piece);
            let keep = on_chunk(&StreamTokenChunk {
                token_id: Some(idx as u32),
                text_delta: piece.clone(),
                is_final: false,
                finish_reason: None,
                prompt_tokens: 16,
                completion_tokens: (idx + 1) as u32,
            });
            if !keep {
                break;
            }
        }
        self.active_calls.fetch_sub(1, Ordering::AcqRel);
        Ok(BackendInferResponse {
            model_id: req.model_id.clone(),
            content: full,
            tool_calls: vec![],
            finish_reason: BackendFinishReason::Stop,
            prompt_tokens: 16,
            completion_tokens: self.chunks.len() as u32,
            elapsed_ms: 20.0,
            tokens_per_sec: 150.0,
            first_token_logprobs: Vec::new(),
        })
    }

    fn hot_swap_model(&self, model_dir: &str) -> Result<ModelDescriptor, BackendError> {
        if !self.swap_delay.is_zero() {
            thread::sleep(self.swap_delay);
        }
        self.swap_count.fetch_add(1, Ordering::AcqRel);
        let mut desc = self.list_models()?[0].clone();
        desc.id = model_dir.to_owned();
        Ok(desc)
    }

    fn unload_model(&self) -> Result<(), BackendError> {
        Ok(())
    }

    fn health_check(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

struct EphemeralServer {
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl EphemeralServer {
    fn spawn(
        backend: Arc<dyn InferenceBackendPort>,
        admission: Arc<GatewayAdmissionControl>,
        queue_timeout: Duration,
    ) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
        listener.set_nonblocking(true).expect("nonblocking");
        let addr = listener.local_addr().expect("local_addr");
        let shutdown = Arc::new(AtomicBool::new(false));
        let default_model = Arc::new(RwLock::new("wire-test".to_owned()));
        let req_counter = Arc::new(AtomicU64::new(1));
        let solace = Arc::new(SolaceBridgeState::new(None, None, true));
        let router = Arc::new(CascadeRouter::local_only());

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
                            let _ = handle_http_connection_v35(
                                stream,
                                b.as_ref(),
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

        Self {
            addr,
            shutdown,
            handle: Some(handle),
        }
    }
}

impl Drop for EphemeralServer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn send_raw_http(addr: SocketAddr, req: &str) -> String {
    let mut s = TcpStream::connect(addr).expect("connect");
    let _ = s.set_read_timeout(Some(Duration::from_secs(10)));
    s.write_all(req.as_bytes()).expect("write req");
    let mut resp = String::new();
    s.read_to_string(&mut resp).expect("read resp");
    resp
}

fn split_http_body(resp: &str) -> (&str, &str) {
    resp.split_once("\r\n\r\n").expect("http header/body split")
}

#[test]
fn v35_lenient_sdk_parsing_developer_role_dos_and_unsupported_modality() {
    let backend = Arc::new(WireTestBackend::new(
        vec!["<think>plan step</think>final answer".to_owned()],
        Duration::ZERO,
        Duration::ZERO,
    ));
    let adm = Arc::new(GatewayAdmissionControl::new(1, KvQuantMode::RhtInt8));
    let srv = EphemeralServer::spawn(
        backend.clone(),
        adm,
        Duration::from_secs(DEFAULT_QUEUE_TIMEOUT_SECS),
    );

    // 1. Lenient SDK fields + developer role + array content + extended sampling params
    let body = r#"{
        "model":"wire-test",
        "parallel_tool_calls":true,
        "store":false,
        "reasoning_effort":"medium",
        "metadata":{"trace":"abc"},
        "service_tier":"default",
        "user":"tester",
        "logprobs":false,
        "top_logprobs":0,
        "logit_bias":{"1":0.5},
        "response_format":{"type":"text"},
        "min_p":0.05,
        "presence_penalty":0.2,
        "frequency_penalty":0.1,
        "repetition_penalty":1.05,
        "messages":[
            {"role":"developer","content":[{"type":"text","text":"Be exact."}]},
            {"role":"user","content":[{"type":"text","text":"hi"}]}
        ]
    }"#;
    let resp = send_raw_http(
        srv.addr,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        ),
    );
    let (hdr, json_body) = split_http_body(&resp);
    assert!(hdr.starts_with("HTTP/1.1 200 OK"), "hdr={hdr} body={json_body}");
    assert_eq!(backend.last_system.read().unwrap().as_str(), "Be exact.");
    let root = parse_json(json_body).expect("json");
    let msg = &root.get("choices").unwrap().as_array().unwrap()[0]
        .get("message")
        .unwrap();
    assert_eq!(msg.get("content").and_then(JsonValue::as_str), Some("final answer"));
    assert_eq!(
        msg.get("reasoning_content").and_then(JsonValue::as_str),
        Some("plan step")
    );
    let usage = root.get("usage").expect("usage");
    assert!(usage.get("prompt_tokens_details").unwrap().get("cached_tokens").is_some());
    assert!(
        usage
            .get("completion_tokens_details")
            .unwrap()
            .get("reasoning_tokens")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0)
            > 0
    );
    let timings = root.get("timings").expect("timings");
    for k in [
        "ttft_ms",
        "prefill_tok_s",
        "decode_tok_s",
        "spec_proposed",
        "spec_accepted",
        "gpu_hit_pct",
        "sol_pct",
    ] {
        assert!(timings.get(k).is_some(), "missing timings.{k}");
    }

    // 2. Unsupported modality -> HTTP 400 error.code == "unsupported_modality"
    let bad_mod = r#"{"model":"wire-test","messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"aa"}}]}]}"#;
    let r_mod = send_raw_http(
        srv.addr,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{bad_mod}",
            bad_mod.len()
        ),
    );
    let (h_mod, b_mod) = split_http_body(&r_mod);
    assert!(h_mod.starts_with("HTTP/1.1 400"), "h={h_mod} b={b_mod}");
    assert_eq!(
        parse_json(b_mod)
            .unwrap()
            .get("error")
            .unwrap()
            .get("code")
            .and_then(JsonValue::as_str),
        Some(OpenAiErrorCode::UnsupportedModality.as_str())
    );

    // 3. Deep nesting JSON DoS (depth = 80 > 64) -> HTTP 400 invalid_request (no panic!)
    let deep = format!(
        "{{\"model\":\"wire-test\",\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}],\"metadata\":{}{}{}}}",
        "[".repeat(80),
        "1",
        "]".repeat(80)
    );
    let r_deep = send_raw_http(
        srv.addr,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{deep}",
            deep.len()
        ),
    );
    let (h_deep, b_deep) = split_http_body(&r_deep);
    assert!(h_deep.starts_with("HTTP/1.1 400"), "h={h_deep} b={b_deep}");
    assert_eq!(
        parse_json(b_deep)
            .unwrap()
            .get("error")
            .unwrap()
            .get("code")
            .and_then(JsonValue::as_str),
        Some(OpenAiErrorCode::InvalidRequest.as_str())
    );

    // 4. Oversized body (> 4 MiB) -> HTTP 413 invalid_request
    let r_big = send_raw_http(
        srv.addr,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n",
            MAX_OPENAI_BODY_BYTES + 1
        ),
    );
    let (h_big, b_big) = split_http_body(&r_big);
    assert!(h_big.starts_with("HTTP/1.1 413"), "h={h_big} b={b_big}");
    assert!(b_big.contains("\"code\":\"invalid_request\""));
}

#[test]
fn v35_sse_think_and_tool_call_split_with_include_usage_and_timings() {
    let chunks = vec![
        "<thi".to_owned(),
        "nk>alpha ".to_owned(),
        "beta</th".to_owned(),
        "ink>Hello ".to_owned(),
        "<tool_call>{\"name\":\"ping\",\"arguments\":{}}</tool_call>".to_owned(),
        " world".to_owned(),
    ];
    let backend = Arc::new(WireTestBackend::new(chunks, Duration::ZERO, Duration::ZERO));
    let adm = Arc::new(GatewayAdmissionControl::new(1, KvQuantMode::RhtInt8));
    let srv = EphemeralServer::spawn(backend, adm, Duration::from_secs(5));

    let body = r#"{"model":"wire-test","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"go"}]}"#;
    let resp = send_raw_http(
        srv.addr,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        ),
    );
    let (hdr, sse) = split_http_body(&resp);
    assert!(hdr.starts_with("HTTP/1.1 200 OK"), "hdr={hdr}");

    let mut reasoning_acc = String::new();
    let mut content_acc = String::new();
    let mut saw_tool_calls = false;
    let mut saw_usage = false;
    let mut saw_timings = false;
    for line in sse.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            continue;
        }
        let v = parse_json(data).expect("valid SSE json");
        if let Some(delta) = v
            .get("choices")
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(|c| c.get("delta"))
        {
            if let Some(rc) = delta.get("reasoning_content").and_then(JsonValue::as_str) {
                reasoning_acc.push_str(rc);
            }
            if let Some(ct) = delta.get("content").and_then(JsonValue::as_str) {
                content_acc.push_str(ct);
            }
            if delta.get("tool_calls").is_some() {
                saw_tool_calls = true;
            }
        }
        if let Some(u) = v.get("usage") {
            saw_usage = true;
            assert!(
                u.get("completion_tokens_details")
                    .unwrap()
                    .get("reasoning_tokens")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0)
                    > 0
            );
            assert!(u.get("prompt_tokens_details").unwrap().get("cached_tokens").is_some());
        }
        if v.get("timings").is_some() {
            saw_timings = true;
        }
    }
    assert_eq!(reasoning_acc, "alpha beta");
    assert_eq!(content_acc, "Hello  world");
    assert!(saw_tool_calls, "tool_calls event missing in SSE: {sse}");
    assert!(saw_usage, "usage missing in final SSE chunk");
    assert!(saw_timings, "timings missing in final SSE chunk");
}

#[test]
fn v35_health_queue_timeout_disconnect_reclaim_and_graceful_drain() {
    // 1. queue_timeout = 0 immediately yields 503 capacity_exhausted when slot is busy
    let backend = Arc::new(WireTestBackend::new(
        vec!["ok".to_owned()],
        Duration::from_millis(250),
        Duration::from_millis(20),
    ));
    let adm = Arc::new(GatewayAdmissionControl::new(1, KvQuantMode::RhtInt8));
    let srv = EphemeralServer::spawn(backend.clone(), Arc::clone(&adm), Duration::ZERO);

    let req_body = r#"{"model":"wire-test","messages":[{"role":"user","content":"slow"}]}"#;
    let addr = srv.addr;
    let req_http = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{req_body}",
        req_body.len()
    );
    let r1_req = req_http.clone();
    let t1 = thread::spawn(move || send_raw_http(addr, &r1_req));
    thread::sleep(Duration::from_millis(40));

    // /v1/health responds IMMEDIATELY without blocking behind active decode
    let ht0 = Instant::now();
    let h_resp = send_raw_http(addr, "GET /v1/health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(ht0.elapsed() < Duration::from_millis(120), "health blocked!");
    let (_, h_json) = split_http_body(&h_resp);
    let hv = parse_json(h_json).expect("health json");
    assert_eq!(hv.get("ready"), Some(&JsonValue::Bool(true)));
    assert_eq!(hv.get("free_slots").and_then(JsonValue::as_u64), Some(0));
    assert_eq!(hv.get("total_slots").and_then(JsonValue::as_u64), Some(1));
    assert_eq!(hv.get("kv_quant").and_then(JsonValue::as_str), Some("rht_int8"));
    let epoch_before = hv.get("generation_epoch").and_then(JsonValue::as_u64).unwrap();
    assert!(hv.get("kv_free_pct").is_some());
    assert!(hv.get("queued_requests").is_some());

    // Saturated slot + queue_timeout=0 -> immediate 503 capacity_exhausted
    let r2 = send_raw_http(addr, &req_http);
    let (h2, b2) = split_http_body(&r2);
    assert!(h2.starts_with("HTTP/1.1 503"), "h2={h2} b2={b2}");
    assert_eq!(
        parse_json(b2)
            .unwrap()
            .get("error")
            .unwrap()
            .get("code")
            .and_then(JsonValue::as_str),
        Some(OpenAiErrorCode::CapacityExhausted.as_str())
    );

    // Concurrent graceful Drain via /v1/models/load waits for t1 to finish cleanly & bumps epoch!
    let swap_body = r#"{"model_dir":"wire-test-v2"}"#;
    let swap_http = format!(
        "POST /v1/models/load HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{swap_body}",
        swap_body.len()
    );
    let t_swap = thread::spawn(move || send_raw_http(addr, &swap_http));
    thread::sleep(Duration::from_millis(30));

    // During drain, /v1/health reports ready=false, draining=true
    let hd = send_raw_http(addr, "GET /v1/health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    let (_, hd_json) = split_http_body(&hd);
    let hdv = parse_json(hd_json).expect("drain health json");
    assert_eq!(hdv.get("draining"), Some(&JsonValue::Bool(true)));
    assert_eq!(hdv.get("ready"), Some(&JsonValue::Bool(false)));

    // Active turn t1 MUST complete with HTTP 200 OK (zero mid-prefill abort!)
    let r1 = t1.join().expect("t1 join");
    assert!(r1.starts_with("HTTP/1.1 200 OK"), "in-flight turn aborted: {r1}");

    // Swap completes and increments generation_epoch
    let r_swap = t_swap.join().expect("swap join");
    assert!(r_swap.starts_with("HTTP/1.1 200 OK"), "swap failed: {r_swap}");
    let h_after = send_raw_http(addr, "GET /v1/health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    let (_, ha_json) = split_http_body(&h_after);
    let hav = parse_json(ha_json).expect("after health json");
    assert_eq!(hav.get("ready"), Some(&JsonValue::Bool(true)));
    assert_eq!(hav.get("draining"), Some(&JsonValue::Bool(false)));
    assert_eq!(
        hav.get("generation_epoch").and_then(JsonValue::as_u64),
        Some(epoch_before + 1)
    );

    // 2. Disconnect reclaim in FIFO wait-queue without interrupting active request
    let adm2 = Arc::new(GatewayAdmissionControl::new(1, KvQuantMode::RhtInt8));
    let _active = adm2
        .try_acquire_infer(Duration::from_secs(1), &|| false)
        .expect("acquire slot 1");
    let disconnected = Arc::new(AtomicBool::new(false));
    let adm_wait = Arc::clone(&adm2);
    let disc_flag = Arc::clone(&disconnected);
    let waiter = thread::spawn(move || {
        adm_wait
            .try_acquire_infer(Duration::from_secs(5), &|| {
                disc_flag.load(Ordering::Acquire)
            })
            .map(|_| ())
            .map_err(|e| e.code)
    });
    thread::sleep(Duration::from_millis(30));
    assert_eq!(adm2.health_snapshot(true).queued_requests, 1);
    disconnected.store(true, Ordering::Release);
    let w_res = waiter.join().expect("waiter join");
    assert_eq!(w_res, Err(OpenAiErrorCode::CapacityExhausted));
    assert_eq!(adm2.health_snapshot(true).queued_requests, 0);
}

#[test]
fn v35_w2_strict_utf8_modalities_path_masking_think_tool_isolation_and_drain_routes() {
    use daehanctl::openai_wire::{format_usage_json, map_backend_error_to_wire};

    // 1. Invalid UTF-8 HTTP request body -> HTTP 400 invalid_request (never lossy replacement)
    let backend = Arc::new(WireTestBackend::new(
        vec!["<think>plan <tool_call>{\"name\":\"secret\",\"arguments\":{}}</tool_call></think>Clean reply".to_owned()],
        Duration::ZERO,
        Duration::ZERO,
    ));
    let adm = Arc::new(GatewayAdmissionControl::new(1, KvQuantMode::RhtInt8));
    let srv = EphemeralServer::spawn(backend.clone(), Arc::clone(&adm), Duration::from_secs(2));

    let mut raw_bad_utf8 = b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 4\r\n\r\n".to_vec();
    raw_bad_utf8.extend_from_slice(&[0xFF, 0xFE, 0x80, 0x81]);
    let mut s = TcpStream::connect(srv.addr).expect("connect");
    let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
    s.write_all(&raw_bad_utf8).expect("write bad utf8");
    let mut resp_utf8 = String::new();
    s.read_to_string(&mut resp_utf8).expect("read resp");
    let (h_utf8, b_utf8) = split_http_body(&resp_utf8);
    assert!(h_utf8.starts_with("HTTP/1.1 400"), "h={h_utf8} b={b_utf8}");
    assert_eq!(
        parse_json(b_utf8).unwrap().get("error").unwrap().get("code").and_then(JsonValue::as_str),
        Some(OpenAiErrorCode::InvalidRequest.as_str())
    );

    // 2. Object content, missing part type, and top-level non-text modalities -> HTTP 400 unsupported_modality
    for bad_body in [
        r#"{"model":"wire-test","messages":[{"role":"user","content":{"nested":"obj"}}]}"#,
        r#"{"model":"wire-test","messages":[{"role":"user","content":[{"text":"missing type"}]}]}"#,
        r#"{"model":"wire-test","modalities":["text","audio"],"messages":[{"role":"user","content":"hi"}]}"#,
    ] {
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{bad_body}",
            bad_body.len()
        );
        let r = send_raw_http(srv.addr, &req);
        let (h, b) = split_http_body(&r);
        assert!(h.starts_with("HTTP/1.1 400"), "expected 400 for {bad_body}, got {h} {b}");
        assert_eq!(
            parse_json(b).unwrap().get("error").unwrap().get("code").and_then(JsonValue::as_str),
            Some(OpenAiErrorCode::UnsupportedModality.as_str()),
            "body={b}"
        );
    }

    // 3. <tool_call> inside <think>...</think> MUST be ignored (both streaming and non-streaming)!
    for stream_flag in [false, true] {
        let body = format!(
            "{{\"model\":\"wire-test\",\"stream\":{stream_flag},\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}]}}"
        );
        let r = send_raw_http(
            srv.addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            ),
        );
        let (h, b) = split_http_body(&r);
        assert!(h.starts_with("HTTP/1.1 200 OK"), "stream={stream_flag} h={h} b={b}");
        assert!(!b.contains("\"tool_calls\""), "tool_call inside <think> leaked into tool_calls: {b}");
    }

    // 4. 5xx internal host path masking (/home/..., C:\..., D:\..., .daehan-slab/.daehan-hot)
    for leaky in [
        BackendError::BackendUnavailable("failed to mmap /home/user/models/qwen.daehan-slab".to_owned()),
        BackendError::InferenceFailed("open D:\\Project_Dir\\AOS\\weights.daehan-hot failed".to_owned()),
        BackendError::InferenceFailed("corrupt C:\\Users\\admin\\cache.bin".to_owned()),
    ] {
        let (_, status, _, json) = map_backend_error_to_wire(&leaky);
        assert!(status >= 500);
        assert!(!json.contains("/home/"), "leaked unix path: {json}");
        assert!(!json.contains("D:\\\\"), "leaked win path: {json}");
        assert!(!json.contains("C:\\\\"), "leaked win path: {json}");
        assert!(!json.contains(".daehan-slab"), "leaked slab path: {json}");
        assert!(!json.contains(".daehan-hot"), "leaked hot path: {json}");
    }

    // 5. format_usage_json clamps reasoning_tokens <= completion_tokens
    let u = parse_json(&format_usage_json(10, 4, 8, 25)).expect("usage json");
    assert_eq!(
        u.get("completion_tokens_details")
            .unwrap()
            .get("reasoning_tokens")
            .and_then(JsonValue::as_u64),
        Some(8)
    );

    // 6. /v1/messages & /v1/responses enforce active Drain -> HTTP 503 capacity_exhausted!
    // Also verify finish_permanent_shutdown keeps draining == true after drop.
    let dg = adm.begin_drain_and_wait(Duration::from_millis(50));
    assert!(dg.drained_cleanly());
    let msg_body = r#"{"model":"wire-test","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}"#;
    let r_msg = send_raw_http(
        srv.addr,
        &format!(
            "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{msg_body}",
            msg_body.len()
        ),
    );
    let (hm, bm) = split_http_body(&r_msg);
    assert!(hm.starts_with("HTTP/1.1 503"), "/v1/messages bypassed Drain: {hm} {bm}");
    assert!(
        bm.contains("\"type\":\"error\"") && bm.contains("\"overloaded_error\""),
        "expected Anthropic overloaded_error envelope, got bm={bm}"
    );

    let resp_body = r#"{"model":"wire-test","input":"hi"}"#;
    let r_res = send_raw_http(
        srv.addr,
        &format!(
            "POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{resp_body}",
            resp_body.len()
        ),
    );
    let (hr, br) = split_http_body(&r_res);
    assert!(hr.starts_with("HTTP/1.1 503"), "/v1/responses bypassed Drain: {hr} {br}");
    assert!(br.contains("capacity_exhausted"), "br={br}");

    dg.finish_permanent_shutdown();
    assert!(adm.health_snapshot(true).draining, "permanent shutdown drain must stay true");
    assert!(!adm.health_snapshot(true).ready, "permanent shutdown ready must stay false");
}
