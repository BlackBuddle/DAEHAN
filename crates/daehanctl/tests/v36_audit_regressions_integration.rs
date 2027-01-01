#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unmocked integration regression suite for DAEHAN v3.6 audit fixes (`<= 750 LOC`, `.tmp/`):
//! 1. Extended sampling (`min_p`/`repetition_penalty`) on `NativeDaehanBackend` enforces
//!    `CascadeRouter` (`sub/*` 403, tainted `cloud/*` 403/422, `record_session_taint`, and
//!    `allows_hippocampus_or_sleep_write` on both non-streaming & streaming paths).
//! 2. `MAX_IMAGES_PER_REQUEST == 8` (`400` on 9 images across `/v1/chat/completions`, `/v1/messages`,
//!    `/v1/responses`), plaintext `"data:image/"` `> 4 MiB` (`413`), non-inference `> 4 MiB` (`413`),
//!    slot acquisition BEFORE base64/PNG decoding, and Anthropic `overloaded_error` 503 JSON.
//! 3. `--ipc-ring` `IpcLargePromptPayload` `system_utf8` + `tool_choice_utf8` round-trip parity,
//!    resident `daehand` `PrefixStateSnapshot` cache hit parity, and `ToolChoicePolicy` enforcement.

use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::{Duration, Instant};

use daehan_contract::{
    IpcControlOp, IpcControlPacket, IpcLargePromptPayload, KvQuantMode, TaintLevel,
    LARGE_PROMPT_FLAG_HAS_SYSTEM_AND_TOOL_CHOICE,
};
use daehan_core::{
    encode_base64, parse_json, BackendCapabilities, BackendChatMessage, BackendChatRole,
    BackendError, BackendFinishReason, BackendInferRequest, BackendInferResponse, BackendKind,
    BackendToolDef, InferenceBackendPort, JsonValue, ModelDescriptor, RgbImage, ToolChoicePolicy,
};
use daehanctl::apps::solace::SolaceBridgeState;
use daehanctl::apps::vlm::MAX_IMAGES_PER_REQUEST;
use daehanctl::openai_server::{handle_http_connection_v36, IpcRingOpenAiBackend};
use daehanctl::openai_wire::{GatewayAdmissionControl, MAX_OPENAI_BODY_BYTES};
use daehanctl::providers::CascadeRouter;
use daehan_slab::{convert_safetensors_to_daehan, emit_deterministic_4l_fixture};
use daehand::{
    run_resident_daemon, send_control_over_shared_ipc, send_large_prompt_over_shared_ipc,
    NativeDaehanBackend, ResidentDaemonConfig,
};

struct ProjectTmpDir(PathBuf);

impl ProjectTmpDir {
    fn new(tag: &str) -> Self {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../.tmp")
            .join(format!("v36_audit_reg_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create .tmp test dir");
        Self(dir)
    }
}

impl Drop for ProjectTmpDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn http_send(
    addr: SocketAddr,
    method: &str,
    path: &str,
    extra_headers: &[(&str, &str)],
    body: &str,
) -> (u16, String, String) {
    let mut stream = TcpStream::connect(addr).expect("connect loopback");
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .expect("read timeout");
    let mut req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n",
        body.len()
    );
    for (k, v) in extra_headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes()).expect("write headers");
    stream.write_all(body.as_bytes()).expect("write body");
    stream.flush().expect("flush");
    let mut raw = String::new();
    stream.read_to_string(&mut raw).expect("read response");
    let (head, resp_body) = raw.split_once("\r\n\r\n").unwrap_or((raw.as_str(), ""));
    let code = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    (code, head.to_owned(), resp_body.to_owned())
}

struct EphemeralServer {
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl EphemeralServer {
    fn spawn(
        backend: Arc<dyn InferenceBackendPort>,
        native_backend: Option<Arc<NativeDaehanBackend>>,
        router: Arc<CascadeRouter>,
        admission: Arc<GatewayAdmissionControl>,
        queue_timeout: Duration,
        default_model: &str,
    ) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
        listener.set_nonblocking(true).expect("nonblocking");
        let addr = listener.local_addr().expect("local_addr");
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&shutdown);
        let default_model_id = Arc::new(RwLock::new(default_model.to_owned()));
        let req_counter = Arc::new(AtomicU64::new(1));
        let solace = Arc::new(SolaceBridgeState::new(None, None, true));

        let handle = thread::spawn(move || {
            while !stop_bg.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let b = Arc::clone(&backend);
                        let nb = native_backend.clone();
                        let dm = Arc::clone(&default_model_id);
                        let rc = Arc::clone(&req_counter);
                        let sf = Arc::clone(&stop_bg);
                        let sol = Arc::clone(&solace);
                        let rtr = Arc::clone(&router);
                        let adm = Arc::clone(&admission);
                        thread::spawn(move || {
                            let _ = handle_http_connection_v36(
                                stream,
                                b.as_ref(),
                                nb.as_deref(),
                                None,
                                None,
                                &dm,
                                &rc,
                                &sf,
                                sol.as_ref(),
                                rtr.as_ref(),
                                adm.as_ref(),
                                queue_timeout,
                            );
                        });
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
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
        let _ = TcpStream::connect(self.addr);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

struct VisionTestBackend;

impl InferenceBackendPort for VisionTestBackend {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::NativeDaehan
    }

    fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError> {
        Ok(vec![ModelDescriptor {
            id: "vlm-test".to_owned(),
            display_name: "VLM Test".to_owned(),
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
            supports_vision: true,
            supports_speculative: false,
            supports_ple: false,
            max_context_tokens: 32_768,
        }
    }

    fn infer(&self, req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError> {
        let img_cnt: usize = req.messages.iter().map(|m| m.images.len()).sum();
        Ok(BackendInferResponse {
            model_id: req.model_id.clone(),
            content: format!("ok:{img_cnt}"),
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

#[test]
fn test_extended_sampling_enforces_cascade_router_and_taint_latch_integration() {
    let tmp = ProjectTmpDir::new("ext_sampling_cascade");
    let hf_dir = tmp.0.join("hf");
    let model_dir = tmp.0.join("model");
    fs::create_dir_all(&hf_dir).unwrap();
    fs::create_dir_all(&model_dir).unwrap();
    emit_deterministic_4l_fixture(&hf_dir).expect("emit Qwen3.6 4L fixture");
    convert_safetensors_to_daehan(&hf_dir, &model_dir, 4.0).expect("convert Qwen3.6 4L fixture");

    let native = Arc::new(NativeDaehanBackend::load(&model_dir, true, 256).expect("load native"));
    let model_id = native.model_id();
    let dyn_backend: Arc<dyn InferenceBackendPort> = native.clone();
    let router = Arc::new(CascadeRouter::local_only());
    let admission = Arc::new(GatewayAdmissionControl::new(1, KvQuantMode::RhtInt8));
    let srv = EphemeralServer::spawn(
        dyn_backend,
        Some(Arc::clone(&native)),
        Arc::clone(&router),
        admission,
        Duration::from_secs(5),
        &model_id,
    );

    // 1. Explicit `sub/claude` with extended sampling MUST fail closed with HTTP 403 (both non-stream & stream)
    let sub_body_ns = r#"{"model":"sub/claude","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"min_p":0.05,"repetition_penalty":1.15,"stream":false}"#;
    let (c_sub_ns, _, b_sub_ns) = http_send(srv.addr, "POST", "/v1/chat/completions", &[], sub_body_ns);
    assert_eq!(c_sub_ns, 403, "sub/claude bypassed CascadeRouter (non-stream): {b_sub_ns}");

    let sub_body_st = r#"{"model":"sub/claude","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"min_p":0.05,"repetition_penalty":1.15,"stream":true}"#;
    let (c_sub_st, _, b_sub_st) = http_send(srv.addr, "POST", "/v1/chat/completions", &[], sub_body_st);
    assert_eq!(c_sub_st, 403, "sub/claude bypassed CascadeRouter (stream): {b_sub_st}");

    // 2. Explicit `cloud/openai:gpt-4o` with untrusted taint + extended sampling MUST fail closed with HTTP 422
    let cloud_body = r#"{"model":"cloud/openai:gpt-4o","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"min_p":0.05,"stream":false}"#;
    let (c_cloud, _, b_cloud) = http_send(
        srv.addr,
        "POST",
        "/v1/chat/completions",
        &[("X-Daehan-Taint", "untrusted")],
        cloud_body,
    );
    assert_eq!(
        c_cloud, 422,
        "tainted cloud/openai:gpt-4o bypassed CascadeRouter: code={c_cloud} body={b_cloud}"
    );
    let cloud_body_st = r#"{"model":"cloud/openai:gpt-4o","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"min_p":0.05,"stream":true}"#;
    let (c_cloud_st, _, b_cloud_st) = http_send(
        srv.addr,
        "POST",
        "/v1/chat/completions",
        &[("X-Daehan-Taint", "untrusted")],
        cloud_body_st,
    );
    assert_eq!(
        c_cloud_st, 422,
        "tainted cloud/openai:gpt-4o bypassed CascadeRouter (stream): code={c_cloud_st} body={b_cloud_st}"
    );

    // 3. Local turn with untrusted taint + extended sampling records monotonic session taint and
    // sets hippocampus_persist_allowed == false
    let local_body = format!(
        r#"{{"model":"{model_id}","messages":[{{"role":"user","content":"hello"}}],"max_tokens":3,"min_p":0.05,"repetition_penalty":1.15,"stream":false}}"#
    );
    let (c_tainted, h_tainted, b_tainted) = http_send(
        srv.addr,
        "POST",
        "/v1/chat/completions",
        &[
            ("X-Daehan-Session-Id", "sess-ext-taint"),
            ("X-Daehan-Taint", "untrusted"),
        ],
        &local_body,
    );
    assert_eq!(c_tainted, 200, "local tainted turn failed: {b_tainted}");
    assert_eq!(
        router.session_taint("sess-ext-taint"),
        TaintLevel::UntrustedRead,
        "extended sampling path must record session taint"
    );
    let v_tainted = parse_json(&b_tainted).expect("parse tainted json");
    assert_eq!(
        v_tainted.get("hippocampus_persist_allowed"),
        Some(&JsonValue::Bool(false)),
        "tainted extended sampling turn must forbid hippocampus/sleep writes: {b_tainted}"
    );
    assert!(
        h_tainted.contains("X-Daehan-Hippocampus-Persist: false"),
        "missing false persist header: {h_tainted}"
    );

    // 4. Subsequent turn on SAME session WITHOUT taint header stays tainted (monotonic latch)
    let (c_follow, _, b_follow) = http_send(
        srv.addr,
        "POST",
        "/v1/chat/completions",
        &[("X-Daehan-Session-Id", "sess-ext-taint")],
        &local_body,
    );
    assert_eq!(c_follow, 200, "follow-up failed: {b_follow}");
    let v_follow = parse_json(&b_follow).expect("parse follow-up json");
    assert_eq!(
        v_follow.get("hippocampus_persist_allowed"),
        Some(&JsonValue::Bool(false)),
        "latched taint must persist on follow-up turn: {b_follow}"
    );

    // 5. Clean session with extended sampling allows hippocampus persist
    let (c_clean, _, b_clean) = http_send(
        srv.addr,
        "POST",
        "/v1/chat/completions",
        &[("X-Daehan-Session-Id", "sess-ext-clean")],
        &local_body,
    );
    assert_eq!(c_clean, 200, "clean turn failed: {b_clean}");
    let v_clean = parse_json(&b_clean).expect("parse clean json");
    assert_eq!(
        v_clean.get("hippocampus_persist_allowed"),
        Some(&JsonValue::Bool(true))
    );
}

#[test]
fn test_image_cap_8_plaintext_4mib_413_non_infer_413_and_slot_before_decode_integration() {
    assert_eq!(MAX_IMAGES_PER_REQUEST, 8);
    let backend: Arc<dyn InferenceBackendPort> = Arc::new(VisionTestBackend);
    let router = Arc::new(CascadeRouter::local_only());
    let admission = Arc::new(GatewayAdmissionControl::new(1, KvQuantMode::RhtInt8));
    let srv = EphemeralServer::spawn(
        backend,
        None,
        router,
        Arc::clone(&admission),
        Duration::ZERO,
        "vlm-test",
    );

    let img = RgbImage::deterministic_test_pattern(2, 2, 5);
    let b64 = encode_base64(&img.to_png_rgb8_bytes());
    let data_uri = format!("data:image/png;base64,{b64}");

    // Helper builders for N images across all 3 routes
    let mk_chat_imgs = |n: usize| -> String {
        let half = n / 2;
        let rest = n - half;
        let mk_parts = |k: usize| -> String {
            (0..k)
                .map(|_| format!(r#"{{"type":"image_url","image_url":{{"url":"{data_uri}"}}}}"#))
                .collect::<Vec<_>>()
                .join(",")
        };
        format!(
            r#"{{"model":"vlm-test","messages":[{{"role":"user","content":[{}]}},{{"role":"user","content":[{}]}}],"max_tokens":8}}"#,
            mk_parts(half),
            mk_parts(rest)
        )
    };
    let mk_ant_imgs = |n: usize| -> String {
        let blocks = (0..n)
            .map(|_| {
                format!(
                    r#"{{"type":"image","source":{{"type":"base64","media_type":"image/png","data":"{b64}"}}}}"#
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        format!(
            r#"{{"model":"vlm-test","max_tokens":8,"messages":[{{"role":"user","content":[{blocks}]}}]}}"#
        )
    };
    let mk_resp_imgs = |n: usize| -> String {
        let blocks = (0..n)
            .map(|_| format!(r#"{{"type":"input_image","image_url":"{data_uri}"}}"#))
            .collect::<Vec<_>>()
            .join(",");
        format!(
            r#"{{"model":"vlm-test","input":[{{"role":"user","content":[{blocks}]}}]}}"#
        )
    };

    // 1. Exactly 8 images succeeds (200); 9 images fails closed (400) across ALL 3 routes!
    assert_eq!(http_send(srv.addr, "POST", "/v1/chat/completions", &[], &mk_chat_imgs(8)).0, 200);
    let (c9_chat, _, b9_chat) = http_send(srv.addr, "POST", "/v1/chat/completions", &[], &mk_chat_imgs(9));
    assert_eq!(c9_chat, 400, "9 images must fail closed on /v1/chat/completions: {b9_chat}");

    assert_eq!(http_send(srv.addr, "POST", "/v1/messages", &[], &mk_ant_imgs(8)).0, 200);
    let (c9_ant, _, b9_ant) = http_send(srv.addr, "POST", "/v1/messages", &[], &mk_ant_imgs(9));
    assert_eq!(c9_ant, 400, "9 images must fail closed on /v1/messages: {b9_ant}");

    assert_eq!(http_send(srv.addr, "POST", "/v1/responses", &[], &mk_resp_imgs(8)).0, 200);
    let (c9_resp, _, b9_resp) = http_send(srv.addr, "POST", "/v1/responses", &[], &mk_resp_imgs(9));
    assert_eq!(c9_resp, 400, "9 images must fail closed on /v1/responses: {b9_resp}");

    // 2. Plaintext "data:image/" string > 4 MiB with 0 actual decoded images -> 413 on ALL 3 routes!
    let pad = "A".repeat(MAX_OPENAI_BODY_BYTES + 2048);
    let spoof_chat = format!(
        r#"{{"model":"vlm-test","messages":[{{"role":"user","content":"data:image/png;base64,{pad}"}}]}}"#
    );
    let (c_sp_chat, _, b_sp_chat) = http_send(srv.addr, "POST", "/v1/chat/completions", &[], &spoof_chat);
    assert_eq!(c_sp_chat, 413, "plaintext data:image/ >4 MiB must be 413 on chat: {b_sp_chat}");

    let spoof_ant = format!(
        r#"{{"model":"vlm-test","max_tokens":8,"messages":[{{"role":"user","content":"data:image/png;base64,{pad}"}}]}}"#
    );
    let (c_sp_ant, _, b_sp_ant) = http_send(srv.addr, "POST", "/v1/messages", &[], &spoof_ant);
    assert_eq!(c_sp_ant, 413, "plaintext data:image/ >4 MiB must be 413 on messages: {b_sp_ant}");

    let spoof_resp = format!(
        r#"{{"model":"vlm-test","input":"data:image/png;base64,{pad}"}}"#
    );
    let (c_sp_resp, _, b_sp_resp) = http_send(srv.addr, "POST", "/v1/responses", &[], &spoof_resp);
    assert_eq!(c_sp_resp, 413, "plaintext data:image/ >4 MiB must be 413 on responses: {b_sp_resp}");

    // 3. Non-inference route > 4 MiB rejected with 413 even when backend supports vision!
    let big_load = format!(r#"{{"model_dir":"data:image/png;base64,{pad}"}}"#);
    let (c_load, _, b_load) = http_send(srv.addr, "POST", "/v1/models/load", &[], &big_load);
    assert_eq!(c_load, 413, "non-inference /v1/models/load >4 MiB must be 413: {b_load}");

    // 4. Slot acquisition runs BEFORE base64/PNG decoding & /v1/messages returns Anthropic overloaded_error 503
    let held_slot = admission
        .try_acquire_infer(Duration::ZERO, &|| false)
        .expect("hold sole slot");

    let bad_img_msg = r#"{"model":"vlm-test","max_tokens":8,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"NOT_VALID_PNG!!!"}}]}]}"#;
    let (c_msg_503, _, b_msg_503) = http_send(srv.addr, "POST", "/v1/messages", &[], bad_img_msg);
    assert_eq!(
        c_msg_503, 503,
        "saturated /v1/messages must reject 503 BEFORE decoding invalid image: {b_msg_503}"
    );
    let v_msg_503 = parse_json(&b_msg_503).expect("parse Anthropic 503 json");
    assert_eq!(v_msg_503.get("type").and_then(JsonValue::as_str), Some("error"));
    assert_eq!(
        v_msg_503
            .get("error")
            .and_then(|e| e.get("type"))
            .and_then(JsonValue::as_str),
        Some("overloaded_error")
    );

    let bad_img_chat = r#"{"model":"vlm-test","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,NOT_VALID_PNG!!!"}}]}]}"#;
    assert_eq!(
        http_send(srv.addr, "POST", "/v1/chat/completions", &[], bad_img_chat).0,
        503,
        "saturated /v1/chat/completions must reject 503 BEFORE image decode"
    );
    let bad_img_resp = r#"{"model":"vlm-test","input":[{"role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,NOT_VALID_PNG!!!"}]}]}"#;
    assert_eq!(
        http_send(srv.addr, "POST", "/v1/responses", &[], bad_img_resp).0,
        503,
        "saturated /v1/responses must reject 503 BEFORE image decode"
    );
    drop(held_slot);
}

fn ping_daemon_until_ready(ipc_ring_path: &PathBuf, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    loop {
        if let Ok((resp, _)) = send_control_over_shared_ipc(
            ipc_ring_path,
            &IpcControlPacket {
                op: IpcControlOp::Ping,
                request_id: 1,
                max_new_tokens: 0,
                temperature_milli: 0,
                tainted: false,
                use_sensory_ring: false,
                prompt_utf8: String::new(),
                image_path_utf8: String::new(),
            },
            Duration::from_secs(1),
        ) {
            if resp.text_utf8.contains("\"status\":\"ok\"") {
                return;
            }
        }
        assert!(Instant::now() < deadline, "resident daemon startup timeout");
        thread::sleep(Duration::from_millis(25));
    }
}

#[test]
fn test_ipc_ring_system_prefix_cache_and_tool_choice_roundtrip_parity_integration() {
    let tmp = ProjectTmpDir::new("ipc_sys_tool_choice");
    let hf_dir = tmp.0.join("hf");
    let model_dir = tmp.0.join("model");
    let ipc_ring_path = tmp.0.join("daehan.ipc");
    fs::create_dir_all(&hf_dir).unwrap();
    fs::create_dir_all(&model_dir).unwrap();
    emit_deterministic_4l_fixture(&hf_dir).expect("emit Qwen3.6 4L fixture");
    convert_safetensors_to_daehan(&hf_dir, &model_dir, 4.0).expect("convert Qwen3.6 4L fixture");

    // 1. Verify build_large_prompt separates system_utf8 & encodes all ToolChoicePolicy variants
    let ipc_backend = IpcRingOpenAiBackend::new(ipc_ring_path.clone(), "daehan-resident");
    let tools = vec![BackendToolDef {
        name: "read_file".to_owned(),
        description: "Read a file".to_owned(),
        parameters_json: r#"{"type":"object","properties":{"path":{"type":"string"}}}"#.to_owned(),
    }];
    let mk_req = |tc: ToolChoicePolicy, user_text: &str| BackendInferRequest {
        model_id: "daehan-resident".to_owned(),
        messages: vec![
            BackendChatMessage::new(
                BackendChatRole::System,
                "You are DAEHAN OS system assistant. Follow safety invariants strictly.",
            ),
            BackendChatMessage::new(BackendChatRole::User, user_text),
        ],
        max_tokens: 3,
        temperature: 0.0,
        top_p: 1.0,
        stop_sequences: Vec::new(),
        tools: tools.clone(),
        tool_choice: tc,
        seed: Some(7),
        enable_thinking: false,
        top_logprobs: 0,
        allowed_token_ids: Vec::new(),
        gbnf_grammar: None,
    };

    for (policy, expected_wire) in [
        (ToolChoicePolicy::Auto, ""),
        (ToolChoicePolicy::None, "none"),
        (ToolChoicePolicy::Required, "required"),
        (ToolChoicePolicy::Named("read_file".to_owned()), "named:read_file"),
    ] {
        let payload = ipc_backend.build_large_prompt(&mk_req(policy, "hello"), false, Vec::new());
        assert_eq!(
            payload.system_utf8,
            "You are DAEHAN OS system assistant. Follow safety invariants strictly."
        );
        assert_eq!(payload.prompt_utf8, "hello");
        assert_eq!(payload.tool_choice_utf8, expected_wire);
        let wire = payload.encode_bytes().expect("encode");
        assert_ne!(wire[5] & LARGE_PROMPT_FLAG_HAS_SYSTEM_AND_TOOL_CHOICE, 0);
        assert_eq!(IpcLargePromptPayload::decode_bytes(&wire).expect("decode"), payload);
    }

    // 2. Real resident daehand + IpcRingOpenAiBackend integration path:
    //    separated system_utf8 hits PrefixStateSnapshot cache on turn 2, matching NativeDaehanBackend!
    let daemon_cfg = ResidentDaemonConfig {
        model_dir: model_dir.clone(),
        prefer_sim: true,
        max_seq_len: 512,
        vram_headroom_pct: 12.0,
        kv_quant_mode: KvQuantMode::RhtInt8,
        ipc_ring_path: ipc_ring_path.clone(),
        ..ResidentDaemonConfig::default()
    };
    let daemon_handle = thread::spawn(move || run_resident_daemon(&daemon_cfg));
    ping_daemon_until_ready(&ipc_ring_path, Duration::from_secs(20));

    // Compare NativeDaehanBackend vs IpcRingOpenAiBackend on identical 2-turn system prefix
    let native = NativeDaehanBackend::load(&model_dir, true, 512).expect("load native");
    let native_id = native.model_id();
    let mut nat_r1 = mk_req(ToolChoicePolicy::None, "turn one question");
    nat_r1.model_id = native_id.clone();
    let mut nat_r2 = mk_req(ToolChoicePolicy::None, "turn two question");
    nat_r2.model_id = native_id;
    let _ = native.infer(&nat_r1).expect("native t1");
    let _ = native.infer(&nat_r2).expect("native t2");
    let native_cached = native.last_turn_timings().cached_prompt_tokens;

    let r1 = ipc_backend
        .infer(&mk_req(ToolChoicePolicy::None, "turn one question"))
        .expect("ipc t1");
    assert!(r1.tool_calls.is_empty());
    assert_ne!(r1.finish_reason, BackendFinishReason::ToolCalls);

    let r2 = ipc_backend
        .infer(&mk_req(ToolChoicePolicy::None, "turn two question"))
        .expect("ipc t2");
    assert!(r2.tool_calls.is_empty());
    let ipc_cached = ipc_backend.last_turn_timings().cached_prompt_tokens;
    assert!(
        native_cached > 0 && ipc_cached > 0,
        "expected PrefixStateSnapshot cache hit on turn 2 (native={native_cached}, ipc={ipc_cached})"
    );
    assert_eq!(
        ipc_cached, native_cached,
        "IPC separated system_utf8 must match NativeDaehanBackend cached_prompt_tokens"
    );

    // ToolChoicePolicy::Required and Named also succeed over IPC
    let _ = ipc_backend
        .infer(&mk_req(ToolChoicePolicy::Required, "inspect cargo"))
        .expect("ipc required");
    let _ = ipc_backend
        .infer(&mk_req(
            ToolChoicePolicy::Named("read_file".to_owned()),
            "inspect cargo",
        ))
        .expect("ipc named");

    // Adversarial invalid tool_choice_utf8 fails closed cleanly without crashing daehand
    let bad_tc_payload = IpcLargePromptPayload {
        request_id: 909,
        max_new_tokens: 3,
        temperature_milli: 0,
        top_p_milli: 1000,
        tainted: false,
        stream: false,
        enable_thinking: false,
        seed: None,
        model_id: "default".to_owned(),
        prompt_utf8: "hi".to_owned(),
        stop_sequences: Vec::new(),
        tools_json: String::new(),
        sensory_slots: Vec::new(),
        system_utf8: String::new(),
        tool_choice_utf8: "bogus_policy".to_owned(),
        top_logprobs: 0,
        allowed_token_ids: Vec::new(),
        gbnf_grammar_utf8: String::new(),
    };
    let (bad_resp, _) =
        send_large_prompt_over_shared_ipc(&ipc_ring_path, &bad_tc_payload, Duration::from_secs(10))
            .expect("bad tool_choice roundtrip");
    assert!(bad_resp.is_error(), "invalid tool_choice_utf8 must fail closed");
    assert!(
        bad_resp.text_utf8.contains("tool_choice"),
        "expected tool_choice error detail, got: {}",
        bad_resp.text_utf8
    );

    // Cleanly stop resident daemon
    let _ = send_control_over_shared_ipc(
        &ipc_ring_path,
        &IpcControlPacket {
            op: IpcControlOp::DaemonStop,
            request_id: 999,
            max_new_tokens: 0,
            temperature_milli: 0,
            tainted: false,
            use_sensory_ring: false,
            prompt_utf8: String::new(),
            image_path_utf8: String::new(),
        },
        Duration::from_secs(5),
    )
    .expect("stop resident daemon");
    let summary = daemon_handle
        .join()
        .expect("join daemon")
        .expect("clean daemon exit");
    assert!(summary.requests_served >= 4);
}
