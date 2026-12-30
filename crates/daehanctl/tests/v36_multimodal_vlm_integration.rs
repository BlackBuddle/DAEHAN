#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unmocked integration tests for DAEHAN v3.6 L4 `VLM` app layer & `--ipc-ring` multimodal/telemetry
//! parity (`<= 750 LOC`, `.tmp/` isolated storage only):
//! 1. Dual-camera real `PNG` base64 + `sensory://ext`, `sensory://wrist` over HTTP across
//!    `/v1/chat/completions`, `/v1/messages`, and `/v1/responses`.
//! 2. `smart_resize_grid` (`32x32` alignment on 1080p/4K frames) & Qwen-VL `[0..1000]` bbox/point
//!    unprojection to original camera pixels.
//! 3. Fail-closed `400` rejection of `https://` remote URLs, unsupported MIME (`image/jpeg`), and
//!    text-only models (`!supports_vision`).
//! 4. Real `SharedIpcRing` + `MultiSlotSensoryRing` round-trip verifying `--ipc-ring` stages
//!    `ipc_0`/`ipc_1`, sets `IpcLargePromptPayload.sensory_slots`, and propagates
//!    `IpcLargeResponsePayload.timings` + `kv_free_pct` into `/v1/chat/completions` and `/v1/health`.

use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread;
use std::time::Duration;

use daehan_contract::{
    encode_message_frames, IpcFrameAssembler, IpcFrameKind, IpcFramePacket, IpcLargePromptPayload,
    IpcLargeResponsePayload, KvQuantMode, TurnTimingsReport,
};
use daehan_core::{
    encode_base64, parse_json, BackendCapabilities, BackendError, BackendFinishReason,
    BackendInferRequest, BackendInferResponse, BackendKind, InferenceBackendPort, JsonValue,
    ModelDescriptor, RgbImage,
};
use daehand::{
    derive_multi_sensory_ring_path, MultiSlotSensoryRing, SharedIpcRing, DEFAULT_SHARED_RING_SLOTS,
};
use daehanctl::apps::solace::SolaceBridgeState;
use daehanctl::apps::vlm::{
    parse_qwen_vl_grounding_boxes, parse_qwen_vl_grounding_points, smart_resize_grid, PixelBbox,
    PixelPoint, DEFAULT_VLM_MIN_PIXELS, VIT_GRID_FACTOR,
};
use daehanctl::openai_server::{
    handle_http_connection_v36, parse_serve_openai_args, run_openai_server, IpcRingOpenAiBackend,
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
        .join(format!("v36_vlm_test_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create .tmp test dir");
    dir
}

struct VisionRecordingBackend {
    supports_vision: bool,
    captured_images: Mutex<Vec<Vec<RgbImage>>>,
}

impl VisionRecordingBackend {
    fn new(supports_vision: bool) -> Self {
        Self { supports_vision, captured_images: Mutex::new(Vec::new()) }
    }
}

impl InferenceBackendPort for VisionRecordingBackend {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::NativeDaehan
    }

    fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError> {
        Ok(vec![ModelDescriptor {
            id: "qwen36-vl".to_owned(),
            display_name: "Qwen3.6-VL".to_owned(),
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
            supports_vision: self.supports_vision,
            supports_speculative: true,
            supports_ple: false,
            max_context_tokens: 32_768,
        }
    }

    fn infer(&self, req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError> {
        let imgs: Vec<RgbImage> = req.messages.iter().flat_map(|m| m.images.clone()).collect();
        self.captured_images.lock().unwrap().push(imgs);
        Ok(BackendInferResponse {
            model_id: req.model_id.clone(),
            content: r#"[{"bbox_2d":[250,200,750,800],"label":"target_cup"},{"point_2d":[500,500],"label":"center"}]"#.to_owned(),
            tool_calls: Vec::new(),
            finish_reason: BackendFinishReason::Stop,
            prompt_tokens: 96,
            completion_tokens: 24,
            elapsed_ms: 12.0,
            tokens_per_sec: 2000.0,
        })
    }

    fn health_check(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

struct EphemeralVlmServer {
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl EphemeralVlmServer {
    fn spawn(
        backend: Arc<dyn InferenceBackendPort>,
        ipc_backend: Option<Arc<IpcRingOpenAiBackend>>,
        sensory_ring_path: Option<PathBuf>,
    ) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
        listener.set_nonblocking(true).expect("nonblocking");
        let addr = listener.local_addr().expect("local_addr");
        let shutdown = Arc::new(AtomicBool::new(false));
        let default_model = Arc::new(RwLock::new("qwen36-vl".to_owned()));
        let req_counter = Arc::new(AtomicU64::new(1));
        let solace = Arc::new(SolaceBridgeState::new(None, None, true));
        let router = Arc::new(CascadeRouter::local_only());
        let admission = Arc::new(GatewayAdmissionControl::new(1, KvQuantMode::RhtInt8));

        let sd = Arc::clone(&shutdown);
        let handle = thread::spawn(move || {
            let mut workers = Vec::new();
            while !sd.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let b = Arc::clone(&backend);
                        let ib = ipc_backend.clone();
                        let sp = sensory_ring_path.clone();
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
                                ib.as_deref(),
                                sp.as_deref(),
                                dm.as_ref(),
                                rc.as_ref(),
                                sdf.as_ref(),
                                sl.as_ref(),
                                rt.as_ref(),
                                adm.as_ref(),
                                Duration::from_secs(5),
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

impl Drop for EphemeralVlmServer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn http_req(addr: SocketAddr, method: &str, path: &str, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).expect("connect");
    let _ = s.set_read_timeout(Some(Duration::from_secs(10)));
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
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

#[test]
fn v36_dual_camera_png_and_sensory_slots_resize_grounding_and_fail_closed_400() {
    let root = workspace_tmp_dir("dual_cam");
    let _guard = TempDirGuard(root.clone());

    // 1. Verify smart_resize_grid 32x32 alignment on 1080p and 4K camera frames
    let cam_4k = RgbImage::deterministic_test_pattern(3840, 2160, 5);
    let (resized_4k, meta_4k) =
        smart_resize_grid(&cam_4k, DEFAULT_VLM_MIN_PIXELS, 160_000).expect("resize 4k");
    assert_eq!((meta_4k.orig_w, meta_4k.orig_h), (3840, 2160));
    assert_eq!(resized_4k.width % VIT_GRID_FACTOR, 0);
    assert_eq!(resized_4k.height % VIT_GRID_FACTOR, 0);
    assert_eq!(meta_4k.merged_w * VIT_GRID_FACTOR, meta_4k.resized_w);
    assert_eq!(meta_4k.merged_h * VIT_GRID_FACTOR, meta_4k.resized_h);
    assert!(meta_4k.resized_w * meta_4k.resized_h <= 160_000);

    // 2. Publish real RGB24 frames to DHSENS02 `ext` and `wrist` sensory slots in `.tmp/`
    let sensory_path = root.join("sensory_multi.ring");
    let ring = MultiSlotSensoryRing::create_or_open_default(&sensory_path).expect("create ring");
    let img_ext = RgbImage::deterministic_test_pattern(8, 6, 11);
    let img_wrist = RgbImage::deterministic_test_pattern(6, 6, 29);
    ring.publish_rgb_image("ext", &img_ext, 100).expect("pub ext");
    ring.publish_rgb_image("wrist", &img_wrist, 101).expect("pub wrist");

    // 3. Real PNG base64 + sensory://ext + sensory://wrist over /v1/chat/completions, /v1/messages, /v1/responses
    let img_png = RgbImage::deterministic_test_pattern(4, 4, 41);
    let png_b64 = encode_base64(&img_png.to_png_rgb8_bytes());
    let png_uri = format!("data:image/png;base64,{png_b64}");

    let vlm_backend = Arc::new(VisionRecordingBackend::new(true));
    let srv = EphemeralVlmServer::spawn(vlm_backend.clone(), None, Some(sensory_path.clone()));

    let chat_body = format!(
        r#"{{"model":"qwen36-vl","messages":[{{"role":"user","content":[
            {{"type":"image_url","image_url":{{"url":"{png_uri}"}}}},
            {{"type":"image_url","image_url":{{"url":"sensory://ext"}}}},
            {{"type":"image_url","image_url":{{"url":"sensory://wrist"}}}},
            {{"type":"text","text":"Ground the target cup."}}
        ]}}]}}"#
    );
    let (c_chat, b_chat) = http_req(srv.addr, "POST", "/v1/chat/completions", &chat_body);
    assert_eq!(c_chat, 200, "chat failed: {b_chat}");
    let content = parse_json(&b_chat).unwrap()
        .get("choices").unwrap().as_array().unwrap()[0]
        .get("message").unwrap().get("content").and_then(JsonValue::as_str).unwrap().to_owned();
    let boxes = parse_qwen_vl_grounding_boxes(&content, 1920, 1080);
    assert_eq!(boxes.len(), 1);
    assert_eq!(boxes[0].pixel_bbox, PixelBbox { x1: 480, y1: 216, x2: 1440, y2: 864 });
    let pts = parse_qwen_vl_grounding_points(&content, 1920, 1080);
    assert_eq!(pts.len(), 1);
    assert_eq!(pts[0].pixel_point, PixelPoint { x: 960, y: 540 });

    // /v1/messages with PNG base64 + sensory://wrist
    let msg_body = format!(
        r#"{{"model":"qwen36-vl","max_tokens":32,"messages":[{{"role":"user","content":[
            {{"type":"image","source":{{"type":"base64","media_type":"image/png","data":"{png_b64}"}}}},
            {{"type":"image","source":{{"type":"sensory","slot":"wrist"}}}},
            {{"type":"text","text":"Check wrist cam."}}
        ]}}]}}"#
    );
    assert_eq!(http_req(srv.addr, "POST", "/v1/messages", &msg_body).0, 200);

    // /v1/responses with sensory://ext + PNG data URI
    let resp_body = format!(
        r#"{{"model":"qwen36-vl","input":[{{"role":"user","content":[
            {{"type":"input_image","image_url":"sensory://ext"}},
            {{"type":"input_image","image_url":"{png_uri}"}},
            {{"type":"input_text","text":"Inspect."}}
        ]}}]}}"#
    );
    assert_eq!(http_req(srv.addr, "POST", "/v1/responses", &resp_body).0, 200);

    let captured = vlm_backend.captured_images.lock().unwrap();
    assert_eq!(captured[0], vec![img_png.clone(), img_ext.clone(), img_wrist.clone()]);
    assert_eq!(captured[1], vec![img_png.clone(), img_wrist.clone()]);
    assert_eq!(captured[2], vec![img_ext.clone(), img_png.clone()]);

    // 4. Fail-closed 400 on remote https:// URL and unsupported MIME (image/jpeg) across all 3 endpoints
    let remote_chat = r#"{"model":"qwen36-vl","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/cam.png"}}]}]}"#;
    assert_eq!(http_req(srv.addr, "POST", "/v1/chat/completions", remote_chat).0, 400);
    let bad_mime_chat = format!(
        r#"{{"model":"qwen36-vl","messages":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"data:image/jpeg;base64,{png_b64}"}}}}]}}]}}"#
    );
    assert_eq!(http_req(srv.addr, "POST", "/v1/chat/completions", &bad_mime_chat).0, 400);
    let remote_msg = r#"{"model":"qwen36-vl","max_tokens":16,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":"https://example.com/a.png"}}]}]}"#;
    assert_eq!(http_req(srv.addr, "POST", "/v1/messages", remote_msg).0, 400);
    let remote_resp = r#"{"model":"qwen36-vl","input":[{"role":"user","content":[{"type":"input_image","image_url":"https://example.com/a.png"}]}]}"#;
    assert_eq!(http_req(srv.addr, "POST", "/v1/responses", remote_resp).0, 400);

    // 5. Text-only model (!supports_vision) rejects images fail-closed with 400 on all 3 routes
    let text_backend = Arc::new(VisionRecordingBackend::new(false));
    let srv_text = EphemeralVlmServer::spawn(text_backend, None, Some(sensory_path));
    assert_eq!(http_req(srv_text.addr, "POST", "/v1/chat/completions", &chat_body).0, 400);
    assert_eq!(http_req(srv_text.addr, "POST", "/v1/messages", &msg_body).0, 400);
    assert_eq!(http_req(srv_text.addr, "POST", "/v1/responses", &resp_body).0, 400);
}

#[test]
fn v36_ipc_ring_stages_multimodal_sensory_slots_and_propagates_timings_and_kv_free_pct() {
    let root = workspace_tmp_dir("ipc_vlm_telemetry");
    let _guard = TempDirGuard(root.clone());
    let ipc_ring_path = root.join("ipc.ring");
    let sensory_path = derive_multi_sensory_ring_path(&ipc_ring_path);

    let mut daemon_ring =
        SharedIpcRing::create_daemon(&ipc_ring_path, DEFAULT_SHARED_RING_SLOTS).expect("ipc ring");
    let daemon_stop = Arc::new(AtomicBool::new(false));
    let seen_slots = Arc::new(Mutex::new(Vec::<String>::new()));
    let seen_slot_imgs = Arc::new(Mutex::new(Vec::<RgbImage>::new()));

    // Spawn a minimal real SharedIpcRing responder thread reading DHFR prompt & sensory_multi.ring
    let stop_bg = Arc::clone(&daemon_stop);
    let ring_path_bg = ipc_ring_path.clone();
    let sensory_bg = sensory_path.clone();
    let slots_bg = Arc::clone(&seen_slots);
    let imgs_bg = Arc::clone(&seen_slot_imgs);
    let daemon_thread = thread::spawn(move || {
        let mut assembler: Option<IpcFrameAssembler> = None;
        while !stop_bg.load(Ordering::Acquire) {
            if let Ok(Some(msg)) = daemon_ring.daemon_try_consume_next() {
                if let Ok(frame) = IpcFramePacket::decode_from(&msg.payload) {
                    let asm = assembler.get_or_insert_with(|| {
                        IpcFrameAssembler::new(frame.header.msg_id, IpcFrameKind::Prompt)
                    });
                    if let Ok(true) = asm.push_frame(&frame) {
                        let (_, raw) = assembler.take().unwrap().finish().expect("finish frames");
                        let large = IpcLargePromptPayload::decode_bytes(&raw).expect("decode large");
                        *slots_bg.lock().unwrap() = large.sensory_slots.clone();
                        if !large.sensory_slots.is_empty() {
                            let sring = MultiSlotSensoryRing::open_existing_auto(&sensory_bg)
                                .expect("open staged sensory_multi.ring");
                            let imgs = sring
                                .read_rgb_images_for_slots(&large.sensory_slots)
                                .expect("read staged ipc slots");
                            *imgs_bg.lock().unwrap() = imgs;
                        }
                        let resp_payload = IpcLargeResponsePayload {
                            request_id: large.request_id,
                            prompt_tokens: 120,
                            completion_tokens: 30,
                            finish_reason_code: 1,
                            reflection_turns: 0,
                            tainted: false,
                            text_utf8: "Dual-camera IPC frame verified.".to_owned(),
                            tool_calls_json: String::new(),
                            timings: Some(TurnTimingsReport {
                                ttft_ms: 14.5,
                                prefill_tok_s: 1850.0,
                                decode_tok_s: 128.4,
                                spec_proposed: 24,
                                spec_accepted: 18,
                                gpu_hit_pct: 96.5,
                                sol_pct: 82.0,
                                cached_prompt_tokens: 84,
                                reasoning_tokens: 0,
                            }),
                            kv_free_pct: 73.25,
                        };
                        let encoded = resp_payload.encode_bytes().expect("encode resp");
                        let frames = encode_message_frames(
                            large.request_id,
                            IpcFrameKind::Response,
                            0,
                            &encoded,
                        )
                        .expect("frame resp");
                        let mut wire = vec![0u8; 4096];
                        let n = frames[0].encode_into(&mut wire).expect("wire");
                        daemon_ring
                            .daemon_publish_response(msg.slot_idx, msg.epoch, &wire[..n])
                            .expect("publish resp");
                    } else {
                        let _ = daemon_ring.daemon_publish_response(msg.slot_idx, msg.epoch, b"ACK");
                    }
                }
            } else {
                thread::sleep(Duration::from_millis(5));
            }
        }
        let _ = Path::new(&ring_path_bg);
    });

    let ipc_backend = Arc::new(IpcRingOpenAiBackend::new(
        ipc_ring_path.clone(),
        "daehan-resident",
    ));
    let dyn_backend: Arc<dyn InferenceBackendPort> = ipc_backend.clone();
    let srv = EphemeralVlmServer::spawn(dyn_backend, Some(ipc_backend.clone()), Some(sensory_path));

    let img1 = RgbImage::deterministic_test_pattern(4, 4, 7);
    let img2 = RgbImage::deterministic_test_pattern(6, 4, 13);
    let u1 = format!("data:image/png;base64,{}", encode_base64(&img1.to_png_rgb8_bytes()));
    let u2 = format!("data:image/bmp;base64,{}", encode_base64(&img2.to_bmp_24_bytes()));
    let body = format!(
        r#"{{"model":"daehan-resident","messages":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"{u1}"}}}},{{"type":"image_url","image_url":{{"url":"{u2}"}}}},{{"type":"text","text":"Compare cams."}}]}}]}}"#
    );
    let (code, resp_body) = http_req(srv.addr, "POST", "/v1/chat/completions", &body);
    assert_eq!(code, 200, "ipc multimodal failed: {resp_body}");

    // Verify staged sensory_slots and exact pixel round-trip
    assert_eq!(
        *seen_slots.lock().unwrap(),
        vec!["ipc_0".to_owned(), "ipc_1".to_owned()]
    );
    assert_eq!(*seen_slot_imgs.lock().unwrap(), vec![img1, img2]);

    // Verify timings + usage.prompt_tokens_details.cached_tokens propagated from IpcLargeResponsePayload!
    let v = parse_json(&resp_body).unwrap();
    assert_eq!(
        v.get("usage").unwrap().get("prompt_tokens_details").unwrap().get("cached_tokens").and_then(JsonValue::as_u64),
        Some(84)
    );
    assert_eq!(
        v.get("timings").unwrap().get("spec_accepted").and_then(JsonValue::as_u64),
        Some(18)
    );

    // Verify /v1/health reflects live kv_free_pct (73.25) from IpcRingOpenAiBackend!
    let (hc, hb) = http_req(srv.addr, "GET", "/v1/health", "");
    assert_eq!(hc, 200, "health body: {hb}");
    let hv = parse_json(&hb).unwrap();
    let kv_free = hv.get("kv_free_pct").and_then(JsonValue::as_f64).unwrap();
    assert!((kv_free - 73.25).abs() < 0.05, "expected kv_free_pct ~73.25, got {kv_free}");

    daemon_stop.store(true, Ordering::Release);
    daemon_thread.join().expect("join daemon responder");
}

#[test]
fn v36_anthropic_and_responses_multimodal_parsers_enforce_vision_and_tool_choice() {
    use daehan_core::ToolChoicePolicy;
    use daehanctl::agent_compat::parse_anthropic_messages_request_v36;
    use daehanctl::agent_compat_responses::parse_openai_responses_request_v36;

    let img = RgbImage::deterministic_test_pattern(4, 4, 11);
    let png_b64 = encode_base64(&img.to_png_rgb8_bytes());
    let bmp_b64 = encode_base64(&img.to_bmp_24_bytes());
    let ant_body = format!(
        r#"{{"model":"qwen4","tool_choice":{{"type":"tool","name":"status"}},"messages":[{{"role":"user","content":[{{"type":"image","source":{{"type":"base64","media_type":"image/png","data":"{png_b64}"}}}},{{"type":"image","source":{{"type":"base64","media_type":"image/bmp","data":"{bmp_b64}"}}}},{{"type":"text","text":"Inspect"}}]}}],"max_tokens":64}}"#
    );
    let (ant_req, stream) = parse_anthropic_messages_request_v36(&ant_body, "def", true, None).unwrap();
    assert!(!stream);
    assert_eq!(ant_req.messages[0].images.len(), 2);
    assert_eq!(ant_req.tool_choice, ToolChoicePolicy::Named("status".to_owned()));
    assert!(parse_anthropic_messages_request_v36(&ant_body, "def", false, None).is_err());
    let bad_ant_remote = r#"{"messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":"https://example.com/a.png"}}]}]}"#;
    assert!(parse_anthropic_messages_request_v36(bad_ant_remote, "def", true, None).is_err());

    let uri = format!("data:image/png;base64,{png_b64}");
    let resp_body = format!(
        r#"{{"model":"qwen4","tool_choice":"required","input":[{{"role":"user","content":[{{"type":"input_image","image_url":"{uri}"}},{{"type":"input_text","text":"Locate."}}]}}]}}"#
    );
    let (resp_req, _) = parse_openai_responses_request_v36(&resp_body, "def", true, None).unwrap();
    assert_eq!(resp_req.messages[0].images.len(), 1);
    assert_eq!(resp_req.tool_choice, ToolChoicePolicy::Required);
    assert!(parse_openai_responses_request_v36(&resp_body, "def", false, None).is_err());
    let bad_resp_remote = r#"{"input":[{"role":"user","content":[{"type":"input_image","image_url":"https://example.com/a.png"}]}]}"#;
    assert!(parse_openai_responses_request_v36(bad_resp_remote, "def", true, None).is_err());
}

#[test]
fn v36_serve_openai_reclaim_endpoint_idle_reclaim_secs_and_ple_cache_mib_multimodal_e2e() {
    use daehan_contract::{
        compute_hot_tensor_payload_crc32c, HotTensorDescriptor, HotTensorDtype, HotTensorRole,
        HotTensorRoleExt, HotWeightsHeader, ModelTopologySpec, PleQuantKind, HOT_LAYER_GLOBAL,
        HOT_TENSOR_DESCRIPTOR_SIZE, HOT_WEIGHTS_HEADER_SIZE, PLE_HEAD_DIM, PLE_TOTAL_HEADS,
    };
    use daehan_core::build_ple_layer_multipliers;
    use daehan_slab::{
        convert_safetensors_vision_to_daehan, emit_deterministic_vision_fixture,
        serialize_dhslab02_with_topology, write_dhple001_file, LayerSuperSlabBuildEntry,
        DEFAULT_MTP_HOT_FILENAME, DEFAULT_MTP_SLAB_FILENAME, DEFAULT_PLE_FILENAME,
    };
    use daehand::NativeDaehanBackend;

    let root = workspace_tmp_dir("reclaim_ple_cap_e2e");
    let _guard = TempDirGuard(root.clone());
    let hf_vis = root.join("hf_vis");
    let model_dir = root.join("daehan_mm_ple_reclaim");
    fs::create_dir_all(&hf_vis).unwrap();
    fs::create_dir_all(&model_dir).unwrap();

    // Build compact HC4 + 4096-row DHPLE001 (~311 KiB uncapped) + 1L MTP + 2L ViT model in .tmp/
    let (vocab_size, h_dim, i_dim) = (64usize, 64usize, 64usize);
    let (num_heads, num_kv_heads, head_dim, rotary_dim) = (2usize, 1usize, 32usize, 16usize);
    let (gqa_attn_dim, gqa_kv_dim) = (num_heads * head_dim, num_kv_heads * head_dim);
    let (experts_per_layer, hc_count, hc_lowrank) = (4usize, 4usize, 16usize);
    let hc_flat = hc_count * h_dim;
    let align64 = |v: usize| (v + 63) & !63;
    let fill_f32 = |n: usize, seed: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 4);
        let mut st = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A;
        for _ in 0..n {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            out.extend_from_slice(
                &((((st & 0xFFFF) as f32) / 32768.0 - 1.0) * 0.08).to_le_bytes(),
            );
        }
        out
    };
    let build_hot = |num_layers: usize, is_mtp: bool, seed_base: usize| -> Vec<u8> {
        let mut entries = Vec::new();
        let mut push = |l: u16, b: Option<HotTensorRole>, e: Option<HotTensorRoleExt>, eid: u32, r: usize, c: usize, sd: usize| {
            entries.push((l, b, e, eid, r, c, fill_f32(r * c, sd)));
        };
        if !is_mtp {
            push(HOT_LAYER_GLOBAL, Some(HotTensorRole::TokenEmbed), None, 0, vocab_size, h_dim, seed_base + 1);
            push(HOT_LAYER_GLOBAL, Some(HotTensorRole::LmHead), None, 0, vocab_size, h_dim, seed_base + 2);
        } else {
            push(HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::MtpPreNormEmbed), 0, h_dim, 1, seed_base + 6);
            push(HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::MtpPreNormHidden), 0, hc_flat, 1, seed_base + 7);
            push(HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::MtpFcEmbed), 0, h_dim, h_dim, seed_base + 8);
            push(HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::MtpFcHidden), 0, h_dim, h_dim, seed_base + 9);
        }
        push(HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::HcFinalNorm), 0, hc_flat, 1, seed_base + 3);
        push(HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::HcFinalMixDown), 0, hc_lowrank, hc_flat, seed_base + 4);
        push(HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::HcFinalMixUp), 0, hc_flat, hc_lowrank, seed_base + 5);
        for l in 0..num_layers as u16 {
            let s = seed_base + (l as usize + 1) * 100;
            for sub in 0..2u32 {
                let off = (sub as usize) * 4;
                push(l, None, Some(HotTensorRoleExt::HcNorm), sub, hc_flat, 1, s + off);
                push(l, None, Some(HotTensorRoleExt::HcMixDown), sub, hc_lowrank, hc_flat, s + off + 1);
                push(l, None, Some(HotTensorRoleExt::HcMixUp), sub, hc_flat, hc_lowrank, s + off + 2);
                push(l, None, Some(HotTensorRoleExt::HcBlockInject), sub, hc_count, hc_flat, s + off + 3);
            }
            if !is_mtp && l == 1 {
                push(l, None, Some(HotTensorRoleExt::PleKeyProj), 0, hc_flat, h_dim, s + 8);
                push(l, None, Some(HotTensorRoleExt::PleValueProj), 0, h_dim, h_dim, s + 9);
                push(l, None, Some(HotTensorRoleExt::PleConv1d), 0, hc_flat, 4, s + 10);
                push(l, None, Some(HotTensorRoleExt::PleNormConv), 0, hc_flat, 1, s + 11);
                push(l, None, Some(HotTensorRoleExt::PleNormKey), 0, hc_flat, 1, s + 12);
                push(l, None, Some(HotTensorRoleExt::PleNormQuery), 0, hc_flat, 1, s + 13);
            }
            push(l, Some(HotTensorRole::GqaQProj), None, 0, gqa_attn_dim, h_dim, s + 14);
            push(l, Some(HotTensorRole::GqaQGateProj), None, 0, gqa_attn_dim, h_dim, s + 15);
            push(l, Some(HotTensorRole::GqaKProj), None, 0, gqa_kv_dim, h_dim, s + 16);
            push(l, Some(HotTensorRole::GqaVProj), None, 0, gqa_kv_dim, h_dim, s + 17);
            push(l, Some(HotTensorRole::GqaQNorm), None, 0, head_dim, 1, s + 18);
            push(l, Some(HotTensorRole::GqaKNorm), None, 0, head_dim, 1, s + 19);
            push(l, Some(HotTensorRole::GqaOProj), None, 0, h_dim, gqa_attn_dim, s + 20);
            push(l, Some(HotTensorRole::MoeRouterGate), None, 0, experts_per_layer, h_dim, s + 21);
            for eid in 0..experts_per_layer as u32 {
                push(l, Some(HotTensorRole::HotExpertGate), None, eid, i_dim, h_dim, s + 30 + eid as usize);
                push(l, Some(HotTensorRole::HotExpertUp), None, eid, i_dim, h_dim, s + 40 + eid as usize);
                push(l, Some(HotTensorRole::HotExpertDown), None, eid, h_dim, i_dim, s + 50 + eid as usize);
            }
        }
        let tc = entries.len();
        let hdr = HotWeightsHeader::new(
            vocab_size as u32, num_layers as u16, 1, h_dim as u32, i_dim as u32,
            num_heads as u16, num_kv_heads as u16, head_dim as u16, rotary_dim as u16,
            1, 2, 16, 4, experts_per_layer as u16, 2, 10_000.0, 1, tc as u32,
        )
        .with_abi_version_v3();
        let mut cursor = align64(HOT_WEIGHTS_HEADER_SIZE + tc * HOT_TENSOR_DESCRIPTOR_SIZE);
        let mut descs = Vec::with_capacity(tc);
        let mut spans = Vec::with_capacity(tc);
        for (l, b, e, eid, r, c, data) in entries {
            let off = cursor;
            cursor = align64(cursor + data.len());
            let crc = compute_hot_tensor_payload_crc32c(&data, &[]);
            let d = match (b, e) {
                (Some(role), None) => HotTensorDescriptor::new(l, role, HotTensorDtype::F32, eid, r as u32, c as u32, off as u64, data.len() as u64, 0, 0, crc),
                (None, Some(role)) => HotTensorDescriptor::new_ext(l, role, HotTensorDtype::F32, eid, r as u32, c as u32, off as u64, data.len() as u64, 0, 0, crc),
                _ => unreachable!(),
            };
            descs.push(d);
            spans.push((off, data));
        }
        let mut img = vec![0u8; cursor];
        img[..HOT_WEIGHTS_HEADER_SIZE].copy_from_slice(&hdr.to_le_bytes());
        for (idx, d) in descs.iter().enumerate() {
            let o = HOT_WEIGHTS_HEADER_SIZE + idx * HOT_TENSOR_DESCRIPTOR_SIZE;
            img[o..o + HOT_TENSOR_DESCRIPTOR_SIZE].copy_from_slice(&d.to_le_bytes());
        }
        for (off, data) in spans {
            img[off..off + data.len()].copy_from_slice(&data);
        }
        img
    };

    fs::write(model_dir.join("model.daehan-hot"), build_hot(2, false, 10)).unwrap();
    fs::write(model_dir.join(DEFAULT_MTP_HOT_FILENAME), build_hot(1, true, 5000)).unwrap();
    let topo = ModelTopologySpec {
        hidden_dim: h_dim as u32,
        intermediate_dim: i_dim as u32,
        ..ModelTopologySpec::default_for_experts(experts_per_layer as u32)
    };
    let trunk_slab = serialize_dhslab02_with_topology(
        &[LayerSuperSlabBuildEntry::new(false, &[]), LayerSuperSlabBuildEntry::new(false, &[])],
        experts_per_layer as u32, 0, 0.5, 0, topo,
    )
    .unwrap();
    fs::write(model_dir.join("model.daehan-slab"), trunk_slab.as_slice()).unwrap();
    let mtp_slab = serialize_dhslab02_with_topology(
        &[LayerSuperSlabBuildEntry::new(false, &[])],
        experts_per_layer as u32, 0, 0.5, 0, topo,
    )
    .unwrap();
    fs::write(model_dir.join(DEFAULT_MTP_SLAB_FILENAME), mtp_slab.as_slice()).unwrap();

    // 16 heads * 256 rows = 4096 rows (~311 KiB uncapped NF4_G32 W-TinyLFU cache)
    let mut head_sizes = [256u64; PLE_TOTAL_HEADS];
    let mut head_offsets = [0u64; PLE_TOTAL_HEADS];
    let mut acc = 0u64;
    for h in 0..PLE_TOTAL_HEADS {
        head_offsets[h] = acc;
        head_sizes[h] = 256;
        acc += 256;
    }
    let ple_rows = vec![[0.01f32; PLE_HEAD_DIM]; acc as usize];
    write_dhple001_file(
        &model_dir.join(DEFAULT_PLE_FILENAME), PleQuantKind::Nf4G32, 1, 16, 256, 0,
        vocab_size as u32, build_ple_layer_multipliers(1, 2), head_sizes, head_offsets, &ple_rows,
    )
    .unwrap();

    let mut vocab = vec![
        "\"<|endoftext|>\":0".to_owned(), "\"<|im_start|>\":1".to_owned(),
        "\"<|im_end|>\":2".to_owned(), "\"<think>\":3".to_owned(),
        "\"</think>\":4".to_owned(), "\"<|vision_start|>\":5".to_owned(),
        "\"<|vision_end|>\":6".to_owned(), "\"<|image_pad|>\":7".to_owned(),
    ];
    let chars = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .";
    for (idx, &ch) in chars.iter().take(vocab_size - 8).enumerate() {
        vocab.push(format!("\"{}\":{}", ch as char, idx + 8));
    }
    let tok_json = format!(
        "{{\"added_tokens\":[{{\"id\":0,\"content\":\"<|endoftext|>\",\"special\":true}},{{\"id\":1,\"content\":\"<|im_start|>\",\"special\":true}},{{\"id\":2,\"content\":\"<|im_end|>\",\"special\":true}},{{\"id\":3,\"content\":\"<think>\",\"special\":true}},{{\"id\":4,\"content\":\"</think>\",\"special\":true}},{{\"id\":5,\"content\":\"<|vision_start|>\",\"special\":true}},{{\"id\":6,\"content\":\"<|vision_end|>\",\"special\":true}},{{\"id\":7,\"content\":\"<|image_pad|>\",\"special\":true}}],\"model\":{{\"vocab\":{{{}}},\"merges\":[]}}}}",
        vocab.join(",")
    );
    fs::write(model_dir.join("tokenizer.json"), tok_json).unwrap();
    emit_deterministic_vision_fixture(&hf_vis, 2, h_dim).unwrap();
    convert_safetensors_vision_to_daehan(&hf_vis, &model_dir).unwrap();

    // 1. Direct NativeDaehanBackend verify: uncapped ~311 KiB vs `--ple-cache-mib 0.01` (<= 16 KiB)
    //    plus lightweight `reclaim_cold_slab_pages()` and full `reclaim_memory()`
    {
        let uncapped = NativeDaehanBackend::load_with_runtime_options(
            &model_dir, true, 512, 12.0, KvQuantMode::RhtInt8, None,
        )
        .expect("load uncapped");
        assert!(uncapped.ple_cache_allocated_bytes() >= 250 * 1024);

        let capped = NativeDaehanBackend::load_with_runtime_options(
            &model_dir, true, 512, 12.0, KvQuantMode::RhtInt8, Some(0.01),
        )
        .expect("load capped");
        assert_eq!(capped.ple_cache_mib(), Some(0.01));
        let capped_boot_bytes = capped.ple_cache_allocated_bytes();
        assert!(
            capped_boot_bytes > 0 && capped_boot_bytes <= 16 * 1024,
            "expected capped PLE cache <= 16 KiB, got {capped_boot_bytes} B"
        );
        let cold_rep = capped.reclaim_cold_slab_pages().expect("reclaim_cold_slab_pages");
        assert!(cold_rep.slab_reclaimed);
        assert_eq!(cold_rep.ple_bytes_after, capped_boot_bytes, "idle slab reclaim keeps warm PLE");
        let full_rep = capped.reclaim_memory().expect("reclaim_memory");
        assert!(full_rep.slab_reclaimed);
        assert_eq!(full_rep.ple_bytes_after, 0);
    }

    // 2. CLI parser & real `run_openai_server` end-to-end test with `--ple-cache-mib 0.01` and
    //    `--idle-reclaim-secs 1` + `POST /v1/reclaim` + multimodal turns before and after reclaim!
    assert!(parse_serve_openai_args(&["--ple-cache-mib".to_owned(), "-1".to_owned()]).is_err());
    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let bind_addr = probe.local_addr().unwrap();
    drop(probe);

    let cli_args = vec![
        "--bind".to_owned(),
        bind_addr.to_string(),
        "--model-dir".to_owned(),
        model_dir.to_string_lossy().into_owned(),
        "--sim".to_owned(),
        "--max-seq-len".to_owned(),
        "512".to_owned(),
        "--ple-cache-mib".to_owned(),
        "0.01".to_owned(),
        "--idle-reclaim-secs".to_owned(),
        "1".to_owned(),
    ];
    let cfg = parse_serve_openai_args(&cli_args).expect("parse serve-openai args");
    assert_eq!(cfg.ple_cache_mib, Some(0.01));
    assert_eq!(cfg.idle_reclaim_secs, 1);

    let shutdown = Arc::new(AtomicBool::new(false));
    let sd_srv = Arc::clone(&shutdown);
    let srv_thread = thread::spawn(move || run_openai_server(&cfg, sd_srv));

    // Wait for /v1/health ready
    for _ in 0..100 {
        if let Ok(mut s) = TcpStream::connect(bind_addr) {
            let _ = s.write_all(b"GET /v1/health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
            let mut r = String::new();
            let _ = s.read_to_string(&mut r);
            if r.contains("200 OK") {
                break;
            }
        }
        thread::sleep(Duration::from_millis(20));
    }

    let img = RgbImage::deterministic_test_pattern(32, 32, 23);
    let png_uri = format!("data:image/png;base64,{}", encode_base64(&img.to_png_rgb8_bytes()));
    let mm_body = format!(
        r#"{{"model":"default","max_tokens":4,"temperature":0.0,"messages":[{{"role":"user","content":[
            {{"type":"image_url","image_url":{{"url":"{png_uri}"}}}},
            {{"type":"text","text":"Check frame."}}
        ]}}]}}"#
    );

    // Multimodal turn 1 (before reclaim)
    let (c1, b1) = http_req(bind_addr, "POST", "/v1/chat/completions", &mm_body);
    assert_eq!(c1, 200, "mm turn 1 failed: {b1}");
    let out1 = parse_json(&b1).unwrap()
        .get("choices").unwrap().as_array().unwrap()[0]
        .get("message").unwrap().get("content").and_then(JsonValue::as_str).unwrap().to_owned();

    // Explicit `POST /v1/reclaim` -> 200 OK JSON with slab_reclaimed=true & ple_bytes_after=0
    let (cr, br) = http_req(bind_addr, "POST", "/v1/reclaim", "{}");
    assert_eq!(cr, 200, "POST /v1/reclaim failed: {br}");
    let rv = parse_json(&br).expect("valid reclaim JSON");
    assert_eq!(rv.get("status").and_then(JsonValue::as_str), Some("ok"));
    assert_eq!(rv.get("reclaimed"), Some(&JsonValue::Bool(true)));
    assert_eq!(rv.get("slab_reclaimed"), Some(&JsonValue::Bool(true)));
    assert!(rv.get("vq_chunks_freed").and_then(JsonValue::as_u64).is_some());
    assert_eq!(rv.get("ple_bytes_after").and_then(JsonValue::as_u64), Some(0));

    // Multimodal turn 2 (immediately after POST /v1/reclaim -> wake re-expands capped PLE & matches!)
    let (c2, b2) = http_req(bind_addr, "POST", "/v1/chat/completions", &mm_body);
    assert_eq!(c2, 200, "mm turn 2 after reclaim failed: {b2}");
    let out2 = parse_json(&b2).unwrap()
        .get("choices").unwrap().as_array().unwrap()[0]
        .get("message").unwrap().get("content").and_then(JsonValue::as_str).unwrap().to_owned();
    assert_eq!(out1, out2, "deterministic multimodal output must be invariant across /v1/reclaim");

    // Wait > 1.0s idle so `--idle-reclaim-secs 1` background thread reclaims cold DHSLAB02 pages,
    // then run Multimodal turn 3 to verify post-idle-reclaim multimodal inference!
    thread::sleep(Duration::from_millis(1200));
    let (c3, b3) = http_req(bind_addr, "POST", "/v1/chat/completions", &mm_body);
    assert_eq!(c3, 200, "mm turn 3 after idle auto-reclaim failed: {b3}");
    let out3 = parse_json(&b3).unwrap()
        .get("choices").unwrap().as_array().unwrap()[0]
        .get("message").unwrap().get("content").and_then(JsonValue::as_str).unwrap().to_owned();
    assert_eq!(out1, out3, "deterministic multimodal output must be invariant across idle reclaim");

    let (cs, _) = http_req(bind_addr, "POST", "/v1/shutdown", "{}");
    assert_eq!(cs, 200);
    let (_addr, served) = srv_thread.join().expect("join server").expect("server clean exit");
    assert!(served >= 4);
}
