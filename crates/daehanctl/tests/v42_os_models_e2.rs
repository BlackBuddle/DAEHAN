#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! E2 integration tests for DAEHAN v4.2 `/v1/os/models*` Model Hub HTTP routes
//! (registry list, recursive scan, header-only inspect, serialized background import/convert
//! queue + `409 conversion_busy`, pin, metadata-only `DELETE` preserving disk files, `422`
//! validation, and `/ui/models.js` static allowlist over loopback HTTP).

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};
use std::time::{Duration, Instant};

use daehan_contract::{GgmlType, KvQuantMode, GGUF_VERSION_V3};
use daehan_core::{
    json_escape_str, parse_json, BackendCapabilities, BackendError, BackendInferRequest,
    BackendInferResponse, BackendKind, InferenceBackendPort, JsonValue, ModelDescriptor,
};
use daehan_slab::{
    build_synthetic_gguf_bytes, emit_deterministic_4l_fixture, emit_deterministic_vision_fixture,
    emit_synthetic_qwen4_hf_fixture, SyntheticGgufSpec,
};
use daehanctl::apps::solace::SolaceBridgeState;
use daehanctl::openai_server::{handle_http_connection_v42, SaebyeokGatewaySecurity};
use daehanctl::openai_wire::GatewayAdmissionControl;
use daehanctl::os_bus_http::{handle_os_bus_http_request, OsBusState};
use daehanctl::os_settings_http::{handle_ui_console_request, is_ui_console_path};
use daehanctl::providers::CascadeRouter;

static ENV_LOCK: Mutex<()> = Mutex::new(());
static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn unique_tmp_dir(tag: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = PathBuf::from(".tmp").join(format!(
        "v42_os_models_e2_{tag}_{}_{seq}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create tmp dir");
    dir
}

struct EnvVarGuard {
    key: &'static str,
    prev: Option<std::ffi::OsString>,
}
impl EnvVarGuard {
    fn set(key: &'static str, val: &Path) -> Self {
        let prev = std::env::var_os(key);
        std::env::set_var(key, val);
        Self { key, prev }
    }
}
impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        match &self.prev {
            Some(v) => std::env::set_var(self.key, v),
            None => std::env::remove_var(self.key),
        }
    }
}

struct NoopBackend;
impl InferenceBackendPort for NoopBackend {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::NativeDaehan
    }
    fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError> {
        Ok(vec![])
    }
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities::default()
    }
    fn infer(&self, _req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError> {
        Err(BackendError::BackendUnavailable("noop".to_owned()))
    }
    fn health_check(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

fn make_state(tmp: &Path) -> OsBusState {
    let mut state = OsBusState::desktop_default();
    state.os_settings_path = tmp.join("os_settings.json");
    state.idle_budget_path = tmp.join("idle_budget.json");
    state.v42.models.registry_path = tmp.join("registry.json");
    state
}

fn send_loopback_http(os_bus: &OsBusState, raw_req: &[u8]) -> Vec<u8> {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local_addr");
    let req_bytes = raw_req.to_vec();
    let client_h = std::thread::spawn(move || {
        let mut client = TcpStream::connect(addr).expect("connect");
        client.write_all(&req_bytes).expect("write req");
        client.flush().expect("flush");
        let mut resp = Vec::new();
        client.read_to_end(&mut resp).expect("read resp");
        resp
    });
    let (srv_stream, _) = listener.accept().expect("accept");
    let backend = NoopBackend;
    let def_model = RwLock::new("daehan-test".to_owned());
    let counter = AtomicU64::new(1);
    let shutdown = AtomicBool::new(false);
    let solace = SolaceBridgeState::new(None, None, true);
    let router = CascadeRouter::local_only();
    let admission = GatewayAdmissionControl::new(1, KvQuantMode::RhtInt8);
    let security = SaebyeokGatewaySecurity::desktop_default();
    handle_http_connection_v42(
        srv_stream,
        &backend,
        None,
        None,
        None,
        &def_model,
        &counter,
        &shutdown,
        &solace,
        &router,
        &admission,
        Duration::from_secs(2),
        &security,
        os_bus,
    )
    .expect("handle_http_connection_v42");
    client_h.join().expect("client join")
}

fn poll_job_until_done(state: &OsBusState, job_id: u64, timeout: Duration) -> JsonValue {
    let start = Instant::now();
    loop {
        let (code, body) = handle_os_bus_http_request(state, "GET", "/v1/os/models/jobs", "").unwrap();
        assert_eq!(code, 200, "jobs poll failed: {body}");
        let j = parse_json(&body).expect("valid jobs json");
        let jobs = j.get("jobs").and_then(JsonValue::as_array).expect("jobs array");
        let found = jobs
            .iter()
            .find(|item| item.get("job_id").and_then(JsonValue::as_u64) == Some(job_id))
            .expect("job present")
            .clone();
        let status = found.get("status").and_then(JsonValue::as_str).unwrap_or("");
        if status == "completed" || status == "failed" {
            let busy = j.get("busy") == Some(&JsonValue::Bool(true));
            if !busy {
                return found;
            }
        }
        assert!(start.elapsed() < timeout, "timed out waiting for job {job_id}: {body}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn write_tiny_gguf(path: &Path) {
    let bytes = build_synthetic_gguf_bytes(&SyntheticGgufSpec {
        version: GGUF_VERSION_V3,
        arch: "llama".to_owned(),
        name: "tiny-llama-q4".to_owned(),
        num_layers: 2,
        hidden_dim: 256,
        intermediate_dim: 256,
        num_heads: 4,
        num_kv_heads: 2,
        experts_per_layer: 0,
        active_top_k: 0,
        weight_type: GgmlType::Iq4Xs,
        include_tokenizer: true,
    });
    std::fs::write(path, bytes).expect("write tiny gguf");
}

#[test]
fn test_os_models_inspect_import_scan_pin_delete_preserves_disk_files() {
    let tmp = unique_tmp_dir("lifecycle");
    let _guard = TempDirGuard(tmp.clone());
    let state = make_state(&tmp);

    // 1. Empty GET /v1/os/models
    let (c0, b0) = handle_os_bus_http_request(&state, "GET", "/v1/os/models", "").unwrap();
    assert_eq!(c0, 200);
    let j0 = parse_json(&b0).unwrap();
    assert_eq!(j0.get("entries").and_then(JsonValue::as_array).unwrap().len(), 0);
    assert_eq!(j0.get("active_jobs").and_then(JsonValue::as_array).unwrap().len(), 0);
    assert_eq!(j0.get("pinned_model_id"), Some(&JsonValue::Null));

    // 2. Emit deterministic 4L HF fixture and inspect header-only
    let hf_4l_dir = tmp.join("hf_4l_fixture");
    let _ = emit_deterministic_4l_fixture(&hf_4l_dir).expect("emit 4l fixture");
    let inspect_req = format!("{{\"path\":{}}}", json_escape_str(&hf_4l_dir.to_string_lossy()));
    let (ci, bi) = handle_os_bus_http_request(&state, "POST", "/v1/os/models/inspect", &inspect_req).unwrap();
    assert_eq!(ci, 200, "inspect failed: {bi}");
    let ji = parse_json(&bi).unwrap();
    assert_eq!(ji.get("valid"), Some(&JsonValue::Bool(true)));
    assert_eq!(ji.get("format").and_then(JsonValue::as_str), Some("safetensors"));
    assert_eq!(ji.get("num_layers").and_then(JsonValue::as_u64), Some(4));
    assert_eq!(ji.get("experts_per_layer").and_then(JsonValue::as_u64), Some(8));

    // Corrupt existing file -> 200 with valid: false
    let bad_file = tmp.join("corrupt.gguf");
    std::fs::write(&bad_file, b"NOT_A_GGUF_HEADER_AT_ALL_123456").unwrap();
    let bad_req = format!("{{\"path\":{}}}", json_escape_str(&bad_file.to_string_lossy()));
    let (cb, bb) = handle_os_bus_http_request(&state, "POST", "/v1/os/models/inspect", &bad_req).unwrap();
    assert_eq!(cb, 200);
    let jb = parse_json(&bb).unwrap();
    assert_eq!(jb.get("valid"), Some(&JsonValue::Bool(false)));

    // 3. POST /v1/os/models/import on 4L fixture -> 202 Accepted -> poll -> completed + auto-registered
    let out_4l_dir = tmp.join("models_root").join("qwen36-4l-iq4");
    let import_body = format!(
        "{{\"input_path\":{},\"output_dir\":{},\"kind\":\"llm\",\"mode\":\"native\",\"weight_quant\":\"iq4_xs\",\"trunk_quant\":\"mixed_q4k\",\"hot_ratio\":0.25,\"register\":true}}",
        json_escape_str(&hf_4l_dir.to_string_lossy()),
        json_escape_str(&out_4l_dir.to_string_lossy()),
    );
    let (c_imp, b_imp) = handle_os_bus_http_request(&state, "POST", "/v1/os/models/import", &import_body).unwrap();
    assert_eq!(c_imp, 202, "expected 202 Accepted, got {c_imp}: {b_imp}");
    let j_imp = parse_json(&b_imp).unwrap();
    assert_eq!(j_imp.get("status").and_then(JsonValue::as_str), Some("running"));
    let job_id = j_imp.get("job_id").and_then(JsonValue::as_u64).unwrap();

    let done = poll_job_until_done(&state, job_id, Duration::from_secs(60));
    assert_eq!(done.get("status").and_then(JsonValue::as_str), Some("completed"), "job failed: {done:?}");
    assert!(done.get("summary").and_then(JsonValue::as_str).is_some());
    assert!(out_4l_dir.join("model.daehan-hot").is_file());
    assert!(out_4l_dir.join("model.daehan-slab").is_file());

    // Confirm auto-registered in GET /v1/os/models
    let (cl, bl) = handle_os_bus_http_request(&state, "GET", "/v1/os/models", "").unwrap();
    assert_eq!(cl, 200);
    let jl = parse_json(&bl).unwrap();
    assert_eq!(jl.get("pinned_model_id").and_then(JsonValue::as_str), Some("qwen36-4l-iq4"));
    assert_eq!(jl.get("entries").and_then(JsonValue::as_array).unwrap().len(), 1);

    // 4. Add a real GGUF file under models_root and test POST /v1/os/models/scan
    let gguf_dir = tmp.join("models_root").join("gguf_pack");
    std::fs::create_dir_all(&gguf_dir).unwrap();
    let gguf_path = gguf_dir.join("tiny-llama-iq4.gguf");
    write_tiny_gguf(&gguf_path);

    let scan_req = format!("{{\"dir\":{}}}", json_escape_str(&tmp.join("models_root").to_string_lossy()));
    let (cs, bs) = handle_os_bus_http_request(&state, "POST", "/v1/os/models/scan", &scan_req).unwrap();
    assert_eq!(cs, 200, "scan failed: {bs}");
    let js = parse_json(&bs).unwrap();
    assert_eq!(js.get("discovered_count").and_then(JsonValue::as_u64), Some(2));

    // Inspect the GGUF file directly
    let gguf_inspect_req = format!("{{\"path\":{}}}", json_escape_str(&gguf_path.to_string_lossy()));
    let (cg, bg) = handle_os_bus_http_request(&state, "POST", "/v1/os/models/inspect", &gguf_inspect_req).unwrap();
    assert_eq!(cg, 200);
    let jg = parse_json(&bg).unwrap();
    assert_eq!(jg.get("valid"), Some(&JsonValue::Bool(true)));
    assert_eq!(jg.get("format").and_then(JsonValue::as_str), Some("gguf"));

    // 5. POST /v1/os/models/pin to switch default pinned model to GGUF entry
    let (cp, bp) = handle_os_bus_http_request(&state, "POST", "/v1/os/models/pin", r#"{"id":"tiny-llama-iq4"}"#).unwrap();
    assert_eq!(cp, 200, "pin failed: {bp}");
    let jp = parse_json(&bp).unwrap();
    assert_eq!(jp.get("pinned_model_id").and_then(JsonValue::as_str), Some("tiny-llama-iq4"));

    // Pin unknown ID -> 404
    let (cp404, _) = handle_os_bus_http_request(&state, "POST", "/v1/os/models/pin", r#"{"id":"nonexistent-id"}"#).unwrap();
    assert_eq!(cp404, 404);

    // 6. DELETE /v1/os/models?id=... via full loopback HTTP — MUST remove metadata ONLY and NEVER delete disk files!
    let raw_del = b"DELETE /v1/os/models?id=qwen36-4l-iq4 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
    let resp_del = send_loopback_http(&state, raw_del);
    let resp_del_str = String::from_utf8_lossy(&resp_del);
    assert!(resp_del_str.starts_with("HTTP/1.1 200 OK"), "got: {resp_del_str}");
    assert!(resp_del_str.contains("\"removed_id\":\"qwen36-4l-iq4\""));
    assert!(resp_del_str.contains("\"files_deleted\":false"));

    // CRITICAL SAFETY INVARIANT: on-disk model files MUST STILL EXIST untouched!
    assert!(out_4l_dir.join("model.daehan-hot").is_file(), "DHHOT002 file must NEVER be deleted!");
    assert!(out_4l_dir.join("model.daehan-slab").is_file(), "DHSLAB02 file must NEVER be deleted!");

    // Confirm removed from registry, and second DELETE returns 404
    let (cl2, bl2) = handle_os_bus_http_request(&state, "GET", "/v1/os/models", "").unwrap();
    assert_eq!(cl2, 200);
    let jl2 = parse_json(&bl2).unwrap();
    assert_eq!(jl2.get("entries").and_then(JsonValue::as_array).unwrap().len(), 1);
    let (cd404, _) = handle_os_bus_http_request(&state, "DELETE", "/v1/os/models?id=qwen36-4l-iq4", "").unwrap();
    assert_eq!(cd404, 404);
}

#[test]
fn test_os_models_import_409_busy_vision_and_loopback_202() {
    let tmp = unique_tmp_dir("busy_vision");
    let _guard = TempDirGuard(tmp.clone());
    let state = make_state(&tmp);

    // Emit Qwen4 fixture (heavier than 4L so concurrent POST deterministically hits 409 conversion_busy)
    let q4_hf = tmp.join("hf_qwen4");
    let _ = emit_synthetic_qwen4_hf_fixture(&q4_hf).expect("emit qwen4");
    let q4_out_1 = tmp.join("out_q4_1");
    let q4_out_2 = tmp.join("out_q4_2");

    let req1 = format!(
        "{{\"input_path\":{},\"output_dir\":{},\"kind\":\"llm\",\"mode\":\"native\",\"weight_quant\":\"iq4_xs\",\"register\":true}}",
        json_escape_str(&q4_hf.to_string_lossy()),
        json_escape_str(&q4_out_1.to_string_lossy()),
    );
    let req2 = format!(
        "{{\"input_path\":{},\"output_dir\":{},\"kind\":\"llm\",\"mode\":\"native\",\"weight_quant\":\"iq4_xs\",\"register\":true}}",
        json_escape_str(&q4_hf.to_string_lossy()),
        json_escape_str(&q4_out_2.to_string_lossy()),
    );

    // Trigger first import over loopback TCP and verify HTTP/1.1 202 Accepted status line!
    let http_req = format!(
        "POST /v1/os/models/import HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{req1}",
        req1.len()
    );
    let raw_202 = send_loopback_http(&state, http_req.as_bytes());
    let raw_202_str = String::from_utf8_lossy(&raw_202);
    assert!(raw_202_str.starts_with("HTTP/1.1 202 Accepted"), "got: {raw_202_str}");

    // Immediately fire second import -> MUST return 409 conversion_busy while job 1 is running
    let (c_busy, b_busy) = handle_os_bus_http_request(&state, "POST", "/v1/os/models/import", &req2).unwrap();
    assert_eq!(c_busy, 409, "expected 409 conversion_busy, got {c_busy}: {b_busy}");
    assert!(b_busy.contains("conversion_busy"), "expected conversion_busy in {b_busy}");

    // Wait for job 1 to finish and confirm lock is released
    let done1 = poll_job_until_done(&state, 1, Duration::from_secs(60));
    assert_eq!(done1.get("status").and_then(JsonValue::as_str), Some("completed"), "job 1 failed: {done1:?}");

    // Vision fixture import (kind: "vision") after lock release -> 202 -> completed
    let vis_hf = tmp.join("hf_vision");
    let vis_out = tmp.join("out_vision");
    let _ = emit_deterministic_vision_fixture(&vis_hf, 2, 256).expect("emit vision fixture");
    let vis_req = format!(
        "{{\"input_path\":{},\"output_dir\":{},\"kind\":\"vision\",\"register\":true}}",
        json_escape_str(&vis_hf.to_string_lossy()),
        json_escape_str(&vis_out.to_string_lossy()),
    );
    let (cv, bv) = handle_os_bus_http_request(&state, "POST", "/v1/os/models/import", &vis_req).unwrap();
    assert_eq!(cv, 202, "vision import failed: {bv}");
    let jv = parse_json(&bv).unwrap();
    let vis_job_id = jv.get("job_id").and_then(JsonValue::as_u64).unwrap();
    let done_vis = poll_job_until_done(&state, vis_job_id, Duration::from_secs(30));
    assert_eq!(done_vis.get("status").and_then(JsonValue::as_str), Some("completed"), "vision job failed: {done_vis:?}");
    assert!(vis_out.join("model.daehan-vis").is_file());
}

#[test]
fn test_os_models_validation_422_and_ui_models_js_allowlist() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = unique_tmp_dir("val_ui");
    let _dir_guard = TempDirGuard(tmp.clone());
    let state = make_state(&tmp);

    let existing_file = tmp.join("dummy.txt");
    std::fs::write(&existing_file, b"hello").unwrap();
    let missing = tmp.join("does_not_exist");

    // 422 checks on scan
    for body in [
        r#"{}"#.to_owned(),
        r#"{"dir":""}"#.to_owned(),
        r#"{"dir":"bad\u0000path"}"#.to_owned(),
        format!("{{\"dir\":{}}}", json_escape_str(&missing.to_string_lossy())),
        format!("{{\"dir\":{}}}", json_escape_str(&existing_file.to_string_lossy())),
    ] {
        let (c, b) = handle_os_bus_http_request(&state, "POST", "/v1/os/models/scan", &body).unwrap();
        assert_eq!(c, 422, "scan expected 422 for {body}, got {c}: {b}");
    }

    // 422 checks on inspect
    for body in [
        r#"{}"#.to_owned(),
        r#"{"path":""}"#.to_owned(),
        r#"{"path":"bad\u0000path"}"#.to_owned(),
        format!("{{\"path\":{}}}", json_escape_str(&missing.to_string_lossy())),
    ] {
        let (c, b) = handle_os_bus_http_request(&state, "POST", "/v1/os/models/inspect", &body).unwrap();
        assert_eq!(c, 422, "inspect expected 422 for {body}, got {c}: {b}");
    }

    // 422 checks on import
    let ok_in = json_escape_str(&tmp.to_string_lossy());
    let ok_out = json_escape_str(&tmp.join("out_x").to_string_lossy());
    let bad_file_out = json_escape_str(&existing_file.to_string_lossy());
    for body in [
        r#"{}"#.to_owned(),
        format!("{{\"input_path\":{},\"output_dir\":{ok_out}}}", json_escape_str(&missing.to_string_lossy())),
        format!("{{\"input_path\":{ok_in},\"output_dir\":\"\"}}"),
        format!("{{\"input_path\":{ok_in},\"output_dir\":{bad_file_out}}}"),
        format!("{{\"input_path\":{ok_in},\"output_dir\":{ok_out},\"kind\":\"audio\"}}"),
        format!("{{\"input_path\":{ok_in},\"output_dir\":{ok_out},\"mode\":\"gpu_only\"}}"),
        format!("{{\"input_path\":{ok_in},\"output_dir\":{ok_out},\"weight_quant\":\"fp4\"}}"),
        format!("{{\"input_path\":{ok_in},\"output_dir\":{ok_out},\"trunk_quant\":\"q2_k\"}}"),
        format!("{{\"input_path\":{ok_in},\"output_dir\":{ok_out},\"ple_quant\":\"f16\"}}"),
        format!("{{\"input_path\":{ok_in},\"output_dir\":{ok_out},\"hot_ratio\":1.5}}"),
        format!("{{\"input_path\":{ok_in},\"output_dir\":{ok_out},\"hot_ratio\":-0.1}}"),
        format!("{{\"input_path\":{ok_in},\"output_dir\":{ok_out},\"virtual_moe_experts\":2,\"virtual_moe_topk\":4}}"),
    ] {
        let (c, b) = handle_os_bus_http_request(&state, "POST", "/v1/os/models/import", &body).unwrap();
        assert_eq!(c, 422, "import expected 422 for {body}, got {c}: {b}");
    }

    // 422 checks on DELETE missing id & pin missing id & 405 methods
    let (cd, _) = handle_os_bus_http_request(&state, "DELETE", "/v1/os/models", "").unwrap();
    assert_eq!(cd, 422);
    let (cp, _) = handle_os_bus_http_request(&state, "POST", "/v1/os/models/pin", "{}").unwrap();
    assert_eq!(cp, 422);
    let (cm, _) = handle_os_bus_http_request(&state, "POST", "/v1/os/models/jobs", "{}").unwrap();
    assert_eq!(cm, 405);

    // Static UI allowlist for /ui/models.js & /models.js
    let ui_dir = tmp.join("ui_dir");
    std::fs::create_dir_all(&ui_dir).unwrap();
    std::fs::write(ui_dir.join("models.js"), b"/* daehan models hub */\n").unwrap();
    let _ui_env = EnvVarGuard::set("DAEHAN_UI_DIR", &ui_dir);

    assert!(is_ui_console_path("/ui/models.js"));
    assert!(is_ui_console_path("/models.js"));

    for p in ["/ui/models.js", "/models.js"] {
        let (st, ct, cc, bytes) = handle_ui_console_request("GET", p).expect("models.js allowlisted");
        assert_eq!(st, 200);
        assert_eq!(ct, "application/javascript; charset=utf-8");
        assert_eq!(cc, "no-store");
        assert!(bytes.starts_with(b"/* daehan models hub */"));
    }

    let raw_js = send_loopback_http(&state, b"GET /ui/models.js HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    let raw_js_str = String::from_utf8_lossy(&raw_js);
    assert!(raw_js_str.starts_with("HTTP/1.1 200 OK"), "got: {raw_js_str}");
    assert!(raw_js_str.contains("Content-Type: application/javascript; charset=utf-8"));
    assert!(raw_js_str.contains("Cache-Control: no-store"));
    assert!(raw_js_str.contains("daehan models hub"));
}
