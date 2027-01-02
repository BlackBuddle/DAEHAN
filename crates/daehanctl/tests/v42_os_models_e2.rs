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
use daehanctl::apps::saebyeok::{required_scope_for_route, RouteScopeRequirement, SCOPE_ADMIN};
use daehanctl::apps::solace::SolaceBridgeState;
use daehanctl::openai_server::{handle_http_connection_v42, SaebyeokGatewaySecurity};
use daehanctl::openai_wire::GatewayAdmissionControl;
use daehanctl::os_bus_http::{handle_os_bus_http_request, OsBusState};
use daehanctl::os_bus_http_v42::load_user_idle_budget_from_path;
use daehanctl::os_events_http::MAX_OS_EVENT_ENTRIES;
use daehanctl::os_fs_browse_http::MAX_FS_BROWSE_ENTRIES;
use daehanctl::os_model_delete::compute_model_size_bytes;
use daehanctl::os_settings_http::{handle_ui_console_request, is_ui_console_path};
use daehanctl::providers::CascadeRouter;

static ENV_LOCK: Mutex<()> = Mutex::new(());
static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }

fn unique_tmp_dir(tag: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = PathBuf::from(".tmp").join(format!("v42_os_models_e2_{tag}_{}_{seq}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create tmp dir");
    dir
}

struct EnvVarGuard { key: &'static str, prev: Option<std::ffi::OsString> }
impl EnvVarGuard {
    fn set(key: &'static str, val: &Path) -> Self { let prev = std::env::var_os(key); std::env::set_var(key, val); Self { key, prev } }
    fn unset(key: &'static str) -> Self { let prev = std::env::var_os(key); std::env::remove_var(key); Self { key, prev } }
}
impl Drop for EnvVarGuard {
    fn drop(&mut self) { match &self.prev { Some(v) => std::env::set_var(self.key, v), None => std::env::remove_var(self.key) } }
}

struct NoopBackend;
impl InferenceBackendPort for NoopBackend {
    fn backend_kind(&self) -> BackendKind { BackendKind::NativeDaehan }
    fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError> { Ok(vec![]) }
    fn capabilities(&self) -> BackendCapabilities { BackendCapabilities::default() }
    fn infer(&self, _req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError> { Err(BackendError::BackendUnavailable("noop".to_owned())) }
    fn hot_swap_model(&self, model_dir: &str) -> Result<ModelDescriptor, BackendError> {
        let id = Path::new(model_dir).file_stem().and_then(|s| s.to_str()).unwrap_or("loaded-model").to_owned();
        Ok(ModelDescriptor { id: id.clone(), display_name: id, backend: BackendKind::NativeDaehan, arch_spec: None, capabilities: BackendCapabilities::default(), quantization_label: "test".to_owned() })
    }
    fn unload_model(&self) -> Result<(), BackendError> { Ok(()) }
    fn health_check(&self) -> Result<(), BackendError> { Ok(()) }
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
    let (backend, def_model, counter, shutdown) = (NoopBackend, RwLock::new("daehan-test".to_owned()), AtomicU64::new(1), AtomicBool::new(false));
    let (solace, router, admission, security) = (SolaceBridgeState::new(None, None, true), CascadeRouter::local_only(), GatewayAdmissionControl::new(1, KvQuantMode::RhtInt8), SaebyeokGatewaySecurity::desktop_default());
    handle_http_connection_v42(srv_stream, &backend, None, None, None, &def_model, &counter, &shutdown, &solace, &router, &admission, Duration::from_secs(2), &security, os_bus).expect("handle_http_connection_v42");
    client_h.join().expect("client join")
}

fn poll_job_until_done(state: &OsBusState, job_id: u64, timeout: Duration) -> JsonValue {
    let start = Instant::now();
    loop {
        let (code, body) = handle_os_bus_http_request(state, "GET", "/v1/os/models/jobs", "").unwrap();
        assert_eq!(code, 200, "jobs poll failed: {body}");
        let j = parse_json(&body).expect("valid jobs json");
        let found = j.get("jobs").and_then(JsonValue::as_array).expect("jobs array").iter()
            .find(|item| item.get("job_id").and_then(JsonValue::as_u64) == Some(job_id)).expect("job present").clone();
        let status = found.get("status").and_then(JsonValue::as_str).unwrap_or("");
        if (status == "completed" || status == "failed") && j.get("busy") != Some(&JsonValue::Bool(true)) { return found; }
        assert!(start.elapsed() < timeout, "timed out waiting for job {job_id}: {body}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn write_tiny_gguf(path: &Path) {
    let bytes = build_synthetic_gguf_bytes(&SyntheticGgufSpec {
        version: GGUF_VERSION_V3, arch: "llama".to_owned(), name: "tiny-llama-q4".to_owned(),
        num_layers: 2, hidden_dim: 256, intermediate_dim: 256, num_heads: 4, num_kv_heads: 2,
        experts_per_layer: 0, active_top_k: 0, weight_type: GgmlType::Iq4Xs, include_tokenizer: true,
    });
    std::fs::write(path, bytes).expect("write tiny gguf");
}

fn create_test_dir_link(target: &Path, link: &Path) -> bool {
    #[cfg(unix)]
    { std::os::unix::fs::symlink(target, link).is_ok() }
    #[cfg(windows)]
    {
        std::os::windows::fs::symlink_dir(target, link).is_ok()
            || std::process::Command::new("cmd").args(["/C", "mklink", "/J"]).arg(link).arg(target).output().is_ok_and(|o| o.status.success())
    }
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

    let req1 = format!("{{\"input_path\":{},\"output_dir\":{},\"kind\":\"llm\",\"mode\":\"native\",\"weight_quant\":\"iq4_xs\",\"register\":true}}", json_escape_str(&q4_hf.to_string_lossy()), json_escape_str(&q4_out_1.to_string_lossy()));
    let req2 = format!("{{\"input_path\":{},\"output_dir\":{},\"kind\":\"llm\",\"mode\":\"native\",\"weight_quant\":\"iq4_xs\",\"register\":true}}", json_escape_str(&q4_hf.to_string_lossy()), json_escape_str(&q4_out_2.to_string_lossy()));

    // Trigger first import over loopback TCP and verify HTTP/1.1 202 Accepted status line!
    let http_req = format!("POST /v1/os/models/import HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{req1}", req1.len());
    let raw_202 = send_loopback_http(&state, http_req.as_bytes());
    let raw_202_str = String::from_utf8_lossy(&raw_202);
    assert!(raw_202_str.starts_with("HTTP/1.1 202 Accepted"), "got: {raw_202_str}");

    // Immediately fire second import -> MUST return 409 conversion_busy while job 1 is running
    let (c_busy, b_busy) = handle_os_bus_http_request(&state, "POST", "/v1/os/models/import", &req2).unwrap();
    assert_eq!(c_busy, 409, "expected 409 conversion_busy, got {c_busy}: {b_busy}");
    assert!(b_busy.contains("conversion_busy"), "expected conversion_busy in {b_busy}");

    // While job 1 is running against q4_out_1, physical delete of that output path MUST return 409 model_in_use_by_job!
    register_raw_entry(&state, "q4-active-job", &q4_out_1, true);
    let (c_inuse, b_inuse) = handle_os_bus_http_request(&state, "DELETE", "/v1/os/models?id=q4-active-job&delete_files=true&confirm_id=q4-active-job", "").unwrap();
    assert_eq!(c_inuse, 409, "expected 409 model_in_use_by_job, got {c_inuse}: {b_inuse}");
    assert!(b_inuse.contains("model_in_use_by_job"), "got: {b_inuse}");

    // Wait for job 1 to finish and confirm lock is released
    let done1 = poll_job_until_done(&state, 1, Duration::from_secs(60));
    assert_eq!(done1.get("status").and_then(JsonValue::as_str), Some("completed"), "job 1 failed: {done1:?}");

    // Vision fixture import (kind: "vision") after lock release -> 202 -> completed
    let (vis_hf, vis_out) = (tmp.join("hf_vision"), tmp.join("out_vision"));
    let _ = emit_deterministic_vision_fixture(&vis_hf, 2, 256).expect("emit vision fixture");
    let vis_req = format!("{{\"input_path\":{},\"output_dir\":{},\"kind\":\"vision\",\"register\":true}}", json_escape_str(&vis_hf.to_string_lossy()), json_escape_str(&vis_out.to_string_lossy()));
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

    // 422 checks on scan & inspect
    for body in [r#"{}"#.to_owned(), r#"{"dir":""}"#.to_owned(), r#"{"dir":"bad\u0000path"}"#.to_owned(),
        format!("{{\"dir\":{}}}", json_escape_str(&missing.to_string_lossy())),
        format!("{{\"dir\":{}}}", json_escape_str(&existing_file.to_string_lossy()))] {
        let (c, b) = handle_os_bus_http_request(&state, "POST", "/v1/os/models/scan", &body).unwrap();
        assert_eq!(c, 422, "scan expected 422 for {body}, got {c}: {b}");
    }
    for body in [r#"{}"#.to_owned(), r#"{"path":""}"#.to_owned(), r#"{"path":"bad\u0000path"}"#.to_owned(),
        format!("{{\"path\":{}}}", json_escape_str(&missing.to_string_lossy()))] {
        let (c, b) = handle_os_bus_http_request(&state, "POST", "/v1/os/models/inspect", &body).unwrap();
        assert_eq!(c, 422, "inspect expected 422 for {body}, got {c}: {b}");
    }

    // 422 checks on import
    let (ok_in, ok_out, bad_file_out) = (json_escape_str(&tmp.to_string_lossy()), json_escape_str(&tmp.join("out_x").to_string_lossy()), json_escape_str(&existing_file.to_string_lossy()));
    for body in [
        r#"{}"#.to_owned(), format!("{{\"input_path\":{},\"output_dir\":{ok_out}}}", json_escape_str(&missing.to_string_lossy())),
        format!("{{\"input_path\":{ok_in},\"output_dir\":\"\"}}"), format!("{{\"input_path\":{ok_in},\"output_dir\":{bad_file_out}}}"),
        format!("{{\"input_path\":{ok_in},\"output_dir\":{ok_out},\"kind\":\"audio\"}}"), format!("{{\"input_path\":{ok_in},\"output_dir\":{ok_out},\"mode\":\"gpu_only\"}}"),
        format!("{{\"input_path\":{ok_in},\"output_dir\":{ok_out},\"weight_quant\":\"fp4\"}}"), format!("{{\"input_path\":{ok_in},\"output_dir\":{ok_out},\"trunk_quant\":\"q2_k\"}}"),
        format!("{{\"input_path\":{ok_in},\"output_dir\":{ok_out},\"ple_quant\":\"f16\"}}"), format!("{{\"input_path\":{ok_in},\"output_dir\":{ok_out},\"hot_ratio\":1.5}}"),
        format!("{{\"input_path\":{ok_in},\"output_dir\":{ok_out},\"hot_ratio\":-0.1}}"), format!("{{\"input_path\":{ok_in},\"output_dir\":{ok_out},\"virtual_moe_experts\":2,\"virtual_moe_topk\":4}}"),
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

    // Static UI allowlist for /ui/console_ext.js & /console_ext.js
    std::fs::write(ui_dir.join("console_ext.js"), b"/* daehan console ext */\n").unwrap();
    assert!(is_ui_console_path("/ui/console_ext.js") && is_ui_console_path("/console_ext.js"));
    for p in ["/ui/console_ext.js", "/console_ext.js"] {
        let (st, ct, cc, bytes) = handle_ui_console_request("GET", p).expect("console_ext.js allowlisted");
        assert_eq!((st, ct, cc), (200, "application/javascript; charset=utf-8", "no-store"));
        assert!(bytes.starts_with(b"/* daehan console ext */"));
    }
    let raw_ext = String::from_utf8_lossy(&send_loopback_http(&state, b"GET /ui/console_ext.js HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")).into_owned();
    assert!(raw_ext.starts_with("HTTP/1.1 200 OK") && raw_ext.contains("daehan console ext"), "got: {raw_ext}");
}

fn register_raw_entry(state: &OsBusState, model_id: &str, path: &Path, is_dir: bool) {
    let mut manifest = daehanctl::model_registry::load_registry(&state.v42.models.registry_path).unwrap();
    let entry = daehan_contract::ModelRegistryEntry {
        model_id: model_id.to_owned(), family: "llama".to_owned(),
        source_format: if is_dir { daehan_contract::ModelSourceFormat::DhHotV3W4 } else { daehan_contract::ModelSourceFormat::GgufMmapQ4 },
        path: path.to_string_lossy().into_owned(),
        arch_spec: daehan_contract::ModelArchSpec::dense_llama3_like("llama", 2, 256, 256, 1024),
        min_vram_mib: 64, min_ram_mib: 512, header_crc32c: 0x1234_5678,
    };
    manifest.models.insert(model_id.to_owned(), entry);
    let _ = daehanctl::model_registry::save_registry(&state.v42.models.registry_path, &manifest).unwrap();
}

#[test]
fn test_w1_four_layer_safe_disk_model_delete_and_active_sync() {
    let tmp = unique_tmp_dir("safe_delete");
    let _guard = TempDirGuard(tmp.clone());
    let state = make_state(&tmp);

    let (auth_root, outside_root) = (tmp.join("authorized_models"), tmp.join("outside_models"));
    std::fs::create_dir_all(&auth_root).unwrap();
    std::fs::create_dir_all(&outside_root).unwrap();
    state.v42.models.add_authorized_root(auth_root.clone());

    let gguf_ok = auth_root.join("ok-llama.gguf");
    write_tiny_gguf(&gguf_ok);
    let gguf_expected_bytes = std::fs::symlink_metadata(&gguf_ok).unwrap().len();
    assert!(gguf_expected_bytes > 0);

    let dir_ok = auth_root.join("ok-dhhot-dir");
    std::fs::create_dir_all(&dir_ok).unwrap();
    std::fs::write(dir_ok.join("model.daehan-hot"), vec![0xAAu8; 4096]).unwrap();
    std::fs::write(dir_ok.join("model.daehan-slab"), vec![0xBBu8; 8192]).unwrap();
    std::fs::write(dir_ok.join("config.json"), b"{}").unwrap();
    let dir_expected_bytes = compute_model_size_bytes(&dir_ok);
    assert_eq!(dir_expected_bytes, 4096 + 8192 + 2);

    let gguf_outside = outside_root.join("outside-llama.gguf");
    write_tiny_gguf(&gguf_outside);

    let dir_sleep = auth_root.join("sleep-protected-dir");
    std::fs::create_dir_all(&dir_sleep).unwrap();
    std::fs::write(dir_sleep.join("model.daehan-hot"), vec![1u8; 1024]).unwrap();
    std::fs::write(dir_sleep.join("model.daehan-slab"), vec![2u8; 2048]).unwrap();
    std::fs::write(dir_sleep.join("model.daehan-sleep"), vec![3u8; 512]).unwrap();

    let dir_pin_toml = auth_root.join("toml-protected-dir");
    std::fs::create_dir_all(&dir_pin_toml).unwrap();
    std::fs::write(dir_pin_toml.join("model.daehan-hot"), vec![4u8; 1024]).unwrap();
    std::fs::write(dir_pin_toml.join("models.toml"), b"[models]\n").unwrap();

    let dir_unexpected = auth_root.join("unexpected-file-dir");
    std::fs::create_dir_all(&dir_unexpected).unwrap();
    std::fs::write(dir_unexpected.join("model.daehan-hot"), vec![1u8; 1024]).unwrap();
    std::fs::write(dir_unexpected.join("personal_notes.txt"), b"keep me").unwrap();

    for (id, p, is_d) in [
        ("ok-llama", &gguf_ok, false), ("ok-dhhot-dir", &dir_ok, true),
        ("outside-llama", &gguf_outside, false), ("sleep-protected-dir", &dir_sleep, true),
        ("toml-protected-dir", &dir_pin_toml, true), ("unexpected-file-dir", &dir_unexpected, true),
    ] { register_raw_entry(&state, id, p, is_d); }

    // GET /v1/os/models exposes model_size_bytes, authorized_roots, active_model_id, disk_free_hint
    let (cl, bl) = handle_os_bus_http_request(&state, "GET", "/v1/os/models", "").unwrap();
    assert_eq!(cl, 200);
    let jl = parse_json(&bl).unwrap();
    assert!(jl.get("authorized_roots").and_then(JsonValue::as_array).is_some_and(|a| !a.is_empty()));
    assert_eq!(jl.get("active_model_id"), Some(&JsonValue::Null));
    assert_eq!(jl.get("active_model_path"), Some(&JsonValue::Null));
    assert!(jl.as_object().unwrap().contains_key("disk_free_hint"));
    let ok_entry = jl.get("entries").and_then(JsonValue::as_array).unwrap().iter()
        .find(|e| e.get("model_id").and_then(JsonValue::as_str) == Some("ok-llama")).unwrap();
    assert_eq!(ok_entry.get("model_size_bytes").and_then(JsonValue::as_u64), Some(gguf_expected_bytes));

    // L1: delete_files=true missing/wrong confirm_id -> 422 confirm_id_mismatch (0 B deleted)
    for path in ["/v1/os/models?id=ok-llama&delete_files=true", "/v1/os/models?id=ok-llama&delete_files=true&confirm_id=wrong-id"] {
        let (c, b) = handle_os_bus_http_request(&state, "DELETE", path, "").unwrap();
        assert_eq!(c, 422, "expected 422 for {path}, got {c}: {b}");
        assert!(b.contains("confirm_id_mismatch") && gguf_ok.is_file());
    }

    // L2: Loopback POST /v1/models/load syncs active_model -> DELETE returns 409 model_currently_loaded!
    let load_body = format!("{{\"model_dir\":{}}}", json_escape_str(&gguf_ok.to_string_lossy()));
    let load_http = format!("POST /v1/models/load HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{load_body}", load_body.len());
    assert!(String::from_utf8_lossy(&send_loopback_http(&state, load_http.as_bytes())).starts_with("HTTP/1.1 200 OK"));
    assert_eq!(state.v42.models.active_model().0.as_deref(), Some("ok-llama"));
    let (c409, b409) = handle_os_bus_http_request(&state, "DELETE", "/v1/os/models?id=ok-llama&delete_files=true&confirm_id=ok-llama", "").unwrap();
    assert_eq!(c409, 409);
    assert!(b409.contains("model_currently_loaded") && gguf_ok.is_file());

    // Loopback POST /v1/models/unload clears active model
    assert!(String::from_utf8_lossy(&send_loopback_http(&state, b"POST /v1/models/unload HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\n\r\n{}")).starts_with("HTTP/1.1 200 OK"));
    assert_eq!(state.v42.models.active_model().0, None);

    // L2: Saebyeok profile blocks physical delete with 403 saebyeok_model_pin_protected
    let mut saeb = OsBusState::saebyeok_default();
    saeb.os_settings_path = tmp.join("saeb_settings.json");
    saeb.idle_budget_path = tmp.join("saeb_idle.json");
    saeb.v42.models.registry_path = tmp.join("saeb_registry.json");
    saeb.v42.models.add_authorized_root(auth_root.clone());
    register_raw_entry(&saeb, "ok-llama", &gguf_ok, false);
    let (csaeb, bsaeb) = handle_os_bus_http_request(&saeb, "DELETE", "/v1/os/models?id=ok-llama&delete_files=true&confirm_id=ok-llama", "").unwrap();
    assert_eq!(csaeb, 403);
    assert!(bsaeb.contains("saebyeok_model_pin_protected") && gguf_ok.is_file());

    // L3: Outside authorized root -> 403 path_outside_authorized_root
    let (cout, bout) = handle_os_bus_http_request(&state, "DELETE", "/v1/os/models?id=outside-llama&delete_files=true&confirm_id=outside-llama", "").unwrap();
    assert_eq!(cout, 403);
    assert!(bout.contains("path_outside_authorized_root") && gguf_outside.is_file());

    // L3: model.daehan-sleep & models.toml -> 403 protected_sleep_artifact (0 files deleted!)
    let (csleep, bsleep) = handle_os_bus_http_request(&state, "DELETE", "/v1/os/models?id=sleep-protected-dir&delete_files=true&confirm_id=sleep-protected-dir", "").unwrap();
    assert_eq!(csleep, 403);
    assert!(bsleep.contains("protected_sleep_artifact") && dir_sleep.join("model.daehan-hot").is_file() && dir_sleep.join("model.daehan-slab").is_file() && dir_sleep.join("model.daehan-sleep").is_file());

    let (ctoml, btoml) = handle_os_bus_http_request(&state, "DELETE", "/v1/os/models?id=toml-protected-dir&delete_files=true&confirm_id=toml-protected-dir", "").unwrap();
    assert_eq!(ctoml, 403);
    assert!(btoml.contains("protected_sleep_artifact") && dir_pin_toml.join("model.daehan-hot").is_file() && dir_pin_toml.join("models.toml").is_file());

    // L3: Unexpected non-model file -> 403 unexpected_file_in_model_dir (0 files deleted!)
    let (cunexp, bunexp) = handle_os_bus_http_request(&state, "DELETE", "/v1/os/models?id=unexpected-file-dir&delete_files=true&confirm_id=unexpected-file-dir", "").unwrap();
    assert_eq!(cunexp, 403);
    assert!(bunexp.contains("unexpected_file_in_model_dir") && dir_unexpected.join("model.daehan-hot").is_file() && dir_unexpected.join("personal_notes.txt").is_file());

    // L3: Symlink (Unix) or Symlink/NTFS Junction (Windows) -> 403 symlink_traversal_forbidden (0 files deleted!)
    let sym_target_dir = outside_root.join("real_secret_dir");
    std::fs::create_dir_all(&sym_target_dir).unwrap();
    std::fs::write(sym_target_dir.join("model.daehan-hot"), vec![9u8; 512]).unwrap();
    let sym_link = auth_root.join("evil-link-dir");
    let link_ok = create_test_dir_link(&sym_target_dir, &sym_link);
    assert!(link_ok, "must create symlink or NTFS junction for L3 security test");
    register_raw_entry(&state, "evil-link-dir", &sym_link, true);
    let (csym, bsym) = handle_os_bus_http_request(&state, "DELETE", "/v1/os/models?id=evil-link-dir&delete_files=true&confirm_id=evil-link-dir", "").unwrap();
    assert_eq!(csym, 403, "expected 403 symlink, got {csym}: {bsym}");
    assert!(bsym.contains("symlink_traversal_forbidden"), "got: {bsym}");
    assert!(sym_target_dir.join("model.daehan-hot").is_file(), "symlink/junction target must remain untouched");
    let _ = std::fs::remove_dir(&sym_link).or_else(|_| std::fs::remove_file(&sym_link));

    // L4: Valid single-file GGUF delete via query params -> 200 with exact freed_bytes & file gone!
    let (cok1, bok1) = handle_os_bus_http_request(&state, "DELETE", "/v1/os/models?id=ok-llama&delete_files=true&confirm_id=ok-llama", "").unwrap();
    assert_eq!(cok1, 200, "got {cok1}: {bok1}");
    let jok1 = parse_json(&bok1).unwrap();
    assert_eq!(jok1.get("removed"), Some(&JsonValue::Bool(true)));
    assert_eq!(jok1.get("files_deleted"), Some(&JsonValue::Bool(true)));
    assert_eq!(jok1.get("freed_bytes").and_then(JsonValue::as_u64), Some(gguf_expected_bytes));
    assert!(!gguf_ok.exists());

    // L4: Valid DHHOT002 directory delete via JSON body fallback -> 200 with exact freed_bytes & dir gone!
    let (cok2, bok2) = handle_os_bus_http_request(&state, "DELETE", "/v1/os/models", r#"{"id":"ok-dhhot-dir","delete_files":true,"confirm_id":"ok-dhhot-dir"}"#).unwrap();
    assert_eq!(cok2, 200, "got {cok2}: {bok2}");
    let jok2 = parse_json(&bok2).unwrap();
    assert_eq!(jok2.get("removed"), Some(&JsonValue::Bool(true)));
    assert_eq!(jok2.get("files_deleted"), Some(&JsonValue::Bool(true)));
    assert_eq!(jok2.get("freed_bytes").and_then(JsonValue::as_u64), Some(dir_expected_bytes));
    assert!(!dir_ok.exists());
}

#[test]
fn test_w1_game_mode_shortcut_and_bounded_os_events() {
    let tmp = unique_tmp_dir("game_events");
    let _guard = TempDirGuard(tmp.clone());
    let state = make_state(&tmp);

    assert_eq!(handle_os_bus_http_request(&state, "POST", "/v1/os/arbiter", r#"{"reserve_pct":35.0}"#).unwrap().0, 200);
    let (cg0, bg0) = handle_os_bus_http_request(&state, "GET", "/v1/os/game-mode", "").unwrap();
    assert_eq!(cg0, 200);
    let jg0 = parse_json(&bg0).unwrap();
    assert_eq!(jg0.get("enabled"), Some(&JsonValue::Bool(false)));
    assert!((jg0.get("active_reserve_pct").and_then(JsonValue::as_f64).unwrap() - 35.0).abs() < 1e-6);

    // POST /v1/os/game-mode enabled:true -> saves 35.0, applies 80.0 to idle_budget.json & arbiter
    let (cg1, bg1) = handle_os_bus_http_request(&state, "POST", "/v1/os/game-mode", r#"{"enabled":true}"#).unwrap();
    assert_eq!(cg1, 200, "game-mode enable failed: {bg1}");
    let jg1 = parse_json(&bg1).unwrap();
    assert_eq!(jg1.get("enabled"), Some(&JsonValue::Bool(true)));
    assert!((jg1.get("active_reserve_pct").and_then(JsonValue::as_f64).unwrap() - 80.0).abs() < 1e-6);
    assert!((jg1.get("saved_pre_game_reserve_pct").and_then(JsonValue::as_f64).unwrap() - 35.0).abs() < 1e-6);
    assert!((load_user_idle_budget_from_path(&state.idle_budget_path).reserve_pct - 80.0).abs() < 1e-6);
    assert!((state.arbiter.lock().unwrap().idle_budget.reserve_pct - 80.0).abs() < 1e-6);

    // Re-enabling preserves saved_pre_game_reserve_pct (35.0), then disabling restores 35.0!
    let (cg1b, bg1b) = handle_os_bus_http_request(&state, "POST", "/v1/os/game-mode", r#"{"enabled":true}"#).unwrap();
    assert_eq!(cg1b, 200);
    assert!((parse_json(&bg1b).unwrap().get("saved_pre_game_reserve_pct").and_then(JsonValue::as_f64).unwrap() - 35.0).abs() < 1e-6);

    let (cg2, bg2) = handle_os_bus_http_request(&state, "POST", "/v1/os/game-mode", r#"{"enabled":false}"#).unwrap();
    assert_eq!(cg2, 200, "game-mode disable failed: {bg2}");
    let jg2 = parse_json(&bg2).unwrap();
    assert_eq!(jg2.get("enabled"), Some(&JsonValue::Bool(false)));
    assert!((jg2.get("active_reserve_pct").and_then(JsonValue::as_f64).unwrap() - 35.0).abs() < 1e-6);
    assert!((load_user_idle_budget_from_path(&state.idle_budget_path).reserve_pct - 35.0).abs() < 1e-6);
    assert!((state.arbiter.lock().unwrap().idle_budget.reserve_pct - 35.0).abs() < 1e-6);

    // Invalid body -> 422; settings update & reset emit events
    assert_eq!(handle_os_bus_http_request(&state, "POST", "/v1/os/game-mode", r#"{"enabled":"yes"}"#).unwrap().0, 422);
    assert_eq!(handle_os_bus_http_request(&state, "POST", "/v1/os/settings", r#"{"language":"ko"}"#).unwrap().0, 200);
    assert_eq!(handle_os_bus_http_request(&state, "POST", "/v1/os/settings/reset", "").unwrap().0, 200);

    // GET /v1/os/events returns structured Korean events & enforces bounded 64-entry cap
    let (ce, be) = handle_os_bus_http_request(&state, "GET", "/v1/os/events", "").unwrap();
    assert_eq!(ce, 200);
    let je = parse_json(&be).unwrap();
    let evs = je.get("events").and_then(JsonValue::as_array).unwrap();
    assert_eq!(je.get("count").and_then(JsonValue::as_u64), Some(evs.len() as u64));
    assert!(evs.len() >= 4, "expected game-mode + settings events, got {be}");
    for ev in evs {
        assert!(ev.get("seq").and_then(JsonValue::as_u64).unwrap_or(0) >= 1);
        assert!(ev.get("ts_unix_s").and_then(JsonValue::as_u64).is_some());
        assert!(ev.get("level").and_then(JsonValue::as_str).is_some() && ev.get("category").and_then(JsonValue::as_str).is_some());
        assert!(!ev.get("message_ko").and_then(JsonValue::as_str).unwrap_or("").is_empty());
        assert!(!ev.get("recovery_hint_ko").and_then(JsonValue::as_str).unwrap_or("").is_empty());
    }
    for idx in 0..80u64 { state.v42.events.push("info", "test", format!("이벤트 #{idx}"), "힌트"); }
    let (ce2, be2) = handle_os_bus_http_request(&state, "GET", "/v1/os/events", "").unwrap();
    assert_eq!(ce2, 200);
    let je2 = parse_json(&be2).unwrap();
    assert_eq!(je2.get("count").and_then(JsonValue::as_u64), Some(MAX_OS_EVENT_ENTRIES as u64));
    assert_eq!(je2.get("events").and_then(JsonValue::as_array).unwrap().len(), MAX_OS_EVENT_ENTRIES);
}

#[test]
fn test_w15_os_fs_browse_filters_hints_truncation_symlinks_and_mkdir() {
    let _env_lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = unique_tmp_dir("fs_browse");
    let _guard = TempDirGuard(tmp.clone());
    let (fake_home, models_dir, auth_root, outside_dir) = (
        tmp.join("fake_home"), tmp.join("models_dir"), tmp.join("auth_root"), tmp.join("outside_dir"),
    );
    for d in [&fake_home, &models_dir, &auth_root, &outside_dir] { std::fs::create_dir_all(d).unwrap(); }
    let _h1 = EnvVarGuard::set("HOME", &fake_home);
    let _h2 = EnvVarGuard::set("USERPROFILE", &fake_home);
    let _m1 = EnvVarGuard::set("DAEHAN_MODELS_DIR", &models_dir);

    let state = make_state(&tmp);
    state.v42.models.add_authorized_root(auth_root.clone());

    // Populate models_dir with folders, model hints, plain files, and a symlink/junction.
    let (dir_hot, dir_hf, dir_plain) = (models_dir.join("Zeta_hot"), models_dir.join("alpha_hf"), models_dir.join("beta_plain"));
    for d in [&dir_hot, &dir_hf, &dir_plain] { std::fs::create_dir_all(d).unwrap(); }
    std::fs::write(dir_hot.join("model.daehan-hot"), b"hot").unwrap();
    std::fs::write(dir_hf.join("config.json"), b"{}").unwrap();
    std::fs::write(models_dir.join("A_model.gguf"), b"gguf-bytes").unwrap();
    std::fs::write(models_dir.join("weights.safetensors"), b"st").unwrap();
    std::fs::write(models_dir.join("model.daehan-hot"), b"hotfile").unwrap();
    std::fs::write(models_dir.join("notes.txt"), b"hello").unwrap();
    let link_dir = models_dir.join("evil_link");
    let link_target = outside_dir.join("secret_dir");
    std::fs::create_dir_all(link_target.join("nested")).unwrap();
    assert!(create_test_dir_link(&link_target, &link_dir), "create symlink/junction");

    // 1. Default path uses $DAEHAN_MODELS_DIR when path is omitted, sorted folders-first case-insensitive.
    let (c0, b0) = handle_os_bus_http_request(&state, "GET", "/v1/os/fs/browse", "").unwrap();
    assert_eq!(c0, 200, "browse default failed: {b0}");
    let j0 = parse_json(&b0).unwrap();
    assert_eq!(j0.get("truncated"), Some(&JsonValue::Bool(false)));
    assert!(j0.get("current_path").and_then(JsonValue::as_str).unwrap().ends_with("models_dir"));
    assert!(j0.get("parent_path").and_then(JsonValue::as_str).is_some());
    assert!(j0.get("quick_roots").and_then(JsonValue::as_array).unwrap().len() >= 3);
    let entries0 = j0.get("entries").and_then(JsonValue::as_array).unwrap();
    let names0: Vec<&str> = entries0.iter().map(|e| e.get("name").and_then(JsonValue::as_str).unwrap()).collect();
    assert_eq!(names0, vec!["alpha_hf", "beta_plain", "Zeta_hot", "A_model.gguf", "evil_link", "model.daehan-hot", "notes.txt", "weights.safetensors"]);
    let find_e = |n: &str| entries0.iter().find(|e| e.get("name").and_then(JsonValue::as_str) == Some(n)).unwrap();
    for (n, hint, sym) in [
        ("alpha_hf", true, false), ("Zeta_hot", true, false), ("beta_plain", false, false),
        ("A_model.gguf", true, false), ("weights.safetensors", true, false), ("model.daehan-hot", true, false),
        ("notes.txt", false, false), ("evil_link", false, true),
    ] {
        assert_eq!(find_e(n).get("is_model_hint"), Some(&JsonValue::Bool(hint)), "hint mismatch for {n}");
        assert_eq!(find_e(n).get("is_symlink"), Some(&JsonValue::Bool(sym)), "symlink mismatch for {n}");
    }

    // 2. Filters: dir -> dirs only; model -> dirs + model-hint files; invalid -> 422.
    let (cd, bd) = handle_os_bus_http_request(&state, "GET", "/v1/os/fs/browse?filter=dir", "").unwrap();
    assert_eq!(cd, 200);
    let jd = parse_json(&bd).unwrap();
    let d_names: Vec<&str> = jd.get("entries").and_then(JsonValue::as_array).unwrap()
        .iter().map(|e| e.get("name").and_then(JsonValue::as_str).unwrap()).collect();
    assert_eq!(d_names, vec!["alpha_hf", "beta_plain", "Zeta_hot"]);

    let (cm, bm) = handle_os_bus_http_request(&state, "GET", "/v1/os/fs/browse?filter=model", "").unwrap();
    assert_eq!(cm, 200);
    let jm = parse_json(&bm).unwrap();
    let m_names: Vec<&str> = jm.get("entries").and_then(JsonValue::as_array).unwrap()
        .iter().map(|e| e.get("name").and_then(JsonValue::as_str).unwrap()).collect();
    assert_eq!(m_names, vec!["alpha_hf", "beta_plain", "Zeta_hot", "A_model.gguf", "model.daehan-hot", "weights.safetensors"]);
    assert_eq!(handle_os_bus_http_request(&state, "GET", "/v1/os/fs/browse?filter=exe", "").unwrap().0, 422);

    // 3. Symlinked target directory & descendant through symlink -> 403 symlink_traversal_forbidden.
    for sym_p in [&link_dir, &link_dir.join("nested")] {
        let (cs, bs) = handle_os_bus_http_request(&state, "GET", &format!("/v1/os/fs/browse?path={}", sym_p.to_string_lossy()), "").unwrap();
        assert_eq!(cs, 403, "expected 403 for symlink browse, got {cs}: {bs}");
        assert!(bs.contains("symlink_traversal_forbidden"), "got: {bs}");
    }
    let _ = std::fs::remove_dir(&link_dir).or_else(|_| std::fs::remove_file(&link_dir));

    // 4. Truncation cap at 500 entries + fallback to $HOME when $DAEHAN_MODELS_DIR unset + root parent_path null.
    let big_dir = auth_root.join("many_files");
    std::fs::create_dir_all(&big_dir).unwrap();
    for i in 0..505usize { std::fs::write(big_dir.join(format!("f_{i:04}.txt")), b"x").unwrap(); }
    let (ct, bt) = handle_os_bus_http_request(&state, "GET", &format!("/v1/os/fs/browse?path={}", big_dir.to_string_lossy()), "").unwrap();
    assert_eq!(ct, 200);
    let jt = parse_json(&bt).unwrap();
    assert_eq!(jt.get("truncated"), Some(&JsonValue::Bool(true)));
    assert_eq!(jt.get("entries").and_then(JsonValue::as_array).unwrap().len(), MAX_FS_BROWSE_ENTRIES);

    {
        let _unset_m = EnvVarGuard::unset("DAEHAN_MODELS_DIR");
        let (ch, bh) = handle_os_bus_http_request(&state, "GET", "/v1/os/fs/browse", "").unwrap();
        assert_eq!(ch, 200);
        assert!(parse_json(&bh).unwrap().get("current_path").and_then(JsonValue::as_str).unwrap().ends_with("fake_home"));
    }
    let root_path = std::fs::canonicalize(&tmp).unwrap().ancestors().last().unwrap().to_path_buf();
    let (cr, br) = handle_os_bus_http_request(&state, "GET", &format!("/v1/os/fs/browse?path={}", root_path.to_string_lossy()), "").unwrap();
    assert_eq!(cr, 200, "root browse failed: {br}");
    assert_eq!(parse_json(&br).unwrap().get("parent_path"), Some(&JsonValue::Null));

    // 5. POST /v1/os/fs/mkdir: valid create, duplicate 409, bad names 422, symlink & outside root 403, method 405.
    let mk_ok = format!("{{\"parent\":{},\"name\":\"my new model\"}}", json_escape_str(&auth_root.to_string_lossy()));
    let (cmk, bmk) = handle_os_bus_http_request(&state, "POST", "/v1/os/fs/mkdir", &mk_ok).unwrap();
    assert_eq!(cmk, 201, "mkdir failed: {bmk}");
    let jmk = parse_json(&bmk).unwrap();
    assert_eq!(jmk.get("ok"), Some(&JsonValue::Bool(true)));
    let created = PathBuf::from(jmk.get("created_path").and_then(JsonValue::as_str).unwrap());
    assert!(created.is_dir());
    assert_eq!(handle_os_bus_http_request(&state, "POST", "/v1/os/fs/mkdir", &mk_ok).unwrap().0, 409);

    for bad_name in ["", "   ", ".", "..", "a/b", "a\\b", "foo..bar", "bad\nname", "bad\u{0000}name"] {
        let req = format!("{{\"parent\":{},\"name\":{}}}", json_escape_str(&auth_root.to_string_lossy()), json_escape_str(bad_name));
        let (cb, bb) = handle_os_bus_http_request(&state, "POST", "/v1/os/fs/mkdir", &req).unwrap();
        assert_eq!(cb, 422, "expected 422 for mkdir name {bad_name:?}, got {cb}: {bb}");
    }
    let mk_out = format!("{{\"parent\":{},\"name\":\"nope\"}}", json_escape_str(&outside_dir.to_string_lossy()));
    let (co, bo) = handle_os_bus_http_request(&state, "POST", "/v1/os/fs/mkdir", &mk_out).unwrap();
    assert_eq!(co, 403, "expected 403 outside root, got {co}: {bo}");
    assert!(bo.contains("path_outside_authorized_root"));

    let link_mk = auth_root.join("link_mk");
    assert!(create_test_dir_link(&outside_dir, &link_mk));
    let mk_sym = format!("{{\"parent\":{},\"name\":\"escape\"}}", json_escape_str(&link_mk.to_string_lossy()));
    let (csm, bsm) = handle_os_bus_http_request(&state, "POST", "/v1/os/fs/mkdir", &mk_sym).unwrap();
    assert_eq!(csm, 403);
    assert!(bsm.contains("symlink_traversal_forbidden"));
    let _ = std::fs::remove_dir(&link_mk).or_else(|_| std::fs::remove_file(&link_mk));

    assert_eq!(handle_os_bus_http_request(&state, "POST", "/v1/os/fs/browse", "{}").unwrap().0, 405);
    assert_eq!(handle_os_bus_http_request(&state, "GET", "/v1/os/fs/mkdir", "").unwrap().0, 405);
    assert_eq!(required_scope_for_route("GET", "/v1/os/fs/browse"), RouteScopeRequirement::AllOf(SCOPE_ADMIN));
    assert_eq!(required_scope_for_route("POST", "/v1/os/fs/mkdir"), RouteScopeRequirement::AllOf(SCOPE_ADMIN));

    // 6. Loopback TCP HTTP round-trip on /v1/os/fs/browse & /v1/os/fs/mkdir (URL-encoded space in path).
    let enc_path = created.to_string_lossy().replace('\\', "%5C").replace(' ', "%20");
    let raw_b = format!("GET /v1/os/fs/browse?path={enc_path}&filter=all HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    let resp_b = String::from_utf8_lossy(&send_loopback_http(&state, raw_b.as_bytes())).into_owned();
    assert!(resp_b.starts_with("HTTP/1.1 200 OK") && resp_b.contains("my new model"), "got: {resp_b}");
}
