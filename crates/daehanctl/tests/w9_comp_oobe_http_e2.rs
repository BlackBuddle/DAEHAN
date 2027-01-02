#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Wave 2 Track W9-C/UI E2-Spine integration tests:
//! - `GET /v1/os/compositor` (detached honesty + attached live state)
//! - `GET /v1/os/workspaces/{id}/pip`, `POST .../takeover`, `POST .../handback`
//! - `GET /v1/os/vision/fovea` (multi-WS budget, `resync_interval_ms: 1500`, Game Mode quiesce)
//! - `GET /v1/os/oobe/status` (4-step guided onboarding checklist)
//! - `POST /v1/os/models/estimate-quant` (`IQ4_XS`/`Q4_K`/`I8`/`mixed_q4k` matrix)
//! - Real loopback TCP HTTP + Saebyeok `SCOPE_ADMIN` RBAC + static `/ui/comp_pip.js` allowlist.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use daehan_contract::{
    KvQuantMode, ModelArchSpec, ModelRegistryEntry, ModelSourceFormat,
};
use daehan_core::{
    json_escape_str, parse_json, BackendCapabilities, BackendError, BackendInferRequest,
    BackendInferResponse, BackendKind, InferenceBackendPort, JsonValue, ModelDescriptor,
};
use daehan_slab::{serialize_dhslab02, ColdExpertBuildEntry, LayerSuperSlabBuildEntry};
use daehanctl::apps::saebyeok::{
    generate_model_pin_toml_entry, now_unix_secs, AuthFailureLimiter, GatewayProfile,
    PerTokenRateLimiter, ScopeMask, TokenStore, TokenStoreSnapshot, SCOPE_ADMIN, SCOPE_READ,
    TOKEN_PREFIX_DAEHAN, TOKEN_PREFIX_SAEBYEOK,
};
use daehanctl::apps::solace::SolaceBridgeState;
use daehanctl::model_registry::{load_registry, save_registry};
use daehanctl::openai_server::{handle_http_connection_v42, SaebyeokGatewaySecurity};
use daehanctl::openai_wire::GatewayAdmissionControl;
use daehanctl::os_bus_http::{handle_os_bus_http_request, OsBusState};
use daehanctl::os_settings_http::{handle_ui_console_request, is_ui_console_path};
use daehanctl::providers::CascadeRouter;

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn unique_tmp_dir(tag: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = PathBuf::from(".tmp").join(format!("w9_comp_oobe_e2_{tag}_{}_{seq}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct NoopBackend;

impl InferenceBackendPort for NoopBackend {
    fn backend_kind(&self) -> BackendKind { BackendKind::NativeDaehan }
    fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError> { Ok(vec![]) }
    fn capabilities(&self) -> BackendCapabilities { BackendCapabilities::default() }
    fn infer(&self, _req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError> {
        Err(BackendError::BackendUnavailable("noop".to_owned()))
    }
    fn health_check(&self) -> Result<(), BackendError> { Ok(()) }
}

fn send_loopback_http(
    os_bus: &OsBusState,
    security: &SaebyeokGatewaySecurity,
    raw_req: &[u8],
) -> (u16, String, String) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral loopback");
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
        security,
        os_bus,
    )
    .expect("handle_http_connection_v42");
    let raw = client_h.join().expect("client join");
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    (status, head.to_owned(), body.to_owned())
}

#[test]
fn e2_compositor_detached_attached_pip_takeover_handback_and_validation() {
    let tmp = unique_tmp_dir("comp_pip");
    let mut state = OsBusState::desktop_default();
    state.os_settings_path = tmp.join("os_settings.json");
    state.idle_budget_path = tmp.join("idle_budget.json");
    let missing_sock = tmp.join("nonexistent-daehan-comp.sock");
    state.v42.comp.lock().unwrap().set_socket_path_override(Some(missing_sock.clone()));

    // 1. Honest detached state when socket absent
    let (c0, b0) = handle_os_bus_http_request(&state, "GET", "/v1/os/compositor", "").unwrap();
    assert_eq!(c0, 200);
    let j0 = parse_json(&b0).expect("valid compositor json");
    assert_eq!(j0.get("attached"), Some(&JsonValue::Bool(false)));
    assert_eq!(j0.get("status").and_then(JsonValue::as_str), Some("detached"));
    assert_eq!(j0.get("seat_owner").and_then(JsonValue::as_str), Some("AiParallel"));
    assert_eq!(j0.get("lease_epoch").and_then(JsonValue::as_u64), Some(1));
    assert_eq!(j0.get("pip_fps").and_then(JsonValue::as_u64), Some(0));
    assert_eq!(j0.get("workspaces").and_then(JsonValue::as_array).map(|a| a.len()), Some(8));

    // 2. GET /v1/os/workspaces/3/pip baseline
    let (cp0, bp0) = handle_os_bus_http_request(&state, "GET", "/v1/os/workspaces/3/pip", "").unwrap();
    assert_eq!(cp0, 200);
    let jp0 = parse_json(&bp0).unwrap();
    assert_eq!(jp0.get("workspace_id").and_then(JsonValue::as_u64), Some(3));
    assert_eq!(jp0.get("seat_owner").and_then(JsonValue::as_str), Some("AiParallel"));
    assert_eq!(jp0.get("lease_epoch").and_then(JsonValue::as_u64), Some(1));
    assert_eq!(jp0.get("blackout_active"), Some(&JsonValue::Bool(false)));

    // 3. POST /v1/os/workspaces/3/takeover -> AiParallel -> HumanTakeover, epoch+1, latency < 10 ms
    let (ct, bt) = handle_os_bus_http_request(&state, "POST", "/v1/os/workspaces/3/takeover", "{}").unwrap();
    assert_eq!(ct, 200);
    let jt = parse_json(&bt).unwrap();
    assert_eq!(jt.get("previous_owner").and_then(JsonValue::as_str), Some("AiParallel"));
    assert_eq!(jt.get("seat_owner").and_then(JsonValue::as_str), Some("HumanTakeover"));
    assert_eq!(jt.get("lease_epoch").and_then(JsonValue::as_u64), Some(2));
    let lat = jt.get("takeover_latency_ms").and_then(JsonValue::as_f64).unwrap();
    assert!(lat >= 0.0 && lat < 10.0, "takeover latency must be < 10 ms, got {lat}");
    assert_eq!(jt.get("stale_ai_input_dropped"), Some(&JsonValue::Bool(true)));

    // Read-back compositor & PiP confirm state mutation
    let (_, b1) = handle_os_bus_http_request(&state, "GET", "/v1/os/compositor", "").unwrap();
    let j1 = parse_json(&b1).unwrap();
    assert_eq!(j1.get("seat_owner").and_then(JsonValue::as_str), Some("HumanTakeover"));
    assert_eq!(j1.get("lease_epoch").and_then(JsonValue::as_u64), Some(2));

    // 4. POST /v1/os/workspaces/3/handback -> HumanTakeover -> AiParallel, epoch+1, efference reset
    let (ch, bh) = handle_os_bus_http_request(&state, "POST", "/v1/os/workspaces/3/handback", "{}").unwrap();
    assert_eq!(ch, 200);
    let jh = parse_json(&bh).unwrap();
    assert_eq!(jh.get("previous_owner").and_then(JsonValue::as_str), Some("HumanTakeover"));
    assert_eq!(jh.get("seat_owner").and_then(JsonValue::as_str), Some("AiParallel"));
    assert_eq!(jh.get("lease_epoch").and_then(JsonValue::as_u64), Some(3));
    assert_eq!(jh.get("efference_baseline_reset"), Some(&JsonValue::Bool(true)));
    assert_eq!(jh.get("efference_baseline_epoch").and_then(JsonValue::as_u64), Some(1));
    assert_eq!(jh.get("resync_interval_ms").and_then(JsonValue::as_u64), Some(1500));

    // Read-back confirms efference_resets incremented and events logged
    let (_, b2) = handle_os_bus_http_request(&state, "GET", "/v1/os/compositor", "").unwrap();
    let j2 = parse_json(&b2).unwrap();
    assert_eq!(j2.get("seat_owner").and_then(JsonValue::as_str), Some("AiParallel"));
    assert_eq!(j2.get("lease_epoch").and_then(JsonValue::as_u64), Some(3));
    assert_eq!(j2.get("efference_resets").and_then(JsonValue::as_u64), Some(1));
    let (_, bev) = handle_os_bus_http_request(&state, "GET", "/v1/os/events", "").unwrap();
    assert!(bev.contains("WS3 사용자 제어권 인수 완료"));
    assert!(bev.contains("WS3 AI 제어권 반환"));

    // 5. Directory named like socket must NOT falsely report attached (NIT-2)
    let dir_sock = tmp.join("dir-as-sock.sock");
    std::fs::create_dir_all(&dir_sock).unwrap();
    state.v42.comp.lock().unwrap().set_socket_path_override(Some(dir_sock));
    let (cd_sock, bd_sock) = handle_os_bus_http_request(&state, "GET", "/v1/os/compositor", "").unwrap();
    assert_eq!(cd_sock, 200);
    let jd_sock = parse_json(&bd_sock).unwrap();
    assert_eq!(jd_sock.get("attached"), Some(&JsonValue::Bool(false)));
    assert_eq!(jd_sock.get("status").and_then(JsonValue::as_str), Some("detached"));
    assert_eq!(jd_sock.get("pip_fps").and_then(JsonValue::as_u64), Some(0));

    // 6. Present socket reports attached: true, status: "attached", pip_fps: 60
    let live_sock = tmp.join("daehan-comp.sock");
    std::fs::write(&live_sock, b"sock").unwrap();
    state.v42.comp.lock().unwrap().set_socket_path_override(Some(live_sock));
    let (ca, ba) = handle_os_bus_http_request(&state, "GET", "/v1/os/compositor", "").unwrap();
    assert_eq!(ca, 200);
    let ja = parse_json(&ba).unwrap();
    assert_eq!(ja.get("attached"), Some(&JsonValue::Bool(true)));
    assert_eq!(ja.get("status").and_then(JsonValue::as_str), Some("attached"));
    assert_eq!(ja.get("pip_fps").and_then(JsonValue::as_u64), Some(60));

    // 6. Invalid workspace IDs -> 422; wrong HTTP methods -> 405
    for bad in [
        ("GET", "/v1/os/workspaces/0/pip"),
        ("GET", "/v1/os/workspaces/9/pip"),
        ("POST", "/v1/os/workspaces/0/takeover"),
        ("POST", "/v1/os/workspaces/9/takeover"),
        ("POST", "/v1/os/workspaces/abc/takeover"),
        ("POST", "/v1/os/workspaces/99/handback"),
    ] {
        let (code, body) = handle_os_bus_http_request(&state, bad.0, bad.1, "{}").unwrap();
        assert_eq!(code, 422, "expected 422 for {bad:?}, got {code}: {body}");
        assert!(body.contains("invalid_workspace_id"));
    }
    for wrong in [
        ("POST", "/v1/os/compositor"),
        ("POST", "/v1/os/workspaces/1/pip"),
        ("GET", "/v1/os/workspaces/1/takeover"),
        ("GET", "/v1/os/workspaces/1/handback"),
    ] {
        let (code, _) = handle_os_bus_http_request(&state, wrong.0, wrong.1, "").unwrap();
        assert_eq!(code, 405, "expected 405 for {wrong:?}");
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn e2_fovea_multiws_quiesce_oobe_4step_and_quant_estimator() {
    let tmp = unique_tmp_dir("fovea_oobe_quant");
    let mut state = OsBusState::desktop_default();
    state.os_settings_path = tmp.join("os_settings.json");
    state.idle_budget_path = tmp.join("idle_budget.json");
    state.v42.models.registry_path = tmp.join("empty_registry.json");
    let live_sock = tmp.join("daehan-comp.sock");
    std::fs::write(&live_sock, b"sock").unwrap();
    state.v42.comp.lock().unwrap().set_socket_path_override(Some(live_sock));

    // 1. GET /v1/os/vision/fovea: preserves legacy fields + multi-WS telemetry + Game Mode quiesce
    let (cf0, bf0) = handle_os_bus_http_request(&state, "GET", "/v1/os/vision/fovea", "").unwrap();
    assert_eq!(cf0, 200);
    let jf0 = parse_json(&bf0).unwrap();
    assert_eq!(jf0.get("resync_interval_ms").and_then(JsonValue::as_u64), Some(1500));
    assert_eq!(jf0.get("quiesced"), Some(&JsonValue::Bool(false)));
    assert_eq!(jf0.get("game_mode_active"), Some(&JsonValue::Bool(false)));
    let share0 = jf0.get("gpu_share_pct").and_then(JsonValue::as_f64).unwrap();
    assert!(share0 > 0.0 && share0 <= 5.0, "expected active share in (0, 5], got {share0}");
    assert!(jf0.get("diff_threshold").is_some() && jf0.get("max_tiles").is_some());

    let (cgm, _) = handle_os_bus_http_request(&state, "POST", "/v1/os/game-mode", r#"{"enabled":true}"#).unwrap();
    assert_eq!(cgm, 200);
    let (cf1, bf1) = handle_os_bus_http_request(&state, "GET", "/v1/os/vision/fovea", "").unwrap();
    assert_eq!(cf1, 200);
    let jf1 = parse_json(&bf1).unwrap();
    assert_eq!(jf1.get("game_mode_active"), Some(&JsonValue::Bool(true)));
    assert_eq!(jf1.get("quiesced"), Some(&JsonValue::Bool(true)));
    assert!((jf1.get("gpu_share_pct").and_then(JsonValue::as_f64).unwrap() - 0.0).abs() < 1e-6);

    // 2. GET /v1/os/oobe/status: 4-step checklist reflects real model state transitions
    let (co0, bo0) = handle_os_bus_http_request(&state, "GET", "/v1/os/oobe/status", "").unwrap();
    assert_eq!(co0, 200);
    let jo0 = parse_json(&bo0).unwrap();
    assert_eq!(jo0.get("total_steps").and_then(JsonValue::as_u64), Some(4));
    let steps0 = jo0.get("steps").and_then(JsonValue::as_array).unwrap();
    assert_eq!(steps0.len(), 4);
    assert_eq!(steps0[0].get("id").and_then(JsonValue::as_str), Some("host_profile"));
    assert_eq!(steps0[0].get("completed"), Some(&JsonValue::Bool(true)));
    assert_eq!(steps0[1].get("id").and_then(JsonValue::as_str), Some("model_ready"));
    assert_eq!(steps0[1].get("completed"), Some(&JsonValue::Bool(false)));
    assert_eq!(steps0[2].get("id").and_then(JsonValue::as_str), Some("safety_verified"));
    assert_eq!(steps0[2].get("completed"), Some(&JsonValue::Bool(true)));
    assert_eq!(steps0[3].get("id").and_then(JsonValue::as_str), Some("a11y_ubuntu_defaults"));

    state.v42.models.set_active_model(Some("qwen4-35b-a3b".to_owned()), None);
    let (_, bo1) = handle_os_bus_http_request(&state, "GET", "/v1/os/oobe/status", "").unwrap();
    let jo1 = parse_json(&bo1).unwrap();
    let steps1 = jo1.get("steps").and_then(JsonValue::as_array).unwrap();
    assert_eq!(steps1[1].get("completed"), Some(&JsonValue::Bool(true)));

    // 3. POST /v1/os/models/estimate-quant deterministic matrix
    let (cq, bq) = handle_os_bus_http_request(
        &state,
        "POST",
        "/v1/os/models/estimate-quant",
        r#"{"params_b":35,"target_vram_gib":12}"#,
    )
    .unwrap();
    assert_eq!(cq, 200);
    let jq = parse_json(&bq).unwrap();
    assert_eq!(jq.get("recommended_quant").and_then(JsonValue::as_str), Some("IQ4_XS"));
    let comps = jq.get("comparisons").and_then(JsonValue::as_array).unwrap();
    assert_eq!(comps.len(), 4);
    let names: Vec<&str> = comps.iter().map(|c| c.get("quant").and_then(JsonValue::as_str).unwrap()).collect();
    assert_eq!(names, vec!["IQ4_XS", "Q4_K", "I8", "mixed_q4k"]);
    let rec_count = comps.iter().filter(|c| c.get("recommended") == Some(&JsonValue::Bool(true))).count();
    assert_eq!(rec_count, 1);
    let disk_iq4 = comps[0].get("disk_gib").and_then(JsonValue::as_f64).unwrap();
    let disk_q4k = comps[1].get("disk_gib").and_then(JsonValue::as_f64).unwrap();
    let disk_i8 = comps[2].get("disk_gib").and_then(JsonValue::as_f64).unwrap();
    let disk_mix = comps[3].get("disk_gib").and_then(JsonValue::as_f64).unwrap();
    assert!(disk_iq4 < disk_q4k && disk_q4k < disk_mix && disk_mix < disk_i8);
    assert_eq!(comps[0].get("fits_resident"), Some(&JsonValue::Bool(false)));

    // 7B on 12 GiB fits resident across all 4 quants
    let (cq7, bq7) = handle_os_bus_http_request(
        &state,
        "POST",
        "/v1/os/models/estimate-quant",
        r#"{"params_b":7,"target_vram_gib":12}"#,
    )
    .unwrap();
    assert_eq!(cq7, 200);
    let jq7 = parse_json(&bq7).unwrap();
    let comps7 = jq7.get("comparisons").and_then(JsonValue::as_array).unwrap();
    assert!(comps7.iter().all(|c| c.get("fits_resident") == Some(&JsonValue::Bool(true))));

    // Validation errors -> 422 / 400 / 405
    for (m, b, exp) in [
        ("POST", r#"{"params_b":0,"target_vram_gib":12}"#, 422),
        ("POST", r#"{"params_b":35,"target_vram_gib":0}"#, 422),
        ("POST", r#"not-json"#, 400),
        ("GET", "", 405),
    ] {
        let (code, _) = handle_os_bus_http_request(&state, m, "/v1/os/models/estimate-quant", b).unwrap();
        assert_eq!(code, exp, "expected {exp} for ({m}, {b})");
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn e2_loopback_tcp_saebyeok_scope_admin_rbac_and_comp_pip_ui_allowlist() {
    let tmp = unique_tmp_dir("rbac_ui");
    let mut os_bus = OsBusState::saebyeok_default();
    os_bus.os_settings_path = tmp.join("saeb_settings.json");
    os_bus.idle_budget_path = tmp.join("saeb_idle.json");

    let store = Arc::new(TokenStore::in_memory(TokenStoreSnapshot::default()));
    let now = now_unix_secs();
    let (tok_read, _) = store
        .issue_token_with_prefix(TOKEN_PREFIX_DAEHAN, "reader", ScopeMask::new(SCOPE_READ), None, None, now)
        .unwrap();
    let (tok_admin, _) = store
        .issue_token_with_prefix(TOKEN_PREFIX_SAEBYEOK, "admin", ScopeMask::new(SCOPE_ADMIN), None, None, now)
        .unwrap();

    let sec = SaebyeokGatewaySecurity {
        profile: GatewayProfile::Saebyeok,
        allowed_hosts: Vec::new(),
        token_store: Some(store),
        auth_limiter: Arc::new(AuthFailureLimiter::default_config()),
        token_rate_limiter: Arc::new(PerTokenRateLimiter::default_config()),
        model_pins: None,
        health_hmac_key: None,
        ros2_state_file: None,
        multimodal_stage_lock: Arc::new(Mutex::new(())),
    };

    // 1. Missing token -> 401; SCOPE_READ token -> 403; SCOPE_ADMIN token -> 200
    let (s401, _, _) = send_loopback_http(
        &os_bus,
        &sec,
        b"GET /v1/os/compositor HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(s401, 401);

    let req_read = format!(
        "POST /v1/os/workspaces/1/takeover HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {tok_read}\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
    );
    let (s403, _, _) = send_loopback_http(&os_bus, &sec, req_read.as_bytes());
    assert_eq!(s403, 403);

    let req_admin_to = format!(
        "POST /v1/os/workspaces/1/takeover HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {tok_admin}\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
    );
    let (s200, _, body_to) = send_loopback_http(&os_bus, &sec, req_admin_to.as_bytes());
    assert_eq!(s200, 200, "admin takeover failed: {body_to}");
    assert!(body_to.contains("\"seat_owner\":\"HumanTakeover\""));

    let q_payload = r#"{"params_b":35,"target_vram_gib":12}"#;
    let req_admin_q = format!(
        "POST /v1/os/models/estimate-quant HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {tok_admin}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{q_payload}",
        q_payload.len()
    );
    let (sq, _, body_q) = send_loopback_http(&os_bus, &sec, req_admin_q.as_bytes());
    assert_eq!(sq, 200);
    assert!(body_q.contains("\"IQ4_XS\"") && body_q.contains("\"mixed_q4k\""));

    // 2. Static /ui/comp_pip.js allowlist (real repo file + traversal guard + UI invariants)
    let repo_ui_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("ui").join("os-console");
    let prev_ui_dir = std::env::var_os("DAEHAN_UI_DIR");
    std::env::set_var("DAEHAN_UI_DIR", &repo_ui_dir);
    assert!(is_ui_console_path("/ui/comp_pip.js"));
    assert!(is_ui_console_path("/comp_pip.js"));
    assert!(handle_ui_console_request("GET", "/ui/../comp_pip.js").is_none());

    let desktop_sec = SaebyeokGatewaySecurity::desktop_default();
    let (sui, hdr_ui, body_ui) = send_loopback_http(
        &os_bus,
        &desktop_sec,
        b"GET /ui/comp_pip.js HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
    );
    match prev_ui_dir {
        Some(v) => std::env::set_var("DAEHAN_UI_DIR", v),
        None => std::env::remove_var("DAEHAN_UI_DIR"),
    }
    assert_eq!(sui, 200, "GET /ui/comp_pip.js failed: {hdr_ui}");
    assert!(hdr_ui.contains("Content-Type: application/javascript; charset=utf-8"));
    assert!(body_ui.contains("workspace-${id}") && body_ui.contains("data-workspace-id"));
    assert!(body_ui.contains("컴포지터 미연결"));
    assert!(body_ui.lines().count() <= 450, "comp_pip.js exceeds 450 LOC");
    for banned in ["#a855f7", "#d946ef", "#ec4899", "#ff00ff", "#8b5cf6", "#9333ea"] {
        assert!(!body_ui.to_ascii_lowercase().contains(banned), "banned purple {banned} in comp_pip.js");
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

fn create_test_dir_link(target: &Path, link: &Path) -> bool {
    #[cfg(unix)]
    { std::os::unix::fs::symlink(target, link).is_ok() }
    #[cfg(windows)]
    {
        std::os::windows::fs::symlink_dir(target, link).is_ok()
            || std::process::Command::new("cmd")
                .args(["/C", "mklink", "/J"])
                .arg(link)
                .arg(target)
                .output()
                .is_ok_and(|o| o.status.success())
    }
}

fn write_test_slab(path: &Path, fill: u8) -> Vec<u8> {
    let payload = [fill; 256];
    let ce = [
        ColdExpertBuildEntry::vq165(0, 8, 8, &payload),
        ColdExpertBuildEntry::vq165(3, 8, 8, &payload),
    ];
    let arena = serialize_dhslab02(&[LayerSuperSlabBuildEntry::new(true, &ce)], 4, 64, 0.5, 0)
        .expect("serialize DHSLAB02");
    let bytes = arena.as_slice().to_vec();
    std::fs::write(path, &bytes).expect("write test slab");
    bytes
}

fn register_test_dhhot_entry(state: &OsBusState, id: &str, dir: &Path) {
    let mut manifest = load_registry(&state.v42.models.registry_path).unwrap();
    manifest.models.insert(
        id.to_owned(),
        ModelRegistryEntry {
            model_id: id.to_owned(),
            family: "qwen3_moe".to_owned(),
            source_format: ModelSourceFormat::DhHotV2,
            path: dir.to_string_lossy().into_owned(),
            arch_spec: ModelArchSpec::qwen4_35b_a3b(),
            min_vram_mib: 64,
            min_ram_mib: 64,
            header_crc32c: 0x1234_5678,
        },
    );
    let _ = save_registry(&state.v42.models.registry_path, &manifest).unwrap();
}

#[test]
fn e2_pack_slab_major4_output_path_guards_active_id_resolution_and_dhpak_delete() {
    let tmp = unique_tmp_dir("major4_pack_guards");
    let auth_root = tmp.join("auth_models");
    let outside_root = tmp.join("outside_root");
    let src_dir = auth_root.join("src_unpinned");
    let pinned_dir = auth_root.join("dst_pinned");
    let active_dir = auth_root.join("dst_active");
    for d in [&src_dir, &pinned_dir, &active_dir, &outside_root] {
        std::fs::create_dir_all(d).unwrap();
    }
    std::fs::write(src_dir.join("model.daehan-hot"), vec![1u8; 64]).unwrap();
    let src_slab = src_dir.join("model.daehan-slab");
    let _ = write_test_slab(&src_slab, 0x11);
    let pinned_slab = pinned_dir.join("model.daehan-slab");
    let pinned_before = write_test_slab(&pinned_slab, 0x22);
    let active_slab = active_dir.join("model.daehan-slab");
    let active_before = write_test_slab(&active_slab, 0x33);

    let mut state = OsBusState::desktop_default();
    state.v42.models.registry_path = tmp.join("registry.json");
    state.v42.models.add_authorized_root(auth_root.clone());
    register_test_dhhot_entry(&state, "src-unpinned", &src_dir);
    register_test_dhhot_entry(&state, "dst-pinned", &pinned_dir);
    register_test_dhhot_entry(&state, "dst-active", &active_dir);

    let pin_toml = tmp.join("models.toml");
    std::fs::write(
        &pin_toml,
        generate_model_pin_toml_entry("dst-pinned", &pinned_dir, Some("model.daehan-slab"))
            .unwrap()
            .1,
    )
    .unwrap();
    state.v42.models.set_models_pin_path(Some(pin_toml.clone()));

    let post_pack = |body: &str| {
        handle_os_bus_http_request(&state, "POST", "/v1/os/models/pack-slab", body).unwrap()
    };

    // 1. `..` traversal & control characters in source or output_path -> 422
    let trav_out = format!("{}/../outside_root/pwn.daehan-slab", auth_root.to_string_lossy());
    let (ct, bt) = post_pack(&format!(
        "{{\"path\":{},\"output_path\":{}}}",
        json_escape_str(&src_slab.to_string_lossy()),
        json_escape_str(&trav_out),
    ));
    assert_eq!(ct, 422, "expected 422 for '..' output_path, got {ct}: {bt}");
    let ctrl_out = format!("{}\n", src_slab.to_string_lossy());
    let (cc, bc) = post_pack(&format!(
        "{{\"path\":{},\"output_path\":{}}}",
        json_escape_str(&src_slab.to_string_lossy()),
        json_escape_str(&ctrl_out),
    ));
    assert_eq!(cc, 422, "expected 422 for control char output_path, got {cc}: {bc}");

    // 2. output_path outside authorized roots -> 403 path_outside_authorized_root (0 B written)
    let out_escape = outside_root.join("escaped.daehan-slab");
    let (co, bo) = post_pack(&format!(
        "{{\"path\":{},\"output_path\":{}}}",
        json_escape_str(&src_slab.to_string_lossy()),
        json_escape_str(&out_escape.to_string_lossy()),
    ));
    assert_eq!(co, 403, "expected 403 outside root, got {co}: {bo}");
    assert!(bo.contains("path_outside_authorized_root") && !out_escape.exists());

    // 3. Ancestor-chain symlink/junction for BOTH source and output_path -> 403 symlink_traversal_forbidden
    let sym_target = outside_root.join("sym_real");
    std::fs::create_dir_all(&sym_target).unwrap();
    let _ = write_test_slab(&sym_target.join("model.daehan-slab"), 0x44);
    let sym_link = auth_root.join("sym_parent");
    assert!(create_test_dir_link(&sym_target, &sym_link), "must create symlink/junction");
    let (cs_src, bs_src) = post_pack(&format!(
        "{{\"path\":{}}}",
        json_escape_str(&sym_link.join("model.daehan-slab").to_string_lossy()),
    ));
    assert_eq!(cs_src, 403, "expected 403 symlink ancestor src, got {cs_src}: {bs_src}");
    assert!(bs_src.contains("symlink_traversal_forbidden"));
    let sym_dest = sym_link.join("evil_out.daehan-slab");
    let (cs_dst, bs_dst) = post_pack(&format!(
        "{{\"path\":{},\"output_path\":{}}}",
        json_escape_str(&src_slab.to_string_lossy()),
        json_escape_str(&sym_dest.to_string_lossy()),
    ));
    assert_eq!(cs_dst, 403, "expected 403 symlink ancestor dest, got {cs_dst}: {bs_dst}");
    assert!(bs_dst.contains("symlink_traversal_forbidden") && !sym_target.join("evil_out.daehan-slab").exists());
    let _ = std::fs::remove_dir(&sym_link).or_else(|_| std::fs::remove_file(&sym_link));

    // 4. Unpinned source -> output_path targeting models.toml-pinned model -> 403 saebyeok_model_pin_protected
    let (cp, bp) = post_pack(&format!(
        "{{\"path\":{},\"output_path\":{}}}",
        json_escape_str(&src_slab.to_string_lossy()),
        json_escape_str(&pinned_slab.to_string_lossy()),
    ));
    assert_eq!(cp, 403, "expected 403 pinned output_path, got {cp}: {bp}");
    assert!(bp.contains("saebyeok_model_pin_protected"));
    assert_eq!(std::fs::read(&pinned_slab).unwrap(), pinned_before);

    // 5. active_model set ONLY by ID (act_path = None) resolved via manifest.models[act_id].path:
    //    blocks BOTH direct `"path"` AND `"output_path"` overwrite with 409 model_currently_loaded!
    state.v42.models.set_active_model(Some("dst-active".to_owned()), None);
    let (ca1, ba1) = post_pack(&format!(
        "{{\"path\":{}}}",
        json_escape_str(&active_slab.to_string_lossy()),
    ));
    assert_eq!(ca1, 409, "expected 409 active ID path resolution on source, got {ca1}: {ba1}");
    assert!(ba1.contains("model_currently_loaded"));
    let (ca2, ba2) = post_pack(&format!(
        "{{\"path\":{},\"output_path\":{}}}",
        json_escape_str(&src_slab.to_string_lossy()),
        json_escape_str(&active_slab.to_string_lossy()),
    ));
    assert_eq!(ca2, 409, "expected 409 active ID path resolution on output_path, got {ca2}: {ba2}");
    assert!(ba2.contains("model_currently_loaded"));
    assert_eq!(std::fs::read(&active_slab).unwrap(), active_before);
    state.v42.models.clear_active_model();

    // 6. Valid pack-slab writes `model.daehan-slab.dhpak` sidecar -> physical delete succeeds (200, NOT 403)!
    let (cok, bok) = post_pack(&format!(
        "{{\"id\":\"src-unpinned\",\"experts_per_extent\":2,\"traces\":[[[0,3],[0,3]]]}}"
    ));
    assert_eq!(cok, 200, "expected 200 valid pack-slab, got {cok}: {bok}");
    let dhpak_path = src_dir.join("model.daehan-slab.dhpak");
    assert!(dhpak_path.is_file(), "pack-slab must create model.daehan-slab.dhpak sidecar");

    let (cdel, bdel) = handle_os_bus_http_request(
        &state,
        "DELETE",
        "/v1/os/models?id=src-unpinned&delete_files=true&confirm_id=src-unpinned",
        "",
    )
    .unwrap();
    assert_eq!(cdel, 200, "packed model delete with .dhpak must return 200, got {cdel}: {bdel}");
    let jdel = parse_json(&bdel).unwrap();
    assert_eq!(jdel.get("files_deleted"), Some(&JsonValue::Bool(true)));
    assert!(jdel.get("freed_bytes").and_then(JsonValue::as_u64).unwrap_or(0) > 0);
    assert!(!src_dir.exists() && !dhpak_path.exists());

    let _ = std::fs::remove_dir_all(&tmp);
}
