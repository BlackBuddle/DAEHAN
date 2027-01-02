// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! E2 integration tests for DAEHAN v4.2 `/v1/os/settings*` persistence, live fan-out,
//! `Saebyeok` & `seat0` safety invariants, and loopback static Web Console serving.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};
use std::time::Duration;

use daehan_contract::{GuardMode, GuardProfile, KvQuantMode};
use daehan_core::{
    parse_json, BackendCapabilities, BackendError, BackendInferRequest, BackendInferResponse,
    BackendKind, InferenceBackendPort, JsonValue, ModelDescriptor,
};
use daehanctl::apps::solace::SolaceBridgeState;
use daehanctl::openai_server::{handle_http_connection_v42, SaebyeokGatewaySecurity};
use daehanctl::openai_wire::GatewayAdmissionControl;
use daehanctl::os_bus_http::{handle_os_bus_http_request, OsBusState};
use daehanctl::os_bus_http_v42::load_user_idle_budget_from_path;
use daehanctl::os_settings_http::{
    handle_ui_console_request, is_ui_console_path, load_os_settings_from_path,
};
use daehanctl::providers::CascadeRouter;

static ENV_LOCK: Mutex<()> = Mutex::new(());
static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn unique_tmp_dir(tag: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = PathBuf::from(".tmp").join(format!(
        "v42_os_settings_e2_{tag}_{}_{seq}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct EnvVarGuard {
    key: &'static str,
    prev: Option<std::ffi::OsString>,
}

impl EnvVarGuard {
    fn set(key: &'static str, val: &std::path::Path) -> Self {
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

fn send_loopback_http(os_bus: &OsBusState, raw_req: &[u8]) -> Vec<u8> {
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

#[test]
fn test_os_settings_get_post_live_fanout_and_reset() {
    let tmp = unique_tmp_dir("fanout");
    let mut state = OsBusState::desktop_default();
    state.os_settings_path = tmp.join("os_settings.json");
    state.idle_budget_path = tmp.join("idle_budget.json");

    // 1. Initial GET returns settings, profile, schema_bounds, and live snapshot.
    let (code, body) = handle_os_bus_http_request(&state, "GET", "/v1/os/settings", "").unwrap();
    assert_eq!(code, 200);
    let j0 = parse_json(&body).expect("valid GET JSON");
    assert_eq!(j0.get("profile").and_then(JsonValue::as_str), Some("desktop"));
    assert!(j0.get("schema_bounds").and_then(JsonValue::as_object).is_some());
    let live0 = j0.get("live").and_then(JsonValue::as_object).expect("live object");
    for key in [
        "arbiter",
        "guard",
        "workspaces_count",
        "ports_count",
        "kv_hub",
        "fovea",
        "tier3",
    ] {
        assert!(live0.contains_key(key), "missing live.{key}");
    }

    // 2. POST updates settings, writes os_settings.json + idle_budget.json, and fans out live.
    let patch = r#"{
        "reserve_pct": 55.0,
        "idle_timeout_secs": 90,
        "lease_pinned": true,
        "power_deepsleep_sec": 300,
        "guard_mode": "enforce",
        "max_parallel_workspaces": 4,
        "fovea_diff_threshold": 24,
        "fovea_max_tiles": 96,
        "auto_sleep_enabled": false,
        "sleep_tbw_cap_gb": 8,
        "kv_quant_mode": "f32",
        "theme_orientation": "portrait",
        "language": "en"
    }"#;
    let (code, post_body) =
        handle_os_bus_http_request(&state, "POST", "/v1/os/settings", patch).unwrap();
    assert_eq!(code, 200, "unexpected POST error: {post_body}");
    let j1 = parse_json(&post_body).expect("valid POST JSON");
    let s1 = j1.get("settings").expect("settings");
    assert!((s1.get("reserve_pct").and_then(JsonValue::as_f64).unwrap() - 55.0).abs() < 1e-6);
    assert_eq!(s1.get("idle_timeout_secs").and_then(JsonValue::as_u64), Some(90));
    assert_eq!(s1.get("lease_pinned"), Some(&JsonValue::Bool(true)));
    assert_eq!(s1.get("guard_mode").and_then(JsonValue::as_str), Some("enforce"));
    assert_eq!(s1.get("fovea_diff_threshold").and_then(JsonValue::as_u64), Some(24));
    assert_eq!(s1.get("fovea_max_tiles").and_then(JsonValue::as_u64), Some(96));
    assert_eq!(s1.get("sleep_tbw_cap_gb").and_then(JsonValue::as_u64), Some(8));
    assert_eq!(s1.get("kv_quant_mode").and_then(JsonValue::as_str), Some("f32"));
    assert_eq!(s1.get("theme_orientation").and_then(JsonValue::as_str), Some("portrait"));
    assert_eq!(s1.get("language").and_then(JsonValue::as_str), Some("en"));

    // Verify live fan-out #1: arbiter + idle_budget.json
    let persisted_idle = load_user_idle_budget_from_path(&state.idle_budget_path);
    assert!((persisted_idle.reserve_pct - 55.0).abs() < 1e-6);
    assert_eq!(persisted_idle.idle_timeout_secs, 90);
    {
        let arb = state.arbiter.lock().unwrap();
        assert!(arb.lease_pinned);
        assert!((arb.idle_budget.reserve_pct - 55.0).abs() < 1e-6);
        assert_eq!(arb.idle_budget.idle_timeout_secs, 90);
    }

    // Verify live fan-out #2: GuardHarness
    assert_eq!(state.guard.lock().unwrap().mode(), GuardMode::Enforce);
    let (gc, gb) = handle_os_bus_http_request(&state, "GET", "/v1/os/guard", "").unwrap();
    assert_eq!(gc, 200);
    assert!(gb.contains("\"mode\":\"enforce\""));

    // Verify live fan-out #3: FoveaTileSelector
    {
        let sel = state.v42.fovea_selector.lock().unwrap();
        assert_eq!(sel.config().diff_threshold, 24);
        assert_eq!(sel.config().max_tiles, 96);
    }
    let (fc, fb) = handle_os_bus_http_request(&state, "GET", "/v1/os/vision/fovea", "").unwrap();
    assert_eq!(fc, 200);
    let jf = parse_json(&fb).unwrap();
    assert_eq!(jf.get("diff_threshold").and_then(JsonValue::as_u64), Some(24));
    assert_eq!(jf.get("max_tiles").and_then(JsonValue::as_u64), Some(96));

    // Verify disk persistence directly
    let loaded = load_os_settings_from_path(&state.os_settings_path, GuardProfile::Desktop);
    assert!((loaded.reserve_pct - 55.0).abs() < 1e-6);
    assert_eq!(loaded.guard_mode, GuardMode::Enforce);
    assert_eq!(loaded.fovea_max_tiles, 96);

    // 3. POST /v1/os/settings/reset restores defaults and fans out live.
    let (rc, rbody) =
        handle_os_bus_http_request(&state, "POST", "/v1/os/settings/reset", "").unwrap();
    assert_eq!(rc, 200);
    let jr = parse_json(&rbody).unwrap();
    let sr = jr.get("settings").unwrap();
    assert!((sr.get("reserve_pct").and_then(JsonValue::as_f64).unwrap() - 12.0).abs() < 1e-6);
    assert_eq!(sr.get("guard_mode").and_then(JsonValue::as_str), Some("audit"));
    assert_eq!(sr.get("fovea_diff_threshold").and_then(JsonValue::as_u64), Some(12));
    assert_eq!(sr.get("fovea_max_tiles").and_then(JsonValue::as_u64), Some(48));
    assert_eq!(state.guard.lock().unwrap().mode(), GuardMode::Audit);
    assert_eq!(state.v42.fovea_selector.lock().unwrap().config().max_tiles, 48);
    let reset_idle = load_user_idle_budget_from_path(&state.idle_budget_path);
    assert!((reset_idle.reserve_pct - 12.0).abs() < 1e-6);
    assert_eq!(reset_idle.idle_timeout_secs, 180);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_os_settings_validation_saebyeok_403_and_seat0_422() {
    let tmp = unique_tmp_dir("validation");
    let mut saeb = OsBusState::saebyeok_default();
    saeb.os_settings_path = tmp.join("saeb_settings.json");
    saeb.idle_budget_path = tmp.join("saeb_idle.json");

    // Saebyeok GuardMode::Off -> 403 saebyeok_guard_off_forbidden
    let (code, body) =
        handle_os_bus_http_request(&saeb, "POST", "/v1/os/settings", r#"{"guard_mode":"off"}"#)
            .unwrap();
    assert_eq!(code, 403);
    assert!(body.contains("saebyeok_guard_off_forbidden"), "got: {body}");
    assert_eq!(saeb.guard.lock().unwrap().mode(), GuardMode::Enforce);

    // seat0_human_preempt: false -> 422
    let (code, body) = handle_os_bus_http_request(
        &saeb,
        "POST",
        "/v1/os/settings",
        r#"{"seat0_human_preempt":false}"#,
    )
    .unwrap();
    assert_eq!(code, 422);
    assert!(body.contains("seat0_human_preempt"), "got: {body}");

    // Invalid fields / ranges / enums -> 422 without mutating persisted state
    let invalid_cases = [
        (r#"{"reserve_pct":5.0}"#, "invalid_reserve_pct"),
        (r#"{"reserve_pct":85.0}"#, "invalid_reserve_pct"),
        (r#"{"idle_timeout_secs":2}"#, "invalid_idle_timeout_secs"),
        (r#"{"power_deepsleep_sec":10}"#, "invalid_power_deepsleep_sec"),
        (r#"{"max_parallel_workspaces":9}"#, "invalid_max_parallel_workspaces"),
        (r#"{"fovea_diff_threshold":0}"#, "invalid_fovea_diff_threshold"),
        (r#"{"fovea_max_tiles":300}"#, "invalid_fovea_max_tiles"),
        (r#"{"sleep_tbw_cap_gb":17}"#, "invalid_sleep_tbw_cap_gb"),
        (r#"{"kv_quant_mode":"fp16"}"#, "invalid_kv_quant_mode"),
        (r#"{"theme_orientation":"diagonal"}"#, "invalid_theme_orientation"),
        (r#"{"language":"fr"}"#, "invalid_language"),
        (r#"{"unknown_knob":1}"#, "unknown_setting_field"),
    ];
    for (payload, err_key) in invalid_cases {
        let (c, b) = handle_os_bus_http_request(&saeb, "POST", "/v1/os/settings", payload).unwrap();
        assert_eq!(c, 422, "expected 422 for {payload}, got {c}: {b}");
        assert!(b.contains(err_key), "expected {err_key} in {b}");
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_os_settings_persistence_reload_across_fresh_os_bus_state() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = unique_tmp_dir("reload");
    let _xdg = EnvVarGuard::set("XDG_CONFIG_HOME", &tmp);

    let state1 = OsBusState::desktop_default();
    let expected_file = tmp.join("daehan").join("os_settings.json");
    assert_eq!(state1.os_settings_path, expected_file);

    let patch = r#"{"reserve_pct":45.0,"idle_timeout_secs":120,"lease_pinned":true,"guard_mode":"off","fovea_diff_threshold":18,"fovea_max_tiles":64,"language":"en"}"#;
    let (c, b) = handle_os_bus_http_request(&state1, "POST", "/v1/os/settings", patch).unwrap();
    assert_eq!(c, 200, "save failed: {b}");
    assert!(expected_file.is_file());

    // Construct brand-new Desktop OsBusState and confirm BOTH settings AND live subsystems fan out!
    let state2 = OsBusState::desktop_default();
    let (c2, b2) = handle_os_bus_http_request(&state2, "GET", "/v1/os/settings", "").unwrap();
    assert_eq!(c2, 200);
    let j2 = parse_json(&b2).unwrap();
    let s2 = j2.get("settings").unwrap();
    let live2 = j2.get("live").unwrap();
    assert!((s2.get("reserve_pct").and_then(JsonValue::as_f64).unwrap() - 45.0).abs() < 1e-6);
    assert_eq!(s2.get("idle_timeout_secs").and_then(JsonValue::as_u64), Some(120));
    assert_eq!(s2.get("lease_pinned"), Some(&JsonValue::Bool(true)));
    assert_eq!(s2.get("guard_mode").and_then(JsonValue::as_str), Some("off"));
    assert_eq!(s2.get("fovea_diff_threshold").and_then(JsonValue::as_u64), Some(18));
    assert_eq!(s2.get("fovea_max_tiles").and_then(JsonValue::as_u64), Some(64));
    assert_eq!(s2.get("language").and_then(JsonValue::as_str), Some("en"));
    // Verify live fan-out on startup (Major 2a)
    assert_eq!(live2.get("guard").and_then(|g| g.get("mode")).and_then(JsonValue::as_str), Some("off"));
    assert_eq!(state2.guard.lock().unwrap().mode(), GuardMode::Off);
    assert_eq!(live2.get("fovea").and_then(|f| f.get("diff_threshold")).and_then(JsonValue::as_u64), Some(18));
    assert_eq!(live2.get("fovea").and_then(|f| f.get("max_tiles")).and_then(JsonValue::as_u64), Some(64));
    assert_eq!(state2.v42.fovea_selector.lock().unwrap().config().max_tiles, 64);
    assert_eq!(live2.get("arbiter").and_then(|a| a.get("lease_pinned")), Some(&JsonValue::Bool(true)));
    assert!((live2.get("arbiter").and_then(|a| a.get("reserve_pct")).and_then(JsonValue::as_f64).unwrap() - 45.0).abs() < 1e-6);
    assert_eq!(live2.get("arbiter").and_then(|a| a.get("idle_timeout_secs")).and_then(JsonValue::as_u64), Some(120));

    // Booting Saebyeok against the same disk file (with guard_mode="off") MUST fail-closed to Enforce!
    let saeb_reloaded = OsBusState::saebyeok_default();
    let (cs, bs) = handle_os_bus_http_request(&saeb_reloaded, "GET", "/v1/os/settings", "").unwrap();
    assert_eq!(cs, 200);
    let js = parse_json(&bs).unwrap();
    assert_eq!(js.get("settings").and_then(|s| s.get("guard_mode")).and_then(JsonValue::as_str), Some("enforce"));
    assert_eq!(js.get("live").and_then(|l| l.get("guard")).and_then(|g| g.get("mode")).and_then(JsonValue::as_str), Some("enforce"));
    assert_eq!(saeb_reloaded.guard.lock().unwrap().mode(), GuardMode::Enforce);
    assert_eq!(js.get("live").and_then(|l| l.get("fovea")).and_then(|f| f.get("max_tiles")).and_then(JsonValue::as_u64), Some(64));
    assert_eq!(js.get("live").and_then(|l| l.get("arbiter")).and_then(|a| a.get("lease_pinned")), Some(&JsonValue::Bool(true)));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_os_bus_guard_and_arbiter_reverse_sync_to_settings() {
    let tmp = unique_tmp_dir("rev_sync");
    let mut state = OsBusState::desktop_default();
    state.os_settings_path = tmp.join("os_settings.json");
    state.idle_budget_path = tmp.join("idle_budget.json");

    // POST /v1/os/arbiter -> reverse-syncs into state.os_settings and os_settings.json
    let (ac, ab) = handle_os_bus_http_request(
        &state,
        "POST",
        "/v1/os/arbiter",
        r#"{"reserve_pct":60.0,"idle_timeout_secs":75,"lease_pinned":true}"#,
    )
    .unwrap();
    assert_eq!(ac, 200, "arbiter POST failed: {ab}");

    // POST /v1/os/guard -> reverse-syncs into state.os_settings and os_settings.json
    let (gc, gb) =
        handle_os_bus_http_request(&state, "POST", "/v1/os/guard", r#"{"mode":"enforce"}"#)
            .unwrap();
    assert_eq!(gc, 200, "guard POST failed: {gb}");

    // GET /v1/os/settings must reflect both updates immediately without stale overwrite
    let (sc, sb) = handle_os_bus_http_request(&state, "GET", "/v1/os/settings", "").unwrap();
    assert_eq!(sc, 200);
    let js = parse_json(&sb).unwrap();
    let s = js.get("settings").unwrap();
    assert!((s.get("reserve_pct").and_then(JsonValue::as_f64).unwrap() - 60.0).abs() < 1e-6);
    assert_eq!(s.get("idle_timeout_secs").and_then(JsonValue::as_u64), Some(75));
    assert_eq!(s.get("lease_pinned"), Some(&JsonValue::Bool(true)));
    assert_eq!(s.get("guard_mode").and_then(JsonValue::as_str), Some("enforce"));

    // Verify persisted os_settings.json matches on disk
    let persisted = load_os_settings_from_path(&state.os_settings_path, GuardProfile::Desktop);
    assert!((persisted.reserve_pct - 60.0).abs() < 1e-6);
    assert_eq!(persisted.idle_timeout_secs, 75);
    assert!(persisted.lease_pinned);
    assert_eq!(persisted.guard_mode, GuardMode::Enforce);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_ui_console_static_allowlist_traversal_rejection_and_loopback_http() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = unique_tmp_dir("ui");
    let fonts_dir = tmp.join("fonts");
    std::fs::create_dir_all(&fonts_dir).unwrap();
    std::fs::write(tmp.join("index.html"), b"<!doctype html><title>DAEHAN</title>").unwrap();
    std::fs::write(tmp.join("styles.css"), b"body { background: #080B0E; }").unwrap();
    std::fs::write(tmp.join("app.js"), b"console.log('daehan');").unwrap();
    let fake_woff2 = vec![0x77, 0x4F, 0x46, 0x32, 0x00, 0x01, 0xFF, 0xFE];
    std::fs::write(fonts_dir.join("PretendardVariable.woff2"), &fake_woff2).unwrap();
    std::fs::write(fonts_dir.join("JetBrainsMono-Regular.woff2"), &fake_woff2).unwrap();
    let fake_png = vec![0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];
    std::fs::write(tmp.join("logo.png"), &fake_png).unwrap();

    let _ui_env = EnvVarGuard::set("DAEHAN_UI_DIR", &tmp);

    // Direct handler allowlist checks
    let (s, ct, cc, body) = handle_ui_console_request("GET", "/ui").expect("GET /ui");
    assert_eq!(s, 200);
    assert_eq!(ct, "text/html; charset=utf-8");
    assert_eq!(cc, "no-store");
    assert!(body.starts_with(b"<!doctype html>"));

    let (hs, _, _, hbody) = handle_ui_console_request("HEAD", "/ui").expect("HEAD /ui");
    assert_eq!(hs, 200);
    assert!(hbody.is_empty());

    let (ms, _, _, _) = handle_ui_console_request("POST", "/ui").expect("POST /ui -> 405");
    assert_eq!(ms, 405);

    let (cs, cct, _, cbody) =
        handle_ui_console_request("GET", "/ui/styles.css").expect("GET /ui/styles.css");
    assert_eq!(cs, 200);
    assert_eq!(cct, "text/css; charset=utf-8");
    assert!(cbody.starts_with(b"body"));

    let (fs, fct, fcc, fbody) =
        handle_ui_console_request("GET", "/ui/fonts/PretendardVariable.woff2").expect("font");
    assert_eq!(fs, 200);
    assert_eq!(fct, "font/woff2");
    assert_eq!(fcc, "public, max-age=86400");
    assert_eq!(fbody, fake_woff2);

    // Path traversal & non-allowlisted paths MUST be rejected (None)
    for bad in [
        "/ui/../Cargo.toml",
        "/ui/%2e%2e/Cargo.toml",
        "/ui/%2E%2E/Cargo.toml",
        "/ui/..\\Cargo.toml",
        "/ui/secret.txt",
        "/v1/models",
    ] {
        assert!(
            handle_ui_console_request("GET", bad).is_none(),
            "expected None rejection for '{bad}'"
        );
    }
    assert!(is_ui_console_path("/"));
    assert!(is_ui_console_path("/ui"));
    assert!(is_ui_console_path("/ui/styles.css"));
    assert!(!is_ui_console_path("/v1/models"));

    // End-to-end TCP loopback HTTP checks through handle_http_connection_v42
    let mut os_bus = OsBusState::desktop_default();
    os_bus.os_settings_path = tmp.join("http_settings.json");
    os_bus.idle_budget_path = tmp.join("http_idle.json");

    let resp_ui = send_loopback_http(&os_bus, b"GET /ui HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    let resp_ui_str = String::from_utf8_lossy(&resp_ui);
    assert!(resp_ui_str.starts_with("HTTP/1.1 200 OK"), "got: {resp_ui_str}");
    assert!(resp_ui_str.contains("Content-Type: text/html; charset=utf-8"));
    assert!(resp_ui_str.contains("<title>DAEHAN</title>"));

    let resp_font = send_loopback_http(
        &os_bus,
        b"GET /ui/fonts/PretendardVariable.woff2 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
    );
    let split_idx = resp_font
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP header separator");
    let font_hdr = std::str::from_utf8(&resp_font[..split_idx]).unwrap();
    let font_payload = &resp_font[split_idx + 4..];
    assert!(font_hdr.starts_with("HTTP/1.1 200 OK"));
    assert!(font_hdr.contains("Content-Type: font/woff2"));
    assert_eq!(font_payload, fake_woff2.as_slice());

    let resp_trav = send_loopback_http(
        &os_bus,
        b"GET /ui/../Cargo.toml HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
    );
    assert!(String::from_utf8_lossy(&resp_trav).starts_with("HTTP/1.1 404 Not Found"));

    let resp_settings = send_loopback_http(
        &os_bus,
        b"GET /v1/os/settings HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
    );
    let resp_settings_str = String::from_utf8_lossy(&resp_settings);
    assert!(resp_settings_str.starts_with("HTTP/1.1 200 OK"));
    assert!(resp_settings_str.contains("\"schema_bounds\""));

    let resp_root = send_loopback_http(&os_bus, b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(String::from_utf8_lossy(&resp_root).starts_with("HTTP/1.1 200 OK"));

    let resp_head = send_loopback_http(&os_bus, b"HEAD /ui/logo.png HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    let head_split = resp_head.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
    let head_hdr = std::str::from_utf8(&resp_head[..head_split]).unwrap();
    assert!(head_hdr.starts_with("HTTP/1.1 200 OK"));
    assert!(head_hdr.contains("Content-Type: image/png"));
    assert!(resp_head[head_split + 4..].is_empty());

    let resp_405 = send_loopback_http(&os_bus, b"POST /ui HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n");
    assert!(String::from_utf8_lossy(&resp_405).starts_with("HTTP/1.1 405 Method Not Allowed"));

    let resp_s405 = send_loopback_http(&os_bus, b"DELETE /v1/os/settings HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(String::from_utf8_lossy(&resp_s405).starts_with("HTTP/1.1 405 Method Not Allowed"));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_w15_os_settings_a11y_sleep_exclusion_legacy_json_and_ui_js_allowlist() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = unique_tmp_dir("a11y_w15");
    let mut state = OsBusState::desktop_default();
    state.os_settings_path = tmp.join("os_settings.json");
    state.idle_budget_path = tmp.join("idle_budget.json");

    // 1. Default GET exposes all 7 new a11y/sleep-exclusion fields and schema bounds.
    let (c0, b0) = handle_os_bus_http_request(&state, "GET", "/v1/os/settings", "").unwrap();
    assert_eq!(c0, 200);
    let j0 = parse_json(&b0).unwrap();
    let s0 = j0.get("settings").unwrap();
    assert_eq!(s0.get("font_scale_pct").and_then(JsonValue::as_u64), Some(100));
    assert_eq!(s0.get("high_contrast"), Some(&JsonValue::Bool(false)));
    assert_eq!(s0.get("reduce_motion"), Some(&JsonValue::Bool(false)));
    assert_eq!(s0.get("screen_reader_hints"), Some(&JsonValue::Bool(true)));
    assert_eq!(s0.get("keyboard_hints"), Some(&JsonValue::Bool(true)));
    assert_eq!(s0.get("ubuntu_a11y_sync"), Some(&JsonValue::Bool(true)));
    assert_eq!(s0.get("sleep_excluded_apps").and_then(JsonValue::as_array).unwrap().len(), 0);
    let bounds = j0.get("schema_bounds").unwrap();
    assert_eq!(bounds.get("font_scale_pct").and_then(|v| v.get("max")).and_then(JsonValue::as_u64), Some(150));
    assert_eq!(bounds.get("sleep_excluded_apps").and_then(|v| v.get("max_entries")).and_then(JsonValue::as_u64), Some(32));

    // 2. POST + PATCH update and persist all 7 new fields, and reset restores defaults.
    let patch_body = r#"{
        "font_scale_pct": 135,
        "high_contrast": true,
        "reduce_motion": true,
        "screen_reader_hints": false,
        "keyboard_hints": false,
        "ubuntu_a11y_sync": false,
        "sleep_excluded_apps": ["steam", "obs-studio", "blender"]
    }"#;
    let (cp, bp) = handle_os_bus_http_request(&state, "PATCH", "/v1/os/settings", patch_body).unwrap();
    assert_eq!(cp, 200, "PATCH failed: {bp}");
    let sp = parse_json(&bp).unwrap().get("settings").unwrap().clone();
    assert_eq!(sp.get("font_scale_pct").and_then(JsonValue::as_u64), Some(135));
    assert_eq!(sp.get("high_contrast"), Some(&JsonValue::Bool(true)));
    assert_eq!(sp.get("reduce_motion"), Some(&JsonValue::Bool(true)));
    assert_eq!(sp.get("screen_reader_hints"), Some(&JsonValue::Bool(false)));
    assert_eq!(sp.get("keyboard_hints"), Some(&JsonValue::Bool(false)));
    assert_eq!(sp.get("ubuntu_a11y_sync"), Some(&JsonValue::Bool(false)));
    let apps: Vec<&str> = sp.get("sleep_excluded_apps").and_then(JsonValue::as_array).unwrap()
        .iter().map(|v| v.as_str().unwrap()).collect();
    assert_eq!(apps, vec!["steam", "obs-studio", "blender"]);

    let reloaded = load_os_settings_from_path(&state.os_settings_path, GuardProfile::Desktop);
    assert_eq!(reloaded.font_scale_pct, 135);
    assert!(reloaded.high_contrast && reloaded.reduce_motion);
    assert!(!reloaded.screen_reader_hints && !reloaded.keyboard_hints && !reloaded.ubuntu_a11y_sync);
    assert_eq!(reloaded.sleep_excluded_apps, vec!["steam", "obs-studio", "blender"]);

    // 3. Validation 422 on out-of-range font_scale_pct, wrong types, and invalid sleep_excluded_apps.
    let too_many_json = format!(
        "{{\"sleep_excluded_apps\":[{}]}}",
        (0..33).map(|i| format!("\"app-{i}\"")).collect::<Vec<_>>().join(",")
    );
    let long_app_json = format!("{{\"sleep_excluded_apps\":[\"{}\"]}}", "x".repeat(65));
    for (payload, code_key) in [
        (r#"{"font_scale_pct":99}"#, "invalid_font_scale_pct"),
        (r#"{"font_scale_pct":151}"#, "invalid_font_scale_pct"),
        (r#"{"high_contrast":"yes"}"#, "invalid_high_contrast"),
        (r#"{"reduce_motion":1}"#, "invalid_reduce_motion"),
        (r#"{"screen_reader_hints":"true"}"#, "invalid_screen_reader_hints"),
        (r#"{"keyboard_hints":null}"#, "invalid_keyboard_hints"),
        (r#"{"ubuntu_a11y_sync":0}"#, "invalid_ubuntu_a11y_sync"),
        (r#"{"sleep_excluded_apps":"steam"}"#, "invalid_sleep_excluded_apps"),
        (r#"{"sleep_excluded_apps":[""]}"#, "invalid_sleep_excluded_apps"),
        (r#"{"sleep_excluded_apps":["   "]}"#, "invalid_sleep_excluded_apps"),
        (r#"{"sleep_excluded_apps":["bad\napp"]}"#, "invalid_sleep_excluded_apps"),
        (r#"{"sleep_excluded_apps":["bad\u0000app"]}"#, "invalid_sleep_excluded_apps"),
        (too_many_json.as_str(), "invalid_sleep_excluded_apps"),
        (long_app_json.as_str(), "invalid_sleep_excluded_apps"),
    ] {
        let (ce, be) = handle_os_bus_http_request(&state, "POST", "/v1/os/settings", payload).unwrap();
        assert_eq!(ce, 422, "expected 422 for {payload}, got {ce}: {be}");
        assert!(be.contains(code_key), "expected {code_key} in {be}");
    }

    // 4. Reset restores all new fields to defaults.
    let (cr, br) = handle_os_bus_http_request(&state, "POST", "/v1/os/settings/reset", "").unwrap();
    assert_eq!(cr, 200);
    let sr = parse_json(&br).unwrap().get("settings").unwrap().clone();
    assert_eq!(sr.get("font_scale_pct").and_then(JsonValue::as_u64), Some(100));
    assert_eq!(sr.get("high_contrast"), Some(&JsonValue::Bool(false)));
    assert_eq!(sr.get("ubuntu_a11y_sync"), Some(&JsonValue::Bool(true)));
    assert_eq!(sr.get("sleep_excluded_apps").and_then(JsonValue::as_array).unwrap().len(), 0);

    // 5. Backward-compatible load of legacy JSON missing all 7 new fields.
    let legacy_path = tmp.join("legacy_os_settings.json");
    std::fs::write(
        &legacy_path,
        r#"{"reserve_pct":40.0,"idle_timeout_secs":90,"lease_pinned":true,"power_deepsleep_sec":300,"guard_mode":"enforce","max_parallel_workspaces":4,"seat0_human_preempt":true,"fovea_diff_threshold":16,"fovea_max_tiles":64,"auto_sleep_enabled":false,"sleep_tbw_cap_gb":10,"kv_quant_mode":"f32","theme_orientation":"portrait","language":"en"}"#,
    ).unwrap();
    let legacy = load_os_settings_from_path(&legacy_path, GuardProfile::Desktop);
    assert!((legacy.reserve_pct - 40.0).abs() < 1e-6);
    assert_eq!(legacy.language, "en");
    assert_eq!(legacy.font_scale_pct, 100);
    assert!(!legacy.high_contrast && !legacy.reduce_motion);
    assert!(legacy.screen_reader_hints && legacy.keyboard_hints && legacy.ubuntu_a11y_sync);
    assert!(legacy.sleep_excluded_apps.is_empty());

    // 6. Static /ui allowlist for /ui/fs_picker.js and /ui/a11y_i18n.js (direct + loopback HTTP).
    let ui_dir = tmp.join("ui_w15");
    std::fs::create_dir_all(&ui_dir).unwrap();
    std::fs::write(ui_dir.join("fs_picker.js"), b"/* daehan fs picker */\n").unwrap();
    std::fs::write(ui_dir.join("a11y_i18n.js"), b"/* daehan a11y i18n */\n").unwrap();
    let _ui_env = EnvVarGuard::set("DAEHAN_UI_DIR", &ui_dir);

    for (p, marker) in [
        ("/ui/fs_picker.js", "daehan fs picker"),
        ("/fs_picker.js", "daehan fs picker"),
        ("/ui/a11y_i18n.js", "daehan a11y i18n"),
        ("/a11y_i18n.js", "daehan a11y i18n"),
    ] {
        assert!(is_ui_console_path(p), "expected allowlisted path {p}");
        let (st, ct, cc, bytes) = handle_ui_console_request("GET", p).expect("allowlisted asset");
        assert_eq!((st, ct, cc), (200, "application/javascript; charset=utf-8", "no-store"));
        assert!(String::from_utf8_lossy(&bytes).contains(marker));
    }
    for (route, marker) in [("/ui/fs_picker.js", "daehan fs picker"), ("/ui/a11y_i18n.js", "daehan a11y i18n")] {
        let req = format!("GET {route} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        let resp = String::from_utf8_lossy(&send_loopback_http(&state, req.as_bytes())).into_owned();
        assert!(resp.starts_with("HTTP/1.1 200 OK"), "got: {resp}");
        assert!(resp.contains("Content-Type: application/javascript; charset=utf-8"));
        assert!(resp.contains(marker));
    }

    let _ = std::fs::remove_dir_all(&tmp);
}
