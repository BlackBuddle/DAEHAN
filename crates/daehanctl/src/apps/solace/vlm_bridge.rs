// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `DAEHAN Solace v3.6.0` live telemetry context, fail-closed VLM screen-image privacy gate,
//! `smart_resize_grid` + `sensory://<slot>` bridge, and `click_visual_point` `[0..1000]` grounding
//! (`#![forbid(unsafe_code)]`, `0` external crates).

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use daehan_contract::GuardMode;
use daehan_core::{BackendChatRole, BackendInferRequest, JsonValue, RgbImage};

use crate::apps::vlm::{
    decode_wire_image_url, smart_resize_grid, unproject_point_1000, SmartResizeMeta,
    DEFAULT_VLM_MAX_PIXELS, DEFAULT_VLM_MIN_PIXELS, VISION_PLACEHOLDER,
};
use crate::openai_wire::{http_status_text, GatewayAdmissionControl};
use crate::providers::CascadeRouter;

use super::contract::{
    MonitorRect, SolaceActionIntent, SolaceElementRef, SolacePlanRequest, SOLACE_MAX_LABEL_CHARS,
};
use super::prompt_plan::{sanitize_atspi_text, SolaceValidationError};

/// Live gateway runtime context injected into `/v1/solace/*` routes from `openai_server`.
pub struct SolaceRuntimeContext<'a> {
    pub admission: &'a GatewayAdmissionControl,
    pub queue_timeout: Duration,
    pub router: Option<&'a CascadeRouter>,
    pub kv_free_pct: f32,
    pub vram_free_pct: f32,
    pub psi_10ms_pct: f32,
    pub sensory_dir: Option<&'a Path>,
    pub disconnected_fn: Option<&'a dyn Fn() -> bool>,
    pub guard_mode: GuardMode,
}

impl SolaceRuntimeContext<'_> {
    #[must_use]
    pub fn is_disconnected(&self) -> bool {
        self.disconnected_fn.is_some_and(|f| f())
    }
}

/// Decoded & `32x32`-grid-aligned monitor screenshot ready to attach to a VLM inference request.
#[derive(Debug, Clone)]
pub struct PreparedVlmImage {
    pub image: RgbImage,
    pub meta: SmartResizeMeta,
    pub monitor: MonitorRect,
}

/// Parse Linux PSI `some avg10=<pct>` value from `/proc/pressure/{cpu,memory}` content.
#[must_use]
pub fn parse_psi_avg10_pct(raw: &str) -> Option<f32> {
    for line in raw.lines().map(str::trim).filter(|l| l.starts_with("some ")) {
        for tok in line.split_whitespace() {
            if let Some(val) = tok.strip_prefix("avg10=") {
                if let Ok(p) = val.parse::<f32>() {
                    if p.is_finite() {
                        return Some(p.clamp(0.0, 100.0));
                    }
                }
            }
        }
    }
    None
}

/// Read real 10 s Linux CPU/memory PSI pressure percentage (`0.0` on non-Linux or unreadable).
#[must_use]
pub fn read_linux_psi_10ms_pct() -> f32 {
    #[cfg(target_os = "linux")]
    {
        let cpu = std::fs::read_to_string("/proc/pressure/cpu")
            .ok().and_then(|s| parse_psi_avg10_pct(&s)).unwrap_or(0.0);
        let mem = std::fs::read_to_string("/proc/pressure/memory")
            .ok().and_then(|s| parse_psi_avg10_pct(&s)).unwrap_or(0.0);
        cpu.max(mem)
    }
    #[cfg(not(target_os = "linux"))]
    {
        0.0
    }
}

/// Compute free VRAM % from DRM sysfs `mem_info_vram_total` and `mem_info_vram_used` byte counts.
#[must_use]
pub fn parse_sysfs_vram_free_pct(total_raw: &str, used_raw: &str) -> Option<f32> {
    let total = total_raw.trim().parse::<u64>().ok()?;
    let used = used_raw.trim().parse::<u64>().ok()?;
    (total > 0).then(|| ((total.saturating_sub(used) as f64 / total as f64) * 100.0).clamp(0.0, 100.0) as f32)
}

/// Parse free VRAM % from `nvidia-smi --query-gpu=memory.free,memory.total --format=csv,noheader,nounits`.
#[must_use]
pub fn parse_nvidia_smi_vram_free_pct(csv_raw: &str) -> Option<f32> {
    for line in csv_raw.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let mut parts = line.split(',').map(str::trim);
        if let (Some(free_s), Some(total_s)) = (parts.next(), parts.next()) {
            if let (Ok(free), Ok(total)) = (free_s.parse::<f64>(), total_s.parse::<f64>()) {
                if free.is_finite() && total.is_finite() && total > 0.0 {
                    return Some(((free / total) * 100.0).clamp(0.0, 100.0) as f32);
                }
            }
        }
    }
    None
}

fn query_nvidia_smi_vram_free_pct_cached() -> f32 {
    static NVIDIA_SMI_VRAM_CACHE: OnceLock<Mutex<Option<(Instant, f32)>>> = OnceLock::new();
    const NVIDIA_SMI_TTL: Duration = Duration::from_secs(2);
    const NVIDIA_SMI_TIMEOUT: Duration = Duration::from_millis(250);

    let cache = NVIDIA_SMI_VRAM_CACHE.get_or_init(|| Mutex::new(None));
    let now = Instant::now();
    if let Ok(guard) = cache.lock() {
        if let Some((ts, pct)) = *guard {
            if now.saturating_duration_since(ts) < NVIDIA_SMI_TTL {
                return pct;
            }
        }
    }

    let pct = (|| -> f32 {
        let mut child = match Command::new("nvidia-smi")
            .args([
                "--query-gpu=memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(c) => c,
            Err(_) => return -1.0,
        };
        let deadline = Instant::now() + NVIDIA_SMI_TIMEOUT;
        let status = loop {
            match child.try_wait() {
                Ok(Some(st)) => break Some(st),
                Ok(None) => {
                    if Instant::now() >= deadline {
                        let _ = child.kill();
                        let _ = child.wait();
                        break None;
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(_) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
            }
        };
        let Some(st) = status else {
            return -1.0;
        };
        if !st.success() {
            return -1.0;
        }
        let Some(stdout) = child.stdout.take() else {
            return -1.0;
        };
        let mut buf = Vec::with_capacity(256);
        if stdout.take(4096).read_to_end(&mut buf).is_err() {
            return -1.0;
        }
        let raw = String::from_utf8_lossy(&buf);
        parse_nvidia_smi_vram_free_pct(&raw).unwrap_or(-1.0)
    })();

    if let Ok(mut guard) = cache.lock() {
        *guard = Some((Instant::now(), pct));
    }
    pct
}

/// Query real non-blocking free VRAM % when exposed by Linux DRM sysfs or cached `nvidia-smi`,
/// or honest `-1.0`.
#[must_use]
pub fn query_live_vram_free_pct() -> f32 {
    #[cfg(target_os = "linux")]
    if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(s) = name.to_str() else { continue };
            if !s.starts_with("card") || s.contains('-') { continue; }
            let dev = entry.path().join("device");
            if let (Ok(t), Ok(u)) = (
                std::fs::read_to_string(dev.join("mem_info_vram_total")),
                std::fs::read_to_string(dev.join("mem_info_vram_used")),
            ) {
                if let Some(pct) = parse_sysfs_vram_free_pct(&t, &u) { return pct; }
            }
        }
    }
    query_nvidia_smi_vram_free_pct_cached()
}

/// Returns `true` if an AT-SPI2 element represents a password or sensitive entry field.
#[must_use]
pub fn is_password_element(el: &SolaceElementRef) -> bool {
    if el.is_password { return true; }
    let role_lc = el.role.to_ascii_lowercase();
    if role_lc.contains("password") || role_lc.contains("sensitive") {
        return true;
    }
    let label_lc = el.label.to_lowercase();
    for tok in ["password", "passcode", "passphrase", "secret", "비밀번호", "암호", "보안코드"] {
        if label_lc.contains(tok) {
            return true;
        }
    }
    for word in ["pin", "otp", "2fa", "cvv", "totp"] {
        let lb = label_lc.as_bytes();
        let wb = word.as_bytes();
        if lb.len() >= wb.len() {
            for i in 0..=(lb.len() - wb.len()) {
                if &lb[i..i + wb.len()] == wb {
                    let left_ok = i == 0 || !lb[i - 1].is_ascii_alphanumeric();
                    let right_ok = i + wb.len() == lb.len() || !lb[i + wb.len()].is_ascii_alphanumeric();
                    if left_ok && right_ok {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Returns `true` if any AT-SPI2 element on screen is a password/sensitive control.
#[must_use]
pub fn has_sensitive_or_password_element(elements: &[SolaceElementRef]) -> bool {
    elements.iter().any(is_password_element)
}

/// Resolve target [`MonitorRect`] from `screen_monitor` (defaults to primary or index `0`).
pub fn resolve_screen_monitor<'a>(
    monitors: &'a [MonitorRect],
    screen_monitor: Option<usize>,
) -> Result<&'a MonitorRect, String> {
    if monitors.is_empty() {
        return Err("no active MonitorRect available for visual grounding".to_owned());
    }
    if let Some(idx) = screen_monitor {
        monitors.get(idx).ok_or_else(|| {
            format!("screen_monitor index {idx} out of range (monitors.len()={})", monitors.len())
        })
    } else {
        monitors.iter().find(|m| m.is_primary).or_else(|| monitors.first())
            .ok_or_else(|| "no active MonitorRect available".to_owned())
    }
}

fn resolve_sensory_ring_file(sensory_dir: Option<&Path>) -> Option<PathBuf> {
    let p = sensory_dir?;
    Some(if p.is_dir() { p.join("sensory_multi.ring") } else { p.to_path_buf() })
}

/// Blackout (`0x00` solid RGB) every password/sensitive AT-SPI element ROI with `+8 px` padding
/// on `img` before any VLM prefill/inference. Fails closed on degenerate/un-maskable bounds.
pub fn blackout_password_element_rois(
    img: &mut RgbImage,
    mon: &MonitorRect,
    elements: &[SolaceElementRef],
) -> Result<usize, String> {
    if mon.width == 0 || mon.height == 0 || img.width == 0 || img.height == 0 {
        return Err("degenerate monitor or image dimensions for password ROI masking".to_owned());
    }
    let sx = (img.width as f64) / (mon.width as f64);
    let sy = (img.height as f64) / (mon.height as f64);
    let mut masked = 0usize;
    for el in elements.iter().filter(|e| is_password_element(e)) {
        let [bx, by, bw, bh] = el.bounds;
        if bw <= 0 || bh <= 0 {
            return Err("degenerate password element bounds cannot be masked fail-closed".to_owned());
        }
        let rel_x0 = f64::from(bx.saturating_sub(mon.x)) * sx;
        let rel_y0 = f64::from(by.saturating_sub(mon.y)) * sy;
        let rel_x1 = f64::from(bx.saturating_sub(mon.x).saturating_add(bw)) * sx;
        let rel_y1 = f64::from(by.saturating_sub(mon.y).saturating_add(bh)) * sy;
        let x0 = (rel_x0.floor() as isize).saturating_sub(8).clamp(0, img.width as isize) as usize;
        let y0 = (rel_y0.floor() as isize).saturating_sub(8).clamp(0, img.height as isize) as usize;
        let x1 = (rel_x1.ceil() as isize).saturating_add(8).clamp(0, img.width as isize) as usize;
        let y1 = (rel_y1.ceil() as isize).saturating_add(8).clamp(0, img.height as isize) as usize;
        for py in y0..y1 {
            let row_start = (py * img.width + x0) * 3;
            let row_end = (py * img.width + x1) * 3;
            if row_end <= img.data.len() {
                img.data[row_start..row_end].fill(0x00);
            }
        }
        masked += 1;
    }
    Ok(masked)
}

/// 1-shot crop-zoom helper clamping `[x, y, w, h]` into `10..=500 px` within `raw_img`.
pub fn crop_zoom_region(raw_img: &RgbImage, rect: [i32; 4]) -> Result<RgbImage, String> {
    if raw_img.width < 10 || raw_img.height < 10 {
        return Err("source image too small for crop_zoom_region (min 10x10)".to_owned());
    }
    let w = (rect[2].clamp(10, 500) as usize).min(raw_img.width);
    let h = (rect[3].clamp(10, 500) as usize).min(raw_img.height);
    let x0 = (rect[0].max(0) as usize).min(raw_img.width.saturating_sub(w));
    let y0 = (rect[1].max(0) as usize).min(raw_img.height.saturating_sub(h));
    let mut out = vec![0u8; w * h * 3];
    for row in 0..h {
        let src_off = ((y0 + row) * raw_img.width + x0) * 3;
        let dst_off = row * w * 3;
        out[dst_off..dst_off + w * 3].copy_from_slice(&raw_img.data[src_off..src_off + w * 3]);
    }
    RgbImage::from_raw_rgb24(w, h, out)
}

/// Enforce privacy ROI masking, decode `screen_image`, and resize via `smart_resize_grid`.
pub fn prepare_solace_vlm_image(
    req: &SolacePlanRequest,
    supports_vision: bool,
    sensory_dir: Option<&Path>,
) -> Result<Option<PreparedVlmImage>, (u16, &'static str, String)> {
    let Some(ref uri) = req.screen_image else { return Ok(None); };
    if !supports_vision {
        if req.elements.is_empty() {
            return Err((400, "Bad Request", "screen_image requires a vision-capable backend when elements is empty".to_owned()));
        }
        return Ok(None);
    }
    let mon = resolve_screen_monitor(&req.monitors, req.screen_monitor)
        .map_err(|msg| (400, "Bad Request", msg))?;
    if mon.width == 0 || mon.height == 0 {
        return Err((400, "Bad Request", "target screen_monitor has zero width or height".to_owned()));
    }
    let ring_file = resolve_sensory_ring_file(sensory_dir);
    let mut raw_img = decode_wire_image_url(uri, true, ring_file.as_deref())
        .map_err(|e| (e.http_status, http_status_text(e.http_status), e.message))?;
    if has_sensitive_or_password_element(&req.elements) {
        blackout_password_element_rois(&mut raw_img, mon, &req.elements)
            .map_err(|msg| (400, "Bad Request", msg))?;
    }
    let (resized, meta) = smart_resize_grid(&raw_img, DEFAULT_VLM_MIN_PIXELS, DEFAULT_VLM_MAX_PIXELS)
        .map_err(|msg| (400, "Bad Request", msg))?;
    Ok(Some(PreparedVlmImage { image: resized, meta, monitor: mon.clone() }))
}

/// Attach a prepared screenshot and Qwen3.6 `VISION_PLACEHOLDER` to the user turn message.
pub fn attach_vlm_image_to_infer_req(infer_req: &mut BackendInferRequest, vlm: PreparedVlmImage) {
    if let Some(msg) = infer_req.messages.iter_mut().rev().find(|m| m.role == BackendChatRole::User) {
        let (safe_name, _) = sanitize_atspi_text(&vlm.monitor.name, 32);
        let prefix = format!(
            "{VISION_PLACEHOLDER}\nattached_screen_monitor: {}({}x{}+{}+{}, vit_tokens={})\n",
            safe_name, vlm.monitor.width, vlm.monitor.height, vlm.monitor.x, vlm.monitor.y,
            vlm.meta.merged_token_count(),
        );
        msg.content = format!("{prefix}{}", msg.content);
        msg.images.push(vlm.image);
    }
}

/// Parse and unproject closed tool `click_visual_point` `[0..1000]` arguments to monitor pixels.
pub fn parse_click_visual_point_args(
    args: &JsonValue,
    target_monitor: Option<&MonitorRect>,
) -> Result<SolaceActionIntent, SolaceValidationError> {
    let mon = target_monitor.ok_or_else(|| {
        SolaceValidationError::InvalidToolArguments("click_visual_point requires a valid active MonitorRect".to_owned())
    })?;
    if mon.width == 0 || mon.height == 0 {
        return Err(SolaceValidationError::InvalidToolArguments("click_visual_point target monitor has zero dimensions".to_owned()));
    }
    let x_norm = args.get("x_norm").and_then(JsonValue::as_f64).ok_or_else(|| {
        SolaceValidationError::InvalidToolArguments("click_visual_point requires numeric x_norm in [0, 1000]".to_owned())
    })? as f32;
    let y_norm = args.get("y_norm").and_then(JsonValue::as_f64).ok_or_else(|| {
        SolaceValidationError::InvalidToolArguments("click_visual_point requires numeric y_norm in [0, 1000]".to_owned())
    })? as f32;
    let button = match args.get("button") {
        None | Some(JsonValue::Null) => 1u8,
        Some(v) => v.as_u64().and_then(|n| u8::try_from(n).ok()).filter(|&b| (1..=3).contains(&b))
            .ok_or_else(|| SolaceValidationError::InvalidToolArguments("click_visual_point button must be 1..=3".to_owned()))?,
    };
    let tap_count = match args.get("tap_count") {
        None | Some(JsonValue::Null) => 1u8,
        Some(v) => v.as_u64().and_then(|n| u8::try_from(n).ok()).filter(|&t| (1..=2).contains(&t))
            .ok_or_else(|| SolaceValidationError::InvalidToolArguments("click_visual_point tap_count must be 1..=2".to_owned()))?,
    };
    let (label, _) = sanitize_atspi_text(args.get("label").and_then(JsonValue::as_str).unwrap_or(""), SOLACE_MAX_LABEL_CHARS);
    let pt = unproject_point_1000([x_norm, y_norm], mon.width as usize, mon.height as usize)
        .map_err(SolaceValidationError::InvalidToolArguments)?;
    let dx = (pt.x as i32).min((mon.width as i32).saturating_sub(1));
    let dy = (pt.y as i32).min((mon.height as i32).saturating_sub(1));
    Ok(SolaceActionIntent::ClickVisualPoint {
        x_px: mon.x.saturating_add(dx), y_px: mon.y.saturating_add(dy), button, tap_count, label,
    })
}

/// Produce a concise single-paragraph reasoning summary from extracted `<think>` text.
#[must_use]
pub fn summarize_reasoning(raw: &str, max_chars: usize) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(max_chars).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, RwLock};

    use daehan_contract::{to_hex_lower, KvQuantMode, PendingApproval};
    use daehan_core::{
        encode_base64, parse_json, BackendCapabilities, BackendError, BackendFinishReason,
        BackendInferResponse, BackendKind, ModelDescriptor, StreamTokenChunk,
    };

    use crate::apps::solace::contract::{parse_hex_16, parse_hex_32};
    use crate::apps::solace::SolaceBridgeState;
    use crate::openai_server::handle_http_connection_v36;

    struct VlmTestBackend {
        supports_vision: bool,
        reply: String,
        infer_calls: Arc<AtomicUsize>,
        saw_image: Arc<AtomicBool>,
    }

    impl daehan_core::InferenceBackendPort for VlmTestBackend {
        fn backend_kind(&self) -> BackendKind { BackendKind::NativeDaehan }
        fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError> { Ok(vec![]) }
        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities { supports_vision: self.supports_vision, ..BackendCapabilities::default() }
        }
        fn infer(&self, req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError> {
            self.infer_calls.fetch_add(1, Ordering::AcqRel);
            if req.messages.iter().any(|m| !m.images.is_empty()) {
                self.saw_image.store(true, Ordering::Release);
            }
            Ok(BackendInferResponse {
                model_id: req.model_id.clone(), content: self.reply.clone(), tool_calls: Vec::new(),
                finish_reason: BackendFinishReason::Stop, prompt_tokens: 24, completion_tokens: 18,
                elapsed_ms: 9.0, tokens_per_sec: 145.5, first_token_logprobs: Vec::new(),
            })
        }
        fn infer_stream(
            &self, req: &BackendInferRequest, on_chunk: &mut dyn FnMut(&StreamTokenChunk) -> bool,
        ) -> Result<BackendInferResponse, BackendError> {
            let resp = self.infer(req)?;
            let _ = on_chunk(&StreamTokenChunk {
                token_id: Some(1), text_delta: resp.content.clone(), is_final: true,
                finish_reason: Some("stop".to_owned()), prompt_tokens: resp.prompt_tokens,
                completion_tokens: resp.completion_tokens,
            });
            Ok(resp)
        }
        fn health_check(&self) -> Result<(), BackendError> { Ok(()) }
    }

    fn loopback_v36(
        method: &str, path: &str, body: &str, backend: &dyn daehan_core::InferenceBackendPort,
        solace: &SolaceBridgeState, admission: &GatewayAdmissionControl, timeout: Duration,
    ) -> (u16, String) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("addr");
        let req = format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let client = std::thread::spawn(move || {
            let mut s = TcpStream::connect(addr).expect("connect");
            s.write_all(req.as_bytes()).expect("write");
            let mut raw = String::new();
            s.read_to_string(&mut raw).expect("read");
            let (head, b) = raw.split_once("\r\n\r\n").expect("http sep");
            let code = head.lines().next().and_then(|l| l.split_whitespace().nth(1)).unwrap().parse::<u16>().unwrap();
            (code, b.to_owned())
        });
        let (srv_stream, _) = listener.accept().expect("accept");
        let (model, counter, shutdown) = (RwLock::new("qwen3.6-vlm".to_owned()), AtomicU64::new(1), AtomicBool::new(false));
        let router = CascadeRouter::local_only();
        handle_http_connection_v36(
            srv_stream, backend, None, None, None, &model, &counter, &shutdown, solace, &router, admission, timeout,
        ).expect("handle_http_connection_v36");
        client.join().expect("client join")
    }

    #[test]
    fn test_parse_nvidia_smi_vram_free_pct() {
        assert_eq!(parse_nvidia_smi_vram_free_pct("9216, 12288\n"), Some(75.0));
        assert_eq!(
            parse_nvidia_smi_vram_free_pct("\nwarning line\n3072, 12288\n6144, 12288\n"),
            Some(25.0)
        );
        assert_eq!(parse_nvidia_smi_vram_free_pct("15000, 12288\n"), Some(100.0));
        assert_eq!(parse_nvidia_smi_vram_free_pct("-5, 12288\n"), Some(0.0));
        assert_eq!(parse_nvidia_smi_vram_free_pct("0, 0\n"), None);
        assert_eq!(parse_nvidia_smi_vram_free_pct("N/A, N/A\n"), None);
        assert_eq!(parse_nvidia_smi_vram_free_pct("   \n\n"), None);
    }

    #[test]
    fn test_e2_spine_solace_v36_status_drain_vlm_grounding_and_password_privacy() {
        assert_eq!(parse_psi_avg10_pct("some avg10=12.50 avg60=3.00 total=1\n"), Some(12.5));
        assert_eq!(parse_sysfs_vram_free_pct("1000\n", "250\n"), Some(75.0));

        let img = RgbImage::deterministic_test_pattern(32, 32, 9);
        let bmp_uri = format!("data:image/bmp;base64,{}", encode_base64(&img.to_bmp_24_bytes()));
        let reply = "<think>화면 중앙 확인 <tool_call>ignored</think>중앙 버튼을 선택합니다.\
<tool_call>{\"name\":\"click_visual_point\",\"arguments\":{\"x_norm\":500,\"y_norm\":500,\"button\":1,\"tap_count\":1,\"label\":\"확인\"}}</tool_call>";
        let (calls, saw_img) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicBool::new(false)));
        let backend = VlmTestBackend {
            supports_vision: true, reply: reply.to_owned(),
            infer_calls: Arc::clone(&calls), saw_image: Arc::clone(&saw_img),
        };
        let admission = GatewayAdmissionControl::new(2, KvQuantMode::RhtInt8);
        admission.update_kv_free_pct(84.25);
        let tmp_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.tmp");
        let _ = std::fs::create_dir_all(&tmp_dir);
        let key_path = tmp_dir.join(format!("solace_v36_e2_{}.key", std::process::id()));
        let key_bytes = [0x5Au8; 32];
        std::fs::write(&key_path, to_hex_lower(&key_bytes)).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&key_path, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
        let solace = SolaceBridgeState::new(None, Some(key_path.clone()), true);

        // 1. Live telemetry on GET /v1/solace/status (no hardcoded 15.0% spoof!)
        let (st_code, st_body) = loopback_v36("GET", "/v1/solace/status", "", &backend, &solace, &admission, Duration::from_secs(1));
        assert_eq!(st_code, 200, "status: {st_body}");
        let st = parse_json(&st_body).unwrap();
        assert_eq!(st.get("ready"), Some(&JsonValue::Bool(true)));
        assert_eq!(st.get("free_slots").and_then(JsonValue::as_u64), Some(2));
        assert_eq!(st.get("queued_requests").and_then(JsonValue::as_u64), Some(0));
        assert_eq!(st.get("kv_free_pct").and_then(JsonValue::as_f64), Some(84.25));
        assert_eq!(st.get("vlm_capable"), Some(&JsonValue::Bool(true)));
        assert_eq!(st.get("solace_version").and_then(JsonValue::as_str), Some("3.7.0"));
        let vram = st.get("vram_free_pct").and_then(JsonValue::as_f64).unwrap();
        assert!((vram - 15.0).abs() > 0.01 && (vram - 15.2).abs() > 0.01);

        // 2. POST /v1/solace/plan -> 503 during Drain or saturation + 400 on deep JSON (>64)
        {
            let _drain = admission.begin_drain_and_wait(Duration::from_millis(50));
            let (d_code, d_body) = loopback_v36("POST", "/v1/solace/plan", r#"{"goal":"t"}"#, &backend, &solace, &admission, Duration::ZERO);
            assert_eq!(d_code, 503, "drain: {d_body}");
            assert!(d_body.contains("capacity_exhausted"));
        }
        {
            let _s1 = admission.try_acquire_infer(Duration::ZERO, &|| false).unwrap();
            let _s2 = admission.try_acquire_infer(Duration::ZERO, &|| false).unwrap();
            let (sat_code, _) = loopback_v36("POST", "/v1/solace/plan", r#"{"goal":"t"}"#, &backend, &solace, &admission, Duration::ZERO);
            assert_eq!(sat_code, 503);
        }
        let deep = format!("{}{}", "[".repeat(70), "]".repeat(70));
        assert_eq!(loopback_v36("POST", "/v1/solace/plan", &deep, &backend, &solace, &admission, Duration::from_secs(1)).0, 400);

        // 3. v3.7 Password ROI Blackout: degenerate password rect -> 400 BEFORE backend call;
        //    valid password rect -> masked 0x00 in-place and succeeds cleanly (200).
        let bad_pw_req = format!(
            "{{\"session_id\":\"s-pw-bad\",\"goal\":\"로그인 화면 안내\",\"mode\":\"GuideOnly\",\"screen_image\":\"{bmp_uri}\",\"elements\":[{{\"mark_id\":1,\"app_name\":\"firefox\",\"role\":\"password text\",\"label\":\"pw\",\"bounds\":[1200,300,0,0]}}]}}"
        );
        let (bad_pw_code, bad_pw_body) = loopback_v36("POST", "/v1/solace/plan", &bad_pw_req, &backend, &solace, &admission, Duration::from_secs(1));
        assert_eq!(bad_pw_code, 400, "degenerate password screen: {bad_pw_body}");
        assert_eq!(calls.load(Ordering::Acquire), 0);

        let mut test_roi_img = RgbImage::from_raw_rgb24(64, 64, vec![0xCCu8; 64 * 64 * 3]).unwrap();
        let test_mon = MonitorRect { name: "DP-1".to_owned(), x: 0, y: 0, width: 64, height: 64, is_primary: true };
        let pw_el = SolaceElementRef {
            mark_id: 1, app_name: "firefox".to_owned(), role: "password text".to_owned(),
            label: "pw".to_owned(), bounds: [20, 20, 16, 12], focused: false, enabled: true,
            is_password: true, tainted: false,
        };
        assert_eq!(blackout_password_element_rois(&mut test_roi_img, &test_mon, &[pw_el]).unwrap(), 1);
        assert_eq!(test_roi_img.data[(25 * 64 + 25) * 3], 0x00);
        assert_eq!(test_roi_img.data[(0 * 64 + 0) * 3], 0xCC);
        assert_eq!(crop_zoom_region(&test_roi_img, [4, 4, 24, 24]).unwrap().width, 24);

        let ok_pw_req = format!(
            "{{\"session_id\":\"s-pw-ok\",\"goal\":\"로그인 화면 안내\",\"mode\":\"GuideOnly\",\"screen_image\":\"{bmp_uri}\",\"elements\":[{{\"mark_id\":1,\"app_name\":\"firefox\",\"role\":\"password text\",\"label\":\"pw\",\"bounds\":[1200,300,200,36]}}]}}"
        );
        let (ok_pw_code, ok_pw_body) = loopback_v36("POST", "/v1/solace/plan", &ok_pw_req, &backend, &solace, &admission, Duration::from_secs(1));
        assert_eq!(ok_pw_code, 200, "masked password screen: {ok_pw_body}");

        // 4. VLM screen_image + <think> + click_visual_point(500,500) -> exact center (2040, 540)
        let mon_json = r#"[{"name":"HDMI-0","x":1080,"y":0,"width":1920,"height":1080,"is_primary":true}]"#;
        let guide_req = format!("{{\"session_id\":\"s-vlm\",\"goal\":\"확인 클릭\",\"mode\":\"GuideOnly\",\"screen_image\":\"{bmp_uri}\",\"monitors\":{mon_json}}}");
        let (g_code, g_body) = loopback_v36("POST", "/v1/solace/plan", &guide_req, &backend, &solace, &admission, Duration::from_secs(1));
        assert_eq!(g_code, 200, "guide: {g_body}");
        assert!(saw_img.load(Ordering::Acquire));
        let gv = parse_json(&g_body).unwrap();
        assert_eq!(gv.get("vlm_used"), Some(&JsonValue::Bool(true)));
        assert!(gv.get("reasoning_summary").and_then(JsonValue::as_str).unwrap().contains("화면 중앙 확인"));
        let g_plan = gv.get("plan").unwrap();
        assert_eq!(g_plan.get("bounded_gui_ops").and_then(JsonValue::as_array).unwrap().len(), 0);
        assert_eq!(g_plan.get("overlay_ops").and_then(JsonValue::as_array).unwrap().len(), 2);

        // Self-window exclusion blocks click_visual_point inside solace_window_bounds
        let self_req = format!("{{\"session_id\":\"s-self\",\"goal\":\"확인\",\"mode\":\"CoPilot\",\"screen_image\":\"{bmp_uri}\",\"monitors\":{mon_json},\"solace_window_bounds\":[1900,400,300,300]}}");
        let (_, sb) = loopback_v36("POST", "/v1/solace/plan", &self_req, &backend, &solace, &admission, Duration::from_secs(1));
        assert_eq!(parse_json(&sb).unwrap().get("plan").unwrap().get("risk_tier").and_then(JsonValue::as_str), Some("Blocked"));

        // CoPilot -> AwaitingApproval + HMAC releases ButtonClick at exact (2040, 540)
        let copilot_req = format!("{{\"session_id\":\"s-vlm\",\"goal\":\"확인 클릭\",\"mode\":\"CoPilot\",\"screen_image\":\"{bmp_uri}\",\"monitors\":{mon_json}}}");
        let (c_code, c_body) = loopback_v36("POST", "/v1/solace/plan", &copilot_req, &backend, &solace, &admission, Duration::from_secs(1));
        assert_eq!(c_code, 200, "copilot: {c_body}");
        let cv = parse_json(&c_body).unwrap();
        assert_eq!(cv.get("state").and_then(JsonValue::as_str), Some("AwaitingApproval"));
        let nonce_hex = cv.get("approval_nonce_hex").and_then(JsonValue::as_str).unwrap();
        let digest_hex = cv.get("action_digest_hex").and_then(JsonValue::as_str).unwrap();
        let exp = cv.get("approval_expires_unix_ms").and_then(JsonValue::as_u64).unwrap();
        let pending = PendingApproval {
            session_id: "s-vlm".to_owned(), challenge_nonce: parse_hex_16(nonce_hex).unwrap(),
            action_sha256: parse_hex_32(digest_hex).unwrap(), expires_mono_ms: exp, consumed: false,
        };
        let app_body = format!(
            "{{\"session_id\":\"s-vlm\",\"nonce_hex\":\"{nonce_hex}\",\"action_digest_hex\":\"{digest_hex}\",\"provided_hmac_hex\":\"{}\"}}",
            to_hex_lower(&pending.compute_hmac(&key_bytes))
        );
        let (a_code, a_body) = loopback_v36("POST", "/v1/solace/approve", &app_body, &backend, &solace, &admission, Duration::from_secs(1));
        assert_eq!(a_code, 200, "approve: {a_body}");
        let av = parse_json(&a_body).unwrap();
        let ops = av.get("bounded_gui_ops").and_then(JsonValue::as_array).unwrap();
        assert_eq!((ops.len(), ops[0].get("x_px").and_then(JsonValue::as_u64), ops[0].get("y_px").and_then(JsonValue::as_u64)), (1, Some(2040), Some(540)));

        // Non-vision backend: 400 when elements empty, graceful fallback (vlm_used=false) when elements present
        let text_only = VlmTestBackend {
            supports_vision: false, reply: "안내합니다.".to_owned(),
            infer_calls: Arc::new(AtomicUsize::new(0)), saw_image: Arc::new(AtomicBool::new(false)),
        };
        assert_eq!(loopback_v36("POST", "/v1/solace/plan", &guide_req, &text_only, &solace, &admission, Duration::from_secs(1)).0, 400);
        let fb_req = format!(
            "{{\"session_id\":\"s-fb\",\"goal\":\"확인\",\"mode\":\"GuideOnly\",\"screen_image\":\"{bmp_uri}\",\"monitors\":{mon_json},\"elements\":[{{\"mark_id\":1,\"app_name\":\"app\",\"role\":\"push button\",\"label\":\"확인\",\"bounds\":[1200,300,80,32]}}]}}"
        );
        let (fb_code, fb_body) = loopback_v36("POST", "/v1/solace/plan", &fb_req, &text_only, &solace, &admission, Duration::from_secs(1));
        assert_eq!(fb_code, 200, "fallback: {fb_body}");
        assert_eq!(parse_json(&fb_body).unwrap().get("vlm_used"), Some(&JsonValue::Bool(false)));

        // Telemetry updated on /v1/solace/status after inference
        let (_, st2_body) = loopback_v36("GET", "/v1/solace/status", "", &backend, &solace, &admission, Duration::from_secs(1));
        assert!(parse_json(&st2_body).unwrap().get("decode_tok_s").and_then(JsonValue::as_f64).unwrap() > 100.0);
        let _ = std::fs::remove_file(&key_path);
    }
}
