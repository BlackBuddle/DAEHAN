#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `/v1/os/models*` Model Hub HTTP routes: registry listing, depth-2 recursive scan,
//! header-only inspect (`0` payload reads), single-concurrency background import/convert
//! job queue, default model pin, and 4-layer safe disk/metadata model deletion.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use daehan_contract::{
    validate_gguf_header_preamble, ModelRegistryEntry, ModelRegistryManifest, ModelSourceFormat,
    PleQuantKind, WeightQuantKind, GGUF_HEADER_PREAMBLE_BYTES,
};
use daehan_core::{json_escape_str, parse_json, JsonValue};
use daehan_slab::pack_slab::{pack_dhslab02_file, PackSlabConfig, PackSlabError};
use daehan_slab::{
    convert_safetensors_vision_to_daehan, detect_hf_model_family, import_universal_source,
    GgufImportMode, GgufImportOptions, SafetensorsDirectoryStreamer, TrunkQuantPolicy,
    UniversalImportOptions, UniversalSourceReport, VisionModelConfig,
};

use crate::model_check_header::check_model_header;
use crate::model_registry::{
    default_registry_path, inspect_model_artifact, load_registry, save_registry,
};
use crate::os_events_http::OsEventLog;
use crate::os_model_delete::{
    collect_authorized_roots, compute_model_size_bytes, execute_safe_disk_delete,
    format_bytes_human, parse_delete_request, probe_disk_free_hint, validate_pack_slab_paths,
    DeleteModelContext, PackSlabSecurityContext,
};

const MAX_JOB_HISTORY: usize = 32;
const MAX_SCAN_DEPTH: usize = 2;

/// Background model import/conversion job record (bounded ring of latest 32 jobs).
#[derive(Debug, Clone)]
pub struct ModelConvertJob {
    pub job_id: u64,
    pub status: String,
    pub kind: String,
    pub mode: String,
    pub input_path: String,
    pub output_dir: String,
    pub weight_quant: String,
    pub trunk_quant: String,
    pub elapsed_ms: u64,
    pub summary: Option<String>,
    pub error: Option<String>,
    started_at: Instant,
}

/// Runtime state for `/v1/os/models*` routes (`max 1` concurrent import/conversion job).
pub struct OsModelsState {
    pub registry_path: PathBuf,
    jobs: Arc<Mutex<Vec<ModelConvertJob>>>,
    job_running: Arc<AtomicBool>,
    next_job_id: AtomicU64,
    registry_lock: Arc<Mutex<()>>,
    active_model: Arc<Mutex<(Option<String>, Option<String>)>>,
    authorized_roots: Arc<Mutex<Vec<PathBuf>>>,
    is_saebyeok_profile: Arc<AtomicBool>,
    models_pin_path: Arc<Mutex<Option<PathBuf>>>,
    events: Arc<OsEventLog>,
}

impl Default for OsModelsState { fn default() -> Self { Self::new() } }

impl OsModelsState {
    #[must_use] pub fn new() -> Self { Self::with_registry_path(default_registry_path(None)) }
    #[must_use] pub fn with_registry_path(path: PathBuf) -> Self { Self::with_registry_path_and_events(path, Arc::new(OsEventLog::new())) }
    #[must_use]
    pub fn with_registry_path_and_events(path: PathBuf, events: Arc<OsEventLog>) -> Self {
        Self {
            registry_path: path, jobs: Arc::new(Mutex::new(Vec::new())),
            job_running: Arc::new(AtomicBool::new(false)), next_job_id: AtomicU64::new(1),
            registry_lock: Arc::new(Mutex::new(())), active_model: Arc::new(Mutex::new((None, None))),
            authorized_roots: Arc::new(Mutex::new(Vec::new())), is_saebyeok_profile: Arc::new(AtomicBool::new(false)),
            models_pin_path: Arc::new(Mutex::new(None)), events,
        }
    }
    pub fn set_active_model(&self, model_id: Option<String>, model_path: Option<String>) {
        *self.active_model.lock().unwrap_or_else(|e| e.into_inner()) = (
            model_id.filter(|s| !s.trim().is_empty()), model_path.filter(|s| !s.trim().is_empty()),
        );
    }
    pub fn clear_active_model(&self) { *self.active_model.lock().unwrap_or_else(|e| e.into_inner()) = (None, None); }
    #[must_use] pub fn active_model(&self) -> (Option<String>, Option<String>) { self.active_model.lock().unwrap_or_else(|e| e.into_inner()).clone() }
    pub fn add_authorized_root(&self, root: PathBuf) {
        let mut roots = self.authorized_roots.lock().unwrap_or_else(|e| e.into_inner());
        if !roots.contains(&root) { roots.push(root); }
    }
    pub fn set_saebyeok_profile(&self, is_saebyeok: bool) { self.is_saebyeok_profile.store(is_saebyeok, Ordering::Release); }
    #[must_use] pub fn is_saebyeok_profile(&self) -> bool { self.is_saebyeok_profile.load(Ordering::Acquire) }
    pub fn set_models_pin_path(&self, path: Option<PathBuf>) { *self.models_pin_path.lock().unwrap_or_else(|e| e.into_inner()) = path; }
    #[must_use] pub fn models_pin_path(&self) -> Option<PathBuf> { self.models_pin_path.lock().unwrap_or_else(|e| e.into_inner()).clone() }
    #[must_use] pub fn effective_authorized_roots(&self) -> Vec<PathBuf> { collect_authorized_roots(&self.authorized_roots.lock().unwrap_or_else(|e| e.into_inner())) }
}

struct JobRunningGuard {
    flag: Arc<AtomicBool>,
    jobs: Arc<Mutex<Vec<ModelConvertJob>>>,
    job_id: u64,
    started_at: Instant,
    finished: bool,
}

impl Drop for JobRunningGuard {
    fn drop(&mut self) {
        if !self.finished {
            let elapsed = self.started_at.elapsed().as_millis() as u64;
            let mut list = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(j) = list.iter_mut().find(|j| j.job_id == self.job_id && j.status == "running") {
                j.status = "failed".to_owned();
                j.elapsed_ms = elapsed;
                j.error = Some("background import worker terminated unexpectedly".to_owned());
            }
        }
        self.flag.store(false, Ordering::Release);
    }
}

fn err_resp(code: u16, err_code: &str, msg: &str) -> (u16, String) {
    (code, format!("{{\"error\":{{\"code\":{},\"message\":{}}}}}", json_escape_str(err_code), json_escape_str(msg)))
}
fn parse_obj(body: &str) -> Result<JsonValue, (u16, String)> {
    let val = parse_json(body).map_err(|e| err_resp(400, "invalid_json", &format!("malformed JSON: {e}")))?;
    if val.as_object().is_none() { return Err(err_resp(400, "expected_object", "JSON object required")); }
    Ok(val)
}
fn validate_str(raw: &str, code: &str, label: &str) -> Result<String, (u16, String)> {
    if raw.contains('\0') { return Err(err_resp(422, code, &format!("{label} must not contain null bytes"))); }
    let t = raw.trim();
    if t.is_empty() { return Err(err_resp(422, code, &format!("{label} must be non-empty"))); }
    Ok(t.to_owned())
}
fn req_path(val: &JsonValue, key: &str, code: &str) -> Result<PathBuf, (u16, String)> {
    let raw = val.get(key).and_then(JsonValue::as_str).ok_or_else(|| err_resp(422, code, &format!("missing string '{key}'")))?;
    validate_str(raw, code, key).map(PathBuf::from)
}
fn opt_enum(val: &JsonValue, key: &str, default: &str, allowed: &[&str], code: &str) -> Result<String, (u16, String)> {
    let Some(v) = val.get(key) else { return Ok(default.to_owned()) };
    v.as_str().map(|s| s.trim().to_ascii_lowercase()).filter(|s| allowed.contains(&s.as_str()))
        .ok_or_else(|| err_resp(422, code, &format!("invalid '{key}' (allowed: {})", allowed.join("|"))))
}
fn opt_u16(val: &JsonValue, key: &str, default: u16, code: &str) -> Result<u16, (u16, String)> {
    let Some(v) = val.get(key) else { return Ok(default) };
    v.as_u64().and_then(|n| u16::try_from(n).ok()).ok_or_else(|| err_resp(422, code, &format!("'{key}' must be an integer in 0..=65535")))
}
fn sanitize_id(raw: &str) -> String {
    let cleaned: String = raw.chars().map(|c| if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') { c.to_ascii_lowercase() } else { '-' }).collect();
    let t = cleaned.trim_matches(['-', '.']);
    if t.is_empty() { "daehan-model".to_owned() } else { t.to_owned() }
}
fn has_ext(p: &Path, ext: &str) -> bool { p.extension().and_then(|s| s.to_str()).is_some_and(|e| e.eq_ignore_ascii_case(ext)) }
fn is_regular_nofollow(p: &Path) -> bool { fs::symlink_metadata(p).is_ok_and(|m| m.file_type().is_file()) }
fn is_dir_nofollow(p: &Path) -> bool { fs::symlink_metadata(p).is_ok_and(|m| m.file_type().is_dir()) }
fn entry_quant_label(fmt: ModelSourceFormat) -> &'static str {
    match fmt { ModelSourceFormat::DhHotV2 => "i8_vq", ModelSourceFormat::DhHotV3W4 => "w4", ModelSourceFormat::GgufMmapQ4 => "gguf_q4" }
}

fn dominant_layout_quant(counts: &BTreeMap<String, usize>) -> String {
    let mut best: Option<(&str, usize)> = None;
    for (tag, &cnt) in counts {
        if matches!(tag.as_str(), "F32RowMajor" | "F16RowMajor") && counts.len() > 1 { continue; }
        if best.is_none_or(|(_, bc)| cnt > bc) { best = Some((tag.as_str(), cnt)); }
    }
    best.or_else(|| counts.iter().max_by_key(|(_, &c)| c).map(|(k, &c)| (k.as_str(), c)))
        .map_or_else(|| "unknown".to_owned(), |(k, _)| k.to_owned())
}

#[allow(clippy::too_many_arguments)]
fn format_item_json(
    id: &str, family: &str, fmt: &str, quant: &str, path: &str, pinned: bool, registered: bool,
    layers: usize, hidden: u32, experts: usize, min_vram: u64, min_ram: u64, crc: u32,
) -> String {
    let model_size_bytes = compute_model_size_bytes(Path::new(path));
    format!(
        "{{\"id\":{},\"model_id\":{},\"family\":{},\"format\":{},\"source_format\":{},\"quantization\":{},\"path\":{},\"pinned\":{},\"registered\":{},\"num_layers\":{},\"hidden_dim\":{},\"experts_per_layer\":{},\"min_vram_mib\":{},\"min_ram_mib\":{},\"model_size_bytes\":{},\"header_crc32c\":\"0x{:08x}\"}}",
        json_escape_str(id), json_escape_str(id), json_escape_str(family), json_escape_str(fmt),
        json_escape_str(fmt), json_escape_str(quant), json_escape_str(path), pinned, registered,
        layers, hidden, experts, min_vram, min_ram, model_size_bytes, crc,
    )
}

fn format_entry_json(e: &ModelRegistryEntry, pinned: bool) -> String {
    format_item_json(
        &e.model_id, &e.family, e.source_format.as_str(), entry_quant_label(e.source_format),
        &e.path, pinned, true, usize::from(e.arch_spec.num_layers), e.arch_spec.hidden_dim,
        usize::from(e.arch_spec.experts_per_layer), e.min_vram_mib, e.min_ram_mib, e.header_crc32c,
    )
}

fn format_job_json(j: &ModelConvertJob) -> String {
    let elapsed_ms = if j.status == "running" { j.started_at.elapsed().as_millis() as u64 } else { j.elapsed_ms };
    let sum = j.summary.as_deref().map_or_else(|| "null".to_owned(), json_escape_str);
    let err = j.error.as_deref().map_or_else(|| "null".to_owned(), json_escape_str);
    format!(
        "{{\"job_id\":{},\"status\":{},\"kind\":{},\"mode\":{},\"input_path\":{},\"output_dir\":{},\"weight_quant\":{},\"trunk_quant\":{},\"elapsed_ms\":{},\"summary\":{},\"error\":{}}}",
        j.job_id, json_escape_str(&j.status), json_escape_str(&j.kind), json_escape_str(&j.mode),
        json_escape_str(&j.input_path), json_escape_str(&j.output_dir),
        json_escape_str(&j.weight_quant), json_escape_str(&j.trunk_quant), elapsed_ms, sum, err,
    )
}

fn with_manifest<F>(state: &OsModelsState, mutate: bool, f: F) -> (u16, String)
where F: FnOnce(&mut ModelRegistryManifest) -> Result<String, (u16, String)> {
    let _reg = state.registry_lock.lock().unwrap_or_else(|e| e.into_inner());
    let mut manifest = match load_registry(&state.registry_path) { Ok(m) => m, Err(e) => return err_resp(500, "registry_load_failed", &e) };
    let ok_json = match f(&mut manifest) { Ok(j) => j, Err(e) => return e };
    if mutate { if let Err(e) = save_registry(&state.registry_path, &manifest) { return err_resp(500, "registry_save_failed", &e); } }
    (200, ok_json)
}

struct HeaderInspectMeta {
    format: &'static str, arch_family: String, num_layers: usize, hidden_dim: u32,
    experts_per_layer: usize, quantization: String, header_crc32c: u32, detail: String,
}

fn inspect_path_header_meta(path: &Path) -> Result<HeaderInspectMeta, String> {
    if let Ok(rep) = check_model_header(path, 4096, 128, 2) {
        return Ok(HeaderInspectMeta {
            format: rep.source_kind.as_str(), arch_family: rep.family_id,
            num_layers: rep.neural_graph.layers.len(), hidden_dim: rep.neural_graph.hidden_size,
            experts_per_layer: rep.neural_graph.max_experts_per_layer(),
            quantization: dominant_layout_quant(&rep.layout_tag_counts), header_crc32c: rep.header_crc32c,
            detail: format!("model_type={} hidden={} vocab={} tensors={} header_crc32c=0x{:08x}",
                rep.model_type, rep.neural_graph.hidden_size, rep.neural_graph.vocab_size, rep.tensor_count, rep.header_crc32c),
        });
    }
    if path.is_dir() {
        if is_regular_nofollow(&path.join("model.daehan-hot")) {
            if let Ok(e) = inspect_model_artifact(path, None) {
                return Ok(HeaderInspectMeta {
                    format: "dhhot", arch_family: e.family, num_layers: usize::from(e.arch_spec.num_layers),
                    hidden_dim: e.arch_spec.hidden_dim, experts_per_layer: usize::from(e.arch_spec.experts_per_layer),
                    quantization: entry_quant_label(e.source_format).to_owned(), header_crc32c: e.header_crc32c,
                    detail: format!("format={} hidden={} header_crc32c=0x{:08x}", e.source_format.as_str(), e.arch_spec.hidden_dim, e.header_crc32c),
                });
            }
        }
        if let Ok(cfg_raw) = fs::read_to_string(path.join("config.json")) {
            if let Ok((family, model_type)) = detect_hf_model_family(&cfg_raw) {
                if let (Ok(cfg), Ok(streamer)) = (parse_json(&cfg_raw), SafetensorsDirectoryStreamer::open_all(path)) {
                    let tc = cfg.get("text_config").filter(|v| v.as_object().is_some()).unwrap_or(&cfg);
                    let u_get = |k: &str| tc.get(k).or_else(|| cfg.get(k)).and_then(JsonValue::as_u64);
                    let (layers, hidden) = (u_get("num_hidden_layers").unwrap_or(0) as usize, u_get("hidden_size").unwrap_or(0) as u32);
                    let experts = u_get("num_experts").or_else(|| u_get("num_local_experts")).unwrap_or(0) as usize;
                    let quant = cfg.get("quantization_config").and_then(|q| q.get("quant_method")).and_then(JsonValue::as_str).unwrap_or("bf16").to_owned();
                    return Ok(HeaderInspectMeta {
                        format: "safetensors", arch_family: family.as_str().to_owned(), num_layers: layers,
                        hidden_dim: hidden, experts_per_layer: experts, quantization: quant, header_crc32c: 0,
                        detail: format!("model_type={model_type} hidden={hidden} tensors={}", streamer.tensor_count()),
                    });
                }
            }
            if let Ok(vcfg) = VisionModelConfig::from_config_json(&cfg_raw) {
                return Ok(HeaderInspectMeta {
                    format: "safetensors_vision", arch_family: "vision".to_owned(), num_layers: usize::from(vcfg.depth),
                    hidden_dim: vcfg.hidden_size, experts_per_layer: 0, quantization: "bf16".to_owned(), header_crc32c: 0,
                    detail: format!("vision depth={} hidden={} out_hidden={} patch={}", vcfg.depth, vcfg.hidden_size, vcfg.out_hidden_size, vcfg.patch_size),
                });
            }
        }
    }
    Err("unsupported or invalid model header".to_owned())
}

fn register_discovered_entry(entry: ModelRegistryEntry, manifest: &mut ModelRegistryManifest, out: &mut Vec<String>) {
    if manifest.active_model_id.is_none() { manifest.active_model_id = Some(entry.model_id.clone()); }
    let pinned = manifest.active_model_id.as_deref() == Some(entry.model_id.as_str());
    manifest.models.insert(entry.model_id.clone(), entry.clone());
    out.push(format_entry_json(&entry, pinned));
}

fn scan_dir_recursive(dir: &Path, depth: usize, manifest: &mut ModelRegistryManifest, out: &mut Vec<String>) {
    if is_regular_nofollow(&dir.join("model.daehan-hot")) {
        if let Ok(entry) = inspect_model_artifact(dir, None) { register_discovered_entry(entry, manifest, out); }
        return;
    }
    let has_st = fs::read_dir(dir).ok().is_some_and(|rd| {
        rd.flatten().any(|de| is_regular_nofollow(&de.path()) && has_ext(&de.path(), "safetensors"))
    });
    if is_regular_nofollow(&dir.join("config.json")) && has_st {
        if let Ok(m) = inspect_path_header_meta(dir) {
            let id = sanitize_id(dir.file_name().and_then(|s| s.to_str()).unwrap_or("hf-model"));
            out.push(format_item_json(
                &id, &m.arch_family, m.format, &m.quantization, &dir.to_string_lossy(), false, false,
                m.num_layers, m.hidden_dim, m.experts_per_layer, 0, 0, m.header_crc32c,
            ));
        }
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else { return };
    let mut children: Vec<PathBuf> = rd.flatten().map(|de| de.path()).collect();
    children.sort();
    for child in children {
        if is_regular_nofollow(&child) && has_ext(&child, "gguf") {
            if let Ok(entry) = inspect_model_artifact(&child, None) { register_discovered_entry(entry, manifest, out); }
        } else if depth < MAX_SCAN_DEPTH && is_dir_nofollow(&child) {
            scan_dir_recursive(&child, depth + 1, manifest, out);
        }
    }
}

fn handle_list_models(state: &OsModelsState) -> (u16, String) {
    with_manifest(state, false, |manifest| {
        let pinned_json = manifest.active_model_id.as_deref().map_or_else(|| "null".to_owned(), json_escape_str);
        let (act_id, act_path) = state.active_model();
        let active_id_json = act_id.as_deref().map_or_else(|| "null".to_owned(), json_escape_str);
        let active_path_json = act_path.as_deref().map_or_else(|| "null".to_owned(), json_escape_str);
        let roots_json: Vec<String> = state.effective_authorized_roots().iter()
            .map(|p| json_escape_str(&p.to_string_lossy())).collect();
        let disk_free_json = probe_disk_free_hint().map_or_else(|| "null".to_owned(), |b| b.to_string());
        let entries: Vec<String> = manifest.models.values()
            .map(|e| format_entry_json(e, manifest.active_model_id.as_deref() == Some(e.model_id.as_str()))).collect();
        let active_jobs: Vec<String> = state.jobs.lock().unwrap_or_else(|e| e.into_inner())
            .iter().filter(|j| j.status == "running").map(format_job_json).collect();
        Ok(format!(
            "{{\"registry_path\":{},\"pinned_model_id\":{},\"active_model_id\":{},\"active_model_path\":{},\"authorized_roots\":[{}],\"disk_free_hint\":{},\"entries\":[{}],\"active_jobs\":[{}]}}",
            json_escape_str(&state.registry_path.to_string_lossy()), pinned_json,
            active_id_json, active_path_json, roots_json.join(","), disk_free_json,
            entries.join(","), active_jobs.join(","),
        ))
    })
}

fn handle_scan_models(state: &OsModelsState, body: &str) -> (u16, String) {
    let val = match parse_obj(body) { Ok(v) => v, Err(e) => return e };
    let scan_dir = match req_path(&val, "dir", "invalid_dir") { Ok(p) => p, Err(e) => return e };
    if !scan_dir.is_dir() { return err_resp(422, "invalid_dir", "scan 'dir' must be an existing directory"); }
    state.add_authorized_root(scan_dir.clone());
    let mut found_cnt = 0usize;
    let resp = with_manifest(state, true, |manifest| {
        let mut discovered = Vec::new();
        scan_dir_recursive(&scan_dir, 0, manifest, &mut discovered);
        found_cnt = discovered.len();
        Ok(format!(
            "{{\"scanned_dir\":{},\"discovered_count\":{},\"entries\":[{}]}}",
            json_escape_str(&scan_dir.to_string_lossy()), discovered.len(), discovered.join(","),
        ))
    });
    if resp.0 == 200 {
        state.events.push("info", "model", format!("로컬 모델 스캔 완료: {found_cnt}개 발견"), "발견된 모델은 모델 허브에서 로드하거나 기본 고정할 수 있습니다.");
    }
    resp
}

fn handle_inspect_model(body: &str) -> (u16, String) {
    let val = match parse_obj(body) { Ok(v) => v, Err(e) => return e };
    let path = match req_path(&val, "path", "invalid_path") { Ok(p) => p, Err(e) => return e };
    if !path.exists() { return err_resp(422, "invalid_path", "inspect 'path' does not exist"); }
    let path_str = path.to_string_lossy().into_owned();
    if let Ok(m) = inspect_path_header_meta(&path) {
        return (200, format!(
            "{{\"path\":{},\"format\":{},\"arch_family\":{},\"num_layers\":{},\"experts_per_layer\":{},\"quantization\":{},\"valid\":true,\"detail\":{}}}",
            json_escape_str(&path_str), json_escape_str(m.format), json_escape_str(&m.arch_family),
            m.num_layers, m.experts_per_layer, json_escape_str(&m.quantization), json_escape_str(&m.detail),
        ));
    }
    let (fmt_guess, detail) = if path.is_file() && has_ext(&path, "gguf") {
        let mut buf = [0u8; GGUF_HEADER_PREAMBLE_BYTES];
        let msg = match File::open(&path).and_then(|mut f| f.read_exact(&mut buf)) {
            Ok(()) => match validate_gguf_header_preamble(&buf) {
                Ok((v, t, kv)) => format!("GGUF v{v} preamble ok (tensors={t}, kv={kv}) but full header check failed"),
                Err(e) => format!("invalid GGUF preamble: {e}"),
            },
            Err(e) => format!("failed reading GGUF preamble: {e}"),
        };
        ("gguf", msg)
    } else if path.is_dir() {
        (if path.join("model.daehan-hot").is_file() { "dhhot" } else { "safetensors" }, "unsupported or invalid model directory header".to_owned())
    } else {
        ("unknown", "unsupported or invalid model file".to_owned())
    };
    (200, format!(
        "{{\"path\":{},\"format\":{},\"arch_family\":\"\",\"num_layers\":0,\"experts_per_layer\":0,\"quantization\":\"unknown\",\"valid\":false,\"detail\":{}}}",
        json_escape_str(&path_str), json_escape_str(fmt_guess), json_escape_str(&detail),
    ))
}

struct ParsedImportReq {
    input_path: PathBuf, output_dir: PathBuf, kind: String, mode_str: String, mode: GgufImportMode,
    weight_quant_str: String, weight_quant: WeightQuantKind, trunk_quant_str: String,
    trunk_quant: Option<TrunkQuantPolicy>, hot_ratio: f64, ple_quant: PleQuantKind,
    virtual_moe_experts: u16, virtual_moe_topk: u16, register: bool,
}

fn parse_import_req(val: &JsonValue) -> Result<ParsedImportReq, (u16, String)> {
    let input_path = req_path(val, "input_path", "invalid_input_path")?;
    if !input_path.exists() { return Err(err_resp(422, "invalid_input_path", "'input_path' does not exist")); }
    let output_dir = req_path(val, "output_dir", "invalid_output_dir")?;
    if output_dir.is_file() { return Err(err_resp(422, "invalid_output_dir", "'output_dir' must not be an existing file")); }
    let kind = opt_enum(val, "kind", "llm", &["llm", "vision"], "invalid_kind")?;
    if kind == "vision" && !input_path.is_dir() { return Err(err_resp(422, "invalid_input_path", "vision import requires a directory")); }
    let mode_str = opt_enum(val, "mode", if input_path.is_file() && has_ext(&input_path, "gguf") { "mmap" } else { "native" }, &["mmap", "native"], "invalid_mode")?;
    let mode = if mode_str == "mmap" { GgufImportMode::Mmap } else { GgufImportMode::Native };
    let weight_quant_str = opt_enum(val, "weight_quant", "iq4_xs", &["iq4_xs", "q4_k", "i8"], "invalid_weight_quant")?;
    let weight_quant = match weight_quant_str.as_str() { "q4_k" => WeightQuantKind::Q4K, "i8" => WeightQuantKind::I8RowScale, _ => WeightQuantKind::Iq4Xs };
    let (trunk_quant_str, trunk_quant) = if val.get("trunk_quant").is_some() {
        let ts = opt_enum(val, "trunk_quant", &weight_quant_str, &["iq4_xs", "q4_k", "i8", "mixed_q4k"], "invalid_trunk_quant")?;
        let tp = match ts.as_str() {
            "q4_k" => TrunkQuantPolicy::Uniform(WeightQuantKind::Q4K),
            "i8" => TrunkQuantPolicy::Uniform(WeightQuantKind::I8RowScale),
            "mixed_q4k" => TrunkQuantPolicy::MixedQ4K,
            _ => TrunkQuantPolicy::Uniform(WeightQuantKind::Iq4Xs),
        };
        (ts, Some(tp))
    } else { (weight_quant_str.clone(), None) };
    let hot_ratio = match val.get("hot_ratio") {
        None => 0.25,
        Some(v) => v.as_f64().filter(|f| f.is_finite() && (0.0..=1.0).contains(f))
            .ok_or_else(|| err_resp(422, "invalid_hot_ratio", "'hot_ratio' must be finite in 0.0..=1.0"))?,
    };
    let ple_quant = if opt_enum(val, "ple_quant", "nf4", &["nf4", "i8"], "invalid_ple_quant")? == "i8" { PleQuantKind::I8RowScale } else { PleQuantKind::Nf4G32 };
    let virtual_moe_experts = opt_u16(val, "virtual_moe_experts", 0, "invalid_virtual_moe_experts")?;
    let raw_topk = opt_u16(val, "virtual_moe_topk", 0, "invalid_virtual_moe_topk")?;
    let virtual_moe_topk = if virtual_moe_experts == 0 { 0 } else if raw_topk > virtual_moe_experts {
        return Err(err_resp(422, "invalid_virtual_moe_topk", "'virtual_moe_topk' must be <= 'virtual_moe_experts'"));
    } else { raw_topk };
    let register = match val.get("register") {
        None => true,
        Some(JsonValue::Bool(b)) => *b,
        Some(_) => return Err(err_resp(422, "invalid_register", "'register' must be a boolean")),
    };
    Ok(ParsedImportReq {
        input_path, output_dir, kind, mode_str, mode, weight_quant_str, weight_quant,
        trunk_quant_str, trunk_quant, hot_ratio, ple_quant, virtual_moe_experts, virtual_moe_topk, register,
    })
}

fn execute_import_worker(req: ParsedImportReq, registry_path: PathBuf, registry_lock: Arc<Mutex<()>>) -> Result<String, String> {
    if req.kind == "vision" {
        let rep = convert_safetensors_vision_to_daehan(&req.input_path, &req.output_dir)?;
        return Ok(format!("vision DHVIS001 depth={} hidden={} tensors={} bytes={}", rep.depth, rep.hidden_size, rep.tensor_count, rep.vis_file_bytes));
    }
    let hf_opts = UniversalImportOptions {
        hot_expert_ratio: req.hot_ratio, ple_quant: req.ple_quant, weight_quant: Some(req.weight_quant),
        trunk_quant: req.trunk_quant, reuse_slab_ple_from: None,
        virtual_moe_experts: req.virtual_moe_experts, virtual_moe_topk: req.virtual_moe_topk,
    };
    let gguf_opts = GgufImportOptions {
        mode: req.mode,
        target_quant: if req.weight_quant.is_unified_4bit() { req.weight_quant } else { WeightQuantKind::Iq4Xs },
        virtual_moe_experts: req.virtual_moe_experts, virtual_moe_topk: req.virtual_moe_topk,
        ..GgufImportOptions::default()
    };
    let (summary, reg_entry) = match import_universal_source(&req.input_path, &req.output_dir, hf_opts, gguf_opts)? {
        UniversalSourceReport::HuggingFace(rep) => (
            format!("family={} abi=DHHOT002v{} layers={} hot_bytes={} slab_bytes={}",
                rep.family.as_str(), rep.hot_abi_version, rep.arch_spec.num_layers, rep.hot_file_bytes, rep.slab_file_bytes.unwrap_or(0)),
            if req.register { Some(inspect_model_artifact(&req.output_dir, None)?) } else { None },
        ),
        UniversalSourceReport::Gguf(rep) => (
            format!("gguf mode={:?} arch={} layers={} tensors={}", rep.mode, rep.summary.arch_spec.arch_name, rep.summary.arch_spec.num_layers, rep.summary.tensor_count),
            if req.register {
                Some(if rep.mode == GgufImportMode::Native {
                    inspect_model_artifact(&req.output_dir, None).unwrap_or(rep.registry_entry)
                } else { rep.registry_entry })
            } else { None },
        ),
    };
    if let Some(entry) = reg_entry {
        let _reg = registry_lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut manifest = load_registry(&registry_path)?;
        if manifest.active_model_id.is_none() { manifest.active_model_id = Some(entry.model_id.clone()); }
        manifest.models.insert(entry.model_id.clone(), entry);
        let _ = save_registry(&registry_path, &manifest)?;
    }
    Ok(summary)
}

fn handle_import_model(state: &OsModelsState, body: &str) -> (u16, String) {
    let val = match parse_obj(body) { Ok(v) => v, Err(e) => return e };
    let req = match parse_import_req(&val) { Ok(r) => r, Err(e) => return e };
    if state.job_running.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).is_err() {
        return err_resp(409, "conversion_busy", "another model import/conversion job is already running");
    }
    let job_id = state.next_job_id.fetch_add(1, Ordering::Relaxed);
    let started_at = Instant::now();
    let job = ModelConvertJob {
        job_id, status: "running".to_owned(), kind: req.kind.clone(), mode: req.mode_str.clone(),
        input_path: req.input_path.to_string_lossy().into_owned(), output_dir: req.output_dir.to_string_lossy().into_owned(),
        weight_quant: req.weight_quant_str.clone(), trunk_quant: req.trunk_quant_str.clone(),
        elapsed_ms: 0, summary: None, error: None, started_at,
    };
    let accepted_json = format_job_json(&job);
    {
        let mut list = state.jobs.lock().unwrap_or_else(|e| e.into_inner());
        if list.len() >= MAX_JOB_HISTORY { let ex = list.len() + 1 - MAX_JOB_HISTORY; list.drain(..ex); }
        list.push(job);
    }
    let jobs_arc = Arc::clone(&state.jobs);
    let events_arc = Arc::clone(&state.events);
    let guard = JobRunningGuard { flag: Arc::clone(&state.job_running), jobs: Arc::clone(&state.jobs), job_id, started_at, finished: false };
    let (reg_path, reg_lock) = (state.registry_path.clone(), Arc::clone(&state.registry_lock));
    state.events.push("info", "model", format!("모델 임포트 작업 #{job_id} 시작"), "변환 완료까지 작업 큐에서 진행 상태를 확인할 수 있습니다.");
    let spawned = std::thread::Builder::new().name(format!("daehan-model-import-{job_id}")).spawn(move || {
        let mut guard = guard;
        let outcome = execute_import_worker(req, reg_path, reg_lock);
        let elapsed_ms = started_at.elapsed().as_millis() as u64;
        let mut list = jobs_arc.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(rec) = list.iter_mut().find(|j| j.job_id == job_id) {
            rec.elapsed_ms = elapsed_ms;
            match outcome {
                Ok(s) => {
                    rec.status = "completed".to_owned(); rec.summary = Some(s); rec.error = None;
                    events_arc.push("info", "model", format!("모델 임포트 작업 #{job_id} 완료"), "모델 허브에서 새로 등록된 모델을 로드할 수 있습니다.");
                }
                Err(e) => {
                    rec.status = "failed".to_owned(); rec.error = Some(e);
                    events_arc.push("error", "model", format!("모델 임포트 작업 #{job_id} 실패"), "원본 경로·디스크 여유공간 및 헤더 검사를 확인해 주시기 바랍니다.");
                }
            }
        }
        guard.finished = true;
    });
    if let Err(e) = spawned {
        let mut list = state.jobs.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(rec) = list.iter_mut().find(|j| j.job_id == job_id) {
            rec.status = "failed".to_owned();
            rec.error = Some(format!("failed spawning import worker thread: {e}"));
        }
        return err_resp(500, "spawn_failed", &format!("failed spawning import worker: {e}"));
    }
    (202, accepted_json)
}

fn handle_list_jobs(state: &OsModelsState) -> (u16, String) {
    let busy = state.job_running.load(Ordering::Acquire);
    let items: Vec<String> = state.jobs.lock().unwrap_or_else(|e| e.into_inner()).iter().map(format_job_json).collect();
    (200, format!("{{\"busy\":{busy},\"jobs\":[{}]}}", items.join(",")))
}

fn handle_pin_model(state: &OsModelsState, body: &str) -> (u16, String) {
    let val = match parse_obj(body) { Ok(v) => v, Err(e) => return e };
    let Some(raw_id) = val.get("id").and_then(JsonValue::as_str) else { return err_resp(422, "missing_model_id", "missing string field 'id'"); };
    let model_id = match validate_str(raw_id, "invalid_model_id", "id") { Ok(s) => s, Err(e) => return e };
    let resp = with_manifest(state, true, |manifest| {
        let Some(entry) = manifest.models.get(&model_id).cloned() else { return Err(err_resp(404, "model_not_found", &format!("model '{model_id}' not found"))); };
        manifest.active_model_id = Some(model_id.clone());
        Ok(format!("{{\"pinned_model_id\":{},\"entry\":{}}}", json_escape_str(&model_id), format_entry_json(&entry, true)))
    });
    if resp.0 == 200 {
        state.events.push("info", "model", format!("기본 모델 '{model_id}' 고정 완료"), "다음 기동 시 기본 모델로 우선 선택됩니다.");
    }
    resp
}

fn handle_delete_model(state: &OsModelsState, query: &str, body: &str) -> (u16, String) {
    let req = match parse_delete_request(query, body) { Ok(r) => r, Err(e) => return e };
    let model_id = req.model_id.clone();
    let mut freed_out = 0u64;
    let resp = with_manifest(state, true, |manifest| {
        let Some(entry) = manifest.models.get(&model_id).cloned() else {
            return Err(err_resp(404, "model_not_found", &format!("model '{model_id}' not found")));
        };
        let is_pinned = manifest.active_model_id.as_deref() == Some(model_id.as_str());
        let freed_bytes = if req.delete_files {
            let (act_id, act_path) = state.active_model();
            let running_jobs: Vec<(String, String)> = state.jobs.lock().unwrap_or_else(|e| e.into_inner())
                .iter().filter(|j| j.status == "running")
                .map(|j| (j.input_path.clone(), j.output_dir.clone())).collect();
            let auth_roots = state.effective_authorized_roots();
            let ctx = DeleteModelContext {
                active_model_id: act_id.as_deref(),
                active_model_path: act_path.as_deref(),
                is_saebyeok_profile: state.is_saebyeok_profile(),
                running_job_paths: &running_jobs,
                authorized_roots: &auth_roots,
            };
            execute_safe_disk_delete(&entry, is_pinned, &req, &ctx)?
        } else {
            0
        };
        freed_out = freed_bytes;
        manifest.models.remove(&model_id);
        if is_pinned { manifest.active_model_id = manifest.models.keys().next().cloned(); }
        let pinned_json = manifest.active_model_id.as_deref().map_or_else(|| "null".to_owned(), json_escape_str);
        let rem = manifest.models.len();
        Ok(format!(
            "{{\"removed\":true,\"removed_id\":{},\"files_deleted\":{},\"freed_bytes\":{},\"pinned_model_id\":{},\"remaining_count\":{},\"remaining_entries\":{}}}",
            json_escape_str(&model_id), req.delete_files, freed_bytes, pinned_json, rem, rem
        ))
    });
    if resp.0 == 200 {
        let msg = if req.delete_files { format!("모델 '{model_id}' 디스크 완전 삭제 완료 (회수: {})", format_bytes_human(freed_out)) } else { format!("모델 '{model_id}' 목록 제외 완료 (디스크 파일 유지)") };
        state.events.push("info", "model", msg, "필요 시 로컬 모델 스캔으로 디렉터리를 다시 등록할 수 있습니다.");
    } else if req.delete_files && matches!(resp.0, 403 | 409 | 422) {
        let hint = match resp.0 {
            409 => "모델을 먼저 언로드하거나 변환 작업이 종료된 뒤 다시 삭제해 주시기 바랍니다.",
            422 => "삭제 대상 모델 ID와 정확히 일치하는 confirm_id를 입력해 주시기 바랍니다.",
            _ => "인가된 모델 루트, 심볼릭 링크, Saebyeok 보호 정책 및 수면 기억 파일을 확인해 주시기 바랍니다.",
        };
        state.events.push("warn", "model", format!("모델 '{model_id}' 물리 삭제 차단 (HTTP {})", resp.0), hint);
    }
    resp
}

struct AtomicFlagGuard<'a>(&'a AtomicBool);
impl Drop for AtomicFlagGuard<'_> { fn drop(&mut self) { self.0.store(false, Ordering::Release); } }

fn parse_pack_traces(val: &JsonValue) -> Result<Vec<Vec<Vec<u32>>>, (u16, String)> {
    let Some(tval) = val.get("traces") else { return Ok(Vec::new()) };
    let bad = || err_resp(422, "invalid_traces", "'traces' must be a 3D u32 expert-id array");
    tval.as_array().ok_or_else(bad)?.iter().map(|la| {
        la.as_array().ok_or_else(bad)?.iter().map(|sa| {
            sa.as_array().ok_or_else(bad)?.iter().map(|e| e.as_u64().and_then(|v| u32::try_from(v).ok()).ok_or_else(bad)).collect()
        }).collect()
    }).collect()
}

fn opt_raw_str(val: &JsonValue, keys: &[&str], code: &'static str, label: &str) -> Result<Option<String>, (u16, String)> {
    for &k in keys {
        if let Some(v) = val.get(k) {
            return match v {
                JsonValue::Null => Ok(None),
                JsonValue::String(s) => Ok(Some(s.clone())),
                _ => Err(err_resp(422, code, &format!("'{label}' must be a string"))),
            };
        }
    }
    Ok(None)
}

fn handle_pack_slab(state: &OsModelsState, body: &str) -> (u16, String) {
    if state.is_saebyeok_profile() { return err_resp(403, "saebyeok_model_pin_protected", "slab repacking is forbidden under --profile saebyeok"); }
    let val = match parse_obj(body) { Ok(v) => v, Err(e) => return e };
    if state.job_running.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).is_err() {
        return err_resp(409, "model_in_use_by_job", "another model import/conversion/pack job is already running");
    }
    let _job_guard = AtomicFlagGuard(&state.job_running);
    let model_id = match opt_raw_str(&val, &["id", "model_id"], "invalid_model_id", "id") {
        Ok(Some(r)) => match validate_str(&r, "invalid_model_id", "id") { Ok(s) => Some(s), Err(e) => return e },
        Ok(None) => None, Err(e) => return e,
    };
    let explicit_path = match opt_raw_str(&val, &["slab_path", "path"], "invalid_path", "path") { Ok(s) => s, Err(e) => return e };
    let raw_output = match opt_raw_str(&val, &["output_path"], "invalid_output_path", "output_path") { Ok(s) => s, Err(e) => return e };
    let experts_per_extent = match opt_u16(&val, "experts_per_extent", 4, "invalid_experts_per_extent") {
        Ok(v) if (1..=64).contains(&v) => v,
        Ok(_) => return err_resp(422, "invalid_experts_per_extent", "'experts_per_extent' must be in 1..=64"),
        Err(e) => return e,
    };
    let traces = match parse_pack_traces(&val) { Ok(t) => t, Err(e) => return e };
    let manifest = {
        let _reg = state.registry_lock.lock().unwrap_or_else(|e| e.into_inner());
        match load_registry(&state.registry_path) { Ok(m) => m, Err(e) => return err_resp(500, "registry_load_failed", &e) }
    };
    let raw_base = if let Some(ref id) = model_id {
        match manifest.models.get(id) { Some(e) => e.path.clone(), None => return err_resp(404, "model_not_found", &format!("model '{id}' not found")) }
    } else if let Some(p) = explicit_path { p } else { return err_resp(422, "invalid_target", "provide 'id'/'model_id' or 'slab_path'/'path'"); };
    let (act_id, act_path) = state.active_model();
    let running_jobs: Vec<(String, String)> = state.jobs.lock().unwrap_or_else(|e| e.into_inner())
        .iter().filter(|j| j.status == "running").map(|j| (j.input_path.clone(), j.output_dir.clone())).collect();
    let auth_roots = state.effective_authorized_roots();
    let pin_path = state.models_pin_path();
    let paths = match validate_pack_slab_paths(&PackSlabSecurityContext {
        requested_model_id: model_id.as_deref(), raw_base_path: &raw_base, raw_output_path: raw_output.as_deref(),
        manifest: &manifest, active_model_id: act_id.as_deref(), active_model_path: act_path.as_deref(),
        running_job_paths: &running_jobs, authorized_roots: &auth_roots,
        models_pin_path: pin_path.as_deref(), registry_path: &state.registry_path,
    }) { Ok(p) => p, Err(e) => return e };
    match pack_dhslab02_file(&paths.slab_path, &paths.dest_path, &traces, &PackSlabConfig { experts_per_extent, ..PackSlabConfig::default() }) {
        Ok(out) => {
            state.events.push("info", "model", format!("DHSLAB02 Ochiai 2 MiB 재패킹 완료 (순차 이득 {:+.2}%)", out.summary.sequential_hit_gain_pct), "Q24.40 0-ULP 무결성 검증을 통과하였습니다.");
            let mjson = out.manifest_path.as_ref().map_or_else(|| "null".to_owned(), |p| json_escape_str(&p.to_string_lossy()));
            (200, format!("{{\"status\":\"packed\",\"source_path\":{},\"output_path\":{},\"manifest_path\":{},\"summary\":{}}}", json_escape_str(&paths.slab_path.to_string_lossy()), json_escape_str(&out.output_slab_path.to_string_lossy()), mjson, out.summary.to_json()))
        }
        Err(PackSlabError::SymlinkForbidden(_)) => err_resp(403, "symlink_traversal_forbidden", "symlink forbidden during pack-slab"),
        Err(e) => err_resp(422, "pack_slab_failed", &e.to_string()),
    }
}

/// Dispatch `/v1/os/models*` routes against [`OsModelsState`].
#[must_use]
pub fn handle_os_models_route(state: &OsModelsState, method: &str, route: &str, query: &str, body: &str) -> Option<(u16, String)> {
    match route {
        "/v1/os/models" => Some(match method {
            "GET" => handle_list_models(state),
            "DELETE" => handle_delete_model(state, query, body),
            _ => err_resp(405, "method_not_allowed", "expected GET or DELETE"),
        }),
        "/v1/os/models/scan" => Some(if method == "POST" { handle_scan_models(state, body) } else { err_resp(405, "method_not_allowed", "expected POST") }),
        "/v1/os/models/inspect" => Some(if method == "POST" { handle_inspect_model(body) } else { err_resp(405, "method_not_allowed", "expected POST") }),
        "/v1/os/models/import" => Some(if method == "POST" { handle_import_model(state, body) } else { err_resp(405, "method_not_allowed", "expected POST") }),
        "/v1/os/models/jobs" => Some(if method == "GET" { handle_list_jobs(state) } else { err_resp(405, "method_not_allowed", "expected GET") }),
        "/v1/os/models/pin" => Some(if method == "POST" { handle_pin_model(state, body) } else { err_resp(405, "method_not_allowed", "expected POST") }),
        "/v1/os/models/pack-slab" => Some(if method == "POST" { handle_pack_slab(state, body) } else { err_resp(405, "method_not_allowed", "expected POST") }),
        _ => None,
    }
}

#[cfg(test)]
mod pack_slab_http_tests {
    use super::*;
    use crate::apps::saebyeok::generate_model_pin_toml_entry;
    use daehan_slab::{serialize_dhslab02, ColdExpertBuildEntry, LayerSuperSlabBuildEntry};

    #[test]
    fn test_pack_slab_http_saebyeok_pin_403_loaded_409_and_repack_200() {
        let dir = PathBuf::from(".tmp").join(format!("os_models_pack_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mdir = dir.join("m1"); fs::create_dir_all(&mdir).unwrap();
        let (slab, p0) = (mdir.join("model.daehan-slab"), [0u8; 256]);
        let ce = [ColdExpertBuildEntry::vq165(0, 8, 8, &p0), ColdExpertBuildEntry::vq165(3, 8, 8, &p0)];
        fs::write(&slab, serialize_dhslab02(&[LayerSuperSlabBuildEntry::new(true, &ce)], 4, 64, 0.5, 0).unwrap().as_slice()).unwrap();
        let state = OsModelsState::with_registry_path(dir.join("registry.json"));
        let req = format!("{{\"path\":{},\"experts_per_extent\":2,\"traces\":[[[0,3],[0,3]]]}}", json_escape_str(&mdir.to_string_lossy()));
        assert_eq!(handle_os_models_route(&state, "GET", "/v1/os/models/pack-slab", "", "").unwrap().0, 405);
        let (c0, b0) = handle_os_models_route(&state, "POST", "/v1/os/models/pack-slab", "", &req).unwrap();
        assert!(c0 == 403 && b0.contains("path_outside_authorized_root"), "got {c0}: {b0}");
        state.add_authorized_root(dir.clone());
        state.job_running.store(true, Ordering::Release);
        let (cb, bb) = handle_os_models_route(&state, "POST", "/v1/os/models/pack-slab", "", &req).unwrap();
        assert!(cb == 409 && bb.contains("model_in_use_by_job"), "got {cb}: {bb}");
        state.job_running.store(false, Ordering::Release);
        state.set_saebyeok_profile(true);
        let (c1, b1) = handle_os_models_route(&state, "POST", "/v1/os/models/pack-slab", "", &req).unwrap();
        assert!(c1 == 403 && b1.contains("saebyeok_model_pin_protected"));
        state.set_saebyeok_profile(false);
        let pin_toml = dir.join("models.toml");
        fs::write(&pin_toml, generate_model_pin_toml_entry("m1", &mdir, Some("model.daehan-slab")).unwrap().1).unwrap();
        state.set_models_pin_path(Some(pin_toml.clone()));
        let (c2, b2) = handle_os_models_route(&state, "POST", "/v1/os/models/pack-slab", "", &req).unwrap();
        assert!(c2 == 403 && b2.contains("saebyeok_model_pin_protected"));
        state.set_models_pin_path(None); let _ = fs::remove_file(&pin_toml);
        state.set_active_model(Some("m1".to_owned()), Some(mdir.to_string_lossy().into_owned()));
        let (c3, b3) = handle_os_models_route(&state, "POST", "/v1/os/models/pack-slab", "", &req).unwrap();
        assert!(c3 == 409 && b3.contains("model_currently_loaded"));
        state.clear_active_model();
        let (c4, b4) = handle_os_models_route(&state, "POST", "/v1/os/models/pack-slab", "", &req).unwrap();
        assert!(c4 == 200 && b4.contains("\"magic\":\"DHPAK001\"") && b4.contains("\"q24_40_parity_verified\":true"), "got {c4}: {b4}");
        assert!(!state.job_running.load(Ordering::Acquire));
        let _ = fs::remove_dir_all(&dir);
    }
}
