#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `/v1/os/models*` Model Hub HTTP routes: registry listing, depth-2 recursive scan,
//! header-only inspect (`0` payload reads), single-concurrency background import/convert
//! job queue, default model pin, and metadata-only removal (`0` disk file deletion).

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
use daehan_slab::{
    convert_safetensors_vision_to_daehan, detect_hf_model_family, import_universal_source,
    GgufImportMode, GgufImportOptions, SafetensorsDirectoryStreamer, TrunkQuantPolicy,
    UniversalImportOptions, UniversalSourceReport, VisionModelConfig,
};

use crate::model_check_header::check_model_header;
use crate::model_registry::{
    default_registry_path, inspect_model_artifact, load_registry, save_registry,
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
}

impl Default for OsModelsState {
    fn default() -> Self { Self::new() }
}

impl OsModelsState {
    #[must_use]
    pub fn new() -> Self { Self::with_registry_path(default_registry_path(None)) }

    #[must_use]
    pub fn with_registry_path(path: PathBuf) -> Self {
        Self {
            registry_path: path,
            jobs: Arc::new(Mutex::new(Vec::new())),
            job_running: Arc::new(AtomicBool::new(false)),
            next_job_id: AtomicU64::new(1),
            registry_lock: Arc::new(Mutex::new(())),
        }
    }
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
    v.as_u64().and_then(|n| u16::try_from(n).ok())
        .ok_or_else(|| err_resp(422, code, &format!("'{key}' must be an integer in 0..=65535")))
}

fn percent_decode(raw: &str) -> String {
    let b = raw.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0usize;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let (Some(h), Some(l)) = ((b[i + 1] as char).to_digit(16), (b[i + 2] as char).to_digit(16)) {
                out.push(((h << 4) | l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn query_param_decoded(query: &str, key: &str) -> Option<String> {
    query.split('&').find_map(|p| p.split_once('=').filter(|(k, v)| *k == key && !v.is_empty()).map(|(_, v)| percent_decode(v)))
}

fn sanitize_id(raw: &str) -> String {
    let cleaned: String = raw.chars()
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') { c.to_ascii_lowercase() } else { '-' }).collect();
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
    format!(
        "{{\"id\":{},\"model_id\":{},\"family\":{},\"format\":{},\"source_format\":{},\"quantization\":{},\"path\":{},\"pinned\":{},\"registered\":{},\"num_layers\":{},\"hidden_dim\":{},\"experts_per_layer\":{},\"min_vram_mib\":{},\"min_ram_mib\":{},\"header_crc32c\":\"0x{:08x}\"}}",
        json_escape_str(id), json_escape_str(id), json_escape_str(family), json_escape_str(fmt),
        json_escape_str(fmt), json_escape_str(quant), json_escape_str(path), pinned, registered,
        layers, hidden, experts, min_vram, min_ram, crc,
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
where
    F: FnOnce(&mut ModelRegistryManifest) -> Result<String, (u16, String)>,
{
    let _reg = state.registry_lock.lock().unwrap_or_else(|e| e.into_inner());
    let mut manifest = match load_registry(&state.registry_path) {
        Ok(m) => m,
        Err(e) => return err_resp(500, "registry_load_failed", &e),
    };
    let ok_json = match f(&mut manifest) { Ok(j) => j, Err(e) => return e };
    if mutate {
        if let Err(e) = save_registry(&state.registry_path, &manifest) {
            return err_resp(500, "registry_save_failed", &e);
        }
    }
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
        let entries: Vec<String> = manifest.models.values()
            .map(|e| format_entry_json(e, manifest.active_model_id.as_deref() == Some(e.model_id.as_str()))).collect();
        let active_jobs: Vec<String> = state.jobs.lock().unwrap_or_else(|e| e.into_inner())
            .iter().filter(|j| j.status == "running").map(format_job_json).collect();
        Ok(format!(
            "{{\"registry_path\":{},\"pinned_model_id\":{},\"entries\":[{}],\"active_jobs\":[{}]}}",
            json_escape_str(&state.registry_path.to_string_lossy()), pinned_json, entries.join(","), active_jobs.join(","),
        ))
    })
}

fn handle_scan_models(state: &OsModelsState, body: &str) -> (u16, String) {
    let val = match parse_obj(body) { Ok(v) => v, Err(e) => return e };
    let scan_dir = match req_path(&val, "dir", "invalid_dir") { Ok(p) => p, Err(e) => return e };
    if !scan_dir.is_dir() { return err_resp(422, "invalid_dir", "scan 'dir' must be an existing directory"); }
    with_manifest(state, true, |manifest| {
        let mut discovered = Vec::new();
        scan_dir_recursive(&scan_dir, 0, manifest, &mut discovered);
        Ok(format!(
            "{{\"scanned_dir\":{},\"discovered_count\":{},\"entries\":[{}]}}",
            json_escape_str(&scan_dir.to_string_lossy()), discovered.len(), discovered.join(","),
        ))
    })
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
    let guard = JobRunningGuard { flag: Arc::clone(&state.job_running), jobs: Arc::clone(&state.jobs), job_id, started_at, finished: false };
    let (reg_path, reg_lock) = (state.registry_path.clone(), Arc::clone(&state.registry_lock));
    let spawned = std::thread::Builder::new().name(format!("daehan-model-import-{job_id}")).spawn(move || {
        let mut guard = guard;
        let outcome = execute_import_worker(req, reg_path, reg_lock);
        let elapsed_ms = started_at.elapsed().as_millis() as u64;
        let mut list = jobs_arc.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(rec) = list.iter_mut().find(|j| j.job_id == job_id) {
            rec.elapsed_ms = elapsed_ms;
            match outcome {
                Ok(s) => { rec.status = "completed".to_owned(); rec.summary = Some(s); rec.error = None; }
                Err(e) => { rec.status = "failed".to_owned(); rec.error = Some(e); }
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
    with_manifest(state, true, |manifest| {
        let Some(entry) = manifest.models.get(&model_id).cloned() else { return Err(err_resp(404, "model_not_found", &format!("model '{model_id}' not found"))); };
        manifest.active_model_id = Some(model_id.clone());
        Ok(format!("{{\"pinned_model_id\":{},\"entry\":{}}}", json_escape_str(&model_id), format_entry_json(&entry, true)))
    })
}

fn handle_delete_model(state: &OsModelsState, query: &str, body: &str) -> (u16, String) {
    let raw_id = query_param_decoded(query, "id").or_else(|| {
        (!body.trim().is_empty()).then(|| parse_json(body).ok().and_then(|v| v.get("id").and_then(JsonValue::as_str).map(str::to_owned))).flatten()
    });
    let Some(raw_id) = raw_id else { return err_resp(422, "missing_model_id", "query parameter 'id' is required"); };
    let model_id = match validate_str(&raw_id, "invalid_model_id", "id") { Ok(s) => s, Err(e) => return e };
    with_manifest(state, true, |manifest| {
        // INVARIANT: Remove ONLY metadata entry from registry.json; NEVER delete disk model files!
        if manifest.models.remove(&model_id).is_none() { return Err(err_resp(404, "model_not_found", &format!("model '{model_id}' not found"))); }
        if manifest.active_model_id.as_deref() == Some(model_id.as_str()) { manifest.active_model_id = manifest.models.keys().next().cloned(); }
        let pinned_json = manifest.active_model_id.as_deref().map_or_else(|| "null".to_owned(), json_escape_str);
        Ok(format!("{{\"removed_id\":{},\"files_deleted\":false,\"pinned_model_id\":{},\"remaining_count\":{}}}",
            json_escape_str(&model_id), pinned_json, manifest.models.len()))
    })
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
        _ => None,
    }
}
