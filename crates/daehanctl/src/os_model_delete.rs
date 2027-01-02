#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! 4-Layer Safe Disk Model Delete (`DELETE /v1/os/models?delete_files=true&confirm_id=<id>`),
//! authorized-root containment, zero-symlink pre-scan, `model.daehan-sleep` / `models.toml`
//! protection, and non-symlink depth-2 model size accounting (`#![forbid(unsafe_code)]`).

use std::collections::BTreeSet;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use daehan_contract::ModelRegistryEntry;
use daehan_core::{json_escape_str, parse_json, JsonValue};

const MAX_DIR_SCAN_DEPTH: usize = 2;

/// Allowlisted filenames permitted inside a `DHHOT002` model directory during physical disk deletion.
const ALLOWED_MODEL_DIR_FILES: &[&str] = &[
    "model.daehan-hot", "model.daehan-slab", "model.daehan-ple", "model.daehan-vis",
    "model.daehan-mtp-hot", "model.daehan-mtp-slab", "config.json", "model_arch.json",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json",
    "merges.txt", "generation_config.json", "chat_template.jinja",
];

/// Parsed `DELETE /v1/os/models` request (query parameters with JSON body fallback).
#[derive(Debug, Clone)]
pub struct DeleteModelRequest {
    pub model_id: String,
    pub delete_files: bool,
    pub confirm_id: Option<String>,
}

/// Atomic runtime context evaluated under `registry_lock` during L2/L3 delete checks.
pub struct DeleteModelContext<'a> {
    pub active_model_id: Option<&'a str>,
    pub active_model_path: Option<&'a str>,
    pub is_saebyeok_profile: bool,
    pub running_job_paths: &'a [(String, String)],
    pub authorized_roots: &'a [PathBuf],
}

fn err_resp(code: u16, err_code: &str, msg: &str) -> (u16, String) {
    (code, format!("{{\"error\":{{\"code\":{},\"message\":{}}}}}", json_escape_str(err_code), json_escape_str(msg)))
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

fn validate_id_str(raw: &str, code: &str, label: &str) -> Result<String, (u16, String)> {
    if raw.contains('\0') { return Err(err_resp(422, code, &format!("{label} must not contain null bytes"))); }
    let t = raw.trim();
    if t.is_empty() { return Err(err_resp(422, code, &format!("{label} must be non-empty"))); }
    Ok(t.to_owned())
}

/// Parse `DELETE /v1/os/models` query params with JSON body fallback for `id`, `delete_files`, `confirm_id`.
pub fn parse_delete_request(query: &str, body: &str) -> Result<DeleteModelRequest, (u16, String)> {
    let body_json = if body.trim().is_empty() {
        None
    } else {
        match parse_json(body) {
            Ok(v) if v.as_object().is_some() => Some(v),
            Ok(_) => return Err(err_resp(400, "expected_object", "JSON object required")),
            Err(e) => return Err(err_resp(400, "invalid_json", &format!("malformed JSON: {e}"))),
        }
    };
    let raw_id = query_param_decoded(query, "id").or_else(|| {
        body_json.as_ref().and_then(|v| v.get("id").and_then(JsonValue::as_str).map(str::to_owned))
    });
    let Some(raw_id) = raw_id else { return Err(err_resp(422, "missing_model_id", "query parameter 'id' is required")); };
    let model_id = validate_id_str(&raw_id, "invalid_model_id", "id")?;
    let delete_files = if let Some(raw_df) = query_param_decoded(query, "delete_files") {
        match raw_df.trim().to_ascii_lowercase().as_str() {
            "true" | "1" => true,
            "false" | "0" => false,
            _ => return Err(err_resp(422, "invalid_delete_files", "'delete_files' must be true or false")),
        }
    } else if let Some(v) = body_json.as_ref().and_then(|j| j.get("delete_files")) {
        match v {
            JsonValue::Bool(b) => *b,
            _ => return Err(err_resp(422, "invalid_delete_files", "'delete_files' must be a boolean")),
        }
    } else { false };
    let confirm_id = query_param_decoded(query, "confirm_id").or_else(|| {
        body_json.as_ref().and_then(|v| v.get("confirm_id").and_then(JsonValue::as_str).map(str::to_owned))
    });
    Ok(DeleteModelRequest { model_id, delete_files, confirm_id })
}

/// Returns `true` if `meta` represents a symlink (or Windows reparse point / junction).
#[must_use]
pub fn is_symlink_or_reparse(meta: &fs::Metadata) -> bool {
    if meta.file_type().is_symlink() { return true; }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 { return true; }
    }
    false
}

fn is_regular_strict(meta: &fs::Metadata) -> bool { meta.file_type().is_file() && !is_symlink_or_reparse(meta) }
fn is_dir_strict(meta: &fs::Metadata) -> bool { meta.file_type().is_dir() && !is_symlink_or_reparse(meta) }

/// Reject dangerous system, home, config, device, or repository root directories.
#[must_use]
pub fn is_forbidden_root(canonical: &Path) -> bool {
    if canonical.parent().is_none() || (canonical.join("Cargo.toml").is_file() && canonical.join("crates").is_dir()) {
        return true;
    }
    for env_key in ["HOME", "USERPROFILE"] {
        if let Some(h) = std::env::var_os(env_key).filter(|v| !v.is_empty()) {
            let hp = PathBuf::from(h);
            let canon_home = fs::canonicalize(&hp).unwrap_or(hp);
            if canonical == canon_home { return true; }
            for sub in [".ssh", ".config"] {
                let sp = canon_home.join(sub);
                let cs = fs::canonicalize(&sp).unwrap_or(sp);
                if canonical == cs || canonical.starts_with(&cs) { return true; }
            }
        }
    }
    for sys in ["/etc", "/usr", "/bin", "/sbin", "/boot", "/dev", "/proc", "/sys", "/root"] {
        let p = Path::new(sys);
        if canonical == p || canonical.starts_with(p) { return true; }
    }
    if matches!(canonical.to_str(), Some("/var" | "/var/lib" | "/var/lib/daehan")) { return true; }
    #[cfg(windows)]
    {
        let low = canonical.to_string_lossy().to_ascii_lowercase();
        let trimmed = low.strip_prefix(r"\\?\").unwrap_or(&low);
        for ws in [r"c:\windows", r"c:\program files", r"c:\program files (x86)"] {
            if trimmed == ws || trimmed.starts_with(&format!("{ws}\\")) { return true; }
        }
    }
    false
}

/// Canonicalize and validate a candidate root directory (never symlinks, never forbidden roots).
#[must_use]
pub fn validate_authorized_root(raw: &Path) -> Option<PathBuf> {
    let meta = fs::symlink_metadata(raw).ok()?;
    if !is_dir_strict(&meta) { return None; }
    let canon = fs::canonicalize(raw).ok()?;
    (!is_forbidden_root(&canon)).then_some(canon)
}

/// Build deduplicated canonical authorized model roots from registered scan/explicit roots,
/// `DAEHAN_MODELS_DIR`, and existing standard XDG/system model roots.
#[must_use]
pub fn collect_authorized_roots(registered_roots: &[PathBuf]) -> Vec<PathBuf> {
    let mut set = BTreeSet::new();
    let mut push_valid = |p: &Path| { if let Some(c) = validate_authorized_root(p) { set.insert(c); } };
    for r in registered_roots { push_valid(r); }
    if let Some(d) = std::env::var_os("DAEHAN_MODELS_DIR").filter(|v| !v.is_empty()) { push_valid(Path::new(&d)); }
    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
        push_valid(&PathBuf::from(xdg).join("daehan").join("models"));
    } else if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).filter(|v| !v.is_empty()) {
        push_valid(&PathBuf::from(home).join(".local").join("share").join("daehan").join("models"));
    }
    push_valid(Path::new("/var/lib/daehan/models"));
    set.into_iter().collect()
}

/// Compute non-symlink depth-2 regular-file size sum for a model file or directory (`0` on symlink).
#[must_use]
pub fn compute_model_size_bytes(path: &Path) -> u64 { compute_size_inner(path, 0) }

fn compute_size_inner(path: &Path, depth: usize) -> u64 {
    let Ok(meta) = fs::symlink_metadata(path) else { return 0; };
    if is_symlink_or_reparse(&meta) { return 0; }
    if meta.file_type().is_file() { return meta.len(); }
    if !meta.file_type().is_dir() || depth >= MAX_DIR_SCAN_DEPTH { return 0; }
    let Ok(rd) = fs::read_dir(path) else { return 0; };
    rd.flatten().fold(0u64, |acc, de| acc.saturating_add(compute_size_inner(&de.path(), depth + 1)))
}

/// Pure-std safe `disk_free_hint` readout from daemon telemetry if available (`None` otherwise; `0` unsafe).
#[must_use]
pub fn probe_disk_free_hint() -> Option<u64> {
    let p = match std::env::var_os("XDG_RUNTIME_DIR") {
        Some(dir) if !dir.is_empty() => PathBuf::from(dir).join("daehan").join("v42_telemetry.json"),
        _ => PathBuf::from(".tmp").join("daehan").join("v42_telemetry.json"),
    };
    let val = parse_json(&fs::read_to_string(p).ok()?).ok()?;
    val.get("disk_avail_bytes").or_else(|| val.get("disk_free_bytes")).and_then(JsonValue::as_u64)
}

/// Format byte sizes cleanly in binary units for Korean event messages.
#[must_use]
pub fn format_bytes_human(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const KIB: f64 = 1024.0;
    if bytes as f64 >= GIB { format!("{:.2} GiB", bytes as f64 / GIB) }
    else if bytes as f64 >= MIB { format!("{:.2} MiB", bytes as f64 / MIB) }
    else if bytes as f64 >= KIB { format!("{:.1} KiB", bytes as f64 / KIB) }
    else { format!("{bytes} B") }
}

fn paths_match(a: &str, b: &str) -> bool {
    let (at, bt) = (a.trim(), b.trim());
    if at.is_empty() || bt.is_empty() { return false; }
    at == bt || matches!((fs::canonicalize(at), fs::canonicalize(bt)), (Ok(ca), Ok(cb)) if ca == cb)
}

fn paths_overlap(a: &str, b: &str) -> bool {
    paths_match(a, b) || matches!((fs::canonicalize(a.trim()), fs::canonicalize(b.trim())), (Ok(ca), Ok(cb)) if ca.starts_with(&cb) || cb.starts_with(&ca))
}

fn is_protected_filename(name_lower: &str) -> bool {
    name_lower == "model.daehan-sleep" || name_lower == "models.toml" || name_lower.ends_with(".daehan-sleep")
}

fn has_gguf_ext(p: &Path) -> bool {
    p.extension().and_then(|s| s.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

fn has_symlink_ancestor_under_roots(target: &Path, authorized_roots: &[PathBuf]) -> bool {
    let mut cur = target.parent();
    while let Some(anc) = cur {
        if anc.as_os_str().is_empty() || anc.parent().is_none() { break; }
        if fs::symlink_metadata(anc).is_ok_and(|m| is_symlink_or_reparse(&m)) {
            if let Some(parent) = anc.parent().and_then(|p| fs::canonicalize(p).ok()) {
                if authorized_roots.iter().any(|r| parent == *r || parent.starts_with(r)) { return true; }
            }
        }
        cur = anc.parent();
    }
    false
}

struct DeletionPlan {
    files: Vec<PathBuf>,
    dirs_deepest_first: Vec<PathBuf>,
}

fn prescan_directory_for_delete(dir: &Path, depth: usize, plan: &mut DeletionPlan) -> Result<(), (u16, String)> {
    let rd = fs::read_dir(dir).map_err(|e| err_resp(403, "target_unreadable", &format!("cannot read model dir: {e}")))?;
    let mut entries = Vec::new();
    for item in rd {
        entries.push(item.map_err(|e| err_resp(403, "target_unreadable", &format!("cannot iterate model dir: {e}")))?.path());
    }
    entries.sort();
    for child in entries {
        let meta = fs::symlink_metadata(&child).map_err(|e| err_resp(403, "target_unreadable", &format!("cannot stat entry: {e}")))?;
        if is_symlink_or_reparse(&meta) {
            return Err(err_resp(403, "symlink_traversal_forbidden", "refusing physical delete: symlink detected inside model directory"));
        }
        let fname = child.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
        if is_protected_filename(&fname) {
            return Err(err_resp(403, "protected_sleep_artifact", "refusing physical delete: protected sleep memory or models.toml present inside target directory"));
        }
        if meta.file_type().is_file() {
            if !ALLOWED_MODEL_DIR_FILES.contains(&fname.as_str()) {
                return Err(err_resp(403, "unexpected_file_in_model_dir", &format!("refusing physical delete: unexpected non-model file '{fname}' in target directory")));
            }
            plan.files.push(child);
        } else if meta.file_type().is_dir() {
            if depth >= MAX_DIR_SCAN_DEPTH {
                return Err(err_resp(403, "unexpected_nested_dir", "refusing physical delete: unexpected deep subdirectory inside model directory"));
            }
            prescan_directory_for_delete(&child, depth + 1, plan)?;
            plan.dirs_deepest_first.push(child);
        } else {
            return Err(err_resp(403, "unsupported_delete_target", "refusing physical delete: special filesystem entry detected"));
        }
    }
    Ok(())
}

/// Execute the 4-Layer Safe Disk Model Delete defense.
/// Guarantees `0 B` removed on any L1/L2/L3 rejection and returns exact `freed_bytes` on L4 success.
pub fn execute_safe_disk_delete(
    entry: &ModelRegistryEntry,
    pinned: bool,
    req: &DeleteModelRequest,
    ctx: &DeleteModelContext<'_>,
) -> Result<u64, (u16, String)> {
    // Layer 1 (422): exact non-empty confirm_id == entry.model_id
    let confirm = req.confirm_id.as_deref().unwrap_or("");
    if confirm.is_empty() || confirm != entry.model_id {
        return Err(err_resp(422, "confirm_id_mismatch", "physical delete requires exact 'confirm_id' matching target model_id"));
    }

    // Layer 2 (403 / 409): Saebyeok pin lock, currently loaded model, or running conversion job
    if ctx.is_saebyeok_profile || (pinned && ctx.is_saebyeok_profile) {
        return Err(err_resp(403, "saebyeok_model_pin_protected", "physical model deletion is forbidden under saebyeok robotics profile"));
    }
    if ctx.active_model_id.is_some_and(|aid| aid == entry.model_id)
        || ctx.active_model_path.is_some_and(|ap| paths_match(ap, &entry.path))
    {
        return Err(err_resp(409, "model_currently_loaded", "model is currently loaded; unload via POST /v1/models/unload before physical deletion"));
    }
    if ctx.running_job_paths.iter().any(|(inp, out)| paths_overlap(inp, &entry.path) || paths_overlap(out, &entry.path)) {
        return Err(err_resp(409, "model_in_use_by_job", "model is currently referenced by a running conversion/import job"));
    }

    // Layer 3 (403): Zero symlink traversal, strict canonical root containment, protected-file pre-scan
    let target = Path::new(&entry.path);
    let target_meta = match fs::symlink_metadata(target) {
        Ok(m) => m,
        Err(e) if e.kind() == ErrorKind::NotFound => return Err(err_resp(404, "model_files_not_found", "model path does not exist on disk")),
        Err(e) => return Err(err_resp(403, "target_unreadable", &format!("cannot stat model path: {e}"))),
    };
    if is_symlink_or_reparse(&target_meta) || has_symlink_ancestor_under_roots(target, ctx.authorized_roots) {
        return Err(err_resp(403, "symlink_traversal_forbidden", "refusing physical delete: symlink traversal is strictly forbidden"));
    }
    let canonical_target = fs::canonicalize(target)
        .map_err(|e| err_resp(403, "path_outside_authorized_root", &format!("canonicalize failed: {e}")))?;
    if is_forbidden_root(&canonical_target)
        || !ctx.authorized_roots.iter().any(|root| canonical_target.starts_with(root) && canonical_target != *root)
    {
        return Err(err_resp(403, "path_outside_authorized_root", "refusing physical delete: target path is outside authorized model roots"));
    }

    // Build and fully validate removal plan BEFORE first remove_file (prevents half-unlink!).
    let mut plan = DeletionPlan { files: Vec::new(), dirs_deepest_first: Vec::new() };
    if is_regular_strict(&target_meta) {
        let fname = target.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
        if is_protected_filename(&fname) { return Err(err_resp(403, "protected_sleep_artifact", "cannot delete protected artifact")); }
        if !has_gguf_ext(target) { return Err(err_resp(403, "unsupported_delete_target", "single-file physical delete permits only regular .gguf files")); }
        plan.files.push(target.to_path_buf());
    } else if is_dir_strict(&target_meta) {
        prescan_directory_for_delete(target, 0, &mut plan)?;
        plan.dirs_deepest_first.push(target.to_path_buf());
    } else {
        return Err(err_resp(403, "unsupported_delete_target", "target must be a regular .gguf file or validated DHHOT002 model directory"));
    }

    // Layer 4: Unlink verified regular files with exact freed_bytes sum, then non-recursive remove_dir.
    let mut freed_bytes = 0u64;
    for fpath in &plan.files {
        let fmeta = fs::symlink_metadata(fpath).map_err(|e| err_resp(500, "delete_io_failed", &format!("failed stating file before unlink: {e}")))?;
        if !is_regular_strict(&fmeta) {
            return Err(err_resp(403, "symlink_traversal_forbidden", "file changed to symlink or non-regular entry before unlink"));
        }
        let len = fmeta.len();
        fs::remove_file(fpath).map_err(|e| err_resp(500, "delete_io_failed", &format!("failed removing model file: {e}")))?;
        freed_bytes = freed_bytes.saturating_add(len);
    }
    for dpath in &plan.dirs_deepest_first {
        fs::remove_dir(dpath).map_err(|e| err_resp(500, "delete_io_failed", &format!("failed removing empty model dir: {e}")))?;
    }
    Ok(freed_bytes)
}
