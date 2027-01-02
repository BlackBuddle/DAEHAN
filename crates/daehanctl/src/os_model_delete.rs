#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! 4-Layer Safe Disk Model Delete (`DELETE /v1/os/models?delete_files=true&confirm_id=<id>`),
//! authorized-root containment, zero-symlink pre-scan, `model.daehan-sleep` / `models.toml`
//! protection, and non-symlink depth-2 model size accounting (`#![forbid(unsafe_code)]`).

use std::collections::BTreeSet;
use std::fs;
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};

use daehan_contract::{ModelRegistryEntry, ModelRegistryManifest};
use daehan_core::{json_escape_str, parse_json, JsonValue};

use crate::apps::saebyeok::{ModelPinError, ModelPinRegistry};

const MAX_DIR_SCAN_DEPTH: usize = 2;

/// Allowlisted filenames permitted inside a `DHHOT002` model directory during physical disk deletion.
const ALLOWED_MODEL_DIR_FILES: &[&str] = &[
    "model.daehan-hot", "model.daehan-slab", "model.daehan-slab.dhpak", "model.daehan-ple",
    "model.daehan-vis", "model.daehan-mtp-hot", "model.daehan-mtp-slab",
    "model.daehan-mtp-slab.dhpak", "config.json", "model_arch.json",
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

/// Returns `true` if `path` or any existing ancestor `Component::Normal` is a symlink or Windows reparse point.
#[must_use]
pub fn has_symlink_in_chain(path: &Path) -> bool {
    let mut built = PathBuf::new();
    for comp in path.components() {
        built.push(comp);
        if matches!(comp, Component::Normal(_))
            && fs::symlink_metadata(&built).is_ok_and(|m| is_symlink_or_reparse(&m))
        {
            return true;
        }
    }
    false
}

/// Reject empty strings, control characters, and `..` (`Component::ParentDir`) traversal segments.
pub fn validate_clean_path(raw: &str, code: &'static str, field: &str) -> Result<PathBuf, (u16, String)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || raw.chars().any(char::is_control) {
        return Err(err_resp(422, code, &format!("'{field}' must be non-empty without control characters")));
    }
    let pb = PathBuf::from(trimmed);
    if pb.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(err_resp(422, code, &format!("'{field}' must not contain '..' traversal segments")));
    }
    let stripped: PathBuf = pb.components().filter(|c| !matches!(c, Component::CurDir)).collect();
    if stripped.as_os_str().is_empty() {
        return Err(err_resp(422, code, &format!("'{field}' resolves to an empty path")));
    }
    Ok(stripped)
}

/// Resolve canonical path without following any symlink; supports non-existent leaf/subdirs under an existing ancestor.
pub fn resolve_canonical_no_symlink(path: &Path) -> Result<PathBuf, (u16, String)> {
    if has_symlink_in_chain(path) {
        return Err(err_resp(403, "symlink_traversal_forbidden", "symlink traversal is strictly forbidden"));
    }
    if fs::symlink_metadata(path).is_ok() {
        return fs::canonicalize(path)
            .map_err(|e| err_resp(403, "path_outside_authorized_root", &format!("canonicalize failed: {e}")));
    }
    let mut missing = Vec::new();
    let mut cur = path;
    while fs::symlink_metadata(cur).is_err() {
        let Some(name) = cur.file_name() else {
            return Err(err_resp(403, "path_outside_authorized_root", "path has no existing ancestor"));
        };
        missing.push(name.to_os_string());
        match cur.parent() {
            Some(p) if !p.as_os_str().is_empty() => cur = p,
            _ => {
                let cwd = std::env::current_dir()
                    .map_err(|e| err_resp(403, "path_outside_authorized_root", &format!("cwd failed: {e}")))?;
                if has_symlink_in_chain(&cwd) {
                    return Err(err_resp(403, "symlink_traversal_forbidden", "symlink traversal is strictly forbidden"));
                }
                let mut base = fs::canonicalize(&cwd)
                    .map_err(|e| err_resp(403, "path_outside_authorized_root", &format!("canonicalize cwd failed: {e}")))?;
                for seg in missing.into_iter().rev() { base.push(seg); }
                return Ok(base);
            }
        }
    }
    let meta = fs::symlink_metadata(cur)
        .map_err(|e| err_resp(403, "target_unreadable", &format!("cannot stat ancestor: {e}")))?;
    if is_symlink_or_reparse(&meta) {
        return Err(err_resp(403, "symlink_traversal_forbidden", "symlink traversal is strictly forbidden"));
    }
    if !meta.file_type().is_dir() {
        return Err(err_resp(422, "invalid_output_path", "path ancestor is not a directory"));
    }
    let mut canon = fs::canonicalize(cur)
        .map_err(|e| err_resp(403, "path_outside_authorized_root", &format!("canonicalize ancestor failed: {e}")))?;
    for seg in missing.into_iter().rev() { canon.push(seg); }
    Ok(canon)
}

/// Enforce canonical containment strictly inside at least one authorized root and never inside a forbidden root.
pub fn ensure_canonical_in_authorized_roots(canon: &Path, authorized_roots: &[PathBuf]) -> Result<(), (u16, String)> {
    if is_forbidden_root(canon)
        || !authorized_roots.iter().any(|root| canon.starts_with(root) && canon != *root)
    {
        return Err(err_resp(403, "path_outside_authorized_root", "path is outside authorized model roots"));
    }
    Ok(())
}

/// Validated source & destination paths returned by [`validate_pack_slab_paths`].
pub struct ValidatedPackPaths {
    pub slab_path: PathBuf,
    pub dest_path: PathBuf,
}

/// Security context evaluated before `POST /v1/os/models/pack-slab` touches disk.
pub struct PackSlabSecurityContext<'a> {
    pub requested_model_id: Option<&'a str>,
    pub raw_base_path: &'a str,
    pub raw_output_path: Option<&'a str>,
    pub manifest: &'a ModelRegistryManifest,
    pub active_model_id: Option<&'a str>,
    pub active_model_path: Option<&'a str>,
    pub running_job_paths: &'a [(String, String)],
    pub authorized_roots: &'a [PathBuf],
    pub models_pin_path: Option<&'a Path>,
    pub registry_path: &'a Path,
}

fn strip_verbatim_prefix(p: &Path) -> String {
    let s = p.to_string_lossy();
    #[cfg(windows)]
    {
        if let Some(unc) = s.strip_prefix(r"\\?\UNC\") { return format!(r"\\{unc}"); }
        if let Some(rest) = s.strip_prefix(r"\\?\") { return rest.to_owned(); }
    }
    s.into_owned()
}

fn canon_file_overlaps_model(canon_file: &Path, raw_file: &Path, model_path: &Path) -> bool {
    if raw_file == model_path || canon_file == model_path { return true; }
    let Ok(canon_model) = fs::canonicalize(model_path).or_else(|_| resolve_canonical_no_symlink(model_path).map_err(|_| ())) else {
        return false;
    };
    if canon_file == canon_model || canon_file.starts_with(&canon_model) || canon_model.starts_with(canon_file) {
        return true;
    }
    let is_daehan_artifact = canon_model
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| n.to_ascii_lowercase().starts_with("model.daehan-"));
    is_daehan_artifact && canon_model.parent().is_some() && canon_model.parent() == canon_file.parent()
}

fn parse_toml_path_value(rhs: &str) -> Option<String> {
    let t = rhs.trim();
    if t.starts_with('\'') && t.ends_with('\'') && t.len() >= 2 {
        return Some(t[1..t.len() - 1].to_owned());
    }
    parse_json(t).ok().and_then(|v| v.as_str().map(str::to_owned))
}

fn strip_toml_comment_outside_quotes(raw: &str) -> &str {
    let (mut in_dq, mut in_sq, mut esc) = (false, false, false);
    for (idx, ch) in raw.char_indices() {
        if esc { esc = false; continue; }
        if in_dq && ch == '\\' { esc = true; continue; }
        if !in_sq && ch == '"' { in_dq = !in_dq; }
        else if !in_dq && ch == '\'' { in_sq = !in_sq; }
        else if !in_dq && !in_sq && ch == '#' { return &raw[..idx]; }
    }
    raw
}

fn pinned_toml_paths_overlap(pin_file: &Path, canon_targets: &[&Path], raw_targets: &[&Path]) -> bool {
    let Ok(raw) = fs::read_to_string(pin_file) else { return true; };
    for line in raw.lines() {
        let trimmed = strip_toml_comment_outside_quotes(line).trim();
        let Some((k, v)) = trimmed.split_once('=') else { continue; };
        if k.trim() != "path" { continue; }
        let Some(pstr) = parse_toml_path_value(v) else { continue; };
        let pinned_p = Path::new(&pstr);
        if raw_targets.iter().any(|t| *t == pinned_p) { return true; }
        if canon_targets.iter().any(|ct| canon_file_overlaps_model(ct, ct, pinned_p)) { return true; }
    }
    false
}

fn is_pack_paths_pinned(
    ctx: &PackSlabSecurityContext<'_>,
    target_dir: &Path,
    slab_path: &Path,
    canon_slab: &Path,
    dest_dir: &Path,
    dest_path: &Path,
    canon_dest: &Path,
) -> bool {
    let reg_parent_canon = ctx.registry_path.parent().and_then(|p| fs::canonicalize(p).ok());
    let mut pins: Vec<PathBuf> = ctx.models_pin_path.map(Path::to_path_buf).into_iter().collect();
    if let Some(ev) = std::env::var_os("DAEHAN_MODELS_PIN").filter(|v| !v.is_empty()) { pins.push(PathBuf::from(ev)); }
    if let Some(rp) = ctx.registry_path.parent().map(|d| d.join("models.toml")).filter(|p| fs::symlink_metadata(p).is_ok()) {
        if !pins.contains(&rp) { pins.push(rp); }
    }
    for (dir, canon_file) in [(target_dir, canon_slab), (dest_dir, canon_dest)] {
        let canon_dir = canon_file.parent().unwrap_or(canon_file);
        let is_shared_root = ctx.authorized_roots.iter().any(|r| r == canon_dir)
            || reg_parent_canon.as_deref() == Some(canon_dir);
        let local_pin = dir.join("models.toml");
        if fs::symlink_metadata(&local_pin).is_ok() || fs::symlink_metadata(canon_dir.join("models.toml")).is_ok() {
            if !is_shared_root { return true; }
            if !pins.contains(&local_pin) { pins.push(local_pin); }
        }
    }
    if pins.is_empty() { return false; }

    let mut cands: BTreeSet<String> = BTreeSet::new();
    if let Some(id) = ctx.requested_model_id { cands.insert(id.to_owned()); }
    for entry in ctx.manifest.models.values() {
        let ep = Path::new(&entry.path);
        if canon_file_overlaps_model(canon_slab, slab_path, ep) || canon_file_overlaps_model(canon_dest, dest_path, ep) {
            cands.insert(entry.model_id.clone());
        }
    }
    let canon_slab_dir = canon_slab.parent().unwrap_or(canon_slab);
    let canon_dest_dir = canon_dest.parent().unwrap_or(canon_dest);
    for p in [target_dir, slab_path, canon_slab, canon_slab_dir, dest_dir, dest_path, canon_dest, canon_dest_dir] {
        cands.insert(p.to_string_lossy().into_owned());
        cands.insert(strip_verbatim_prefix(p));
    }
    pins.iter().any(|pf| match ModelPinRegistry::load_from_file(pf) {
        Ok(reg) => {
            cands.iter().any(|c| !matches!(reg.verify_model_load(c), Err(ModelPinError::NotAllowlisted(_))))
                || pinned_toml_paths_overlap(pf, &[canon_slab, canon_dest], &[target_dir, slab_path, dest_dir, dest_path])
        }
        Err(_) => true,
    })
}

/// Full fail-closed validation of BOTH source and destination paths for `POST /v1/os/models/pack-slab`.
pub fn validate_pack_slab_paths(ctx: &PackSlabSecurityContext<'_>) -> Result<ValidatedPackPaths, (u16, String)> {
    let base_path = validate_clean_path(ctx.raw_base_path, "invalid_path", "path")?;
    let opt_dest = match ctx.raw_output_path {
        Some(raw) => Some(validate_clean_path(raw, "invalid_output_path", "output_path")?),
        None => None,
    };
    if has_symlink_in_chain(&base_path) {
        return Err(err_resp(403, "symlink_traversal_forbidden", "symlink target forbidden"));
    }
    let (target_dir, slab_path, base_is_dir) = match fs::symlink_metadata(&base_path) {
        Ok(m) if is_symlink_or_reparse(&m) => return Err(err_resp(403, "symlink_traversal_forbidden", "symlink target forbidden")),
        Ok(m) if m.file_type().is_dir() => (base_path.clone(), base_path.join("model.daehan-slab"), true),
        _ => (base_path.parent().map_or_else(|| PathBuf::from("."), Path::to_path_buf), base_path.clone(), false),
    };
    let dest_path = opt_dest.unwrap_or_else(|| slab_path.clone());
    let dest_dir = dest_path.parent().map_or_else(|| PathBuf::from("."), Path::to_path_buf);
    let sidecar = PathBuf::from(format!("{}.dhpak", dest_path.display()));
    if has_symlink_in_chain(&slab_path) || has_symlink_in_chain(&dest_path) || has_symlink_in_chain(&sidecar) {
        return Err(err_resp(403, "symlink_traversal_forbidden", "symlink traversal is strictly forbidden"));
    }
    if fs::symlink_metadata(&dest_path).is_ok_and(|m| m.file_type().is_dir()) {
        return Err(err_resp(422, "invalid_output_path", "'output_path' must not be an existing directory"));
    }
    let canon_slab = resolve_canonical_no_symlink(&slab_path)?;
    ensure_canonical_in_authorized_roots(&canon_slab, ctx.authorized_roots)?;
    let canon_dest = resolve_canonical_no_symlink(&dest_path)?;
    ensure_canonical_in_authorized_roots(&canon_dest, ctx.authorized_roots)?;

    let dest_fname = dest_path.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
    if is_protected_filename(&dest_fname) {
        return Err(err_resp(403, "saebyeok_model_pin_protected", "cannot overwrite protected models.toml or sleep artifact"));
    }
    if is_pack_paths_pinned(ctx, &target_dir, &slab_path, &canon_slab, &dest_dir, &dest_path, &canon_dest) {
        return Err(err_resp(403, "saebyeok_model_pin_protected", "source or output_path target is pinned in models.toml"));
    }

    if let Some(aid) = ctx.active_model_id {
        if ctx.requested_model_id == Some(aid) {
            return Err(err_resp(409, "model_currently_loaded", "model is currently loaded; unload before packing slab"));
        }
    }
    let mut active_paths: Vec<PathBuf> = Vec::new();
    if let Some(ap) = ctx.active_model_path.map(str::trim).filter(|s| !s.is_empty()) {
        active_paths.push(PathBuf::from(ap));
    }
    if let Some(aid) = ctx.active_model_id {
        if let Some(entry) = ctx.manifest.models.get(aid) {
            active_paths.push(PathBuf::from(&entry.path));
        }
    }
    let canon_target_dir = if base_is_dir {
        fs::canonicalize(&target_dir).ok().filter(|cd| !ctx.authorized_roots.iter().any(|r| r == cd))
    } else { None };
    for ap in &active_paths {
        let dir_overlap = canon_target_dir.as_deref().is_some_and(|cd| {
            fs::canonicalize(ap).ok().is_some_and(|ca| ca == cd || ca.starts_with(cd) || cd.starts_with(&ca))
        });
        if dir_overlap
            || canon_file_overlaps_model(&canon_slab, &slab_path, ap)
            || canon_file_overlaps_model(&canon_dest, &dest_path, ap)
        {
            return Err(err_resp(409, "model_currently_loaded", "source or output_path overlaps currently loaded model"));
        }
    }

    let (slab_s, dest_s) = (canon_slab.to_string_lossy(), canon_dest.to_string_lossy());
    if ctx.running_job_paths.iter().any(|(inp, out)| {
        paths_overlap(inp, &slab_s) || paths_overlap(out, &slab_s)
            || paths_overlap(inp, &dest_s) || paths_overlap(out, &dest_s)
    }) {
        return Err(err_resp(409, "model_in_use_by_job", "source or output_path is referenced by a running job"));
    }

    let Ok(smeta) = fs::symlink_metadata(&slab_path) else {
        return Err(err_resp(404, "slab_not_found", "target DHSLAB02 slab file not found"));
    };
    if is_symlink_or_reparse(&smeta) {
        return Err(err_resp(403, "symlink_traversal_forbidden", "symlink slab file forbidden"));
    }
    if !smeta.file_type().is_file() {
        return Err(err_resp(422, "invalid_path", "target slab path must be a regular file"));
    }
    Ok(ValidatedPackPaths { slab_path, dest_path })
}
