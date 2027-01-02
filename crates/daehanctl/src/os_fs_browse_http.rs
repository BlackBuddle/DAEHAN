#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Safe loopback File/Folder Explorer HTTP routes (`/v1/os/fs/browse`, `/v1/os/fs/mkdir`)
//! with strict zero-symlink traversal (`symlink_metadata`), authorized-root containment,
//! model-hint detection, and bounded 500-entry listing (`#![forbid(unsafe_code)]`, `0` crates).

use std::collections::BTreeSet;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use daehan_core::{json_escape_str, parse_json, JsonValue};

use crate::os_model_delete::is_symlink_or_reparse;
use crate::os_models_http::OsModelsState;

/// Hard response ceiling for `GET /v1/os/fs/browse` directory entries.
pub const MAX_FS_BROWSE_ENTRIES: usize = 500;
const MAX_FS_SCAN_CAP: usize = 50_000;
const MAX_DIR_NAME_BYTES: usize = 255;

struct BrowseEntry {
    name: String,
    name_lower: String,
    path: String,
    is_dir: bool,
    size_bytes: u64,
    is_symlink: bool,
    is_model_hint: bool,
}

fn err_resp(code: u16, err_code: &str, msg: &str) -> (u16, String) {
    (code, format!("{{\"error\":{{\"code\":{},\"message\":{}}}}}", json_escape_str(err_code), json_escape_str(msg)))
}

fn percent_decode_query(raw: &str) -> String {
    let b = raw.as_bytes();
    let (mut out, mut i) = (Vec::with_capacity(b.len()), 0usize);
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let (Some(h), Some(l)) = ((b[i + 1] as char).to_digit(16), (b[i + 2] as char).to_digit(16)) {
                out.push(((h << 4) | l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(if b[i] == b'+' { b' ' } else { b[i] });
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn query_param_decoded(query: &str, key: &str) -> Option<String> {
    query.split('&').find_map(|p| p.split_once('=').filter(|(k, _)| *k == key).map(|(_, v)| percent_decode_query(v)))
}

fn normalize_display_path(path: &Path) -> String {
    let raw = path.to_string_lossy();
    #[cfg(windows)]
    {
        if let Some(unc) = raw.strip_prefix(r"\\?\UNC\") { return format!(r"\\{unc}"); }
        if let Some(stripped) = raw.strip_prefix(r"\\?\") { return stripped.to_owned(); }
    }
    raw.into_owned()
}

fn is_dir_strict(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_dir() && !is_symlink_or_reparse(&m))
}

fn is_regular_strict(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_file() && !is_symlink_or_reparse(&m))
}

fn has_symlink_in_chain(path: &Path) -> bool {
    let mut built = PathBuf::new();
    for comp in path.components() {
        built.push(comp);
        if matches!(comp, std::path::Component::Normal(_)) {
            if fs::symlink_metadata(&built).is_ok_and(|m| is_symlink_or_reparse(&m)) {
                return true;
            }
        }
    }
    false
}

fn validate_raw_path_arg(raw: &str, code: &'static str, field: &str) -> Result<PathBuf, (u16, String)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || raw.chars().any(char::is_control) {
        return Err(err_resp(422, code, &format!("'{field}' must be non-empty without control characters")));
    }
    let pb = PathBuf::from(trimmed);
    if pb.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
        return Err(err_resp(422, code, &format!("'{field}' must not contain '..' traversal segments")));
    }
    let stripped: PathBuf = pb.components().filter(|c| !matches!(c, std::path::Component::CurDir)).collect();
    if stripped.as_os_str().is_empty() {
        return Err(err_resp(422, code, &format!("'{field}' resolves to an empty path")));
    }
    Ok(stripped)
}

fn env_dir(key: &str) -> Option<PathBuf> {
    std::env::var_os(key).filter(|v| !v.is_empty()).map(PathBuf::from)
}

fn home_dir() -> Option<PathBuf> {
    env_dir("HOME").or_else(|| env_dir("USERPROFILE"))
}

fn default_browse_dir() -> PathBuf {
    env_dir("DAEHAN_MODELS_DIR").filter(|p| is_dir_strict(p))
        .or_else(|| home_dir().filter(|p| is_dir_strict(p)))
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from("/")))
}

fn collect_quick_roots(models: &OsModelsState) -> Vec<(String, String)> {
    let (mut seen, mut out) = (BTreeSet::new(), Vec::new());
    let mut push_root = |label: String, candidate: &Path| {
        if !is_dir_strict(candidate) { return; }
        if let Ok(canon) = fs::canonicalize(candidate) {
            if seen.insert(canon.clone()) { out.push((label, normalize_display_path(&canon))); }
        }
    };
    if let Some(home) = home_dir() { push_root("Home".to_owned(), &home); }
    if let Some(models_dir) = env_dir("DAEHAN_MODELS_DIR") { push_root("Models".to_owned(), &models_dir); }
    for root in models.effective_authorized_roots() {
        let label = root.file_name().and_then(|s| s.to_str()).filter(|s| !s.is_empty()).unwrap_or("Models Root").to_owned();
        push_root(label, &root);
    }
    push_root("/mnt".to_owned(), Path::new("/mnt"));
    push_root("/media".to_owned(), Path::new("/media"));
    out
}

fn collect_mkdir_roots(models: &OsModelsState) -> Vec<PathBuf> {
    let mut set = BTreeSet::new();
    let mut push_dir = |candidate: &Path| {
        if is_dir_strict(candidate) {
            if let Ok(canon) = fs::canonicalize(candidate) { set.insert(canon); }
        }
    };
    if let Some(home) = home_dir() { push_dir(&home); }
    if let Some(models_dir) = env_dir("DAEHAN_MODELS_DIR") { push_dir(&models_dir); }
    for root in models.effective_authorized_roots() { push_dir(&root); }
    set.into_iter().collect()
}

fn is_model_hint_file(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower == "model.daehan-hot" || lower.ends_with(".gguf") || lower.ends_with(".safetensors")
}

fn is_model_hint_dir(dir: &Path) -> bool {
    is_regular_strict(&dir.join("model.daehan-hot")) || is_regular_strict(&dir.join("config.json"))
}

fn handle_fs_browse(models: &OsModelsState, query: &str) -> (u16, String) {
    let filter_raw = query_param_decoded(query, "filter").unwrap_or_default();
    let filter_norm = filter_raw.trim().to_ascii_lowercase();
    let filter = if filter_norm.is_empty() { "all" } else { filter_norm.as_str() };
    if !matches!(filter, "all" | "dir" | "model") {
        return err_resp(422, "invalid_filter", "'filter' must be 'all', 'dir', or 'model'");
    }
    let target = match query_param_decoded(query, "path") {
        Some(raw) if !raw.trim().is_empty() => match validate_raw_path_arg(&raw, "invalid_path", "path") {
            Ok(p) => p,
            Err(e) => return e,
        },
        _ => default_browse_dir(),
    };
    if has_symlink_in_chain(&target) {
        return err_resp(403, "symlink_traversal_forbidden", "refusing to browse symlinked directory");
    }
    let meta = match fs::symlink_metadata(&target) {
        Ok(m) => m,
        Err(e) if e.kind() == ErrorKind::NotFound => return err_resp(404, "path_not_found", "target directory does not exist"),
        Err(e) if e.kind() == ErrorKind::PermissionDenied => return err_resp(403, "permission_denied", "permission denied accessing directory"),
        Err(e) => return err_resp(400, "path_unreadable", &format!("cannot stat directory: {e}")),
    };
    if is_symlink_or_reparse(&meta) {
        return err_resp(403, "symlink_traversal_forbidden", "refusing to browse symlinked directory");
    }
    if !meta.file_type().is_dir() {
        return err_resp(422, "not_a_directory", "target path is not a directory");
    }
    let Ok(canon_target) = fs::canonicalize(&target) else {
        return err_resp(403, "path_unreadable", "canonicalize failed");
    };
    let current_str = normalize_display_path(&canon_target);
    let display_target = PathBuf::from(&current_str);
    let parent_json = display_target.parent().map_or_else(|| "null".to_owned(), |p| json_escape_str(&p.to_string_lossy()));
    let rd = match fs::read_dir(&canon_target) {
        Ok(r) => r,
        Err(e) if e.kind() == ErrorKind::PermissionDenied => return err_resp(403, "permission_denied", "permission denied reading directory"),
        Err(e) => return err_resp(500, "read_dir_failed", &format!("failed reading directory: {e}")),
    };

    let (mut entries, mut truncated, mut scanned) = (Vec::new(), false, 0usize);
    for item in rd.flatten() {
        if scanned >= MAX_FS_SCAN_CAP { truncated = true; break; }
        scanned += 1;
        let raw_child = item.path();
        let Ok(cmeta) = fs::symlink_metadata(&raw_child) else { continue };
        let is_symlink = is_symlink_or_reparse(&cmeta);
        let is_dir = !is_symlink && cmeta.file_type().is_dir();
        let is_file = !is_symlink && cmeta.file_type().is_file();
        if !is_symlink && !is_dir && !is_file { continue; }
        let os_name = item.file_name();
        let name = os_name.to_string_lossy().into_owned();
        let size_bytes = if is_file { cmeta.len() } else { 0 };
        let is_model_hint = if is_symlink { false } else if is_dir { is_model_hint_dir(&raw_child) } else { is_model_hint_file(&name) };
        let keep = match filter { "dir" => is_dir, "model" => is_dir || is_model_hint, _ => true };
        if !keep { continue; }
        entries.push(BrowseEntry {
            name_lower: name.to_ascii_lowercase(),
            name,
            path: display_target.join(&os_name).to_string_lossy().into_owned(),
            is_dir, size_bytes, is_symlink, is_model_hint,
        });
    }

    entries.sort_by(|a, b| b.is_dir.cmp(&a.is_dir).then_with(|| a.name_lower.cmp(&b.name_lower)).then_with(|| a.name.cmp(&b.name)));
    if entries.len() > MAX_FS_BROWSE_ENTRIES {
        entries.truncate(MAX_FS_BROWSE_ENTRIES);
        truncated = true;
    }

    let quick_json: Vec<String> = collect_quick_roots(models).into_iter()
        .map(|(l, p)| format!("{{\"label\":{},\"path\":{}}}", json_escape_str(&l), json_escape_str(&p))).collect();
    let entries_json: Vec<String> = entries.iter().map(|e| format!(
        "{{\"name\":{},\"path\":{},\"kind\":{},\"size_bytes\":{},\"is_symlink\":{},\"is_model_hint\":{}}}",
        json_escape_str(&e.name), json_escape_str(&e.path),
        if e.is_dir { "\"dir\"" } else { "\"file\"" }, e.size_bytes, e.is_symlink, e.is_model_hint,
    )).collect();
    (200, format!(
        "{{\"current_path\":{},\"parent_path\":{parent_json},\"quick_roots\":[{}],\"entries\":[{}],\"truncated\":{truncated}}}",
        json_escape_str(&current_str), quick_json.join(","), entries_json.join(","),
    ))
}

fn validate_mkdir_name(raw: &str) -> Result<String, (u16, String)> {
    if raw.chars().any(char::is_control) {
        return Err(err_resp(422, "invalid_name", "directory 'name' must not contain control characters"));
    }
    let name = raw.trim();
    if name.is_empty() || name == "." || name == ".." || name.contains("..")
        || name.contains('/') || name.contains('\\') || name.len() > MAX_DIR_NAME_BYTES
    {
        return Err(err_resp(422, "invalid_name", "directory 'name' must be a single valid folder name"));
    }
    #[cfg(windows)]
    if name.contains(':') {
        return Err(err_resp(422, "invalid_name", "directory 'name' must not contain ':'"));
    }
    Ok(name.to_owned())
}

fn handle_fs_mkdir(models: &OsModelsState, body: &str) -> (u16, String) {
    let val = match parse_json(body) {
        Ok(v) if v.as_object().is_some() => v,
        Ok(_) => return err_resp(400, "expected_object", "JSON object required"),
        Err(e) => return err_resp(400, "invalid_json", &format!("malformed JSON: {e}")),
    };
    let Some(raw_parent) = val.get("parent").and_then(JsonValue::as_str) else {
        return err_resp(422, "invalid_parent", "missing string field 'parent'");
    };
    let parent_path = match validate_raw_path_arg(raw_parent, "invalid_parent", "parent") {
        Ok(p) => p,
        Err(e) => return e,
    };
    let Some(raw_name) = val.get("name").and_then(JsonValue::as_str) else {
        return err_resp(422, "invalid_name", "missing string field 'name'");
    };
    let clean_name = match validate_mkdir_name(raw_name) { Ok(n) => n, Err(e) => return e };
    if has_symlink_in_chain(&parent_path) {
        return err_resp(403, "symlink_traversal_forbidden", "refusing mkdir inside symlinked directory");
    }
    let meta = match fs::symlink_metadata(&parent_path) {
        Ok(m) => m,
        Err(e) if e.kind() == ErrorKind::NotFound => return err_resp(404, "parent_not_found", "parent directory does not exist"),
        Err(e) if e.kind() == ErrorKind::PermissionDenied => return err_resp(403, "permission_denied", "permission denied accessing parent directory"),
        Err(e) => return err_resp(400, "invalid_parent", &format!("cannot stat parent directory: {e}")),
    };
    if is_symlink_or_reparse(&meta) {
        return err_resp(403, "symlink_traversal_forbidden", "refusing mkdir inside symlinked directory");
    }
    if !meta.file_type().is_dir() {
        return err_resp(422, "not_a_directory", "parent path is not a directory");
    }
    let Ok(canon_parent) = fs::canonicalize(&parent_path) else {
        return err_resp(403, "path_outside_authorized_root", "canonicalize failed");
    };
    let allowed_roots = collect_mkdir_roots(models);
    let target_dir = canon_parent.join(&clean_name);
    let inside_ssh = home_dir().and_then(|h| fs::canonicalize(h).ok()).is_some_and(|ch| {
        let ssh_dir = ch.join(".ssh");
        canon_parent.starts_with(&ssh_dir) || target_dir.starts_with(&ssh_dir)
    });
    if inside_ssh || !allowed_roots.iter().any(|r| canon_parent == *r || canon_parent.starts_with(r)) {
        return err_resp(403, "path_outside_authorized_root", "parent directory is outside authorized roots");
    }
    if fs::symlink_metadata(&target_dir).is_ok() {
        return err_resp(409, "already_exists", "target directory or file already exists");
    }
    match fs::create_dir(&target_dir) {
        Ok(()) => (201, format!("{{\"ok\":true,\"created_path\":{}}}", json_escape_str(&normalize_display_path(&target_dir)))),
        Err(e) if e.kind() == ErrorKind::AlreadyExists => err_resp(409, "already_exists", "target directory already exists"),
        Err(e) if e.kind() == ErrorKind::PermissionDenied => err_resp(403, "permission_denied", "permission denied creating directory"),
        Err(e) => err_resp(500, "mkdir_failed", &format!("failed creating directory: {e}")),
    }
}

/// Dispatch `/v1/os/fs/browse` (`GET`) and `/v1/os/fs/mkdir` (`POST`).
#[must_use]
pub fn handle_os_fs_route(
    models: &OsModelsState,
    method: &str,
    route: &str,
    query: &str,
    body: &str,
) -> Option<(u16, String)> {
    match route {
        "/v1/os/fs/browse" => Some(if method == "GET" { handle_fs_browse(models, query) } else { err_resp(405, "method_not_allowed", "expected GET") }),
        "/v1/os/fs/mkdir" => Some(if method == "POST" { handle_fs_mkdir(models, body) } else { err_resp(405, "method_not_allowed", "expected POST") }),
        _ => None,
    }
}
