// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `models.toml` SHA-256 artifact pin verifier (`--models-pin <PATH>`), `O_NOFOLLOW` streaming
//! digest check, zero-hash-leak HTTP error formatting, and wire model alias resolution
//! (`"daehan-saebyeok"`, `"saebyeok-resident"` -> active resident native model)
//! (`#![forbid(unsafe_code)]`, `0` external crates).

use std::collections::BTreeSet;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use daehan_core::json_escape_str;
use daehan_gate::{from_hex_32, to_hex, Sha256};

#[cfg(unix)]
use super::ros2_state::current_process_euid;
use super::ros2_state::open_regular_file_nofollow;
use super::token_store::ct_eq_32_xor_fold;

/// `1 MiB` streaming read buffer for large model artifact SHA-256 verification.
const HASH_CHUNK_BYTES: usize = 1024 * 1024;

/// Canonical wire alias for the resident native model under `--profile saebyeok`.
pub const SAEBYEOK_CANONICAL_MODEL_ALIAS: &str = "daehan-saebyeok";
/// Backward-compatible legacy wire alias for the resident native model.
pub const SAEBYEOK_LEGACY_MODEL_ALIAS: &str = "saebyeok-resident";
/// Default native hot/slab artifact filenames checked inside pinned model directories.
const DEFAULT_HOT_FILENAME: &str = "model.daehan-hot";
const DEFAULT_SLAB_FILENAME: &str = "model.daehan-slab";
const LEGACY_HOT_FILENAME: &str = "model.saebyeok-hot";
const LEGACY_SLAB_FILENAME: &str = "model.saebyeok-slab";

/// Return `true` when `model` is a Saebyeok resident wire alias (`"daehan-saebyeok"` or
/// `"saebyeok-resident"`).
#[must_use]
pub fn is_saebyeok_model_alias(model: &str) -> bool {
    let trimmed = model.trim();
    trimmed.eq_ignore_ascii_case(SAEBYEOK_CANONICAL_MODEL_ALIAS)
        || trimmed.eq_ignore_ascii_case(SAEBYEOK_LEGACY_MODEL_ALIAS)
}

/// Resolve wire model aliases (`"daehan-saebyeok"` / `"saebyeok-resident"`) to the active
/// resident native model ID while leaving all other model IDs untouched.
#[must_use]
pub fn resolve_wire_model_alias<'a>(requested: &'a str, active_resident_model: &'a str) -> &'a str {
    let trimmed = requested.trim();
    if trimmed.is_empty() || is_saebyeok_model_alias(trimmed) {
        active_resident_model
    } else {
        trimmed
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinnedModel {
    pub id: String,
    pub path: PathBuf,
    pub manifest_file: Option<String>,
    pub sha256: [u8; 32],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelPinError {
    NotAllowlisted(String),
    Io(String),
    HashMismatch {
        id: String,
        expected: String,
        actual: String,
    },
}

impl ModelPinError {
    /// Sanitized external HTTP error message that NEVER leaks expected/actual server digests.
    #[must_use]
    pub fn public_http_message(&self) -> String {
        match self {
            Self::NotAllowlisted(target) => {
                format!("model '{target}' is not allowlisted in models.toml")
            }
            Self::Io(_) => "pinned model file verification failed".to_owned(),
            Self::HashMismatch { id, .. } => {
                format!("SHA-256 pin verification failed for model '{id}'")
            }
        }
    }
}

impl std::fmt::Display for ModelPinError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotAllowlisted(target) => {
                write!(f, "model '{target}' is not allowlisted in models.toml")
            }
            Self::Io(msg) => write!(f, "model pin I/O error: {msg}"),
            Self::HashMismatch {
                id,
                expected,
                actual,
            } => write!(
                f,
                "SHA-256 pin mismatch for model '{id}' (expected {expected}, got {actual})"
            ),
        }
    }
}

/// Allowlist & SHA-256 digest registry parsed from `models.toml`.
#[derive(Debug, Clone)]
pub struct ModelPinRegistry {
    models: Vec<PinnedModel>,
}

impl ModelPinRegistry {
    /// Load `models.toml` via `O_NOFOLLOW` + `fstat`, rejecting symlinks, group/world-writable
    /// permissions, and foreign UID ownership.
    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let (file, meta) = open_regular_file_nofollow(path)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::{MetadataExt, PermissionsExt};
            let mode = meta.permissions().mode() & 0o777;
            if mode & 0o022 != 0 {
                return Err(format!(
                    "insecure permissions {:04o} on models.toml '{}' (must not be group/world-writable)",
                    mode,
                    path.display()
                ));
            }
            if let Some(euid) = current_process_euid() {
                if meta.uid() != euid && meta.uid() != 0 {
                    return Err(format!(
                        "models.toml '{}' owner UID {} is neither process EUID {} nor root",
                        path.display(),
                        meta.uid(),
                        euid
                    ));
                }
            }
        }
        if meta.len() > 1024 * 1024 {
            return Err(format!("models.toml '{}' exceeds 1 MiB ceiling", path.display()));
        }
        let mut raw = String::with_capacity((meta.len() as usize).min(16_384));
        file.take(1024 * 1024 + 1)
            .read_to_string(&mut raw)
            .map_err(|e| format!("failed to read models.toml '{}': {e}", path.display()))?;
        Self::parse_toml(&raw)
    }

    pub fn parse_toml(raw: &str) -> Result<Self, String> {
        let mut models = Vec::new();
        let mut seen_ids = BTreeSet::new();
        let mut seen_keys = BTreeSet::new();
        let mut cur_id: Option<String> = None;
        let mut cur_path: Option<String> = None;
        let mut cur_manifest: Option<String> = None;
        let mut cur_sha: Option<String> = None;
        let mut in_model_block = false;

        let flush = |models: &mut Vec<PinnedModel>,
                     seen_ids: &mut BTreeSet<String>,
                     seen_keys: &mut BTreeSet<String>,
                     cur_id: &mut Option<String>,
                     cur_path: &mut Option<String>,
                     cur_manifest: &mut Option<String>,
                     cur_sha: &mut Option<String>|
         -> Result<(), String> {
            seen_keys.clear();
            let id = cur_id.take().ok_or("[[models]] entry missing 'id'")?;
            if id.trim().is_empty() {
                return Err("[[models]] entry 'id' must not be empty".to_owned());
            }
            if !seen_ids.insert(id.clone()) {
                return Err(format!("duplicate model id '{id}' in models.toml"));
            }
            let path = cur_path.take().ok_or("[[models]] entry missing 'path'")?;
            let sha_hex = cur_sha.take().ok_or("[[models]] entry missing 'sha256'")?;
            let sha256 = from_hex_32(&sha_hex)
                .ok_or_else(|| format!("invalid 64-hex sha256 for model '{id}'"))?;
            models.push(PinnedModel {
                id,
                path: PathBuf::from(path),
                manifest_file: cur_manifest.take(),
                sha256,
            });
            Ok(())
        };

        for (line_no, raw_line) in raw.lines().enumerate() {
            let line = strip_toml_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            if line == "[[models]]" {
                if in_model_block {
                    flush(
                        &mut models,
                        &mut seen_ids,
                        &mut seen_keys,
                        &mut cur_id,
                        &mut cur_path,
                        &mut cur_manifest,
                        &mut cur_sha,
                    )?;
                }
                in_model_block = true;
                continue;
            }
            if line.starts_with('[') {
                if in_model_block {
                    flush(
                        &mut models,
                        &mut seen_ids,
                        &mut seen_keys,
                        &mut cur_id,
                        &mut cur_path,
                        &mut cur_manifest,
                        &mut cur_sha,
                    )?;
                    in_model_block = false;
                }
                continue;
            }
            if !in_model_block {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                return Err(format!("models.toml line {}: expected key = value", line_no + 1));
            };
            let key = k.trim();
            if !seen_keys.insert(key.to_owned()) {
                return Err(format!(
                    "models.toml line {}: duplicate key '{key}' inside [[models]] entry",
                    line_no + 1
                ));
            }
            let val = parse_toml_string(v.trim())
                .map_err(|e| format!("models.toml line {}: {e}", line_no + 1))?;
            match key {
                "id" => cur_id = Some(val),
                "path" => cur_path = Some(val),
                "manifest_file" => cur_manifest = Some(val),
                "sha256" => cur_sha = Some(val),
                other => {
                    return Err(format!(
                        "models.toml line {}: unknown key '{other}' in [[models]]",
                        line_no + 1
                    ));
                }
            }
        }

        if in_model_block {
            flush(
                &mut models,
                &mut seen_ids,
                &mut seen_keys,
                &mut cur_id,
                &mut cur_path,
                &mut cur_manifest,
                &mut cur_sha,
            )?;
        }
        Ok(Self { models })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.models.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.models.is_empty()
    }

    /// Verify every entry in `models.toml` at startup (fail-closed if empty or any hash fails).
    pub fn verify_all_pins(&self) -> Result<(), ModelPinError> {
        if self.models.is_empty() {
            return Err(ModelPinError::NotAllowlisted(
                "models.toml contains zero [[models]] entries".to_owned(),
            ));
        }
        for entry in &self.models {
            let _ = self.verify_pinned_entry(entry)?;
        }
        Ok(())
    }

    /// Verify that `requested` (model ID or path) is allowlisted and matches its pinned SHA-256.
    pub fn verify_model_load(&self, requested: &str) -> Result<PinnedModel, ModelPinError> {
        let req_trimmed = requested.trim();
        let req_path = Path::new(req_trimmed);
        let entry = self
            .models
            .iter()
            .find(|m| {
                m.id == req_trimmed || m.path.as_os_str() == req_trimmed || m.path == req_path
            })
            .ok_or_else(|| ModelPinError::NotAllowlisted(req_trimmed.to_owned()))?;
        self.verify_pinned_entry(entry)
    }

    fn verify_pinned_entry(&self, entry: &PinnedModel) -> Result<PinnedModel, ModelPinError> {
        let base_meta = fs::symlink_metadata(&entry.path).map_err(|e| {
            ModelPinError::Io(format!("model '{}' base path stat failed: {e}", entry.id))
        })?;
        if base_meta.file_type().is_symlink() {
            return Err(ModelPinError::Io(format!(
                "symlink forbidden for model '{}' base path",
                entry.id
            )));
        }

        let target_file = match entry.manifest_file {
            Some(ref rel) => {
                let effective_rel = resolve_manifest_rel_name(&entry.path, rel);
                let rel_path = Path::new(effective_rel);
                if rel_path.is_absolute()
                    || !rel_path
                        .components()
                        .all(|c| matches!(c, std::path::Component::Normal(_)))
                {
                    return Err(ModelPinError::Io(format!(
                        "unsafe manifest_file for model '{}'",
                        entry.id
                    )));
                }
                let mut cur = entry.path.clone();
                for comp in rel_path.components() {
                    cur.push(comp);
                    let m = fs::symlink_metadata(&cur).map_err(|e| {
                        ModelPinError::Io(format!("model '{}' manifest stat failed: {e}", entry.id))
                    })?;
                    if m.file_type().is_symlink() {
                        return Err(ModelPinError::Io(format!(
                            "symlink forbidden inside model '{}' manifest path",
                            entry.id
                        )));
                    }
                }
                cur
            }
            None if base_meta.is_dir() => resolve_default_dir_artifact(&entry.path, &entry.id)?,
            None => entry.path.clone(),
        };

        let actual = sha256_file_streaming(&target_file)
            .map_err(|e| ModelPinError::Io(format!("model '{}' hash error: {e}", entry.id)))?;
        if !ct_eq_32_xor_fold(&actual, &entry.sha256) {
            return Err(ModelPinError::HashMismatch {
                id: entry.id.clone(),
                expected: to_hex(&entry.sha256),
                actual: to_hex(&actual),
            });
        }
        Ok(entry.clone())
    }
}

/// Generate a full-file streaming SHA-256 `[[models]]` TOML entry for `models.toml`.
pub fn generate_model_pin_toml_entry(
    model_id: &str,
    model_path: &Path,
    manifest_file: Option<&str>,
) -> Result<(PinnedModel, String), String> {
    let trimmed_id = model_id.trim();
    if trimmed_id.is_empty()
        || trimmed_id
            .bytes()
            .any(|b| b.is_ascii_control() || b == b'"' || b == b'\\')
    {
        return Err("model_id must be a non-empty printable identifier".to_owned());
    }
    let base_meta = fs::symlink_metadata(model_path)
        .map_err(|e| format!("cannot stat '{}': {e}", model_path.display()))?;
    if base_meta.file_type().is_symlink() {
        return Err(format!("symlink forbidden for model path '{}'", model_path.display()));
    }

    let (target_file, effective_manifest): (PathBuf, Option<String>) = if let Some(mf) = manifest_file {
        let rel = Path::new(mf);
        if rel.is_absolute()
            || !rel
                .components()
                .all(|c| matches!(c, std::path::Component::Normal(_)))
        {
            return Err(format!("manifest_file '{mf}' must be a safe relative filename"));
        }
        (model_path.join(rel), Some(mf.to_owned()))
    } else if base_meta.is_dir() {
        let resolved =
            resolve_default_dir_artifact(model_path, trimmed_id).map_err(|e| e.to_string())?;
        let fname = resolved.file_name().and_then(|n| n.to_str()).map(str::to_owned);
        (resolved, fname)
    } else {
        (model_path.to_path_buf(), None)
    };

    let sha256 = sha256_file_streaming(&target_file)?;
    let sha_hex = to_hex(&sha256);
    let mut toml = format!(
        "[[models]]\nid = {}\npath = {}\n",
        json_escape_str(trimmed_id),
        json_escape_str(&model_path.to_string_lossy()),
    );
    if let Some(ref mf) = effective_manifest {
        toml.push_str(&format!("manifest_file = {}\n", json_escape_str(mf)));
    }
    toml.push_str(&format!("sha256 = \"{sha_hex}\"\n"));

    Ok((
        PinnedModel {
            id: trimmed_id.to_owned(),
            path: model_path.to_path_buf(),
            manifest_file: effective_manifest,
            sha256,
        },
        toml,
    ))
}

fn resolve_manifest_rel_name<'a>(base_dir: &Path, requested_rel: &'a str) -> &'a str {
    if !base_dir.join(requested_rel).exists() {
        let alt = match requested_rel {
            DEFAULT_HOT_FILENAME => Some(LEGACY_HOT_FILENAME),
            LEGACY_HOT_FILENAME => Some(DEFAULT_HOT_FILENAME),
            DEFAULT_SLAB_FILENAME => Some(LEGACY_SLAB_FILENAME),
            LEGACY_SLAB_FILENAME => Some(DEFAULT_SLAB_FILENAME),
            _ => None,
        };
        if let Some(a) = alt {
            if base_dir.join(a).exists() {
                return a;
            }
        }
    }
    requested_rel
}

fn resolve_default_dir_artifact(base_dir: &Path, model_id: &str) -> Result<PathBuf, ModelPinError> {
    let candidates = [
        base_dir.join(DEFAULT_HOT_FILENAME),
        base_dir.join(LEGACY_HOT_FILENAME),
        base_dir.join(DEFAULT_SLAB_FILENAME),
        base_dir.join(LEGACY_SLAB_FILENAME),
    ];
    let candidate = candidates
        .into_iter()
        .find(|p| p.exists())
        .unwrap_or_else(|| base_dir.join(DEFAULT_HOT_FILENAME));
    let meta = fs::symlink_metadata(&candidate)
        .map_err(|e| ModelPinError::Io(format!("model '{model_id}' artifact stat failed: {e}")))?;
    if meta.file_type().is_symlink() {
        return Err(ModelPinError::Io(format!(
            "symlink forbidden inside model '{model_id}' artifact path"
        )));
    }
    Ok(candidate)
}

/// Compute SHA-256 over a regular file using `O_NOFOLLOW` + bounded `1 MiB` heap reads.
pub fn sha256_file_streaming(path: &Path) -> Result<[u8; 32], String> {
    let (mut f, _meta) = open_regular_file_nofollow(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; HASH_CHUNK_BYTES];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("read error on '{}': {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize())
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_quotes = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_quotes {
            escaped = true;
            continue;
        }
        if ch == '"' {
            in_quotes = !in_quotes;
        } else if ch == '#' && !in_quotes {
            return &line[..idx];
        }
    }
    line
}

fn parse_toml_string(raw: &str) -> Result<String, String> {
    if raw.len() < 2 || !raw.starts_with('"') || !raw.ends_with('"') {
        return Err(format!("expected double-quoted string, got '{raw}'"));
    }
    let inner = &raw[1..raw.len() - 1];
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some(other) => return Err(format!("unsupported escape '\\{other}'")),
                None => return Err("dangling escape".to_owned()),
            }
        } else {
            out.push(c);
        }
    }
    Ok(out)
}
