// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Universal model registry (`$XDG_DATA_HOME/daehan/models/registry.json`) and live hot-swap
//! control client (`daehanctl models list|scan|import|pin|verify|rm`, `U2-5`, `spec.md` §3.3).
//!
//! Supports direct `GGUF` v2/v3 (`ModelSourceFormat::GgufMmapQ4`) and native `DHHOT002` v2/v3 +
//! `DHSLAB02` (`ModelSourceFormat::DhHotV2` / `DhHotV3W4`) with atomic `.bak` writes and
//! CRC32C header verification (`0` `unsafe`, `0` external crates).

use std::env;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use daehan_contract::{
    crc32c, validate_gguf_header_preamble, validate_hot_weights_metadata, GgufArchFamily,
    HotWeightsHeader, IpcControlOp, IpcControlPacket, ModelArchSpec, ModelRegistryEntry,
    ModelRegistryManifest, ModelSourceFormat, DAEHAN_HOT_ABI_VERSION_V3,
    GGUF_HEADER_PREAMBLE_BYTES, HOT_TENSOR_DESCRIPTOR_SIZE, HOT_WEIGHTS_HEADER_SIZE,
};
use daehan_core::{
    json_escape_str, parse_endpoint_host_port, parse_json, FamilyRegistry, JsonValue,
};
use daehan_slab::{import_huggingface_model, inspect_header_only, UniversalImportOptions};
use daehand::send_control_over_shared_ipc;

use crate::model_check_header::{arch_spec_from_graph, check_model_header};

static ATOMIC_SEQ: AtomicU64 = AtomicU64::new(1);

/// Resolve default registry path (`$XDG_DATA_HOME/daehan/models/registry.json` or
/// `$HOME/.local/share/daehan/models/registry.json`).
#[must_use]
pub fn default_registry_path(home_override: Option<&Path>) -> PathBuf {
    if let Some(home) = home_override {
        return home
            .join(".local")
            .join("share")
            .join("daehan")
            .join("models")
            .join("registry.json");
    }
    if let Ok(xdg) = env::var("XDG_DATA_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed)
                .join("daehan")
                .join("models")
                .join("registry.json");
        }
    }
    let home = env::var("HOME")
        .or_else(|_| env::var("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."));
    home.join(".local")
        .join("share")
        .join("daehan")
        .join("models")
        .join("registry.json")
}

/// Atomically write `bytes` to `dest`, creating a `.bak` backup if `dest` existed with different bytes.
pub fn write_atomic_with_bak(dest: &Path, bytes: &[u8], mode_0600: bool) -> Result<bool, String> {
    if let Some(parent) = dest.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed creating dir '{}': {e}", parent.display()))?;
        }
    }
    let mut created_bak = false;
    if dest.exists() {
        if let Ok(existing) = fs::read(dest) {
            if existing == bytes {
                return Ok(false);
            }
            let bak_path = PathBuf::from(format!("{}.bak", dest.display()));
            fs::write(&bak_path, &existing)
                .map_err(|e| format!("failed writing backup '{}': {e}", bak_path.display()))?;
            created_bak = true;
        }
    }

    let seq = ATOMIC_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = PathBuf::from(format!("{}.tmp.{}.{seq}", dest.display(), std::process::id()));
    {
        let mut f = File::create(&tmp_path)
            .map_err(|e| format!("failed creating temp file '{}': {e}", tmp_path.display()))?;
        f.write_all(bytes)
            .and_then(|()| f.sync_all())
            .map_err(|e| {
                let _ = fs::remove_file(&tmp_path);
                format!("failed writing temp file '{}': {e}", tmp_path.display())
            })?;
    }
    #[cfg(unix)]
    if mode_0600 {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600));
    }
    #[cfg(not(unix))]
    let _ = mode_0600;

    if dest.exists() {
        let _ = fs::remove_file(dest);
    }
    fs::rename(&tmp_path, dest).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!(
            "failed renaming '{}' -> '{}': {e}",
            tmp_path.display(),
            dest.display()
        )
    })?;
    Ok(created_bak)
}

/// Load [`ModelRegistryManifest`] from `path` (returns empty default manifest if missing).
pub fn load_registry(path: &Path) -> Result<ModelRegistryManifest, String> {
    if !path.exists() {
        return Ok(ModelRegistryManifest::default());
    }
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed reading registry '{}': {e}", path.display()))?;
    ModelRegistryManifest::from_json(&raw)
        .map_err(|e| format!("invalid registry '{}': {e}", path.display()))
}

/// Save [`ModelRegistryManifest`] atomically with `.bak` protection.
pub fn save_registry(path: &Path, manifest: &ModelRegistryManifest) -> Result<bool, String> {
    manifest
        .validate()
        .map_err(|e| format!("registry validation failed: {e}"))?;
    let json = format!("{}\n", manifest.to_json_pretty());
    write_atomic_with_bak(path, json.as_bytes(), false)
}

fn read_prefix_bytes(path: &Path, max_bytes: usize) -> Result<Vec<u8>, String> {
    let mut f = File::open(path)
        .map_err(|e| format!("failed opening '{}': {e}", path.display()))?;
    let mut buf = Vec::with_capacity(max_bytes.min(4096));
    std::io::Read::by_ref(&mut f)
        .take(max_bytes as u64)
        .read_to_end(&mut buf)
        .map_err(|e| format!("failed reading header from '{}': {e}", path.display()))?;
    Ok(buf)
}

fn sanitize_model_id(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches(['-', '.']);
    if trimmed.is_empty() {
        "daehan-model".to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// Inspect a `.gguf` file or `DHHOT002` model directory and construct a validated [`ModelRegistryEntry`].
pub fn inspect_model_artifact(
    path: &Path,
    explicit_id: Option<&str>,
) -> Result<ModelRegistryEntry, String> {
    if path.is_file() {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext != "gguf" {
            return Err(format!(
                "unsupported model file '{}': expected .gguf or DHHOT002 model directory",
                path.display()
            ));
        }
        let header_bytes = read_prefix_bytes(path, 64 * 1024)?;
        if header_bytes.len() < GGUF_HEADER_PREAMBLE_BYTES {
            return Err(format!("truncated GGUF file '{}'", path.display()));
        }
        let (_ver, _tensor_count, _kv_count) = validate_gguf_header_preamble(&header_bytes)
            .map_err(|e| format!("invalid GGUF header in '{}': {e}", path.display()))?;
        let header_crc = crc32c(&header_bytes);
        let file_bytes = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        let file_mib = file_bytes.div_ceil(1024 * 1024).max(1);

        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("gguf-model");
        let model_id = sanitize_model_id(explicit_id.unwrap_or(stem));
        let (family, arch_spec) = match inspect_header_only(path, 4096, 128, 2) {
            Ok(rep) => (rep.family_id.clone(), arch_spec_from_graph(&rep.neural_graph)),
            Err(_) => (
                GgufArchFamily::Llama.as_str().to_owned(),
                ModelArchSpec::dense_llama3_like("llama3", 32, 4096, 14_336, 128_256),
            ),
        };

        let entry = ModelRegistryEntry {
            model_id,
            family,
            source_format: ModelSourceFormat::GgufMmapQ4,
            path: path.to_string_lossy().into_owned(),
            arch_spec,
            min_vram_mib: file_mib.min(2048),
            min_ram_mib: file_mib.saturating_add(512).max(512),
            header_crc32c: header_crc,
        };
        entry
            .validate()
            .map_err(|e| format!("GGUF registry entry validation failed: {e}"))?;
        return Ok(entry);
    }

    if path.is_dir() {
        let hot_path = path.join("model.daehan-hot");
        if !hot_path.is_file() {
            return Err(format!(
                "directory '{}' missing 'model.daehan-hot' (use --mode native for HF safetensors)",
                path.display()
            ));
        }
        let hot_file_len = fs::metadata(&hot_path)
            .map_err(|e| format!("failed stating '{}': {e}", hot_path.display()))?
            .len();
        if hot_file_len < HOT_WEIGHTS_HEADER_SIZE as u64 {
            return Err(format!("truncated DHHOT002 file '{}'", hot_path.display()));
        }
        let mut hf = File::open(&hot_path)
            .map_err(|e| format!("failed opening '{}': {e}", hot_path.display()))?;
        let mut hdr_buf = [0u8; HOT_WEIGHTS_HEADER_SIZE];
        hf.read_exact(&mut hdr_buf)
            .map_err(|e| format!("failed reading DHHOT002 header '{}': {e}", hot_path.display()))?;
        let pre_hdr = HotWeightsHeader::from_le_bytes(&hdr_buf);
        let desc_bytes_len = usize::try_from(pre_hdr.tensor_count)
            .ok()
            .and_then(|n| n.checked_mul(HOT_TENSOR_DESCRIPTOR_SIZE))
            .ok_or_else(|| "DHHOT002 descriptor table size overflow".to_owned())?;
        if desc_bytes_len > 64 * 1024 * 1024 {
            return Err("DHHOT002 descriptor table exceeds 64 MiB safety bound".to_owned());
        }
        let mut desc_buf = vec![0u8; desc_bytes_len];
        hf.read_exact(&mut desc_buf)
            .map_err(|e| format!("failed reading DHHOT002 descriptors '{}': {e}", hot_path.display()))?;
        let (hdr, _descs) = validate_hot_weights_metadata(hot_file_len, &hdr_buf, &desc_buf)
            .map_err(|e| format!("invalid DHHOT002 metadata in '{}': {e}", hot_path.display()))?;
        let mut crc_input = Vec::with_capacity(HOT_WEIGHTS_HEADER_SIZE + desc_buf.len().min(4096));
        crc_input.extend_from_slice(&hdr_buf);
        crc_input.extend_from_slice(&desc_buf[..desc_buf.len().min(4096)]);
        let header_crc = crc32c(&crc_input);
        let source_format = if hdr.abi_version >= DAEHAN_HOT_ABI_VERSION_V3 {
            ModelSourceFormat::DhHotV3W4
        } else {
            ModelSourceFormat::DhHotV2
        };

        let dir_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("daehan-model");
        let model_id = sanitize_model_id(explicit_id.unwrap_or(dir_name));

        let mut family = "qwen3moe".to_owned();
        let mut arch_spec = hdr.upcast_v2_to_arch_spec();
        let cfg_json_path = path.join("config.json");
        let arch_json_path = path.join("model_arch.json");
        if cfg_json_path.is_file() {
            if let Ok(raw_cfg) = fs::read_to_string(&cfg_json_path) {
                if let Ok(graph) = FamilyRegistry::resolve_from_hf_config_json(&raw_cfg) {
                    family = graph.family_id.clone();
                    arch_spec = arch_spec_from_graph(&graph);
                }
            }
        } else if arch_json_path.is_file() {
            if let Ok(raw_arch) = fs::read_to_string(&arch_json_path) {
                if let Ok(val) = parse_json(&raw_arch) {
                    if let Some(mt) = val.get("model_type").and_then(JsonValue::as_str) {
                        if !mt.trim().is_empty() {
                            family = mt.trim().to_ascii_lowercase();
                        }
                    }
                    if let Some(an) = val.get("arch_name").and_then(JsonValue::as_str) {
                        if !an.trim().is_empty() {
                            arch_spec.arch_name = an.to_owned();
                        }
                    }
                }
            }
        }

        let mut total_bytes = hot_file_len;
        let slab_path = path.join("model.daehan-slab");
        if slab_path.is_file() {
            total_bytes = total_bytes
                .saturating_add(fs::metadata(&slab_path).map(|m| m.len()).unwrap_or(0));
        }
        let total_mib = total_bytes.div_ceil(1024 * 1024).max(1);

        let entry = ModelRegistryEntry {
            model_id,
            family,
            source_format,
            path: path.to_string_lossy().into_owned(),
            arch_spec,
            min_vram_mib: hot_file_len.div_ceil(1024 * 1024).max(64),
            min_ram_mib: total_mib.saturating_add(512).max(512),
            header_crc32c: header_crc,
        };
        entry
            .validate()
            .map_err(|e| format!("DHHOT002 registry entry validation failed: {e}"))?;
        return Ok(entry);
    }

    Err(format!("model path '{}' does not exist", path.display()))
}

/// Verify an entry's on-disk artifact exists, parses cleanly, and matches `header_crc32c`.
pub fn verify_registry_entry(entry: &ModelRegistryEntry) -> Result<(), String> {
    let p = Path::new(&entry.path);
    let fresh = inspect_model_artifact(p, Some(&entry.model_id))?;
    if fresh.source_format != entry.source_format {
        return Err(format!(
            "model '{}' format mismatch: registry={:?} disk={:?}",
            entry.model_id, entry.source_format, fresh.source_format
        ));
    }
    if fresh.header_crc32c != entry.header_crc32c {
        return Err(format!(
            "model '{}' header CRC32C mismatch: registry={:#010x} disk={:#010x}",
            entry.model_id, entry.header_crc32c, fresh.header_crc32c
        ));
    }
    Ok(())
}

/// Scan `scan_dir` for `.gguf` files and `DHHOT002` model directories, registering discovered entries.
pub fn scan_models_dir(
    registry_path: &Path,
    scan_dir: &Path,
    save: bool,
) -> Result<Vec<ModelRegistryEntry>, String> {
    let mut manifest = load_registry(registry_path)?;
    let mut discovered = Vec::new();
    if !scan_dir.is_dir() {
        return Ok(discovered);
    }
    let mut entries: Vec<PathBuf> = fs::read_dir(scan_dir)
        .map_err(|e| format!("failed scanning '{}': {e}", scan_dir.display()))?
        .filter_map(Result::ok)
        .map(|de| de.path())
        .collect();
    entries.sort();

    for p in entries {
        let is_candidate = (p.is_file()
            && p.extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf")))
            || (p.is_dir() && p.join("model.daehan-hot").is_file());
        if !is_candidate {
            continue;
        }
        if let Ok(entry) = inspect_model_artifact(&p, None) {
            manifest.models.insert(entry.model_id.clone(), entry.clone());
            if manifest.active_model_id.is_none() {
                manifest.active_model_id = Some(entry.model_id.clone());
            }
            discovered.push(entry);
        }
    }

    if save {
        let _ = save_registry(registry_path, &manifest)?;
    }
    Ok(discovered)
}

/// Send live hot-swap request to a loopback `serve-openai` bridge (`POST /v1/models/load`).
pub fn send_bridge_hot_swap(bridge_url: &str, model_path: &str) -> Result<String, String> {
    let Some((host, port)) = parse_endpoint_host_port(bridge_url) else {
        return Err(format!("invalid --bridge-url '{bridge_url}'"));
    };
    if !matches!(host.as_str(), "127.0.0.1" | "[::1]" | "localhost") {
        return Err("hot-swap --bridge-url is strictly restricted to loopback hosts".to_owned());
    }
    let addr = format!("{host}:{port}");
    let mut stream = TcpStream::connect(&addr)
        .map_err(|e| format!("failed connecting to bridge '{addr}': {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    let body = format!("{{\"model_dir\":{}}}", json_escape_str(model_path));
    let req = format!(
        "POST /v1/models/load HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(req.as_bytes())
        .and_then(|()| stream.flush())
        .map_err(|e| format!("failed writing hot-swap request: {e}"))?;
    let mut raw = String::new();
    stream
        .read_to_string(&mut raw)
        .map_err(|e| format!("failed reading hot-swap response: {e}"))?;
    let (head, resp_body) = raw
        .split_once("\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response from bridge".to_owned())?;
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(500);
    if status != 200 {
        return Err(format!("bridge hot-swap returned HTTP {status}: {resp_body}"));
    }
    Ok(resp_body.to_owned())
}

/// CLI entrypoint: `daehanctl models <list|scan|import|pin|verify|rm|check-header> ...`
pub fn cmd_models(args: &[String]) -> Result<(), String> {
    let Some(subcmd) = args.first().map(String::as_str) else {
        return Err(
            "usage: daehanctl models <list|scan|import|pin|verify|rm|check-header> [--registry <PATH>]"
                .to_owned(),
        );
    };
    let rest = &args[1..];
    let mut registry_path = default_registry_path(None);
    let mut json_out = false;
    let mut scan_dir: Option<PathBuf> = None;
    let mut import_path: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut explicit_id: Option<String> = None;
    let mut ipc_ring: Option<PathBuf> = None;
    let mut bridge_url: Option<String> = None;
    let mut context_len: usize = 4096;
    let mut prefill_segment_rows: usize = 128;
    let mut kv_bytes_per_elem: usize = 2;
    let mut positional: Vec<String> = Vec::new();

    let mut i = 0usize;
    while i < rest.len() {
        match rest[i].as_str() {
            "--registry" => {
                i += 1;
                registry_path = PathBuf::from(rest.get(i).ok_or("--registry requires a path")?);
            }
            "--dir" => {
                i += 1;
                scan_dir = Some(PathBuf::from(rest.get(i).ok_or("--dir requires a directory")?));
            }
            "--path" | "--input" => {
                i += 1;
                import_path = Some(PathBuf::from(rest.get(i).ok_or("--path requires a path")?));
            }
            "--out-dir" | "--output" => {
                i += 1;
                out_dir = Some(PathBuf::from(rest.get(i).ok_or("--out-dir requires a path")?));
            }
            "--id" => {
                i += 1;
                explicit_id = Some(rest.get(i).ok_or("--id requires a model ID")?.clone());
            }
            "--ipc-ring" => {
                i += 1;
                ipc_ring = Some(PathBuf::from(rest.get(i).ok_or("--ipc-ring requires a path")?));
            }
            "--bridge-url" => {
                i += 1;
                bridge_url = Some(rest.get(i).ok_or("--bridge-url requires a URL")?.clone());
            }
            "--json" => {
                json_out = true;
            }
            "--mode" => {
                i += 1;
                let _ = rest.get(i).ok_or("--mode requires 'mmap' or 'native'")?;
            }
            "--context-len" => {
                i += 1;
                context_len = rest
                    .get(i)
                    .ok_or("--context-len requires an integer")?
                    .parse::<usize>()
                    .map_err(|_| "--context-len must be a positive integer".to_owned())?;
            }
            "--prefill-segment" => {
                i += 1;
                prefill_segment_rows = rest
                    .get(i)
                    .ok_or("--prefill-segment requires an integer")?
                    .parse::<usize>()
                    .map_err(|_| "--prefill-segment must be a positive integer".to_owned())?;
            }
            "--kv-bytes" => {
                i += 1;
                kv_bytes_per_elem = rest
                    .get(i)
                    .ok_or("--kv-bytes requires 1, 2, or 4")?
                    .parse::<usize>()
                    .map_err(|_| "--kv-bytes must be 1, 2, or 4".to_owned())?;
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown models option '{other}'"));
            }
            pos => positional.push(pos.to_owned()),
        }
        i += 1;
    }

    match subcmd {
        "list" => {
            let manifest = load_registry(&registry_path)?;
            if json_out {
                println!("{}", manifest.to_json_pretty());
            } else {
                println!(
                    "daehanctl models list (registry={}, active={}, count={})",
                    registry_path.display(),
                    manifest.active_model_id.as_deref().unwrap_or("<none>"),
                    manifest.models.len()
                );
                for (id, e) in &manifest.models {
                    let marker = if manifest.active_model_id.as_deref() == Some(id.as_str()) {
                        "*"
                    } else {
                        " "
                    };
                    println!(
                        "  {marker} {:<24} fmt={:<10} family={:<10} crc={:#010x} path={}",
                        id,
                        e.source_format.as_str(),
                        e.family,
                        e.header_crc32c,
                        e.path
                    );
                }
            }
            Ok(())
        }
        "scan" => {
            let target_dir = scan_dir
                .or_else(|| registry_path.parent().map(Path::to_path_buf))
                .unwrap_or_else(|| PathBuf::from("."));
            let found = scan_models_dir(&registry_path, &target_dir, true)?;
            println!(
                "daehanctl models scan ok (dir={}, discovered={}, registry={})",
                target_dir.display(),
                found.len(),
                registry_path.display()
            );
            Ok(())
        }
        "import" => {
            let src = import_path
                .or_else(|| positional.first().map(PathBuf::from))
                .ok_or("models import requires --path <GGUF_OR_MODEL_DIR_OR_HF_DIR>")?;
            let registered_path = if src.is_dir()
                && !src.join("model.daehan-hot").is_file()
                && src.join("config.json").is_file()
            {
                let stem = src
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("imported-model");
                let dest = out_dir.unwrap_or_else(|| {
                    registry_path
                        .parent()
                        .unwrap_or_else(|| Path::new("."))
                        .join(sanitize_model_id(explicit_id.as_deref().unwrap_or(stem)))
                });
                let _ = import_huggingface_model(&src, &dest, UniversalImportOptions::default())?;
                dest
            } else {
                src
            };
            let entry = inspect_model_artifact(&registered_path, explicit_id.as_deref())?;
            let mut manifest = load_registry(&registry_path)?;
            if manifest.active_model_id.is_none() {
                manifest.active_model_id = Some(entry.model_id.clone());
            }
            manifest.models.insert(entry.model_id.clone(), entry.clone());
            let _ = save_registry(&registry_path, &manifest)?;
            println!(
                "daehanctl models import ok (id={}, format={}, crc={:#010x}, registry={})",
                entry.model_id,
                entry.source_format.as_str(),
                entry.header_crc32c,
                registry_path.display()
            );
            Ok(())
        }
        "pin" => {
            let model_id = explicit_id
                .or_else(|| positional.first().cloned())
                .ok_or("models pin requires <MODEL_ID>")?;
            let mut manifest = load_registry(&registry_path)?;
            let entry = manifest
                .models
                .get(&model_id)
                .cloned()
                .ok_or_else(|| format!("model '{model_id}' not found in registry"))?;
            verify_registry_entry(&entry)?;
            manifest.active_model_id = Some(model_id.clone());
            let _ = save_registry(&registry_path, &manifest)?;

            if let Some(ref ring) = ipc_ring {
                let pkt = IpcControlPacket {
                    op: IpcControlOp::HotSwapModel,
                    request_id: 77,
                    max_new_tokens: 0,
                    temperature_milli: 0,
                    tainted: false,
                    use_sensory_ring: false,
                    prompt_utf8: entry.path.clone(),
                    image_path_utf8: String::new(),
                };
                let (resp, rtt_ms) =
                    send_control_over_shared_ipc(ring, &pkt, Duration::from_secs(240))?;
                if resp.text_utf8.starts_with("ERROR:") {
                    return Err(resp.text_utf8);
                }
                println!(
                    "daehanctl models pin ok (id={}, hot_swap=ipc, rtt_ms={:.3}): {}",
                    model_id, rtt_ms, resp.text_utf8
                );
            } else if let Some(ref url) = bridge_url {
                let resp = send_bridge_hot_swap(url, &entry.path)?;
                println!("daehanctl models pin ok (id={}, hot_swap=bridge): {resp}", model_id);
            } else {
                println!(
                    "daehanctl models pin ok (id={}, path={}, registry={})",
                    model_id,
                    entry.path,
                    registry_path.display()
                );
            }
            Ok(())
        }
        "verify" => {
            let manifest = load_registry(&registry_path)?;
            let target = explicit_id.or_else(|| positional.first().cloned());
            let mut checked = 0usize;
            if let Some(id) = target {
                let entry = manifest
                    .models
                    .get(&id)
                    .ok_or_else(|| format!("model '{id}' not found in registry"))?;
                verify_registry_entry(entry)?;
                checked = 1;
            } else {
                for entry in manifest.models.values() {
                    verify_registry_entry(entry)?;
                    checked += 1;
                }
            }
            println!(
                "daehanctl models verify ok (checked={checked}, registry={})",
                registry_path.display()
            );
            Ok(())
        }
        "rm" => {
            let model_id = explicit_id
                .or_else(|| positional.first().cloned())
                .ok_or("models rm requires <MODEL_ID>")?;
            let mut manifest = load_registry(&registry_path)?;
            if manifest.models.remove(&model_id).is_none() {
                return Err(format!("model '{model_id}' not found in registry"));
            }
            if manifest.active_model_id.as_deref() == Some(model_id.as_str()) {
                manifest.active_model_id = manifest.models.keys().next().cloned();
            }
            let _ = save_registry(&registry_path, &manifest)?;
            println!(
                "daehanctl models rm ok (removed={}, remaining={})",
                model_id,
                manifest.models.len()
            );
            Ok(())
        }
        "check-header" => {
            let target = import_path
                .or_else(|| positional.first().map(PathBuf::from))
                .ok_or("models check-header requires <PATH>")?;
            let report = check_model_header(
                &target,
                context_len,
                prefill_segment_rows,
                kv_bytes_per_elem,
            )?;
            println!("{}", report.to_json_pretty());
            Ok(())
        }
        other => Err(format!(
            "unknown models subcommand '{other}' (expected list|scan|import|pin|verify|rm|check-header)"
        )),
    }
}
