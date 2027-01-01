// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Zero-conversion direct `.safetensors` (multi-shard `F8_E4M3` + `BF16`/`F16`/`F32`), `.gguf`,
//! and `DHHOT002` header-only mount & compatibility validator (`X05`; `0` unsafe, `0` payload reads
//! on header checks, `0` external crates).

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use daehan_contract::{
    crc32c, crc32c_update, validate_hot_weights_metadata, validate_raw_tensor_layout,
    HotTensorDtypeV3, HotWeightsHeader, LayoutMismatchError, NeuralGraphSpec, SequenceMixerKind,
    TensorLayoutTag, DAEHAN_HOT_ABI_VERSION, DAEHAN_HOT_ABI_VERSION_V3, DAEHAN_HOT_ABI_VERSION_V4,
    DAEHAN_HOT_MAGIC, HOT_TENSOR_DESCRIPTOR_SIZE, HOT_WEIGHTS_HEADER_SIZE,
};
use daehan_core::{
    decode_tensor_bytes_to_f32, parse_json, parse_safetensors_header_bytes,
    parse_safetensors_header_prefix, FamilyRegistry, JsonValue, PlannerGeometry, SafetensorsDtype,
    SafetensorsTensorMeta,
};

use crate::fp8_stream::{
    apply_fp8_scales_to_subrange, parse_optional_fp8_weight_block_size, resolve_fp8_block_size,
    resolve_ple_shared_scale_name, validate_fp8_scale_meta, Fp8ScaleCache,
};

pub use crate::direct_mount_gguf::inspect_gguf_file_header_only;
pub use crate::direct_mount_types::{
    ggml_type_to_layout_tag, safetensors_dtype_to_layout_tag, DirectHeaderCheckReport,
    DirectMountError, DirectSourceKind,
};

/// Zero-conversion direct `.safetensors` mount combining header validation with on-demand
/// streaming FP8/BF16/F16/F32 weight reads (`0` pre-conversion, `0` cyclic deps).
pub struct DirectSafetensorsMount {
    report: DirectHeaderCheckReport,
    shards: Vec<(PathBuf, u64)>,
    tensors: BTreeMap<String, (usize, SafetensorsTensorMeta)>,
    fp8_block_cfg: Option<[usize; 2]>,
    fp8_scale_cache: Fp8ScaleCache,
}

impl DirectSafetensorsMount {
    /// Validate headers & layout tags fail-closed, then open streaming zero-conversion reader.
    pub fn open(
        dir: &Path,
        context_len: usize,
        prefill_segment_rows: usize,
        kv_bytes_per_elem: usize,
    ) -> Result<Self, DirectMountError> {
        let (report, shards, tensors, fp8_block_cfg) =
            inspect_safetensors_dir_with_index(dir, context_len, prefill_segment_rows, kv_bytes_per_elem)?;
        Ok(Self {
            report,
            shards,
            tensors,
            fp8_block_cfg,
            fp8_scale_cache: Fp8ScaleCache::new(),
        })
    }

    #[must_use]
    pub fn report(&self) -> &DirectHeaderCheckReport {
        &self.report
    }

    #[must_use]
    pub fn neural_graph(&self) -> &NeuralGraphSpec {
        &self.report.neural_graph
    }

    #[must_use]
    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn read_raw_decoded_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), DirectMountError> {
        let (shard_idx, meta) = self
            .tensors
            .get(name)
            .ok_or_else(|| DirectMountError::InvalidFormat(format!("missing tensor '{name}'")))?;
        let (shard_path, data_start) = &self.shards[*shard_idx];
        let numel = meta
            .numel()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| DirectMountError::InvalidFormat(format!("tensor '{name}' numel overflow")))?;
        let byte_len = usize::try_from(meta.byte_len())
            .map_err(|_| DirectMountError::InvalidFormat(format!("tensor '{name}' byte_len overflow")))?;
        let mut f = File::open(shard_path)
            .map_err(|e| DirectMountError::Io(format!("open '{}': {e}", shard_path.display())))?;
        let abs_off = data_start
            .checked_add(meta.data_offsets.0)
            .ok_or_else(|| DirectMountError::InvalidFormat(format!("tensor '{name}' offset overflow")))?;
        f.seek(SeekFrom::Start(abs_off))
            .map_err(|e| DirectMountError::Io(format!("seek '{}': {e}", shard_path.display())))?;
        let mut raw = vec![0u8; byte_len];
        f.read_exact(&mut raw)
            .map_err(|e| DirectMountError::Io(format!("read '{name}': {e}")))?;
        let mut out = vec![0.0f32; numel];
        decode_tensor_bytes_to_f32(meta.dtype, &raw, &mut out)
            .map_err(|e| DirectMountError::InvalidFormat(e.to_string()))?;
        Ok((meta.shape.clone(), out))
    }

    pub fn read_tensor_f32_vec(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), DirectMountError> {
        let (_, meta) = self
            .tensors
            .get(name)
            .ok_or_else(|| DirectMountError::InvalidFormat(format!("missing tensor '{name}'")))?;
        let (shape, mut out) = self.read_raw_decoded_f32(name)?;
        if meta.dtype == SafetensorsDtype::F8_E4M3 {
            apply_fp8_scales_to_subrange(
                name,
                meta,
                0,
                &mut out,
                self.fp8_block_cfg,
                |sname| self.tensors.get(sname).map(|(_, m)| m),
                |sname| {
                    if let Some(cached) = self.fp8_scale_cache.get(sname) {
                        return Ok(cached);
                    }
                    let (_, vals) = self
                        .read_raw_decoded_f32(sname)
                        .map_err(|e| e.to_string())?;
                    let arc = Arc::new(vals);
                    self.fp8_scale_cache.insert(sname.to_owned(), Arc::clone(&arc));
                    Ok(arc)
                },
            )
            .map_err(DirectMountError::InvalidFormat)?;
        }
        Ok((shape, out))
    }
}

/// Auto-detect `.gguf`, `.safetensors` directory/file, or `DHHOT002` directory and perform a
/// strictly header-only inspection (`0` payload weight bytes read!).
pub fn inspect_header_only(
    path: &Path,
    context_len: usize,
    prefill_segment_rows: usize,
    kv_bytes_per_elem: usize,
) -> Result<DirectHeaderCheckReport, DirectMountError> {
    if !path.exists() {
        return Err(DirectMountError::Io(format!(
            "model path '{}' does not exist",
            path.display()
        )));
    }
    if path.is_file() {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext == "gguf" {
            return inspect_gguf_file_header_only(
                path,
                context_len,
                prefill_segment_rows,
                kv_bytes_per_elem,
            );
        }
        if ext == "safetensors" {
            let dir = path.parent().unwrap_or_else(|| Path::new("."));
            return inspect_safetensors_dir_header_only(
                dir,
                context_len,
                prefill_segment_rows,
                kv_bytes_per_elem,
            );
        }
        return Err(DirectMountError::InvalidFormat(format!(
            "unsupported file '{}' (expected .gguf, .safetensors, or model directory)",
            path.display()
        )));
    }
    if path.join("model.daehan-hot").is_file() {
        return inspect_dhhot_dir_header_only(
            path,
            context_len,
            prefill_segment_rows,
            kv_bytes_per_elem,
        );
    }
    inspect_safetensors_dir_header_only(
        path,
        context_len,
        prefill_segment_rows,
        kv_bytes_per_elem,
    )
}

fn collect_safetensors_shards(dir: &Path) -> Result<Vec<PathBuf>, DirectMountError> {
    let idx_path = dir.join("model.safetensors.index.json");
    if idx_path.is_file() {
        let raw = fs::read_to_string(&idx_path)
            .map_err(|e| DirectMountError::Io(format!("read '{}': {e}", idx_path.display())))?;
        let val = parse_json(&raw)
            .map_err(|e| DirectMountError::InvalidFormat(format!("invalid index json: {e}")))?;
        let wmap = val
            .get("weight_map")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| {
                DirectMountError::InvalidFormat("index json missing 'weight_map'".to_owned())
            })?;
        let mut unique = BTreeMap::<String, PathBuf>::new();
        for fname_val in wmap.values() {
            let fname = fname_val.as_str().ok_or_else(|| {
                DirectMountError::InvalidFormat("weight_map entry must be string".to_owned())
            })?;
            if fname.is_empty()
                || fname.contains(':')
                || fname.contains("..")
                || fname.contains('/')
                || fname.contains('\\')
            {
                return Err(DirectMountError::InvalidFormat(format!(
                    "unsafe shard path '{fname}' in index"
                )));
            }
            let mut comps = Path::new(fname).components();
            match (comps.next(), comps.next()) {
                (Some(std::path::Component::Normal(_)), None) => {}
                _ => {
                    return Err(DirectMountError::InvalidFormat(format!(
                        "unsafe shard path component '{fname}' in index"
                    )));
                }
            }
            let shard_path = dir.join(fname);
            if shard_path.exists() {
                let meta = fs::symlink_metadata(&shard_path).map_err(|e| {
                    DirectMountError::Io(format!("stat '{}': {e}", shard_path.display()))
                })?;
                if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                    return Err(DirectMountError::InvalidFormat(format!(
                        "shard '{}' must be a regular non-symlink file",
                        shard_path.display()
                    )));
                }
            }
            unique.entry(fname.to_owned()).or_insert(shard_path);
        }
        let shards: Vec<PathBuf> = unique.into_values().collect();
        if !shards.is_empty() {
            return Ok(shards);
        }
    }
    let mut shards = Vec::new();
    let rd = fs::read_dir(dir)
        .map_err(|e| DirectMountError::Io(format!("read dir '{}': {e}", dir.display())))?;
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_file()
            && p.extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
        {
            shards.push(p);
        }
    }
    shards.sort();
    if shards.is_empty() {
        return Err(DirectMountError::InvalidFormat(format!(
            "no .safetensors shards found in '{}'",
            dir.display()
        )));
    }
    Ok(shards)
}

fn validate_optional_layout_tag_metadata(
    meta_obj: Option<&JsonValue>,
    context: &str,
) -> Result<(), DirectMountError> {
    let Some(obj) = meta_obj else {
        return Ok(());
    };
    for key in ["daehan_layout_tag", "tensor_layout_tag", "layout_tag"] {
        if let Some(v) = obj.get(key) {
            if let Some(raw_u64) = v.as_u64() {
                let raw_u8 = u8::try_from(raw_u64).unwrap_or(0xFF);
                if TensorLayoutTag::from_u8(raw_u8).is_none() {
                    return Err(DirectMountError::LayoutUnsupported(
                        LayoutMismatchError::UnknownLayoutTag {
                            tensor: format!("{context}.{key}"),
                            raw_tag: raw_u8,
                        },
                    ));
                }
            } else if let Some(s) = v.as_str() {
                if let Ok(parsed_u8) = s.trim().parse::<u8>() {
                    if TensorLayoutTag::from_u8(parsed_u8).is_none() {
                        return Err(DirectMountError::LayoutUnsupported(
                            LayoutMismatchError::UnknownLayoutTag {
                                tensor: format!("{context}.{key}"),
                                raw_tag: parsed_u8,
                            },
                        ));
                    }
                } else {
                    let known = (1u8..=15u8)
                        .filter_map(TensorLayoutTag::from_u8)
                        .any(|t| t.as_str().eq_ignore_ascii_case(s.trim()));
                    if !known {
                        return Err(DirectMountError::LayoutUnsupported(
                            LayoutMismatchError::UnknownLayoutTag {
                                tensor: format!("{context}.{key}='{s}'"),
                                raw_tag: 0xFF,
                            },
                        ));
                    }
                }
            } else {
                return Err(DirectMountError::LayoutUnsupported(
                    LayoutMismatchError::UnknownLayoutTag {
                        tensor: format!("{context}.{key}"),
                        raw_tag: 0xFF,
                    },
                ));
            }
        }
    }
    Ok(())
}

type SafetensorsIndexResult = (
    DirectHeaderCheckReport,
    Vec<(PathBuf, u64)>,
    BTreeMap<String, (usize, SafetensorsTensorMeta)>,
    Option<[usize; 2]>,
);

fn inspect_safetensors_dir_with_index(
    dir: &Path,
    context_len: usize,
    prefill_segment_rows: usize,
    kv_bytes_per_elem: usize,
) -> Result<SafetensorsIndexResult, DirectMountError> {
    let cfg_path = dir.join("config.json");
    let cfg_json = fs::read_to_string(&cfg_path)
        .map_err(|e| DirectMountError::Io(format!("read '{}': {e}", cfg_path.display())))?;
    let cfg_root = parse_json(&cfg_json)
        .map_err(|e| DirectMountError::InvalidFormat(format!("invalid config.json: {e}")))?;
    validate_optional_layout_tag_metadata(Some(&cfg_root), "config.json")?;
    validate_optional_layout_tag_metadata(cfg_root.get("text_config"), "config.json.text_config")?;

    let spec = FamilyRegistry::resolve_from_hf_config_json(&cfg_json)
        .map_err(DirectMountError::UnsupportedArchitecture)?;
    let geom = PlannerGeometry::compute(&spec, context_len, prefill_segment_rows, kv_bytes_per_elem)
        .map_err(DirectMountError::InvalidFormat)?;

    let shards_paths = collect_safetensors_shards(dir)?;
    let fp8_block_cfg = parse_optional_fp8_weight_block_size(dir);

    let mut shard_entries: Vec<(PathBuf, u64)> = Vec::with_capacity(shards_paths.len());
    let mut all_tensors: BTreeMap<String, (usize, SafetensorsTensorMeta)> = BTreeMap::new();
    let mut header_bytes_read: u64 = 0;
    let mut running_crc: u32 = 0;

    for (shard_idx, shard_path) in shards_paths.iter().enumerate() {
        let mut f = File::open(shard_path)
            .map_err(|e| DirectMountError::Io(format!("open '{}': {e}", shard_path.display())))?;
        let file_len = f
            .metadata()
            .map_err(|e| DirectMountError::Io(format!("stat '{}': {e}", shard_path.display())))?
            .len();
        if file_len < 8 {
            return Err(DirectMountError::InvalidFormat(format!(
                "truncated safetensors shard '{}'",
                shard_path.display()
            )));
        }
        let mut prefix = [0u8; 8];
        f.read_exact(&mut prefix)
            .map_err(|e| DirectMountError::Io(format!("read header len: {e}")))?;
        let hdr_len = parse_safetensors_header_prefix(&prefix)
            .map_err(|e| DirectMountError::InvalidFormat(e.to_string()))?;
        let data_start = 8u64
            .checked_add(hdr_len as u64)
            .ok_or_else(|| DirectMountError::InvalidFormat("header length overflow".to_owned()))?;
        if data_start > file_len {
            return Err(DirectMountError::InvalidFormat(format!(
                "safetensors header ({data_start} B) exceeds file size ({file_len} B)"
            )));
        }
        let mut hdr_bytes = vec![0u8; hdr_len];
        f.read_exact(&mut hdr_bytes)
            .map_err(|e| DirectMountError::Io(format!("read safetensors header: {e}")))?;
        header_bytes_read = header_bytes_read.saturating_add(data_start);
        running_crc = crc32c_update(running_crc, &prefix);
        running_crc = crc32c_update(running_crc, &hdr_bytes);
        shard_entries.push((shard_path.clone(), data_start));

        if let Ok(hdr_str) = core::str::from_utf8(&hdr_bytes) {
            if let Ok(hdr_val) = parse_json(hdr_str) {
                validate_optional_layout_tag_metadata(
                    hdr_val.get("__metadata__"),
                    "safetensors.__metadata__",
                )?;
            }
        }

        let manifest = parse_safetensors_header_bytes(&hdr_bytes, file_len - data_start)
            .map_err(|e| DirectMountError::InvalidFormat(e.to_string()))?;
        for (name, meta) in manifest.tensors {
            all_tensors.insert(name, (shard_idx, meta));
        }
    }

    let mut layout_tag_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut ssm_alias_tensors = Vec::new();
    for (name, (_, meta)) in &all_tensors {
        let tag = safetensors_dtype_to_layout_tag(name, meta.dtype)?;
        *layout_tag_counts.entry(tag.as_str().to_owned()).or_insert(0) += 1;

        if name.contains("ssm_dt") || name.contains("dt_bias") || name.contains("A_log") {
            ssm_alias_tensors.push(name.clone());
        }

        if meta.dtype == SafetensorsDtype::F8_E4M3 {
            let scale_inv = format!("{name}_scale_inv");
            if let Some((_, smeta)) = all_tensors.get(&scale_inv) {
                validate_fp8_scale_meta(&scale_inv, Some(smeta))
                    .map_err(DirectMountError::InvalidFormat)?;
                if meta.shape.len() == 2 && smeta.shape.len() == 2 {
                    let (br, bc) = resolve_fp8_block_size(
                        fp8_block_cfg, name, meta.shape[0], meta.shape[1], smeta.shape[0], smeta.shape[1],
                    )
                    .map_err(DirectMountError::InvalidFormat)?;
                    if br == 0 || bc == 0 {
                        return Err(DirectMountError::InvalidFormat(format!(
                            "zero FP8 block size for '{name}'"
                        )));
                    }
                } else if meta.shape.len() == 3 && smeta.shape.len() == 3 {
                    let (br, bc) = resolve_fp8_block_size(
                        fp8_block_cfg, name, meta.shape[1], meta.shape[2], smeta.shape[1], smeta.shape[2],
                    )
                    .map_err(DirectMountError::InvalidFormat)?;
                    if br == 0 || bc == 0 {
                        return Err(DirectMountError::InvalidFormat(format!(
                            "zero FP8 block size for '{name}'"
                        )));
                    }
                }
            } else {
                let scalar_name = format!("{name}_scale");
                let shared_ple = resolve_ple_shared_scale_name(name);
                let found = all_tensors
                    .get(&scalar_name)
                    .map(|(_, m)| m)
                    .or_else(|| shared_ple.as_deref().and_then(|s| all_tensors.get(s).map(|(_, m)| m)));
                validate_fp8_scale_meta(&scalar_name, found)
                    .map_err(DirectMountError::InvalidFormat)?;
            }
        }
    }

    let per_layer_kv_heads = extract_per_layer_kv_heads(&spec);
    let report = DirectHeaderCheckReport {
        source_kind: DirectSourceKind::Safetensors,
        path: dir.to_string_lossy().into_owned(),
        family_id: spec.family_id.clone(),
        model_type: spec.model_type.clone(),
        chat_dialect: spec.chat_dialect,
        neural_graph: spec,
        planner_geometry: geom,
        context_len,
        prefill_segment_rows,
        kv_bytes_per_elem,
        shard_count: shard_entries.len(),
        tensor_count: all_tensors.len(),
        header_bytes_read,
        payload_bytes_read: 0,
        header_crc32c: running_crc,
        layout_tag_counts,
        per_layer_kv_heads,
        ssm_alias_tensors,
    };
    Ok((report, shard_entries, all_tensors, fp8_block_cfg))
}

/// Header-only audit of a multi-shard `.safetensors` directory (`0` payload bytes read!).
pub fn inspect_safetensors_dir_header_only(
    dir: &Path,
    context_len: usize,
    prefill_segment_rows: usize,
    kv_bytes_per_elem: usize,
) -> Result<DirectHeaderCheckReport, DirectMountError> {
    let (report, _, _, _) =
        inspect_safetensors_dir_with_index(dir, context_len, prefill_segment_rows, kv_bytes_per_elem)?;
    Ok(report)
}

/// Header-only audit of a `DHHOT002` model directory (`0` payload bytes read!).
pub fn inspect_dhhot_dir_header_only(
    dir: &Path,
    context_len: usize,
    prefill_segment_rows: usize,
    kv_bytes_per_elem: usize,
) -> Result<DirectHeaderCheckReport, DirectMountError> {
    let hot_path = dir.join("model.daehan-hot");
    let mut f = File::open(&hot_path)
        .map_err(|e| DirectMountError::Io(format!("open '{}': {e}", hot_path.display())))?;
    let file_len = f
        .metadata()
        .map_err(|e| DirectMountError::Io(format!("stat '{}': {e}", hot_path.display())))?
        .len();
    if file_len < HOT_WEIGHTS_HEADER_SIZE as u64 {
        return Err(DirectMountError::InvalidFormat("truncated DHHOT002 header".to_owned()));
    }
    let mut hdr_buf = [0u8; HOT_WEIGHTS_HEADER_SIZE];
    f.read_exact(&mut hdr_buf)
        .map_err(|e| DirectMountError::Io(format!("read DHHOT002 header: {e}")))?;
    let pre = HotWeightsHeader::from_le_bytes(&hdr_buf);
    if pre.magic != DAEHAN_HOT_MAGIC {
        return Err(DirectMountError::InvalidFormat("invalid DHHOT002 magic".to_owned()));
    }
    if pre.abi_version != DAEHAN_HOT_ABI_VERSION
        && pre.abi_version != DAEHAN_HOT_ABI_VERSION_V3
        && pre.abi_version != DAEHAN_HOT_ABI_VERSION_V4
    {
        return Err(DirectMountError::InvalidFormat(format!(
            "unsupported DHHOT002 abi_version {}",
            pre.abi_version
        )));
    }
    if pre.header_crc32c != pre.compute_crc32c() {
        return Err(DirectMountError::InvalidFormat(
            "DHHOT002 header CRC32C mismatch".to_owned(),
        ));
    }
    const MAX_DHHOT_DESC_TABLE_BYTES: u64 = 64 * 1024 * 1024;
    let remaining = file_len - HOT_WEIGHTS_HEADER_SIZE as u64;
    let desc_len_u64 = u64::from(pre.tensor_count)
        .checked_mul(HOT_TENSOR_DESCRIPTOR_SIZE as u64)
        .ok_or_else(|| DirectMountError::InvalidFormat("DHHOT002 desc table overflow".to_owned()))?;
    if desc_len_u64 > remaining || desc_len_u64 > MAX_DHHOT_DESC_TABLE_BYTES {
        return Err(DirectMountError::InvalidFormat(format!(
            "DHHOT002 desc table size {desc_len_u64} exceeds bounds (remaining={remaining}, cap={MAX_DHHOT_DESC_TABLE_BYTES})"
        )));
    }
    let desc_len = usize::try_from(desc_len_u64)
        .map_err(|_| DirectMountError::InvalidFormat("DHHOT002 desc table overflow".to_owned()))?;
    let mut desc_buf = vec![0u8; desc_len];
    f.read_exact(&mut desc_buf)
        .map_err(|e| DirectMountError::Io(format!("read DHHOT002 descriptors: {e}")))?;
    let (hdr, descs) = validate_hot_weights_metadata(file_len, &hdr_buf, &desc_buf)
        .map_err(|e| DirectMountError::InvalidFormat(e.to_string()))?;

    let mut layout_tag_counts = BTreeMap::<String, usize>::new();
    for d in &descs {
        let tag = match d.dtype_v3_enum() {
            Some(HotTensorDtypeV3::F32) => TensorLayoutTag::F32RowMajor,
            Some(HotTensorDtypeV3::BF16) => TensorLayoutTag::Bf16RowMajor,
            Some(HotTensorDtypeV3::F16) => TensorLayoutTag::F16RowMajor,
            Some(HotTensorDtypeV3::I8RowScale) => TensorLayoutTag::I8RowScale,
            Some(HotTensorDtypeV3::Iq4Xs) => TensorLayoutTag::Iq4Xs,
            Some(HotTensorDtypeV3::Q4K) => TensorLayoutTag::Q4K,
            None => {
                validate_raw_tensor_layout(
                    TensorLayoutTag::F32RowMajor,
                    (d.dtype & 0xFF) as u8,
                    &format!("dhhot.layer{}.role{}", d.layer_idx, d.role),
                )?;
                unreachable!()
            }
        };
        *layout_tag_counts.entry(tag.as_str().to_owned()).or_insert(0) += 1;
    }

    let cfg_path = dir.join("config.json");
    let spec = if cfg_path.is_file() {
        let raw = fs::read_to_string(&cfg_path)
            .map_err(|e| DirectMountError::Io(format!("read config.json: {e}")))?;
        FamilyRegistry::resolve_from_hf_config_json(&raw)
            .map_err(DirectMountError::UnsupportedArchitecture)?
    } else {
        NeuralGraphSpec::from_model_arch_spec(&hdr.upcast_v2_to_arch_spec())
    };
    let geom = PlannerGeometry::compute(&spec, context_len, prefill_segment_rows, kv_bytes_per_elem)
        .map_err(DirectMountError::InvalidFormat)?;

    let header_bytes_read = (HOT_WEIGHTS_HEADER_SIZE + desc_buf.len()) as u64;
    let mut crc_in = Vec::with_capacity(HOT_WEIGHTS_HEADER_SIZE + desc_buf.len().min(4096));
    crc_in.extend_from_slice(&hdr_buf);
    crc_in.extend_from_slice(&desc_buf[..desc_buf.len().min(4096)]);
    let per_layer_kv_heads = extract_per_layer_kv_heads(&spec);

    Ok(DirectHeaderCheckReport {
        source_kind: DirectSourceKind::DhHot,
        path: dir.to_string_lossy().into_owned(),
        family_id: spec.family_id.clone(),
        model_type: spec.model_type.clone(),
        chat_dialect: spec.chat_dialect,
        neural_graph: spec,
        planner_geometry: geom,
        context_len,
        prefill_segment_rows,
        kv_bytes_per_elem,
        shard_count: 1,
        tensor_count: descs.len(),
        header_bytes_read,
        payload_bytes_read: 0,
        header_crc32c: crc32c(&crc_in),
        layout_tag_counts,
        per_layer_kv_heads,
        ssm_alias_tensors: Vec::new(),
    })
}

fn extract_per_layer_kv_heads(spec: &NeuralGraphSpec) -> Vec<u16> {
    spec.layers
        .iter()
        .map(|l| match l.sequence_mixer {
            SequenceMixerKind::FullGqa { n_kv_heads, .. }
            | SequenceMixerKind::SlidingGqa { n_kv_heads, .. }
            | SequenceMixerKind::SparseIndexedGqa { n_kv_heads, .. } => n_kv_heads,
            SequenceMixerKind::MlaAbsorbedLatent { .. } => 1,
            SequenceMixerKind::GatedDeltaNet { n_k_heads, .. } => n_k_heads,
            SequenceMixerKind::KdaLinearAttn { n_heads, .. } => n_heads,
            SequenceMixerKind::Mamba2Ssm { .. } | SequenceMixerKind::ShortGatedConv { .. } => 0,
        })
        .collect()
}

#[cfg(test)]
mod redteam_tests {
    use super::*;

    #[test]
    fn test_dhhot_crafted_tensor_count_u32_max_rejected_without_oom() {
        let dir = std::env::temp_dir().join(format!(
            "daehan_redteam_dhhot_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = fs::create_dir_all(&dir);
        let mut hdr = HotWeightsHeader::from_le_bytes(&[0u8; HOT_WEIGHTS_HEADER_SIZE]);
        hdr.magic = DAEHAN_HOT_MAGIC;
        hdr.abi_version = DAEHAN_HOT_ABI_VERSION_V3;
        hdr.tensor_count = u32::MAX;
        hdr.header_crc32c = hdr.compute_crc32c();
        fs::write(dir.join("model.daehan-hot"), hdr.to_le_bytes()).unwrap();
        let res = inspect_dhhot_dir_header_only(&dir, 4096, 256, 2);
        let _ = fs::remove_dir_all(&dir);
        assert!(res.is_err(), "u32::MAX tensor_count on header-only file must fail closed");
    }

    #[test]
    fn test_safetensors_index_rejects_windows_drive_and_ads() {
        let dir = std::env::temp_dir().join(format!(
            "daehan_redteam_idx_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = fs::create_dir_all(&dir);
        for bad in ["C:evil.safetensors", "shard.safetensors:ads", "../escape.safetensors"] {
            let idx = format!("{{\"weight_map\":{{\"t\":\"{bad}\"}}}}");
            fs::write(dir.join("model.safetensors.index.json"), idx).unwrap();
            let res = collect_safetensors_shards(&dir);
            assert!(res.is_err(), "index must reject unsafe shard name '{bad}'");
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
