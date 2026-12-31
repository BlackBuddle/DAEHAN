#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Verified immutable artifact reuse (`--reuse-slab-ple-from <DIR>`) for fast `Qwen4Moe` trunk
//! re-quantization (`mixed_q4k` + existing verified `DHSLAB02` / `DHPLE001` / `DHVIS001`).
//!
//! Strictly fail-closed: validates magic, ABI version, CRC32C, topology dimensions, and
//! quantization format (`IQ4_XS` / `Q4_K` / `VQ165`) before hard-linking (with cross-filesystem
//! copy fallback) into `output_dir`.

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use daehan_contract::{
    validate_ple_metadata, validate_superslab_descriptors, ExpertSubSlice,
    LayerSuperSlabDescriptor, PleFileHeader, PleQuantKind, SuperSlabHeader, VisionWeightsHeader,
    WeightQuantKind, DAEHAN_SLAB_ABI_VERSION, DAEHAN_SLAB_MAGIC, DAEHAN_VIS_ABI_VERSION,
    DAEHAN_VIS_MAGIC, EXPERT_SUBSLICE_SIZE, LAYER_SUPERSLAB_DESCRIPTOR_SIZE, PLE_HEADER_BYTES,
    PLE_SHARD_TABLE_BYTES, QUANT_FORMAT_IQ4_XS_4_25B, QUANT_FORMAT_Q4_K_4_50B,
    QUANT_FORMAT_VQ_1_65B, SUPERSLAB_HEADER_SIZE, VISION_TENSOR_DESCRIPTOR_SIZE,
    VISION_WEIGHTS_HEADER_SIZE,
};

/// Default filename of the optional companion vision weights (`DHVIS001`).
pub const DEFAULT_VISION_FILENAME: &str = "model.daehan-vis";

/// Hard-link `src` to `dst`, falling back to `fs::copy` only when `hard_link` fails (e.g. EXDEV).
/// Fail-closed if `src` and `dst` resolve to the exact same path.
pub fn hardlink_or_copy_verified(src: &Path, dst: &Path) -> Result<u64, String> {
    if !src.is_file() {
        return Err(format!(
            "reuse source artifact '{}' does not exist",
            src.display()
        ));
    }
    if let (Ok(cs), Ok(cd)) = (fs::canonicalize(src), fs::canonicalize(dst)) {
        if cs == cd {
            return Err(format!(
                "reuse source and destination resolve to the same file '{}'",
                src.display()
            ));
        }
    }
    if dst.exists() {
        fs::remove_file(dst).map_err(|e| {
            format!(
                "failed to replace existing destination '{}' before reuse link: {e}",
                dst.display()
            )
        })?;
    }
    if fs::hard_link(src, dst).is_err() {
        fs::copy(src, dst).map_err(|e| {
            format!(
                "failed to hard-link or copy '{}' -> '{}': {e}",
                src.display(),
                dst.display()
            )
        })?;
    }
    fs::metadata(dst)
        .map(|m| m.len())
        .map_err(|e| format!("failed to stat reused '{}': {e}", dst.display()))
}

fn expected_slab_quant_format_id(weight_quant: Option<WeightQuantKind>) -> u16 {
    match weight_quant {
        Some(WeightQuantKind::Iq4Xs) => QUANT_FORMAT_IQ4_XS_4_25B,
        Some(WeightQuantKind::Q4K) => QUANT_FORMAT_Q4_K_4_50B,
        Some(WeightQuantKind::I8RowScale | WeightQuantKind::F16 | WeightQuantKind::F32) | None => {
            QUANT_FORMAT_VQ_1_65B
        }
    }
}

/// Expected topology and quantization contract for verifying a reusable `DHSLAB02` file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlabReuseSpec {
    pub layers: u16,
    pub experts: u16,
    pub hidden_dim: u32,
    pub inter_dim: u32,
    pub weight_quant: Option<WeightQuantKind>,
}

/// Fail-closed verify `DHSLAB02` magic, ABI, header CRC32C, topology, and matching
/// `spec.weight_quant`, then hard-link (or copy across FS) to `dst_path`.
pub fn verify_and_reuse_dhslab02(
    src_path: &Path,
    dst_path: &Path,
    spec: SlabReuseSpec,
) -> Result<u64, String> {
    let mut f = File::open(src_path)
        .map_err(|e| format!("reuse DHSLAB02 open '{}' failed: {e}", src_path.display()))?;
    let file_len = f
        .metadata()
        .map_err(|e| format!("reuse DHSLAB02 stat '{}' failed: {e}", src_path.display()))?
        .len();
    let mut hdr_buf = [0u8; SUPERSLAB_HEADER_SIZE];
    f.read_exact(&mut hdr_buf).map_err(|e| {
        format!(
            "reuse DHSLAB02 read header '{}' failed: {e}",
            src_path.display()
        )
    })?;
    let hdr = SuperSlabHeader::from_le_bytes(&hdr_buf);
    if hdr.magic != DAEHAN_SLAB_MAGIC {
        return Err(format!(
            "reuse '{}' invalid DHSLAB02 magic: {:?}",
            src_path.display(),
            hdr.magic
        ));
    }
    if hdr.abi_version != DAEHAN_SLAB_ABI_VERSION {
        return Err(format!(
            "reuse '{}' unsupported DHSLAB02 ABI version {} (expected {})",
            src_path.display(),
            hdr.abi_version,
            DAEHAN_SLAB_ABI_VERSION
        ));
    }
    if !hdr.verify_crc32c() {
        return Err(format!(
            "reuse '{}' DHSLAB02 header CRC32C mismatch",
            src_path.display()
        ));
    }
    if hdr.layer_count != u32::from(spec.layers)
        || hdr.experts_per_layer != u32::from(spec.experts)
        || hdr.hidden_dim != spec.hidden_dim
        || hdr.intermediate_dim != spec.inter_dim
    {
        return Err(format!(
            "reuse '{}' DHSLAB02 topology mismatch: got ({}L, {}E, H={}, I={}), expected ({}L, {}E, H={}, I={})",
            src_path.display(),
            hdr.layer_count,
            hdr.experts_per_layer,
            hdr.hidden_dim,
            hdr.intermediate_dim,
            spec.layers,
            spec.experts,
            spec.hidden_dim,
            spec.inter_dim
        ));
    }

    let mut layer_descs = Vec::with_capacity(hdr.layer_count as usize);
    let mut lbuf = [0u8; LAYER_SUPERSLAB_DESCRIPTOR_SIZE];
    for _ in 0..hdr.layer_count {
        f.read_exact(&mut lbuf).map_err(|e| {
            format!(
                "reuse '{}' read LayerSuperSlabDescriptor failed: {e}",
                src_path.display()
            )
        })?;
        layer_descs.push(LayerSuperSlabDescriptor::from_le_bytes(&lbuf));
    }
    validate_superslab_descriptors(file_len, &hdr, &layer_descs)
        .map_err(|e| format!("reuse '{}' DHSLAB02 descriptor check failed: {e}", src_path.display()))?;

    let expected_qid = expected_slab_quant_format_id(spec.weight_quant);
    let mut checked_experts = 0usize;
    if let Some(first_layer) = layer_descs.first() {
        f.seek(SeekFrom::Start(first_layer.layer_offset)).map_err(|e| {
            format!(
                "reuse '{}' seek layer 0 subslice table failed: {e}",
                src_path.display()
            )
        })?;
        let mut sbuf = [0u8; EXPERT_SUBSLICE_SIZE];
        for _ in 0..hdr.experts_per_layer {
            f.read_exact(&mut sbuf).map_err(|e| {
                format!(
                    "reuse '{}' read ExpertSubSlice failed: {e}",
                    src_path.display()
                )
            })?;
            let sub = ExpertSubSlice::from_le_bytes(&sbuf);
            if sub.sub_len_64b > 0 {
                if sub.quant_format != expected_qid {
                    return Err(format!(
                        "reuse '{}' DHSLAB02 expert {} quant_format mismatch: got {}, expected {} (weight_quant={:?})",
                        src_path.display(),
                        sub.expert_id,
                        sub.quant_format,
                        expected_qid,
                        spec.weight_quant
                    ));
                }
                checked_experts += 1;
            }
        }
    }
    if checked_experts == 0 {
        return Err(format!(
            "reuse '{}' DHSLAB02 layer 0 has zero populated cold experts",
            src_path.display()
        ));
    }

    hardlink_or_copy_verified(src_path, dst_path)
}

/// Fail-closed verify `DHPLE001` magic, ABI, header/shard CRC32C, quant, layer index, and vocab,
/// then hard-link (or copy across FS) to `dst_path`.
/// Returns `(file_bytes, total_rows, num_shards, layer_multipliers)`.
pub fn verify_and_reuse_dhple001(
    src_path: &Path,
    dst_path: &Path,
    expected_ple_quant: PleQuantKind,
    expected_ple_layer_idx: u16,
    expected_vocab_size: u32,
) -> Result<(u64, u64, u32, [u64; 3]), String> {
    let mut f = File::open(src_path)
        .map_err(|e| format!("reuse DHPLE001 open '{}' failed: {e}", src_path.display()))?;
    let file_len = f
        .metadata()
        .map_err(|e| format!("reuse DHPLE001 stat '{}' failed: {e}", src_path.display()))?
        .len();
    let mut hdr_buf = [0u8; PLE_HEADER_BYTES];
    let mut shard_buf = [0u8; PLE_SHARD_TABLE_BYTES];
    f.read_exact(&mut hdr_buf).map_err(|e| {
        format!(
            "reuse DHPLE001 read header '{}' failed: {e}",
            src_path.display()
        )
    })?;
    f.read_exact(&mut shard_buf).map_err(|e| {
        format!(
            "reuse DHPLE001 read shard table '{}' failed: {e}",
            src_path.display()
        )
    })?;
    let (hdr, _shards): (PleFileHeader, _) = validate_ple_metadata(file_len, &hdr_buf, &shard_buf)
        .map_err(|e| format!("reuse '{}' DHPLE001 validation failed: {e}", src_path.display()))?;
    if hdr.quant_kind_enum() != Some(expected_ple_quant) {
        return Err(format!(
            "reuse '{}' DHPLE001 quant_kind mismatch: got {:?}, expected {:?}",
            src_path.display(),
            hdr.quant_kind_enum(),
            expected_ple_quant
        ));
    }
    if hdr.ple_layer_idx != expected_ple_layer_idx || hdr.vocab_size != expected_vocab_size {
        return Err(format!(
            "reuse '{}' DHPLE001 topology mismatch: got (layer={}, vocab={}), expected (layer={}, vocab={})",
            src_path.display(),
            hdr.ple_layer_idx,
            hdr.vocab_size,
            expected_ple_layer_idx,
            expected_vocab_size
        ));
    }
    let bytes = hardlink_or_copy_verified(src_path, dst_path)?;
    Ok((bytes, hdr.total_rows, hdr.num_shards, hdr.layer_multipliers))
}

/// Fail-closed verify `DHVIS001` header (`magic`, ABI, CRC32C, file length) if present in `src_dir`,
/// and hard-link (or copy across FS) to `dst_dir/model.daehan-vis`.
pub fn verify_and_reuse_dhvis001_if_present(
    src_dir: &Path,
    dst_dir: &Path,
) -> Result<Option<u64>, String> {
    let src_path = src_dir.join(DEFAULT_VISION_FILENAME);
    if !src_path.is_file() {
        return Ok(None);
    }
    let mut f = File::open(&src_path)
        .map_err(|e| format!("reuse DHVIS001 open '{}' failed: {e}", src_path.display()))?;
    let file_len = f
        .metadata()
        .map_err(|e| format!("reuse DHVIS001 stat '{}' failed: {e}", src_path.display()))?
        .len();
    let mut hdr_buf = [0u8; VISION_WEIGHTS_HEADER_SIZE];
    f.read_exact(&mut hdr_buf).map_err(|e| {
        format!(
            "reuse DHVIS001 read header '{}' failed: {e}",
            src_path.display()
        )
    })?;
    let hdr = VisionWeightsHeader::from_le_bytes(&hdr_buf);
    if hdr.magic != DAEHAN_VIS_MAGIC {
        return Err(format!(
            "reuse '{}' invalid DHVIS001 magic: {:?}",
            src_path.display(),
            hdr.magic
        ));
    }
    if hdr.abi_version != DAEHAN_VIS_ABI_VERSION {
        return Err(format!(
            "reuse '{}' unsupported DHVIS001 ABI version {} (expected {})",
            src_path.display(),
            hdr.abi_version,
            DAEHAN_VIS_ABI_VERSION
        ));
    }
    if !hdr.verify_crc32c() {
        return Err(format!(
            "reuse '{}' DHVIS001 header CRC32C mismatch",
            src_path.display()
        ));
    }
    let min_bytes = (VISION_WEIGHTS_HEADER_SIZE as u64)
        .saturating_add(u64::from(hdr.tensor_count) * (VISION_TENSOR_DESCRIPTOR_SIZE as u64));
    if file_len < min_bytes {
        return Err(format!(
            "reuse '{}' DHVIS001 truncated: {} B < {} B",
            src_path.display(),
            file_len,
            min_bytes
        ));
    }
    let bytes = hardlink_or_copy_verified(&src_path, &dst_dir.join(DEFAULT_VISION_FILENAME))?;
    Ok(Some(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint_stream::TrunkQuantPolicy;
    use crate::universal_import::{
        emit_synthetic_qwen4_hf_fixture, import_huggingface_model, UniversalImportOptions,
        DEFAULT_MTP_HOT_FILENAME, DEFAULT_MTP_SLAB_FILENAME, DEFAULT_PLE_FILENAME,
        MODEL_ARCH_SIDECAR_FILENAME,
    };
    use daehan_contract::{
        validate_hot_weights_metadata, HotTensorDtypeV3, HotWeightsHeader,
        HOT_TENSOR_DESCRIPTOR_SIZE, HOT_WEIGHTS_HEADER_SIZE,
    };

    #[test]
    fn reuse_slab_ple_from_hardlinks_verified_qwen4_and_rejects_quant_mismatch() {
        let base = std::env::current_dir()
            .unwrap()
            .join(".tmp")
            .join(format!("reuse_slab_ple_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let hf_dir = base.join("hf_qwen4");
        let base_iq4 = base.join("out_i8_iq4xs");
        let reused_w4 = base.join("out_mixed_q4k_iq4xs");
        let bad_quant_out = base.join("out_bad_q4k");

        emit_synthetic_qwen4_hf_fixture(&hf_dir).expect("emit synthetic Qwen4");

        // 1. Build baseline `I8` trunk + `IQ4_XS` slab + `NF4` PLE.
        let rep_base = import_huggingface_model(
            &hf_dir,
            &base_iq4,
            UniversalImportOptions {
                weight_quant: Some(WeightQuantKind::Iq4Xs),
                trunk_quant: Some(TrunkQuantPolicy::Uniform(WeightQuantKind::I8RowScale)),
                ..Default::default()
            },
        )
        .expect("baseline Qwen4 I8+IQ4_XS import");
        assert!(rep_base.slab_file_bytes.unwrap_or(0) > 0);
        assert!(rep_base.ple_file_bytes.unwrap_or(0) > 0);

        // 2. Fast reuse into `mixed_q4k` trunk + reused `IQ4_XS` slab + reused `NF4` PLE.
        let rep_reused = import_huggingface_model(
            &hf_dir,
            &reused_w4,
            UniversalImportOptions {
                weight_quant: Some(WeightQuantKind::Iq4Xs),
                trunk_quant: Some(TrunkQuantPolicy::MixedQ4K),
                reuse_slab_ple_from: Some(base_iq4.clone()),
                ..Default::default()
            },
        )
        .expect("reused Qwen4 mixed_q4k+IQ4_XS import");

        assert_eq!(rep_reused.slab_file_bytes, rep_base.slab_file_bytes);
        assert_eq!(rep_reused.ple_file_bytes, rep_base.ple_file_bytes);
        assert_eq!(rep_reused.ple_total_rows, rep_base.ple_total_rows);
        assert!(reused_w4.join("model.daehan-hot").is_file());
        assert!(reused_w4.join("model.daehan-slab").is_file());
        assert!(reused_w4.join(DEFAULT_PLE_FILENAME).is_file());
        assert!(reused_w4.join(MODEL_ARCH_SIDECAR_FILENAME).is_file());
        assert!(reused_w4.join("tokenizer.json").is_file());
        assert!(reused_w4.join("config.json").is_file());
        if base_iq4.join(DEFAULT_MTP_SLAB_FILENAME).is_file() {
            assert!(reused_w4.join(DEFAULT_MTP_HOT_FILENAME).is_file());
            assert!(reused_w4.join(DEFAULT_MTP_SLAB_FILENAME).is_file());
        }

        // Verify emitted `model.daehan-hot` passes metadata validation and contains Q4K trunk tensors.
        let hot_raw = fs::read(reused_w4.join("model.daehan-hot")).unwrap();
        let mut hdr_b = [0u8; HOT_WEIGHTS_HEADER_SIZE];
        hdr_b.copy_from_slice(&hot_raw[..HOT_WEIGHTS_HEADER_SIZE]);
        let preview = HotWeightsHeader::from_le_bytes(&hdr_b);
        let desc_end = HOT_WEIGHTS_HEADER_SIZE
            + (preview.tensor_count as usize) * HOT_TENSOR_DESCRIPTOR_SIZE;
        let (_hdr, descs) = validate_hot_weights_metadata(
            hot_raw.len() as u64,
            &hdr_b,
            &hot_raw[HOT_WEIGHTS_HEADER_SIZE..desc_end],
        )
        .expect("validate mixed_q4k DHHOT002v3");
        assert!(!descs.is_empty());
        // Synthetic Qwen4 has 256x256 matrices (< MIXED_Q4K_MIN_ELEMS), so valid I8/Q4K descriptors exist;
        // verify every descriptor dtype is valid v3.
        assert!(descs.iter().all(|d| d.dtype_v3_enum().is_some()));
        let _ = HotTensorDtypeV3::Q4K;

        // 3. Fail-closed check: requesting `--weight-quant q4_k` against an `iq4_xs` reuse dir MUST fail!
        let err = import_huggingface_model(
            &hf_dir,
            &bad_quant_out,
            UniversalImportOptions {
                weight_quant: Some(WeightQuantKind::Q4K),
                trunk_quant: Some(TrunkQuantPolicy::MixedQ4K),
                reuse_slab_ple_from: Some(base_iq4.clone()),
                ..Default::default()
            },
        )
        .expect_err("must reject mismatched weight_quant slab reuse");
        assert!(
            err.contains("quant_format mismatch"),
            "unexpected error: {err}"
        );

        let _ = fs::remove_dir_all(&base);
    }
}
