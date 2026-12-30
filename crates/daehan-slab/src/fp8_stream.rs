// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Streaming OCP `F8_E4M3` block-scaled (`2D` `[R, C]` / `3D` fused MoE `[E, R, C]`) and shared
//! PLE scalar `weight_scale` dequantization helpers for [`crate::checkpoint_stream::SafetensorsDirectoryStreamer`]
//! (`0` unsafe, `0` external crates).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::{Arc, RwLock};

use daehan_core::{parse_json, SafetensorsDtype, SafetensorsTensorMeta};

/// Thread-safe decoded `F8_E4M3` companion scale tensor cache (`Arc<Vec<f32>>`).
#[derive(Debug, Default)]
pub struct Fp8ScaleCache {
    entries: RwLock<BTreeMap<String, Arc<Vec<f32>>>>,
}

impl Fp8ScaleCache {
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: RwLock::new(BTreeMap::new()),
        }
    }

    #[must_use]
    pub fn get(&self, scale_name: &str) -> Option<Arc<Vec<f32>>> {
        self.entries
            .read()
            .ok()
            .and_then(|guard| guard.get(scale_name).cloned())
    }

    pub fn insert(&self, scale_name: String, values: Arc<Vec<f32>>) {
        if let Ok(mut guard) = self.entries.write() {
            guard.insert(scale_name, values);
        }
    }
}

impl Clone for Fp8ScaleCache {
    fn clone(&self) -> Self {
        let cached = self
            .entries
            .read()
            .map(|guard| guard.clone())
            .unwrap_or_default();
        Self {
            entries: RwLock::new(cached),
        }
    }
}

/// Read optional `quantization_config.weight_block_size` (`[br, bc]`) from `config.json`
/// (supports both top-level and nested `text_config.quantization_config`).
#[must_use]
pub fn parse_optional_fp8_weight_block_size(safetensors_dir: &Path) -> Option<[usize; 2]> {
    let cfg_path = safetensors_dir.join("config.json");
    let text = fs::read_to_string(&cfg_path).ok()?;
    let root = parse_json(&text).ok()?;
    let qcfg = root
        .get("quantization_config")
        .or_else(|| root.get("text_config").and_then(|t| t.get("quantization_config")))?;
    let arr = qcfg.get("weight_block_size")?.as_array()?;
    if arr.len() != 2 {
        return None;
    }
    let br = usize::try_from(arr[0].as_u64()?).ok()?;
    let bc = usize::try_from(arr[1].as_u64()?).ok()?;
    if br == 0 || bc == 0 {
        return None;
    }
    Some([br, bc])
}

/// Resolve the `(block_rows, block_cols)` tile dimensions for an `F8_E4M3` tensor of shape
/// `[rows, cols]` paired with `weight_scale_inv` shape `[sh, sw]`:
/// 1. Explicit `config.json` `quantization_config.weight_block_size` if ceiling-compatible.
/// 2. Canonical `128x128` first so non-128-divisible dims (e.g. `4304`, `260`) preserve exact
///    `128`-aligned block boundaries instead of mis-dividing `rows.div_ceil(sh)`.
/// 3. Exact integer divisor `(rows / sh, cols / sw)` when divisible.
/// 4. Fail-closed error otherwise.
pub fn resolve_fp8_block_size(
    configured: Option<[usize; 2]>,
    name: &str,
    rows: usize,
    cols: usize,
    sh: usize,
    sw: usize,
) -> Result<(usize, usize), String> {
    if rows == 0 || cols == 0 || sh == 0 || sw == 0 {
        return Err(format!(
            "invalid zero dimension in F8_E4M3 tensor '{name}' [{rows}, {cols}] / scale [{sh}, {sw}]"
        ));
    }
    if let Some([br, bc]) = configured {
        if br > 0 && bc > 0 && rows.div_ceil(br) == sh && cols.div_ceil(bc) == sw {
            return Ok((br, bc));
        }
    }
    if rows.div_ceil(128) == sh && cols.div_ceil(128) == sw {
        return Ok((128, 128));
    }
    if rows % sh == 0 && cols % sw == 0 {
        return Ok((rows / sh, cols / sw));
    }
    Err(format!(
        "cannot infer FP8 block size for '{name}' shape [{rows}, {cols}] with scale_inv [{sh}, {sw}]"
    ))
}

/// Resolve shared PLE scalar `weight_scale` tensor name for `.shard_` or `.shards.{s}.` weights.
#[must_use]
pub fn resolve_ple_shared_scale_name(tensor_name: &str) -> Option<String> {
    tensor_name
        .split_once(".shard_")
        .or_else(|| tensor_name.split_once(".shards."))
        .map(|(parent, _)| format!("{parent}.weight_scale"))
}

/// Validate that a companion scale tensor exists and is NOT recursively `F8_E4M3`.
pub fn validate_fp8_scale_meta<'a>(
    scale_name: &str,
    meta: Option<&'a SafetensorsTensorMeta>,
) -> Result<&'a SafetensorsTensorMeta, String> {
    let smeta = meta.ok_or_else(|| format!("missing scale tensor '{scale_name}'"))?;
    if smeta.dtype == SafetensorsDtype::F8_E4M3 {
        return Err(format!(
            "scale tensor '{scale_name}' cannot itself have dtype F8_E4M3"
        ));
    }
    Ok(smeta)
}

/// Apply companion `F8_E4M3` block (`2D`/`3D`) or scalar (`weight_scale_inv` / `weight_scale` /
/// shared PLE `weight_scale`) scaling in-place to decoded FP8 subrange `dst` starting at `elem_offset`.
pub fn apply_fp8_scales_to_subrange<'a, FMeta, FRead>(
    name: &str,
    meta: &SafetensorsTensorMeta,
    elem_offset: u64,
    dst: &mut [f32],
    configured_block_size: Option<[usize; 2]>,
    lookup_meta: FMeta,
    mut read_scale_cached: FRead,
) -> Result<(), String>
where
    FMeta: Fn(&str) -> Option<&'a SafetensorsTensorMeta>,
    FRead: FnMut(&str) -> Result<Arc<Vec<f32>>, String>,
{
    let scale_inv_name = format!("{name}_scale_inv");
    if let Some(scale_meta) = lookup_meta(&scale_inv_name) {
        validate_fp8_scale_meta(&scale_inv_name, Some(scale_meta))?;
        if meta.shape.len() == 2 && scale_meta.shape.len() == 2 {
            let (rows, cols) = (meta.shape[0], meta.shape[1]);
            let (sh, sw) = (scale_meta.shape[0], scale_meta.shape[1]);
            let (block_r, block_c) =
                resolve_fp8_block_size(configured_block_size, name, rows, cols, sh, sw)?;
            let scale_grid = read_scale_cached(&scale_inv_name)?;
            let base = elem_offset as usize;
            for (k, v) in dst.iter_mut().enumerate() {
                let lin = base + k;
                let r = lin / cols;
                let c = lin % cols;
                let br = (r / block_r).min(sh - 1);
                let bc = (c / block_c).min(sw - 1);
                *v *= scale_grid[br * sw + bc];
            }
            return Ok(());
        }
        if meta.shape.len() == 3 && scale_meta.shape.len() == 3 {
            let (e_dim, rows, cols) = (meta.shape[0], meta.shape[1], meta.shape[2]);
            let (se, sh, sw) = (scale_meta.shape[0], scale_meta.shape[1], scale_meta.shape[2]);
            if e_dim == 0 || se != e_dim {
                return Err(format!(
                    "invalid 3D F8_E4M3 tensor '{name}' shape {:?} vs scale '{scale_inv_name}' shape {:?}",
                    meta.shape, scale_meta.shape
                ));
            }
            let (block_r, block_c) =
                resolve_fp8_block_size(configured_block_size, name, rows, cols, sh, sw)?;
            let scale_grid = read_scale_cached(&scale_inv_name)?;
            let mat_elems = rows * cols;
            let scale_mat_elems = sh * sw;
            let base = elem_offset as usize;
            for (k, v) in dst.iter_mut().enumerate() {
                let lin = base + k;
                let e = lin / mat_elems;
                let rem = lin % mat_elems;
                let r = rem / cols;
                let c = rem % cols;
                let br = (r / block_r).min(sh - 1);
                let bc = (c / block_c).min(sw - 1);
                *v *= scale_grid[e * scale_mat_elems + br * sw + bc];
            }
            return Ok(());
        }
        if scale_meta.numel() == Some(1) {
            let s = read_scale_cached(&scale_inv_name)?;
            let scale = s[0];
            for v in dst.iter_mut() {
                *v *= scale;
            }
            return Ok(());
        }
        return Err(format!(
            "unsupported F8_E4M3 scale_inv shape {:?} for '{name}' (shape {:?})",
            scale_meta.shape, meta.shape
        ));
    }

    let mut scalar_name = format!("{name}_scale");
    if lookup_meta(&scalar_name).is_none() {
        if let Some(shared_ple) = resolve_ple_shared_scale_name(name) {
            scalar_name = shared_ple;
        }
    }
    if let Some(smeta) = lookup_meta(&scalar_name) {
        validate_fp8_scale_meta(&scalar_name, Some(smeta))?;
        if smeta.numel() != Some(1) {
            return Err(format!(
                "expected scalar weight_scale for '{name}', got shape {:?}",
                smeta.shape
            ));
        }
        let s = read_scale_cached(&scalar_name)?;
        let scale = s[0];
        for v in dst.iter_mut() {
            *v *= scale;
        }
        return Ok(());
    }

    Err(format!(
        "F8_E4M3 tensor '{name}' missing companion '{scale_inv_name}' or scalar weight_scale"
    ))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use daehan_core::f32_to_bf16_le;

    use super::*;
    use crate::checkpoint_stream::SafetensorsDirectoryStreamer;

    fn workspace_tmp_dir(tag: &str) -> PathBuf {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../.tmp")
            .join(format!("{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create workspace .tmp test dir");
        dir
    }

    #[test]
    fn test_resolve_fp8_block_size_config_128_and_non_divisible_4304() {
        // Non-128-divisible Qwen dimension 4304 -> ceil(4304/128) = 34
        assert_eq!(
            resolve_fp8_block_size(None, "proj.weight", 4304, 260, 34, 3).unwrap(),
            (128, 128)
        );
        // Explicit config.json block size [64, 64] takes priority when compatible
        assert_eq!(
            resolve_fp8_block_size(Some([64, 64]), "w", 128, 128, 2, 2).unwrap(),
            (64, 64)
        );
        // Exact divisor fallback when non-128
        assert_eq!(
            resolve_fp8_block_size(None, "w", 32, 64, 2, 4).unwrap(),
            (16, 16)
        );
        // Incompatible dimensions fail closed (260 is not divisible by 7 and ceil(260/128)=3 != 7)
        assert!(resolve_fp8_block_size(None, "w", 260, 260, 7, 7).is_err());
    }

    #[test]
    fn test_fp8_streaming_2d_3d_ple_shards_cache_and_fail_closed() {
        let dir = workspace_tmp_dir("daehan_fp8_stream_test");

        let mut payload = Vec::<u8>::new();
        let mut entries = Vec::<String>::new();

        // 1) 2D non-128-divisible [260, 260] F8_E4M3 (all 1.0 = 0x38) + [3, 3] F32 scale_inv
        let w2d_0 = payload.len();
        payload.extend(std::iter::repeat_n(0x38u8, 260 * 260));
        let w2d_1 = payload.len();
        entries.push(format!(
            "\"non128.weight\":{{\"dtype\":\"F8_E4M3\",\"shape\":[260,260],\"data_offsets\":[{w2d_0},{w2d_1}]}}"
        ));
        let s2d_0 = payload.len();
        for s in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0] {
            payload.extend_from_slice(&s.to_le_bytes());
        }
        let s2d_1 = payload.len();
        entries.push(format!(
            "\"non128.weight_scale_inv\":{{\"dtype\":\"F32\",\"shape\":[3,3],\"data_offsets\":[{s2d_0},{s2d_1}]}}"
        ));

        // 2) 3D fused MoE [2, 128, 128] F8_E4M3 (1.0) + [2, 1, 1] scale_inv = [0.25, 3.5]
        let w3d_0 = payload.len();
        payload.extend(std::iter::repeat_n(0x38u8, 2 * 128 * 128));
        let w3d_1 = payload.len();
        entries.push(format!(
            "\"experts.gate.weight\":{{\"dtype\":\"F8_E4M3\",\"shape\":[2,128,128],\"data_offsets\":[{w3d_0},{w3d_1}]}}"
        ));
        let s3d_0 = payload.len();
        payload.extend_from_slice(&0.25f32.to_le_bytes());
        payload.extend_from_slice(&3.5f32.to_le_bytes());
        let s3d_1 = payload.len();
        entries.push(format!(
            "\"experts.gate.weight_scale_inv\":{{\"dtype\":\"F32\",\"shape\":[2,1,1],\"data_offsets\":[{s3d_0},{s3d_1}]}}"
        ));

        // 3) Shared PLE scalar weight_scale (.shard_0. and .shards.1.)
        let p0 = payload.len();
        payload.extend(std::iter::repeat_n(0x48u8, 8)); // 4.0
        let p1 = payload.len();
        entries.push(format!(
            "\"model.layers.1.ple.ngram.shard_0.weight\":{{\"dtype\":\"F8_E4M3\",\"shape\":[2,4],\"data_offsets\":[{p0},{p1}]}}"
        ));
        let p2 = payload.len();
        payload.extend(std::iter::repeat_n(0x48u8, 8)); // 4.0
        let p3 = payload.len();
        entries.push(format!(
            "\"model.layers.1.ple.ngram.shards.1.weight\":{{\"dtype\":\"F8_E4M3\",\"shape\":[2,4],\"data_offsets\":[{p2},{p3}]}}"
        ));
        let ps0 = payload.len();
        payload.extend_from_slice(&f32_to_bf16_le(0.25));
        let ps1 = payload.len();
        entries.push(format!(
            "\"model.layers.1.ple.ngram.weight_scale\":{{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[{ps0},{ps1}]}}"
        ));

        // 4) Unscaled F8_E4M3 & recursive F8_E4M3 scale -> both MUST fail closed
        let u0 = payload.len();
        payload.extend_from_slice(&[0x38u8; 4]);
        let u1 = payload.len();
        entries.push(format!(
            "\"unscaled.weight\":{{\"dtype\":\"F8_E4M3\",\"shape\":[2,2],\"data_offsets\":[{u0},{u1}]}}"
        ));
        let r0 = payload.len();
        payload.extend_from_slice(&[0x38u8; 4]);
        let r1 = payload.len();
        entries.push(format!(
            "\"recursive.weight\":{{\"dtype\":\"F8_E4M3\",\"shape\":[2,2],\"data_offsets\":[{r0},{r1}]}}"
        ));
        let rs0 = payload.len();
        payload.push(0x38u8);
        let rs1 = payload.len();
        entries.push(format!(
            "\"recursive.weight_scale_inv\":{{\"dtype\":\"F8_E4M3\",\"shape\":[1,1],\"data_offsets\":[{rs0},{rs1}]}}"
        ));

        let hdr = format!("{{{}}}", entries.join(","));
        let mut st_bytes = Vec::new();
        st_bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        st_bytes.extend_from_slice(hdr.as_bytes());
        st_bytes.extend_from_slice(&payload);
        fs::write(dir.join("model.safetensors"), &st_bytes).unwrap();
        fs::write(
            dir.join("config.json"),
            r#"{"quantization_config":{"weight_block_size":[128,128]}}"#,
        )
        .unwrap();

        let streamer = SafetensorsDirectoryStreamer::open_all(&dir).expect("open_all FP8");
        let mut row_buf = vec![0.0f32; 260];
        streamer
            .read_tensor_subrange_f32("non128.weight", 127 * 260, &mut row_buf)
            .expect("row 127");
        assert_eq!((row_buf[0], row_buf[127], row_buf[128], row_buf[255], row_buf[256]), (1.0, 1.0, 2.0, 2.0, 3.0));

        let arc_first = streamer
            .cached_scale_arc("non128.weight_scale_inv")
            .expect("scale cached");

        streamer
            .read_tensor_subrange_f32("non128.weight", 256 * 260, &mut row_buf)
            .expect("row 256");
        assert_eq!((row_buf[0], row_buf[128], row_buf[256]), (7.0, 8.0, 9.0));
        assert!(Arc::ptr_eq(
            &arc_first,
            &streamer.cached_scale_arc("non128.weight_scale_inv").unwrap()
        ));

        let mut boundary = [0.0f32; 4];
        streamer
            .read_tensor_subrange_f32("experts.gate.weight", 128 * 128 - 2, &mut boundary)
            .expect("3D MoE boundary");
        assert_eq!(boundary, [0.25, 0.25, 3.5, 3.5]);

        for ple_name in [
            "model.layers.1.ple.ngram.shard_0.weight",
            "model.layers.1.ple.ngram.shards.1.weight",
        ] {
            let mut ple_out = vec![0.0f32; 8];
            streamer.read_tensor_f32(ple_name, &mut ple_out).expect("PLE shard");
            assert!(ple_out.iter().all(|&v| (v - 1.0).abs() < 1e-6));
        }

        let mut bad_out = [0.0f32; 4];
        assert!(streamer.read_tensor_f32("unscaled.weight", &mut bad_out).is_err());
        assert!(streamer.read_tensor_f32("recursive.weight", &mut bad_out).is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
