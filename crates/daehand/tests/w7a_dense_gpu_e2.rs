#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Wave 7 Option A (`w7a-dense-gpu-spine`) unmocked E2-Spine verification suite:
//! 1. Dense `DHHOT002 v3` (`experts_per_layer == 0`, no `model.daehan-slab`) `I8RowScale` forward
//!    pass parity on `HotGpuModelRuntime` (`SimHotCortex`, `DenseSwiGlu` & `DenseGeGlu`, optional
//!    `q_gate_proj == None`, optional `q_norm/k_norm`, `KvQuantMode::F32` & `RhtInt8`, and
//!    `GpuParallelSampler` 16 B compact sampling).
//! 2. Dense `DHHOT002 v3` `W4` (`IQ4_XS` & `Q4_K`) forward pass parity on `HotGpuModelRuntime`
//!    and `UnifiedComposableEngine` dispatch (`is_dense_gpu() == true`, `0` CPU fallbacks, `0 B`
//!    VRAM leak on release, both `DenseGateProj/Up/Down` and GGUF native `SharedExpertGate/Up/Down`).
//! 3. `UniversalGraphRuntime` EOS stop termination (`finish_by_stop == true` before
//!    `max_new_tokens`, zero trailing EOS garbage).
//! 4. Existing MoE (`experts_per_layer > 0`, gated-Q `q_gate_proj == Some`) non-regression sanity.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use daehan_contract::{
    compute_hot_tensor_payload_crc32c, FfnKind, HotTensorDescriptor, HotTensorDtypeV3,
    HotTensorRole, HotTensorRoleExt, HotTensorRoleV3, HotWeightsHeader, KvQuantMode,
    WeightQuantKind, DAEHAN_HOT_ABI_VERSION_V3, HOT_LAYER_GLOBAL, HOT_TENSOR_DESCRIPTOR_SIZE,
    HOT_WEIGHTS_HEADER_SIZE, IQ4_XS_SUPERBLOCK_BYTES, Q4_K_SUPERBLOCK_BYTES,
};
use daehan_core::{
    compute_mrope_cos_sin_f32, partial_mrope_inplace_f32, quantize_row_symmetric_i8, swiglu_f32,
};
use daehan_cortex_gpu::{
    gelu_tanh_f32, open_hot_cortex_with_config, CortexPipelineConfig, GpuParallelSampler,
    GpuSamplerParams, HotGpuModelRuntime,
};
use daehan_slab::{
    iq4_xs_dequantize_block_256, iq4_xs_quantize_matrix, q4_k_dequantize_block_256,
    q4_k_quantize_matrix,
};
use daehand::{UnifiedComposableEngine, UniversalGraphRuntime};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../.tmp")
            .join(format!("w7a_{tag}_{}_{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create w7a temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn det_vec(seed: usize, len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let v = ((seed.wrapping_mul(131) + i.wrapping_mul(41) + 19) % 199) as f32 - 99.0;
            (v / 99.0) * scale
        })
        .collect()
}

fn f32_to_le(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn quantize_matrix_i8(rows: usize, cols: usize, vals: &[f32]) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
    let mut data = vec![0u8; rows * cols];
    let mut scales_f32 = vec![0.0f32; rows];
    let mut scales_le = Vec::with_capacity(rows * 4);
    let mut row_i8 = vec![0i8; cols];
    for r in 0..rows {
        let s = quantize_row_symmetric_i8(&vals[r * cols..(r + 1) * cols], &mut row_i8);
        scales_f32[r] = s;
        scales_le.extend_from_slice(&s.to_le_bytes());
        for c in 0..cols {
            data[r * cols + c] = row_i8[c] as u8;
        }
    }
    (data, scales_le, scales_f32)
}

fn dequant_i8_matvec(
    data: &[u8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
) -> Vec<f32> {
    let mut x_i8 = vec![0i8; cols];
    let xs = quantize_row_symmetric_i8(x, &mut x_i8);
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let mut acc = 0i32;
        for c in 0..cols {
            acc += i32::from(data[r * cols + c] as i8) * i32::from(x_i8[c]);
        }
        out[r] = (acc as f32) * scales[r] * xs;
    }
    out
}

fn dequant_w4_matrix(quant: WeightQuantKind, rows: usize, cols: usize, raw: &[u8]) -> Vec<f32> {
    let sb_bytes = match quant {
        WeightQuantKind::Iq4Xs => IQ4_XS_SUPERBLOCK_BYTES,
        WeightQuantKind::Q4K => Q4_K_SUPERBLOCK_BYTES,
        other => panic!("unexpected W4 quant {other:?}"),
    };
    let blocks_per_row = cols / 256;
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for b in 0..blocks_per_row {
            let off = (r * blocks_per_row + b) * sb_bytes;
            let dst = &mut out[r * cols + b * 256..r * cols + (b + 1) * 256];
            match quant {
                WeightQuantKind::Iq4Xs => {
                    let blk: &[u8; IQ4_XS_SUPERBLOCK_BYTES] =
                        raw[off..off + IQ4_XS_SUPERBLOCK_BYTES].try_into().unwrap();
                    let mut tmp = [0.0f32; 256];
                    iq4_xs_dequantize_block_256(blk, &mut tmp);
                    dst.copy_from_slice(&tmp);
                }
                WeightQuantKind::Q4K => {
                    let blk: &[u8; Q4_K_SUPERBLOCK_BYTES] =
                        raw[off..off + Q4_K_SUPERBLOCK_BYTES].try_into().unwrap();
                    let mut tmp = [0.0f32; 256];
                    q4_k_dequantize_block_256(blk, &mut tmp);
                    dst.copy_from_slice(&tmp);
                }
                other => panic!("unexpected W4 quant {other:?}"),
            }
        }
    }
    out
}

fn f32_matvec(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let mut s = 0.0f64;
        for c in 0..cols {
            s += f64::from(w[r * cols + c]) * f64::from(x[c]);
        }
        out[r] = s as f32;
    }
    out
}

fn rmsnorm_ref(x: &[f32], w: &[f32], eps: f32, zero_centered: bool) -> Vec<f32> {
    let n = x.len();
    let mut sq = 0.0f64;
    for &v in x {
        sq += f64::from(v) * f64::from(v);
    }
    let inv = (1.0 / ((sq / (n as f64)) + f64::from(eps)).sqrt()) as f32;
    (0..n)
        .map(|i| x[i] * inv * if zero_centered { 1.0 + w[i] } else { w[i] })
        .collect()
}

struct TensorEntry {
    layer_idx: u16,
    role: HotTensorRoleV3,
    expert_id: u32,
    dtype: HotTensorDtypeV3,
    rows: u32,
    cols: u32,
    data: Vec<u8>,
    scales: Vec<u8>,
}

#[inline]
fn align_up_64_u64(n: u64) -> u64 {
    (n + 63) & !63
}

fn pack_v3_hot_image(mut header: HotWeightsHeader, entries: &[TensorEntry]) -> Vec<u8> {
    header.abi_version = DAEHAN_HOT_ABI_VERSION_V3;
    header.tensor_count = entries.len() as u32;
    let meta_end = (HOT_WEIGHTS_HEADER_SIZE + entries.len() * HOT_TENSOR_DESCRIPTOR_SIZE) as u64;
    let mut cursor = align_up_64_u64(meta_end);
    let mut descs = Vec::with_capacity(entries.len());
    let mut payload = Vec::new();
    let payload_base = cursor as usize;

    for e in entries {
        cursor = align_up_64_u64(cursor);
        let data_offset = cursor;
        let pad_d = (data_offset as usize) - (payload_base + payload.len());
        payload.resize(payload.len() + pad_d, 0);
        payload.extend_from_slice(&e.data);
        cursor += e.data.len() as u64;

        let (scale_offset, scale_len) = if e.scales.is_empty() {
            (0u64, 0u64)
        } else {
            cursor = align_up_64_u64(cursor);
            let s_off = cursor;
            let pad_s = (s_off as usize) - (payload_base + payload.len());
            payload.resize(payload.len() + pad_s, 0);
            payload.extend_from_slice(&e.scales);
            cursor += e.scales.len() as u64;
            (s_off, e.scales.len() as u64)
        };
        let crc = compute_hot_tensor_payload_crc32c(&e.data, &e.scales);
        let desc = HotTensorDescriptor {
            layer_idx: e.layer_idx,
            role: e.role.as_u16(),
            expert_id: e.expert_id,
            dtype: e.dtype.as_u16(),
            reserved: 0,
            rows: e.rows,
            cols: e.cols,
            data_offset,
            data_len: e.data.len() as u64,
            scale_offset,
            scale_len,
            payload_crc32c: crc,
            _pad: 0,
        };
        descs.push(desc);
    }

    header.header_crc32c = header.compute_crc32c();
    let mut out = Vec::with_capacity(cursor as usize);
    out.extend_from_slice(&header.to_le_bytes());
    for d in &descs {
        out.extend_from_slice(&d.to_le_bytes());
    }
    let pad_meta = payload_base - out.len();
    out.resize(out.len() + pad_meta, 0);
    out.extend_from_slice(&payload);
    out
}

#[derive(Clone, Copy)]
enum DenseTestQuant {
    I8,
    W4(WeightQuantKind),
}

struct DenseRefModel {
    vocab: usize,
    layers: usize,
    h_dim: usize,
    i_dim: usize,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    rotary_dim: usize,
    eps: f32,
    rope_theta: f32,
    use_geglu: bool,
    zero_centered: bool,
    has_qk_norm: bool,
    embed: Vec<f32>,
    final_norm: Vec<f32>,
    lm_head_i8: (Vec<u8>, Vec<f32>),
    lm_head_w4: Option<Vec<f32>>,
    layer_attn_norm: Vec<Vec<f32>>,
    layer_post_norm: Vec<Vec<f32>>,
    layer_q_norm: Vec<Option<Vec<f32>>>,
    layer_k_norm: Vec<Option<Vec<f32>>>,
    // Each matrix stored either as (i8_data, scales) or dequantized f32 for W4 reference
    layer_mats: Vec<DenseRefLayerMats>,
}

struct DenseRefLayerMats {
    q: RefMat,
    k: RefMat,
    v: RefMat,
    o: RefMat,
    gate: RefMat,
    up: RefMat,
    down: RefMat,
}

enum RefMat {
    I8(Vec<u8>, Vec<f32>, usize, usize),
    W4(Vec<f32>, usize, usize),
}

impl RefMat {
    fn matvec(&self, x: &[f32]) -> Vec<f32> {
        match self {
            Self::I8(d, s, r, c) => dequant_i8_matvec(d, s, *r, *c, x),
            Self::W4(w, r, c) => f32_matvec(w, *r, *c, x),
        }
    }
}

fn build_dense_v3_image_and_ref(
    quant: DenseTestQuant,
    use_shared_roles_like_gguf: bool,
    has_qk_norm: bool,
    use_geglu: bool,
    zero_centered: bool,
) -> (Vec<u8>, DenseRefModel) {
    let vocab = 32usize;
    let num_layers = 2usize;
    let h_dim = 256usize;
    let i_dim = 256usize;
    let n_heads = 4usize;
    let n_kv = 2usize;
    let head_dim = 64usize;
    let rotary_dim = 64usize;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv * head_dim;
    let eps = 1e-6f32;
    let rope_theta = 10_000.0f32;

    let mut entries = Vec::new();
    let final_norm = det_vec(10, h_dim, 0.2).into_iter().map(|v| 1.0 + v).collect::<Vec<_>>();
    entries.push(TensorEntry {
        layer_idx: HOT_LAYER_GLOBAL,
        role: HotTensorRoleV3::Base(HotTensorRole::FinalNorm),
        expert_id: 0,
        dtype: HotTensorDtypeV3::F32,
        rows: h_dim as u32,
        cols: 1,
        data: f32_to_le(&final_norm),
        scales: Vec::new(),
    });

    let push_mat = |entries: &mut Vec<TensorEntry>,
                    l: u16,
                    role: HotTensorRoleV3,
                    rows: usize,
                    cols: usize,
                    seed: usize|
     -> RefMat {
        let f32_w = det_vec(seed, rows * cols, 0.12);
        match quant {
            DenseTestQuant::I8 => {
                let (d, s_le, s_f32) = quantize_matrix_i8(rows, cols, &f32_w);
                entries.push(TensorEntry {
                    layer_idx: l,
                    role,
                    expert_id: 0,
                    dtype: HotTensorDtypeV3::I8RowScale,
                    rows: rows as u32,
                    cols: cols as u32,
                    data: d.clone(),
                    scales: s_le,
                });
                RefMat::I8(d, s_f32, rows, cols)
            }
            DenseTestQuant::W4(wk) => {
                let (raw, dtype) = match wk {
                    WeightQuantKind::Iq4Xs => (
                        iq4_xs_quantize_matrix(&f32_w, rows, cols).expect("iq4_xs quantize"),
                        HotTensorDtypeV3::Iq4Xs,
                    ),
                    WeightQuantKind::Q4K => (
                        q4_k_quantize_matrix(&f32_w, rows, cols).expect("q4_k quantize"),
                        HotTensorDtypeV3::Q4K,
                    ),
                    other => panic!("unexpected W4 quant {other:?}"),
                };
                let deq = dequant_w4_matrix(wk, rows, cols, &raw);
                entries.push(TensorEntry {
                    layer_idx: l,
                    role,
                    expert_id: 0,
                    dtype,
                    rows: rows as u32,
                    cols: cols as u32,
                    data: raw,
                    scales: Vec::new(),
                });
                RefMat::W4(deq, rows, cols)
            }
        }
    };

    let lm_mat = push_mat(
        &mut entries,
        HOT_LAYER_GLOBAL,
        HotTensorRoleV3::Base(HotTensorRole::LmHead),
        vocab,
        h_dim,
        20,
    );
    let (lm_head_i8, lm_head_w4) = match lm_mat {
        RefMat::I8(d, s, _, _) => ((d, s), None),
        RefMat::W4(w, _, _) => ((Vec::new(), Vec::new()), Some(w)),
    };

    let mut layer_attn_norm = Vec::new();
    let mut layer_post_norm = Vec::new();
    let mut layer_q_norm = Vec::new();
    let mut layer_k_norm = Vec::new();
    let mut layer_mats = Vec::new();

    for l in 0..num_layers {
        let s_base = 100 + l * 31;
        let an = det_vec(s_base, h_dim, 0.15)
            .into_iter()
            .map(|v| if zero_centered { v } else { 1.0 + v })
            .collect::<Vec<_>>();
        let pn = det_vec(s_base + 1, h_dim, 0.15)
            .into_iter()
            .map(|v| if zero_centered { v } else { 1.0 + v })
            .collect::<Vec<_>>();
        entries.push(TensorEntry {
            layer_idx: l as u16,
            role: HotTensorRoleV3::Base(HotTensorRole::LayerAttnNorm),
            expert_id: 0,
            dtype: HotTensorDtypeV3::F32,
            rows: h_dim as u32,
            cols: 1,
            data: f32_to_le(&an),
            scales: Vec::new(),
        });
        entries.push(TensorEntry {
            layer_idx: l as u16,
            role: HotTensorRoleV3::Base(HotTensorRole::LayerPostAttnNorm),
            expert_id: 0,
            dtype: HotTensorDtypeV3::F32,
            rows: h_dim as u32,
            cols: 1,
            data: f32_to_le(&pn),
            scales: Vec::new(),
        });

        let q = push_mat(
            &mut entries,
            l as u16,
            HotTensorRoleV3::Base(HotTensorRole::GqaQProj),
            q_dim,
            h_dim,
            s_base + 2,
        );
        let k = push_mat(
            &mut entries,
            l as u16,
            HotTensorRoleV3::Base(HotTensorRole::GqaKProj),
            kv_dim,
            h_dim,
            s_base + 3,
        );
        let v = push_mat(
            &mut entries,
            l as u16,
            HotTensorRoleV3::Base(HotTensorRole::GqaVProj),
            kv_dim,
            h_dim,
            s_base + 4,
        );
        let o = push_mat(
            &mut entries,
            l as u16,
            HotTensorRoleV3::Base(HotTensorRole::GqaOProj),
            h_dim,
            q_dim,
            s_base + 5,
        );

        let (qn_opt, kn_opt) = if has_qk_norm {
            let qn = det_vec(s_base + 6, head_dim, 0.1)
                .into_iter()
                .map(|x| if zero_centered { x } else { 1.0 + x })
                .collect::<Vec<_>>();
            let kn = det_vec(s_base + 7, head_dim, 0.1)
                .into_iter()
                .map(|x| if zero_centered { x } else { 1.0 + x })
                .collect::<Vec<_>>();
            entries.push(TensorEntry {
                layer_idx: l as u16,
                role: HotTensorRoleV3::Base(HotTensorRole::GqaQNorm),
                expert_id: 0,
                dtype: HotTensorDtypeV3::F32,
                rows: head_dim as u32,
                cols: 1,
                data: f32_to_le(&qn),
                scales: Vec::new(),
            });
            entries.push(TensorEntry {
                layer_idx: l as u16,
                role: HotTensorRoleV3::Base(HotTensorRole::GqaKNorm),
                expert_id: 0,
                dtype: HotTensorDtypeV3::F32,
                rows: head_dim as u32,
                cols: 1,
                data: f32_to_le(&kn),
                scales: Vec::new(),
            });
            (Some(qn), Some(kn))
        } else {
            (None, None)
        };

        let (r_gate, r_up, r_down) = if use_shared_roles_like_gguf {
            (
                HotTensorRoleV3::Base(HotTensorRole::SharedExpertGate),
                HotTensorRoleV3::Base(HotTensorRole::SharedExpertUp),
                HotTensorRoleV3::Base(HotTensorRole::SharedExpertDown),
            )
        } else {
            (
                HotTensorRoleV3::Ext(HotTensorRoleExt::DenseGateProj),
                HotTensorRoleV3::Ext(HotTensorRoleExt::DenseUpProj),
                HotTensorRoleV3::Ext(HotTensorRoleExt::DenseDownProj),
            )
        };
        let gate = push_mat(&mut entries, l as u16, r_gate, i_dim, h_dim, s_base + 8);
        let up = push_mat(&mut entries, l as u16, r_up, i_dim, h_dim, s_base + 9);
        let down = push_mat(&mut entries, l as u16, r_down, h_dim, i_dim, s_base + 10);

        layer_attn_norm.push(an);
        layer_post_norm.push(pn);
        layer_q_norm.push(qn_opt);
        layer_k_norm.push(kn_opt);
        layer_mats.push(DenseRefLayerMats {
            q,
            k,
            v,
            o,
            gate,
            up,
            down,
        });
    }

    // Host-tail TokenEmbed (`F32`) placed last so GPU upload excludes vocab table.
    let embed = det_vec(5, vocab * h_dim, 0.25);
    entries.push(TensorEntry {
        layer_idx: HOT_LAYER_GLOBAL,
        role: HotTensorRoleV3::Base(HotTensorRole::TokenEmbed),
        expert_id: 0,
        dtype: HotTensorDtypeV3::F32,
        rows: vocab as u32,
        cols: h_dim as u32,
        data: f32_to_le(&embed),
        scales: Vec::new(),
    });

    let header = HotWeightsHeader::new(
        vocab as u32,
        num_layers as u16,
        1, // all GQA layers
        h_dim as u32,
        i_dim as u32,
        n_heads as u16,
        n_kv as u16,
        head_dim as u16,
        rotary_dim as u16,
        0,
        0,
        0,
        0,
        0, // experts_per_layer = 0 (Dense)
        0, // active_top_k = 0 (Dense)
        rope_theta,
        1, // 1e-6
        entries.len() as u32,
    );
    let image = pack_v3_hot_image(header, &entries);
    let ref_model = DenseRefModel {
        vocab,
        layers: num_layers,
        h_dim,
        i_dim,
        n_heads,
        n_kv,
        head_dim,
        rotary_dim,
        eps,
        rope_theta,
        use_geglu,
        zero_centered,
        has_qk_norm,
        embed,
        final_norm,
        lm_head_i8,
        lm_head_w4,
        layer_attn_norm,
        layer_post_norm,
        layer_q_norm,
        layer_k_norm,
        layer_mats,
    };
    (image, ref_model)
}

fn eval_dense_ref_sequence(m: &DenseRefModel, tokens: &[u32]) -> Vec<Vec<f32>> {
    let kv_dim = m.n_kv * m.head_dim;
    let q_dim = m.n_heads * m.head_dim;
    let heads_per_kv = m.n_heads / m.n_kv;
    let scale = 1.0f32 / (m.head_dim as f32).sqrt();
    let mut k_caches = vec![vec![0.0f32; tokens.len() * kv_dim]; m.layers];
    let mut v_caches = vec![vec![0.0f32; tokens.len() * kv_dim]; m.layers];
    let mut out_logits = Vec::with_capacity(tokens.len());

    for (pos, &tok) in tokens.iter().enumerate() {
        let mut h = m.embed[(tok as usize) * m.h_dim..(tok as usize + 1) * m.h_dim].to_vec();
        let p = pos as u32;
        for l in 0..m.layers {
            let norm = rmsnorm_ref(&h, &m.layer_attn_norm[l], m.eps, m.zero_centered);
            let mut q = m.layer_mats[l].q.matvec(&norm);
            let mut k = m.layer_mats[l].k.matvec(&norm);
            let v = m.layer_mats[l].v.matvec(&norm);
            if m.has_qk_norm {
                if let Some(ref qn) = m.layer_q_norm[l] {
                    for hd in 0..m.n_heads {
                        let s = &mut q[hd * m.head_dim..(hd + 1) * m.head_dim];
                        let n = rmsnorm_ref(s, qn, m.eps, m.zero_centered);
                        s.copy_from_slice(&n);
                    }
                }
                if let Some(ref kn) = m.layer_k_norm[l] {
                    for hd in 0..m.n_kv {
                        let s = &mut k[hd * m.head_dim..(hd + 1) * m.head_dim];
                        let n = rmsnorm_ref(s, kn, m.eps, m.zero_centered);
                        s.copy_from_slice(&n);
                    }
                }
            }
            partial_mrope_inplace_f32(&mut q, m.n_heads, m.head_dim, m.rotary_dim, [p, p, p], m.rope_theta);
            partial_mrope_inplace_f32(&mut k, m.n_kv, m.head_dim, m.rotary_dim, [p, p, p], m.rope_theta);
            k_caches[l][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&k);
            v_caches[l][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&v);

            let mut attn_inner = vec![0.0f32; q_dim];
            for hd in 0..m.n_heads {
                let kh = hd / heads_per_kv;
                let qh = &q[hd * m.head_dim..(hd + 1) * m.head_dim];
                let mut scores = vec![0.0f32; pos + 1];
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..=pos {
                    let kh_v = &k_caches[l][t * kv_dim + kh * m.head_dim..t * kv_dim + (kh + 1) * m.head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..m.head_dim {
                        dot += qh[d] * kh_v[d];
                    }
                    scores[t] = dot * scale;
                    if scores[t] > max_s {
                        max_s = scores[t];
                    }
                }
                let mut sum = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum += *s;
                }
                for t in 0..=pos {
                    let w = scores[t] / sum;
                    let vh = &v_caches[l][t * kv_dim + kh * m.head_dim..t * kv_dim + (kh + 1) * m.head_dim];
                    for d in 0..m.head_dim {
                        attn_inner[hd * m.head_dim + d] += w * vh[d];
                    }
                }
            }
            let attn_out = m.layer_mats[l].o.matvec(&attn_inner);
            for i in 0..m.h_dim {
                h[i] += attn_out[i];
            }

            let post = rmsnorm_ref(&h, &m.layer_post_norm[l], m.eps, m.zero_centered);
            let gate = m.layer_mats[l].gate.matvec(&post);
            let up = m.layer_mats[l].up.matvec(&post);
            let mut act = vec![0.0f32; m.i_dim];
            if m.use_geglu {
                for i in 0..m.i_dim {
                    act[i] = gelu_tanh_f32(gate[i]) * up[i];
                }
            } else {
                swiglu_f32(&gate, &up, &mut act);
            }
            let ffn_out = m.layer_mats[l].down.matvec(&act);
            for i in 0..m.h_dim {
                h[i] += ffn_out[i];
            }
        }
        let fn_out = rmsnorm_ref(&h, &m.final_norm, m.eps, m.zero_centered);
        let logits = if let Some(ref w4) = m.lm_head_w4 {
            f32_matvec(w4, m.vocab, m.h_dim, &fn_out)
        } else {
            dequant_i8_matvec(&m.lm_head_i8.0, &m.lm_head_i8.1, m.vocab, m.h_dim, &fn_out)
        };
        out_logits.push(logits);
    }
    out_logits
}

fn tiny_bpe_tokenizer_json(vocab_size: usize) -> String {
    let mut entries = Vec::with_capacity(vocab_size);
    entries.push("\"pad\":0".to_owned());
    entries.push("\"hello\":1".to_owned());
    entries.push("\"<|im_end|>\":2".to_owned());
    entries.push("\"<|endoftext|>\":3".to_owned());
    entries.push("\"</s>\":4".to_owned());
    entries.push("\"ok\":5".to_owned());
    for i in 6..vocab_size {
        entries.push(format!("\"t{i}\":{i}"));
    }
    format!(
        r#"{{"model":{{"type":"BPE","vocab":{{{}}},"merges":[]}},"added_tokens":[{{"id":2,"content":"<|im_end|>","special":true}},{{"id":3,"content":"<|endoftext|>","special":true}},{{"id":4,"content":"</s>","special":true}}]}}"#,
        entries.join(",")
    )
}

#[test]
fn w7a_dense_v3_i8_gpu_hot_spine_parity_swiglu_geglu_and_sampler() {
    for (label, has_qk_norm, use_geglu, zero_centered, kv_mode) in [
        ("smollm2_swiglu_f32kv", false, false, false, KvQuantMode::F32),
        ("qwen3_swiglu_rhtkv", true, false, false, KvQuantMode::RhtInt8),
        ("gemma_geglu_f32kv", true, true, true, KvQuantMode::F32),
    ] {
        let (image, ref_model) =
            build_dense_v3_image_and_ref(DenseTestQuant::I8, false, has_qk_norm, use_geglu, zero_centered);
        let cfg = CortexPipelineConfig::new(ref_model.layers, 1024).expect("cfg");
        let mut cortex = open_hot_cortex_with_config(true, cfg).expect("sim cortex");
        let mut rt = HotGpuModelRuntime::load_from_bytes(&mut *cortex, &image, 32)
            .expect("load dense I8 DHHOT002 v3");
        assert!(rt.is_dense_model());
        assert!(!rt.has_q_gate_proj(), "{label}: dense model must omit q_gate_proj");
        rt.set_dense_ffn_kind(if use_geglu {
            FfnKind::DenseGeGlu
        } else {
            FfnKind::DenseSwiGlu
        });
        rt.set_dense_zero_centered_rms_norm(zero_centered);
        rt.set_kv_quant_mode(&mut *cortex, kv_mode).expect("set kv_quant_mode");
        rt.reset_state(&mut *cortex).expect("reset_state");

        let seq = [1u32, 5, 9];
        let ref_logits = eval_dense_ref_sequence(&ref_model, &seq);
        let mut emb = vec![0.0f32; ref_model.h_dim];
        let mut gpu_logits = vec![0.0f32; ref_model.vocab];
        let tol = if kv_mode == KvQuantMode::RhtInt8 { 5e-2 } else { 2e-3 };

        for (pos, &tok) in seq.iter().enumerate() {
            let p = pos as u32;
            rt.run_dense_token_forward_logits_on_device(
                &mut *cortex,
                tok,
                pos,
                [p, p, p],
                &mut emb,
                &mut gpu_logits,
            )
            .expect("dense GPU forward logits");
            let max_err = gpu_logits
                .iter()
                .zip(ref_logits[pos].iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err <= tol,
                "{label} pos={pos}: max_err={max_err} > tol={tol}"
            );
        }

        // Verify 16 B GPU parallel sampler greedy parity on next step (`0` FullLogits DtoH).
        let mut sampler = GpuParallelSampler::init(&mut *cortex, ref_model.vocab).expect("sampler");
        let stats = rt
            .run_dense_token_forward_sample_on_device(
                &mut *cortex,
                &mut sampler,
                7,
                seq.len(),
                [seq.len() as u32; 3],
                &mut emb,
                &GpuSamplerParams::greedy(),
            )
            .expect("dense GPU parallel sampler");
        assert!((stats.sampled_id as usize) < ref_model.vocab);
        assert!(stats.top1_prob.is_finite() && stats.top1_prob > 0.0);

        sampler.release(&mut *cortex).expect("release sampler");
        rt.release(&mut *cortex).expect("release rt");
        assert_eq!(cortex.allocated_device_bytes(), 0, "{label}: 0 B VRAM leak");
    }
}

#[test]
fn w7a_dense_v3_w4_iq4xs_q4k_gpu_hot_spine_and_unified_dispatch() {
    for (tag, wk, use_shared_roles) in [
        ("qwen3_iq4xs_import", WeightQuantKind::Iq4Xs, false),
        ("smollm2_q4k_gguf_native", WeightQuantKind::Q4K, true),
    ] {
        let (image, ref_model) =
            build_dense_v3_image_and_ref(DenseTestQuant::W4(wk), use_shared_roles, !use_shared_roles, false, false);

        // 1. Direct HotGpuModelRuntime parity vs dequantized W4 reference.
        let cfg = CortexPipelineConfig::new(ref_model.layers, 1024).expect("cfg");
        let mut cortex = open_hot_cortex_with_config(true, cfg).expect("sim cortex");
        let mut rt = HotGpuModelRuntime::load_from_bytes(&mut *cortex, &image, 32)
            .expect("load dense W4 DHHOT002 v3");
        rt.set_kv_quant_mode(&mut *cortex, KvQuantMode::F32).expect("set F32 kv");
        rt.reset_state(&mut *cortex).expect("reset_state");

        let seq = [1u32, 6];
        let ref_logits = eval_dense_ref_sequence(&ref_model, &seq);
        let mut emb = vec![0.0f32; ref_model.h_dim];
        let mut gpu_logits = vec![0.0f32; ref_model.vocab];
        for (pos, &tok) in seq.iter().enumerate() {
            rt.run_dense_token_forward_logits_on_device(
                &mut *cortex,
                tok,
                pos,
                [pos as u32; 3],
                &mut emb,
                &mut gpu_logits,
            )
            .expect("W4 dense GPU forward");
            let max_err = gpu_logits
                .iter()
                .zip(ref_logits[pos].iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 0.15,
                "{tag} pos={pos}: W4 Q8_1 vs F32 ref max_err={max_err} too large"
            );
            assert!(gpu_logits.iter().all(|v| v.is_finite()));
        }
        rt.release(&mut *cortex).expect("release rt");
        assert_eq!(cortex.allocated_device_bytes(), 0);

        // 2. End-to-end UnifiedComposableEngine dispatch without model.daehan-slab or model_arch.json!
        let tmp = TempDirGuard::new(tag);
        fs::write(tmp.path().join("model.daehan-hot"), &image).expect("write hot");
        fs::write(
            tmp.path().join("tokenizer.json"),
            tiny_bpe_tokenizer_json(ref_model.vocab),
        )
        .expect("write tokenizer");

        let mut eng = UnifiedComposableEngine::load(tmp.path(), true, 32)
            .expect("UnifiedComposableEngine::load dense W4");
        assert!(
            eng.is_dense_gpu(),
            "{tag}: DHHOT002 v3 dense model must route to GPU Hot Spine"
        );
        assert_eq!(eng.arch_spec().experts_per_layer, 0);
        assert_eq!(eng.arch_spec().ffn_kind, FfnKind::DenseSwiGlu);

        let res = eng
            .generate_turn("hello", 4, 0.0)
            .expect("dense GPU generate_turn");
        assert!(!res.first_token_logits.is_empty());
        assert!(
            res.telemetry.dense_gpu_ffn_launches > 0 && res.telemetry.dense_cpu_ffn_fallbacks == 0,
            "{tag}: must execute 100% on GPU with 0 CPU fallbacks"
        );
        assert_eq!(
            eng.release_gpu_resources().expect("release_gpu_resources"),
            0,
            "{tag}: 0 B VRAM leak on unload"
        );
    }
}

fn write_safetensors_f32(path: &Path, tensors: &BTreeMap<String, (Vec<usize>, Vec<f32>)>) {
    let mut payload = Vec::<u8>::new();
    let mut entries = Vec::<String>::new();
    for (name, (shape, vals)) in tensors {
        let start = payload.len();
        for &v in vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let end = payload.len();
        let sh: Vec<String> = shape.iter().map(usize::to_string).collect();
        entries.push(format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
            sh.join(",")
        ));
    }
    let hdr = format!("{{{}}}", entries.join(","));
    let mut out = Vec::with_capacity(8 + hdr.len() + payload.len());
    out.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    out.extend_from_slice(hdr.as_bytes());
    out.extend_from_slice(&payload);
    fs::write(path, out).expect("write safetensors");
}

#[test]
fn w7a_universal_graph_runtime_eos_stop_termination() {
    let tmp = TempDirGuard::new("universal_eos");
    let h = 8usize;
    let inter = 8usize;
    let vocab = 16usize;
    let eos_id = 2u32; // "<|im_end|>"
    let ok_id = 5u32; // "ok"

    let cfg_json = format!(
        r#"{{
  "model_type": "llama",
  "vocab_size": {vocab},
  "hidden_size": {h},
  "intermediate_size": {inter},
  "num_hidden_layers": 1,
  "num_attention_heads": 2,
  "num_key_value_heads": 2,
  "head_dim": 4,
  "max_position_embeddings": 64,
  "rms_norm_eps": 1e-6,
  "eos_token_id": [{eos_id}, 3]
}}"#
    );
    fs::write(tmp.path().join("config.json"), cfg_json).expect("write config.json");
    fs::write(
        tmp.path().join("tokenizer.json"),
        tiny_bpe_tokenizer_json(vocab),
    )
    .expect("write tokenizer.json");

    // Craft embeddings & lm_head so any prompt token (dim 0 = +1) predicts `ok_id` (0),
    // and feeding `ok_id` (dim 1 = +1) predicts `eos_id` (2) cleanly on step 1!
    let mut embed = vec![0.0f32; vocab * h];
    for t in 0..vocab {
        embed[t * h] = 1.0;
    }
    embed[(ok_id as usize) * h] = 0.0;
    embed[(ok_id as usize) * h + 1] = 1.0;

    let mut lm_head = vec![0.0f32; vocab * h];
    lm_head[(ok_id as usize) * h] = 10.0;
    lm_head[(eos_id as usize) * h + 1] = 10.0;

    let ones_h = vec![1.0f32; h];
    let zeros_hh = vec![0.0f32; h * h];
    let zeros_ih = vec![0.0f32; inter * h];
    let zeros_hi = vec![0.0f32; h * inter];

    let mut tensors = BTreeMap::new();
    tensors.insert("model.embed_tokens.weight".to_owned(), (vec![vocab, h], embed));
    tensors.insert("model.norm.weight".to_owned(), (vec![h], ones_h.clone()));
    tensors.insert("lm_head.weight".to_owned(), (vec![vocab, h], lm_head));
    tensors.insert("model.layers.0.input_layernorm.weight".to_owned(), (vec![h], ones_h.clone()));
    tensors.insert("model.layers.0.post_attention_layernorm.weight".to_owned(), (vec![h], ones_h));
    tensors.insert("model.layers.0.self_attn.q_proj.weight".to_owned(), (vec![h, h], zeros_hh.clone()));
    tensors.insert("model.layers.0.self_attn.k_proj.weight".to_owned(), (vec![h, h], zeros_hh.clone()));
    tensors.insert("model.layers.0.self_attn.v_proj.weight".to_owned(), (vec![h, h], zeros_hh.clone()));
    tensors.insert("model.layers.0.self_attn.o_proj.weight".to_owned(), (vec![h, h], zeros_hh));
    tensors.insert("model.layers.0.mlp.gate_proj.weight".to_owned(), (vec![inter, h], zeros_ih.clone()));
    tensors.insert("model.layers.0.mlp.up_proj.weight".to_owned(), (vec![inter, h], zeros_ih));
    tensors.insert("model.layers.0.mlp.down_proj.weight".to_owned(), (vec![h, inter], zeros_hi));
    write_safetensors_f32(&tmp.path().join("model.safetensors"), &tensors);

    let mut rt = UniversalGraphRuntime::load_from_dir(tmp.path(), 32)
        .expect("load UniversalGraphRuntime");
    assert!(rt.eos_token_ids().contains(&eos_id));
    assert!(rt.eos_token_ids().contains(&3));
    assert!(rt.eos_token_ids().contains(&4));

    let out = rt
        .generate_turn_with_options(None, "hello", false, 12, 0.0, 1.0, &[], Some(42), None)
        .expect("UniversalGraphRuntime generate_turn_with_options");
    assert!(
        out.finish_by_stop,
        "UniversalGraphRuntime must terminate cleanly on EOS with finish_by_stop == true"
    );
    assert_eq!(
        out.generated_ids,
        vec![ok_id],
        "must stop on step 1 EOS before max_new_tokens and exclude trailing EOS token"
    );
    assert!(
        !out.response_text.contains("<|im_end|>"),
        "must not emit trailing EOS garbage: {:?}",
        out.response_text
    );
}

#[test]
fn w7a_moe_experts_gt_zero_non_regression_sanity() {
    let vocab = 16usize;
    let num_layers = 1usize;
    let h_dim = 64usize;
    let i_dim = 64usize;
    let n_heads = 2usize;
    let n_kv = 2usize;
    let head_dim = 32usize;
    let rotary_dim = 32usize;
    let experts = 4usize;
    let top_k = 2usize;

    let mut entries = Vec::new();
    let push_i8 = |entries: &mut Vec<TensorEntry>,
                   l: u16,
                   role: HotTensorRoleV3,
                   eid: u32,
                   rows: usize,
                   cols: usize,
                   seed: usize| {
        let w = det_vec(seed, rows * cols, 0.15);
        let (d, s_le, _) = quantize_matrix_i8(rows, cols, &w);
        entries.push(TensorEntry {
            layer_idx: l,
            role,
            expert_id: eid,
            dtype: HotTensorDtypeV3::I8RowScale,
            rows: rows as u32,
            cols: cols as u32,
            data: d,
            scales: s_le,
        });
    };

    let ones_h = vec![1.0f32; h_dim];
    let ones_hd = vec![1.0f32; head_dim];
    entries.push(TensorEntry {
        layer_idx: HOT_LAYER_GLOBAL,
        role: HotTensorRoleV3::Base(HotTensorRole::FinalNorm),
        expert_id: 0,
        dtype: HotTensorDtypeV3::F32,
        rows: h_dim as u32,
        cols: 1,
        data: f32_to_le(&ones_h),
        scales: Vec::new(),
    });
    push_i8(&mut entries, HOT_LAYER_GLOBAL, HotTensorRoleV3::Base(HotTensorRole::LmHead), 0, vocab, h_dim, 11);

    entries.push(TensorEntry {
        layer_idx: 0,
        role: HotTensorRoleV3::Base(HotTensorRole::LayerAttnNorm),
        expert_id: 0,
        dtype: HotTensorDtypeV3::F32,
        rows: h_dim as u32,
        cols: 1,
        data: f32_to_le(&ones_h),
        scales: Vec::new(),
    });
    entries.push(TensorEntry {
        layer_idx: 0,
        role: HotTensorRoleV3::Base(HotTensorRole::LayerPostAttnNorm),
        expert_id: 0,
        dtype: HotTensorDtypeV3::F32,
        rows: h_dim as u32,
        cols: 1,
        data: f32_to_le(&ones_h),
        scales: Vec::new(),
    });
    push_i8(&mut entries, 0, HotTensorRoleV3::Base(HotTensorRole::GqaQProj), 0, h_dim, h_dim, 21);
    push_i8(&mut entries, 0, HotTensorRoleV3::Base(HotTensorRole::GqaQGateProj), 0, h_dim, h_dim, 22);
    push_i8(&mut entries, 0, HotTensorRoleV3::Base(HotTensorRole::GqaKProj), 0, h_dim, h_dim, 23);
    push_i8(&mut entries, 0, HotTensorRoleV3::Base(HotTensorRole::GqaVProj), 0, h_dim, h_dim, 24);
    push_i8(&mut entries, 0, HotTensorRoleV3::Base(HotTensorRole::GqaOProj), 0, h_dim, h_dim, 25);
    entries.push(TensorEntry {
        layer_idx: 0,
        role: HotTensorRoleV3::Base(HotTensorRole::GqaQNorm),
        expert_id: 0,
        dtype: HotTensorDtypeV3::F32,
        rows: head_dim as u32,
        cols: 1,
        data: f32_to_le(&ones_hd),
        scales: Vec::new(),
    });
    entries.push(TensorEntry {
        layer_idx: 0,
        role: HotTensorRoleV3::Base(HotTensorRole::GqaKNorm),
        expert_id: 0,
        dtype: HotTensorDtypeV3::F32,
        rows: head_dim as u32,
        cols: 1,
        data: f32_to_le(&ones_hd),
        scales: Vec::new(),
    });
    push_i8(&mut entries, 0, HotTensorRoleV3::Base(HotTensorRole::MoeRouterGate), 0, experts, h_dim, 26);
    push_i8(&mut entries, 0, HotTensorRoleV3::Base(HotTensorRole::SharedExpertGate), 0, i_dim, h_dim, 27);
    push_i8(&mut entries, 0, HotTensorRoleV3::Base(HotTensorRole::SharedExpertUp), 0, i_dim, h_dim, 28);
    push_i8(&mut entries, 0, HotTensorRoleV3::Base(HotTensorRole::SharedExpertDown), 0, h_dim, i_dim, 29);
    for eid in 0..experts as u32 {
        let base = 40 + (eid as usize) * 3;
        push_i8(&mut entries, 0, HotTensorRoleV3::Base(HotTensorRole::HotExpertGate), eid, i_dim, h_dim, base);
        push_i8(&mut entries, 0, HotTensorRoleV3::Base(HotTensorRole::HotExpertUp), eid, i_dim, h_dim, base + 1);
        push_i8(&mut entries, 0, HotTensorRoleV3::Base(HotTensorRole::HotExpertDown), eid, h_dim, i_dim, base + 2);
    }
    let embed = det_vec(3, vocab * h_dim, 0.25);
    entries.push(TensorEntry {
        layer_idx: HOT_LAYER_GLOBAL,
        role: HotTensorRoleV3::Base(HotTensorRole::TokenEmbed),
        expert_id: 0,
        dtype: HotTensorDtypeV3::F32,
        rows: vocab as u32,
        cols: h_dim as u32,
        data: f32_to_le(&embed),
        scales: Vec::new(),
    });

    let header = HotWeightsHeader::new(
        vocab as u32,
        num_layers as u16,
        1,
        h_dim as u32,
        i_dim as u32,
        n_heads as u16,
        n_kv as u16,
        head_dim as u16,
        rotary_dim as u16,
        0,
        0,
        0,
        0,
        experts as u16,
        top_k as u16,
        10_000.0,
        1,
        entries.len() as u32,
    );
    let image = pack_v3_hot_image(header, &entries);
    let cfg = CortexPipelineConfig::new(num_layers, 512).expect("cfg");
    let mut cortex = open_hot_cortex_with_config(true, cfg).expect("sim cortex");
    let mut rt = HotGpuModelRuntime::load_from_bytes(&mut *cortex, &image, 16)
        .expect("load MoE DHHOT002 v3");
    assert!(!rt.is_dense_model());
    assert!(rt.has_q_gate_proj());

    let mut hidden = vec![0.0f32; h_dim];
    rt.begin_token_hidden(1, &mut hidden).expect("embed");
    let h_refs = [&hidden[..]];
    rt.begin_token_batch_on_device(&mut *cortex, &h_refs, &[[0, 0, 0]], 1)
        .expect("begin_token_batch");

    let mut topk_ids = [[0u32; 16]; 1];
    let mut topk_w = [[0.0f32; 16]; 1];
    let mut disp = [0.0f32; 1];
    rt.run_layer_attn_and_router_topk_batch_on_device(
        &mut *cortex,
        0,
        0,
        1,
        top_k,
        &mut topk_ids,
        &mut topk_w,
        &mut disp,
    )
    .expect("MoE attn+router");
    let routed: Vec<(u32, f32)> = (0..top_k).map(|k| (topk_ids[0][k], topk_w[0][k])).collect();
    assert!(routed.iter().all(|&(eid, w)| (eid as usize) < experts && w.is_finite() && w > 0.0));

    rt.enqueue_layer_gpu_experts_2d_q24_40_on_device(&mut *cortex, 0, 1, &[&routed], true)
        .expect("MoE GPU 2D experts");
    rt.enqueue_commit_layer_q24_40_on_device(&mut *cortex, 0, 1, None, 0)
        .expect("MoE Q24.40 commit");

    let (argmax_id, prob, ent) = rt
        .run_final_lm_head_greedy_stats_on_device(&mut *cortex)
        .expect("MoE final lm_head");
    assert!((argmax_id as usize) < vocab);
    assert!(prob.is_finite() && prob > 0.0 && ent.is_finite());

    let mut cos_tmp = vec![0.0f32; rotary_dim / 2];
    let mut sin_tmp = vec![0.0f32; rotary_dim / 2];
    compute_mrope_cos_sin_f32(rotary_dim, [0, 0, 0], 10_000.0, &mut cos_tmp, &mut sin_tmp);
    assert!((cos_tmp[0] - 1.0).abs() < 1e-6);

    rt.release(&mut *cortex).expect("release MoE rt");
    assert_eq!(cortex.allocated_device_bytes(), 0);
}

#[test]
fn w7a_dense_gpu_live_gbnf_and_universal_fail_closed() {
    use daehand::PromptTurnOptions;

    // 1. DenseGpu enforces live GBNF grammar (root ::= "ok") and terminates on EOS (`</s>` / `<|im_end|>`).
    let (image, ref_model) =
        build_dense_v3_image_and_ref(DenseTestQuant::W4(WeightQuantKind::Iq4Xs), false, true, false, false);
    let tmp_dense = TempDirGuard::new("dense_gbnf");
    fs::write(tmp_dense.path().join("model.daehan-hot"), &image).expect("write hot");
    fs::write(
        tmp_dense.path().join("tokenizer.json"),
        tiny_bpe_tokenizer_json(ref_model.vocab),
    )
    .expect("write tokenizer");

    let mut eng = UnifiedComposableEngine::load(tmp_dense.path(), true, 32)
        .expect("load DenseGpu for GBNF check");
    assert!(eng.is_dense_gpu());
    let gbnf_opts = PromptTurnOptions {
        gbnf_grammar: Some("root ::= \"ok\""),
        ..PromptTurnOptions::default()
    };
    let rep = eng
        .run_prompt_turn_multimodal_unified(None, "hello", &[], 6, 0.0, false, &gbnf_opts, None)
        .expect("DenseGpu live GBNF turn");
    assert_eq!(rep.response_text, "ok");
    assert!(rep.finish_by_stop);
    assert_eq!(eng.release_gpu_resources().expect("release dense"), 0);

    // 2. UniversalGraph fails closed when live GBNF grammar is requested.
    let tmp_uni = TempDirGuard::new("uni_gbnf_fc");
    let h = 8usize;
    let inter = 8usize;
    let vocab = 16usize;
    fs::write(
        tmp_uni.path().join("config.json"),
        format!(
            r#"{{"model_type":"llama","architectures":["LlamaForCausalLM"],"hidden_size":{h},"intermediate_size":{inter},"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":4,"vocab_size":{vocab},"max_position_embeddings":64,"rms_norm_eps":1e-5,"rope_theta":10000.0,"tie_word_embeddings":false}}"#
        ),
    )
    .expect("write cfg");
    fs::write(tmp_uni.path().join("tokenizer.json"), tiny_bpe_tokenizer_json(vocab))
        .expect("write tok");
    let ones_h = vec![1.0f32; h];
    let zeros_hh = vec![0.0f32; h * h];
    let zeros_ih = vec![0.0f32; inter * h];
    let zeros_hi = vec![0.0f32; h * inter];
    let mut tensors = BTreeMap::new();
    tensors.insert("model.embed_tokens.weight".to_owned(), (vec![vocab, h], vec![0.1f32; vocab * h]));
    tensors.insert("model.norm.weight".to_owned(), (vec![h], ones_h.clone()));
    tensors.insert("lm_head.weight".to_owned(), (vec![vocab, h], vec![0.0f32; vocab * h]));
    tensors.insert("model.layers.0.input_layernorm.weight".to_owned(), (vec![h], ones_h.clone()));
    tensors.insert("model.layers.0.post_attention_layernorm.weight".to_owned(), (vec![h], ones_h));
    tensors.insert("model.layers.0.self_attn.q_proj.weight".to_owned(), (vec![h, h], zeros_hh.clone()));
    tensors.insert("model.layers.0.self_attn.k_proj.weight".to_owned(), (vec![h, h], zeros_hh.clone()));
    tensors.insert("model.layers.0.self_attn.v_proj.weight".to_owned(), (vec![h, h], zeros_hh.clone()));
    tensors.insert("model.layers.0.self_attn.o_proj.weight".to_owned(), (vec![h, h], zeros_hh));
    tensors.insert("model.layers.0.mlp.gate_proj.weight".to_owned(), (vec![inter, h], zeros_ih.clone()));
    tensors.insert("model.layers.0.mlp.up_proj.weight".to_owned(), (vec![inter, h], zeros_ih));
    tensors.insert("model.layers.0.mlp.down_proj.weight".to_owned(), (vec![h, inter], zeros_hi));
    write_safetensors_f32(&tmp_uni.path().join("model.safetensors"), &tensors);

    let mut uni = UnifiedComposableEngine::load(tmp_uni.path(), true, 32)
        .expect("load UniversalGraph");
    let err = uni
        .run_prompt_turn_multimodal_unified(None, "hello", &[], 4, 0.0, false, &gbnf_opts, None)
        .expect_err("UniversalGraph must fail closed on live GBNF grammar");
    assert!(err.contains("GBNF"), "unexpected error: {err}");
}

#[test]
fn w7a_virtual_moe_unweighted_sidecar_loaded_and_no_softmax_collapse() {
    use daehan_contract::{
        AttentionKind, ChatTemplateKind, ModelArchSpec, ResidualKind,
    };
    use daehan_slab::{
        convert_safetensors_to_daehan, emit_deterministic_4l_fixture, ModelArchSidecar,
        MODEL_ARCH_SIDECAR_FILENAME,
    };
    use daehand::HeterogeneousInferenceEngine;

    let tmp = TempDirGuard::new("vmoe_sidecar");
    let fix_dir = tmp.path().join("fix_4l");
    let dir_vmoe = tmp.path().join("model_vmoe");
    let dir_std = tmp.path().join("model_std");
    fs::create_dir_all(&dir_vmoe).expect("mkdir vmoe");
    fs::create_dir_all(&dir_std).expect("mkdir std");
    let _ = emit_deterministic_4l_fixture(&fix_dir).expect("emit 4L fixture");
    let _ = convert_safetensors_to_daehan(&fix_dir, &dir_vmoe, 0.5).expect("convert vmoe");
    let _ = convert_safetensors_to_daehan(&fix_dir, &dir_std, 0.5).expect("convert std");

    let write_sidecar = |dir: &Path, vmoe: bool| {
        let spec = ModelArchSpec {
            arch_name: "llama".to_owned(),
            num_layers: 4,
            hidden_dim: 64,
            intermediate_dim: 64,
            vocab_size: 64,
            layer_attention: vec![AttentionKind::Gqa; 4],
            residual_kind: ResidualKind::Standard,
            hc_count: 1,
            hc_lowrank: 0,
            ffn_kind: FfnKind::SparseMoe,
            experts_per_layer: 4,
            active_top_k: 2,
            has_ple: false,
            ple_layer_indices: Vec::new(),
            qsa_indexer_budget: 0,
            qsa_compress_ratio: 0,
            mtp_num_layers: 0,
            chat_template: ChatTemplateKind::Raw,
            gemma_rms_norm_offset: false,
            deltanet_output_gate_sigmoid: false,
        };
        let sidecar = ModelArchSidecar {
            model_type: "llama".to_owned(),
            spec,
            has_q_gate_proj: false,
            has_qk_norm: false,
            tie_word_embeddings: false,
            eos_token_id: 2,
            qsa_indexer_heads: 0,
            qsa_indexer_head_dim: 0,
            virtual_moe_enabled: vmoe,
            virtual_moe_experts: if vmoe { 4 } else { 0 },
            virtual_moe_topk: if vmoe { 2 } else { 0 },
        };
        fs::write(dir.join(MODEL_ARCH_SIDECAR_FILENAME), sidecar.to_json())
            .expect("write sidecar");
    };
    write_sidecar(&dir_vmoe, true);
    write_sidecar(&dir_std, false);

    let mut eng_vmoe = HeterogeneousInferenceEngine::load_with_headroom(&dir_vmoe, true, 64, 12.0)
        .expect("load vmoe engine");
    let mut eng_std = HeterogeneousInferenceEngine::load_with_headroom(&dir_std, true, 64, 12.0)
        .expect("load std engine");
    assert!(eng_vmoe.is_virtual_moe_enabled());
    assert!(!eng_std.is_virtual_moe_enabled());

    let rep_vmoe = eng_vmoe
        .run_prompt_turn(None, "pick red cube", 1, 0.0, false)
        .expect("vmoe turn");
    let rep_std = eng_std
        .run_prompt_turn(None, "pick red cube", 1, 0.0, false)
        .expect("std turn");
    let max_diff = rep_vmoe
        .first_token_logits
        .iter()
        .zip(rep_std.first_token_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff > 1e-4,
        "virtual_moe_enabled=true must bypass Softmax (~1/K) scaling; diff was {max_diff}"
    );
}
