// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unmocked `E2-Spine` integration verification suite for DAEHAN v3.7 (`w1a-ptx` — GPU PTX &
//! VRAM <= 50% Track):
//! 1. `IQ4_XS` `prmt.b32` register-resident warp-LUT (zero `ld.const.u8` on `c_iq4_lut`) + `0-ULP`
//!    parity across all 16 nibbles, random blocks, and `M = 1..=12`.
//! 2. Expert-Grouped Deduplicated `Q4_2D` (`M = 1..=12`, `IQ4_XS` & `Q4_K`): `0-ULP` `Q24.40`
//!    parity vs naive dispatch + proven reduction in unique expert weight reads (`unique < naive`).
//! 3. `MAX_BATCH_M == 12` + `SpecLA` chunked `Gated DeltaNet` `M = 12` forward + prefix rollback
//!    to `k in {1, 3, 7, 12}` matching step-by-step `M = 1` state, plus fused `Qwen4 HC4 pre_mix +
//!    Q8_1` epilogue `0-ULP` parity and `QSA` / `RHT_INT8` KV at `M = 12`.
//! 4. `40x256 bit` (`1,280 B`) GPU-resident hot-expert residency bitmap fast-path + `16 B`
//!    `GpuSamplerStats16` parity against exact `f64` softmax `top1_prob`, `entropy`, `sampled_prob`.
//! 5. Fixed-spine VRAM diet: `static_hot == 0` + `FP16` `DeltaNet` `slot_b` (`allocated_device_bytes`
//!    strictly smaller, exact `F32->F16->F32` bounds, `0 B` leak) + `VisionGpuModelRuntime` lazy-load
//!    / immediate-free (`0 MiB` on text turns, `0 B` VRAM leak).
//! 6. Zero-spill PTX audit (`LOCAL_SIZE_BYTES == 0`, `NUM_REGS <= 128`) & `<= 750 LOC` file gate.

use std::collections::BTreeMap;
use std::path::Path;

use daehan_contract::{
    compute_hot_tensor_payload_crc32c, crc32c, ColdExpertQ4FfnHeader, HotTensorDescriptor,
    HotTensorDtype, HotTensorRole, HotTensorRoleExt, HotWeightsHeader, VisionTensorDescriptor,
    VisionTensorRole, VisionWeightsHeader, WeightQuantKind, HOT_LAYER_GLOBAL, HOT_PAYLOAD_ALIGN,
    HOT_TENSOR_DESCRIPTOR_SIZE, HOT_WEIGHTS_HEADER_SIZE, MAX_HOT_PTX_KERNEL_REGS,
    Q4_SUPERBLOCK_WEIGHTS, QWEN36_IMAGE_TOKEN_ID, QWEN36_VISION_END_TOKEN_ID,
    QWEN36_VISION_START_TOKEN_ID, VISION_FLAG_USE_POSTSHUFFLE_NORM, VISION_LAYER_GLOBAL,
    VISION_TENSOR_DESCRIPTOR_SIZE, VISION_WEIGHTS_HEADER_SIZE,
};
use daehan_core::vision::{RgbImage, VisionOracleConfig, VisionOracleWeights};
use daehan_cortex_gpu::q4_superblock_dp4a::{
    eval_q4_expert_into_q24_40_exact, launch_q4_gemv_q24_40_f32, launch_quantize_q8_1_f32,
    pack_cold_expert_q4_ffn_payload, q4_row_dot_q24_40_exact, quantize_f32_matrix_q4,
    quantize_f32_slice_to_q8_1,
};
use daehan_cortex_gpu::{
    eval_q4_grouped_dedup_q24_40_reference, fused_hc4_pre_mix_q8_1_reference_f32,
    group_routed_experts_dedup, iq4_xs_unpack_prmt_lut_u32, launch_fused_hc4_pre_mix_q8_1_f32,
    launch_q4_grouped_down_q24_40_add, launch_q4_grouped_gate_up_swiglu_f32,
    load_builtin_hot_kernels, load_builtin_vision_kernels, q24_40_to_f32, AllGpuFastPathFlag,
    DeltaNetSlotBStorageMode, GpuParallelSampler, GpuSamplerParams, GpuSamplerStats16,
    HotCortexPort, HotExpertResidencyBitmap, HotGpuModelRuntime, KernelArg, KernelLaunchSpec,
    SimHotCortex, VisionGpuModelRuntime, ALL_GPU_FASTPATH_FLAG_BYTES,
    BUILTIN_CHECK_RESIDENCY_BITMAP_FASTPATH_U32_MODULE_ID, BUILTIN_F16_TO_F32_UNPACK_MODULE_ID,
    BUILTIN_F32_TO_F16_PACK_MODULE_ID, BUILTIN_FUSED_HC4_PRE_MIX_Q8_1_F32_MODULE_ID,
    BUILTIN_HOT_PTX_MODULES, BUILTIN_Q4_GROUPED_DOWN_Q24_40_ADD_MODULE_ID,
    BUILTIN_Q4_GROUPED_GATE_UP_SWIGLU_F32_MODULE_ID, BUILTIN_QSA_INDEXER_TOPK_F32_MODULE_ID,
    GPU_SAMPLER_STAGE_BYTES, GPU_SAMPLER_STATS16_BYTES, IQ4_NL_LUT_WORDS_U32,
    IQ4_XS_GEMV_Q24_40_F32_PTX, MAX_BATCH_M,
    Q4_2D_DOWN_Q24_40_ADD_PTX, Q4_2D_GATE_UP_SWIGLU_F32_PTX, Q4_GROUPED_DOWN_Q24_40_ADD_PTX,
    Q4_GROUPED_GATE_UP_SWIGLU_F32_PTX, Q4_SHORTLIST_GEMM_Q24_40_F32_PTX, Q8_1_BLOCK_BYTES,
    RESIDENCY_BITMAP_BYTES, RESIDENCY_BITMAP_EXPERTS_PER_LAYER, RESIDENCY_BITMAP_MAX_LAYERS,
};

fn f32s_to_le(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &v in xs {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn le_to_f32s(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn le_to_i64s(raw: &[u8]) -> Vec<i64> {
    raw.chunks_exact(8)
        .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}

fn det_f32(seed: usize, len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let x = (seed.wrapping_mul(131).wrapping_add(i.wrapping_mul(37)) % 251) as f32 - 125.0;
            x * scale
        })
        .collect()
}

fn build_q4ff_expert_slice(
    h_dim: usize,
    i_dim: usize,
    quant: WeightQuantKind,
    seed: usize,
) -> (Vec<u8>, ColdExpertQ4FfnHeader) {
    let gate_f32 = det_f32(seed + 1, i_dim * h_dim, 0.008);
    let up_f32 = det_f32(seed + 2, i_dim * h_dim, 0.008);
    let down_f32 = det_f32(seed + 3, h_dim * i_dim, 0.008);
    let (hdr, slice) = pack_cold_expert_q4_ffn_payload(quant, h_dim, i_dim, &gate_f32, &up_f32, &down_f32)
        .expect("pack_cold_expert_q4_ffn_payload");
    (slice, hdr)
}

/// Deterministic 2-layer hybrid (`DeltaNet` layer 0 + `GQA` layer 1) `DHHOT002` model builder
/// supporting `h_dim = 256, i_dim = 256` (Q4-eligible) and configurable `experts` / `top_k`.
fn build_hybrid_hot_image(h_dim: usize, i_dim: usize, experts: usize, top_k: usize) -> Vec<u8> {
    let vocab_size = 32usize;
    let num_heads = 4usize;
    let num_kv_heads = 2usize;
    let head_dim = 64usize;
    let gqa_attn_dim = num_heads * head_dim;
    let gqa_kv_dim = num_kv_heads * head_dim;
    let delta_k_heads = 4usize;
    let delta_v_heads = 4usize;
    let delta_head_dim = 64usize;
    let delta_k_dim = delta_k_heads * delta_head_dim;
    let delta_v_dim = delta_v_heads * delta_head_dim;
    let delta_qkv_dim = delta_k_dim * 2 + delta_v_dim;
    let conv_k = 4usize;

    struct Pending {
        layer_idx: u16,
        role: HotTensorRole,
        expert_id: u32,
        rows: u32,
        cols: u32,
        data: Vec<u8>,
    }
    let mut pending: Vec<Pending> = Vec::new();
    let mut push = |l: u16, r: HotTensorRole, e: u32, rows: usize, cols: usize, seed: usize, s: f32| {
        pending.push(Pending {
            layer_idx: l,
            role: r,
            expert_id: e,
            rows: rows as u32,
            cols: cols as u32,
            data: f32s_to_le(&det_f32(seed, rows * cols, s)),
        });
    };

    // Layer 0: DeltaNet (deltanet_stride = 2 => (0 % 2) != 1 -> DeltaNet; (1 % 2) == 1 -> GQA)
    push(0, HotTensorRole::LayerAttnNorm, 0, 1, h_dim, 1, 0.015);
    push(0, HotTensorRole::LayerPostAttnNorm, 0, 1, h_dim, 2, 0.015);
    push(0, HotTensorRole::DeltaInProjQkv, 0, delta_qkv_dim, h_dim, 3, 0.008);
    push(0, HotTensorRole::DeltaInProjZ, 0, delta_v_dim, h_dim, 4, 0.008);
    push(0, HotTensorRole::DeltaInProjB, 0, delta_v_heads, h_dim, 5, 0.01);
    push(0, HotTensorRole::DeltaInProjA, 0, delta_v_heads, h_dim, 6, 0.01);
    push(0, HotTensorRole::DeltaConv1d, 0, delta_qkv_dim, conv_k, 7, 0.02);
    push(0, HotTensorRole::DeltaALog, 0, 1, delta_v_heads, 8, 0.01);
    push(0, HotTensorRole::DeltaDtBias, 0, 1, delta_v_heads, 9, 0.01);
    push(0, HotTensorRole::DeltaGatedNorm, 0, 1, delta_head_dim, 10, 0.02);
    push(0, HotTensorRole::DeltaOutProj, 0, h_dim, delta_v_dim, 11, 0.008);
    push(0, HotTensorRole::MoeRouterGate, 0, experts, h_dim, 12, 0.015);
    for e in 0..experts as u32 {
        push(0, HotTensorRole::HotExpertGate, e, i_dim, h_dim, 100 + e as usize, 0.006);
        push(0, HotTensorRole::HotExpertUp, e, i_dim, h_dim, 200 + e as usize, 0.006);
        push(0, HotTensorRole::HotExpertDown, e, h_dim, i_dim, 300 + e as usize, 0.006);
    }

    // Layer 1: GQA
    push(1, HotTensorRole::LayerAttnNorm, 0, 1, h_dim, 21, 0.015);
    push(1, HotTensorRole::LayerPostAttnNorm, 0, 1, h_dim, 22, 0.015);
    push(1, HotTensorRole::GqaQProj, 0, gqa_attn_dim, h_dim, 23, 0.008);
    push(1, HotTensorRole::GqaQGateProj, 0, gqa_attn_dim, h_dim, 24, 0.008);
    push(1, HotTensorRole::GqaKProj, 0, gqa_kv_dim, h_dim, 25, 0.008);
    push(1, HotTensorRole::GqaVProj, 0, gqa_kv_dim, h_dim, 26, 0.008);
    push(1, HotTensorRole::GqaQNorm, 0, 1, head_dim, 27, 0.02);
    push(1, HotTensorRole::GqaKNorm, 0, 1, head_dim, 28, 0.02);
    push(1, HotTensorRole::GqaOProj, 0, h_dim, gqa_attn_dim, 29, 0.008);
    push(1, HotTensorRole::MoeRouterGate, 0, experts, h_dim, 30, 0.015);
    for e in 0..experts as u32 {
        push(1, HotTensorRole::HotExpertGate, e, i_dim, h_dim, 400 + e as usize, 0.006);
        push(1, HotTensorRole::HotExpertUp, e, i_dim, h_dim, 500 + e as usize, 0.006);
        push(1, HotTensorRole::HotExpertDown, e, h_dim, i_dim, 600 + e as usize, 0.006);
    }

    push(HOT_LAYER_GLOBAL, HotTensorRole::FinalNorm, 0, 1, h_dim, 700, 0.02);
    push(HOT_LAYER_GLOBAL, HotTensorRole::LmHead, 0, vocab_size, h_dim, 701, 0.008);
    push(HOT_LAYER_GLOBAL, HotTensorRole::TokenEmbed, 0, vocab_size, h_dim, 702, 0.015);

    let align_up = |n: usize| (n + HOT_PAYLOAD_ALIGN - 1) & !(HOT_PAYLOAD_ALIGN - 1);
    let mut cursor = align_up(HOT_WEIGHTS_HEADER_SIZE + pending.len() * HOT_TENSOR_DESCRIPTOR_SIZE);
    let mut descs = Vec::with_capacity(pending.len());
    let mut chunks: Vec<(usize, Vec<u8>)> = Vec::with_capacity(pending.len());
    for p in pending {
        let off = cursor;
        let len = p.data.len();
        let crc = compute_hot_tensor_payload_crc32c(&p.data, &[]);
        descs.push(HotTensorDescriptor::new(
            p.layer_idx,
            p.role,
            HotTensorDtype::F32,
            p.expert_id,
            p.rows,
            p.cols,
            off as u64,
            len as u64,
            0,
            0,
            crc,
        ));
        chunks.push((off, p.data));
        cursor = align_up(off + len);
    }
    let mut image = vec![0u8; cursor];
    for (off, data) in chunks {
        image[off..off + data.len()].copy_from_slice(&data);
    }
    let header = HotWeightsHeader::new(
        vocab_size as u32,
        2, // num_layers
        2, // deltanet_stride -> layer 0 DeltaNet, layer 1 GQA
        h_dim as u32,
        i_dim as u32,
        num_heads as u16,
        num_kv_heads as u16,
        head_dim as u16,
        64,
        delta_k_heads as u16,
        delta_v_heads as u16,
        delta_head_dim as u16,
        conv_k as u16,
        experts as u16,
        top_k as u16,
        10_000.0,
        1,
        descs.len() as u32,
    );
    image[..HOT_WEIGHTS_HEADER_SIZE].copy_from_slice(&header.to_le_bytes());
    for (i, d) in descs.iter().enumerate() {
        let off = HOT_WEIGHTS_HEADER_SIZE + i * HOT_TENSOR_DESCRIPTOR_SIZE;
        image[off..off + HOT_TENSOR_DESCRIPTOR_SIZE].copy_from_slice(&d.to_le_bytes());
    }
    image
}

fn build_minimal_dhvis001_image(cfg: VisionOracleConfig) -> (Vec<u8>, RgbImage) {
    let weights = VisionOracleWeights::new_synthetic(cfg, 42);
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let out_h = cfg.out_hidden_size;
    let patch_in = cfg.patch_input_dim();
    let merge_h = cfg.merger_hidden_dim();
    let merger_norm_dim = if cfg.use_postshuffle_norm { merge_h } else { h };

    struct Entry {
        layer_idx: u16,
        role: VisionTensorRole,
        rows: u32,
        cols: u32,
        data: Vec<u8>,
    }
    let mut entries: Vec<Entry> = Vec::new();
    let mut push = |l: u16, r: VisionTensorRole, rows: usize, cols: usize, vals: &[f32]| {
        entries.push(Entry {
            layer_idx: l,
            role: r,
            rows: rows as u32,
            cols: cols as u32,
            data: f32s_to_le(vals),
        });
    };
    push(VISION_LAYER_GLOBAL, VisionTensorRole::PatchEmbedProjWeight, h, patch_in, &weights.patch_embed_proj_weight);
    push(VISION_LAYER_GLOBAL, VisionTensorRole::PatchEmbedProjBias, 1, h, &weights.patch_embed_proj_bias);
    push(VISION_LAYER_GLOBAL, VisionTensorRole::PosEmbedWeight, cfg.num_position_embeddings, h, &weights.pos_embed_weight);
    for (idx, blk) in weights.blocks.iter().enumerate() {
        let l = idx as u16;
        push(l, VisionTensorRole::BlockNorm1Weight, 1, h, &blk.norm1_weight);
        push(l, VisionTensorRole::BlockNorm1Bias, 1, h, &blk.norm1_bias);
        push(l, VisionTensorRole::BlockAttnQkvWeight, 3 * h, h, &blk.attn_qkv_weight);
        push(l, VisionTensorRole::BlockAttnQkvBias, 1, 3 * h, &blk.attn_qkv_bias);
        push(l, VisionTensorRole::BlockAttnProjWeight, h, h, &blk.attn_proj_weight);
        push(l, VisionTensorRole::BlockAttnProjBias, 1, h, &blk.attn_proj_bias);
        push(l, VisionTensorRole::BlockNorm2Weight, 1, h, &blk.norm2_weight);
        push(l, VisionTensorRole::BlockNorm2Bias, 1, h, &blk.norm2_bias);
        push(l, VisionTensorRole::BlockMlpFc1Weight, inter, h, &blk.mlp_fc1_weight);
        push(l, VisionTensorRole::BlockMlpFc1Bias, 1, inter, &blk.mlp_fc1_bias);
        push(l, VisionTensorRole::BlockMlpFc2Weight, h, inter, &blk.mlp_fc2_weight);
        push(l, VisionTensorRole::BlockMlpFc2Bias, 1, h, &blk.mlp_fc2_bias);
    }
    push(VISION_LAYER_GLOBAL, VisionTensorRole::MergerNormWeight, 1, merger_norm_dim, &weights.merger_norm_weight);
    push(VISION_LAYER_GLOBAL, VisionTensorRole::MergerNormBias, 1, merger_norm_dim, &weights.merger_norm_bias);
    push(VISION_LAYER_GLOBAL, VisionTensorRole::MergerLinearFc1Weight, merge_h, merge_h, &weights.merger_fc1_weight);
    push(VISION_LAYER_GLOBAL, VisionTensorRole::MergerLinearFc1Bias, 1, merge_h, &weights.merger_fc1_bias);
    push(VISION_LAYER_GLOBAL, VisionTensorRole::MergerLinearFc2Weight, out_h, merge_h, &weights.merger_fc2_weight);
    push(VISION_LAYER_GLOBAL, VisionTensorRole::MergerLinearFc2Bias, 1, out_h, &weights.merger_fc2_bias);

    let align_up = |n: usize| (n + 63) & !63;
    let mut cursor = align_up(VISION_WEIGHTS_HEADER_SIZE + entries.len() * VISION_TENSOR_DESCRIPTOR_SIZE);
    let mut descs = Vec::with_capacity(entries.len());
    let mut chunks = Vec::with_capacity(entries.len());
    for e in entries {
        let off = cursor;
        let len = e.data.len();
        let crc = crc32c(&e.data);
        descs.push(VisionTensorDescriptor::new(
            e.layer_idx,
            e.role,
            HotTensorDtype::F32,
            e.rows,
            e.cols,
            off as u64,
            len as u64,
            0,
            0,
            crc,
        ));
        chunks.push((off, e.data));
        cursor = align_up(off + len);
    }
    let flags = if cfg.use_postshuffle_norm { VISION_FLAG_USE_POSTSHUFFLE_NORM } else { 0 };
    let hdr = VisionWeightsHeader::new(
        cfg.depth as u16,
        cfg.num_heads as u16,
        cfg.hidden_size as u32,
        cfg.intermediate_size as u32,
        cfg.out_hidden_size as u32,
        cfg.num_position_embeddings as u32,
        cfg.in_channels as u16,
        cfg.patch_size as u16,
        cfg.temporal_patch_size as u16,
        cfg.spatial_merge_size as u16,
        QWEN36_VISION_START_TOKEN_ID,
        QWEN36_VISION_END_TOKEN_ID,
        QWEN36_IMAGE_TOKEN_ID,
        flags,
        descs.len() as u32,
    );
    let mut blob = vec![0u8; cursor];
    blob[..VISION_WEIGHTS_HEADER_SIZE].copy_from_slice(&hdr.to_le_bytes());
    for (i, d) in descs.iter().enumerate() {
        let off = VISION_WEIGHTS_HEADER_SIZE + i * VISION_TENSOR_DESCRIPTOR_SIZE;
        blob[off..off + VISION_TENSOR_DESCRIPTOR_SIZE].copy_from_slice(&d.to_le_bytes());
    }
    for (off, data) in chunks {
        blob[off..off + data.len()].copy_from_slice(&data);
    }
    let w = cfg.patch_size * cfg.spatial_merge_size * 2;
    let img_h = cfg.patch_size * cfg.spatial_merge_size * 2;
    let img = RgbImage::deterministic_test_pattern(w, img_h, 42);
    (blob, img)
}

#[test]
fn test_v37_iq4_xs_prmt_warp_lut_zero_const_bank_and_0ulp_parity_m1_to_m12() {
    // 1. Static PTX proof: ZERO `ld.const.u8`, ZERO `c_iq4_lut`, ZERO `.const`, uses `prmt.b32` LUT!
    for (name, ptx_bytes) in [
        ("IQ4_XS_GEMV", IQ4_XS_GEMV_Q24_40_F32_PTX),
        ("Q4_2D_GU", Q4_2D_GATE_UP_SWIGLU_F32_PTX),
        ("Q4_2D_DOWN", Q4_2D_DOWN_Q24_40_ADD_PTX),
        ("Q4_SHORTLIST", Q4_SHORTLIST_GEMM_Q24_40_F32_PTX),
        ("Q4_GROUPED_GU", Q4_GROUPED_GATE_UP_SWIGLU_F32_PTX),
        ("Q4_GROUPED_DOWN", Q4_GROUPED_DOWN_Q24_40_ADD_PTX),
    ] {
        let ptx = std::str::from_utf8(ptx_bytes).expect("utf8 PTX");
        assert!(!ptx.contains("ld.const.u8"), "{name} must have ZERO ld.const.u8 stalls");
        assert!(!ptx.contains("c_iq4_lut"), "{name} must have ZERO c_iq4_lut const tables");
        assert!(!ptx.contains(".const"), "{name} must have ZERO .const declarations");
        assert!(ptx.contains("prmt.b32"), "{name} must use register-resident prmt.b32 LUT");
        for word in IQ4_NL_LUT_WORDS_U32 {
            let hex = format!("0x{word:08X}");
            assert!(ptx.contains(&hex), "{name} missing hoisted IQ4 LUT word {hex}");
        }
    }

    // 2. Exhaustive 256-byte (all 16x16 nibble pairs) check against ggml kvalues_iq4nl!
    let expected_ggml: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    for b0 in 0..=255u32 {
        let b1 = (b0.wrapping_mul(73).wrapping_add(19)) & 0xFF;
        let b2 = (b0.wrapping_mul(137).wrapping_add(41)) & 0xFF;
        let b3 = (b0.wrapping_mul(199).wrapping_add(83)) & 0xFF;
        let packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        let (lo_w, hi_w) = iq4_xs_unpack_prmt_lut_u32(packed);
        for lane in 0..4usize {
            let byte = ((packed >> (lane * 8)) & 0xFF) as usize;
            let exp_lo = expected_ggml[byte & 0x0F];
            let exp_hi = expected_ggml[byte >> 4];
            let got_lo = ((lo_w >> (lane * 8)) & 0xFF) as u8 as i8;
            let got_hi = ((hi_w >> (lane * 8)) & 0xFF) as u8 as i8;
            assert_eq!(got_lo, exp_lo, "lo nibble mismatch byte={byte:#04x}");
            assert_eq!(got_hi, exp_hi, "hi nibble mismatch byte={byte:#04x}");
        }
    }

    // 3. 0-ULP parity across M in {1, 4, 7, 12} on SimHotCortex vs exact Q24.40 reference!
    let mut cortex = SimHotCortex::new(4).expect("SimHotCortex");
    cortex.wake_p0_if_needed().unwrap();
    load_builtin_hot_kernels(&mut cortex).unwrap();

    let rows = 16usize;
    let cols = 512usize;
    let num_blocks = cols / Q4_SUPERBLOCK_WEIGHTS;
    let q8_stride = num_blocks * Q8_1_BLOCK_BYTES;
    let w_f32 = det_f32(77, rows * cols, 0.015);
    let x_f32 = det_f32(99, MAX_BATCH_M * cols, 0.02);
    let mut x_q8 = vec![0u8; MAX_BATCH_M * q8_stride];
    for m in 0..MAX_BATCH_M {
        quantize_f32_slice_to_q8_1(&x_f32[m * cols..(m + 1) * cols], &mut x_q8[m * q8_stride..(m + 1) * q8_stride])
            .unwrap();
    }

    for quant in [WeightQuantKind::Iq4Xs, WeightQuantKind::Q4K] {
        let sb_bytes = quant.superblock_bytes().expect("q4 sb_bytes");
        let w_q4 = quantize_f32_matrix_q4(quant, &w_f32, rows, cols).unwrap();
        let w_buf = cortex.alloc_device_buffer(w_q4.len()).unwrap();
        let x_buf = cortex.alloc_device_buffer(x_q8.len()).unwrap();
        let y_buf = cortex.alloc_device_buffer(MAX_BATCH_M * rows * 4).unwrap();
        cortex.upload_device_buffer(w_buf, 0, &w_q4).unwrap();
        cortex.upload_device_buffer(x_buf, 0, &x_q8).unwrap();

        for m_width in [1usize, 4, 7, MAX_BATCH_M] {
            launch_q4_gemv_q24_40_f32(
                &mut cortex, quant, w_buf, 0, x_buf, 0, y_buf, 0, rows, cols, m_width, q8_stride, rows, 0,
            )
            .expect("launch_q4_gemv_q24_40_f32");
            let mut raw = vec![0u8; m_width * rows * 4];
            cortex.download_device_buffer(y_buf, 0, &mut raw).unwrap();
            let got = le_to_f32s(&raw);
            let row_stride_bytes = num_blocks * sb_bytes;
            for m in 0..m_width {
                let x_row = &x_q8[m * q8_stride..(m + 1) * q8_stride];
                for r in 0..rows {
                    let w_row = &w_q4[r * row_stride_bytes..(r + 1) * row_stride_bytes];
                    let ref_val = q24_40_to_f32(q4_row_dot_q24_40_exact(quant, w_row, x_row, num_blocks));
                    assert_eq!(
                        got[m * rows + r].to_bits(),
                        ref_val.to_bits(),
                        "{quant:?} M={m_width} tok={m} row={r} 0-ULP mismatch"
                    );
                }
            }
        }
        cortex.free_device_buffer(w_buf).unwrap();
        cortex.free_device_buffer(x_buf).unwrap();
        cortex.free_device_buffer(y_buf).unwrap();
    }
    assert_eq!(cortex.allocated_device_bytes(), 0);
}

#[test]
fn test_v37_expert_grouped_dedup_q4_2d_m1_to_m12_0ulp_and_read_reduction() {
    // 1. Planner dedup reduction check for M=12, K=8 (96 pairs across 12 unique experts -> 8x dedup!)
    let mut routed_pairs: Vec<(usize, u32, f32)> = Vec::with_capacity(MAX_BATCH_M * 8);
    for m in 0..MAX_BATCH_M {
        for k in 0..8usize {
            let eid = ((m + k) % 12) as u32;
            routed_pairs.push((m, eid, 0.125 + (k as f32) * 0.01));
        }
    }
    let groups = group_routed_experts_dedup(&routed_pairs, MAX_BATCH_M);
    assert_eq!(groups.len(), 12, "96 pairs over 12 shared experts MUST collapse to 12 unique groups");
    assert!(groups.len() < routed_pairs.len());
    for g in &groups {
        assert_eq!(g.token_bitmask.count_ones(), 8);
    }

    // 2. Direct grouped PTX kernel vs reference exact Q24.40 parity for IQ4_XS and Q4_K at M=1..12!
    let mut cortex = SimHotCortex::new(4).expect("SimHotCortex");
    cortex.wake_p0_if_needed().unwrap();
    load_builtin_hot_kernels(&mut cortex).unwrap();

    let h_dim = 256usize;
    let i_dim = 256usize;
    let q8_h_stride = (h_dim / Q4_SUPERBLOCK_WEIGHTS) * Q8_1_BLOCK_BYTES;
    let q8_i_stride = (i_dim / Q4_SUPERBLOCK_WEIGHTS) * Q8_1_BLOCK_BYTES;
    let x_f32 = det_f32(33, MAX_BATCH_M * h_dim, 0.02);
    let mut x_q8 = vec![0u8; MAX_BATCH_M * q8_h_stride];
    for m in 0..MAX_BATCH_M {
        quantize_f32_slice_to_q8_1(&x_f32[m * h_dim..(m + 1) * h_dim], &mut x_q8[m * q8_h_stride..(m + 1) * q8_h_stride])
            .unwrap();
    }

    for quant in [WeightQuantKind::Iq4Xs, WeightQuantKind::Q4K] {
        let num_experts = 4usize;
        let experts: Vec<(Vec<u8>, ColdExpertQ4FfnHeader)> = (0..num_experts)
            .map(|e| build_q4ff_expert_slice(h_dim, i_dim, quant, 500 + e * 17))
            .collect();
        let mut exp_bufs = Vec::with_capacity(num_experts);
        for (slice, _) in &experts {
            let b = cortex.alloc_device_buffer(slice.len()).unwrap();
            cortex.upload_device_buffer(b, 0, slice).unwrap();
            exp_bufs.push(b);
        }
        let x_buf = cortex.alloc_device_buffer(x_q8.len()).unwrap();
        cortex.upload_device_buffer(x_buf, 0, &x_q8).unwrap();

        for m_width in [1usize, 4, 8, MAX_BATCH_M] {
            let mut pairs = Vec::new();
            for m in 0..m_width {
                pairs.push((m, (m % num_experts) as u32, 0.6));
                pairs.push((m, ((m + 1) % num_experts) as u32, 0.4));
            }
            let plan = group_routed_experts_dedup(&pairs, m_width);
            if m_width > 2 {
                assert!(plan.len() < pairs.len(), "shared experts MUST deduplicate reads");
            }
            let ng = plan.len();
            let total_slots: usize = plan.iter().map(|g| g.token_bitmask.count_ones() as usize).sum();

            let gate_ptrs = cortex.alloc_device_buffer(ng * 8).unwrap();
            let up_ptrs = cortex.alloc_device_buffer(ng * 8).unwrap();
            let down_ptrs = cortex.alloc_device_buffer(ng * 8).unwrap();
            let bm_buf = cortex.alloc_device_buffer(ng * 4).unwrap();
            let ps_buf = cortex.alloc_device_buffer(ng * MAX_BATCH_M * 4).unwrap();
            let rw_buf = cortex.alloc_device_buffer(ng * MAX_BATCH_M * 4).unwrap();
            let act_f32_buf = cortex.alloc_device_buffer(total_slots * i_dim * 4).unwrap();
            let act_q8_buf = cortex.alloc_device_buffer(total_slots * q8_i_stride).unwrap();
            let acc_buf = cortex.alloc_device_buffer(m_width * h_dim * 8).unwrap();

            let mut gp = Vec::with_capacity(ng);
            let mut up = Vec::with_capacity(ng);
            let mut dp = Vec::with_capacity(ng);
            let mut bm_bytes = Vec::with_capacity(ng * 4);
            let mut ps_bytes = Vec::with_capacity(ng * MAX_BATCH_M * 4);
            let mut rw_bytes = Vec::with_capacity(ng * MAX_BATCH_M * 4);
            let sb_bytes = quant.superblock_bytes().expect("q4 sb_bytes");
            let gu_bytes = i_dim * (h_dim / Q4_SUPERBLOCK_WEIGHTS) * sb_bytes;
            let dn_bytes = h_dim * (i_dim / Q4_SUPERBLOCK_WEIGHTS) * sb_bytes;
            for g in &plan {
                let e = g.expert_id as usize;
                let hdr = experts[e].1;
                gp.push((exp_bufs[e], hdr.gate_blocks_offset as usize, gu_bytes));
                up.push((exp_bufs[e], hdr.up_blocks_offset as usize, gu_bytes));
                dp.push((exp_bufs[e], hdr.down_blocks_offset as usize, dn_bytes));
                bm_bytes.extend_from_slice(&u32::from(g.token_bitmask).to_le_bytes());
                for &s in &g.pair_slots {
                    ps_bytes.extend_from_slice(&u32::from(s).to_le_bytes());
                }
                for &w in &g.router_weights {
                    rw_bytes.extend_from_slice(&w.to_le_bytes());
                }
            }
            cortex.stage_typed_ptr_table_async(gate_ptrs, 0, &gp, 0).unwrap();
            cortex.stage_typed_ptr_table_async(up_ptrs, 0, &up, 0).unwrap();
            cortex.stage_typed_ptr_table_async(down_ptrs, 0, &dp, 0).unwrap();
            cortex.upload_device_buffer(bm_buf, 0, &bm_bytes).unwrap();
            cortex.upload_device_buffer(ps_buf, 0, &ps_bytes).unwrap();
            cortex.upload_device_buffer(rw_buf, 0, &rw_bytes).unwrap();

            launch_q4_grouped_gate_up_swiglu_f32(
                &mut cortex, gate_ptrs, 0, up_ptrs, 0, x_buf, 0, bm_buf, 0, ps_buf, 0, act_f32_buf, 0,
                i_dim, h_dim, ng, q8_h_stride, quant, i_dim, m_width, 0,
            )
            .unwrap();
            launch_quantize_q8_1_f32(
                &mut cortex, act_f32_buf, 0, act_q8_buf, 0, i_dim, total_slots, i_dim, q8_i_stride, 0,
            )
            .unwrap();
            launch_q4_grouped_down_q24_40_add(
                &mut cortex, down_ptrs, 0, act_q8_buf, 0, bm_buf, 0, ps_buf, 0, rw_buf, 0, acc_buf, 0,
                h_dim, i_dim, ng, q8_i_stride, quant, h_dim, m_width, 0,
            )
            .unwrap();

            let mut acc_raw = vec![0u8; m_width * h_dim * 8];
            cortex.download_device_buffer(acc_buf, 0, &mut acc_raw).unwrap();
            let got_q24 = le_to_i64s(&acc_raw);

            // Compare against both grouped reference AND naive per-pair reference (0-LSB exact!).
            let mut expert_map: BTreeMap<u32, (ColdExpertQ4FfnHeader, Vec<u8>)> = BTreeMap::new();
            for (eid, (slice, hdr)) in experts.iter().enumerate() {
                expert_map.insert(eid as u32, (*hdr, slice.clone()));
            }
            let mut ref_grouped = vec![0i64; m_width * h_dim];
            eval_q4_grouped_dedup_q24_40_reference(
                &plan,
                &expert_map,
                &x_q8[..m_width * q8_h_stride],
                q8_h_stride,
                h_dim,
                i_dim,
                m_width,
                &mut ref_grouped,
            )
            .unwrap();
            let mut ref_naive = vec![0i64; m_width * h_dim];
            for &(m, eid, rw) in &pairs {
                let (ref s, h) = experts[eid as usize];
                eval_q4_expert_into_q24_40_exact(
                    &h,
                    s,
                    &x_q8[m * q8_h_stride..(m + 1) * q8_h_stride],
                    rw,
                    &mut ref_naive[m * h_dim..(m + 1) * h_dim],
                )
                .unwrap();
            }
            assert_eq!(got_q24, ref_grouped, "{quant:?} M={m_width} grouped PTX != grouped ref");
            assert_eq!(got_q24, ref_naive, "{quant:?} M={m_width} grouped PTX != naive Q24.40 (0-LSB)");

            for b in [gate_ptrs, up_ptrs, down_ptrs, bm_buf, ps_buf, rw_buf, act_f32_buf, act_q8_buf, acc_buf] {
                cortex.free_device_buffer(b).unwrap();
            }
        }
        cortex.free_device_buffer(x_buf).unwrap();
        for b in exp_bufs {
            cortex.free_device_buffer(b).unwrap();
        }
    }

    // 3. End-to-end HotGpuModelRuntime M=12, K=8 (96 pairs -> 12 unique experts) dedup stats proof!
    let img = build_hybrid_hot_image(256, 256, 16, 8);
    let mut rt = HotGpuModelRuntime::load_from_bytes_with_options(
        &mut cortex, &img, 32, true, DeltaNetSlotBStorageMode::Fp16,
    )
    .unwrap();
    let slots = rt
        .init_elastic_q4_expert_cache(&mut cortex, WeightQuantKind::Iq4Xs, 4 * 1024 * 1024, 1)
        .unwrap();
    assert!(slots >= 12);
    for e in 0..12u32 {
        let (q4_slice, _) = build_q4ff_expert_slice(256, 256, WeightQuantKind::Iq4Xs, 900 + e as usize);
        assert!(rt.evict_or_upload_q4_expert_global(&mut cortex, 0, e, &q4_slice, 10, None).unwrap());
    }
    let h_in = det_f32(15, MAX_BATCH_M * 256, 0.02);
    let h_refs: Vec<&[f32]> = (0..MAX_BATCH_M).map(|m| &h_in[m * 256..(m + 1) * 256]).collect();
    let pos_thws: Vec<[u32; 3]> = (0..MAX_BATCH_M as u32).map(|p| [p, p, p]).collect();
    rt.begin_token_batch_on_device(&mut cortex, &h_refs, &pos_thws, MAX_BATCH_M).unwrap();
    let mut topk_ids = [[0u32; 16]; MAX_BATCH_M];
    let mut topk_w = [[0.0f32; 16]; MAX_BATCH_M];
    let mut disp = [0.0f32; MAX_BATCH_M];
    rt.run_layer_attn_and_router_topk_batch_on_device(
        &mut cortex, 0, 0, MAX_BATCH_M, 8, &mut topk_ids, &mut topk_w, &mut disp,
    )
    .unwrap();
    let per_tok_vecs: Vec<Vec<(u32, f32)>> = (0..MAX_BATCH_M)
        .map(|m| (0..8usize).map(|k| (((m + k) % 12) as u32, 0.125)).collect())
        .collect();
    let per_tok_refs: Vec<&[(u32, f32)]> = per_tok_vecs.iter().map(|v| v.as_slice()).collect();
    rt.reset_q4_grouped_dedup_stats();
    rt.enqueue_layer_gpu_experts_2d_q24_40_on_device(&mut cortex, 0, MAX_BATCH_M, &per_tok_refs, false)
        .unwrap();
    let stats = rt.q4_grouped_dedup_stats();
    assert_eq!(stats.naive_expert_reads, 96, "M=12 * K=8 = 96 naive reads");
    assert_eq!(stats.unique_expert_reads, 12, "deduplicated reads MUST equal 12 unique experts");
    assert!(
        stats.dedup_read_ratio() <= 0.125 + 1e-6,
        "12/96 = 0.125 unique/naive read ratio expected, got {}",
        stats.dedup_read_ratio()
    );
    assert_eq!(stats.saved_expert_reads(), 84);

    rt.release(&mut cortex).unwrap();
    assert_eq!(cortex.allocated_device_bytes(), 0);
}

#[test]
fn test_v37_max_batch_m12_specla_deltanet_rollback_hc4_q8_1_and_qsa_rht() {
    assert_eq!(MAX_BATCH_M, 12);
    let mut cortex = SimHotCortex::new(4).expect("SimHotCortex");
    cortex.wake_p0_if_needed().unwrap();
    load_builtin_hot_kernels(&mut cortex).unwrap();

    // 1. SpecLA Gated DeltaNet M=12 forward + rollback to k in {1, 3, 7, 12} vs step-by-step M=1!
    let img = build_hybrid_hot_image(256, 256, 4, 2);
    let seq_tokens: Vec<Vec<f32>> = (0..13).map(|t| det_f32(1000 + t * 13, 256, 0.02)).collect();

    for mode in [DeltaNetSlotBStorageMode::F32, DeltaNetSlotBStorageMode::Fp16] {
        for k_accept in [1usize, 3, 7, 12] {
            // Reference: step-by-step M=1 for k_accept tokens, then probe token index `k_accept`.
            let mut rt_ref = HotGpuModelRuntime::load_from_bytes_with_options(
                &mut cortex, &img, 32, false, DeltaNetSlotBStorageMode::F32,
            )
            .unwrap();
            let mut topk_ids = [[0u32; 16]; MAX_BATCH_M];
            let mut topk_w = [[0.0f32; 16]; MAX_BATCH_M];
            let mut disp = [0.0f32; MAX_BATCH_M];
            for pos in 0..=k_accept {
                rt_ref.begin_token_batch_on_device(&mut cortex, &[&seq_tokens[pos]], &[[pos as u32; 3]], 1).unwrap();
                for l in 0..2 {
                    rt_ref.run_layer_attn_and_router_topk_batch_on_device(
                        &mut cortex, l, pos, 1, 2, &mut topk_ids, &mut topk_w, &mut disp,
                    ).unwrap();
                    let fixed = [(0u32, 0.55f32), (1u32, 0.45f32)];
                    rt_ref.enqueue_layer_gpu_experts_2d_q24_40_on_device(&mut cortex, l, 1, &[&fixed[..]], false).unwrap();
                    rt_ref.enqueue_commit_layer_q24_40_on_device(&mut cortex, l, 1, None, 0).unwrap();
                }
            }
            let mut ref_probe = vec![0.0f32; 256];
            rt_ref.download_hidden_batch_on_device(&mut cortex, 1, &mut [&mut ref_probe[..]]).unwrap();
            rt_ref.release(&mut cortex).unwrap();

            // SpecLA M=12 batch at pos=0 -> rollback to k_accept -> run probe token at pos=k_accept.
            let mut rt_spec = HotGpuModelRuntime::load_from_bytes_with_options(
                &mut cortex, &img, 32, false, mode,
            )
            .unwrap();
            let batch_refs: Vec<&[f32]> = (0..MAX_BATCH_M).map(|m| seq_tokens[m].as_slice()).collect();
            let batch_pos: Vec<[u32; 3]> = (0..MAX_BATCH_M as u32).map(|p| [p, p, p]).collect();
            rt_spec.begin_token_batch_on_device(&mut cortex, &batch_refs, &batch_pos, MAX_BATCH_M).unwrap();
            let fixed_pair = [(0u32, 0.55f32), (1u32, 0.45f32)];
            let fixed_batch: Vec<&[(u32, f32)]> = vec![&fixed_pair[..]; MAX_BATCH_M];
            for l in 0..2 {
                rt_spec.run_layer_attn_and_router_topk_batch_on_device(
                    &mut cortex, l, 0, MAX_BATCH_M, 2, &mut topk_ids, &mut topk_w, &mut disp,
                ).unwrap();
                rt_spec.enqueue_layer_gpu_experts_2d_q24_40_on_device(&mut cortex, l, MAX_BATCH_M, &fixed_batch, false).unwrap();
                rt_spec.enqueue_commit_layer_q24_40_on_device(&mut cortex, l, MAX_BATCH_M, None, 0).unwrap();
            }
            rt_spec.commit_speculative_deltanet_step_on_device(&mut cortex, MAX_BATCH_M, k_accept).unwrap();

            // Probe next token at `pos = k_accept` to verify recurrent DeltaNet + GQA KV state!
            rt_spec.begin_token_batch_on_device(
                &mut cortex, &[&seq_tokens[k_accept]], &[[k_accept as u32; 3]], 1,
            ).unwrap();
            for l in 0..2 {
                rt_spec.run_layer_attn_and_router_topk_batch_on_device(
                    &mut cortex, l, k_accept, 1, 2, &mut topk_ids, &mut topk_w, &mut disp,
                ).unwrap();
                rt_spec.enqueue_layer_gpu_experts_2d_q24_40_on_device(&mut cortex, l, 1, &[&fixed_pair[..]], false).unwrap();
                rt_spec.enqueue_commit_layer_q24_40_on_device(&mut cortex, l, 1, None, 0).unwrap();
            }
            let mut spec_probe = vec![0.0f32; 256];
            rt_spec.download_hidden_batch_on_device(&mut cortex, 1, &mut [&mut spec_probe[..]]).unwrap();
            rt_spec.release(&mut cortex).unwrap();

            let max_diff = ref_probe
                .iter()
                .zip(spec_probe.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_ref = ref_probe.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            let rel_err = max_diff / max_ref;
            let (dot, na, nb) = ref_probe.iter().zip(spec_probe.iter()).fold(
                (0.0f64, 0.0f64, 0.0f64),
                |(d, a2, b2), (&a, &b)| {
                    (d + f64::from(a) * f64::from(b), a2 + f64::from(a) * f64::from(a), b2 + f64::from(b) * f64::from(b))
                },
            );
            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-18);
            match (mode, k_accept) {
                (DeltaNetSlotBStorageMode::F32, _) => {
                    assert!(max_diff <= 1e-5, "F32 k={k_accept} max_diff={max_diff}");
                }
                (DeltaNetSlotBStorageMode::Fp16, 12) => {
                    assert!(max_diff <= 1e-5, "Fp16 tau==M must skip FP16 unpack: max_diff={max_diff}");
                }
                (DeltaNetSlotBStorageMode::Fp16, _) => {
                    assert!(
                        rel_err <= 2.5e-3 && cos > 0.99999,
                        "Fp16 k={k_accept} rel_err={rel_err} max_diff={max_diff} max_ref={max_ref} cos={cos}"
                    );
                }
            }
        }
    }

    // 2. Fused Qwen4 HC4 pre_mix + Q8_1 epilogue 0-ULP parity at M=12!
    let hc_count = 4usize;
    let h_dim = 256usize;
    let q8_stride = (h_dim / Q4_SUPERBLOCK_WEIGHTS) * Q8_1_BLOCK_BYTES;
    let hc_g = det_f32(41, MAX_BATCH_M * hc_count * h_dim, 0.03);
    let hc_norm = det_f32(42, MAX_BATCH_M * hc_count * h_dim, 0.03);
    let b_g = cortex.alloc_device_buffer(hc_g.len() * 4).unwrap();
    let b_n = cortex.alloc_device_buffer(hc_norm.len() * 4).unwrap();
    let b_x = cortex.alloc_device_buffer(MAX_BATCH_M * h_dim * 4).unwrap();
    let b_q = cortex.alloc_device_buffer(MAX_BATCH_M * q8_stride).unwrap();
    cortex.upload_device_buffer(b_g, 0, &f32s_to_le(&hc_g)).unwrap();
    cortex.upload_device_buffer(b_n, 0, &f32s_to_le(&hc_norm)).unwrap();
    launch_fused_hc4_pre_mix_q8_1_f32(
        &mut cortex, b_g, 0, b_n, 0, b_x, 0, b_q, 0, MAX_BATCH_M, hc_count, h_dim, q8_stride, 0,
    )
    .unwrap();
    let mut got_x_raw = vec![0u8; MAX_BATCH_M * h_dim * 4];
    let mut got_q = vec![0u8; MAX_BATCH_M * q8_stride];
    cortex.download_device_buffer(b_x, 0, &mut got_x_raw).unwrap();
    cortex.download_device_buffer(b_q, 0, &mut got_q).unwrap();
    let got_x = le_to_f32s(&got_x_raw);
    let mut ref_x = vec![0.0f32; MAX_BATCH_M * h_dim];
    let mut ref_q = vec![0u8; MAX_BATCH_M * q8_stride];
    fused_hc4_pre_mix_q8_1_reference_f32(
        &hc_g, &hc_norm, &mut ref_x, &mut ref_q, MAX_BATCH_M, hc_count, h_dim, q8_stride,
    )
    .unwrap();
    for i in 0..ref_x.len() {
        assert_eq!(got_x[i].to_bits(), ref_x[i].to_bits(), "HC4 pre_mix f32 mismatch at {i}");
    }
    assert_eq!(got_q, ref_q, "HC4 pre_mix Q8_1 bytes MUST match bit-for-bit");
    for b in [b_g, b_n, b_x, b_q] {
        cortex.free_device_buffer(b).unwrap();
    }

    // 3. QSA indexer top-K sanity across M=12 batches (`seq_len = 16, top_k = 4`)
    let qsa_h = 2usize;
    let qsa_d = 4usize;
    let qsa_seq = 16usize;
    let qsa_tk = 4usize;
    let b_q = cortex.alloc_device_buffer(qsa_h * qsa_d * 4).unwrap();
    let b_k = cortex.alloc_device_buffer(qsa_seq * qsa_d * 4).unwrap();
    let b_w = cortex.alloc_device_buffer(qsa_h * 4).unwrap();
    let b_idx = cortex.alloc_device_buffer(qsa_seq * 4).unwrap();
    let b_cnt = cortex.alloc_device_buffer(4).unwrap();
    cortex.upload_device_buffer(b_q, 0, &f32s_to_le(&det_f32(88, qsa_h * qsa_d, 0.1))).unwrap();
    cortex.upload_device_buffer(b_k, 0, &f32s_to_le(&det_f32(89, qsa_seq * qsa_d, 0.1))).unwrap();
    cortex.upload_device_buffer(b_w, 0, &f32s_to_le(&vec![0.5f32; qsa_h])).unwrap();
    let qsa_spec = KernelLaunchSpec::single_layer_1d(BUILTIN_QSA_INDEXER_TOPK_F32_MODULE_ID, 1, 256, 0);
    for _m in 0..MAX_BATCH_M {
        cortex
            .launch_kernel_with_args(
                &qsa_spec,
                &[
                    KernelArg::DeviceBuffer { buffer_id: b_q, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_k, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_w, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_idx, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_cnt, byte_offset: 0 },
                    KernelArg::U32(qsa_seq as u32),
                    KernelArg::U32(qsa_h as u32),
                    KernelArg::U32(qsa_d as u32),
                    KernelArg::U32(qsa_tk as u32),
                    KernelArg::U32(qsa_seq as u32),
                ],
            )
            .unwrap();
    }
    let mut cnt_raw = [0u8; 4];
    cortex.download_device_buffer(b_cnt, 0, &mut cnt_raw).unwrap();
    assert!(u32::from_le_bytes(cnt_raw) > 0 && u32::from_le_bytes(cnt_raw) <= qsa_seq as u32);
    for b in [b_q, b_k, b_w, b_idx, b_cnt] {
        cortex.free_device_buffer(b).unwrap();
    }
    assert_eq!(cortex.allocated_device_bytes(), 0);
}

#[test]
fn test_v37_residency_bitmap_40x256_fastpath_and_gpu_sampler_stats16_parity() {
    assert_eq!(RESIDENCY_BITMAP_MAX_LAYERS, 256);
    assert_eq!(RESIDENCY_BITMAP_EXPERTS_PER_LAYER, 1024);
    assert_eq!(RESIDENCY_BITMAP_BYTES, 1280);
    assert_eq!(std::mem::size_of::<GpuSamplerStats16>(), GPU_SAMPLER_STATS16_BYTES);
    assert_eq!(std::mem::size_of::<GpuSamplerStats16>(), 16);
    assert_eq!(std::mem::size_of::<AllGpuFastPathFlag>(), ALL_GPU_FASTPATH_FLAG_BYTES);
    assert_eq!(std::mem::size_of::<AllGpuFastPathFlag>(), 16);

    // 1. Bitmap boundary coverage across default (40x256) and dynamic (48x512) geometries
    let mut bm = HotExpertResidencyBitmap::new();
    for l in [0usize, 19, 39] {
        for e in [0u32, 63, 64, 127, 128, 255] {
            assert!(!bm.is_resident(l, e));
            assert!(bm.update_residency_bitmap_bit(l, e, true).is_some());
            assert!(bm.is_resident(l, e));
        }
        assert!(bm.all_routed_experts_resident(l, &[0, 63, 64, 127, 128, 255]));
        assert!(!bm.all_routed_experts_resident(l, &[0, 63, 64, 127, 128, 254]));
        assert!(bm.update_residency_bitmap_bit(l, 255, false).is_some());
        assert!(!bm.all_routed_experts_resident(l, &[0, 255]));
    }
    assert!(bm.update_residency_bitmap_bit(40, 0, true).is_none());
    assert!(bm.update_residency_bitmap_bit(0, 256, true).is_none());

    let mut bm_wide = HotExpertResidencyBitmap::new_dynamic(48, 512).expect("48x512 bitmap");
    assert_eq!(bm_wide.words_per_layer(), 8);
    assert_eq!(bm_wide.byte_len(), 48 * 8 * 8);
    assert!(bm_wide.update_residency_bitmap_bit(47, 511, true).is_some());
    assert!(bm_wide.is_resident(47, 511));
    assert!(bm_wide.update_residency_bitmap_bit(48, 0, true).is_none());
    assert!(bm_wide.update_residency_bitmap_bit(0, 512, true).is_none());

    // 2. Live HotGpuModelRuntime GPU residency bitmap + PTX fast-path flag verification
    let mut cortex = SimHotCortex::new(4).expect("SimHotCortex");
    cortex.wake_p0_if_needed().unwrap();
    load_builtin_hot_kernels(&mut cortex).unwrap();
    let img = build_hybrid_hot_image(256, 256, 16, 8);
    let mut rt = HotGpuModelRuntime::load_from_bytes_with_options(
        &mut cortex, &img, 32, true, DeltaNetSlotBStorageMode::Fp16,
    )
    .unwrap();
    assert_eq!(rt.static_hot_expert_count(), 0);
    assert!(!rt.all_routed_experts_resident(0, &[0, 1, 2, 3, 4, 5, 6, 7]));

    rt.init_elastic_q4_expert_cache(&mut cortex, WeightQuantKind::Iq4Xs, 4 * 1024 * 1024, 1).unwrap();
    for e in 0..8u32 {
        let (q4, _) = build_q4ff_expert_slice(256, 256, WeightQuantKind::Iq4Xs, 2000 + e as usize);
        rt.evict_or_upload_q4_expert_global(&mut cortex, 0, e, &q4, 5, None).unwrap();
    }
    assert!(rt.all_routed_experts_resident(0, &[0, 1, 2, 3, 4, 5, 6, 7]));
    assert!(!rt.all_routed_experts_resident(0, &[0, 1, 2, 3, 4, 5, 6, 8]));

    // Populate router_topk_out with all-resident experts [0..8] across M=12 and invoke GPU PTX check!
    let h_in = det_f32(12, MAX_BATCH_M * 256, 0.02);
    let h_refs: Vec<&[f32]> = (0..MAX_BATCH_M).map(|m| &h_in[m * 256..(m + 1) * 256]).collect();
    let pos_thws: Vec<[u32; 3]> = (0..MAX_BATCH_M as u32).map(|p| [p, p, p]).collect();
    rt.begin_token_batch_on_device(&mut cortex, &h_refs, &pos_thws, MAX_BATCH_M).unwrap();
    let mut topk_ids = [[0u32; 16]; MAX_BATCH_M];
    let mut topk_w = [[0.0f32; 16]; MAX_BATCH_M];
    let mut disp = [0.0f32; MAX_BATCH_M];
    rt.run_layer_attn_and_router_topk_batch_on_device(
        &mut cortex, 0, 0, MAX_BATCH_M, 8, &mut topk_ids, &mut topk_w, &mut disp,
    )
    .unwrap();
    // Mark every routed expert in `topk_ids` resident -> GPU fast-path flag MUST return true!
    for row in &topk_ids {
        for &eid in &row[..8] {
            rt.update_residency_bitmap_bit(&mut cortex, 0, eid, true).unwrap();
        }
    }
    assert!(
        rt.check_layer_all_gpu_fastpath_on_device(&mut cortex, 0, MAX_BATCH_M, 8)
            .unwrap()
            .is_all_gpu()
    );
    // Clear one routed expert bit -> GPU fast-path flag MUST immediately return false!
    rt.update_residency_bitmap_bit(&mut cortex, 0, topk_ids[0][0], false).unwrap();
    assert!(
        !rt.check_layer_all_gpu_fastpath_on_device(&mut cortex, 0, MAX_BATCH_M, 8)
            .unwrap()
            .is_all_gpu()
    );
    rt.release(&mut cortex).unwrap();

    // 3. GpuSamplerStats16 (`16 B`) parity against exact f64 softmax (T = 0.0 and T > 0.0)
    let vocab = 256usize;
    let mut sampler = GpuParallelSampler::init(&mut cortex, vocab).unwrap();
    assert_eq!(
        sampler.init_alloc_bytes(),
        vocab * 8 + GPU_SAMPLER_STAGE_BYTES + GPU_SAMPLER_STATS16_BYTES
    );
    assert_eq!(sampler.post_init_alloc_bytes(), 0);
    let logits: Vec<f32> = (0..vocab)
        .map(|i| match i {
            5 => 4.2,
            19 => 3.6,
            77 => 2.9,
            133 => 2.1,
            _ => -4.5 + ((i % 11) as f32) * 0.1,
        })
        .collect();
    let l_buf = cortex.alloc_device_buffer(vocab * 4).unwrap();
    cortex.upload_device_buffer(l_buf, 0, &f32s_to_le(&logits)).unwrap();

    let ref_softmax_stats = |xs: &[f32], temp: f32, sampled_id: u32| -> (f32, f32, f32) {
        let inv_t = if temp > 1e-6 { 1.0 / f64::from(temp) } else { 1.0 };
        let scaled: Vec<f64> = xs.iter().map(|&v| f64::from(v) * inv_t).collect();
        let max_v = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = scaled.iter().map(|&v| (v - max_v).exp()).collect();
        let sum: f64 = exps.iter().sum();
        let mut top1 = 0.0f64;
        let mut ent = 0.0f64;
        for &e in &exps {
            let p = e / sum;
            if p > top1 {
                top1 = p;
            }
            if p > 0.0 {
                ent -= p * p.ln();
            }
        }
        let norm_ent = if xs.len() > 1 {
            (ent / (xs.len() as f64).ln()).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let sp = exps[sampled_id as usize] / sum;
        (top1 as f32, norm_ent as f32, sp as f32)
    };

    // Greedy (T = 0.0)
    let g_stats = sampler
        .sample_with_stats_from_device_logits(&mut cortex, l_buf, 0, &GpuSamplerParams::greedy(), 0)
        .unwrap();
    assert_eq!(g_stats.sampled_id, 5);
    let (r_top1, r_ent, r_sp) = ref_softmax_stats(&logits, 0.0, g_stats.sampled_id);
    assert!((g_stats.top1_prob - r_top1).abs() < 1e-5);
    assert!(
        (0.0..=1.0).contains(&g_stats.entropy) && (g_stats.entropy - r_ent).abs() < 1e-3,
        "normalized entropy mismatch: got={} ref={}",
        g_stats.entropy,
        r_ent
    );
    assert!((g_stats.sampled_prob - r_sp).abs() < 1e-5);
    assert_eq!(GpuSamplerStats16::from_le_bytes(g_stats.to_le_bytes()), g_stats);

    // Stochastic (T = 0.85, top_p = 0.95, min_p = 0.02)
    for seed in 1..=8u64 {
        let params = GpuSamplerParams::stochastic(0.85, 0.95, 0.02, 0xCAFE_0000 + seed);
        let s_stats = sampler
            .sample_with_stats_from_device_logits(&mut cortex, l_buf, 0, &params, 0)
            .unwrap();
        let (rt1, rent, rsp) = ref_softmax_stats(&logits, 0.85, s_stats.sampled_id);
        assert!((s_stats.top1_prob - rt1).abs() < 1e-5);
        assert!(
            (0.0..=1.0).contains(&s_stats.entropy) && (s_stats.entropy - rent).abs() < 1e-3,
            "normalized entropy mismatch (seed={seed}): got={} ref={}",
            s_stats.entropy,
            rent
        );
        assert!((s_stats.sampled_prob - rsp).abs() < 1e-5);
    }
    assert_eq!(sampler.post_init_alloc_bytes(), 0);
    cortex.free_device_buffer(l_buf).unwrap();
    sampler.release(&mut cortex).unwrap();
    assert_eq!(cortex.allocated_device_bytes(), 0);

    // Edge case: vocab == 1 must return normalized entropy == 0.0.
    let mut s1 = GpuParallelSampler::init(&mut cortex, 1).unwrap();
    let l1_buf = cortex.alloc_device_buffer(4).unwrap();
    cortex.upload_device_buffer(l1_buf, 0, &f32s_to_le(&[1.5f32])).unwrap();
    let st1 = s1
        .sample_with_stats_from_device_logits(&mut cortex, l1_buf, 0, &GpuSamplerParams::greedy(), 0)
        .unwrap();
    assert_eq!(st1.sampled_id, 0);
    assert_eq!(st1.entropy, 0.0);
    cortex.free_device_buffer(l1_buf).unwrap();
    s1.release(&mut cortex).unwrap();
    assert_eq!(cortex.allocated_device_bytes(), 0);
}

#[test]
fn test_v37_vram_diet_static_hot_zero_fp16_slot_b_and_lazy_vision_zero_leak() {
    let mut cortex = SimHotCortex::new(4).expect("SimHotCortex");
    cortex.wake_p0_if_needed().unwrap();
    load_builtin_hot_kernels(&mut cortex).unwrap();
    load_builtin_vision_kernels(&mut cortex).unwrap();

    // 1. Compare allocated_device_bytes: full_f32 > static_hot_zero_f32 > static_hot_zero_fp16
    let img = build_hybrid_hot_image(256, 256, 8, 2);
    let mut rt_full = HotGpuModelRuntime::load_from_bytes_with_options(
        &mut cortex, &img, 32, false, DeltaNetSlotBStorageMode::F32,
    )
    .unwrap();
    let vram_full = cortex.allocated_device_bytes();
    let slot_b_f32_bytes = rt_full.deltanet_slot_b_bytes();
    assert!(rt_full.static_hot_expert_count() > 0);
    rt_full.release(&mut cortex).unwrap();
    assert_eq!(cortex.allocated_device_bytes(), 0);

    let mut rt_z_f32 = HotGpuModelRuntime::load_from_bytes_with_options(
        &mut cortex, &img, 32, true, DeltaNetSlotBStorageMode::F32,
    )
    .unwrap();
    let vram_z_f32 = cortex.allocated_device_bytes();
    assert_eq!(rt_z_f32.static_hot_expert_count(), 0);
    assert_eq!(rt_z_f32.deltanet_slot_b_storage_mode(), DeltaNetSlotBStorageMode::F32);
    rt_z_f32.release(&mut cortex).unwrap();
    assert_eq!(cortex.allocated_device_bytes(), 0);

    let mut rt_z_fp16 = HotGpuModelRuntime::load_from_bytes_with_options(
        &mut cortex, &img, 32, true, DeltaNetSlotBStorageMode::Fp16,
    )
    .unwrap();
    let vram_z_fp16 = cortex.allocated_device_bytes();
    let slot_b_fp16_bytes = rt_z_fp16.deltanet_slot_b_bytes();
    assert_eq!(rt_z_fp16.static_hot_expert_count(), 0);
    assert_eq!(rt_z_fp16.deltanet_slot_b_storage_mode(), DeltaNetSlotBStorageMode::Fp16);
    let expected_s_state_savings = 4usize * 64 * 64 * 2; // delta_v_heads * d^2 * (4B - 2B)
    assert_eq!(
        slot_b_f32_bytes - slot_b_fp16_bytes,
        expected_s_state_savings,
        "FP16 slot_b must halve DeltaNet S-state VRAM exactly"
    );
    assert!(vram_z_fp16 < vram_z_f32 && vram_z_f32 < vram_full);
    rt_z_fp16.release(&mut cortex).unwrap();
    assert_eq!(cortex.allocated_device_bytes(), 0, "0 B leak after release");

    // 2. Exact F32 -> F16 -> F32 PTX round-trip bounds check
    let src_vals: Vec<f32> = vec![0.0, -0.0, 1.0, -1.0, 0.125, -3.75, 1024.0, -65000.0, 1.5e-3, -0.0078125];
    let n = src_vals.len();
    let b_in = cortex.alloc_device_buffer(n * 4).unwrap();
    let b_f16 = cortex.alloc_device_buffer(n * 2).unwrap();
    let b_out = cortex.alloc_device_buffer(n * 4).unwrap();
    cortex.upload_device_buffer(b_in, 0, &f32s_to_le(&src_vals)).unwrap();
    let pack_spec = KernelLaunchSpec::single_layer_1d(BUILTIN_F32_TO_F16_PACK_MODULE_ID, 1, 32, 0);
    cortex
        .launch_kernel_with_args(
            &pack_spec,
            &[
                KernelArg::DeviceBuffer { buffer_id: b_in, byte_offset: 0 },
                KernelArg::DeviceBuffer { buffer_id: b_f16, byte_offset: 0 },
                KernelArg::U32(n as u32),
            ],
        )
        .unwrap();
    let unpack_spec = KernelLaunchSpec::single_layer_1d(BUILTIN_F16_TO_F32_UNPACK_MODULE_ID, 1, 32, 0);
    cortex
        .launch_kernel_with_args(
            &unpack_spec,
            &[
                KernelArg::DeviceBuffer { buffer_id: b_f16, byte_offset: 0 },
                KernelArg::DeviceBuffer { buffer_id: b_out, byte_offset: 0 },
                KernelArg::U32(n as u32),
            ],
        )
        .unwrap();
    let mut rt_raw = vec![0u8; n * 4];
    cortex.download_device_buffer(b_out, 0, &mut rt_raw).unwrap();
    let rt_vals = le_to_f32s(&rt_raw);
    for (&s, &r) in src_vals.iter().zip(rt_vals.iter()) {
        if s == 0.0 {
            assert_eq!(r, 0.0);
        } else {
            let rel = (s - r).abs() / s.abs();
            assert!(rel <= 1.0 / 1024.0 + 1e-6, "F16 round-trip rel err {rel} too large for {s}");
        }
    }
    for b in [b_in, b_f16, b_out] {
        cortex.free_device_buffer(b).unwrap();
    }
    assert_eq!(cortex.allocated_device_bytes(), 0);

    // 3. VisionGpuModelRuntime lazy-load / immediate-free (`0 MiB` on text turns, `0 B` leak!)
    let vcfg = VisionOracleConfig {
        depth: 2,
        hidden_size: 32,
        intermediate_size: 64,
        out_hidden_size: 32,
        num_heads: 4,
        patch_size: 4,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        num_position_embeddings: 16,
        in_channels: 3,
        use_postshuffle_norm: false,
    };
    let (vis_blob, rgb_img) = build_minimal_dhvis001_image(vcfg);
    let mut eager_vis = VisionGpuModelRuntime::load_from_bytes(&mut cortex, &vis_blob).unwrap();
    assert!(eager_vis.is_vram_resident());
    assert!(eager_vis.resident_vram_bytes() > 0);
    let eager_out = eager_vis.encode_image(&mut cortex, &rgb_img).unwrap();
    eager_vis.release(&mut cortex).unwrap();
    assert_eq!(cortex.allocated_device_bytes(), 0);

    let mut lazy_vis = VisionGpuModelRuntime::new_lazy_from_bytes(vis_blob).unwrap();
    assert!(!lazy_vis.is_vram_resident(), "lazy vision MUST hold 0 VRAM on text turns");
    assert_eq!(lazy_vis.resident_vram_bytes(), 0);
    assert_eq!(cortex.allocated_device_bytes(), 0);

    let lazy_out = lazy_vis.encode_image_and_unload(&mut cortex, &rgb_img).unwrap();
    assert!(!lazy_vis.is_vram_resident(), "vision VRAM MUST be freed immediately after encode");
    assert_eq!(lazy_vis.resident_vram_bytes(), 0);
    assert_eq!(cortex.allocated_device_bytes(), 0, "0 B VRAM leak after encode_image_and_unload");
    assert_eq!(lazy_out.visual_embeds.len(), eager_out.visual_embeds.len());
    for (a, b) in lazy_out.visual_embeds.iter().zip(eager_out.visual_embeds.iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "lazy encode MUST match eager encode 0-ULP");
    }
    lazy_vis.release(&mut cortex).unwrap();
    assert_eq!(cortex.allocated_device_bytes(), 0);
}

#[test]
fn test_v37_ptx_zero_spill_register_ceiling_and_loc_budget_gate() {
    let mut cortex = SimHotCortex::new(4).expect("SimHotCortex");
    cortex.wake_p0_if_needed().unwrap();
    load_builtin_hot_kernels(&mut cortex).unwrap();

    let report = cortex.audit_hot_kernels_zero_spill().expect("all 67 PTX modules pass 0-spill");
    assert!(report.len() >= BUILTIN_HOT_PTX_MODULES.len());
    for attr in &report {
        assert_eq!(attr.local_size_bytes, 0, "{} spilled {} B", attr.module_name, attr.local_size_bytes);
        assert!(
            attr.num_regs <= MAX_HOT_PTX_KERNEL_REGS,
            "{} uses {} regs > {}",
            attr.module_name, attr.num_regs, MAX_HOT_PTX_KERNEL_REGS
        );
    }
    for &mod_id in &[
        BUILTIN_FUSED_HC4_PRE_MIX_Q8_1_F32_MODULE_ID,
        BUILTIN_Q4_GROUPED_GATE_UP_SWIGLU_F32_MODULE_ID,
        BUILTIN_Q4_GROUPED_DOWN_Q24_40_ADD_MODULE_ID,
        BUILTIN_F16_TO_F32_UNPACK_MODULE_ID,
        BUILTIN_CHECK_RESIDENCY_BITMAP_FASTPATH_U32_MODULE_ID,
    ] {
        let attr = cortex.query_kernel_jit_attr(mod_id).expect("new v3.7 kernel attr");
        assert_eq!(attr.local_size_bytes, 0);
        assert!(attr.num_regs <= MAX_HOT_PTX_KERNEL_REGS);
    }

    // Verify new/split production files stay strictly `<= 750 LOC`!
    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    for rel in [
        "src/hot_kernels/q4_grouped_dedup.rs",
        "src/hot_kernels/fused_epilogue.rs",
        "src/hot_kernels/gpu_sampler.rs",
        "src/hot_kernels/vq_cache.rs",
    ] {
        let path = crate_dir.join(rel);
        let text = std::fs::read_to_string(&path).expect("read production file");
        let loc = text.lines().count();
        assert!(loc <= 750, "{rel} has {loc} LOC (> 750 ceiling)");
    }
}

/// Build a deterministic 2-layer `DHHOT002` v3 `HC4` + `DeltaNet` (layer 0) + `GQA + PLE` (layer 1)
/// model image to test `DeltaNetSlotBStorageMode::Fp16` + `PLE Conv1D` speculative commit parity.
fn build_hc4_ple_deltanet_v3_image() -> Vec<u8> {
    let h_dim = 32usize;
    let hc_count = 4usize;
    let hc_flat = hc_count * h_dim;
    let hc_lowrank = 16usize;
    let i_dim = 32usize;
    let vocab_size = 16usize;
    let num_heads = 2usize;
    let num_kv_heads = 1usize;
    let head_dim = 16usize;
    let rotary_dim = 8usize;
    let gqa_attn_dim = num_heads * head_dim;
    let gqa_kv_dim = num_kv_heads * head_dim;
    let delta_k_heads = 2usize;
    let delta_v_heads = 2usize;
    let delta_head_dim = 16usize;
    let delta_k_dim = delta_k_heads * delta_head_dim;
    let delta_v_dim = delta_v_heads * delta_head_dim;
    let delta_qkv_dim = delta_k_dim * 2 + delta_v_dim;
    let conv_k = 4usize;
    let experts_per_layer = 2usize;

    let mut entries: Vec<(u16, Option<HotTensorRole>, Option<HotTensorRoleExt>, u32, usize, usize, Vec<u8>)> =
        Vec::new();
    let push = |out: &mut Vec<_>,
                layer_idx: u16,
                base_role: Option<HotTensorRole>,
                ext_role: Option<HotTensorRoleExt>,
                expert_id: u32,
                rows: usize,
                cols: usize,
                seed: usize| {
        let vals = det_f32(seed, rows * cols, 0.008);
        out.push((layer_idx, base_role, ext_role, expert_id, rows, cols, f32s_to_le(&vals)));
    };

    push(&mut entries, HOT_LAYER_GLOBAL, Some(HotTensorRole::TokenEmbed), None, 0, vocab_size, h_dim, 1);
    push(&mut entries, HOT_LAYER_GLOBAL, Some(HotTensorRole::LmHead), None, 0, vocab_size, h_dim, 2);
    push(&mut entries, HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::HcFinalNorm), 0, hc_flat, 1, 3);
    push(&mut entries, HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::HcFinalMixDown), 0, hc_lowrank, hc_flat, 4);
    push(&mut entries, HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::HcFinalMixUp), 0, hc_flat, hc_lowrank, 5);

    for l in 0..2u16 {
        let s = (l as usize + 1) * 20;
        push(&mut entries, l, None, Some(HotTensorRoleExt::HcNorm), 0, hc_flat, 1, s);
        push(&mut entries, l, None, Some(HotTensorRoleExt::HcMixDown), 0, hc_lowrank, hc_flat, s + 1);
        push(&mut entries, l, None, Some(HotTensorRoleExt::HcMixUp), 0, hc_flat, hc_lowrank, s + 2);
        push(&mut entries, l, None, Some(HotTensorRoleExt::HcBlockInject), 0, hc_count, hc_flat, s + 3);
        push(&mut entries, l, None, Some(HotTensorRoleExt::HcNorm), 1, hc_flat, 1, s + 4);
        push(&mut entries, l, None, Some(HotTensorRoleExt::HcMixDown), 1, hc_lowrank, hc_flat, s + 5);
        push(&mut entries, l, None, Some(HotTensorRoleExt::HcMixUp), 1, hc_flat, hc_lowrank, s + 6);
        push(&mut entries, l, None, Some(HotTensorRoleExt::HcBlockInject), 1, hc_count, hc_flat, s + 7);
        if l == 0 {
            push(&mut entries, l, Some(HotTensorRole::DeltaInProjQkv), None, 0, delta_qkv_dim, h_dim, s + 8);
            push(&mut entries, l, Some(HotTensorRole::DeltaInProjZ), None, 0, delta_v_dim, h_dim, s + 9);
            push(&mut entries, l, Some(HotTensorRole::DeltaInProjB), None, 0, delta_v_heads, h_dim, s + 10);
            push(&mut entries, l, Some(HotTensorRole::DeltaInProjA), None, 0, delta_v_heads, h_dim, s + 11);
            push(&mut entries, l, Some(HotTensorRole::DeltaConv1d), None, 0, delta_qkv_dim, conv_k, s + 12);
            push(&mut entries, l, Some(HotTensorRole::DeltaALog), None, 0, 1, delta_v_heads, s + 13);
            push(&mut entries, l, Some(HotTensorRole::DeltaDtBias), None, 0, 1, delta_v_heads, s + 14);
            push(&mut entries, l, Some(HotTensorRole::DeltaGatedNorm), None, 0, 1, delta_head_dim, s + 15);
            push(&mut entries, l, Some(HotTensorRole::DeltaOutProj), None, 0, h_dim, delta_v_dim, s + 16);
        } else {
            push(&mut entries, l, None, Some(HotTensorRoleExt::PleKeyProj), 0, hc_flat, h_dim, s + 8);
            push(&mut entries, l, None, Some(HotTensorRoleExt::PleValueProj), 0, h_dim, h_dim, s + 9);
            push(&mut entries, l, None, Some(HotTensorRoleExt::PleConv1d), 0, hc_flat, 4, s + 10);
            push(&mut entries, l, None, Some(HotTensorRoleExt::PleNormConv), 0, hc_flat, 1, s + 11);
            push(&mut entries, l, None, Some(HotTensorRoleExt::PleNormKey), 0, hc_flat, 1, s + 12);
            push(&mut entries, l, None, Some(HotTensorRoleExt::PleNormQuery), 0, hc_flat, 1, s + 13);
            push(&mut entries, l, Some(HotTensorRole::GqaQProj), None, 0, gqa_attn_dim, h_dim, s + 14);
            push(&mut entries, l, Some(HotTensorRole::GqaQGateProj), None, 0, gqa_attn_dim, h_dim, s + 15);
            push(&mut entries, l, Some(HotTensorRole::GqaKProj), None, 0, gqa_kv_dim, h_dim, s + 16);
            push(&mut entries, l, Some(HotTensorRole::GqaVProj), None, 0, gqa_kv_dim, h_dim, s + 17);
            push(&mut entries, l, Some(HotTensorRole::GqaQNorm), None, 0, head_dim, 1, s + 18);
            push(&mut entries, l, Some(HotTensorRole::GqaKNorm), None, 0, head_dim, 1, s + 19);
            push(&mut entries, l, Some(HotTensorRole::GqaOProj), None, 0, h_dim, gqa_attn_dim, s + 20);
        }
        push(&mut entries, l, Some(HotTensorRole::MoeRouterGate), None, 0, experts_per_layer, h_dim, s + 21);
        for eid in 0..experts_per_layer as u32 {
            push(&mut entries, l, Some(HotTensorRole::HotExpertGate), None, eid, i_dim, h_dim, s + 30 + eid as usize);
            push(&mut entries, l, Some(HotTensorRole::HotExpertUp), None, eid, i_dim, h_dim, s + 40 + eid as usize);
            push(&mut entries, l, Some(HotTensorRole::HotExpertDown), None, eid, h_dim, i_dim, s + 50 + eid as usize);
        }
    }

    let align_up = |n: usize| (n + HOT_PAYLOAD_ALIGN - 1) & !(HOT_PAYLOAD_ALIGN - 1);
    let mut cursor = align_up(HOT_WEIGHTS_HEADER_SIZE + entries.len() * HOT_TENSOR_DESCRIPTOR_SIZE);
    let mut descs = Vec::with_capacity(entries.len());
    let mut spans = Vec::with_capacity(entries.len());
    for (layer_idx, base_role, ext_role, expert_id, rows, cols, data) in entries {
        let off = cursor;
        let len = data.len();
        let crc = compute_hot_tensor_payload_crc32c(&data, &[]);
        let desc = match (base_role, ext_role) {
            (Some(r), None) => HotTensorDescriptor::new(
                layer_idx, r, HotTensorDtype::F32, expert_id, rows as u32, cols as u32,
                off as u64, len as u64, 0, 0, crc,
            ),
            (None, Some(r)) => HotTensorDescriptor::new_ext(
                layer_idx, r, HotTensorDtype::F32, expert_id, rows as u32, cols as u32,
                off as u64, len as u64, 0, 0, crc,
            ),
            _ => unreachable!(),
        };
        descs.push(desc);
        spans.push((off, data));
        cursor = align_up(off + len);
    }
    let header = HotWeightsHeader::new(
        vocab_size as u32,
        2,
        2, // layer 0 DeltaNet, layer 1 GQA + PLE
        h_dim as u32,
        i_dim as u32,
        num_heads as u16,
        num_kv_heads as u16,
        head_dim as u16,
        rotary_dim as u16,
        delta_k_heads as u16,
        delta_v_heads as u16,
        delta_head_dim as u16,
        conv_k as u16,
        experts_per_layer as u16,
        2,
        10_000.0,
        1,
        descs.len() as u32,
    )
    .with_abi_version_v3();

    let mut blob = vec![0u8; cursor];
    blob[..HOT_WEIGHTS_HEADER_SIZE].copy_from_slice(&header.to_le_bytes());
    for (i, d) in descs.iter().enumerate() {
        let off = HOT_WEIGHTS_HEADER_SIZE + i * HOT_TENSOR_DESCRIPTOR_SIZE;
        blob[off..off + HOT_TENSOR_DESCRIPTOR_SIZE].copy_from_slice(&d.to_le_bytes());
    }
    for (off, data) in spans {
        blob[off..off + data.len()].copy_from_slice(&data);
    }
    blob
}

#[test]
fn test_v37_fp16_slot_b_ple_conv1d_speculative_commit_parity_tau4_tau2_tau1() {
    let mut cortex = SimHotCortex::new(4).expect("SimHotCortex");
    cortex.wake_p0_if_needed().unwrap();
    load_builtin_hot_kernels(&mut cortex).unwrap();

    let img = build_hc4_ple_deltanet_v3_image();
    let h_dim = 32usize;
    let m_width = 4usize;
    let tokens_h: Vec<Vec<f32>> = (0..6).map(|t| det_f32(3100 + t * 19, h_dim, 0.04)).collect();
    let ple_vecs: Vec<Vec<f32>> = (0..6).map(|t| det_f32(4100 + t * 23, h_dim, 0.05)).collect();
    let fixed_pair = [(0u32, 0.6f32), (1u32, 0.4f32)];

    let run_layers = |rt: &mut HotGpuModelRuntime,
                      cortex: &mut SimHotCortex,
                      pos: usize,
                      m_w: usize,
                      ple_slice: &[&[f32]]| {
        let mut topk_ids = [[0u32; 16]; MAX_BATCH_M];
        let mut topk_w = [[0.0f32; 16]; MAX_BATCH_M];
        let mut disp = [0.0f32; MAX_BATCH_M];
        let fixed_batch: Vec<&[(u32, f32)]> = vec![&fixed_pair[..]; m_w];
        for l in 0..2usize {
            if rt.ple_layer_idx() == Some(l) {
                rt.enqueue_ple_inject_batch_on_device(cortex, l, ple_slice, m_w).unwrap();
            }
            rt.run_layer_attn_and_router_topk_batch_on_device(
                cortex, l, pos, m_w, 2, &mut topk_ids, &mut topk_w, &mut disp,
            )
            .unwrap();
            rt.enqueue_layer_gpu_experts_2d_q24_40_on_device(cortex, l, m_w, &fixed_batch, false)
                .unwrap();
            rt.enqueue_commit_layer_q24_40_on_device(cortex, l, m_w, None, 0)
                .unwrap();
        }
    };

    for accepted_tau in [1usize, 2, 4] {
        // 1. Sequential M = 1 F32 reference for `accepted_tau` steps, then probe at `pos = accepted_tau`.
        let mut rt_ref = HotGpuModelRuntime::load_from_bytes_with_options(
            &mut cortex, &img, 32, false, DeltaNetSlotBStorageMode::F32,
        )
        .unwrap();
        assert_eq!(rt_ref.ple_layer_idx(), Some(1));
        for pos in 0..=accepted_tau {
            rt_ref
                .begin_token_batch_on_device(&mut cortex, &[&tokens_h[pos]], &[[pos as u32; 3]], 1)
                .unwrap();
            run_layers(&mut rt_ref, &mut cortex, pos, 1, &[&ple_vecs[pos]]);
        }
        let mut ref_logits = vec![0.0f32; 16];
        rt_ref.run_final_lm_head_on_device(&mut cortex, &mut ref_logits).unwrap();
        rt_ref.release(&mut cortex).unwrap();

        // 2. Speculative M = 4 under DeltaNetSlotBStorageMode::Fp16 -> commit `accepted_tau` ->
        //    probe at `pos = accepted_tau` (exercises BOTH DeltaNet FP16 rollback/keep AND PLE Conv1D commit!).
        let mut rt_spec = HotGpuModelRuntime::load_from_bytes_with_options(
            &mut cortex, &img, 32, false, DeltaNetSlotBStorageMode::Fp16,
        )
        .unwrap();
        assert_eq!(rt_spec.deltanet_slot_b_storage_mode(), DeltaNetSlotBStorageMode::Fp16);
        let h_batch: Vec<&[f32]> = (0..m_width).map(|m| tokens_h[m].as_slice()).collect();
        let ple_batch: Vec<&[f32]> = (0..m_width).map(|m| ple_vecs[m].as_slice()).collect();
        let pos_batch: Vec<[u32; 3]> = (0..m_width as u32).map(|p| [p, p, p]).collect();
        rt_spec
            .begin_token_batch_on_device(&mut cortex, &h_batch, &pos_batch, m_width)
            .unwrap();
        run_layers(&mut rt_spec, &mut cortex, 0, m_width, &ple_batch);
        rt_spec
            .commit_speculative_deltanet_step_on_device(&mut cortex, m_width, accepted_tau)
            .unwrap();

        // Probe next token at `pos = accepted_tau` to verify PLE Conv1D + DeltaNet recurrent state!
        rt_spec
            .begin_token_batch_on_device(
                &mut cortex,
                &[&tokens_h[accepted_tau]],
                &[[accepted_tau as u32; 3]],
                1,
            )
            .unwrap();
        run_layers(&mut rt_spec, &mut cortex, accepted_tau, 1, &[&ple_vecs[accepted_tau]]);
        let mut spec_logits = vec![0.0f32; 16];
        rt_spec.run_final_lm_head_on_device(&mut cortex, &mut spec_logits).unwrap();
        rt_spec.release(&mut cortex).unwrap();

        let max_diff = ref_logits
            .iter()
            .zip(spec_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let (dot, na, nb) = ref_logits.iter().zip(spec_logits.iter()).fold(
            (0.0f64, 0.0f64, 0.0f64),
            |(d, a2, b2), (&a, &b)| {
                (d + f64::from(a) * f64::from(b), a2 + f64::from(a) * f64::from(a), b2 + f64::from(b) * f64::from(b))
            },
        );
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-18);
        if accepted_tau == m_width {
            assert!(
                max_diff <= 1e-5,
                "Fp16 + PLE tau==M must match sequential M=1 reference within 1e-5, got max_diff={max_diff} cos={cos}"
            );
        } else {
            assert!(
                max_diff <= 2e-3 && cos > 0.9999,
                "Fp16 + PLE tau={accepted_tau} mismatch: max_diff={max_diff} cos={cos}"
            );
        }
    }
    assert_eq!(cortex.allocated_device_bytes(), 0);
}
