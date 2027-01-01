// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unmocked E2-Spine verification for the 7-kernel batched `I8RowScale` + `F32` `27L ViT` PTX
//! pipeline (`vision_ptx`, `vision_ptx_ext`, `vision_live_pipeline`, `VisionGpuModelRuntime`).

use daehan_contract::{
    crc32c, HotTensorDtype, VisionTensorDescriptor, VisionTensorRole, VisionWeightsHeader,
    MAX_HOT_PTX_KERNEL_REGS, QWEN36_IMAGE_TOKEN_ID, QWEN36_VISION_END_TOKEN_ID,
    QWEN36_VISION_START_TOKEN_ID, VISION_FLAG_USE_POSTSHUFFLE_NORM, VISION_LAYER_GLOBAL,
    VISION_TENSOR_DESCRIPTOR_SIZE, VISION_WEIGHTS_HEADER_SIZE,
};
use daehan_core::forward_oracle::{cosine_similarity_f32, quantize_matrix_symmetric_i8};
use daehan_core::vision::{
    forward_vision_oracle_f32, preprocess_image_to_patches, RgbImage, VisionOracleConfig,
    VisionOracleWeights,
};
use daehan_cortex_gpu::{
    launch_vis_dp4a_gemm_batched_dscale, launch_vis_f32_gemm_batched, launch_vis_mha_batched,
    launch_vis_qkv_split_rope_2d, load_builtin_vision_kernels, CortexError, HotCortexPort,
    PtxParamSignature, SimHotCortex, VisionGpuModelRuntime, BUILTIN_VISION_ALL_7_PTX_MODULES,
    BUILTIN_VISION_BATCHED_PTX_MODULES, BUILTIN_VIS_BIAS_ADD_2D_F32_MODULE_ID,
    BUILTIN_VIS_DP4A_GEMM_BATCHED_DSCALE_F32_MODULE_ID,
    BUILTIN_VIS_F32_GEMM_BATCHED_F32_MODULE_ID, BUILTIN_VIS_GELU_ERF_F32_MODULE_ID,
    BUILTIN_VIS_GELU_TANH_F32_MODULE_ID, BUILTIN_VIS_MHA_BATCHED_F32_MODULE_ID,
    BUILTIN_VIS_QKV_SPLIT_ROPE_2D_F32_MODULE_ID,
};

fn to_le_f32_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &v in xs {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn from_le_f32_bytes(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn align64(n: usize) -> usize {
    (n + 63) & !63
}

fn build_dhvis001_image(w: &VisionOracleWeights, quantize_i8: bool) -> Vec<u8> {
    let cfg = w.config;
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let out_h = cfg.out_hidden_size;
    let patch_in = cfg.patch_input_dim();
    let merge_h = cfg.merger_hidden_dim();
    let norm_dim = if cfg.use_postshuffle_norm { merge_h } else { h };

    struct Entry {
        layer_idx: u16,
        role: VisionTensorRole,
        dtype: HotTensorDtype,
        rows: u32,
        cols: u32,
        data: Vec<u8>,
        scales: Vec<u8>,
    }

    let mut entries: Vec<Entry> = Vec::with_capacity(9 + cfg.depth * 12);
    let push_f32 = |entries: &mut Vec<Entry>,
                    layer_idx: u16,
                    role: VisionTensorRole,
                    rows: usize,
                    cols: usize,
                    vals: &[f32]| {
        entries.push(Entry {
            layer_idx,
            role,
            dtype: HotTensorDtype::F32,
            rows: rows as u32,
            cols: cols as u32,
            data: to_le_f32_bytes(vals),
            scales: Vec::new(),
        });
    };
    let push_linear = |entries: &mut Vec<Entry>,
                       layer_idx: u16,
                       role: VisionTensorRole,
                       rows: usize,
                       cols: usize,
                       vals: &[f32]| {
        if quantize_i8 {
            let (q, scales) = quantize_matrix_symmetric_i8(vals, rows, cols);
            entries.push(Entry {
                layer_idx,
                role,
                dtype: HotTensorDtype::I8RowScale,
                rows: rows as u32,
                cols: cols as u32,
                data: q.into_iter().map(|v| v as u8).collect(),
                scales: to_le_f32_bytes(&scales),
            });
        } else {
            push_f32(entries, layer_idx, role, rows, cols, vals);
        }
    };

    push_linear(&mut entries, VISION_LAYER_GLOBAL, VisionTensorRole::PatchEmbedProjWeight, h, patch_in, &w.patch_embed_proj_weight);
    push_f32(&mut entries, VISION_LAYER_GLOBAL, VisionTensorRole::PatchEmbedProjBias, 1, h, &w.patch_embed_proj_bias);
    push_f32(&mut entries, VISION_LAYER_GLOBAL, VisionTensorRole::PosEmbedWeight, cfg.num_position_embeddings, h, &w.pos_embed_weight);
    for (li, blk) in w.blocks.iter().enumerate() {
        let l = li as u16;
        push_f32(&mut entries, l, VisionTensorRole::BlockNorm1Weight, 1, h, &blk.norm1_weight);
        push_f32(&mut entries, l, VisionTensorRole::BlockNorm1Bias, 1, h, &blk.norm1_bias);
        push_linear(&mut entries, l, VisionTensorRole::BlockAttnQkvWeight, 3 * h, h, &blk.attn_qkv_weight);
        push_f32(&mut entries, l, VisionTensorRole::BlockAttnQkvBias, 1, 3 * h, &blk.attn_qkv_bias);
        push_linear(&mut entries, l, VisionTensorRole::BlockAttnProjWeight, h, h, &blk.attn_proj_weight);
        push_f32(&mut entries, l, VisionTensorRole::BlockAttnProjBias, 1, h, &blk.attn_proj_bias);
        push_f32(&mut entries, l, VisionTensorRole::BlockNorm2Weight, 1, h, &blk.norm2_weight);
        push_f32(&mut entries, l, VisionTensorRole::BlockNorm2Bias, 1, h, &blk.norm2_bias);
        push_linear(&mut entries, l, VisionTensorRole::BlockMlpFc1Weight, inter, h, &blk.mlp_fc1_weight);
        push_f32(&mut entries, l, VisionTensorRole::BlockMlpFc1Bias, 1, inter, &blk.mlp_fc1_bias);
        push_linear(&mut entries, l, VisionTensorRole::BlockMlpFc2Weight, h, inter, &blk.mlp_fc2_weight);
        push_f32(&mut entries, l, VisionTensorRole::BlockMlpFc2Bias, 1, h, &blk.mlp_fc2_bias);
    }
    push_f32(&mut entries, VISION_LAYER_GLOBAL, VisionTensorRole::MergerNormWeight, 1, norm_dim, &w.merger_norm_weight);
    push_f32(&mut entries, VISION_LAYER_GLOBAL, VisionTensorRole::MergerNormBias, 1, norm_dim, &w.merger_norm_bias);
    push_linear(&mut entries, VISION_LAYER_GLOBAL, VisionTensorRole::MergerLinearFc1Weight, merge_h, merge_h, &w.merger_fc1_weight);
    push_f32(&mut entries, VISION_LAYER_GLOBAL, VisionTensorRole::MergerLinearFc1Bias, 1, merge_h, &w.merger_fc1_bias);
    push_linear(&mut entries, VISION_LAYER_GLOBAL, VisionTensorRole::MergerLinearFc2Weight, out_h, merge_h, &w.merger_fc2_weight);
    push_f32(&mut entries, VISION_LAYER_GLOBAL, VisionTensorRole::MergerLinearFc2Bias, 1, out_h, &w.merger_fc2_bias);

    let flags = if cfg.use_postshuffle_norm { VISION_FLAG_USE_POSTSHUFFLE_NORM } else { 0 };
    let header = VisionWeightsHeader::new(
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
        entries.len() as u32,
    );

    let mut payload_offset = align64(VISION_WEIGHTS_HEADER_SIZE + entries.len() * VISION_TENSOR_DESCRIPTOR_SIZE);
    let mut descs = Vec::with_capacity(entries.len());
    for e in &entries {
        let data_off = payload_offset;
        payload_offset = align64(data_off + e.data.len());
        let (scale_off, scale_len) = if e.scales.is_empty() {
            (0usize, 0usize)
        } else {
            let s_off = payload_offset;
            payload_offset = align64(s_off + e.scales.len());
            (s_off, e.scales.len())
        };
        let mut combined = Vec::with_capacity(e.data.len() + e.scales.len());
        combined.extend_from_slice(&e.data);
        combined.extend_from_slice(&e.scales);
        descs.push(VisionTensorDescriptor::new(
            e.layer_idx,
            e.role,
            e.dtype,
            e.rows,
            e.cols,
            data_off as u64,
            e.data.len() as u64,
            scale_off as u64,
            scale_len as u64,
            crc32c(&combined),
        ));
    }

    let mut image = vec![0u8; payload_offset];
    image[..VISION_WEIGHTS_HEADER_SIZE].copy_from_slice(&header.to_le_bytes());
    for (i, d) in descs.iter().enumerate() {
        let off = VISION_WEIGHTS_HEADER_SIZE + i * VISION_TENSOR_DESCRIPTOR_SIZE;
        image[off..off + VISION_TENSOR_DESCRIPTOR_SIZE].copy_from_slice(&d.to_le_bytes());
        let e = &entries[i];
        let d_off = d.data_offset as usize;
        image[d_off..d_off + e.data.len()].copy_from_slice(&e.data);
        if !e.scales.is_empty() {
            let s_off = d.scale_offset as usize;
            image[s_off..s_off + e.scales.len()].copy_from_slice(&e.scales);
        }
    }
    image
}

#[test]
fn test_all_7_vision_ptx_modules_syntax_zero_spill_and_param_signatures() {
    assert_eq!(BUILTIN_VISION_ALL_7_PTX_MODULES.len(), 7);
    assert_eq!(BUILTIN_VISION_BATCHED_PTX_MODULES.len(), 4);

    let mut cortex = SimHotCortex::new(4).expect("open SimHotCortex");
    cortex.wake_p0_if_needed().expect("wake P0");
    load_builtin_vision_kernels(&mut cortex).expect("load all 7 vision PTX modules");

    let expected_arities: [(&str, usize); 7] = [
        (BUILTIN_VIS_GELU_TANH_F32_MODULE_ID, 2),
        (BUILTIN_VIS_GELU_ERF_F32_MODULE_ID, 2),
        (BUILTIN_VIS_BIAS_ADD_2D_F32_MODULE_ID, 4),
        (BUILTIN_VIS_QKV_SPLIT_ROPE_2D_F32_MODULE_ID, 9),
        (BUILTIN_VIS_MHA_BATCHED_F32_MODULE_ID, 7),
        (BUILTIN_VIS_DP4A_GEMM_BATCHED_DSCALE_F32_MODULE_ID, 10),
        (BUILTIN_VIS_F32_GEMM_BATCHED_F32_MODULE_ID, 8),
    ];

    for (&(mod_id, ptx_bytes, entry), &(exp_id, exp_arity)) in
        BUILTIN_VISION_ALL_7_PTX_MODULES.iter().zip(expected_arities.iter())
    {
        assert_eq!(mod_id, exp_id);
        assert_eq!(ptx_bytes.last().copied(), Some(0), "{mod_id} must be NUL-terminated");
        let ptx_str = core::str::from_utf8(&ptx_bytes[..ptx_bytes.len() - 1]).expect("valid UTF-8 PTX");
        assert!(ptx_str.contains(".version 7.0"), "{mod_id} missing PTX 7.0 header");
        assert!(ptx_str.contains(&format!(".visible .entry {entry}(")), "{mod_id} missing entry {entry}");
        assert!(!ptx_str.contains("atom.global.add.s64"), "{mod_id} contains banned PTX ISA");
        assert!(!ptx_str.contains("atom.shared.add.s64"), "{mod_id} contains banned PTX ISA");
        assert!(!ptx_str.contains("saebyeok_"), "{mod_id} leaked legacy saebyeok_ symbol");

        let sig = PtxParamSignature::parse_from_ptx(mod_id, ptx_str, entry)
            .expect("parse PTX param signature")
            .expect("scalar param signature");
        assert_eq!(sig.arity, exp_arity, "{mod_id} arity mismatch");

        let attr = cortex.query_kernel_jit_attr(mod_id).expect("query jit attr");
        assert_eq!(attr.local_size_bytes, 0, "{mod_id} local spill != 0");
        assert!(
            attr.num_regs <= MAX_HOT_PTX_KERNEL_REGS,
            "{mod_id} num_regs {} > {MAX_HOT_PTX_KERNEL_REGS}",
            attr.num_regs
        );
        assert!(attr.passes_zero_spill_gate(), "{mod_id} failed zero-spill gate");
    }
}

#[test]
fn test_batched_4_vision_kernels_direct_sim_parity_and_edge_guards() {
    let mut cortex = SimHotCortex::new(4).expect("open SimHotCortex");
    cortex.wake_p0_if_needed().expect("wake P0");
    load_builtin_vision_kernels(&mut cortex).expect("load vision kernels");

    // 1. Batched M=8 I8RowScale dp4a GEMM across non-8-multiple num_rows = 1, 7, 8, 9, 17
    for &num_rows in &[1usize, 7, 8, 9, 17] {
        let rows = 24usize;
        let cols = 36usize;
        let stride = (cols + 3) & !3;
        let w_i8: Vec<i8> = (0..rows * cols)
            .map(|i| (((i * 29 + 7) % 241) as i32 - 120) as i8)
            .collect();
        let row_scales: Vec<f32> = (0..rows).map(|r| 0.01 + r as f32 * 0.003).collect();
        let x_i8: Vec<i8> = (0..num_rows * stride)
            .map(|i| (((i * 19 + 11) % 251) as i32 - 125) as i8)
            .collect();
        let act_scales: Vec<f32> = (0..num_rows).map(|m| 0.02 + m as f32 * 0.004).collect();

        let w_bytes: Vec<u8> = w_i8.iter().map(|&v| v as u8).collect();
        let s_bytes = to_le_f32_bytes(&row_scales);
        let x_bytes: Vec<u8> = x_i8.iter().map(|&v| v as u8).collect();
        let as_bytes = to_le_f32_bytes(&act_scales);

        let w_buf = cortex.alloc_device_buffer(align64(w_bytes.len()) + align64(s_bytes.len())).unwrap();
        let rs_off = align64(w_bytes.len());
        cortex.upload_device_buffer(w_buf, 0, &w_bytes).unwrap();
        cortex.upload_device_buffer(w_buf, rs_off, &s_bytes).unwrap();

        let sc_buf = cortex
            .alloc_device_buffer(align64(x_bytes.len()) + align64(as_bytes.len()) + align64(num_rows * rows * 4))
            .unwrap();
        let as_off = align64(x_bytes.len());
        let out_off = as_off + align64(as_bytes.len());
        cortex.upload_device_buffer(sc_buf, 0, &x_bytes).unwrap();
        cortex.upload_device_buffer(sc_buf, as_off, &as_bytes).unwrap();

        launch_vis_dp4a_gemm_batched_dscale(
            &mut cortex,
            w_buf,
            0,
            rs_off,
            sc_buf,
            0,
            as_off,
            out_off,
            rows as u32,
            cols as u32,
            num_rows,
            stride,
            rows as u32,
        )
        .expect("launch batched dp4a GEMM");

        let mut raw_out = vec![0u8; num_rows * rows * 4];
        cortex.download_device_buffer(sc_buf, out_off, &mut raw_out).unwrap();
        let got = from_le_f32_bytes(&raw_out);
        for m in 0..num_rows {
            for r in 0..rows {
                let mut acc = 0i32;
                for c in 0..cols {
                    acc += i32::from(w_i8[r * cols + c]) * i32::from(x_i8[m * stride + c]);
                }
                let expected = (acc as f32) * (row_scales[r] * act_scales[m]);
                assert!(
                    (got[m * rows + r] - expected).abs() <= 1e-4,
                    "dp4a batched mismatch num_rows={num_rows} m={m} r={r}"
                );
            }
        }
        cortex.free_device_buffer(w_buf).unwrap();
        cortex.free_device_buffer(sc_buf).unwrap();
    }

    // 2. Fail-closed edge/error guards on all 4 batched launchers
    let dummy_buf = cortex.alloc_device_buffer(1024).unwrap();
    assert_eq!(
        launch_vis_qkv_split_rope_2d(&mut cortex, dummy_buf, 0, 0, 0, 0, 0, 0, 4, 2, 15),
        Err(CortexError::InvalidKernelLaunchConfig)
    );
    assert_eq!(
        launch_vis_mha_batched(&mut cortex, dummy_buf, 0, 0, 0, 0, 4, 2, 130),
        Err(CortexError::InvalidKernelLaunchConfig)
    );
    assert_eq!(
        launch_vis_dp4a_gemm_batched_dscale(&mut cortex, dummy_buf, 0, 0, dummy_buf, 0, 0, 0, 8, 10, 4, 12, 8),
        Err(CortexError::InvalidKernelLaunchConfig)
    );
    assert_eq!(
        launch_vis_f32_gemm_batched(&mut cortex, dummy_buf, 0, dummy_buf, 0, 0, 8, 8, 0, 8, 8),
        Err(CortexError::InvalidKernelLaunchConfig)
    );
    cortex.free_device_buffer(dummy_buf).unwrap();
    assert_eq!(cortex.allocated_device_bytes(), 0);
}

#[test]
fn test_27l_vit_batched_i8_and_f32_end_to_end_single_launch_counts_and_zero_leak() {
    let mut cortex = SimHotCortex::new(4).expect("open SimHotCortex");
    cortex.wake_p0_if_needed().expect("wake P0");

    let cfg = VisionOracleConfig {
        depth: 27,
        hidden_size: 32,
        num_heads: 4,
        intermediate_size: 64,
        out_hidden_size: 48,
        num_position_embeddings: 16,
        in_channels: 3,
        patch_size: 4,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        use_postshuffle_norm: false,
    };
    let oracle_w = VisionOracleWeights::new_synthetic(cfg, 0x2026_3801);
    let img = RgbImage::deterministic_test_pattern(16, 16, 41);
    let oracle_out = forward_vision_oracle_f32(&oracle_w, &img).expect("vision oracle");
    let prep = preprocess_image_to_patches(&img, cfg.patch_size, cfg.temporal_patch_size, cfg.spatial_merge_size)
        .expect("preprocess");

    // 1. I8RowScale lazy-load + encode_image_and_unload (`0 B` VRAM retained after turn!)
    let vis_i8 = build_dhvis001_image(&oracle_w, true);
    let mut lazy_rt = VisionGpuModelRuntime::new_lazy_from_bytes(vis_i8).expect("lazy I8 runtime");
    assert!(!lazy_rt.is_vram_resident());
    assert_eq!(cortex.allocated_device_bytes(), 0);

    let i8_out = lazy_rt
        .encode_image_and_unload(&mut cortex, &img)
        .expect("batched 27L ViT I8 encode_image_and_unload");
    assert!(!lazy_rt.is_vram_resident());
    assert_eq!(cortex.allocated_device_bytes(), 0, "VRAM must return to 0 B after unload");
    assert_eq!(i8_out.merged_tokens, oracle_out.merged_tokens);
    let cos = cosine_similarity_f32(&i8_out.visual_embeds, &oracle_out.visual_embeds);
    assert!(cos >= 0.995, "27L ViT batched I8RowScale cosine {cos:.6} < 0.995");

    // Verify exact O(1)-per-layer launch counts across 27 layers (1 QKV+RoPE, 1 MHA, 1+27*4+2=111 dp4a)!
    assert_eq!(cortex.module_launch_count(BUILTIN_VIS_QKV_SPLIT_ROPE_2D_F32_MODULE_ID), 27);
    assert_eq!(cortex.module_launch_count(BUILTIN_VIS_MHA_BATCHED_F32_MODULE_ID), 27);
    assert_eq!(cortex.module_launch_count(BUILTIN_VIS_DP4A_GEMM_BATCHED_DSCALE_F32_MODULE_ID), 1 + 27 * 4 + 2);
    assert_eq!(cortex.module_launch_count(BUILTIN_VIS_F32_GEMM_BATCHED_F32_MODULE_ID), 0);

    // 2. FP32 batched 27L ViT encode_patches parity (<= 1e-4 max abs error)
    let vis_f32 = build_dhvis001_image(&oracle_w, false);
    let mut f32_rt = VisionGpuModelRuntime::load_from_bytes(&mut cortex, &vis_f32).expect("load F32");
    let f32_out = f32_rt.encode_patches(&mut cortex, &prep).expect("batched F32 encode_patches");
    let max_err = f32_out
        .visual_embeds
        .iter()
        .zip(oracle_out.visual_embeds.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err <= 1e-4, "27L ViT batched F32 max_abs_err {max_err} > 1e-4");
    assert_eq!(cortex.module_launch_count(BUILTIN_VIS_F32_GEMM_BATCHED_F32_MODULE_ID), 1 + 27 * 4 + 2);
    f32_rt.release(&mut cortex).expect("release F32 runtime");
    assert_eq!(cortex.allocated_device_bytes(), 0);
}
