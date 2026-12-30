// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Integration tests for GPU-resident batched `27L ViT` + `PatchMerger` and dedicated
//! 0-spill PTX 7.0 kernels (`daehan_vis_gelu_tanh_inplace_f32`, `daehan_vis_gelu_erf_inplace_f32`,
//! `daehan_vis_bias_add_2d_f32`) (`0` `unsafe`, `0` external crates).

use daehan_contract::{
    crc32c, HotTensorDtype, VisionTensorDescriptor, VisionTensorRole, VisionWeightsHeader,
    MAX_HOT_PTX_KERNEL_REGS, QWEN36_IMAGE_TOKEN_ID, QWEN36_VISION_END_TOKEN_ID,
    QWEN36_VISION_START_TOKEN_ID, VISION_FLAG_USE_POSTSHUFFLE_NORM, VISION_LAYER_GLOBAL,
    VISION_TENSOR_DESCRIPTOR_SIZE, VISION_WEIGHTS_HEADER_SIZE,
};
use daehan_core::forward_oracle::{cosine_similarity_f32, quantize_matrix_symmetric_i8};
use daehan_core::vision::{
    forward_vision_oracle_f32, gelu_exact_f32, gelu_pytorch_tanh_f32, preprocess_image_to_patches,
    RgbImage, VisionOracleConfig, VisionOracleWeights,
};
use daehan_cortex_gpu::{
    load_builtin_vision_kernels, CortexError, HotCortexPort, KernelArg, KernelLaunchSpec,
    SimHotCortex, VisionGpuModelRuntime, BUILTIN_GEGLU_F32_MODULE_ID, BUILTIN_HOT_PTX_MODULES,
    BUILTIN_LAYERNORM_F32_MODULE_ID, BUILTIN_VISION_EXTRA_PTX_MODULES,
    BUILTIN_VIS_BIAS_ADD_2D_F32_MODULE_ID, BUILTIN_VIS_GELU_ERF_F32_MODULE_ID,
    BUILTIN_VIS_GELU_TANH_F32_MODULE_ID, BUILTIN_VIT_MHA_STEP_F32_MODULE_ID,
};

fn align_up_64(n: usize) -> usize {
    (n + 63) & !63
}

fn f32_to_le_bytes(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 4);
    for &v in src {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn le_bytes_to_f32(src: &[u8]) -> Vec<f32> {
    src.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn build_dhvis001_image(weights: &VisionOracleWeights, quantize_i8: bool) -> Vec<u8> {
    let cfg = weights.config;
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let out_h = cfg.out_hidden_size;
    let patch_in = cfg.patch_input_dim();
    let merge_h = cfg.merger_hidden_dim();
    let merger_norm_dim = if cfg.use_postshuffle_norm { merge_h } else { h };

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
            data: f32_to_le_bytes(vals),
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
                scales: f32_to_le_bytes(&scales),
            });
        } else {
            push_f32(entries, layer_idx, role, rows, cols, vals);
        }
    };

    push_linear(
        &mut entries,
        VISION_LAYER_GLOBAL,
        VisionTensorRole::PatchEmbedProjWeight,
        h,
        patch_in,
        &weights.patch_embed_proj_weight,
    );
    push_f32(
        &mut entries,
        VISION_LAYER_GLOBAL,
        VisionTensorRole::PatchEmbedProjBias,
        1,
        h,
        &weights.patch_embed_proj_bias,
    );
    push_f32(
        &mut entries,
        VISION_LAYER_GLOBAL,
        VisionTensorRole::PosEmbedWeight,
        cfg.num_position_embeddings,
        h,
        &weights.pos_embed_weight,
    );
    for (idx, blk) in weights.blocks.iter().enumerate() {
        let l = idx as u16;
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
    push_f32(
        &mut entries,
        VISION_LAYER_GLOBAL,
        VisionTensorRole::MergerNormWeight,
        1,
        merger_norm_dim,
        &weights.merger_norm_weight,
    );
    push_f32(
        &mut entries,
        VISION_LAYER_GLOBAL,
        VisionTensorRole::MergerNormBias,
        1,
        merger_norm_dim,
        &weights.merger_norm_bias,
    );
    push_linear(
        &mut entries,
        VISION_LAYER_GLOBAL,
        VisionTensorRole::MergerLinearFc1Weight,
        merge_h,
        merge_h,
        &weights.merger_fc1_weight,
    );
    push_f32(
        &mut entries,
        VISION_LAYER_GLOBAL,
        VisionTensorRole::MergerLinearFc1Bias,
        1,
        merge_h,
        &weights.merger_fc1_bias,
    );
    push_linear(
        &mut entries,
        VISION_LAYER_GLOBAL,
        VisionTensorRole::MergerLinearFc2Weight,
        out_h,
        merge_h,
        &weights.merger_fc2_weight,
    );
    push_f32(
        &mut entries,
        VISION_LAYER_GLOBAL,
        VisionTensorRole::MergerLinearFc2Bias,
        1,
        out_h,
        &weights.merger_fc2_bias,
    );

    let flags = if cfg.use_postshuffle_norm {
        VISION_FLAG_USE_POSTSHUFFLE_NORM
    } else {
        0
    };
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

    let mut payload_offset = align_up_64(
        VISION_WEIGHTS_HEADER_SIZE + entries.len() * VISION_TENSOR_DESCRIPTOR_SIZE,
    );
    let mut descs = Vec::with_capacity(entries.len());
    for e in &entries {
        let data_off = payload_offset;
        payload_offset = align_up_64(data_off + e.data.len());
        let (scale_off, scale_len) = if e.scales.is_empty() {
            (0usize, 0usize)
        } else {
            let s_off = payload_offset;
            payload_offset = align_up_64(s_off + e.scales.len());
            (s_off, e.scales.len())
        };
        let mut combined = Vec::with_capacity(e.data.len() + e.scales.len());
        combined.extend_from_slice(&e.data);
        combined.extend_from_slice(&e.scales);
        let crc = crc32c(&combined);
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
            crc,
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
fn test_v36_vision_ptx_gelu_and_bias_add_2d_numerical_and_bounds_parity() {
    let mut cortex = SimHotCortex::new(4).expect("open SimHotCortex");
    cortex.wake_p0_if_needed().expect("wake P0");
    load_builtin_vision_kernels(&mut cortex).expect("load builtin vision kernels");

    // Dense [-20.0, 20.0] sweep including boundary points, +/-10 saturation thresholds, -0.0, 0.0.
    let mut xs: Vec<f32> = (-200..=200).map(|k| (k as f32) * 0.1).collect();
    xs.extend_from_slice(&[
        -20.0, -15.5, -10.001, -10.0, -9.999, -1e-5, -0.0, 0.0, 1e-5, 9.999, 10.0, 10.001, 15.5,
        20.0,
    ]);
    let len = xs.len();
    let bytes = len * 4;
    let buf = cortex.alloc_device_buffer(bytes).expect("alloc gelu buf");

    // 1. daehan_vis_gelu_tanh_inplace_f32 vs gelu_pytorch_tanh_f32 (<= 1e-5)
    cortex
        .upload_device_buffer(buf, 0, &f32_to_le_bytes(&xs))
        .expect("upload tanh input");
    let spec_tanh = KernelLaunchSpec::single_layer_1d(
        BUILTIN_VIS_GELU_TANH_F32_MODULE_ID,
        (len as u32).div_ceil(128),
        128,
        0,
    );
    cortex
        .launch_kernel_with_args(
            &spec_tanh,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: buf,
                    byte_offset: 0,
                },
                KernelArg::U32(len as u32),
            ],
        )
        .expect("launch vis gelu tanh");
    let mut out_raw = vec![0u8; bytes];
    cortex
        .download_device_buffer(buf, 0, &mut out_raw)
        .expect("download tanh output");
    let got_tanh = le_bytes_to_f32(&out_raw);
    let mut max_err_tanh = 0.0f32;
    for (&x, &got) in xs.iter().zip(got_tanh.iter()) {
        assert!(got.is_finite(), "tanh gelu produced non-finite for x={x}");
        let exp = gelu_pytorch_tanh_f32(x);
        max_err_tanh = max_err_tanh.max((got - exp).abs());
    }
    assert!(
        max_err_tanh <= 1e-5,
        "daehan_vis_gelu_tanh_inplace_f32 max_err {max_err_tanh} > 1e-5"
    );

    // 2. daehan_vis_gelu_erf_inplace_f32 vs gelu_exact_f32 (<= 1e-5)
    cortex
        .upload_device_buffer(buf, 0, &f32_to_le_bytes(&xs))
        .expect("upload erf input");
    let spec_erf = KernelLaunchSpec::single_layer_1d(
        BUILTIN_VIS_GELU_ERF_F32_MODULE_ID,
        (len as u32).div_ceil(128),
        128,
        0,
    );
    cortex
        .launch_kernel_with_args(
            &spec_erf,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: buf,
                    byte_offset: 0,
                },
                KernelArg::U32(len as u32),
            ],
        )
        .expect("launch vis gelu erf");
    cortex
        .download_device_buffer(buf, 0, &mut out_raw)
        .expect("download erf output");
    let got_erf = le_bytes_to_f32(&out_raw);
    let mut max_err_erf = 0.0f32;
    for (&x, &got) in xs.iter().zip(got_erf.iter()) {
        assert!(got.is_finite(), "erf gelu produced non-finite for x={x}");
        let exp = gelu_exact_f32(x);
        max_err_erf = max_err_erf.max((got - exp).abs());
    }
    assert!(
        max_err_erf <= 1e-5,
        "daehan_vis_gelu_erf_inplace_f32 max_err {max_err_erf} > 1e-5"
    );

    // 3. daehan_vis_bias_add_2d_f32 single-launch 2D row-broadcast parity
    let num_rows = 13usize;
    let cols = 37usize;
    let total = num_rows * cols;
    let mat: Vec<f32> = (0..total)
        .map(|i| (((i * 19 + 5) % 97) as f32 - 48.0) * 0.25)
        .collect();
    let bias: Vec<f32> = (0..cols)
        .map(|c| (((c * 11 + 3) % 41) as f32 - 20.0) * 0.125)
        .collect();
    let mat_buf = cortex.alloc_device_buffer(total * 4).expect("alloc mat");
    let bias_buf = cortex.alloc_device_buffer(cols * 4).expect("alloc bias");
    cortex
        .upload_device_buffer(mat_buf, 0, &f32_to_le_bytes(&mat))
        .expect("upload mat");
    cortex
        .upload_device_buffer(bias_buf, 0, &f32_to_le_bytes(&bias))
        .expect("upload bias");
    let spec_bias = KernelLaunchSpec::single_layer_1d(
        BUILTIN_VIS_BIAS_ADD_2D_F32_MODULE_ID,
        (total as u32).div_ceil(128),
        128,
        0,
    );
    cortex
        .launch_kernel_with_args(
            &spec_bias,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: mat_buf,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: bias_buf,
                    byte_offset: 0,
                },
                KernelArg::U32(num_rows as u32),
                KernelArg::U32(cols as u32),
            ],
        )
        .expect("launch vis bias add 2d");
    let mut mat_raw = vec![0u8; total * 4];
    cortex
        .download_device_buffer(mat_buf, 0, &mut mat_raw)
        .expect("download biased mat");
    let got_mat = le_bytes_to_f32(&mat_raw);
    let mut max_err_bias = 0.0f32;
    for r in 0..num_rows {
        for c in 0..cols {
            let idx = r * cols + c;
            let exp = mat[idx] + bias[c];
            max_err_bias = max_err_bias.max((got_mat[idx] - exp).abs());
        }
    }
    assert!(
        max_err_bias <= 1e-6,
        "daehan_vis_bias_add_2d_f32 max_err {max_err_bias} > 1e-6"
    );

    // 4. Negative fail-closed contract checks (zero len, read-only target, OOB)
    assert_eq!(
        cortex.launch_kernel_with_args(
            &spec_tanh,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: buf,
                    byte_offset: 0,
                },
                KernelArg::U32(0),
            ],
        ),
        Err(CortexError::InvalidKernelLaunchConfig)
    );
    assert!(cortex
        .launch_kernel_with_args(
            &spec_erf,
            &[KernelArg::LayerActIn { layer_idx: 0 }, KernelArg::U32(4)],
        )
        .is_err());
    assert!(matches!(
        cortex.launch_kernel_with_args(
            &spec_bias,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: mat_buf,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: bias_buf,
                    byte_offset: 0,
                },
                KernelArg::U32((num_rows + 1) as u32),
                KernelArg::U32(cols as u32),
            ],
        ),
        Err(CortexError::DeviceBufferOutOfBounds { .. })
    ));

    cortex.free_device_buffer(buf).expect("free gelu buf");
    cortex.free_device_buffer(mat_buf).expect("free mat buf");
    cortex.free_device_buffer(bias_buf).expect("free bias buf");
    assert_eq!(
        cortex.allocated_device_bytes(),
        0,
        "all temporary test buffers must release to 0 B"
    );
}

#[test]
fn test_v36_batched_27l_vit_oracle_parity_both_norm_modes_zero_leak_and_zero_spill() {
    let mut cortex = SimHotCortex::new(4).expect("open SimHotCortex");
    cortex.wake_p0_if_needed().expect("wake P0");

    let img = RgbImage::deterministic_test_pattern(16, 16, 29);

    for (mode_idx, &use_postshuffle_norm) in [false, true].iter().enumerate() {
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
            use_postshuffle_norm,
        };
        let oracle_w = VisionOracleWeights::new_synthetic(cfg, 0x2026_3600 + mode_idx as u64);
        let oracle_out = forward_vision_oracle_f32(&oracle_w, &img).expect("FP32 vision oracle");
        let prep = preprocess_image_to_patches(
            &img,
            cfg.patch_size,
            cfg.temporal_patch_size,
            cfg.spatial_merge_size,
        )
        .expect("preprocess image patches");

        // FP32 batched GPU-resident encode_patches vs FP32 oracle (<= 1e-4 max abs error)
        let vis_f32 = build_dhvis001_image(&oracle_w, false);
        let mut vis_rt =
            VisionGpuModelRuntime::load_from_bytes(&mut cortex, &vis_f32).expect("load F32 DHVIS");
        assert!(cortex.allocated_device_bytes() > 0);
        let gpu_out = vis_rt
            .encode_patches(&mut cortex, &prep)
            .expect("batched 27L ViT encode_patches");
        assert_eq!(gpu_out.merged_tokens, oracle_out.merged_tokens);
        assert_eq!(gpu_out.out_hidden_size, oracle_out.out_hidden_size);
        let mut max_abs_err = 0.0f32;
        for (&a, &b) in gpu_out
            .visual_embeds
            .iter()
            .zip(oracle_out.visual_embeds.iter())
        {
            assert!(a.is_finite());
            max_abs_err = max_abs_err.max((a - b).abs());
        }
        assert!(
            max_abs_err <= 1e-4,
            "use_postshuffle_norm={use_postshuffle_norm}: max_abs_err {max_abs_err} > 1e-4"
        );
        vis_rt.release(&mut cortex).expect("release F32 vis");
        assert_eq!(
            cortex.allocated_device_bytes(),
            0,
            "VRAM leak after F32 encode_patches + release (use_postshuffle_norm={use_postshuffle_norm})"
        );

        // Quantized I8RowScale batched GPU-resident encode_patches vs FP32 oracle (cosine >= 0.995)
        let vis_i8 = build_dhvis001_image(&oracle_w, true);
        let mut vis_rt_i8 =
            VisionGpuModelRuntime::load_from_bytes(&mut cortex, &vis_i8).expect("load I8 DHVIS");
        let gpu_i8_out = vis_rt_i8
            .encode_patches(&mut cortex, &prep)
            .expect("batched 27L ViT I8 encode_patches");
        let cos = cosine_similarity_f32(&gpu_i8_out.visual_embeds, &oracle_out.visual_embeds);
        assert!(
            cos >= 0.995,
            "use_postshuffle_norm={use_postshuffle_norm}: I8 cosine_sim {cos:.6} < 0.995"
        );
        vis_rt_i8.release(&mut cortex).expect("release I8 vis");
        assert_eq!(
            cortex.allocated_device_bytes(),
            0,
            "VRAM leak after I8 encode_patches + release (use_postshuffle_norm={use_postshuffle_norm})"
        );
    }

    // Verify dedicated vision PTX kernels were actively dispatched and legacy GeGLU workaround was NEVER used.
    assert!(
        cortex.module_launch_count(BUILTIN_VIS_GELU_TANH_F32_MODULE_ID) >= 27 * 4,
        "expected dedicated unary tanh-GELU launches across 27L ViT"
    );
    assert!(
        cortex.module_launch_count(BUILTIN_VIS_GELU_ERF_F32_MODULE_ID) >= 4,
        "expected dedicated unary erf-GELU launches for GPU-resident PatchMerger"
    );
    assert!(
        cortex.module_launch_count(BUILTIN_VIS_BIAS_ADD_2D_F32_MODULE_ID) >= (1 + 27 * 4 + 2) * 4,
        "expected single-launch 2D bias add across PatchEmbed, 27L ViT, and PatchMerger"
    );
    assert_eq!(
        cortex.module_launch_count(BUILTIN_GEGLU_F32_MODULE_ID),
        0,
        "legacy GeGLU + ones_off workaround must be completely retired from vision encode_patches"
    );

    // Verify all 3 new vision PTX modules are registered in BUILTIN_HOT_PTX_MODULES (self-verify audit table)
    // and every vision + hot PTX module passes the 0-spill <=128-reg gate.
    for &(mod_id, _, _) in BUILTIN_VISION_EXTRA_PTX_MODULES {
        assert!(
            BUILTIN_HOT_PTX_MODULES.iter().any(|&(id, _, _)| id == mod_id),
            "{mod_id} must be registered in BUILTIN_HOT_PTX_MODULES for self-verify zero-spill audit"
        );
    }
    let audit_attrs = cortex
        .audit_hot_kernels_zero_spill()
        .expect("audit_hot_kernels_zero_spill must pass for all hot + vision PTX modules");
    assert!(audit_attrs.len() >= BUILTIN_HOT_PTX_MODULES.len() + 2);
    for &mod_id in &[
        BUILTIN_LAYERNORM_F32_MODULE_ID,
        BUILTIN_VIT_MHA_STEP_F32_MODULE_ID,
        BUILTIN_VIS_GELU_TANH_F32_MODULE_ID,
        BUILTIN_VIS_GELU_ERF_F32_MODULE_ID,
        BUILTIN_VIS_BIAS_ADD_2D_F32_MODULE_ID,
    ] {
        let attr = cortex
            .query_kernel_jit_attr(mod_id)
            .expect("query vision kernel jit attr");
        assert_eq!(attr.local_size_bytes, 0, "{mod_id} incurred local spill");
        assert!(
            attr.num_regs <= MAX_HOT_PTX_KERNEL_REGS,
            "{mod_id} regs {} > {MAX_HOT_PTX_KERNEL_REGS}",
            attr.num_regs
        );
        assert!(
            attr.passes_zero_spill_gate(),
            "{mod_id} failed passes_zero_spill_gate()"
        );
    }
}
