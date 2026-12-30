// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! End-to-end integration verification suite for DAEHAN v3.5 Track 1·2·3 GPU PTX (`daehan-cortex-gpu`):
//! - PTX JIT `0-Spill` (`local_size_bytes == 0`, `num_regs <= 128`) & `SOL%` roofline hard gate
//! - Planar `RHT_INT8` Walsh-Hadamard KV cache (`D in {64, 128, 256, 512}`, `-74.6%` VRAM at `D=256`,
//!   cosine `> 0.999`, `|x| >= 2^119` extreme-exponent guard, `NaN`/`scale==0` atomic `F32` fallback,
//!   and `PrefixStateSnapshot` CRC32C round-trip in both `RhtInt8` and `F32` modes)
//! - Fused trunk epilogues (`ResidualAdd -> RMSNorm -> Q8_1` & `SwiGLU -> Q8_1`) with `0`-ULP parity
//!   and `0`-LSB `Q24.40` downstream MoE parity (`M = 1..=4`)
//! - Pre-allocated `GpuParallelSampler` (`post_init_alloc_bytes == 0`, `T <= 1e-6` exact greedy
//!   lowest-index argmax parity, and `T > 0` `top_p`/`min_p`/penalties deterministic `xorshift64*`).

use daehan_contract::{
    compute_hot_tensor_payload_crc32c, GpuDeviceCaps, HotTensorDescriptor, HotTensorDtype,
    HotTensorRole, HotWeightsHeader, KvQuantMode, WeightQuantKind, HOT_LAYER_GLOBAL,
    HOT_PAYLOAD_ALIGN, HOT_TENSOR_DESCRIPTOR_SIZE, HOT_WEIGHTS_HEADER_SIZE,
    MAX_HOT_PTX_KERNEL_REGS, RHT_SUPPORTED_HEAD_DIMS,
};
use daehan_cortex_gpu::{
    compute_device_sol_report, f32_kv_token_bytes, gpu_sample_token_reference_f32,
    kv_mode_byte_savings_fraction, launch_fused_residual_rmsnorm_q8_1_f32,
    launch_fused_swiglu_q8_1_f32, launch_rht_kv_write_planar_i8_f32, launch_rht_transform_f32,
    load_builtin_hot_kernels, planar_rht_kv_token_bytes, q4_superblock_dp4a, CortexError,
    GpuParallelSampler, GpuSamplerParams, HotCortexPort, HotGpuModelRuntime, KernelArg,
    KernelLaunchSpec, SimHotCortex, BUILTIN_FUSED_RESIDUAL_RMSNORM_Q8_1_F32_MODULE_ID,
    BUILTIN_FUSED_SWIGLU_Q8_1_F32_MODULE_ID, BUILTIN_GQA_ATTN_STEP_F32_MODULE_ID,
    BUILTIN_GQA_ATTN_STEP_RHT_I8_KV_F32_MODULE_ID, BUILTIN_GPU_SAMPLE_TOKEN_F32_MODULE_ID,
    BUILTIN_HOT_PTX_MODULES, BUILTIN_QUANTIZE_Q8_1_F32_MODULE_ID,
    BUILTIN_RESIDUAL_SCALE_ADD_F32_MODULE_ID, BUILTIN_RHT_KV_WRITE_PLANAR_I8_F32_MODULE_ID,
    BUILTIN_RHT_TRANSFORM_F32_MODULE_ID, BUILTIN_RMSNORM_F32_MODULE_ID,
    BUILTIN_RMSNORM_ZERO_CENTERED_F32_MODULE_ID, BUILTIN_SWIGLU_F32_MODULE_ID,
    GPU_SAMPLER_STAGE_BYTES, GPU_SAMPLER_STATS16_BYTES, Q8_1_BLOCK_BYTES,
    RHT_FALLBACK_SCALE_SENTINEL,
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

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-18)
}

/// Deterministic minimal 1-layer pure-GQA `DHHOT002` model builder (`head_dim = 256`) for testing
/// `HotGpuModelRuntime` KV VRAM savings (`RhtInt8` vs `F32`) and `PrefixStateSnapshot` CRC32C.
fn build_minimal_gqa_hot_image(head_dim: usize, num_heads: usize, num_kv_heads: usize) -> Vec<u8> {
    let h_dim = 64usize;
    let i_dim = 64usize;
    let vocab_size = 32usize;
    let experts = 2usize;
    let gqa_attn_dim = num_heads * head_dim;
    let gqa_kv_dim = num_kv_heads * head_dim;

    struct Pending {
        layer_idx: u16,
        role: HotTensorRole,
        expert_id: u32,
        rows: u32,
        cols: u32,
        data: Vec<u8>,
    }

    let det_vec = |seed: usize, len: usize, scale: f32| -> Vec<u8> {
        let mut vals = Vec::with_capacity(len);
        for i in 0..len {
            let v = (((seed * 37 + i * 19 + 7) % 101) as f32 - 50.0) * scale;
            vals.push(v);
        }
        f32s_to_le(&vals)
    };

    let mut pending: Vec<Pending> = Vec::new();
    let mut push = |layer_idx: u16, role: HotTensorRole, expert_id: u32, rows: usize, cols: usize, seed: usize, scale: f32| {
        pending.push(Pending {
            layer_idx,
            role,
            expert_id,
            rows: rows as u32,
            cols: cols as u32,
            data: det_vec(seed, rows * cols, scale),
        });
    };

    // Layer 0 (GQA): deltanet_stride = 1 makes layer 0 satisfy (0 + 1) % 1 == 0 -> GQA!
    push(0, HotTensorRole::LayerAttnNorm, 0, 1, h_dim, 1, 0.02);
    push(0, HotTensorRole::LayerPostAttnNorm, 0, 1, h_dim, 2, 0.02);
    push(0, HotTensorRole::GqaQProj, 0, gqa_attn_dim, h_dim, 3, 0.01);
    push(0, HotTensorRole::GqaQGateProj, 0, gqa_attn_dim, h_dim, 4, 0.01);
    push(0, HotTensorRole::GqaKProj, 0, gqa_kv_dim, h_dim, 5, 0.01);
    push(0, HotTensorRole::GqaVProj, 0, gqa_kv_dim, h_dim, 6, 0.01);
    push(0, HotTensorRole::GqaQNorm, 0, 1, head_dim, 7, 0.02);
    push(0, HotTensorRole::GqaKNorm, 0, 1, head_dim, 8, 0.02);
    push(0, HotTensorRole::GqaOProj, 0, h_dim, gqa_attn_dim, 9, 0.01);
    push(0, HotTensorRole::MoeRouterGate, 0, experts, h_dim, 10, 0.02);
    for e in 0..experts as u32 {
        push(0, HotTensorRole::HotExpertGate, e, i_dim, h_dim, 20 + e as usize, 0.01);
        push(0, HotTensorRole::HotExpertUp, e, i_dim, h_dim, 30 + e as usize, 0.01);
        push(0, HotTensorRole::HotExpertDown, e, h_dim, i_dim, 40 + e as usize, 0.01);
    }
    // Global tensors (TokenEmbed last = Host-Tail)
    push(HOT_LAYER_GLOBAL, HotTensorRole::FinalNorm, 0, 1, h_dim, 50, 0.02);
    push(HOT_LAYER_GLOBAL, HotTensorRole::LmHead, 0, vocab_size, h_dim, 51, 0.01);
    push(HOT_LAYER_GLOBAL, HotTensorRole::TokenEmbed, 0, vocab_size, h_dim, 52, 0.02);

    let align_up = |n: usize| (n + HOT_PAYLOAD_ALIGN - 1) & !(HOT_PAYLOAD_ALIGN - 1);
    let table_end = HOT_WEIGHTS_HEADER_SIZE + pending.len() * HOT_TENSOR_DESCRIPTOR_SIZE;
    let mut cursor = align_up(table_end);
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
        1,              // num_layers
        1,              // deltanet_stride -> layer 0 is GQA!
        h_dim as u32,
        i_dim as u32,
        num_heads as u16,
        num_kv_heads as u16,
        head_dim as u16,
        64,             // rotary_dim
        2,              // delta_num_k_heads
        2,              // delta_num_v_heads
        32,             // delta_head_dim
        4,              // conv_kernel_dim
        experts as u16,
        1,              // active_top_k
        10_000.0,       // rope_theta
        1,              // rms_eps_micro (1e-6)
        descs.len() as u32,
    );
    image[..HOT_WEIGHTS_HEADER_SIZE].copy_from_slice(&header.to_le_bytes());
    for (i, d) in descs.iter().enumerate() {
        let off = HOT_WEIGHTS_HEADER_SIZE + i * HOT_TENSOR_DESCRIPTOR_SIZE;
        image[off..off + HOT_TENSOR_DESCRIPTOR_SIZE].copy_from_slice(&d.to_le_bytes());
    }
    image
}

#[test]
fn test_v35_ptx_jit_zero_spill_gate_and_sol_report() {
    let mut cortex = SimHotCortex::new(4).expect("open SimHotCortex");
    cortex.wake_p0_if_needed().expect("wake P0");
    load_builtin_hot_kernels(&mut cortex).expect("load all built-in + v3.5 PTX kernels");

    // 1. Every single built-in + new v3.5 hot PTX module MUST pass zero-spill & <=128-reg gate!
    let report = cortex
        .audit_hot_kernels_zero_spill()
        .expect("all built-in + v3.5 PTX modules must pass 0-spill <=128-reg gate");
    assert!(report.len() >= BUILTIN_HOT_PTX_MODULES.len());
    for attr in &report {
        assert_eq!(
            attr.local_size_bytes, 0,
            "kernel '{}' incurred local spill {} B",
            attr.module_name, attr.local_size_bytes
        );
        assert!(
            attr.num_regs <= MAX_HOT_PTX_KERNEL_REGS,
            "kernel '{}' regs {} > {}",
            attr.module_name, attr.num_regs, MAX_HOT_PTX_KERNEL_REGS
        );
        assert!(attr.max_threads_per_block > 0);
        assert!(attr.passes_zero_spill_gate());
    }

    for &mod_id in &[
        BUILTIN_RHT_TRANSFORM_F32_MODULE_ID,
        BUILTIN_RHT_KV_WRITE_PLANAR_I8_F32_MODULE_ID,
        BUILTIN_GQA_ATTN_STEP_RHT_I8_KV_F32_MODULE_ID,
        BUILTIN_FUSED_RESIDUAL_RMSNORM_Q8_1_F32_MODULE_ID,
        BUILTIN_FUSED_SWIGLU_Q8_1_F32_MODULE_ID,
        BUILTIN_GPU_SAMPLE_TOKEN_F32_MODULE_ID,
    ] {
        let attr = cortex
            .query_kernel_jit_attr(mod_id)
            .expect("query v3.5 kernel jit attr");
        assert_eq!(attr.local_size_bytes, 0);
        assert!(attr.num_regs <= MAX_HOT_PTX_KERNEL_REGS);
        assert!(attr.passes_zero_spill_gate());
    }

    // 2. Negative fail-closed check: PTX with `.local` spill MUST fail at load time!
    let mut bad_local = SimHotCortex::new(2).expect("open bad_local sim");
    let spilling_ptx = b"\
.version 7.0\n.target sm_80\n.address_size 64\n\
.visible .entry bad_spill_k() {\n\
    .local .align 4 .b8 __local_depot0[64];\n\
    ret;\n\
}\n\0";
    assert!(matches!(
        bad_local.load_module_image("bad_spill_mod", spilling_ptx, "bad_spill_k"),
        Err(CortexError::PtxKernelZeroSpillGateFailed {
            local_size_bytes: 64,
            ..
        })
    ));

    // 3. Negative fail-closed check: PTX exceeding 128 physical regs MUST fail at load time!
    let mut bad_regs = SimHotCortex::new(2).expect("open bad_regs sim");
    let bloated_ptx = b"\
.version 7.0\n.target sm_80\n.address_size 64\n\
.visible .entry bad_regs_k() {\n\
    .reg .b32 %r<260>;\n\
    ret;\n\
}\n\0";
    assert!(matches!(
        bad_regs.load_module_image("bad_regs_mod", bloated_ptx, "bad_regs_k"),
        Err(CortexError::PtxKernelZeroSpillGateFailed { num_regs, .. }) if num_regs > MAX_HOT_PTX_KERNEL_REGS
    ));

    // 4. `compute_device_sol_report` finite bounds + fail-closed zero on invalid elapsed_s.
    let caps = GpuDeviceCaps::simulated_default();
    let sol = compute_device_sol_report(&caps, 504_000_000, 1_000_000_000, 0.002);
    assert!(sol.achieved_gbps.is_finite() && sol.achieved_gbps > 0.0);
    assert!(sol.peak_bw_gbps.is_finite() && sol.peak_bw_gbps > 0.0);
    assert!(sol.peak_tflops.is_finite() && sol.peak_tflops > 0.0);
    assert!(sol.bw_sol_pct.is_finite() && sol.bw_sol_pct > 0.0 && sol.bw_sol_pct <= 100.0);
    assert!(sol.effective_sol_pct >= sol.bw_sol_pct);

    let zero_sol = compute_device_sol_report(&caps, 1_000_000, 1_000_000, 0.0);
    assert_eq!(zero_sol.effective_sol_pct, 0.0);
    let nan_sol = compute_device_sol_report(&caps, 1_000_000, 1_000_000, f64::NAN);
    assert_eq!(nan_sol.effective_sol_pct, 0.0);
}

#[test]
fn test_v35_rht_int8_kv_all_dims_extreme_fallback_and_snapshot_roundtrip() {
    // 1. Exact planar byte savings at D=256: 260 B vs 1024 B = -74.609%!
    let rht_b = planar_rht_kv_token_bytes(4, 256);
    let f32_b = f32_kv_token_bytes(4, 256);
    assert_eq!(rht_b, 4 * 260);
    assert_eq!(f32_b, 4 * 1024);
    let savings = kv_mode_byte_savings_fraction(KvQuantMode::RhtInt8, 256);
    assert!((savings - 0.74609375).abs() < 1e-6);

    let mut cortex = SimHotCortex::new(4).expect("open SimHotCortex");
    cortex.wake_p0_if_needed().expect("wake P0");
    load_builtin_hot_kernels(&mut cortex).expect("load kernels");

    // 2. Test all D in {64, 128, 256, 512}: rotated attention cosine > 0.999 vs exact F32 GQA!
    for &d in &RHT_SUPPORTED_HEAD_DIMS {
        let num_heads = 4usize;
        let num_kv_heads = 2usize;
        let seq_len = 8usize;
        let q_len = num_heads * d;
        let kv_dim = num_kv_heads * d;

        let mut q_raw = vec![0.0f32; q_len];
        let mut q_gate = vec![0.0f32; q_len];
        let mut k_seq = vec![0.0f32; seq_len * kv_dim];
        let mut v_seq = vec![0.0f32; seq_len * kv_dim];
        for i in 0..q_len {
            q_raw[i] = (((i * 29 + 7) % 103) as f32 - 51.0) * 0.03;
            q_gate[i] = (((i * 13 + 5) % 41) as f32 - 20.0) * 0.05;
        }
        for i in 0..seq_len * kv_dim {
            k_seq[i] = (((i * 17 + 11) % 97) as f32 - 48.0) * 0.025;
            v_seq[i] = (((i * 23 + 3) % 89) as f32 - 44.0) * 0.025;
        }
        // Inject heavy-tailed outlier channels into K & V to stress Walsh-Hadamard incoherence!
        k_seq[5] = 18.0;
        k_seq[kv_dim + d - 1] = -14.5;
        v_seq[2 * kv_dim + 11] = 12.0;

        // F32 reference via BUILTIN_GQA_ATTN_STEP_F32_MODULE_ID
        let buf_q_ref = cortex.alloc_device_buffer(q_len * 4).unwrap();
        let buf_qg = cortex.alloc_device_buffer(q_len * 4).unwrap();
        let buf_k_ref = cortex.alloc_device_buffer(seq_len * kv_dim * 4).unwrap();
        let buf_v_ref = cortex.alloc_device_buffer(seq_len * kv_dim * 4).unwrap();
        let buf_out_ref = cortex.alloc_device_buffer(q_len * 4).unwrap();
        let buf_sc = cortex.alloc_device_buffer(num_heads * seq_len * 4).unwrap();
        cortex.upload_device_buffer(buf_q_ref, 0, &f32s_to_le(&q_raw)).unwrap();
        cortex.upload_device_buffer(buf_qg, 0, &f32s_to_le(&q_gate)).unwrap();
        cortex.upload_device_buffer(buf_k_ref, 0, &f32s_to_le(&k_seq)).unwrap();
        cortex.upload_device_buffer(buf_v_ref, 0, &f32s_to_le(&v_seq)).unwrap();

        let ref_spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_GQA_ATTN_STEP_F32_MODULE_ID,
            num_heads as u32,
            32,
            0,
        );
        cortex
            .launch_kernel_with_args(
                &ref_spec,
                &[
                    KernelArg::DeviceBuffer { buffer_id: buf_q_ref, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: buf_qg, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: buf_k_ref, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: buf_v_ref, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: buf_out_ref, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: buf_sc, byte_offset: 0 },
                    KernelArg::U32(seq_len as u32),
                    KernelArg::U32(num_heads as u32),
                    KernelArg::U32(num_kv_heads as u32),
                    KernelArg::U32(d as u32),
                    KernelArg::U32(kv_dim as u32),
                ],
            )
            .expect("launch F32 GQA ref");
        let mut raw_ref = vec![0u8; q_len * 4];
        cortex.download_device_buffer(buf_out_ref, 0, &mut raw_ref).unwrap();
        let out_ref = le_to_f32s(&raw_ref);

        // Planar RHT_INT8 path: rotate Q -> write K/V planar -> rotated-space GQA attn
        let buf_q_rot = cortex.alloc_device_buffer(q_len * 4).unwrap();
        let buf_k_codes = cortex.alloc_device_buffer(seq_len * kv_dim).unwrap();
        let buf_k_scales = cortex.alloc_device_buffer(seq_len * num_kv_heads * 4).unwrap();
        let buf_k_fb = cortex.alloc_device_buffer(seq_len * kv_dim * 4).unwrap();
        let buf_v_codes = cortex.alloc_device_buffer(seq_len * kv_dim).unwrap();
        let buf_v_scales = cortex.alloc_device_buffer(seq_len * num_kv_heads * 4).unwrap();
        let buf_v_fb = cortex.alloc_device_buffer(seq_len * kv_dim * 4).unwrap();
        let buf_out_rht = cortex.alloc_device_buffer(q_len * 4).unwrap();

        launch_rht_transform_f32(&mut cortex, buf_q_ref, 0, buf_q_rot, 0, num_heads, d, false, 0)
            .expect("forward RHT Q");
        for t in 0..seq_len {
            let off = t * kv_dim * 4;
            launch_rht_kv_write_planar_i8_f32(
                &mut cortex, buf_k_ref, off, buf_k_codes, 0, buf_k_scales, 0, buf_k_fb, 0, t,
                num_kv_heads, d, seq_len, 0,
            )
            .expect("write planar RHT K");
            launch_rht_kv_write_planar_i8_f32(
                &mut cortex, buf_v_ref, off, buf_v_codes, 0, buf_v_scales, 0, buf_v_fb, 0, t,
                num_kv_heads, d, seq_len, 0,
            )
            .expect("write planar RHT V");
        }
        let rht_spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_GQA_ATTN_STEP_RHT_I8_KV_F32_MODULE_ID,
            num_heads as u32,
            32,
            0,
        );
        cortex
            .launch_kernel_with_args(
                &rht_spec,
                &[
                    KernelArg::DeviceBuffer { buffer_id: buf_q_rot, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: buf_qg, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: buf_k_codes, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: buf_k_scales, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: buf_k_fb, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: buf_v_codes, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: buf_v_scales, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: buf_v_fb, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: buf_out_rht, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: buf_sc, byte_offset: 0 },
                    KernelArg::U32(seq_len as u32),
                    KernelArg::U32(num_heads as u32),
                    KernelArg::U32(num_kv_heads as u32),
                    KernelArg::U32(d as u32),
                    KernelArg::U32((1u32 << 16) | (seq_len as u32)),
                ],
            )
            .expect("launch RHT_INT8 GQA");
        let mut raw_rht = vec![0u8; q_len * 4];
        cortex.download_device_buffer(buf_out_rht, 0, &mut raw_rht).unwrap();
        let out_rht = le_to_f32s(&raw_rht);

        let cos = cosine_sim(&out_ref, &out_rht);
        assert!(cos > 0.999, "D={d}: RHT_INT8 attention cosine {cos} <= 0.999");

        for b in [
            buf_q_ref, buf_qg, buf_k_ref, buf_v_ref, buf_out_ref, buf_sc, buf_q_rot,
            buf_k_codes, buf_k_scales, buf_k_fb, buf_v_codes, buf_v_scales, buf_v_fb, buf_out_rht,
        ] {
            cortex.free_device_buffer(b).unwrap();
        }
    }

    // 3. Extreme exponent `|x_i| >= 2^119` AND `NaN` / `scale == 0.0` atomic F32 fallback!
    let d = 64usize;
    let buf_in = cortex.alloc_device_buffer(d * 4).unwrap();
    let buf_out = cortex.alloc_device_buffer(d * 4).unwrap();
    let buf_codes = cortex.alloc_device_buffer(4 * d).unwrap();
    let buf_scales = cortex.alloc_device_buffer(4 * 4).unwrap();
    let buf_fb = cortex.alloc_device_buffer(4 * d * 4).unwrap();

    // Slot 0: extreme exponent 2^119 -> MUST stay finite & quantize cleanly without overflow!
    let mut ext_vec = vec![0.0f32; d];
    ext_vec[0] = 2.0f32.powi(119);
    ext_vec[31] = -1.5f32 * 2.0f32.powi(119);
    cortex.upload_device_buffer(buf_in, 0, &f32s_to_le(&ext_vec)).unwrap();
    launch_rht_transform_f32(&mut cortex, buf_in, 0, buf_out, 0, 1, d, false, 0).unwrap();
    let mut ext_rot_raw = vec![0u8; d * 4];
    cortex.download_device_buffer(buf_out, 0, &mut ext_rot_raw).unwrap();
    let ext_rot = le_to_f32s(&ext_rot_raw);
    assert!(ext_rot.iter().all(|v| v.is_finite()), "|x|>=2^119 RHT overflowed to non-finite");

    launch_rht_kv_write_planar_i8_f32(
        &mut cortex, buf_in, 0, buf_codes, 0, buf_scales, 0, buf_fb, 0, 0, 1, d, 4, 0,
    )
    .unwrap();

    // Slot 1: NaN input -> atomic scale = -1.0f32 fallback!
    let mut nan_vec = vec![1.0f32; d];
    nan_vec[7] = f32::NAN;
    cortex.upload_device_buffer(buf_in, 0, &f32s_to_le(&nan_vec)).unwrap();
    launch_rht_kv_write_planar_i8_f32(
        &mut cortex, buf_in, 0, buf_codes, 0, buf_scales, 0, buf_fb, 0, 1, 1, d, 4, 0,
    )
    .unwrap();

    // Slot 2: all-zero (`scale == 0.0`) -> atomic scale = -1.0f32 fallback!
    let zero_vec = vec![0.0f32; d];
    cortex.upload_device_buffer(buf_in, 0, &f32s_to_le(&zero_vec)).unwrap();
    launch_rht_kv_write_planar_i8_f32(
        &mut cortex, buf_in, 0, buf_codes, 0, buf_scales, 0, buf_fb, 0, 2, 1, d, 4, 0,
    )
    .unwrap();

    let mut scales_raw = vec![0u8; 4 * 4];
    cortex.download_device_buffer(buf_scales, 0, &mut scales_raw).unwrap();
    let scales = le_to_f32s(&scales_raw);
    assert!(scales[0].is_finite() && scales[0] > 0.0, "2^119 slot should quantize cleanly");
    assert_eq!(scales[1], RHT_FALLBACK_SCALE_SENTINEL, "NaN slot must write atomic -1.0 sentinel");
    assert_eq!(scales[2], RHT_FALLBACK_SCALE_SENTINEL, "scale==0 slot must write atomic -1.0 sentinel");

    // Verify sanitized raw F32 fallback payload for slot 1 has 0.0 at NaN lane and 1.0 elsewhere.
    let mut fb_slot1_raw = vec![0u8; d * 4];
    cortex.download_device_buffer(buf_fb, d * 4, &mut fb_slot1_raw).unwrap();
    let fb_slot1 = le_to_f32s(&fb_slot1_raw);
    assert_eq!(fb_slot1[7], 0.0);
    assert_eq!(fb_slot1[0], 1.0);
    for b in [buf_in, buf_out, buf_codes, buf_scales, buf_fb] {
        cortex.free_device_buffer(b).unwrap();
    }

    // 4. HotGpuModelRuntime KV VRAM savings (~74.6% at D=256) + PrefixStateSnapshot CRC32C round-trip!
    let hot_img = build_minimal_gqa_hot_image(256, 4, 2);
    let mut rt = HotGpuModelRuntime::load_from_bytes(&mut cortex, &hot_img, 64)
        .expect("load minimal GQA HotGpuModelRuntime");
    assert_eq!(rt.kv_quant_mode(), KvQuantMode::RhtInt8);
    let rht_kv_bytes = rt.kv_cache_allocated_bytes();

    // Run 3 tokens in RhtInt8 mode, capture snapshot, verify CRC32C + tamper rejection + bit-exact restore!
    let mut hidden = vec![0.0f32; 64];
    let mut post_norm = vec![0.0f32; 64];
    let mut router = vec![0.0f32; 2];
    let mut shared = vec![0.0f32; 64];
    let mut logits_before = vec![0.0f32; 32];
    for (pos, &tok) in [1u32, 5, 9].iter().enumerate() {
        rt.begin_token_hidden(tok, &mut hidden).unwrap();
        rt.run_layer_attention_and_router(&mut cortex, 0, pos, &mut hidden, &mut post_norm, &mut router, &mut shared).unwrap();
    }
    let snap_rht = rt
        .snapshot_prefix_state(&mut cortex, &[1, 5, 9], &[], &hidden)
        .expect("snapshot RhtInt8 prefix");
    assert_eq!(snap_rht.kv_quant_mode, KvQuantMode::RhtInt8);
    assert!(snap_rht.verify_crc32c());
    assert_eq!(snap_rht.gqa_kv_scales.len(), 1);

    // Tampering with kv_quant_mode MUST invalidate CRC32C!
    let mut tampered = snap_rht.clone();
    tampered.kv_quant_mode = KvQuantMode::F32;
    assert!(!tampered.verify_crc32c());

    // Continue token 3 from live state vs restored snapshot -> MUST be bit-exact!
    let mut hidden_live = vec![0.0f32; 64];
    rt.begin_token_hidden(12, &mut hidden_live).unwrap();
    rt.run_layer_attention_and_router(&mut cortex, 0, 3, &mut hidden_live, &mut post_norm, &mut router, &mut shared).unwrap();
    rt.run_final_lm_head(&mut cortex, &hidden_live, &mut logits_before).unwrap();

    rt.reset_state(&mut cortex).unwrap();
    rt.restore_prefix_state(&mut cortex, &snap_rht).expect("restore RhtInt8 snapshot");
    let mut hidden_restored = vec![0.0f32; 64];
    let mut logits_after = vec![0.0f32; 32];
    rt.begin_token_hidden(12, &mut hidden_restored).unwrap();
    rt.run_layer_attention_and_router(&mut cortex, 0, 3, &mut hidden_restored, &mut post_norm, &mut router, &mut shared).unwrap();
    rt.run_final_lm_head(&mut cortex, &hidden_restored, &mut logits_after).unwrap();
    assert_eq!(logits_before, logits_after, "RhtInt8 snapshot restore must be bit-exact");

    // Switch to F32 opt-out mode: verify ~74.6% VRAM savings & F32 snapshot round-trip!
    rt.set_kv_quant_mode(&mut cortex, KvQuantMode::F32).expect("switch to F32");
    assert_eq!(rt.kv_quant_mode(), KvQuantMode::F32);
    let f32_kv_bytes = rt.kv_cache_allocated_bytes();
    let realized_savings = 1.0 - (rht_kv_bytes as f64) / (f32_kv_bytes as f64);
    assert!(
        (realized_savings - 0.74609375).abs() < 0.01,
        "expected ~74.6% KV VRAM savings at D=256, got {:.4}% ({rht_kv_bytes} vs {f32_kv_bytes})",
        realized_savings * 100.0
    );
    // Restoring an RhtInt8 snapshot while in F32 mode MUST fail closed!
    assert!(rt.restore_prefix_state(&mut cortex, &snap_rht).is_err());

    rt.begin_token_hidden(1, &mut hidden).unwrap();
    rt.run_layer_attention_and_router(&mut cortex, 0, 0, &mut hidden, &mut post_norm, &mut router, &mut shared).unwrap();
    let snap_f32 = rt.snapshot_prefix_state(&mut cortex, &[1], &[], &hidden).expect("snapshot F32");
    assert_eq!(snap_f32.kv_quant_mode, KvQuantMode::F32);
    assert!(snap_f32.verify_crc32c());
    assert!(snap_f32.gqa_kv_scales.is_empty());
    rt.reset_state(&mut cortex).unwrap();
    rt.restore_prefix_state(&mut cortex, &snap_f32).expect("restore F32 snapshot");
    rt.release(&mut cortex).unwrap();
}

#[test]
fn test_v35_fused_epilogue_zero_ulp_parity_and_q24_40_moe() {
    let mut cortex = SimHotCortex::new(4).expect("open SimHotCortex");
    cortex.wake_p0_if_needed().expect("wake P0");
    load_builtin_hot_kernels(&mut cortex).expect("load kernels");

    let h_dim = 512usize;
    let m_width = 4usize;
    let blocks = h_dim / 256;
    let q8_stride = blocks * Q8_1_BLOCK_BYTES;
    let eps = 1e-6f32;

    let hidden_init: Vec<f32> = (0..m_width * h_dim)
        .map(|i| (((i * 19 + 5) % 97) as f32 - 48.0) * 0.04)
        .collect();
    let delta: Vec<f32> = (0..m_width * h_dim)
        .map(|i| (((i * 31 + 13) % 83) as f32 - 41.0) * 0.03)
        .collect();
    let weight: Vec<f32> = (0..h_dim)
        .map(|i| 0.8 + ((i * 11 + 3) % 29) as f32 * 0.015)
        .collect();

    // Test both standard (`zero_centered = false`) and Gemma/Qwen4 (`zero_centered = true`)
    for &zero_centered in &[false, true] {
        // Unfused path: ResidualAdd -> RMSNorm -> Quantize_Q8_1
        let b_h_u = cortex.alloc_device_buffer(m_width * h_dim * 4).unwrap();
        let b_d = cortex.alloc_device_buffer(m_width * h_dim * 4).unwrap();
        let b_w = cortex.alloc_device_buffer(h_dim * 4).unwrap();
        let b_n_u = cortex.alloc_device_buffer(m_width * h_dim * 4).unwrap();
        let b_q_u = cortex.alloc_device_buffer(m_width * q8_stride).unwrap();
        cortex.upload_device_buffer(b_h_u, 0, &f32s_to_le(&hidden_init)).unwrap();
        cortex.upload_device_buffer(b_d, 0, &f32s_to_le(&delta)).unwrap();
        cortex.upload_device_buffer(b_w, 0, &f32s_to_le(&weight)).unwrap();

        let res_spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_RESIDUAL_SCALE_ADD_F32_MODULE_ID,
            ((m_width * h_dim) as u32).div_ceil(128),
            128,
            0,
        );
        cortex
            .launch_kernel_with_args(
                &res_spec,
                &[
                    KernelArg::DeviceBuffer { buffer_id: b_h_u, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_d, byte_offset: 0 },
                    KernelArg::U32((m_width * h_dim) as u32),
                    KernelArg::F32(1.0),
                ],
            )
            .unwrap();

        let norm_mod = if zero_centered {
            BUILTIN_RMSNORM_ZERO_CENTERED_F32_MODULE_ID
        } else {
            BUILTIN_RMSNORM_F32_MODULE_ID
        };
        let norm_spec = KernelLaunchSpec::single_layer_1d(norm_mod, m_width as u32, 32, 0);
        cortex
            .launch_kernel_with_args(
                &norm_spec,
                &[
                    KernelArg::DeviceBuffer { buffer_id: b_h_u, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_w, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_n_u, byte_offset: 0 },
                    KernelArg::U32(m_width as u32),
                    KernelArg::U32(h_dim as u32),
                    KernelArg::F32(eps),
                ],
            )
            .unwrap();

        let q8_spec = KernelLaunchSpec::single_layer_2d(
            BUILTIN_QUANTIZE_Q8_1_F32_MODULE_ID,
            blocks as u32,
            m_width as u32,
            32,
            0,
        );
        cortex
            .launch_kernel_with_args(
                &q8_spec,
                &[
                    KernelArg::DeviceBuffer { buffer_id: b_n_u, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_q_u, byte_offset: 0 },
                    KernelArg::U32(h_dim as u32),
                    KernelArg::U32(m_width as u32),
                    KernelArg::U32(h_dim as u32),
                    KernelArg::U32(q8_stride as u32),
                ],
            )
            .unwrap();

        // Fused path: single launch `daehan_fused_residual_rmsnorm_q8_1_f32`
        let b_h_f = cortex.alloc_device_buffer(m_width * h_dim * 4).unwrap();
        let b_n_f = cortex.alloc_device_buffer(m_width * h_dim * 4).unwrap();
        let b_q_f = cortex.alloc_device_buffer(m_width * q8_stride).unwrap();
        cortex.upload_device_buffer(b_h_f, 0, &f32s_to_le(&hidden_init)).unwrap();

        launch_fused_residual_rmsnorm_q8_1_f32(
            &mut cortex, b_h_f, 0, b_d, 0, b_w, 0, b_n_f, 0, b_q_f, 0, h_dim, m_width,
            q8_stride, eps, zero_centered, 1.0, 0,
        )
        .expect("launch fused residual+rmsnorm+q8_1");

        let mut h_u = vec![0u8; m_width * h_dim * 4];
        let mut h_f = vec![0u8; m_width * h_dim * 4];
        let mut n_u = vec![0u8; m_width * h_dim * 4];
        let mut n_f = vec![0u8; m_width * h_dim * 4];
        let mut q_u = vec![0u8; m_width * q8_stride];
        let mut q_f = vec![0u8; m_width * q8_stride];
        cortex.download_device_buffer(b_h_u, 0, &mut h_u).unwrap();
        cortex.download_device_buffer(b_h_f, 0, &mut h_f).unwrap();
        cortex.download_device_buffer(b_n_u, 0, &mut n_u).unwrap();
        cortex.download_device_buffer(b_n_f, 0, &mut n_f).unwrap();
        cortex.download_device_buffer(b_q_u, 0, &mut q_u).unwrap();
        cortex.download_device_buffer(b_q_f, 0, &mut q_f).unwrap();

        assert_eq!(h_u, h_f, "zero_centered={zero_centered}: residual 0-ULP mismatch");
        assert_eq!(n_u, n_f, "zero_centered={zero_centered}: rmsnorm 0-ULP mismatch");
        assert_eq!(q_u, q_f, "zero_centered={zero_centered}: Q8_1 0-ULP mismatch");

        for b in [b_h_u, b_d, b_w, b_n_u, b_q_u, b_h_f, b_n_f, b_q_f] {
            cortex.free_device_buffer(b).unwrap();
        }
    }

    // 2. Fused SwiGLU -> Q8_1 vs unfused SwiGLU + Quantize_Q8_1 (0-ULP + 0-LSB Q24.40 parity)
    let b_gate = cortex.alloc_device_buffer(m_width * h_dim * 4).unwrap();
    let b_up = cortex.alloc_device_buffer(m_width * h_dim * 4).unwrap();
    let b_act = cortex.alloc_device_buffer(m_width * h_dim * 4).unwrap();
    let b_q_unfused = cortex.alloc_device_buffer(m_width * q8_stride).unwrap();
    let b_q_fused = cortex.alloc_device_buffer(m_width * q8_stride).unwrap();
    cortex.upload_device_buffer(b_gate, 0, &f32s_to_le(&hidden_init)).unwrap();
    cortex.upload_device_buffer(b_up, 0, &f32s_to_le(&delta)).unwrap();

    let sw_spec = KernelLaunchSpec::single_layer_1d(
        BUILTIN_SWIGLU_F32_MODULE_ID,
        ((m_width * h_dim) as u32).div_ceil(128),
        128,
        0,
    );
    cortex
        .launch_kernel_with_args(
            &sw_spec,
            &[
                KernelArg::DeviceBuffer { buffer_id: b_gate, byte_offset: 0 },
                KernelArg::DeviceBuffer { buffer_id: b_up, byte_offset: 0 },
                KernelArg::DeviceBuffer { buffer_id: b_act, byte_offset: 0 },
                KernelArg::U32((m_width * h_dim) as u32),
            ],
        )
        .unwrap();
    let q8_spec = KernelLaunchSpec::single_layer_2d(
        BUILTIN_QUANTIZE_Q8_1_F32_MODULE_ID,
        blocks as u32,
        m_width as u32,
        32,
        0,
    );
    cortex
        .launch_kernel_with_args(
            &q8_spec,
            &[
                KernelArg::DeviceBuffer { buffer_id: b_act, byte_offset: 0 },
                KernelArg::DeviceBuffer { buffer_id: b_q_unfused, byte_offset: 0 },
                KernelArg::U32(h_dim as u32),
                KernelArg::U32(m_width as u32),
                KernelArg::U32(h_dim as u32),
                KernelArg::U32(q8_stride as u32),
            ],
        )
        .unwrap();

    launch_fused_swiglu_q8_1_f32(
        &mut cortex, b_gate, 0, b_up, 0, b_q_fused, 0, h_dim, m_width, h_dim, q8_stride, 0,
    )
    .expect("launch fused swiglu+q8_1");

    let mut q_unfused = vec![0u8; m_width * q8_stride];
    let mut q_fused = vec![0u8; m_width * q8_stride];
    cortex.download_device_buffer(b_q_unfused, 0, &mut q_unfused).unwrap();
    cortex.download_device_buffer(b_q_fused, 0, &mut q_fused).unwrap();
    assert_eq!(q_unfused, q_fused, "fused SwiGLU->Q8_1 must have 0-ULP parity");

    // Verify 0-LSB associative Q24.40 downstream MoE dot product parity for IQ4_XS and Q4_K!
    let w_row_f32: Vec<f32> = (0..h_dim).map(|i| ((i % 37) as f32 - 18.0) * 0.02).collect();
    for quant in [WeightQuantKind::Iq4Xs, WeightQuantKind::Q4K] {
        let w_q4 = q4_superblock_dp4a::quantize_f32_matrix_q4(quant, &w_row_f32, 1, h_dim).unwrap();
        for m in 0..m_width {
            let off = m * q8_stride;
            let acc_u = q4_superblock_dp4a::q4_row_dot_q24_40_exact(
                quant, &w_q4, &q_unfused[off..off + q8_stride], blocks,
            );
            let acc_f = q4_superblock_dp4a::q4_row_dot_q24_40_exact(
                quant, &w_q4, &q_fused[off..off + q8_stride], blocks,
            );
            assert_eq!(acc_u, acc_f, "Q24.40 downstream 0-LSB parity failed for {quant:?} m={m}");
        }
    }

    for b in [b_gate, b_up, b_act, b_q_unfused, b_q_fused] {
        cortex.free_device_buffer(b).unwrap();
    }
}

#[test]
fn test_v35_gpu_parallel_sampler_zero_alloc_greedy_and_stochastic_parity() {
    let mut cortex = SimHotCortex::new(4).expect("open SimHotCortex");
    cortex.wake_p0_if_needed().expect("wake P0");
    load_builtin_hot_kernels(&mut cortex).expect("load kernels");

    let vocab = 512usize;
    let mut sampler = GpuParallelSampler::init(&mut cortex, vocab).expect("init sampler");
    assert_eq!(sampler.vocab_size(), vocab);
    assert_eq!(
        sampler.init_alloc_bytes(),
        vocab * 8 + GPU_SAMPLER_STAGE_BYTES + GPU_SAMPLER_STATS16_BYTES
    );
    assert_eq!(sampler.post_init_alloc_bytes(), 0);

    let buf_logits = cortex.alloc_device_buffer(vocab * 4).unwrap();
    let baseline_alloc = cortex.allocated_device_bytes();

    // 1. Greedy parity (`T = 0.0` and `T = 1e-7 <= 1e-6`) with ties and NaN/+Inf masking!
    let mut logits = vec![-2.0f32; vocab];
    logits[17] = 5.5;
    logits[99] = 5.5; // exact tie -> lowest index (17) MUST win!
    logits[3] = f32::NAN;
    logits[4] = f32::INFINITY;
    cortex.upload_device_buffer(buf_logits, 0, &f32s_to_le(&logits)).unwrap();

    for temp in [0.0f32, 1e-7f32, 1e-6f32] {
        let params = GpuSamplerParams { temperature: temp, ..GpuSamplerParams::greedy() };
        let tok = sampler
            .sample_from_device_logits(&mut cortex, buf_logits, 0, &params, 0)
            .expect("greedy sample");
        assert_eq!(tok, 17, "T={temp} must match lowest-index argmax (17)");
    }

    // 2. Penalties suppress repeated token 17 so token 99 wins!
    sampler.record_token(&mut cortex, 17).expect("record tok 17");
    let pen_params = GpuSamplerParams::greedy().with_penalties(0.5, 0.25, 1.2);
    let tok_after_pen = sampler
        .sample_from_device_logits(&mut cortex, buf_logits, 0, &pen_params, 0)
        .expect("penalized greedy sample");
    assert_eq!(tok_after_pen, 99, "penalties on token 17 must promote token 99");
    sampler.reset_history(&mut cortex).expect("reset history");

    // 3. Stochastic sampling (`T > 0`, `top_p`, `min_p`, penalties): deterministic seed parity + ref match!
    let mut stoch_logits = vec![-8.0f32; vocab];
    stoch_logits[10] = 4.0;
    stoch_logits[20] = 3.7;
    stoch_logits[30] = 3.4;
    stoch_logits[40] = 1.0; // excluded by min_p / top_p nucleus
    cortex.upload_device_buffer(buf_logits, 0, &f32s_to_le(&stoch_logits)).unwrap();
    sampler.record_token(&mut cortex, 10).unwrap();
    sampler.record_token(&mut cortex, 10).unwrap();

    let mut counts_ref = vec![0u32; vocab];
    counts_ref[10] = 2;
    let mut probs_scratch = vec![0.0f32; vocab];

    let mut seen_tokens = std::collections::BTreeSet::new();
    for step in 0..32u64 {
        let params = GpuSamplerParams::stochastic(0.85, 0.90, 0.05, 0xABCD_0000 + step)
            .with_penalties(0.2, 0.15, 1.1);
        let tok_a = sampler
            .sample_from_device_logits(&mut cortex, buf_logits, 0, &params, 0)
            .expect("stochastic draw A");
        let tok_b = sampler
            .sample_from_device_logits(&mut cortex, buf_logits, 0, &params, 0)
            .expect("stochastic draw B");
        let tok_ref = gpu_sample_token_reference_f32(
            &stoch_logits, &counts_ref, &mut probs_scratch, &params,
        )
        .expect("ref draw");
        assert_eq!(tok_a, tok_b, "same seed MUST produce identical token");
        assert_eq!(tok_a, tok_ref, "GPU sampler MUST match reference bit-for-bit");
        assert!(
            matches!(tok_a, 10 | 20 | 30),
            "top_p/min_p nucleus must keep only high-mass tokens, got {tok_a}"
        );
        seen_tokens.insert(tok_a);
    }
    assert!(seen_tokens.len() >= 2, "diverse seeds must sample multiple nucleus tokens");

    // 4. Hard zero-post-init-allocation invariant across 64+ sampling steps!
    assert_eq!(sampler.post_init_alloc_bytes(), 0);
    assert_eq!(
        cortex.allocated_device_bytes(),
        baseline_alloc,
        "GpuParallelSampler must allocate 0 B after init"
    );

    cortex.free_device_buffer(buf_logits).unwrap();
    sampler.release(&mut cortex).unwrap();
}

#[test]
fn test_v35_w2_subnormal_scale_fallback_multi_slots_and_sampler_penalty_guard() {
    use daehan_cortex_gpu::{
        gqa_attn_step_rht_i8_kv_reference_f32, rht_kv_write_head_planar_i8_f32,
        GQA_ATTN_STEP_RHT_I8_KV_F32_PTX, RHT_KV_WRITE_PLANAR_I8_F32_PTX,
        RHT_RUNTIME_FALLBACK_SLOTS, RHT_TRANSFORM_F32_PTX,
    };

    // 1. Subnormal scale > 0 where 1.0/scale overflows to +Inf MUST trigger atomic F32 fallback!
    let d = 64usize;
    let subnormal_vec = vec![1.0e-38f32; d];
    let mut codes = vec![0i8; d];
    let mut scale = 0.0f32;
    let mut fb = vec![0.0f32; d];
    let mut rot = vec![0.0f32; d];
    let quantized = rht_kv_write_head_planar_i8_f32(&subnormal_vec, &mut codes, &mut scale, &mut fb, &mut rot)
        .expect("subnormal rht write");
    assert!(!quantized, "subnormal scale where 1/scale=+Inf MUST fall back to F32");
    assert_eq!(scale, RHT_FALLBACK_SCALE_SENTINEL);
    assert!(fb.iter().all(|v| v.is_finite()));

    // 2. RHT_RUNTIME_FALLBACK_SLOTS >= 64 preserves >= 4 distinct fallback tokens without overwrite!
    assert!(RHT_RUNTIME_FALLBACK_SLOTS >= 64);
    let seq_len = 4usize;
    let num_heads = 1usize;
    let num_kv_heads = 1usize;
    let mut k_codes = vec![0i8; seq_len * d];
    let mut k_scales = vec![0.0f32; seq_len];
    let mut k_fb = vec![0.0f32; RHT_RUNTIME_FALLBACK_SLOTS * d];
    let mut v_codes = vec![0i8; seq_len * d];
    let mut v_scales = vec![0.0f32; seq_len];
    let mut v_fb = vec![0.0f32; RHT_RUNTIME_FALLBACK_SLOTS * d];
    for t in 0..seq_len {
        let mut src_k = vec![0.0f32; d];
        let mut src_v = vec![(t as f32 + 1.0) * 0.25; d];
        src_k[t] = f32::NAN; // forces atomic F32 fallback at slot t
        src_k[(t + 1) % d] = (t as f32 + 1.0) * 0.5;
        src_v[t] = f32::NAN;
        let qk = rht_kv_write_head_planar_i8_f32(
            &src_k,
            &mut k_codes[t * d..(t + 1) * d],
            &mut k_scales[t],
            &mut k_fb[t * d..(t + 1) * d],
            &mut rot,
        )
        .unwrap();
        let qv = rht_kv_write_head_planar_i8_f32(
            &src_v,
            &mut v_codes[t * d..(t + 1) * d],
            &mut v_scales[t],
            &mut v_fb[t * d..(t + 1) * d],
            &mut rot,
        )
        .unwrap();
        assert!(!qk && !qv);
    }
    // Verify slot 0 was NOT overwritten by slot 2 or slot 3!
    assert!((k_fb[1] - 0.5).abs() < 1e-6);
    assert!((k_fb[2 * d + 3] - 1.5).abs() < 1e-6);
    assert!((k_fb[3 * d + 4] - 2.0).abs() < 1e-6);

    let q_rot = vec![0.1f32; d];
    let q_gate = vec![0.0f32; d];
    let mut out = vec![0.0f32; d];
    let mut scores = vec![0.0f32; seq_len];
    gqa_attn_step_rht_i8_kv_reference_f32(
        &q_rot, &q_gate, &k_codes, &k_scales, &k_fb, &v_codes, &v_scales, &v_fb, &mut out,
        &mut scores, seq_len, num_heads, num_kv_heads, d, RHT_RUNTIME_FALLBACK_SLOTS, false,
    )
    .expect("gqa with 4 fallback tokens");
    assert!(out.iter().all(|v| v.is_finite()));

    // 3. PTX static contract checks: entry head_dim/fallback_slots bounds + extreme-exp + exp_sum>0
    let ptx_t = std::str::from_utf8(RHT_TRANSFORM_F32_PTX).unwrap();
    let ptx_w = std::str::from_utf8(RHT_KV_WRITE_PLANAR_I8_F32_PTX).unwrap();
    let ptx_a = std::str::from_utf8(GQA_ATTN_STEP_RHT_I8_KV_F32_PTX).unwrap();
    assert!(ptx_t.contains("setp.eq.u32 %p1, %r3, 512;"));
    assert!(ptx_w.contains("setp.eq.u32 %p0, %r5, 0; @%p0 bra L_done;"));
    assert!(ptx_a.contains("setp.eq.u32 %p0, %r6, 0; @%p0 bra L_done;"));
    assert!(ptx_a.contains("0f7A000000") && ptx_a.contains("0f3B000000") && ptx_a.contains("0f44000000"));
    assert!(ptx_a.contains("setp.gt.f32 %p1, %f10, %f0;"));

    // 4. GpuParallelSampler post-penalty overflow guard: -f32::MAX * rep_penalty=2.0 -> -Inf MUST NOT poison softmax!
    let vocab = 64usize;
    let mut logits = vec![-5.0f32; vocab];
    logits[5] = -f32::MAX; // will overflow to -Inf when multiplied by rep=2.0
    logits[12] = 3.0;
    let mut counts = vec![0u32; vocab];
    counts[5] = 1;
    let mut probs = vec![0.0f32; vocab];
    let params = GpuSamplerParams::stochastic(0.5, 0.9, 0.0, 42).with_penalties(0.0, 0.0, 2.0);
    let tok = gpu_sample_token_reference_f32(&logits, &counts, &mut probs, &params).expect("sample");
    assert_eq!(tok, 12, "post-penalty -Inf token 5 MUST be excluded from softmax, got {tok}");
    assert_eq!(probs[5], 0.0, "overflowed token probability must be strictly 0.0");
}
