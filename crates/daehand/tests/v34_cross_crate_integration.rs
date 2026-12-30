#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Cross-crate `v3.4` integration proofs:
//! 1. Bit-exact `0 LSB` `Q24.40` (`i64`) parity between `daehan-cortex-gpu::q4_superblock_dp4a`
//!    (reference + `SimHotCortex` PTX launch) and `daehan-slab::simd_q4::Q4SimdDispatcher`
//!    (`AVX-512` / `AVX2` / `Scalar`) on identical canonical `ggml` `IQ4_XS` (`136 B`) and
//!    `Q4_K` (`144 B`) super-blocks.
//! 2. `daehan-slab::gguf_import` synthetic GGUF (`IQ4_XS` & `Q4_K`) -> cross-tier GPU/CPU
//!    `Q24.40` parity.
//! 3. `daehand::hippocampus` wired to `daehan-slab::nocow_arena` fail-closed resolution.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use daehan_contract::{
    validate_hot_weights_metadata, GgmlType, HippocampusTier, HotTensorDtypeV3, HotTensorRole,
    HotWeightsHeader, WeightQuantKind, DAEHAN_HOT_ABI_VERSION, DAEHAN_HOT_ABI_VERSION_V3,
    HOT_LAYER_GLOBAL, HOT_TENSOR_DESCRIPTOR_SIZE, HOT_WEIGHTS_HEADER_SIZE, Q4_SUPERBLOCK_WEIGHTS,
    QUANT_FORMAT_IQ4_XS_4_25B, QUANT_FORMAT_Q4_K_4_50B,
};
use daehan_cortex_gpu::{
    load_builtin_hot_kernels, open_hot_cortex_auto, q24_40_to_f32, q4_superblock_dp4a,
    CortexBackendKind, HotCortexPort, SimHotCortex, DEFAULT_PIPELINE_LAYERS, Q8_1_BLOCK_BYTES,
};
use daehan_slab::{
    build_synthetic_gguf_bytes, convert_safetensors_to_daehan_with_options,
    emit_deterministic_4l_fixture, iq4_xs_quantize_matrix, parse_gguf_header, q4_k_quantize_matrix,
    ConvertQuantOptions, Q4SimdDispatcher, Q8SuperBlock256, SyntheticGgufSpec, TrunkQuantPolicy,
};
use daehand::{compare_models_ppl_kld, resolve_hippocampus_tier_default, UnifiedComposableEngine};

#[test]
fn cross_crate_gpu_vs_cpu_simd_q24_40_zero_lsb_drift_iq4_xs_and_q4_k() {
    let rows = 12usize;
    let cols = 512usize; // 2 super-blocks per row
    let num_blocks = cols / Q4_SUPERBLOCK_WEIGHTS;

    let mut weights = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let idx = (r * cols + c) as f32;
            weights[r * cols + c] =
                (idx * 0.073 + (r as f32) * 0.41).sin() * 0.85 - (idx * 0.019).cos() * 0.35;
        }
    }
    let mut act = vec![0.0f32; cols];
    for c in 0..cols {
        let fc = c as f32;
        act[c] = (fc * 0.11 - 1.3).cos() * 1.25 + (fc * 0.037).sin() * 0.45;
    }

    // 1. Verify Q8_1 activation block packing is byte-for-byte identical between daehan-slab and daehan-cortex-gpu!
    let mut gpu_q8_1 = vec![0u8; num_blocks * Q8_1_BLOCK_BYTES];
    q4_superblock_dp4a::quantize_f32_slice_to_q8_1(&act, &mut gpu_q8_1).expect("gpu q8_1");

    let mut cpu_q8_blocks = Vec::with_capacity(num_blocks);
    for b in 0..num_blocks {
        let arr: &[f32; Q4_SUPERBLOCK_WEIGHTS] = act
            [b * Q4_SUPERBLOCK_WEIGHTS..(b + 1) * Q4_SUPERBLOCK_WEIGHTS]
            .try_into()
            .unwrap();
        let sb = Q8SuperBlock256::quantize_from_f32(arr);
        let blk_bytes = &gpu_q8_1[b * Q8_1_BLOCK_BYTES..(b + 1) * Q8_1_BLOCK_BYTES];
        assert_eq!(
            u16::from_le_bytes([blk_bytes[256], blk_bytes[257]]),
            sb.d_f16_bits,
            "Q8_1 d_f16 mismatch at block {b}"
        );
        for i in 0..Q4_SUPERBLOCK_WEIGHTS {
            assert_eq!(blk_bytes[i] as i8, sb.qs[i], "Q8_1 qs mismatch at block {b} idx {i}");
        }
        for g in 0..8 {
            let gpu_sum = i32::from_le_bytes(
                blk_bytes[260 + g * 4..260 + (g + 1) * 4]
                    .try_into()
                    .unwrap(),
            );
            assert_eq!(gpu_sum, sb.sub_sums[g], "Q8_1 sub_sum mismatch at block {b} g {g}");
        }
        cpu_q8_blocks.push(sb);
    }

    // 2. Quantize matrices using daehan-slab::simd_q4 canonical ggml packers and compare EVERY row
    //    between daehan-cortex-gpu (direct + SimHotCortex PTX launch) and daehan-slab Q4SimdDispatcher
    //    (auto AVX-512/AVX2 + forced Scalar)!
    let iq4_bytes = iq4_xs_quantize_matrix(&weights, rows, cols).expect("slab iq4_xs quant");
    let q4k_bytes = q4_k_quantize_matrix(&weights, rows, cols).expect("slab q4_k quant");

    let dispatcher_auto = Q4SimdDispatcher::new();
    let dispatcher_scalar = Q4SimdDispatcher::new();
    dispatcher_scalar.set_force_scalar(true);

    let mut cortex = SimHotCortex::new(DEFAULT_PIPELINE_LAYERS).expect("sim cortex");
    load_builtin_hot_kernels(&mut cortex).expect("load hot kernels");

    let d_x_f32 = cortex
        .alloc_device_buffer(cols * 4)
        .expect("alloc x_f32");
    let d_x_q8 = cortex
        .alloc_device_buffer(num_blocks * Q8_1_BLOCK_BYTES)
        .expect("alloc x_q8");
    let d_out = cortex.alloc_device_buffer(rows * 4).expect("alloc out");

    let mut act_bytes = Vec::with_capacity(cols * 4);
    for &v in &act {
        act_bytes.extend_from_slice(&v.to_le_bytes());
    }
    cortex
        .upload_device_buffer(d_x_f32, 0, &act_bytes)
        .expect("upload act");
    q4_superblock_dp4a::launch_quantize_q8_1_f32(
        &mut cortex,
        d_x_f32,
        0,
        d_x_q8,
        0,
        cols,
        1,
        cols,
        num_blocks * Q8_1_BLOCK_BYTES,
        0,
    )
    .expect("launch quantize_q8_1");

    let mut sim_q8_out = vec![0u8; num_blocks * Q8_1_BLOCK_BYTES];
    cortex
        .download_device_buffer(d_x_q8, 0, &mut sim_q8_out)
        .expect("download q8_1");
    assert_eq!(sim_q8_out, gpu_q8_1, "SimHotCortex Q8_1 must match byte-for-byte");

    for (quant, packed, row_bytes_len) in [
        (WeightQuantKind::Iq4Xs, &iq4_bytes, num_blocks * 136),
        (WeightQuantKind::Q4K, &q4k_bytes, num_blocks * 144),
    ] {
        let d_w = cortex.alloc_device_buffer(packed.len()).expect("alloc w");
        cortex
            .upload_device_buffer(d_w, 0, packed)
            .expect("upload w");
        q4_superblock_dp4a::launch_q4_gemv_q24_40_f32(
            &mut cortex,
            quant,
            d_w,
            0,
            d_x_q8,
            0,
            d_out,
            0,
            rows,
            cols,
            1,
            num_blocks * Q8_1_BLOCK_BYTES,
            rows,
            0,
        )
        .expect("launch q4 gemv");

        let mut sim_out_bytes = vec![0u8; rows * 4];
        cortex
            .download_device_buffer(d_out, 0, &mut sim_out_bytes)
            .expect("download out");
        cortex.free_device_buffer(d_w).expect("free w");

        for r in 0..rows {
            let row_slice = &packed[r * row_bytes_len..(r + 1) * row_bytes_len];
            let gpu_exact_q = q4_superblock_dp4a::q4_row_dot_q24_40_exact(
                quant,
                row_slice,
                &gpu_q8_1,
                num_blocks,
            );
            let (cpu_auto_q, _) =
                dispatcher_auto.q4_row_dot_q8_sb_q24_40(quant, row_slice, &cpu_q8_blocks);
            let (cpu_scalar_q, _) =
                dispatcher_scalar.q4_row_dot_q8_sb_q24_40(quant, row_slice, &cpu_q8_blocks);

            assert_eq!(
                gpu_exact_q, cpu_auto_q,
                "0-LSB Q24.40 drift violated between daehan-cortex-gpu and daehan-slab auto SIMD for {quant:?} row {r}"
            );
            assert_eq!(
                gpu_exact_q, cpu_scalar_q,
                "0-LSB Q24.40 drift violated between daehan-cortex-gpu and daehan-slab scalar for {quant:?} row {r}"
            );

            let sim_f32 = f32::from_le_bytes(
                sim_out_bytes[r * 4..(r + 1) * 4].try_into().unwrap(),
            );
            assert_eq!(
                sim_f32.to_bits(),
                q24_40_to_f32(cpu_auto_q).to_bits(),
                "0-ULP f32 bit drift between SimHotCortex PTX GEMV and daehan-slab CPU SIMD for {quant:?} row {r}"
            );
        }
    }

    cortex.free_device_buffer(d_x_f32).expect("free x_f32");
    cortex.free_device_buffer(d_x_q8).expect("free x_q8");
    cortex.free_device_buffer(d_out).expect("free out");
    assert_eq!(cortex.allocated_device_bytes(), 0);
}

#[test]
fn cross_crate_gguf_q4_tensors_match_gpu_and_cpu_q24_40_zero_drift() {
    let spec = SyntheticGgufSpec {
        version: 3,
        arch: "llama".to_owned(),
        name: "synthetic-iq4xs-llama".to_owned(),
        num_layers: 1,
        hidden_dim: 256,
        intermediate_dim: 256,
        num_heads: 4,
        num_kv_heads: 2,
        experts_per_layer: 0,
        active_top_k: 0,
        weight_type: GgmlType::Iq4Xs,
        include_tokenizer: true,
    };
    let raw_gguf = build_synthetic_gguf_bytes(&spec);
    let parsed = parse_gguf_header(&raw_gguf).expect("parse GGUF header");
    let first_q4 = parsed
        .tensors
        .iter()
        .find(|t| t.ggml_type == GgmlType::Iq4Xs)
        .expect("GGUF contains IQ4_XS tensor");
    let data_start = parsed.summary.data_offset as usize + first_q4.rel_offset as usize;
    let first_block = &raw_gguf[data_start..data_start + 136];

    let x: [f32; 256] = core::array::from_fn(|i| ((i as f32) * 0.09).sin());
    let sb = Q8SuperBlock256::quantize_from_f32(&x);
    let mut x_q8 = [0u8; Q8_1_BLOCK_BYTES];
    q4_superblock_dp4a::quantize_f32_block_to_q8_1(&x, &mut x_q8).expect("q8_1");

    let gpu_q = q4_superblock_dp4a::iq4_xs_block_dot_q24_40_exact(first_block, &x_q8);
    let dispatcher = Q4SimdDispatcher::new();
    let (cpu_q, _) = dispatcher.q4_row_dot_q8_sb_q24_40(WeightQuantKind::Iq4Xs, first_block, &[sb]);
    assert_eq!(gpu_q, cpu_q, "GGUF IQ4_XS tensor must match bit-for-bit across GPU and CPU");
}

#[test]
fn cross_crate_daehand_hippocampus_resolution_is_fail_closed() {
    let res = resolve_hippocampus_tier_default(None, "nonexistent-v34-partlabel");
    assert!(
        matches!(
            res.tier,
            HippocampusTier::VolatileRamOnly
                | HippocampusTier::NocowFileArena {
                    nocow_verified: true,
                    ..
                }
        ),
        "unexpected hippocampus resolution: {res:?}"
    );
}

#[test]
fn cross_crate_auto_cuda_or_sim_q4_ptx_vs_cpu_simd_zero_lsb_drift() {
    let rows = 16usize;
    let cols = 512usize;
    let num_blocks = cols / Q4_SUPERBLOCK_WEIGHTS;

    let mut weights = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let idx = (r * cols + c) as f32;
            weights[r * cols + c] =
                (idx * 0.059 + (r as f32) * 0.37).sin() * 0.72 + (idx * 0.029).cos() * 0.28;
        }
    }
    let mut acts = vec![0.0f32; 4 * cols];
    for m in 0..4usize {
        for c in 0..cols {
            let fc = (m * cols + c) as f32;
            acts[m * cols + c] =
                (fc * 0.13 + 0.7 + (m as f32) * 1.1).sin() * 1.15 - (fc * 0.041).cos() * 0.35;
        }
    }

    let iq4_bytes = iq4_xs_quantize_matrix(&weights, rows, cols).expect("iq4_xs");
    let q4k_bytes = q4_k_quantize_matrix(&weights, rows, cols).expect("q4_k");

    let mut cpu_q8_per_tok: [Vec<Q8SuperBlock256>; 4] = core::array::from_fn(|m| {
        let mut blocks = Vec::with_capacity(num_blocks);
        for b in 0..num_blocks {
            let off = m * cols + b * Q4_SUPERBLOCK_WEIGHTS;
            let arr: &[f32; Q4_SUPERBLOCK_WEIGHTS] =
                acts[off..off + Q4_SUPERBLOCK_WEIGHTS].try_into().unwrap();
            blocks.push(Q8SuperBlock256::quantize_from_f32(arr));
        }
        blocks
    });

    let dispatcher = Q4SimdDispatcher::new();
    let mut cortex =
        open_hot_cortex_auto(false, DEFAULT_PIPELINE_LAYERS).expect("open auto hot cortex");
    let backend_kind = cortex.backend_kind();
    load_builtin_hot_kernels(cortex.as_mut()).expect("load builtin hot kernels");

    let q8_stride = num_blocks * Q8_1_BLOCK_BYTES;
    let d_x_f32 = cortex.alloc_device_buffer(4 * cols * 4).expect("alloc x_f32");
    let d_x_q8 = cortex
        .alloc_device_buffer(4 * q8_stride)
        .expect("alloc x_q8");
    let d_out = cortex.alloc_device_buffer(4 * rows * 4).expect("alloc out");

    let mut act_bytes = Vec::with_capacity(4 * cols * 4);
    for &v in &acts {
        act_bytes.extend_from_slice(&v.to_le_bytes());
    }
    cortex.upload_device_buffer(d_x_f32, 0, &act_bytes).expect("upload act");
    q4_superblock_dp4a::launch_quantize_q8_1_f32(
        cortex.as_mut(),
        d_x_f32,
        0,
        d_x_q8,
        0,
        cols,
        4,
        cols,
        q8_stride,
        0,
    )
    .expect("launch PTX quantize_q8_1");

    let mut gpu_q8_out = vec![0u8; 4 * q8_stride];
    cortex
        .download_device_buffer(d_x_q8, 0, &mut gpu_q8_out)
        .expect("download PTX q8_1");

    for m in 0..4usize {
        for (b, sb) in cpu_q8_per_tok[m].iter().enumerate() {
            let blk = &gpu_q8_out[m * q8_stride + b * Q8_1_BLOCK_BYTES
                ..m * q8_stride + (b + 1) * Q8_1_BLOCK_BYTES];
            assert_eq!(
                u16::from_le_bytes([blk[256], blk[257]]),
                sb.d_f16_bits,
                "PTX Q8_1 d_f16 mismatch on {backend_kind:?} m={m} block {b}"
            );
            for i in 0..Q4_SUPERBLOCK_WEIGHTS {
                assert_eq!(
                    blk[i] as i8, sb.qs[i],
                    "PTX Q8_1 qs mismatch on {backend_kind:?} m={m} block {b} idx {i}"
                );
            }
            for g in 0..8 {
                let gpu_sum =
                    i32::from_le_bytes(blk[260 + g * 4..260 + (g + 1) * 4].try_into().unwrap());
                assert_eq!(
                    gpu_sum, sb.sub_sums[g],
                    "PTX Q8_1 sub_sum mismatch on {backend_kind:?} m={m} block {b} g {g}"
                );
            }
        }
    }

    let cpu_q8_refs: [&[Q8SuperBlock256]; 4] =
        core::array::from_fn(|m| cpu_q8_per_tok[m].as_slice());

    for (quant, packed, row_bytes_len) in [
        (WeightQuantKind::Iq4Xs, &iq4_bytes, num_blocks * 136),
        (WeightQuantKind::Q4K, &q4k_bytes, num_blocks * 144),
    ] {
        let d_w = cortex.alloc_device_buffer(packed.len()).expect("alloc w");
        cortex.upload_device_buffer(d_w, 0, packed).expect("upload w");

        // Verify 0-ULP / 0-LSB parity across ALL M = 1, 2, 3, 4 on 1D 1x-weight-read GPU PTX
        // vs whole-matrix multi-token CPU Q4SimdDispatcher!
        for m_width in 1..=4usize {
            q4_superblock_dp4a::launch_q4_gemv_q24_40_f32(
                cortex.as_mut(),
                quant,
                d_w,
                0,
                d_x_q8,
                0,
                d_out,
                0,
                rows,
                cols,
                m_width,
                q8_stride,
                rows,
                0,
            )
            .expect("launch 1D PTX q4 gemm M=1..4");

            let mut gpu_out_bytes = vec![0u8; m_width * rows * 4];
            cortex
                .download_device_buffer(d_out, 0, &mut gpu_out_bytes)
                .expect("download PTX q4 out");

            let mut cpu_out: [Vec<f32>; 4] = core::array::from_fn(|_| vec![0.0f32; rows]);
            let full_mask = ((1u16 << m_width) - 1) as u8;
            let cpu_backend = {
                let [o0, o1, o2, o3] = &mut cpu_out;
                let mut out_refs: [&mut [f32]; 4] = [
                    o0.as_mut_slice(),
                    o1.as_mut_slice(),
                    o2.as_mut_slice(),
                    o3.as_mut_slice(),
                ];
                dispatcher.q4_gemm_rows_q8_sb_multi_token_f32_into(
                    quant,
                    packed,
                    cols,
                    0,
                    rows,
                    m_width,
                    full_mask,
                    &cpu_q8_refs[..m_width],
                    &mut out_refs,
                )
            };

            let mut max_ulps = 0u32;
            for m in 0..m_width {
                for r in 0..rows {
                    let row_slice = &packed[r * row_bytes_len..(r + 1) * row_bytes_len];
                    let (cpu_row_q, _) =
                        dispatcher.q4_row_dot_q8_sb_q24_40(quant, row_slice, &cpu_q8_per_tok[m]);
                    let ref_f32 = q24_40_to_f32(cpu_row_q);
                    let off = (m * rows + r) * 4;
                    let gpu_f32 =
                        f32::from_le_bytes(gpu_out_bytes[off..off + 4].try_into().unwrap());
                    let cpu_mt_f32 = cpu_out[m][r];
                    let ulp = gpu_f32.to_bits().abs_diff(ref_f32.to_bits());
                    if ulp > max_ulps {
                        max_ulps = ulp;
                    }
                    assert_eq!(
                        gpu_f32.to_bits(),
                        ref_f32.to_bits(),
                        "0-ULP drift on {backend_kind:?} vs {cpu_backend:?} quant={quant:?} M={m_width} m={m} row={r}: gpu={gpu_f32} ref={ref_f32}"
                    );
                    assert_eq!(
                        cpu_mt_f32.to_bits(),
                        ref_f32.to_bits(),
                        "0-ULP CPU multi-token drift quant={quant:?} M={m_width} m={m} row={r}: mt={cpu_mt_f32} ref={ref_f32}"
                    );
                }
            }
            eprintln!(
                "[Q24_40_PARITY] gpu_backend={backend_kind:?} quant={quant:?} M={m_width} rows={rows} cols={cols} max_ulp_diff={max_ulps}"
            );
        }
        cortex.free_device_buffer(d_w).expect("free w");
    }
    let _ = &mut cpu_q8_per_tok;

    cortex.free_device_buffer(d_x_f32).expect("free x_f32");
    cortex.free_device_buffer(d_x_q8).expect("free x_q8");
    cortex.free_device_buffer(d_out).expect("free out");

    // Live RTX CUDA W4 trunk GEMV micro-roofline ([2048, 2048], 0 ms overhead on SimFallback).
    if backend_kind == CortexBackendKind::CudaDriver {
        let r_dim = 2048usize;
        let c_dim = 2048usize;
        let n_blk = c_dim / Q4_SUPERBLOCK_WEIGHTS;
        let iters = 100usize;
        let w_zeros_iq4 = vec![0u8; r_dim * n_blk * 136];
        let w_zeros_q4k = vec![0u8; r_dim * n_blk * 144];
        let x_q8_zeros = vec![0u8; n_blk * Q8_1_BLOCK_BYTES];
        let d_xq8 = cortex
            .alloc_device_buffer(x_q8_zeros.len())
            .expect("alloc bench x");
        let d_y = cortex.alloc_device_buffer(r_dim * 4).expect("alloc bench y");
        cortex.upload_device_buffer(d_xq8, 0, &x_q8_zeros).expect("upload bench x");

        for (quant, w_buf_host) in [
            (WeightQuantKind::Iq4Xs, &w_zeros_iq4),
            (WeightQuantKind::Q4K, &w_zeros_q4k),
        ] {
            let d_w = cortex.alloc_device_buffer(w_buf_host.len()).expect("alloc bench w");
            cortex.upload_device_buffer(d_w, 0, w_buf_host).expect("upload bench w");
            // Warmup
            q4_superblock_dp4a::launch_q4_gemv_q24_40_f32(
                cortex.as_mut(),
                quant,
                d_w,
                0,
                d_xq8,
                0,
                d_y,
                0,
                r_dim,
                c_dim,
                1,
                x_q8_zeros.len(),
                r_dim,
                0,
            )
            .expect("warmup bench");
            let mut sync_buf = [0u8; 4];
            cortex.download_device_buffer(d_y, 0, &mut sync_buf).expect("warmup sync");

            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                q4_superblock_dp4a::launch_q4_gemv_q24_40_f32(
                    cortex.as_mut(),
                    quant,
                    d_w,
                    0,
                    d_xq8,
                    0,
                    d_y,
                    0,
                    r_dim,
                    c_dim,
                    1,
                    x_q8_zeros.len(),
                    r_dim,
                    0,
                )
                .expect("bench launch");
            }
            cortex.download_device_buffer(d_y, 0, &mut sync_buf).expect("bench sync");
            let dt_s = t0.elapsed().as_secs_f64().max(1e-9);
            let us_per_call = (dt_s * 1.0e6) / (iters as f64);
            let gbs = ((w_buf_host.len() as f64) * (iters as f64)) / dt_s / 1.0e9;
            eprintln!(
                "[W4_PTX_ROOFLINE] quant={quant:?} shape=[{r_dim},{c_dim}] bytes={} mean_us={us_per_call:.2} eff_bw_gbs={gbs:.2}",
                w_buf_host.len()
            );
            cortex.free_device_buffer(d_w).expect("free bench w");
        }
        cortex.free_device_buffer(d_xq8).expect("free bench x");
        cortex.free_device_buffer(d_y).expect("free bench y");
    }

    assert_eq!(cortex.allocated_device_bytes(), 0);
}

struct TempTestDir(PathBuf);

impl TempTestDir {
    fn new(tag: &str) -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "daehan_v34_e2e_{tag}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).expect("create temp test dir");
        Self(p)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn v34_e2e_4l_w4_trunk_q4ff_moe_zero_lsb_parity_and_spec_decode() {
    let tmp = TempTestDir::new("w4_q4ff_4l");
    let fix_dir = tmp.path().join("hf_4l");
    let w4_iq4_dir = tmp.path().join("model_w4_iq4_xs");
    let w4_q4k_dir = tmp.path().join("model_w4_q4_k");
    let hybrid_i8_iq4_dir = tmp.path().join("model_i8_trunk_iq4_moe");

    let _ref_model = emit_deterministic_4l_fixture(&fix_dir).expect("emit 4L HF fixture");

    // 1. Streaming convert HF BF16 -> DHHOT002 v3 W4 (IQ4_XS) trunk + DHSLAB02 Q4FF (IQ4_XS 4.25bpw) MoE.
    let rep_w4 = convert_safetensors_to_daehan_with_options(
        &fix_dir,
        &w4_iq4_dir,
        0.0,
        ConvertQuantOptions {
            weight_quant: Some(WeightQuantKind::Iq4Xs),
            trunk_quant: Some(TrunkQuantPolicy::Uniform(WeightQuantKind::Iq4Xs)),
        },
    )
    .expect("convert 4L W4+IQ4_XS");
    assert_eq!(rep_w4.hot_abi_version, DAEHAN_HOT_ABI_VERSION_V3);
    assert_eq!(rep_w4.slab_quant_format, QUANT_FORMAT_IQ4_XS_4_25B);
    assert_eq!(rep_w4.hot_experts_per_layer, 0);
    assert_eq!(rep_w4.cold_experts_per_layer, 8);

    // Verify DHHOT002 v3 metadata genuinely carries HotTensorDtypeV3::Iq4Xs trunk projections!
    {
        let raw_hot = fs::read(w4_iq4_dir.join("model.daehan-hot")).expect("read hot");
        let hdr_arr: &[u8; HOT_WEIGHTS_HEADER_SIZE] = raw_hot[..HOT_WEIGHTS_HEADER_SIZE]
            .try_into()
            .unwrap();
        let hdr_preview = HotWeightsHeader::from_le_bytes(hdr_arr);
        let desc_end = HOT_WEIGHTS_HEADER_SIZE
            + (hdr_preview.tensor_count as usize) * HOT_TENSOR_DESCRIPTOR_SIZE;
        let (hdr, descs) = validate_hot_weights_metadata(
            raw_hot.len() as u64,
            hdr_arr,
            &raw_hot[HOT_WEIGHTS_HEADER_SIZE..desc_end],
        )
        .expect("validate W4 DHHOT002 v3");
        assert_eq!(hdr.abi_version, DAEHAN_HOT_ABI_VERSION_V3);
        let iq4_trunk_count = descs
            .iter()
            .filter(|d| d.dtype_v3_enum() == Some(HotTensorDtypeV3::Iq4Xs))
            .count();
        assert!(
            iq4_trunk_count >= 15,
            "expected W4 IQ4_XS trunk projections (DeltaNet + GQA + SharedExpert + LmHead), got {iq4_trunk_count}"
        );
    }

    // 2. Load into UnifiedComposableEngine -> routes to HeterogeneousInferenceEngine with Q4FF cache.
    let mut unified =
        UnifiedComposableEngine::load(&w4_iq4_dir, true, 256).expect("load UnifiedComposableEngine W4+Q4FF");
    assert!(
        unified.is_heterogeneous_gpu(),
        "4L H=256 DHHOT002 v3 MoE must route to HeterogeneousInferenceEngine"
    );
    let eng = unified.as_heterogeneous_mut().expect("heterogeneous engine");
    assert_eq!(eng.slab_q4_quant(), Some(WeightQuantKind::Iq4Xs));

    let prompt = "hello world status probe hello world status probe hello world status probe";
    let h_dim = eng.header().hidden_dim as usize;

    // 3. 0% GPU cache hit (0 chunks, 100% CPU cold Q4FF Q24.40) vs 100% GPU cache hit (all 32 experts warmed):
    //    MUST yield bit-exact 0-ULP / 0-LSB identical hidden vectors, logits, and tokens!
    eng.set_speculative_decoding_enabled(false);
    eng.set_simulated_external_vram_bytes(u64::MAX / 2);
    eng.resize_vq_cache_chunks(0).expect("resize 0 chunks");
    assert_eq!(eng.vq_cache_active_chunks(), 0);
    eng.clear_prefix_cache();
    let rep_0pct = eng
        .run_prompt_turn(None, prompt, 12, 0.0, false)
        .expect("run 0% GPU hit M=1");
    let post_norm_0pct = eng.last_final_post_norm().to_vec();
    let mut hidden_0pct = vec![0.0f32; h_dim];
    eng.download_last_hidden(&mut hidden_0pct)
        .expect("download hidden 0%");
    assert_eq!(rep_0pct.hot_expert_evals, 0, "0 chunks must execute 0 GPU experts");
    assert!(
        rep_0pct.cold_expert_evals > 0,
        "0 chunks must execute CPU cold Q4FF experts"
    );

    assert_eq!(WeightQuantKind::Iq4Xs.slots_per_64mib_chunk(2048, 512), 40);
    assert_eq!(WeightQuantKind::Q4K.slots_per_64mib_chunk(2048, 512), 37);

    eng.set_simulated_external_vram_bytes(0);
    eng.resize_vq_cache_chunks(usize::MAX).expect("resize full chunks");
    let warmed = eng
        .warm_all_slab_experts_into_gpu_cache()
        .expect("warm all 32 Q4FF experts");
    assert_eq!(warmed, 32, "all 4L x 8E = 32 IQ4_XS experts must fit in full elastic cache");
    eng.clear_prefix_cache();
    let rep_100pct = eng
        .run_prompt_turn(None, prompt, 12, 0.0, false)
        .expect("run 100% GPU hit M=1");
    let post_norm_100pct = eng.last_final_post_norm().to_vec();
    let mut hidden_100pct = vec![0.0f32; h_dim];
    eng.download_last_hidden(&mut hidden_100pct)
        .expect("download hidden 100%");
    assert!(
        rep_100pct.hot_expert_evals > 0,
        "100% warm Q4FF cache must execute GPU Q4 experts"
    );
    assert_eq!(
        rep_100pct.cold_expert_evals, 0,
        "100% warm Q4FF cache must have 0 CPU cold misses"
    );

    assert_eq!(
        rep_0pct.generated_ids, rep_100pct.generated_ids,
        "0% vs 100% GPU cache hit generated token IDs drifted!"
    );
    assert_eq!(
        post_norm_0pct.len(),
        post_norm_100pct.len()
    );
    for i in 0..h_dim {
        assert_eq!(
            post_norm_0pct[i].to_bits(),
            post_norm_100pct[i].to_bits(),
            "0-LSB final post_norm bit drift at idx {i}: 0%={} vs 100%={}",
            post_norm_0pct[i],
            post_norm_100pct[i]
        );
        assert_eq!(
            hidden_0pct[i].to_bits(),
            hidden_100pct[i].to_bits(),
            "0-LSB hidden vector bit drift at idx {i}: 0%={} vs 100%={}",
            hidden_0pct[i],
            hidden_100pct[i]
        );
    }
    assert_eq!(
        rep_0pct.first_token_logits.len(),
        rep_100pct.first_token_logits.len()
    );
    for (v, (&a, &b)) in rep_0pct
        .first_token_logits
        .iter()
        .zip(rep_100pct.first_token_logits.iter())
        .enumerate()
    {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "0-ULP first-token logit drift at vocab {v}: 0%={a} vs 100%={b}"
        );
    }

    // 4. Deterministic M=1 vs M=2 vs M=4 batched W4 trunk + Q4FF MoE parity (0-ULP bit-exact!)
    //    at BOTH 100% GPU cache hit AND 0% GPU cache hit (CPU cold Q4FF union batch), plus
    //    run_prompt_turn M=1 vs M=1..4 speculative decode exact_match=true!
    let batch_toks: [u32; 4] = [72, 101, 108, 111];
    let vocab_size = eng.header().vocab_size as usize;
    for (label, sim_ext_vram, target_chunks, warm) in [
        ("100pct_gpu", 0u64, usize::MAX, true),
        ("0pct_cpu_cold", u64::MAX / 2, 0usize, false),
    ] {
        eng.set_simulated_external_vram_bytes(sim_ext_vram);
        eng.resize_vq_cache_chunks(target_chunks)
            .expect("resize for batch parity");
        if warm {
            let _ = eng.warm_all_slab_experts_into_gpu_cache().expect("warm");
        }

        // Sequential M=1 baseline
        eng.reset_turn_state().expect("reset M=1");
        let mut logits_m1 = Vec::with_capacity(4 * vocab_size);
        for &t in &batch_toks {
            logits_m1.extend_from_slice(eng.forward_token_logits(t).expect("M=1 step"));
        }

        // Batched M=2 (2 + 2)
        eng.reset_turn_state().expect("reset M=2");
        let mut logits_m2 = Vec::with_capacity(4 * vocab_size);
        logits_m2.extend_from_slice(
            eng.forward_token_batch_logits(&batch_toks[0..2])
                .expect("M=2 first"),
        );
        logits_m2.extend_from_slice(
            eng.forward_token_batch_logits(&batch_toks[2..4])
                .expect("M=2 second"),
        );

        // Batched M=4
        eng.reset_turn_state().expect("reset M=4");
        let logits_m4 = eng
            .forward_token_batch_logits(&batch_toks)
            .expect("M=4 batch")
            .to_vec();

        assert_eq!(logits_m1.len(), 4 * vocab_size);
        assert_eq!(logits_m2.len(), 4 * vocab_size);
        assert_eq!(logits_m4.len(), 4 * vocab_size);
        for idx in 0..(4 * vocab_size) {
            assert_eq!(
                logits_m1[idx].to_bits(),
                logits_m2[idx].to_bits(),
                "W4+Q4FF {label} M=1 vs M=2 logit bit drift at flat idx {idx}: {} vs {}",
                logits_m1[idx],
                logits_m2[idx]
            );
            assert_eq!(
                logits_m1[idx].to_bits(),
                logits_m4[idx].to_bits(),
                "W4+Q4FF {label} M=1 vs M=4 logit bit drift at flat idx {idx}: {} vs {}",
                logits_m1[idx],
                logits_m4[idx]
            );
        }
    }

    // End-to-end prompt turn M=1 vs M=1..4 speculative decode exact_match=true (100% GPU hit & 0% CPU cold)
    eng.set_simulated_external_vram_bytes(0);
    eng.resize_vq_cache_chunks(usize::MAX).expect("restore chunks");
    let _ = eng.warm_all_slab_experts_into_gpu_cache().expect("rewarm");
    eng.set_speculative_decoding_enabled(true);
    eng.clear_prefix_cache();
    let rep_spec_100pct = eng
        .run_prompt_turn(None, prompt, 12, 0.0, false)
        .expect("run 100% GPU hit M=1..4");
    assert_eq!(
        rep_100pct.generated_ids, rep_spec_100pct.generated_ids,
        "W4+Q4FF 100% GPU hit M=1 vs M=1..4 speculative exact_match violated!"
    );

    eng.set_simulated_external_vram_bytes(u64::MAX / 2);
    eng.resize_vq_cache_chunks(0).expect("resize 0 chunks for spec");
    eng.clear_prefix_cache();
    let rep_spec_0pct = eng
        .run_prompt_turn(None, prompt, 12, 0.0, false)
        .expect("run 0% GPU hit M=1..4");
    assert_eq!(rep_spec_0pct.hot_expert_evals, 0);
    assert!(rep_spec_0pct.cold_expert_evals > 0);
    assert_eq!(
        rep_0pct.generated_ids, rep_spec_0pct.generated_ids,
        "W4+Q4FF 0% GPU hit M=1 vs M=1..4 speculative exact_match violated!"
    );

    let leaked = unified
        .release_gpu_resources()
        .expect("release W4 IQ4_XS GPU resources");
    assert_eq!(leaked, 0, "VRAM leak after releasing W4 IQ4_XS engine");
    drop(unified);

    // 5. Verify Q4_K (4.50 bpw, 37 slots/chunk) end-to-end 0% vs 100% GPU hit 0-LSB parity!
    let rep_q4k = convert_safetensors_to_daehan_with_options(
        &fix_dir,
        &w4_q4k_dir,
        0.0,
        ConvertQuantOptions {
            weight_quant: Some(WeightQuantKind::Q4K),
            trunk_quant: Some(TrunkQuantPolicy::Uniform(WeightQuantKind::Q4K)),
        },
    )
    .expect("convert 4L W4+Q4_K");
    assert_eq!(rep_q4k.hot_abi_version, DAEHAN_HOT_ABI_VERSION_V3);
    assert_eq!(rep_q4k.slab_quant_format, QUANT_FORMAT_Q4_K_4_50B);
    {
        let mut u_q4k =
            UnifiedComposableEngine::load(&w4_q4k_dir, true, 128).expect("load W4+Q4_K");
        let e = u_q4k.as_heterogeneous_mut().expect("hetero Q4_K");
        assert_eq!(e.slab_q4_quant(), Some(WeightQuantKind::Q4K));
        e.set_speculative_decoding_enabled(false);
        e.set_simulated_external_vram_bytes(u64::MAX / 2);
        e.resize_vq_cache_chunks(0).unwrap();
        let r0 = e.run_prompt_turn(None, "DAEHAN status probe", 6, 0.0, false).unwrap();
        assert_eq!(r0.hot_expert_evals, 0);
        assert!(r0.cold_expert_evals > 0);
        let h0 = e.last_final_post_norm().to_vec();
        e.set_simulated_external_vram_bytes(0);
        e.resize_vq_cache_chunks(usize::MAX).unwrap();
        let warmed_q4k = e.warm_all_slab_experts_into_gpu_cache().unwrap();
        assert_eq!(warmed_q4k, 32);
        e.clear_prefix_cache();
        let r1 = e.run_prompt_turn(None, "DAEHAN status probe", 6, 0.0, false).unwrap();
        assert!(r1.hot_expert_evals > 0);
        assert_eq!(r1.cold_expert_evals, 0);
        let h1 = e.last_final_post_norm().to_vec();
        assert_eq!(r0.generated_ids, r1.generated_ids, "Q4_K 0% vs 100% tokens drifted");
        for i in 0..h_dim {
            assert_eq!(h0[i].to_bits(), h1[i].to_bits(), "Q4_K 0-LSB post_norm drift at {i}");
        }
        assert_eq!(u_q4k.release_gpu_resources().unwrap(), 0);
    }

    // 6. Verify hybrid `--trunk-quant i8 --weight-quant iq4_xs` conversion + PPL/KLD compare harness!
    let rep_hybrid = convert_safetensors_to_daehan_with_options(
        &fix_dir,
        &hybrid_i8_iq4_dir,
        0.0,
        ConvertQuantOptions {
            weight_quant: Some(WeightQuantKind::Iq4Xs),
            trunk_quant: Some(TrunkQuantPolicy::Uniform(WeightQuantKind::I8RowScale)),
        },
    )
    .expect("convert 4L I8 trunk + IQ4_XS MoE");
    assert_eq!(rep_hybrid.hot_abi_version, DAEHAN_HOT_ABI_VERSION);
    assert_eq!(rep_hybrid.slab_quant_format, QUANT_FORMAT_IQ4_XS_4_25B);

    let self_cmp = compare_models_ppl_kld(&w4_iq4_dir, &w4_iq4_dir, true, 128, 16, None)
        .expect("self PPL/KLD compare");
    assert_eq!(self_cmp.domains.len(), 3);
    assert!(self_cmp.total_eval_tokens >= 30);
    assert_eq!(self_cmp.ppl_delta_pct, 0.0);
    assert_eq!(self_cmp.mean_kld, 0.0);
    assert!(self_cmp.quality_gate_pass);

    let cross_cmp = compare_models_ppl_kld(&hybrid_i8_iq4_dir, &w4_iq4_dir, true, 128, 16, None)
        .expect("cross-model I8+IQ4_XS vs W4+IQ4_XS PPL/KLD compare");
    assert_eq!(cross_cmp.domains.len(), 3);
    assert!(cross_cmp.baseline_ppl.is_finite() && cross_cmp.baseline_ppl > 0.0);
    assert!(cross_cmp.candidate_ppl.is_finite() && cross_cmp.candidate_ppl > 0.0);
    assert!(cross_cmp.mean_kld.is_finite() && cross_cmp.mean_kld >= 0.0);
}

#[test]
fn v34_e2e_4l_mixed_q4k_trunk_iq4_xs_moe_zero_lsb_m1_to_m4_parity() {
    let tmp = TempTestDir::new("mixed_q4k_4l");
    let fix_dir = tmp.path().join("hf_4l");
    let mixed_dir = tmp.path().join("model_mixed_q4k_iq4_xs");

    let _ref_model = emit_deterministic_4l_fixture(&fix_dir).expect("emit 4L HF fixture");

    // 1. Convert 4L fixture with `--weight-quant iq4_xs --trunk-quant mixed_q4k`.
    let rep = convert_safetensors_to_daehan_with_options(
        &fix_dir,
        &mixed_dir,
        0.0,
        ConvertQuantOptions {
            weight_quant: Some(WeightQuantKind::Iq4Xs),
            trunk_quant: Some(TrunkQuantPolicy::MixedQ4K),
        },
    )
    .expect("convert 4L mixed_q4k + iq4_xs");
    assert_eq!(rep.hot_abi_version, DAEHAN_HOT_ABI_VERSION_V3);
    assert_eq!(rep.slab_quant_format, QUANT_FORMAT_IQ4_XS_4_25B);
    assert_eq!(rep.hot_experts_per_layer, 0);
    assert_eq!(rep.cold_experts_per_layer, 8);

    // 2. Verify exact DHHOT002 v3 per-tensor dtype layout:
    //    - LmHead, Layer 0, Layer 3 (num_layers - 1) linear projections stay I8RowScale
    //    - TokenEmbed stays BF16
    //    - Router + DeltaNet conv/b/a/A_log/dt_bias/norm stay F32
    //    - Middle layers 1 & 2 bulk SharedExpert + bulk DeltaNet linear projections are Q4_K!
    {
        let raw_hot = fs::read(mixed_dir.join("model.daehan-hot")).expect("read mixed hot");
        let hdr_arr: &[u8; HOT_WEIGHTS_HEADER_SIZE] = raw_hot[..HOT_WEIGHTS_HEADER_SIZE]
            .try_into()
            .unwrap();
        let hdr_preview = HotWeightsHeader::from_le_bytes(hdr_arr);
        let desc_end = HOT_WEIGHTS_HEADER_SIZE
            + (hdr_preview.tensor_count as usize) * HOT_TENSOR_DESCRIPTOR_SIZE;
        let (hdr, descs) = validate_hot_weights_metadata(
            raw_hot.len() as u64,
            hdr_arr,
            &raw_hot[HOT_WEIGHTS_HEADER_SIZE..desc_end],
        )
        .expect("validate mixed_q4k DHHOT002 v3");
        assert_eq!(hdr.abi_version, DAEHAN_HOT_ABI_VERSION_V3);

        let mut q4k_middle_count = 0usize;
        for d in &descs {
            let dt = d.dtype_v3_enum().expect("valid dtype_v3");
            let role = d.role_enum();
            if d.layer_idx == HOT_LAYER_GLOBAL {
                if role == Some(HotTensorRole::LmHead) {
                    assert_eq!(dt, HotTensorDtypeV3::I8RowScale, "LmHead must remain I8RowScale");
                } else if role == Some(HotTensorRole::TokenEmbed) {
                    assert_eq!(dt, HotTensorDtypeV3::BF16, "TokenEmbed must remain BF16");
                }
            } else if d.layer_idx == 0 || d.layer_idx == 3 {
                assert_ne!(
                    dt,
                    HotTensorDtypeV3::Q4K,
                    "boundary layer {} role={role:?} must NOT be quantized to Q4_K",
                    d.layer_idx
                );
                assert_ne!(
                    dt,
                    HotTensorDtypeV3::Iq4Xs,
                    "boundary layer {} role={role:?} must NOT be quantized to IQ4_XS",
                    d.layer_idx
                );
            } else {
                // Middle layers 1 and 2 (DeltaNet + SharedExpert, rows*cols >= 256*256)
                match role {
                    Some(
                        HotTensorRole::DeltaInProjQkv
                        | HotTensorRole::DeltaInProjZ
                        | HotTensorRole::DeltaOutProj
                        | HotTensorRole::SharedExpertGate
                        | HotTensorRole::SharedExpertUp
                        | HotTensorRole::SharedExpertDown,
                    ) => {
                        assert_eq!(
                            dt,
                            HotTensorDtypeV3::Q4K,
                            "middle layer {} role={role:?} must be Q4_K",
                            d.layer_idx
                        );
                        q4k_middle_count += 1;
                    }
                    Some(
                        HotTensorRole::MoeRouterGate
                        | HotTensorRole::DeltaConv1d
                        | HotTensorRole::DeltaInProjB
                        | HotTensorRole::DeltaInProjA
                        | HotTensorRole::DeltaALog
                        | HotTensorRole::DeltaDtBias
                        | HotTensorRole::DeltaGatedNorm
                        | HotTensorRole::SharedExpertScalarGate,
                    ) => {
                        assert_eq!(
                            dt,
                            HotTensorDtypeV3::F32,
                            "sensitive middle layer {} role={role:?} must stay F32",
                            d.layer_idx
                        );
                    }
                    _ => {}
                }
            }
        }
        assert_eq!(
            q4k_middle_count, 12,
            "expected 2 middle layers x 6 bulk projections = 12 Q4_K tensors"
        );
    }

    // 3. Load and verify 0-LSB 0% vs 100% GPU cache hit + M=1..4 batched parity + speculative exact_match!
    let mut unified =
        UnifiedComposableEngine::load(&mixed_dir, true, 256).expect("load mixed_q4k engine");
    let eng = unified.as_heterogeneous_mut().expect("heterogeneous engine");
    assert_eq!(eng.slab_q4_quant(), Some(WeightQuantKind::Iq4Xs));

    let h_dim = eng.header().hidden_dim as usize;
    let vocab_size = eng.header().vocab_size as usize;
    let prompt = "hello world status probe hello world status probe";

    // 0% GPU hit vs 100% GPU hit
    eng.set_speculative_decoding_enabled(false);
    eng.set_simulated_external_vram_bytes(u64::MAX / 2);
    eng.resize_vq_cache_chunks(0).expect("0 chunks");
    eng.clear_prefix_cache();
    let rep_0 = eng
        .run_prompt_turn(None, prompt, 10, 0.0, false)
        .expect("mixed_q4k 0% GPU hit");
    let pn_0 = eng.last_final_post_norm().to_vec();
    assert_eq!(rep_0.hot_expert_evals, 0);
    assert!(rep_0.cold_expert_evals > 0);

    eng.set_simulated_external_vram_bytes(0);
    eng.resize_vq_cache_chunks(usize::MAX).expect("full chunks");
    assert_eq!(eng.warm_all_slab_experts_into_gpu_cache().expect("warm 32"), 32);
    eng.clear_prefix_cache();
    let rep_100 = eng
        .run_prompt_turn(None, prompt, 10, 0.0, false)
        .expect("mixed_q4k 100% GPU hit");
    let pn_100 = eng.last_final_post_norm().to_vec();
    assert!(rep_100.hot_expert_evals > 0);
    assert_eq!(rep_100.cold_expert_evals, 0);
    assert_eq!(rep_0.generated_ids, rep_100.generated_ids, "mixed_q4k 0% vs 100% token drift");
    for i in 0..h_dim {
        assert_eq!(pn_0[i].to_bits(), pn_100[i].to_bits(), "mixed_q4k 0-LSB post_norm drift at {i}");
    }

    // M = 1 vs M = 2 vs M = 3 vs M = 4 batched logit 0-ULP parity (100% GPU hit AND 0% CPU cold)
    let batch_toks: [u32; 4] = [72, 101, 108, 111];
    for (label, sim_ext_vram, chunks, warm) in [
        ("100pct_gpu", 0u64, usize::MAX, true),
        ("0pct_cpu_cold", u64::MAX / 2, 0usize, false),
    ] {
        eng.set_simulated_external_vram_bytes(sim_ext_vram);
        eng.resize_vq_cache_chunks(chunks).expect("resize");
        if warm {
            let _ = eng.warm_all_slab_experts_into_gpu_cache().expect("warm");
        }

        eng.reset_turn_state().expect("reset M=1");
        let mut l_m1 = Vec::with_capacity(4 * vocab_size);
        for &t in &batch_toks {
            l_m1.extend_from_slice(eng.forward_token_logits(t).expect("M=1"));
        }

        eng.reset_turn_state().expect("reset M=2");
        let mut l_m2 = Vec::with_capacity(4 * vocab_size);
        l_m2.extend_from_slice(eng.forward_token_batch_logits(&batch_toks[0..2]).expect("M=2a"));
        l_m2.extend_from_slice(eng.forward_token_batch_logits(&batch_toks[2..4]).expect("M=2b"));

        eng.reset_turn_state().expect("reset M=3");
        let mut l_m3 = Vec::with_capacity(4 * vocab_size);
        l_m3.extend_from_slice(eng.forward_token_batch_logits(&batch_toks[0..3]).expect("M=3"));
        l_m3.extend_from_slice(eng.forward_token_logits(batch_toks[3]).expect("M=1 tail"));

        eng.reset_turn_state().expect("reset M=4");
        let l_m4 = eng
            .forward_token_batch_logits(&batch_toks)
            .expect("M=4")
            .to_vec();

        for idx in 0..(4 * vocab_size) {
            assert_eq!(l_m1[idx].to_bits(), l_m2[idx].to_bits(), "mixed_q4k {label} M=1 vs M=2 drift at {idx}");
            assert_eq!(l_m1[idx].to_bits(), l_m3[idx].to_bits(), "mixed_q4k {label} M=1 vs M=3 drift at {idx}");
            assert_eq!(l_m1[idx].to_bits(), l_m4[idx].to_bits(), "mixed_q4k {label} M=1 vs M=4 drift at {idx}");
        }
    }

    // Speculative decode M=1 vs M=1..4 exact_match=true
    eng.set_simulated_external_vram_bytes(0);
    eng.resize_vq_cache_chunks(usize::MAX).expect("restore chunks");
    let _ = eng.warm_all_slab_experts_into_gpu_cache().expect("rewarm");
    eng.set_speculative_decoding_enabled(true);
    eng.clear_prefix_cache();
    let rep_spec = eng
        .run_prompt_turn(None, prompt, 10, 0.0, false)
        .expect("mixed_q4k spec decode");
    assert_eq!(
        rep_100.generated_ids, rep_spec.generated_ids,
        "mixed_q4k speculative M=1..4 exact_match violated!"
    );

    assert_eq!(unified.release_gpu_resources().expect("release"), 0);
}
