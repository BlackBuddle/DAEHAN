#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! W6 Hot-Loop PTX & GPU Memset Parity Verification (`w6_hotloop_ptx_parity.rs`):
//! - Single-load register-resident `512`-thread `head_dim=128` Gated DeltaNet PTX (`M10`)
//!   exact parity (`max_abs_diff < 1e-5`) vs CPU reference for BOTH `SiLU(z)` and `Sigmoid(z)`.
//! - `memset_device_buffer_zero` bounds validation (fail-closed OOB) and exact device zeroing.
//! - PTX 7.4 `L2::evict_first` MoE kernels + DeltaNet `512t` `0 B` `.local` spill & `<= 128` reg audit.

use daehan_core::{
    gated_deltanet_step_f32_with_scratch, gated_deltanet_step_sigmoid_f32_with_scratch,
};
use daehan_cortex_gpu::{
    build_gated_deltanet_step_sigmoid_ptx, load_builtin_hot_kernels, open_hot_cortex_with_config,
    CortexError, CortexPipelineConfig, HotCortexPort, KernelArg, KernelLaunchSpec,
    BUILTIN_DELTANET_STEP_F32_MODULE_ID, BUILTIN_DELTANET_STEP_SIGMOID_F32_MODULE_ID,
    GATED_DELTANET_STEP_F32_PTX, Q4_2D_DOWN_Q24_40_ADD_PTX, Q4_2D_GATE_UP_SWIGLU_F32_PTX,
    Q4_GROUPED_DOWN_Q24_40_ADD_PTX, Q4_GROUPED_GATE_UP_SWIGLU_F32_PTX,
};

fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn le_bytes_to_f32(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn run_deltanet_512t_parity_case(cortex: &mut dyn HotCortexPort, use_sigmoid: bool) {
    let num_k_heads = 2usize;
    let num_v_heads = 4usize;
    let head_dim = 128usize;
    let rms_eps = 1e-6f32;
    let qkv_len = (2 * num_k_heads + num_v_heads) * head_dim;
    let z_len = num_v_heads * head_dim;
    let state_len = num_v_heads * head_dim * head_dim;

    let qkv: Vec<f32> = (0..qkv_len)
        .map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) * 0.03125)
        .collect();
    let z: Vec<f32> = (0..z_len)
        .map(|i| (((i * 29 + 7) % 83) as f32 - 41.0) * 0.04)
        .collect();
    let b_raw: Vec<f32> = vec![-0.4, 0.25, 0.9, -1.1];
    let a_raw: Vec<f32> = vec![0.3, -0.5, 0.7, 0.1];
    let a_log: Vec<f32> = vec![-1.2, -0.8, -0.5, -1.5];
    let dt_bias: Vec<f32> = vec![0.15, -0.1, 0.25, 0.05];
    let gated_norm: Vec<f32> = (0..head_dim)
        .map(|i| 0.75 + ((i % 19) as f32) * 0.025)
        .collect();
    let init_state: Vec<f32> = (0..state_len)
        .map(|i| (((i * 17 + 3) % 61) as f32 - 30.0) * 0.01)
        .collect();

    // Exact sequential CPU reference
    let mut ref_state = init_state.clone();
    let mut ref_out = vec![0.0f32; z_len];
    let mut ref_q = vec![0.0f32; head_dim];
    let mut ref_k = vec![0.0f32; head_dim];
    let mut ref_kv = vec![0.0f32; head_dim];
    if use_sigmoid {
        gated_deltanet_step_sigmoid_f32_with_scratch(
            &qkv,
            &z,
            &b_raw,
            &a_raw,
            &a_log,
            &dt_bias,
            &gated_norm,
            &mut ref_state,
            num_k_heads,
            num_v_heads,
            head_dim,
            rms_eps,
            &mut ref_out,
            &mut ref_q,
            &mut ref_k,
            &mut ref_kv,
        );
    } else {
        gated_deltanet_step_f32_with_scratch(
            &qkv,
            &z,
            &b_raw,
            &a_raw,
            &a_log,
            &dt_bias,
            &gated_norm,
            &mut ref_state,
            num_k_heads,
            num_v_heads,
            head_dim,
            rms_eps,
            &mut ref_out,
            &mut ref_q,
            &mut ref_k,
            &mut ref_kv,
        );
    }

    // Upload buffers and execute `block_dim = [512, 1, 1]` single-load path
    let b_qkv = cortex.alloc_device_buffer(qkv_len * 4).unwrap();
    let b_z = cortex.alloc_device_buffer(z_len * 4).unwrap();
    let b_b = cortex.alloc_device_buffer(num_v_heads * 4).unwrap();
    let b_a = cortex.alloc_device_buffer(num_v_heads * 4).unwrap();
    let b_alog = cortex.alloc_device_buffer(num_v_heads * 4).unwrap();
    let b_dt = cortex.alloc_device_buffer(num_v_heads * 4).unwrap();
    let b_gn = cortex.alloc_device_buffer(head_dim * 4).unwrap();
    let b_st = cortex.alloc_device_buffer(state_len * 4).unwrap();
    let b_out = cortex.alloc_device_buffer(z_len * 4).unwrap();

    cortex.upload_device_buffer(b_qkv, 0, &f32_to_le_bytes(&qkv)).unwrap();
    cortex.upload_device_buffer(b_z, 0, &f32_to_le_bytes(&z)).unwrap();
    cortex.upload_device_buffer(b_b, 0, &f32_to_le_bytes(&b_raw)).unwrap();
    cortex.upload_device_buffer(b_a, 0, &f32_to_le_bytes(&a_raw)).unwrap();
    cortex.upload_device_buffer(b_alog, 0, &f32_to_le_bytes(&a_log)).unwrap();
    cortex.upload_device_buffer(b_dt, 0, &f32_to_le_bytes(&dt_bias)).unwrap();
    cortex.upload_device_buffer(b_gn, 0, &f32_to_le_bytes(&gated_norm)).unwrap();
    cortex.upload_device_buffer(b_st, 0, &f32_to_le_bytes(&init_state)).unwrap();
    cortex.memset_device_buffer_zero(b_out, 0, z_len * 4).unwrap();

    let module_id = if use_sigmoid {
        BUILTIN_DELTANET_STEP_SIGMOID_F32_MODULE_ID
    } else {
        BUILTIN_DELTANET_STEP_F32_MODULE_ID
    };
    let spec = KernelLaunchSpec::single_layer_1d(module_id, num_v_heads as u32, 512, 0);
    let args = [
        KernelArg::DeviceBuffer { buffer_id: b_qkv, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: b_z, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: b_b, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: b_a, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: b_alog, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: b_dt, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: b_gn, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: b_st, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: b_out, byte_offset: 0 },
        KernelArg::U32(num_k_heads as u32),
        KernelArg::U32(num_v_heads as u32),
        KernelArg::U32(head_dim as u32),
        KernelArg::F32(rms_eps),
    ];
    cortex.launch_kernel_with_args(&spec, &args).unwrap();

    let mut raw_out = vec![0u8; z_len * 4];
    let mut raw_st = vec![0u8; state_len * 4];
    cortex.download_device_buffer(b_out, 0, &mut raw_out).unwrap();
    cortex.download_device_buffer(b_st, 0, &mut raw_st).unwrap();
    let gpu_out = le_bytes_to_f32(&raw_out);
    let gpu_st = le_bytes_to_f32(&raw_st);

    let max_out_diff = gpu_out
        .iter()
        .zip(ref_out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_st_diff = gpu_st
        .iter()
        .zip(ref_state.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_out_diff < 1e-5,
        "DeltaNet 512t (sigmoid={use_sigmoid}) output max_abs_diff={max_out_diff} >= 1e-5"
    );
    assert!(
        max_st_diff < 1e-5,
        "DeltaNet 512t (sigmoid={use_sigmoid}) state max_abs_diff={max_st_diff} >= 1e-5"
    );

    for buf in [b_qkv, b_z, b_b, b_a, b_alog, b_dt, b_gn, b_st, b_out] {
        cortex.free_device_buffer(buf).unwrap();
    }
}

#[test]
fn w6_deltanet_512t_single_load_parity_memset_and_l2_evict_ptx_audit() {
    let base_ptx = core::str::from_utf8(GATED_DELTANET_STEP_F32_PTX).unwrap();
    assert!(base_ptx.contains("L_hd128_512t_entry:"));
    let sig_ptx = build_gated_deltanet_step_sigmoid_ptx();
    let sig_str = core::str::from_utf8(&sig_ptx).unwrap();
    assert!(sig_str.contains("L_hd128_512t_entry:"));

    // Verify PTX 7.4 + L2::evict_first present in MoE weight kernels
    for ptx_bytes in [
        Q4_GROUPED_GATE_UP_SWIGLU_F32_PTX,
        Q4_GROUPED_DOWN_Q24_40_ADD_PTX,
        Q4_2D_GATE_UP_SWIGLU_F32_PTX,
        Q4_2D_DOWN_Q24_40_ADD_PTX,
    ] {
        let s = core::str::from_utf8(ptx_bytes).unwrap();
        assert!(s.contains(".version 7.4"));
        assert!(s.contains("createpolicy.fractional.L2::evict_first.b64"));
        assert!(s.contains("ld.global.L2::cache_hint."));
    }

    let cfg = CortexPipelineConfig::default_for_layers(4).unwrap();
    let mut cortex = open_hot_cortex_with_config(false, cfg).unwrap();
    load_builtin_hot_kernels(&mut *cortex).unwrap();

    // 1. Audit ALL hot PTX kernels: 0 B .local spill, <= 128 regs
    let attrs = cortex
        .audit_hot_kernels_zero_spill()
        .expect("audit_hot_kernels_zero_spill must pass");
    for a in &attrs {
        assert_eq!(a.local_size_bytes, 0, "kernel {} spilled {} B", a.module_name, a.local_size_bytes);
        assert!(a.num_regs <= 128, "kernel {} used {} regs > 128", a.module_name, a.num_regs);
    }

    // 2. Single-load 512-thread DeltaNet parity for both SiLU and Sigmoid variants
    run_deltanet_512t_parity_case(&mut *cortex, false);
    run_deltanet_512t_parity_case(&mut *cortex, true);

    // 3. memset_device_buffer_zero exact slice zeroing + fail-closed OOB/overflow
    let buf = cortex.alloc_device_buffer(1024).unwrap();
    let pattern = vec![0xABu8; 1024];
    cortex.upload_device_buffer(buf, 0, &pattern).unwrap();
    cortex.memset_device_buffer_zero(buf, 128, 256).unwrap();
    cortex.memset_device_buffer_zero(buf, 1024, 0).unwrap();
    assert!(matches!(
        cortex.memset_device_buffer_zero(buf, 900, 200),
        Err(CortexError::DeviceBufferOutOfBounds { .. })
    ));
    assert!(matches!(
        cortex.memset_device_buffer_zero(buf, usize::MAX - 8, 32),
        Err(CortexError::DeviceBufferOutOfBounds { .. })
    ));
    let mut readback = vec![0u8; 1024];
    cortex.download_device_buffer(buf, 0, &mut readback).unwrap();
    assert!(readback[..128].iter().all(|&b| b == 0xAB));
    assert!(readback[128..384].iter().all(|&b| b == 0));
    assert!(readback[384..].iter().all(|&b| b == 0xAB));

    let _ = cortex.configure_l2_persisting_window(buf, 0, 1024, 1.0).unwrap();
    let _ = cortex.reset_l2_persisting_window().unwrap();
    cortex.free_device_buffer(buf).unwrap();
}
