// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `SimHotCortex`: `100%` safe Rust deterministic digital-twin `HotCortexPort` adapter with
//! manifest-driven dynamic `CortexPipelineConfig`, configurable `GpuDeviceCaps`, bounds-checked
//! `DeviceBufferId` storage, typed `KernelArg` validation, and bit-accurate `daehan_dp4a_gemv_f32`
//! execution parity.

use daehan_contract::{
    GpuDeviceCaps, GpuPowerState, PtxKernelJitAttr, WeightQuantKind, DELTANET_FOOTER_MAGIC,
    Q4_SUPERBLOCK_WEIGHTS,
};
use daehan_core::forward_oracle::{
    deltanet_conv1d_silu_step_f32, gated_deltanet_step_f32_with_scratch,
    gated_deltanet_step_sigmoid_f32_with_scratch, gqa_attention_step_f32_with_scratch,
    moe_top_k_weights_into_f32, quantize_row_symmetric_i8, rmsnorm_multihead_f32, swiglu_f32,
};
use daehan_core::qwen4_policy::f64_to_f16_clamped_bits;
use daehan_core::safetensors::{bf16_le_to_f32, f16_le_to_f32};
use daehan_core::vision::layer_norm_f32;
use daehan_core::{
    cacheblend_stitching, gpu_sleep_power_fsm_step, vq165_dot_packed_scalar_i32,
    vq165_swiglu_elem_f32,
};

use crate::composable_kernels::{
    gelu_tanh_f32, hc4_post_inject_reference_f32, hc4_pre_mix_reference_f32,
    mtp_combine_hidden_embed_reference_f32, qsa_indexer_topk_reference_f32, sigmoid_f32, silu_f32,
    DENSE_FFN_ACT_GEGLU, DENSE_FFN_GATE_UP_ACT_F32_ENTRY_SYMBOL,
    DP4A_LM_HEAD_SHORTLIST_ARGMAX_F32_ENTRY_SYMBOL, GEGLU_F32_ENTRY_SYMBOL, HC4_FLAG_USE_COMBINE,
    HC4_GATE_REDUCE_F32_ENTRY_SYMBOL, HC4_GROUPED_RMSNORM_F32_ENTRY_SYMBOL,
    HC4_POST_INJECT_BATCH_F32_ENTRY_SYMBOL, HC4_POST_INJECT_F32_ENTRY_SYMBOL,
    HC4_PRE_MIX_F32_ENTRY_SYMBOL, HC4_REPLICATE_F32_ENTRY_SYMBOL, HC4_SCALE_SILU_F32_ENTRY_SYMBOL,
    MTP_COMBINE_HIDDEN_EMBED_F32_ENTRY_SYMBOL, NORM_FLAG_ZERO_CENTERED,
    PLE_DILATED_CONV_ADD_F32_ENTRY_SYMBOL, PLE_GATE_VFLAT_F32_ENTRY_SYMBOL,
    QSA_INDEXER_TOPK_F32_ENTRY_SYMBOL, ZERO_F32_ENTRY_SYMBOL, GEMM_F32_M4_ENTRY_SYMBOL,
};
use crate::hot_kernels::biphasic_kv::{
    attend_split_kv_lowbit_lse_reference_f32, lowbit_row_code_bytes, lowbit_row_param_f32_count,
    merge_split_kv_lse_f32, GQA_ATTN_SPLIT_KV_LOWBIT_LSE_F32_ENTRY_SYMBOL,
    SPLIT_KV_LSE_MERGE_F32_ENTRY_SYMBOL,
};
use crate::hot_kernels::fused_epilogue::{
    fused_hc4_pre_mix_q8_1_reference_f32, fused_residual_rmsnorm_q8_1_reference_f32,
    fused_swiglu_q8_1_reference_f32, FUSED_HC4_PRE_MIX_Q8_1_F32_ENTRY_SYMBOL,
    FUSED_RESIDUAL_RMSNORM_Q8_1_F32_ENTRY_SYMBOL, FUSED_SWIGLU_Q8_1_F32_ENTRY_SYMBOL,
};
use crate::hot_kernels::gpu_sampler::{
    apply_token_penalties_f32, gpu_sample_token_with_stats_reference_f32, xorshift64star_uniform_f32,
    GpuSamplerParams, GpuSamplerStats16, GPU_SAMPLER_GREEDY_TEMP_THRESHOLD,
    GPU_SAMPLE_TOKEN_F32_ENTRY_SYMBOL,
};
use crate::hot_kernels::gpu_sampler_ptx::{
    GPU_SAMPLER_STAGE_BYTES, GPU_SAMPLE_P1_MAX_F32_ENTRY_SYMBOL,
    GPU_SAMPLE_P2_EXP_HIST_F32_ENTRY_SYMBOL, GPU_SAMPLE_P3_FINE_HIST_F32_ENTRY_SYMBOL,
    GPU_SAMPLE_P4_KEPT_F32_ENTRY_SYMBOL, GPU_SAMPLE_P5_PICK_F32_ENTRY_SYMBOL,
    STAGE_OFF_BLK_KEPT_SUM, STAGE_OFF_BLK_LAST_KEPT, STAGE_OFF_BLK_MAX_IDX, STAGE_OFF_BLK_MAX_VAL,
    STAGE_OFF_BLK_SUM_E, STAGE_OFF_BLK_SUM_EX, STAGE_OFF_COARSE_HIST, STAGE_OFF_FINE_HIST,
    STAGE_OFF_SCALARS,
};
use crate::hot_kernels::q4_grouped_dedup::{
    Q4_GROUPED_DOWN_Q24_40_ADD_ENTRY_SYMBOL, Q4_GROUPED_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL,
};
use crate::hot_kernels::q4_superblock_dp4a::{
    q4_row_dot_q24_40_exact, quantize_f32_block_to_q8_1,
};
use crate::hot_kernels::rht_kv::{
    gqa_attn_step_rht_i8_kv_reference_f32, rht_kv_write_head_planar_i8_f32,
    rht_transform_head_f32, GQA_ATTN_STEP_RHT_I8_KV_F32_ENTRY_SYMBOL,
    RHT_KV_WRITE_PLANAR_I8_F32_ENTRY_SYMBOL, RHT_TRANSFORM_F32_ENTRY_SYMBOL,
};
use crate::hot_kernels::{
    f32_to_q24_40_clamped, q24_40_to_f32, AllGpuFastPathFlag, ALL_GPU_FASTPATH_FLAG_BYTES,
    BATCH_QUANTIZE_ROW_I8_F32_ENTRY_SYMBOL, CHECK_RESIDENCY_BITMAP_FASTPATH_U32_ENTRY_SYMBOL,
    COPY_F32_ENTRY_SYMBOL, DELTANET_CHUNK_M4_F32_ENTRY_SYMBOL,
    DELTANET_CONV1D_SILU_F32_ENTRY_SYMBOL, DELTANET_RMSNORM_GATED_BATCH_F32_ENTRY_SYMBOL,
    DELTANET_STEP_F32_ENTRY_SYMBOL, DELTANET_STEP_SIGMOID_F32_ENTRY_SYMBOL,
    DP4A_GEMM_M4_DSCALE_ENTRY_SYMBOL, DP4A_GEMV_DSCALE_ENTRY_SYMBOL,
    DP4A_SHORTLIST_GEMM_M4_DSCALE_ENTRY_SYMBOL, F16_TO_F32_UNPACK_ENTRY_SYMBOL,
    F32_TO_F16_PACK_ENTRY_SYMBOL, GEMV_F32_ENTRY_SYMBOL, GQA_ATTN_STEP_F16_KV_F32_ENTRY_SYMBOL,
    GQA_ATTN_STEP_F32_ENTRY_SYMBOL, I8_2D_DOWN_Q24_40_ADD_ENTRY_SYMBOL,
    I8_2D_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL, IQ4_XS_GEMV_Q24_40_F32_ENTRY_SYMBOL,
    LM_HEAD_LORA_A_BATCH_F32_ENTRY_SYMBOL, LM_HEAD_LORA_B_ADD_BATCH_F32_ENTRY_SYMBOL,
    LOGITS_ARGMAX_STATS_F32_ENTRY_SYMBOL, MOE_ROUTER_TOPK_F32_ENTRY_SYMBOL,
    Q24_40_COMMIT_HIDDEN_F32_ENTRY_SYMBOL, Q4_2D_DOWN_Q24_40_ADD_ENTRY_SYMBOL,
    Q4_2D_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL, Q4_K_GEMV_Q24_40_F32_ENTRY_SYMBOL,
    Q4_SHORTLIST_GEMM_Q24_40_F32_ENTRY_SYMBOL, Q8_1_BLOCK_BYTES, QUANTIZE_Q8_1_F32_ENTRY_SYMBOL,
    QUANTIZE_ROW_I8_F32_ENTRY_SYMBOL, RESIDUAL_SCALE_ADD_F32_ENTRY_SYMBOL,
    RESIDUAL_SIGMOID_SCALE_ADD_F32_ENTRY_SYMBOL, RMSNORM_F32_ENTRY_SYMBOL,
    RMSNORM_ZERO_CENTERED_F32_ENTRY_SYMBOL, ROPE_INPLACE_F32_ENTRY_SYMBOL,
    SWIGLU_F32_ENTRY_SYMBOL, VQ165_2D_DOWN_Q24_40_ADD_ENTRY_SYMBOL,
    VQ165_2D_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL, VQ165_GEMV_DSCALE_ENTRY_SYMBOL,
};
use crate::vision_kernels::{LAYERNORM_F32_ENTRY_SYMBOL, VIT_MHA_STEP_F32_ENTRY_SYMBOL};
use crate::vision_ptx::{
    vis_gelu_erf_reference_f32, vis_gelu_tanh_reference_f32, VIS_BIAS_ADD_2D_F32_ENTRY_SYMBOL,
    VIS_GELU_ERF_F32_ENTRY_SYMBOL, VIS_GELU_TANH_F32_ENTRY_SYMBOL,
};
use crate::port::{
    estimate_ptx_jit_attr, validate_builtin_hot_kernel_contract, validate_dp4a_gemv_contract,
    CacheBlendStitchReport,
    CacheBlendStitchRequest, CortexBackendKind, CortexError, CortexPipelineConfig, DeviceBufferId,
    HotCortexPort, KernelArg, KernelLaunchSpec, PipelineSyncTelemetry, PowerTransitionReport,
    PtxParamSignature, WakeP0Report, ASYNC_STAGING_SLOT_BYTES, BUILTIN_DP4A_GEMV_MODULE_ID,
    DEEPSLEEP_VRAM_THRESHOLD_BYTES, DEFAULT_PIPELINE_LAYERS, DP4A_GEMV_ENTRY_SYMBOL,
    DP4A_GEMV_PTX, MAX_BATCH_M, MAX_KERNEL_ARGS, P0_WAKE_DUMMY_PTX, P0_WAKE_ENTRY_SYMBOL,
    ROUTER_TOPK_RECORD_BYTES,
};

#[derive(Debug, Default)]
struct SimScratch {
    buf_a: Vec<f32>,
    buf_b: Vec<f32>,
    buf_c: Vec<f32>,
    buf_d: Vec<f32>,
    buf_e: Vec<f32>,
    buf_f: Vec<f32>,
    buf_g: Vec<f32>,
    buf_h: Vec<f32>,
    buf_out: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    out_hv: Vec<f32>,
    scores: Vec<f32>,
    buf_i8: Vec<i8>,
    buf_i64: Vec<i64>,
    buf_u32: Vec<u32>,
    buf_u64: Vec<u64>,
    buf_bytes: Vec<u8>,
    router_topk: Vec<(usize, f32)>,
}

#[derive(Debug, Clone)]
struct SimLoadedModule {
    module_id: String,
    entry_symbol: String,
    is_cubin: bool,
    param_sig: Option<PtxParamSignature>,
    jit_attr: PtxKernelJitAttr,
    launch_count: u64,
}

#[derive(Debug, Clone)]
struct SimDeviceBuffer {
    id: DeviceBufferId,
    alive: bool,
    is_host_mapped: bool,
    data: Vec<u8>,
}

/// Deterministic `100%` safe Rust `HotCortexPort` (`0` `unsafe`, `0 B` steady-state heap alloc).
#[derive(Debug)]
pub struct SimHotCortex {
    config: CortexPipelineConfig,
    caps: GpuDeviceCaps,
    target_resident_vram_bytes: u64,
    power_state: GpuPowerState,
    resident_vram_bytes: u64,
    pinned_htod: Vec<u8>,
    pinned_dtoh: Vec<u8>,
    queued_mask: u128,
    queued_layers: u32,
    queued_kernels: u32,
    p0_kick_count: u64,
    d3cold_transitions: u64,
    next_buf_id: u32,
    device_buffers: Vec<SimDeviceBuffer>,
    modules: Vec<SimLoadedModule>,
    scratch: SimScratch,
    sim_alloc_limit_bytes: Option<usize>,
    sim_live_alloc_bytes: usize,
    sim_host_mapped_alloc_bytes: usize,
}

impl Default for SimHotCortex {
    fn default() -> Self {
        Self::new(DEFAULT_PIPELINE_LAYERS).expect("default 40-layer SimHotCortex")
    }
}

impl SimHotCortex {
    /// Create a pre-allocated simulated hot cortex with default `8,192 B`/layer activation geometry.
    pub fn new(num_layers: usize) -> Result<Self, CortexError> {
        let cfg = CortexPipelineConfig::default_for_layers(num_layers)?;
        Self::with_config_and_caps(cfg, GpuDeviceCaps::simulated_default())
    }

    /// Create a pre-allocated simulated hot cortex from dynamic [`CortexPipelineConfig`].
    pub fn with_config(config: CortexPipelineConfig) -> Result<Self, CortexError> {
        Self::with_config_and_caps(config, GpuDeviceCaps::simulated_default())
    }

    /// Create a simulated hot cortex with explicit dynamic [`CortexPipelineConfig`] and [`GpuDeviceCaps`].
    pub fn with_config_and_caps(
        config: CortexPipelineConfig,
        caps: GpuDeviceCaps,
    ) -> Result<Self, CortexError> {
        let _ = CortexPipelineConfig::new(config.num_layers, config.layer_activation_bytes)?;
        let total_dma_bytes = config.total_pipeline_dma_bytes();
        let target_vram = config.resolve_resident_vram_bytes(&caps);
        let mut sim = Self {
            config,
            caps,
            target_resident_vram_bytes: target_vram,
            power_state: GpuPowerState::P8LightSleep,
            resident_vram_bytes: target_vram,
            pinned_htod: vec![0u8; total_dma_bytes],
            pinned_dtoh: vec![0u8; total_dma_bytes],
            queued_mask: 0,
            queued_layers: 0,
            queued_kernels: 0,
            p0_kick_count: 0,
            d3cold_transitions: 0,
            next_buf_id: 1,
            device_buffers: Vec::with_capacity(16),
            modules: Vec::with_capacity(8),
            scratch: SimScratch::default(),
            sim_alloc_limit_bytes: None,
            sim_live_alloc_bytes: 0,
            sim_host_mapped_alloc_bytes: 0,
        };
        sim.load_module_image("__builtin_p0_wake", P0_WAKE_DUMMY_PTX, P0_WAKE_ENTRY_SYMBOL)?;
        sim.load_module_image(
            BUILTIN_DP4A_GEMV_MODULE_ID,
            DP4A_GEMV_PTX,
            DP4A_GEMV_ENTRY_SYMBOL,
        )?;
        Ok(sim)
    }

    #[must_use]
    pub const fn d3cold_transitions(&self) -> u64 {
        self.d3cold_transitions
    }

    /// Configure an optional simulated VRAM allocation cap in bytes (used to deterministically
    /// test OOM graceful clamping and `free_device_buffer` physical reclamation on `SimHotCortex`).
    pub fn set_simulated_alloc_limit_bytes(&mut self, limit_bytes: Option<usize>) {
        self.sim_alloc_limit_bytes = limit_bytes;
    }

    /// Return how many times `module_id` has been launched via `launch_kernel_with_args`.
    #[must_use]
    pub fn module_launch_count(&self, module_id: &str) -> u64 {
        self.modules
            .iter()
            .find(|m| m.module_id == module_id)
            .map_or(0, |m| m.launch_count)
    }

    /// Total bytes currently held by live allocated `DeviceBufferId`s in `SimHotCortex`.
    #[must_use]
    pub const fn live_allocated_bytes(&self) -> usize {
        self.sim_live_alloc_bytes
    }

    fn resolve_tagged_ptr_slice<'a>(
        device_buffers: &'a [SimDeviceBuffer],
        tagged: u64,
        min_bytes: usize,
    ) -> Result<&'a [u8], CortexError> {
        let buf_id = DeviceBufferId((tagged >> 40) as u32);
        let byte_offset = (tagged & ((1u64 << 40) - 1)) as usize;
        let buf = Self::find_live_buffer_in(device_buffers, buf_id)?;
        let end = byte_offset
            .checked_add(min_bytes)
            .ok_or(CortexError::DeviceBufferOutOfBounds {
                buffer_id: buf_id,
                offset: byte_offset,
                len: min_bytes,
                capacity: buf.data.len(),
            })?;
        if byte_offset % 4 != 0 || byte_offset >= buf.data.len() || end > buf.data.len() {
            return Err(CortexError::DeviceBufferOutOfBounds {
                buffer_id: buf_id,
                offset: byte_offset,
                len: min_bytes,
                capacity: buf.data.len(),
            });
        }
        Ok(&buf.data[byte_offset..end])
    }

    fn find_live_buffer_in(
        buffers: &[SimDeviceBuffer],
        id: DeviceBufferId,
    ) -> Result<&SimDeviceBuffer, CortexError> {
        buffers
            .iter()
            .find(|b| b.id == id && b.alive)
            .ok_or(CortexError::InvalidDeviceBuffer(id))
    }

    fn find_live_buffer(&self, id: DeviceBufferId) -> Result<&SimDeviceBuffer, CortexError> {
        Self::find_live_buffer_in(&self.device_buffers, id)
    }

    fn find_live_buffer_mut_in(
        buffers: &mut [SimDeviceBuffer],
        id: DeviceBufferId,
    ) -> Result<&mut SimDeviceBuffer, CortexError> {
        buffers
            .iter_mut()
            .find(|b| b.id == id && b.alive)
            .ok_or(CortexError::InvalidDeviceBuffer(id))
    }

    fn find_live_buffer_mut(
        &mut self,
        id: DeviceBufferId,
    ) -> Result<&mut SimDeviceBuffer, CortexError> {
        Self::find_live_buffer_mut_in(&mut self.device_buffers, id)
    }

    fn resolve_read_slice_parts<'a>(
        config: &CortexPipelineConfig,
        pinned_htod: &'a [u8],
        pinned_dtoh: &'a [u8],
        device_buffers: &'a [SimDeviceBuffer],
        arg: KernelArg,
        min_bytes: usize,
    ) -> Result<&'a [u8], CortexError> {
        let act_bytes = config.layer_activation_bytes;
        match arg {
            KernelArg::LayerActIn { layer_idx } => {
                if layer_idx >= config.num_layers {
                    return Err(CortexError::LayerOutOfRange {
                        layer_idx,
                        num_layers: config.num_layers,
                    });
                }
                if min_bytes > act_bytes {
                    return Err(CortexError::OutputBufferTooSmall {
                        got: act_bytes,
                        min: min_bytes,
                    });
                }
                let start = layer_idx * act_bytes;
                Ok(&pinned_htod[start..start + min_bytes])
            }
            KernelArg::LayerActOut { layer_idx } => {
                if layer_idx >= config.num_layers {
                    return Err(CortexError::LayerOutOfRange {
                        layer_idx,
                        num_layers: config.num_layers,
                    });
                }
                if min_bytes > act_bytes {
                    return Err(CortexError::OutputBufferTooSmall {
                        got: act_bytes,
                        min: min_bytes,
                    });
                }
                let start = layer_idx * act_bytes;
                Ok(&pinned_dtoh[start..start + min_bytes])
            }
            KernelArg::DeviceBuffer {
                buffer_id,
                byte_offset,
            } => {
                let buf = Self::find_live_buffer_in(device_buffers, buffer_id)?;
                let end = byte_offset.checked_add(min_bytes).ok_or(
                    CortexError::DeviceBufferOutOfBounds {
                        buffer_id,
                        offset: byte_offset,
                        len: min_bytes,
                        capacity: buf.data.len(),
                    },
                )?;
                if byte_offset % 4 != 0 || end > buf.data.len() {
                    return Err(CortexError::DeviceBufferOutOfBounds {
                        buffer_id,
                        offset: byte_offset,
                        len: min_bytes,
                        capacity: buf.data.len(),
                    });
                }
                Ok(&buf.data[byte_offset..end])
            }
            _ => Err(CortexError::InvalidKernelLaunchConfig),
        }
    }

    fn resolve_write_slice_parts<'a>(
        config: &CortexPipelineConfig,
        pinned_dtoh: &'a mut [u8],
        device_buffers: &'a mut [SimDeviceBuffer],
        arg: KernelArg,
        min_bytes: usize,
    ) -> Result<&'a mut [u8], CortexError> {
        let act_bytes = config.layer_activation_bytes;
        match arg {
            KernelArg::LayerActOut { layer_idx } => {
                if layer_idx >= config.num_layers {
                    return Err(CortexError::LayerOutOfRange {
                        layer_idx,
                        num_layers: config.num_layers,
                    });
                }
                if min_bytes > act_bytes {
                    return Err(CortexError::OutputBufferTooSmall {
                        got: act_bytes,
                        min: min_bytes,
                    });
                }
                let start = layer_idx * act_bytes;
                Ok(&mut pinned_dtoh[start..start + min_bytes])
            }
            KernelArg::DeviceBuffer {
                buffer_id,
                byte_offset,
            } => {
                let buf = Self::find_live_buffer_mut_in(device_buffers, buffer_id)?;
                let end = byte_offset.checked_add(min_bytes).ok_or(
                    CortexError::DeviceBufferOutOfBounds {
                        buffer_id,
                        offset: byte_offset,
                        len: min_bytes,
                        capacity: buf.data.len(),
                    },
                )?;
                if byte_offset % 4 != 0 || end > buf.data.len() {
                    return Err(CortexError::DeviceBufferOutOfBounds {
                        buffer_id,
                        offset: byte_offset,
                        len: min_bytes,
                        capacity: buf.data.len(),
                    });
                }
                Ok(&mut buf.data[byte_offset..end])
            }
            _ => Err(CortexError::InvalidKernelLaunchConfig),
        }
    }

    fn read_f32_arg_into_parts(
        config: &CortexPipelineConfig,
        pinned_htod: &[u8],
        pinned_dtoh: &[u8],
        device_buffers: &[SimDeviceBuffer],
        arg: KernelArg,
        elems: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), CortexError> {
        let byte_len = elems
            .checked_mul(4)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let bytes = Self::resolve_read_slice_parts(
            config,
            pinned_htod,
            pinned_dtoh,
            device_buffers,
            arg,
            byte_len,
        )?;
        out.resize(elems, 0.0);
        for (chunk, dst) in bytes.chunks_exact(4).zip(out.iter_mut()) {
            *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        Ok(())
    }

    fn write_f32_arg_parts(
        config: &CortexPipelineConfig,
        pinned_dtoh: &mut [u8],
        device_buffers: &mut [SimDeviceBuffer],
        arg: KernelArg,
        vals: &[f32],
    ) -> Result<(), CortexError> {
        let byte_len = vals
            .len()
            .checked_mul(4)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        match arg {
            KernelArg::LayerActOut { layer_idx } => {
                let act_bytes = config.layer_activation_bytes;
                if layer_idx >= config.num_layers {
                    return Err(CortexError::LayerOutOfRange {
                        layer_idx,
                        num_layers: config.num_layers,
                    });
                }
                if byte_len > act_bytes {
                    return Err(CortexError::OutputBufferTooSmall {
                        got: act_bytes,
                        min: byte_len,
                    });
                }
                let start = layer_idx * act_bytes;
                for (i, &val) in vals.iter().enumerate() {
                    let off = start + i * 4;
                    pinned_dtoh[off..off + 4].copy_from_slice(&val.to_le_bytes());
                }
                Ok(())
            }
            KernelArg::DeviceBuffer {
                buffer_id,
                byte_offset,
            } => {
                let buf = Self::find_live_buffer_mut_in(device_buffers, buffer_id)?;
                let end = byte_offset.checked_add(byte_len).ok_or(
                    CortexError::DeviceBufferOutOfBounds {
                        buffer_id,
                        offset: byte_offset,
                        len: byte_len,
                        capacity: buf.data.len(),
                    },
                )?;
                if byte_offset % 4 != 0 || end > buf.data.len() {
                    return Err(CortexError::DeviceBufferOutOfBounds {
                        buffer_id,
                        offset: byte_offset,
                        len: byte_len,
                        capacity: buf.data.len(),
                    });
                }
                for (i, &val) in vals.iter().enumerate() {
                    let off = byte_offset + i * 4;
                    buf.data[off..off + 4].copy_from_slice(&val.to_le_bytes());
                }
                Ok(())
            }
            _ => Err(CortexError::InvalidKernelLaunchConfig),
        }
    }

    fn write_u32_arg_parts(
        config: &CortexPipelineConfig,
        pinned_dtoh: &mut [u8],
        device_buffers: &mut [SimDeviceBuffer],
        arg: KernelArg,
        vals: &[u32],
    ) -> Result<(), CortexError> {
        let byte_len = vals
            .len()
            .checked_mul(4)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        match arg {
            KernelArg::LayerActOut { layer_idx } => {
                let act_bytes = config.layer_activation_bytes;
                if layer_idx >= config.num_layers {
                    return Err(CortexError::LayerOutOfRange {
                        layer_idx,
                        num_layers: config.num_layers,
                    });
                }
                if byte_len > act_bytes {
                    return Err(CortexError::OutputBufferTooSmall {
                        got: act_bytes,
                        min: byte_len,
                    });
                }
                let start = layer_idx * act_bytes;
                for (i, &val) in vals.iter().enumerate() {
                    let off = start + i * 4;
                    pinned_dtoh[off..off + 4].copy_from_slice(&val.to_le_bytes());
                }
                Ok(())
            }
            KernelArg::DeviceBuffer {
                buffer_id,
                byte_offset,
            } => {
                let buf = Self::find_live_buffer_mut_in(device_buffers, buffer_id)?;
                let end = byte_offset.checked_add(byte_len).ok_or(
                    CortexError::DeviceBufferOutOfBounds {
                        buffer_id,
                        offset: byte_offset,
                        len: byte_len,
                        capacity: buf.data.len(),
                    },
                )?;
                if byte_offset % 4 != 0 || end > buf.data.len() {
                    return Err(CortexError::DeviceBufferOutOfBounds {
                        buffer_id,
                        offset: byte_offset,
                        len: byte_len,
                        capacity: buf.data.len(),
                    });
                }
                for (i, &val) in vals.iter().enumerate() {
                    let off = byte_offset + i * 4;
                    buf.data[off..off + 4].copy_from_slice(&val.to_le_bytes());
                }
                Ok(())
            }
            _ => Err(CortexError::InvalidKernelLaunchConfig),
        }
    }

    fn write_i8_arg_parts(
        config: &CortexPipelineConfig,
        pinned_dtoh: &mut [u8],
        device_buffers: &mut [SimDeviceBuffer],
        arg: KernelArg,
        vals: &[i8],
    ) -> Result<(), CortexError> {
        let byte_len = vals.len();
        match arg {
            KernelArg::LayerActOut { layer_idx } => {
                let act_bytes = config.layer_activation_bytes;
                if layer_idx >= config.num_layers {
                    return Err(CortexError::LayerOutOfRange {
                        layer_idx,
                        num_layers: config.num_layers,
                    });
                }
                if byte_len > act_bytes {
                    return Err(CortexError::OutputBufferTooSmall {
                        got: act_bytes,
                        min: byte_len,
                    });
                }
                let start = layer_idx * act_bytes;
                for (dst, &val) in pinned_dtoh[start..start + byte_len]
                    .iter_mut()
                    .zip(vals.iter())
                {
                    *dst = val as u8;
                }
                Ok(())
            }
            KernelArg::DeviceBuffer {
                buffer_id,
                byte_offset,
            } => {
                let buf = Self::find_live_buffer_mut_in(device_buffers, buffer_id)?;
                let end = byte_offset.checked_add(byte_len).ok_or(
                    CortexError::DeviceBufferOutOfBounds {
                        buffer_id,
                        offset: byte_offset,
                        len: byte_len,
                        capacity: buf.data.len(),
                    },
                )?;
                if byte_offset % 4 != 0 || end > buf.data.len() {
                    return Err(CortexError::DeviceBufferOutOfBounds {
                        buffer_id,
                        offset: byte_offset,
                        len: byte_len,
                        capacity: buf.data.len(),
                    });
                }
                for (dst, &val) in buf.data[byte_offset..end].iter_mut().zip(vals.iter()) {
                    *dst = val as u8;
                }
                Ok(())
            }
            _ => Err(CortexError::InvalidKernelLaunchConfig),
        }
    }

    fn validate_arg_target(&self, arg: KernelArg) -> Result<(), CortexError> {
        match arg {
            KernelArg::LayerActIn { layer_idx } | KernelArg::LayerActOut { layer_idx } => {
                if layer_idx >= self.config.num_layers {
                    return Err(CortexError::LayerOutOfRange {
                        layer_idx,
                        num_layers: self.config.num_layers,
                    });
                }
                Ok(())
            }
            KernelArg::DeviceBuffer {
                buffer_id,
                byte_offset,
            } => {
                let buf = self.find_live_buffer(buffer_id)?;
                if byte_offset % 4 != 0 || byte_offset >= buf.data.len() {
                    return Err(CortexError::DeviceBufferOutOfBounds {
                        buffer_id,
                        offset: byte_offset,
                        len: 1,
                        capacity: buf.data.len(),
                    });
                }
                Ok(())
            }
            KernelArg::U32(_) | KernelArg::I32(_) | KernelArg::F32(_) | KernelArg::U64(_) => Ok(()),
        }
    }

    fn execute_sim_dp4a_gemv_inner(
        &mut self,
        spec: &KernelLaunchSpec,
        args: &[KernelArg],
        rows: usize,
        cols: usize,
        act_scale: f32,
    ) -> Result<(), CortexError> {
        let warps_per_block = (spec.block_dim[0] as usize) / 32;
        let active_rows = rows.min((spec.grid_dim[0] as usize).saturating_mul(warps_per_block));
        let w_bytes_needed = rows * cols;
        let s_bytes_needed = rows * 4;

        self.scratch.buf_out.resize(active_rows, 0.0);
        {
            let w_slice = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[0],
                w_bytes_needed,
            )?;
            let s_slice = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[1],
                s_bytes_needed,
            )?;
            let x_slice = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[2],
                cols,
            )?;

            for (r, dst) in self.scratch.buf_out[..active_rows].iter_mut().enumerate() {
                let row_w = &w_slice[r * cols..(r + 1) * cols];
                let mut acc: i32 = 0;
                for c in 0..cols {
                    acc = acc.wrapping_add(i32::from(row_w[c] as i8) * i32::from(x_slice[c] as i8));
                }
                let sb = &s_slice[r * 4..(r + 1) * 4];
                let r_scale = f32::from_le_bytes([sb[0], sb[1], sb[2], sb[3]]);
                *dst = (acc as f32) * (r_scale * act_scale);
            }
        }

        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[3],
            &self.scratch.buf_out[..active_rows],
        )
    }

    /// Execute exact mathematical parity for built-in [`DP4A_GEMV_ENTRY_SYMBOL`] (`0` unsafe,
    /// `0 B` steady-state heap allocation via reusable `SimScratch`).
    fn execute_sim_dp4a_gemv(
        &mut self,
        spec: &KernelLaunchSpec,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let cfg = self.config;
        let (rows, cols, act_scale) = validate_dp4a_gemv_contract(spec, args, &cfg, |id| {
            Self::find_live_buffer_in(&self.device_buffers, id).map(|b| b.data.len())
        })?;
        self.execute_sim_dp4a_gemv_inner(spec, args, rows, cols, act_scale)
    }

    /// Execute exact mathematical parity for built-in [`DP4A_GEMV_DSCALE_ENTRY_SYMBOL`], reading
    /// `act_scale` from device pointer `args[6]` (`4 B` `f32`).
    fn execute_sim_dp4a_gemv_dscale(
        &mut self,
        spec: &KernelLaunchSpec,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let rows = match args[4] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let cols = match args[5] {
            KernelArg::U32(v) if v >= 4 && v % 4 == 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let act_scale = {
            let sb = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[6],
                4,
            )?;
            f32::from_le_bytes([sb[0], sb[1], sb[2], sb[3]])
        };
        self.execute_sim_dp4a_gemv_inner(spec, args, rows, cols, act_scale)
    }

    /// Execute bit-exact integer inner-product parity for built-in [`VQ165_GEMV_DSCALE_ENTRY_SYMBOL`]
    /// via `daehan_core::vq165_dot_packed_scalar_i32` (`0 B` steady-state heap allocation).
    fn execute_sim_vq165_gemv_dscale(
        &mut self,
        spec: &KernelLaunchSpec,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let rows = match args[5] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let cols = match args[6] {
            KernelArg::U32(v) if v > 0 && v % 256 == 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let warps_per_block = (spec.block_dim[0] as usize) / 32;
        let active_rows = rows.min((spec.grid_dim[0] as usize).saturating_mul(warps_per_block));
        let row_bytes = (cols / 256) * 192;
        let w_bytes_needed = rows * row_bytes;
        let s_bytes_needed = rows * 4;

        let act_scale = {
            let sb = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[7],
                4,
            )?;
            f32::from_le_bytes([sb[0], sb[1], sb[2], sb[3]])
        };
        let mut codebook_64 = [0i8; 64];
        {
            let cb_bytes = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[1],
                64,
            )?;
            for (dst, &src) in codebook_64.iter_mut().zip(cb_bytes.iter()) {
                *dst = src as i8;
            }
        }
        self.scratch.buf_i8.resize(cols, 0);
        {
            let x_slice = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[3],
                cols,
            )?;
            for (dst, &src) in self.scratch.buf_i8[..cols].iter_mut().zip(x_slice.iter()) {
                *dst = src as i8;
            }
        }

        self.scratch.buf_out.resize(active_rows, 0.0);
        {
            let w_slice = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[0],
                w_bytes_needed,
            )?;
            let s_slice = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[2],
                s_bytes_needed,
            )?;
            let acts = &self.scratch.buf_i8[..cols];
            for (r, dst) in self.scratch.buf_out[..active_rows].iter_mut().enumerate() {
                let row_w = &w_slice[r * row_bytes..(r + 1) * row_bytes];
                let dot = vq165_dot_packed_scalar_i32(row_w, &codebook_64, acts);
                let sb = &s_slice[r * 4..(r + 1) * 4];
                let r_scale = f32::from_le_bytes([sb[0], sb[1], sb[2], sb[3]]);
                *dst = (dot as f32) * (r_scale * act_scale);
            }
        }

        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[4],
            &self.scratch.buf_out[..active_rows],
        )
    }

    /// Execute exact masked greedy argmax + softmax uncertainty stats parity for built-in
    /// [`LOGITS_ARGMAX_STATS_F32_ENTRY_SYMBOL`] (`0 B` steady-state heap allocation).
    fn execute_sim_logits_argmax_stats_f32(
        &mut self,
        batch_m: usize,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        if batch_m == 0 || batch_m > MAX_BATCH_M {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let vocab_size = match args[3] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let row_bytes = vocab_size
            .checked_mul(4)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let total_logits_bytes = batch_m
            .checked_mul(row_bytes)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;

        let mut all_stats = [0u32; MAX_BATCH_M * 4];
        {
            let all_logits_bytes = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[0],
                total_logits_bytes,
            )?;
            let mask_bytes = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[1],
                vocab_size,
            )?;

            for m in 0..batch_m {
                let logits_bytes = &all_logits_bytes[m * row_bytes..(m + 1) * row_bytes];
                let mut best_val = f32::NEG_INFINITY;
                let mut best_idx = u32::MAX;
                let mut finite_count = 0u32;

                for (i, (&mask, chunk)) in mask_bytes
                    .iter()
                    .zip(logits_bytes.chunks_exact(4))
                    .enumerate()
                {
                    if mask == 0 {
                        continue;
                    }
                    let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    if !val.is_finite() {
                        continue;
                    }
                    finite_count += 1;
                    let idx_u32 = i as u32;
                    if val > best_val || (val == best_val && idx_u32 < best_idx) {
                        best_val = val;
                        best_idx = idx_u32;
                    }
                }

                let row_stats = if finite_count == 0 {
                    [0u32, 1.0f32.to_bits(), 0.0f32.to_bits(), 0u32]
                } else if finite_count == 1 {
                    [best_idx, 1.0f32.to_bits(), 0.0f32.to_bits(), 1u32]
                } else {
                    let mut sum_exp = 0.0f32;
                    let mut sum_diff_exp = 0.0f32;
                    for (&mask, chunk) in mask_bytes.iter().zip(logits_bytes.chunks_exact(4)) {
                        if mask == 0 {
                            continue;
                        }
                        let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        if !val.is_finite() {
                            continue;
                        }
                        let diff = best_val - val;
                        if diff > 87.336_55 {
                            continue;
                        }
                        let e = ((-diff) * core::f32::consts::LOG2_E).exp2();
                        sum_exp += e;
                        sum_diff_exp += diff * e;
                    }
                    let top1_prob = 1.0f32 / sum_exp;
                    let entropy = sum_exp.ln() + sum_diff_exp / sum_exp;
                    let denom = (finite_count as f32).ln().max(1e-9);
                    let norm_entropy = (entropy / denom).clamp(0.0, 1.0);
                    [
                        best_idx,
                        top1_prob.to_bits(),
                        norm_entropy.to_bits(),
                        finite_count,
                    ]
                };
                all_stats[m * 4..(m + 1) * 4].copy_from_slice(&row_stats);
            }
        }

        Self::write_u32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[2],
            &all_stats[..batch_m * 4],
        )
    }

    /// Execute exact bit-parity for built-in [`QUANTIZE_ROW_I8_F32_ENTRY_SYMBOL`] via
    /// `daehan_core::forward_oracle::quantize_row_symmetric_i8`.
    fn execute_sim_quantize_row_i8_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let len = match args[3] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            len,
            &mut self.scratch.buf_a,
        )?;
        self.scratch.buf_i8.resize(len, 0);
        let scale = quantize_row_symmetric_i8(
            &self.scratch.buf_a[..len],
            &mut self.scratch.buf_i8[..len],
        );
        Self::write_i8_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[1],
            &self.scratch.buf_i8[..len],
        )?;
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[2],
            &[scale],
        )
    }

    fn execute_sim_layernorm_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let num_rows = match args[4] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let dim = match args[5] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let eps = match args[6] {
            KernelArg::F32(v) => v,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let total = num_rows
            .checked_mul(dim)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            total,
            &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            dim,
            &mut self.scratch.buf_b,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[2],
            dim,
            &mut self.scratch.buf_c,
        )?;
        self.scratch.buf_out.resize(total, 0.0);
        for r in 0..num_rows {
            let off = r * dim;
            layer_norm_f32(
                &self.scratch.buf_a[off..off + dim],
                &self.scratch.buf_b[..dim],
                &self.scratch.buf_c[..dim],
                eps,
                &mut self.scratch.buf_out[off..off + dim],
            );
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[3],
            &self.scratch.buf_out[..total],
        )
    }

    fn execute_sim_vit_mha_step_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let seq_len = match args[5] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let num_heads = match args[6] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let head_dim = match args[7] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let h_dim = num_heads
            .checked_mul(head_dim)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let kv_elems = seq_len
            .checked_mul(h_dim)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            h_dim,
            &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            kv_elems,
            &mut self.scratch.buf_b,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[2],
            kv_elems,
            &mut self.scratch.buf_c,
        )?;
        self.scratch.buf_out.resize(h_dim, 0.0);
        self.scratch.scores.resize(seq_len, 0.0);
        gqa_attention_step_f32_with_scratch(
            &self.scratch.buf_a[..h_dim],
            None,
            &self.scratch.buf_b[..kv_elems],
            &self.scratch.buf_c[..kv_elems],
            seq_len,
            num_heads,
            num_heads,
            head_dim,
            h_dim,
            &mut self.scratch.buf_out[..h_dim],
            &mut self.scratch.scores[..seq_len],
        );
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[3],
            &self.scratch.buf_out[..h_dim],
        )
    }

    fn execute_sim_rmsnorm_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let num_heads = match args[3] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let head_dim = match args[4] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let eps = match args[5] {
            KernelArg::F32(v) => v,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let total = num_heads
            .checked_mul(head_dim)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        if total == 0 {
            return Ok(());
        }
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            total,
            &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            head_dim,
            &mut self.scratch.buf_b,
        )?;
        self.scratch.buf_out.resize(total, 0.0);
        rmsnorm_multihead_f32(
            &self.scratch.buf_a[..total],
            &self.scratch.buf_b[..head_dim],
            num_heads,
            head_dim,
            eps,
            &mut self.scratch.buf_out[..total],
        );
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[2],
            &self.scratch.buf_out[..total],
        )
    }

    fn execute_sim_rope_inplace_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let num_heads = match args[3] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let head_dim = match args[4] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let rotary_dim = match args[5] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let half = rotary_dim / 2;
        if num_heads == 0 || half == 0 {
            return Ok(());
        }
        let total = num_heads
            .checked_mul(head_dim)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            total,
            &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            half,
            &mut self.scratch.buf_b,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[2],
            half,
            &mut self.scratch.buf_c,
        )?;
        let vec_buf = &mut self.scratch.buf_a[..total];
        let cos_tbl = &self.scratch.buf_b[..half];
        let sin_tbl = &self.scratch.buf_c[..half];
        for h in 0..num_heads {
            let base = h * head_dim;
            for i in 0..half {
                let c = cos_tbl[i];
                let s = sin_tbl[i];
                let x0 = vec_buf[base + i];
                let x1 = vec_buf[base + i + half];
                vec_buf[base + i] = x0 * c - x1 * s;
                vec_buf[base + i + half] = x0 * s + x1 * c;
            }
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[0],
            &self.scratch.buf_a[..total],
        )
    }

    fn execute_sim_deltanet_conv1d_silu_f32(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let conv_dim = match args[4] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let kernel_dim = match args[5] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let w_elems = conv_dim
            .checked_mul(kernel_dim)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let hist_elems = kernel_dim
            .saturating_sub(1)
            .checked_mul(conv_dim)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;

        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            conv_dim,
            &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            w_elems,
            &mut self.scratch.buf_b,
        )?;
        if hist_elems > 0 {
            Self::read_f32_arg_into_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[2],
                hist_elems,
                &mut self.scratch.buf_c,
            )?;
        } else {
            self.scratch.buf_c.clear();
        }
        self.scratch.buf_out.resize(conv_dim, 0.0);

        deltanet_conv1d_silu_step_f32(
            &self.scratch.buf_a[..conv_dim],
            &self.scratch.buf_b[..w_elems],
            &mut self.scratch.buf_c[..hist_elems],
            conv_dim,
            kernel_dim,
            &mut self.scratch.buf_out[..conv_dim],
        );

        if hist_elems > 0 {
            Self::write_f32_arg_parts(
                &self.config,
                &mut self.pinned_dtoh,
                &mut self.device_buffers,
                args[2],
                &self.scratch.buf_c[..hist_elems],
            )?;
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[3],
            &self.scratch.buf_out[..conv_dim],
        )
    }

    fn execute_sim_deltanet_step_f32(
        &mut self,
        args: &[KernelArg],
        use_sigmoid_gate: bool,
    ) -> Result<(), CortexError> {
        let num_k_heads = match args[9] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let num_v_heads = match args[10] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let head_dim = match args[11] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let rms_eps = match args[12] {
            KernelArg::F32(v) => v,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        if num_k_heads == 0 || num_v_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        let k_dim = num_k_heads
            .checked_mul(head_dim)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let v_dim = num_v_heads
            .checked_mul(head_dim)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let conv_dim = k_dim
            .checked_mul(2)
            .and_then(|n| n.checked_add(v_dim))
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let state_len = v_dim
            .checked_mul(head_dim)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;

        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            conv_dim,
            &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            v_dim,
            &mut self.scratch.buf_b,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[2],
            num_v_heads,
            &mut self.scratch.buf_c,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[3],
            num_v_heads,
            &mut self.scratch.buf_d,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[4],
            num_v_heads,
            &mut self.scratch.buf_e,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[5],
            num_v_heads,
            &mut self.scratch.buf_f,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[6],
            head_dim,
            &mut self.scratch.buf_g,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[7],
            state_len,
            &mut self.scratch.buf_h,
        )?;
        self.scratch.buf_out.resize(v_dim, 0.0);
        self.scratch.q_norm.resize(head_dim, 0.0);
        self.scratch.k_norm.resize(head_dim, 0.0);
        self.scratch.out_hv.resize(head_dim, 0.0);
        if use_sigmoid_gate {
            gated_deltanet_step_sigmoid_f32_with_scratch(
                &self.scratch.buf_a[..conv_dim],
                &self.scratch.buf_b[..v_dim],
                &self.scratch.buf_c[..num_v_heads],
                &self.scratch.buf_d[..num_v_heads],
                &self.scratch.buf_e[..num_v_heads],
                &self.scratch.buf_f[..num_v_heads],
                &self.scratch.buf_g[..head_dim],
                &mut self.scratch.buf_h[..state_len],
                num_k_heads,
                num_v_heads,
                head_dim,
                rms_eps,
                &mut self.scratch.buf_out[..v_dim],
                &mut self.scratch.q_norm[..head_dim],
                &mut self.scratch.k_norm[..head_dim],
                &mut self.scratch.out_hv[..head_dim],
            );
        } else {
            gated_deltanet_step_f32_with_scratch(
                &self.scratch.buf_a[..conv_dim],
                &self.scratch.buf_b[..v_dim],
                &self.scratch.buf_c[..num_v_heads],
                &self.scratch.buf_d[..num_v_heads],
                &self.scratch.buf_e[..num_v_heads],
                &self.scratch.buf_f[..num_v_heads],
                &self.scratch.buf_g[..head_dim],
                &mut self.scratch.buf_h[..state_len],
                num_k_heads,
                num_v_heads,
                head_dim,
                rms_eps,
                &mut self.scratch.buf_out[..v_dim],
                &mut self.scratch.q_norm[..head_dim],
                &mut self.scratch.k_norm[..head_dim],
                &mut self.scratch.out_hv[..head_dim],
            );
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[7],
            &self.scratch.buf_h[..state_len],
        )?;
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[8],
            &self.scratch.buf_out[..v_dim],
        )
    }

    fn execute_sim_gqa_attn_step_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let seq_len = match args[6] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let num_heads = match args[7] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let num_kv_heads = match args[8] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let head_dim = match args[9] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let kv_stride = match args[10] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let q_len = num_heads
            .checked_mul(head_dim)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let kv_bytes = seq_len
            .checked_mul(kv_stride)
            .and_then(|n| n.checked_mul(4))
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;

        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            q_len,
            &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            q_len,
            &mut self.scratch.buf_b,
        )?;
        self.scratch.buf_out.resize(q_len, 0.0);
        if self.scratch.scores.capacity() < seq_len {
            let target = seq_len.max(4096);
            let add = target - self.scratch.scores.len();
            self.scratch.scores.reserve(add);
        }
        self.scratch.scores.resize(seq_len, 0.0);

        {
            let k_bytes = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[2],
                kv_bytes,
            )?;
            let v_bytes = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[3],
                kv_bytes,
            )?;

            let group_size = num_heads / num_kv_heads;
            let scale = 1.0 / (head_dim as f32).sqrt();
            let q_slice = &self.scratch.buf_a[..q_len];
            let q_gate_slice = &self.scratch.buf_b[..q_len];
            let scores_slice = &mut self.scratch.scores[..seq_len];

            for h in 0..num_heads {
                let kv_h = h / group_size;
                let q_h = &q_slice[h * head_dim..(h + 1) * head_dim];
                let qg_h = &q_gate_slice[h * head_dim..(h + 1) * head_dim];

                let mut max_score = f32::NEG_INFINITY;
                for (t, score_slot) in scores_slice.iter_mut().enumerate() {
                    let k_base = (t * kv_stride + kv_h * head_dim) * 4;
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        let off = k_base + d * 4;
                        let kv = f32::from_le_bytes([
                            k_bytes[off],
                            k_bytes[off + 1],
                            k_bytes[off + 2],
                            k_bytes[off + 3],
                        ]);
                        dot += q_h[d] * kv;
                    }
                    let s = dot * scale;
                    *score_slot = s;
                    if s > max_score {
                        max_score = s;
                    }
                }

                let mut denom = 0.0f32;
                for s in scores_slice.iter_mut() {
                    let e = (*s - max_score).exp();
                    *s = e;
                    denom += e;
                }
                let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };

                let out_h = &mut self.scratch.buf_out[h * head_dim..(h + 1) * head_dim];
                out_h.fill(0.0);
                for (t, &w) in scores_slice.iter().enumerate() {
                    let prob = w * inv_denom;
                    let v_base = (t * kv_stride + kv_h * head_dim) * 4;
                    for d in 0..head_dim {
                        let off = v_base + d * 4;
                        let vv = f32::from_le_bytes([
                            v_bytes[off],
                            v_bytes[off + 1],
                            v_bytes[off + 2],
                            v_bytes[off + 3],
                        ]);
                        out_h[d] += prob * vv;
                    }
                }
                for d in 0..head_dim {
                    let sig = 1.0 / (1.0 + (-qg_h[d]).exp());
                    out_h[d] *= sig;
                }
            }
        }

        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[4],
            &self.scratch.buf_out[..q_len],
        )
    }

    fn execute_sim_swiglu_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let len = match args[3] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        if len == 0 {
            return Ok(());
        }
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            len,
            &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            len,
            &mut self.scratch.buf_b,
        )?;
        self.scratch.buf_out.resize(len, 0.0);
        swiglu_f32(
            &self.scratch.buf_a[..len],
            &self.scratch.buf_b[..len],
            &mut self.scratch.buf_out[..len],
        );
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[2],
            &self.scratch.buf_out[..len],
        )
    }

    fn execute_sim_residual_scale_add_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let len = match args[2] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let scale = match args[3] {
            KernelArg::F32(v) => v,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        if len == 0 {
            return Ok(());
        }
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            len,
            &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            len,
            &mut self.scratch.buf_b,
        )?;
        for (d, &s) in self.scratch.buf_a[..len]
            .iter_mut()
            .zip(self.scratch.buf_b[..len].iter())
        {
            *d += scale * s;
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[0],
            &self.scratch.buf_a[..len],
        )
    }

    fn execute_sim_residual_sigmoid_scale_add_f32(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let len = match args[3] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let gate_scalar = {
            let gb = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[2],
                4,
            )?;
            f32::from_le_bytes([gb[0], gb[1], gb[2], gb[3]])
        };
        if len == 0 {
            return Ok(());
        }
        // Clamp `(-gate_scalar) * log2(e)` to `[-126.0, 126.0]` consistently with PTX `ex2.approx.f32`.
        let clamped_pow2 = ((-gate_scalar) * core::f32::consts::LOG2_E).clamp(-126.0, 126.0);
        let scale = 1.0 / (1.0 + clamped_pow2.exp2());
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            len,
            &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            len,
            &mut self.scratch.buf_b,
        )?;
        for (d, &s) in self.scratch.buf_a[..len]
            .iter_mut()
            .zip(self.scratch.buf_b[..len].iter())
        {
            *d += scale * s;
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[0],
            &self.scratch.buf_a[..len],
        )
    }

    fn execute_sim_gemv_f32(
        &mut self,
        _spec: &KernelLaunchSpec,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let rows = match args[3] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let cols = match args[4] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let w_bytes = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(4))
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let x_bytes = cols
            .checked_mul(4)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;

        self.scratch.buf_out.resize(rows, 0.0);
        {
            let w_slice = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[0],
                w_bytes,
            )?;
            let x_slice = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[1],
                x_bytes,
            )?;
            let row_stride = cols * 4;
            for (r, out_slot) in self.scratch.buf_out[..rows].iter_mut().enumerate() {
                let row_base = r * row_stride;
                let mut acc = 0.0f64;
                for c in 0..cols {
                    let w_off = row_base + c * 4;
                    let x_off = c * 4;
                    let wv = f32::from_le_bytes([
                        w_slice[w_off],
                        w_slice[w_off + 1],
                        w_slice[w_off + 2],
                        w_slice[w_off + 3],
                    ]);
                    let xv = f32::from_le_bytes([
                        x_slice[x_off],
                        x_slice[x_off + 1],
                        x_slice[x_off + 2],
                        x_slice[x_off + 3],
                    ]);
                    acc += f64::from(wv) * f64::from(xv);
                }
                *out_slot = acc as f32;
            }
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[2],
            &self.scratch.buf_out[..rows],
        )
    }

    fn execute_sim_moe_router_topk_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let num_experts = match args[2] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let top_k = match args[3] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let m_width = match args[4] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let total_logits = m_width
            .checked_mul(num_experts)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            total_logits,
            &mut self.scratch.buf_a,
        )?;
        let out_u32_len = m_width * (ROUTER_TOPK_RECORD_BYTES / 4);
        self.scratch.buf_u32.resize(out_u32_len, 0);
        self.scratch.buf_u32[..out_u32_len].fill(0);
        for m in 0..m_width {
            let logits = &self.scratch.buf_a[m * num_experts..(m + 1) * num_experts];
            moe_top_k_weights_into_f32(logits, top_k, &mut self.scratch.router_topk);
            let k_actual = self.scratch.router_topk.len().min(16);
            let rec_base = m * (ROUTER_TOPK_RECORD_BYTES / 4);
            let mut sum_sq = 0.0f32;
            for j in 0..k_actual {
                let (eid, w) = self.scratch.router_topk[j];
                self.scratch.buf_u32[rec_base + j] = eid as u32;
                self.scratch.buf_u32[rec_base + 16 + j] = w.to_bits();
                sum_sq += w * w;
            }
            let dispersion = if k_actual <= 1 {
                0.0f32
            } else {
                let max_disp = 1.0 - (1.0 / (k_actual as f32));
                if max_disp <= 1e-6 {
                    0.0
                } else {
                    ((1.0 - sum_sq) / max_disp).clamp(0.0, 1.0)
                }
            };
            self.scratch.buf_u32[rec_base + 32] = dispersion.to_bits();
            self.scratch.buf_u32[rec_base + 33] = k_actual as u32;
        }
        Self::write_u32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[1],
            &self.scratch.buf_u32[..out_u32_len],
        )
    }

    fn execute_sim_dp4a_gemm_m4_dscale(
        &mut self,
        spec: &KernelLaunchSpec,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let rows = match args[5] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let cols = match args[6] {
            KernelArg::U32(v) if v >= 4 && v % 4 == 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let m_width = match args[7] {
            KernelArg::U32(v) if (1..=4).contains(&v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let act_stride_bytes = match args[8] {
            KernelArg::U32(v) if (v as usize) >= cols && v % 4 == 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let out_stride_elems = match args[9] {
            KernelArg::U32(v) if (v as usize) >= rows => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let warps_per_block = (spec.block_dim[0] as usize) / 32;
        let active_rows = rows.min((spec.grid_dim[0] as usize).saturating_mul(warps_per_block));
        let w_bytes = rows * cols;
        let s_bytes = rows * 4;
        let act_bytes = (m_width - 1) * act_stride_bytes + cols;
        let scales_bytes = m_width * 4;
        let total_out_elems = (m_width - 1) * out_stride_elems + rows;

        // Pre-read existing output buffer when stride > rows so untouched padding stays intact.
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[4],
            total_out_elems,
            &mut self.scratch.buf_out,
        )?;
        {
            let w_slice = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[0],
                w_bytes,
            )?;
            let s_slice = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[1],
                s_bytes,
            )?;
            let x_slice = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[2],
                act_bytes,
            )?;
            let as_slice = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[3],
                scales_bytes,
            )?;
            let mut act_scales = [0.0f32; 4];
            for (m, dst) in act_scales.iter_mut().take(m_width).enumerate() {
                let off = m * 4;
                *dst = f32::from_le_bytes([
                    as_slice[off],
                    as_slice[off + 1],
                    as_slice[off + 2],
                    as_slice[off + 3],
                ]);
            }
            for r in 0..active_rows {
                let row_w = &w_slice[r * cols..(r + 1) * cols];
                let sb = &s_slice[r * 4..(r + 1) * 4];
                let r_scale = f32::from_le_bytes([sb[0], sb[1], sb[2], sb[3]]);
                for (m, &a_scale) in act_scales.iter().take(m_width).enumerate() {
                    let x_m = &x_slice[m * act_stride_bytes..m * act_stride_bytes + cols];
                    let mut acc: i32 = 0;
                    for c in 0..cols {
                        acc = acc.wrapping_add(i32::from(row_w[c] as i8) * i32::from(x_m[c] as i8));
                    }
                    self.scratch.buf_out[m * out_stride_elems + r] =
                        (acc as f32) * (r_scale * a_scale);
                }
            }
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[4],
            &self.scratch.buf_out[..total_out_elems],
        )
    }

    fn execute_sim_batch_quantize_row_i8_f32(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let len = match args[3] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let num_rows = match args[4] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let src_stride_elems = match args[5] {
            KernelArg::U32(v) if (v as usize) >= len => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let dst_stride_bytes = match args[6] {
            KernelArg::U32(v) if (v as usize) >= len && v % 4 == 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let total_src_elems = (num_rows - 1) * src_stride_elems + len;
        let total_dst_bytes = (num_rows - 1) * dst_stride_bytes + len;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            total_src_elems,
            &mut self.scratch.buf_a,
        )?;
        self.scratch.buf_i8.resize(total_dst_bytes, 0);
        self.scratch.buf_b.resize(num_rows, 0.0);
        for r in 0..num_rows {
            let src_row = &self.scratch.buf_a[r * src_stride_elems..r * src_stride_elems + len];
            let dst_row =
                &mut self.scratch.buf_i8[r * dst_stride_bytes..r * dst_stride_bytes + len];
            self.scratch.buf_b[r] = quantize_row_symmetric_i8(src_row, dst_row);
        }
        Self::write_i8_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[1],
            &self.scratch.buf_i8[..total_dst_bytes],
        )?;
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[2],
            &self.scratch.buf_b[..num_rows],
        )
    }

    fn execute_sim_vq165_2d_gate_up_swiglu_f32(
        &mut self,
        spec: &KernelLaunchSpec,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let i_dim = match args[2] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let h_dim = match args[3] {
            KernelArg::U32(v) if v > 0 && v % 256 == 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let num_pairs = match args[4] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let out_stride_elems = match args[5] {
            KernelArg::U32(v) if (v as usize) >= i_dim => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let warps_per_block = (spec.block_dim[0] as usize) / 32;
        let active_rows = i_dim.min((spec.grid_dim[0] as usize).saturating_mul(warps_per_block));
        let row_bytes = (h_dim / 256) * 192;
        let w_bytes = i_dim * row_bytes;
        let s_bytes = i_dim * 4;
        let ptr_count = num_pairs * 8;
        let total_out_elems = (num_pairs - 1) * out_stride_elems + i_dim;

        self.scratch.buf_u64.resize(ptr_count, 0);
        {
            let tbl = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[0],
                ptr_count * 8,
            )?;
            for (chunk, dst) in tbl.chunks_exact(8).zip(self.scratch.buf_u64.iter_mut()) {
                *dst = u64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
            }
        }
        self.scratch.buf_out.resize(total_out_elems, 0.0);
        self.scratch.buf_i8.resize(h_dim, 0);

        for p in 0..num_pairs {
            let base = p * 8;
            let gate_w_ptr = self.scratch.buf_u64[base];
            let gate_cb_ptr = self.scratch.buf_u64[base + 1];
            let gate_s_ptr = self.scratch.buf_u64[base + 2];
            let up_w_ptr = self.scratch.buf_u64[base + 3];
            let up_cb_ptr = self.scratch.buf_u64[base + 4];
            let up_s_ptr = self.scratch.buf_u64[base + 5];
            let act_i8_ptr = self.scratch.buf_u64[base + 6];
            let act_s_ptr = self.scratch.buf_u64[base + 7];

            let mut gate_cb = [0i8; 64];
            let mut up_cb = [0i8; 64];
            {
                let gcb = Self::resolve_tagged_ptr_slice(&self.device_buffers, gate_cb_ptr, 64)?;
                for (d, &s) in gate_cb.iter_mut().zip(gcb.iter()) {
                    *d = s as i8;
                }
                let ucb = Self::resolve_tagged_ptr_slice(&self.device_buffers, up_cb_ptr, 64)?;
                for (d, &s) in up_cb.iter_mut().zip(ucb.iter()) {
                    *d = s as i8;
                }
                let acts_raw =
                    Self::resolve_tagged_ptr_slice(&self.device_buffers, act_i8_ptr, h_dim)?;
                for (d, &s) in self.scratch.buf_i8[..h_dim].iter_mut().zip(acts_raw.iter()) {
                    *d = s as i8;
                }
            }
            let act_scale = {
                let sb = Self::resolve_tagged_ptr_slice(&self.device_buffers, act_s_ptr, 4)?;
                f32::from_le_bytes([sb[0], sb[1], sb[2], sb[3]])
            };
            let gate_w = Self::resolve_tagged_ptr_slice(&self.device_buffers, gate_w_ptr, w_bytes)?;
            let gate_s = Self::resolve_tagged_ptr_slice(&self.device_buffers, gate_s_ptr, s_bytes)?;
            let up_w = Self::resolve_tagged_ptr_slice(&self.device_buffers, up_w_ptr, w_bytes)?;
            let up_s = Self::resolve_tagged_ptr_slice(&self.device_buffers, up_s_ptr, s_bytes)?;

            let acts = &self.scratch.buf_i8[..h_dim];
            let out_base = p * out_stride_elems;
            for r in 0..active_rows {
                let g_dot = vq165_dot_packed_scalar_i32(
                    &gate_w[r * row_bytes..(r + 1) * row_bytes],
                    &gate_cb,
                    acts,
                );
                let u_dot = vq165_dot_packed_scalar_i32(
                    &up_w[r * row_bytes..(r + 1) * row_bytes],
                    &up_cb,
                    acts,
                );
                let gsb = &gate_s[r * 4..(r + 1) * 4];
                let usb = &up_s[r * 4..(r + 1) * 4];
                let g_val =
                    ((g_dot as f32) * f32::from_le_bytes([gsb[0], gsb[1], gsb[2], gsb[3]])) * act_scale;
                let u_val =
                    ((u_dot as f32) * f32::from_le_bytes([usb[0], usb[1], usb[2], usb[3]])) * act_scale;
                self.scratch.buf_out[out_base + r] = vq165_swiglu_elem_f32(g_val, u_val);
            }
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[1],
            &self.scratch.buf_out[..total_out_elems],
        )
    }

    fn execute_sim_i8_2d_gate_up_swiglu_f32(
        &mut self,
        spec: &KernelLaunchSpec,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let i_dim = match args[2] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let h_dim = match args[3] {
            KernelArg::U32(v) if v >= 4 && v % 4 == 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let num_pairs = match args[4] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let out_stride_elems = match args[5] {
            KernelArg::U32(v) if (v as usize) >= i_dim => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let warps_per_block = (spec.block_dim[0] as usize) / 32;
        let active_rows = i_dim.min((spec.grid_dim[0] as usize).saturating_mul(warps_per_block));
        let w_bytes = i_dim * h_dim;
        let s_bytes = i_dim * 4;
        let ptr_count = num_pairs * 6;
        let total_out_elems = (num_pairs - 1) * out_stride_elems + i_dim;

        self.scratch.buf_u64.resize(ptr_count, 0);
        {
            let tbl = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[0],
                ptr_count * 8,
            )?;
            for (chunk, dst) in tbl.chunks_exact(8).zip(self.scratch.buf_u64.iter_mut()) {
                *dst = u64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
            }
        }
        self.scratch.buf_out.resize(total_out_elems, 0.0);

        for p in 0..num_pairs {
            let base = p * 6;
            let gate_w =
                Self::resolve_tagged_ptr_slice(&self.device_buffers, self.scratch.buf_u64[base], w_bytes)?;
            let gate_s = Self::resolve_tagged_ptr_slice(
                &self.device_buffers,
                self.scratch.buf_u64[base + 1],
                s_bytes,
            )?;
            let up_w = Self::resolve_tagged_ptr_slice(
                &self.device_buffers,
                self.scratch.buf_u64[base + 2],
                w_bytes,
            )?;
            let up_s = Self::resolve_tagged_ptr_slice(
                &self.device_buffers,
                self.scratch.buf_u64[base + 3],
                s_bytes,
            )?;
            let x_slice = Self::resolve_tagged_ptr_slice(
                &self.device_buffers,
                self.scratch.buf_u64[base + 4],
                h_dim,
            )?;
            let as_slice = Self::resolve_tagged_ptr_slice(
                &self.device_buffers,
                self.scratch.buf_u64[base + 5],
                4,
            )?;
            let act_scale = f32::from_le_bytes([as_slice[0], as_slice[1], as_slice[2], as_slice[3]]);
            let out_base = p * out_stride_elems;
            for r in 0..active_rows {
                let gw = &gate_w[r * h_dim..(r + 1) * h_dim];
                let uw = &up_w[r * h_dim..(r + 1) * h_dim];
                let mut g_acc: i32 = 0;
                let mut u_acc: i32 = 0;
                for c in 0..h_dim {
                    let xv = i32::from(x_slice[c] as i8);
                    g_acc = g_acc.wrapping_add(i32::from(gw[c] as i8) * xv);
                    u_acc = u_acc.wrapping_add(i32::from(uw[c] as i8) * xv);
                }
                let gsb = &gate_s[r * 4..(r + 1) * 4];
                let usb = &up_s[r * 4..(r + 1) * 4];
                let g_val =
                    (g_acc as f32) * (f32::from_le_bytes([gsb[0], gsb[1], gsb[2], gsb[3]]) * act_scale);
                let u_val =
                    (u_acc as f32) * (f32::from_le_bytes([usb[0], usb[1], usb[2], usb[3]]) * act_scale);
                self.scratch.buf_out[out_base + r] = vq165_swiglu_elem_f32(g_val, u_val);
            }
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[1],
            &self.scratch.buf_out[..total_out_elems],
        )
    }

    fn read_i64_arg_into_parts(
        config: &CortexPipelineConfig,
        pinned_htod: &[u8],
        pinned_dtoh: &[u8],
        device_buffers: &[SimDeviceBuffer],
        arg: KernelArg,
        elems: usize,
        out: &mut Vec<i64>,
    ) -> Result<(), CortexError> {
        let byte_len = elems
            .checked_mul(8)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let bytes = Self::resolve_read_slice_parts(
            config,
            pinned_htod,
            pinned_dtoh,
            device_buffers,
            arg,
            byte_len,
        )?;
        out.resize(elems, 0);
        for (chunk, dst) in bytes.chunks_exact(8).zip(out.iter_mut()) {
            *dst = i64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
        }
        Ok(())
    }

    fn write_i64_arg_parts(
        config: &CortexPipelineConfig,
        pinned_dtoh: &mut [u8],
        device_buffers: &mut [SimDeviceBuffer],
        arg: KernelArg,
        vals: &[i64],
    ) -> Result<(), CortexError> {
        let byte_len = vals
            .len()
            .checked_mul(8)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        match arg {
            KernelArg::LayerActOut { layer_idx } => {
                let act_bytes = config.layer_activation_bytes;
                if layer_idx >= config.num_layers {
                    return Err(CortexError::LayerOutOfRange {
                        layer_idx,
                        num_layers: config.num_layers,
                    });
                }
                if byte_len > act_bytes {
                    return Err(CortexError::OutputBufferTooSmall {
                        got: act_bytes,
                        min: byte_len,
                    });
                }
                let start = layer_idx * act_bytes;
                for (i, &val) in vals.iter().enumerate() {
                    let off = start + i * 8;
                    pinned_dtoh[off..off + 8].copy_from_slice(&val.to_le_bytes());
                }
                Ok(())
            }
            KernelArg::DeviceBuffer {
                buffer_id,
                byte_offset,
            } => {
                let buf = Self::find_live_buffer_mut_in(device_buffers, buffer_id)?;
                let end = byte_offset.checked_add(byte_len).ok_or(
                    CortexError::DeviceBufferOutOfBounds {
                        buffer_id,
                        offset: byte_offset,
                        len: byte_len,
                        capacity: buf.data.len(),
                    },
                )?;
                if byte_offset % 4 != 0 || end > buf.data.len() {
                    return Err(CortexError::DeviceBufferOutOfBounds {
                        buffer_id,
                        offset: byte_offset,
                        len: byte_len,
                        capacity: buf.data.len(),
                    });
                }
                for (i, &val) in vals.iter().enumerate() {
                    let off = byte_offset + i * 8;
                    buf.data[off..off + 8].copy_from_slice(&val.to_le_bytes());
                }
                Ok(())
            }
            _ => Err(CortexError::InvalidKernelLaunchConfig),
        }
    }

    fn execute_sim_vq165_2d_down_q24_40_add(
        &mut self,
        spec: &KernelLaunchSpec,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let h_dim = match args[3] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let i_dim = match args[4] {
            KernelArg::U32(v) if v > 0 && v % 256 == 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let num_pairs = match args[5] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let m_width = match args[6] {
            KernelArg::U32(v) if (1..=MAX_BATCH_M as u32).contains(&v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let accum_stride_elems = match args[7] {
            KernelArg::U32(v) if (v as usize) >= h_dim => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let warps_per_block = (spec.block_dim[0] as usize) / 32;
        let active_rows = h_dim.min((spec.grid_dim[0] as usize).saturating_mul(warps_per_block));
        let row_bytes = (i_dim / 256) * 192;
        let w_bytes = h_dim * row_bytes;
        let s_bytes = h_dim * 4;
        let ptr_count = num_pairs * 5;
        let total_accum_elems = (m_width - 1) * accum_stride_elems + h_dim;

        self.scratch.buf_u64.resize(ptr_count, 0);
        self.scratch.buf_u32.resize(num_pairs * 2, 0);
        {
            let tbl = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[0],
                ptr_count * 8,
            )?;
            for (chunk, dst) in tbl.chunks_exact(8).zip(self.scratch.buf_u64.iter_mut()) {
                *dst = u64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
            }
            let meta = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[1],
                num_pairs * 8,
            )?;
            for (chunk, dst) in meta.chunks_exact(4).zip(self.scratch.buf_u32.iter_mut()) {
                *dst = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        Self::read_i64_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[2],
            total_accum_elems,
            &mut self.scratch.buf_i64,
        )?;
        self.scratch.buf_i8.resize(i_dim, 0);

        for p in 0..num_pairs {
            let weight = f32::from_bits(self.scratch.buf_u32[p * 2]);
            let token_m = self.scratch.buf_u32[p * 2 + 1] as usize;
            if token_m >= m_width {
                continue;
            }
            let base = p * 5;
            let mut down_cb = [0i8; 64];
            {
                let dcb = Self::resolve_tagged_ptr_slice(
                    &self.device_buffers,
                    self.scratch.buf_u64[base + 1],
                    64,
                )?;
                for (d, &s) in down_cb.iter_mut().zip(dcb.iter()) {
                    *d = s as i8;
                }
                let acts_raw = Self::resolve_tagged_ptr_slice(
                    &self.device_buffers,
                    self.scratch.buf_u64[base + 3],
                    i_dim,
                )?;
                for (d, &s) in self.scratch.buf_i8[..i_dim].iter_mut().zip(acts_raw.iter()) {
                    *d = s as i8;
                }
            }
            let act_scale = {
                let sb = Self::resolve_tagged_ptr_slice(
                    &self.device_buffers,
                    self.scratch.buf_u64[base + 4],
                    4,
                )?;
                f32::from_le_bytes([sb[0], sb[1], sb[2], sb[3]])
            };
            let down_w = Self::resolve_tagged_ptr_slice(
                &self.device_buffers,
                self.scratch.buf_u64[base],
                w_bytes,
            )?;
            let down_s = Self::resolve_tagged_ptr_slice(
                &self.device_buffers,
                self.scratch.buf_u64[base + 2],
                s_bytes,
            )?;
            let acts = &self.scratch.buf_i8[..i_dim];
            let acc_base = token_m * accum_stride_elems;
            for r in 0..active_rows {
                let dot = vq165_dot_packed_scalar_i32(
                    &down_w[r * row_bytes..(r + 1) * row_bytes],
                    &down_cb,
                    acts,
                );
                let dsb = &down_s[r * 4..(r + 1) * 4];
                let d_scale = f32::from_le_bytes([dsb[0], dsb[1], dsb[2], dsb[3]]);
                let val = (((dot as f32) * d_scale) * act_scale) * weight;
                let q = f32_to_q24_40_clamped(val);
                self.scratch.buf_i64[acc_base + r] =
                    self.scratch.buf_i64[acc_base + r].wrapping_add(q);
            }
        }
        Self::write_i64_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[2],
            &self.scratch.buf_i64[..total_accum_elems],
        )
    }

    fn execute_sim_i8_2d_down_q24_40_add(
        &mut self,
        spec: &KernelLaunchSpec,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let h_dim = match args[3] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let i_dim = match args[4] {
            KernelArg::U32(v) if v >= 4 && v % 4 == 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let num_pairs = match args[5] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let m_width = match args[6] {
            KernelArg::U32(v) if (1..=MAX_BATCH_M as u32).contains(&v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let accum_stride_elems = match args[7] {
            KernelArg::U32(v) if (v as usize) >= h_dim => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let warps_per_block = (spec.block_dim[0] as usize) / 32;
        let active_rows = h_dim.min((spec.grid_dim[0] as usize).saturating_mul(warps_per_block));
        let w_bytes = h_dim * i_dim;
        let s_bytes = h_dim * 4;
        let ptr_count = num_pairs * 4;
        let total_accum_elems = (m_width - 1) * accum_stride_elems + h_dim;

        self.scratch.buf_u64.resize(ptr_count, 0);
        self.scratch.buf_u32.resize(num_pairs * 2, 0);
        {
            let tbl = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[0],
                ptr_count * 8,
            )?;
            for (chunk, dst) in tbl.chunks_exact(8).zip(self.scratch.buf_u64.iter_mut()) {
                *dst = u64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
            }
            let meta = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[1],
                num_pairs * 8,
            )?;
            for (chunk, dst) in meta.chunks_exact(4).zip(self.scratch.buf_u32.iter_mut()) {
                *dst = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        Self::read_i64_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[2],
            total_accum_elems,
            &mut self.scratch.buf_i64,
        )?;

        for p in 0..num_pairs {
            let weight = f32::from_bits(self.scratch.buf_u32[p * 2]);
            let token_m = self.scratch.buf_u32[p * 2 + 1] as usize;
            if token_m >= m_width {
                continue;
            }
            let base = p * 4;
            let down_w = Self::resolve_tagged_ptr_slice(
                &self.device_buffers,
                self.scratch.buf_u64[base],
                w_bytes,
            )?;
            let down_s = Self::resolve_tagged_ptr_slice(
                &self.device_buffers,
                self.scratch.buf_u64[base + 1],
                s_bytes,
            )?;
            let x_slice = Self::resolve_tagged_ptr_slice(
                &self.device_buffers,
                self.scratch.buf_u64[base + 2],
                i_dim,
            )?;
            let as_slice = Self::resolve_tagged_ptr_slice(
                &self.device_buffers,
                self.scratch.buf_u64[base + 3],
                4,
            )?;
            let act_scale = f32::from_le_bytes([as_slice[0], as_slice[1], as_slice[2], as_slice[3]]);
            let acc_base = token_m * accum_stride_elems;
            for r in 0..active_rows {
                let row_w = &down_w[r * i_dim..(r + 1) * i_dim];
                let mut acc: i32 = 0;
                for c in 0..i_dim {
                    acc = acc.wrapping_add(i32::from(row_w[c] as i8) * i32::from(x_slice[c] as i8));
                }
                let dsb = &down_s[r * 4..(r + 1) * 4];
                let d_scale = f32::from_le_bytes([dsb[0], dsb[1], dsb[2], dsb[3]]);
                let val = ((acc as f32) * (d_scale * act_scale)) * weight;
                let q = f32_to_q24_40_clamped(val);
                self.scratch.buf_i64[acc_base + r] =
                    self.scratch.buf_i64[acc_base + r].wrapping_add(q);
            }
        }
        Self::write_i64_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[2],
            &self.scratch.buf_i64[..total_accum_elems],
        )
    }

    fn execute_sim_q24_40_commit_hidden_f32(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let h_dim = match args[3] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let m_width = match args[4] {
            KernelArg::U32(v) if (1..=MAX_BATCH_M as u32).contains(&v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let hidden_stride_elems = match args[5] {
            KernelArg::U32(v) if (v as usize) >= h_dim => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let accum_stride_elems = match args[6] {
            KernelArg::U32(v) if (v as usize) >= h_dim => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let host_mask = match args[7] {
            KernelArg::U32(v) => v,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let total_hidden_elems = (m_width - 1) * hidden_stride_elems + h_dim;
        let total_accum_elems = (m_width - 1) * accum_stride_elems + h_dim;

        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            total_hidden_elems,
            &mut self.scratch.buf_a,
        )?;
        Self::read_i64_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            total_accum_elems,
            &mut self.scratch.buf_i64,
        )?;
        {
            let host_bytes = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[2],
                total_accum_elems * 8,
            )?;
            for m in 0..m_width {
                let use_host = ((host_mask >> m) & 1) != 0;
                let h_base = m * hidden_stride_elems;
                let a_base = m * accum_stride_elems;
                for r in 0..h_dim {
                    let mut acc = self.scratch.buf_i64[a_base + r];
                    self.scratch.buf_i64[a_base + r] = 0;
                    if use_host {
                        let off = (a_base + r) * 8;
                        let hc = i64::from_le_bytes([
                            host_bytes[off],
                            host_bytes[off + 1],
                            host_bytes[off + 2],
                            host_bytes[off + 3],
                            host_bytes[off + 4],
                            host_bytes[off + 5],
                            host_bytes[off + 6],
                            host_bytes[off + 7],
                        ]);
                        acc = acc.wrapping_add(hc);
                    }
                    self.scratch.buf_a[h_base + r] += q24_40_to_f32(acc);
                }
            }
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[0],
            &self.scratch.buf_a[..total_hidden_elems],
        )?;
        Self::write_i64_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[1],
            &self.scratch.buf_i64[..total_accum_elems],
        )
    }

    fn execute_sim_copy_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let len = match args[2] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let byte_len = len
            .checked_mul(4)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        {
            let src = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[1],
                byte_len,
            )?;
            self.scratch.buf_bytes.resize(byte_len, 0);
            self.scratch.buf_bytes[..byte_len].copy_from_slice(src);
        }
        match args[0] {
            KernelArg::LayerActOut { layer_idx } => {
                let act_bytes = self.config.layer_activation_bytes;
                if layer_idx >= self.config.num_layers {
                    return Err(CortexError::LayerOutOfRange {
                        layer_idx,
                        num_layers: self.config.num_layers,
                    });
                }
                if byte_len > act_bytes {
                    return Err(CortexError::OutputBufferTooSmall {
                        got: act_bytes,
                        min: byte_len,
                    });
                }
                let start = layer_idx * act_bytes;
                self.pinned_dtoh[start..start + byte_len]
                    .copy_from_slice(&self.scratch.buf_bytes[..byte_len]);
                Ok(())
            }
            KernelArg::DeviceBuffer {
                buffer_id,
                byte_offset,
            } => {
                let buf = Self::find_live_buffer_mut_in(&mut self.device_buffers, buffer_id)?;
                let end = byte_offset.checked_add(byte_len).ok_or(
                    CortexError::DeviceBufferOutOfBounds {
                        buffer_id,
                        offset: byte_offset,
                        len: byte_len,
                        capacity: buf.data.len(),
                    },
                )?;
                if byte_offset % 4 != 0 || end > buf.data.len() {
                    return Err(CortexError::DeviceBufferOutOfBounds {
                        buffer_id,
                        offset: byte_offset,
                        len: byte_len,
                        capacity: buf.data.len(),
                    });
                }
                buf.data[byte_offset..end].copy_from_slice(&self.scratch.buf_bytes[..byte_len]);
                Ok(())
            }
            _ => Err(CortexError::InvalidKernelLaunchConfig),
        }
    }

    fn execute_sim_geglu_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let len = match args[3] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            len,
            &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            len,
            &mut self.scratch.buf_b,
        )?;
        self.scratch.buf_out.resize(len, 0.0);
        for i in 0..len {
            self.scratch.buf_out[i] =
                gelu_tanh_f32(self.scratch.buf_a[i]) * self.scratch.buf_b[i];
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[2],
            &self.scratch.buf_out[..len],
        )
    }

    fn execute_sim_vis_gelu_tanh_inplace_f32(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let len = match args[1] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            len,
            &mut self.scratch.buf_a,
        )?;
        self.scratch.buf_out.resize(len, 0.0);
        for i in 0..len {
            self.scratch.buf_out[i] = vis_gelu_tanh_reference_f32(self.scratch.buf_a[i]);
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[0],
            &self.scratch.buf_out[..len],
        )
    }

    fn execute_sim_vis_gelu_erf_inplace_f32(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let len = match args[1] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            len,
            &mut self.scratch.buf_a,
        )?;
        self.scratch.buf_out.resize(len, 0.0);
        for i in 0..len {
            self.scratch.buf_out[i] = vis_gelu_erf_reference_f32(self.scratch.buf_a[i]);
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[0],
            &self.scratch.buf_out[..len],
        )
    }

    fn execute_sim_vis_bias_add_2d_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let num_rows = match args[2] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let cols = match args[3] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let total = num_rows
            .checked_mul(cols)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            total,
            &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            cols,
            &mut self.scratch.buf_b,
        )?;
        self.scratch.buf_out.resize(total, 0.0);
        for r in 0..num_rows {
            let row_off = r * cols;
            for c in 0..cols {
                self.scratch.buf_out[row_off + c] =
                    self.scratch.buf_a[row_off + c] + self.scratch.buf_b[c];
            }
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[0],
            &self.scratch.buf_out[..total],
        )
    }

    fn execute_sim_dense_ffn_gate_up_act_f32(
        &mut self,
        spec: &KernelLaunchSpec,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let i_dim = match args[7] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let h_dim = match args[8] {
            KernelArg::U32(v) if v >= 4 && v % 4 == 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let act_mode = match args[9] {
            KernelArg::U32(v) if v <= 1 => v,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let warps_per_block = (spec.block_dim[0] as usize) / 32;
        let active_rows = i_dim.min((spec.grid_dim[0] as usize).saturating_mul(warps_per_block));
        let w_bytes = i_dim * h_dim;
        let act_scale = {
            let sb = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[5],
                4,
            )?;
            f32::from_le_bytes([sb[0], sb[1], sb[2], sb[3]])
        };
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            i_dim,
            &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[3],
            i_dim,
            &mut self.scratch.buf_b,
        )?;
        let gw = Self::resolve_read_slice_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            w_bytes,
        )?;
        let uw = Self::resolve_read_slice_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[2],
            w_bytes,
        )?;
        let x = Self::resolve_read_slice_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[4],
            h_dim,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[6],
            i_dim,
            &mut self.scratch.buf_out,
        )?;
        for r in 0..active_rows {
            let base = r * h_dim;
            let mut acc_g = 0i32;
            let mut acc_u = 0i32;
            for c in 0..h_dim {
                let xv = i32::from(x[c] as i8);
                acc_g += i32::from(gw[base + c] as i8) * xv;
                acc_u += i32::from(uw[base + c] as i8) * xv;
            }
            let gv = (acc_g as f32) * (self.scratch.buf_a[r] * act_scale);
            let uv = (acc_u as f32) * (self.scratch.buf_b[r] * act_scale);
            self.scratch.buf_out[r] = if act_mode == DENSE_FFN_ACT_GEGLU {
                gelu_tanh_f32(gv) * uv
            } else {
                silu_f32(gv) * uv
            };
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[6],
            &self.scratch.buf_out[..i_dim],
        )
    }

    fn execute_sim_hc4_pre_mix_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let hc_count = match args[8] {
            KernelArg::U32(v) if v > 0 && v <= 8 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let hidden_dim = match args[9] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let lowrank = match args[10] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let eps = match args[11] {
            KernelArg::F32(v) if v.is_finite() && v > 0.0 => v,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let flags = match args[12] {
            KernelArg::U32(v) => v,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let zero_centered = (flags & NORM_FLAG_ZERO_CENTERED) != 0;
        let use_combine = (flags & HC4_FLAG_USE_COMBINE) != 0;
        let total_dim = hc_count * hidden_dim;

        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            total_dim,
            &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            total_dim,
            &mut self.scratch.buf_b,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[2],
            lowrank * total_dim,
            &mut self.scratch.buf_c,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[3],
            total_dim * lowrank,
            &mut self.scratch.buf_d,
        )?;
        let w_inj_opt = if use_combine {
            Self::read_f32_arg_into_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[4],
                hc_count * total_dim,
                &mut self.scratch.buf_e,
            )?;
            Some(&self.scratch.buf_e[..hc_count * total_dim])
        } else {
            None
        };

        let (x_mixed, alpha) = hc4_pre_mix_reference_f32(
            &self.scratch.buf_a[..total_dim],
            &self.scratch.buf_b[..total_dim],
            &self.scratch.buf_c[..lowrank * total_dim],
            &self.scratch.buf_d[..total_dim * lowrank],
            w_inj_opt,
            hc_count,
            hidden_dim,
            lowrank,
            eps,
            zero_centered,
        );
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[6],
            &x_mixed,
        )?;
        if use_combine {
            Self::write_f32_arg_parts(
                &self.config,
                &mut self.pinned_dtoh,
                &mut self.device_buffers,
                args[7],
                &alpha,
            )?;
        }
        Ok(())
    }

    fn execute_sim_hc4_post_inject_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let hc_count = match args[4] {
            KernelArg::U32(v) if v > 0 && v <= 8 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let hidden_dim = match args[5] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let total_dim = hc_count * hidden_dim;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            total_dim,
            &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            hidden_dim,
            &mut self.scratch.buf_b,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[2],
            hc_count,
            &mut self.scratch.buf_c,
        )?;
        let out = hc4_post_inject_reference_f32(
            &self.scratch.buf_a[..total_dim],
            &self.scratch.buf_b[..hidden_dim],
            &self.scratch.buf_c[..hc_count],
            hc_count,
            hidden_dim,
        );
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[3],
            &out,
        )
    }

    fn execute_sim_qsa_indexer_topk_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let seq_len = match args[5] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let n_heads = match args[6] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let head_dim = match args[7] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let compress = match args[8] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let budget = match args[9] {
            KernelArg::U32(v) if (v as usize) >= compress => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };

        let indices = if seq_len <= budget {
            (0..seq_len as u32).collect::<Vec<u32>>()
        } else {
            let num_blocks = seq_len / compress;
            Self::read_f32_arg_into_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[0],
                n_heads * head_dim,
                &mut self.scratch.buf_a,
            )?;
            Self::read_f32_arg_into_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[1],
                num_blocks * head_dim,
                &mut self.scratch.buf_b,
            )?;
            qsa_indexer_topk_reference_f32(
                &self.scratch.buf_a[..n_heads * head_dim],
                &self.scratch.buf_b[..num_blocks * head_dim],
                seq_len,
                n_heads,
                head_dim,
                compress,
                budget,
            )
        };
        let cnt = [indices.len() as u32];
        Self::write_u32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[3],
            &indices,
        )?;
        Self::write_u32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[4],
            &cnt,
        )
    }

    fn execute_sim_dp4a_lm_head_shortlist_argmax_f32(
        &mut self,
        spec: &KernelLaunchSpec,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let vocab_size = match args[7] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let shortlist_len = match args[8] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let cols = match args[9] {
            KernelArg::U32(v) if v >= 4 && v % 4 == 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let grid_blocks = spec.grid_dim[0] as usize;

        let act_scale = {
            let sb = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[3],
                4,
            )?;
            f32::from_le_bytes([sb[0], sb[1], sb[2], sb[3]])
        };
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            vocab_size,
            &mut self.scratch.buf_a,
        )?;
        {
            let sl_bytes = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[4],
                shortlist_len * 4,
            )?;
            self.scratch.buf_u32.resize(shortlist_len, 0);
            for (c, dst) in sl_bytes
                .chunks_exact(4)
                .zip(self.scratch.buf_u32.iter_mut())
            {
                *dst = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        let weights = Self::resolve_read_slice_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            vocab_size * cols,
        )?;
        let x = Self::resolve_read_slice_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[2],
            cols,
        )?;

        self.scratch.buf_out.resize(shortlist_len, f32::NEG_INFINITY);
        let mut partials = vec![0u32; grid_blocks * 4];
        let stride = grid_blocks * 8;

        for b in 0..grid_blocks {
            let mut cta_best_val = f32::NEG_INFINITY;
            let mut cta_best_tok = u32::MAX;
            let mut cta_best_pos = u32::MAX;
            let mut cta_valid = 0u32;

            for w in 0..8usize {
                let mut w_best_val = f32::NEG_INFINITY;
                let mut w_best_tok = u32::MAX;
                let mut w_best_pos = u32::MAX;
                let mut w_valid = 0u32;

                let mut s = b * 8 + w;
                while s < shortlist_len {
                    let tok_id = self.scratch.buf_u32[s];
                    if (tok_id as usize) >= vocab_size {
                        self.scratch.buf_out[s] = f32::NEG_INFINITY;
                    } else {
                        let base = (tok_id as usize) * cols;
                        let mut acc = 0i32;
                        for c in 0..cols {
                            acc += i32::from(weights[base + c] as i8) * i32::from(x[c] as i8);
                        }
                        let logit = (acc as f32) * (self.scratch.buf_a[tok_id as usize] * act_scale);
                        self.scratch.buf_out[s] = logit;
                        if logit.is_finite() {
                            w_valid = w_valid.saturating_add(1);
                            let better = logit > w_best_val
                                || (logit == w_best_val && tok_id < w_best_tok);
                            if better {
                                w_best_val = logit;
                                w_best_tok = tok_id;
                                w_best_pos = s as u32;
                            }
                        }
                    }
                    s += stride;
                }

                cta_valid = cta_valid.saturating_add(w_valid);
                let better = w_best_val > cta_best_val
                    || (w_best_val == cta_best_val && w_best_tok < cta_best_tok);
                if better {
                    cta_best_val = w_best_val;
                    cta_best_tok = w_best_tok;
                    cta_best_pos = w_best_pos;
                }
            }

            partials[b * 4] = cta_best_tok;
            partials[b * 4 + 1] = cta_best_val.to_bits();
            partials[b * 4 + 2] = cta_best_pos;
            partials[b * 4 + 3] = cta_valid;
        }

        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[5],
            &self.scratch.buf_out[..shortlist_len],
        )?;
        Self::write_u32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[6],
            &partials,
        )
    }

    fn execute_sim_mtp_combine_hidden_embed_f32(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let hc_count = match args[8] {
            KernelArg::U32(v) if v > 0 && v <= 8 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let hidden_dim = match args[9] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let eps = match args[10] {
            KernelArg::F32(v) if v.is_finite() && v > 0.0 => v,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let flags = match args[11] {
            KernelArg::U32(v) => v,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let zero_centered = (flags & NORM_FLAG_ZERO_CENTERED) != 0;
        let total_dim = hc_count * hidden_dim;

        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            hidden_dim,
            &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            total_dim,
            &mut self.scratch.buf_b,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[2],
            hidden_dim,
            &mut self.scratch.buf_c,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[3],
            total_dim,
            &mut self.scratch.buf_d,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[4],
            hidden_dim * hidden_dim,
            &mut self.scratch.buf_e,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[5],
            hidden_dim * hidden_dim,
            &mut self.scratch.buf_f,
        )?;

        let out = mtp_combine_hidden_embed_reference_f32(
            &self.scratch.buf_a[..hidden_dim],
            &self.scratch.buf_b[..total_dim],
            &self.scratch.buf_c[..hidden_dim],
            &self.scratch.buf_d[..total_dim],
            &self.scratch.buf_e[..hidden_dim * hidden_dim],
            &self.scratch.buf_f[..hidden_dim * hidden_dim],
            hc_count,
            hidden_dim,
            eps,
            zero_centered,
        );
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[7],
            &out,
        )
    }

    fn execute_sim_hc4_grouped_rmsnorm_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let m_w = match args[3] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let hc_c = match args[4] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let h_dim = match args[5] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let eps = match args[6] { KernelArg::F32(v) => v, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let zc = match args[7] { KernelArg::U32(v) => v != 0, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let total = m_w * hc_c * h_dim;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], total, &mut self.scratch.buf_a)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[1], hc_c * h_dim, &mut self.scratch.buf_b)?;
        self.scratch.buf_out.resize(total, 0.0);
        for blk in 0..(m_w * hc_c) {
            let c = blk % hc_c;
            let x_row = &self.scratch.buf_a[blk * h_dim..(blk + 1) * h_dim];
            let w_row = &self.scratch.buf_b[c * h_dim..(c + 1) * h_dim];
            let mut sq = 0.0f32;
            for &v in x_row { sq += v * v; }
            let inv = 1.0f32 / (sq / (h_dim as f32) + eps).sqrt();
            let dst = &mut self.scratch.buf_out[blk * h_dim..(blk + 1) * h_dim];
            for i in 0..h_dim {
                let sc = if zc { 1.0 + w_row[i] } else { w_row[i] };
                dst[i] = x_row[i] * inv * sc;
            }
        }
        Self::write_f32_arg_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[2], &self.scratch.buf_out[..total])
    }

    fn execute_sim_hc4_replicate_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let m_w = match args[2] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let hc_c = match args[3] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let h_dim = match args[4] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], m_w * h_dim, &mut self.scratch.buf_a)?;
        let total = m_w * hc_c * h_dim;
        self.scratch.buf_out.resize(total, 0.0);
        for m in 0..m_w {
            let src = &self.scratch.buf_a[m * h_dim..(m + 1) * h_dim];
            for c in 0..hc_c {
                let off = (m * hc_c + c) * h_dim;
                self.scratch.buf_out[off..off + h_dim].copy_from_slice(src);
            }
        }
        Self::write_f32_arg_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[1], &self.scratch.buf_out[..total])
    }

    fn execute_sim_hc4_scale_silu_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let len = match args[1] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let scale = match args[2] { KernelArg::F32(v) => v, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], len, &mut self.scratch.buf_a)?;
        for v in &mut self.scratch.buf_a[..len] {
            *v = silu_f32(*v * scale);
        }
        Self::write_f32_arg_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[0], &self.scratch.buf_a[..len])
    }

    fn execute_sim_hc4_gate_reduce_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let m_w = match args[3] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let hc_c = match args[4] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let h_dim = match args[5] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let hc_tot = m_w * hc_c * h_dim;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], hc_tot, &mut self.scratch.buf_a)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[1], hc_tot, &mut self.scratch.buf_b)?;
        let out_tot = m_w * h_dim;
        self.scratch.buf_out.resize(out_tot, 0.0);
        let inv_c = 1.0f32 / (hc_c as f32);
        for m in 0..m_w {
            for i in 0..h_dim {
                let mut acc = 0.0f32;
                for c in 0..hc_c {
                    let pos = (m * hc_c + c) * h_dim + i;
                    acc += sigmoid_f32(self.scratch.buf_a[pos]) * self.scratch.buf_b[pos];
                }
                self.scratch.buf_out[m * h_dim + i] = acc * inv_c;
            }
        }
        Self::write_f32_arg_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[2], &self.scratch.buf_out[..out_tot])
    }

    fn execute_sim_hc4_post_inject_batch_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let m_w = match args[3] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let hc_c = match args[4] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let h_dim = match args[5] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let hc_tot = m_w * hc_c * h_dim;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], hc_tot, &mut self.scratch.buf_a)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[1], m_w * h_dim, &mut self.scratch.buf_b)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[2], m_w * hc_c, &mut self.scratch.buf_c)?;
        let inv_c = 1.0f32 / (hc_c as f32);
        for m in 0..m_w {
            for c in 0..hc_c {
                let alpha = 2.0 * sigmoid_f32(self.scratch.buf_c[m * hc_c + c] * inv_c);
                let base = (m * hc_c + c) * h_dim;
                let y_base = m * h_dim;
                for i in 0..h_dim {
                    self.scratch.buf_a[base + i] += alpha * self.scratch.buf_b[y_base + i];
                }
            }
        }
        Self::write_f32_arg_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[0], &self.scratch.buf_a[..hc_tot])
    }

    fn execute_sim_ple_gate_vflat_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let m_w = match args[4] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let hc_c = match args[5] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let h_dim = match args[6] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let hc_tot = m_w * hc_c * h_dim;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], hc_tot, &mut self.scratch.buf_a)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[1], hc_tot, &mut self.scratch.buf_b)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[2], m_w * h_dim, &mut self.scratch.buf_c)?;
        self.scratch.buf_out.resize(hc_tot, 0.0);
        let inv_sqrt_h = 1.0f32 / (h_dim as f32).sqrt();
        for m in 0..m_w {
            let v_row = &self.scratch.buf_c[m * h_dim..(m + 1) * h_dim];
            for c in 0..hc_c {
                let off = (m * hc_c + c) * h_dim;
                let mut dot = 0.0f32;
                for i in 0..h_dim {
                    dot += self.scratch.buf_a[off + i] * self.scratch.buf_b[off + i];
                }
                let g = dot * inv_sqrt_h;
                let g_hat = if g == 0.0 {
                    0.0
                } else {
                    g.signum() * g.abs().max(1e-6).sqrt()
                };
                let gate = sigmoid_f32(g_hat);
                for i in 0..h_dim {
                    self.scratch.buf_out[off + i] = gate * v_row[i];
                }
            }
        }
        Self::write_f32_arg_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[3], &self.scratch.buf_out[..hc_tot])
    }

    fn execute_sim_ple_dilated_conv_add_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let ch = match args[5] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], ch, &mut self.scratch.buf_a)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[1], ch, &mut self.scratch.buf_b)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[2], ch, &mut self.scratch.buf_c)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[3], ch * 4, &mut self.scratch.buf_d)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[4], 9 * ch, &mut self.scratch.buf_e)?;
        for c in 0..ch {
            let s0 = self.scratch.buf_e[c];
            let s3 = self.scratch.buf_e[3 * ch + c];
            let s6 = self.scratch.buf_e[6 * ch + c];
            let vt = self.scratch.buf_c[c];
            let w0 = self.scratch.buf_d[c * 4];
            let w1 = self.scratch.buf_d[c * 4 + 1];
            let w2 = self.scratch.buf_d[c * 4 + 2];
            let w3 = self.scratch.buf_d[c * 4 + 3];
            let sum = w0 * s0 + w1 * s3 + w2 * s6 + w3 * vt;
            for k in 0..8 {
                self.scratch.buf_e[k * ch + c] = self.scratch.buf_e[(k + 1) * ch + c];
            }
            self.scratch.buf_e[8 * ch + c] = vt;
            self.scratch.buf_a[c] += self.scratch.buf_b[c] + silu_f32(sum);
        }
        Self::write_f32_arg_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[4], &self.scratch.buf_e[..9 * ch])?;
        Self::write_f32_arg_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[0], &self.scratch.buf_a[..ch])
    }

    fn execute_sim_zero_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let len = match args[1] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        self.scratch.buf_out.resize(len, 0.0);
        self.scratch.buf_out[..len].fill(0.0);
        Self::write_f32_arg_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[0], &self.scratch.buf_out[..len])
    }

    fn execute_sim_gemm_f32_m4(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let rows = match args[3] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let cols = match args[4] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let m_width = match args[5] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let x_stride = match args[6] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let out_stride = match args[7] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        if rows == 0 || cols == 0 || m_width == 0 || m_width > 4 {
            return Ok(());
        }
        let w_len = rows * cols;
        let x_len = (m_width - 1) * x_stride + cols;
        let o_len = (m_width - 1) * out_stride + rows;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            w_len,
            &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            x_len,
            &mut self.scratch.buf_b,
        )?;
        self.scratch.buf_out.resize(o_len, 0.0);
        self.scratch.buf_out[..o_len].fill(0.0);
        for m in 0..m_width {
            let x_row = &self.scratch.buf_b[m * x_stride..m * x_stride + cols];
            for r in 0..rows {
                let w_row = &self.scratch.buf_a[r * cols..(r + 1) * cols];
                let mut acc = 0.0f32;
                for c in 0..cols {
                    acc = w_row[c].mul_add(x_row[c], acc);
                }
                self.scratch.buf_out[m * out_stride + r] = acc;
            }
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[2],
            &self.scratch.buf_out[..o_len],
        )
    }

    fn execute_sim_quantize_q8_1_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let cols = match args[2] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let m_width = match args[3] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let in_stride = match args[4] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let out_stride = match args[5] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let num_blocks = cols / 256;
        let in_len = (m_width - 1) * in_stride + cols;
        let out_bytes = (m_width - 1) * out_stride + num_blocks * Q8_1_BLOCK_BYTES;
        Self::read_f32_arg_into_parts(
            &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers,
            args[0], in_len, &mut self.scratch.buf_a,
        )?;
        self.scratch.buf_bytes.resize(out_bytes, 0);
        self.scratch.buf_bytes[..out_bytes].fill(0);
        for m in 0..m_width {
            let src_row = &self.scratch.buf_a[m * in_stride..m * in_stride + cols];
            let dst_base = m * out_stride;
            for b in 0..num_blocks {
                quantize_f32_block_to_q8_1(
                    &src_row[b * 256..(b + 1) * 256],
                    &mut self.scratch.buf_bytes[dst_base + b * Q8_1_BLOCK_BYTES..dst_base + (b + 1) * Q8_1_BLOCK_BYTES],
                )?;
            }
        }
        let dst = Self::resolve_write_slice_parts(
            &self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[1], out_bytes,
        )?;
        dst.copy_from_slice(&self.scratch.buf_bytes[..out_bytes]);
        Ok(())
    }

    fn execute_sim_q4_gemv_q24_40_f32(
        &mut self,
        quant: WeightQuantKind,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let rows = match args[3] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let cols = match args[4] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let m_width = match args[5] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let x_stride = match args[6] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let out_stride = match args[7] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let sb_bytes = quant.superblock_bytes().ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let num_blocks = cols / 256;
        let row_bytes = num_blocks * sb_bytes;
        let w_bytes = rows * row_bytes;
        let x_bytes = (m_width - 1) * x_stride + num_blocks * Q8_1_BLOCK_BYTES;
        let out_len = (m_width - 1) * out_stride + rows;

        let w_copy = Self::resolve_read_slice_parts(
            &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], w_bytes,
        )?.to_vec();
        let x_copy = Self::resolve_read_slice_parts(
            &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[1], x_bytes,
        )?.to_vec();

        self.scratch.buf_out.resize(out_len, 0.0);
        for m in 0..m_width {
            let x_row = &x_copy[m * x_stride..m * x_stride + num_blocks * Q8_1_BLOCK_BYTES];
            for r in 0..rows {
                let w_row = &w_copy[r * row_bytes..(r + 1) * row_bytes];
                let q24 = q4_row_dot_q24_40_exact(quant, w_row, x_row, num_blocks);
                self.scratch.buf_out[m * out_stride + r] = q24_40_to_f32(q24);
            }
        }
        Self::write_f32_arg_parts(
            &self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[2], &self.scratch.buf_out[..out_len],
        )
    }

    fn execute_sim_dp4a_shortlist_gemm_m4_dscale(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let vocab_size = match args[6] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let shortlist_len = match args[7] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let cols = match args[8] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let m_width = match args[9] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let act_stride = match args[10] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let out_stride = match args[11] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };

        let act_bytes = (m_width - 1) * act_stride + cols;
        let out_len = (m_width - 1) * out_stride + shortlist_len;

        Self::read_f32_arg_into_parts(
            &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[1], vocab_size, &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[3], m_width, &mut self.scratch.buf_b,
        )?;
        {
            let sl_bytes = Self::resolve_read_slice_parts(
                &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[4], shortlist_len * 4,
            )?;
            self.scratch.buf_u32.resize(shortlist_len, 0);
            for (c, dst) in sl_bytes.chunks_exact(4).zip(self.scratch.buf_u32.iter_mut()) {
                *dst = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        let weights = Self::resolve_read_slice_parts(
            &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], vocab_size * cols,
        )?;
        let acts = Self::resolve_read_slice_parts(
            &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[2], act_bytes,
        )?;

        self.scratch.buf_out.resize(out_len, f32::NEG_INFINITY);
        for s in 0..shortlist_len {
            let row_id = self.scratch.buf_u32[s] as usize;
            if row_id >= vocab_size {
                for m in 0..m_width {
                    self.scratch.buf_out[m * out_stride + s] = f32::NEG_INFINITY;
                }
                continue;
            }
            let w_row = &weights[row_id * cols..(row_id + 1) * cols];
            let r_scale = self.scratch.buf_a[row_id];
            for m in 0..m_width {
                let x_row = &acts[m * act_stride..m * act_stride + cols];
                let mut dot = 0i32;
                for c in 0..cols {
                    dot = dot.wrapping_add(i32::from(w_row[c] as i8) * i32::from(x_row[c] as i8));
                }
                let comb_scale = r_scale * self.scratch.buf_b[m];
                self.scratch.buf_out[m * out_stride + s] = (dot as f32) * comb_scale;
            }
        }
        Self::write_f32_arg_parts(
            &self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[5], &self.scratch.buf_out[..out_len],
        )
    }

    fn execute_sim_q4_shortlist_gemm_q24_40_f32(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let vocab_size = match args[4] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let shortlist_len = match args[5] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let cols = match args[6] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let m_width = match args[7] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let x_stride = match args[8] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let out_stride = match args[9] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let quant = match args[10] {
            KernelArg::U32(1) => WeightQuantKind::Iq4Xs,
            KernelArg::U32(2) => WeightQuantKind::Q4K,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let sb_bytes = quant.superblock_bytes().ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let num_blocks = cols / 256;
        let row_bytes = num_blocks * sb_bytes;
        let w_bytes = vocab_size * row_bytes;
        let x_bytes = (m_width - 1) * x_stride + num_blocks * Q8_1_BLOCK_BYTES;
        let out_len = (m_width - 1) * out_stride + shortlist_len;

        let w_copy = Self::resolve_read_slice_parts(
            &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], w_bytes,
        )?.to_vec();
        let x_copy = Self::resolve_read_slice_parts(
            &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[1], x_bytes,
        )?.to_vec();
        {
            let sl_bytes = Self::resolve_read_slice_parts(
                &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[2], shortlist_len * 4,
            )?;
            self.scratch.buf_u32.resize(shortlist_len, 0);
            for (c, dst) in sl_bytes.chunks_exact(4).zip(self.scratch.buf_u32.iter_mut()) {
                *dst = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }

        self.scratch.buf_out.resize(out_len, f32::NEG_INFINITY);
        for s in 0..shortlist_len {
            let row_id = self.scratch.buf_u32[s] as usize;
            if row_id >= vocab_size {
                for m in 0..m_width {
                    self.scratch.buf_out[m * out_stride + s] = f32::NEG_INFINITY;
                }
                continue;
            }
            let w_row = &w_copy[row_id * row_bytes..(row_id + 1) * row_bytes];
            for m in 0..m_width {
                let x_row = &x_copy[m * x_stride..m * x_stride + num_blocks * Q8_1_BLOCK_BYTES];
                let q24 = q4_row_dot_q24_40_exact(quant, w_row, x_row, num_blocks);
                self.scratch.buf_out[m * out_stride + s] = q24_40_to_f32(q24);
            }
        }
        Self::write_f32_arg_parts(
            &self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[3], &self.scratch.buf_out[..out_len],
        )
    }

    fn execute_sim_q4_2d_gate_up_swiglu_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let inter_dim = match args[5] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let hidden_dim = match args[6] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let num_pairs = match args[7] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let x_stride = match args[8] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let quant = match args[9] {
            KernelArg::U32(1) => WeightQuantKind::Iq4Xs,
            KernelArg::U32(2) => WeightQuantKind::Q4K,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let out_stride = match args[10] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let sb_bytes = quant.superblock_bytes().ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let num_blocks = hidden_dim / 256;
        let row_bytes = num_blocks * sb_bytes;
        let mat_bytes = inter_dim * row_bytes;
        let x_row_bytes = num_blocks * Q8_1_BLOCK_BYTES;

        let read_u64s = |arg: KernelArg, n: usize, sim: &SimHotCortex| -> Result<Vec<u64>, CortexError> {
            let s = Self::resolve_read_slice_parts(
                &sim.config, &sim.pinned_htod, &sim.pinned_dtoh, &sim.device_buffers, arg, n * 8,
            )?;
            Ok(s.chunks_exact(8).map(|c| u64::from_le_bytes([c[0],c[1],c[2],c[3],c[4],c[5],c[6],c[7]])).collect())
        };
        let gate_ptrs = read_u64s(args[0], num_pairs, self)?;
        let up_ptrs = read_u64s(args[1], num_pairs, self)?;
        let tok_raw = Self::resolve_read_slice_parts(
            &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[3], num_pairs * 4,
        )?;
        let tok_ms: Vec<usize> = tok_raw.chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize)
            .collect();
        let max_m = tok_ms.iter().copied().max().unwrap_or(0);
        let x_total_bytes = max_m * x_stride + x_row_bytes;
        let x_all = Self::resolve_read_slice_parts(
            &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[2], x_total_bytes,
        )?.to_vec();

        let out_len = (num_pairs - 1) * out_stride + inter_dim;
        self.scratch.buf_out.resize(out_len, 0.0);
        for p in 0..num_pairs {
            let gate_w = Self::resolve_tagged_ptr_slice(&self.device_buffers, gate_ptrs[p], mat_bytes)?;
            let up_w = Self::resolve_tagged_ptr_slice(&self.device_buffers, up_ptrs[p], mat_bytes)?;
            let m = tok_ms[p];
            let x_row = &x_all[m * x_stride..m * x_stride + x_row_bytes];
            for r in 0..inter_dim {
                let g_val = q24_40_to_f32(q4_row_dot_q24_40_exact(
                    quant, &gate_w[r * row_bytes..(r + 1) * row_bytes], x_row, num_blocks,
                ));
                let u_val = q24_40_to_f32(q4_row_dot_q24_40_exact(
                    quant, &up_w[r * row_bytes..(r + 1) * row_bytes], x_row, num_blocks,
                ));
                self.scratch.buf_out[p * out_stride + r] = vq165_swiglu_elem_f32(g_val, u_val);
            }
        }
        Self::write_f32_arg_parts(
            &self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[4], &self.scratch.buf_out[..out_len],
        )
    }

    fn execute_sim_q4_2d_down_q24_40_add(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let hidden_dim = match args[5] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let inter_dim = match args[6] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let num_pairs = match args[7] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let act_stride = match args[8] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let quant = match args[9] {
            KernelArg::U32(1) => WeightQuantKind::Iq4Xs,
            KernelArg::U32(2) => WeightQuantKind::Q4K,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let acc_stride = match args[10] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let sb_bytes = quant.superblock_bytes().ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let num_blocks = inter_dim / 256;
        let row_bytes = num_blocks * sb_bytes;
        let mat_bytes = hidden_dim * row_bytes;
        let a_row_bytes = num_blocks * Q8_1_BLOCK_BYTES;

        let down_raw = Self::resolve_read_slice_parts(
            &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], num_pairs * 8,
        )?;
        let down_ptrs: Vec<u64> = down_raw.chunks_exact(8)
            .map(|c| u64::from_le_bytes([c[0],c[1],c[2],c[3],c[4],c[5],c[6],c[7]]))
            .collect();
        let a_total_bytes = (num_pairs - 1) * act_stride + a_row_bytes;
        let act_all = Self::resolve_read_slice_parts(
            &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[1], a_total_bytes,
        )?.to_vec();
        let tok_raw = Self::resolve_read_slice_parts(
            &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[2], num_pairs * 4,
        )?;
        let tok_ms: Vec<usize> = tok_raw.chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0],c[1],c[2],c[3]]) as usize)
            .collect();
        let rw_raw = Self::resolve_read_slice_parts(
            &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[3], num_pairs * 4,
        )?;
        let router_ws: Vec<f32> = rw_raw.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0],c[1],c[2],c[3]]))
            .collect();

        let max_m = tok_ms.iter().copied().max().unwrap_or(0);
        let acc_elems = max_m * acc_stride + hidden_dim;
        self.scratch.buf_i64.resize(acc_elems, 0);
        {
            let acc_raw = Self::resolve_read_slice_parts(
                &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[4], acc_elems * 8,
            )?;
            for (c, dst) in acc_raw.chunks_exact(8).zip(self.scratch.buf_i64[..acc_elems].iter_mut()) {
                *dst = i64::from_le_bytes([c[0],c[1],c[2],c[3],c[4],c[5],c[6],c[7]]);
            }
        }

        for p in 0..num_pairs {
            let down_w = Self::resolve_tagged_ptr_slice(&self.device_buffers, down_ptrs[p], mat_bytes)?;
            let a_row = &act_all[p * act_stride..p * act_stride + a_row_bytes];
            let m = tok_ms[p];
            let rw = router_ws[p];
            for r in 0..hidden_dim {
                let y = q24_40_to_f32(q4_row_dot_q24_40_exact(
                    quant, &down_w[r * row_bytes..(r + 1) * row_bytes], a_row, num_blocks,
                ));
                let q_term = f32_to_q24_40_clamped(y * rw);
                let idx = m * acc_stride + r;
                self.scratch.buf_i64[idx] = self.scratch.buf_i64[idx].wrapping_add(q_term);
            }
        }
        let acc_dst = Self::resolve_write_slice_parts(
            &self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[4], acc_elems * 8,
        )?;
        for (&v, chunk) in self.scratch.buf_i64[..acc_elems].iter().zip(acc_dst.chunks_exact_mut(8)) {
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        Ok(())
    }

    fn execute_sim_rmsnorm_zero_centered_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let num_heads = match args[3] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let head_dim = match args[4] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let eps = match args[5] { KernelArg::F32(v) => v, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let total = num_heads * head_dim;
        Self::read_f32_arg_into_parts(
            &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], total, &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[1], head_dim, &mut self.scratch.buf_b,
        )?;
        self.scratch.buf_out.resize(total, 0.0);
        for h in 0..num_heads {
            let base = h * head_dim;
            let mut sq = 0.0f32;
            for i in 0..head_dim {
                let x = self.scratch.buf_a[base + i];
                sq = x.mul_add(x, sq);
            }
            let rrms = 1.0f32 / (sq / (head_dim as f32) + eps).sqrt();
            for i in 0..head_dim {
                self.scratch.buf_out[base + i] =
                    self.scratch.buf_a[base + i] * rrms * (1.0f32 + self.scratch.buf_b[i]);
            }
        }
        Self::write_f32_arg_parts(
            &self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[2], &self.scratch.buf_out[..total],
        )
    }

    fn execute_sim_f32_to_f16_pack(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let n = match args[2] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        Self::read_f32_arg_into_parts(
            &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], n, &mut self.scratch.buf_a,
        )?;
        self.scratch.buf_bytes.resize(n * 2, 0);
        for i in 0..n {
            let bits = f64_to_f16_clamped_bits(f64::from(self.scratch.buf_a[i]));
            self.scratch.buf_bytes[i * 2..i * 2 + 2].copy_from_slice(&bits.to_le_bytes());
        }
        let dst = Self::resolve_write_slice_parts(
            &self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[1], n * 2,
        )?;
        dst.copy_from_slice(&self.scratch.buf_bytes[..n * 2]);
        Ok(())
    }

    fn execute_sim_gqa_attn_step_f16_kv_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let seq_len = match args[6] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let num_heads = match args[7] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let num_kv_heads = match args[8] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let head_dim = match args[9] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let kv_dim = match args[10] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let q_len = num_heads * head_dim;
        let kv_elems = seq_len * kv_dim;
        Self::read_f32_arg_into_parts(
            &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], q_len, &mut self.scratch.buf_a,
        )?;
        let has_q_gate = !matches!(args[1], KernelArg::U64(0));
        if has_q_gate {
            Self::read_f32_arg_into_parts(
                &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[1], q_len, &mut self.scratch.buf_b,
            )?;
        }
        let k_raw = Self::resolve_read_slice_parts(
            &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[2], kv_elems * 2,
        )?;
        self.scratch.buf_c.resize(kv_elems, 0.0);
        for (c, dst) in k_raw.chunks_exact(2).zip(self.scratch.buf_c[..kv_elems].iter_mut()) {
            *dst = f16_le_to_f32([c[0], c[1]]);
        }
        let v_raw = Self::resolve_read_slice_parts(
            &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[3], kv_elems * 2,
        )?;
        self.scratch.buf_d.resize(kv_elems, 0.0);
        for (c, dst) in v_raw.chunks_exact(2).zip(self.scratch.buf_d[..kv_elems].iter_mut()) {
            *dst = f16_le_to_f32([c[0], c[1]]);
        }
        self.scratch.buf_out.resize(q_len, 0.0);
        self.scratch.scores.resize(seq_len, 0.0);
        let q_gate_opt = if has_q_gate {
            Some(&self.scratch.buf_b[..q_len])
        } else {
            None
        };
        gqa_attention_step_f32_with_scratch(
            &self.scratch.buf_a[..q_len],
            q_gate_opt,
            &self.scratch.buf_c[..kv_elems],
            &self.scratch.buf_d[..kv_elems],
            seq_len,
            num_heads,
            num_kv_heads,
            head_dim,
            kv_dim,
            &mut self.scratch.buf_out[..q_len],
            &mut self.scratch.scores[..seq_len],
        );
        Self::write_f32_arg_parts(
            &self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[4], &self.scratch.buf_out[..q_len],
        )
    }

    fn execute_sim_deltanet_chunk_m4_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let nk = match args[8] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let nv = match args[9] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let hd = match args[10] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let m_width = match args[11] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let qkv_stride = match args[12] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let out_stride = match args[13] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let qkv_dim = (2 * nk + nv) * hd;
        let v_dim = nv * hd;
        let state_len = nv * hd * hd;

        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], (m_width - 1) * qkv_stride + qkv_dim, &mut self.scratch.buf_a)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[1], m_width * nv, &mut self.scratch.buf_b)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[2], m_width * nv, &mut self.scratch.buf_c)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[3], nv, &mut self.scratch.buf_d)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[4], nv, &mut self.scratch.buf_e)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[5], state_len, &mut self.scratch.buf_f)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[6], state_len, &mut self.scratch.buf_g)?;

        let out_len = (m_width - 1) * out_stride + v_dim;
        self.scratch.buf_out.resize(out_len, 0.0);
        let v_per_k = nv / nk;
        let inv_sqrt_d = 1.0f32 / (hd as f32).sqrt();

        for m in 0..m_width {
            let qkv_m = &self.scratch.buf_a[m * qkv_stride..m * qkv_stride + qkv_dim];
            for hv in 0..nv {
                let hk = hv / v_per_k;
                let q_raw = &qkv_m[hk * hd..(hk + 1) * hd];
                let k_raw = &qkv_m[(nk + hk) * hd..(nk + hk + 1) * hd];
                let v_raw = &qkv_m[(2 * nk + hv) * hd..(2 * nk + hv + 1) * hd];
                let q_sq: f32 = q_raw.iter().map(|&x| x * x).sum();
                let k_sq: f32 = k_raw.iter().map(|&x| x * x).sum();
                let q_inv = inv_sqrt_d / (q_sq + 1e-6f32).sqrt();
                let k_inv = 1.0f32 / (k_sq + 1e-6f32).sqrt();
                let beta = sigmoid_f32(self.scratch.buf_b[m * nv + hv]);
                let x_a = self.scratch.buf_c[m * nv + hv] + self.scratch.buf_e[hv];
                let sp = if x_a > 20.0 { x_a } else { (1.0f32 + x_a.exp()).ln() };
                let g_decay = (-self.scratch.buf_d[hv].exp() * sp).exp();

                let s_off = hv * hd * hd;
                let mut cur_s = vec![0.0f32; hd * hd];
                if m <= 1 {
                    cur_s.copy_from_slice(&self.scratch.buf_f[s_off..s_off + hd * hd]);
                } else {
                    cur_s.copy_from_slice(&self.scratch.buf_g[s_off..s_off + hd * hd]);
                }
                for dv in 0..hd {
                    let mut kv_mem = 0.0f32;
                    for dk in 0..hd {
                        let s_dec = cur_s[dk * hd + dv] * g_decay;
                        kv_mem = s_dec.mul_add(k_raw[dk] * k_inv, kv_mem);
                    }
                    let delta = (v_raw[dv] - kv_mem) * beta;
                    let mut o_val = 0.0f32;
                    for dk in 0..hd {
                        let s_new = (cur_s[dk * hd + dv] * g_decay) + (k_raw[dk] * k_inv) * delta;
                        cur_s[dk * hd + dv] = s_new;
                        o_val = s_new.mul_add(q_raw[dk] * q_inv, o_val);
                    }
                    self.scratch.buf_out[m * out_stride + hv * hd + dv] = o_val;
                }
                if m == 0 {
                    self.scratch.buf_f[s_off..s_off + hd * hd].copy_from_slice(&cur_s);
                } else {
                    self.scratch.buf_g[s_off..s_off + hd * hd].copy_from_slice(&cur_s);
                }
            }
        }
        Self::write_f32_arg_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[5], &self.scratch.buf_f[..state_len])?;
        Self::write_f32_arg_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[6], &self.scratch.buf_g[..state_len])?;
        Self::write_f32_arg_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[7], &self.scratch.buf_out[..out_len])
    }

    fn execute_sim_deltanet_rmsnorm_gated_batch_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let nv = match args[3] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let hd = match args[4] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let m_width = match args[5] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let io_stride = match args[6] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let z_stride = match args[7] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let eps = match args[8] { KernelArg::F32(v) => v, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let use_sigmoid = matches!(args[9], KernelArg::U32(1));
        let v_dim = nv * hd;
        let io_len = (m_width - 1) * io_stride + v_dim;
        let z_len = (m_width - 1) * z_stride + v_dim;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], io_len, &mut self.scratch.buf_a)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[1], z_len, &mut self.scratch.buf_b)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[2], hd, &mut self.scratch.buf_c)?;
        for m in 0..m_width {
            for hv in 0..nv {
                let io_base = m * io_stride + hv * hd;
                let z_base = m * z_stride + hv * hd;
                let mut sq = 0.0f32;
                for i in 0..hd {
                    let v = self.scratch.buf_a[io_base + i];
                    sq = v.mul_add(v, sq);
                }
                let rrms = 1.0f32 / (sq / (hd as f32) + eps).sqrt();
                for i in 0..hd {
                    let z = self.scratch.buf_b[z_base + i];
                    let gate = if use_sigmoid { sigmoid_f32(z) } else { silu_f32(z) };
                    self.scratch.buf_a[io_base + i] = self.scratch.buf_a[io_base + i] * rrms * self.scratch.buf_c[i] * gate;
                }
            }
        }
        Self::write_f32_arg_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[0], &self.scratch.buf_a[..io_len])
    }

    fn execute_sim_lm_head_lora_a_batch_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let h_dim = match args[3] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let rank = match args[4] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let m_width = match args[5] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let h_stride = match args[6] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let scale = match args[7] { KernelArg::F32(v) => v, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let h_len = (m_width - 1) * h_stride + h_dim;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], h_len, &mut self.scratch.buf_a)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[1], rank * h_dim, &mut self.scratch.buf_b)?;
        self.scratch.buf_out.resize(m_width * rank, 0.0);
        for m in 0..m_width {
            let h_row = &self.scratch.buf_a[m * h_stride..m * h_stride + h_dim];
            for k in 0..rank {
                let a_row = &self.scratch.buf_b[k * h_dim..(k + 1) * h_dim];
                let mut acc = 0.0f32;
                for j in 0..h_dim {
                    acc = h_row[j].mul_add(a_row[j], acc);
                }
                self.scratch.buf_out[m * rank + k] = acc * scale;
            }
        }
        Self::write_f32_arg_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[2], &self.scratch.buf_out[..m_width * rank])
    }

    fn execute_sim_lm_head_lora_b_add_batch_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let vocab_size = match args[3] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let rank = match args[4] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let m_width = match args[5] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let logits_stride = match args[6] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let b_is_bf16 = matches!(args[7], KernelArg::U32(1));
        let b_bytes = vocab_size * rank * if b_is_bf16 { 2 } else { 4 };
        let l_len = (m_width - 1) * logits_stride + vocab_size;

        let b_raw = Self::resolve_read_slice_parts(
            &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], b_bytes,
        )?.to_vec();
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[1], m_width * rank, &mut self.scratch.buf_a)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[2], l_len, &mut self.scratch.buf_out)?;

        for m in 0..m_width {
            let u_row = &self.scratch.buf_a[m * rank..(m + 1) * rank];
            let l_base = m * logits_stride;
            for v in 0..vocab_size {
                let mut acc = 0.0f32;
                if b_is_bf16 {
                    let row_off = v * rank * 2;
                    for k in 0..rank {
                        let o = row_off + k * 2;
                        let bv = bf16_le_to_f32([b_raw[o], b_raw[o + 1]]);
                        acc = bv.mul_add(u_row[k], acc);
                    }
                } else {
                    let row_off = v * rank * 4;
                    for k in 0..rank {
                        let o = row_off + k * 4;
                        let bv = f32::from_le_bytes([b_raw[o], b_raw[o + 1], b_raw[o + 2], b_raw[o + 3]]);
                        acc = bv.mul_add(u_row[k], acc);
                    }
                }
                self.scratch.buf_out[l_base + v] += acc;
            }
        }
        Self::write_f32_arg_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[2], &self.scratch.buf_out[..l_len])
    }

    fn execute_sim_rht_transform_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let num_heads = match args[2] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let head_dim = match args[3] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let is_inverse = matches!(args[4], KernelArg::U32(1));
        let total = num_heads * head_dim;
        Self::read_f32_arg_into_parts(
            &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], total, &mut self.scratch.buf_a,
        )?;
        self.scratch.buf_out.resize(total, 0.0);
        for h in 0..num_heads {
            let off = h * head_dim;
            rht_transform_head_f32(
                &self.scratch.buf_a[off..off + head_dim],
                &mut self.scratch.buf_out[off..off + head_dim],
                is_inverse,
            )?;
        }
        Self::write_f32_arg_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[1], &self.scratch.buf_out[..total])
    }

    fn execute_sim_rht_kv_write_planar_i8_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let slot_idx = match args[4] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let num_kv_heads = match args[5] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let head_dim = match args[6] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let fallback_slots = match args[7] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let kv_dim = num_kv_heads * head_dim;

        Self::read_f32_arg_into_parts(
            &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], kv_dim, &mut self.scratch.buf_a,
        )?;
        self.scratch.buf_i8.resize(kv_dim, 0);
        self.scratch.buf_b.resize(num_kv_heads, 0.0);
        self.scratch.buf_c.resize(kv_dim, 0.0);
        self.scratch.buf_d.resize(head_dim, 0.0);

        let mut any_fallback = false;
        for kh in 0..num_kv_heads {
            let off = kh * head_dim;
            let quantized = rht_kv_write_head_planar_i8_f32(
                &self.scratch.buf_a[off..off + head_dim],
                &mut self.scratch.buf_i8[off..off + head_dim],
                &mut self.scratch.buf_b[kh],
                &mut self.scratch.buf_c[off..off + head_dim],
                &mut self.scratch.buf_d[..head_dim],
            )?;
            if !quantized {
                any_fallback = true;
            }
        }

        let codes_off = slot_idx * kv_dim;
        let scales_off = slot_idx * num_kv_heads * 4;
        let fb_off = (slot_idx % fallback_slots) * kv_dim * 4;

        let codes_slice = Self::resolve_write_slice_parts(
            &self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[1], codes_off + kv_dim,
        )?;
        for i in 0..kv_dim {
            codes_slice[codes_off + i] = self.scratch.buf_i8[i] as u8;
        }
        if any_fallback {
            let fb_slice = Self::resolve_write_slice_parts(
                &self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[3], fb_off + kv_dim * 4,
            )?;
            for (i, &val) in self.scratch.buf_c[..kv_dim].iter().enumerate() {
                let o = fb_off + i * 4;
                fb_slice[o..o + 4].copy_from_slice(&val.to_le_bytes());
            }
        }
        let scales_slice = Self::resolve_write_slice_parts(
            &self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[2], scales_off + num_kv_heads * 4,
        )?;
        for (kh, &sc) in self.scratch.buf_b[..num_kv_heads].iter().enumerate() {
            let o = scales_off + kh * 4;
            scales_slice[o..o + 4].copy_from_slice(&sc.to_le_bytes());
        }
        Ok(())
    }

    fn execute_sim_gqa_attn_step_rht_i8_kv_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let seq_len = match args[10] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let num_heads = match args[11] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let num_kv_heads = match args[12] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let head_dim = match args[13] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let fb_packed = match args[14] { KernelArg::U32(v) => v, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let fallback_slots = (fb_packed & 0xFFFF) as usize;
        let use_q_gate = ((fb_packed >> 16) & 1) != 0;
        let q_len = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let codes_len = seq_len * kv_dim;
        let scales_len = seq_len * num_kv_heads;
        let fb_len = fallback_slots * kv_dim;

        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], q_len, &mut self.scratch.buf_a)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[1], q_len, &mut self.scratch.buf_b)?;
        let k_codes: Vec<i8> = Self::resolve_read_slice_parts(
            &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[2], codes_len,
        )?.iter().map(|&b| b as i8).collect();
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[3], scales_len, &mut self.scratch.buf_c)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[4], fb_len, &mut self.scratch.buf_d)?;
        let v_codes: Vec<i8> = Self::resolve_read_slice_parts(
            &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[5], codes_len,
        )?.iter().map(|&b| b as i8).collect();
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[6], scales_len, &mut self.scratch.buf_e)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[7], fb_len, &mut self.scratch.buf_f)?;

        self.scratch.buf_out.resize(q_len, 0.0);
        self.scratch.scores.resize(num_heads * seq_len, 0.0);
        gqa_attn_step_rht_i8_kv_reference_f32(
            &self.scratch.buf_a[..q_len],
            &self.scratch.buf_b[..q_len],
            &k_codes,
            &self.scratch.buf_c[..scales_len],
            &self.scratch.buf_d[..fb_len],
            &v_codes,
            &self.scratch.buf_e[..scales_len],
            &self.scratch.buf_f[..fb_len],
            &mut self.scratch.buf_out[..q_len],
            &mut self.scratch.scores[..num_heads * seq_len],
            seq_len,
            num_heads,
            num_kv_heads,
            head_dim,
            fallback_slots,
            use_q_gate,
        )?;
        Self::write_f32_arg_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[8], &self.scratch.buf_out[..q_len])?;
        Self::write_f32_arg_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[9], &self.scratch.scores[..num_heads * seq_len])
    }

    fn execute_sim_gqa_attn_split_kv_lowbit_lse_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let num_tokens = match args[8] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let num_heads = match args[9] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let num_kv_heads = match args[10] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let head_dim = match args[11] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let kv_bits = match args[12] { KernelArg::U32(v) => v as u8, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let q_len = num_heads * head_dim;

        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], q_len, &mut self.scratch.buf_a)?;
        let (k_codes, v_codes, k_params_len, v_params_len) = if num_tokens > 0 {
            let row_code_bytes = if kv_bits == 8 { head_dim } else { lowbit_row_code_bytes(head_dim, kv_bits) };
            let row_param_elems = if kv_bits == 8 { 1 } else { lowbit_row_param_f32_count(head_dim) };
            let codes_len = num_tokens * num_kv_heads * row_code_bytes;
            let params_len = num_tokens * num_kv_heads * row_param_elems;
            let kc = Self::resolve_read_slice_parts(
                &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[1], codes_len,
            )?.to_vec();
            Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[2], params_len, &mut self.scratch.buf_b)?;
            let vc = Self::resolve_read_slice_parts(
                &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[3], codes_len,
            )?.to_vec();
            Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[4], params_len, &mut self.scratch.buf_c)?;
            (kc, vc, params_len, params_len)
        } else {
            (Vec::new(), Vec::new(), 0, 0)
        };

        self.scratch.buf_out.resize(q_len, 0.0);
        self.scratch.buf_d.resize(num_heads, 0.0);
        self.scratch.buf_e.resize(num_heads, 0.0);
        attend_split_kv_lowbit_lse_reference_f32(
            &self.scratch.buf_a[..q_len],
            &k_codes,
            &self.scratch.buf_b[..k_params_len],
            &v_codes,
            &self.scratch.buf_c[..v_params_len],
            &mut self.scratch.buf_out[..q_len],
            &mut self.scratch.buf_d[..num_heads],
            &mut self.scratch.buf_e[..num_heads],
            num_tokens,
            num_heads,
            num_kv_heads,
            head_dim,
            kv_bits,
        )?;
        Self::write_f32_arg_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[5], &self.scratch.buf_out[..q_len])?;
        Self::write_f32_arg_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[6], &self.scratch.buf_d[..num_heads])?;
        Self::write_f32_arg_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[7], &self.scratch.buf_e[..num_heads])
    }

    fn execute_sim_split_kv_lse_merge_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let num_heads = match args[8] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let dim_and_flags = match args[9] { KernelArg::U32(v) => v, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let head_dim = (dim_and_flags & 0xFFFF) as usize;
        let use_q_gate = ((dim_and_flags >> 16) & 1) != 0;
        let vec_len = num_heads * head_dim;

        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], vec_len, &mut self.scratch.buf_a)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[1], num_heads, &mut self.scratch.buf_b)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[2], num_heads, &mut self.scratch.buf_c)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[3], vec_len, &mut self.scratch.buf_d)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[4], num_heads, &mut self.scratch.buf_e)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[5], num_heads, &mut self.scratch.buf_f)?;
        let q_gate = if use_q_gate {
            let mut qg = Vec::new();
            Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[6], vec_len, &mut qg)?;
            Some(qg)
        } else {
            None
        };
        self.scratch.buf_out.resize(vec_len, 0.0);
        merge_split_kv_lse_f32(
            &self.scratch.buf_a[..vec_len],
            &self.scratch.buf_b[..num_heads],
            &self.scratch.buf_c[..num_heads],
            &self.scratch.buf_d[..vec_len],
            &self.scratch.buf_e[..num_heads],
            &self.scratch.buf_f[..num_heads],
            q_gate.as_deref(),
            &mut self.scratch.buf_out[..vec_len],
            num_heads,
            head_dim,
        )?;
        Self::write_f32_arg_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[7], &self.scratch.buf_out[..vec_len])
    }

    fn execute_sim_fused_residual_rmsnorm_q8_1_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let h_dim = match args[5] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let m_width = match args[6] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let q8_stride = match args[7] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let eps = match args[8] { KernelArg::F32(v) => v, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let zero_centered = matches!(args[9], KernelArg::U32(1));
        let residual_scale = match args[10] { KernelArg::F32(v) => v, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let total = m_width * h_dim;
        let row_q8 = (h_dim / Q4_SUPERBLOCK_WEIGHTS) * Q8_1_BLOCK_BYTES;
        let q8_total = (m_width - 1) * q8_stride + row_q8;

        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], total, &mut self.scratch.buf_a)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[1], total, &mut self.scratch.buf_b)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[2], h_dim, &mut self.scratch.buf_c)?;
        self.scratch.buf_out.resize(total, 0.0);
        self.scratch.buf_bytes.resize(q8_total, 0);
        {
            let existing = Self::resolve_read_slice_parts(
                &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[4], q8_total,
            )?;
            self.scratch.buf_bytes[..q8_total].copy_from_slice(existing);
        }
        fused_residual_rmsnorm_q8_1_reference_f32(
            &mut self.scratch.buf_a[..total],
            &self.scratch.buf_b[..total],
            &self.scratch.buf_c[..h_dim],
            &mut self.scratch.buf_out[..total],
            &mut self.scratch.buf_bytes[..q8_total],
            h_dim,
            m_width,
            q8_stride,
            eps,
            zero_centered,
            residual_scale,
        )?;
        Self::write_f32_arg_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[0], &self.scratch.buf_a[..total])?;
        Self::write_f32_arg_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[3], &self.scratch.buf_out[..total])?;
        let dst = Self::resolve_write_slice_parts(
            &self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[4], q8_total,
        )?;
        dst.copy_from_slice(&self.scratch.buf_bytes[..q8_total]);
        Ok(())
    }

    fn execute_sim_fused_swiglu_q8_1_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let cols = match args[3] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let m_width = match args[4] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let in_stride = match args[5] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let out_stride = match args[6] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let in_len = (m_width - 1) * in_stride + cols;
        let row_q8 = (cols / Q4_SUPERBLOCK_WEIGHTS) * Q8_1_BLOCK_BYTES;
        let out_len = (m_width - 1) * out_stride + row_q8;

        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], in_len, &mut self.scratch.buf_a)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[1], in_len, &mut self.scratch.buf_b)?;
        self.scratch.buf_bytes.resize(out_len, 0);
        {
            let existing = Self::resolve_read_slice_parts(
                &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[2], out_len,
            )?;
            self.scratch.buf_bytes[..out_len].copy_from_slice(existing);
        }
        fused_swiglu_q8_1_reference_f32(
            &self.scratch.buf_a[..in_len],
            &self.scratch.buf_b[..in_len],
            &mut self.scratch.buf_bytes[..out_len],
            cols,
            m_width,
            in_stride,
            out_stride,
        )?;
        let dst = Self::resolve_write_slice_parts(
            &self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[2], out_len,
        )?;
        dst.copy_from_slice(&self.scratch.buf_bytes[..out_len]);
        Ok(())
    }

    fn execute_sim_gpu_sample_token_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let vocab = match args[4] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let params = GpuSamplerParams {
            temperature: match args[5] { KernelArg::F32(v) => v, _ => return Err(CortexError::InvalidKernelLaunchConfig) },
            top_p: match args[6] { KernelArg::F32(v) => v, _ => return Err(CortexError::InvalidKernelLaunchConfig) },
            min_p: match args[7] { KernelArg::F32(v) => v, _ => return Err(CortexError::InvalidKernelLaunchConfig) },
            presence_penalty: match args[8] { KernelArg::F32(v) => v, _ => return Err(CortexError::InvalidKernelLaunchConfig) },
            frequency_penalty: match args[9] { KernelArg::F32(v) => v, _ => return Err(CortexError::InvalidKernelLaunchConfig) },
            repetition_penalty: match args[10] { KernelArg::F32(v) => v, _ => return Err(CortexError::InvalidKernelLaunchConfig) },
            seed: match args[11] { KernelArg::U64(v) => v, _ => return Err(CortexError::InvalidKernelLaunchConfig) },
            auto_record_sampled: false,
        };
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], vocab, &mut self.scratch.buf_a)?;
        self.scratch.buf_u32.resize(vocab, 0);
        {
            let raw_counts = Self::resolve_read_slice_parts(
                &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[1], vocab * 4,
            )?;
            for (chunk, dst) in raw_counts.chunks_exact(4).zip(self.scratch.buf_u32[..vocab].iter_mut()) {
                *dst = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        self.scratch.buf_out.resize(vocab, 0.0);
        let stats = gpu_sample_token_with_stats_reference_f32(
            &self.scratch.buf_a[..vocab],
            &self.scratch.buf_u32[..vocab],
            &mut self.scratch.buf_out[..vocab],
            &params,
        )?;
        Self::write_f32_arg_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[2], &self.scratch.buf_out[..vocab])?;
        let dst = Self::resolve_write_slice_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[3],
            16,
        )?;
        dst.copy_from_slice(&stats.to_le_bytes());
        Ok(())
    }

    fn execute_sim_gpu_sample_p1_max_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let vocab = match args[4] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let num_ctas = match args[5] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let params = GpuSamplerParams {
            temperature: 1.0,
            top_p: 1.0,
            min_p: 0.0,
            presence_penalty: match args[6] { KernelArg::F32(v) => v, _ => return Err(CortexError::InvalidKernelLaunchConfig) },
            frequency_penalty: match args[7] { KernelArg::F32(v) => v, _ => return Err(CortexError::InvalidKernelLaunchConfig) },
            repetition_penalty: match args[8] { KernelArg::F32(v) => v, _ => return Err(CortexError::InvalidKernelLaunchConfig) },
            seed: 1,
            auto_record_sampled: false,
        };
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], vocab, &mut self.scratch.buf_a)?;
        self.scratch.buf_u32.resize(vocab, 0);
        {
            let raw_counts = Self::resolve_read_slice_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[1], vocab * 4)?;
            for (chunk, dst) in raw_counts.chunks_exact(4).zip(self.scratch.buf_u32[..vocab].iter_mut()) {
                *dst = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        self.scratch.buf_out.resize(vocab, f32::NAN);
        let mut stage = vec![0u8; GPU_SAMPLER_STAGE_BYTES];
        let chunk = vocab.div_ceil(num_ctas);
        for b in 0..num_ctas {
            let start = b * chunk;
            let end = vocab.min(start + chunk);
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = u32::MAX;
            for i in start..end {
                let raw = self.scratch.buf_a[i];
                if !raw.is_finite() {
                    self.scratch.buf_out[i] = f32::NAN;
                    continue;
                }
                let v = apply_token_penalties_f32(raw, self.scratch.buf_u32[i], &params);
                if !v.is_finite() {
                    self.scratch.buf_out[i] = f32::NAN;
                    continue;
                }
                self.scratch.buf_out[i] = v;
                let idx = i as u32;
                if v > best_v || (v == best_v && idx < best_i) {
                    best_v = v;
                    best_i = idx;
                }
            }
            stage[STAGE_OFF_BLK_MAX_VAL + b * 4..STAGE_OFF_BLK_MAX_VAL + b * 4 + 4]
                .copy_from_slice(&best_v.to_le_bytes());
            stage[STAGE_OFF_BLK_MAX_IDX + b * 4..STAGE_OFF_BLK_MAX_IDX + b * 4 + 4]
                .copy_from_slice(&best_i.to_le_bytes());
        }
        Self::write_f32_arg_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[2], &self.scratch.buf_out[..vocab])?;
        let st_dst = Self::resolve_write_slice_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[3], GPU_SAMPLER_STAGE_BYTES)?;
        st_dst.copy_from_slice(&stage);
        Ok(())
    }

    fn execute_sim_gpu_sample_p2_exp_hist_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let vocab = match args[2] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let num_ctas = match args[3] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let temp_raw = match args[4] { KernelArg::F32(v) => v, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let top_p = match args[5] { KernelArg::F32(v) => v, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], vocab, &mut self.scratch.buf_a)?;
        let mut stage = Self::resolve_read_slice_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[1], GPU_SAMPLER_STAGE_BYTES)?.to_vec();
        let mut best_v = f32::NEG_INFINITY;
        let mut best_i = u32::MAX;
        for b in 0..num_ctas {
            let v = f32::from_le_bytes(stage[STAGE_OFF_BLK_MAX_VAL + b * 4..STAGE_OFF_BLK_MAX_VAL + b * 4 + 4].try_into().unwrap());
            let idx = u32::from_le_bytes(stage[STAGE_OFF_BLK_MAX_IDX + b * 4..STAGE_OFF_BLK_MAX_IDX + b * 4 + 4].try_into().unwrap());
            if idx != u32::MAX && (v > best_v || (v == best_v && idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
        stage[STAGE_OFF_SCALARS..STAGE_OFF_SCALARS + 4].copy_from_slice(&best_v.to_le_bytes());
        stage[STAGE_OFF_SCALARS + 4..STAGE_OFF_SCALARS + 8].copy_from_slice(&best_i.to_le_bytes());
        if best_i == u32::MAX {
            let st_dst = Self::resolve_write_slice_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[1], GPU_SAMPLER_STAGE_BYTES)?;
            st_dst.copy_from_slice(&stage);
            return Ok(());
        }
        let temp = if temp_raw.is_finite() { temp_raw } else { 0.0 };
        let is_greedy = temp <= GPU_SAMPLER_GREEDY_TEMP_THRESHOLD;
        let inv_temp = if is_greedy { 1.0f32 } else { 1.0f32 / temp };
        let need_hist = !is_greedy && top_p.is_finite() && top_p > 0.0 && top_p < 1.0;
        let mut coarse_hist = [0.0f32; 256];
        let chunk = vocab.div_ceil(num_ctas);
        for b in 0..num_ctas {
            let start = b * chunk;
            let end = vocab.min(start + chunk);
            let mut sum_e = 0.0f32;
            let mut sum_ex = 0.0f32;
            for i in start..end {
                let v = self.scratch.buf_a[i];
                if !v.is_finite() {
                    self.scratch.buf_a[i] = 0.0;
                    continue;
                }
                let x = ((v - best_v) * inv_temp).clamp(-88.0, 0.0);
                let e = x.exp();
                self.scratch.buf_a[i] = e;
                sum_e += e;
                if e > 0.0 {
                    sum_ex += e * x;
                    if need_hist {
                        let ub = e.to_bits();
                        let bin = if ub >= 0x3f80_0000 {
                            255
                        } else if ub <= 0x2f80_0000 {
                            0
                        } else {
                            ((ub - 0x2f80_0000) >> 20) as usize
                        };
                        coarse_hist[bin] += e;
                    }
                }
            }
            stage[STAGE_OFF_BLK_SUM_E + b * 4..STAGE_OFF_BLK_SUM_E + b * 4 + 4].copy_from_slice(&sum_e.to_le_bytes());
            stage[STAGE_OFF_BLK_SUM_EX + b * 4..STAGE_OFF_BLK_SUM_EX + b * 4 + 4].copy_from_slice(&sum_ex.to_le_bytes());
        }
        if need_hist {
            for (k, &h) in coarse_hist.iter().enumerate() {
                stage[STAGE_OFF_COARSE_HIST + k * 4..STAGE_OFF_COARSE_HIST + k * 4 + 4].copy_from_slice(&h.to_le_bytes());
            }
        }
        Self::write_f32_arg_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[0], &self.scratch.buf_a[..vocab])?;
        let st_dst = Self::resolve_write_slice_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[1], GPU_SAMPLER_STAGE_BYTES)?;
        st_dst.copy_from_slice(&stage);
        Ok(())
    }

    fn execute_sim_gpu_sample_p3_fine_hist_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let vocab = match args[2] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let num_ctas = match args[3] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let top_p = match args[4] { KernelArg::F32(v) => v, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], vocab, &mut self.scratch.buf_a)?;
        let mut stage = Self::resolve_read_slice_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[1], GPU_SAMPLER_STAGE_BYTES)?.to_vec();
        let best_i = u32::from_le_bytes(stage[STAGE_OFF_SCALARS + 4..STAGE_OFF_SCALARS + 8].try_into().unwrap());
        if best_i == u32::MAX {
            return Ok(());
        }
        let mut z = 0.0f32;
        for b in 0..num_ctas {
            z += f32::from_le_bytes(stage[STAGE_OFF_BLK_SUM_E + b * 4..STAGE_OFF_BLK_SUM_E + b * 4 + 4].try_into().unwrap());
        }
        if !z.is_finite() || z <= 0.0 {
            return Ok(());
        }
        let target_mass = top_p * z;
        let mut cum = 0.0f32;
        let mut win_b = 0usize;
        for b in (0..256).rev() {
            let h = f32::from_le_bytes(stage[STAGE_OFF_COARSE_HIST + b * 4..STAGE_OFF_COARSE_HIST + b * 4 + 4].try_into().unwrap());
            if cum + h >= target_mass || b == 0 {
                win_b = b;
                break;
            }
            cum += h;
        }
        let lo_bits = 0x2f80_0000u32 + ((win_b as u32) << 20);
        let hi_bits = lo_bits + 0x0010_0000u32;
        stage[STAGE_OFF_SCALARS + 16..STAGE_OFF_SCALARS + 20].copy_from_slice(&lo_bits.to_le_bytes());
        stage[STAGE_OFF_SCALARS + 20..STAGE_OFF_SCALARS + 24].copy_from_slice(&cum.to_le_bytes());
        let mut fine_hist = [0.0f32; 256];
        for &e in &self.scratch.buf_a[..vocab] {
            if e > 0.0 {
                let ub = e.to_bits();
                if ub >= lo_bits && (ub < hi_bits || win_b == 255) {
                    let sb = (((ub - lo_bits) >> 12) as usize).min(255);
                    fine_hist[sb] += e;
                }
            }
        }
        for (k, &h) in fine_hist.iter().enumerate() {
            stage[STAGE_OFF_FINE_HIST + k * 4..STAGE_OFF_FINE_HIST + k * 4 + 4].copy_from_slice(&h.to_le_bytes());
        }
        let st_dst = Self::resolve_write_slice_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[1], GPU_SAMPLER_STAGE_BYTES)?;
        st_dst.copy_from_slice(&stage);
        Ok(())
    }

    fn execute_sim_gpu_sample_p4_kept_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let vocab = match args[2] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let num_ctas = match args[3] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let top_p = match args[4] { KernelArg::F32(v) => v, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let min_p_raw = match args[5] { KernelArg::F32(v) => v, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], vocab, &mut self.scratch.buf_a)?;
        let mut stage = Self::resolve_read_slice_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[1], GPU_SAMPLER_STAGE_BYTES)?.to_vec();
        let best_i = u32::from_le_bytes(stage[STAGE_OFF_SCALARS + 4..STAGE_OFF_SCALARS + 8].try_into().unwrap());
        if best_i == u32::MAX {
            return Ok(());
        }
        let mut z = 0.0f32;
        let mut sum_ex = 0.0f32;
        for b in 0..num_ctas {
            z += f32::from_le_bytes(stage[STAGE_OFF_BLK_SUM_E + b * 4..STAGE_OFF_BLK_SUM_E + b * 4 + 4].try_into().unwrap());
            sum_ex += f32::from_le_bytes(stage[STAGE_OFF_BLK_SUM_EX + b * 4..STAGE_OFF_BLK_SUM_EX + b * 4 + 4].try_into().unwrap());
        }
        let min_p = if min_p_raw.is_finite() { min_p_raw.clamp(0.0, 1.0) } else { 0.0 };
        let mut tau_e = min_p;
        if z.is_finite() && z > 0.0 && top_p.is_finite() && top_p > 0.0 && top_p < 1.0 {
            let lo_bits = u32::from_le_bytes(stage[STAGE_OFF_SCALARS + 16..STAGE_OFF_SCALARS + 20].try_into().unwrap());
            let mut rem_cum = f32::from_le_bytes(stage[STAGE_OFF_SCALARS + 20..STAGE_OFF_SCALARS + 24].try_into().unwrap());
            let target_mass = top_p * z;
            let mut win_sb = 0u32;
            for sb in (0..256).rev() {
                let h = f32::from_le_bytes(stage[STAGE_OFF_FINE_HIST + sb * 4..STAGE_OFF_FINE_HIST + sb * 4 + 4].try_into().unwrap());
                rem_cum += h;
                if rem_cum >= target_mass || sb == 0 {
                    win_sb = sb as u32;
                    break;
                }
            }
            tau_e = tau_e.max(f32::from_bits(lo_bits + (win_sb << 12)));
        }
        let inv_z = if z > 0.0 && z.is_finite() { 1.0f32 / z } else { 1.0f32 };
        let norm_ent = if vocab > 1 && z > 0.0 && z.is_finite() {
            let h = z.ln() - sum_ex * inv_z;
            if h.is_finite() { (h / (vocab as f32).ln()).clamp(0.0, 1.0) } else { 0.0 }
        } else {
            0.0
        };
        stage[STAGE_OFF_SCALARS + 8..STAGE_OFF_SCALARS + 12].copy_from_slice(&z.to_le_bytes());
        stage[STAGE_OFF_SCALARS + 12..STAGE_OFF_SCALARS + 16].copy_from_slice(&norm_ent.to_le_bytes());
        stage[STAGE_OFF_SCALARS + 24..STAGE_OFF_SCALARS + 28].copy_from_slice(&tau_e.to_le_bytes());
        stage[STAGE_OFF_SCALARS + 28..STAGE_OFF_SCALARS + 32].copy_from_slice(&inv_z.to_le_bytes());
        if z > 0.0 && z.is_finite() {
            let chunk = vocab.div_ceil(num_ctas);
            for b in 0..num_ctas {
                let start = b * chunk;
                let end = vocab.min(start + chunk);
                let mut kept = 0.0f32;
                let mut last_idx = u32::MAX;
                for i in start..end {
                    let e = self.scratch.buf_a[i];
                    if e >= tau_e || (i as u32) == best_i {
                        kept += e;
                        last_idx = i as u32;
                    }
                }
                stage[STAGE_OFF_BLK_KEPT_SUM + b * 4..STAGE_OFF_BLK_KEPT_SUM + b * 4 + 4].copy_from_slice(&kept.to_le_bytes());
                stage[STAGE_OFF_BLK_LAST_KEPT + b * 4..STAGE_OFF_BLK_LAST_KEPT + b * 4 + 4].copy_from_slice(&last_idx.to_le_bytes());
            }
        }
        let st_dst = Self::resolve_write_slice_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[1], GPU_SAMPLER_STAGE_BYTES)?;
        st_dst.copy_from_slice(&stage);
        Ok(())
    }

    fn execute_sim_gpu_sample_p5_pick_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let vocab = match args[3] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let num_ctas = match args[4] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let temp_raw = match args[5] { KernelArg::F32(v) => v, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let top_p_raw = match args[6] { KernelArg::F32(v) => v, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let seed = match args[7] { KernelArg::U64(v) => v, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], vocab, &mut self.scratch.buf_a)?;
        let stage = Self::resolve_read_slice_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[1], GPU_SAMPLER_STAGE_BYTES)?.to_vec();
        let best_i = u32::from_le_bytes(stage[STAGE_OFF_SCALARS + 4..STAGE_OFF_SCALARS + 8].try_into().unwrap());
        let stats = if best_i == u32::MAX {
            GpuSamplerStats16 { sampled_id: 0, top1_prob: 1.0, entropy: 0.0, sampled_prob: 1.0 }
        } else {
            let temp = if temp_raw.is_finite() { temp_raw } else { 0.0 };
            let top_p = if top_p_raw.is_finite() { top_p_raw } else { 1.0 };
            if temp <= GPU_SAMPLER_GREEDY_TEMP_THRESHOLD || top_p <= 0.0 {
                let mut z = 0.0f32;
                let mut sum_ex = 0.0f32;
                for b in 0..num_ctas {
                    z += f32::from_le_bytes(stage[STAGE_OFF_BLK_SUM_E + b * 4..STAGE_OFF_BLK_SUM_E + b * 4 + 4].try_into().unwrap());
                    sum_ex += f32::from_le_bytes(stage[STAGE_OFF_BLK_SUM_EX + b * 4..STAGE_OFF_BLK_SUM_EX + b * 4 + 4].try_into().unwrap());
                }
                if !z.is_finite() || z <= 0.0 {
                    GpuSamplerStats16 { sampled_id: best_i, top1_prob: 1.0, entropy: 0.0, sampled_prob: 1.0 }
                } else {
                    let inv_z = 1.0f32 / z;
                    let ent = if vocab > 1 {
                        let h = z.ln() - sum_ex * inv_z;
                        if h.is_finite() { (h / (vocab as f32).ln()).clamp(0.0, 1.0) } else { 0.0 }
                    } else {
                        0.0
                    };
                    GpuSamplerStats16 { sampled_id: best_i, top1_prob: inv_z, entropy: ent, sampled_prob: inv_z }
                }
            } else {
                let z = f32::from_le_bytes(stage[STAGE_OFF_SCALARS + 8..STAGE_OFF_SCALARS + 12].try_into().unwrap());
                let ent = f32::from_le_bytes(stage[STAGE_OFF_SCALARS + 12..STAGE_OFF_SCALARS + 16].try_into().unwrap());
                let tau_e = f32::from_le_bytes(stage[STAGE_OFF_SCALARS + 24..STAGE_OFF_SCALARS + 28].try_into().unwrap());
                let inv_z = f32::from_le_bytes(stage[STAGE_OFF_SCALARS + 28..STAGE_OFF_SCALARS + 32].try_into().unwrap());
                if !z.is_finite() || z <= 0.0 {
                    GpuSamplerStats16 { sampled_id: best_i, top1_prob: 1.0, entropy: 0.0, sampled_prob: 1.0 }
                } else {
                    let mut total_kept = 0.0f32;
                    let mut last_kept = best_i;
                    for b in 0..num_ctas {
                        total_kept += f32::from_le_bytes(stage[STAGE_OFF_BLK_KEPT_SUM + b * 4..STAGE_OFF_BLK_KEPT_SUM + b * 4 + 4].try_into().unwrap());
                        let lk = u32::from_le_bytes(stage[STAGE_OFF_BLK_LAST_KEPT + b * 4..STAGE_OFF_BLK_LAST_KEPT + b * 4 + 4].try_into().unwrap());
                        if lk != u32::MAX {
                            last_kept = lk;
                        }
                    }
                    if !total_kept.is_finite() || total_kept <= 0.0 {
                        GpuSamplerStats16 { sampled_id: best_i, top1_prob: inv_z, entropy: ent, sampled_prob: inv_z }
                    } else {
                        let (_, u) = xorshift64star_uniform_f32(seed);
                        let target_e = u * total_kept;
                        let mut prefix = 0.0f32;
                        let mut win_b = None;
                        for b in 0..num_ctas {
                            let bk = f32::from_le_bytes(stage[STAGE_OFF_BLK_KEPT_SUM + b * 4..STAGE_OFF_BLK_KEPT_SUM + b * 4 + 4].try_into().unwrap());
                            if prefix + bk > target_e {
                                win_b = Some(b);
                                break;
                            }
                            prefix += bk;
                        }
                        let mut chosen = last_kept;
                        if let Some(wb) = win_b {
                            let chunk = vocab.div_ceil(num_ctas);
                            let start = wb * chunk;
                            let end = vocab.min(start + chunk);
                            let mut cdf = prefix;
                            for i in start..end {
                                let e = self.scratch.buf_a[i];
                                if e >= tau_e || (i as u32) == best_i {
                                    cdf += e;
                                    if cdf > target_e {
                                        chosen = i as u32;
                                        break;
                                    }
                                }
                            }
                        }
                        GpuSamplerStats16 {
                            sampled_id: chosen,
                            top1_prob: inv_z,
                            entropy: ent,
                            sampled_prob: self.scratch.buf_a[chosen as usize] * inv_z,
                        }
                    }
                }
            }
        };
        let dst = Self::resolve_write_slice_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[2], 16)?;
        dst.copy_from_slice(&stats.to_le_bytes());
        Ok(())
    }

    fn execute_sim_fused_hc4_pre_mix_q8_1_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let m_w = match args[4] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let hc_c = match args[5] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let h_dim = match args[6] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let q8_stride = match args[7] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let hc_tot = m_w * hc_c * h_dim;
        let out_tot = m_w * h_dim;
        let row_q8 = (h_dim / 256) * Q8_1_BLOCK_BYTES;
        let out_q8_bytes = (m_w - 1) * q8_stride + row_q8;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], hc_tot, &mut self.scratch.buf_a)?;
        Self::read_f32_arg_into_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[1], hc_tot, &mut self.scratch.buf_b)?;
        self.scratch.buf_out.resize(out_tot, 0.0);
        self.scratch.buf_bytes.resize(out_q8_bytes, 0);
        fused_hc4_pre_mix_q8_1_reference_f32(
            &self.scratch.buf_a[..hc_tot],
            &self.scratch.buf_b[..hc_tot],
            &mut self.scratch.buf_out[..out_tot],
            &mut self.scratch.buf_bytes[..out_q8_bytes],
            m_w,
            hc_c,
            h_dim,
            q8_stride,
        )?;
        Self::write_f32_arg_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[2], &self.scratch.buf_out[..out_tot])?;
        let dst = Self::resolve_write_slice_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[3], out_q8_bytes)?;
        dst.copy_from_slice(&self.scratch.buf_bytes[..out_q8_bytes]);
        Ok(())
    }

    fn execute_sim_q4_grouped_gate_up_swiglu_f32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let inter_dim = match args[6] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let hidden_dim = match args[7] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let num_groups = match args[8] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let x_stride = match args[9] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let quant = match args[10] {
            KernelArg::U32(1) => WeightQuantKind::Iq4Xs,
            KernelArg::U32(2) => WeightQuantKind::Q4K,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let out_stride = match args[11] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let m_width = match args[12] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let sb_bytes = quant.superblock_bytes().ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let num_blocks = hidden_dim / 256;
        let row_bytes = num_blocks * sb_bytes;
        let mat_bytes = inter_dim * row_bytes;
        let x_row_bytes = num_blocks * Q8_1_BLOCK_BYTES;

        let read_u64s = |arg: KernelArg, n: usize, sim: &SimHotCortex| -> Result<Vec<u64>, CortexError> {
            let s = Self::resolve_read_slice_parts(&sim.config, &sim.pinned_htod, &sim.pinned_dtoh, &sim.device_buffers, arg, n * 8)?;
            Ok(s.chunks_exact(8).map(|c| u64::from_le_bytes([c[0],c[1],c[2],c[3],c[4],c[5],c[6],c[7]])).collect())
        };
        let read_u32s = |arg: KernelArg, n: usize, sim: &SimHotCortex| -> Result<Vec<u32>, CortexError> {
            let s = Self::resolve_read_slice_parts(&sim.config, &sim.pinned_htod, &sim.pinned_dtoh, &sim.device_buffers, arg, n * 4)?;
            Ok(s.chunks_exact(4).map(|c| u32::from_le_bytes([c[0],c[1],c[2],c[3]])).collect())
        };
        let gate_ptrs = read_u64s(args[0], num_groups, self)?;
        let up_ptrs = read_u64s(args[1], num_groups, self)?;
        let bitmasks = read_u32s(args[3], num_groups, self)?;
        let pair_slots = read_u32s(args[4], num_groups * MAX_BATCH_M, self)?;
        let x_total_bytes = (m_width - 1) * x_stride + x_row_bytes;
        let x_all = Self::resolve_read_slice_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[2], x_total_bytes)?.to_vec();

        let mut max_slot = 0usize;
        let mut any_active = false;
        for g in 0..num_groups {
            let mask = bitmasks[g];
            for m in 0..m_width {
                if ((mask >> m) & 1) != 0 {
                    any_active = true;
                    max_slot = max_slot.max(pair_slots[g * MAX_BATCH_M + m] as usize);
                }
            }
        }
        if !any_active {
            return Ok(());
        }
        let out_len = max_slot * out_stride + inter_dim;
        self.scratch.buf_out.resize(out_len, 0.0);
        for g in 0..num_groups {
            let mask = bitmasks[g];
            if mask == 0 {
                continue;
            }
            let gate_w = Self::resolve_tagged_ptr_slice(&self.device_buffers, gate_ptrs[g], mat_bytes)?;
            let up_w = Self::resolve_tagged_ptr_slice(&self.device_buffers, up_ptrs[g], mat_bytes)?;
            for m in 0..m_width {
                if ((mask >> m) & 1) == 0 {
                    continue;
                }
                let slot = pair_slots[g * MAX_BATCH_M + m] as usize;
                let x_row = &x_all[m * x_stride..m * x_stride + x_row_bytes];
                for r in 0..inter_dim {
                    let gv = q24_40_to_f32(q4_row_dot_q24_40_exact(quant, &gate_w[r * row_bytes..(r + 1) * row_bytes], x_row, num_blocks));
                    let uv = q24_40_to_f32(q4_row_dot_q24_40_exact(quant, &up_w[r * row_bytes..(r + 1) * row_bytes], x_row, num_blocks));
                    self.scratch.buf_out[slot * out_stride + r] = vq165_swiglu_elem_f32(gv, uv);
                }
            }
        }
        Self::write_f32_arg_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[5], &self.scratch.buf_out[..out_len])
    }

    fn execute_sim_q4_grouped_down_q24_40_add(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let hidden_dim = match args[6] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let inter_dim = match args[7] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let num_groups = match args[8] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let act_stride = match args[9] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let quant = match args[10] {
            KernelArg::U32(1) => WeightQuantKind::Iq4Xs,
            KernelArg::U32(2) => WeightQuantKind::Q4K,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let acc_stride = match args[11] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let m_width = match args[12] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let sb_bytes = quant.superblock_bytes().ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let num_blocks = inter_dim / 256;
        let row_bytes = num_blocks * sb_bytes;
        let mat_bytes = hidden_dim * row_bytes;
        let a_row_bytes = num_blocks * Q8_1_BLOCK_BYTES;

        let down_raw = Self::resolve_read_slice_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], num_groups * 8)?;
        let down_ptrs: Vec<u64> = down_raw.chunks_exact(8).map(|c| u64::from_le_bytes([c[0],c[1],c[2],c[3],c[4],c[5],c[6],c[7]])).collect();
        let bm_raw = Self::resolve_read_slice_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[2], num_groups * 4)?;
        let bitmasks: Vec<u32> = bm_raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0],c[1],c[2],c[3]])).collect();
        let ps_raw = Self::resolve_read_slice_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[3], num_groups * MAX_BATCH_M * 4)?;
        let pair_slots: Vec<u32> = ps_raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0],c[1],c[2],c[3]])).collect();
        let rw_raw = Self::resolve_read_slice_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[4], num_groups * MAX_BATCH_M * 4)?;
        let router_ws: Vec<f32> = rw_raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0],c[1],c[2],c[3]])).collect();

        let mut max_slot = 0usize;
        let mut any_active = false;
        for g in 0..num_groups {
            let mask = bitmasks[g];
            for m in 0..m_width {
                if ((mask >> m) & 1) != 0 {
                    any_active = true;
                    max_slot = max_slot.max(pair_slots[g * MAX_BATCH_M + m] as usize);
                }
            }
        }
        if !any_active {
            return Ok(());
        }
        let a_total_bytes = max_slot * act_stride + a_row_bytes;
        let act_all = Self::resolve_read_slice_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[1], a_total_bytes)?.to_vec();
        let acc_elems = (m_width - 1) * acc_stride + hidden_dim;
        self.scratch.buf_i64.resize(acc_elems, 0);
        {
            let acc_raw = Self::resolve_read_slice_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[5], acc_elems * 8)?;
            for (c, dst) in acc_raw.chunks_exact(8).zip(self.scratch.buf_i64[..acc_elems].iter_mut()) {
                *dst = i64::from_le_bytes([c[0],c[1],c[2],c[3],c[4],c[5],c[6],c[7]]);
            }
        }
        for g in 0..num_groups {
            let mask = bitmasks[g];
            if mask == 0 {
                continue;
            }
            let down_w = Self::resolve_tagged_ptr_slice(&self.device_buffers, down_ptrs[g], mat_bytes)?;
            for m in 0..m_width {
                if ((mask >> m) & 1) == 0 {
                    continue;
                }
                let slot = pair_slots[g * MAX_BATCH_M + m] as usize;
                let rw = router_ws[g * MAX_BATCH_M + m];
                let a_row = &act_all[slot * act_stride..slot * act_stride + a_row_bytes];
                for r in 0..hidden_dim {
                    let y = q24_40_to_f32(q4_row_dot_q24_40_exact(quant, &down_w[r * row_bytes..(r + 1) * row_bytes], a_row, num_blocks));
                    let q_term = f32_to_q24_40_clamped(y * rw);
                    let idx = m * acc_stride + r;
                    self.scratch.buf_i64[idx] = self.scratch.buf_i64[idx].wrapping_add(q_term);
                }
            }
        }
        let acc_dst = Self::resolve_write_slice_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[5], acc_elems * 8)?;
        for (&v, chunk) in self.scratch.buf_i64[..acc_elems].iter().zip(acc_dst.chunks_exact_mut(8)) {
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        Ok(())
    }

    fn execute_sim_f16_to_f32_unpack(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let n = match args[2] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let src = Self::resolve_read_slice_parts(&self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], n * 2)?;
        self.scratch.buf_out.resize(n, 0.0);
        for (chunk, dst) in src.chunks_exact(2).zip(self.scratch.buf_out[..n].iter_mut()) {
            *dst = f16_le_to_f32([chunk[0], chunk[1]]);
        }
        Self::write_f32_arg_parts(&self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[1], &self.scratch.buf_out[..n])
    }

    fn execute_sim_check_residency_bitmap_fastpath_u32(&mut self, args: &[KernelArg]) -> Result<(), CortexError> {
        let layer_idx = match args[3] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let m_width = match args[4] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let top_k = match args[5] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let num_layers = match args[6] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let experts_per_layer = match args[7] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let words_per_layer = match args[8] { KernelArg::U32(v) => v as usize, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
        let recs = Self::resolve_read_slice_parts(
            &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[0], m_width * ROUTER_TOPK_RECORD_BYTES,
        )?.to_vec();
        let bitmap_bytes = num_layers
            .checked_mul(words_per_layer)
            .and_then(|w| w.checked_mul(8))
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let bm = if bitmap_bytes > 0 {
            Self::resolve_read_slice_parts(
                &self.config, &self.pinned_htod, &self.pinned_dtoh, &self.device_buffers, args[1], bitmap_bytes,
            )?.to_vec()
        } else {
            Vec::new()
        };
        let mut all_res = 1u32;
        if num_layers == 0
            || experts_per_layer == 0
            || words_per_layer == 0
            || layer_idx >= num_layers
            || m_width == 0
            || top_k == 0
        {
            all_res = 0;
        } else {
            let layer_byte_base = layer_idx * words_per_layer * 8;
            'outer: for m in 0..m_width {
                let rec_base = m * ROUTER_TOPK_RECORD_BYTES;
                for k in 0..top_k {
                    let off = rec_base + k * 4;
                    let eid = u32::from_le_bytes([recs[off], recs[off + 1], recs[off + 2], recs[off + 3]]) as usize;
                    let word_in_layer = eid >> 6;
                    if eid >= experts_per_layer || word_in_layer >= words_per_layer {
                        all_res = 0;
                        break 'outer;
                    }
                    let word_off = layer_byte_base + word_in_layer * 8;
                    let word = u64::from_le_bytes([
                        bm[word_off], bm[word_off + 1], bm[word_off + 2], bm[word_off + 3],
                        bm[word_off + 4], bm[word_off + 5], bm[word_off + 6], bm[word_off + 7],
                    ]);
                    if ((word >> (eid & 63)) & 1) == 0 {
                        all_res = 0;
                        break 'outer;
                    }
                }
            }
        }
        let flag = AllGpuFastPathFlag {
            all_resident: all_res,
            layer_idx: layer_idx as u32,
            m_width: m_width as u32,
            top_k: top_k as u32,
        };
        let dst = Self::resolve_write_slice_parts(
            &self.config, &mut self.pinned_dtoh, &mut self.device_buffers, args[2], ALL_GPU_FASTPATH_FLAG_BYTES,
        )?;
        dst.copy_from_slice(&flag.to_le_bytes());
        Ok(())
    }
}

fn validate_ptx_or_cubin_bytes(
    module_id: &str,
    bytes: &[u8],
    entry_symbol: &str,
) -> Result<(bool, Option<PtxParamSignature>), CortexError> {
    if module_id.is_empty() || entry_symbol.is_empty() {
        return Err(CortexError::ModuleImageInvalid {
            module_id: module_id.to_string(),
            reason: "module_id and entry_symbol must be non-empty",
        });
    }
    if bytes.len() < 16 {
        return Err(CortexError::ModuleImageInvalid {
            module_id: module_id.to_string(),
            reason: "module image shorter than 16 bytes",
        });
    }
    if bytes.starts_with(b"\x7FELF") {
        return Ok((true, None));
    }
    let trimmed = bytes.strip_suffix(b"\0").unwrap_or(bytes);
    let text = core::str::from_utf8(trimmed).map_err(|_| CortexError::ModuleImageInvalid {
        module_id: module_id.to_string(),
        reason: "neither ELF .cubin nor valid UTF-8 .ptx",
    })?;
    if !text.contains(".version") || !text.contains(".entry") || !text.contains(entry_symbol) {
        return Err(CortexError::ModuleImageInvalid {
            module_id: module_id.to_string(),
            reason: "PTX missing .version, .entry, or declared entry_symbol",
        });
    }
    let sig = PtxParamSignature::parse_from_ptx(module_id, text, entry_symbol)?;
    Ok((false, sig))
}

impl HotCortexPort for SimHotCortex {
    fn backend_kind(&self) -> CortexBackendKind {
        CortexBackendKind::SimFallback
    }

    fn device_caps(&self) -> &GpuDeviceCaps {
        &self.caps
    }

    fn pipeline_config(&self) -> CortexPipelineConfig {
        self.config
    }

    fn power_state(&self) -> GpuPowerState {
        self.power_state
    }

    fn resident_vram_bytes(&self) -> u64 {
        self.resident_vram_bytes
    }

    fn allocated_device_bytes(&self) -> u64 {
        self.sim_live_alloc_bytes as u64
    }

    fn allocated_host_mapped_bytes(&self) -> u64 {
        self.sim_host_mapped_alloc_bytes as u64
    }

    fn query_physical_vram_info(&mut self) -> (u64, u64, bool) {
        let free = self
            .caps
            .free_vram_bytes
            .saturating_sub(self.sim_live_alloc_bytes as u64);
        (free, self.caps.total_vram_bytes, false)
    }

    fn p0_kick_count(&self) -> u64 {
        self.p0_kick_count
    }

    fn evaluate_power_transition(
        &mut self,
        idle_sec: f64,
        scanout_active: bool,
        deep_sleep_thresh_sec: f64,
    ) -> Result<PowerTransitionReport, CortexError> {
        let prev_state = self.power_state;
        // Once in DeepSleep (VRAM unloaded < 200 MiB), cortex MUST stay in DeepSleep until
        // `wake_p0_if_needed()` explicitly fires the mandatory 1-block PTX P0 wake kick!
        if prev_state == GpuPowerState::DeepSleep {
            return Ok(PowerTransitionReport {
                prev_state,
                new_state: GpuPowerState::DeepSleep,
                idle_watts: 1.20,
                estimated_wake_ms: 467.0,
                resident_vram_bytes: self.resident_vram_bytes,
                d3cold_blocked_by_scanout: false,
            });
        }
        let would_deep_sleep_without_scanout =
            idle_sec.is_finite() && idle_sec >= deep_sleep_thresh_sec.max(10.0);
        let fsm = gpu_sleep_power_fsm_step(
            idle_sec,
            u32::from(scanout_active),
            deep_sleep_thresh_sec,
        );

        let d3cold_blocked_by_scanout = scanout_active && would_deep_sleep_without_scanout;
        self.power_state = fsm.state;

        match fsm.state {
            GpuPowerState::P0Active | GpuPowerState::P8LightSleep => {
                if prev_state != GpuPowerState::DeepSleep {
                    self.resident_vram_bytes = self.target_resident_vram_bytes;
                }
            }
            GpuPowerState::DeepSleep => {
                self.resident_vram_bytes = DEEPSLEEP_VRAM_THRESHOLD_BYTES - (32 * 1024 * 1024);
                if prev_state != GpuPowerState::DeepSleep {
                    self.d3cold_transitions += 1;
                }
            }
        }

        Ok(PowerTransitionReport {
            prev_state,
            new_state: self.power_state,
            idle_watts: fsm.idle_watts,
            estimated_wake_ms: fsm.wake_latency_ms,
            resident_vram_bytes: self.resident_vram_bytes,
            d3cold_blocked_by_scanout,
        })
    }

    fn wake_p0_if_needed(&mut self) -> Result<WakeP0Report, CortexError> {
        let prev_state = self.power_state;
        match prev_state {
            GpuPowerState::P0Active => Ok(WakeP0Report {
                prev_state,
                p0_ptx_kick_fired: false,
                active_pcie_gen: 4,
                active_pcie_width: 16,
                restored_vram_bytes: 0,
                wake_elapsed_ms: 0.0,
            }),
            GpuPowerState::P8LightSleep => {
                self.power_state = GpuPowerState::P0Active;
                self.resident_vram_bytes = self.target_resident_vram_bytes;
                Ok(WakeP0Report {
                    prev_state,
                    p0_ptx_kick_fired: false,
                    active_pcie_gen: 4,
                    active_pcie_width: 16,
                    restored_vram_bytes: 0,
                    wake_elapsed_ms: 0.1155,
                })
            }
            GpuPowerState::DeepSleep => {
                self.p0_kick_count += 1;
                let prev_vram = self.resident_vram_bytes;
                self.power_state = GpuPowerState::P0Active;
                self.resident_vram_bytes = self.target_resident_vram_bytes;
                let restored = self.target_resident_vram_bytes.saturating_sub(prev_vram);
                Ok(WakeP0Report {
                    prev_state,
                    p0_ptx_kick_fired: true,
                    active_pcie_gen: 4,
                    active_pcie_width: 16,
                    restored_vram_bytes: restored,
                    wake_elapsed_ms: 467.0,
                })
            }
        }
    }

    fn submit_layer_activation_dma(
        &mut self,
        layer_idx: usize,
        host_act: &[u8],
    ) -> Result<(), CortexError> {
        if self.power_state == GpuPowerState::DeepSleep {
            return Err(CortexError::P0WakeKickRequiredBeforeDma);
        }
        let n_layers = self.config.num_layers;
        let act_bytes = self.config.layer_activation_bytes;
        if layer_idx >= n_layers {
            return Err(CortexError::LayerOutOfRange {
                layer_idx,
                num_layers: n_layers,
            });
        }
        if host_act.len() != act_bytes {
            return Err(CortexError::InvalidDmaPayloadSize {
                got: host_act.len(),
                expected: act_bytes,
            });
        }
        if self.power_state == GpuPowerState::P8LightSleep {
            self.power_state = GpuPowerState::P0Active;
        }

        let start = layer_idx * act_bytes;
        let end = start + act_bytes;
        self.pinned_htod[start..end].copy_from_slice(host_act);

        let layer_tag = (layer_idx as u8).wrapping_mul(17).wrapping_add(1);
        for (dst, &src) in self.pinned_dtoh[start..end]
            .iter_mut()
            .zip(self.pinned_htod[start..end].iter())
        {
            *dst = src.wrapping_add(layer_tag);
        }

        let bit = 1u128 << layer_idx;
        if (self.queued_mask & bit) == 0 {
            self.queued_mask |= bit;
            self.queued_layers += 1;
        }
        Ok(())
    }

    fn alloc_device_buffer(&mut self, byte_len: usize) -> Result<DeviceBufferId, CortexError> {
        if byte_len == 0 {
            return Err(CortexError::DeviceBufferOutOfBounds {
                buffer_id: DeviceBufferId(0),
                offset: 0,
                len: 0,
                capacity: 0,
            });
        }
        if let Some(limit) = self.sim_alloc_limit_bytes {
            let next = self.sim_live_alloc_bytes.saturating_add(byte_len);
            if next > limit {
                return Err(CortexError::CudaCallFailed {
                    api: "cuMemAlloc(sim_oom)",
                    code: 2,
                });
            }
        }
        let id = DeviceBufferId(self.next_buf_id);
        self.next_buf_id = self.next_buf_id.saturating_add(1);
        self.device_buffers.push(SimDeviceBuffer {
            id,
            alive: true,
            is_host_mapped: false,
            data: vec![0u8; byte_len],
        });
        self.sim_live_alloc_bytes = self.sim_live_alloc_bytes.saturating_add(byte_len);
        Ok(id)
    }

    fn alloc_host_mapped_device_buffer(
        &mut self,
        byte_len: usize,
    ) -> Result<DeviceBufferId, CortexError> {
        if byte_len == 0 {
            return Err(CortexError::DeviceBufferOutOfBounds {
                buffer_id: DeviceBufferId(0),
                offset: 0,
                len: 0,
                capacity: 0,
            });
        }
        let id = DeviceBufferId(self.next_buf_id);
        self.next_buf_id = self.next_buf_id.saturating_add(1);
        self.device_buffers.push(SimDeviceBuffer {
            id,
            alive: true,
            is_host_mapped: true,
            data: vec![0u8; byte_len],
        });
        self.sim_host_mapped_alloc_bytes =
            self.sim_host_mapped_alloc_bytes.saturating_add(byte_len);
        Ok(id)
    }

    fn is_host_mapped_buffer(&self, buffer_id: DeviceBufferId) -> bool {
        self.find_live_buffer(buffer_id)
            .map(|b| b.is_host_mapped)
            .unwrap_or(false)
    }

    fn upload_device_buffer(
        &mut self,
        buffer_id: DeviceBufferId,
        byte_offset: usize,
        src: &[u8],
    ) -> Result<(), CortexError> {
        if self.power_state == GpuPowerState::DeepSleep {
            return Err(CortexError::P0WakeKickRequiredBeforeDma);
        }
        let buf = self.find_live_buffer_mut(buffer_id)?;
        let end = byte_offset
            .checked_add(src.len())
            .ok_or(CortexError::DeviceBufferOutOfBounds {
                buffer_id,
                offset: byte_offset,
                len: src.len(),
                capacity: buf.data.len(),
            })?;
        if end > buf.data.len() {
            return Err(CortexError::DeviceBufferOutOfBounds {
                buffer_id,
                offset: byte_offset,
                len: src.len(),
                capacity: buf.data.len(),
            });
        }
        buf.data[byte_offset..end].copy_from_slice(src);
        Ok(())
    }

    fn upload_device_buffer_async(
        &mut self,
        buffer_id: DeviceBufferId,
        byte_offset: usize,
        src: &[u8],
        _ring_slot: usize,
    ) -> Result<(), CortexError> {
        if self.power_state == GpuPowerState::DeepSleep {
            return Err(CortexError::P0WakeKickRequiredBeforeDma);
        }
        if src.len() > ASYNC_STAGING_SLOT_BYTES {
            return Err(CortexError::OutputBufferTooSmall {
                got: ASYNC_STAGING_SLOT_BYTES,
                min: src.len(),
            });
        }
        self.upload_device_buffer(buffer_id, byte_offset, src)
    }

    fn stage_typed_ptr_table_async(
        &mut self,
        dst_buf: DeviceBufferId,
        dst_offset: usize,
        entries: &[(DeviceBufferId, usize, usize)],
        _ring_slot: usize,
    ) -> Result<(), CortexError> {
        if self.power_state == GpuPowerState::DeepSleep {
            return Err(CortexError::P0WakeKickRequiredBeforeDma);
        }
        let table_bytes = entries
            .len()
            .checked_mul(8)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        if table_bytes > ASYNC_STAGING_SLOT_BYTES {
            return Err(CortexError::OutputBufferTooSmall {
                got: ASYNC_STAGING_SLOT_BYTES,
                min: table_bytes,
            });
        }
        {
            let dst = self.find_live_buffer(dst_buf)?;
            let dst_end = dst_offset
                .checked_add(table_bytes)
                .ok_or(CortexError::DeviceBufferOutOfBounds {
                    buffer_id: dst_buf,
                    offset: dst_offset,
                    len: table_bytes,
                    capacity: dst.data.len(),
                })?;
            if dst_offset % 8 != 0 || dst_end > dst.data.len() {
                return Err(CortexError::DeviceBufferOutOfBounds {
                    buffer_id: dst_buf,
                    offset: dst_offset,
                    len: table_bytes,
                    capacity: dst.data.len(),
                });
            }
        }
        if entries.is_empty() {
            return Ok(());
        }
        let mut tagged = [0u64; ASYNC_STAGING_SLOT_BYTES / 8];
        for (idx, &(buf_id, byte_off, min_len)) in entries.iter().enumerate() {
            let b = self.find_live_buffer(buf_id)?;
            let end = byte_off
                .checked_add(min_len)
                .ok_or(CortexError::DeviceBufferOutOfBounds {
                    buffer_id: buf_id,
                    offset: byte_off,
                    len: min_len,
                    capacity: b.data.len(),
                })?;
            if byte_off % 4 != 0
                || byte_off >= b.data.len()
                || end > b.data.len()
                || byte_off >= (1usize << 40)
                || buf_id.0 >= (1u32 << 24)
            {
                return Err(CortexError::DeviceBufferOutOfBounds {
                    buffer_id: buf_id,
                    offset: byte_off,
                    len: min_len,
                    capacity: b.data.len(),
                });
            }
            tagged[idx] = ((buf_id.0 as u64) << 40) | (byte_off as u64);
        }
        let dst = self.find_live_buffer_mut(dst_buf)?;
        for (idx, &handle) in tagged[..entries.len()].iter().enumerate() {
            let off = dst_offset + idx * 8;
            dst.data[off..off + 8].copy_from_slice(&handle.to_le_bytes());
        }
        Ok(())
    }

    fn download_device_buffer(
        &mut self,
        buffer_id: DeviceBufferId,
        byte_offset: usize,
        dst: &mut [u8],
    ) -> Result<(), CortexError> {
        if self.power_state == GpuPowerState::DeepSleep {
            return Err(CortexError::P0WakeKickRequiredBeforeDma);
        }
        let buf = self.find_live_buffer(buffer_id)?;
        let end = byte_offset
            .checked_add(dst.len())
            .ok_or(CortexError::DeviceBufferOutOfBounds {
                buffer_id,
                offset: byte_offset,
                len: dst.len(),
                capacity: buf.data.len(),
            })?;
        if end > buf.data.len() {
            return Err(CortexError::DeviceBufferOutOfBounds {
                buffer_id,
                offset: byte_offset,
                len: dst.len(),
                capacity: buf.data.len(),
            });
        }
        dst.copy_from_slice(&buf.data[byte_offset..end]);
        Ok(())
    }

    fn memset_device_buffer_zero(
        &mut self,
        buffer_id: DeviceBufferId,
        byte_offset: usize,
        byte_len: usize,
    ) -> Result<(), CortexError> {
        if self.power_state == GpuPowerState::DeepSleep {
            return Err(CortexError::P0WakeKickRequiredBeforeDma);
        }
        let buf = self.find_live_buffer_mut(buffer_id)?;
        let end = byte_offset
            .checked_add(byte_len)
            .ok_or(CortexError::DeviceBufferOutOfBounds {
                buffer_id,
                offset: byte_offset,
                len: byte_len,
                capacity: buf.data.len(),
            })?;
        if end > buf.data.len() {
            return Err(CortexError::DeviceBufferOutOfBounds {
                buffer_id,
                offset: byte_offset,
                len: byte_len,
                capacity: buf.data.len(),
            });
        }
        if byte_len > 0 {
            buf.data[byte_offset..end].fill(0);
        }
        Ok(())
    }

    fn free_device_buffer(&mut self, buffer_id: DeviceBufferId) -> Result<(), CortexError> {
        let (freed_len, was_host_mapped) = {
            let buf = self.find_live_buffer_mut(buffer_id)?;
            let len = buf.data.len();
            let host_mapped = buf.is_host_mapped;
            buf.alive = false;
            buf.data.clear();
            (len, host_mapped)
        };
        if was_host_mapped {
            self.sim_host_mapped_alloc_bytes =
                self.sim_host_mapped_alloc_bytes.saturating_sub(freed_len);
        } else {
            self.sim_live_alloc_bytes = self.sim_live_alloc_bytes.saturating_sub(freed_len);
        }
        Ok(())
    }

    fn load_module_image(
        &mut self,
        module_id: &str,
        ptx_or_cubin: &[u8],
        entry_symbol: &str,
    ) -> Result<(), CortexError> {
        let (is_cubin, param_sig) = validate_ptx_or_cubin_bytes(module_id, ptx_or_cubin, entry_symbol)?;
        let jit_attr = estimate_ptx_jit_attr(module_id, ptx_or_cubin, self.caps.max_threads_per_block);
        if !jit_attr.passes_zero_spill_gate() {
            return Err(CortexError::PtxKernelZeroSpillGateFailed {
                module_id: jit_attr.module_name,
                num_regs: jit_attr.num_regs,
                local_size_bytes: jit_attr.local_size_bytes,
                max_threads_per_block: jit_attr.max_threads_per_block,
            });
        }
        if let Some(existing) = self.modules.iter_mut().find(|m| m.module_id == module_id) {
            existing.entry_symbol.clear();
            existing.entry_symbol.push_str(entry_symbol);
            existing.is_cubin = is_cubin;
            existing.param_sig = param_sig;
            existing.jit_attr = jit_attr;
            return Ok(());
        }
        self.modules.push(SimLoadedModule {
            module_id: module_id.to_string(),
            entry_symbol: entry_symbol.to_string(),
            is_cubin,
            param_sig,
            jit_attr,
            launch_count: 0,
        });
        Ok(())
    }

    fn launch_kernel_with_args(
        &mut self,
        spec: &KernelLaunchSpec,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        if self.power_state == GpuPowerState::DeepSleep {
            return Err(CortexError::P0WakeKickRequiredBeforeDma);
        }
        if args.len() > MAX_KERNEL_ARGS {
            return Err(CortexError::TooManyKernelArgs {
                got: args.len(),
                max: MAX_KERNEL_ARGS,
            });
        }
        if spec.grid_dim.contains(&0) || spec.block_dim.contains(&0) {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        if spec.target_layer_idx >= self.config.num_layers {
            return Err(CortexError::LayerOutOfRange {
                layer_idx: spec.target_layer_idx,
                num_layers: self.config.num_layers,
            });
        }
        #[derive(Clone, Copy)]
        enum SimBuiltinOp {
            Dp4aGemv,
            Dp4aGemvDscale,
            Vq165GemvDscale,
            LogitsArgmaxStatsF32,
            QuantizeRowI8F32,
            RmsNormF32,
            RopeInplaceF32,
            DeltaNetConv1dSiluF32,
            DeltaNetStepF32,
            DeltaNetStepSigmoidF32,
            GqaAttnStepF32,
            SwigluF32,
            ResidualScaleAddF32,
            ResidualSigmoidScaleAddF32,
            GemvF32,
            LayerNormF32,
            VitMhaStepF32,
            VisGeluTanhInplaceF32,
            VisGeluErfInplaceF32,
            VisBiasAdd2dF32,
            MoeRouterTopkF32,
            Dp4aGemmM4Dscale,
            BatchQuantizeRowI8F32,
            Vq1652dGateUpSwigluF32,
            I82dGateUpSwigluF32,
            Vq1652dDownQ2440Add,
            I82dDownQ2440Add,
            Q2440CommitHiddenF32,
            CopyF32,
            GegluF32,
            DenseFfnGateUpActF32,
            Hc4PreMixF32,
            Hc4PostInjectF32,
            QsaIndexerTopkF32,
            Dp4aLmHeadShortlistArgmaxF32,
            MtpCombineHiddenEmbedF32,
            Hc4GroupedRmsNormF32,
            Hc4ReplicateF32,
            Hc4ScaleSiluF32,
            Hc4GateReduceF32,
            Hc4PostInjectBatchF32,
            PleGateVflatF32,
            PleDilatedConvAddF32,
            ZeroF32,
            GemmF32M4,
            QuantizeQ81F32,
            Iq4XsGemvQ2440F32,
            Q4KGemvQ2440F32,
            Q42dGateUpSwigluF32,
            Q42dDownQ2440Add,
            RmsNormZeroCenteredF32,
            F32ToF16Pack,
            GqaAttnStepF16KvF32,
            DeltaNetChunkM4F32,
            DeltaNetRmsNormGatedBatchF32,
            LmHeadLoraABatchF32,
            LmHeadLoraBAddBatchF32,
            Dp4aShortlistGemmM4Dscale,
            Q4ShortlistGemmQ2440F32,
            RhtTransformF32,
            RhtKvWritePlanarI8F32,
            GqaAttnStepRhtI8KvF32,
            GqaAttnStepSplitKvLowbitLseF32,
            SplitKvLseMergeF32,
            FusedResidualRmsNormQ81F32,
            FusedSwigluQ81F32,
            FusedHc4PreMixQ81F32,
            Q4GroupedGateUpSwigluF32,
            Q4GroupedDownQ2440Add,
            F16ToF32Unpack,
            CheckResidencyBitmapFastpathU32,
            GpuSampleTokenF32,
            GpuSampleP1MaxF32,
            GpuSampleP2ExpHistF32,
            GpuSampleP3FineHistF32,
            GpuSampleP4KeptF32,
            GpuSampleP5PickF32,
            Generic,
        }

        let mod_idx = self
            .modules
            .iter()
            .position(|m| m.module_id == spec.module_id.as_ref() && !m.entry_symbol.is_empty())
            .ok_or_else(|| CortexError::ModuleNotFound(spec.module_id.to_string()))?;
        let param_sig = self.modules[mod_idx].param_sig;
        let builtin_op = if self.modules[mod_idx].is_cubin {
            SimBuiltinOp::Generic
        } else {
            match self.modules[mod_idx].entry_symbol.as_str() {
                DP4A_GEMV_ENTRY_SYMBOL => SimBuiltinOp::Dp4aGemv,
                DP4A_GEMV_DSCALE_ENTRY_SYMBOL => SimBuiltinOp::Dp4aGemvDscale,
                VQ165_GEMV_DSCALE_ENTRY_SYMBOL => SimBuiltinOp::Vq165GemvDscale,
                LOGITS_ARGMAX_STATS_F32_ENTRY_SYMBOL => SimBuiltinOp::LogitsArgmaxStatsF32,
                QUANTIZE_ROW_I8_F32_ENTRY_SYMBOL => SimBuiltinOp::QuantizeRowI8F32,
                RMSNORM_F32_ENTRY_SYMBOL => SimBuiltinOp::RmsNormF32,
                ROPE_INPLACE_F32_ENTRY_SYMBOL => SimBuiltinOp::RopeInplaceF32,
                DELTANET_CONV1D_SILU_F32_ENTRY_SYMBOL => SimBuiltinOp::DeltaNetConv1dSiluF32,
                DELTANET_STEP_F32_ENTRY_SYMBOL => SimBuiltinOp::DeltaNetStepF32,
                DELTANET_STEP_SIGMOID_F32_ENTRY_SYMBOL => SimBuiltinOp::DeltaNetStepSigmoidF32,
                GQA_ATTN_STEP_F32_ENTRY_SYMBOL => SimBuiltinOp::GqaAttnStepF32,
                SWIGLU_F32_ENTRY_SYMBOL => SimBuiltinOp::SwigluF32,
                RESIDUAL_SCALE_ADD_F32_ENTRY_SYMBOL => SimBuiltinOp::ResidualScaleAddF32,
                RESIDUAL_SIGMOID_SCALE_ADD_F32_ENTRY_SYMBOL => {
                    SimBuiltinOp::ResidualSigmoidScaleAddF32
                }
                GEMV_F32_ENTRY_SYMBOL => SimBuiltinOp::GemvF32,
                LAYERNORM_F32_ENTRY_SYMBOL => SimBuiltinOp::LayerNormF32,
                VIT_MHA_STEP_F32_ENTRY_SYMBOL => SimBuiltinOp::VitMhaStepF32,
                VIS_GELU_TANH_F32_ENTRY_SYMBOL => SimBuiltinOp::VisGeluTanhInplaceF32,
                VIS_GELU_ERF_F32_ENTRY_SYMBOL => SimBuiltinOp::VisGeluErfInplaceF32,
                VIS_BIAS_ADD_2D_F32_ENTRY_SYMBOL => SimBuiltinOp::VisBiasAdd2dF32,
                MOE_ROUTER_TOPK_F32_ENTRY_SYMBOL => SimBuiltinOp::MoeRouterTopkF32,
                DP4A_GEMM_M4_DSCALE_ENTRY_SYMBOL => SimBuiltinOp::Dp4aGemmM4Dscale,
                BATCH_QUANTIZE_ROW_I8_F32_ENTRY_SYMBOL => SimBuiltinOp::BatchQuantizeRowI8F32,
                VQ165_2D_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL => SimBuiltinOp::Vq1652dGateUpSwigluF32,
                I8_2D_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL => SimBuiltinOp::I82dGateUpSwigluF32,
                VQ165_2D_DOWN_Q24_40_ADD_ENTRY_SYMBOL => SimBuiltinOp::Vq1652dDownQ2440Add,
                I8_2D_DOWN_Q24_40_ADD_ENTRY_SYMBOL => SimBuiltinOp::I82dDownQ2440Add,
                Q24_40_COMMIT_HIDDEN_F32_ENTRY_SYMBOL => SimBuiltinOp::Q2440CommitHiddenF32,
                COPY_F32_ENTRY_SYMBOL => SimBuiltinOp::CopyF32,
                GEGLU_F32_ENTRY_SYMBOL => SimBuiltinOp::GegluF32,
                DENSE_FFN_GATE_UP_ACT_F32_ENTRY_SYMBOL => SimBuiltinOp::DenseFfnGateUpActF32,
                HC4_PRE_MIX_F32_ENTRY_SYMBOL => SimBuiltinOp::Hc4PreMixF32,
                HC4_POST_INJECT_F32_ENTRY_SYMBOL => SimBuiltinOp::Hc4PostInjectF32,
                QSA_INDEXER_TOPK_F32_ENTRY_SYMBOL => SimBuiltinOp::QsaIndexerTopkF32,
                DP4A_LM_HEAD_SHORTLIST_ARGMAX_F32_ENTRY_SYMBOL => {
                    SimBuiltinOp::Dp4aLmHeadShortlistArgmaxF32
                }
                MTP_COMBINE_HIDDEN_EMBED_F32_ENTRY_SYMBOL => {
                    SimBuiltinOp::MtpCombineHiddenEmbedF32
                }
                HC4_GROUPED_RMSNORM_F32_ENTRY_SYMBOL => SimBuiltinOp::Hc4GroupedRmsNormF32,
                HC4_REPLICATE_F32_ENTRY_SYMBOL => SimBuiltinOp::Hc4ReplicateF32,
                HC4_SCALE_SILU_F32_ENTRY_SYMBOL => SimBuiltinOp::Hc4ScaleSiluF32,
                HC4_GATE_REDUCE_F32_ENTRY_SYMBOL => SimBuiltinOp::Hc4GateReduceF32,
                HC4_POST_INJECT_BATCH_F32_ENTRY_SYMBOL => SimBuiltinOp::Hc4PostInjectBatchF32,
                PLE_GATE_VFLAT_F32_ENTRY_SYMBOL => SimBuiltinOp::PleGateVflatF32,
                PLE_DILATED_CONV_ADD_F32_ENTRY_SYMBOL => SimBuiltinOp::PleDilatedConvAddF32,
                ZERO_F32_ENTRY_SYMBOL => SimBuiltinOp::ZeroF32,
                GEMM_F32_M4_ENTRY_SYMBOL => SimBuiltinOp::GemmF32M4,
                QUANTIZE_Q8_1_F32_ENTRY_SYMBOL => SimBuiltinOp::QuantizeQ81F32,
                IQ4_XS_GEMV_Q24_40_F32_ENTRY_SYMBOL => SimBuiltinOp::Iq4XsGemvQ2440F32,
                Q4_K_GEMV_Q24_40_F32_ENTRY_SYMBOL => SimBuiltinOp::Q4KGemvQ2440F32,
                Q4_2D_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL => SimBuiltinOp::Q42dGateUpSwigluF32,
                Q4_2D_DOWN_Q24_40_ADD_ENTRY_SYMBOL => SimBuiltinOp::Q42dDownQ2440Add,
                RMSNORM_ZERO_CENTERED_F32_ENTRY_SYMBOL => SimBuiltinOp::RmsNormZeroCenteredF32,
                F32_TO_F16_PACK_ENTRY_SYMBOL => SimBuiltinOp::F32ToF16Pack,
                GQA_ATTN_STEP_F16_KV_F32_ENTRY_SYMBOL => SimBuiltinOp::GqaAttnStepF16KvF32,
                DELTANET_CHUNK_M4_F32_ENTRY_SYMBOL => SimBuiltinOp::DeltaNetChunkM4F32,
                DELTANET_RMSNORM_GATED_BATCH_F32_ENTRY_SYMBOL => {
                    SimBuiltinOp::DeltaNetRmsNormGatedBatchF32
                }
                LM_HEAD_LORA_A_BATCH_F32_ENTRY_SYMBOL => SimBuiltinOp::LmHeadLoraABatchF32,
                LM_HEAD_LORA_B_ADD_BATCH_F32_ENTRY_SYMBOL => SimBuiltinOp::LmHeadLoraBAddBatchF32,
                DP4A_SHORTLIST_GEMM_M4_DSCALE_ENTRY_SYMBOL => {
                    SimBuiltinOp::Dp4aShortlistGemmM4Dscale
                }
                Q4_SHORTLIST_GEMM_Q24_40_F32_ENTRY_SYMBOL => SimBuiltinOp::Q4ShortlistGemmQ2440F32,
                RHT_TRANSFORM_F32_ENTRY_SYMBOL => SimBuiltinOp::RhtTransformF32,
                RHT_KV_WRITE_PLANAR_I8_F32_ENTRY_SYMBOL => SimBuiltinOp::RhtKvWritePlanarI8F32,
                GQA_ATTN_STEP_RHT_I8_KV_F32_ENTRY_SYMBOL => SimBuiltinOp::GqaAttnStepRhtI8KvF32,
                GQA_ATTN_SPLIT_KV_LOWBIT_LSE_F32_ENTRY_SYMBOL => {
                    SimBuiltinOp::GqaAttnStepSplitKvLowbitLseF32
                }
                SPLIT_KV_LSE_MERGE_F32_ENTRY_SYMBOL => SimBuiltinOp::SplitKvLseMergeF32,
                FUSED_RESIDUAL_RMSNORM_Q8_1_F32_ENTRY_SYMBOL => {
                    SimBuiltinOp::FusedResidualRmsNormQ81F32
                }
                FUSED_SWIGLU_Q8_1_F32_ENTRY_SYMBOL => SimBuiltinOp::FusedSwigluQ81F32,
                FUSED_HC4_PRE_MIX_Q8_1_F32_ENTRY_SYMBOL => SimBuiltinOp::FusedHc4PreMixQ81F32,
                Q4_GROUPED_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL => SimBuiltinOp::Q4GroupedGateUpSwigluF32,
                Q4_GROUPED_DOWN_Q24_40_ADD_ENTRY_SYMBOL => SimBuiltinOp::Q4GroupedDownQ2440Add,
                F16_TO_F32_UNPACK_ENTRY_SYMBOL => SimBuiltinOp::F16ToF32Unpack,
                CHECK_RESIDENCY_BITMAP_FASTPATH_U32_ENTRY_SYMBOL => {
                    SimBuiltinOp::CheckResidencyBitmapFastpathU32
                }
                GPU_SAMPLE_TOKEN_F32_ENTRY_SYMBOL => SimBuiltinOp::GpuSampleTokenF32,
                GPU_SAMPLE_P1_MAX_F32_ENTRY_SYMBOL => SimBuiltinOp::GpuSampleP1MaxF32,
                GPU_SAMPLE_P2_EXP_HIST_F32_ENTRY_SYMBOL => SimBuiltinOp::GpuSampleP2ExpHistF32,
                GPU_SAMPLE_P3_FINE_HIST_F32_ENTRY_SYMBOL => SimBuiltinOp::GpuSampleP3FineHistF32,
                GPU_SAMPLE_P4_KEPT_F32_ENTRY_SYMBOL => SimBuiltinOp::GpuSampleP4KeptF32,
                GPU_SAMPLE_P5_PICK_F32_ENTRY_SYMBOL => SimBuiltinOp::GpuSampleP5PickF32,
                _ => SimBuiltinOp::Generic,
            }
        };

        if let Some(sig) = param_sig {
            sig.validate_args(spec.module_id.as_ref(), args)?;
        }
        {
            let cfg = self.config;
            let entry_symbol = self.modules[mod_idx].entry_symbol.as_str();
            if entry_symbol == DP4A_GEMV_ENTRY_SYMBOL {
                let _ = validate_dp4a_gemv_contract(spec, args, &cfg, |id| {
                    Self::find_live_buffer_in(&self.device_buffers, id).map(|b| b.data.len())
                })?;
            } else {
                let _ =
                    validate_builtin_hot_kernel_contract(entry_symbol, spec, args, &cfg, |id| {
                        Self::find_live_buffer_in(&self.device_buffers, id).map(|b| b.data.len())
                    })?;
            }
        }
        for &arg in args {
            self.validate_arg_target(arg)?;
        }

        self.power_state = GpuPowerState::P0Active;
        self.modules[mod_idx].launch_count = self.modules[mod_idx].launch_count.saturating_add(1);

        match builtin_op {
            SimBuiltinOp::Dp4aGemv => self.execute_sim_dp4a_gemv(spec, args)?,
            SimBuiltinOp::Dp4aGemvDscale => self.execute_sim_dp4a_gemv_dscale(spec, args)?,
            SimBuiltinOp::Vq165GemvDscale => self.execute_sim_vq165_gemv_dscale(spec, args)?,
            SimBuiltinOp::LogitsArgmaxStatsF32 => {
                self.execute_sim_logits_argmax_stats_f32(spec.grid_dim[0] as usize, args)?
            }
            SimBuiltinOp::QuantizeRowI8F32 => self.execute_sim_quantize_row_i8_f32(args)?,
            SimBuiltinOp::RmsNormF32 => self.execute_sim_rmsnorm_f32(args)?,
            SimBuiltinOp::RopeInplaceF32 => self.execute_sim_rope_inplace_f32(args)?,
            SimBuiltinOp::DeltaNetConv1dSiluF32 => {
                self.execute_sim_deltanet_conv1d_silu_f32(args)?
            }
            SimBuiltinOp::DeltaNetStepF32 => self.execute_sim_deltanet_step_f32(args, false)?,
            SimBuiltinOp::DeltaNetStepSigmoidF32 => self.execute_sim_deltanet_step_f32(args, true)?,
            SimBuiltinOp::GqaAttnStepF32 => self.execute_sim_gqa_attn_step_f32(args)?,
            SimBuiltinOp::SwigluF32 => self.execute_sim_swiglu_f32(args)?,
            SimBuiltinOp::ResidualScaleAddF32 => self.execute_sim_residual_scale_add_f32(args)?,
            SimBuiltinOp::ResidualSigmoidScaleAddF32 => {
                self.execute_sim_residual_sigmoid_scale_add_f32(args)?
            }
            SimBuiltinOp::GemvF32 => self.execute_sim_gemv_f32(spec, args)?,
            SimBuiltinOp::LayerNormF32 => self.execute_sim_layernorm_f32(args)?,
            SimBuiltinOp::VitMhaStepF32 => self.execute_sim_vit_mha_step_f32(args)?,
            SimBuiltinOp::VisGeluTanhInplaceF32 => {
                self.execute_sim_vis_gelu_tanh_inplace_f32(args)?
            }
            SimBuiltinOp::VisGeluErfInplaceF32 => {
                self.execute_sim_vis_gelu_erf_inplace_f32(args)?
            }
            SimBuiltinOp::VisBiasAdd2dF32 => self.execute_sim_vis_bias_add_2d_f32(args)?,
            SimBuiltinOp::MoeRouterTopkF32 => self.execute_sim_moe_router_topk_f32(args)?,
            SimBuiltinOp::Dp4aGemmM4Dscale => self.execute_sim_dp4a_gemm_m4_dscale(spec, args)?,
            SimBuiltinOp::BatchQuantizeRowI8F32 => {
                self.execute_sim_batch_quantize_row_i8_f32(args)?
            }
            SimBuiltinOp::Vq1652dGateUpSwigluF32 => {
                self.execute_sim_vq165_2d_gate_up_swiglu_f32(spec, args)?
            }
            SimBuiltinOp::I82dGateUpSwigluF32 => {
                self.execute_sim_i8_2d_gate_up_swiglu_f32(spec, args)?
            }
            SimBuiltinOp::Vq1652dDownQ2440Add => {
                self.execute_sim_vq165_2d_down_q24_40_add(spec, args)?
            }
            SimBuiltinOp::I82dDownQ2440Add => {
                self.execute_sim_i8_2d_down_q24_40_add(spec, args)?
            }
            SimBuiltinOp::Q2440CommitHiddenF32 => {
                self.execute_sim_q24_40_commit_hidden_f32(args)?
            }
            SimBuiltinOp::CopyF32 => self.execute_sim_copy_f32(args)?,
            SimBuiltinOp::GegluF32 => self.execute_sim_geglu_f32(args)?,
            SimBuiltinOp::DenseFfnGateUpActF32 => {
                self.execute_sim_dense_ffn_gate_up_act_f32(spec, args)?
            }
            SimBuiltinOp::Hc4PreMixF32 => self.execute_sim_hc4_pre_mix_f32(args)?,
            SimBuiltinOp::Hc4PostInjectF32 => self.execute_sim_hc4_post_inject_f32(args)?,
            SimBuiltinOp::QsaIndexerTopkF32 => self.execute_sim_qsa_indexer_topk_f32(args)?,
            SimBuiltinOp::Dp4aLmHeadShortlistArgmaxF32 => {
                self.execute_sim_dp4a_lm_head_shortlist_argmax_f32(spec, args)?
            }
            SimBuiltinOp::MtpCombineHiddenEmbedF32 => {
                self.execute_sim_mtp_combine_hidden_embed_f32(args)?
            }
            SimBuiltinOp::Hc4GroupedRmsNormF32 => {
                self.execute_sim_hc4_grouped_rmsnorm_f32(args)?
            }
            SimBuiltinOp::Hc4ReplicateF32 => self.execute_sim_hc4_replicate_f32(args)?,
            SimBuiltinOp::Hc4ScaleSiluF32 => self.execute_sim_hc4_scale_silu_f32(args)?,
            SimBuiltinOp::Hc4GateReduceF32 => self.execute_sim_hc4_gate_reduce_f32(args)?,
            SimBuiltinOp::Hc4PostInjectBatchF32 => {
                self.execute_sim_hc4_post_inject_batch_f32(args)?
            }
            SimBuiltinOp::PleGateVflatF32 => self.execute_sim_ple_gate_vflat_f32(args)?,
            SimBuiltinOp::PleDilatedConvAddF32 => {
                self.execute_sim_ple_dilated_conv_add_f32(args)?
            }
            SimBuiltinOp::ZeroF32 => self.execute_sim_zero_f32(args)?,
            SimBuiltinOp::GemmF32M4 => self.execute_sim_gemm_f32_m4(args)?,
            SimBuiltinOp::QuantizeQ81F32 => self.execute_sim_quantize_q8_1_f32(args)?,
            SimBuiltinOp::Iq4XsGemvQ2440F32 => {
                self.execute_sim_q4_gemv_q24_40_f32(WeightQuantKind::Iq4Xs, args)?
            }
            SimBuiltinOp::Q4KGemvQ2440F32 => {
                self.execute_sim_q4_gemv_q24_40_f32(WeightQuantKind::Q4K, args)?
            }
            SimBuiltinOp::Q42dGateUpSwigluF32 => self.execute_sim_q4_2d_gate_up_swiglu_f32(args)?,
            SimBuiltinOp::Q42dDownQ2440Add => self.execute_sim_q4_2d_down_q24_40_add(args)?,
            SimBuiltinOp::RmsNormZeroCenteredF32 => {
                self.execute_sim_rmsnorm_zero_centered_f32(args)?
            }
            SimBuiltinOp::F32ToF16Pack => self.execute_sim_f32_to_f16_pack(args)?,
            SimBuiltinOp::GqaAttnStepF16KvF32 => self.execute_sim_gqa_attn_step_f16_kv_f32(args)?,
            SimBuiltinOp::DeltaNetChunkM4F32 => self.execute_sim_deltanet_chunk_m4_f32(args)?,
            SimBuiltinOp::DeltaNetRmsNormGatedBatchF32 => {
                self.execute_sim_deltanet_rmsnorm_gated_batch_f32(args)?
            }
            SimBuiltinOp::LmHeadLoraABatchF32 => self.execute_sim_lm_head_lora_a_batch_f32(args)?,
            SimBuiltinOp::LmHeadLoraBAddBatchF32 => {
                self.execute_sim_lm_head_lora_b_add_batch_f32(args)?
            }
            SimBuiltinOp::Dp4aShortlistGemmM4Dscale => {
                self.execute_sim_dp4a_shortlist_gemm_m4_dscale(args)?
            }
            SimBuiltinOp::Q4ShortlistGemmQ2440F32 => {
                self.execute_sim_q4_shortlist_gemm_q24_40_f32(args)?
            }
            SimBuiltinOp::RhtTransformF32 => self.execute_sim_rht_transform_f32(args)?,
            SimBuiltinOp::RhtKvWritePlanarI8F32 => {
                self.execute_sim_rht_kv_write_planar_i8_f32(args)?
            }
            SimBuiltinOp::GqaAttnStepRhtI8KvF32 => {
                self.execute_sim_gqa_attn_step_rht_i8_kv_f32(args)?
            }
            SimBuiltinOp::GqaAttnStepSplitKvLowbitLseF32 => {
                self.execute_sim_gqa_attn_split_kv_lowbit_lse_f32(args)?
            }
            SimBuiltinOp::SplitKvLseMergeF32 => {
                self.execute_sim_split_kv_lse_merge_f32(args)?
            }
            SimBuiltinOp::FusedResidualRmsNormQ81F32 => {
                self.execute_sim_fused_residual_rmsnorm_q8_1_f32(args)?
            }
            SimBuiltinOp::FusedSwigluQ81F32 => self.execute_sim_fused_swiglu_q8_1_f32(args)?,
            SimBuiltinOp::FusedHc4PreMixQ81F32 => {
                self.execute_sim_fused_hc4_pre_mix_q8_1_f32(args)?
            }
            SimBuiltinOp::Q4GroupedGateUpSwigluF32 => {
                self.execute_sim_q4_grouped_gate_up_swiglu_f32(args)?
            }
            SimBuiltinOp::Q4GroupedDownQ2440Add => {
                self.execute_sim_q4_grouped_down_q24_40_add(args)?
            }
            SimBuiltinOp::F16ToF32Unpack => self.execute_sim_f16_to_f32_unpack(args)?,
            SimBuiltinOp::CheckResidencyBitmapFastpathU32 => {
                self.execute_sim_check_residency_bitmap_fastpath_u32(args)?
            }
            SimBuiltinOp::GpuSampleTokenF32 => self.execute_sim_gpu_sample_token_f32(args)?,
            SimBuiltinOp::GpuSampleP1MaxF32 => self.execute_sim_gpu_sample_p1_max_f32(args)?,
            SimBuiltinOp::GpuSampleP2ExpHistF32 => {
                self.execute_sim_gpu_sample_p2_exp_hist_f32(args)?
            }
            SimBuiltinOp::GpuSampleP3FineHistF32 => {
                self.execute_sim_gpu_sample_p3_fine_hist_f32(args)?
            }
            SimBuiltinOp::GpuSampleP4KeptF32 => self.execute_sim_gpu_sample_p4_kept_f32(args)?,
            SimBuiltinOp::GpuSampleP5PickF32 => self.execute_sim_gpu_sample_p5_pick_f32(args)?,
            SimBuiltinOp::Generic => {
                let act_bytes = self.config.layer_activation_bytes;
                let start = spec.target_layer_idx * act_bytes;
                let end = start + act_bytes;
                let k_tag = (spec.grid_dim[0] as u8) ^ (spec.block_dim[0] as u8);
                for b in &mut self.pinned_dtoh[start..end] {
                    *b ^= k_tag;
                }
            }
        }
        self.queued_kernels += 1;
        Ok(())
    }

    fn sync_token_pipeline(
        &mut self,
        out_all_layers: &mut [u8],
    ) -> Result<PipelineSyncTelemetry, CortexError> {
        let required = self.config.total_pipeline_dma_bytes();
        if out_all_layers.len() < required {
            return Err(CortexError::OutputBufferTooSmall {
                got: out_all_layers.len(),
                min: required,
            });
        }
        out_all_layers[..required].copy_from_slice(&self.pinned_dtoh[..required]);

        let queued_layers = self.queued_layers;
        let launched_kernels = self.queued_kernels;
        let byte_ratio = (self.config.layer_activation_bytes as f64) / 8192.0;
        let pipeline_elapsed_ms = (f64::from(queued_layers) / 40.0) * 0.1397 * byte_ratio
            + f64::from(launched_kernels) * 0.008;

        self.queued_mask = 0;
        self.queued_layers = 0;
        self.queued_kernels = 0;

        Ok(PipelineSyncTelemetry {
            queued_layers,
            launched_kernels,
            stream_sync_calls: 1,
            pipeline_elapsed_ms,
            total_p0_kicks: self.p0_kick_count,
        })
    }

    fn stitch_cacheblend_boundary(
        &mut self,
        req: &CacheBlendStitchRequest,
    ) -> Result<CacheBlendStitchReport, CortexError> {
        if self.power_state == GpuPowerState::DeepSleep {
            return Err(CortexError::P0WakeKickRequiredBeforeDma);
        }
        let (effective_alpha, phase_restored) = if req.b_ssd <= 1 {
            (0.0, false)
        } else {
            let footer = req.deltanet_footer.ok_or(
                CortexError::MissingDeltaNetFooterForDiscontinuousKv { b_ssd: req.b_ssd },
            )?;
            if footer.footer_magic != DELTANET_FOOTER_MAGIC {
                return Err(CortexError::InvalidDeltaNetFooterMagic {
                    got: footer.footer_magic,
                });
            }
            let alpha = if req.requested_alpha_cb.is_finite() {
                req.requested_alpha_cb.clamp(0.08, 0.15)
            } else {
                0.08
            };
            (alpha, true)
        };

        let bw = if req.vram_bw_gbs > 0.0 {
            req.vram_bw_gbs
        } else {
            self.caps.estimated_vram_bw_gbs.max(100.0)
        };
        let metrics = cacheblend_stitching(
            f64::from(req.b_ssd),
            req.discont_severity,
            effective_alpha,
            bw,
            req.gpu_int4_gops,
        );
        Ok(CacheBlendStitchReport {
            effective_alpha_cb: effective_alpha,
            deltanet_phase_restored: phase_restored,
            stitched_recall: metrics.stitched_recall,
            gpu_cost_ms: metrics.gpu_cost_ms,
        })
    }

    fn query_kernel_jit_attr(&self, module_id: &str) -> Result<PtxKernelJitAttr, CortexError> {
        self.modules
            .iter()
            .find(|m| m.module_id == module_id)
            .map(|m| m.jit_attr.clone())
            .ok_or_else(|| CortexError::ModuleNotFound(module_id.to_string()))
    }

    fn audit_hot_kernels_zero_spill(&self) -> Result<Vec<PtxKernelJitAttr>, CortexError> {
        let mut report = Vec::with_capacity(self.modules.len());
        for m in &self.modules {
            if !m.jit_attr.passes_zero_spill_gate() {
                return Err(CortexError::PtxKernelZeroSpillGateFailed {
                    module_id: m.jit_attr.module_name.clone(),
                    num_regs: m.jit_attr.num_regs,
                    local_size_bytes: m.jit_attr.local_size_bytes,
                    max_threads_per_block: m.jit_attr.max_threads_per_block,
                });
            }
            report.push(m.jit_attr.clone());
        }
        Ok(report)
    }
}
