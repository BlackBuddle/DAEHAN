// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Single GPU Hot Spine helpers for Dense (`experts_per_layer == 0`) `DHHOT002 v3` models
//! (`Llama`, `SmolLM2`, `Qwen2.5/3`, `Mistral`, `Gemma 2/3/4`) running `100%` on GPU VRAM
//! (`0` per-layer CPU `HostI8Matrix::matvec_f32`, `0` PCIe ping-pong, `0` `unsafe`).

use daehan_contract::{FfnKind, HotTensorDtypeV3};

use crate::composable_kernels::BUILTIN_GEGLU_F32_MODULE_ID;
use crate::port::{CortexError, DeviceBufferId, HotCortexPort, KernelArg, KernelLaunchSpec, MAX_BATCH_M};

use super::fused_epilogue::launch_fused_swiglu_q8_1_f32;
use super::gpu_sampler::{GpuParallelSampler, GpuSamplerParams, GpuSamplerStats16};
use super::q4_superblock_dp4a::launch_quantize_q8_1_f32;
use super::runtime::{
    hot_err, ExpertTensors, HotGpuModelRuntime, LayerAttentionTensors, PartialExpert, TensorRef,
};
use super::GpuFfnOp;

/// Constant passthrough logit (`+100.0f32`) uploaded once into `scratch.q_gate_passthrough` so
/// `GQA_ATTN_STEP_F32_PTX` evaluates `sigmoid(100.0) == 1.0f32` bit-exact when `q_gate_proj` is
/// absent (`None`), without modifying any PTX kernel or register budget.
pub const Q_GATE_PASSTHROUGH_F32: f32 = 100.0;

/// Dense FFN weight descriptors (`DenseGateProj`, `DenseUpProj`, `DenseDownProj` or GGUF native
/// `SharedExpertGate`/`Up`/`Down` when `experts_per_layer == 0`) quantized as `F32`, `I8RowScale`,
/// `IQ4_XS`, or `Q4_K`.
#[derive(Debug, Clone, Copy)]
pub(super) struct DenseFfnTensors {
    pub(super) gate: TensorRef,
    pub(super) up: TensorRef,
    pub(super) down: TensorRef,
}

impl DenseFfnTensors {
    #[inline]
    pub(super) fn need_post_norm_i8(&self) -> bool {
        self.gate.dtype == HotTensorDtypeV3::I8RowScale
            || self.up.dtype == HotTensorDtypeV3::I8RowScale
    }

    #[inline]
    pub(super) fn need_post_norm_q8_1(&self) -> bool {
        self.gate.q4_quant_kind().is_some() || self.up.q4_quant_kind().is_some()
    }
}

/// Validate per-layer MoE router vs Dense FFN descriptors (`experts_per_layer == 0` skips router
/// and accepts either `HotTensorRoleExt::Dense{Gate,Up,Down}Proj` or `SharedExpert{Gate,Up,Down}`).
pub(super) fn finish_layer_dense_and_router(
    experts_per_layer: usize,
    h_dim: usize,
    i_dim: usize,
    pl_router_gate: Option<TensorRef>,
    pl_dense: PartialExpert,
    pl_dense_any: bool,
    pl_shared: PartialExpert,
    pl_shared_any: bool,
    pl_shared_scalar_gate: Option<TensorRef>,
) -> Result<(Option<TensorRef>, Option<DenseFfnTensors>, Option<ExpertTensors>, Option<TensorRef>), CortexError> {
    if experts_per_layer == 0 {
        let exp = if pl_dense_any {
            pl_dense.finish(h_dim, i_dim)?
        } else if pl_shared_any {
            pl_shared.finish(h_dim, i_dim)?
        } else {
            return Err(hot_err(
                "dense layer missing DenseGateProj/DenseUpProj/DenseDownProj",
            ));
        };
        let dense = DenseFfnTensors {
            gate: exp.gate,
            up: exp.up,
            down: exp.down,
        };
        return Ok((None, Some(dense), None, None));
    }

    if pl_dense_any {
        return Err(hot_err("DenseFFN roles require experts_per_layer == 0"));
    }
    let router_gate = pl_router_gate.ok_or_else(|| hot_err("missing MoeRouterGate"))?;
    router_gate.require_linear(experts_per_layer, h_dim)?;
    let shared_expert = if pl_shared_any {
        Some(pl_shared.finish(h_dim, i_dim)?)
    } else {
        None
    };
    let shared_expert_scalar_gate = match pl_shared_scalar_gate {
        Some(sg) => {
            if shared_expert.is_none() {
                return Err(hot_err(
                    "SharedExpertScalarGate present without shared_expert",
                ));
            }
            sg.require_linear(1, h_dim)?;
            Some(sg)
        }
        None => None,
    };
    Ok((
        Some(router_gate),
        None,
        shared_expert,
        shared_expert_scalar_gate,
    ))
}

/// Populate `scratch.q_gate_passthrough` once at runtime init with `+100.0f32` (`sigmoid == 1.0`).
pub(super) fn init_q_gate_passthrough_buffer(
    cortex: &mut dyn HotCortexPort,
    scratch_buf: DeviceBufferId,
    q_gate_passthrough_off: usize,
    gqa_attn_dim: usize,
    host_byte_scratch: &mut [u8],
) -> Result<(), CortexError> {
    let elems = gqa_attn_dim.max(1);
    let bytes = elems * 4;
    if host_byte_scratch.len() < bytes {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let bits = Q_GATE_PASSTHROUGH_F32.to_le_bytes();
    for chunk in host_byte_scratch[..bytes].chunks_exact_mut(4) {
        chunk.copy_from_slice(&bits);
    }
    cortex.upload_device_buffer(scratch_buf, q_gate_passthrough_off, &host_byte_scratch[..bytes])
}

impl HotGpuModelRuntime {
    /// Returns `true` when this runtime executes a Dense (`experts_per_layer == 0`) model.
    #[inline]
    #[must_use]
    pub const fn is_dense_model(&self) -> bool {
        self.header.experts_per_layer == 0
    }

    /// Active Dense FFN activation kind (`DenseSwiGlu` or `DenseGeGlu`).
    #[inline]
    #[must_use]
    pub const fn dense_ffn_kind(&self) -> FfnKind {
        self.dense_ffn_kind
    }

    /// Configure the Dense FFN activation law (`DenseSwiGlu` for Llama/SmolLM2/Qwen3/Mistral,
    /// `DenseGeGlu` for Gemma 2/3/4) and update per-layer block configs accordingly.
    pub fn set_dense_ffn_kind(&mut self, kind: FfnKind) {
        self.dense_ffn_kind = kind;
        let gpu_ffn = match kind {
            FfnKind::DenseGeGlu => GpuFfnOp::DenseGeGlu,
            FfnKind::DenseSwiGlu => GpuFfnOp::DenseSwiGlu,
            FfnKind::SparseMoe => GpuFfnOp::SparseMoe,
        };
        for cfg in &mut self.layer_block_configs {
            if matches!(cfg.ffn, GpuFfnOp::DenseSwiGlu | GpuFfnOp::DenseGeGlu) {
                cfg.ffn = gpu_ffn;
            }
        }
    }

    /// Configure zero-centered `(1 + w)` `GemmaRMSNorm` for Dense models (`Gemma 2/3/4`).
    pub fn set_dense_zero_centered_rms_norm(&mut self, enabled: bool) {
        if self.header.experts_per_layer == 0 {
            self.zero_centered_rms_norm = enabled;
            for cfg in &mut self.layer_block_configs {
                cfg.zero_centered_rms_norm = enabled;
            }
        }
    }

    /// Detect the dominant weight quantization dtype of layer 0 for display/telemetry labels.
    #[must_use]
    pub fn detected_dense_weight_dtype(&self) -> HotTensorDtypeV3 {
        if let Some(layer) = self.layers.first() {
            if let Some(d) = layer.dense_ffn {
                return d.gate.dtype;
            }
            if let LayerAttentionTensors::Gqa { q_proj, .. } = layer.attn {
                return q_proj.dtype;
            }
        }
        HotTensorDtypeV3::I8RowScale
    }

    /// Returns `true` when layer 0 GQA has an explicit output sigmoid gate (`q_gate_proj`).
    #[must_use]
    pub fn has_q_gate_proj(&self) -> bool {
        self.layers.iter().any(|l| {
            matches!(
                l.attn,
                LayerAttentionTensors::Gqa {
                    q_gate_proj: Some(_),
                    ..
                }
            )
        })
    }

    /// Launch `RMSNorm` respecting `zero_centered_rms_norm` on Dense models while preserving
    /// exact unchanged `BUILTIN_RMSNORM_F32_MODULE_ID` dispatch on MoE models (`< 1 ns` check).
    #[inline]
    pub(super) fn launch_rmsnorm_respecting_mode(
        &self,
        cortex: &mut dyn HotCortexPort,
        x: (DeviceBufferId, usize),
        weight_off: usize,
        out: (DeviceBufferId, usize),
        dims: (u32, u32),
        eps: f32,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        if self.header.experts_per_layer == 0 && self.zero_centered_rms_norm {
            self.launch_rmsnorm_zero_centered_multihead(
                cortex, x.0, x.1, weight_off, out.0, out.1, dims.0, dims.1, eps, target_layer,
            )
        } else {
            self.launch_rmsnorm_multihead(
                cortex, x.0, x.1, weight_off, out.0, out.1, dims.0, dims.1, eps, target_layer,
            )
        }
    }

    /// Launch elementwise tanh-`GeGLU` (`gelu_tanh(gate) * up`) directly on GPU scratch.
    fn launch_geglu(
        &self,
        cortex: &mut dyn HotCortexPort,
        gate_off: usize,
        up_off: usize,
        out_off: usize,
        len: u32,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        let threads = 128u32;
        let blocks = len.max(1).div_ceil(threads);
        let spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_GEGLU_F32_MODULE_ID,
            blocks,
            threads,
            target_layer,
        );
        let args = [
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: gate_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: up_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: out_off,
            },
            KernelArg::U32(len),
        ];
        cortex.launch_kernel_with_args(&spec, &args)
    }

    /// Asynchronously execute Dense FFN (`DenseSwiGlu` or `DenseGeGlu`, quantized as `I8RowScale`,
    /// `IQ4_XS`, `Q4_K`, or `F32`) + residual add onto `scratch.hidden` (`0` host sync,
    /// `0` CPU matvec, `0` PCIe ping-pong).
    pub(super) fn enqueue_layer_dense_ffn_batch_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        layer_idx: usize,
        m_width: usize,
        pn_q8_1: Option<(usize, usize)>,
    ) -> Result<(), CortexError> {
        let dense = self.layers[layer_idx]
            .dense_ffn
            .ok_or_else(|| hot_err("missing DenseFfnTensors on dense layer"))?;
        let h_dim = self.header.hidden_dim as usize;
        let i_dim = self.header.intermediate_dim as usize;
        let target_layer = self.clamped_target_layer(cortex, layer_idx);

        let gate_base = self.scratch.fused_act_f32;
        let up_base = self.scratch.fused_act_f32 + MAX_BATCH_M * i_dim * 4;
        let act_base = self.scratch.fused_act_f32 + (2 * MAX_BATCH_M) * i_dim * 4;

        // 1. Batched Gate & Up projections (`[m_width, i_dim]`).
        self.launch_linear_batch_m4_with_q8_1(
            cortex,
            dense.gate,
            self.scratch.post_norm_batch,
            h_dim,
            self.scratch.post_norm_i8,
            self.scratch.post_norm_i8_stride,
            self.scratch.post_norm_scale,
            pn_q8_1,
            self.scratch_buf,
            gate_base,
            i_dim,
            m_width,
            target_layer,
        )?;
        self.launch_linear_batch_m4_with_q8_1(
            cortex,
            dense.up,
            self.scratch.post_norm_batch,
            h_dim,
            self.scratch.post_norm_i8,
            self.scratch.post_norm_i8_stride,
            self.scratch.post_norm_scale,
            pn_q8_1,
            self.scratch_buf,
            up_base,
            i_dim,
            m_width,
            target_layer,
        )?;

        // 2. Activation (`SwiGLU` / fused `SwiGLU+Q8_1` or `GeGLU`) + Down input quantization.
        let use_geglu = self.dense_ffn_kind == FfnKind::DenseGeGlu;
        let down_q8_1 = if !use_geglu
            && dense.down.q4_quant_kind().is_some()
            && i_dim >= 256
            && i_dim % 256 == 0
        {
            launch_fused_swiglu_q8_1_f32(
                cortex,
                self.scratch_buf,
                gate_base,
                self.scratch_buf,
                up_base,
                self.scratch_buf,
                self.scratch.q8_1_fused_act,
                i_dim,
                m_width,
                i_dim,
                self.scratch.q8_1_fused_act_stride,
                target_layer,
            )?;
            Some((
                self.scratch.q8_1_fused_act,
                self.scratch.q8_1_fused_act_stride,
            ))
        } else {
            if use_geglu {
                self.launch_geglu(
                    cortex,
                    gate_base,
                    up_base,
                    act_base,
                    (m_width * i_dim) as u32,
                    target_layer,
                )?;
            } else {
                self.launch_swiglu(
                    cortex,
                    gate_base,
                    up_base,
                    act_base,
                    (m_width * i_dim) as u32,
                    target_layer,
                )?;
            }
            if dense.down.dtype == HotTensorDtypeV3::I8RowScale {
                self.launch_batch_quantize_row_i8(
                    cortex,
                    act_base,
                    self.scratch.fused_act_i8,
                    self.scratch.fused_act_scale,
                    i_dim as u32,
                    m_width as u32,
                    i_dim as u32,
                    self.scratch.fused_act_i8_stride as u32,
                    target_layer,
                )?;
                None
            } else if dense.down.q4_quant_kind().is_some() {
                launch_quantize_q8_1_f32(
                    cortex,
                    self.scratch_buf,
                    act_base,
                    self.scratch_buf,
                    self.scratch.q8_1_fused_act,
                    i_dim,
                    m_width,
                    i_dim,
                    self.scratch.q8_1_fused_act_stride,
                    target_layer,
                )?;
                Some((
                    self.scratch.q8_1_fused_act,
                    self.scratch.q8_1_fused_act_stride,
                ))
            } else {
                None
            }
        };

        // 3. Batched Down projection (`[m_width, h_dim]` -> `scratch.attn_out`) + residual add.
        self.launch_linear_batch_m4_with_q8_1(
            cortex,
            dense.down,
            act_base,
            i_dim,
            self.scratch.fused_act_i8,
            self.scratch.fused_act_i8_stride,
            self.scratch.fused_act_scale,
            down_q8_1,
            self.scratch_buf,
            self.scratch.attn_out,
            h_dim,
            m_width,
            target_layer,
        )?;
        self.launch_residual_scale_add(
            cortex,
            self.scratch.hidden,
            self.scratch.attn_out,
            (m_width * h_dim) as u32,
            1.0,
            target_layer,
        )
    }

    /// Execute one full Dense layer (`Attention + RoPE + KV + Residual + PostNorm + Dense FFN +
    /// Residual`) 100% on GPU for `m_width in 1..=MAX_BATCH_M` tokens, skipping MoE router,
    /// Top-K, and slab lookups completely (`0` per-layer DtoH / PCIe ping-pong).
    pub fn run_dense_layer_batch_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        layer_idx: usize,
        base_pos: usize,
        m_width: usize,
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        if self.header.experts_per_layer != 0 {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let num_layers = self.header.num_layers as usize;
        if layer_idx >= num_layers {
            return Err(CortexError::LayerOutOfRange {
                layer_idx,
                num_layers,
            });
        }
        if m_width == 0
            || m_width > MAX_BATCH_M
            || base_pos.saturating_add(m_width) > self.max_seq_len()
        {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let pn_q8_1 = self.enqueue_layer_attn_and_post_norm_batch_on_device(
            cortex, layer_idx, base_pos, m_width,
        )?;
        self.enqueue_layer_dense_ffn_batch_on_device(cortex, layer_idx, m_width, pn_q8_1)
    }

    /// Execute all Dense layers (`0..num_layers`) 100% on GPU for `m_width in 1..=MAX_BATCH_M`
    /// tokens (`embed` upload -> all layers on VRAM -> `scratch.hidden` ready for `final_norm` +
    /// `lm_head` + `GpuParallelSampler`, `0` per-layer CPU round-trips).
    pub fn run_dense_forward_batch_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        embed_batch: &[&[f32]],
        pos_thw_batch: &[[u32; 3]],
        base_pos: usize,
        m_width: usize,
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        if self.header.experts_per_layer != 0 {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        if m_width == 0
            || m_width > MAX_BATCH_M
            || base_pos.saturating_add(m_width) > self.max_seq_len()
        {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        self.begin_token_batch_on_device(cortex, embed_batch, pos_thw_batch, m_width)?;
        let num_layers = self.header.num_layers as usize;
        for l in 0..num_layers {
            self.run_dense_layer_batch_on_device(cortex, l, base_pos, m_width)?;
        }
        Ok(())
    }

    /// Execute one full Dense token step (`embed -> all GPU layers -> final_norm -> lm_head`) and
    /// download `out_logits[..vocab_size]`.
    pub fn run_dense_token_forward_logits_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        token_id: u32,
        pos: usize,
        pos_thw: [u32; 3],
        embed_scratch: &mut [f32],
        out_logits: &mut [f32],
    ) -> Result<(), CortexError> {
        let h_dim = self.header.hidden_dim as usize;
        if embed_scratch.len() < h_dim {
            return Err(CortexError::OutputBufferTooSmall {
                got: embed_scratch.len(),
                min: h_dim,
            });
        }
        self.begin_token_hidden(token_id, &mut embed_scratch[..h_dim])?;
        let refs = [&embed_scratch[..h_dim]];
        self.run_dense_forward_batch_on_device(cortex, &refs, &[pos_thw], pos, 1)?;
        self.run_final_lm_head_on_device(cortex, out_logits)
    }

    /// Execute one full Dense token step (`embed -> all GPU layers -> final_norm -> lm_head ->
    /// GPU parallel sampler`) downloading ONLY `16 B` [`GpuSamplerStats16`] (`0` `FullLogits` DtoH).
    pub fn run_dense_token_forward_sample_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        sampler: &mut GpuParallelSampler,
        token_id: u32,
        pos: usize,
        pos_thw: [u32; 3],
        embed_scratch: &mut [f32],
        params: &GpuSamplerParams,
    ) -> Result<GpuSamplerStats16, CortexError> {
        let h_dim = self.header.hidden_dim as usize;
        if embed_scratch.len() < h_dim {
            return Err(CortexError::OutputBufferTooSmall {
                got: embed_scratch.len(),
                min: h_dim,
            });
        }
        self.begin_token_hidden(token_id, &mut embed_scratch[..h_dim])?;
        let refs = [&embed_scratch[..h_dim]];
        self.run_dense_forward_batch_on_device(cortex, &refs, &[pos_thw], pos, 1)?;
        let target_layer = self.enqueue_final_lm_head_logits_on_device(cortex)?;
        self.mask_invalid_device_logits(cortex)?;
        let (logits_buf, logits_off) = self.device_logits_buffer();
        sampler.sample_with_stats_from_device_logits(
            cortex,
            logits_buf,
            logits_off,
            params,
            target_layer,
        )
    }

    /// Apply `final_norm` to device-resident `scratch.hidden[0]` and download the normalized
    /// hidden state vector (`h_dim` floats, used for `embed_hidden_state` without `lm_head`).
    pub fn download_final_norm_single_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        out_norm: &mut [f32],
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        let h_dim = self.header.hidden_dim as usize;
        if out_norm.len() < h_dim {
            return Err(CortexError::OutputBufferTooSmall {
                got: out_norm.len(),
                min: h_dim,
            });
        }
        let target_layer = self.clamped_target_layer(cortex, 0);
        let rms_eps = self.header.rms_eps_f32();
        let fn_ref = self.final_norm.ok_or_else(|| hot_err("missing FinalNorm"))?;
        self.launch_rmsnorm_respecting_mode(
            cortex,
            (self.scratch_buf, self.scratch.hidden),
            fn_ref.data_offset,
            (self.scratch_buf, self.scratch.norm),
            (1, h_dim as u32),
            rms_eps,
            target_layer,
        )?;
        self.download_f32_from_scratch(cortex, self.scratch.norm, &mut out_norm[..h_dim])
    }
}
