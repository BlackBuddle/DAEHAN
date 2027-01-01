// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Composable `DHHOT002` v3 Native Inference Engine (`docs/INVARIANTS.md` Clauses 11–12; `0` `unsafe`):
//! - Generic `GQA Dense` (`Llama`, `Qwen2.5/3`, `Gemma`, `Mistral` via GPU `launch_dense_ffn_i8_step`
//!   with `64 MiB` elastic headroom awareness & CPU `eval_dense_ffn_i8_into` fallback).
//! - `Qwen4-35B-A3B` (`DHHOT002` v3 `HC4` fused GPU `launch_hc4_pre_mix_f32` /
//!   `launch_hc4_post_inject_f32` / `launch_hc4_final_collapse_f32` + `QSA` bounded `2048` indexer
//!   `launch_qsa_indexer_topk_f32` + `DHPLE001` `PleDirectStore` `Layer-0`-overlapped lookup +
//!   `DHSLAB02` `VQFF` `Q24.40` `i64` associative MoE + `1L MTP` `16K` shortlist drafting gated
//!   strictly by `HybridSamMtpGate` with `100%` lossless greedy parity).

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use daehan_contract::{
    compute_hot_tensor_payload_crc32c, compute_sol_pct, crc32c_update,
    validate_hot_weights_metadata, AttentionKind, ChannelMixerKind, ChatDialect, ChatTemplateKind,
    FfnKind, GpuPowerState, HotTensorDescriptor, HotTensorDtype, HotTensorDtypeV3, HotTensorRole,
    HotTensorRoleExt, HotTensorRoleV3, HotWeightsHeader, KvQuantMode, ModelArchSpec,
    NeuralGraphSpec, ResidualBusKind, ResidualKind, SequenceMixerKind, SpecWidthBucket,
    TurnTimingsReport, VisionWeightsHeader, DAEHAN_HOT_ABI_VERSION, DAEHAN_HOT_ABI_VERSION_V3,
    DAEHAN_HOT_MAGIC, HOT_LAYER_GLOBAL, HOT_TENSOR_DESCRIPTOR_SIZE, HOT_WEIGHTS_HEADER_SIZE,
    PLE_HEAD_DIM, PLE_TOTAL_HEADS,
};
use daehan_core::{
    build_universal_shortlist_for_tokenizer, check_stop_sequences,
    compute_free_vram_floor_mib_pct, compute_mrope_cos_sin_f32, deltanet_conv1d_silu_step_f32,
    f32_to_q24_40, format_chat_prompt, gated_deltanet_step_f32,
    gated_deltanet_step_sigmoid_f32_with_scratch, moe_top_k_weights_f32, parse_json,
    partial_mrope_inplace_f32, q24_40_to_f32, qsa_selected_token_count, quantize_row_symmetric_i8,
    safe_utf8_slice, sample_logits_extended_f32, sample_token_f32, sample_token_top_p_f32,
    swiglu_f32, BackendCapabilities, BackendKind, CausalSuffixAutomatonDrafter,
    ExtendedSamplingParams, HybridSamMtpGate, JsonValue, ModelDescriptor, OnlineCostRatioSpecGate,
    PlannerGeometry, PleRamCachePolicy, PromptLookupRing, ReclaimDecision, RgbImage, ShortlistCap,
    SpecDraftMode, StopMatchOutcome, TokenizerCodec, DEFAULT_VRAM_HEADROOM_PCT,
    MIN_VRAM_HEADROOM_PCT, MTP_1L_SHORTLIST_16K_DRAFT_MS, QWEN4_STEP_WCET_MS,
};
use daehan_cortex_gpu::{
    dense_ffn_elastic_headroom_bytes, launch_dense_ffn_i8_step,
    launch_dp4a_lm_head_shortlist_argmax_f32, launch_hc4_final_collapse_f32,
    launch_hc4_post_inject_f32, launch_hc4_pre_mix_f32, launch_mtp_combine_hidden_embed_f32,
    launch_qsa_indexer_topk_f32, load_builtin_hot_kernels, load_builtin_vision_kernels,
    open_hot_cortex_with_config, qsa_compress_k_block_f32, reduce_shortlist_argmax_partials,
    sigmoid_f32, CortexBackendKind, CortexPipelineConfig, DeviceBufferId, GpuFfnOp,
    GpuParallelSampler, GpuSamplerParams, HotCortexPort, HotGpuModelRuntime,
    PowerTransitionReport, PrefixStateSnapshot, VisionGpuModelRuntime,
    DEFAULT_LM_HEAD_SHORTLIST_ROWS, MAX_BATCH_M, MAX_LAYER_ACTIVATION_DMA_BYTES,
    MIN_LAYER_ACTIVATION_DMA_BYTES,
};
use daehan_slab::{
    eval_cold_expert_vq_ffn_slice, eval_dense_ffn_i8_into, DenseFfnScratch, DenseI8MatrixView,
    EpochSlabStore, LoadedSleepGeneration, LoadedSuperSlabGeneration, ModelArchSidecar,
    PleDirectStore, PleLookupStats, TokenEmbedCache, Vq165LutDispatcher, DEFAULT_PLE_FILENAME,
    MODEL_ARCH_SIDECAR_FILENAME,
};

use crate::inference::{
    read_host_meminfo_mib, BackgroundReclaimReport, HeterogeneousInferenceEngine,
    IncrementalUtf8StreamDecoder, InferenceTurnReport, PromptTurnOptions,
};
use crate::lm_head_lora::LmHeadLoraAdapter;
use crate::spec_t_gt_0::CompactGpuSamplerProvider;
use crate::universal_runtime::{UniversalGraphRuntime, UniversalGraphStateSnapshot};

/// Detailed runtime telemetry from [`ComposableV3Engine`] turns for verification and diagnostics.
#[derive(Debug, Clone, Default)]
pub struct ComposableV3Telemetry {
    pub dense_gpu_ffn_launches: u64,
    pub dense_cpu_ffn_fallbacks: u64,
    pub hc4_gpu_launches: u64,
    pub qsa_indexer_launches: u64,
    pub last_qsa_selected_tokens: usize,
    pub ple_lookups: u64,
    pub ple_cache_hits: u64,
    pub ple_cache_misses: u64,
    pub ple_sectors_read: u64,
    pub mtp_draft_launches: u64,
    pub mtp_drafts_proposed: u64,
    pub mtp_drafts_accepted: u64,
    pub sam_drafts_proposed: u64,
    pub sam_drafts_accepted: u64,
    pub prefix_cache_hits: u64,
    pub prefix_cache_reused_tokens: u64,
    pub prefix_cache_taint_blocks: u64,
    pub embed_cache_hit_rate: f64,
    pub embed_cache_miss_rate: f64,
}

/// Result of one [`ComposableV3Engine::generate_turn`] execution.
#[derive(Debug, Clone)]
pub struct ComposableTurnResult {
    pub prompt_tokens: usize,
    pub generated_ids: Vec<u32>,
    pub response_text: String,
    pub elapsed_ms: f64,
    pub finish_by_stop: bool,
    pub telemetry: ComposableV3Telemetry,
    pub first_token_logits: Vec<f32>,
}

#[derive(Clone)]
struct HostI8Matrix {
    weights_u8: Vec<u8>,
    scales_le: Vec<u8>,
    scales_f32: Vec<f32>,
    rows: usize,
    cols: usize,
}

impl HostI8Matrix {
    fn from_raw(rows: usize, cols: usize, weights_u8: Vec<u8>, scales_le: Vec<u8>) -> Self {
        let mut scales_f32 = Vec::with_capacity(rows);
        for r in 0..rows {
            let off = r * 4;
            scales_f32.push(f32::from_le_bytes([
                scales_le[off],
                scales_le[off + 1],
                scales_le[off + 2],
                scales_le[off + 3],
            ]));
        }
        Self {
            weights_u8,
            scales_le,
            scales_f32,
            rows,
            cols,
        }
    }

    fn as_view(&self) -> DenseI8MatrixView<'_> {
        DenseI8MatrixView {
            weights_u8: &self.weights_u8,
            row_scales_le: &self.scales_le,
            rows: self.rows,
            cols: self.cols,
        }
    }

    fn matvec_f32(&self, x: &[f32], out: &mut [f32]) {
        let mut x_i8 = vec![0i8; self.cols];
        let act_scale = quantize_row_symmetric_i8(&x[..self.cols], &mut x_i8);
        for r in 0..self.rows {
            let row = &self.weights_u8[r * self.cols..(r + 1) * self.cols];
            let mut acc: i32 = 0;
            for c in 0..self.cols {
                acc += i32::from(row[c] as i8) * i32::from(x_i8[c]);
            }
            out[r] = ((acc as f32) * self.scales_f32[r]) * act_scale;
        }
    }
}

struct GpuDenseFfnBuffers {
    gate_w: DeviceBufferId,
    gate_s: DeviceBufferId,
    up_w: DeviceBufferId,
    up_s: DeviceBufferId,
    down_w: DeviceBufferId,
    down_s: DeviceBufferId,
}

struct GpuHc4SublayerBuffers {
    norm_w: DeviceBufferId,
    w_down: DeviceBufferId,
    w_up: DeviceBufferId,
    w_inject: DeviceBufferId,
}

struct GpuHc4FinalBuffers {
    norm_w: DeviceBufferId,
    w_down: DeviceBufferId,
    w_up: DeviceBufferId,
}

struct GpuMtpBuffers {
    norm_embed_w: DeviceBufferId,
    norm_hidden_w: DeviceBufferId,
    fc_embed_w: DeviceBufferId,
    fc_hidden_w: DeviceBufferId,
    lm_head_w: DeviceBufferId,
    lm_head_s: DeviceBufferId,
    shortlist_ids: DeviceBufferId,
    shortlist_len: u32,
}

struct GpuComposableScratch {
    hidden: DeviceBufferId,
    norm_in: DeviceBufferId,
    x_i8: DeviceBufferId,
    x_scale: DeviceBufferId,
    act_f32: DeviceBufferId,
    act_i8: DeviceBufferId,
    act_scale: DeviceBufferId,
    ffn_out: DeviceBufferId,
    hc_streams: DeviceBufferId,
    hc_scratch: DeviceBufferId,
    hc_mixed: DeviceBufferId,
    hc_alpha: DeviceBufferId,
    hc_sub_out: DeviceBufferId,
    qsa_q: DeviceBufferId,
    qsa_k_blocks: DeviceBufferId,
    qsa_scores: DeviceBufferId,
    qsa_indices: DeviceBufferId,
    qsa_count: DeviceBufferId,
    mtp_embed: DeviceBufferId,
    mtp_out_multi: DeviceBufferId,
    mtp_scratch: DeviceBufferId,
    shortlist_logits: DeviceBufferId,
    shortlist_partials: DeviceBufferId,
}

struct V3LayerWeights {
    attn_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    // GQA / QSA
    q_proj: Option<HostI8Matrix>,
    q_gate_proj: Option<HostI8Matrix>,
    k_proj: Option<HostI8Matrix>,
    v_proj: Option<HostI8Matrix>,
    o_proj: Option<HostI8Matrix>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    // QSA indexer
    qsa_qk_proj: Option<HostI8Matrix>,
    qsa_q_norm: Option<Vec<f32>>,
    qsa_k_norm: Option<Vec<f32>>,
    // DeltaNet
    delta_qkv: Option<HostI8Matrix>,
    delta_conv1d: Option<Vec<f32>>,
    delta_z: Option<HostI8Matrix>,
    delta_b: Option<HostI8Matrix>,
    delta_a: Option<HostI8Matrix>,
    delta_a_log: Option<Vec<f32>>,
    delta_dt_bias: Option<Vec<f32>>,
    delta_gated_norm: Option<Vec<f32>>,
    delta_out: Option<HostI8Matrix>,
    // Dense FFN (CPU + GPU handles)
    dense_gate: Option<HostI8Matrix>,
    dense_up: Option<HostI8Matrix>,
    dense_down: Option<HostI8Matrix>,
    gpu_dense_ffn: Option<GpuDenseFfnBuffers>,
    // MoE
    router_gate: Option<HostI8Matrix>,
    shared_gate: Option<HostI8Matrix>,
    shared_up: Option<HostI8Matrix>,
    shared_down: Option<HostI8Matrix>,
    // HC4 (attn=0, ffn=1)
    gpu_hc4_attn: Option<GpuHc4SublayerBuffers>,
    gpu_hc4_ffn: Option<GpuHc4SublayerBuffers>,
    // PLE small projs (layer 1)
    ple_key_proj: Option<HostI8Matrix>,
    ple_value_proj: Option<HostI8Matrix>,
    ple_norm_key: Option<Vec<f32>>,
    ple_norm_query: Option<Vec<f32>>,
}

#[derive(Clone)]
struct LayerRuntimeState {
    // GQA / QSA KV cache: [seq_pos * kv_dim]
    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
    // QSA indexer key cache: [seq_pos * (qsa_heads * qsa_head_dim)]
    qsa_k_cache: Vec<f32>,
    // DeltaNet state
    conv_state: Vec<f32>,
    recurrent_state: Vec<f32>,
}

struct CompactVisionPrefixSnapshot {
    tokens: Vec<u32>,
    vis_tags: Vec<u64>,
    states: Vec<LayerRuntimeState>,
    ple: (u64, u64, usize),
    tainted: bool,
}

/// Internal compact composable `DHHOT002` v3 sub-backend (Dense GQA & compact synthetic fixtures)
/// owned exclusively inside [`UnifiedComposableEngine`].
struct CompactComposableBackend {
    header: HotWeightsHeader,
    sidecar: ModelArchSidecar,
    tokenizer: TokenizerCodec,
    valid_vocab_mask: Vec<bool>,
    cortex: Box<dyn HotCortexPort + Send>,
    token_embed_cache: TokenEmbedCache,
    final_norm: Vec<f32>,
    lm_head: HostI8Matrix,
    lm_head_lora: Option<LmHeadLoraAdapter>,
    layers: Vec<V3LayerWeights>,
    slab_store: Option<Arc<EpochSlabStore>>,
    ple_store: Option<PleDirectStore>,
    vision_path: Option<PathBuf>,
    vision_file_bytes: u64,
    vision_runtime: Option<VisionGpuModelRuntime>,
    vram_headroom_pct: f64,
    gpu_hc4_final: Option<GpuHc4FinalBuffers>,
    gpu_mtp: Option<GpuMtpBuffers>,
    gpu_scratch: GpuComposableScratch,
    allocated_gpu_bufs: Vec<DeviceBufferId>,
    states: Vec<LayerRuntimeState>,
    dense_cpu_scratch: DenseFfnScratch,
    lut_disp: Vq165LutDispatcher,
    max_seq_len: usize,
    pos: usize,
    rope_delta: i64,
    prev_tok1: u64,
    prev_tok2: u64,
    seg_pos: usize,
    sam: CausalSuffixAutomatonDrafter,
    hybrid_gate: HybridSamMtpGate,
    online_spec_gate: OnlineCostRatioSpecGate,
    prompt_lookup_ring: PromptLookupRing,
    kv_quant_mode: KvQuantMode,
    pending_extended_sampling: Option<ExtendedSamplingParams>,
    pending_allowed_token_ids: Vec<u32>,
    last_turn_timings: TurnTimingsReport,
    last_kv_free_pct: f32,
    speculative_enabled: bool,
    last_hidden_single: Vec<f32>,
    last_hidden_multi: Vec<f32>,
    telemetry: ComposableV3Telemetry,
    ple_needs_wake_expand: bool,
    turn_counter: u64,
    cached_prefix_tokens: Vec<u32>,
    cached_prefix_states: Option<Vec<LayerRuntimeState>>,
    cached_prefix_logits: Vec<f32>,
    cached_prefix_ple: (u64, u64, usize),
    cached_prefix_tainted: bool,
    cached_prefix_vis_tags: Vec<u64>,
    cached_vision_embed: Option<(u32, VisionWeightsHeader, daehan_core::VisionEncodedOutput)>,
    cached_vision_prefix: Option<CompactVisionPrefixSnapshot>,
}

impl Drop for CompactComposableBackend {
    fn drop(&mut self) {
        if let Some(mut vis) = self.vision_runtime.take() {
            let _ = vis.release(&mut *self.cortex);
        }
        for id in self.allocated_gpu_bufs.drain(..) {
            let _ = self.cortex.free_device_buffer(id);
        }
    }
}

fn bytes_to_f32_vec(raw: &[u8]) -> Vec<f32> {
    let n = raw.len() / 4;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let o = i * 4;
        out.push(f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]));
    }
    out
}

fn f32_slice_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn rmsnorm_with_mode(x: &[f32], w: &[f32], eps: f32, zero_centered: bool, out: &mut [f32]) {
    let n = x.len().min(w.len()).min(out.len());
    if n == 0 {
        return;
    }
    let mut sq = 0.0f64;
    for &v in &x[..n] {
        sq += f64::from(v) * f64::from(v);
    }
    let inv_rms = (1.0 / ((sq / (n as f64)) + f64::from(eps)).sqrt()) as f32;
    for i in 0..n {
        let scale = if zero_centered { 1.0 + w[i] } else { w[i] };
        out[i] = x[i] * inv_rms * scale;
    }
}

fn upload_new_buf(
    cortex: &mut dyn HotCortexPort,
    tracked: &mut Vec<DeviceBufferId>,
    bytes: &[u8],
) -> Result<DeviceBufferId, String> {
    let alloc_len = bytes.len().max(16);
    let id = cortex
        .alloc_device_buffer(alloc_len)
        .map_err(|e| format!("GPU alloc({alloc_len}) failed: {e}"))?;
    tracked.push(id);
    if !bytes.is_empty() {
        cortex
            .upload_device_buffer(id, 0, bytes)
            .map_err(|e| format!("GPU upload({} B) failed: {e}", bytes.len()))?;
    }
    Ok(id)
}

fn alloc_tracked_buf(
    cortex: &mut dyn HotCortexPort,
    tracked: &mut Vec<DeviceBufferId>,
    bytes: usize,
) -> Result<DeviceBufferId, String> {
    let alloc_len = bytes.max(16);
    let id = cortex
        .alloc_device_buffer(alloc_len)
        .map_err(|e| format!("GPU alloc({alloc_len}) failed: {e}"))?;
    tracked.push(id);
    Ok(id)
}

impl CompactComposableBackend {
    /// Load a `DHHOT002` `abi_version = 3` model directory (`model.daehan-hot`, `model_arch.json`,
    /// `tokenizer.json`, optional `model.daehan-slab`, optional `model.daehan-ple`) with Clause 8
    /// VRAM headroom floor.
    pub fn load_with_headroom(
        model_dir: &Path,
        prefer_sim: bool,
        max_seq_len: usize,
        vram_headroom_pct: f64,
    ) -> Result<Self, String> {
        if max_seq_len == 0 {
            return Err("max_seq_len must be >= 1".to_owned());
        }
        let vram_headroom_pct = if vram_headroom_pct.is_finite() {
            vram_headroom_pct.max(MIN_VRAM_HEADROOM_PCT)
        } else {
            MIN_VRAM_HEADROOM_PCT
        };

        let tok_path = model_dir.join("tokenizer.json");
        let tok_json = fs::read_to_string(&tok_path)
            .map_err(|e| format!("failed to read '{}': {e}", tok_path.display()))?;
        let tokenizer = TokenizerCodec::from_tokenizer_json(&tok_json)
            .map_err(|e| format!("failed to parse '{}': {e}", tok_path.display()))?;

        let sidecar_path = model_dir.join(MODEL_ARCH_SIDECAR_FILENAME);
        let sidecar_json = fs::read_to_string(&sidecar_path)
            .map_err(|e| format!("failed to read '{}': {e}", sidecar_path.display()))?;
        let sidecar = ModelArchSidecar::from_json(&sidecar_json)?;

        let hot_path = model_dir.join("model.daehan-hot");
        let mut hot_file = File::open(&hot_path)
            .map_err(|e| format!("failed to open '{}': {e}", hot_path.display()))?;
        let file_len = hot_file
            .metadata()
            .map_err(|e| format!("failed to stat '{}': {e}", hot_path.display()))?
            .len();
        if file_len < HOT_WEIGHTS_HEADER_SIZE as u64 {
            return Err(format!(
                "DHHOT002 v3 file '{}' shorter than 64B header ({file_len} B)",
                hot_path.display()
            ));
        }
        let mut hdr_buf = [0u8; HOT_WEIGHTS_HEADER_SIZE];
        hot_file
            .read_exact(&mut hdr_buf)
            .map_err(|e| format!("read DHHOT002 v3 header: {e}"))?;
        let preview = HotWeightsHeader::from_le_bytes(&hdr_buf);
        if preview.magic != DAEHAN_HOT_MAGIC || preview.abi_version != DAEHAN_HOT_ABI_VERSION_V3 {
            return Err(format!(
                "expected DHHOT002 abi_version=3 in '{}', got abi_version={}",
                hot_path.display(),
                preview.abi_version
            ));
        }
        let desc_bytes_u64 = u64::from(preview.tensor_count)
            .checked_mul(HOT_TENSOR_DESCRIPTOR_SIZE as u64)
            .ok_or_else(|| "DHHOT002 v3 descriptor table length overflow".to_owned())?;
        if desc_bytes_u64 > file_len.saturating_sub(HOT_WEIGHTS_HEADER_SIZE as u64) {
            return Err(format!(
                "DHHOT002 v3 descriptor table ({desc_bytes_u64} B) exceeds file length ({file_len} B)"
            ));
        }
        let desc_bytes_len = usize::try_from(desc_bytes_u64)
            .map_err(|_| "DHHOT002 v3 descriptor table overflows usize".to_owned())?;
        let mut desc_bytes = vec![0u8; desc_bytes_len];
        hot_file
            .read_exact(&mut desc_bytes)
            .map_err(|e| format!("read DHHOT002 v3 descriptors: {e}"))?;
        let (header, descriptors) = validate_hot_weights_metadata(file_len, &hdr_buf, &desc_bytes)
            .map_err(|e| format!("DHHOT002 v3 validation failed: {e}"))?;

        let read_desc_payload =
            |f: &mut File, d: &HotTensorDescriptor| -> Result<(Vec<u8>, Vec<u8>), String> {
                let mut data = vec![0u8; d.data_len as usize];
                f.seek(SeekFrom::Start(d.data_offset))
                    .map_err(|e| format!("seek payload: {e}"))?;
                f.read_exact(&mut data)
                    .map_err(|e| format!("read payload: {e}"))?;
                let mut scales = vec![0u8; d.scale_len as usize];
                if d.scale_len > 0 {
                    f.seek(SeekFrom::Start(d.scale_offset))
                        .map_err(|e| format!("seek scales: {e}"))?;
                    f.read_exact(&mut scales)
                        .map_err(|e| format!("read scales: {e}"))?;
                }
                let crc = compute_hot_tensor_payload_crc32c(&data, &scales);
                if crc != d.payload_crc32c {
                    return Err(format!(
                        "DHHOT002 v3 tensor CRC32C mismatch (layer={}, role={})",
                        d.layer_idx, d.role
                    ));
                }
                Ok((data, scales))
            };

        let num_layers = header.num_layers as usize;
        let h_dim = header.hidden_dim as usize;
        let i_dim = header.intermediate_dim as usize;
        let hc_count = usize::from(sidecar.spec.hc_count.max(1));
        let hc_lowrank = usize::from(sidecar.spec.hc_lowrank);
        let qsa_heads = usize::from(sidecar.qsa_indexer_heads.max(1));
        let qsa_hd = usize::from(sidecar.qsa_indexer_head_dim.max(1));

        let raw_act_bytes = (h_dim * 4)
            .div_ceil(MIN_LAYER_ACTIVATION_DMA_BYTES)
            .saturating_mul(MIN_LAYER_ACTIVATION_DMA_BYTES)
            .clamp(MIN_LAYER_ACTIVATION_DMA_BYTES, MAX_LAYER_ACTIVATION_DMA_BYTES);
        let pipe_cfg = CortexPipelineConfig::new(num_layers, raw_act_bytes)
            .map_err(|e| format!("invalid CortexPipelineConfig: {e}"))?;
        let mut cortex = open_hot_cortex_with_config(prefer_sim, pipe_cfg)
            .map_err(|e| format!("open HotCortexPort failed: {e}"))?;
        let _ = cortex
            .wake_p0_if_needed()
            .map_err(|e| format!("P0 wake failed: {e}"))?;
        load_builtin_hot_kernels(&mut *cortex)
            .map_err(|e| format!("load_builtin_hot_kernels failed: {e}"))?;

        let mut allocated_gpu_bufs: Vec<DeviceBufferId> = Vec::new();
        let mut token_embed_range: Option<(usize, usize)> = None;
        let mut final_norm: Option<Vec<f32>> = None;
        let mut lm_head: Option<HostI8Matrix> = None;

        let mut hc_final_norm: Option<Vec<u8>> = None;
        let mut hc_final_down: Option<Vec<u8>> = None;
        let mut hc_final_up: Option<Vec<u8>> = None;

        let mut mtp_norm_e: Option<Vec<u8>> = None;
        let mut mtp_norm_h: Option<Vec<u8>> = None;
        let mut mtp_fc_e: Option<Vec<u8>> = None;
        let mut mtp_fc_h: Option<Vec<u8>> = None;

        struct LayerAcc {
            attn_norm: Option<Vec<f32>>,
            post_attn_norm: Option<Vec<f32>>,
            q_proj: Option<HostI8Matrix>,
            q_gate_proj: Option<HostI8Matrix>,
            k_proj: Option<HostI8Matrix>,
            v_proj: Option<HostI8Matrix>,
            o_proj: Option<HostI8Matrix>,
            q_norm: Option<Vec<f32>>,
            k_norm: Option<Vec<f32>>,
            qsa_qk_proj: Option<HostI8Matrix>,
            qsa_q_norm: Option<Vec<f32>>,
            qsa_k_norm: Option<Vec<f32>>,
            delta_qkv: Option<HostI8Matrix>,
            delta_conv1d: Option<Vec<f32>>,
            delta_z: Option<HostI8Matrix>,
            delta_b: Option<HostI8Matrix>,
            delta_a: Option<HostI8Matrix>,
            delta_a_log: Option<Vec<f32>>,
            delta_dt_bias: Option<Vec<f32>>,
            delta_gated_norm: Option<Vec<f32>>,
            delta_out: Option<HostI8Matrix>,
            dense_gate: Option<HostI8Matrix>,
            dense_up: Option<HostI8Matrix>,
            dense_down: Option<HostI8Matrix>,
            router_gate: Option<HostI8Matrix>,
            shared_gate: Option<HostI8Matrix>,
            shared_up: Option<HostI8Matrix>,
            shared_down: Option<HostI8Matrix>,
            hc_raw: BTreeMap<u32, (Option<Vec<u8>>, Option<Vec<u8>>, Option<Vec<u8>>, Option<Vec<u8>>)>,
            ple_key_proj: Option<HostI8Matrix>,
            ple_value_proj: Option<HostI8Matrix>,
            ple_norm_key: Option<Vec<f32>>,
            ple_norm_query: Option<Vec<f32>>,
        }

        let mut accs: Vec<LayerAcc> = (0..num_layers)
            .map(|_| LayerAcc {
                attn_norm: None,
                post_attn_norm: None,
                q_proj: None,
                q_gate_proj: None,
                k_proj: None,
                v_proj: None,
                o_proj: None,
                q_norm: None,
                k_norm: None,
                qsa_qk_proj: None,
                qsa_q_norm: None,
                qsa_k_norm: None,
                delta_qkv: None,
                delta_conv1d: None,
                delta_z: None,
                delta_b: None,
                delta_a: None,
                delta_a_log: None,
                delta_dt_bias: None,
                delta_gated_norm: None,
                delta_out: None,
                dense_gate: None,
                dense_up: None,
                dense_down: None,
                router_gate: None,
                shared_gate: None,
                shared_up: None,
                shared_down: None,
                hc_raw: BTreeMap::new(),
                ple_key_proj: None,
                ple_value_proj: None,
                ple_norm_key: None,
                ple_norm_query: None,
            })
            .collect();

        for d in &descriptors {
            let role = d
                .role_v3_enum()
                .ok_or_else(|| format!("unknown DHHOT002 v3 role {}", d.role))?;
            if d.layer_idx == HOT_LAYER_GLOBAL
                && matches!(role, HotTensorRoleV3::Base(HotTensorRole::TokenEmbed))
            {
                if d.dtype_enum() != Some(HotTensorDtype::BF16) {
                    return Err("TokenEmbed expected BF16".to_owned());
                }
                let off = usize::try_from(d.data_offset)
                    .map_err(|_| "TokenEmbed data_offset overflow".to_owned())?;
                let len = usize::try_from(d.data_len)
                    .map_err(|_| "TokenEmbed data_len overflow".to_owned())?;
                token_embed_range = Some((off, len));
                continue;
            }
            let (data, scales) = read_desc_payload(&mut hot_file, d)?;
            let rows = d.rows as usize;
            let cols = d.cols as usize;

            if d.layer_idx == HOT_LAYER_GLOBAL {
                match role {
                    HotTensorRoleV3::Base(HotTensorRole::FinalNorm) => {
                        final_norm = Some(bytes_to_f32_vec(&data));
                    }
                    HotTensorRoleV3::Base(HotTensorRole::LmHead) => {
                        lm_head = Some(HostI8Matrix::from_raw(rows, cols, data, scales));
                    }
                    HotTensorRoleV3::Ext(HotTensorRoleExt::HcFinalNorm) => hc_final_norm = Some(data),
                    HotTensorRoleV3::Ext(HotTensorRoleExt::HcFinalMixDown) => hc_final_down = Some(data),
                    HotTensorRoleV3::Ext(HotTensorRoleExt::HcFinalMixUp) => hc_final_up = Some(data),
                    HotTensorRoleV3::Ext(HotTensorRoleExt::MtpPreNormEmbed) => mtp_norm_e = Some(data),
                    HotTensorRoleV3::Ext(HotTensorRoleExt::MtpPreNormHidden) => mtp_norm_h = Some(data),
                    HotTensorRoleV3::Ext(HotTensorRoleExt::MtpFcEmbed) => mtp_fc_e = Some(data),
                    HotTensorRoleV3::Ext(HotTensorRoleExt::MtpFcHidden) => mtp_fc_h = Some(data),
                    _ => {}
                }
            } else {
                let l = d.layer_idx as usize;
                let la = &mut accs[l];
                match role {
                    HotTensorRoleV3::Base(HotTensorRole::LayerAttnNorm) => {
                        la.attn_norm = Some(bytes_to_f32_vec(&data));
                    }
                    HotTensorRoleV3::Base(HotTensorRole::LayerPostAttnNorm) => {
                        la.post_attn_norm = Some(bytes_to_f32_vec(&data));
                    }
                    HotTensorRoleV3::Base(HotTensorRole::GqaQProj) => {
                        la.q_proj = Some(HostI8Matrix::from_raw(rows, cols, data, scales));
                    }
                    HotTensorRoleV3::Base(HotTensorRole::GqaQGateProj) => {
                        la.q_gate_proj = Some(HostI8Matrix::from_raw(rows, cols, data, scales));
                    }
                    HotTensorRoleV3::Base(HotTensorRole::GqaKProj) => {
                        la.k_proj = Some(HostI8Matrix::from_raw(rows, cols, data, scales));
                    }
                    HotTensorRoleV3::Base(HotTensorRole::GqaVProj) => {
                        la.v_proj = Some(HostI8Matrix::from_raw(rows, cols, data, scales));
                    }
                    HotTensorRoleV3::Base(HotTensorRole::GqaOProj) => {
                        la.o_proj = Some(HostI8Matrix::from_raw(rows, cols, data, scales));
                    }
                    HotTensorRoleV3::Base(HotTensorRole::GqaQNorm) => {
                        la.q_norm = Some(bytes_to_f32_vec(&data));
                    }
                    HotTensorRoleV3::Base(HotTensorRole::GqaKNorm) => {
                        la.k_norm = Some(bytes_to_f32_vec(&data));
                    }
                    HotTensorRoleV3::Base(HotTensorRole::DeltaInProjQkv) => {
                        la.delta_qkv = Some(HostI8Matrix::from_raw(rows, cols, data, scales));
                    }
                    HotTensorRoleV3::Base(HotTensorRole::DeltaConv1d) => {
                        la.delta_conv1d = Some(bytes_to_f32_vec(&data));
                    }
                    HotTensorRoleV3::Base(HotTensorRole::DeltaInProjZ) => {
                        la.delta_z = Some(HostI8Matrix::from_raw(rows, cols, data, scales));
                    }
                    HotTensorRoleV3::Base(HotTensorRole::DeltaInProjB) => {
                        la.delta_b = Some(HostI8Matrix::from_raw(rows, cols, data, scales));
                    }
                    HotTensorRoleV3::Base(HotTensorRole::DeltaInProjA) => {
                        la.delta_a = Some(HostI8Matrix::from_raw(rows, cols, data, scales));
                    }
                    HotTensorRoleV3::Base(HotTensorRole::DeltaALog) => {
                        la.delta_a_log = Some(bytes_to_f32_vec(&data));
                    }
                    HotTensorRoleV3::Base(HotTensorRole::DeltaDtBias) => {
                        la.delta_dt_bias = Some(bytes_to_f32_vec(&data));
                    }
                    HotTensorRoleV3::Base(HotTensorRole::DeltaGatedNorm) => {
                        la.delta_gated_norm = Some(bytes_to_f32_vec(&data));
                    }
                    HotTensorRoleV3::Base(HotTensorRole::DeltaOutProj) => {
                        la.delta_out = Some(HostI8Matrix::from_raw(rows, cols, data, scales));
                    }
                    HotTensorRoleV3::Base(HotTensorRole::MoeRouterGate) => {
                        la.router_gate = Some(HostI8Matrix::from_raw(rows, cols, data, scales));
                    }
                    HotTensorRoleV3::Base(HotTensorRole::SharedExpertGate) => {
                        la.shared_gate = Some(HostI8Matrix::from_raw(rows, cols, data, scales));
                    }
                    HotTensorRoleV3::Base(HotTensorRole::SharedExpertUp) => {
                        la.shared_up = Some(HostI8Matrix::from_raw(rows, cols, data, scales));
                    }
                    HotTensorRoleV3::Base(HotTensorRole::SharedExpertDown) => {
                        la.shared_down = Some(HostI8Matrix::from_raw(rows, cols, data, scales));
                    }
                    HotTensorRoleV3::Ext(HotTensorRoleExt::DenseGateProj) => {
                        la.dense_gate = Some(HostI8Matrix::from_raw(rows, cols, data, scales));
                    }
                    HotTensorRoleV3::Ext(HotTensorRoleExt::DenseUpProj) => {
                        la.dense_up = Some(HostI8Matrix::from_raw(rows, cols, data, scales));
                    }
                    HotTensorRoleV3::Ext(HotTensorRoleExt::DenseDownProj) => {
                        la.dense_down = Some(HostI8Matrix::from_raw(rows, cols, data, scales));
                    }
                    HotTensorRoleV3::Ext(HotTensorRoleExt::HcNorm) => {
                        la.hc_raw.entry(d.expert_id).or_default().0 = Some(data);
                    }
                    HotTensorRoleV3::Ext(HotTensorRoleExt::HcMixDown) => {
                        la.hc_raw.entry(d.expert_id).or_default().1 = Some(data);
                    }
                    HotTensorRoleV3::Ext(HotTensorRoleExt::HcMixUp) => {
                        la.hc_raw.entry(d.expert_id).or_default().2 = Some(data);
                    }
                    HotTensorRoleV3::Ext(HotTensorRoleExt::HcBlockInject) => {
                        la.hc_raw.entry(d.expert_id).or_default().3 = Some(data);
                    }
                    HotTensorRoleV3::Ext(HotTensorRoleExt::QsaIndexQkProj) => {
                        la.qsa_qk_proj = Some(HostI8Matrix::from_raw(rows, cols, data, scales));
                    }
                    HotTensorRoleV3::Ext(HotTensorRoleExt::QsaQLayerNorm) => {
                        la.qsa_q_norm = Some(bytes_to_f32_vec(&data));
                    }
                    HotTensorRoleV3::Ext(HotTensorRoleExt::QsaKLayerNorm) => {
                        la.qsa_k_norm = Some(bytes_to_f32_vec(&data));
                    }
                    HotTensorRoleV3::Ext(HotTensorRoleExt::PleKeyProj) => {
                        la.ple_key_proj = Some(HostI8Matrix::from_raw(rows, cols, data, scales));
                    }
                    HotTensorRoleV3::Ext(HotTensorRoleExt::PleValueProj) => {
                        la.ple_value_proj = Some(HostI8Matrix::from_raw(rows, cols, data, scales));
                    }
                    HotTensorRoleV3::Ext(HotTensorRoleExt::PleNormKey) => {
                        la.ple_norm_key = Some(bytes_to_f32_vec(&data));
                    }
                    HotTensorRoleV3::Ext(HotTensorRoleExt::PleNormQuery) => {
                        la.ple_norm_query = Some(bytes_to_f32_vec(&data));
                    }
                    _ => {}
                }
            }
        }

        let (embed_off, embed_len) =
            token_embed_range.ok_or("DHHOT002 v3 missing TokenEmbed")?;
        let token_embed_cache = TokenEmbedCache::from_mmap_range(
            &hot_path,
            embed_off,
            embed_len,
            header.vocab_size as usize,
            header.hidden_dim as usize,
        )
        .map_err(|e| format!("TokenEmbedCache::from_mmap_range failed: {e}"))?;
        let final_norm = final_norm.ok_or("DHHOT002 v3 missing FinalNorm")?;
        let lm_head = lm_head.ok_or("DHHOT002 v3 missing LmHead")?;

        // Upload HC4 final collapse buffers if present
        let gpu_hc4_final = if let (Some(n), Some(d), Some(u)) =
            (hc_final_norm, hc_final_down, hc_final_up)
        {
            Some(GpuHc4FinalBuffers {
                norm_w: upload_new_buf(&mut *cortex, &mut allocated_gpu_bufs, &n)?,
                w_down: upload_new_buf(&mut *cortex, &mut allocated_gpu_bufs, &d)?,
                w_up: upload_new_buf(&mut *cortex, &mut allocated_gpu_bufs, &u)?,
            })
        } else {
            None
        };

        // Upload 1L MTP + language-neutral 16K universal shortlist buffers (`0` `0..16384` slice!)
        let gpu_mtp = if let (Some(ne), Some(nh), Some(fe), Some(fh)) =
            (mtp_norm_e, mtp_norm_h, mtp_fc_e, mtp_fc_h)
        {
            let universal = build_universal_shortlist_for_tokenizer(
                &tokenizer,
                header.vocab_size as usize,
                ShortlistCap::Cap16K,
                None,
            );
            let shortlist_len = (universal.token_ids.len() as u32)
                .min(header.vocab_size)
                .min(DEFAULT_LM_HEAD_SHORTLIST_ROWS);
            let mut sl_bytes = Vec::with_capacity((shortlist_len as usize) * 4);
            for &tid in universal.token_ids.iter().take(shortlist_len as usize) {
                sl_bytes.extend_from_slice(&tid.to_le_bytes());
            }
            Some(GpuMtpBuffers {
                norm_embed_w: upload_new_buf(&mut *cortex, &mut allocated_gpu_bufs, &ne)?,
                norm_hidden_w: upload_new_buf(&mut *cortex, &mut allocated_gpu_bufs, &nh)?,
                fc_embed_w: upload_new_buf(&mut *cortex, &mut allocated_gpu_bufs, &fe)?,
                fc_hidden_w: upload_new_buf(&mut *cortex, &mut allocated_gpu_bufs, &fh)?,
                lm_head_w: upload_new_buf(
                    &mut *cortex,
                    &mut allocated_gpu_bufs,
                    &lm_head.weights_u8,
                )?,
                lm_head_s: upload_new_buf(
                    &mut *cortex,
                    &mut allocated_gpu_bufs,
                    &lm_head.scales_le,
                )?,
                shortlist_ids: upload_new_buf(&mut *cortex, &mut allocated_gpu_bufs, &sl_bytes)?,
                shortlist_len,
            })
        } else {
            None
        };

        // Upload per-layer Dense FFN (respecting 64 MiB elastic headroom) & HC4 GPU buffers
        let headroom_bytes = dense_ffn_elastic_headroom_bytes() as u64;
        let mut layers = Vec::with_capacity(num_layers);
        for la in accs {
            let gpu_dense_ffn = if let (Some(ref g), Some(ref u), Some(ref d)) =
                (&la.dense_gate, &la.dense_up, &la.dense_down)
            {
                let needed = (g.weights_u8.len()
                    + g.scales_le.len()
                    + u.weights_u8.len()
                    + u.scales_le.len()
                    + d.weights_u8.len()
                    + d.scales_le.len()) as u64;
                let free_vram = cortex.query_free_vram_bytes();
                if free_vram > headroom_bytes.saturating_add(needed) {
                    Some(GpuDenseFfnBuffers {
                        gate_w: upload_new_buf(&mut *cortex, &mut allocated_gpu_bufs, &g.weights_u8)?,
                        gate_s: upload_new_buf(&mut *cortex, &mut allocated_gpu_bufs, &g.scales_le)?,
                        up_w: upload_new_buf(&mut *cortex, &mut allocated_gpu_bufs, &u.weights_u8)?,
                        up_s: upload_new_buf(&mut *cortex, &mut allocated_gpu_bufs, &u.scales_le)?,
                        down_w: upload_new_buf(&mut *cortex, &mut allocated_gpu_bufs, &d.weights_u8)?,
                        down_s: upload_new_buf(&mut *cortex, &mut allocated_gpu_bufs, &d.scales_le)?,
                    })
                } else {
                    None
                }
            } else {
                None
            };

            let upload_hc = |raw: Option<(
                Option<Vec<u8>>,
                Option<Vec<u8>>,
                Option<Vec<u8>>,
                Option<Vec<u8>>,
            )>,
                             ctx: &mut dyn HotCortexPort,
                             tr: &mut Vec<DeviceBufferId>|
             -> Result<Option<GpuHc4SublayerBuffers>, String> {
                if let Some((Some(n), Some(wd), Some(wu), Some(wi))) = raw {
                    Ok(Some(GpuHc4SublayerBuffers {
                        norm_w: upload_new_buf(ctx, tr, &n)?,
                        w_down: upload_new_buf(ctx, tr, &wd)?,
                        w_up: upload_new_buf(ctx, tr, &wu)?,
                        w_inject: upload_new_buf(ctx, tr, &wi)?,
                    }))
                } else {
                    Ok(None)
                }
            };

            let mut hc_map = la.hc_raw;
            let gpu_hc4_attn = upload_hc(hc_map.remove(&0), &mut *cortex, &mut allocated_gpu_bufs)?;
            let gpu_hc4_ffn = upload_hc(hc_map.remove(&1), &mut *cortex, &mut allocated_gpu_bufs)?;

            layers.push(V3LayerWeights {
                attn_norm: la.attn_norm.ok_or("missing LayerAttnNorm")?,
                post_attn_norm: la.post_attn_norm.ok_or("missing LayerPostAttnNorm")?,
                q_proj: la.q_proj,
                q_gate_proj: la.q_gate_proj,
                k_proj: la.k_proj,
                v_proj: la.v_proj,
                o_proj: la.o_proj,
                q_norm: la.q_norm,
                k_norm: la.k_norm,
                qsa_qk_proj: la.qsa_qk_proj,
                qsa_q_norm: la.qsa_q_norm,
                qsa_k_norm: la.qsa_k_norm,
                delta_qkv: la.delta_qkv,
                delta_conv1d: la.delta_conv1d,
                delta_z: la.delta_z,
                delta_b: la.delta_b,
                delta_a: la.delta_a,
                delta_a_log: la.delta_a_log,
                delta_dt_bias: la.delta_dt_bias,
                delta_gated_norm: la.delta_gated_norm,
                delta_out: la.delta_out,
                dense_gate: la.dense_gate,
                dense_up: la.dense_up,
                dense_down: la.dense_down,
                gpu_dense_ffn,
                router_gate: la.router_gate,
                shared_gate: la.shared_gate,
                shared_up: la.shared_up,
                shared_down: la.shared_down,
                gpu_hc4_attn,
                gpu_hc4_ffn,
                ple_key_proj: la.ple_key_proj,
                ple_value_proj: la.ple_value_proj,
                ple_norm_key: la.ple_norm_key,
                ple_norm_query: la.ple_norm_query,
            });
        }

        // Allocate reusable GPU scratch buffers for Dense FFN, HC4, QSA indexer, 1L MTP & 16K shortlist.
        let hc_flat = hc_count * h_dim;
        let max_blocks = max_seq_len.div_ceil(usize::from(sidecar.spec.qsa_compress_ratio.max(1))).max(4);
        let shortlist_cap = (header.vocab_size as usize).min(DEFAULT_LM_HEAD_SHORTLIST_ROWS as usize).max(4);
        let gpu_scratch = GpuComposableScratch {
            hidden: alloc_tracked_buf(&mut *cortex, &mut allocated_gpu_bufs, h_dim * 4)?,
            norm_in: alloc_tracked_buf(&mut *cortex, &mut allocated_gpu_bufs, h_dim * 4)?,
            x_i8: alloc_tracked_buf(&mut *cortex, &mut allocated_gpu_bufs, h_dim.max(16))?,
            x_scale: alloc_tracked_buf(&mut *cortex, &mut allocated_gpu_bufs, 16)?,
            act_f32: alloc_tracked_buf(&mut *cortex, &mut allocated_gpu_bufs, i_dim * 4)?,
            act_i8: alloc_tracked_buf(&mut *cortex, &mut allocated_gpu_bufs, i_dim.max(16))?,
            act_scale: alloc_tracked_buf(&mut *cortex, &mut allocated_gpu_bufs, 16)?,
            ffn_out: alloc_tracked_buf(&mut *cortex, &mut allocated_gpu_bufs, h_dim * 4)?,
            hc_streams: alloc_tracked_buf(&mut *cortex, &mut allocated_gpu_bufs, hc_flat * 4)?,
            hc_scratch: alloc_tracked_buf(
                &mut *cortex,
                &mut allocated_gpu_bufs,
                (hc_flat + hc_lowrank.max(16)) * 4,
            )?,
            hc_mixed: alloc_tracked_buf(&mut *cortex, &mut allocated_gpu_bufs, h_dim * 4)?,
            hc_alpha: alloc_tracked_buf(&mut *cortex, &mut allocated_gpu_bufs, hc_count * 4)?,
            hc_sub_out: alloc_tracked_buf(&mut *cortex, &mut allocated_gpu_bufs, h_dim * 4)?,
            qsa_q: alloc_tracked_buf(&mut *cortex, &mut allocated_gpu_bufs, qsa_heads * qsa_hd * 4)?,
            qsa_k_blocks: alloc_tracked_buf(
                &mut *cortex,
                &mut allocated_gpu_bufs,
                max_blocks * qsa_hd * 4,
            )?,
            qsa_scores: alloc_tracked_buf(&mut *cortex, &mut allocated_gpu_bufs, max_blocks * 4)?,
            qsa_indices: alloc_tracked_buf(&mut *cortex, &mut allocated_gpu_bufs, max_seq_len * 4)?,
            qsa_count: alloc_tracked_buf(&mut *cortex, &mut allocated_gpu_bufs, 16)?,
            mtp_embed: alloc_tracked_buf(&mut *cortex, &mut allocated_gpu_bufs, h_dim * 4)?,
            mtp_out_multi: alloc_tracked_buf(&mut *cortex, &mut allocated_gpu_bufs, hc_flat * 4)?,
            mtp_scratch: alloc_tracked_buf(
                &mut *cortex,
                &mut allocated_gpu_bufs,
                (h_dim + hc_flat) * 4,
            )?,
            shortlist_logits: alloc_tracked_buf(&mut *cortex, &mut allocated_gpu_bufs, shortlist_cap * 4)?,
            shortlist_partials: alloc_tracked_buf(&mut *cortex, &mut allocated_gpu_bufs, 128 * 16)?,
        };

        // Optional DHSLAB02 for SparseMoe models (`Qwen4`, `Mixtral`) — single-path file-backed mmap!
        let slab_store = if sidecar.spec.ffn_kind == FfnKind::SparseMoe {
            let slab_path = model_dir.join("model.daehan-slab");
            let warm_slab_budget_bytes: usize = if prefer_sim {
                0
            } else {
                let (_tot_mib, avail_mib) = read_host_meminfo_mib();
                let keep_mib = (avail_mib - 6144.0).max(0.0) as u64;
                usize::try_from(keep_mib.saturating_mul(1024 * 1024)).unwrap_or(0)
            };
            let gen = LoadedSuperSlabGeneration::from_file_with_warm_budget(
                &slab_path,
                warm_slab_budget_bytes,
            )
            .map_err(|e| format!("invalid DHSLAB02 '{}': {e}", slab_path.display()))?;
            Some(Arc::new(EpochSlabStore::new(gen, 16)))
        } else {
            None
        };

        // Optional DHPLE001 `PleDirectStore` (bounded <= min(2 GiB, 25% free RAM) W-TinyLFU + O_DIRECT)
        let ple_store = if sidecar.spec.has_ple {
            let ple_path = model_dir.join(DEFAULT_PLE_FILENAME);
            if ple_path.is_file() {
                let (ram_total_mib, ram_avail_mib) = read_host_meminfo_mib();
                let fixed_rss_mib = 1024.0;
                let used_other_mib = (ram_total_mib - ram_avail_mib - fixed_rss_mib).max(0.0);
                let store = PleDirectStore::open_read_only(
                    &ple_path,
                    cfg!(target_os = "linux") && !prefer_sim,
                    ram_total_mib,
                    fixed_rss_mib,
                    used_other_mib,
                    None,
                )
                .map_err(|e| format!("PleDirectStore::open_read_only('{}') failed: {e}", ple_path.display()))?;
                Some(store)
            } else {
                None
            }
        } else {
            None
        };

        let kv_dim = header.gqa_kv_dim();
        let d_conv_dim = header.delta_conv_dim();
        let conv_k = header.conv_kernel_dim as usize;
        let d_v_heads = header.delta_num_v_heads as usize;
        let d_hd = header.delta_head_dim as usize;
        let states: Vec<LayerRuntimeState> = (0..num_layers)
            .map(|_| LayerRuntimeState {
                k_cache: vec![0.0f32; max_seq_len * kv_dim],
                v_cache: vec![0.0f32; max_seq_len * kv_dim],
                qsa_k_cache: vec![0.0f32; max_seq_len * qsa_heads * qsa_hd],
                conv_state: vec![0.0f32; conv_k.saturating_sub(1) * d_conv_dim],
                recurrent_state: vec![0.0f32; d_v_heads * d_hd * d_hd],
            })
            .collect();

        let dense_cpu_scratch = DenseFfnScratch::new(h_dim, i_dim)
            .map_err(|e| format!("DenseFfnScratch::new failed: {e}"))?;
        let mtp_available = gpu_mtp.is_some();
        let valid_vocab_mask: Vec<bool> = (0..(header.vocab_size as usize))
            .map(|id| tokenizer.contains_id(id as u32))
            .collect();

        Ok(Self {
            header,
            sidecar,
            tokenizer,
            valid_vocab_mask,
            cortex,
            token_embed_cache,
            final_norm,
            lm_head,
            lm_head_lora: None,
            layers,
            slab_store,
            ple_store,
            vision_path: {
                let vp = model_dir.join("model.daehan-vis");
                if vp.is_file() { Some(vp) } else { None }
            },
            vision_file_bytes: {
                let vp = model_dir.join("model.daehan-vis");
                fs::metadata(&vp).map(|m| m.len()).unwrap_or(0)
            },
            vision_runtime: None,
            vram_headroom_pct,
            gpu_hc4_final,
            gpu_mtp,
            gpu_scratch,
            allocated_gpu_bufs,
            states,
            dense_cpu_scratch,
            lut_disp: Vq165LutDispatcher::new(),
            max_seq_len,
            pos: 0,
            rope_delta: 0,
            prev_tok1: 0,
            prev_tok2: 0,
            seg_pos: 0,
            sam: CausalSuffixAutomatonDrafter::new(),
            hybrid_gate: HybridSamMtpGate::new(mtp_available, MTP_1L_SHORTLIST_16K_DRAFT_MS),
            online_spec_gate: OnlineCostRatioSpecGate::new(),
            prompt_lookup_ring: PromptLookupRing::new(),
            kv_quant_mode: KvQuantMode::RhtInt8,
            pending_extended_sampling: None,
            pending_allowed_token_ids: Vec::new(),
            last_turn_timings: TurnTimingsReport::default(),
            last_kv_free_pct: 100.0,
            speculative_enabled: true,
            last_hidden_single: vec![0.0f32; h_dim],
            last_hidden_multi: vec![0.0f32; hc_flat],
            telemetry: ComposableV3Telemetry::default(),
            ple_needs_wake_expand: false,
            turn_counter: 0,
            cached_prefix_tokens: Vec::new(),
            cached_prefix_states: None,
            cached_prefix_logits: Vec::new(),
            cached_prefix_ple: (0, 0, 0),
            cached_prefix_tainted: false,
            cached_prefix_vis_tags: Vec::new(),
            cached_vision_embed: None,
            cached_vision_prefix: None,
        })
    }

    #[must_use]
    pub const fn has_vision_encoder(&self) -> bool {
        self.vision_runtime.is_some() || self.vision_path.is_some()
    }

    #[must_use]
    pub fn allocated_device_bytes(&self) -> u64 {
        self.cortex.allocated_device_bytes()
    }

    /// Explicitly free ALL tracked GPU device buffers (including `vision_runtime`) before
    /// unloading or cross-family hot-swap (`0 B` VRAM leak invariant).
    pub fn release_gpu_resources(&mut self) -> Result<u64, String> {
        self.cached_vision_embed = None;
        self.cached_vision_prefix = None;
        let mut first_err: Option<String> = None;
        if let Some(mut vis) = self.vision_runtime.take() {
            if let Err(e) = vis.release(&mut *self.cortex) {
                first_err = Some(format!(
                    "CompactComposableBackend::vision_runtime.release failed: {e}"
                ));
            }
        }
        for id in self.allocated_gpu_bufs.drain(..) {
            if let Err(e) = self.cortex.free_device_buffer(id) {
                if first_err.is_none() {
                    first_err = Some(format!(
                        "CompactComposableBackend::free_device_buffer failed: {e}"
                    ));
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(self.cortex.allocated_device_bytes())
    }

    #[must_use]
    pub fn last_hidden_single(&self) -> &[f32] {
        &self.last_hidden_single
    }

    #[must_use]
    pub fn is_slab_file_backed(&self) -> bool {
        self.slab_store
            .as_ref()
            .and_then(|s| s.acquire_reader().ok())
            .and_then(|r| r.generation().map(|g| g.is_file_backed()))
            .unwrap_or(false)
    }

    /// Execute background reclamation (cold slab `MADV_DONTNEED` + `DHPLE001` RAM shrink + prefix drop).
    pub fn apply_background_reclaim(
        &mut self,
        dec: &ReclaimDecision,
    ) -> Result<BackgroundReclaimReport, String> {
        let mut slab_reclaimed = false;
        if dec.madvise_slab_dontneed {
            if let Some(ref s) = self.slab_store {
                slab_reclaimed = s
                    .reclaim_active_cold_pages()
                    .map_err(|e| format!("ComposableV3Engine reclaim_active_cold_pages: {e}"))?;
            }
            if dec.reason == "explicit_ipc_reclaim"
                || dec.reason == "psi_critical_clamp"
                || dec.reason.contains("ram")
            {
                self.cached_prefix_tokens.clear();
                self.cached_prefix_states = None;
                self.cached_prefix_logits.clear();
                self.cached_prefix_tainted = false;
                self.cached_prefix_vis_tags.clear();
                self.cached_vision_prefix = None;
            }
        }
        if let Some(target_mib) = dec.ple_target_mib {
            if let Some(ple) = self.ple_store.as_mut() {
                let _ = ple.resize_to_budget_mib(target_mib).map_err(|e| {
                    format!("ComposableV3Engine PleDirectStore::resize_to_budget_mib({target_mib}): {e}")
                })?;
                self.ple_needs_wake_expand = true;
            }
        }
        let vram_free_mib = self.cortex.query_free_vram_bytes() as f64 / (1024.0 * 1024.0);
        let (_, mem_available_mib) = read_host_meminfo_mib();
        let (ple_slots_after, ple_bytes_after) = self.ple_store.as_ref().map_or((0, 0), |p| {
            (p.active_cache_slots(), p.allocated_cache_bytes())
        });
        Ok(BackgroundReclaimReport {
            triggered: dec.release_vram_chunks
                || dec.madvise_slab_dontneed
                || dec.ple_target_mib.is_some(),
            reason: dec.reason,
            vq_chunks_before: 0,
            vq_chunks_after: 0,
            mtp_vq_chunks_after: 0,
            slab_reclaimed,
            ple_slots_after,
            ple_bytes_after,
            vram_free_mib,
            mem_available_mib,
        })
    }

    pub fn reclaim_memory_now(&mut self) -> Result<BackgroundReclaimReport, String> {
        let dec = ReclaimDecision {
            release_vram_chunks: true,
            madvise_slab_dontneed: true,
            ple_target_mib: Some(0.0),
            reason: "explicit_ipc_reclaim",
        };
        self.apply_background_reclaim(&dec)
    }

    pub fn clear_prefix_cache(&mut self) {
        self.cached_prefix_tokens.clear();
        self.cached_prefix_states = None;
        self.cached_prefix_logits.clear();
        self.cached_prefix_vis_tags.clear();
        self.cached_vision_embed = None;
        self.cached_vision_prefix = None;
    }

    #[must_use]
    pub fn arch_spec(&self) -> &ModelArchSpec {
        &self.sidecar.spec
    }

    #[must_use]
    pub fn header(&self) -> &HotWeightsHeader {
        &self.header
    }

    #[must_use]
    pub fn backend_kind(&self) -> CortexBackendKind {
        self.cortex.backend_kind()
    }

    #[must_use]
    pub fn telemetry(&self) -> &ComposableV3Telemetry {
        &self.telemetry
    }

    pub fn set_speculative_enabled(&mut self, enabled: bool) {
        self.speculative_enabled = enabled;
    }

    #[must_use]
    pub const fn kv_quant_mode(&self) -> KvQuantMode {
        self.kv_quant_mode
    }

    pub fn set_kv_quant_mode(&mut self, mode: KvQuantMode) -> Result<(), String> {
        self.kv_quant_mode = mode;
        self.clear_prefix_cache();
        Ok(())
    }

    pub fn set_pending_extended_sampling(&mut self, params: Option<ExtendedSamplingParams>) {
        self.pending_extended_sampling = params;
    }

    pub fn set_pending_allowed_token_ids(&mut self, allowed: &[u32]) {
        self.pending_allowed_token_ids.clear();
        self.pending_allowed_token_ids.extend_from_slice(allowed);
    }

    #[must_use]
    pub fn tokenizer(&self) -> &TokenizerCodec {
        &self.tokenizer
    }

    #[must_use]
    pub const fn last_turn_timings(&self) -> TurnTimingsReport {
        self.last_turn_timings
    }

    #[must_use]
    pub const fn last_kv_free_pct(&self) -> f32 {
        self.last_kv_free_pct
    }

    /// Attach or detach an orthogonal PEFT `lm_head` LoRA adapter (`0 B` base weight mutation,
    /// `0.0` drift on all `L1..L_N` KV / `DeltaNet` caches).
    pub fn set_lm_head_lora(&mut self, adapter: Option<LmHeadLoraAdapter>) -> Result<(), String> {
        if let Some(ref lora) = adapter {
            let h_dim = self.header.hidden_dim as usize;
            let vocab_size = self.header.vocab_size as usize;
            if lora.hidden_dim() != h_dim || lora.vocab_size() != vocab_size {
                return Err(format!(
                    "lm_head LoRA shape mismatch: adapter is ({}, {}), model is ({}, {})",
                    lora.hidden_dim(),
                    lora.vocab_size(),
                    h_dim,
                    vocab_size
                ));
            }
        }
        self.lm_head_lora = adapter;
        self.clear_prefix_cache();
        Ok(())
    }

    /// Load and attach a PEFT `lm_head` LoRA adapter from a PEFT directory or `.safetensors` file.
    pub fn load_lm_head_lora(&mut self, path: &Path) -> Result<(), String> {
        let h_dim = self.header.hidden_dim as usize;
        let vocab_size = self.header.vocab_size as usize;
        let adapter = LmHeadLoraAdapter::load_from_path(path, h_dim, vocab_size)?;
        self.set_lm_head_lora(Some(adapter))
    }

    #[must_use]
    pub const fn has_lm_head_lora(&self) -> bool {
        self.lm_head_lora.is_some()
    }

    #[must_use]
    pub const fn lm_head_lora(&self) -> Option<&LmHeadLoraAdapter> {
        self.lm_head_lora.as_ref()
    }

    pub fn reset_kv_and_state(&mut self) {
        self.pos = 0;
        self.rope_delta = 0;
        self.prev_tok1 = u64::from(self.sidecar.eos_token_id);
        self.prev_tok2 = u64::from(self.sidecar.eos_token_id);
        self.seg_pos = 0;
        self.sam.clear();
        for st in &mut self.states {
            st.k_cache.fill(0.0);
            st.v_cache.fill(0.0);
            st.qsa_k_cache.fill(0.0);
            st.conv_state.fill(0.0);
            st.recurrent_state.fill(0.0);
        }
    }

    /// Return `(hit_rate, miss_rate)` of the bounded `<= 64 MiB` `TokenEmbed` hot cache.
    #[must_use]
    pub fn embed_cache_rates(&self) -> (f64, f64) {
        let st = self.token_embed_cache.stats();
        (st.hit_rate(), st.miss_rate())
    }

    fn embed_token(&mut self, token_id: u32, out: &mut [f32]) {
        let clamped = (token_id as usize).min((self.header.vocab_size as usize).saturating_sub(1));
        if self
            .token_embed_cache
            .lookup_row_f32_into(clamped as u32, out)
            .is_err()
        {
            out[..self.header.hidden_dim as usize].fill(0.0);
        }
        let (hr, mr) = self.embed_cache_rates();
        self.telemetry.embed_cache_hit_rate = hr;
        self.telemetry.embed_cache_miss_rate = mr;
    }

    fn eval_layer_attention(
        &mut self,
        layer_idx: usize,
        normed: &[f32],
        seq_pos: usize,
        mrope_pos_3d: [u32; 3],
        out_attn: &mut [f32],
    ) -> Result<(), String> {
        let attn_kind = self.sidecar.spec.layer_attention[layer_idx];
        let h_dim = self.header.hidden_dim as usize;
        let eps = self.header.rms_eps_f32();
        let zero_centered = self.sidecar.spec.gemma_rms_norm_offset;

        match attn_kind {
            AttentionKind::GatedDeltaNet => {
                let lw = &self.layers[layer_idx];
                let d_conv_dim = self.header.delta_conv_dim();
                let d_v_dim = self.header.delta_value_dim();
                let d_k_heads = self.header.delta_num_k_heads as usize;
                let d_v_heads = self.header.delta_num_v_heads as usize;
                let d_hd = self.header.delta_head_dim as usize;
                let conv_k = self.header.conv_kernel_dim as usize;

                let mut qkv = vec![0.0f32; d_conv_dim];
                lw.delta_qkv
                    .as_ref()
                    .ok_or("missing DeltaInProjQkv")?
                    .matvec_f32(normed, &mut qkv);
                let mut conv_out = vec![0.0f32; d_conv_dim];
                deltanet_conv1d_silu_step_f32(
                    &qkv,
                    lw.delta_conv1d.as_ref().ok_or("missing DeltaConv1d")?,
                    &mut self.states[layer_idx].conv_state,
                    d_conv_dim,
                    conv_k,
                    &mut conv_out,
                );
                let mut z = vec![0.0f32; d_v_dim];
                lw.delta_z
                    .as_ref()
                    .ok_or("missing DeltaInProjZ")?
                    .matvec_f32(normed, &mut z);
                let mut b_proj = vec![0.0f32; d_v_heads];
                lw.delta_b
                    .as_ref()
                    .ok_or("missing DeltaInProjB")?
                    .matvec_f32(normed, &mut b_proj);
                let mut a_proj = vec![0.0f32; d_v_heads];
                lw.delta_a
                    .as_ref()
                    .ok_or("missing DeltaInProjA")?
                    .matvec_f32(normed, &mut a_proj);

                let mut dn_out = vec![0.0f32; d_v_dim];
                if self.sidecar.spec.deltanet_output_gate_sigmoid {
                    let mut q_norm = vec![0.0f32; d_hd];
                    let mut k_norm = vec![0.0f32; d_hd];
                    let mut out_hv = vec![0.0f32; d_hd];
                    gated_deltanet_step_sigmoid_f32_with_scratch(
                        &conv_out,
                        &z,
                        &b_proj,
                        &a_proj,
                        lw.delta_a_log.as_ref().ok_or("missing DeltaALog")?,
                        lw.delta_dt_bias.as_ref().ok_or("missing DeltaDtBias")?,
                        lw.delta_gated_norm.as_ref().ok_or("missing DeltaGatedNorm")?,
                        &mut self.states[layer_idx].recurrent_state,
                        d_k_heads,
                        d_v_heads,
                        d_hd,
                        eps,
                        &mut dn_out,
                        &mut q_norm,
                        &mut k_norm,
                        &mut out_hv,
                    );
                } else {
                    gated_deltanet_step_f32(
                        &conv_out,
                        &z,
                        &b_proj,
                        &a_proj,
                        lw.delta_a_log.as_ref().ok_or("missing DeltaALog")?,
                        lw.delta_dt_bias.as_ref().ok_or("missing DeltaDtBias")?,
                        lw.delta_gated_norm.as_ref().ok_or("missing DeltaGatedNorm")?,
                        &mut self.states[layer_idx].recurrent_state,
                        d_k_heads,
                        d_v_heads,
                        d_hd,
                        eps,
                        &mut dn_out,
                    );
                }
                lw.delta_out
                    .as_ref()
                    .ok_or("missing DeltaOutProj")?
                    .matvec_f32(&dn_out, out_attn);
            }
            AttentionKind::Mla => {
                // Absorbed MLA latent cache path (`[c_kv || k_pe]` stored compactly in k_cache)
                let lw = &self.layers[layer_idx];
                let n_heads = self.header.num_heads as usize;
                let head_dim = self.header.head_dim as usize;
                let kv_dim = (self.header.num_kv_heads as usize) * head_dim;
                let q_dim = n_heads * head_dim;
                let rotary_dim = (self.header.rotary_dim as usize).min(head_dim).max(2);
                let qk_nope = head_dim.saturating_sub(rotary_dim).max(1);
                let kv_lora = kv_dim.saturating_sub(rotary_dim).max(1);
                let mut q = vec![0.0f32; q_dim];
                let mut kv_lat = vec![0.0f32; kv_dim];
                lw.q_proj
                    .as_ref()
                    .ok_or("MLA missing GqaQProj")?
                    .matvec_f32(normed, &mut q);
                lw.k_proj
                    .as_ref()
                    .ok_or("MLA missing GqaKProj (kv_a_proj)")?
                    .matvec_f32(normed, &mut kv_lat);
                let mut v_lat = vec![0.0f32; kv_dim];
                lw.v_proj
                    .as_ref()
                    .ok_or("MLA missing GqaVProj")?
                    .matvec_f32(normed, &mut v_lat);
                let rope_theta = self.header.rope_theta_f32();
                partial_mrope_inplace_f32(&mut q, n_heads, head_dim, rotary_dim, mrope_pos_3d, rope_theta);
                partial_mrope_inplace_f32(
                    &mut kv_lat,
                    self.header.num_kv_heads as usize,
                    head_dim,
                    rotary_dim,
                    mrope_pos_3d,
                    rope_theta,
                );
                self.states[layer_idx].k_cache[seq_pos * kv_dim..(seq_pos + 1) * kv_dim]
                    .copy_from_slice(&kv_lat);
                self.states[layer_idx].v_cache[seq_pos * kv_dim..(seq_pos + 1) * kv_dim]
                    .copy_from_slice(&v_lat);
                let cur_len = seq_pos + 1;
                let scale = 1.0f32 / ((qk_nope + rotary_dim) as f32).sqrt();
                let mut attn_concat = vec![0.0f32; q_dim];
                let mut scores = vec![0.0f32; cur_len];
                for h in 0..n_heads {
                    let q_h = &q[h * head_dim..(h + 1) * head_dim];
                    let mut max_s = f32::NEG_INFINITY;
                    for t in 0..cur_len {
                        let lat_t = &self.states[layer_idx].k_cache[t * kv_dim..(t + 1) * kv_dim];
                        let mut dot = 0.0f64;
                        for d in 0..head_dim.min(kv_lora) {
                            dot += f64::from(q_h[d]) * f64::from(lat_t[d]);
                        }
                        let sc = (dot as f32) * scale;
                        scores[t] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut sum = 0.0f64;
                    for sc in &mut scores {
                        let e = f64::from(*sc - max_s).exp();
                        *sc = e as f32;
                        sum += e;
                    }
                    let inv = if sum > 0.0 { (1.0 / sum) as f32 } else { 0.0 };
                    let out_h = &mut attn_concat[h * head_dim..(h + 1) * head_dim];
                    for t in 0..cur_len {
                        let w = scores[t] * inv;
                        let v_t = &self.states[layer_idx].v_cache[t * kv_dim..(t + 1) * kv_dim];
                        for d in 0..head_dim.min(kv_dim) {
                            out_h[d] += w * v_t[d];
                        }
                    }
                }
                lw.o_proj
                    .as_ref()
                    .ok_or("MLA missing GqaOProj")?
                    .matvec_f32(&attn_concat, out_attn);
            }
            AttentionKind::Gqa | AttentionKind::Qsa => {
                let lw = &self.layers[layer_idx];
                let n_heads = self.header.num_heads as usize;
                let n_kv_heads = self.header.num_kv_heads as usize;
                let head_dim = self.header.head_dim as usize;
                let rotary_dim = self.header.rotary_dim as usize;
                let q_dim = n_heads * head_dim;
                let kv_dim = n_kv_heads * head_dim;

                let mut q = vec![0.0f32; q_dim];
                let mut k = vec![0.0f32; kv_dim];
                let mut v = vec![0.0f32; kv_dim];
                lw.q_proj
                    .as_ref()
                    .ok_or("missing GqaQProj")?
                    .matvec_f32(normed, &mut q);
                lw.k_proj
                    .as_ref()
                    .ok_or("missing GqaKProj")?
                    .matvec_f32(normed, &mut k);
                lw.v_proj
                    .as_ref()
                    .ok_or("missing GqaVProj")?
                    .matvec_f32(normed, &mut v);

                let q_gate = if let Some(ref qgp) = lw.q_gate_proj {
                    let mut qg = vec![0.0f32; q_dim];
                    qgp.matvec_f32(normed, &mut qg);
                    Some(qg)
                } else {
                    None
                };

                if let (Some(ref qn), Some(ref kn)) = (&lw.q_norm, &lw.k_norm) {
                    let mut tmp = vec![0.0f32; head_dim];
                    for h in 0..n_heads {
                        let s = &mut q[h * head_dim..(h + 1) * head_dim];
                        rmsnorm_with_mode(s, qn, eps, zero_centered, &mut tmp);
                        s.copy_from_slice(&tmp);
                    }
                    for h in 0..n_kv_heads {
                        let s = &mut k[h * head_dim..(h + 1) * head_dim];
                        rmsnorm_with_mode(s, kn, eps, zero_centered, &mut tmp);
                        s.copy_from_slice(&tmp);
                    }
                }

                // Apply 3D Multimodal RoPE (`[p, p, p]` for text, `[t, h, w]` for vision grid tokens)
                let rope_theta = self.header.rope_theta_f32();
                partial_mrope_inplace_f32(
                    &mut q,
                    n_heads,
                    head_dim,
                    rotary_dim,
                    mrope_pos_3d,
                    rope_theta,
                );
                partial_mrope_inplace_f32(
                    &mut k,
                    n_kv_heads,
                    head_dim,
                    rotary_dim,
                    mrope_pos_3d,
                    rope_theta,
                );

                // Write into KV cache
                self.states[layer_idx].k_cache[seq_pos * kv_dim..(seq_pos + 1) * kv_dim]
                    .copy_from_slice(&k);
                self.states[layer_idx].v_cache[seq_pos * kv_dim..(seq_pos + 1) * kv_dim]
                    .copy_from_slice(&v);

                // Select active KV positions (exact-full for GQA or QSA L <= budget; GPU QSA indexer for QSA!)
                let cur_len = seq_pos + 1;
                let selected_positions: Vec<usize> = if attn_kind == AttentionKind::Qsa {
                    let qsa_h = usize::from(self.sidecar.qsa_indexer_heads.max(1));
                    let qsa_hd = usize::from(self.sidecar.qsa_indexer_head_dim.max(1));
                    let compress = usize::from(self.sidecar.spec.qsa_compress_ratio.max(1));
                    let budget = self.sidecar.spec.qsa_indexer_budget as usize;
                    let q_len = qsa_h * qsa_hd;

                    let mut idx_qk = vec![0.0f32; 2 * q_len];
                    if let Some(ref proj) = self.layers[layer_idx].qsa_qk_proj {
                        proj.matvec_f32(normed, &mut idx_qk);
                    }
                    let mut q_idx = idx_qk[0..q_len].to_vec();
                    if let Some(ref q_ln_w) = self.layers[layer_idx].qsa_q_norm {
                        let mut tmp_q = vec![0.0f32; qsa_hd];
                        for h in 0..qsa_h {
                            let s = &mut q_idx[h * qsa_hd..(h + 1) * qsa_hd];
                            rmsnorm_with_mode(s, q_ln_w, eps, zero_centered, &mut tmp_q);
                            s.copy_from_slice(&tmp_q);
                        }
                    }
                    let k_idx = &idx_qk[q_len..2 * q_len];
                    self.states[layer_idx].qsa_k_cache[seq_pos * q_len..(seq_pos + 1) * q_len]
                        .copy_from_slice(k_idx);

                    // Build compressed block keys (`[num_blocks, qsa_hd]`) and invoke GPU QSA indexer PTX!
                    let num_blocks = cur_len / compress;
                    let mut k_blocks = vec![0.0f32; num_blocks.max(1) * qsa_hd];
                    let default_kn = vec![0.0f32; qsa_hd];
                    let k_ln_w = self.layers[layer_idx]
                        .qsa_k_norm
                        .as_deref()
                        .unwrap_or(&default_kn);
                    let qsa_rdim = rotary_dim.min(qsa_hd);
                    let mut blk_cos = vec![1.0f32; (qsa_rdim / 2).max(1)];
                    let mut blk_sin = vec![0.0f32; (qsa_rdim / 2).max(1)];
                    for b in 0..num_blocks {
                        let start_t = b * compress;
                        let mut tok_block = vec![0.0f32; compress * qsa_hd];
                        for dt in 0..compress {
                            let t = start_t + dt;
                            let base = t * q_len;
                            tok_block[dt * qsa_hd..(dt + 1) * qsa_hd]
                                .copy_from_slice(&self.states[layer_idx].qsa_k_cache[base..base + qsa_hd]);
                        }
                        let st_u32 = start_t as u32;
                        compute_mrope_cos_sin_f32(
                            qsa_rdim,
                            [st_u32, st_u32, st_u32],
                            rope_theta,
                            &mut blk_cos,
                            &mut blk_sin,
                        );
                        let blk_vec = qsa_compress_k_block_f32(
                            &tok_block,
                            k_ln_w,
                            &blk_cos,
                            &blk_sin,
                            compress,
                            qsa_hd,
                            qsa_rdim,
                            eps,
                            zero_centered,
                        );
                        k_blocks[b * qsa_hd..(b + 1) * qsa_hd].copy_from_slice(&blk_vec);
                    }

                    self.cortex
                        .upload_device_buffer(self.gpu_scratch.qsa_q, 0, &f32_slice_to_le_bytes(&q_idx))
                        .map_err(|e| format!("QSA upload q failed: {e}"))?;
                    self.cortex
                        .upload_device_buffer(
                            self.gpu_scratch.qsa_k_blocks,
                            0,
                            &f32_slice_to_le_bytes(&k_blocks),
                        )
                        .map_err(|e| format!("QSA upload k_blocks failed: {e}"))?;

                    launch_qsa_indexer_topk_f32(
                        &mut *self.cortex,
                        self.gpu_scratch.qsa_q,
                        self.gpu_scratch.qsa_k_blocks,
                        self.gpu_scratch.qsa_scores,
                        self.gpu_scratch.qsa_indices,
                        self.gpu_scratch.qsa_count,
                        cur_len as u32,
                        qsa_h as u32,
                        qsa_hd as u32,
                        compress as u32,
                        budget as u32,
                    )
                    .map_err(|e| format!("launch_qsa_indexer_topk_f32 failed: {e}"))?;

                    let mut cnt_raw = [0u8; 4];
                    self.cortex
                        .download_device_buffer(self.gpu_scratch.qsa_count, 0, &mut cnt_raw)
                        .map_err(|e| format!("QSA download count failed: {e}"))?;
                    let got_count = u32::from_le_bytes(cnt_raw) as usize;
                    let expected_count = qsa_selected_token_count(cur_len, budget, compress, true);
                    let eff_count = got_count.min(cur_len).max(expected_count.min(cur_len));
                    let mut idx_raw = vec![0u8; eff_count.max(1) * 4];
                    self.cortex
                        .download_device_buffer(self.gpu_scratch.qsa_indices, 0, &mut idx_raw)
                        .map_err(|e| format!("QSA download indices failed: {e}"))?;
                    self.telemetry.qsa_indexer_launches += 1;
                    self.telemetry.last_qsa_selected_tokens = got_count;

                    let mut pos_list = Vec::with_capacity(got_count);
                    for i in 0..got_count.min(cur_len) {
                        let o = i * 4;
                        let idx = u32::from_le_bytes([
                            idx_raw[o],
                            idx_raw[o + 1],
                            idx_raw[o + 2],
                            idx_raw[o + 3],
                        ]) as usize;
                        if idx < cur_len {
                            pos_list.push(idx);
                        }
                    }
                    if pos_list.is_empty() {
                        (0..cur_len).collect()
                    } else {
                        pos_list
                    }
                } else {
                    (0..cur_len).collect()
                };

                // Compute GQA over selected positions
                let scale = 1.0f32 / (head_dim as f32).sqrt();
                let heads_per_kv = (n_heads / n_kv_heads).max(1);
                let mut attn_concat = vec![0.0f32; q_dim];
                let mut scores = vec![0.0f32; selected_positions.len()];
                for h in 0..n_heads {
                    let kv_h = h / heads_per_kv;
                    let q_h = &q[h * head_dim..(h + 1) * head_dim];
                    let mut max_s = f32::NEG_INFINITY;
                    for (si, &t) in selected_positions.iter().enumerate() {
                        let k_h = &self.states[layer_idx].k_cache
                            [t * kv_dim + kv_h * head_dim..t * kv_dim + (kv_h + 1) * head_dim];
                        let mut dot = 0.0f32;
                        for d in 0..head_dim {
                            dot += q_h[d] * k_h[d];
                        }
                        let sc = dot * scale;
                        scores[si] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut sum = 0.0f32;
                    for sc in &mut scores {
                        *sc = (*sc - max_s).exp();
                        sum += *sc;
                    }
                    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                    let out_h = &mut attn_concat[h * head_dim..(h + 1) * head_dim];
                    for (si, &t) in selected_positions.iter().enumerate() {
                        let w = scores[si] * inv;
                        let v_h = &self.states[layer_idx].v_cache
                            [t * kv_dim + kv_h * head_dim..t * kv_dim + (kv_h + 1) * head_dim];
                        for d in 0..head_dim {
                            out_h[d] += w * v_h[d];
                        }
                    }
                }
                if let Some(ref qg) = q_gate {
                    for i in 0..q_dim {
                        attn_concat[i] *= sigmoid_f32(qg[i]);
                    }
                }
                self.layers[layer_idx]
                    .o_proj
                    .as_ref()
                    .ok_or("missing GqaOProj")?
                    .matvec_f32(&attn_concat, out_attn);
            }
        }
        debug_assert_eq!(out_attn.len(), h_dim);
        Ok(())
    }

    fn eval_layer_ffn(
        &mut self,
        layer_idx: usize,
        hidden: &mut [f32],
        normed: &[f32],
        delta_out: &mut [f32],
    ) -> Result<(), String> {
        let h_dim = self.header.hidden_dim as usize;
        let i_dim = self.header.intermediate_dim as usize;
        let ffn_kind = self.sidecar.spec.ffn_kind;

        match ffn_kind {
            FfnKind::DenseSwiGlu | FfnKind::DenseGeGlu => {
                if let Some(ref gpu_ffn) = self.layers[layer_idx].gpu_dense_ffn {
                    let gpu_op = if ffn_kind == FfnKind::DenseGeGlu {
                        GpuFfnOp::DenseGeGlu
                    } else {
                        GpuFfnOp::DenseSwiGlu
                    };
                    // Upload zeroed hidden + normed input so we recover exact delta_out
                    let zeros = vec![0u8; h_dim * 4];
                    self.cortex
                        .upload_device_buffer(self.gpu_scratch.hidden, 0, &zeros)
                        .map_err(|e| format!("Dense FFN upload hidden: {e}"))?;
                    self.cortex
                        .upload_device_buffer(
                            self.gpu_scratch.norm_in,
                            0,
                            &f32_slice_to_le_bytes(normed),
                        )
                        .map_err(|e| format!("Dense FFN upload norm_in: {e}"))?;
                    launch_dense_ffn_i8_step(
                        &mut *self.cortex,
                        gpu_op,
                        self.gpu_scratch.hidden,
                        self.gpu_scratch.norm_in,
                        gpu_ffn.gate_w,
                        gpu_ffn.gate_s,
                        gpu_ffn.up_w,
                        gpu_ffn.up_s,
                        gpu_ffn.down_w,
                        gpu_ffn.down_s,
                        self.gpu_scratch.x_i8,
                        self.gpu_scratch.x_scale,
                        self.gpu_scratch.act_f32,
                        self.gpu_scratch.act_i8,
                        self.gpu_scratch.act_scale,
                        self.gpu_scratch.ffn_out,
                        h_dim as u32,
                        i_dim as u32,
                    )
                    .map_err(|e| format!("launch_dense_ffn_i8_step failed: {e}"))?;
                    let mut out_raw = vec![0u8; h_dim * 4];
                    self.cortex
                        .download_device_buffer(self.gpu_scratch.ffn_out, 0, &mut out_raw)
                        .map_err(|e| format!("Dense FFN download out: {e}"))?;
                    delta_out.copy_from_slice(&bytes_to_f32_vec(&out_raw));
                    self.telemetry.dense_gpu_ffn_launches += 1;
                } else {
                    let lw = &self.layers[layer_idx];
                    let g = lw.dense_gate.as_ref().ok_or("missing DenseGateProj")?;
                    let u = lw.dense_up.as_ref().ok_or("missing DenseUpProj")?;
                    let d = lw.dense_down.as_ref().ok_or("missing DenseDownProj")?;
                    eval_dense_ffn_i8_into(
                        ffn_kind,
                        &g.as_view(),
                        &u.as_view(),
                        &d.as_view(),
                        normed,
                        &mut self.dense_cpu_scratch,
                        delta_out,
                    )
                    .map_err(|e| format!("eval_dense_ffn_i8_into failed: {e}"))?;
                    self.telemetry.dense_cpu_ffn_fallbacks += 1;
                }
                for i in 0..h_dim {
                    hidden[i] += delta_out[i];
                }
            }
            FfnKind::SparseMoe => {
                let lw = &self.layers[layer_idx];
                let num_exp = self.header.experts_per_layer as usize;
                let top_k = self.header.active_top_k as usize;
                let mut router_logits = vec![0.0f32; num_exp];
                lw.router_gate
                    .as_ref()
                    .ok_or("missing MoeRouterGate")?
                    .matvec_f32(normed, &mut router_logits);
                let routed = moe_top_k_weights_f32(&router_logits, top_k);

                // Strictly associative Q24.40 i64 cross-tier accumulation (Clause 9)
                let mut q24_acc = vec![0i64; h_dim];
                if let Some(ref store) = self.slab_store {
                    let reader = store
                        .acquire_reader()
                        .map_err(|e| format!("slab acquire_reader: {e}"))?;
                    if let Some(gen) = reader.generation() {
                        let mut act_i8 = vec![0i8; h_dim];
                        let act_scale = quantize_row_symmetric_i8(normed, &mut act_i8);
                        let mut scratch_gate = vec![0.0f32; i_dim];
                        let mut scratch_up = vec![0.0f32; i_dim];
                        let mut scratch_act_i8 = vec![0i8; i_dim];
                        let mut exp_out = vec![0.0f32; h_dim];
                        for &(eid, weight) in &routed {
                            if let Some((_sub, slice)) = gen.layer_expert_slice(layer_idx, eid as u32)
                            {
                                let _ = eval_cold_expert_vq_ffn_slice(
                                    slice,
                                    &self.lut_disp,
                                    &act_i8,
                                    act_scale,
                                    &mut scratch_gate,
                                    &mut scratch_up,
                                    &mut scratch_act_i8,
                                    &mut exp_out,
                                )
                                .map_err(|e| format!("eval_cold_expert_vq_ffn_slice: {e}"))?;
                                for j in 0..h_dim {
                                    let (q_val, _) = f32_to_q24_40(exp_out[j] * weight);
                                    q24_acc[j] = q24_acc[j].saturating_add(q_val);
                                }
                            }
                        }
                    }
                }

                // Optional shared expert
                if let (Some(ref sg), Some(ref su), Some(ref sd)) =
                    (&lw.shared_gate, &lw.shared_up, &lw.shared_down)
                {
                    let mut g_v = vec![0.0f32; i_dim];
                    let mut u_v = vec![0.0f32; i_dim];
                    let mut act = vec![0.0f32; i_dim];
                    let mut sh_out = vec![0.0f32; h_dim];
                    sg.matvec_f32(normed, &mut g_v);
                    su.matvec_f32(normed, &mut u_v);
                    swiglu_f32(&g_v, &u_v, &mut act);
                    sd.matvec_f32(&act, &mut sh_out);
                    for j in 0..h_dim {
                        let (q_val, _) = f32_to_q24_40(sh_out[j]);
                        q24_acc[j] = q24_acc[j].saturating_add(q_val);
                    }
                }

                for j in 0..h_dim {
                    delta_out[j] = q24_40_to_f32(q24_acc[j]);
                    hidden[j] += delta_out[j];
                }
            }
        }
        Ok(())
    }

    /// Execute one full-model forward step for `token_id` at `seq_pos`, overlapping `DHPLE001`
    /// `PleDirectStore` lookup concurrently with Layer 0 when `has_ple` is enabled, and running
    /// GPU-fused `HC4` / `QSA` / `DenseFfn` kernels on `HotCortexPort`.
    fn forward_token_logits(&mut self, token_id: u32, seq_pos: usize) -> Result<Vec<f32>, String> {
        let p = ((seq_pos as i64) + self.rope_delta).max(0) as u32;
        self.forward_token_step(token_id, None, seq_pos, [p, p, p], true)
    }

    fn forward_token_step(
        &mut self,
        token_id: u32,
        embed_override: Option<&[f32]>,
        seq_pos: usize,
        mrope_pos_3d: [u32; 3],
        compute_logits: bool,
    ) -> Result<Vec<f32>, String> {
        let h_dim = self.header.hidden_dim as usize;
        let num_layers = self.header.num_layers as usize;
        let eps = self.header.rms_eps_f32();
        let zero_centered = self.sidecar.spec.gemma_rms_norm_offset;
        let is_hc4 = self.sidecar.spec.residual_kind == ResidualKind::HyperConnection4;
        let hc_count = usize::from(self.sidecar.spec.hc_count.max(1));
        let hc_lowrank = usize::from(self.sidecar.spec.hc_lowrank);
        let ple_target_layer = self.sidecar.spec.ple_layer_indices.first().copied().map(usize::from);

        let mut hidden = vec![0.0f32; h_dim];
        if let Some(vis_emb) = embed_override {
            if vis_emb.len() != h_dim {
                return Err(format!(
                    "vision embed dim {} != model hidden_dim {h_dim}",
                    vis_emb.len()
                ));
            }
            hidden.copy_from_slice(vis_emb);
        } else {
            self.embed_token(token_id, &mut hidden);
        }

        // Initialize 4-stream HC4 state `[C, H]` replicated from token embedding
        let mut hc_streams = if is_hc4 {
            let mut s = vec![0.0f32; hc_count * h_dim];
            for c in 0..hc_count {
                s[c * h_dim..(c + 1) * h_dim].copy_from_slice(&hidden);
            }
            s
        } else {
            Vec::new()
        };

        // Layer-0-overlapped PLE lookup: run PleDirectStore on a scoped thread while Layer 0 runs!
        let mut ple_vec = [0.0f32; PLE_TOTAL_HEADS * PLE_HEAD_DIM];
        let mut ple_stats_opt: Option<PleLookupStats> = None;

        let w_curr = u64::from(token_id);
        let w_prev1 = self.prev_tok1;
        let w_prev2 = self.prev_tok2;
        let seg_pos = self.seg_pos;

        // Run Layer 0 overlapped with DHPLE001 lookup (when PLE store is present).
        if let Some(mut ple_store) = self.ple_store.take() {
            let mut ple_res: Result<PleLookupStats, String> = Ok(PleLookupStats::default());
            let mut l0_res: Result<(), String> = Ok(());
            std::thread::scope(|scope| {
                let ple_handle = scope.spawn(|| {
                    ple_store
                        .lookup_token_ple_into(w_curr, w_prev1, w_prev2, seg_pos, &mut ple_vec)
                        .map_err(|e| format!("PleDirectStore lookup failed: {e}"))
                });
                // Layer 0 runs concurrently on the main thread while DHPLE001 gathers cold sectors!
                l0_res = self.run_single_layer(
                    0,
                    seq_pos,
                    mrope_pos_3d,
                    is_hc4,
                    hc_count,
                    hc_lowrank,
                    eps,
                    zero_centered,
                    &mut hidden,
                    &mut hc_streams,
                    None,
                );
                ple_res = ple_handle
                    .join()
                    .map_err(|_| "PLE worker thread panicked".to_owned())
                    .and_then(|r| r);
            });
            self.ple_store = Some(ple_store);
            l0_res?;
            let stats = ple_res?;
            self.telemetry.ple_lookups += 1;
            self.telemetry.ple_cache_hits += stats.cache_hits as u64;
            self.telemetry.ple_cache_misses += stats.cache_misses as u64;
            self.telemetry.ple_sectors_read += stats.sectors_read as u64;
            ple_stats_opt = Some(stats);
        } else if num_layers > 0 {
            self.run_single_layer(
                0,
                seq_pos,
                mrope_pos_3d,
                is_hc4,
                hc_count,
                hc_lowrank,
                eps,
                zero_centered,
                &mut hidden,
                &mut hc_streams,
                None,
            )?;
        }

        // Remaining layers `1..num_layers` (injecting overlapped PLE vector at `ple_target_layer`)
        for l in 1..num_layers {
            let ple_for_l = if ple_stats_opt.is_some() && ple_target_layer == Some(l) {
                Some(&ple_vec[..])
            } else {
                None
            };
            self.run_single_layer(
                l,
                seq_pos,
                mrope_pos_3d,
                is_hc4,
                hc_count,
                hc_lowrank,
                eps,
                zero_centered,
                &mut hidden,
                &mut hc_streams,
                ple_for_l,
            )?;
        }

        // Final HC4 collapse (`4xH -> H`) on GPU before FinalNorm + LmHead!
        if is_hc4 {
            self.last_hidden_multi = hc_streams.clone();
            if let Some(ref hc_fin) = self.gpu_hc4_final {
                self.cortex
                    .upload_device_buffer(
                        self.gpu_scratch.hc_streams,
                        0,
                        &f32_slice_to_le_bytes(&hc_streams),
                    )
                    .map_err(|e| format!("HC4 final upload: {e}"))?;
                launch_hc4_final_collapse_f32(
                    &mut *self.cortex,
                    self.gpu_scratch.hc_streams,
                    hc_fin.norm_w,
                    hc_fin.w_down,
                    hc_fin.w_up,
                    self.gpu_scratch.hc_scratch,
                    self.gpu_scratch.hc_mixed,
                    hc_count as u32,
                    h_dim as u32,
                    hc_lowrank as u32,
                    eps,
                    zero_centered,
                )
                .map_err(|e| format!("launch_hc4_final_collapse_f32 failed: {e}"))?;
                let mut raw = vec![0u8; h_dim * 4];
                self.cortex
                    .download_device_buffer(self.gpu_scratch.hc_mixed, 0, &mut raw)
                    .map_err(|e| format!("HC4 final download: {e}"))?;
                hidden = bytes_to_f32_vec(&raw);
                self.telemetry.hc4_gpu_launches += 1;
            } else {
                hidden.fill(0.0);
                let inv_c = 1.0 / (hc_count as f32);
                for c in 0..hc_count {
                    for i in 0..h_dim {
                        hidden[i] += hc_streams[c * h_dim + i] * inv_c;
                    }
                }
            }
        }

        self.last_hidden_single = hidden.clone();

        if !compute_logits {
            return Ok(Vec::new());
        }

        let mut final_normed = vec![0.0f32; h_dim];
        rmsnorm_with_mode(&hidden, &self.final_norm, eps, zero_centered, &mut final_normed);

        let vocab_size = self.header.vocab_size as usize;
        let mut logits = vec![0.0f32; vocab_size];
        self.lm_head.matvec_f32(&final_normed, &mut logits);
        if let Some(ref mut lora) = self.lm_head_lora {
            lora.apply_to_logits(&final_normed, &mut logits);
        }
        Ok(logits)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_single_layer(
        &mut self,
        l: usize,
        seq_pos: usize,
        mrope_pos_3d: [u32; 3],
        is_hc4: bool,
        hc_count: usize,
        hc_lowrank: usize,
        eps: f32,
        zero_centered: bool,
        hidden: &mut [f32],
        hc_streams: &mut [f32],
        ple_vec: Option<&[f32]>,
    ) -> Result<(), String> {
        let h_dim = self.header.hidden_dim as usize;
        let mut normed = vec![0.0f32; h_dim];
        let mut attn_out = vec![0.0f32; h_dim];
        let mut ffn_delta = vec![0.0f32; h_dim];

        // 1. Pre-Attention (HC4 GPU pre-mix or standard residual)
        if is_hc4 && self.layers[l].gpu_hc4_attn.is_some() {
            let hc = self.layers[l].gpu_hc4_attn.as_ref().unwrap();
            self.cortex
                .upload_device_buffer(
                    self.gpu_scratch.hc_streams,
                    0,
                    &f32_slice_to_le_bytes(hc_streams),
                )
                .map_err(|e| format!("HC4 attn upload: {e}"))?;
            launch_hc4_pre_mix_f32(
                &mut *self.cortex,
                self.gpu_scratch.hc_streams,
                hc.norm_w,
                hc.w_down,
                hc.w_up,
                hc.w_inject,
                self.gpu_scratch.hc_scratch,
                self.gpu_scratch.hc_mixed,
                self.gpu_scratch.hc_alpha,
                hc_count as u32,
                h_dim as u32,
                hc_lowrank as u32,
                eps,
                zero_centered,
            )
            .map_err(|e| format!("launch_hc4_pre_mix_f32(attn) failed: {e}"))?;
            let mut mixed_raw = vec![0u8; h_dim * 4];
            self.cortex
                .download_device_buffer(self.gpu_scratch.hc_mixed, 0, &mut mixed_raw)
                .map_err(|e| format!("HC4 attn download mixed: {e}"))?;
            hidden.copy_from_slice(&bytes_to_f32_vec(&mixed_raw));
            self.telemetry.hc4_gpu_launches += 1;
        }

        // Inject Layer-0-overlapped PLE modulation when active on this layer (`l == 1`)
        if let Some(ple) = ple_vec {
            if let (Some(ref kp), Some(ref vp)) =
                (&self.layers[l].ple_key_proj, &self.layers[l].ple_value_proj)
            {
                let mut pk = vec![0.0f32; h_dim];
                let mut pv = vec![0.0f32; h_dim];
                kp.matvec_f32(ple, &mut pk);
                vp.matvec_f32(ple, &mut pv);
                if let (Some(ref nk), Some(ref nq)) =
                    (&self.layers[l].ple_norm_key, &self.layers[l].ple_norm_query)
                {
                    let mut pk_n = vec![0.0f32; h_dim];
                    let mut h_n = vec![0.0f32; h_dim];
                    rmsnorm_with_mode(&pk, nk, eps, zero_centered, &mut pk_n);
                    rmsnorm_with_mode(hidden, nq, eps, zero_centered, &mut h_n);
                    for i in 0..h_dim {
                        let gate = sigmoid_f32(pk_n[i] * h_n[i]);
                        hidden[i] += gate * pv[i];
                    }
                } else {
                    for i in 0..h_dim {
                        hidden[i] += sigmoid_f32(pk[i]) * pv[i];
                    }
                }
            }
        }

        rmsnorm_with_mode(
            hidden,
            &self.layers[l].attn_norm,
            eps,
            zero_centered,
            &mut normed,
        );
        self.eval_layer_attention(l, &normed, seq_pos, mrope_pos_3d, &mut attn_out)?;

        if is_hc4 && self.layers[l].gpu_hc4_attn.is_some() {
            self.cortex
                .upload_device_buffer(
                    self.gpu_scratch.hc_sub_out,
                    0,
                    &f32_slice_to_le_bytes(&attn_out),
                )
                .map_err(|e| format!("HC4 attn upload sub_out: {e}"))?;
            launch_hc4_post_inject_f32(
                &mut *self.cortex,
                self.gpu_scratch.hc_streams,
                self.gpu_scratch.hc_sub_out,
                self.gpu_scratch.hc_alpha,
                self.gpu_scratch.hc_streams,
                hc_count as u32,
                h_dim as u32,
            )
            .map_err(|e| format!("launch_hc4_post_inject_f32(attn) failed: {e}"))?;
            let mut st_raw = vec![0u8; hc_count * h_dim * 4];
            self.cortex
                .download_device_buffer(self.gpu_scratch.hc_streams, 0, &mut st_raw)
                .map_err(|e| format!("HC4 attn download streams: {e}"))?;
            hc_streams.copy_from_slice(&bytes_to_f32_vec(&st_raw));
            self.telemetry.hc4_gpu_launches += 1;
        } else {
            for i in 0..h_dim {
                hidden[i] += attn_out[i];
            }
        }

        // 2. Pre-FFN (HC4 GPU pre-mix or standard residual)
        if is_hc4 && self.layers[l].gpu_hc4_ffn.is_some() {
            let hc = self.layers[l].gpu_hc4_ffn.as_ref().unwrap();
            self.cortex
                .upload_device_buffer(
                    self.gpu_scratch.hc_streams,
                    0,
                    &f32_slice_to_le_bytes(hc_streams),
                )
                .map_err(|e| format!("HC4 ffn upload: {e}"))?;
            launch_hc4_pre_mix_f32(
                &mut *self.cortex,
                self.gpu_scratch.hc_streams,
                hc.norm_w,
                hc.w_down,
                hc.w_up,
                hc.w_inject,
                self.gpu_scratch.hc_scratch,
                self.gpu_scratch.hc_mixed,
                self.gpu_scratch.hc_alpha,
                hc_count as u32,
                h_dim as u32,
                hc_lowrank as u32,
                eps,
                zero_centered,
            )
            .map_err(|e| format!("launch_hc4_pre_mix_f32(ffn) failed: {e}"))?;
            let mut mixed_raw = vec![0u8; h_dim * 4];
            self.cortex
                .download_device_buffer(self.gpu_scratch.hc_mixed, 0, &mut mixed_raw)
                .map_err(|e| format!("HC4 ffn download mixed: {e}"))?;
            hidden.copy_from_slice(&bytes_to_f32_vec(&mixed_raw));
            self.telemetry.hc4_gpu_launches += 1;
        }

        rmsnorm_with_mode(
            hidden,
            &self.layers[l].post_attn_norm,
            eps,
            zero_centered,
            &mut normed,
        );
        self.eval_layer_ffn(l, hidden, &normed, &mut ffn_delta)?;

        if is_hc4 && self.layers[l].gpu_hc4_ffn.is_some() {
            self.cortex
                .upload_device_buffer(
                    self.gpu_scratch.hc_sub_out,
                    0,
                    &f32_slice_to_le_bytes(&ffn_delta),
                )
                .map_err(|e| format!("HC4 ffn upload sub_out: {e}"))?;
            launch_hc4_post_inject_f32(
                &mut *self.cortex,
                self.gpu_scratch.hc_streams,
                self.gpu_scratch.hc_sub_out,
                self.gpu_scratch.hc_alpha,
                self.gpu_scratch.hc_streams,
                hc_count as u32,
                h_dim as u32,
            )
            .map_err(|e| format!("launch_hc4_post_inject_f32(ffn) failed: {e}"))?;
            let mut st_raw = vec![0u8; hc_count * h_dim * 4];
            self.cortex
                .download_device_buffer(self.gpu_scratch.hc_streams, 0, &mut st_raw)
                .map_err(|e| format!("HC4 ffn download streams: {e}"))?;
            hc_streams.copy_from_slice(&bytes_to_f32_vec(&st_raw));
            self.telemetry.hc4_gpu_launches += 1;
        }

        Ok(())
    }

    /// Execute GPU `1L MTP` (`launch_mtp_combine_hidden_embed_f32`) + `16K` Shortlist `dp4a` argmax
    /// (`launch_dp4a_lm_head_shortlist_argmax_f32`) to draft a speculative token.
    fn draft_mtp_shortlist_token(&mut self, committed_tok: u32) -> Result<Option<(u32, f32)>, String> {
        if self.gpu_mtp.is_none() {
            return Ok(None);
        }
        let h_dim = self.header.hidden_dim as usize;
        let hc_count = usize::from(self.sidecar.spec.hc_count.max(1));
        let eps = self.header.rms_eps_f32();
        let zero_centered = self.sidecar.spec.gemma_rms_norm_offset;

        let mut emb = vec![0.0f32; h_dim];
        self.embed_token(committed_tok, &mut emb);
        let Some(ref mtp) = self.gpu_mtp else {
            return Ok(None);
        };

        self.cortex
            .upload_device_buffer(self.gpu_scratch.mtp_embed, 0, &f32_slice_to_le_bytes(&emb))
            .map_err(|e| format!("MTP upload embed: {e}"))?;
        let hidden_multi = if self.last_hidden_multi.len() == hc_count * h_dim {
            self.last_hidden_multi.clone()
        } else {
            let mut m = vec![0.0f32; hc_count * h_dim];
            for c in 0..hc_count {
                m[c * h_dim..(c + 1) * h_dim].copy_from_slice(&self.last_hidden_single);
            }
            m
        };
        self.cortex
            .upload_device_buffer(
                self.gpu_scratch.hc_streams,
                0,
                &f32_slice_to_le_bytes(&hidden_multi),
            )
            .map_err(|e| format!("MTP upload hidden_multi: {e}"))?;

        launch_mtp_combine_hidden_embed_f32(
            &mut *self.cortex,
            self.gpu_scratch.mtp_embed,
            self.gpu_scratch.hc_streams,
            mtp.norm_embed_w,
            mtp.norm_hidden_w,
            mtp.fc_embed_w,
            mtp.fc_hidden_w,
            self.gpu_scratch.mtp_scratch,
            self.gpu_scratch.mtp_out_multi,
            hc_count as u32,
            h_dim as u32,
            eps,
            zero_centered,
        )
        .map_err(|e| format!("launch_mtp_combine_hidden_embed_f32 failed: {e}"))?;

        // Collapse fused multi-stream output to single `H` vector & run 16K shortlist dp4a argmax!
        let mut multi_raw = vec![0u8; hc_count * h_dim * 4];
        self.cortex
            .download_device_buffer(self.gpu_scratch.mtp_out_multi, 0, &mut multi_raw)
            .map_err(|e| format!("MTP download out_multi: {e}"))?;
        let multi_f32 = bytes_to_f32_vec(&multi_raw);
        let mut draft_h = vec![0.0f32; h_dim];
        let inv_c = 1.0 / (hc_count as f32);
        for c in 0..hc_count {
            for i in 0..h_dim {
                draft_h[i] += multi_f32[c * h_dim + i] * inv_c;
            }
        }
        let mut draft_normed = vec![0.0f32; h_dim];
        rmsnorm_with_mode(&draft_h, &self.final_norm, eps, zero_centered, &mut draft_normed);

        let mut act_i8 = vec![0i8; h_dim];
        let act_scale = quantize_row_symmetric_i8(&draft_normed, &mut act_i8);
        let act_u8: Vec<u8> = act_i8.iter().map(|&v| v as u8).collect();
        self.cortex
            .upload_device_buffer(self.gpu_scratch.x_i8, 0, &act_u8)
            .map_err(|e| format!("shortlist upload act_i8: {e}"))?;
        self.cortex
            .upload_device_buffer(self.gpu_scratch.x_scale, 0, &act_scale.to_le_bytes())
            .map_err(|e| format!("shortlist upload act_scale: {e}"))?;

        let grid_blocks = 4u32.min(mtp.shortlist_len.max(1));
        launch_dp4a_lm_head_shortlist_argmax_f32(
            &mut *self.cortex,
            mtp.lm_head_w,
            mtp.lm_head_s,
            self.gpu_scratch.x_i8,
            self.gpu_scratch.x_scale,
            mtp.shortlist_ids,
            self.gpu_scratch.shortlist_logits,
            self.gpu_scratch.shortlist_partials,
            self.header.vocab_size,
            mtp.shortlist_len,
            h_dim as u32,
            grid_blocks,
        )
        .map_err(|e| format!("launch_dp4a_lm_head_shortlist_argmax_f32 failed: {e}"))?;

        let mut part_raw = vec![0u8; (grid_blocks as usize) * 16];
        self.cortex
            .download_device_buffer(self.gpu_scratch.shortlist_partials, 0, &mut part_raw)
            .map_err(|e| format!("shortlist download partials: {e}"))?;
        self.telemetry.mtp_draft_launches += 1;
        Ok(decode_and_reduce_shortlist_partials(
            &part_raw,
            grid_blocks,
            self.header.vocab_size,
        ))
    }

    fn advance_ple_history(&mut self, tok: u32) {
        let tok_u64 = u64::from(tok);
        let eos_u64 = u64::from(self.sidecar.eos_token_id);
        if tok_u64 == eos_u64 {
            self.prev_tok2 = eos_u64;
            self.prev_tok1 = eos_u64;
            self.seg_pos = 0;
        } else {
            self.prev_tok2 = self.prev_tok1;
            self.prev_tok1 = tok_u64;
            self.seg_pos = self.seg_pos.saturating_add(1);
        }
    }

    /// Generate up to `max_new_tokens` with taint-isolated Prefix KV/`DeltaNet` reuse, wake PLE
    /// re-expansion, nucleus `top_p` + `seed` sampling, UTF-8-safe `stop_sequences`, and true
    /// per-token streaming.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_turn_with_options(
        &mut self,
        prompt_text: &str,
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        stop_sequences: &[String],
        seed: Option<u64>,
        tainted: bool,
        on_token: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool>,
    ) -> Result<ComposableTurnResult, String> {
        self.generate_multimodal_turn_with_options(
            prompt_text,
            &[],
            max_new_tokens,
            temperature,
            top_p,
            stop_sequences,
            seed,
            tainted,
            on_token,
        )
    }

    fn ensure_vision_loaded(&mut self) -> Result<(), String> {
        let _ = self
            .cortex
            .wake_p0_if_needed()
            .map_err(|e| format!("vision P0 wake failed: {e}"))?;
        if self.vision_runtime.is_some() {
            return Ok(());
        }
        let vp = self
            .vision_path
            .clone()
            .ok_or_else(|| "model directory has no model.daehan-vis (DHVIS001) encoder".to_owned())?;
        // Clause 8: Enforce free-VRAM safety headroom (`>= 12%`) BEFORE uploading vision encoder.
        let vram_total_mib = self.cortex.device_caps().total_vram_bytes as f64 / (1024.0 * 1024.0);
        let vram_free_mib = self.cortex.query_free_vram_bytes() as f64 / (1024.0 * 1024.0);
        let floor_mib = compute_free_vram_floor_mib_pct(vram_total_mib, self.vram_headroom_pct);
        let vis_mib = (self.vision_file_bytes as f64) / (1024.0 * 1024.0);
        if vram_total_mib > 0.0 && (vram_free_mib - vis_mib) < floor_mib {
            return Err(format!(
                "insufficient free VRAM for vision encoder ({vram_free_mib:.1} MiB free - {vis_mib:.1} MiB encoder < {floor_mib:.1} MiB Clause 8 headroom floor)"
            ));
        }
        load_builtin_vision_kernels(&mut *self.cortex)
            .map_err(|e| format!("load_builtin_vision_kernels failed: {e}"))?;
        let mut rt = VisionGpuModelRuntime::load_from_file(&mut *self.cortex, &vp)
            .map_err(|e| format!("VisionGpuModelRuntime::load_from_file failed: {e}"))?;
        if rt.header().out_hidden_size as usize != self.header.hidden_dim as usize {
            let out_h = rt.header().out_hidden_size;
            let _ = rt.release(&mut *self.cortex);
            return Err(format!(
                "vision out_hidden_size ({out_h}) != model hidden_dim ({})",
                self.header.hidden_dim
            ));
        }
        self.vision_runtime = Some(rt);
        Ok(())
    }

    /// Generate up to `max_new_tokens` for text or multi-image multimodal input using `DHVIS001`
    /// (`27L ViT`) + exact 3D spatial `MRoPE` (`[t, h, w]` + `rope_delta`) + image-CRC32C-keyed
    /// prefix-cache isolation.
    pub fn generate_multimodal_turn_with_options(
        &mut self,
        prompt_text: &str,
        images: &[RgbImage],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        stop_sequences: &[String],
        seed: Option<u64>,
        tainted: bool,
        mut on_token: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool>,
    ) -> Result<ComposableTurnResult, String> {
        if images.is_empty() {
            if let Some(mut vis) = self.vision_runtime.take() {
                let _ = vis.release(&mut *self.cortex);
            }
        }
        let t0 = Instant::now();
        if self.ple_needs_wake_expand {
            if let Some(ple) = self.ple_store.as_mut() {
                let (ram_total_mib, ram_avail_mib) = read_host_meminfo_mib();
                let fixed_rss_mib = 1024.0;
                let used_other_mib = (ram_total_mib - ram_avail_mib - fixed_rss_mib).max(0.0);
                let dec = PleRamCachePolicy::compute_budget(
                    ram_total_mib,
                    fixed_rss_mib,
                    used_other_mib,
                );
                let _ = ple.resize_to_budget_mib(dec.budget_mib).map_err(|e| {
                    format!("ComposableV3Engine wake PLE resize failed: {e}")
                })?;
            }
            self.ple_needs_wake_expand = false;
        }
        self.reset_kv_and_state();

        let h_dim = self.header.hidden_dim as usize;
        let vocab_size = self.header.vocab_size as usize;

        let img_crcs: Vec<u32> = images
            .iter()
            .map(|img| {
                let mut crc = crc32c_update(0, &(img.width as u32).to_le_bytes());
                crc = crc32c_update(crc, &(img.height as u32).to_le_bytes());
                crc = crc32c_update(crc, &img.data);
                crc.max(1)
            })
            .collect();

        let mut encoded_visions: Vec<daehan_core::VisionEncodedOutput> =
            Vec::with_capacity(images.len());
        let mut vis_start_id = daehan_contract::QWEN36_VISION_START_TOKEN_ID;
        let mut vis_end_id = daehan_contract::QWEN36_VISION_END_TOKEN_ID;
        let mut image_pad_id = daehan_contract::QWEN36_IMAGE_TOKEN_ID;
        if images.len() == 1 {
            if let Some((cached_crc, cached_hdr, ref cached_enc)) = self.cached_vision_embed {
                if cached_crc == img_crcs[0] {
                    vis_start_id = cached_hdr.vision_start_token_id;
                    vis_end_id = cached_hdr.vision_end_token_id;
                    image_pad_id = cached_hdr.image_token_id;
                    encoded_visions.push(cached_enc.clone());
                }
            }
        }
        if !images.is_empty() && encoded_visions.is_empty() {
            self.ensure_vision_loaded()?;
            let hdr = *self.vision_runtime.as_ref().expect("vision loaded").header();
            vis_start_id = hdr.vision_start_token_id;
            vis_end_id = hdr.vision_end_token_id;
            image_pad_id = hdr.image_token_id;
            let encode_res: Result<(), String> = if images.len() == 1 {
                let vis = self.vision_runtime.as_mut().expect("vision loaded");
                vis.encode_image_and_unload(&mut *self.cortex, &images[0])
                    .map_err(|e| {
                        format!("ComposableV3Engine vision encode_image_and_unload failed: {e}")
                    })
                    .and_then(|enc| {
                        if enc.out_hidden_size != h_dim {
                            Err(format!(
                                "vision out_hidden_size {} != model hidden_dim {h_dim}",
                                enc.out_hidden_size
                            ))
                        } else {
                            encoded_visions.push(enc);
                            Ok(())
                        }
                    })
            } else {
                let vis = self.vision_runtime.as_ref().expect("vision loaded");
                let mut res = Ok(());
                for img in images {
                    match vis.encode_image(&mut *self.cortex, img) {
                        Ok(enc) => {
                            if enc.out_hidden_size != h_dim {
                                res = Err(format!(
                                    "vision out_hidden_size {} != model hidden_dim {h_dim}",
                                    enc.out_hidden_size
                                ));
                                break;
                            }
                            encoded_visions.push(enc);
                        }
                        Err(e) => {
                            res = Err(format!("ComposableV3Engine vision encode failed: {e}"));
                            break;
                        }
                    }
                }
                res
            };
            let release_res = if let Some(mut vis) = self.vision_runtime.take() {
                vis.release(&mut *self.cortex)
                    .map_err(|e| format!("ComposableV3Engine vision release failed: {e}"))
            } else {
                Ok(())
            };
            encode_res?;
            release_res?;
            if images.len() == 1 && encoded_visions.len() == 1 {
                self.cached_vision_embed = Some((img_crcs[0], hdr, encoded_visions[0].clone()));
            }
        }

        let mut prompt_ids: Vec<u32> = Vec::new();
        let mut vis_slots: Vec<Option<(usize, usize)>> = Vec::new();
        let mut pos_3d_list: Vec<[u32; 3]> = Vec::new();
        let mut prompt_vis_tags: Vec<u64> = Vec::new();

        if encoded_visions.is_empty() {
            let base_ids = self.tokenizer.encode(prompt_text);
            let base_ids = if base_ids.is_empty() {
                vec![1u32]
            } else {
                base_ids
            };
            prompt_ids.reserve(base_ids.len());
            vis_slots.reserve(base_ids.len());
            pos_3d_list.reserve(base_ids.len());
            prompt_vis_tags.reserve(base_ids.len());
            for (i, &tid) in base_ids.iter().enumerate() {
                prompt_ids.push(tid);
                vis_slots.push(None);
                pos_3d_list.push([i as u32, i as u32, i as u32]);
                prompt_vis_tags.push(0);
            }
            self.rope_delta = 0;
        } else {
            let mut cur_pos: u32 = 0;
            let push_text_tok = |tid: u32,
                                 ids_out: &mut Vec<u32>,
                                 slots_out: &mut Vec<Option<(usize, usize)>>,
                                 pos_out: &mut Vec<[u32; 3]>,
                                 tags_out: &mut Vec<u64>,
                                 cpos: &mut u32| {
                ids_out.push(tid);
                slots_out.push(None);
                pos_out.push([*cpos, *cpos, *cpos]);
                tags_out.push(0);
                *cpos = cpos.saturating_add(1);
            };
            let push_text_str = |text: &str,
                                 tok: &TokenizerCodec,
                                 ids_out: &mut Vec<u32>,
                                 slots_out: &mut Vec<Option<(usize, usize)>>,
                                 pos_out: &mut Vec<[u32; 3]>,
                                 tags_out: &mut Vec<u64>,
                                 cpos: &mut u32| {
                if text.is_empty() {
                    return;
                }
                for tid in tok.encode(text) {
                    push_text_tok(tid, ids_out, slots_out, pos_out, tags_out, cpos);
                }
            };
            let push_img = |img_k: usize,
                            enc: &daehan_core::VisionEncodedOutput,
                            img_crc: u32,
                            ids_out: &mut Vec<u32>,
                            slots_out: &mut Vec<Option<(usize, usize)>>,
                            pos_out: &mut Vec<[u32; 3]>,
                            tags_out: &mut Vec<u64>,
                            cpos: &mut u32| {
                let start_p = *cpos;
                let mut patch_idx = 0usize;
                let safe_pad = if (image_pad_id as usize) < vocab_size {
                    image_pad_id
                } else {
                    0
                };
                let crc_hi = u64::from(img_crc.max(1)) << 32;
                for mh in 0..enc.merged_h {
                    for mw in 0..enc.merged_w {
                        ids_out.push(safe_pad);
                        slots_out.push(Some((img_k, patch_idx)));
                        pos_out.push([start_p, start_p + (mh as u32), start_p + (mw as u32)]);
                        tags_out.push(crc_hi | ((patch_idx as u64) + 1));
                        patch_idx += 1;
                    }
                }
                let stride = enc.grid_t.max(enc.merged_h).max(enc.merged_w).max(1) as u32;
                *cpos = start_p.saturating_add(stride);
            };

            const IMAGE_PAD_LIT: &str = "<|image_pad|>";
            const VIS_START_LIT: &str = "<|vision_start|>";
            const VIS_END_LIT: &str = "<|vision_end|>";

            let parts: Vec<&str> = prompt_text.split(IMAGE_PAD_LIT).collect();
            let splits = parts.len().saturating_sub(1);
            let k = splits.min(encoded_visions.len());
            let extra_prepend = encoded_visions.len() - k;

            let tail_joined = if k < splits {
                parts[k..].concat()
            } else {
                parts[k].to_owned()
            };

            let first_chunk_after = if extra_prepend > 0 {
                let insert_at = if let Some(p) = parts[0].find("<|im_start|>user\n") {
                    p + "<|im_start|>user\n".len()
                } else if let Some(p) = parts[0].find("<start_of_turn>user\n") {
                    p + "<start_of_turn>user\n".len()
                } else {
                    0
                };
                let (before_user, after_user) = parts[0].split_at(insert_at);
                push_text_str(
                    before_user,
                    &self.tokenizer,
                    &mut prompt_ids,
                    &mut vis_slots,
                    &mut pos_3d_list,
                    &mut prompt_vis_tags,
                    &mut cur_pos,
                );
                for img_k in 0..extra_prepend {
                    if (vis_start_id as usize) < vocab_size {
                        push_text_tok(
                            vis_start_id,
                            &mut prompt_ids,
                            &mut vis_slots,
                            &mut pos_3d_list,
                            &mut prompt_vis_tags,
                            &mut cur_pos,
                        );
                    }
                    push_img(
                        img_k,
                        &encoded_visions[img_k],
                        img_crcs[img_k],
                        &mut prompt_ids,
                        &mut vis_slots,
                        &mut pos_3d_list,
                        &mut prompt_vis_tags,
                        &mut cur_pos,
                    );
                    if (vis_end_id as usize) < vocab_size {
                        push_text_tok(
                            vis_end_id,
                            &mut prompt_ids,
                            &mut vis_slots,
                            &mut pos_3d_list,
                            &mut prompt_vis_tags,
                            &mut cur_pos,
                        );
                    }
                }
                push_text_str(
                    after_user,
                    &self.tokenizer,
                    &mut prompt_ids,
                    &mut vis_slots,
                    &mut pos_3d_list,
                    &mut prompt_vis_tags,
                    &mut cur_pos,
                );
                after_user
            } else {
                push_text_str(
                    parts[0],
                    &self.tokenizer,
                    &mut prompt_ids,
                    &mut vis_slots,
                    &mut pos_3d_list,
                    &mut prompt_vis_tags,
                    &mut cur_pos,
                );
                parts[0]
            };

            for i in 0..k {
                let img_k = extra_prepend + i;
                let prev_txt = if i == 0 { first_chunk_after } else { parts[i] };
                let next_txt = if i + 1 == k {
                    tail_joined.as_str()
                } else {
                    parts[i + 1]
                };
                if !prev_txt.ends_with(VIS_START_LIT) && (vis_start_id as usize) < vocab_size {
                    push_text_tok(
                        vis_start_id,
                        &mut prompt_ids,
                        &mut vis_slots,
                        &mut pos_3d_list,
                        &mut prompt_vis_tags,
                        &mut cur_pos,
                    );
                }
                push_img(
                    img_k,
                    &encoded_visions[img_k],
                    img_crcs[img_k],
                    &mut prompt_ids,
                    &mut vis_slots,
                    &mut pos_3d_list,
                    &mut prompt_vis_tags,
                    &mut cur_pos,
                );
                if !next_txt.starts_with(VIS_END_LIT) && (vis_end_id as usize) < vocab_size {
                    push_text_tok(
                        vis_end_id,
                        &mut prompt_ids,
                        &mut vis_slots,
                        &mut pos_3d_list,
                        &mut prompt_vis_tags,
                        &mut cur_pos,
                    );
                }
                push_text_str(
                    next_txt,
                    &self.tokenizer,
                    &mut prompt_ids,
                    &mut vis_slots,
                    &mut pos_3d_list,
                    &mut prompt_vis_tags,
                    &mut cur_pos,
                );
            }

            if prompt_ids.is_empty() {
                push_text_tok(
                    1,
                    &mut prompt_ids,
                    &mut vis_slots,
                    &mut pos_3d_list,
                    &mut prompt_vis_tags,
                    &mut cur_pos,
                );
            }
            self.rope_delta = (cur_pos as i64) - (prompt_ids.len() as i64);
        }

        let prompt_tokens = prompt_ids.len();
        let vision_prefix_end_idx: Option<usize> = vis_slots
            .iter()
            .rposition(Option::is_some)
            .map(|last_idx| {
                if prompt_ids.get(last_idx + 1) == Some(&vis_end_id) {
                    last_idx + 2
                } else {
                    last_idx + 1
                }
            })
            .filter(|&end_idx| end_idx > 0 && end_idx < prompt_tokens);
        let ext_sampling = self.pending_extended_sampling.take();
        let allowed_ids_turn = std::mem::take(&mut self.pending_allowed_token_ids);
        let has_ext_penalties = ext_sampling.is_some_and(|p| {
            p.min_p > 0.0
                || p.presence_penalty != 0.0
                || p.frequency_penalty != 0.0
                || (p.repetition_penalty - 1.0).abs() > 1e-6
        });
        let prev_reused_tokens = self.telemetry.prefix_cache_reused_tokens;
        let prev_spec_prop = self.telemetry.mtp_drafts_proposed + self.telemetry.sam_drafts_proposed;
        let prev_spec_acc = self.telemetry.mtp_drafts_accepted + self.telemetry.sam_drafts_accepted;
        let mut ttft_ms = 0.0f64;
        self.prompt_lookup_ring.reset();
        self.prompt_lookup_ring.ingest_slice(&prompt_ids[..prompt_tokens]);
        if prompt_tokens > self.max_seq_len {
            return Err(format!(
                "encoded prompt length {prompt_tokens} exceeds max_seq_len {}",
                self.max_seq_len
            ));
        }
        let eos_id = self.sidecar.eos_token_id;
        let is_greedy = !temperature.is_finite() || temperature <= 1e-5;
        self.turn_counter = self.turn_counter.wrapping_add(1);
        let mut rng_state = seed.unwrap_or(0x9E37_79B9_7F4A_7C15u64 ^ self.turn_counter);

        // Prefix KV / DeltaNet reuse check (strictly taint-isolated: tainted != cached_prefix_tainted
        // NEVER reuses cached KV/DeltaNet states across untainted <-> tainted boundaries).
        let is_pure_gqa = !self.sidecar.spec.has_ple
            && self
                .sidecar
                .spec
                .layer_attention
                .iter()
                .all(|a| !matches!(a, AttentionKind::GatedDeltaNet));
        let mut lcp = 0usize;
        let mut exact_match = false;
        if let Some(ref cached_states) = self.cached_prefix_states {
            if self.cached_prefix_tainted != tainted {
                self.telemetry.prefix_cache_taint_blocks =
                    self.telemetry.prefix_cache_taint_blocks.saturating_add(1);
            } else {
                let max_cmp = self
                    .cached_prefix_tokens
                    .len()
                    .min(self.cached_prefix_vis_tags.len())
                    .min(prompt_tokens);
                while lcp < max_cmp
                    && self.cached_prefix_tokens[lcp] == prompt_ids[lcp]
                    && self.cached_prefix_vis_tags[lcp] == prompt_vis_tags[lcp]
                {
                    lcp += 1;
                }
                let exact = lcp == self.cached_prefix_tokens.len() && lcp > 0;
                // ENG-06: Partial-prefix reuse lacks logits for the truncated position, so cap `lcp`
                // at `prompt_tokens.saturating_sub(1)` to force recomputation of the final prompt token!
                let partial_lcp = lcp.min(prompt_tokens.saturating_sub(1));
                let partial_ok =
                    !exact && partial_lcp > 0 && lcp < self.cached_prefix_tokens.len() && is_pure_gqa;
                if exact || partial_ok {
                    if partial_ok {
                        lcp = partial_lcp;
                    }
                    exact_match = exact;
                    self.states = cached_states.clone();
                    if partial_ok {
                        let kv_dim = self.header.gqa_kv_dim();
                        for st in &mut self.states {
                            let k_start = lcp.saturating_mul(kv_dim).min(st.k_cache.len());
                            st.k_cache[k_start..].fill(0.0);
                            st.v_cache[k_start..].fill(0.0);
                            let qsa_dim = st.qsa_k_cache.len() / self.max_seq_len.max(1);
                            let q_start = lcp.saturating_mul(qsa_dim).min(st.qsa_k_cache.len());
                            st.qsa_k_cache[q_start..].fill(0.0);
                        }
                        self.prev_tok1 = u64::from(eos_id);
                        self.prev_tok2 = u64::from(eos_id);
                        self.seg_pos = 0;
                        for &tid in &prompt_ids[..lcp] {
                            self.advance_ple_history(tid);
                        }
                    } else {
                        let (p1, p2, sp) = self.cached_prefix_ple;
                        self.prev_tok1 = p1;
                        self.prev_tok2 = p2;
                        self.seg_pos = sp;
                    }
                    for &tid in &prompt_ids[..lcp] {
                        self.sam.insert_token(tid);
                    }
                    self.pos = lcp;
                    self.telemetry.prefix_cache_hits =
                        self.telemetry.prefix_cache_hits.saturating_add(1);
                    self.telemetry.prefix_cache_reused_tokens = self
                        .telemetry
                        .prefix_cache_reused_tokens
                        .saturating_add(lcp as u64);
                } else {
                    lcp = 0;
                }
            }
        }
        if lcp == 0 {
            if let Some(ref snap) = self.cached_vision_prefix {
                if snap.tainted == tainted
                    && !snap.tokens.is_empty()
                    && snap.tokens.len() < prompt_tokens
                    && prompt_ids.starts_with(&snap.tokens)
                    && prompt_vis_tags.starts_with(&snap.vis_tags)
                {
                    self.states = snap.states.clone();
                    (self.prev_tok1, self.prev_tok2, self.seg_pos) = snap.ple;
                    for k in 0..snap.tokens.len() {
                        if prompt_vis_tags[k] == 0 {
                            self.sam.insert_token(prompt_ids[k]);
                        }
                    }
                    lcp = snap.tokens.len();
                    self.pos = lcp;
                    self.telemetry.prefix_cache_hits =
                        self.telemetry.prefix_cache_hits.saturating_add(1);
                    self.telemetry.prefix_cache_reused_tokens = self
                        .telemetry
                        .prefix_cache_reused_tokens
                        .saturating_add(lcp as u64);
                }
            }
        }

        // ENG-06: Reuse `cached_prefix_logits` ONLY on exact full-prompt match (`exact_match && lcp == prompt_tokens`).
        let mut last_logits =
            if exact_match && lcp == prompt_tokens && !self.cached_prefix_logits.is_empty() {
                self.cached_prefix_logits.clone()
            } else {
                Vec::new()
            };
        for i in lcp..prompt_tokens {
            if self.pos >= self.max_seq_len {
                break;
            }
            let tid = prompt_ids[i];
            let pos = self.pos;
            let pos_3d = pos_3d_list[i];
            let emb_override = vis_slots[i].map(|(img_k, patch_idx)| {
                &encoded_visions[img_k].visual_embeds[patch_idx * h_dim..(patch_idx + 1) * h_dim]
            });
            let is_last_prefill = i + 1 == prompt_tokens || pos + 1 == self.max_seq_len;
            last_logits =
                self.forward_token_step(tid, emb_override, pos, pos_3d, is_last_prefill)?;
            self.advance_ple_history(tid);
            self.sam.insert_token(tid);
            self.pos += 1;
            if Some(self.pos) == vision_prefix_end_idx {
                self.cached_vision_prefix = Some(CompactVisionPrefixSnapshot {
                    tokens: prompt_ids[..self.pos].to_vec(),
                    vis_tags: prompt_vis_tags[..self.pos].to_vec(),
                    states: self.states.clone(),
                    ple: (self.prev_tok1, self.prev_tok2, self.seg_pos),
                    tainted,
                });
            }
        }
        // Save updated prefix snapshot covering `[0..prompt_tokens]` tagged with `tainted` + `vis_tags`.
        if prompt_tokens > 0 && !last_logits.is_empty() {
            self.cached_prefix_tokens = prompt_ids[..prompt_tokens].to_vec();
            self.cached_prefix_states = Some(self.states.clone());
            self.cached_prefix_logits = last_logits.clone();
            self.cached_prefix_ple = (self.prev_tok1, self.prev_tok2, self.seg_pos);
            self.cached_prefix_tainted = tainted;
            self.cached_prefix_vis_tags = prompt_vis_tags[..prompt_tokens].to_vec();
        }
        let first_token_logits = last_logits.clone();

        let mut generated_ids: Vec<u32> = Vec::with_capacity(max_new_tokens);
        let mut finish_by_stop = false;
        let mut cancelled = false;
        let mut stream_decoder = IncrementalUtf8StreamDecoder::new(true);
        let mut emitted_bytes = 0usize;
        let mut stop_truncated_text: Option<String> = None;
        let has_stream_or_stop = on_token.is_some() || !stop_sequences.is_empty();
        let has_deltanet = self
            .sidecar
            .spec
            .layer_attention
            .iter()
            .any(|a| matches!(a, AttentionKind::GatedDeltaNet));

        // ENG-11: Mask padded `lm_head` rows absent from `tokenizer.json` to `-inf` before selection.
        let has_valid_mask = self.valid_vocab_mask.iter().any(|&v| v);
        let first_valid_id = self
            .valid_vocab_mask
            .iter()
            .position(|&v| v)
            .unwrap_or(0);
        let mut masked_logits = vec![f32::NEG_INFINITY; self.header.vocab_size as usize];
        let mask_logits_into = |src: &[f32], mask: &[bool], dst: &mut [f32]| {
            let n = src.len().min(dst.len());
            if has_valid_mask {
                for i in 0..n {
                    dst[i] = if mask.get(i).copied().unwrap_or(false) {
                        src[i]
                    } else {
                        f32::NEG_INFINITY
                    };
                }
            } else {
                dst[..n].copy_from_slice(&src[..n]);
            }
        };

        let argmax_and_margin = |logits: &[f32]| -> (u32, f64) {
            let mut best_i = first_valid_id;
            let mut best_v = f32::NEG_INFINITY;
            let mut second_v = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v {
                    second_v = best_v;
                    best_v = v;
                    best_i = i;
                } else if v > second_v {
                    second_v = v;
                }
            }
            let margin = if best_v.is_finite() && second_v.is_finite() {
                f64::from(sigmoid_f32((best_v - second_v).clamp(0.0, 10.0)))
            } else {
                0.5
            };
            (best_i as u32, margin)
        };

        // B0: O(1)-per-token incremental UTF-8 streaming (shared IncrementalUtf8StreamDecoder).
        let check_and_emit = |tokenizer: &TokenizerCodec,
                              decoder: &mut IncrementalUtf8StreamDecoder,
                              gen_count: usize,
                              last_tok: u32,
                              emitted: &mut usize,
                              cb: &mut Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool>,
                              trunc_out: &mut Option<String>|
         -> (bool, bool) {
            let Ok(cur_text) = decoder.push_token(tokenizer, last_tok) else {
                return (false, false);
            };
            match check_stop_sequences(cur_text, stop_sequences) {
                StopMatchOutcome::Continue { safe_emit_len } => {
                    if safe_emit_len > *emitted {
                        if let Some(f) = cb.as_mut() {
                            let delta = safe_utf8_slice(cur_text, *emitted, safe_emit_len);
                            if !delta.is_empty()
                                && !f(last_tok, delta, prompt_tokens, gen_count)
                            {
                                *emitted = safe_emit_len;
                                return (false, true);
                            }
                        }
                        *emitted = safe_emit_len;
                    }
                    (false, false)
                }
                StopMatchOutcome::Matched { prefix_len, .. } => {
                    if prefix_len > *emitted {
                        if let Some(f) = cb.as_mut() {
                            let delta = safe_utf8_slice(cur_text, *emitted, prefix_len);
                            if !delta.is_empty() {
                                let _ = f(last_tok, delta, prompt_tokens, gen_count);
                            }
                        }
                        *emitted = prefix_len;
                    }
                    *trunc_out = Some(safe_utf8_slice(cur_text, 0, prefix_len).to_owned());
                    (true, false)
                }
            }
        };

        while generated_ids.len() < max_new_tokens && self.pos < self.max_seq_len {
            let logits_n = last_logits.len().min(masked_logits.len());
            mask_logits_into(
                &last_logits[..logits_n],
                &self.valid_vocab_mask,
                &mut masked_logits[..logits_n],
            );
            let (next_tok, top1_margin) =
                if generated_ids.is_empty() && max_new_tokens == 1 && !allowed_ids_turn.is_empty() {
                    let constrained = crate::logprob_capture::pick_constrained_argmax(
                        &masked_logits[..logits_n],
                        &allowed_ids_turn,
                    );
                    match constrained {
                        Some(tok) => (tok, 1.0),
                        None => argmax_and_margin(&masked_logits[..logits_n]),
                    }
                } else if has_ext_penalties {
                let p = ext_sampling.expect("checked");
                (
                    sample_logits_extended_f32(
                        &masked_logits[..logits_n],
                        &generated_ids,
                        &p,
                        &mut rng_state,
                    ),
                    0.2,
                )
            } else if is_greedy {
                argmax_and_margin(&masked_logits[..logits_n])
            } else {
                (
                    sample_token_top_p_f32(
                        &masked_logits[..logits_n],
                        temperature,
                        top_p,
                        &mut rng_state,
                    ),
                    0.2,
                )
            };
            if generated_ids.is_empty() {
                ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
            }

            if next_tok == eos_id {
                finish_by_stop = true;
                break;
            }
            generated_ids.push(next_tok);
            self.sam.insert_token(next_tok);
            self.prompt_lookup_ring.push_token(next_tok);
            if has_stream_or_stop {
                let (hit_u, canc) = check_and_emit(
                    &self.tokenizer,
                    &mut stream_decoder,
                    generated_ids.len(),
                    next_tok,
                    &mut emitted_bytes,
                    &mut on_token,
                    &mut stop_truncated_text,
                );
                if hit_u {
                    finish_by_stop = true;
                    break;
                }
                if canc {
                    cancelled = true;
                    break;
                }
            } else {
                let _ = stream_decoder.push_token(&self.tokenizer, next_tok);
            }
            if generated_ids.len() >= max_new_tokens || self.pos >= self.max_seq_len {
                break;
            }

            // Advance target model on committed `next_tok`
            let cur_pos = self.pos;
            last_logits = self.forward_token_logits(next_tok, cur_pos)?;
            self.advance_ple_history(next_tok);
            self.pos += 1;

            // Clause 12 / C3: Lossless `HybridSamMtpGate::select_v34` + v3.5 online EMA & `PromptLookupRing`
            if is_greedy
                && !has_ext_penalties
                && self.speculative_enabled
                && self.pos < self.max_seq_len
                && generated_ids.len() < max_new_tokens
            {
                let round_t0 = Instant::now();
                let ema_bucket = self.online_spec_gate.select_bucket();
                let mut sam_buf = [0u32; 3];
                let (mut suf_len, mut avail_sam) = self.sam.query_draft_into(3, 16, &mut sam_buf);
                if avail_sam == 0 && ema_bucket.as_width() >= 2 {
                    let (pl_cnt, pl_match) = self
                        .prompt_lookup_ring
                        .propose_continuation_with_match_len(2, 3, &mut sam_buf);
                    if pl_cnt > 0 {
                        avail_sam = pl_cnt;
                        suf_len = pl_match;
                    }
                }
                let mtp_cand = if self.gpu_mtp.is_some() {
                    self.draft_mtp_shortlist_token(next_tok)?
                } else {
                    None
                };
                let mtp_conf = mtp_cand.map_or(0.0, |(_, c)| f64::from(c));
                let ple_total = self.telemetry.ple_cache_hits + self.telemetry.ple_cache_misses;
                let ple_hit_rate = if ple_total > 0 {
                    (self.telemetry.ple_cache_hits as f64) / (ple_total as f64)
                } else {
                    0.85
                };
                let dec = self.hybrid_gate.select_v34(
                    suf_len as f64,
                    avail_sam,
                    top1_margin,
                    mtp_conf,
                    0.92,
                    ple_hit_rate,
                    0.0,
                    top1_margin as f32,
                    has_deltanet,
                    false,
                    false,
                    QWEN4_STEP_WCET_MS,
                    true,
                );

                let draft_opt = match dec.mode {
                    SpecDraftMode::Mtp if dec.m_width >= 2 => mtp_cand.map(|(t, _)| (t, true)),
                    SpecDraftMode::Sam if dec.m_width >= 2 && avail_sam >= 1 => {
                        Some((sam_buf[0], false))
                    }
                    _ => None,
                };

                if let Some((draft_tok, is_mtp)) = draft_opt {
                    let vn = last_logits.len().min(masked_logits.len());
                    mask_logits_into(
                        &last_logits[..vn],
                        &self.valid_vocab_mask,
                        &mut masked_logits[..vn],
                    );
                    let (target_tok, _) = argmax_and_margin(&masked_logits[..vn]);
                    if is_mtp {
                        self.telemetry.mtp_drafts_proposed += 1;
                    } else {
                        self.telemetry.sam_drafts_proposed += 1;
                    }
                    let accepted = draft_tok == target_tok && draft_tok != eos_id;
                    let feats = if is_mtp {
                        [1.0, mtp_conf, top1_margin, 0.92, ple_hit_rate]
                    } else {
                        [1.0, (suf_len.min(8) as f64) / 8.0, top1_margin, 0.92, ple_hit_rate]
                    };
                    if accepted {
                        if is_mtp {
                            self.telemetry.mtp_drafts_accepted += 1;
                            self.hybrid_gate.mtp_rls.update(feats, 1.0, 1, 1, true);
                        } else {
                            self.telemetry.sam_drafts_accepted += 1;
                            self.hybrid_gate.sam_rls.update(feats, 1.0, 1, 1, true);
                        }
                        self.online_spec_gate.observe(
                            SpecWidthBucket::M2,
                            2,
                            round_t0.elapsed().as_secs_f64() * 1000.0,
                        );
                        generated_ids.push(draft_tok);
                        self.sam.insert_token(draft_tok);
                        self.prompt_lookup_ring.push_token(draft_tok);
                        if has_stream_or_stop {
                            let (hit_u, canc) = check_and_emit(
                                &self.tokenizer,
                                &mut stream_decoder,
                                generated_ids.len(),
                                draft_tok,
                                &mut emitted_bytes,
                                &mut on_token,
                                &mut stop_truncated_text,
                            );
                            if hit_u {
                                finish_by_stop = true;
                                break;
                            }
                            if canc {
                                cancelled = true;
                                break;
                            }
                        } else {
                            let _ = stream_decoder.push_token(&self.tokenizer, draft_tok);
                        }
                        if generated_ids.len() < max_new_tokens && self.pos < self.max_seq_len {
                            let dpos = self.pos;
                            last_logits = self.forward_token_logits(draft_tok, dpos)?;
                            self.advance_ple_history(draft_tok);
                            self.pos += 1;
                        }
                    } else if is_mtp {
                        self.hybrid_gate.mtp_rls.update(feats, 0.0, 1, 0, true);
                        self.online_spec_gate.observe(
                            SpecWidthBucket::M2,
                            1,
                            round_t0.elapsed().as_secs_f64() * 1000.0,
                        );
                    } else {
                        self.hybrid_gate.sam_rls.update(feats, 0.0, 1, 0, true);
                        self.online_spec_gate.observe(
                            SpecWidthBucket::M2,
                            1,
                            round_t0.elapsed().as_secs_f64() * 1000.0,
                        );
                    }
                } else {
                    self.hybrid_gate.sam_rls.tick_idle();
                    self.hybrid_gate.mtp_rls.tick_idle();
                    self.online_spec_gate.observe(
                        SpecWidthBucket::M1,
                        1,
                        round_t0.elapsed().as_secs_f64() * 1000.0,
                    );
                }
            }
        }

        let full_decoded = stream_decoder.finish();
        let response_text = if let Some(trunc) = stop_truncated_text {
            trunc
        } else {
            if !cancelled && full_decoded.len() > emitted_bytes {
                if let Some(f) = on_token.as_mut() {
                    let tail = safe_utf8_slice(&full_decoded, emitted_bytes, full_decoded.len());
                    if !tail.is_empty() {
                        let last_tok = generated_ids.last().copied().unwrap_or(0);
                        let _ = f(last_tok, tail, prompt_tokens, generated_ids.len());
                    }
                }
            }
            full_decoded
        };

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let reused_delta = self
            .telemetry
            .prefix_cache_reused_tokens
            .saturating_sub(prev_reused_tokens);
        let spec_prop_delta = (self.telemetry.mtp_drafts_proposed + self.telemetry.sam_drafts_proposed)
            .saturating_sub(prev_spec_prop);
        let spec_acc_delta = (self.telemetry.mtp_drafts_accepted + self.telemetry.sam_drafts_accepted)
            .saturating_sub(prev_spec_acc);
        let executed_prefill = prompt_tokens.saturating_sub(reused_delta as usize).max(1);
        let prefill_ms_est = if ttft_ms > 0.0 { ttft_ms } else { elapsed_ms };
        let decode_ms_est = (elapsed_ms - prefill_ms_est).max(0.001);
        let prefill_tok_s = if prefill_ms_est > 0.0 {
            (executed_prefill as f64) * 1000.0 / prefill_ms_est
        } else {
            0.0
        };
        let decode_tok_s = if decode_ms_est > 0.0 {
            (generated_ids.len() as f64) * 1000.0 / decode_ms_est
        } else {
            0.0
        };
        let sol_rep = compute_sol_pct(
            self.cortex.allocated_device_bytes().min(u64::MAX / 4),
            (self.header.hidden_dim as u64)
                .saturating_mul(self.header.num_layers as u64)
                .saturating_mul(generated_ids.len().max(1) as u64)
                .saturating_mul(4),
            decode_ms_est / 1000.0,
            self.cortex.device_caps().estimated_vram_bw_gbs.max(1.0) as f64,
            20.0,
        );
        self.last_kv_free_pct = if self.max_seq_len > 0 {
            ((self.max_seq_len.saturating_sub(self.pos) as f32) * 100.0 / (self.max_seq_len as f32))
                .clamp(0.0, 100.0)
        } else {
            0.0
        };
        self.last_turn_timings = TurnTimingsReport {
            ttft_ms: prefill_ms_est,
            prefill_tok_s,
            decode_tok_s,
            spec_proposed: spec_prop_delta.min(u32::MAX as u64) as u32,
            spec_accepted: spec_acc_delta.min(u32::MAX as u64) as u32,
            gpu_hit_pct: 100.0,
            sol_pct: sol_rep.effective_sol_pct,
            cached_prompt_tokens: reused_delta.min(u32::MAX as u64) as u32,
            reasoning_tokens: 0,
        };
        let _ = sample_token_f32;
        Ok(ComposableTurnResult {
            prompt_tokens,
            generated_ids,
            response_text,
            elapsed_ms,
            finish_by_stop,
            telemetry: self.telemetry.clone(),
            first_token_logits,
        })
    }

    fn encode_text_tokens(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode(text)
    }

    fn eval_teacher_forced_tokens(
        &mut self,
        token_ids: &[u32],
        capture_log_probs: bool,
    ) -> Result<(f64, usize, Vec<Vec<f32>>), String> {
        if token_ids.len() < 2 {
            return Err("teacher-forced PPL eval requires at least 2 tokens".to_owned());
        }
        let eval_len = token_ids.len().min(self.max_seq_len);
        if eval_len < 2 {
            return Err(format!(
                "max_seq_len ({}) < 2 for teacher-forced eval",
                self.max_seq_len
            ));
        }
        self.reset_kv_and_state();
        let vocab_size = self.header.vocab_size as usize;
        let mut nll_sum = 0.0f64;
        let mut count = 0usize;
        let mut captured = if capture_log_probs {
            Vec::with_capacity(eval_len - 1)
        } else {
            Vec::new()
        };
        for t in 0..(eval_len - 1) {
            let cur_pos = self.pos;
            let logits = self.forward_token_logits(token_ids[t], cur_pos)?;
            self.advance_ple_history(token_ids[t]);
            self.pos += 1;
            let mut lp_buf = if capture_log_probs {
                Vec::with_capacity(vocab_size)
            } else {
                Vec::new()
            };
            let nll = crate::ppl_eval::masked_log_softmax_f64_to_f32(
                &logits[..vocab_size.min(logits.len())],
                &self.valid_vocab_mask,
                token_ids[t + 1],
                if capture_log_probs {
                    Some(&mut lp_buf)
                } else {
                    None
                },
            )?;
            nll_sum += nll;
            count += 1;
            if capture_log_probs {
                captured.push(lp_buf);
            }
        }
        Ok((nll_sum, count, captured))
    }
}

fn infer_qwen36_arch_spec_for_unified(hdr: &HotWeightsHeader) -> ModelArchSpec {
    let mut spec = ModelArchSpec::qwen36_35b_a3b();
    spec.num_layers = hdr.num_layers;
    spec.hidden_dim = hdr.hidden_dim;
    spec.intermediate_dim = hdr.intermediate_dim;
    spec.vocab_size = hdr.vocab_size;
    spec.experts_per_layer = hdr.experts_per_layer;
    spec.active_top_k = hdr.active_top_k;
    spec.layer_attention = (0..hdr.num_layers)
        .map(|l| {
            if hdr.is_deltanet_layer(l) {
                AttentionKind::GatedDeltaNet
            } else {
                AttentionKind::Gqa
            }
        })
        .collect();
    spec
}

fn arch_spec_from_neural_graph(spec: &NeuralGraphSpec) -> ModelArchSpec {
    let layer_attention: Vec<AttentionKind> = spec
        .layers
        .iter()
        .map(|l| match l.sequence_mixer {
            SequenceMixerKind::GatedDeltaNet { .. }
            | SequenceMixerKind::KdaLinearAttn { .. }
            | SequenceMixerKind::Mamba2Ssm { .. }
            | SequenceMixerKind::ShortGatedConv { .. } => AttentionKind::GatedDeltaNet,
            SequenceMixerKind::SparseIndexedGqa { .. } => AttentionKind::Qsa,
            SequenceMixerKind::MlaAbsorbedLatent { .. } => AttentionKind::Mla,
            SequenceMixerKind::FullGqa { .. } | SequenceMixerKind::SlidingGqa { .. } => {
                AttentionKind::Gqa
            }
        })
        .collect();
    let (residual_kind, hc_count, hc_lowrank) = match spec.residual_bus {
        ResidualBusKind::HyperConnections { streams, lowrank } => {
            (ResidualKind::HyperConnection4, u16::from(streams), lowrank)
        }
        _ => (ResidualKind::Standard, 1, 0),
    };
    let (ffn_kind, intermediate_dim, experts_per_layer, active_top_k) = spec
        .layers
        .iter()
        .find_map(|l| match l.channel_mixer {
            ChannelMixerKind::RoutedMoE {
                n_experts,
                top_k,
                intermediate,
                ..
            } => Some((FfnKind::SparseMoe, intermediate, n_experts, u16::from(top_k))),
            ChannelMixerKind::DenseAsSharedExpert { .. } => None,
        })
        .unwrap_or_else(|| {
            let inter = match spec.layers[0].channel_mixer {
                ChannelMixerKind::DenseAsSharedExpert { intermediate } => intermediate,
                ChannelMixerKind::RoutedMoE { intermediate, .. } => intermediate,
            };
            let fk = if matches!(spec.family_id.as_str(), "gemma2" | "gemma3_text") {
                FfnKind::DenseGeGlu
            } else {
                FfnKind::DenseSwiGlu
            };
            (fk, inter, 0, 0)
        });
    let chat_template = match spec.chat_dialect {
        ChatDialect::ChatMlQwen | ChatDialect::QwenXmlTools => ChatTemplateKind::Qwen,
        ChatDialect::Llama3 => ChatTemplateKind::Llama3,
        ChatDialect::Gemma => ChatTemplateKind::Gemma,
        ChatDialect::MistralInst | ChatDialect::DeepSeekDsml => ChatTemplateKind::ChatMl,
        ChatDialect::Raw => ChatTemplateKind::Raw,
    };
    let ple_layer_indices: Vec<u16> = spec
        .layers
        .iter()
        .filter(|l| l.has_ple_or_engram)
        .map(|l| l.layer_idx)
        .collect();
    ModelArchSpec {
        arch_name: spec.family_id.clone(),
        num_layers: spec.layers.len() as u16,
        hidden_dim: spec.hidden_size,
        intermediate_dim,
        vocab_size: spec.vocab_size,
        layer_attention,
        residual_kind,
        hc_count,
        hc_lowrank,
        ffn_kind,
        experts_per_layer,
        active_top_k,
        has_ple: !ple_layer_indices.is_empty(),
        ple_layer_indices,
        qsa_indexer_budget: 2048,
        qsa_compress_ratio: 4,
        mtp_num_layers: u16::from(spec.has_mtp),
        chat_template,
        gemma_rms_norm_offset: matches!(
            spec.family_id.as_str(),
            "qwen4_moe" | "qwen4_exp" | "gemma2" | "gemma3_text"
        ),
        deltanet_output_gate_sigmoid: matches!(spec.family_id.as_str(), "qwen4_moe" | "qwen4_exp"),
    }
}

fn chat_template_to_dialect(tpl: ChatTemplateKind, arch_name: &str) -> ChatDialect {
    match tpl {
        ChatTemplateKind::Qwen => {
            if arch_name.to_ascii_lowercase().contains("qwen4") {
                ChatDialect::QwenXmlTools
            } else {
                ChatDialect::ChatMlQwen
            }
        }
        ChatTemplateKind::Llama3 => ChatDialect::Llama3,
        ChatTemplateKind::Gemma => ChatDialect::Gemma,
        ChatTemplateKind::ChatMl => {
            let low = arch_name.to_ascii_lowercase();
            if low.contains("deepseek") {
                ChatDialect::DeepSeekDsml
            } else if low.contains("mistral") {
                ChatDialect::MistralInst
            } else {
                ChatDialect::ChatMlQwen
            }
        }
        ChatTemplateKind::Raw => ChatDialect::Raw,
    }
}

fn infer_dense_arch_spec_for_unified(
    hdr: &HotWeightsHeader,
    model_dir: &Path,
    tokenizer: &TokenizerCodec,
) -> (ModelArchSpec, u32) {
    let dir_name = model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("Dense")
        .to_owned();
    let low = dir_name.to_ascii_lowercase();
    let is_gemma = low.contains("gemma");
    let is_qwen = low.contains("qwen");
    let is_llama = low.contains("llama");
    let is_mistral = low.contains("mistral");
    let is_smollm = low.contains("smollm");

    let chat_template = if is_gemma || tokenizer.token_to_id("<end_of_turn>").is_some() {
        ChatTemplateKind::Gemma
    } else if is_qwen {
        ChatTemplateKind::Qwen
    } else if is_llama || tokenizer.token_to_id("<|eot_id|>").is_some() {
        ChatTemplateKind::Llama3
    } else if is_smollm || is_mistral || tokenizer.token_to_id("<|im_end|>").is_some() {
        ChatTemplateKind::ChatMl
    } else {
        ChatTemplateKind::ChatMl
    };

    let ffn_kind = if is_gemma {
        FfnKind::DenseGeGlu
    } else {
        FfnKind::DenseSwiGlu
    };
    let eos_token_id = ["<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|endoftext|>", "</s>"]
        .iter()
        .find_map(|tok| tokenizer.token_to_id(tok))
        .unwrap_or(2);

    let spec = ModelArchSpec {
        arch_name: dir_name,
        num_layers: hdr.num_layers,
        hidden_dim: hdr.hidden_dim,
        intermediate_dim: hdr.intermediate_dim,
        vocab_size: hdr.vocab_size,
        layer_attention: (0..hdr.num_layers)
            .map(|l| {
                if hdr.is_deltanet_layer(l) {
                    AttentionKind::GatedDeltaNet
                } else {
                    AttentionKind::Gqa
                }
            })
            .collect(),
        residual_kind: ResidualKind::Standard,
        hc_count: 1,
        hc_lowrank: 0,
        ffn_kind,
        experts_per_layer: 0,
        active_top_k: 0,
        has_ple: false,
        ple_layer_indices: Vec::new(),
        qsa_indexer_budget: 0,
        qsa_compress_ratio: 1,
        mtp_num_layers: 0,
        chat_template,
        gemma_rms_norm_offset: is_gemma,
        deltanet_output_gate_sigmoid: false,
    };
    (spec, eos_token_id)
}

fn collect_dense_eos_ids(model_dir: &Path, tokenizer: &TokenizerCodec, primary_eos: u32) -> Vec<u32> {
    let mut ids = vec![primary_eos];
    for marker in [
        "<|im_end|>",
        "<|endoftext|>",
        "<|eot_id|>",
        "</s>",
        "<end_of_turn>",
        "<|end|>",
    ] {
        if let Some(id) = tokenizer.token_to_id(marker) {
            ids.push(id);
        }
    }
    for fname in ["config.json", "generation_config.json", "tokenizer_config.json"] {
        if let Ok(raw) = fs::read_to_string(model_dir.join(fname)) {
            if let Ok(root) = parse_json(&raw) {
                for cont in [Some(&root), root.get("text_config")].into_iter().flatten() {
                    for key in ["eos_token_id", "eos_token_ids"] {
                        match cont.get(key) {
                            Some(JsonValue::Int(i)) if *i >= 0 => {
                                if let Ok(id) = u32::try_from(*i) {
                                    ids.push(id);
                                }
                            }
                            Some(JsonValue::Array(arr)) => {
                                for item in arr {
                                    if let JsonValue::Int(i) = item {
                                        if let Ok(id) = u32::try_from(*i) {
                                            ids.push(id);
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// 100%-GPU Dense Hot Spine backend backed directly by the single [`HotGpuModelRuntime`] +
/// [`GpuParallelSampler`] (`0` per-layer CPU `HostI8Matrix::matvec_f32`, `0` PCIe ping-pong).
struct DenseGpuBackend {
    arch_spec: ModelArchSpec,
    eos_token_ids: Vec<u32>,
    tokenizer: TokenizerCodec,
    valid_vocab_mask: Vec<bool>,
    cortex: Box<dyn HotCortexPort + Send>,
    gpu: HotGpuModelRuntime,
    gpu_sampler: GpuParallelSampler,
    lm_head_lora: Option<LmHeadLoraAdapter>,
    max_seq_len: usize,
    vram_headroom_pct: f64,
    pos: usize,
    pending_extended_sampling: Option<ExtendedSamplingParams>,
    pending_allowed_token_ids: Vec<u32>,
    pending_gbnf_grammar: Option<String>,
    last_turn_timings: TurnTimingsReport,
    last_kv_free_pct: f32,
    last_hidden_single: Vec<f32>,
    embed_batch_scratch: [Vec<f32>; MAX_BATCH_M],
    logits_scratch: Vec<f32>,
    cached_prefix_tokens: Vec<u32>,
    cached_prefix_snap: Option<PrefixStateSnapshot>,
    cached_prefix_logits: Vec<f32>,
    cached_prefix_tainted: bool,
    telemetry: ComposableV3Telemetry,
    turn_counter: u64,
}

impl Drop for DenseGpuBackend {
    fn drop(&mut self) {
        let _ = self.gpu_sampler.release(&mut *self.cortex);
        let _ = self.gpu.release(&mut *self.cortex);
    }
}

impl DenseGpuBackend {
    fn load_with_headroom(
        model_dir: &Path,
        prefer_sim: bool,
        max_seq_len: usize,
        vram_headroom_pct: f64,
    ) -> Result<Self, String> {
        if max_seq_len == 0 {
            return Err("max_seq_len must be >= 1".to_owned());
        }
        let vram_headroom_pct = if vram_headroom_pct.is_finite() {
            vram_headroom_pct.max(MIN_VRAM_HEADROOM_PCT)
        } else {
            MIN_VRAM_HEADROOM_PCT
        };

        let tok_path = model_dir.join("tokenizer.json");
        let tok_json = fs::read_to_string(&tok_path)
            .map_err(|e| format!("failed to read '{}': {e}", tok_path.display()))?;
        let tokenizer = TokenizerCodec::from_tokenizer_json(&tok_json)
            .map_err(|e| format!("failed to parse '{}': {e}", tok_path.display()))?;

        let hot_path = model_dir.join("model.daehan-hot");
        let hdr = {
            let mut f = File::open(&hot_path)
                .map_err(|e| format!("failed to open '{}': {e}", hot_path.display()))?;
            let mut hdr_buf = [0u8; HOT_WEIGHTS_HEADER_SIZE];
            f.read_exact(&mut hdr_buf)
                .map_err(|e| format!("read DHHOT002 header '{}': {e}", hot_path.display()))?;
            HotWeightsHeader::from_le_bytes(&hdr_buf)
        };
        if hdr.experts_per_layer != 0 {
            return Err("DenseGpuBackend requires experts_per_layer == 0".to_owned());
        }

        let sidecar_path = model_dir.join(MODEL_ARCH_SIDECAR_FILENAME);
        let (arch_spec, primary_eos) = if sidecar_path.is_file() {
            let sidecar_json = fs::read_to_string(&sidecar_path)
                .map_err(|e| format!("failed to read '{}': {e}", sidecar_path.display()))?;
            let sidecar = ModelArchSidecar::from_json(&sidecar_json)?;
            if sidecar.spec.has_ple
                || sidecar.spec.residual_kind != ResidualKind::Standard
                || sidecar
                    .spec
                    .layer_attention
                    .iter()
                    .any(|a| matches!(a, AttentionKind::Mla | AttentionKind::Qsa))
            {
                return Err("sidecar declares non-standard Dense topology (fallback)".to_owned());
            }
            (sidecar.spec, sidecar.eos_token_id)
        } else {
            infer_dense_arch_spec_for_unified(&hdr, model_dir, &tokenizer)
        };

        let num_layers = hdr.num_layers as usize;
        let h_dim = hdr.hidden_dim as usize;
        let vocab_size = hdr.vocab_size as usize;
        let raw_act_bytes = (h_dim * 4)
            .div_ceil(MIN_LAYER_ACTIVATION_DMA_BYTES)
            .saturating_mul(MIN_LAYER_ACTIVATION_DMA_BYTES)
            .clamp(MIN_LAYER_ACTIVATION_DMA_BYTES, MAX_LAYER_ACTIVATION_DMA_BYTES);
        let pipe_cfg = CortexPipelineConfig::new(num_layers, raw_act_bytes)
            .map_err(|e| format!("invalid CortexPipelineConfig: {e}"))?;
        let mut cortex = open_hot_cortex_with_config(prefer_sim, pipe_cfg)
            .map_err(|e| format!("open HotCortexPort failed: {e}"))?;
        let _ = cortex
            .wake_p0_if_needed()
            .map_err(|e| format!("P0 wake failed: {e}"))?;

        let mut gpu = HotGpuModelRuntime::load_from_file(&mut *cortex, &hot_path, max_seq_len)
            .map_err(|e| format!("HotGpuModelRuntime::load_from_file (dense) failed: {e}"))?;
        gpu.set_dense_ffn_kind(arch_spec.ffn_kind);
        gpu.set_dense_zero_centered_rms_norm(arch_spec.gemma_rms_norm_offset);

        let valid_vocab_mask: Vec<bool> = (0..vocab_size)
            .map(|id| tokenizer.id_to_token(id as u32).is_some())
            .collect();
        if !valid_vocab_mask.iter().any(|&ok| ok) {
            let _ = gpu.release(&mut *cortex);
            return Err("tokenizer has no valid token IDs within model vocab_size".to_owned());
        }
        if let Err(e) = gpu.upload_valid_vocab_mask(&mut *cortex, &valid_vocab_mask) {
            let _ = gpu.release(&mut *cortex);
            return Err(format!("upload_valid_vocab_mask failed: {e}"));
        }

        let gpu_sampler = match GpuParallelSampler::init(&mut *cortex, vocab_size) {
            Ok(s) => s,
            Err(e) => {
                let _ = gpu.release(&mut *cortex);
                return Err(format!("GpuParallelSampler::init failed: {e}"));
            }
        };

        let eos_token_ids = collect_dense_eos_ids(model_dir, &tokenizer, primary_eos);
        Ok(Self {
            arch_spec,
            eos_token_ids,
            tokenizer,
            valid_vocab_mask,
            cortex,
            gpu,
            gpu_sampler,
            lm_head_lora: None,
            max_seq_len,
            vram_headroom_pct,
            pos: 0,
            pending_extended_sampling: None,
            pending_allowed_token_ids: Vec::new(),
            pending_gbnf_grammar: None,
            last_turn_timings: TurnTimingsReport::default(),
            last_kv_free_pct: 100.0,
            last_hidden_single: vec![0.0f32; h_dim],
            embed_batch_scratch: core::array::from_fn(|_| vec![0.0f32; h_dim]),
            logits_scratch: vec![0.0f32; vocab_size],
            cached_prefix_tokens: Vec::new(),
            cached_prefix_snap: None,
            cached_prefix_logits: Vec::new(),
            cached_prefix_tainted: false,
            telemetry: ComposableV3Telemetry::default(),
            turn_counter: 0,
        })
    }

    fn header(&self) -> &HotWeightsHeader {
        self.gpu.header()
    }

    fn arch_spec(&self) -> &ModelArchSpec {
        &self.arch_spec
    }

    fn tokenizer(&self) -> &TokenizerCodec {
        &self.tokenizer
    }

    fn backend_kind(&self) -> CortexBackendKind {
        self.cortex.backend_kind()
    }

    fn allocated_device_bytes(&self) -> u64 {
        self.cortex.allocated_device_bytes()
    }

    fn release_gpu_resources(&mut self) -> Result<u64, String> {
        let _ = self.gpu_sampler.release(&mut *self.cortex);
        self.gpu
            .release(&mut *self.cortex)
            .map_err(|e| format!("DenseGpuBackend::gpu.release failed: {e}"))?;
        self.clear_prefix_cache();
        Ok(self.cortex.allocated_device_bytes())
    }

    fn kv_quant_mode(&self) -> KvQuantMode {
        self.gpu.kv_quant_mode()
    }

    fn set_kv_quant_mode(&mut self, mode: KvQuantMode) -> Result<(), String> {
        self.gpu
            .set_kv_quant_mode(&mut *self.cortex, mode)
            .map_err(|e| format!("DenseGpuBackend::set_kv_quant_mode failed: {e}"))?;
        self.clear_prefix_cache();
        self.pos = 0;
        Ok(())
    }

    fn set_pending_extended_sampling(&mut self, params: Option<ExtendedSamplingParams>) {
        self.pending_extended_sampling = params;
    }

    fn set_pending_allowed_token_ids(&mut self, allowed: &[u32]) {
        self.pending_allowed_token_ids.clear();
        self.pending_allowed_token_ids.extend_from_slice(allowed);
    }

    fn set_pending_gbnf_grammar(&mut self, grammar: Option<&str>) {
        self.pending_gbnf_grammar = grammar.map(str::to_owned);
    }

    fn last_turn_timings(&self) -> TurnTimingsReport {
        self.last_turn_timings
    }

    fn last_kv_free_pct(&self) -> f32 {
        self.last_kv_free_pct
    }

    fn last_hidden_single(&self) -> &[f32] {
        &self.last_hidden_single
    }

    fn telemetry(&self) -> &ComposableV3Telemetry {
        &self.telemetry
    }

    fn set_lm_head_lora(&mut self, adapter: Option<LmHeadLoraAdapter>) -> Result<(), String> {
        let h_dim = self.gpu.header().hidden_dim as usize;
        let vocab_size = self.gpu.header().vocab_size as usize;
        if let Some(ref lora) = adapter {
            if lora.hidden_dim() != h_dim || lora.vocab_size() != vocab_size {
                return Err(format!(
                    "lm_head LoRA shape mismatch: adapter is ({}, {}), model is ({}, {})",
                    lora.hidden_dim(),
                    lora.vocab_size(),
                    h_dim,
                    vocab_size
                ));
            }
            self.gpu
                .upload_lm_head_lora(
                    &mut *self.cortex,
                    lora.rank(),
                    lora.scale(),
                    lora.a_f32(),
                    lora.b_gpu_bytes(),
                    lora.b_gpu_is_bf16(),
                )
                .map_err(|e| format!("DenseGpuBackend::upload_lm_head_lora failed: {e}"))?;
        } else {
            self.gpu
                .clear_lm_head_lora(&mut *self.cortex)
                .map_err(|e| format!("DenseGpuBackend::clear_lm_head_lora failed: {e}"))?;
        }
        self.lm_head_lora = adapter;
        self.clear_prefix_cache();
        Ok(())
    }

    fn load_lm_head_lora(&mut self, path: &Path) -> Result<(), String> {
        let h_dim = self.gpu.header().hidden_dim as usize;
        let vocab_size = self.gpu.header().vocab_size as usize;
        let adapter = LmHeadLoraAdapter::load_from_path(path, h_dim, vocab_size)?;
        self.set_lm_head_lora(Some(adapter))
    }

    fn clear_prefix_cache(&mut self) {
        self.cached_prefix_tokens.clear();
        self.cached_prefix_snap = None;
        self.cached_prefix_logits.clear();
    }

    fn reset_kv_and_state(&mut self) {
        let _ = self.gpu.reset_state(&mut *self.cortex);
        let _ = self.gpu_sampler.reset_history(&mut *self.cortex);
        self.pos = 0;
        self.last_hidden_single.fill(0.0);
    }

    fn forward_token_logits(&mut self, token_id: u32, seq_pos: usize) -> Result<Vec<f32>, String> {
        if seq_pos >= self.max_seq_len {
            return Err(format!("seq_pos {seq_pos} >= max_seq_len {}", self.max_seq_len));
        }
        let p = seq_pos as u32;
        self.gpu
            .run_dense_token_forward_logits_on_device(
                &mut *self.cortex,
                token_id,
                seq_pos,
                [p, p, p],
                &mut self.embed_batch_scratch[0],
                &mut self.logits_scratch,
            )
            .map_err(|e| format!("DenseGpuBackend::forward_token_logits failed: {e}"))?;
        self.telemetry.dense_gpu_ffn_launches += u64::from(self.gpu.header().num_layers);
        self.pos = seq_pos + 1;
        Ok(self.logits_scratch.clone())
    }

    fn embed_hidden_state(&mut self, text: &str) -> Result<Vec<f32>, String> {
        let tokens = self.tokenizer.encode(text);
        if tokens.is_empty() {
            return Err("embed_hidden_state tokenizer produced 0 tokens".to_owned());
        }
        if tokens.len() > self.max_seq_len {
            return Err(format!(
                "embed_hidden_state token count {} exceeds max_seq_len {}",
                tokens.len(),
                self.max_seq_len
            ));
        }
        self.reset_kv_and_state();
        let h_dim = self.gpu.header().hidden_dim as usize;
        let res = (|| -> Result<Vec<f32>, String> {
            let mut idx = 0usize;
            while idx < tokens.len() {
                let m = (tokens.len() - idx).min(MAX_BATCH_M);
                let mut pos_thw = [[0u32; 3]; MAX_BATCH_M];
                for j in 0..m {
                    let p = (idx + j) as u32;
                    pos_thw[j] = [p, p, p];
                    self.gpu
                        .begin_token_hidden(tokens[idx + j], &mut self.embed_batch_scratch[j])
                        .map_err(|e| format!("begin_token_hidden failed: {e}"))?;
                }
                let refs: [&[f32]; MAX_BATCH_M] =
                    core::array::from_fn(|j| &self.embed_batch_scratch[j][..h_dim]);
                self.gpu
                    .run_dense_forward_batch_on_device(
                        &mut *self.cortex,
                        &refs[..m],
                        &pos_thw[..m],
                        idx,
                        m,
                    )
                    .map_err(|e| format!("run_dense_forward_batch_on_device failed: {e}"))?;
                self.telemetry.dense_gpu_ffn_launches +=
                    (m as u64) * u64::from(self.gpu.header().num_layers);
                idx += m;
            }
            let last_slot = (tokens.len() - 1) % MAX_BATCH_M;
            let mut hidden_slot = vec![0.0f32; h_dim];
            self.gpu
                .download_hidden_slot_on_device(&mut *self.cortex, last_slot, &mut hidden_slot)
                .map_err(|e| format!("download_hidden_slot_on_device failed: {e}"))?;
            // Move last token hidden into slot 0 and apply final_norm on GPU.
            self.gpu
                .begin_token_on_device(&mut *self.cortex, &hidden_slot, [0, 0, 0])
                .map_err(|e| format!("begin_token_on_device failed: {e}"))?;
            self.gpu
                .download_final_norm_single_on_device(
                    &mut *self.cortex,
                    &mut self.last_hidden_single,
                )
                .map_err(|e| format!("download_final_norm_single_on_device failed: {e}"))?;
            Ok(self.last_hidden_single.clone())
        })();
        self.reset_kv_and_state();
        res
    }

    fn eval_teacher_forced_tokens(
        &mut self,
        token_ids: &[u32],
        capture_log_probs: bool,
    ) -> Result<(f64, usize, Vec<Vec<f32>>), String> {
        let eval_len = token_ids.len().min(self.max_seq_len);
        if eval_len < 2 {
            return Ok((0.0, 0, Vec::new()));
        }
        self.reset_kv_and_state();
        let vocab_size = self.gpu.header().vocab_size as usize;
        let mut nll_sum = 0.0f64;
        let mut count = 0usize;
        let mut captured = if capture_log_probs {
            Vec::with_capacity(eval_len - 1)
        } else {
            Vec::new()
        };
        for t in 0..(eval_len - 1) {
            let logits = self.forward_token_logits(token_ids[t], t)?;
            let mut lp_buf = if capture_log_probs {
                Vec::with_capacity(vocab_size)
            } else {
                Vec::new()
            };
            let nll = crate::ppl_eval::masked_log_softmax_f64_to_f32(
                &logits[..vocab_size.min(logits.len())],
                &self.valid_vocab_mask,
                token_ids[t + 1],
                if capture_log_probs {
                    Some(&mut lp_buf)
                } else {
                    None
                },
            )?;
            nll_sum += nll;
            count += 1;
            if capture_log_probs {
                captured.push(lp_buf);
            }
        }
        Ok((nll_sum, count, captured))
    }

    fn generate_turn_with_options(
        &mut self,
        prompt_text: &str,
        max_new_tokens: usize,
        sampling: (f32, f32, Option<u64>, bool),
        stop_sequences: &[String],
        mut on_token: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool>,
    ) -> Result<ComposableTurnResult, String> {
        let (temperature, top_p, seed, tainted) = sampling;
        let t0 = Instant::now();
        self.reset_kv_and_state();

        let h_dim = self.gpu.header().hidden_dim as usize;
        let vocab_size = self.gpu.header().vocab_size as usize;
        let num_layers_u64 = u64::from(self.gpu.header().num_layers);

        let base_ids = self.tokenizer.encode(prompt_text);
        let prompt_ids = if base_ids.is_empty() {
            vec![1u32]
        } else {
            base_ids
        };
        let prompt_tokens = prompt_ids.len();
        if prompt_tokens > self.max_seq_len {
            return Err(format!(
                "encoded prompt length {prompt_tokens} exceeds max_seq_len {}",
                self.max_seq_len
            ));
        }

        let ext_sampling = self.pending_extended_sampling.take();
        let allowed_ids_turn = std::mem::take(&mut self.pending_allowed_token_ids);
        let gbnf_grammar_src = self.pending_gbnf_grammar.take();
        let mut gbnf_masker = match gbnf_grammar_src.as_deref() {
            Some(src) if !src.is_empty() => Some(
                crate::inference::TokenGbnfMasker::compile(src, &self.tokenizer, vocab_size)?
                    .with_extra_stop_ids(&self.eos_token_ids),
            ),
            _ => None,
        };
        let is_greedy = !temperature.is_finite() || temperature <= 1e-5;
        self.turn_counter = self.turn_counter.wrapping_add(1);
        let mut rng_state = seed.unwrap_or(0x9E37_79B9_7F4A_7C15u64 ^ self.turn_counter);
        let prev_reused = self.telemetry.prefix_cache_reused_tokens;

        // Prefix KV snapshot reuse with strict tainted isolation and ENG-06 partial-prefix cap.
        let mut lcp = 0usize;
        let mut exact_match = false;
        if let Some(ref snap) = self.cached_prefix_snap {
            if self.cached_prefix_tainted != tainted {
                self.telemetry.prefix_cache_taint_blocks =
                    self.telemetry.prefix_cache_taint_blocks.saturating_add(1);
            } else {
                let max_cmp = self.cached_prefix_tokens.len().min(prompt_tokens);
                while lcp < max_cmp && self.cached_prefix_tokens[lcp] == prompt_ids[lcp] {
                    lcp += 1;
                }
                let exact = lcp == self.cached_prefix_tokens.len() && lcp > 0;
                let partial_lcp = lcp.min(prompt_tokens.saturating_sub(1));
                let partial_ok = !exact && partial_lcp > 0 && lcp < self.cached_prefix_tokens.len();
                if exact || partial_ok {
                    if partial_ok {
                        lcp = partial_lcp;
                    }
                    if self.gpu.restore_prefix_state(&mut *self.cortex, snap).is_ok() {
                        if partial_ok {
                            let _ = self.gpu.truncate_to_pos(
                                &mut *self.cortex,
                                lcp,
                                self.cached_prefix_tokens.len(),
                            );
                        }
                        exact_match = exact;
                        self.pos = lcp;
                        self.telemetry.prefix_cache_hits =
                            self.telemetry.prefix_cache_hits.saturating_add(1);
                        self.telemetry.prefix_cache_reused_tokens = self
                            .telemetry
                            .prefix_cache_reused_tokens
                            .saturating_add(lcp as u64);
                    } else {
                        lcp = 0;
                    }
                } else {
                    lcp = 0;
                }
            }
        }

        // Batched GPU prefill (`M = MAX_BATCH_M` for bulk tokens; final token runs `M = 1` for
        // `first_token_logits` + `final_norm` hidden state).
        let first_token_logits =
            if exact_match && lcp == prompt_tokens && !self.cached_prefix_logits.is_empty() {
                self.cached_prefix_logits.clone()
            } else {
                let bulk_end = prompt_tokens.saturating_sub(1);
                let mut idx = lcp;
                while idx < bulk_end {
                    let m = (bulk_end - idx).min(MAX_BATCH_M);
                    let mut pos_thw = [[0u32; 3]; MAX_BATCH_M];
                    for j in 0..m {
                        let p = (idx + j) as u32;
                        pos_thw[j] = [p, p, p];
                        self.gpu
                            .begin_token_hidden(prompt_ids[idx + j], &mut self.embed_batch_scratch[j])
                            .map_err(|e| format!("begin_token_hidden failed: {e}"))?;
                    }
                    let refs: [&[f32]; MAX_BATCH_M] =
                        core::array::from_fn(|j| &self.embed_batch_scratch[j][..h_dim]);
                    self.gpu
                        .run_dense_forward_batch_on_device(
                            &mut *self.cortex,
                            &refs[..m],
                            &pos_thw[..m],
                            idx,
                            m,
                        )
                        .map_err(|e| format!("dense prefill batch failed: {e}"))?;
                    self.telemetry.dense_gpu_ffn_launches += (m as u64) * num_layers_u64;
                    idx += m;
                    self.pos = idx;
                }
                // Final prompt token (`M = 1`) computes logits on GPU.
                let last_idx = prompt_tokens - 1;
                let p = last_idx as u32;
                self.gpu
                    .run_dense_token_forward_logits_on_device(
                        &mut *self.cortex,
                        prompt_ids[last_idx],
                        last_idx,
                        [p, p, p],
                        &mut self.embed_batch_scratch[0],
                        &mut self.logits_scratch,
                    )
                    .map_err(|e| format!("dense prefill final token failed: {e}"))?;
                self.telemetry.dense_gpu_ffn_launches += num_layers_u64;
                self.pos = prompt_tokens;
                let _ = self.gpu.download_final_norm_single_on_device(
                    &mut *self.cortex,
                    &mut self.last_hidden_single,
                );
                let snap_res = self.gpu.snapshot_prefix_state(
                    &mut *self.cortex,
                    &prompt_ids,
                    &[],
                    &self.last_hidden_single,
                );
                if let Ok(snap) = snap_res {
                    self.cached_prefix_tokens = prompt_ids.clone();
                    self.cached_prefix_snap = Some(snap);
                    self.cached_prefix_logits = self.logits_scratch.clone();
                    self.cached_prefix_tainted = tainted;
                }
                self.logits_scratch.clone()
            };

        let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let decode_t0 = Instant::now();

        let has_valid_mask = self.valid_vocab_mask.iter().any(|&v| v);
        let first_valid_id = self
            .valid_vocab_mask
            .iter()
            .position(|&v| v)
            .unwrap_or(0);
        let mut masked_logits = vec![f32::NEG_INFINITY; vocab_size];
        let mask_logits_into = |src: &[f32], mask: &[bool], dst: &mut [f32]| {
            let n = src.len().min(dst.len());
            if has_valid_mask {
                for i in 0..n {
                    dst[i] = if mask.get(i).copied().unwrap_or(false) {
                        src[i]
                    } else {
                        f32::NEG_INFINITY
                    };
                }
            } else {
                dst[..n].copy_from_slice(&src[..n]);
            }
            if !allowed_ids_turn.is_empty() {
                let mut keep = vec![false; n];
                let mut any_keep = false;
                for &aid in &allowed_ids_turn {
                    let idx = aid as usize;
                    if idx < n && dst[idx].is_finite() {
                        keep[idx] = true;
                        any_keep = true;
                    }
                }
                if any_keep {
                    for i in 0..n {
                        if !keep[i] {
                            dst[i] = f32::NEG_INFINITY;
                        }
                    }
                }
            }
        };

        let ext_params = ext_sampling.unwrap_or_default();
        let has_ext_penalties = ext_sampling.is_some_and(|p| {
            p.min_p > 0.0
                || p.presence_penalty != 0.0
                || p.frequency_penalty != 0.0
                || (p.repetition_penalty - 1.0).abs() > 1e-6
        });

        let mut generated_ids = Vec::with_capacity(max_new_tokens);
        let mut finish_by_stop = false;
        let mut cancelled = false;
        let mut stop_truncated_text: Option<String> = None;
        let mut stream_decoder = IncrementalUtf8StreamDecoder::new(true);
        let mut emitted_bytes = 0usize;
        let mut last_tok: Option<u32> = None;

        for step in 0..max_new_tokens {
            let next_tok = if step == 0 {
                mask_logits_into(&first_token_logits, &self.valid_vocab_mask, &mut masked_logits);
                if let Some(ref masker) = gbnf_masker {
                    masker.mask_logits(&mut masked_logits, &self.valid_vocab_mask)?;
                }
                if has_ext_penalties {
                    let mut p = ext_params;
                    p.temperature = temperature;
                    p.top_p = top_p;
                    sample_logits_extended_f32(&masked_logits, &generated_ids, &p, &mut rng_state)
                } else if is_greedy {
                    sample_token_f32(&masked_logits, 0.0)
                } else {
                    sample_token_top_p_f32(&masked_logits, temperature, top_p, &mut rng_state)
                }
            } else {
                if self.pos >= self.max_seq_len {
                    break;
                }
                let prev_tok = last_tok.unwrap_or(first_valid_id as u32);
                let cur_pos = self.pos;
                let p_u32 = cur_pos as u32;
                if !allowed_ids_turn.is_empty() || gbnf_masker.is_some() {
                    self.gpu
                        .run_dense_token_forward_logits_on_device(
                            &mut *self.cortex,
                            prev_tok,
                            cur_pos,
                            [p_u32, p_u32, p_u32],
                            &mut self.embed_batch_scratch[0],
                            &mut self.logits_scratch,
                        )
                        .map_err(|e| format!("dense decode logits failed: {e}"))?;
                    self.telemetry.dense_gpu_ffn_launches += num_layers_u64;
                    self.pos += 1;
                    mask_logits_into(&self.logits_scratch, &self.valid_vocab_mask, &mut masked_logits);
                    if let Some(ref masker) = gbnf_masker {
                        masker.mask_logits(&mut masked_logits, &self.valid_vocab_mask)?;
                    }
                    if has_ext_penalties {
                        let mut p = ext_params;
                        p.temperature = temperature;
                        p.top_p = top_p;
                        sample_logits_extended_f32(&masked_logits, &generated_ids, &p, &mut rng_state)
                    } else if is_greedy {
                        sample_token_f32(&masked_logits, 0.0)
                    } else {
                        sample_token_top_p_f32(&masked_logits, temperature, top_p, &mut rng_state)
                    }
                } else if is_greedy && !has_ext_penalties {
                    self.gpu
                        .begin_token_hidden(prev_tok, &mut self.embed_batch_scratch[0])
                        .map_err(|e| format!("begin_token_hidden failed: {e}"))?;
                    let refs = [&self.embed_batch_scratch[0][..h_dim]];
                    self.gpu
                        .run_dense_forward_batch_on_device(
                            &mut *self.cortex,
                            &refs,
                            &[[p_u32, p_u32, p_u32]],
                            cur_pos,
                            1,
                        )
                        .map_err(|e| format!("dense decode step failed: {e}"))?;
                    let (argmax_id, _, _) = self
                        .gpu
                        .run_final_lm_head_greedy_stats_on_device(&mut *self.cortex)
                        .map_err(|e| format!("dense decode greedy stats failed: {e}"))?;
                    self.telemetry.dense_gpu_ffn_launches += num_layers_u64;
                    self.pos += 1;
                    argmax_id
                } else {
                    rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let mut gp = if is_greedy {
                        GpuSamplerParams::greedy()
                    } else {
                        GpuSamplerParams::stochastic(temperature, top_p, ext_params.min_p, rng_state)
                    };
                    if has_ext_penalties {
                        gp = gp.with_penalties(
                            ext_params.presence_penalty,
                            ext_params.frequency_penalty,
                            ext_params.repetition_penalty,
                        );
                    }
                    gp.auto_record_sampled = true;
                    let stats = self
                        .gpu
                        .run_dense_token_forward_sample_on_device(
                            &mut *self.cortex,
                            &mut self.gpu_sampler,
                            prev_tok,
                            cur_pos,
                            [p_u32, p_u32, p_u32],
                            &mut self.embed_batch_scratch[0],
                            &gp,
                        )
                        .map_err(|e| format!("dense decode gpu_sampler failed: {e}"))?;
                    self.telemetry.dense_gpu_ffn_launches += num_layers_u64;
                    self.pos += 1;
                    stats.sampled_id
                }
            };

            if let Some(ref mut masker) = gbnf_masker {
                masker.advance_token(next_tok)?;
                if masker.is_stop(next_tok) || self.eos_token_ids.contains(&next_tok) {
                    if masker.can_terminate() {
                        finish_by_stop = true;
                        break;
                    }
                    return Err(
                        "GBNF masking error: EOS sampled before grammar can terminate".to_owned(),
                    );
                }
            } else if self.eos_token_ids.contains(&next_tok) {
                finish_by_stop = true;
                break;
            }
            if step == 0 && has_ext_penalties {
                let _ = self.gpu_sampler.record_token(&mut *self.cortex, next_tok);
            }
            generated_ids.push(next_tok);
            last_tok = Some(next_tok);

            if let Ok(cur_text) = stream_decoder.push_token(&self.tokenizer, next_tok) {
                match check_stop_sequences(cur_text, stop_sequences) {
                    StopMatchOutcome::Continue { safe_emit_len } => {
                        if safe_emit_len > emitted_bytes {
                            if let Some(cb) = on_token.as_mut() {
                                let delta = safe_utf8_slice(cur_text, emitted_bytes, safe_emit_len);
                                if !delta.is_empty()
                                    && !cb(next_tok, delta, prompt_tokens, generated_ids.len())
                                {
                                    emitted_bytes = safe_emit_len;
                                    cancelled = true;
                                    break;
                                }
                            }
                            emitted_bytes = safe_emit_len;
                        }
                    }
                    StopMatchOutcome::Matched { prefix_len, .. } => {
                        if prefix_len > emitted_bytes {
                            if let Some(cb) = on_token.as_mut() {
                                let delta = safe_utf8_slice(cur_text, emitted_bytes, prefix_len);
                                if !delta.is_empty() {
                                    let _ = cb(next_tok, delta, prompt_tokens, generated_ids.len());
                                }
                            }
                            emitted_bytes = prefix_len;
                        }
                        stop_truncated_text = Some(safe_utf8_slice(cur_text, 0, prefix_len).to_owned());
                        finish_by_stop = true;
                        break;
                    }
                }
            }
        }

        let full_decoded = stream_decoder.finish();
        let response_text = if let Some(trunc) = stop_truncated_text {
            trunc
        } else {
            if !cancelled && full_decoded.len() > emitted_bytes {
                if let Some(cb) = on_token.as_mut() {
                    let tail = safe_utf8_slice(&full_decoded, emitted_bytes, full_decoded.len());
                    if !tail.is_empty() {
                        let lt = generated_ids.last().copied().unwrap_or(0);
                        let _ = cb(lt, tail, prompt_tokens, generated_ids.len());
                    }
                }
            }
            full_decoded
        };
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let decode_ms = decode_t0.elapsed().as_secs_f64() * 1000.0;
        let reused_delta = self
            .telemetry
            .prefix_cache_reused_tokens
            .saturating_sub(prev_reused);
        let executed_prefill = prompt_tokens.saturating_sub(reused_delta as usize).max(1);
        let prefill_tok_s = if ttft_ms > 0.0 {
            (executed_prefill as f64) * 1000.0 / ttft_ms
        } else {
            0.0
        };
        let decode_tok_s = if decode_ms > 0.0 {
            (generated_ids.len() as f64) * 1000.0 / decode_ms
        } else {
            0.0
        };
        let sol_rep = compute_sol_pct(
            self.cortex.allocated_device_bytes().min(u64::MAX / 4),
            (self.gpu.header().hidden_dim as u64)
                .saturating_mul(self.gpu.header().num_layers as u64)
                .saturating_mul(generated_ids.len().max(1) as u64)
                .saturating_mul(4),
            (decode_ms / 1000.0).max(1e-6),
            self.cortex.device_caps().estimated_vram_bw_gbs.max(1.0) as f64,
            20.0,
        );
        self.last_kv_free_pct = if self.max_seq_len > 0 {
            ((self.max_seq_len.saturating_sub(self.pos) as f32) * 100.0
                / (self.max_seq_len as f32))
                .clamp(0.0, 100.0)
        } else {
            100.0
        };
        self.last_turn_timings = TurnTimingsReport {
            ttft_ms,
            prefill_tok_s,
            decode_tok_s,
            spec_proposed: 0,
            spec_accepted: 0,
            gpu_hit_pct: 100.0,
            sol_pct: sol_rep.effective_sol_pct,
            cached_prompt_tokens: reused_delta.min(u32::MAX as u64) as u32,
            reasoning_tokens: 0,
        };

        Ok(ComposableTurnResult {
            prompt_tokens,
            generated_ids,
            response_text,
            elapsed_ms,
            finish_by_stop,
            telemetry: self.telemetry.clone(),
            first_token_logits,
        })
    }
}

enum UnifiedEngineCore {
    HeterogeneousGpu(Box<HeterogeneousInferenceEngine>),
    DenseGpu(Box<DenseGpuBackend>),
    CompactComposable(Box<CompactComposableBackend>),
    UniversalGraph(Box<UniversalGraphRuntime>),
    Unloaded,
}

/// Converged single-path native inference engine (`U2-4`) uniting `DHHOT002` v2 (`Qwen3.6`),
/// `DHHOT002` v3 GPU+CPU `Qwen4` MoE, and `DHHOT002` v3 `GQA Dense` (`Llama`, `Qwen2.5/3`,
/// `Gemma`, `Mistral`) behind ONE unified lifecycle with unload-before-load `0 B` VRAM leak live
/// cross-family hot-swap.
pub struct UnifiedComposableEngine {
    core: UnifiedEngineCore,
    arch_spec: ModelArchSpec,
    descriptor: ModelDescriptor,
    model_id: String,
    model_dir: PathBuf,
    prefer_sim: bool,
    max_seq_len: usize,
    vram_headroom_pct: f64,
    default_telemetry: ComposableV3Telemetry,
    last_midpoint_swap_vram_bytes: u64,
}

/// Backwards-compatible type alias pointing all legacy `ComposableV3Engine` callers directly to
/// [`UnifiedComposableEngine`].
pub type ComposableV3Engine = UnifiedComposableEngine;

impl UnifiedComposableEngine {
    fn load_core_and_meta(
        model_dir: &Path,
        prefer_sim: bool,
        max_seq_len: usize,
        vram_headroom_pct: f64,
    ) -> Result<(UnifiedEngineCore, ModelArchSpec, ModelDescriptor, String), String> {
        let dir_id = model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("daehan-native")
            .to_owned();

        let hot_path = model_dir.join("model.daehan-hot");
        if !hot_path.is_file() && model_dir.join("config.json").is_file() {
            let rt = UniversalGraphRuntime::load_from_dir(model_dir, max_seq_len)?;
            let graph = rt.neural_graph().clone();
            let arch = arch_spec_from_neural_graph(&graph);
            let caps = BackendCapabilities {
                supports_streaming: true,
                supports_tools: true,
                supports_vision: graph.has_vision,
                supports_speculative: graph.has_mtp,
                supports_ple: arch.has_ple,
                max_context_tokens: max_seq_len as u32,
            };
            let desc = ModelDescriptor {
                id: dir_id.clone(),
                display_name: format!("{} (Universal Direct Safetensors)", graph.family_id),
                backend: BackendKind::NativeDaehan,
                arch_spec: Some(arch.clone()),
                capabilities: caps,
                quantization_label: "DirectSafetensors".to_owned(),
            };
            return Ok((
                UnifiedEngineCore::UniversalGraph(Box::new(rt)),
                arch,
                desc,
                dir_id,
            ));
        }

        let mut f = File::open(&hot_path)
            .map_err(|e| format!("failed to open '{}': {e}", hot_path.display()))?;
        let mut hdr_buf = [0u8; HOT_WEIGHTS_HEADER_SIZE];
        f.read_exact(&mut hdr_buf)
            .map_err(|e| format!("failed to read DHHOT002 header '{}': {e}", hot_path.display()))?;
        let hdr = HotWeightsHeader::from_le_bytes(&hdr_buf);
        if hdr.magic != DAEHAN_HOT_MAGIC {
            return Err(format!("invalid DHHOT002 magic in '{}'", hot_path.display()));
        }

        match hdr.abi_version {
            DAEHAN_HOT_ABI_VERSION => {
                let eng = HeterogeneousInferenceEngine::load_with_headroom(
                    model_dir,
                    prefer_sim,
                    max_seq_len,
                    vram_headroom_pct,
                )?;
                let arch = infer_qwen36_arch_spec_for_unified(eng.header());
                let caps = BackendCapabilities {
                    supports_streaming: true,
                    supports_tools: true,
                    supports_vision: eng.has_vision_encoder(),
                    supports_speculative: true,
                    supports_ple: false,
                    max_context_tokens: max_seq_len as u32,
                };
                let desc = ModelDescriptor {
                    id: dir_id.clone(),
                    display_name: format!("{} (Native DHHOT002 v2)", arch.arch_name),
                    backend: BackendKind::NativeDaehan,
                    arch_spec: Some(arch.clone()),
                    capabilities: caps,
                    quantization_label: "I8RowScale+Q4/VQ".to_owned(),
                };
                Ok((
                    UnifiedEngineCore::HeterogeneousGpu(Box::new(eng)),
                    arch,
                    desc,
                    dir_id,
                ))
            }
            DAEHAN_HOT_ABI_VERSION_V3 => {
                let has_arch_sidecar = model_dir.join(MODEL_ARCH_SIDECAR_FILENAME).is_file();
                let is_large_moe_v3 = hdr.experts_per_layer > 0
                    && model_dir.join("model.daehan-slab").is_file()
                    && (hdr.hidden_dim >= 1024 || !has_arch_sidecar);
                let has_vision_sidecar = model_dir.join("model.daehan-vis").is_file();
                let try_dense_gpu = hdr.experts_per_layer == 0 && !has_vision_sidecar;
                if is_large_moe_v3 {
                    let eng = HeterogeneousInferenceEngine::load_with_headroom(
                        model_dir,
                        prefer_sim,
                        max_seq_len,
                        vram_headroom_pct,
                    )?;
                    let mut arch = infer_qwen36_arch_spec_for_unified(eng.header());
                    if eng.is_hc4() {
                        arch.arch_name =
                            format!("Qwen4-{}L-{}E", hdr.num_layers, hdr.experts_per_layer);
                        arch.gemma_rms_norm_offset = true;
                        arch.deltanet_output_gate_sigmoid = true;
                    }
                    arch.has_ple = eng.has_ple();
                    arch.mtp_num_layers = u16::from(eng.has_mtp());
                    let caps = BackendCapabilities {
                        supports_streaming: true,
                        supports_tools: true,
                        supports_vision: eng.has_vision_encoder(),
                        supports_speculative: true,
                        supports_ple: eng.has_ple(),
                        max_context_tokens: max_seq_len as u32,
                    };
                    let quant_label = match eng.slab_q4_quant() {
                        Some(daehan_contract::WeightQuantKind::Iq4Xs) => "W4+IQ4_XS",
                        Some(daehan_contract::WeightQuantKind::Q4K) => "W4+Q4_K",
                        _ => "W4+VQ165",
                    }
                    .to_owned();
                    let desc = ModelDescriptor {
                        id: dir_id.clone(),
                        display_name: format!("{} (Native DHHOT002 v3 GPU)", arch.arch_name),
                        backend: BackendKind::NativeDaehan,
                        arch_spec: Some(arch.clone()),
                        capabilities: caps,
                        quantization_label: quant_label,
                    };
                    Ok((
                        UnifiedEngineCore::HeterogeneousGpu(Box::new(eng)),
                        arch,
                        desc,
                        dir_id,
                    ))
                } else if try_dense_gpu {
                    match DenseGpuBackend::load_with_headroom(
                        model_dir,
                        prefer_sim,
                        max_seq_len,
                        vram_headroom_pct,
                    ) {
                        Ok(eng) => {
                            let arch = eng.arch_spec().clone();
                            let caps = BackendCapabilities {
                                supports_streaming: true,
                                supports_tools: true,
                                supports_vision: false,
                                supports_speculative: false,
                                supports_ple: false,
                                max_context_tokens: max_seq_len as u32,
                            };
                            let quant_label = match eng.gpu.detected_dense_weight_dtype() {
                                HotTensorDtypeV3::Iq4Xs => "W4+IQ4_XS",
                                HotTensorDtypeV3::Q4K => "W4+Q4_K",
                                HotTensorDtypeV3::F32 => "F32",
                                _ => "I8RowScale",
                            }
                            .to_owned();
                            let desc = ModelDescriptor {
                                id: dir_id.clone(),
                                display_name: format!(
                                    "{} (Native DHHOT002 v3 Dense GPU)",
                                    arch.arch_name
                                ),
                                backend: BackendKind::NativeDaehan,
                                arch_spec: Some(arch.clone()),
                                capabilities: caps,
                                quantization_label: quant_label,
                            };
                            Ok((
                                UnifiedEngineCore::DenseGpu(Box::new(eng)),
                                arch,
                                desc,
                                dir_id,
                            ))
                        }
                        Err(dense_err) if has_arch_sidecar => {
                            let eng = CompactComposableBackend::load_with_headroom(
                                model_dir,
                                prefer_sim,
                                max_seq_len,
                                vram_headroom_pct,
                            )
                            .map_err(|fb_err| {
                                format!("DenseGpu load failed ({dense_err}); fallback failed: {fb_err}")
                            })?;
                            let arch = eng.arch_spec().clone();
                            let caps = BackendCapabilities {
                                supports_streaming: true,
                                supports_tools: true,
                                supports_vision: has_vision_sidecar,
                                supports_speculative: arch.mtp_num_layers > 0,
                                supports_ple: arch.has_ple,
                                max_context_tokens: max_seq_len as u32,
                            };
                            let quant_label = if arch.has_ple {
                                "W4+IQ4_XS+NF4_G32".to_owned()
                            } else {
                                "I8RowScale".to_owned()
                            };
                            let desc = ModelDescriptor {
                                id: dir_id.clone(),
                                display_name: format!("{} (Native DHHOT002 v3)", arch.arch_name),
                                backend: BackendKind::NativeDaehan,
                                arch_spec: Some(arch.clone()),
                                capabilities: caps,
                                quantization_label: quant_label,
                            };
                            Ok((
                                UnifiedEngineCore::CompactComposable(Box::new(eng)),
                                arch,
                                desc,
                                dir_id,
                            ))
                        }
                        Err(dense_err) => Err(dense_err),
                    }
                } else {
                    let eng = CompactComposableBackend::load_with_headroom(
                        model_dir,
                        prefer_sim,
                        max_seq_len,
                        vram_headroom_pct,
                    )?;
                    let arch = eng.arch_spec().clone();
                    let caps = BackendCapabilities {
                        supports_streaming: true,
                        supports_tools: true,
                        supports_vision: has_vision_sidecar,
                        supports_speculative: arch.mtp_num_layers > 0,
                        supports_ple: arch.has_ple,
                        max_context_tokens: max_seq_len as u32,
                    };
                    let quant_label = if arch.has_ple {
                        "W4+IQ4_XS+NF4_G32".to_owned()
                    } else {
                        "I8RowScale".to_owned()
                    };
                    let desc = ModelDescriptor {
                        id: dir_id.clone(),
                        display_name: format!("{} (Native DHHOT002 v3)", arch.arch_name),
                        backend: BackendKind::NativeDaehan,
                        arch_spec: Some(arch.clone()),
                        capabilities: caps,
                        quantization_label: quant_label,
                    };
                    Ok((
                        UnifiedEngineCore::CompactComposable(Box::new(eng)),
                        arch,
                        desc,
                        dir_id,
                    ))
                }
            }
            other => Err(format!(
                "unsupported DHHOT002 abi_version {other} in '{}'",
                hot_path.display()
            )),
        }
    }

    /// Auto-detect `DHHOT002` v2 / v3 (Dense or MoE) and load with default `50%` headroom
    /// (`<= 50%` active VRAM).
    pub fn load(model_dir: &Path, prefer_sim: bool, max_seq_len: usize) -> Result<Self, String> {
        Self::load_with_headroom(model_dir, prefer_sim, max_seq_len, DEFAULT_VRAM_HEADROOM_PCT)
    }

    /// Load with explicit proportional `--vram-headroom-pct` floor (`>= 12.0`).
    pub fn load_with_headroom(
        model_dir: &Path,
        prefer_sim: bool,
        max_seq_len: usize,
        vram_headroom_pct: f64,
    ) -> Result<Self, String> {
        Self::load_with_headroom_and_kv_quant(
            model_dir,
            prefer_sim,
            max_seq_len,
            vram_headroom_pct,
            KvQuantMode::RhtInt8,
        )
    }

    /// Load with explicit proportional VRAM headroom floor and `KvQuantMode` (`rht_int8` | `f32`).
    pub fn load_with_headroom_and_kv_quant(
        model_dir: &Path,
        prefer_sim: bool,
        max_seq_len: usize,
        vram_headroom_pct: f64,
        kv_quant_mode: KvQuantMode,
    ) -> Result<Self, String> {
        let (mut core, arch_spec, descriptor, model_id) =
            Self::load_core_and_meta(model_dir, prefer_sim, max_seq_len, vram_headroom_pct)?;
        match &mut core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => {
                if eng.kv_quant_mode() != kv_quant_mode {
                    let _ = eng.set_kv_quant_mode(kv_quant_mode);
                }
            }
            UnifiedEngineCore::DenseGpu(eng) => {
                if eng.kv_quant_mode() != kv_quant_mode {
                    let _ = eng.set_kv_quant_mode(kv_quant_mode);
                }
            }
            UnifiedEngineCore::CompactComposable(eng) => {
                eng.set_kv_quant_mode(kv_quant_mode)?;
            }
            UnifiedEngineCore::UniversalGraph(_) | UnifiedEngineCore::Unloaded => {}
        }
        Ok(Self {
            core,
            arch_spec,
            descriptor,
            model_id,
            model_dir: model_dir.to_path_buf(),
            prefer_sim,
            max_seq_len,
            vram_headroom_pct,
            default_telemetry: ComposableV3Telemetry::default(),
            last_midpoint_swap_vram_bytes: 0,
        })
    }

    /// Wrap an already-constructed [`HeterogeneousInferenceEngine`] inside [`UnifiedComposableEngine`].
    #[must_use]
    pub fn from_heterogeneous(
        model_id: impl Into<String>,
        model_dir: PathBuf,
        engine: HeterogeneousInferenceEngine,
        max_seq_len: usize,
    ) -> Self {
        let id = model_id.into();
        let arch_spec = infer_qwen36_arch_spec_for_unified(engine.header());
        let vram_headroom_pct = engine.vram_headroom_pct();
        let caps = BackendCapabilities {
            supports_streaming: true,
            supports_tools: true,
            supports_vision: engine.has_vision_encoder(),
            supports_speculative: true,
            supports_ple: engine.has_ple(),
            max_context_tokens: max_seq_len as u32,
        };
        let descriptor = ModelDescriptor {
            id: id.clone(),
            display_name: format!("{} (Native DHHOT002)", arch_spec.arch_name),
            backend: BackendKind::NativeDaehan,
            arch_spec: Some(arch_spec.clone()),
            capabilities: caps,
            quantization_label: "I8RowScale+Q4/VQ".to_owned(),
        };
        Self {
            core: UnifiedEngineCore::HeterogeneousGpu(Box::new(engine)),
            arch_spec,
            descriptor,
            model_id: id,
            model_dir,
            prefer_sim: false,
            max_seq_len,
            vram_headroom_pct,
            default_telemetry: ComposableV3Telemetry::default(),
            last_midpoint_swap_vram_bytes: 0,
        }
    }

    /// Explicitly release ALL GPU allocations of the active model before unloading or hot-swapping,
    /// returning remaining allocated device bytes (`0` expected for `0 B` VRAM leak invariant).
    pub fn release_gpu_resources(&mut self) -> Result<u64, String> {
        let rem = match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.release_gpu_resources()?,
            UnifiedEngineCore::DenseGpu(eng) => eng.release_gpu_resources()?,
            UnifiedEngineCore::CompactComposable(eng) => eng.release_gpu_resources()?,
            UnifiedEngineCore::UniversalGraph(_) | UnifiedEngineCore::Unloaded => 0,
        };
        self.core = UnifiedEngineCore::Unloaded;
        Ok(rem)
    }

    /// Atomic unload-before-load cross-family hot-swap (`U2-4`):
    /// 1. Explicitly releases ALL GPU allocations of the current model BEFORE loading the next.
    /// 2. Asserts `midpoint_vram_bytes == 0` (`0 B` VRAM leak invariant, `0` transient `2x` OOM).
    /// 3. Loads `next_model_dir` (Dense <-> MoE / `v2` <-> `v3`) and returns the new [`ModelDescriptor`].
    pub fn hot_swap_model(&mut self, next_model_dir: &Path) -> Result<ModelDescriptor, String> {
        let midpoint_bytes = self.release_gpu_resources()?;
        self.last_midpoint_swap_vram_bytes = midpoint_bytes;
        if midpoint_bytes != 0 {
            return Err(format!(
                "unload-before-load hot-swap midpoint VRAM leak detected: {midpoint_bytes} B != 0 B"
            ));
        }
        let (core, arch_spec, descriptor, model_id) = Self::load_core_and_meta(
            next_model_dir,
            self.prefer_sim,
            self.max_seq_len,
            self.vram_headroom_pct,
        )?;
        self.core = core;
        self.arch_spec = arch_spec;
        self.descriptor = descriptor.clone();
        self.model_id = model_id;
        self.model_dir = next_model_dir.to_path_buf();
        Ok(descriptor)
    }

    #[must_use]
    pub fn allocated_device_bytes(&self) -> u64 {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.allocated_device_bytes(),
            UnifiedEngineCore::DenseGpu(eng) => eng.allocated_device_bytes(),
            UnifiedEngineCore::CompactComposable(eng) => eng.allocated_device_bytes(),
            UnifiedEngineCore::UniversalGraph(_) | UnifiedEngineCore::Unloaded => 0,
        }
    }

    /// Authoritative [`NeuralGraphSpec`] when running on the universal direct graph core.
    #[must_use]
    pub fn neural_graph_spec(&self) -> Option<&NeuralGraphSpec> {
        match &self.core {
            UnifiedEngineCore::UniversalGraph(rt) => Some(rt.neural_graph()),
            _ => None,
        }
    }

    /// Segment-bounded [`PlannerGeometry`] when running on the universal direct graph core.
    #[must_use]
    pub fn planner_geometry(&self) -> Option<&PlannerGeometry> {
        match &self.core {
            UnifiedEngineCore::UniversalGraph(rt) => Some(rt.planner_geometry()),
            _ => None,
        }
    }

    /// Execute one causal forward step returning full vocabulary logits.
    pub fn forward_token_logits(&mut self, token_id: u32, seq_pos: usize) -> Result<Vec<f32>, String> {
        match &mut self.core {
            UnifiedEngineCore::UniversalGraph(rt) => rt.forward_token_logits(token_id, seq_pos),
            UnifiedEngineCore::DenseGpu(eng) => eng.forward_token_logits(token_id, seq_pos),
            UnifiedEngineCore::CompactComposable(eng) => eng.forward_token_logits(token_id, seq_pos),
            UnifiedEngineCore::HeterogeneousGpu(_) => {
                Err("forward_token_logits direct step is supported on UniversalGraph / DenseGpu / CompactComposable cores".to_owned())
            }
            UnifiedEngineCore::Unloaded => Err("UnifiedComposableEngine is unloaded".to_owned()),
        }
    }

    /// Execute a `0`-token `lm_head`-bypass prefill over `text` and return the real final hidden
    /// state vector (`M27`). Fail-closed when unloaded or empty.
    pub fn embed_hidden_state(&mut self, text: &str) -> Result<Vec<f32>, String> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err("embed_hidden_state requires non-empty text".to_owned());
        }
        match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.embed_hidden_state(trimmed),
            UnifiedEngineCore::DenseGpu(eng) => eng.embed_hidden_state(trimmed),
            UnifiedEngineCore::CompactComposable(eng) => {
                let tokens = eng.tokenizer.encode(trimmed);
                if tokens.is_empty() {
                    return Err("embed_hidden_state tokenizer produced 0 tokens".to_owned());
                }
                eng.reset_kv_and_state();
                let res = (|| -> Result<Vec<f32>, String> {
                    for (pos, &tok) in tokens.iter().enumerate() {
                        let p = ((pos as i64) + eng.rope_delta).max(0) as u32;
                        let _ = eng.forward_token_step(tok, None, pos, [p, p, p], false)?;
                    }
                    Ok(eng.last_hidden_single().to_vec())
                })();
                eng.reset_kv_and_state();
                res
            }
            UnifiedEngineCore::UniversalGraph(rt) => {
                let tokens = rt.tokenizer().encode(trimmed);
                if tokens.is_empty() {
                    return Err("embed_hidden_state tokenizer produced 0 tokens".to_owned());
                }
                rt.reset_state();
                let res = (|| -> Result<Vec<f32>, String> {
                    for (pos, &tok) in tokens.iter().enumerate() {
                        let _ = rt.forward_token_logits(tok, pos)?;
                    }
                    Ok(rt.last_hidden().to_vec())
                })();
                rt.reset_state();
                res
            }
            UnifiedEngineCore::Unloaded => Err("UnifiedComposableEngine is unloaded".to_owned()),
        }
    }

    /// Snapshot causal state on `UniversalGraph` (`0.0` drift restore).
    pub fn snapshot_universal_state(&self) -> Result<UniversalGraphStateSnapshot, String> {
        match &self.core {
            UnifiedEngineCore::UniversalGraph(rt) => Ok(rt.snapshot_state()),
            _ => Err("snapshot_universal_state requires UniversalGraph core".to_owned()),
        }
    }

    /// Restore causal state on `UniversalGraph` (`0.0` drift continuation).
    pub fn restore_universal_state(
        &mut self,
        snap: &UniversalGraphStateSnapshot,
    ) -> Result<(), String> {
        match &mut self.core {
            UnifiedEngineCore::UniversalGraph(rt) => rt.restore_state(snap),
            _ => Err("restore_universal_state requires UniversalGraph core".to_owned()),
        }
    }

    #[must_use]
    pub const fn last_midpoint_swap_vram_bytes(&self) -> u64 {
        self.last_midpoint_swap_vram_bytes
    }

    #[must_use]
    pub const fn is_loaded(&self) -> bool {
        !matches!(self.core, UnifiedEngineCore::Unloaded)
    }

    #[must_use]
    pub fn is_heterogeneous_gpu(&self) -> bool {
        matches!(self.core, UnifiedEngineCore::HeterogeneousGpu(_))
    }

    /// Returns `true` when executing a Dense (`experts_per_layer == 0`) model on the single
    /// `HotGpuModelRuntime` GPU Hot Spine (`0` per-layer CPU `matvec_f32`, `0` PCIe ping-pong).
    #[must_use]
    pub fn is_dense_gpu(&self) -> bool {
        matches!(self.core, UnifiedEngineCore::DenseGpu(_))
    }

    #[must_use]
    pub fn as_heterogeneous(&self) -> Option<&HeterogeneousInferenceEngine> {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => Some(eng),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_heterogeneous_mut(&mut self) -> Option<&mut HeterogeneousInferenceEngine> {
        match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => Some(eng),
            _ => None,
        }
    }

    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    #[must_use]
    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    #[must_use]
    pub fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    #[must_use]
    pub fn arch_spec(&self) -> &ModelArchSpec {
        &self.arch_spec
    }

    #[must_use]
    pub fn header(&self) -> &HotWeightsHeader {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.header(),
            UnifiedEngineCore::DenseGpu(eng) => eng.header(),
            UnifiedEngineCore::CompactComposable(eng) => eng.header(),
            UnifiedEngineCore::UniversalGraph(_) | UnifiedEngineCore::Unloaded => {
                panic!("UnifiedComposableEngine has no DHHOT002 header")
            }
        }
    }

    #[must_use]
    pub fn backend_kind(&self) -> CortexBackendKind {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.backend_kind(),
            UnifiedEngineCore::DenseGpu(eng) => eng.backend_kind(),
            UnifiedEngineCore::CompactComposable(eng) => eng.backend_kind(),
            UnifiedEngineCore::UniversalGraph(_) | UnifiedEngineCore::Unloaded => {
                CortexBackendKind::SimFallback
            }
        }
    }

    #[must_use]
    pub fn telemetry(&self) -> &ComposableV3Telemetry {
        match &self.core {
            UnifiedEngineCore::DenseGpu(eng) => eng.telemetry(),
            UnifiedEngineCore::CompactComposable(eng) => eng.telemetry(),
            _ => &self.default_telemetry,
        }
    }

    #[must_use]
    pub fn last_hidden_single(&self) -> &[f32] {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.last_final_post_norm(),
            UnifiedEngineCore::DenseGpu(eng) => eng.last_hidden_single(),
            UnifiedEngineCore::CompactComposable(eng) => eng.last_hidden_single(),
            UnifiedEngineCore::UniversalGraph(rt) => rt.last_hidden(),
            UnifiedEngineCore::Unloaded => &[],
        }
    }

    #[must_use]
    pub fn is_slab_file_backed(&self) -> bool {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.is_slab_file_backed(),
            UnifiedEngineCore::CompactComposable(eng) => eng.is_slab_file_backed(),
            UnifiedEngineCore::DenseGpu(_)
            | UnifiedEngineCore::UniversalGraph(_)
            | UnifiedEngineCore::Unloaded => false,
        }
    }

    #[must_use]
    pub fn has_vision_encoder(&self) -> bool {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.has_vision_encoder(),
            UnifiedEngineCore::CompactComposable(eng) => eng.has_vision_encoder(),
            UnifiedEngineCore::UniversalGraph(rt) => rt.neural_graph().has_vision,
            UnifiedEngineCore::DenseGpu(_) | UnifiedEngineCore::Unloaded => false,
        }
    }

    /// Query live `(vram_free_mib, vram_total_mib)` for daemon telemetry (`(0.0, 0.0)` when unloaded).
    #[must_use]
    pub fn query_vram_free_and_total_mib(&mut self) -> (f64, f64) {
        match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => {
                let (tot, free, _) = eng.query_effective_free_vram_mib();
                (free, tot)
            }
            UnifiedEngineCore::DenseGpu(eng) => (
                eng.cortex.query_free_vram_bytes() as f64 / 1_048_576.0,
                eng.cortex.device_caps().total_vram_bytes as f64 / 1_048_576.0,
            ),
            UnifiedEngineCore::CompactComposable(eng) => (
                eng.cortex.query_free_vram_bytes() as f64 / 1_048_576.0,
                eng.cortex.device_caps().total_vram_bytes as f64 / 1_048_576.0,
            ),
            UnifiedEngineCore::UniversalGraph(_) | UnifiedEngineCore::Unloaded => (0.0, 0.0),
        }
    }

    #[must_use]
    pub fn total_hot_expert_evals(&self) -> u64 {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.total_hot_expert_evals(),
            _ => 0,
        }
    }

    #[must_use]
    pub fn total_cold_expert_evals(&self) -> u64 {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.total_cold_expert_evals(),
            _ => 0,
        }
    }

    #[must_use]
    pub fn sleep_generation(&self) -> Option<Arc<LoadedSleepGeneration>> {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.sleep_generation(),
            _ => None,
        }
    }

    #[must_use]
    pub fn turn_final_post_norms(&self) -> (&[f32], usize, usize) {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.turn_final_post_norms(),
            _ => (&[], 0, 0),
        }
    }

    #[must_use]
    pub fn vram_headroom_pct(&self) -> f64 {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.vram_headroom_pct(),
            UnifiedEngineCore::DenseGpu(eng) => eng.vram_headroom_pct,
            _ => self.vram_headroom_pct,
        }
    }

    /// Install an optional compact `16 B` GPU sampler provider on the active heterogeneous engine.
    pub fn set_compact_sampler_provider(
        &mut self,
        provider: Option<Box<dyn CompactGpuSamplerProvider>>,
    ) {
        if let UnifiedEngineCore::HeterogeneousGpu(eng) = &mut self.core {
            eng.set_compact_sampler_provider(provider);
        }
    }

    pub fn set_speculative_enabled(&mut self, enabled: bool) {
        match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => {
                eng.set_speculative_decoding_enabled(enabled);
            }
            UnifiedEngineCore::CompactComposable(eng) => eng.set_speculative_enabled(enabled),
            UnifiedEngineCore::DenseGpu(_)
            | UnifiedEngineCore::UniversalGraph(_)
            | UnifiedEngineCore::Unloaded => {}
        }
    }

    #[must_use]
    pub fn kv_quant_mode(&self) -> KvQuantMode {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.kv_quant_mode(),
            UnifiedEngineCore::DenseGpu(eng) => eng.kv_quant_mode(),
            UnifiedEngineCore::CompactComposable(eng) => eng.kv_quant_mode(),
            UnifiedEngineCore::UniversalGraph(_) | UnifiedEngineCore::Unloaded => KvQuantMode::RhtInt8,
        }
    }

    pub fn set_kv_quant_mode(&mut self, mode: KvQuantMode) -> Result<(), String> {
        match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.set_kv_quant_mode(mode),
            UnifiedEngineCore::DenseGpu(eng) => eng.set_kv_quant_mode(mode),
            UnifiedEngineCore::CompactComposable(eng) => eng.set_kv_quant_mode(mode),
            UnifiedEngineCore::UniversalGraph(_) | UnifiedEngineCore::Unloaded => Ok(()),
        }
    }

    pub fn set_pending_extended_sampling(&mut self, params: Option<ExtendedSamplingParams>) {
        match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.set_pending_extended_sampling(params),
            UnifiedEngineCore::DenseGpu(eng) => eng.set_pending_extended_sampling(params),
            UnifiedEngineCore::CompactComposable(eng) => eng.set_pending_extended_sampling(params),
            UnifiedEngineCore::UniversalGraph(_) | UnifiedEngineCore::Unloaded => {}
        }
    }

    #[must_use]
    pub fn last_turn_timings(&self) -> TurnTimingsReport {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.last_turn_timings(),
            UnifiedEngineCore::DenseGpu(eng) => eng.last_turn_timings(),
            UnifiedEngineCore::CompactComposable(eng) => eng.last_turn_timings(),
            UnifiedEngineCore::UniversalGraph(_) | UnifiedEngineCore::Unloaded => {
                TurnTimingsReport::default()
            }
        }
    }

    #[must_use]
    pub fn last_kv_free_pct(&self) -> f32 {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.last_kv_free_pct(),
            UnifiedEngineCore::DenseGpu(eng) => eng.last_kv_free_pct(),
            UnifiedEngineCore::CompactComposable(eng) => eng.last_kv_free_pct(),
            UnifiedEngineCore::UniversalGraph(_) | UnifiedEngineCore::Unloaded => 100.0,
        }
    }

    pub fn set_lm_head_lora(&mut self, adapter: Option<LmHeadLoraAdapter>) -> Result<(), String> {
        match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.set_lm_head_lora(adapter),
            UnifiedEngineCore::DenseGpu(eng) => eng.set_lm_head_lora(adapter),
            UnifiedEngineCore::CompactComposable(eng) => eng.set_lm_head_lora(adapter),
            UnifiedEngineCore::UniversalGraph(_) => {
                Err("LM-head LoRA not attached on UniversalGraph core".to_owned())
            }
            UnifiedEngineCore::Unloaded => Err("UnifiedComposableEngine is unloaded".to_owned()),
        }
    }

    pub fn load_lm_head_lora(&mut self, path: &Path) -> Result<(), String> {
        match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.load_lm_head_lora(path),
            UnifiedEngineCore::DenseGpu(eng) => eng.load_lm_head_lora(path),
            UnifiedEngineCore::CompactComposable(eng) => eng.load_lm_head_lora(path),
            UnifiedEngineCore::UniversalGraph(_) => {
                Err("LM-head LoRA not attached on UniversalGraph core".to_owned())
            }
            UnifiedEngineCore::Unloaded => Err("UnifiedComposableEngine is unloaded".to_owned()),
        }
    }

    #[must_use]
    pub fn has_lm_head_lora(&self) -> bool {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.has_lm_head_lora(),
            UnifiedEngineCore::DenseGpu(eng) => eng.lm_head_lora.is_some(),
            UnifiedEngineCore::CompactComposable(eng) => eng.has_lm_head_lora(),
            UnifiedEngineCore::UniversalGraph(_) | UnifiedEngineCore::Unloaded => false,
        }
    }

    #[must_use]
    pub fn lm_head_lora(&self) -> Option<&LmHeadLoraAdapter> {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.lm_head_lora(),
            UnifiedEngineCore::DenseGpu(eng) => eng.lm_head_lora.as_ref(),
            UnifiedEngineCore::CompactComposable(eng) => eng.lm_head_lora(),
            UnifiedEngineCore::UniversalGraph(_) | UnifiedEngineCore::Unloaded => None,
        }
    }

    pub fn clear_prefix_cache(&mut self) {
        match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.clear_prefix_cache(),
            UnifiedEngineCore::DenseGpu(eng) => eng.clear_prefix_cache(),
            UnifiedEngineCore::CompactComposable(eng) => eng.clear_prefix_cache(),
            UnifiedEngineCore::UniversalGraph(rt) => rt.reset_state(),
            UnifiedEngineCore::Unloaded => {}
        }
    }

    pub fn reset_kv_and_state(&mut self) {
        match &mut self.core {
            UnifiedEngineCore::DenseGpu(eng) => eng.reset_kv_and_state(),
            UnifiedEngineCore::CompactComposable(eng) => eng.reset_kv_and_state(),
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.clear_prefix_cache(),
            UnifiedEngineCore::UniversalGraph(rt) => rt.reset_state(),
            UnifiedEngineCore::Unloaded => {}
        }
    }

    pub fn apply_background_reclaim(
        &mut self,
        dec: &ReclaimDecision,
    ) -> Result<BackgroundReclaimReport, String> {
        match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.apply_background_reclaim(dec),
            UnifiedEngineCore::CompactComposable(eng) => eng.apply_background_reclaim(dec),
            UnifiedEngineCore::DenseGpu(eng) => Ok(BackgroundReclaimReport {
                triggered: false,
                reason: dec.reason,
                vq_chunks_before: 0,
                vq_chunks_after: 0,
                mtp_vq_chunks_after: 0,
                slab_reclaimed: false,
                ple_slots_after: 0,
                ple_bytes_after: 0,
                vram_free_mib: eng.cortex.query_free_vram_bytes() as f64 / 1_048_576.0,
                mem_available_mib: read_host_meminfo_mib().1,
            }),
            UnifiedEngineCore::UniversalGraph(_) | UnifiedEngineCore::Unloaded => {
                Ok(BackgroundReclaimReport {
                    triggered: false,
                    reason: dec.reason,
                    vq_chunks_before: 0,
                    vq_chunks_after: 0,
                    mtp_vq_chunks_after: 0,
                    slab_reclaimed: false,
                    ple_slots_after: 0,
                    ple_bytes_after: 0,
                    vram_free_mib: 0.0,
                    mem_available_mib: read_host_meminfo_mib().1,
                })
            }
        }
    }

    pub fn reclaim_memory_now(&mut self) -> Result<BackgroundReclaimReport, String> {
        match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.reclaim_memory_now(),
            UnifiedEngineCore::CompactComposable(eng) => eng.reclaim_memory_now(),
            UnifiedEngineCore::DenseGpu(_)
            | UnifiedEngineCore::UniversalGraph(_)
            | UnifiedEngineCore::Unloaded => {
                self.apply_background_reclaim(&ReclaimDecision {
                    release_vram_chunks: false,
                    madvise_slab_dontneed: false,
                    ple_target_mib: None,
                    reason: "dense_or_unloaded",
                })
            }
        }
    }

    pub fn evaluate_power_transition(
        &mut self,
        idle_secs: f64,
        scanout_active: bool,
        deep_sleep_threshold_secs: f64,
    ) -> Result<Option<PowerTransitionReport>, String> {
        match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng
                .evaluate_idle_power_fsm(idle_secs, scanout_active, deep_sleep_threshold_secs)
                .map(Some),
            _ => Ok(None),
        }
    }

    pub fn power_state(&self) -> GpuPowerState {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.power_state(),
            _ => GpuPowerState::P0Active,
        }
    }

    /// Encode `text` using the loaded model's canonical tokenizer.
    pub fn encode_text_tokens(&self, text: &str) -> Result<Vec<u32>, String> {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => Ok(eng.tokenizer().encode(text)),
            UnifiedEngineCore::DenseGpu(eng) => Ok(eng.tokenizer().encode(text)),
            UnifiedEngineCore::CompactComposable(eng) => Ok(eng.encode_text_tokens(text)),
            UnifiedEngineCore::UniversalGraph(rt) => Ok(rt.tokenizer().encode(text)),
            UnifiedEngineCore::Unloaded => Err("UnifiedComposableEngine is unloaded".to_owned()),
        }
    }

    /// Run exact `M = 1` teacher-forced negative log-likelihood evaluation over `token_ids`,
    /// returning `(nll_sum, evaluated_positions, optional_per_position_log_probs)`.
    pub fn eval_teacher_forced_tokens(
        &mut self,
        token_ids: &[u32],
        capture_log_probs: bool,
    ) -> Result<(f64, usize, Vec<Vec<f32>>), String> {
        match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => {
                eng.eval_teacher_forced_tokens(token_ids, capture_log_probs)
            }
            UnifiedEngineCore::DenseGpu(eng) => {
                eng.eval_teacher_forced_tokens(token_ids, capture_log_probs)
            }
            UnifiedEngineCore::CompactComposable(eng) => {
                eng.eval_teacher_forced_tokens(token_ids, capture_log_probs)
            }
            UnifiedEngineCore::UniversalGraph(rt) => {
                if token_ids.len() < 2 {
                    return Ok((0.0, 0, Vec::new()));
                }
                rt.reset_state();
                let mut nll_sum = 0.0f64;
                let mut captured = Vec::new();
                for idx in 0..(token_ids.len() - 1) {
                    let logits = rt.forward_token_logits(token_ids[idx], idx)?;
                    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let sum_exp: f64 = logits.iter().map(|&v| f64::from(v - max_l).exp()).sum();
                    let lse = f64::from(max_l) + sum_exp.ln();
                    let tgt = token_ids[idx + 1] as usize;
                    nll_sum += lse - f64::from(logits[tgt]);
                    if capture_log_probs {
                        captured.push(logits.iter().map(|&v| (f64::from(v) - lse) as f32).collect());
                    }
                }
                Ok((nll_sum, token_ids.len() - 1, captured))
            }
            UnifiedEngineCore::Unloaded => Err("UnifiedComposableEngine is unloaded".to_owned()),
        }
    }

    /// Execute a standard turn (compatible with `ComposableV3Engine::generate_turn`).
    pub fn generate_turn(
        &mut self,
        prompt_text: &str,
        max_new_tokens: usize,
        temperature: f32,
    ) -> Result<ComposableTurnResult, String> {
        self.generate_turn_with_options(
            prompt_text,
            max_new_tokens,
            temperature,
            1.0,
            &[],
            None,
            false,
            None,
        )
    }

    /// Execute a turn with full options across BOTH `HeterogeneousGpu` and `CompactComposable` cores.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_turn_with_options(
        &mut self,
        prompt_text: &str,
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        stop_sequences: &[String],
        seed: Option<u64>,
        tainted: bool,
        on_token: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool>,
    ) -> Result<ComposableTurnResult, String> {
        match &mut self.core {
            UnifiedEngineCore::DenseGpu(eng) => eng.generate_turn_with_options(
                prompt_text,
                max_new_tokens,
                (temperature, top_p, seed, tainted),
                stop_sequences,
                on_token,
            ),
            UnifiedEngineCore::CompactComposable(eng) => eng.generate_turn_with_options(
                prompt_text,
                max_new_tokens,
                temperature,
                top_p,
                stop_sequences,
                seed,
                tainted,
                on_token,
            ),
            UnifiedEngineCore::HeterogeneousGpu(eng) => {
                let opts = PromptTurnOptions {
                    top_p,
                    stop_sequences,
                    seed,
                    enable_thinking: false,
                    top_logprobs: 0,
                    allowed_token_ids: &[],
                    gbnf_grammar: None,
                };
                let rep = eng.run_prompt_turn_with_options(
                    None,
                    prompt_text,
                    None,
                    max_new_tokens,
                    temperature,
                    tainted,
                    &opts,
                    on_token,
                )?;
                Ok(ComposableTurnResult {
                    prompt_tokens: rep.prompt_tokens,
                    generated_ids: rep.generated_ids,
                    response_text: rep.response_text,
                    elapsed_ms: rep.prefill_ms + rep.decode_ms,
                    finish_by_stop: rep.finish_by_stop,
                    telemetry: ComposableV3Telemetry::default(),
                    first_token_logits: rep.first_token_logits,
                })
            }
            UnifiedEngineCore::UniversalGraph(rt) => {
                let out = rt.generate_turn_with_options(
                    None,
                    prompt_text,
                    false,
                    max_new_tokens,
                    temperature,
                    top_p,
                    stop_sequences,
                    seed,
                    on_token,
                )?;
                Ok(ComposableTurnResult {
                    prompt_tokens: out.prompt_tokens,
                    generated_ids: out.generated_ids,
                    response_text: out.response_text,
                    elapsed_ms: out.elapsed_ms,
                    finish_by_stop: out.finish_by_stop,
                    telemetry: ComposableV3Telemetry::default(),
                    first_token_logits: out.first_token_logits,
                })
            }
            UnifiedEngineCore::Unloaded => Err("UnifiedComposableEngine is unloaded".to_owned()),
        }
    }

    /// Execute a multimodal or text turn with full options across BOTH `HeterogeneousGpu` and
    /// `CompactComposable` cores.
    pub fn generate_multimodal_turn_with_options(
        &mut self,
        prompt_text: &str,
        images: &[RgbImage],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        stop_sequences: &[String],
        seed: Option<u64>,
        tainted: bool,
        on_token: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool>,
    ) -> Result<ComposableTurnResult, String> {
        if !images.is_empty() && self.neural_graph_spec().is_some_and(|g| !g.has_vision) {
            return Err("active UniversalGraph checkpoint does not declare vision inputs".to_owned());
        }
        match &mut self.core {
            UnifiedEngineCore::DenseGpu(eng) => {
                if !images.is_empty() {
                    return Err("active DenseGpu model does not have a vision encoder".to_owned());
                }
                eng.generate_turn_with_options(
                    prompt_text,
                    max_new_tokens,
                    (temperature, top_p, seed, tainted),
                    stop_sequences,
                    on_token,
                )
            }
            UnifiedEngineCore::CompactComposable(eng) => eng.generate_multimodal_turn_with_options(
                prompt_text,
                images,
                max_new_tokens,
                temperature,
                top_p,
                stop_sequences,
                seed,
                tainted,
                on_token,
            ),
            UnifiedEngineCore::HeterogeneousGpu(eng) => {
                let opts = PromptTurnOptions {
                    top_p,
                    stop_sequences,
                    seed,
                    enable_thinking: false,
                    top_logprobs: 0,
                    allowed_token_ids: &[],
                    gbnf_grammar: None,
                };
                let rep = eng.run_prompt_turn_multimodal(
                    None,
                    prompt_text,
                    images,
                    max_new_tokens,
                    temperature,
                    tainted,
                    &opts,
                    on_token,
                )?;
                Ok(ComposableTurnResult {
                    prompt_tokens: rep.prompt_tokens + rep.vision_tokens_injected,
                    generated_ids: rep.generated_ids,
                    response_text: rep.response_text,
                    elapsed_ms: rep.prefill_ms + rep.decode_ms,
                    finish_by_stop: rep.finish_by_stop,
                    telemetry: ComposableV3Telemetry::default(),
                    first_token_logits: rep.first_token_logits,
                })
            }
            UnifiedEngineCore::UniversalGraph(rt) => {
                let out = rt.generate_turn_with_options(
                    None,
                    prompt_text,
                    false,
                    max_new_tokens,
                    temperature,
                    top_p,
                    stop_sequences,
                    seed,
                    on_token,
                )?;
                Ok(ComposableTurnResult {
                    prompt_tokens: out.prompt_tokens,
                    generated_ids: out.generated_ids,
                    response_text: out.response_text,
                    elapsed_ms: out.elapsed_ms,
                    finish_by_stop: out.finish_by_stop,
                    telemetry: ComposableV3Telemetry::default(),
                    first_token_logits: out.first_token_logits,
                })
            }
            UnifiedEngineCore::Unloaded => Err("UnifiedComposableEngine is unloaded".to_owned()),
        }
    }

    /// Unified rich prompt-turn entrypoint for `NativeDaehanBackend` and `daemon.rs` (`0` dual
    /// match-arm duplication in callers).
    #[allow(clippy::too_many_arguments)]
    pub fn run_prompt_turn_unified(
        &mut self,
        system_prompt: Option<&str>,
        user_prompt: &str,
        image: Option<&daehan_core::RgbImage>,
        max_new_tokens: usize,
        temperature: f32,
        tainted: bool,
        opts: &PromptTurnOptions<'_>,
        on_token: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool>,
    ) -> Result<UnifiedTurnReport, String> {
        let imgs: &[RgbImage] = match image {
            Some(img) => std::slice::from_ref(img),
            None => &[],
        };
        self.run_prompt_turn_multimodal_unified(
            system_prompt,
            user_prompt,
            imgs,
            max_new_tokens,
            temperature,
            tainted,
            opts,
            on_token,
        )
    }

    /// Multi-image unified prompt-turn entrypoint dispatching to `HeterogeneousInferenceEngine::run_prompt_turn_multimodal`
    /// or `CompactComposableBackend::generate_multimodal_turn_with_options`.
    pub fn run_prompt_turn_multimodal_unified(
        &mut self,
        system_prompt: Option<&str>,
        user_prompt: &str,
        images: &[RgbImage],
        max_new_tokens: usize,
        temperature: f32,
        tainted: bool,
        opts: &PromptTurnOptions<'_>,
        on_token: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool>,
    ) -> Result<UnifiedTurnReport, String> {
        let chat_template = self.arch_spec.chat_template;
        match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => {
                let rep = eng.run_prompt_turn_multimodal(
                    system_prompt,
                    user_prompt,
                    images,
                    max_new_tokens,
                    temperature,
                    tainted,
                    opts,
                    on_token,
                )?;
                let timings = eng.last_turn_timings();
                let kv_free_pct = eng.last_kv_free_pct();
                let first_token_logprobs = crate::logprob_capture::build_first_token_logprobs(
                    &rep.first_token_logits,
                    opts.allowed_token_ids,
                    opts.top_logprobs,
                    eng.tokenizer(),
                );
                Ok(UnifiedTurnReport::from_heterogeneous(
                    rep,
                    timings,
                    kv_free_pct,
                    first_token_logprobs,
                ))
            }
            UnifiedEngineCore::DenseGpu(eng) => {
                if !images.is_empty() {
                    return Err("active DenseGpu model does not have a vision encoder".to_owned());
                }
                eng.set_pending_allowed_token_ids(opts.allowed_token_ids);
                eng.set_pending_gbnf_grammar(opts.gbnf_grammar);
                let dialect = chat_template_to_dialect(chat_template, &self.arch_spec.arch_name);
                let full_prompt = format_chat_prompt(
                    dialect,
                    system_prompt,
                    &[],
                    user_prompt,
                    opts.enable_thinking,
                );
                let mut was_cancelled = false;
                let has_stream_cb = on_token.is_some();
                let mut stream_cb = on_token;
                let mut adapter = |tok: u32, delta: &str, p_toks: usize, g_toks: usize| -> bool {
                    if let Some(cb) = stream_cb.as_mut() {
                        let keep = cb(tok, delta, p_toks, g_toks);
                        if !keep {
                            was_cancelled = true;
                        }
                        keep
                    } else {
                        true
                    }
                };
                let cb_opt: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool> =
                    if has_stream_cb {
                        Some(&mut adapter)
                    } else {
                        None
                    };
                let res = eng.generate_turn_with_options(
                    &full_prompt,
                    max_new_tokens,
                    (temperature, opts.top_p, opts.seed, tainted),
                    opts.stop_sequences,
                    cb_opt,
                )?;
                let first_token_logprobs = crate::logprob_capture::build_first_token_logprobs(
                    &res.first_token_logits,
                    opts.allowed_token_ids,
                    opts.top_logprobs,
                    eng.tokenizer(),
                );
                Ok(UnifiedTurnReport {
                    prompt_tokens: res.prompt_tokens,
                    generated_tokens: res.generated_ids.len(),
                    generated_token_ids: res.generated_ids,
                    response_text: res.response_text,
                    elapsed_ms: res.elapsed_ms,
                    decode_ms: res.elapsed_ms,
                    reflection_turns_used: 0,
                    finish_by_stop: res.finish_by_stop,
                    cancelled: was_cancelled,
                    validated_tool_calls: Vec::new(),
                    timings: eng.last_turn_timings(),
                    kv_free_pct: eng.last_kv_free_pct(),
                    first_token_logprobs,
                })
            }
            UnifiedEngineCore::CompactComposable(eng) => {
                if opts.gbnf_grammar.is_some_and(|s| !s.is_empty()) {
                    return Err(
                        "live GBNF response_format requires HeterogeneousGpu or DenseGpu backend"
                            .to_owned(),
                    );
                }
                eng.set_pending_allowed_token_ids(opts.allowed_token_ids);
                let dialect = chat_template_to_dialect(chat_template, &self.arch_spec.arch_name);
                let full_prompt = format_chat_prompt(
                    dialect,
                    system_prompt,
                    &[],
                    user_prompt,
                    opts.enable_thinking,
                );
                let mut was_cancelled = false;
                let has_stream_cb = on_token.is_some();
                let mut stream_cb = on_token;
                let mut adapter = |tok: u32, delta: &str, p_toks: usize, g_toks: usize| -> bool {
                    if let Some(cb) = stream_cb.as_mut() {
                        let keep = cb(tok, delta, p_toks, g_toks);
                        if !keep {
                            was_cancelled = true;
                        }
                        keep
                    } else {
                        true
                    }
                };
                let cb_opt: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool> =
                    if has_stream_cb {
                        Some(&mut adapter)
                    } else {
                        None
                    };
                let res = eng.generate_multimodal_turn_with_options(
                    &full_prompt,
                    images,
                    max_new_tokens,
                    temperature,
                    opts.top_p,
                    opts.stop_sequences,
                    opts.seed,
                    tainted,
                    cb_opt,
                )?;
                let first_token_logprobs = crate::logprob_capture::build_first_token_logprobs(
                    &res.first_token_logits,
                    opts.allowed_token_ids,
                    opts.top_logprobs,
                    eng.tokenizer(),
                );
                Ok(UnifiedTurnReport {
                    prompt_tokens: res.prompt_tokens,
                    generated_tokens: res.generated_ids.len(),
                    generated_token_ids: res.generated_ids,
                    response_text: res.response_text,
                    elapsed_ms: res.elapsed_ms,
                    decode_ms: res.elapsed_ms,
                    reflection_turns_used: 0,
                    finish_by_stop: res.finish_by_stop,
                    cancelled: was_cancelled,
                    validated_tool_calls: Vec::new(),
                    timings: eng.last_turn_timings(),
                    kv_free_pct: eng.last_kv_free_pct(),
                    first_token_logprobs,
                })
            }
            UnifiedEngineCore::UniversalGraph(rt) => {
                if opts.gbnf_grammar.is_some_and(|s| !s.is_empty()) {
                    return Err(
                        "live GBNF response_format requires HeterogeneousGpu or DenseGpu backend"
                            .to_owned(),
                    );
                }
                let mut was_cancelled = false;
                let has_stream_cb = on_token.is_some();
                let mut stream_cb = on_token;
                let mut adapter = |tok: u32, delta: &str, p_toks: usize, g_toks: usize| -> bool {
                    if let Some(cb) = stream_cb.as_mut() {
                        let keep = cb(tok, delta, p_toks, g_toks);
                        if !keep {
                            was_cancelled = true;
                        }
                        keep
                    } else {
                        true
                    }
                };
                let cb_opt: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool> =
                    if has_stream_cb { Some(&mut adapter) } else { None };
                let res = rt.generate_turn_with_options(
                    system_prompt,
                    user_prompt,
                    opts.enable_thinking,
                    max_new_tokens,
                    temperature,
                    opts.top_p,
                    opts.stop_sequences,
                    opts.seed,
                    cb_opt,
                )?;
                Ok(UnifiedTurnReport {
                    prompt_tokens: res.prompt_tokens,
                    generated_tokens: res.generated_ids.len(),
                    generated_token_ids: res.generated_ids,
                    response_text: res.response_text,
                    elapsed_ms: res.elapsed_ms,
                    decode_ms: res.elapsed_ms,
                    reflection_turns_used: 0,
                    finish_by_stop: res.finish_by_stop,
                    cancelled: was_cancelled,
                    validated_tool_calls: Vec::new(),
                    timings: TurnTimingsReport::default(),
                    kv_free_pct: 100.0,
                    first_token_logprobs: Vec::new(),
                })
            }
            UnifiedEngineCore::Unloaded => Err("UnifiedComposableEngine is unloaded".to_owned()),
        }
    }
}

/// Unified turn summary returned by [`UnifiedComposableEngine::run_prompt_turn_unified`].
#[derive(Debug, Clone)]
pub struct UnifiedTurnReport {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub generated_token_ids: Vec<u32>,
    pub response_text: String,
    pub elapsed_ms: f64,
    pub decode_ms: f64,
    pub reflection_turns_used: u8,
    pub finish_by_stop: bool,
    pub cancelled: bool,
    pub validated_tool_calls: Vec<String>,
    pub timings: TurnTimingsReport,
    pub kv_free_pct: f32,
    pub first_token_logprobs: Vec<daehan_core::TokenLogprobEntry>,
}

impl UnifiedTurnReport {
    fn from_heterogeneous(
        rep: InferenceTurnReport,
        timings: TurnTimingsReport,
        kv_free_pct: f32,
        first_token_logprobs: Vec<daehan_core::TokenLogprobEntry>,
    ) -> Self {
        Self {
            prompt_tokens: rep.prompt_tokens + rep.vision_tokens_injected,
            generated_tokens: rep.generated_tokens,
            generated_token_ids: rep.generated_ids,
            response_text: rep.response_text,
            elapsed_ms: (rep.prefill_ms + rep.decode_ms).max(0.001),
            decode_ms: rep.decode_ms,
            reflection_turns_used: rep.reflection_turns,
            finish_by_stop: rep.finish_by_stop,
            cancelled: rep.cancelled,
            validated_tool_calls: rep.validated_tool_calls,
            timings,
            kv_free_pct,
            first_token_logprobs,
        }
    }
}

/// Decode `grid_blocks * 16` B (`4 × u32` per CTA: `[vocab_id, logit_bits, pos, valid_count]`)
/// emitted by `DP4A_LM_HEAD_SHORTLIST_ARGMAX_F32_PTX` and reduce deterministically, returning
/// `None` (fail-closed) when `valid_count == 0`, `best_vocab_id == u32::MAX`, or out-of-range.
fn decode_and_reduce_shortlist_partials(
    part_raw: &[u8],
    grid_blocks: u32,
    vocab_size: u32,
) -> Option<(u32, f32)> {
    let expected_bytes = (grid_blocks as usize).checked_mul(16)?;
    if part_raw.len() < expected_bytes || grid_blocks == 0 {
        return None;
    }
    let word_count = (grid_blocks as usize) * 4;
    let mut partials_u32 = Vec::with_capacity(word_count);
    for i in 0..word_count {
        let o = i * 4;
        partials_u32.push(u32::from_le_bytes([
            part_raw[o],
            part_raw[o + 1],
            part_raw[o + 2],
            part_raw[o + 3],
        ]));
    }
    let res = reduce_shortlist_argmax_partials(&partials_u32);
    if res.valid_count == 0
        || res.best_vocab_id == u32::MAX
        || res.best_vocab_id >= vocab_size
        || !res.best_logit.is_finite()
    {
        return None;
    }
    Some((
        res.best_vocab_id,
        sigmoid_f32(res.best_logit.clamp(-8.0, 8.0)),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_cta_partials(ctas: &[(u32, f32, u32, u32)]) -> Vec<u8> {
        let mut raw = Vec::with_capacity(ctas.len() * 16);
        for &(tok_id, logit, pos, valid_count) in ctas {
            raw.extend_from_slice(&tok_id.to_le_bytes());
            raw.extend_from_slice(&logit.to_bits().to_le_bytes());
            raw.extend_from_slice(&pos.to_le_bytes());
            raw.extend_from_slice(&valid_count.to_le_bytes());
        }
        raw
    }

    #[test]
    fn shortlist_partials_reduce_reads_all_ctas_at_16b_stride_and_skips_sentinels() {
        // 4 CTAs: CTA 0 & 1 have lower logits, CTA 2 is an invalid sentinel, CTA 3 holds the winner!
        let raw = pack_cta_partials(&[
            (100, 1.5, 0, 8),
            (200, 2.25, 1, 8),
            (u32::MAX, 99.0, u32::MAX, 0),
            (4096, 5.75, 31, 8),
        ]);
        let (tok, conf) = decode_and_reduce_shortlist_partials(&raw, 4, 16_384)
            .expect("CTA 3 winner must be found at 16-byte stride");
        assert_eq!(tok, 4096);
        assert!((conf - sigmoid_f32(5.75)).abs() < 1e-6);

        // Sentinel with valid_count == 0 even with finite logit must be skipped.
        let raw_zero_valid = pack_cta_partials(&[
            (42, 10.0, 0, 0),
            (u32::MAX, f32::NEG_INFINITY, u32::MAX, 0),
            (77, 12.0, 2, 0),
            (u32::MAX, 100.0, 3, 1),
        ]);
        assert_eq!(
            decode_and_reduce_shortlist_partials(&raw_zero_valid, 4, 16_384),
            None
        );

        // Single CTA (grid_blocks == 1) must also decode cleanly (previously dropped completely).
        let raw_one = pack_cta_partials(&[(512, 3.0, 0, 1)]);
        let (tok1, _) =
            decode_and_reduce_shortlist_partials(&raw_one, 1, 16_384).expect("1-CTA must succeed");
        assert_eq!(tok1, 512);
    }
}
