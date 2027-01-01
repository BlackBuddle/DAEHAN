// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Layer-4 heterogeneous GPU+CPU inference engine (`HeterogeneousInferenceEngine`, `0` `unsafe`,
//! `0` external crates, `0` hot-loop heap allocations during `forward_token_logits`).
//!
//! Coordinates:
//! - GPU Hot-Cortex (`HotGpuModelRuntime` VRAM-resident `i8` `v4` `dp4a` PTX 7.0 pipeline over
//!   `CudaDriverCortex` / `SimHotCortex`, decoupled `run_layer_attn_and_router_on_device` +
//!   async `enqueue_shared_expert_on_device`, dynamic LFU `GpuVqExpertCache` with zero-bank-conflict
//!   `u32+dp4a` `VQ165` PTX, masked GPU `daehan_logits_argmax_stats_f32`, intermediate prefill
//!   `LmHead` skip, `4 MiB` Pinned I/O, and conditional delta-only Pinned-DMA)
//! - CPU Cold-Cortex (`DHSLAB02` `2 MiB` `MADV_HUGEPAGE` `EpochSlabStore` + persistent zero-alloc
//!   8-core row-striped `ColdExpertWorkerPool` active-turn zero-futex spin barrier + `AVX-512`
//!   prefetch `1.65-bit` VQ-LUT overlapped asynchronously with GPU Shared+Hot+VQ-Cached experts)
//! - `10 ms` 4-Queue Lyapunov endocrine control + `AdaptiveLookaheadPolicy`
//! - `VolatileSensoryRing` `3`-turn reflection cap + `CoalescingWriteStagingRing` (`0` eager disk)
//! - Fail-closed `<tool_call>` and `<|tool_call|>` validation via
//!   `daehan_gate::parse_safe_exec_request` + `TaintTag`
//! - Lock-free `IpcRing` wire round-trip (`IpcPromptPacket` <-> `IpcResponsePacket`).

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use daehan_contract::{
    compute_hot_tensor_payload_crc32c, compute_sol_pct, crc32c_update,
    validate_hot_weights_metadata,
    ColdExpertQ4FfnHeader, ColdExpertVqFfnHeader, GpuPowerState, HotTensorDescriptor,
    HotTensorDtype, HotTensorRole, HotTensorRoleExt, HotTensorRoleV3, HotWeightsHeader,
    IpcPromptPacket, IpcResponsePacket, KvQuantMode, ProviderOrigin, SpecWidthBucket, TaintLevel,
    TurnTimingsReport, VisionWeightsHeader, WeightQuantKind, DAEHAN_HOT_ABI_VERSION,
    DAEHAN_HOT_ABI_VERSION_V3, DAEHAN_HOT_MAGIC, DAEHAN_VIS_ABI_VERSION, DAEHAN_VIS_MAGIC,
    DEFAULT_SLEEP_MICRO_RANK, HOT_LAYER_GLOBAL, HOT_TENSOR_DESCRIPTOR_SIZE,
    HOT_WEIGHTS_HEADER_SIZE, IPC_PACKET_MAX_BYTES, PLE_HEAD_DIM, PLE_TOTAL_HEADS,
    VISION_WEIGHTS_HEADER_SIZE,
};
use daehan_core::{
    build_byte_to_unicode, build_unicode_to_byte, build_universal_shortlist_for_tokenizer,
    chunks_to_global_vq_slots_dynamic,
    compute_free_vram_floor_mib_pct, effective_handoff_taint_level, endocrine_controller_step,
    eval_sleep_micro_expert_into_f32, extract_tool_calls, f32_to_q24_40, find_pre_answer_anchor,
    format_chatml_prompt_with_thinking, handoff_allows_clean_persistence, has_unclosed_tool_call,
    plan_elastic_chunks_dynamic, plan_elastic_chunks_v37, propagate_handoff_taint,
    quantize_row_symmetric_i8, round_robin_start_layer, safe_utf8_slice,
    sample_logits_extended_f32, sample_token_f32, sample_token_top_p_f32,
    speculation::{
        sam_peak_prob_allows_draft, softmax_probs_top_p_f64, ConfidenceSpecGate,
        SpeculativeMissGate, DEFAULT_MTP_DEPTH_DECAY_GAMMA, DEFAULT_SAM_T_GT_0_MIN_PEAK_PROB,
    },
    static_hot_experts_dynamic, wtinylfu_should_admit, BackgroundReclaimPolicy,
    CausalOnlineRidgeGate, CausalSuffixAutomatonDrafter, CheckpointIdentity, ElasticVramPlanInput,
    ExtendedSamplingParams, GbnfGrammar, GbnfPdaState, GlobalWTinyLfuTracker,
    HybridConversationPark, HybridRadixManager,
    HybridSamMtpGate, LyapunovDeficitQueues, OnlineCostRatioSpecGate, ParkConfig, ParkDecision,
    ParkError, ParkRequest, PleRamCachePolicy, PromptLookupRing, RadixCacheStats, RadixInsertOptions,
    RadixLookupQuery, RadixMatchTier, ReclaimDecision, ReclaimSignals, RgbImage, RoutePredictor,
    SessionShortlistRing, ShortlistCap, ThinkingBudgetAction, ThinkingBudgetConfig,
    ThinkingBudgetScheduler, TokenizerCodec, UncertaintyTopKController, UsageStats, Wmp1Weights,
    CHATML_IM_END, CHATML_IM_START, CHUNK_BYTES, DEFAULT_MAX_RAM_CHECKPOINTS,
    DEFAULT_VRAM_HEADROOM_PCT, MAX_VRAM_HEADROOM_PCT, MIN_VRAM_HEADROOM_PCT,
    MTP_1L_SHORTLIST_16K_DRAFT_MS, THINK_CLOSE, THINK_OPEN,
};
#[cfg(test)]
use daehan_core::{check_stop_sequences, StopMatchOutcome};
use daehan_cortex_gpu::{
    open_hot_cortex_with_config, xorshift64star_step, CortexBackendKind, CortexPipelineConfig,
    DeltaNetSlotBStorageMode, GpuParallelSampler, GpuSamplerParams, HotCortexPort,
    HotGpuModelRuntime, MtpPrefixCompanion, PagedKvDtype, PowerTransitionReport,
    PrefixStateSnapshot, VisionGpuModelRuntime, DEFAULT_HC4_COUNT, DEFAULT_VQ_CACHE_CHUNK_BYTES,
    KV_PAGE_TOKENS, MAX_BATCH_M, MAX_LAYER_ACTIVATION_DMA_BYTES, MAX_ROUTER_TOP_K,
    MIN_LAYER_ACTIVATION_DMA_BYTES, RHT_RUNTIME_FALLBACK_SLOTS,
};
use daehan_gate::{parse_safe_exec_request, ActionPacket, ActionTier, TaintTag};
use daehan_slab::{
    is_cold_expert_q4_ffn_slice, ColdExpertWorkerPool, ColdI8ExpertMmapStore, EpochSlabStore,
    EpochSleepBankStore, LoadedSleepGeneration, LoadedSuperSlabGeneration, PleDirectStore,
    SimdLutBackend, SleepBankAbFile, SleepGenerationSlot, Vq165LutDispatcher,
    DEFAULT_MTP_HOT_FILENAME, DEFAULT_MTP_SLAB_FILENAME, DEFAULT_PLE_FILENAME,
    DEFAULT_SLEEP_BANK_FILENAME,
};

use crate::hippocampus::{
    AdaptiveLookaheadPolicy, CoalescingWriteStagingRing, DailyTbwBudgetGuard, VolatileSensoryRing,
    MAX_REFLECTION_TURNS,
};
use crate::ipc_ring::{IpcRing, SlotTicket};
use crate::lm_head_lora::LmHeadLoraAdapter;
use crate::psi::read_live_linux_psi;
use crate::radix_store::{
    decode_mtp_companion, encode_mtp_companion, load_pinned_root, save_pinned_root,
    NvmeRadixSpilloverStore, RadixStoreError, SessionPeekHeader, SpillWriteParams,
};
use crate::spec_t_gt_0::{
    can_use_compact_gpu_sampler_path, verify_mtp_t_gt_0_exact,
    BuiltinDeviceGpuSamplerStats16Provider, CompactGpuSamplerProvider, MtpDraftDist,
};
use crate::spec_width_policy::{
    allow_t_gt_0_mtp_spec, apply_slab_miss_gate_to_width,
    query_lookup_drafts_decoupled_with_gates, resolve_spec_gate_cap, update_spec_accept_ema,
    DEFAULT_INITIAL_SPEC_ACCEPT_EMA,
};
pub use crate::turn_helpers::{
    evaluate_resident_idle_reclaim, IncrementalUtf8StreamDecoder, TurnExecutionHooks,
};
use crate::turn_helpers::plan_multimodal_chatml_segments;

/// Maximum per-turn final-layer `post_norm` vectors captured in the pre-allocated trace buffer
/// (`0 B` hot-loop heap allocations during prefill + decode).
pub const MAX_TURN_ANCHOR_TRACE: usize = 128;

/// Optional per-phase timing breakdown (`ms`) captured when `engine.set_profiling_enabled(true)`.
#[derive(Debug, Clone, Copy, Default)]
pub struct TurnPhaseTimings {
    pub attn_router_ms: f64,
    pub post_norm_dtoh_ms: f64,
    pub gpu_enqueue_ms: f64,
    pub cpu_cold_ms: f64,
    pub commit_ms: f64,
    pub lm_head_ms: f64,
    pub sampler_ms: f64,
    pub promo_ms: f64,
    pub steps: u64,
}

/// Snapshot of `DHSLEEP1` `Post-Attn(N) MoE(N)` micro-expert bank telemetry on the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SleepBankTelemetry {
    pub generation_epoch: u64,
    pub active_slots: u16,
    pub active_gen: Option<SleepGenerationSlot>,
    pub target_layer_idx: u32,
    pub model_num_layers: u32,
    pub total_sleep_micro_expert_hits: u64,
    pub turn_sleep_micro_expert_hits: u64,
}

/// Telemetry emitted by background `PSI`/VRAM/idle or explicit `ReclaimMemoryNow` reclamation.
#[derive(Debug, Clone, Copy, Default)]
pub struct BackgroundReclaimReport {
    pub triggered: bool,
    pub reason: &'static str,
    pub vq_chunks_before: usize,
    pub vq_chunks_after: usize,
    pub mtp_vq_chunks_after: usize,
    pub slab_reclaimed: bool,
    pub ple_slots_after: usize,
    pub ple_bytes_after: usize,
    pub vram_free_mib: f64,
    pub mem_available_mib: f64,
}

/// Optional sampling, stop-sequence, and per-token streaming parameters for
/// [`HeterogeneousInferenceEngine::run_prompt_turn_with_options`].
pub struct PromptTurnOptions<'a> {
    pub top_p: f32,
    pub stop_sequences: &'a [String],
    pub seed: Option<u64>,
    pub enable_thinking: bool,
    pub top_logprobs: u8,
    pub allowed_token_ids: &'a [u32],
    pub gbnf_grammar: Option<&'a str>,
}

impl Default for PromptTurnOptions<'_> {
    fn default() -> Self {
        Self {
            top_p: 1.0,
            stop_sequences: &[],
            seed: None,
            enable_thinking: false,
            top_logprobs: 0,
            allowed_token_ids: &[],
            gbnf_grammar: None,
        }
    }
}

/// Live token-level GBNF logit masker maintaining an incremental [`GbnfPdaState`] across decode
/// steps (`0` heap alloc per token rejection via packed raw-byte table + `ByteSet` prefilter).
pub struct TokenGbnfMasker {
    pda: GbnfPdaState,
    vocab_size: usize,
    /// Packed `(start, len)` spans into `raw_bytes`; `len == 0` marks special/empty tokens.
    token_spans: Vec<(u32, u32)>,
    raw_bytes: Vec<u8>,
    im_end_id: Option<u32>,
    eot_id: Option<u32>,
    extra_stop_ids: Vec<u32>,
}

impl TokenGbnfMasker {
    /// Compile a GBNF grammar once at turn start and precompute exact raw bytes per vocab token.
    pub fn compile(
        grammar_src: &str,
        tokenizer: &TokenizerCodec,
        vocab_size: usize,
    ) -> Result<Self, String> {
        if grammar_src.len() > daehan_contract::IPC_MAX_GBNF_GRAMMAR_BYTES {
            return Err(format!(
                "GBNF grammar size {} B exceeds IPC limit {} B",
                grammar_src.len(),
                daehan_contract::IPC_MAX_GBNF_GRAMMAR_BYTES
            ));
        }
        let grammar = GbnfGrammar::parse(grammar_src)
            .map_err(|e| format!("failed to compile live GBNF grammar: {e}"))?;
        let pda = grammar.start_pda();
        if !pda.is_alive() {
            return Err("compiled GBNF grammar PDA failed to start (not alive)".to_owned());
        }
        let b2u = build_byte_to_unicode();
        let u2b = build_unicode_to_byte(&b2u);
        let mut token_spans = Vec::with_capacity(vocab_size);
        let mut raw_bytes = Vec::with_capacity(vocab_size.saturating_mul(4));
        let mut utf8_buf = [0u8; 4];

        for id in 0..vocab_size {
            let tid = id as u32;
            if tokenizer.is_special_id(tid) {
                token_spans.push((0, 0));
                continue;
            }
            let Some(tok_str) = tokenizer.id_to_token(tid) else {
                token_spans.push((0, 0));
                continue;
            };
            let start = u32::try_from(raw_bytes.len())
                .map_err(|_| "GBNF token byte cache exceeded u32 offset".to_owned())?;
            for ch in tok_str.chars() {
                let code = ch as usize;
                if code < u2b.len() {
                    if let Some(b) = u2b[code] {
                        raw_bytes.push(b);
                        continue;
                    }
                }
                raw_bytes.extend_from_slice(ch.encode_utf8(&mut utf8_buf).as_bytes());
            }
            let len = raw_bytes.len() - (start as usize);
            token_spans.push((start, len as u32));
        }

        Ok(Self {
            pda,
            vocab_size,
            token_spans,
            raw_bytes,
            im_end_id: tokenizer.im_end_id(),
            eot_id: tokenizer.endoftext_id(),
            extra_stop_ids: Vec::new(),
        })
    }

    /// Register additional model-specific EOS token IDs (e.g. `<|eot_id|>`, `</s>`, `<eos>`).
    #[must_use]
    pub fn with_extra_stop_ids(mut self, ids: &[u32]) -> Self {
        self.extra_stop_ids.clear();
        self.extra_stop_ids.extend_from_slice(ids);
        self
    }

    #[inline]
    #[must_use]
    pub fn can_terminate(&self) -> bool {
        self.pda.can_terminate()
    }

    #[inline]
    #[must_use]
    pub fn is_stop(&self, tok: u32) -> bool {
        Some(tok) == self.im_end_id
            || Some(tok) == self.eot_id
            || self.extra_stop_ids.contains(&tok)
    }

    #[inline]
    fn token_bytes(&self, id: usize) -> &[u8] {
        let Some(&(start, len)) = self.token_spans.get(id) else {
            return &[];
        };
        if len == 0 {
            return &[];
        }
        let s = start as usize;
        &self.raw_bytes[s..s + (len as usize)]
    }

    /// Mask all disallowed token logits in-place to `f32::NEG_INFINITY`.
    /// Fails closed if `0` valid candidate tokens remain.
    pub fn mask_logits(
        &self,
        logits: &mut [f32],
        valid_vocab_mask: &[bool],
    ) -> Result<usize, String> {
        if !self.pda.is_alive() {
            return Err("live GBNF PDA is no longer alive; failing closed".to_owned());
        }
        let can_term = self.pda.can_terminate();
        let first_mask = self.pda.allowed_bytes();
        let limit = logits.len().min(self.vocab_size).min(valid_vocab_mask.len());
        let mut valid_count = 0usize;

        for id in 0..limit {
            if !valid_vocab_mask[id] || logits[id] == f32::NEG_INFINITY {
                logits[id] = f32::NEG_INFINITY;
                continue;
            }
            if self.is_stop(id as u32) {
                if can_term {
                    valid_count += 1;
                } else {
                    logits[id] = f32::NEG_INFINITY;
                }
                continue;
            }
            let bytes = self.token_bytes(id);
            if bytes.is_empty() || !first_mask.contains(bytes[0]) {
                logits[id] = f32::NEG_INFINITY;
                continue;
            }
            if bytes.len() > 1 {
                let mut sim = self.pda.clone();
                if !sim.feed_bytes(bytes) {
                    logits[id] = f32::NEG_INFINITY;
                    continue;
                }
            }
            valid_count += 1;
        }

        if valid_count == 0 {
            return Err(
                "live GBNF masking eliminated all valid candidate tokens; failing closed"
                    .to_owned(),
            );
        }
        Ok(valid_count)
    }

    /// Advance the incremental PDA state by the committed token ID.
    pub fn advance_token(&mut self, tok: u32) -> Result<(), String> {
        if self.is_stop(tok) {
            return if self.pda.can_terminate() {
                Ok(())
            } else {
                Err("GBNF masking error: stop token sampled while grammar incomplete".to_owned())
            };
        }
        let (start, len) = self
            .token_spans
            .get(tok as usize)
            .copied()
            .unwrap_or((0, 0));
        if len == 0 {
            return Err(format!(
                "GBNF masking error: empty/special token {tok} cannot advance PDA"
            ));
        }
        let s = start as usize;
        let bytes = &self.raw_bytes[s..s + (len as usize)];
        if !self.pda.feed_bytes(bytes) {
            return Err(format!(
                "GBNF masking error: committed token {tok} violated active PDA"
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct ActiveMainTurnCheckpoint {
    tainted: bool,
    last_batch_len: usize,
    tokens: Vec<u32>,
    snapshot: PrefixStateSnapshot,
}

fn compute_rgb_image_crc32c(img: &RgbImage) -> u32 {
    let mut crc = crc32c_update(0, &(img.width as u32).to_le_bytes());
    crc = crc32c_update(crc, &(img.height as u32).to_le_bytes());
    crc = crc32c_update(crc, &img.data);
    crc.max(1)
}

struct CachedVisionEmbedEntry {
    img_crc: u32,
    vis_hdr: VisionWeightsHeader,
    output: daehan_core::VisionEncodedOutput,
}

struct CachedMultimodalPrefixEntry {
    tainted: bool,
    img_crcs: Vec<u32>,
    prefix_tokens: Vec<u32>,
    sam_text_tokens: Vec<u32>,
    mrope_next_pos: u32,
    last_batch_len: usize,
    snapshot: PrefixStateSnapshot,
}

/// Telemetry and decoded output returned by [`HeterogeneousInferenceEngine::run_prompt_turn`].
#[derive(Debug, Clone)]
pub struct InferenceTurnReport {
    pub backend_kind: CortexBackendKind,
    pub cold_simd_backend: SimdLutBackend,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub generated_ids: Vec<u32>,
    pub response_text: String,
    pub validated_tool_calls: Vec<String>,
    pub blocked_tool_calls: Vec<String>,
    pub reflection_turns: u8,
    pub adaptive_lead_layers: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub hot_expert_evals: u64,
    pub cold_expert_evals: u64,
    pub vision_tokens_injected: usize,
    pub first_token_logits: Vec<f32>,
    pub vq_cache_active_chunks: usize,
    pub vq_cache_global_capacity: usize,
    pub vram_free_mib: f64,
    pub vram_floor_mib: f64,
    pub vram_shrink_chunks: usize,
    pub vram_grow_chunks: usize,
    pub spec_steps_m1: u64,
    pub spec_steps_m2: u64,
    pub spec_steps_m4: u64,
    pub spec_proposed_drafts: u64,
    pub spec_accepted_drafts: u64,
    pub prefix_cache_hit_tokens: usize,
    pub finish_by_stop: bool,
    pub cancelled: bool,
}

/// Plan ChatML prefill text token segments interleaved around `num_images` visual grids.
///
/// Matches Qwen3.6 / Qwen4 `chat_template` & `encoding_qwen4.py`:
#[cfg(test)]
fn plan_multimodal_chatml_tokens(
    tokenizer: &TokenizerCodec,
    system: Option<&str>,
    user_prompt: &str,
    vis_start_id: u32,
    vis_end_id: u32,
    image_pad_id: u32,
    vocab_size: usize,
) -> (Vec<u32>, Vec<u32>) {
    let mut segs = plan_multimodal_chatml_segments(
        tokenizer,
        system,
        user_prompt,
        1,
        false,
        vis_start_id,
        vis_end_id,
        image_pad_id,
        vocab_size,
    );
    let suffix = segs.pop().unwrap_or_default();
    let prefix = segs.into_iter().next().unwrap_or_default();
    (prefix, suffix)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FinalHeadMode {
    SkipLmHead,
    FullLogits,
    BatchLogits,
    GreedyStats,
    DeviceLogitsCompact,
}

#[derive(Debug, Clone, Copy)]
struct BatchForwardOutcome {
    argmax_ids: [u32; MAX_BATCH_M],
    top1_probs: [f32; MAX_BATCH_M],
    entropies: [f32; MAX_BATCH_M],
    mean_dispersions: [f32; MAX_BATCH_M],
    sleep_hits_per_tok: [u64; MAX_BATCH_M],
}

enum LinearMirror {
    F32 {
        weights: Vec<f32>,
        rows: usize,
        cols: usize,
    },
    I8RowScale {
        weights: Vec<i8>,
        scales: Vec<f32>,
        rows: usize,
        cols: usize,
    },
}

impl LinearMirror {
    fn rows(&self) -> usize {
        match self {
            Self::F32 { rows, .. } | Self::I8RowScale { rows, .. } => *rows,
        }
    }

    fn matvec_into(&self, x: &[f32], out: &mut [f32], q_i8_scratch: &mut [i8]) {
        match self {
            Self::F32 {
                weights,
                rows,
                cols,
            } => {
                for r in 0..*rows {
                    let row = &weights[r * *cols..(r + 1) * *cols];
                    let mut acc = 0.0f32;
                    for c in 0..*cols {
                        acc += row[c] * x[c];
                    }
                    out[r] = acc;
                }
            }
            Self::I8RowScale {
                weights,
                scales,
                rows,
                cols,
            } => {
                let act_scale = quantize_row_symmetric_i8(&x[..*cols], &mut q_i8_scratch[..*cols]);
                for r in 0..*rows {
                    let row = &weights[r * *cols..(r + 1) * *cols];
                    let mut acc: i32 = 0;
                    for c in 0..*cols {
                        acc += i32::from(row[c]) * i32::from(q_i8_scratch[c]);
                    }
                    out[r] = (acc as f32) * scales[r] * act_scale;
                }
            }
        }
    }
}

/// Host mirror of `FinalNorm` (or `HC4` final collapse) loaded lazily from `model.daehan-hot`
/// ONLY when an orthogonal `lm_head` LoRA adapter is attached (`0 B` overhead when absent).
enum FinalNormMirror {
    RmsNorm {
        weight: Vec<f32>,
        eps: f32,
    },
    Hc4Final {
        norm_weight: Vec<f32>,
        mix_down: LinearMirror,
        mix_up: LinearMirror,
        hc_count: usize,
        hc_lowrank: usize,
        eps: f32,
        zero_centered: bool,
    },
}

impl FinalNormMirror {
    fn load_from_hot_file(hot_path: &Path, is_hc4: bool) -> Result<Self, String> {
        let mut f = File::open(hot_path)
            .map_err(|e| format!("failed to open '{}' for FinalNormMirror: {e}", hot_path.display()))?;
        let file_len = f
            .metadata()
            .map_err(|e| format!("failed to stat '{}': {e}", hot_path.display()))?
            .len();
        if file_len < HOT_WEIGHTS_HEADER_SIZE as u64 {
            return Err(format!(
                "DHHOT002 file '{}' shorter than 64B header ({file_len} B)",
                hot_path.display()
            ));
        }
        let mut hdr_buf = [0u8; HOT_WEIGHTS_HEADER_SIZE];
        f.read_exact(&mut hdr_buf)
            .map_err(|e| format!("read DHHOT002 header '{}': {e}", hot_path.display()))?;
        let preview = HotWeightsHeader::from_le_bytes(&hdr_buf);
        let desc_len_u64 = u64::from(preview.tensor_count)
            .checked_mul(HOT_TENSOR_DESCRIPTOR_SIZE as u64)
            .ok_or_else(|| "DHHOT002 descriptor table length overflow".to_owned())?;
        if desc_len_u64 > file_len.saturating_sub(HOT_WEIGHTS_HEADER_SIZE as u64) {
            return Err(format!(
                "DHHOT002 descriptor table ({desc_len_u64} B) exceeds file length ({file_len} B) in '{}'",
                hot_path.display()
            ));
        }
        let desc_len = usize::try_from(desc_len_u64)
            .map_err(|_| "DHHOT002 descriptor table length overflows usize".to_owned())?;
        let mut desc_bytes = vec![0u8; desc_len];
        f.read_exact(&mut desc_bytes)
            .map_err(|e| format!("read DHHOT002 descriptors '{}': {e}", hot_path.display()))?;
        let (hdr, descriptors) = validate_hot_weights_metadata(file_len, &hdr_buf, &desc_bytes)
            .map_err(|e| format!("validate DHHOT002 metadata '{}': {e}", hot_path.display()))?;

        let read_payload = |file: &mut File, d: &HotTensorDescriptor| -> Result<(Vec<u8>, Vec<u8>), String> {
            let mut data = vec![0u8; d.data_len as usize];
            file.seek(SeekFrom::Start(d.data_offset))
                .map_err(|e| format!("seek tensor payload: {e}"))?;
            file.read_exact(&mut data)
                .map_err(|e| format!("read tensor payload: {e}"))?;
            let mut scales = vec![0u8; d.scale_len as usize];
            if d.scale_len > 0 {
                file.seek(SeekFrom::Start(d.scale_offset))
                    .map_err(|e| format!("seek tensor scales: {e}"))?;
                file.read_exact(&mut scales)
                    .map_err(|e| format!("read tensor scales: {e}"))?;
            }
            if compute_hot_tensor_payload_crc32c(&data, &scales) != d.payload_crc32c {
                return Err(format!(
                    "DHHOT002 CRC32C mismatch on global role={} in '{}'",
                    d.role,
                    hot_path.display()
                ));
            }
            Ok((data, scales))
        };

        let bytes_to_f32 = |raw: &[u8]| -> Vec<f32> {
            raw.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };

        let parse_linear = |d: &HotTensorDescriptor, data: Vec<u8>, scales: Vec<u8>| -> Result<LinearMirror, String> {
            let rows = d.rows as usize;
            let cols = d.cols as usize;
            match d.dtype_enum() {
                Some(HotTensorDtype::F32) => {
                    let weights = bytes_to_f32(&data);
                    if weights.len() != rows * cols {
                        return Err(format!("F32 linear length {} != {rows}*{cols}", weights.len()));
                    }
                    Ok(LinearMirror::F32 { weights, rows, cols })
                }
                Some(HotTensorDtype::I8RowScale) => {
                    if data.len() != rows * cols {
                        return Err(format!("I8RowScale linear length {} != {rows}*{cols}", data.len()));
                    }
                    let weights: Vec<i8> = data.into_iter().map(|b| b as i8).collect();
                    let scales_f32 = bytes_to_f32(&scales);
                    if scales_f32.len() != rows {
                        return Err(format!("I8RowScale scales length {} != {rows}", scales_f32.len()));
                    }
                    Ok(LinearMirror::I8RowScale {
                        weights,
                        scales: scales_f32,
                        rows,
                        cols,
                    })
                }
                other => Err(format!("unsupported HcFinal linear dtype {other:?}")),
            }
        };

        let mut final_norm: Option<Vec<f32>> = None;
        let mut hc_norm: Option<Vec<f32>> = None;
        let mut hc_mix_down: Option<LinearMirror> = None;
        let mut hc_mix_up: Option<LinearMirror> = None;

        for d in &descriptors {
            if d.layer_idx != HOT_LAYER_GLOBAL {
                continue;
            }
            let Some(role) = d.role_v3_enum() else {
                continue;
            };
            match role {
                HotTensorRoleV3::Base(HotTensorRole::FinalNorm) => {
                    let (data, _) = read_payload(&mut f, d)?;
                    final_norm = Some(bytes_to_f32(&data));
                }
                HotTensorRoleV3::Ext(HotTensorRoleExt::HcFinalNorm) => {
                    let (data, _) = read_payload(&mut f, d)?;
                    hc_norm = Some(bytes_to_f32(&data));
                }
                HotTensorRoleV3::Ext(HotTensorRoleExt::HcFinalMixDown) => {
                    let (data, scales) = read_payload(&mut f, d)?;
                    hc_mix_down = Some(parse_linear(d, data, scales)?);
                }
                HotTensorRoleV3::Ext(HotTensorRoleExt::HcFinalMixUp) => {
                    let (data, scales) = read_payload(&mut f, d)?;
                    hc_mix_up = Some(parse_linear(d, data, scales)?);
                }
                _ => {}
            }
        }

        let h_dim = hdr.hidden_dim as usize;
        let eps = hdr.rms_eps_f32();
        if is_hc4 {
            let norm_weight = hc_norm.ok_or_else(|| "HC4 model missing HcFinalNorm".to_owned())?;
            let mix_down = hc_mix_down.ok_or_else(|| "HC4 model missing HcFinalMixDown".to_owned())?;
            let mix_up = hc_mix_up.ok_or_else(|| "HC4 model missing HcFinalMixUp".to_owned())?;
            if h_dim == 0 || norm_weight.len() % h_dim != 0 {
                return Err("HcFinalNorm length not divisible by hidden_dim".to_owned());
            }
            let hc_count = norm_weight.len() / h_dim;
            let hc_lowrank = mix_down.rows();
            let zero_centered = hdr.abi_version == DAEHAN_HOT_ABI_VERSION_V3 && is_hc4;
            Ok(Self::Hc4Final {
                norm_weight,
                mix_down,
                mix_up,
                hc_count,
                hc_lowrank,
                eps,
                zero_centered,
            })
        } else {
            let weight = final_norm.ok_or_else(|| "model missing FinalNorm".to_owned())?;
            if weight.len() != h_dim {
                return Err(format!(
                    "FinalNorm length {} != hidden_dim {h_dim}",
                    weight.len()
                ));
            }
            Ok(Self::RmsNorm { weight, eps })
        }
    }

    fn compute_rms_norm_into(&self, hidden: &[f32], out: &mut [f32]) -> Result<(), String> {
        let Self::RmsNorm { weight, eps } = self else {
            return Err("compute_rms_norm_into called on HC4 mirror".to_owned());
        };
        let h_dim = weight.len();
        let mut sq = 0.0f32;
        for &v in &hidden[..h_dim] {
            sq += v * v;
        }
        let inv = 1.0f32 / (sq / (h_dim as f32) + *eps).sqrt();
        for i in 0..h_dim {
            out[i] = hidden[i] * inv * weight[i];
        }
        Ok(())
    }

    fn compute_hc4_final_into(
        &self,
        hc_streams: &[f32],
        hc_norm: &mut [f32],
        hc_u: &mut [f32],
        hc_g: &mut [f32],
        hc_q_i8: &mut [i8],
        out: &mut [f32],
    ) -> Result<(), String> {
        let Self::Hc4Final {
            norm_weight,
            mix_down,
            mix_up,
            hc_count,
            hc_lowrank,
            eps,
            zero_centered,
        } = self
        else {
            return Err("compute_hc4_final_into called on non-HC4 mirror".to_owned());
        };
        let h_dim = out.len();
        let hc_c = *hc_count;
        let inv_c = 1.0f32 / (hc_c as f32);
        for c in 0..hc_c {
            let x_row = &hc_streams[c * h_dim..(c + 1) * h_dim];
            let w_row = &norm_weight[c * h_dim..(c + 1) * h_dim];
            let mut sq = 0.0f32;
            for &v in x_row {
                sq += v * v;
            }
            let inv = 1.0f32 / (sq / (h_dim as f32) + *eps).sqrt();
            let dst = &mut hc_norm[c * h_dim..(c + 1) * h_dim];
            for i in 0..h_dim {
                let sc = if *zero_centered {
                    1.0 + w_row[i]
                } else {
                    w_row[i]
                };
                dst[i] = x_row[i] * inv * sc;
            }
        }
        mix_down.matvec_into(&hc_norm[..hc_c * h_dim], &mut hc_u[..*hc_lowrank], hc_q_i8);
        for v in &mut hc_u[..*hc_lowrank] {
            let scaled = *v * inv_c;
            *v = scaled / (1.0f32 + (-scaled).exp());
        }
        mix_up.matvec_into(&hc_u[..*hc_lowrank], &mut hc_g[..hc_c * h_dim], hc_q_i8);
        for i in 0..h_dim {
            let mut acc = 0.0f32;
            for c in 0..hc_c {
                let pos = c * h_dim + i;
                let sig = 1.0f32 / (1.0f32 + (-hc_g[pos]).exp());
                acc += sig * hc_norm[pos];
            }
            out[i] = acc * inv_c;
        }
        Ok(())
    }
}

/// Single-pass masked greedy `(argmax_id, top1_prob, normalized_entropy)` (`0 B` heap alloc).
fn masked_logits_argmax_stats_f32(logits: &[f32], valid_mask: &[bool]) -> (u32, f32, f32) {
    let mut best_idx = 0u32;
    let mut max_v = f32::NEG_INFINITY;
    let mut finite_count = 0usize;
    for (idx, (&v, &ok)) in logits.iter().zip(valid_mask.iter()).enumerate() {
        if ok && v.is_finite() {
            finite_count += 1;
            if v > max_v {
                max_v = v;
                best_idx = idx as u32;
            }
        }
    }
    if !max_v.is_finite() || finite_count <= 1 {
        return (best_idx, 1.0, 0.0);
    }
    let mut sum_exp = 0.0f64;
    let mut sum_e_d = 0.0f64;
    for (&v, &ok) in logits.iter().zip(valid_mask.iter()) {
        if ok && v.is_finite() {
            let d = f64::from(v - max_v);
            if d > -30.0 {
                let e = d.exp();
                sum_exp += e;
                sum_e_d += e * d;
            }
        }
    }
    if sum_exp <= 0.0 || !sum_exp.is_finite() {
        return (best_idx, 0.0, 1.0);
    }
    let top1 = (1.0 / sum_exp) as f32;
    let entropy = (sum_exp.ln() - (sum_e_d / sum_exp)).max(0.0);
    let max_ent = (finite_count as f64).ln().max(1e-9);
    let norm_ent = (entropy / max_ent).clamp(0.0, 1.0) as f32;
    (best_idx, top1, norm_ent)
}

static ACTIVE_PLE_OVERLAP_WORKERS: AtomicUsize = AtomicUsize::new(0);

/// Number of live persistent Layer-0 [`PleOverlapWorker`] background threads across the process
/// (`0` expected after all [`HeterogeneousInferenceEngine`] instances drop or unload).
#[must_use]
pub fn active_ple_overlap_worker_count() -> usize {
    ACTIVE_PLE_OVERLAP_WORKERS.load(Ordering::Acquire)
}

#[derive(Clone, Copy)]
struct PleBatchJob {
    job_gen: u64,
    m_width: usize,
    tokens: [u32; MAX_BATCH_M],
    eos: u32,
    p1: u32,
    p2: u32,
    seg_pos: usize,
}

struct PleOverlapShared {
    shutdown: bool,
    worker_exited: bool,
    pending_job: Option<PleBatchJob>,
    completed_gen: u64,
    last_result: Result<(u64, u64), String>,
    out_emb_batch: Box<[[f32; PLE_TOTAL_HEADS * PLE_HEAD_DIM]; MAX_BATCH_M]>,
    store: Option<PleDirectStore>,
}

struct PleWorkerAliveGuard {
    shared: Arc<(Mutex<PleOverlapShared>, Condvar)>,
}

impl Drop for PleWorkerAliveGuard {
    fn drop(&mut self) {
        let mut g = self.shared.0.lock().unwrap_or_else(|p| p.into_inner());
        g.worker_exited = true;
        self.shared.1.notify_all();
        drop(g);
        ACTIVE_PLE_OVERLAP_WORKERS.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Persistent zero-spawn Layer-0 PLE lookup worker (`0` `unsafe`, `0` per-step OS thread syscalls,
/// `0 B` hot-loop heap allocation, panic-safe fail-closed wake, cleanly joined on `Drop`).
struct PleOverlapWorker {
    shared: Arc<(Mutex<PleOverlapShared>, Condvar)>,
    next_gen: u64,
    join_handle: Option<std::thread::JoinHandle<()>>,
}

impl PleOverlapWorker {
    fn spawn(store: PleDirectStore) -> Result<Self, String> {
        let shared = Arc::new((
            Mutex::new(PleOverlapShared {
                shutdown: false,
                worker_exited: false,
                pending_job: None,
                completed_gen: 0,
                last_result: Ok((0, 0)),
                out_emb_batch: Box::new([[0.0f32; PLE_TOTAL_HEADS * PLE_HEAD_DIM]; MAX_BATCH_M]),
                store: Some(store),
            }),
            Condvar::new(),
        ));
        let worker_shared = Arc::clone(&shared);
        ACTIVE_PLE_OVERLAP_WORKERS.fetch_add(1, Ordering::AcqRel);
        let handle = match std::thread::Builder::new()
            .name("daehan-ple-l0".to_owned())
            .spawn(move || {
                let _alive = PleWorkerAliveGuard {
                    shared: Arc::clone(&worker_shared),
                };
                let mut local_emb =
                    Box::new([[0.0f32; PLE_TOTAL_HEADS * PLE_HEAD_DIM]; MAX_BATCH_M]);
                let (lock, cvar) = &*worker_shared;
                let mut guard = match lock.lock() {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
                loop {
                    if guard.shutdown {
                        break;
                    }
                    let Some(job) = guard.pending_job.take() else {
                        guard = match cvar.wait(guard) {
                            Ok(g) => g,
                            Err(p) => p.into_inner(),
                        };
                        continue;
                    };
                    let mut store_opt = guard.store.take();
                    drop(guard);

                    let res = if let Some(ref mut ple_store) = store_opt {
                        let eos = job.eos;
                        let mut p1 = job.p1;
                        let mut p2 = job.p2;
                        let mut sp = job.seg_pos;
                        let mut hits = 0u64;
                        let mut misses = 0u64;
                        let mut err_opt: Option<String> = None;
                        for m in 0..job.m_width {
                            let tok = job.tokens[m];
                            match ple_store.lookup_token_ple_into(
                                u64::from(tok),
                                u64::from(p1),
                                u64::from(p2),
                                sp,
                                &mut local_emb[m],
                            ) {
                                Ok(st) => {
                                    hits = hits.saturating_add(st.cache_hits as u64);
                                    misses = misses.saturating_add(st.cache_misses as u64);
                                }
                                Err(e) => {
                                    err_opt = Some(format!(
                                        "PleDirectStore::lookup_token_ple_into failed: {e}"
                                    ));
                                    break;
                                }
                            }
                            if tok == eos {
                                p1 = eos;
                                p2 = eos;
                                sp = 0;
                            } else {
                                p2 = p1;
                                p1 = tok;
                                sp = sp.saturating_add(1);
                            }
                        }
                        match err_opt {
                            Some(err) => Err(err),
                            None => Ok((hits, misses)),
                        }
                    } else {
                        Err("PleDirectStore missing from PleOverlapWorker".to_owned())
                    };

                    guard = match lock.lock() {
                        Ok(g) => g,
                        Err(p) => p.into_inner(),
                    };
                    guard.store = store_opt;
                    if res.is_ok() {
                        guard.out_emb_batch[..job.m_width]
                            .copy_from_slice(&local_emb[..job.m_width]);
                    }
                    guard.last_result = res;
                    guard.completed_gen = job.job_gen;
                    cvar.notify_all();
                }
            }) {
            Ok(h) => h,
            Err(e) => {
                ACTIVE_PLE_OVERLAP_WORKERS.fetch_sub(1, Ordering::AcqRel);
                return Err(format!("failed to spawn PleOverlapWorker thread: {e}"));
            }
        };
        Ok(Self {
            shared,
            next_gen: 0,
            join_handle: Some(handle),
        })
    }

    #[inline]
    fn submit_batch(
        &mut self,
        m_width: usize,
        tokens: [u32; MAX_BATCH_M],
        eos: u32,
        p1: u32,
        p2: u32,
        seg_pos: usize,
    ) -> Result<u64, String> {
        let mut g = self
            .shared
            .0
            .lock()
            .map_err(|_| "PleOverlapWorker mutex poisoned".to_owned())?;
        if g.worker_exited {
            return Err("PleOverlapWorker thread exited unexpectedly".to_owned());
        }
        self.next_gen = self.next_gen.saturating_add(1);
        let job_gen = self.next_gen;
        g.pending_job = Some(PleBatchJob {
            job_gen,
            m_width,
            tokens,
            eos,
            p1,
            p2,
            seg_pos,
        });
        self.shared.1.notify_one();
        Ok(job_gen)
    }

    #[inline]
    fn wait_batch(
        &self,
        job_gen: u64,
        m_width: usize,
        dst_emb: &mut [[f32; PLE_TOTAL_HEADS * PLE_HEAD_DIM]; MAX_BATCH_M],
    ) -> Result<(u64, u64), String> {
        let mut g = self
            .shared
            .0
            .lock()
            .map_err(|_| "PleOverlapWorker mutex poisoned".to_owned())?;
        while g.completed_gen < job_gen {
            if g.worker_exited {
                return Err("PleOverlapWorker thread exited during batch lookup".to_owned());
            }
            g = self
                .shared
                .1
                .wait(g)
                .map_err(|_| "PleOverlapWorker condvar wait poisoned".to_owned())?;
        }
        let res = g.last_result.clone();
        if res.is_ok() {
            dst_emb[..m_width].copy_from_slice(&g.out_emb_batch[..m_width]);
        }
        res
    }

    #[inline]
    fn with_store<R>(&self, f: impl FnOnce(&PleDirectStore) -> R) -> Option<R> {
        let g = self.shared.0.lock().ok()?;
        g.store.as_ref().map(f)
    }

    #[inline]
    fn with_store_mut<R>(&mut self, f: impl FnOnce(&mut PleDirectStore) -> R) -> Option<R> {
        let mut g = self.shared.0.lock().ok()?;
        g.store.as_mut().map(f)
    }
}

impl Drop for PleOverlapWorker {
    fn drop(&mut self) {
        {
            let mut g = self.shared.0.lock().unwrap_or_else(|p| p.into_inner());
            g.shutdown = true;
            self.shared.1.notify_all();
        }
        if let Some(h) = self.join_handle.take() {
            let _ = h.join();
        }
    }
}

/// Unified GPU Hot-Cortex + CPU Cold-Cortex heterogeneous autoregressive inference engine.
pub struct HeterogeneousInferenceEngine {
    tokenizer: TokenizerCodec,
    cortex: Box<dyn HotCortexPort + Send>,
    gpu: HotGpuModelRuntime,
    vision: Option<VisionGpuModelRuntime>,
    vision_path: Option<PathBuf>,
    vision_file_bytes: u64,
    slab_store: Arc<EpochSlabStore>,
    i8_hot_store: Option<Arc<ColdI8ExpertMmapStore>>,
    cold_pool: Arc<ColdExpertWorkerPool>,
    sleep_store: EpochSleepBankStore,
    lut_disp: Vq165LutDispatcher,
    queues: LyapunovDeficitQueues,
    lookahead_policy: AdaptiveLookaheadPolicy,
    sensory_ring: VolatileSensoryRing,
    staging_ring: CoalescingWriteStagingRing,
    // Clause 8–10 & Clause 13–14 pre-allocated runtime state (`0 B` hot-loop heap allocations).
    vq_max_chunks_cap: usize,
    vram_headroom_pct: f64,
    vq_slot_bytes: usize,
    vq_plan_bytes_per_expert: usize,
    was_idle_reclaimed: bool,
    ple_needs_wake_expand: bool,
    radix_cache: HybridRadixManager<PrefixStateSnapshot>,
    conversation_park: HybridConversationPark<PrefixStateSnapshot>,
    last_main_turn_checkpoint: Option<ActiveMainTurnCheckpoint>,
    radix_spill_store: Option<NvmeRadixSpilloverStore>,
    radix_tbw_guard: DailyTbwBudgetGuard,
    last_prefix_match_tier: Option<RadixMatchTier>,
    cached_vision_embed: Option<CachedVisionEmbedEntry>,
    cached_multimodal_prefix: Option<CachedMultimodalPrefixEntry>,
    simulated_external_vram_bytes: u64,
    last_vram_free_mib: f64,
    last_vram_floor_mib: f64,
    vram_pressure: bool,
    turn_vram_shrink_chunks: usize,
    turn_vram_grow_chunks: usize,
    wtinylfu: GlobalWTinyLfuTracker,
    token_step_idx: u64,
    sam: CausalSuffixAutomatonDrafter,
    ridge_gate: CausalOnlineRidgeGate,
    online_spec_gate: OnlineCostRatioSpecGate,
    slab_miss_gate: SpeculativeMissGate,
    confidence_spec_gate: ConfidenceSpecGate,
    prompt_lookup_ring: PromptLookupRing,
    gpu_sampler: Option<GpuParallelSampler>,
    pending_extended_sampling: Option<ExtendedSamplingParams>,
    last_turn_timings: TurnTimingsReport,
    last_kv_free_pct: f32,
    speculative_enabled: bool,
    turn_spec_steps_m1: u64,
    turn_spec_steps_m2: u64,
    turn_spec_steps_m4: u64,
    turn_spec_steps_m8: u64,
    turn_spec_steps_m12: u64,
    turn_spec_proposed_drafts: u64,
    turn_spec_accepted_drafts: u64,
    spec_accept_ema: f64,
    turn_full_logits_dtoh_copies: u64,
    turn_compact_sampler_hits: u64,
    last_layer_cold_experts: Vec<Vec<u32>>,
    route_predictor: RoutePredictor,
    wmp_pred_scratch: Vec<u32>,
    wmp_prefetch_scratch: Vec<u32>,
    usage_stats: Option<UsageStats>,
    usage_stats_path: Option<PathBuf>,
    active_conv_id: u64,
    state_dirty: bool,
    handoff_tainted: bool,
    last_turn_tainted: bool,
    has_image_prefix: bool,
    imported_handoff_tokens: Option<Vec<u32>>,
    committed_kv_tokens: Vec<u32>,
    last_committed_src_m: usize,
    thinking_budget: ThinkingBudgetScheduler,
    uncertainty_top_k: UncertaintyTopKController,
    compact_sampler_provider: Option<Box<dyn CompactGpuSamplerProvider>>,
    profiling_enabled: bool,
    turn_phase_timings: TurnPhaseTimings,
    pos: usize,
    mrope_next_pos: u32,
    turn_counter: u32,
    last_cold_simd_backend: Option<SimdLutBackend>,
    last_pipeline_ms: f64,
    turn_hot_expert_evals: u64,
    turn_cold_expert_evals: u64,
    total_hot_expert_evals: u64,
    total_cold_expert_evals: u64,
    h_gpu_ema: f32,
    turn_sleep_micro_expert_hits: u64,
    total_sleep_micro_expert_hits: u64,
    last_routing_dispersion: f32,
    // Pre-allocated batched (`M = 1..4`) decode scratch buffers (`0 B` hot-loop heap allocations).
    hidden_batch: [Vec<f32>; MAX_BATCH_M],
    post_norm_batch: [Vec<f32>; MAX_BATCH_M],
    last_step_final_post_norms: [Vec<f32>; MAX_BATCH_M],
    last_final_post_norm: Vec<f32>,
    turn_post_norm_trace: Vec<f32>,
    turn_post_norm_count: usize,
    sleep_scratch_inter: Vec<f32>,
    sleep_delta: Vec<f32>,
    cold_q24_batch: [Vec<i64>; MAX_BATCH_M],
    act_i8_batch: [Vec<i8>; MAX_BATCH_M],
    act_scales_batch: [f32; MAX_BATCH_M],
    topk_ids_batch: [[u32; MAX_ROUTER_TOP_K]; MAX_BATCH_M],
    topk_weights_batch: [[f32; MAX_ROUTER_TOP_K]; MAX_BATCH_M],
    dispersions_batch: [f32; MAX_BATCH_M],
    gpu_experts_batch: [Vec<(u32, f32)>; MAX_BATCH_M],
    cold_experts_batch: [Vec<(u32, f32)>; MAX_BATCH_M],
    logits: Vec<f32>,
    masked_logits: Vec<f32>,
    valid_vocab_mask: Vec<bool>,
    promo_candidates: Vec<(usize, u32, u16)>,
    i8_promo_scratch: Vec<u8>,
    // Qwen4 `DHPLE001` (`O_DIRECT` + `<= 2 GiB` RAM cache) & `1L MTP` (`16K` shortlist) state.
    ple_worker: Option<PleOverlapWorker>,
    ple_eos_id: u32,
    ple_prev_tok1: u32,
    ple_prev_tok2: u32,
    ple_seg_pos: usize,
    ple_batch_tokens: [u32; MAX_BATCH_M],
    ple_emb_batch: [[f32; PLE_TOTAL_HEADS * PLE_HEAD_DIM]; MAX_BATCH_M],
    ple_hits: u64,
    ple_misses: u64,
    mtp_gpu: Option<HotGpuModelRuntime>,
    _mtp_slab_store: Option<Arc<EpochSlabStore>>,
    mtp_cold_pool: Option<Arc<ColdExpertWorkerPool>>,
    mtp_enabled: bool,
    mtp_batched_kv_prefill_enabled: bool,
    mtp_total_cold_experts: usize,
    mtp_pos: usize,
    mtp_kv_only_batches: u64,
    mtp_full_router_batches: u64,
    hybrid_gate: HybridSamMtpGate,
    turn_mtp_draft_steps: u64,
    turn_mtp_proposed_drafts: u64,
    turn_mtp_accepted_drafts: u64,
    mtp_hidden_scratch: Vec<f32>,
    mtp_hidden_batch_scratch: [Vec<f32>; MAX_BATCH_M],
    mtp_post_norm_scratch: Vec<f32>,
    mtp_cold_q24_scratch: Vec<i64>,
    mtp_act_i8_scratch: Vec<i8>,
    slab_q4_quant: Option<WeightQuantKind>,
    mtp_slab_q4_quant: Option<WeightQuantKind>,
    // Orthogonal PEFT `lm_head` LoRA adapter + preallocated final-norm mirror scratch (`0 B` when None).
    hot_path: PathBuf,
    virtual_moe_enabled: bool,
    lm_head_lora: Option<LmHeadLoraAdapter>,
    final_norm_mirror: Option<FinalNormMirror>,
    final_h_norm_scratch: Vec<f32>,
    hc_streams_scratch: Vec<f32>,
    hc_norm_scratch: Vec<f32>,
    hc_u_scratch: Vec<f32>,
    hc_g_scratch: Vec<f32>,
    hc_q_i8_scratch: Vec<i8>,
    batch_logits: Vec<f32>,
    session_shortlist_ring: SessionShortlistRing,
}

/// Query host `(MemTotal_MiB, MemAvailable_MiB)` from Linux `/proc/meminfo` (safe fallback on non-Linux).
#[must_use]
pub fn read_host_meminfo_mib() -> (f64, f64) {
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = fs::read_to_string("/proc/meminfo") {
            let mut total_kib = 0u64;
            let mut avail_kib = 0u64;
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    total_kib = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<u64>().ok())
                        .unwrap_or(0);
                } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    avail_kib = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<u64>().ok())
                        .unwrap_or(0);
                }
            }
            if total_kib > 0 {
                return (total_kib as f64 / 1024.0, avail_kib as f64 / 1024.0);
            }
        }
    }
    (31_744.0, 10_000.0)
}

impl Drop for HeterogeneousInferenceEngine {
    fn drop(&mut self) {
        let _ = self.ple_worker.take();
        if let Some(mtp) = self.mtp_gpu.as_mut() {
            let _ = mtp.release(&mut *self.cortex);
        }
        if let Some(vis) = self.vision.as_mut() {
            let _ = vis.release(&mut *self.cortex);
        }
        let _ = self.gpu.release(&mut *self.cortex);
    }
}

#[inline]
fn weakest_simd_backend(a: SimdLutBackend, b: SimdLutBackend) -> SimdLutBackend {
    match (a, b) {
        (SimdLutBackend::ScalarFallback, _) | (_, SimdLutBackend::ScalarFallback) => {
            SimdLutBackend::ScalarFallback
        }
        (SimdLutBackend::Avx2, _) | (_, SimdLutBackend::Avx2) => SimdLutBackend::Avx2,
        (SimdLutBackend::Avx512VbmiVnni, SimdLutBackend::Avx512VbmiVnni) => {
            SimdLutBackend::Avx512VbmiVnni
        }
    }
}

/// Zero-allocation top-`k` MoE router selection with bit-identical parity to
/// `daehan_core::moe_top_k_weights_f32` (full-expert `f32` softmax -> top-`k` -> renormalize,
/// reusing `out` capacity).
#[cfg(test)]
#[inline]
fn compute_moe_top_k_into(router_logits: &[f32], top_k: usize, out: &mut Vec<(usize, f32)>) {
    daehan_core::moe_top_k_weights_into_f32(router_logits, top_k, out);
}

/// Compute `(top1_prob, normalized_shannon_entropy)` without heap allocation for
/// metacognitive reflection gating.
fn logit_uncertainty_metrics(logits: &[f32]) -> (f32, f32) {
    if logits.is_empty() {
        return (1.0, 0.0);
    }
    let mut max_v = f32::NEG_INFINITY;
    let mut finite_count = 0usize;
    for &v in logits {
        if v.is_finite() {
            finite_count += 1;
            if v > max_v {
                max_v = v;
            }
        }
    }
    if !max_v.is_finite() || finite_count <= 1 {
        return (1.0, 0.0);
    }
    let mut sum_exp = 0.0f64;
    for &v in logits {
        if v.is_finite() {
            sum_exp += f64::from((v - max_v).exp());
        }
    }
    if sum_exp <= 0.0 || !sum_exp.is_finite() {
        return (0.0, 1.0);
    }
    let top1 = (1.0 / sum_exp) as f32;
    let mut entropy = 0.0f64;
    for &v in logits {
        if v.is_finite() {
            let p = f64::from((v - max_v).exp()) / sum_exp;
            if p > 1e-12 {
                entropy -= p * p.ln();
            }
        }
    }
    let max_ent = (finite_count as f64).ln().max(1e-9);
    let norm_ent = (entropy / max_ent).clamp(0.0, 1.0) as f32;
    (top1, norm_ent)
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_owned()
}

/// Validate every `<tool_call>...</tool_call>` and `<|tool_call|>...</tool_call>` (or
/// `<|tool_call|>...</|tool_call|>`) block in `assistant_text` through
/// `daehan_gate::parse_safe_exec_request` and monotonic `TaintTag` rules.
///
/// Returns `(validated_tool_calls, blocked_tool_calls)`. Every unrecognized, shell, Bidi/control,
/// unclosed, or tainted mutating tool call is rejected fail-closed into `blocked_tool_calls`.
#[must_use]
pub fn validate_tool_calls_in_text(
    assistant_text: &str,
    tainted: bool,
) -> (Vec<String>, Vec<String>) {
    let taint_tag = if tainted {
        TaintTag::Tainted
    } else {
        TaintTag::Clean
    };
    let mut validated = Vec::new();
    let mut blocked = Vec::new();

    for raw_call in extract_tool_calls(assistant_text) {
        let lower = raw_call.to_ascii_lowercase();
        let requests_mutate = lower.starts_with("mutate")
            || lower.contains("write")
            || lower.contains("delete")
            || lower.contains("rm ");
        match parse_safe_exec_request(raw_call) {
            Ok(spec) => {
                let packet = ActionPacket::ExecDirectSpec { spec };
                let tier = packet.tier();
                let taint_blocked = taint_tag.is_tainted()
                    && (requests_mutate
                        || matches!(
                            tier,
                            ActionTier::Tier2SystemMutate | ActionTier::Tier3ExternalSensitive
                        ));
                if taint_blocked {
                    blocked.push(raw_call.to_owned());
                } else {
                    validated.push(raw_call.to_owned());
                }
            }
            Err(_) => {
                blocked.push(raw_call.to_owned());
            }
        }
    }

    if has_unclosed_tool_call(assistant_text) {
        blocked.push("unclosed tool_call tag rejected".to_owned());
    }

    (validated, blocked)
}

fn clamp_vram_headroom_pct(pct: f64) -> f64 {
    if !pct.is_finite() || pct < MIN_VRAM_HEADROOM_PCT {
        MIN_VRAM_HEADROOM_PCT
    } else if pct > MAX_VRAM_HEADROOM_PCT {
        MAX_VRAM_HEADROOM_PCT
    } else {
        pct
    }
}

impl HeterogeneousInferenceEngine {
    /// Load `tokenizer.json`, `model.daehan-hot` (`DHHOT002`, streamed in `<= 16 MiB` chunks with
    /// Host-Tail `BF16` `TokenEmbed` excluded from GPU VRAM), and `model.daehan-slab` (`DHSLAB02`,
    /// single-path kernel-reclaimable file-backed `ReadOnlyFileMmap` with `0` anonymous full-file
    /// copy) using the default `12.0%` free-VRAM headroom (`<= 88%` active VRAM, `F32 slot_b`).
    pub fn load(model_dir: &Path, prefer_sim: bool, max_seq_len: usize) -> Result<Self, String> {
        Self::load_with_headroom(model_dir, prefer_sim, max_seq_len, DEFAULT_VRAM_HEADROOM_PCT)
    }

    /// Load model artifacts with a custom runtime `--vram-headroom-pct` floor (clamped `>= 12.0%`).
    pub fn load_with_headroom(
        model_dir: &Path,
        prefer_sim: bool,
        max_seq_len: usize,
        vram_headroom_pct: f64,
    ) -> Result<Self, String> {
        if max_seq_len == 0 {
            return Err("max_seq_len must be >= 1".to_owned());
        }
        let vram_headroom_pct = clamp_vram_headroom_pct(vram_headroom_pct);

        let tok_path = model_dir.join("tokenizer.json");
        let tok_json = fs::read_to_string(&tok_path)
            .map_err(|e| format!("failed to read '{}': {e}", tok_path.display()))?;
        let tokenizer = TokenizerCodec::from_tokenizer_json(&tok_json)
            .map_err(|e| format!("failed to parse '{}': {e}", tok_path.display()))?;

        // Read ONLY the 64 B `DHHOT002` header to configure `CortexPipelineConfig`; the payload is
        // streamed directly to GPU VRAM in `<= 16 MiB` chunks inside `HotGpuModelRuntime::load_from_file`.
        let hot_path = model_dir.join("model.daehan-hot");
        let hdr = {
            let mut f = File::open(&hot_path)
                .map_err(|e| format!("failed to open '{}': {e}", hot_path.display()))?;
            let mut hdr_buf = [0u8; HOT_WEIGHTS_HEADER_SIZE];
            f.read_exact(&mut hdr_buf)
                .map_err(|e| format!("failed to read DHHOT002 header '{}': {e}", hot_path.display()))?;
            let hdr = HotWeightsHeader::from_le_bytes(&hdr_buf);
            if hdr.magic != DAEHAN_HOT_MAGIC
                || (hdr.abi_version != DAEHAN_HOT_ABI_VERSION
                    && hdr.abi_version != DAEHAN_HOT_ABI_VERSION_V3)
            {
                return Err(format!(
                    "invalid DHHOT002 header magic/abi in '{}'",
                    hot_path.display()
                ));
            }
            if !hdr.verify_crc32c() {
                return Err(format!(
                    "corrupted DHHOT002 header CRC32C in '{}'",
                    hot_path.display()
                ));
            }
            if hdr.num_layers == 0 || hdr.hidden_dim == 0 || hdr.intermediate_dim == 0 {
                return Err(format!(
                    "invalid zero topology in DHHOT002 header '{}'",
                    hot_path.display()
                ));
            }
            hdr
        };

        let num_layers = hdr.num_layers as usize;
        let h_dim = hdr.hidden_dim as usize;
        let i_dim = hdr.intermediate_dim as usize;
        let experts_per_layer = hdr.experts_per_layer as usize;
        let vocab_size = hdr.vocab_size as usize;

        // Size per-layer Pinned-DMA transfer to `hidden_dim * 4 B` (aligned up to 64 B, clamped to
        // `64..=262_144 B`) so `f32` cold-expert vectors fit directly in 1 Pinned-DMA per layer.
        let raw_act_bytes = h_dim
            .checked_mul(4)
            .ok_or_else(|| "hidden_dim * 4 overflow".to_owned())?;
        let aligned_act_bytes = raw_act_bytes
            .div_ceil(MIN_LAYER_ACTIVATION_DMA_BYTES)
            .saturating_mul(MIN_LAYER_ACTIVATION_DMA_BYTES)
            .clamp(MIN_LAYER_ACTIVATION_DMA_BYTES, MAX_LAYER_ACTIVATION_DMA_BYTES);

        let cfg = CortexPipelineConfig::new(num_layers, aligned_act_bytes)
            .map_err(|e| format!("invalid CortexPipelineConfig: {e}"))?;
        let mut cortex = open_hot_cortex_with_config(prefer_sim, cfg)
            .map_err(|e| format!("failed to open HotCortexPort: {e}"))?;
        let _ = cortex
            .wake_p0_if_needed()
            .map_err(|e| format!("initial P0 wake failed: {e}"))?;

        let i8_hot_store: Option<Arc<ColdI8ExpertMmapStore>> =
            if cortex.backend_kind() == CortexBackendKind::CudaDriver {
                ColdI8ExpertMmapStore::open(&hot_path)
                    .map_err(|e| format!("ColdI8ExpertMmapStore::open failed: {e}"))?
                    .map(Arc::new)
            } else {
                None
            };

        // Clause 13 single-path kernel-reclaimable file-backed `DHSLAB02` (`MAP_SHARED` +
        // `MADV_HUGEPAGE`, `0` anonymous full-file RAM copy; keeps up to `MemAvailable - 6 GiB`
        // hot in page cache when `!prefer_sim`). Opened BEFORE `HotGpuModelRuntime` so we can
        // verify slab coverage and apply v3.7 load-time VRAM diet (`Fp16 slot_b` +
        // `static_hot_zero`) BEFORE elastic VQ cache sizing (`plan_elastic_chunks_dynamic`).
        let slab_path = model_dir.join("model.daehan-slab");
        let warm_slab_budget_bytes: usize = if prefer_sim {
            0
        } else {
            let (_tot_mib, avail_mib) = read_host_meminfo_mib();
            let keep_mib = (avail_mib - 6144.0).max(0.0) as u64;
            usize::try_from(keep_mib.saturating_mul(1024 * 1024)).unwrap_or(0)
        };
        let slab_gen = LoadedSuperSlabGeneration::from_file_with_warm_budget(
            &slab_path,
            warm_slab_budget_bytes,
        )
        .map_err(|e| format!("invalid DHSLAB02 image '{}': {e}", slab_path.display()))?;
        let slab_hdr = slab_gen.header();
        let slab_topo = slab_gen.topology();
        if slab_gen.layers().len() != num_layers
            || slab_hdr.layer_count != u32::from(hdr.num_layers)
            || slab_hdr.experts_per_layer != u32::from(hdr.experts_per_layer)
            || slab_topo.hidden_dim != hdr.hidden_dim
            || slab_topo.intermediate_dim != hdr.intermediate_dim
        {
            return Err(format!(
                "topology mismatch between model.daehan-hot (layers={}, experts={}, H={}, I={}) and model.daehan-slab (layers={}, desc_layers={}, experts={}, H={}, I={})",
                hdr.num_layers,
                hdr.experts_per_layer,
                hdr.hidden_dim,
                hdr.intermediate_dim,
                slab_hdr.layer_count,
                slab_gen.layers().len(),
                slab_hdr.experts_per_layer,
                slab_topo.hidden_dim,
                slab_topo.intermediate_dim,
            ));
        }

        let slot_b_mode = if vram_headroom_pct >= 50.0 {
            DeltaNetSlotBStorageMode::Fp16
        } else {
            DeltaNetSlotBStorageMode::F32
        };
        let slab_covers_l0_e0 = slab_gen.layer_expert_slice(0, 0).is_some();
        let static_hot_zero =
            vram_headroom_pct >= 50.0 && i8_hot_store.is_none() && slab_covers_l0_e0;

        let mut gpu = if i8_hot_store.is_some() {
            HotGpuModelRuntime::load_from_file_elastic_spine_with_options(
                &mut *cortex,
                &hot_path,
                max_seq_len,
                false,
                slot_b_mode,
            )
            .map_err(|e| {
                format!(
                    "HotGpuModelRuntime::load_from_file_elastic_spine_with_options failed: {e}"
                )
            })?
        } else {
            HotGpuModelRuntime::load_from_file_with_options(
                &mut *cortex,
                &hot_path,
                max_seq_len,
                static_hot_zero,
                slot_b_mode,
            )
            .map_err(|e| format!("HotGpuModelRuntime::load_from_file_with_options failed: {e}"))?
        };

        // Validate optional `model.daehan-vis` (`DHVIS001`) 64 B header at boot but defer
        // `436 MiB` GPU upload lazily until the first multimodal image turn so text-only
        // inference reclaims `+7` `64 MiB` elastic VQ cache chunks (`+196` global slots) while
        // preserving the `>= 12%` free-VRAM safety floor.
        let vis_path = model_dir.join("model.daehan-vis");
        let (vision_path, vision_file_bytes) = if vis_path.is_file() {
            let mut vf = File::open(&vis_path)
                .map_err(|e| format!("failed to open '{}': {e}", vis_path.display()))?;
            let vlen = vf
                .metadata()
                .map_err(|e| format!("failed to stat '{}': {e}", vis_path.display()))?
                .len();
            let mut vbuf = [0u8; VISION_WEIGHTS_HEADER_SIZE];
            vf.read_exact(&mut vbuf)
                .map_err(|e| format!("failed to read DHVIS001 header '{}': {e}", vis_path.display()))?;
            let vhdr = VisionWeightsHeader::from_le_bytes(&vbuf);
            if vhdr.magic != DAEHAN_VIS_MAGIC
                || vhdr.abi_version != DAEHAN_VIS_ABI_VERSION
                || !vhdr.verify_crc32c()
            {
                return Err(format!("invalid DHVIS001 header in '{}'", vis_path.display()));
            }
            if vhdr.out_hidden_size != hdr.hidden_dim {
                return Err(format!(
                    "vision out_hidden_size ({}) != text hidden_dim ({})",
                    vhdr.out_hidden_size, hdr.hidden_dim
                ));
            }
            (Some(vis_path), vlen)
        } else {
            (None, 0)
        };
        let vision: Option<VisionGpuModelRuntime> = None;

        let slab_q4_quant = slab_gen.detected_q4_quant_kind();
        let slab_store = Arc::new(EpochSlabStore::new(slab_gen, 16));
        let cold_pool = Arc::new(
            ColdExpertWorkerPool::with_i8_hot_store(
                Arc::clone(&slab_store),
                i8_hot_store.clone(),
                h_dim,
                i_dim,
                0,
            )
            .map_err(|e| format!("ColdExpertWorkerPool::with_i8_hot_store failed: {e}"))?,
        );

        // Load optional orthogonal `DHSLEEP1` `Gen A/B` companion bank (`model.daehan-sleep`),
        // strictly enforcing `model_num_layers`, `hidden_dim`, and `target_layer_idx + 1 == num_layers`.
        let sleep_path = model_dir.join(DEFAULT_SLEEP_BANK_FILENAME);
        let (sleep_store, sleep_init_rank) = if sleep_path.is_file() {
            let loaded_sleep = SleepBankAbFile::open_or_recover(
                &sleep_path,
                Some(u32::from(hdr.num_layers)),
                Some(hdr.hidden_dim),
            )
            .map_err(|e| format!("invalid DHSLEEP1 bank '{}': {e}", sleep_path.display()))?;
            let r = loaded_sleep.header().rank as usize;
            (EpochSleepBankStore::with_generation(Arc::new(loaded_sleep)), r)
        } else {
            (EpochSleepBankStore::empty(), DEFAULT_SLEEP_MICRO_RANK as usize)
        };
        let sleep_scratch_len = sleep_init_rank.max(DEFAULT_SLEEP_MICRO_RANK as usize);

        let lut_disp = Vq165LutDispatcher::new();
        let queues = LyapunovDeficitQueues::default();
        let lookahead_policy = AdaptiveLookaheadPolicy::default();
        let sensory_ring = VolatileSensoryRing::new(4096);
        let staging_ring = CoalescingWriteStagingRing::new()
            .map_err(|e| format!("failed to initialize CoalescingWriteStagingRing: {e:?}"))?;

        let valid_vocab_mask: Vec<bool> = (0..vocab_size)
            .map(|id| tokenizer.id_to_token(id as u32).is_some())
            .collect();
        if !valid_vocab_mask.iter().any(|&ok| ok) {
            return Err("tokenizer has no valid token IDs within model vocab_size".to_owned());
        }
        gpu.reset_state(&mut *cortex)
            .map_err(|e| format!("HotGpuModelRuntime::reset_state failed: {e}"))?;
        gpu.upload_valid_vocab_mask(&mut *cortex, &valid_vocab_mask)
            .map_err(|e| format!("HotGpuModelRuntime::upload_valid_vocab_mask failed: {e}"))?;

        // Build a language-neutral `16K` (`ShortlistCap::Cap16K`) universal shortlist via
        // `daehan_core::shortlist` (`0` script-specific literals, tokenizer-derived control +
        // frequency ranks + session `W-TinyLFU` ring) for BOTH `1L MTP` and main-trunk `lm_head`.
        let session_shortlist_ring = SessionShortlistRing::for_cap(ShortlistCap::Cap16K);
        {
            let universal = build_universal_shortlist_for_tokenizer(
                &tokenizer,
                vocab_size,
                ShortlistCap::Cap16K,
                Some(&session_shortlist_ring),
            );
            if !universal.token_ids.is_empty() {
                gpu.upload_shortlist_ids(&mut *cortex, &universal.token_ids)
                    .map_err(|e| format!("HotGpuModelRuntime::upload_shortlist_ids failed: {e}"))?;
            }
        }

        // Clause 8 / v3.4: Compute expert cache slot layout (`Q4FF`: `40` `IQ4_XS` / `37` `Q4_K`
        // slots per `64 MiB` chunk; legacy `VQ165`: `28` slots/chunk) and load optional Qwen4
        // `1L MTP` BEFORE sizing trunk's elastic GPU cache so MTP always receives its `1` elastic
        // `64 MiB` chunk and trunk enforces `F_t >= max(0.12 * V_total, 768 MiB)` with `0` OOM.
        let expert_slice_bytes = if let Some(q4_q) = slab_q4_quant {
            let q4_layout =
                ColdExpertQ4FfnHeader::canonical_layout(h_dim as u32, i_dim as u32, q4_q)
                    .map_err(|e| format!("ColdExpertQ4FfnHeader::canonical_layout failed: {e}"))?;
            q4_layout.total_payload_bytes as usize
        } else {
            let vq_layout =
                ColdExpertVqFfnHeader::canonical_layout(h_dim as u32, i_dim as u32).map_err(|e| {
                    format!("ColdExpertVqFfnHeader::canonical_layout failed: {e}")
                })?;
            vq_layout.total_payload_bytes as usize
        };
        let i8_packed_bytes = if i8_hot_store.is_some() {
            ColdI8ExpertMmapStore::packed_slot_bytes(h_dim, i_dim)
        } else {
            0
        };
        let slot_stride = expert_slice_bytes.div_ceil(64).saturating_mul(64);
        let chunk_bytes = match cortex.backend_kind() {
            CortexBackendKind::CudaDriver => DEFAULT_VQ_CACHE_CHUNK_BYTES,
            CortexBackendKind::SimFallback => slot_stride
                .saturating_mul(2)
                .min(16 * 1024 * 1024)
                .max(slot_stride),
        };
        let slots_per_chunk = (chunk_bytes / slot_stride.max(1)).max(1);
        let vq_plan_bytes_per_expert = match cortex.backend_kind() {
            CortexBackendKind::CudaDriver => slot_stride,
            CortexBackendKind::SimFallback => (CHUNK_BYTES / slots_per_chunk).max(slot_stride),
        };
        let static_hot_per_layer = (0..num_layers)
            .map(|l| gpu.hot_experts_in_layer(l))
            .min()
            .unwrap_or(0);
        let max_non_hot_experts: usize = (0..num_layers)
            .map(|l| experts_per_layer.saturating_sub(gpu.hot_experts_in_layer(l)))
            .sum();
        let vq_max_chunks_cap = max_non_hot_experts.div_ceil(slots_per_chunk);

        let vram_total_mib = cortex.device_caps().total_vram_bytes as f64 / (1024.0 * 1024.0);
        let vram_floor_mib = compute_free_vram_floor_mib_pct(vram_total_mib, vram_headroom_pct);

        // Load optional Qwen4 `1L MTP` (`model.daehan-mtp-hot` + file-backed `model.daehan-mtp-slab`)
        // before sizing trunk elastic cache & `DHPLE001` RAM cache so MTP VRAM is accounted cleanly.
        let mtp_hot_path = model_dir.join(DEFAULT_MTP_HOT_FILENAME);
        let mtp_slab_path = model_dir.join(DEFAULT_MTP_SLAB_FILENAME);
        let (mtp_gpu, mtp_slab_store, mtp_cold_pool, mtp_slab_q4_quant, mtp_total_cold_experts) =
            if gpu.is_hc4() && mtp_hot_path.is_file() && mtp_slab_path.is_file() {
                match HotGpuModelRuntime::load_mtp_from_file(
                    &mut *cortex,
                    &mtp_hot_path,
                    max_seq_len,
                ) {
                    Ok(mut m_gpu) => {
                        let m_warm_budget: usize = if prefer_sim { 0 } else { 1024 * 1024 * 1024 };
                        let m_gen = LoadedSuperSlabGeneration::from_file_with_warm_budget(
                            &mtp_slab_path,
                            m_warm_budget,
                        )
                        .map_err(|e| format!("invalid MTP DHSLAB02: {e}"))?;
                        let m_cold_count = m_gen
                            .layers()
                            .first()
                            .map_or(0, |l| l.cold_expert_count as usize);
                        let m_q4_quant = m_gen.detected_q4_quant_kind();
                        let m_store = Arc::new(EpochSlabStore::new(m_gen, 8));
                        let m_pool = Arc::new(
                            ColdExpertWorkerPool::with_i8_hot_store(
                                Arc::clone(&m_store),
                                None,
                                h_dim,
                                i_dim,
                                0,
                            )
                            .map_err(|e| format!("MTP ColdExpertWorkerPool failed: {e}"))?,
                        );
                        // Give `1L MTP` strictly `1` elastic `64 MiB` chunk when MTP has cold
                        // experts and VRAM headroom allows so trunk retains all `107` elastic
                        // chunks (`2,996` global VQ slots) with maximum trunk GPU hit rate.
                        let free_after_mtp_mib =
                            cortex.query_free_vram_bytes() as f64 / (1024.0 * 1024.0);
                        if m_cold_count > 0 && free_after_mtp_mib > vram_floor_mib + 128.0 {
                            if let Some(mq) = m_q4_quant {
                                let _ = m_gpu.init_elastic_q4_expert_cache(
                                    &mut *cortex,
                                    mq,
                                    chunk_bytes,
                                    1,
                                );
                            } else {
                                let _ = m_gpu.init_elastic_mixed_expert_cache(
                                    &mut *cortex,
                                    expert_slice_bytes,
                                    0,
                                    chunk_bytes,
                                    1,
                                );
                            }
                        }
                        (Some(m_gpu), Some(m_store), Some(m_pool), m_q4_quant, m_cold_count)
                    }
                    Err(_) => (None, None, None, None, 0),
                }
            } else {
                (None, None, None, None, 0)
            };

        let vram_free_mib = cortex.query_free_vram_bytes() as f64 / (1024.0 * 1024.0);
        let (init_chunks, _) = plan_elastic_chunks_dynamic(
            vram_total_mib,
            vram_free_mib,
            vram_headroom_pct,
            0,
            vq_max_chunks_cap,
            num_layers,
            experts_per_layer,
            static_hot_per_layer,
            vq_plan_bytes_per_expert,
        );
        let init_chunks = init_chunks.min(vq_max_chunks_cap);

        let global_slots = if let Some(q4_q) = slab_q4_quant {
            gpu.init_elastic_q4_expert_cache(&mut *cortex, q4_q, chunk_bytes, init_chunks)
                .map_err(|e| {
                    format!("HotGpuModelRuntime::init_elastic_q4_expert_cache failed: {e}")
                })?
        } else {
            gpu.init_elastic_mixed_expert_cache(
                &mut *cortex,
                expert_slice_bytes,
                i8_packed_bytes,
                chunk_bytes,
                init_chunks,
            )
            .map_err(|e| {
                format!("HotGpuModelRuntime::init_elastic_mixed_expert_cache failed: {e}")
            })?
        };

        let mut wtinylfu = GlobalWTinyLfuTracker::new(num_layers, experts_per_layer);
        // For models with fixed hot experts (e.g., Qwen3.6 `hot=16`), round-robin boot-fill
        // seeds balanced cache slots. For `hot == 0` universal models (e.g., Qwen4), leave all
        // cache slots empty at boot so prefill & early decode fill 100% of slots with genuine hot
        // experts via `W-TinyLFU` (`has_any_empty == true`) without arbitrary `0..79` pollution!
        if global_slots > 0 && i8_hot_store.is_none() && gpu.hot_experts_in_layer(0) > 0 {
            let reader = slab_store
                .acquire_reader()
                .map_err(|e| format!("slab_store.acquire_reader for expert cache init failed: {e}"))?;
            if let Some(gen) = reader.generation() {
                let mut populated = 0usize;
                'boot_fill: for eid in 0..experts_per_layer {
                    let eid_u32 = eid as u32;
                    for l in 0..num_layers {
                        if populated >= global_slots {
                            break 'boot_fill;
                        }
                        if gpu.has_hot_expert(l, eid_u32) {
                            continue;
                        }
                        if let Some((_sub, cold_slice)) = gen.layer_expert_slice(l, eid_u32) {
                            let uploaded = if is_cold_expert_q4_ffn_slice(cold_slice) {
                                gpu.evict_or_upload_q4_expert_global(
                                    &mut *cortex,
                                    l,
                                    eid_u32,
                                    cold_slice,
                                    1,
                                    None,
                                )
                                .map_err(|e| {
                                    format!(
                                        "initial evict_or_upload_q4_expert_global(l={l}, e={eid_u32}) failed: {e}"
                                    )
                                })?
                            } else {
                                gpu.evict_or_upload_vq_expert_global(
                                    &mut *cortex,
                                    l,
                                    eid_u32,
                                    cold_slice,
                                    1,
                                    None,
                                )
                                .map_err(|e| {
                                    format!(
                                        "initial evict_or_upload_vq_expert_global(l={l}, e={eid_u32}) failed: {e}"
                                    )
                                })?
                            };
                            if uploaded {
                                wtinylfu.mark_boot_resident(l, eid);
                                populated += 1;
                            }
                        }
                    }
                }
            }
        }
        let post_init_free_mib = cortex.query_free_vram_bytes() as f64 / (1024.0 * 1024.0);
        let vram_pressure = post_init_free_mib < vram_floor_mib;

        // Load optional Qwen4 `DHPLE001` (`model.daehan-ple`) via `O_DIRECT` + strictly bounded
        // `<= min(2 GiB, 25% free RAM)` W-TinyLFU cache (`0` kernel page-cache bloat on 31 GiB RAM).
        // Because `DHSLAB02` is now kernel-reclaimable file-backed (`MAP_SHARED`), `fixed_rss_mib`
        // reflects only anonymous runtime overhead (`1024 MiB`), so `ram_total - fixed_rss - used_other == ram_avail`.
        let ple_path = model_dir.join(DEFAULT_PLE_FILENAME);
        let (ple_worker, ple_eos_id) = if gpu.ple_layer_idx().is_some() && ple_path.is_file() {
            let (ram_total_mib, ram_avail_mib) = read_host_meminfo_mib();
            let fixed_rss_mib = 1024.0;
            let used_other_mib = (ram_total_mib - ram_avail_mib - fixed_rss_mib).max(0.0);
            let store = PleDirectStore::open_read_only(
                &ple_path,
                cfg!(target_os = "linux"),
                ram_total_mib,
                fixed_rss_mib,
                used_other_mib,
                None,
            )
            .map_err(|e| format!("PleDirectStore::open_read_only('{}') failed: {e}", ple_path.display()))?;
            let eos = store.header().eos_token_id;
            let worker = PleOverlapWorker::spawn(store)?;
            (Some(worker), eos)
        } else {
            (None, tokenizer.endoftext_id().unwrap_or(248_044))
        };

        let mtp_available = mtp_gpu.is_some();
        let hybrid_gate = HybridSamMtpGate::new(mtp_available, MTP_1L_SHORTLIST_16K_DRAFT_MS);

        let turn_trace_len = MAX_TURN_ANCHOR_TRACE
            .checked_mul(h_dim)
            .ok_or_else(|| "MAX_TURN_ANCHOR_TRACE * hidden_dim overflow".to_owned())?;
        let promo_cap = num_layers.saturating_mul(8 * MAX_BATCH_M).max(16);
        let gpu_sampler = GpuParallelSampler::init(&mut *cortex, vocab_size).ok();
        let compact_sampler_provider: Option<Box<dyn CompactGpuSamplerProvider>> = gpu_sampler
            .as_ref()
            .map(|_| Box::new(BuiltinDeviceGpuSamplerStats16Provider) as Box<dyn CompactGpuSamplerProvider>);

        let route_predictor = RoutePredictor::new(
            num_layers.max(1),
            experts_per_layer.max(1),
            Wmp1Weights::default(),
        )?;
        let (usage_stats, usage_stats_path) = if experts_per_layer > 0 {
            let mut sample_buf = Vec::new();
            if let Ok(reader) = slab_store.acquire_reader() {
                if let Some(gen) = reader.generation() {
                    'find_sample: for l in 0..num_layers {
                        for eid in 0..experts_per_layer {
                            if let Some((_sub, slice)) = gen.layer_expert_slice(l, eid as u32) {
                                let take = slice.len().min(4096);
                                sample_buf.extend_from_slice(&slice[..take]);
                                break 'find_sample;
                            }
                        }
                    }
                }
            }
            if sample_buf.is_empty() {
                sample_buf.extend_from_slice(&hdr.num_layers.to_le_bytes());
                sample_buf.extend_from_slice(&hdr.hidden_dim.to_le_bytes());
                sample_buf.extend_from_slice(&hdr.intermediate_dim.to_le_bytes());
                sample_buf.extend_from_slice(&hdr.experts_per_layer.to_le_bytes());
            }
            let layout_tag = match slab_q4_quant {
                Some(WeightQuantKind::Iq4Xs) => 1u8,
                Some(WeightQuantKind::Q4K) => 2u8,
                _ => 0u8,
            };
            let identity = CheckpointIdentity::from_sample_bytes(
                num_layers as u32,
                experts_per_layer as u32,
                h_dim as u32,
                i_dim as u32,
                layout_tag,
                &sample_buf,
            );
            let usage_path = model_dir.join(".dh_usage");
            let stats = fs::read(&usage_path)
                .ok()
                .and_then(|bytes| UsageStats::from_dh_usage_bytes(&bytes, &identity).ok())
                .or_else(|| UsageStats::new(identity).ok());
            if let Some(ref st) = stats {
                if st.token_step() > 0 && global_slots > 0 {
                    let order = st.place_by_conv();
                    for &gid in order.iter().take(global_slots.min(512)) {
                        let e = st.entries()[gid];
                        if e.total_hits > 0 {
                            let l = gid / experts_per_layer;
                            let eid = gid % experts_per_layer;
                            let _ = wtinylfu.record_route(l, eid, global_slots);
                        }
                    }
                }
            }
            (stats, Some(usage_path))
        } else {
            (None, None)
        };

        let virtual_moe_enabled = {
            let sidecar_path = model_dir.join(daehan_slab::MODEL_ARCH_SIDECAR_FILENAME);
            fs::read_to_string(&sidecar_path)
                .ok()
                .and_then(|json| daehan_slab::ModelArchSidecar::from_json(&json).ok())
                .is_some_and(|s| s.virtual_moe_enabled)
        };

        let max_seq_cap = gpu.max_seq_len();
        let mut engine = Self {
            tokenizer,
            cortex,
            gpu,
            vision,
            vision_path,
            vision_file_bytes,
            slab_store,
            i8_hot_store,
            cold_pool,
            sleep_store,
            lut_disp,
            queues,
            lookahead_policy,
            sensory_ring,
            staging_ring,
            vq_max_chunks_cap,
            vram_headroom_pct,
            vq_slot_bytes: slot_stride,
            vq_plan_bytes_per_expert,
            was_idle_reclaimed: false,
            ple_needs_wake_expand: false,
            radix_cache: HybridRadixManager::new(DEFAULT_MAX_RAM_CHECKPOINTS),
            conversation_park: HybridConversationPark::with_defaults(),
            last_main_turn_checkpoint: None,
            radix_spill_store: None,
            radix_tbw_guard: DailyTbwBudgetGuard::default(),
            last_prefix_match_tier: None,
            cached_vision_embed: None,
            cached_multimodal_prefix: None,
            simulated_external_vram_bytes: 0,
            last_vram_free_mib: post_init_free_mib,
            last_vram_floor_mib: vram_floor_mib,
            vram_pressure,
            turn_vram_shrink_chunks: 0,
            turn_vram_grow_chunks: 0,
            wtinylfu,
            token_step_idx: 0,
            sam: CausalSuffixAutomatonDrafter::new(),
            ridge_gate: CausalOnlineRidgeGate::default(),
            online_spec_gate: OnlineCostRatioSpecGate::with_max_batch_m(
                if slab_q4_quant.is_some() { MAX_BATCH_M } else { 4 },
            ),
            slab_miss_gate: SpeculativeMissGate::new(),
            confidence_spec_gate: ConfidenceSpecGate::new(),
            prompt_lookup_ring: PromptLookupRing::new(),
            gpu_sampler,
            pending_extended_sampling: None,
            last_turn_timings: TurnTimingsReport::default(),
            last_kv_free_pct: 100.0,
            speculative_enabled: true,
            turn_spec_steps_m1: 0,
            turn_spec_steps_m2: 0,
            turn_spec_steps_m4: 0,
            turn_spec_steps_m8: 0,
            turn_spec_steps_m12: 0,
            turn_spec_proposed_drafts: 0,
            turn_spec_accepted_drafts: 0,
            spec_accept_ema: DEFAULT_INITIAL_SPEC_ACCEPT_EMA,
            turn_full_logits_dtoh_copies: 0,
            turn_compact_sampler_hits: 0,
            last_layer_cold_experts: (0..num_layers)
                .map(|_| Vec::with_capacity(MAX_ROUTER_TOP_K))
                .collect(),
            route_predictor,
            wmp_pred_scratch: Vec::with_capacity(MAX_ROUTER_TOP_K),
            wmp_prefetch_scratch: Vec::with_capacity(MAX_ROUTER_TOP_K * 2),
            usage_stats,
            usage_stats_path,
            active_conv_id: 1,
            state_dirty: false,
            handoff_tainted: false,
            last_turn_tainted: false,
            has_image_prefix: false,
            imported_handoff_tokens: None,
            committed_kv_tokens: Vec::with_capacity(max_seq_cap),
            last_committed_src_m: 0,
            thinking_budget: ThinkingBudgetScheduler::default(),
            uncertainty_top_k: UncertaintyTopKController::for_base_top_k(hdr.active_top_k as usize),
            compact_sampler_provider,
            profiling_enabled: false,
            turn_phase_timings: TurnPhaseTimings::default(),
            pos: 0,
            mrope_next_pos: 0,
            turn_counter: 0,
            last_cold_simd_backend: None,
            last_pipeline_ms: 0.0,
            turn_hot_expert_evals: 0,
            turn_cold_expert_evals: 0,
            total_hot_expert_evals: 0,
            total_cold_expert_evals: 0,
            h_gpu_ema: 0.75,
            turn_sleep_micro_expert_hits: 0,
            total_sleep_micro_expert_hits: 0,
            last_routing_dispersion: 0.0,
            hidden_batch: core::array::from_fn(|_| vec![0.0f32; h_dim]),
            post_norm_batch: core::array::from_fn(|_| vec![0.0f32; h_dim]),
            last_step_final_post_norms: core::array::from_fn(|_| vec![0.0f32; h_dim]),
            last_final_post_norm: vec![0.0f32; h_dim],
            turn_post_norm_trace: vec![0.0f32; turn_trace_len],
            turn_post_norm_count: 0,
            sleep_scratch_inter: vec![0.0f32; sleep_scratch_len],
            sleep_delta: vec![0.0f32; h_dim],
            cold_q24_batch: core::array::from_fn(|_| vec![0i64; h_dim]),
            act_i8_batch: core::array::from_fn(|_| vec![0i8; h_dim]),
            act_scales_batch: [0.0f32; MAX_BATCH_M],
            topk_ids_batch: [[0u32; MAX_ROUTER_TOP_K]; MAX_BATCH_M],
            topk_weights_batch: [[0.0f32; MAX_ROUTER_TOP_K]; MAX_BATCH_M],
            dispersions_batch: [0.0f32; MAX_BATCH_M],
            gpu_experts_batch: core::array::from_fn(|_| Vec::with_capacity(MAX_ROUTER_TOP_K)),
            cold_experts_batch: core::array::from_fn(|_| Vec::with_capacity(MAX_ROUTER_TOP_K)),
            logits: vec![0.0f32; vocab_size],
            masked_logits: vec![f32::NEG_INFINITY; vocab_size],
            valid_vocab_mask,
            promo_candidates: Vec::with_capacity(promo_cap),
            i8_promo_scratch: vec![0u8; i8_packed_bytes],
            ple_worker,
            ple_eos_id,
            ple_prev_tok1: ple_eos_id,
            ple_prev_tok2: ple_eos_id,
            ple_seg_pos: 0,
            ple_batch_tokens: [ple_eos_id; MAX_BATCH_M],
            ple_emb_batch: [[0.0f32; PLE_TOTAL_HEADS * PLE_HEAD_DIM]; MAX_BATCH_M],
            ple_hits: 0,
            ple_misses: 0,
            mtp_gpu,
            _mtp_slab_store: mtp_slab_store,
            mtp_cold_pool,
            mtp_enabled: mtp_available,
            mtp_batched_kv_prefill_enabled: true,
            mtp_total_cold_experts,
            mtp_pos: 0,
            mtp_kv_only_batches: 0,
            mtp_full_router_batches: 0,
            hybrid_gate,
            turn_mtp_draft_steps: 0,
            turn_mtp_proposed_drafts: 0,
            turn_mtp_accepted_drafts: 0,
            mtp_hidden_scratch: vec![0.0f32; h_dim],
            mtp_hidden_batch_scratch: core::array::from_fn(|_| vec![0.0f32; h_dim]),
            mtp_post_norm_scratch: vec![0.0f32; h_dim],
            mtp_cold_q24_scratch: vec![0i64; h_dim],
            mtp_act_i8_scratch: vec![0i8; h_dim],
            slab_q4_quant,
            mtp_slab_q4_quant,
            hot_path,
            virtual_moe_enabled,
            lm_head_lora: None,
            final_norm_mirror: None,
            final_h_norm_scratch: Vec::new(),
            hc_streams_scratch: Vec::new(),
            hc_norm_scratch: Vec::new(),
            hc_u_scratch: Vec::new(),
            hc_g_scratch: Vec::new(),
            hc_q_i8_scratch: Vec::new(),
            batch_logits: Vec::new(),
            session_shortlist_ring,
        };
        if let Ok(val) = std::env::var("DAEHAN_MTP_BATCHED_KV_PREFILL") {
            let trimmed = val.trim();
            if trimmed == "0" || trimmed.eq_ignore_ascii_case("false") {
                engine.set_mtp_batched_kv_prefill_enabled(false);
            }
        }
        let mut park_cfg = ParkConfig::default();
        if let Ok(v) = std::env::var("DAEHAN_PARK_MIN_TOKENS") {
            if let Ok(n) = v.trim().parse::<usize>() {
                park_cfg.min_tokens = n.max(1);
            }
        }
        if let Ok(v) = std::env::var("DAEHAN_PARK_MAX_SHORT_GEN") {
            if let Ok(n) = v.trim().parse::<usize>() {
                park_cfg.max_short_gen = n.max(1);
            }
        }
        engine.set_park_config(park_cfg);
        if let Some(dir) = std::env::var_os("DAEHAN_RADIX_CACHE_DIR") {
            let path = PathBuf::from(dir);
            if !path.as_os_str().is_empty() && engine.enable_radix_spillover_dir(path.clone()).is_ok() {
                let _ = engine.load_pinned_root_from_dir(&path);
            }
        }
        Ok(engine)
    }

    /// Total live GPU device bytes allocated by this engine (`0` after [`Self::release_gpu_resources`]).
    #[must_use]
    pub fn allocated_device_bytes(&self) -> u64 {
        self.cortex.allocated_device_bytes()
    }

    /// Returns `true` when loaded from a Virtual-MoE `model_arch.json` sidecar (unweighted `1.0` sum).
    #[must_use]
    pub const fn is_virtual_moe_enabled(&self) -> bool {
        self.virtual_moe_enabled
    }

    /// Current KV sequence position (forwarded tokens in the active turn).
    #[must_use]
    pub const fn seq_pos(&self) -> usize {
        self.pos
    }

    /// Current `1L MTP` KV sequence position (invariant: `mtp_pos + 1 == seq_pos` after prefill/decode).
    #[must_use]
    pub const fn mtp_pos(&self) -> usize {
        self.mtp_pos
    }

    /// Current `DHPLE001` segment position counter (matches forwarded token count).
    #[must_use]
    pub const fn ple_seg_pos(&self) -> usize {
        self.ple_seg_pos
    }

    /// Explicitly release ALL GPU device allocations (`mtp_gpu`, `vision`, `gpu`, GPU LoRA, elastic
    /// expert chunks) before cross-family hot-swap, returning remaining allocated bytes (`0` expected).
    pub fn release_gpu_resources(&mut self) -> Result<u64, String> {
        if let Some(mut sampler) = self.gpu_sampler.take() {
            let _ = sampler.release(&mut *self.cortex);
        }
        if let Some(mut mtp) = self.mtp_gpu.take() {
            let _ = mtp.release(&mut *self.cortex);
        }
        if let Some(mut vis) = self.vision.take() {
            let _ = vis.release(&mut *self.cortex);
        }
        let _ = self.gpu.clear_lm_head_lora(&mut *self.cortex);
        self.cached_vision_embed = None;
        self.cached_multimodal_prefix = None;
        self.gpu
            .release(&mut *self.cortex)
            .map_err(|e| format!("HotGpuModelRuntime::release failed: {e}"))?;
        Ok(self.cortex.allocated_device_bytes())
    }

    #[must_use]
    pub fn backend_kind(&self) -> CortexBackendKind {
        self.cortex.backend_kind()
    }

    #[must_use]
    pub fn header(&self) -> &HotWeightsHeader {
        self.gpu.header()
    }

    #[must_use]
    pub fn gpu_upload_bytes(&self) -> usize {
        self.gpu.gpu_upload_bytes()
    }

    #[must_use]
    pub fn host_tail_embed_bytes(&self) -> u64 {
        self.gpu.host_tail_embed_bytes()
    }

    #[must_use]
    pub fn hot_experts_in_layer(&self, layer_idx: usize) -> usize {
        self.gpu.hot_experts_in_layer(layer_idx)
    }

    #[must_use]
    pub fn slab_store(&self) -> &EpochSlabStore {
        &self.slab_store
    }

    #[must_use]
    pub fn cold_pool_workers(&self) -> usize {
        self.cold_pool.num_workers()
    }

    #[must_use]
    pub fn vq_cache_slots_per_layer(&self) -> usize {
        self.gpu.vq_cache_slots_per_layer()
    }

    #[must_use]
    pub fn vq_cache_active_chunks(&self) -> usize {
        self.gpu.vq_cache_active_chunks()
    }

    #[must_use]
    pub fn vq_cache_global_capacity(&self) -> usize {
        self.gpu.vq_cache_global_capacity()
    }

    #[must_use]
    pub fn vq_cache_slots_per_chunk(&self) -> usize {
        self.gpu.vq_cache_slots_per_chunk()
    }

    #[must_use]
    pub const fn vram_pressure(&self) -> bool {
        self.vram_pressure
    }

    #[must_use]
    pub const fn speculative_decoding_enabled(&self) -> bool {
        self.speculative_enabled
    }

    /// Active GQA/QSA KV cache quantization mode (`RhtInt8`, `F32`, or `BiphasicQ2/Q3/Q4`).
    #[must_use]
    pub const fn kv_quant_mode(&self) -> KvQuantMode {
        self.gpu.kv_quant_mode()
    }

    /// Model header CRC32C fingerprint used to guard cross-model prefix/handoff restoration.
    #[must_use]
    pub fn model_fingerprint_crc32c(&self) -> u32 {
        self.gpu.model_fingerprint_crc32c()
    }

    /// True iff the active engine session carries monotonic untrusted/tainted provenance (`Clause 20`).
    #[must_use]
    pub const fn is_handoff_tainted(&self) -> bool {
        self.handoff_tainted || self.last_turn_tainted
    }

    /// Switch active KV cache quantization mode cleanly (`RhtInt8`, `F32`, `BiphasicQ2/Q3/Q4`)
    /// and invalidate incompatible prefix cache entries.
    pub fn set_kv_quant_mode(&mut self, mode: KvQuantMode) -> Result<(), String> {
        match mode {
            KvQuantMode::RhtInt8
            | KvQuantMode::F32
            | KvQuantMode::BiphasicQ2
            | KvQuantMode::BiphasicQ3
            | KvQuantMode::BiphasicQ4 => {}
        }
        self.gpu
            .set_kv_quant_mode(&mut *self.cortex, mode)
            .map_err(|e| format!("HotGpuModelRuntime::set_kv_quant_mode({mode:?}) failed: {e}"))?;
        if let Some(ref mut mtp) = self.mtp_gpu {
            mtp.set_kv_quant_mode(&mut *self.cortex, mode)
                .map_err(|e| format!("MTP set_kv_quant_mode({mode:?}) failed: {e}"))?;
        }
        self.radix_cache.clear_all();
        self.conversation_park.clear();
        self.last_main_turn_checkpoint = None;
        self.last_prefix_match_tier = None;
        self.cached_multimodal_prefix = None;
        self.has_image_prefix = false;
        self.confidence_spec_gate = ConfidenceSpecGate::new();
        self.imported_handoff_tokens = None;
        self.committed_kv_tokens.clear();
        self.last_committed_src_m = 0;
        self.pos = 0;
        self.mtp_pos = 0;
        self.mrope_next_pos = 0;
        self.state_dirty = false;
        Ok(())
    }

    /// Stage optional OpenAI/v3.5 extended sampling parameters for the next turn (consumed once).
    pub fn set_pending_extended_sampling(&mut self, params: Option<ExtendedSamplingParams>) {
        self.pending_extended_sampling = params;
    }

    /// Live per-turn timing/speculation/`SOL%`/cache telemetry snapshot from the last completed turn.
    #[must_use]
    pub const fn last_turn_timings(&self) -> TurnTimingsReport {
        self.last_turn_timings
    }

    /// Live remaining KV cache slot capacity percentage (`0.0..=100.0`).
    #[must_use]
    pub const fn last_kv_free_pct(&self) -> f32 {
        self.last_kv_free_pct
    }

    /// Runtime maximum speculative verification width (`12` for grouped-dedup `Q4FF` slabs;
    /// `4` for legacy `VQFF` slabs where `M > 4` tiles `cold_pool` into multiple `<= 4`-token
    /// passes and duplicates `VQ165` weight reads without cross-token deduplication).
    #[must_use]
    pub const fn runtime_max_spec_width(&self) -> usize {
        if self.slab_q4_quant.is_some() {
            MAX_BATCH_M
        } else {
            4
        }
    }

    /// Borrow the online cost-ratio EMA speculation width controller (`M in {1, 2, 4[, 8, 12]}`).
    #[must_use]
    pub const fn online_spec_gate(&self) -> &OnlineCostRatioSpecGate {
        &self.online_spec_gate
    }

    /// Borrow the pre-allocated `16K` `O(1)` `PromptLookupRing` drafter (`n = 2..=6`).
    #[must_use]
    pub const fn prompt_lookup_ring(&self) -> &PromptLookupRing {
        &self.prompt_lookup_ring
    }

    /// Borrow the rolling VRAM slab-miss speculation gate (`< 0.78 => M <= 2`, `< 0.60 => M = 1`).
    #[must_use]
    pub const fn slab_miss_gate(&self) -> &SpeculativeMissGate {
        &self.slab_miss_gate
    }

    /// Borrow the 10-bin confidence-calibrated speculation width scheduler (`M26`).
    #[must_use]
    pub const fn confidence_spec_gate(&self) -> &ConfidenceSpecGate {
        &self.confidence_spec_gate
    }

    /// Export the most recent main-turn [`PrefixStateSnapshot`] for portable R3 handoff (`&self`).
    #[must_use]
    pub fn export_prefix_snapshot_for_handoff(&self) -> Option<PrefixStateSnapshot> {
        self.last_main_turn_checkpoint
            .as_ref()
            .map(|cp| cp.snapshot.clone())
    }

    /// Capture the live GPU KV/DeltaNet/PLE/MTP [`PrefixStateSnapshot`] at `self.pos` when active,
    /// falling back to [`Self::export_prefix_snapshot_for_handoff`] when idle.
    pub fn export_live_prefix_snapshot_for_handoff(&mut self) -> Result<PrefixStateSnapshot, String> {
        if self.has_image_prefix
            || self.cached_multimodal_prefix.is_some()
            || (self.pos > 0 && self.mrope_next_pos != self.pos as u32)
        {
            return Err(
                "handoff export of image-containing multimodal sessions is not yet supported"
                    .to_owned(),
            );
        }
        if self.pos > 0 && self.committed_kv_tokens.len() == self.pos {
            let tokens = self.committed_kv_tokens.clone();
            let src_m = self.last_committed_src_m.min(MAX_BATCH_M - 1);
            return self.build_prefix_snapshot_with_mtp(&tokens, src_m);
        }
        self.export_prefix_snapshot_for_handoff()
            .ok_or_else(|| "no live or cached prefix state available for handoff export".to_owned())
    }

    /// Side-effect-free structural & byte-size validation of a [`PrefixStateSnapshot`] prior to
    /// mutating `kv_quant_mode` or live session state (`H2`: failed import must leave live session intact).
    fn validate_handoff_snapshot_structure(&self, snap: &PrefixStateSnapshot) -> Result<(), String> {
        if snap.token_ids.is_empty()
            || snap.seq_len != snap.token_ids.len()
            || snap.seq_len > self.gpu.max_seq_len()
        {
            return Err("handoff snapshot has invalid seq_len or empty token_ids".to_owned());
        }
        if !snap.verify_crc32c() {
            return Err("handoff snapshot failed CRC32C integrity check".to_owned());
        }
        if snap.model_fingerprint_crc32c != self.gpu.model_fingerprint_crc32c() {
            return Err(format!(
                "handoff snapshot model_fingerprint_crc32c mismatch: expected {:#010x}, got {:#010x}",
                self.gpu.model_fingerprint_crc32c(),
                snap.model_fingerprint_crc32c
            ));
        }
        let hdr = self.gpu.header();
        let h_dim = hdr.hidden_dim as usize;
        let h_bytes = h_dim.saturating_mul(4);
        let hc_count = if self.gpu.is_hc4() {
            DEFAULT_HC4_COUNT as usize
        } else {
            1usize
        };
        let hc_flat_bytes = hc_count.saturating_mul(h_bytes);
        let lh_len = snap.last_hidden_bytes.len();
        if lh_len != 0 && lh_len != h_bytes && lh_len != hc_flat_bytes {
            return Err(format!(
                "handoff snapshot last_hidden_bytes len {lh_len} invalid for hidden_dim {h_dim}"
            ));
        }

        let seq_len = snap.seq_len;
        let gqa_kv_dim = hdr.gqa_kv_dim();
        let num_kv_heads = hdr.num_kv_heads as usize;
        let head_dim = hdr.head_dim as usize;
        let is_rht_family =
            snap.kv_quant_mode == KvQuantMode::RhtInt8 || snap.kv_quant_mode.is_biphasic();
        let (kv_prefix_bytes, kv_scales_bytes, kv_fallback_bytes) = if is_rht_family {
            (
                seq_len
                    .checked_mul(gqa_kv_dim)
                    .ok_or_else(|| "kv_prefix_bytes overflow".to_owned())?,
                seq_len
                    .checked_mul(num_kv_heads)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or_else(|| "kv_scales_bytes overflow".to_owned())?,
                RHT_RUNTIME_FALLBACK_SLOTS
                    .checked_mul(gqa_kv_dim)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or_else(|| "kv_fallback_bytes overflow".to_owned())?,
            )
        } else {
            (
                seq_len
                    .checked_mul(gqa_kv_dim)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or_else(|| "kv_prefix_bytes overflow".to_owned())?,
                0usize,
                0usize,
            )
        };
        let conv_state_bytes = (hdr.conv_kernel_dim as usize)
            .saturating_sub(1)
            .checked_mul(hdr.delta_conv_dim())
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| "conv_state_bytes overflow".to_owned())?;
        let delta_head_dim = hdr.delta_head_dim as usize;
        let deltanet_state_bytes = (hdr.delta_num_v_heads as usize)
            .checked_mul(delta_head_dim)
            .and_then(|n| n.checked_mul(delta_head_dim))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| "deltanet_state_bytes overflow".to_owned())?;
        let ple_state_bytes = if self.gpu.ple_layer_idx().is_some() {
            let raw = 9usize
                .checked_mul(hc_flat_bytes)
                .ok_or_else(|| "ple_state_bytes overflow".to_owned())?;
            raw.checked_add(63)
                .map(|n| n & !63usize)
                .ok_or_else(|| "ple_state_bytes align overflow".to_owned())?
        } else {
            0usize
        };
        if snap.ple_conv_state.len() != ple_state_bytes {
            return Err(format!(
                "handoff snapshot ple_conv_state len {} != expected {ple_state_bytes}",
                snap.ple_conv_state.len()
            ));
        }

        let mut gqa_idx = 0usize;
        let mut dn_idx = 0usize;
        for l_idx in 0..(hdr.num_layers as usize) {
            let expected_layer = u16::try_from(l_idx)
                .map_err(|_| "layer index overflow".to_owned())?;
            if hdr.is_deltanet_layer(expected_layer) {
                let Some((snap_l, conv_bytes, state_bytes)) = snap.deltanet_layers.get(dn_idx)
                else {
                    return Err(format!("missing DeltaNet layer {l_idx} in handoff snapshot"));
                };
                if *snap_l != expected_layer
                    || conv_bytes.len() != conv_state_bytes
                    || state_bytes.len() != deltanet_state_bytes
                {
                    return Err(format!(
                        "handoff DeltaNet layer {l_idx} shape mismatch (conv {} vs {conv_state_bytes}, state {} vs {deltanet_state_bytes})",
                        conv_bytes.len(),
                        state_bytes.len()
                    ));
                }
                dn_idx += 1;
            } else {
                let Some((snap_l, k_bytes, v_bytes)) = snap.gqa_kv_layers.get(gqa_idx) else {
                    return Err(format!("missing GQA layer {l_idx} in handoff snapshot"));
                };
                if snap.kv_quant_mode.is_biphasic() {
                    if *snap_l != expected_layer {
                        return Err(format!(
                            "handoff GQA layer {l_idx} index mismatch ({snap_l} vs {expected_layer})"
                        ));
                    }
                    // Biphasic snapshots store KV in `biphasic_kv_layers` (no flat int8 duplication).
                    if !(k_bytes.is_empty() && v_bytes.is_empty())
                        && (k_bytes.len() != kv_prefix_bytes || v_bytes.len() != kv_prefix_bytes)
                    {
                        return Err(format!(
                            "handoff GQA layer {l_idx} KV shape mismatch (k {} v {} vs 0 or {kv_prefix_bytes})",
                            k_bytes.len(),
                            v_bytes.len()
                        ));
                    }
                    let Some(bl) = snap.biphasic_kv_layers.get(gqa_idx) else {
                        return Err(format!("missing biphasic KV layer {l_idx}"));
                    };
                    if bl.layer_idx != expected_layer
                        || bl.page_dtypes.len() != bl.page_valid_tokens.len()
                        || bl.page_dtypes.len() != bl.page_payloads.len()
                    {
                        return Err(format!(
                            "handoff biphasic KV metadata mismatch at layer {l_idx}"
                        ));
                    }
                    let mut covered_tokens = 0usize;
                    for ((&dt_raw, &vt), payload) in bl
                        .page_dtypes
                        .iter()
                        .zip(bl.page_valid_tokens.iter())
                        .zip(bl.page_payloads.iter())
                    {
                        let dt = PagedKvDtype::from_u8(dt_raw)
                            .ok_or_else(|| format!("invalid biphasic page dtype {dt_raw}"))?;
                        if usize::from(vt) > KV_PAGE_TOKENS
                            || payload.len() != dt.page_bytes_per_layer(num_kv_heads, head_dim)
                        {
                            return Err(format!(
                                "handoff biphasic KV page payload mismatch at layer {l_idx}"
                            ));
                        }
                        covered_tokens = covered_tokens.saturating_add(usize::from(vt));
                    }
                    if covered_tokens != seq_len {
                        return Err(format!(
                            "handoff biphasic KV layer {l_idx} token coverage mismatch ({covered_tokens} vs {seq_len})"
                        ));
                    }
                } else {
                    if *snap_l != expected_layer
                        || k_bytes.len() != kv_prefix_bytes
                        || v_bytes.len() != kv_prefix_bytes
                    {
                        return Err(format!(
                            "handoff GQA layer {l_idx} KV shape mismatch (k {} v {} vs {kv_prefix_bytes})",
                            k_bytes.len(),
                            v_bytes.len()
                        ));
                    }
                    if is_rht_family {
                        let Some((s_l, ks_bytes, vs_bytes)) = snap.gqa_kv_scales.get(gqa_idx)
                        else {
                            return Err(format!("missing GQA scales layer {l_idx}"));
                        };
                        let Some((f_l, kf_bytes, vf_bytes)) = snap.gqa_kv_fallback.get(gqa_idx)
                        else {
                            return Err(format!("missing GQA fallback layer {l_idx}"));
                        };
                        if *s_l != expected_layer
                            || *f_l != expected_layer
                            || ks_bytes.len() != kv_scales_bytes
                            || vs_bytes.len() != kv_scales_bytes
                            || kf_bytes.len() != kv_fallback_bytes
                            || vf_bytes.len() != kv_fallback_bytes
                        {
                            return Err(format!("handoff GQA RHT aux mismatch at layer {l_idx}"));
                        }
                    }
                }
                gqa_idx += 1;
            }
        }

        let expected_rht_aux = if snap.kv_quant_mode == KvQuantMode::RhtInt8 {
            gqa_idx
        } else {
            0
        };
        if gqa_idx != snap.gqa_kv_layers.len()
            || dn_idx != snap.deltanet_layers.len()
            || snap.gqa_kv_scales.len() != expected_rht_aux
            || snap.gqa_kv_fallback.len() != expected_rht_aux
        {
            return Err("handoff snapshot layer count mismatch".to_owned());
        }
        if !snap.kv_quant_mode.is_biphasic() && !snap.biphasic_kv_layers.is_empty() {
            return Err("non-biphasic handoff snapshot contains biphasic_kv_layers".to_owned());
        }
        if snap.kv_quant_mode.is_biphasic() && snap.biphasic_kv_layers.len() != gqa_idx {
            return Err("handoff snapshot biphasic_kv_layers count mismatch".to_owned());
        }
        if self.mtp_enabled && self.mtp_gpu.is_some() {
            let has_hc_hidden = !self.gpu.is_hc4() || !snap.last_hidden_bytes.is_empty();
            let mtp_valid = match snap.mtp_companion.as_ref() {
                Some(comp) if seq_len == 1 => comp.mtp_seq_pos == 0 && has_hc_hidden,
                Some(comp) if seq_len >= 2 => {
                    comp.mtp_seq_pos == seq_len - 1
                        && has_hc_hidden
                        && comp
                            .mtp_snapshot
                            .as_ref()
                            .is_some_and(|ms| ms.verify_crc32c())
                }
                _ => false,
            };
            if !mtp_valid {
                return Err("handoff snapshot missing valid MTP companion state".to_owned());
            }
        }
        Ok(())
    }

    /// Import a verified [`PrefixStateSnapshot`] for `0`-prefill / suffix-only continuation (R3),
    /// validating snapshot structure BEFORE mutating live state or `kv_quant_mode`, restoring GPU
    /// KV/DeltaNet/PLE/MTP, seeding BOTH `self.sam` and `self.prompt_lookup_ring`, inserting into
    /// `radix_cache`, and propagating `tainted` monotonically (`Clause 20`).
    pub fn import_prefix_snapshot_for_handoff(
        &mut self,
        snap: PrefixStateSnapshot,
        tainted: bool,
    ) -> Result<(), String> {
        self.validate_handoff_snapshot_structure(&snap)?;

        let effective_tainted = propagate_handoff_taint(self.is_handoff_tainted(), tainted);
        if snap.kv_quant_mode != self.gpu.kv_quant_mode() {
            self.set_kv_quant_mode(snap.kv_quant_mode)?;
        }
        self.reset_turn_state()?;
        self.prompt_lookup_ring.reset();

        let prompt_ids = snap.token_ids.clone();
        let lcp = snap.seq_len;
        if !self.restore_snapshot_to_runtime(&snap, &prompt_ids, lcp, false, true)? {
            return Err("restore_snapshot_to_runtime rejected handoff snapshot".to_owned());
        }
        if !snap.last_hidden_bytes.is_empty() {
            self.gpu
                .run_final_lm_head_on_device(&mut *self.cortex, &mut self.logits)
                .map_err(|e| format!("handoff run_final_lm_head_on_device failed: {e}"))?;
            if self.lm_head_lora.is_some() && !self.gpu.has_gpu_lm_head_lora() {
                self.apply_lm_head_lora_for_current_m0()?;
            }
        }

        self.handoff_tainted = effective_tainted;
        self.last_turn_tainted = effective_tainted;
        self.imported_handoff_tokens = if !snap.last_hidden_bytes.is_empty() {
            Some(prompt_ids.clone())
        } else {
            None
        };

        let est_bytes = snap.last_hidden_bytes.len()
            + snap
                .gqa_kv_layers
                .iter()
                .map(|(_, k, v)| k.len() + v.len())
                .sum::<usize>()
            + snap
                .deltanet_layers
                .iter()
                .map(|(_, c, s)| c.len() + s.len())
                .sum::<usize>();
        self.last_main_turn_checkpoint = Some(ActiveMainTurnCheckpoint {
            tainted: effective_tainted,
            last_batch_len: 1,
            tokens: prompt_ids.clone(),
            snapshot: snap.clone(),
        });
        let opts = RadixInsertOptions {
            model_fingerprint_crc32c: snap.model_fingerprint_crc32c,
            tainted: effective_tainted,
            last_batch_len: 1,
            pinned_immutable_root: false,
            is_pre_answer: false,
            tool_args_json: None,
            session_id: Some("handoff-import".to_owned()),
            state_bytes: est_bytes,
        };
        let (_, evicted) = self.radix_cache.insert(&prompt_ids, snap, opts);
        self.spill_evicted_entries_to_nvme(evicted);
        self.last_prefix_match_tier = Some(RadixMatchTier::Tier2ExactPrefix);
        Ok(())
    }

    /// Enable or disable Clause 10 adaptive `M = 1..4` speculative verification (default `true`).
    /// Disabling forces strict `M = 1` execution for bit-exact parity testing.
    pub fn set_speculative_decoding_enabled(&mut self, enabled: bool) {
        self.speculative_enabled = enabled;
    }

    pub fn set_mtp_enabled(&mut self, enabled: bool) {
        self.mtp_enabled = enabled && self.mtp_gpu.is_some();
        self.hybrid_gate.mtp_available = self.mtp_enabled;
    }

    #[must_use]
    pub const fn is_hc4(&self) -> bool {
        self.gpu.is_hc4()
    }

    #[must_use]
    pub const fn has_ple(&self) -> bool {
        self.ple_worker.is_some()
    }

    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        self.mtp_gpu.is_some()
    }

    #[must_use]
    pub const fn mtp_batched_kv_prefill_enabled(&self) -> bool {
        self.mtp_batched_kv_prefill_enabled
    }

    /// Enable or disable zero-sync batched `1L MTP` KV prefill (`true` by default; `false` forces
    /// legacy single-token `M=1` attention+router+DtoH steps for parity verification).
    pub fn set_mtp_batched_kv_prefill_enabled(&mut self, enabled: bool) {
        self.mtp_batched_kv_prefill_enabled = enabled;
    }

    /// Cumulative `(kv_only_zero_sync_batches, full_router_warmfill_batches)` executed by MTP KV advance.
    #[must_use]
    pub const fn mtp_prefill_batch_stats(&self) -> (u64, u64) {
        (self.mtp_kv_only_batches, self.mtp_full_router_batches)
    }

    /// Lookup a single token's `2048`-dim `DHPLE001` embedding directly through the engine's
    /// persistent `PleOverlapWorker` store (for exact parity testing).
    pub fn debug_lookup_ple_token(
        &mut self,
        w_curr: u32,
        w_prev1: u32,
        w_prev2: u32,
        pos_in_segment: usize,
        out_2048: &mut [f32; PLE_TOTAL_HEADS * PLE_HEAD_DIM],
    ) -> Result<bool, String> {
        let Some(ref mut worker) = self.ple_worker else {
            return Ok(false);
        };
        match worker.with_store_mut(|ple| {
            ple.lookup_token_ple_into(
                u64::from(w_curr),
                u64::from(w_prev1),
                u64::from(w_prev2),
                pos_in_segment,
                out_2048,
            )
            .map_err(|e| format!("PleDirectStore::lookup_token_ple_into failed: {e}"))
        }) {
            Some(Ok(_)) => Ok(true),
            Some(Err(e)) => Err(e),
            None => Err("PleOverlapWorker store lock unavailable".to_owned()),
        }
    }

    /// Attach or detach an orthogonal PEFT `lm_head` LoRA adapter (`0 B` base weight mutation,
    /// `0.0` drift on all `L1..L_N` KV / `DeltaNet` caches).
    ///
    /// Lazily loads the compact `FinalNorm` / `HcFinal` host mirror from `model.daehan-hot` and
    /// preallocates hot-loop scratch buffers once so token decode performs `0 B` heap allocation.
    pub fn set_lm_head_lora(&mut self, adapter: Option<LmHeadLoraAdapter>) -> Result<(), String> {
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
            // B0: Upload compact `<= 18 MB` `lm_head` LoRA (`A` F32 + `B` BF16/F32) onto GPU PTX
            // so `M = 1..=4` (including `HC4`) fuses LoRA on-device with `0` logits DtoH!
            self.gpu
                .upload_lm_head_lora(
                    &mut *self.cortex,
                    lora.rank(),
                    lora.scale(),
                    lora.a_f32(),
                    lora.b_gpu_bytes(),
                    lora.b_gpu_is_bf16(),
                )
                .map_err(|e| format!("HotGpuModelRuntime::upload_lm_head_lora failed: {e}"))?;
            if self.final_norm_mirror.is_none() {
                let mirror =
                    FinalNormMirror::load_from_hot_file(&self.hot_path, self.gpu.is_hc4())?;
                if self.final_h_norm_scratch.len() != h_dim {
                    self.final_h_norm_scratch.resize(h_dim, 0.0);
                }
                if let FinalNormMirror::Hc4Final {
                    hc_count,
                    hc_lowrank,
                    ..
                } = &mirror
                {
                    let hc_flat = (*hc_count) * h_dim;
                    self.hc_streams_scratch.resize(hc_flat, 0.0);
                    self.hc_norm_scratch.resize(hc_flat, 0.0);
                    self.hc_u_scratch.resize(*hc_lowrank, 0.0);
                    self.hc_g_scratch.resize(hc_flat, 0.0);
                    self.hc_q_i8_scratch.resize(hc_flat.max(*hc_lowrank), 0);
                }
                self.final_norm_mirror = Some(mirror);
            }
        } else {
            self.gpu
                .clear_lm_head_lora(&mut *self.cortex)
                .map_err(|e| format!("HotGpuModelRuntime::clear_lm_head_lora failed: {e}"))?;
        }
        self.lm_head_lora = adapter;
        Ok(())
    }

    /// Load and attach a PEFT `lm_head` LoRA adapter from a PEFT directory or `.safetensors` file.
    pub fn load_lm_head_lora(&mut self, path: &Path) -> Result<(), String> {
        let h_dim = self.gpu.header().hidden_dim as usize;
        let vocab_size = self.gpu.header().vocab_size as usize;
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

    fn apply_lm_head_lora_for_current_m0(&mut self) -> Result<(), String> {
        let h_dim = self.gpu.header().hidden_dim as usize;
        let vocab_size = self.gpu.header().vocab_size as usize;
        let Some(ref mirror) = self.final_norm_mirror else {
            return Err("lm_head_lora active without initialized FinalNormMirror".to_owned());
        };
        match mirror {
            FinalNormMirror::Hc4Final { .. } => {
                self.gpu
                    .download_hc_streams_row_f32(&mut *self.cortex, 0, &mut self.hc_streams_scratch)
                    .map_err(|e| format!("download_hc_streams_row_f32(lora m=0) failed: {e}"))?;
                mirror.compute_hc4_final_into(
                    &self.hc_streams_scratch,
                    &mut self.hc_norm_scratch,
                    &mut self.hc_u_scratch,
                    &mut self.hc_g_scratch,
                    &mut self.hc_q_i8_scratch,
                    &mut self.final_h_norm_scratch[..h_dim],
                )?;
            }
            FinalNormMirror::RmsNorm { .. } => {
                let mut h_refs: [&mut [f32]; 1] = [&mut self.hidden_batch[0][..h_dim]];
                self.gpu
                    .download_hidden_batch_on_device(&mut *self.cortex, 1, &mut h_refs)
                    .map_err(|e| format!("download_hidden_batch_on_device(lora m=0) failed: {e}"))?;
                mirror.compute_rms_norm_into(
                    &self.hidden_batch[0][..h_dim],
                    &mut self.final_h_norm_scratch[..h_dim],
                )?;
            }
        }
        if let Some(ref mut lora) = self.lm_head_lora {
            lora.apply_to_logits(&self.final_h_norm_scratch[..h_dim], &mut self.logits[..vocab_size]);
        }
        Ok(())
    }

    fn apply_lm_head_lora_from_downloaded_hidden(&mut self, m: usize) -> Result<(), String> {
        let h_dim = self.gpu.header().hidden_dim as usize;
        let vocab_size = self.gpu.header().vocab_size as usize;
        let Some(ref mirror) = self.final_norm_mirror else {
            return Err("lm_head_lora active without initialized FinalNormMirror".to_owned());
        };
        mirror.compute_rms_norm_into(
            &self.hidden_batch[m][..h_dim],
            &mut self.final_h_norm_scratch[..h_dim],
        )?;
        if let Some(ref mut lora) = self.lm_head_lora {
            lora.apply_to_logits(&self.final_h_norm_scratch[..h_dim], &mut self.logits[..vocab_size]);
        }
        Ok(())
    }

    #[must_use]
    pub fn ple_cache_allocated_bytes(&self) -> usize {
        self.ple_worker
            .as_ref()
            .and_then(|w| w.with_store(PleDirectStore::allocated_cache_bytes))
            .unwrap_or(0)
    }

    #[must_use]
    pub const fn turn_mtp_stats(&self) -> (u64, u64, u64) {
        (
            self.turn_mtp_draft_steps,
            self.turn_mtp_proposed_drafts,
            self.turn_mtp_accepted_drafts,
        )
    }

    #[inline]
    fn advance_ple_context(&mut self, tokens: &[u32]) {
        let eos = self.ple_eos_id;
        for &tok in tokens {
            if tok == eos {
                self.ple_prev_tok1 = eos;
                self.ple_prev_tok2 = eos;
                self.ple_seg_pos = 0;
            } else {
                self.ple_prev_tok2 = self.ple_prev_tok1;
                self.ple_prev_tok1 = tok;
                self.ple_seg_pos = self.ple_seg_pos.saturating_add(1);
            }
        }
    }

    /// Advance `mtp.layers.0` KV cache by `1..=MAX_BATCH_M` tokens in a single batched GPU pass:
    /// - When `!mtp_gpu.header().is_deltanet_layer(0) && !mtp_needs_warm_fill`, runs
    ///   `populate_mtp_layer0_kv_only_batch_on_device` with **zero `cuMemcpyDtoH` host stalls**
    ///   and skips unused `Q_proj` / causal scan / `O_proj` / `post_norm` / `router_gate` / `Top-K`.
    /// - While `mtp_needs_warm_fill` is `true` (first few tokens warming the 28-slot MTP VQ cache)
    ///   or on `DeltaNet` Layer 0, executes the full batched `m_width` attention + router +
    ///   warm-fill path in 1 DtoH instead of `m_width` serial DtoHs.
    pub fn advance_mtp_kv_batch(
        &mut self,
        next_toks: &[u32],
        src_ms: &[usize],
    ) -> Result<(), String> {
        if next_toks.is_empty() {
            return Ok(());
        }
        if next_toks.len() != src_ms.len() || next_toks.len() > MAX_BATCH_M {
            return Err(format!(
                "advance_mtp_kv_batch invalid slice lengths (toks={}, src_ms={})",
                next_toks.len(),
                src_ms.len()
            ));
        }
        let Some(mut mtp_gpu) = self.mtp_gpu.take() else {
            return Ok(());
        };
        let res = (|| -> Result<(), String> {
            let Some(_mtp_pool) = self.mtp_cold_pool.as_ref() else {
                return Ok(());
            };
            let max_seq = mtp_gpu.max_seq_len();
            if self.mtp_pos >= max_seq {
                return Ok(());
            }
            let batch_m = next_toks.len().min(max_seq - self.mtp_pos);
            if batch_m == 0 {
                return Ok(());
            }
            self.gpu
                .copy_hc_streams_rows_to_mtp(&mut mtp_gpu, &mut *self.cortex, &src_ms[..batch_m])
                .map_err(|e| format!("copy_hc_streams_rows_to_mtp(m={batch_m}) failed: {e}"))?;
            let mut pos_thws = [[0u32; 3]; MAX_BATCH_M];
            for m in 0..batch_m {
                self.gpu
                    .begin_token_hidden(next_toks[m], &mut self.mtp_hidden_batch_scratch[m])
                    .map_err(|e| format!("MTP begin_token_hidden(batch m={m}) failed: {e}"))?;
                let p_m = (self.mtp_pos + m) as u32;
                pos_thws[m] = [p_m, p_m, p_m];
            }
            let embed_refs: [&[f32]; MAX_BATCH_M] =
                core::array::from_fn(|m| self.mtp_hidden_batch_scratch[m].as_slice());
            mtp_gpu
                .begin_mtp_draft_batch_on_device(
                    &mut *self.cortex,
                    &embed_refs[..batch_m],
                    &pos_thws[..batch_m],
                    batch_m,
                )
                .map_err(|e| format!("begin_mtp_draft_batch_on_device(m={batch_m}) failed: {e}"))?;

            let mtp_needs_warm_fill = mtp_gpu.vq_cache_has_empty_slot()
                && self.mtp_total_cold_experts > mtp_gpu.vq_cache_occupied_slots();
            if !mtp_gpu.header().is_deltanet_layer(0) && !mtp_needs_warm_fill {
                mtp_gpu
                    .populate_mtp_layer0_kv_only_batch_on_device(
                        &mut *self.cortex,
                        self.mtp_pos,
                        batch_m,
                    )
                    .map_err(|e| {
                        format!(
                            "populate_mtp_layer0_kv_only_batch_on_device(m={batch_m}) failed: {e}"
                        )
                    })?;
                self.mtp_kv_only_batches = self.mtp_kv_only_batches.saturating_add(1);
            } else {
                let experts_per_layer = mtp_gpu.header().experts_per_layer as usize;
                let active_top_k = (mtp_gpu.header().active_top_k as usize)
                    .clamp(1, experts_per_layer.min(MAX_ROUTER_TOP_K));
                let mut topk_ids = [[0u32; MAX_ROUTER_TOP_K]; MAX_BATCH_M];
                let mut topk_weights = [[0.0f32; MAX_ROUTER_TOP_K]; MAX_BATCH_M];
                let mut disps = [0.0f32; MAX_BATCH_M];
                mtp_gpu
                    .run_layer_attn_and_router_topk_batch_on_device(
                        &mut *self.cortex,
                        0,
                        self.mtp_pos,
                        batch_m,
                        active_top_k,
                        &mut topk_ids,
                        &mut topk_weights,
                        &mut disps,
                    )
                    .map_err(|e| format!("MTP batched prefill attn+router failed: {e}"))?;
                if mtp_gpu.header().is_deltanet_layer(0) && batch_m > 1 {
                    mtp_gpu
                        .commit_speculative_deltanet_step_on_device(
                            &mut *self.cortex,
                            batch_m,
                            batch_m,
                        )
                        .map_err(|e| {
                            format!("MTP commit_speculative_deltanet_step_on_device failed: {e}")
                        })?;
                }
                if mtp_gpu.vq_cache_has_empty_slot() {
                    if let Some(m_store) = self._mtp_slab_store.as_ref() {
                        if let Ok(reader) = m_store.acquire_reader() {
                            if let Some(gen) = reader.generation() {
                                'warm: for row_topk in topk_ids.iter().take(batch_m) {
                                    for &eid in row_topk.iter().take(active_top_k) {
                                        if !mtp_gpu.vq_cache_has_empty_slot() {
                                            break 'warm;
                                        }
                                        if (eid as usize) < experts_per_layer
                                            && !mtp_gpu.has_cached_vq_expert(0, eid)
                                        {
                                            if let Some((_sub, sl)) = gen.layer_expert_slice(0, eid)
                                            {
                                                if is_cold_expert_q4_ffn_slice(sl) {
                                                    let _ = mtp_gpu.evict_or_upload_q4_expert_global(
                                                        &mut *self.cortex,
                                                        0,
                                                        eid,
                                                        sl,
                                                        1,
                                                        None,
                                                    );
                                                } else {
                                                    let _ = mtp_gpu.evict_or_upload_vq_expert_global(
                                                        &mut *self.cortex,
                                                        0,
                                                        eid,
                                                        sl,
                                                        1,
                                                        None,
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                self.mtp_full_router_batches = self.mtp_full_router_batches.saturating_add(1);
            }
            self.mtp_pos += batch_m;
            Ok(())
        })();
        self.mtp_gpu = Some(mtp_gpu);
        res
    }

    /// Advance `mtp.layers.0` KV cache by 1 prompt token (no final collapse / no `lm_head`) so
    /// `1L MTP` starts free-prose decode with exact prompt QSA attention context and warm GPU VQ slots.
    fn advance_mtp_kv_step(&mut self, next_tok: u32, src_m: usize) -> Result<(), String> {
        if self.mtp_batched_kv_prefill_enabled {
            return self.advance_mtp_kv_batch(&[next_tok], &[src_m]);
        }
        let Some(mut mtp_gpu) = self.mtp_gpu.take() else {
            return Ok(());
        };
        let res = (|| -> Result<(), String> {
            let Some(mtp_pool) = self.mtp_cold_pool.as_ref() else {
                return Ok(());
            };
            let experts_per_layer = mtp_gpu.header().experts_per_layer as usize;
            let active_top_k = (mtp_gpu.header().active_top_k as usize)
                .clamp(1, experts_per_layer.min(MAX_ROUTER_TOP_K));
            if self.mtp_pos >= mtp_gpu.max_seq_len() {
                return Ok(());
            }
            self.gpu
                .copy_hc_streams_row_to_mtp(&mut mtp_gpu, &mut *self.cortex, src_m)
                .map_err(|e| format!("copy_hc_streams_row_to_mtp(prefill) failed: {e}"))?;
            self.gpu
                .begin_token_hidden(next_tok, &mut self.mtp_hidden_scratch)
                .map_err(|e| format!("MTP begin_token_hidden(prefill) failed: {e}"))?;
            let p_k = self.mtp_pos as u32;
            mtp_gpu
                .begin_mtp_draft_step_on_device(
                    &mut *self.cortex,
                    &self.mtp_hidden_scratch,
                    [p_k, p_k, p_k],
                )
                .map_err(|e| format!("begin_mtp_draft_step_on_device(prefill) failed: {e}"))?;
            let mut topk_ids = [[0u32; MAX_ROUTER_TOP_K]; MAX_BATCH_M];
            let mut topk_weights = [[0.0f32; MAX_ROUTER_TOP_K]; MAX_BATCH_M];
            let mut disps = [0.0f32; MAX_BATCH_M];
            mtp_gpu
                .run_layer_attn_and_router_topk_batch_on_device(
                    &mut *self.cortex,
                    0,
                    self.mtp_pos,
                    1,
                    active_top_k,
                    &mut topk_ids,
                    &mut topk_weights,
                    &mut disps,
                )
                .map_err(|e| format!("MTP prefill attn+router failed: {e}"))?;
            // Warm-fill MTP's 28-slot elastic GPU VQ cache with genuine active MTP experts!
            if mtp_gpu.vq_cache_has_empty_slot() {
                if let Some(m_store) = self._mtp_slab_store.as_ref() {
                    if let Ok(reader) = m_store.acquire_reader() {
                        if let Some(gen) = reader.generation() {
                            for j in 0..active_top_k {
                                if !mtp_gpu.vq_cache_has_empty_slot() {
                                    break;
                                }
                                let eid = topk_ids[0][j];
                                if (eid as usize) < experts_per_layer
                                    && !mtp_gpu.has_cached_vq_expert(0, eid)
                                {
                                    if let Some((_sub, sl)) = gen.layer_expert_slice(0, eid) {
                                        if is_cold_expert_q4_ffn_slice(sl) {
                                            let _ = mtp_gpu.evict_or_upload_q4_expert_global(
                                                &mut *self.cortex,
                                                0,
                                                eid,
                                                sl,
                                                1,
                                                None,
                                            );
                                        } else {
                                            let _ = mtp_gpu.evict_or_upload_vq_expert_global(
                                                &mut *self.cortex,
                                                0,
                                                eid,
                                                sl,
                                                1,
                                                None,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let _ = mtp_pool;
            self.mtp_pos += 1;
            Ok(())
        })();
        self.mtp_gpu = Some(mtp_gpu);
        res
    }

    /// Run `draft_count` (`1..=2`) chained `1L MTP` (`16K` shortlist) draft steps on GPU+CPU.
    fn run_mtp_draft_chain(
        &mut self,
        anchor_tok: u32,
        last_committed_m: usize,
        draft_count: usize,
        out_drafts: &mut [u32; MAX_BATCH_M - 1],
    ) -> Result<usize, String> {
        let Some(mut mtp_gpu) = self.mtp_gpu.take() else {
            return Ok(0);
        };
        if !self.gpu.supports_mtp_shortlist_argmax() {
            self.mtp_gpu = Some(mtp_gpu);
            return Ok(0);
        }
        let res = (|| -> Result<usize, String> {
            let Some(mtp_pool) = self.mtp_cold_pool.as_ref() else {
                return Ok(0);
            };
            let h_dim = mtp_gpu.header().hidden_dim as usize;
            let experts_per_layer = mtp_gpu.header().experts_per_layer as usize;
            let active_top_k = (mtp_gpu.header().active_top_k as usize)
                .clamp(1, experts_per_layer.min(MAX_ROUTER_TOP_K));
            let max_mtp_seq = mtp_gpu.max_seq_len();
            if self.mtp_pos.saturating_add(draft_count) >= max_mtp_seq {
                return Ok(0);
            }
            self.gpu
                .copy_hc_streams_row_to_mtp(&mut mtp_gpu, &mut *self.cortex, last_committed_m)
                .map_err(|e| format!("copy_hc_streams_row_to_mtp failed: {e}"))?;

            let mut cur_in_tok = anchor_tok;
            let mut produced = 0usize;
            for k in 0..draft_count.min(MAX_BATCH_M - 1) {
                self.gpu
                    .begin_token_hidden(cur_in_tok, &mut self.mtp_hidden_scratch)
                    .map_err(|e| format!("MTP begin_token_hidden failed: {e}"))?;
                let p_k = (self.mtp_pos + k) as u32;
                mtp_gpu
                    .begin_mtp_draft_step_on_device(
                        &mut *self.cortex,
                        &self.mtp_hidden_scratch,
                        [p_k, p_k, p_k],
                    )
                    .map_err(|e| format!("begin_mtp_draft_step_on_device failed: {e}"))?;
                let mut topk_ids = [[0u32; MAX_ROUTER_TOP_K]; MAX_BATCH_M];
                let mut topk_weights = [[0.0f32; MAX_ROUTER_TOP_K]; MAX_BATCH_M];
                let mut disps = [0.0f32; MAX_BATCH_M];
                mtp_gpu
                    .run_layer_attn_and_router_topk_batch_on_device(
                        &mut *self.cortex,
                        0,
                        self.mtp_pos + k,
                        1,
                        active_top_k,
                        &mut topk_ids,
                        &mut topk_weights,
                        &mut disps,
                    )
                    .map_err(|e| format!("MTP layer0 attn+router failed: {e}"))?;

                let mut gpu_pairs: Vec<(u32, f32)> = Vec::with_capacity(active_top_k);
                let mut cold_pairs: Vec<(u32, f32)> = Vec::with_capacity(active_top_k);
                for j in 0..active_top_k {
                    let eid = topk_ids[0][j];
                    let w = topk_weights[0][j];
                    if (eid as usize) >= experts_per_layer {
                        continue;
                    }
                    if mtp_gpu.has_hot_expert(0, eid) || mtp_gpu.has_cached_vq_expert(0, eid) {
                        gpu_pairs.push((eid, w));
                    } else {
                        cold_pairs.push((eid, w));
                    }
                }
                let has_cold = !cold_pairs.is_empty();
                if has_cold {
                    let mut pn_slices: [&mut [f32]; 1] = [&mut self.mtp_post_norm_scratch[..h_dim]];
                    mtp_gpu
                        .download_layer_post_norm_batch_on_demand(&mut *self.cortex, 1u16, &mut pn_slices)
                        .map_err(|e| format!("MTP post_norm download failed: {e}"))?;
                }
                let gpu_ref: [&[(u32, f32)]; 1] = [&gpu_pairs];
                mtp_gpu
                    .enqueue_layer_gpu_experts_2d_q24_40_on_device(
                        &mut *self.cortex,
                        0,
                        1,
                        &gpu_ref,
                        true,
                    )
                    .map_err(|e| format!("MTP gpu experts failed: {e}"))?;
                if has_cold {
                    self.mtp_cold_q24_scratch[..h_dim].fill(0);
                    let cold_refs: [&[(u32, f32)]; 1] = [&cold_pairs];
                    let mut q24_refs: [&mut [i64]; 1] = [&mut self.mtp_cold_q24_scratch[..h_dim]];
                    if self.mtp_slab_q4_quant.is_some() {
                        let pn_f32_refs: [&[f32]; 1] = [&self.mtp_post_norm_scratch[..h_dim]];
                        let _ = mtp_pool
                            .eval_layer_cold_experts_union_batch_q24_40_f32_into(
                                0,
                                1,
                                &cold_refs,
                                &pn_f32_refs,
                                &mut q24_refs,
                            )
                            .map_err(|e| format!("MTP cold Q4 experts failed: {e}"))?;
                    } else {
                        let act_s = quantize_row_symmetric_i8(
                            &self.mtp_post_norm_scratch[..h_dim],
                            &mut self.mtp_act_i8_scratch[..h_dim],
                        );
                        let act_i8_refs: [&[i8]; 1] = [&self.mtp_act_i8_scratch[..h_dim]];
                        let act_scales = [act_s];
                        let _ = mtp_pool
                            .eval_layer_cold_experts_union_batch_q24_40_into(
                                0,
                                1,
                                &cold_refs,
                                &act_i8_refs,
                                &act_scales,
                                &mut q24_refs,
                            )
                            .map_err(|e| format!("MTP cold experts failed: {e}"))?;
                    }
                    let cold_commit: [&[i64]; 1] = [&self.mtp_cold_q24_scratch[..h_dim]];
                    mtp_gpu
                        .enqueue_commit_layer_q24_40_on_device(
                            &mut *self.cortex,
                            0,
                            1,
                            Some(&cold_commit),
                            1u16,
                        )
                        .map_err(|e| format!("MTP commit failed: {e}"))?;
                } else {
                    mtp_gpu
                        .enqueue_commit_layer_q24_40_on_device(&mut *self.cortex, 0, 1, None, 0u16)
                        .map_err(|e| format!("MTP commit failed: {e}"))?;
                }

                let draft_tok = mtp_gpu
                    .run_mtp_final_hc4_collapse_and_shortlist_argmax(&mut self.gpu, &mut *self.cortex)
                    .map_err(|e| format!("MTP 16K shortlist argmax failed: {e}"))?;
                // Warm-fill remaining empty MTP GPU cache slots (<= 2/draft) during early drafts.
                if !cold_pairs.is_empty() && mtp_gpu.vq_cache_has_empty_slot() {
                    if let Some(m_store) = self._mtp_slab_store.as_ref() {
                        if let Ok(reader) = m_store.acquire_reader() {
                            if let Some(gen) = reader.generation() {
                                let mut filled = 0usize;
                                for &(eid, _) in &cold_pairs {
                                    if filled >= 2 || !mtp_gpu.vq_cache_has_empty_slot() {
                                        break;
                                    }
                                    if !mtp_gpu.has_cached_vq_expert(0, eid) {
                                        if let Some((_sub, sl)) = gen.layer_expert_slice(0, eid) {
                                            let ok = if is_cold_expert_q4_ffn_slice(sl) {
                                                mtp_gpu
                                                    .evict_or_upload_q4_expert_global(
                                                        &mut *self.cortex,
                                                        0,
                                                        eid,
                                                        sl,
                                                        1,
                                                        None,
                                                    )
                                                    .unwrap_or(false)
                                            } else {
                                                mtp_gpu
                                                    .evict_or_upload_vq_expert_global(
                                                        &mut *self.cortex,
                                                        0,
                                                        eid,
                                                        sl,
                                                        1,
                                                        None,
                                                    )
                                                    .unwrap_or(false)
                                            };
                                            if ok {
                                                filled += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                out_drafts[k] = draft_tok;
                cur_in_tok = draft_tok;
                produced += 1;
            }
            Ok(produced)
        })();
        self.mtp_gpu = Some(mtp_gpu);
        res
    }

    pub fn set_profiling_enabled(&mut self, enabled: bool) {
        self.profiling_enabled = enabled;
    }

    #[must_use]
    pub const fn last_turn_phase_timings(&self) -> TurnPhaseTimings {
        self.turn_phase_timings
    }

    /// Inject simulated external desktop VRAM consumption (in bytes) on `SimFallback` for
    /// deterministic Clause 8 `12%`-floor elastic shrink/grow tests.
    pub fn set_simulated_external_vram_bytes(&mut self, bytes: u64) {
        self.simulated_external_vram_bytes = bytes;
    }

    /// Explicitly resize the elastic GPU `VQFF` sub-arena to `target_chunks` (`0..=cap`) via
    /// `HotGpuModelRuntime::resize_vq_expert_cache_chunks` (useful for `0`-chunk vs full-chunk
    /// `Q24.40` determinism verification).
    pub fn resize_vq_cache_chunks(&mut self, target_chunks: usize) -> Result<usize, String> {
        let clamped = target_chunks.min(self.vq_max_chunks_cap);
        self.gpu
            .resize_vq_expert_cache_chunks(&mut *self.cortex, clamped)
            .map_err(|e| format!("resize_vq_expert_cache_chunks({clamped}) failed: {e}"))
    }

    /// Return the detected unified `4-bit` (`IQ4_XS`/`Q4_K`) slab quant format, or `None` for legacy `VQ165`.
    #[must_use]
    pub const fn slab_q4_quant(&self) -> Option<WeightQuantKind> {
        self.slab_q4_quant
    }

    /// Populate up to `vq_cache_global_capacity()` cold slab experts into the elastic GPU cache
    /// (useful for deterministic `0%` vs `100%` GPU hit parity checks on `Q4FF`/`VQFF` models).
    pub fn warm_all_slab_experts_into_gpu_cache(&mut self) -> Result<usize, String> {
        let cap = self.gpu.vq_cache_global_capacity();
        if cap == 0 {
            return Ok(0);
        }
        let num_layers = self.gpu.header().num_layers as usize;
        let experts_per_layer = self.gpu.header().experts_per_layer as usize;
        let reader = self
            .slab_store
            .acquire_reader()
            .map_err(|e| format!("slab_store.acquire_reader failed: {e}"))?;
        let Some(gen) = reader.generation() else {
            return Ok(0);
        };
        let mut uploaded_count = 0usize;
        'outer: for l in 0..num_layers {
            for eid in 0..experts_per_layer {
                if uploaded_count >= cap {
                    break 'outer;
                }
                let eid_u32 = eid as u32;
                if self.gpu.has_hot_expert(l, eid_u32) || self.gpu.has_cached_vq_expert(l, eid_u32) {
                    continue;
                }
                if let Some((_sub, cold_slice)) = gen.layer_expert_slice(l, eid_u32) {
                    let ok = if is_cold_expert_q4_ffn_slice(cold_slice) {
                        self.gpu
                            .evict_or_upload_q4_expert_global(
                                &mut *self.cortex,
                                l,
                                eid_u32,
                                cold_slice,
                                1,
                                None,
                            )
                            .map_err(|e| format!("warm Q4 cache upload failed: {e}"))?
                    } else {
                        self.gpu
                            .evict_or_upload_vq_expert_global(
                                &mut *self.cortex,
                                l,
                                eid_u32,
                                cold_slice,
                                1,
                                None,
                            )
                            .map_err(|e| format!("warm VQ cache upload failed: {e}"))?
                    };
                    if ok {
                        self.wtinylfu.mark_boot_resident(l, eid);
                        uploaded_count += 1;
                    }
                }
            }
        }
        Ok(uploaded_count)
    }

    /// Active runtime `--vram-headroom-pct` free-VRAM safety floor percentage (`>= 12.0`).
    #[must_use]
    pub const fn vram_headroom_pct(&self) -> f64 {
        self.vram_headroom_pct
    }

    /// Update runtime `--vram-headroom-pct` floor (clamped fail-closed to `[12.0, 90.0]`).
    pub fn set_vram_headroom_pct(&mut self, pct: f64) {
        self.vram_headroom_pct = clamp_vram_headroom_pct(pct);
    }

    /// Whether the active `DHSLAB02` generation is served via file-backed `ReadOnlyFileMmap`.
    #[must_use]
    pub fn is_slab_file_backed(&self) -> bool {
        self.slab_store
            .acquire_reader()
            .ok()
            .and_then(|r| r.generation().map(|g| g.is_file_backed()))
            .unwrap_or(false)
    }

    /// Dynamic global VQ slot capacity for `active_chunks` computed from `ModelArchSpec` dimensions
    /// (`0` hardcoded `40L`/`256E`/`28`-slot constants).
    #[must_use]
    pub fn planned_global_vq_slots(&self, active_chunks: usize) -> usize {
        let num_layers = self.gpu.header().num_layers as usize;
        let experts_per_layer = self.gpu.header().experts_per_layer as usize;
        let static_hot = (0..num_layers)
            .map(|l| self.gpu.hot_experts_in_layer(l))
            .min()
            .unwrap_or(0);
        chunks_to_global_vq_slots_dynamic(
            active_chunks,
            num_layers,
            experts_per_layer,
            static_hot,
            self.vq_slot_bytes,
        )
    }

    /// Dynamic static-hot expert count per layer computed from live free VRAM & topology.
    #[must_use]
    pub fn recommended_static_hot_experts(&mut self) -> usize {
        let (total_mib, free_mib, _) = self.query_effective_free_vram_mib();
        static_hot_experts_dynamic(
            total_mib,
            free_mib,
            self.vram_headroom_pct,
            self.vq_slot_bytes,
            self.gpu.header().num_layers as usize,
            self.gpu.header().experts_per_layer as usize,
        )
    }

    /// Clear cached multi-turn [`PrefixStateSnapshot`] entries (including pinned roots and parked session).
    pub fn clear_prefix_cache(&mut self) {
        self.radix_cache.clear_all();
        self.conversation_park.clear();
        self.last_main_turn_checkpoint = None;
        self.last_prefix_match_tier = None;
        self.cached_vision_embed = None;
        self.cached_multimodal_prefix = None;
        self.has_image_prefix = false;
        self.handoff_tainted = false;
        self.last_turn_tainted = false;
        self.imported_handoff_tokens = None;
    }

    /// Number of currently cached multi-turn [`PrefixStateSnapshot`] entries in the 5-Tier Radix Trie.
    #[must_use]
    pub fn prefix_cache_len(&self) -> usize {
        self.radix_cache_stats().checkpoint_count
    }

    /// Detailed telemetry for the 5-Tier Hybrid Radix Trie & `256-Token` Content-Addressed Block Store.
    #[must_use]
    pub fn radix_cache_stats(&self) -> RadixCacheStats {
        self.radix_cache.stats()
    }

    /// Most recent 5-Tier Radix cache tier hit on the last turn (`None` on cold miss).
    #[must_use]
    pub const fn last_prefix_match_tier(&self) -> Option<RadixMatchTier> {
        self.last_prefix_match_tier
    }

    /// Reclaim non-pinned RAM prefix checkpoints while keeping `100%` of `pinned_immutable_root` entries.
    pub fn soft_reclaim_prefix_cache(&mut self) -> usize {
        let evicted = self.radix_cache.soft_reclaim();
        let count = evicted.len();
        self.spill_evicted_entries_to_nvme(evicted);
        count
    }

    /// Configure `COLI_PARK` thresholds (`min_tokens`, `max_short_gen`).
    pub fn set_park_config(&mut self, config: ParkConfig) {
        self.conversation_park.set_config(config);
    }

    /// Inspect active `COLI_PARK` state: `(is_parked, parked_tokens_len, overwritten_prefix_rows)`.
    #[must_use]
    pub fn park_status(&self) -> (bool, usize, usize) {
        (
            self.conversation_park.is_parked(),
            self.conversation_park.parked_len(),
            self.conversation_park.overwritten_prefix_rows(),
        )
    }

    /// Explicitly enable identity-checked ancestor-superseding NVMe spillover inside `dir`.
    pub fn enable_radix_spillover_dir(&mut self, dir: PathBuf) -> Result<(), RadixStoreError> {
        self.radix_spill_store = Some(NvmeRadixSpilloverStore::open(dir)?);
        Ok(())
    }

    /// Persist the deepest `pinned_immutable_root` checkpoint to `<dir>/.dh_root.bin` (`M24`).
    pub fn save_pinned_root_to_dir(
        &mut self,
        dir: &Path,
    ) -> Result<(PathBuf, SessionPeekHeader), RadixStoreError> {
        if !handoff_allows_clean_persistence(
            ProviderOrigin::LocalAirGapped,
            TaintLevel::Clean,
            self.is_handoff_tainted(),
        ) {
            return Err(RadixStoreError::InvalidHeaderField(
                "tainted_session_cannot_pin_clean_root",
            ));
        }
        let fp = self.gpu.model_fingerprint_crc32c();
        let Some((tokens, cp)) = self.radix_cache.find_pinned_root(fp, false) else {
            return Err(RadixStoreError::InvalidHeaderField(
                "no_pinned_immutable_root_in_ram",
            ));
        };
        let snap = cp.state.clone();
        let last_b = cp.last_batch_len;
        let clean_len = tokens.len();
        save_pinned_root(dir, &snap, clean_len, last_b, false, &mut self.radix_tbw_guard)
    }

    /// Load `<dir>/.dh_root.bin` via `1 KB` `session_peek` validation and pin it into RAM (`M24`).
    pub fn load_pinned_root_from_dir(
        &mut self,
        dir: &Path,
    ) -> Result<SessionPeekHeader, RadixStoreError> {
        let fp = self.gpu.model_fingerprint_crc32c();
        let kv_mode = self.gpu.kv_quant_mode();
        let (hdr, snap) = load_pinned_root(dir, fp, kv_mode)?;
        let tokens = snap.token_ids.clone();
        let opts = RadixInsertOptions {
            model_fingerprint_crc32c: fp,
            tainted: hdr.tainted,
            last_batch_len: hdr.last_batch_len as usize,
            pinned_immutable_root: true,
            is_pre_answer: false,
            tool_args_json: None,
            session_id: Some("pinned-root".to_owned()),
            state_bytes: hdr.state_bytes as usize,
        };
        let (_, evicted) = self.radix_cache.insert(&tokens, snap, opts);
        self.spill_evicted_entries_to_nvme(evicted);
        Ok(hdr)
    }

    /// Manually park the most recent main-turn checkpoint into `COLI_PARK` (`M23`).
    pub fn park_last_main_turn(&mut self) -> Result<(), ParkError> {
        let Some(ref main_cp) = self.last_main_turn_checkpoint else {
            return Err(ParkError::EmptyParkTokens);
        };
        let fp = self.gpu.model_fingerprint_crc32c();
        let layout_sig = self.park_layout_signature();
        let mtp_bytes = main_cp
            .snapshot
            .mtp_companion
            .as_ref()
            .and_then(|c| encode_mtp_companion(c).ok());
        self.conversation_park.park(ParkRequest {
            parked_tokens: main_cp.tokens.clone(),
            backed_up_prefix_rows: None,
            model_fingerprint_crc32c: fp,
            layout_signature: layout_sig,
            tainted: main_cp.tainted,
            last_batch_len: main_cp.last_batch_len,
            recurrent_state: main_cp.snapshot.clone(),
            mtp_companion_state: mtp_bytes,
        })
    }

    /// Sample live host PSI, `/proc/meminfo`, GPU `cuMemGetInfo`, and `idle_secs` into [`ReclaimSignals`].
    #[must_use]
    pub fn read_reclaim_signals(&mut self, idle_secs: f64) -> ReclaimSignals {
        let psi_mem_some_avg10 = read_live_linux_psi()
            .map(|(_cpu, mem)| mem.some_avg10)
            .unwrap_or(0.0);
        let (mem_total_mib, mem_available_mib) = read_host_meminfo_mib();
        let (vram_total_mib, vram_free_mib, _) = self.query_effective_free_vram_mib();
        ReclaimSignals {
            psi_mem_some_avg10,
            mem_available_mib,
            mem_total_mib,
            vram_free_mib,
            vram_total_mib,
            idle_secs,
            headroom_pct: self.vram_headroom_pct,
        }
    }

    /// Evaluate pure [`BackgroundReclaimPolicy`] against live host/GPU telemetry.
    #[must_use]
    pub fn evaluate_background_reclaim(
        &mut self,
        policy: &BackgroundReclaimPolicy,
        idle_secs: f64,
    ) -> ReclaimDecision {
        let sig = self.read_reclaim_signals(idle_secs);
        policy.evaluate(&sig, self.gpu.vq_cache_active_chunks())
    }

    /// Resident daemon warm-cache-preserving background evaluation (`180 s` pressure-gated):
    /// preserves 100% of warm GPU VQ/Q4 expert chunks and warm PLE slots across `180 s+` idle
    /// pauses unless real VRAM deficit (`< max(12%, 768 MiB)`), active external VRAM lease, or
    /// host PSI/RAM pressure exists.
    #[must_use]
    pub fn evaluate_resident_background_reclaim(
        &mut self,
        policy: &BackgroundReclaimPolicy,
        idle_secs: f64,
        active_vram_leases: usize,
    ) -> ReclaimDecision {
        let sig = self.read_reclaim_signals(idle_secs);
        evaluate_resident_idle_reclaim(
            policy,
            &sig,
            self.gpu.vq_cache_active_chunks(),
            active_vram_leases,
        )
    }

    /// Lightweight idle page-cache drop: reclaims cold `DHSLAB02` file-backed mmap pages via
    /// `MADV_DONTNEED` without evicting warm GPU VQ chunks, MTP VQ chunks, prefix snapshots, or
    /// warm `DHPLE001` RAM slots.
    pub fn reclaim_cold_slab_pages(&mut self) -> Result<BackgroundReclaimReport, String> {
        let dec = ReclaimDecision {
            release_vram_chunks: false,
            madvise_slab_dontneed: true,
            ple_target_mib: None,
            reason: "idle_slab_reclaim",
        };
        self.apply_background_reclaim(&dec)
    }

    /// Execute a [`ReclaimDecision`]: (1) `cuMemFree` dynamic GPU VQ chunks to `0`, (2) `MADV_DONTNEED`
    /// + `POSIX_FADV_DONTNEED` on active `DHSLAB02` mappings, and (3) shrink `DHPLE001` RAM cache.
    pub fn apply_background_reclaim(
        &mut self,
        dec: &ReclaimDecision,
    ) -> Result<BackgroundReclaimReport, String> {
        let vq_before = self.gpu.vq_cache_active_chunks();
        let mut slab_reclaimed = false;

        if dec.release_vram_chunks {
            if vq_before > 0 {
                self.gpu
                    .resize_vq_expert_cache_chunks(&mut *self.cortex, 0)
                    .map_err(|e| format!("background resize_vq_expert_cache_chunks(0) failed: {e}"))?;
                self.h_gpu_ema = 0.50;
                self.slab_miss_gate.observe_ratio(0.50);
            }
            if let Some(mtp) = self.mtp_gpu.as_mut() {
                if mtp.vq_cache_active_chunks() > 0 {
                    let _ = mtp.resize_vq_expert_cache_chunks(&mut *self.cortex, 0);
                }
            }
            if dec.reason == "idle_background_reclaim" || dec.reason == "explicit_ipc_reclaim" {
                self.was_idle_reclaimed = true;
            }
        }

        if dec.madvise_slab_dontneed {
            slab_reclaimed = self
                .slab_store
                .reclaim_active_cold_pages()
                .map_err(|e| format!("reclaim_active_cold_pages failed: {e}"))?;
            if let Some(ref m_store) = self._mtp_slab_store {
                let _ = m_store.reclaim_active_cold_pages();
            }
            if dec.reason == "explicit_ipc_reclaim" {
                self.radix_cache.clear_all();
                self.conversation_park.clear();
                self.last_main_turn_checkpoint = None;
            } else if dec.reason == "psi_critical_clamp" || dec.reason.contains("ram") {
                let _ = self.soft_reclaim_prefix_cache();
            }
        }

        if let Some(target_mib) = dec.ple_target_mib {
            if let Some(ref mut worker) = self.ple_worker {
                if let Some(res) = worker.with_store_mut(|ple| {
                    ple.resize_to_budget_mib(target_mib).map_err(|e| {
                        format!("PleDirectStore::resize_to_budget_mib({target_mib}) failed: {e}")
                    })
                }) {
                    let _ = res?;
                }
                self.ple_needs_wake_expand = true;
            }
        }

        let (_, vram_free_mib, floor_mib) = self.query_effective_free_vram_mib();
        self.last_vram_free_mib = vram_free_mib;
        self.last_vram_floor_mib = floor_mib;
        let (_, mem_available_mib) = read_host_meminfo_mib();
        let (ple_slots_after, ple_bytes_after) = self
            .ple_worker
            .as_ref()
            .and_then(|w| w.with_store(|p| (p.active_cache_slots(), p.allocated_cache_bytes())))
            .unwrap_or((0, 0));
        let mtp_vq_chunks_after = self
            .mtp_gpu
            .as_ref()
            .map_or(0, HotGpuModelRuntime::vq_cache_active_chunks);

        Ok(BackgroundReclaimReport {
            triggered: dec.release_vram_chunks
                || dec.madvise_slab_dontneed
                || dec.ple_target_mib.is_some(),
            reason: dec.reason,
            vq_chunks_before: vq_before,
            vq_chunks_after: self.gpu.vq_cache_active_chunks(),
            mtp_vq_chunks_after,
            slab_reclaimed,
            ple_slots_after,
            ple_bytes_after,
            vram_free_mib,
            mem_available_mib,
        })
    }

    /// Immediately reclaim dynamic VRAM VQ chunks, cold slab page cache, prefix cache, and PLE RAM.
    pub fn reclaim_memory_now(&mut self) -> Result<BackgroundReclaimReport, String> {
        let dec = ReclaimDecision {
            release_vram_chunks: true,
            madvise_slab_dontneed: true,
            ple_target_mib: Some(0.0),
            reason: "explicit_ipc_reclaim",
        };
        self.apply_background_reclaim(&dec)
    }

    /// Wake recovery executed at turn entry BEFORE entering the zero-alloc token hot loop:
    /// re-expands `PleDirectStore` to its active RAM budget and restores idle-reclaimed GPU VQ chunks
    /// so `Qwen3.6` and `Qwen4` recover full `90+ tok/s` throughput cleanly (`0` OOM).
    pub fn prepare_for_turn_wake(&mut self) -> Result<(), String> {
        if self.ple_needs_wake_expand {
            if let Some(ref mut worker) = self.ple_worker {
                let (ram_total_mib, ram_avail_mib) = read_host_meminfo_mib();
                let fixed_rss_mib = 1024.0;
                let used_other_mib = (ram_total_mib - ram_avail_mib - fixed_rss_mib).max(0.0);
                let dec = PleRamCachePolicy::compute_budget(
                    ram_total_mib,
                    fixed_rss_mib,
                    used_other_mib,
                );
                if let Some(res) = worker.with_store_mut(|ple| {
                    ple.resize_to_budget_mib(dec.budget_mib).map_err(|e| {
                        format!(
                            "PleDirectStore wake resize_to_budget_mib({:.1}) failed: {e}",
                            dec.budget_mib
                        )
                    })
                }) {
                    let _ = res?;
                }
            }
            self.ple_needs_wake_expand = false;
        }
        if self.mtp_total_cold_experts > 0
            && self.mtp_gpu.as_ref().is_some_and(|m| m.vq_cache_active_chunks() == 0)
        {
            let (_, free_mib, floor_mib) = self.query_effective_free_vram_mib();
            if free_mib > floor_mib + 128.0 {
                if let Some(mtp) = self.mtp_gpu.as_mut() {
                    let _ = mtp.resize_vq_expert_cache_chunks(&mut *self.cortex, 1);
                }
            }
        }
        if self.was_idle_reclaimed {
            let cap = self.vq_max_chunks_cap;
            let _ = self.sync_elastic_vq_cache_vram(cap)?;
            self.was_idle_reclaimed = false;
        }
        Ok(())
    }

    /// Query live `(vram_total_mib, effective_free_mib, floor_mib)` accounting for any simulated
    /// external VRAM offset on `SimFallback` and runtime `--vram-headroom-pct`.
    #[must_use]
    pub fn query_effective_free_vram_mib(&mut self) -> (f64, f64, f64) {
        let total_mib = self.cortex.device_caps().total_vram_bytes as f64 / (1024.0 * 1024.0);
        let raw_free = self.cortex.query_free_vram_bytes();
        let eff_free = raw_free.saturating_sub(self.simulated_external_vram_bytes);
        let free_mib = eff_free as f64 / (1024.0 * 1024.0);
        let floor_mib = compute_free_vram_floor_mib_pct(total_mib, self.vram_headroom_pct);
        (total_mib, free_mib, floor_mib)
    }

    /// Clause 8/13 & v3.7 elastic VRAM monitor: query live free VRAM, enforce the configured
    /// active VRAM cap (default `12.0%` headroom => `<= 88%` active VRAM; `<= 50%` opt-in) with
    /// automatic `15%` active-floor pressure retreat under external GPU app contention via
    /// [`plan_elastic_chunks_v37`], and immediately release `64 MiB` chunks in `1` turn on
    /// pressure or smoothly re-expand by up to `max_expand_per_turn` chunks on slack.
    pub fn sync_elastic_vq_cache_vram(
        &mut self,
        max_expand_per_turn: usize,
    ) -> Result<(usize, isize), String> {
        let (total_mib, free_mib, floor_mib) = self.query_effective_free_vram_mib();
        let cur_chunks = self.gpu.vq_cache_active_chunks();
        let num_layers = self.gpu.header().num_layers as usize;
        let experts_per_layer = self.gpu.header().experts_per_layer as usize;
        let static_hot = (0..num_layers)
            .map(|l| self.gpu.hot_experts_in_layer(l))
            .min()
            .unwrap_or(0);
        let allocated_mib = (self.cortex.allocated_device_bytes() as f64) / (1024.0 * 1024.0);
        let elastic_mib = (cur_chunks as f64) * 64.0;
        let fixed_spine_mib = (allocated_mib - elastic_mib).max(0.0);
        let v37_dec = plan_elastic_chunks_v37(&ElasticVramPlanInput {
            vram_total_mib: total_mib,
            vram_free_mib: free_mib,
            fixed_spine_mib,
            headroom_pct: self.vram_headroom_pct,
            current_chunks: cur_chunks,
            max_expand_per_turn,
            num_layers,
            experts_per_layer,
            static_hot_per_layer: static_hot,
            bytes_per_expert: self.vq_plan_bytes_per_expert,
        });
        let target_chunks = v37_dec.next_chunks.min(self.vq_max_chunks_cap);
        if target_chunks != cur_chunks {
            self.gpu
                .resize_vq_expert_cache_chunks(&mut *self.cortex, target_chunks)
                .map_err(|e| {
                    format!("resize_vq_expert_cache_chunks({target_chunks}) failed: {e}")
                })?;
        }
        let actual_chunks = self.gpu.vq_cache_active_chunks();
        let actual_delta = (actual_chunks as isize) - (cur_chunks as isize);
        if actual_delta < 0 {
            self.turn_vram_shrink_chunks =
                self.turn_vram_shrink_chunks.saturating_add((-actual_delta) as usize);
        } else if actual_delta > 0 {
            self.turn_vram_grow_chunks =
                self.turn_vram_grow_chunks.saturating_add(actual_delta as usize);
        }
        let (_, post_free_mib, _) = self.query_effective_free_vram_mib();
        self.last_vram_free_mib = post_free_mib;
        self.last_vram_floor_mib = floor_mib;
        self.vram_pressure =
            (post_free_mib < floor_mib) || (actual_delta < 0) || v37_dec.pressure_retreat_active;
        Ok((actual_chunks, actual_delta))
    }

    /// Release lazy-loaded `27L ViT` (`VisionGpuModelRuntime`) immediately on text-only turns
    /// (`0 B` VRAM leak) and return `Ok(true)` if VRAM was freed.
    pub fn release_vision_if_loaded(&mut self) -> Result<bool, String> {
        if let Some(mut vis) = self.vision.take() {
            vis.release(&mut *self.cortex)
                .map_err(|e| format!("VisionGpuModelRuntime::release failed: {e}"))?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Install or clear an optional compact `16 B` GPU sampler provider (eliminates the `1 MiB`
    /// `FullLogits` DtoH copy and host masking/entropy scan on `T > 0` `M = 1` decode steps).
    pub fn set_compact_sampler_provider(
        &mut self,
        provider: Option<Box<dyn CompactGpuSamplerProvider>>,
    ) {
        self.compact_sampler_provider = provider;
    }

    /// Number of `FullLogits`/`BatchLogits` DtoH copies executed during the most recent turn.
    #[must_use]
    pub const fn turn_full_logits_dtoh_copies(&self) -> u64 {
        self.turn_full_logits_dtoh_copies
    }

    /// Number of compact `16 B` GPU sampler steps executed during the most recent turn (`0` `FullLogits` copy).
    #[must_use]
    pub const fn turn_compact_sampler_hits(&self) -> u64 {
        self.turn_compact_sampler_hits
    }

    /// Access the underlying persistent [`ColdExpertWorkerPool`].
    #[must_use]
    pub fn cold_pool(&self) -> &Arc<ColdExpertWorkerPool> {
        &self.cold_pool
    }

    /// Forward live CPU PSI `some` percentage (`>= 20%` yields cold-pool spin-waits and throttles
    /// active workers down to `max(1, physical_cores - 2)`).
    pub fn set_cpu_psi_pct(&self, cpu_some_pct: f64) {
        self.cold_pool.set_cpu_psi_pct(cpu_some_pct);
        if let Some(ref mtp_pool) = self.mtp_cold_pool {
            mtp_pool.set_cpu_psi_pct(cpu_some_pct);
        }
    }

    /// Inspect active Q2 [`ThinkingBudgetScheduler`] state.
    #[must_use]
    pub const fn thinking_budget(&self) -> &ThinkingBudgetScheduler {
        &self.thinking_budget
    }

    /// Replace the Q2 [`ThinkingBudgetScheduler`] configuration (sanitized fail-closed).
    pub fn set_thinking_budget_config(&mut self, cfg: ThinkingBudgetConfig) {
        self.thinking_budget = ThinkingBudgetScheduler::new(cfg);
    }

    /// Inspect active Q2 [`UncertaintyTopKController`] state.
    #[must_use]
    pub const fn uncertainty_top_k(&self) -> &UncertaintyTopKController {
        &self.uncertainty_top_k
    }

    /// Download the last single-token hidden vector `[hidden_dim]` from VRAM (for `0`-ULP
    /// determinism verification).
    pub fn download_last_hidden(&mut self, out_hidden: &mut [f32]) -> Result<(), String> {
        let mut refs: [&mut [f32]; 1] = [out_hidden];
        self.gpu
            .download_hidden_batch_on_device(&mut *self.cortex, 1, &mut refs)
            .map_err(|e| format!("download_hidden_batch_on_device failed: {e}"))
    }

    #[must_use]
    pub fn tokenizer(&self) -> &TokenizerCodec {
        &self.tokenizer
    }

    #[must_use]
    pub fn staging_ring(&self) -> &CoalescingWriteStagingRing {
        &self.staging_ring
    }

    #[must_use]
    pub fn sensory_ring(&self) -> &VolatileSensoryRing {
        &self.sensory_ring
    }

    #[must_use]
    pub const fn position(&self) -> usize {
        self.pos
    }

    #[must_use]
    pub const fn has_vision_encoder(&self) -> bool {
        self.vision.is_some() || self.vision_path.is_some()
    }

    #[must_use]
    pub fn vision_gpu_upload_bytes(&self) -> usize {
        self.vision.as_ref().map_or(0, VisionGpuModelRuntime::gpu_upload_bytes)
    }

    fn ensure_vision_loaded(&mut self) -> Result<(), String> {
        if self.vision.is_some() {
            return Ok(());
        }
        let Some(vis_path) = self.vision_path.clone() else {
            return Err(
                "image provided but model.daehan-vis was not found in model directory".to_owned(),
            );
        };
        // Pre-shrink elastic VQ chunks if needed so `VisionGpuModelRuntime` loads with `0` OOM
        // while respecting the Clause 8 `12%` free-VRAM safety floor.
        let vis_mib = (self.vision_file_bytes as f64) / (1024.0 * 1024.0);
        let (total_mib, free_mib, _) = self.query_effective_free_vram_mib();
        let cur_chunks = self.gpu.vq_cache_active_chunks();
        let num_layers = self.gpu.header().num_layers as usize;
        let experts_per_layer = self.gpu.header().experts_per_layer as usize;
        let static_hot = (0..num_layers)
            .map(|l| self.gpu.hot_experts_in_layer(l))
            .min()
            .unwrap_or(0);
        let (safe_chunks, _) = plan_elastic_chunks_dynamic(
            total_mib,
            (free_mib - vis_mib - 64.0).max(0.0),
            self.vram_headroom_pct,
            cur_chunks,
            0,
            num_layers,
            experts_per_layer,
            static_hot,
            self.vq_plan_bytes_per_expert,
        );
        let safe_chunks = safe_chunks.min(self.vq_max_chunks_cap);
        if safe_chunks < cur_chunks {
            let _ = self
                .gpu
                .resize_vq_expert_cache_chunks(&mut *self.cortex, safe_chunks)
                .map_err(|e| format!("pre-vision VQ cache shrink failed: {e}"))?;
        }
        let mut v = VisionGpuModelRuntime::load_from_file(&mut *self.cortex, &vis_path)
            .map_err(|e| format!("VisionGpuModelRuntime::load_from_file failed: {e}"))?;
        if v.header().out_hidden_size != self.gpu.header().hidden_dim {
            let out_h = v.header().out_hidden_size;
            let _ = v.release(&mut *self.cortex);
            return Err(format!(
                "vision out_hidden_size ({out_h}) != text hidden_dim ({})",
                self.gpu.header().hidden_dim
            ));
        }
        self.vision = Some(v);
        let _ = self.sync_elastic_vq_cache_vram(0)?;
        Ok(())
    }

    #[must_use]
    pub fn power_state(&self) -> GpuPowerState {
        self.cortex.power_state()
    }

    #[must_use]
    pub fn resident_vram_bytes(&self) -> u64 {
        self.cortex.resident_vram_bytes()
    }

    #[must_use]
    pub const fn total_hot_expert_evals(&self) -> u64 {
        self.total_hot_expert_evals
    }

    #[must_use]
    pub const fn total_cold_expert_evals(&self) -> u64 {
        self.total_cold_expert_evals
    }

    #[must_use]
    pub const fn last_pipeline_ms(&self) -> f64 {
        self.last_pipeline_ms
    }

    #[must_use]
    pub const fn lookahead_policy(&self) -> &AdaptiveLookaheadPolicy {
        &self.lookahead_policy
    }

    /// Atomically hot-swap a verified `DHSLEEP1` generation (`target_layer_idx + 1 == num_layers`)
    /// into the engine without mutating any base `DHHOT002`/`DHSLAB02`/`DHVIS001` weights or KV state.
    pub fn hot_swap_sleep_generation(
        &mut self,
        gen: Arc<LoadedSleepGeneration>,
    ) -> Result<u64, String> {
        let model_layers = u32::from(self.gpu.header().num_layers);
        let model_hidden = self.gpu.header().hidden_dim;
        let hdr = gen.header();
        if hdr.model_num_layers != model_layers
            || hdr.target_layer_idx.checked_add(1) != Some(model_layers)
        {
            return Err(format!(
                "DHSLEEP1 zero-drift layer mismatch: bank targets layer {}/{} but model has {} layers",
                hdr.target_layer_idx, hdr.model_num_layers, model_layers
            ));
        }
        if hdr.hidden_dim != model_hidden {
            return Err(format!(
                "DHSLEEP1 hidden_dim mismatch: bank has {} but model has {}",
                hdr.hidden_dim, model_hidden
            ));
        }
        let needed_rank = hdr.rank as usize;
        if self.sleep_scratch_inter.len() < needed_rank {
            self.sleep_scratch_inter.resize(needed_rank, 0.0);
        }
        self.radix_cache.clear_all();
        self.conversation_park.clear();
        self.last_main_turn_checkpoint = None;
        Ok(self.sleep_store.hot_swap(gen))
    }

    #[must_use]
    pub fn sleep_generation(&self) -> Option<Arc<LoadedSleepGeneration>> {
        self.sleep_store.load_generation()
    }

    #[must_use]
    pub fn sleep_bank_telemetry(&self) -> SleepBankTelemetry {
        let model_num_layers = u32::from(self.gpu.header().num_layers);
        let snap = self.sleep_store.load_generation();
        SleepBankTelemetry {
            generation_epoch: snap.as_ref().map_or(0, |g| g.generation_epoch()),
            active_slots: snap.as_ref().map_or(0, |g| g.active_slots()),
            active_gen: snap.as_ref().map(|g| g.active_gen()),
            target_layer_idx: model_num_layers.saturating_sub(1),
            model_num_layers,
            total_sleep_micro_expert_hits: self.total_sleep_micro_expert_hits,
            turn_sleep_micro_expert_hits: self.turn_sleep_micro_expert_hits,
        }
    }

    #[must_use]
    pub fn last_final_post_norm(&self) -> &[f32] {
        &self.last_final_post_norm
    }

    /// Return the pre-allocated trace of all final-layer `post_norm` vectors captured across the
    /// current turn's prefill and decode steps: `(flat_slice, count, hidden_dim)`.
    #[must_use]
    pub fn turn_final_post_norms(&self) -> (&[f32], usize, usize) {
        let h_dim = self.gpu.header().hidden_dim as usize;
        let count = self.turn_post_norm_count;
        (&self.turn_post_norm_trace[..count * h_dim], count, h_dim)
    }

    #[must_use]
    pub const fn total_sleep_micro_expert_hits(&self) -> u64 {
        self.total_sleep_micro_expert_hits
    }

    #[must_use]
    pub const fn turn_sleep_micro_expert_hits(&self) -> u64 {
        self.turn_sleep_micro_expert_hits
    }

    /// Evaluate the 2-Stage Desktop GPU Sleep Power FSM (`P0` -> `P8` -> `DPMS-Off DeepSleep`,
    /// enforcing `0` `D3cold` while `scanout_active == true`).
    pub fn evaluate_idle_power_fsm(
        &mut self,
        idle_sec: f64,
        scanout_active: bool,
        deep_sleep_thresh_sec: f64,
    ) -> Result<PowerTransitionReport, String> {
        self.cortex
            .evaluate_power_transition(idle_sec, scanout_active, deep_sleep_thresh_sec)
            .map_err(|e| format!("evaluate_power_transition failed: {e}"))
    }

    /// Wake the GPU back into `P0` via 1-block PTX kick when needed (e.g., on `L3` sentinel surprise).
    pub fn wake_p0_if_needed(&mut self) -> Result<bool, String> {
        let rep = self
            .cortex
            .wake_p0_if_needed()
            .map_err(|e| format!("wake_p0_if_needed failed: {e}"))?;
        Ok(rep.p0_ptx_kick_fired)
    }

    /// Immediately zero volatile sensory buffer and block future sensory ingestion (`sensory-off`).
    pub fn engage_sensory_kill_switch(&mut self) {
        self.sensory_ring.engage_kill_switch();
    }

    fn clear_turn_bookkeeping(&mut self) {
        self.pos = 0;
        self.mrope_next_pos = 0;
        self.has_image_prefix = false;
        self.mtp_pos = 0;
        self.state_dirty = false;
        self.ple_prev_tok1 = self.ple_eos_id;
        self.ple_prev_tok2 = self.ple_eos_id;
        self.ple_seg_pos = 0;
        self.ple_hits = 0;
        self.ple_misses = 0;
        self.turn_mtp_draft_steps = 0;
        self.turn_mtp_proposed_drafts = 0;
        self.turn_mtp_accepted_drafts = 0;
        self.hybrid_gate.sam_rls.consec_zero = 0;
        self.hybrid_gate.mtp_rls.consec_zero = 0;
        self.last_cold_simd_backend = None;
        self.turn_hot_expert_evals = 0;
        self.turn_cold_expert_evals = 0;
        self.turn_sleep_micro_expert_hits = 0;
        self.turn_vram_shrink_chunks = 0;
        self.turn_vram_grow_chunks = 0;
        self.turn_spec_steps_m1 = 0;
        self.turn_spec_steps_m2 = 0;
        self.turn_spec_steps_m4 = 0;
        self.turn_spec_steps_m8 = 0;
        self.turn_spec_steps_m12 = 0;
        self.turn_spec_proposed_drafts = 0;
        self.turn_spec_accepted_drafts = 0;
        self.spec_accept_ema = DEFAULT_INITIAL_SPEC_ACCEPT_EMA;
        self.turn_full_logits_dtoh_copies = 0;
        self.turn_compact_sampler_hits = 0;
        for row in &mut self.last_layer_cold_experts {
            row.clear();
        }
        self.route_predictor.discard_speculative();
        self.thinking_budget.reset(false);
        self.uncertainty_top_k.reset();
        self.online_spec_gate.reset();
        self.online_spec_gate
            .set_max_batch_m(self.runtime_max_spec_width());
        self.turn_phase_timings = TurnPhaseTimings::default();
        self.last_routing_dispersion = 0.0;
        self.last_final_post_norm.fill(0.0);
        self.turn_post_norm_count = 0;
        self.committed_kv_tokens.clear();
        self.last_committed_src_m = 0;
        self.sam.clear();
        self.ridge_gate.consec_zero_accept = 0;
        self.sensory_ring.reset_episode_reflection();
    }

    /// Reset recurrent `DeltaNet` states, `GQA` KV caches, causal SAM drafter, and sequence position to `0`.
    pub fn reset_turn_state(&mut self) -> Result<(), String> {
        self.gpu
            .reset_state(&mut *self.cortex)
            .map_err(|e| format!("HotGpuModelRuntime::reset_state failed: {e}"))?;
        if let Some(mtp) = self.mtp_gpu.as_mut() {
            mtp.reset_state(&mut *self.cortex)
                .map_err(|e| format!("MTP reset_state failed: {e}"))?;
        }
        self.clear_turn_bookkeeping();
        Ok(())
    }

    /// Fast prefix-scoped state reset (`M01`/`M27`): zeroes recurrent DeltaNet state and ONLY the
    /// dirty `0..used_seq_len` prefix of GQA KV caches via GPU `cuMemsetD8Async_v2`, clearing all
    /// turn bookkeeping identically to [`Self::reset_turn_state`].
    pub fn reset_turn_state_prefix(&mut self, used_seq_len: usize) -> Result<(), String> {
        self.gpu
            .reset_state_prefix(&mut *self.cortex, used_seq_len)
            .map_err(|e| format!("HotGpuModelRuntime::reset_state_prefix failed: {e}"))?;
        let mtp_used = self.mtp_pos;
        if let Some(mtp) = self.mtp_gpu.as_mut() {
            if mtp_used > 0 {
                mtp.reset_state_prefix(&mut *self.cortex, mtp_used)
                    .map_err(|e| format!("MTP reset_state_prefix failed: {e}"))?;
            }
        }
        self.clear_turn_bookkeeping();
        Ok(())
    }

    /// Persist current [`UsageStats`] (`M17`) atomically to `<model_dir>/.dh_usage` (`0` mutations
    /// to `model.daehan-sleep`). Returns `Ok(false)` when usage tracking is inactive (dense model).
    pub fn save_usage_stats(&self) -> Result<bool, String> {
        let (Some(ref stats), Some(ref path)) = (&self.usage_stats, &self.usage_stats_path) else {
            return Ok(false);
        };
        let bytes = stats.to_dh_usage_bytes();
        let tmp = path.with_extension("dh_usage.tmp");
        fs::write(&tmp, &bytes).map_err(|e| format!("write {} failed: {e}", tmp.display()))?;
        if let Err(e) = fs::rename(&tmp, path) {
            let _ = fs::remove_file(&tmp);
            return Err(format!("rename {} -> {} failed: {e}", tmp.display(), path.display()));
        }
        Ok(true)
    }

    fn finish_usage_turn_and_persist(&mut self) {
        let Some(ref mut stats) = self.usage_stats else {
            return;
        };
        stats.record_conversation_end();
        self.active_conv_id = self.active_conv_id.saturating_add(1).max(1);
        let convs = stats.completed_convs();
        let should_persist = self.cortex.backend_kind() == CortexBackendKind::CudaDriver
            || self
                .usage_stats_path
                .as_ref()
                .is_some_and(|p| p.is_file());
        if should_persist && (convs == 1 || convs % 4 == 0) {
            let _ = self.save_usage_stats();
        }
    }

    /// Execute one autoregressive heterogeneous token forward pass (`0` hot-loop heap allocations).
    pub fn forward_token_logits(&mut self, token_id: u32) -> Result<&[f32], String> {
        let p = self.mrope_next_pos;
        let vocab_size = self.gpu.header().vocab_size as usize;
        let _ = self.forward_token_with_head_mode(
            token_id,
            [p, p, p],
            None,
            FinalHeadMode::FullLogits,
        )?;
        Ok(&self.logits[..vocab_size])
    }

    /// Execute a `0`-token `lm_head`-bypass batched (`M <= MAX_BATCH_M`) prefill over `text` and
    /// return the real final hidden state (`M27`). Skips redundant leading resets when GPU state
    /// is already clean and cleans up via prefix-scoped GPU memset so active chat state never leaks.
    pub fn embed_hidden_state(&mut self, text: &str) -> Result<Vec<f32>, String> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err("embed_hidden_state requires non-empty text".to_owned());
        }
        let tokens = self.tokenizer.encode(trimmed);
        if tokens.is_empty() {
            return Err("embed_hidden_state tokenizer produced 0 tokens".to_owned());
        }
        if tokens.len() >= self.gpu.max_seq_len() {
            return Err(format!(
                "embed_hidden_state input ({} tokens) exceeds max_seq_len ({})",
                tokens.len(),
                self.gpu.max_seq_len()
            ));
        }
        let _ = self
            .cortex
            .wake_p0_if_needed()
            .map_err(|e| format!("wake_p0_if_needed failed: {e}"))?;
        if self.state_dirty || self.pos != 0 {
            let dirty_pos = self.pos;
            if dirty_pos > 0 {
                self.reset_turn_state_prefix(dirty_pos)?;
            } else {
                self.reset_turn_state()?;
            }
        }
        let res = (|| -> Result<Vec<f32>, String> {
            let mut idx = 0usize;
            let mut last_batch_len = 1usize;
            while idx < tokens.len() {
                let batch_len = (tokens.len() - idx).min(MAX_BATCH_M);
                let mut pos_thws = [[0u32; 3]; MAX_BATCH_M];
                for m in 0..batch_len {
                    let tok_id = tokens[idx + m];
                    self.gpu
                        .begin_token_hidden(tok_id, &mut self.hidden_batch[m])
                        .map_err(|e| format!("begin_token_hidden(embed m={m}) failed: {e}"))?;
                    self.ple_batch_tokens[m] = tok_id;
                    let p = self.mrope_next_pos.saturating_add(m as u32);
                    pos_thws[m] = [p, p, p];
                }
                let out = self.forward_current_batch_with_head_mode(
                    batch_len,
                    &pos_thws[..batch_len],
                    None,
                    FinalHeadMode::SkipLmHead,
                )?;
                if batch_len > 1 {
                    self.gpu
                        .commit_speculative_deltanet_step_on_device(
                            &mut *self.cortex,
                            batch_len,
                            batch_len,
                        )
                        .map_err(|e| {
                            format!(
                                "commit_speculative_deltanet_step_on_device(embed m={batch_len}) failed: {e}"
                            )
                        })?;
                }
                self.advance_ple_context(&tokens[idx..idx + batch_len]);
                self.commit_final_layer_telemetry(batch_len, &out.sleep_hits_per_tok);
                self.last_routing_dispersion = out.mean_dispersions[batch_len - 1];
                self.pos += batch_len;
                self.committed_kv_tokens
                    .extend_from_slice(&tokens[idx..idx + batch_len]);
                self.last_committed_src_m = batch_len.saturating_sub(1);
                self.mrope_next_pos = self.mrope_next_pos.saturating_add(batch_len as u32);
                idx += batch_len;
                last_batch_len = batch_len;
            }
            let h_dim = self.gpu.header().hidden_dim as usize;
            let mut hidden = vec![0.0f32; h_dim];
            let last_m = last_batch_len - 1;
            self.gpu
                .download_hidden_slot_on_device(&mut *self.cortex, last_m, &mut hidden)
                .map_err(|e| {
                    format!("download_hidden_slot_on_device(slot={last_m}) failed: {e}")
                })?;
            Ok(hidden)
        })();
        let used_pos = self.pos.max(tokens.len());
        let _ = self.reset_turn_state_prefix(used_pos);
        res
    }

    /// Execute a batched (`1..=4` tokens) heterogeneous forward pass returning `[m_width * vocab_size]`
    /// logits (used to verify exact `M = 1` vs `M = 2..4` `W4` trunk + `Q4FF` MoE parity).
    pub fn forward_token_batch_logits(&mut self, token_ids: &[u32]) -> Result<&[f32], String> {
        let m_width = token_ids.len();
        if m_width == 0 || m_width > MAX_BATCH_M {
            return Err(format!(
                "forward_token_batch_logits expects 1..={MAX_BATCH_M} tokens, got {m_width}"
            ));
        }
        if self.pos.saturating_add(m_width) > self.gpu.max_seq_len() {
            return Err(format!(
                "sequence position {} + {m_width} exceeds max_seq_len {}",
                self.pos,
                self.gpu.max_seq_len()
            ));
        }
        let _ = self
            .cortex
            .wake_p0_if_needed()
            .map_err(|e| format!("wake_p0_if_needed failed: {e}"))?;
        let mut pos_thw = [[0u32; 3]; MAX_BATCH_M];
        for (m, &tok) in token_ids.iter().enumerate() {
            self.gpu
                .begin_token_hidden(tok, &mut self.hidden_batch[m])
                .map_err(|e| format!("begin_token_hidden(m={m}) failed: {e}"))?;
            self.ple_batch_tokens[m] = tok;
            let p = self.mrope_next_pos.saturating_add(m as u32);
            pos_thw[m] = [p, p, p];
        }
        let out = self.forward_current_batch_with_head_mode(
            m_width,
            &pos_thw[..m_width],
            None,
            FinalHeadMode::BatchLogits,
        )?;
        if m_width > 1 {
            self.gpu
                .commit_speculative_deltanet_step_on_device(&mut *self.cortex, m_width, m_width)
                .map_err(|e| {
                    format!("commit_speculative_deltanet_step_on_device(m={m_width}) failed: {e}")
                })?;
        }
        self.advance_ple_context(token_ids);
        self.commit_final_layer_telemetry(m_width, &out.sleep_hits_per_tok);
        self.last_routing_dispersion = out.mean_dispersions[m_width - 1];
        self.pos += m_width;
        self.mrope_next_pos = self.mrope_next_pos.saturating_add(m_width as u32);
        let vocab_size = self.gpu.header().vocab_size as usize;
        Ok(&self.batch_logits[..m_width * vocab_size])
    }

    /// Evaluate teacher-forced negative log-likelihood (and optional per-position `f32`
    /// log-probabilities over `valid_vocab_mask`) for an exact `token_ids` sequence (`M = 1`).
    pub fn eval_teacher_forced_tokens(
        &mut self,
        token_ids: &[u32],
        capture_log_probs: bool,
    ) -> Result<(f64, usize, Vec<Vec<f32>>), String> {
        if token_ids.len() < 2 {
            return Err("teacher-forced PPL eval requires at least 2 tokens".to_owned());
        }
        let max_len = self.gpu.max_seq_len();
        let eval_len = token_ids.len().min(max_len);
        if eval_len < 2 {
            return Err(format!(
                "max_seq_len ({max_len}) < 2 for teacher-forced eval"
            ));
        }
        self.prepare_for_turn_wake()?;
        self.reset_turn_state()?;
        let vocab_size = self.gpu.header().vocab_size as usize;
        let mut nll_sum = 0.0f64;
        let mut count = 0usize;
        let mut captured = if capture_log_probs {
            Vec::with_capacity(eval_len - 1)
        } else {
            Vec::new()
        };
        for t in 0..(eval_len - 1) {
            let p = self.mrope_next_pos;
            let _ = self.forward_token_with_head_mode(
                token_ids[t],
                [p, p, p],
                None,
                FinalHeadMode::FullLogits,
            )?;
            let mut lp_buf = if capture_log_probs {
                Vec::with_capacity(vocab_size)
            } else {
                Vec::new()
            };
            let nll = crate::ppl_eval::masked_log_softmax_f64_to_f32(
                &self.logits[..vocab_size],
                &self.valid_vocab_mask[..vocab_size],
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

    fn commit_final_layer_telemetry(&mut self, accepted_tau: usize, sleep_hits_per_tok: &[u64; MAX_BATCH_M]) {
        let h_dim = self.gpu.header().hidden_dim as usize;
        for m in 0..accepted_tau {
            self.last_final_post_norm[..h_dim]
                .copy_from_slice(&self.last_step_final_post_norms[m][..h_dim]);
            if self.turn_post_norm_count < MAX_TURN_ANCHOR_TRACE {
                let trace_off = self.turn_post_norm_count * h_dim;
                self.turn_post_norm_trace[trace_off..trace_off + h_dim]
                    .copy_from_slice(&self.last_step_final_post_norms[m][..h_dim]);
                self.turn_post_norm_count += 1;
            }
            let sh = sleep_hits_per_tok[m];
            if sh > 0 {
                self.turn_sleep_micro_expert_hits += sh;
                self.total_sleep_micro_expert_hits += sh;
            }
        }
    }

    fn forward_token_with_head_mode(
        &mut self,
        token_id: u32,
        pos_thw: [u32; 3],
        active_top_k_override: Option<usize>,
        head_mode: FinalHeadMode,
    ) -> Result<BatchForwardOutcome, String> {
        if self.pos >= self.gpu.max_seq_len() {
            return Err(format!(
                "sequence position {} reached max_seq_len {}",
                self.pos,
                self.gpu.max_seq_len()
            ));
        }
        let _ = self
            .cortex
            .wake_p0_if_needed()
            .map_err(|e| format!("wake_p0_if_needed failed: {e}"))?;
        self.gpu
            .begin_token_hidden(token_id, &mut self.hidden_batch[0])
            .map_err(|e| format!("begin_token_hidden failed: {e}"))?;
        self.ple_batch_tokens[0] = token_id;
        let out = self.forward_current_batch_with_head_mode(
            1,
            &[pos_thw],
            active_top_k_override,
            head_mode,
        )?;
        self.advance_ple_context(&[token_id]);
        self.commit_final_layer_telemetry(1, &out.sleep_hits_per_tok);
        self.last_routing_dispersion = out.mean_dispersions[0];
        self.pos += 1;
        self.committed_kv_tokens.push(token_id);
        self.last_committed_src_m = 0;
        let max_axis = pos_thw[0].max(pos_thw[1]).max(pos_thw[2]);
        if max_axis >= self.mrope_next_pos {
            self.mrope_next_pos = max_axis.saturating_add(1);
        }
        Ok(out)
    }

    /// Execute one heterogeneous forward step from a caller-provided hidden vector (e.g., visual
    /// patch embedding `[hidden_dim]`) at 3D interleaved `M-RoPE [11, 11, 10]` coordinate `pos_thw`.
    pub fn forward_hidden_logits(
        &mut self,
        hidden_in: &[f32],
        pos_thw: [u32; 3],
    ) -> Result<&[f32], String> {
        let vocab_size = self.gpu.header().vocab_size as usize;
        let _ = self.forward_hidden_with_head_mode(
            hidden_in,
            pos_thw,
            None,
            FinalHeadMode::FullLogits,
        )?;
        Ok(&self.logits[..vocab_size])
    }

    fn forward_hidden_with_head_mode(
        &mut self,
        hidden_in: &[f32],
        pos_thw: [u32; 3],
        active_top_k_override: Option<usize>,
        head_mode: FinalHeadMode,
    ) -> Result<BatchForwardOutcome, String> {
        let h_dim = self.gpu.header().hidden_dim as usize;
        if hidden_in.len() != h_dim {
            return Err(format!(
                "forward_hidden_logits hidden length {} != model hidden_dim {h_dim}",
                hidden_in.len()
            ));
        }
        if self.pos >= self.gpu.max_seq_len() {
            return Err(format!(
                "sequence position {} reached max_seq_len {}",
                self.pos,
                self.gpu.max_seq_len()
            ));
        }
        let _ = self
            .cortex
            .wake_p0_if_needed()
            .map_err(|e| format!("wake_p0_if_needed failed: {e}"))?;
        self.hidden_batch[0][..h_dim].copy_from_slice(hidden_in);
        let eos_tok = self.ple_eos_id;
        self.ple_batch_tokens[0] = eos_tok;
        let out = self.forward_current_batch_with_head_mode(
            1,
            &[pos_thw],
            active_top_k_override,
            head_mode,
        )?;
        self.advance_ple_context(&[eos_tok]);
        self.commit_final_layer_telemetry(1, &out.sleep_hits_per_tok);
        self.last_routing_dispersion = out.mean_dispersions[0];
        self.pos += 1;
        let max_axis = pos_thw[0].max(pos_thw[1]).max(pos_thw[2]);
        if max_axis >= self.mrope_next_pos {
            self.mrope_next_pos = max_axis.saturating_add(1);
        }
        Ok(out)
    }

    /// Execute a batched (`m_width in 1..=4`) heterogeneous 40-layer forward pass through the
    /// Clause 9 2D fused `Q24.40` (`i64`) cross-tier pipeline (`0 B` hot-loop heap allocation).
    ///
    /// Caller populates `self.hidden_batch[0..m_width]` before calling, and commits
    /// `commit_speculative_deltanet_step_on_device` + `pos` + `commit_final_layer_telemetry` after
    /// determining `accepted_tau in 1..=m_width`.
    fn forward_current_batch_with_head_mode(
        &mut self,
        m_width: usize,
        pos_thw_batch: &[[u32; 3]],
        active_top_k_override: Option<usize>,
        head_mode: FinalHeadMode,
    ) -> Result<BatchForwardOutcome, String> {
        if m_width == 0 || m_width > MAX_BATCH_M {
            return Err(format!("invalid batch m_width={m_width}"));
        }
        if self.pos.saturating_add(m_width) > self.gpu.max_seq_len() {
            return Err(format!(
                "sequence position {} + {m_width} exceeds max_seq_len {}",
                self.pos,
                self.gpu.max_seq_len()
            ));
        }

        let num_layers = self.gpu.header().num_layers as usize;
        let h_dim = self.gpu.header().hidden_dim as usize;
        let experts_per_layer = self.gpu.header().experts_per_layer as usize;
        let active_top_k = active_top_k_override
            .unwrap_or(self.gpu.header().active_top_k as usize)
            .clamp(1, experts_per_layer.min(MAX_ROUTER_TOP_K));

        // Step A: Upload batched initial hidden states and M-RoPE tables onto VRAM (`0 B` alloc).
        self.state_dirty = true;
        if let Some(ref mut usage) = self.usage_stats {
            usage.decay_n_tokens(m_width as u64);
        }
        let mut step_cold_misses: u32 = 0;
        let conv_id = self.active_conv_id;
        {
            let h_refs: [&[f32]; MAX_BATCH_M] =
                core::array::from_fn(|m| &self.hidden_batch[m][..h_dim]);
            self.gpu
                .begin_token_batch_on_device(
                    &mut *self.cortex,
                    &h_refs[..m_width],
                    &pos_thw_batch[..m_width],
                    m_width,
                )
                .map_err(|e| format!("begin_token_batch_on_device(m={m_width}) failed: {e}"))?;
        }

        // Step B: 40-layer single-path 2D fused `Q24.40` (`i64`) cross-tier pipeline (`0 B` alloc).
        self.promo_candidates.clear();
        let step_hot_before = self.turn_hot_expert_evals;
        let step_cold_before = self.turn_cold_expert_evals;
        let mut dispersion_sum = [0.0f32; MAX_BATCH_M];
        let mut sleep_hits_per_tok = [0u64; MAX_BATCH_M];
        let cap_global = self.gpu.vq_cache_global_capacity();
        let all_tokens_mask = (1u16 << m_width) - 1;
        let prof = self.profiling_enabled && head_mode != FinalHeadMode::SkipLmHead;
        if prof {
            self.turn_phase_timings.steps += 1;
        }

        let overlap_ple_l0 = self.gpu.ple_layer_idx() == Some(1) && self.ple_worker.is_some();
        let ple_tokens_copy = self.ple_batch_tokens;
        let ple_eos_copy = self.ple_eos_id;
        let ple_p1_copy = self.ple_prev_tok1;
        let ple_p2_copy = self.ple_prev_tok2;
        let ple_sp_copy = self.ple_seg_pos;

        for l in 0..num_layers {
            if self.gpu.ple_layer_idx() == Some(l) {
                if self.ple_worker.is_some() {
                    if !overlap_ple_l0 {
                        let eos = ple_eos_copy;
                        let mut p1 = ple_p1_copy;
                        let mut p2 = ple_p2_copy;
                        let mut sp = ple_sp_copy;
                        let mut hits = 0u64;
                        let mut misses = 0u64;
                        let emb_batch = &mut self.ple_emb_batch;
                        let worker = self.ple_worker.as_mut().expect("checked");
                        if let Some(res) = worker.with_store_mut(|ple_store| -> Result<(), String> {
                            for m in 0..m_width {
                                let tok = ple_tokens_copy[m];
                                let st = ple_store
                                    .lookup_token_ple_into(
                                        u64::from(tok),
                                        u64::from(p1),
                                        u64::from(p2),
                                        sp,
                                        &mut emb_batch[m],
                                    )
                                    .map_err(|e| {
                                        format!("PleDirectStore::lookup_token_ple_into failed: {e}")
                                    })?;
                                hits = hits.saturating_add(st.cache_hits as u64);
                                misses = misses.saturating_add(st.cache_misses as u64);
                                if tok == eos {
                                    p1 = eos;
                                    p2 = eos;
                                    sp = 0;
                                } else {
                                    p2 = p1;
                                    p1 = tok;
                                    sp = sp.saturating_add(1);
                                }
                            }
                            Ok(())
                        }) {
                            res?;
                        }
                        self.ple_hits = self.ple_hits.saturating_add(hits);
                        self.ple_misses = self.ple_misses.saturating_add(misses);
                    }
                    let ple_refs: [&[f32]; MAX_BATCH_M] =
                        core::array::from_fn(|m| &self.ple_emb_batch[m][..h_dim]);
                    self.gpu
                        .enqueue_ple_inject_batch_on_device(
                            &mut *self.cortex,
                            l,
                            &ple_refs[..m_width],
                            m_width,
                        )
                        .map_err(|e| format!("enqueue_ple_inject_batch_on_device failed: {e}"))?;
                }
            }
            let t0 = if prof { Some(Instant::now()) } else { None };
            // 1. Batched attention + residual + post-norm + i8 quant + router + GPU Top-K
            //    (`<= 144 B/tok` compact DtoH; `0` `8 KiB` `post_norm` DtoH on all-GPU layers!).
            //    On Layer 0 of PLE models (`ple_layer_idx == Some(1)`), overlap `DHPLE001`
            //    `O_DIRECT` + W-TinyLFU lookup concurrently on the persistent `PleOverlapWorker`
            //    thread (`0` per-step OS thread creation syscalls)!
            if l == 0 && overlap_ple_l0 {
                let job_gen = self
                    .ple_worker
                    .as_mut()
                    .expect("overlap_ple_l0 checked")
                    .submit_batch(
                        m_width,
                        ple_tokens_copy,
                        ple_eos_copy,
                        ple_p1_copy,
                        ple_p2_copy,
                        ple_sp_copy,
                    )?;
                let attn_res = self
                    .gpu
                    .run_layer_attn_and_router_topk_batch_on_device(
                        &mut *self.cortex,
                        l,
                        self.pos,
                        m_width,
                        active_top_k,
                        &mut self.topk_ids_batch,
                        &mut self.topk_weights_batch,
                        &mut self.dispersions_batch,
                    )
                    .map_err(|e| {
                        format!(
                            "run_layer_attn_and_router_topk_batch_on_device(l={l}, m={m_width}) failed: {e}"
                        )
                    });
                let ple_res = self
                    .ple_worker
                    .as_ref()
                    .expect("overlap_ple_l0 checked")
                    .wait_batch(job_gen, m_width, &mut self.ple_emb_batch);
                let (h_add, m_add) = ple_res?;
                self.ple_hits = self.ple_hits.saturating_add(h_add);
                self.ple_misses = self.ple_misses.saturating_add(m_add);
                attn_res?;
            } else {
                self.gpu
                    .run_layer_attn_and_router_topk_batch_on_device(
                        &mut *self.cortex,
                        l,
                        self.pos,
                        m_width,
                        active_top_k,
                        &mut self.topk_ids_batch,
                        &mut self.topk_weights_batch,
                        &mut self.dispersions_batch,
                    )
                    .map_err(|e| {
                        format!("run_layer_attn_and_router_topk_batch_on_device(l={l}, m={m_width}) failed: {e}")
                    })?;
            }
            if let Some(s) = t0 {
                self.turn_phase_timings.attn_router_ms += s.elapsed().as_secs_f64() * 1000.0;
            }

            // 2. Partition GPU-resident (Hot + Elastic VQ cache) vs CPU Cold misses and update
            //    global `W-TinyLFU` (`W = max(512, 8 * cap_global)`).
            //    Check the `40x256` residency bitmap first so all-resident token steps take the
            //    fast all-GPU path (`cold_mask` stays `0`) while preserving exact `W-TinyLFU` /
            //    hot-eval accounting.
            let mut cold_mask = 0u16;
            for m in 0..m_width {
                dispersion_sum[m] += self.dispersions_batch[m];
                self.gpu_experts_batch[m].clear();
                self.cold_experts_batch[m].clear();
                if self
                    .gpu
                    .all_routed_experts_resident(l, &self.topk_ids_batch[m][..active_top_k])
                {
                    for k_idx in 0..active_top_k {
                        let eid = self.topk_ids_batch[m][k_idx];
                        let weight = if self.virtual_moe_enabled {
                            1.0f32
                        } else {
                            self.topk_weights_batch[m][k_idx]
                        };
                        if let Some(ref mut usage) = self.usage_stats {
                            usage.record_hit(l, eid as usize, conv_id);
                        }
                        if !self.gpu.has_hot_expert(l, eid) {
                            let (eff_freq, did_decay) =
                                self.wtinylfu.record_route(l, eid as usize, cap_global);
                            if did_decay {
                                let tracker = &self.wtinylfu;
                                self.gpu.sync_all_vq_cache_slot_freqs(|la, e| {
                                    tracker.effective_freq(la, e as usize)
                                });
                            }
                            self.gpu.sync_vq_cache_slot_freq(l, eid, eff_freq);
                        }
                        self.gpu_experts_batch[m].push((eid, weight));
                        self.turn_hot_expert_evals += 1;
                        self.total_hot_expert_evals += 1;
                    }
                    continue;
                }
                for k_idx in 0..active_top_k {
                    let eid = self.topk_ids_batch[m][k_idx];
                    let weight = if self.virtual_moe_enabled {
                        1.0f32
                    } else {
                        self.topk_weights_batch[m][k_idx]
                    };
                    if (eid as usize) >= experts_per_layer {
                        continue;
                    }
                    if let Some(ref mut usage) = self.usage_stats {
                        usage.record_hit(l, eid as usize, conv_id);
                    }
                    if self.gpu.has_hot_expert(l, eid) {
                        self.gpu_experts_batch[m].push((eid, weight));
                        self.turn_hot_expert_evals += 1;
                        self.total_hot_expert_evals += 1;
                    } else {
                        let (eff_freq, did_decay) =
                            self.wtinylfu.record_route(l, eid as usize, cap_global);
                        if did_decay {
                            let tracker = &self.wtinylfu;
                            self.gpu.sync_all_vq_cache_slot_freqs(|la, e| {
                                tracker.effective_freq(la, e as usize)
                            });
                        }
                        if self.gpu.has_cached_vq_expert(l, eid) {
                            self.gpu.sync_vq_cache_slot_freq(l, eid, eff_freq);
                            self.gpu_experts_batch[m].push((eid, weight));
                            self.turn_hot_expert_evals += 1;
                            self.total_hot_expert_evals += 1;
                        } else {
                            self.cold_experts_batch[m].push((eid, weight));
                            cold_mask |= 1u16 << m;
                            if cap_global > 0
                                && self.promo_candidates.len() < self.promo_candidates.capacity()
                            {
                                self.promo_candidates.push((l, eid, eff_freq));
                            }
                        }
                    }
                }
            }

            // 3. Download `post_norm_batch[m]` strictly on-demand BEFORE launching GPU experts
            //    (the stream is already idle right after `router_topk_out` DtoH, so this takes
            //    ~5 us and enables 100% concurrent GPU/CPU MoE overlap in Steps 4–5!).
            let t_pn = if prof { Some(Instant::now()) } else { None };
            let is_final_layer = l + 1 == num_layers;
            let need_post_norm_mask = cold_mask | if is_final_layer { all_tokens_mask } else { 0 };
            if need_post_norm_mask != 0 {
                let mut pn_refs: [&mut [f32]; MAX_BATCH_M] =
                    self.post_norm_batch.each_mut().map(|v| &mut v[..h_dim]);
                self.gpu
                    .download_layer_post_norm_batch_on_demand(
                        &mut *self.cortex,
                        need_post_norm_mask,
                        &mut pn_refs[..m_width],
                    )
                    .map_err(|e| {
                        format!(
                            "download_layer_post_norm_batch_on_demand(l={l}, mask={need_post_norm_mask:#x}) failed: {e}"
                        )
                    })?;
            }
            if let Some(s) = t_pn {
                self.turn_phase_timings.post_norm_dtoh_ms += s.elapsed().as_secs_f64() * 1000.0;
            }

            // 4. Asynchronously enqueue Shared + 2D fused I8 Hot + 2D fused VQ165 GPU experts
            //    accumulating into strictly associative `Q24.40` (`i64`) on device (`0` sync),
            //    overlapping 100% concurrently with CPU ColdExpertWorkerPool below!
            let t_gpu = if prof { Some(Instant::now()) } else { None };
            {
                let gpu_refs: [&[(u32, f32)]; MAX_BATCH_M] =
                    core::array::from_fn(|m| self.gpu_experts_batch[m].as_slice());
                self.gpu
                    .enqueue_layer_gpu_experts_2d_q24_40_on_device(
                        &mut *self.cortex,
                        l,
                        m_width,
                        &gpu_refs[..m_width],
                        true,
                    )
                    .map_err(|e| {
                        format!(
                            "enqueue_layer_gpu_experts_2d_q24_40_on_device(l={l}, m={m_width}) failed: {e}"
                        )
                    })?;
            }
            if let Some(s) = t_gpu {
                self.turn_phase_timings.gpu_enqueue_ms += s.elapsed().as_secs_f64() * 1000.0;
            }

            // 4.5. Layer `l -> l+1` cold-expert CPU L3 prefetch overlapped with GPU execution,
            //      combining last-step cold history with M16 `WMP1` host router lookahead (`0 B` alloc).
            let mut routed_stack = [(0u32, 0.0f32); MAX_ROUTER_TOP_K];
            let last_m_idx = m_width - 1;
            let mut routed_n = 0usize;
            for k_idx in 0..active_top_k {
                let eid = self.topk_ids_batch[last_m_idx][k_idx];
                if (eid as usize) < experts_per_layer && routed_n < MAX_ROUTER_TOP_K {
                    routed_stack[routed_n] = (eid, self.topk_weights_batch[last_m_idx][k_idx]);
                    routed_n += 1;
                }
            }
            self.route_predictor
                .commit_layer_step(l, &routed_stack[..routed_n]);
            for m in 0..m_width {
                step_cold_misses =
                    step_cold_misses.saturating_add(self.cold_experts_batch[m].len() as u32);
            }
            if l + 1 < num_layers {
                self.wmp_prefetch_scratch.clear();
                for &eid in &self.last_layer_cold_experts[l + 1] {
                    if self.wmp_prefetch_scratch.len() < self.wmp_prefetch_scratch.capacity()
                        && !self.wmp_prefetch_scratch.contains(&eid)
                    {
                        self.wmp_prefetch_scratch.push(eid);
                    }
                }
                if self.route_predictor.is_lookahead_active() {
                    self.route_predictor.predict_next_layer_into(
                        l + 1,
                        MAX_ROUTER_TOP_K,
                        &mut self.wmp_pred_scratch,
                    );
                    for &eid in &self.wmp_pred_scratch {
                        if self.wmp_prefetch_scratch.len() >= self.wmp_prefetch_scratch.capacity() {
                            break;
                        }
                        if !self.gpu.has_hot_expert(l + 1, eid)
                            && !self.gpu.has_cached_vq_expert(l + 1, eid)
                            && !self.wmp_prefetch_scratch.contains(&eid)
                        {
                            self.wmp_prefetch_scratch.push(eid);
                        }
                    }
                }
                if !self.wmp_prefetch_scratch.is_empty() {
                    let _ = self.cold_pool.prefetch_next_layer_cold_experts_l3(
                        l + 1,
                        &self.wmp_prefetch_scratch,
                        65_536,
                    );
                }
            }
            if let Some(hist) = self.last_layer_cold_experts.get_mut(l) {
                hist.clear();
                for m in 0..m_width {
                    for &(eid, _) in &self.cold_experts_batch[m] {
                        if hist.len() < hist.capacity() && !hist.contains(&eid) {
                            hist.push(eid);
                        }
                    }
                }
            }

            // 5. Execute deduplicated union CPU cold misses in parallel into `Q24.40` (`i64`)
            //    concurrently with GPU Shared+Hot+VQ-Cached kernels (`0 B` alloc).
            let t_cold = if prof { Some(Instant::now()) } else { None };
            let mut host_mask = cold_mask;
            if cold_mask != 0 {
                let mut layer_cold_evals = 0u64;
                for m in 0..m_width {
                    if (cold_mask & (1u16 << m)) != 0 {
                        if self.slab_q4_quant.is_none() {
                            self.act_scales_batch[m] = quantize_row_symmetric_i8(
                                &self.post_norm_batch[m][..h_dim],
                                &mut self.act_i8_batch[m][..h_dim],
                            );
                        }
                        layer_cold_evals += self.cold_experts_batch[m].len() as u64;
                    } else {
                        self.act_scales_batch[m] = 1.0;
                    }
                }
                let cold_refs: [&[(u32, f32)]; MAX_BATCH_M] =
                    core::array::from_fn(|m| self.cold_experts_batch[m].as_slice());
                let mut q_refs: [&mut [i64]; MAX_BATCH_M] =
                    self.cold_q24_batch.each_mut().map(|v| &mut v[..h_dim]);
                let (simd_opt, _unique_swept, _clamps) = if self.slab_q4_quant.is_some() {
                    let pn_f32_refs: [&[f32]; MAX_BATCH_M] =
                        core::array::from_fn(|m| &self.post_norm_batch[m][..h_dim]);
                    self.cold_pool
                        .eval_layer_cold_experts_union_batch_q24_40_f32_into(
                            l,
                            m_width,
                            &cold_refs[..m_width],
                            &pn_f32_refs[..m_width],
                            &mut q_refs[..m_width],
                        )
                        .map_err(|e| {
                            format!(
                                "cold_pool.eval_layer_cold_experts_union_batch_q24_40_f32_into(l={l}, m={m_width}) failed: {e}"
                            )
                        })?
                } else {
                    let act_refs: [&[i8]; MAX_BATCH_M] =
                        core::array::from_fn(|m| &self.act_i8_batch[m][..h_dim]);
                    self.cold_pool
                        .eval_layer_cold_experts_union_batch_q24_40_into(
                            l,
                            m_width,
                            &cold_refs[..m_width],
                            &act_refs[..m_width],
                            &self.act_scales_batch[..m_width],
                            &mut q_refs[..m_width],
                        )
                        .map_err(|e| {
                            format!(
                                "cold_pool.eval_layer_cold_experts_union_batch_q24_40_into(l={l}, m={m_width}) failed: {e}"
                            )
                        })?
                };
                if let Some(simd_used) = simd_opt {
                    self.last_cold_simd_backend = Some(match self.last_cold_simd_backend {
                        Some(prev) => weakest_simd_backend(prev, simd_used),
                        None => simd_used,
                    });
                }
                self.turn_cold_expert_evals += layer_cold_evals;
                self.total_cold_expert_evals += layer_cold_evals;
            }
            if let Some(s) = t_cold {
                self.turn_phase_timings.cpu_cold_ms += s.elapsed().as_secs_f64() * 1000.0;
            }

            // 6. Zero-Drift `Post-Attn(N) MoE(N)` `DHSLEEP1` micro-expert injection strictly at
            //    final Layer `num_layers - 1`, folded into `cold_q24_batch[m]` via `f32_to_q24_40`.
            if is_final_layer {
                for m in 0..m_width {
                    self.last_step_final_post_norms[m][..h_dim]
                        .copy_from_slice(&self.post_norm_batch[m][..h_dim]);
                }
                if let Some(sleep_gen) = self.sleep_store.load_generation() {
                    let shdr = sleep_gen.header();
                    if shdr.target_layer_idx as usize == l && shdr.hidden_dim as usize == h_dim {
                        for m in 0..m_width {
                            let mut tok_sleep_ran = false;
                            for slot in sleep_gen.slots() {
                                if eval_sleep_micro_expert_into_f32(
                                    &self.post_norm_batch[m][..h_dim],
                                    slot,
                                    &mut self.sleep_scratch_inter,
                                    &mut self.sleep_delta[..h_dim],
                                    1.5,
                                ) {
                                    if (host_mask & (1u16 << m)) == 0 && !tok_sleep_ran {
                                        self.cold_q24_batch[m][..h_dim].fill(0);
                                    }
                                    for i in 0..h_dim {
                                        let (q, _) = f32_to_q24_40(self.sleep_delta[i]);
                                        self.cold_q24_batch[m][i] =
                                            self.cold_q24_batch[m][i].wrapping_add(q);
                                    }
                                    tok_sleep_ran = true;
                                    sleep_hits_per_tok[m] += 1;
                                }
                            }
                            if tok_sleep_ran {
                                host_mask |= 1u16 << m;
                            }
                        }
                    }
                }
            }

            // 7. Zero-sync async `Q24.40` commit onto `scratch.hidden` (uploads host `i64` delta
            //    strictly for tokens with `host_mask` bit set, then zeroes `q24_40_accum`).
            let t_commit = if prof { Some(Instant::now()) } else { None };
            {
                let q_slices: [&[i64]; MAX_BATCH_M] =
                    core::array::from_fn(|m| &self.cold_q24_batch[m][..h_dim]);
                self.gpu
                    .enqueue_commit_layer_q24_40_on_device(
                        &mut *self.cortex,
                        l,
                        m_width,
                        if host_mask != 0 {
                            Some(&q_slices[..m_width])
                        } else {
                            None
                        },
                        host_mask,
                    )
                    .map_err(|e| {
                        format!(
                            "enqueue_commit_layer_q24_40_on_device(l={l}, m={m_width}) failed: {e}"
                        )
                    })?;
            }
            if let Some(s) = t_commit {
                self.turn_phase_timings.commit_ms += s.elapsed().as_secs_f64() * 1000.0;
            }
        }

        self.last_pipeline_ms = 0.0;
        let step_hot_delta = self.turn_hot_expert_evals.saturating_sub(step_hot_before);
        let step_cold_delta = self.turn_cold_expert_evals.saturating_sub(step_cold_before);
        let step_total_delta = step_hot_delta + step_cold_delta;
        if step_total_delta > 0 {
            let step_hit = (step_hot_delta as f32) / (step_total_delta as f32);
            self.h_gpu_ema = (0.75 * self.h_gpu_ema + 0.25 * step_hit).clamp(0.0, 1.0);
            self.slab_miss_gate.observe_ratio(f64::from(step_hit));
        }
        let mut mean_dispersions = [0.0f32; MAX_BATCH_M];
        if num_layers > 0 {
            for m in 0..m_width {
                mean_dispersions[m] = dispersion_sum[m] / (num_layers as f32);
            }
        }

        self.route_predictor
            .record_step_cold_misses(step_cold_misses / (m_width as u32).max(1));

        // Step C: Execute selected final head mode BEFORE post-step W-TinyLFU cache uploads.
        let t_head = if prof { Some(Instant::now()) } else { None };
        let mut argmax_ids = [0u32; MAX_BATCH_M];
        let mut top1_probs = [0.0f32; MAX_BATCH_M];
        let mut entropies = [0.0f32; MAX_BATCH_M];
        match head_mode {
            FinalHeadMode::SkipLmHead | FinalHeadMode::DeviceLogitsCompact => {}
            FinalHeadMode::FullLogits => {
                self.turn_full_logits_dtoh_copies =
                    self.turn_full_logits_dtoh_copies.saturating_add(1);
                self.gpu
                    .run_final_lm_head_on_device(&mut *self.cortex, &mut self.logits)
                    .map_err(|e| format!("run_final_lm_head_on_device failed: {e}"))?;
                if self.lm_head_lora.is_some() && !self.gpu.has_gpu_lm_head_lora() {
                    self.apply_lm_head_lora_for_current_m0()?;
                }
            }
            FinalHeadMode::BatchLogits => {
                self.turn_full_logits_dtoh_copies =
                    self.turn_full_logits_dtoh_copies.saturating_add(1);
                let vocab_size = self.gpu.header().vocab_size as usize;
                let need = m_width.saturating_mul(vocab_size);
                if self.batch_logits.len() < need {
                    self.batch_logits.resize(need, 0.0);
                }
                self.gpu
                    .run_final_lm_head_batch_logits_on_device(
                        &mut *self.cortex,
                        m_width,
                        &mut self.batch_logits[..need],
                    )
                    .map_err(|e| {
                        format!(
                            "run_final_lm_head_batch_logits_on_device(m={m_width}) failed: {e}"
                        )
                    })?;
                if self.lm_head_lora.is_some() && !self.gpu.has_gpu_lm_head_lora() {
                    // Fallback CPU LoRA application when GPU LoRA is inactive
                    let mut h_vecs = vec![vec![0.0f32; h_dim]; m_width];
                    let mut h_refs: Vec<&mut [f32]> =
                        h_vecs.iter_mut().map(|v| v.as_mut_slice()).collect();
                    self.gpu
                        .download_hidden_batch_on_device(
                            &mut *self.cortex,
                            m_width,
                            &mut h_refs[..m_width],
                        )
                        .map_err(|e| {
                            format!(
                                "download_hidden_batch_on_device(batch_logits m={m_width}) failed: {e}"
                            )
                        })?;
                    for m in 0..m_width {
                        self.hidden_batch[m][..h_dim].copy_from_slice(&h_vecs[m]);
                        self.logits[..vocab_size]
                            .copy_from_slice(&self.batch_logits[m * vocab_size..(m + 1) * vocab_size]);
                        self.apply_lm_head_lora_from_downloaded_hidden(m)?;
                        self.batch_logits[m * vocab_size..(m + 1) * vocab_size]
                            .copy_from_slice(&self.logits[..vocab_size]);
                    }
                }
            }
            FinalHeadMode::GreedyStats => {
                if self.lm_head_lora.is_none() || self.gpu.has_gpu_lm_head_lora() {
                    // B0: GPU PTX fused lm_head LoRA runs seamlessly across M=1..=4 (including HC4!)
                    self.gpu
                        .run_final_lm_head_greedy_stats_batch_on_device(
                            &mut *self.cortex,
                            m_width,
                            &mut argmax_ids,
                            &mut top1_probs,
                            &mut entropies,
                        )
                        .map_err(|e| {
                            format!(
                                "run_final_lm_head_greedy_stats_batch_on_device(m={m_width}) failed: {e}"
                            )
                        })?;
                } else if m_width == 1 {
                    let vocab_size = self.gpu.header().vocab_size as usize;
                    self.gpu
                        .run_final_lm_head_on_device(&mut *self.cortex, &mut self.logits)
                        .map_err(|e| format!("run_final_lm_head_on_device(lora) failed: {e}"))?;
                    self.apply_lm_head_lora_for_current_m0()?;
                    let (tok, top1, ent) = masked_logits_argmax_stats_f32(
                        &self.logits[..vocab_size],
                        &self.valid_vocab_mask[..vocab_size],
                    );
                    argmax_ids[0] = tok;
                    top1_probs[0] = top1;
                    entropies[0] = ent;
                } else {
                    let vocab_size = self.gpu.header().vocab_size as usize;
                    {
                        let mut h_refs: [&mut [f32]; MAX_BATCH_M] =
                            self.hidden_batch.each_mut().map(|v| &mut v[..h_dim]);
                        self.gpu
                            .download_hidden_batch_on_device(
                                &mut *self.cortex,
                                m_width,
                                &mut h_refs[..m_width],
                            )
                            .map_err(|e| {
                                format!(
                                    "download_hidden_batch_on_device(lora m={m_width}) failed: {e}"
                                )
                            })?;
                    }
                    for m in 0..m_width {
                        if m == 0 {
                            self.gpu
                                .run_final_lm_head_on_device(&mut *self.cortex, &mut self.logits)
                                .map_err(|e| {
                                    format!("run_final_lm_head_on_device(lora m=0) failed: {e}")
                                })?;
                        } else {
                            self.gpu
                                .run_final_lm_head(
                                    &mut *self.cortex,
                                    &self.hidden_batch[m][..h_dim],
                                    &mut self.logits,
                                )
                                .map_err(|e| {
                                    format!("run_final_lm_head(lora m={m}) failed: {e}")
                                })?;
                        }
                        self.apply_lm_head_lora_from_downloaded_hidden(m)?;
                        let (tok, top1, ent) = masked_logits_argmax_stats_f32(
                            &self.logits[..vocab_size],
                            &self.valid_vocab_mask[..vocab_size],
                        );
                        argmax_ids[m] = tok;
                        top1_probs[m] = top1;
                        entropies[m] = ent;
                    }
                }
            }
        }
        if let Some(s) = t_head {
            self.turn_phase_timings.lm_head_ms += s.elapsed().as_secs_f64() * 1000.0;
        }

        // Step D: Clause 9 bounded post-step global `W-TinyLFU` promotion scanning layers from
        // `round_robin_start_layer(token_step_idx, num_layers)` (`0 B` heap alloc).
        let t_promo = if prof { Some(Instant::now()) } else { None };
        let start_layer = round_robin_start_layer(self.token_step_idx, num_layers);
        self.token_step_idx = self.token_step_idx.wrapping_add(1);
        if self.gpu.vq_cache_global_capacity() > 0 && !self.promo_candidates.is_empty() {
            for cand in &mut self.promo_candidates {
                cand.2 = self.wtinylfu.effective_freq(cand.0, cand.1 as usize);
            }
            let usage_ref = self.usage_stats.as_ref();
            self.promo_candidates.sort_unstable_by(|a, b| {
                let ha = usage_ref
                    .and_then(|u| u.global_index(a.0, a.1 as usize).map(|i| u.entries()[i].heat))
                    .unwrap_or(0.0);
                let hb = usage_ref
                    .and_then(|u| u.global_index(b.0, b.1 as usize).map(|i| u.entries()[i].heat))
                    .unwrap_or(0.0);
                let sa = (a.2 as f64) + ha.min(4.0) * 0.5;
                let sb = (b.2 as f64) + hb.min(4.0) * 0.5;
                let da = (a.0 + num_layers - start_layer) % num_layers.max(1);
                let db = (b.0 + num_layers - start_layer) % num_layers.max(1);
                sb.total_cmp(&sa)
                    .then_with(|| b.2.cmp(&a.2))
                    .then_with(|| da.cmp(&db))
                    .then_with(|| a.1.cmp(&b.1))
            });
            let has_any_empty = self.gpu.vq_cache_has_empty_slot();
            // Cycle 4 (Fix 4B): Fast empty-slot warmup fill (`8*M` decode / `32*M` prefill),
            // then bounded steady-state sync promo (`<= 4` independent of `m_width` when
            // `h_gpu_ema < 0.78`, avoiding `4*M = 16` stalls on `M4` while adapting 2x faster
            // on topic shifts, then `(1, 3, 1)` every 2 steps and `(1, 3, 2)` every 4 steps).
            let (max_promos, min_cand_freq, admit_margin): (usize, u16, u16) = match head_mode {
                FinalHeadMode::SkipLmHead => {
                    if has_any_empty {
                        (32 * m_width, 1, 1)
                    } else {
                        // Fast W-TinyLFU prefill topic-adaptation: warms the new prompt's hot
                        // expert working set before decode token 1 while rejecting 1-hit noise.
                        (16 * m_width, 2, 1)
                    }
                }
                FinalHeadMode::FullLogits
                | FinalHeadMode::BatchLogits
                | FinalHeadMode::GreedyStats
                | FinalHeadMode::DeviceLogitsCompact => {
                    if has_any_empty {
                        (8 * m_width, 1, 1)
                    } else if self.h_gpu_ema < 0.78 {
                        // Bounded steady-state topic adaptation: 4 uploads/step independent of
                        // `m_width` (never `4*M = 16` on `M4`), adapting 2x faster on `W3 Code` /
                        // `W4 Math` / `W4 Py` topic shifts.
                        (4, 2, 1)
                    } else if self.h_gpu_ema < 0.85 {
                        if (self.token_step_idx & 1) == 0 {
                            (1, 3, 1)
                        } else {
                            (0, 3, 1)
                        }
                    } else if (self.token_step_idx & 3) == 0 {
                        (1, 3, 2)
                    } else {
                        (0, 3, 2)
                    }
                }
            };
            let reader = self
                .slab_store
                .acquire_reader()
                .map_err(|e| format!("slab_store.acquire_reader for VQ promotion failed: {e}"))?;
            if let Some(gen) = reader.generation() {
                let mut promoted = 0usize;
                for idx in 0..self.promo_candidates.len() {
                    if promoted >= max_promos {
                        break;
                    }
                    let (l, eid, _) = self.promo_candidates[idx];
                    if self.gpu.has_hot_expert(l, eid) || self.gpu.has_cached_vq_expert(l, eid) {
                        continue;
                    }
                    let is_i8_cand = gen.layer_expert_slice(l, eid).is_none()
                        && self
                            .i8_hot_store
                            .as_ref()
                            .is_some_and(|s| s.has_expert(l, eid));
                    let Some((victim_slot, victim_freq)) =
                        self.gpu.vq_cache_find_min_freq_victim_for_kind(is_i8_cand)
                    else {
                        continue;
                    };
                    let has_empty = self.gpu.vq_cache_has_empty_slot_for_kind(is_i8_cand);
                    let cand_freq = self.wtinylfu.effective_freq(l, eid as usize);
                    let req_victim = victim_freq.saturating_add(admit_margin.saturating_sub(1));
                    if !has_empty
                        && (cand_freq < min_cand_freq
                            || !wtinylfu_should_admit(cand_freq, req_victim))
                    {
                        continue;
                    }
                    if let Some((_sub, cold_slice)) = gen.layer_expert_slice(l, eid) {
                        let uploaded = if is_cold_expert_q4_ffn_slice(cold_slice) {
                            self.gpu
                                .evict_or_upload_q4_expert_global(
                                    &mut *self.cortex,
                                    l,
                                    eid,
                                    cold_slice,
                                    cand_freq,
                                    Some(victim_slot),
                                )
                                .map_err(|e| {
                                    format!(
                                        "evict_or_upload_q4_expert_global(l={l}, e={eid}) failed: {e}"
                                    )
                                })?
                        } else {
                            self.gpu
                                .evict_or_upload_vq_expert_global(
                                    &mut *self.cortex,
                                    l,
                                    eid,
                                    cold_slice,
                                    cand_freq,
                                    Some(victim_slot),
                                )
                                .map_err(|e| {
                                    format!(
                                        "evict_or_upload_vq_expert_global(l={l}, e={eid}) failed: {e}"
                                    )
                                })?
                        };
                        if uploaded {
                            promoted += 1;
                        }
                    } else if let Some(ref i8_store) = self.i8_hot_store {
                        if let Some(packed_len) =
                            i8_store.pack_expert_into(l, eid, &mut self.i8_promo_scratch)
                        {
                            if self
                                .gpu
                                .evict_or_upload_i8_expert_global(
                                    &mut *self.cortex,
                                    l,
                                    eid,
                                    &self.i8_promo_scratch[..packed_len],
                                    cand_freq,
                                    Some(victim_slot),
                                )
                                .map_err(|e| {
                                    format!(
                                        "evict_or_upload_i8_expert_global(l={l}, e={eid}) failed: {e}"
                                    )
                                })?
                            {
                                promoted += 1;
                            }
                        }
                    }
                }
            }
        }
        if let Some(s) = t_promo {
            self.turn_phase_timings.promo_ms += s.elapsed().as_secs_f64() * 1000.0;
        }

        Ok(BatchForwardOutcome {
            argmax_ids,
            top1_probs,
            entropies,
            mean_dispersions,
            sleep_hits_per_tok,
        })
    }

    fn is_pure_gqa_model(&self) -> bool {
        let hdr = self.gpu.header();
        self.gpu.ple_layer_idx().is_none()
            && (0..hdr.num_layers).all(|l| !hdr.is_deltanet_layer(l))
    }

    fn build_prefix_snapshot_with_mtp(
        &mut self,
        prefix_tokens: &[u32],
        src_m: usize,
    ) -> Result<PrefixStateSnapshot, String> {
        let h_dim = self.gpu.header().hidden_dim as usize;
        let last_hidden_f32 = if self.gpu.is_hc4() {
            let mut hc_buf = vec![0.0f32; (DEFAULT_HC4_COUNT as usize) * h_dim];
            self.gpu
                .download_hc_streams_row_f32(&mut *self.cortex, src_m, &mut hc_buf)
                .map_err(|e| format!("download_hc_streams_row_f32 failed: {e}"))?;
            hc_buf
        } else {
            let need = src_m + 1;
            let mut h_vecs = vec![vec![0.0f32; h_dim]; need];
            let mut h_refs: Vec<&mut [f32]> =
                h_vecs.iter_mut().map(Vec::as_mut_slice).collect();
            self.gpu
                .download_hidden_batch_on_device(&mut *self.cortex, need, &mut h_refs)
                .map_err(|e| format!("download_hidden_batch_on_device failed: {e}"))?;
            h_vecs.swap_remove(src_m)
        };

        let mut snap = self
            .gpu
            .snapshot_prefix_state(&mut *self.cortex, prefix_tokens, &[], &last_hidden_f32)
            .map_err(|e| format!("snapshot_prefix_state failed: {e}"))?;

        if self.mtp_enabled {
            if let Some(ref mtp_gpu) = self.mtp_gpu {
                let mtp_pos = self.mtp_pos;
                let mtp_snap = if mtp_pos >= 1 && mtp_pos < prefix_tokens.len() {
                    let mtp_toks = &prefix_tokens[1..=mtp_pos];
                    let s = mtp_gpu
                        .snapshot_prefix_state(&mut *self.cortex, mtp_toks, &[], &[])
                        .map_err(|e| format!("MTP snapshot_prefix_state failed: {e}"))?;
                    Some(Box::new(s))
                } else {
                    None
                };
                let effective_pos = if mtp_snap.is_some() { mtp_pos } else { 0 };
                snap = snap.with_mtp_companion(MtpPrefixCompanion {
                    mtp_seq_pos: effective_pos,
                    mtp_snapshot: mtp_snap,
                });
            }
        }
        Ok(snap)
    }

    fn park_layout_signature(&self) -> u64 {
        let mode = self.gpu.kv_quant_mode() as u64;
        let max_seq = (self.gpu.max_seq_len() as u64) & 0xFFFF_FFFF;
        let mtp = u64::from(self.mtp_enabled && self.mtp_gpu.is_some());
        let layers = (self.gpu.header().num_layers as u64) & 0xFFFF;
        (mode << 56) | (mtp << 55) | (layers << 32) | max_seq
    }

    fn spill_evicted_entries_to_nvme(
        &mut self,
        evicted: Vec<daehan_core::EvictedRadixEntry<PrefixStateSnapshot>>,
    ) {
        let Some(ref mut spill) = self.radix_spill_store else {
            return;
        };
        for item in evicted {
            let taint = effective_handoff_taint_level(TaintLevel::Clean, item.tainted);
            let session_id = item
                .session_id
                .as_deref()
                .unwrap_or("default-chat");
            let _ = spill.spill_snapshot(
                &item.state,
                SpillWriteParams {
                    session_id,
                    clean_token_len: item.tokens.len(),
                    last_batch_len: item.last_batch_len,
                    is_pinned_root: false,
                    origin: ProviderOrigin::LocalAirGapped,
                    taint,
                },
                &mut self.radix_tbw_guard,
            );
        }
    }

    fn capture_prefix_snapshot_opts(
        &mut self,
        prefix_tokens: &[u32],
        tainted: bool,
        last_batch_len: usize,
        pinned_immutable_root: bool,
        is_pre_answer: bool,
        record_as_main_turn: bool,
    ) -> Result<(), String> {
        if prefix_tokens.is_empty() || prefix_tokens.len() > self.gpu.max_seq_len() {
            return Ok(());
        }
        let src_m = last_batch_len.saturating_sub(1).min(MAX_BATCH_M - 1);
        let snap = self.build_prefix_snapshot_with_mtp(prefix_tokens, src_m)?;
        let saved_batch_len = last_batch_len.max(1);
        let fp = snap.model_fingerprint_crc32c;
        let est_bytes = snap.last_hidden_bytes.len()
            + snap
                .gqa_kv_layers
                .iter()
                .map(|(_, k, v)| k.len() + v.len())
                .sum::<usize>()
            + snap
                .deltanet_layers
                .iter()
                .map(|(_, c, s)| c.len() + s.len())
                .sum::<usize>();

        if record_as_main_turn {
            self.last_main_turn_checkpoint = Some(ActiveMainTurnCheckpoint {
                tainted,
                last_batch_len: saved_batch_len,
                tokens: prefix_tokens.to_vec(),
                snapshot: snap.clone(),
            });
        }

        let opts = RadixInsertOptions {
            model_fingerprint_crc32c: fp,
            tainted,
            last_batch_len: saved_batch_len,
            pinned_immutable_root,
            is_pre_answer,
            tool_args_json: None,
            session_id: Some("default-chat".to_owned()),
            state_bytes: est_bytes,
        };
        let (_, evicted) = self.radix_cache.insert(prefix_tokens, snap, opts);
        self.spill_evicted_entries_to_nvme(evicted);
        if pinned_immutable_root
            && handoff_allows_clean_persistence(
                ProviderOrigin::LocalAirGapped,
                TaintLevel::Clean,
                propagate_handoff_taint(self.is_handoff_tainted(), tainted),
            )
        {
            if let Some(dir) = self.radix_spill_store.as_ref().map(|s| s.root_dir().to_path_buf()) {
                let _ = self.save_pinned_root_to_dir(&dir);
            }
        }
        Ok(())
    }

    fn restore_snapshot_to_runtime(
        &mut self,
        snap: &PrefixStateSnapshot,
        prompt_ids: &[u32],
        lcp: usize,
        needs_truncate: bool,
        allow_full_exact_no_bridge: bool,
    ) -> Result<bool, String> {
        if self
            .gpu
            .restore_prefix_state(&mut *self.cortex, snap)
            .is_err()
        {
            return Ok(false);
        }
        if needs_truncate
            && self
                .gpu
                .truncate_to_pos(&mut *self.cortex, lcp, snap.seq_len)
                .is_err()
        {
            let _ = self.reset_turn_state();
            return Ok(false);
        }

        if self.mtp_enabled && self.mtp_gpu.is_some() {
            let mut mtp_ok = false;
            let has_hc_hidden = !self.gpu.is_hc4() || !snap.last_hidden_bytes.is_empty();
            if let Some(ref comp) = snap.mtp_companion {
                if !needs_truncate {
                    if lcp == 1 && comp.mtp_seq_pos == 0 && has_hc_hidden {
                        if let Some(mtp_gpu) = self.mtp_gpu.as_mut() {
                            if mtp_gpu.reset_state(&mut *self.cortex).is_ok() {
                                self.mtp_pos = 0;
                                mtp_ok = true;
                            }
                        }
                    } else if lcp >= 2 && comp.mtp_seq_pos == lcp - 1 && has_hc_hidden {
                        if let Some(ref ms) = comp.mtp_snapshot {
                            if let Some(mtp_gpu) = self.mtp_gpu.as_mut() {
                                if ms.kv_quant_mode != mtp_gpu.kv_quant_mode() {
                                    let _ = mtp_gpu.set_kv_quant_mode(
                                        &mut *self.cortex,
                                        ms.kv_quant_mode,
                                    );
                                }
                                if mtp_gpu.restore_prefix_state(&mut *self.cortex, ms).is_ok() {
                                    self.mtp_pos = comp.mtp_seq_pos;
                                    mtp_ok = true;
                                }
                            }
                        }
                    }
                } else if comp.mtp_seq_pos >= lcp && snap.token_ids.get(lcp) == prompt_ids.get(lcp)
                {
                    if let Some(ref ms) = comp.mtp_snapshot {
                        if let Some(mtp_gpu) = self.mtp_gpu.as_mut() {
                            if ms.kv_quant_mode != mtp_gpu.kv_quant_mode() {
                                let _ = mtp_gpu.set_kv_quant_mode(
                                    &mut *self.cortex,
                                    ms.kv_quant_mode,
                                );
                            }
                            if mtp_gpu.restore_prefix_state(&mut *self.cortex, ms).is_ok()
                                && mtp_gpu
                                    .truncate_to_pos(&mut *self.cortex, lcp, comp.mtp_seq_pos)
                                    .is_ok()
                            {
                                self.mtp_pos = lcp;
                                mtp_ok = true;
                            }
                        }
                    }
                }
            }
            if !mtp_ok {
                let _ = self.reset_turn_state();
                return Ok(false);
            }
            if !needs_truncate && !allow_full_exact_no_bridge {
                self.advance_mtp_kv_step(prompt_ids[lcp], 0)?;
            }
        }

        self.advance_ple_context(&prompt_ids[..lcp]);
        for &tid in &prompt_ids[..lcp] {
            self.sam.insert_token(tid);
        }
        if self.prompt_lookup_ring.is_empty() {
            self.prompt_lookup_ring.ingest_slice(&prompt_ids[..lcp]);
        }
        self.committed_kv_tokens.clear();
        self.committed_kv_tokens.extend_from_slice(&prompt_ids[..lcp]);
        self.last_committed_src_m = 0;
        self.pos = lcp;
        self.mrope_next_pos = lcp as u32;
        self.state_dirty = lcp > 0;
        Ok(true)
    }

    /// Attempt to restore the longest valid cached [`PrefixStateSnapshot`] matching `prompt_ids`.
    /// Returns the number of prefix tokens restored (`0` on cache miss -> caller prefills all).
    fn try_restore_prefix_cache(
        &mut self,
        prompt_ids: &[u32],
        tainted: bool,
    ) -> Result<usize, String> {
        let (restored, _) = self.try_restore_prefix_cache_inner(prompt_ids, tainted, false)?;
        Ok(restored)
    }

    /// Restore a cached system-prompt [`PrefixStateSnapshot`] matching `&prefix_ids[..]` (inclusive
    /// of the full slice `sb`, matching `capture_prefix_snapshot(&text_segments[0][..sb], ...)`),
    /// returning `(restored_tokens, restored_batch_len)` without double-advancing `1L MTP`.
    fn try_restore_prefix_cache_exact(
        &mut self,
        prefix_ids: &[u32],
        tainted: bool,
    ) -> Result<(usize, usize), String> {
        self.try_restore_prefix_cache_inner(prefix_ids, tainted, true)
    }

    fn try_restore_prefix_cache_inner(
        &mut self,
        prompt_ids: &[u32],
        tainted: bool,
        allow_full_exact_no_bridge: bool,
    ) -> Result<(usize, usize), String> {
        let min_len = if allow_full_exact_no_bridge { 1 } else { 2 };
        if prompt_ids.len() < min_len {
            return Ok((0, 0));
        }
        let fp = self.gpu.model_fingerprint_crc32c();
        let pure_gqa = self.is_pure_gqa_model();
        let query = RadixLookupQuery {
            tokens: prompt_ids,
            model_fingerprint_crc32c: fp,
            tainted,
            allow_partial_gqa_truncate: pure_gqa,
            allow_full_exact: allow_full_exact_no_bridge,
            incoming_tool_args_json: None,
            allow_turn_rewind: !allow_full_exact_no_bridge,
        };
        let ram_match = self.radix_cache.lookup(&query);
        let live_ram_best_len = ram_match.as_ref().map_or(0, |m| m.matched_tokens);

        // Tier 1.5 / 3.5: Check NVMe spillover ONLY if strictly deeper than live RAM (`should_promote_disk_entry`).
        if !allow_full_exact_no_bridge {
            let kv_mode = self.gpu.kv_quant_mode();
            let disk_hit = self.radix_spill_store.as_ref().and_then(|store| {
                store
                    .lookup_deepest_matching(prompt_ids, live_ram_best_len, fp, kv_mode, tainted)
                    .ok()
                    .flatten()
            });
            if let Some((hdr, snap)) = disk_hit {
                let lcp = snap.token_ids.len();
                if lcp < prompt_ids.len()
                    && self.restore_snapshot_to_runtime(&snap, prompt_ids, lcp, false, false)?
                {
                    self.last_prefix_match_tier = Some(RadixMatchTier::Tier35NvmeSpillover);
                    return Ok((lcp, hdr.last_batch_len.max(1) as usize));
                }
            }
        }

        let Some(matched) = ram_match else {
            return Ok((0, 0));
        };
        if self.restore_snapshot_to_runtime(
            &matched.state,
            prompt_ids,
            matched.matched_tokens,
            matched.needs_truncate,
            allow_full_exact_no_bridge,
        )? {
            self.last_prefix_match_tier = Some(matched.tier);
            Ok((matched.matched_tokens, matched.last_batch_len.max(1)))
        } else {
            Ok((0, 0))
        }
    }

    fn prefill_text_slice(
        &mut self,
        tokens: &[u32],
        prefill_step: &mut usize,
        total_prefill_tokens: usize,
        hooks: &TurnExecutionHooks<'_>,
    ) -> Result<(usize, bool), String> {
        let mut idx = 0usize;
        let mut last_batch_len = 0usize;
        while idx < tokens.len() {
            if hooks.poll_cancelled_and_progress() {
                return Ok((last_batch_len, true));
            }
            let remaining_in_slice = tokens.len() - idx;
            let remaining_total = total_prefill_tokens.saturating_sub(*prefill_step);
            if remaining_total <= 1 {
                // Final prefill token always executes `M = 1` with `FullLogits` to preserve
                // `first_token_logits` 100%.
                let tok_id = tokens[idx];
                self.sam.insert_token(tok_id);
                let p = self.mrope_next_pos;
                let _ = self.forward_token_with_head_mode(
                    tok_id,
                    [p, p, p],
                    None,
                    FinalHeadMode::FullLogits,
                )?;
                *prefill_step += 1;
                idx += 1;
                last_batch_len = 1;
            } else {
                // Batch up to `MAX_BATCH_M` intermediate `SkipLmHead` prefill tokens for ~3x faster
                // weight-shared prefill with `0` ULP identical KV & Dual-Slot DeltaNet state!
                let batch_len = remaining_in_slice
                    .min(remaining_total - 1)
                    .min(MAX_BATCH_M);
                let _ = self
                    .cortex
                    .wake_p0_if_needed()
                    .map_err(|e| format!("wake_p0_if_needed failed: {e}"))?;
                let mut pos_thws = [[0u32; 3]; MAX_BATCH_M];
                for m in 0..batch_len {
                    let tok_id = tokens[idx + m];
                    self.sam.insert_token(tok_id);
                    self.gpu
                        .begin_token_hidden(tok_id, &mut self.hidden_batch[m])
                        .map_err(|e| format!("begin_token_hidden(prefill m={m}) failed: {e}"))?;
                    self.ple_batch_tokens[m] = tok_id;
                    let p = self.mrope_next_pos.saturating_add(m as u32);
                    pos_thws[m] = [p, p, p];
                }
                let out = self.forward_current_batch_with_head_mode(
                    batch_len,
                    &pos_thws[..batch_len],
                    None,
                    FinalHeadMode::SkipLmHead,
                )?;
                if batch_len > 1 {
                    self.gpu
                        .commit_speculative_deltanet_step_on_device(
                            &mut *self.cortex,
                            batch_len,
                            batch_len,
                        )
                        .map_err(|e| {
                            format!(
                                "commit_speculative_deltanet_step_on_device(prefill m={batch_len}) failed: {e}"
                            )
                        })?;
                }
                if self.mtp_enabled && self.mtp_gpu.is_some() {
                    let avail_next = tokens.len().saturating_sub(idx + 1).min(batch_len);
                    if avail_next > 0 {
                        if self.mtp_batched_kv_prefill_enabled {
                            let src_ms: [usize; MAX_BATCH_M] = core::array::from_fn(|m| m);
                            self.advance_mtp_kv_batch(
                                &tokens[idx + 1..idx + 1 + avail_next],
                                &src_ms[..avail_next],
                            )?;
                        } else {
                            for m in 0..avail_next {
                                self.advance_mtp_kv_step(tokens[idx + m + 1], m)?;
                            }
                        }
                    }
                }
                self.advance_ple_context(&tokens[idx..idx + batch_len]);
                self.commit_final_layer_telemetry(batch_len, &out.sleep_hits_per_tok);
                self.last_routing_dispersion = out.mean_dispersions[batch_len - 1];
                self.pos += batch_len;
                self.committed_kv_tokens
                    .extend_from_slice(&tokens[idx..idx + batch_len]);
                self.last_committed_src_m = batch_len.saturating_sub(1);
                self.mrope_next_pos = self.mrope_next_pos.saturating_add(batch_len as u32);
                *prefill_step += batch_len;
                idx += batch_len;
                last_batch_len = batch_len;
            }
        }
        Ok((last_batch_len, false))
    }

    /// Execute a full ChatML prompt prefill + autoregressive decode turn (text-only convenience wrapper).
    pub fn run_prompt_turn(
        &mut self,
        system: Option<&str>,
        user_prompt: &str,
        max_new_tokens: usize,
        temperature: f32,
        tainted: bool,
    ) -> Result<InferenceTurnReport, String> {
        self.run_multimodal_prompt_turn(system, user_prompt, None, max_new_tokens, temperature, tainted)
    }

    /// Execute a full multimodal ChatML prompt prefill + autoregressive decode turn.
    pub fn run_multimodal_prompt_turn(
        &mut self,
        system: Option<&str>,
        user_prompt: &str,
        image: Option<&RgbImage>,
        max_new_tokens: usize,
        temperature: f32,
        tainted: bool,
    ) -> Result<InferenceTurnReport, String> {
        self.run_prompt_turn_with_options(
            system,
            user_prompt,
            image,
            max_new_tokens,
            temperature,
            tainted,
            &PromptTurnOptions::default(),
            None,
        )
    }

    /// Execute a full multimodal/text ChatML turn with Prefix KV/`DeltaNet` multi-turn reuse,
    /// wake PLE/VQ recovery, nucleus (`top_p`) + `seed` sampling, UTF-8-safe `stop_sequences`,
    /// and true per-token streaming callback (`on_token(tok_id, text_delta, prompt_tokens, gen_tokens) -> bool`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_prompt_turn_with_options(
        &mut self,
        system: Option<&str>,
        user_prompt: &str,
        image: Option<&RgbImage>,
        max_new_tokens: usize,
        temperature: f32,
        tainted: bool,
        opts: &PromptTurnOptions<'_>,
        on_token: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool>,
    ) -> Result<InferenceTurnReport, String> {
        let imgs: &[RgbImage] = match image {
            Some(img) => std::slice::from_ref(img),
            None => &[],
        };
        self.run_prompt_turn_multimodal(
            system,
            user_prompt,
            imgs,
            max_new_tokens,
            temperature,
            tainted,
            opts,
            on_token,
        )
    }

    /// Execute a full multi-image multimodal/text ChatML turn (supporting `0`, `1`, or multiple
    /// interleaved camera frames) with exact 3D `MRoPE`, `DHPLE001` `<|image_pad|>` alignment,
    /// `1L MTP` boundary bridging, and system-prompt-only prefix-cache reuse.
    pub fn run_prompt_turn_multimodal(
        &mut self,
        system: Option<&str>,
        user_prompt: &str,
        images: &[RgbImage],
        max_new_tokens: usize,
        temperature: f32,
        tainted: bool,
        opts: &PromptTurnOptions<'_>,
        on_token: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool>,
    ) -> Result<InferenceTurnReport, String> {
        self.run_prompt_turn_multimodal_with_hooks(
            system,
            user_prompt,
            images,
            max_new_tokens,
            temperature,
            tainted,
            opts,
            TurnExecutionHooks::none(),
            on_token,
        )
    }

    /// Full multimodal prompt prefill + decode turn with `< 50 ms` prefill/vision/decode
    /// cancellation (`SLOT_OFF_CANCEL_EPOCH`) and progress-gated `sd_notify` watchdog hooks.
    pub fn run_prompt_turn_multimodal_with_hooks(
        &mut self,
        system: Option<&str>,
        user_prompt: &str,
        images: &[RgbImage],
        max_new_tokens: usize,
        temperature: f32,
        tainted: bool,
        opts: &PromptTurnOptions<'_>,
        hooks: TurnExecutionHooks<'_>,
        mut on_token: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool>,
    ) -> Result<InferenceTurnReport, String> {
        // Wake recovery BEFORE entering zero-alloc spin guard so PLE re-expansion and idle VQ
        // chunk restoration occur strictly outside the token hot loop.
        self.prepare_for_turn_wake()?;

        let cold_pool_ref = Arc::clone(&self.cold_pool);
        if let Some((cpu_psi, _mem_psi)) = read_live_linux_psi() {
            cold_pool_ref.set_cpu_psi_pct(cpu_psi.some_avg10);
            if let Some(ref mtp_pool) = self.mtp_cold_pool {
                mtp_pool.set_cpu_psi_pct(cpu_psi.some_avg10);
            }
        }
        let _spin_guard = cold_pool_ref.enter_active_turn();
        self.reset_turn_state()?;
        let tainted = tainted || self.handoff_tainted;
        self.last_turn_tainted = tainted;
        let imported_exact_tokens = self.imported_handoff_tokens.take();
        self.thinking_budget.reset(opts.enable_thinking);
        // Lazy `27L ViT` release on text-only turns (`0 B` VRAM leak, reclaims ~436 MiB).
        if images.is_empty() {
            let _ = self.release_vision_if_loaded()?;
        }
        // Clause 8/13 & v3.7: Check live free VRAM at turn start (default `<= 88%` active / `12%`
        // headroom, optional `<= 50%` mode, `15%` active-floor pressure retreat, `0` OOM).
        let _ = self.sync_elastic_vq_cache_vram(4)?;

        let num_layers = self.gpu.header().num_layers as usize;
        let vocab_size = self.gpu.header().vocab_size as usize;
        let h_dim = self.gpu.header().hidden_dim as usize;
        let base_top_k = self.gpu.header().active_top_k as usize;
        let max_experts = self.gpu.header().experts_per_layer as usize;

        let cold_simd_backend_now = self.last_cold_simd_backend.unwrap_or_else(|| {
            if self.lut_disp.avx512_available() {
                SimdLutBackend::Avx512VbmiVnni
            } else if self.lut_disp.avx2_available() {
                SimdLutBackend::Avx2
            } else {
                SimdLutBackend::ScalarFallback
            }
        });
        let early_cancelled_report = |this: &Self,
                                      prompt_toks: usize,
                                      vis_toks: usize,
                                      prefill_ms_val: f64,
                                      hit_toks: usize|
         -> InferenceTurnReport {
            InferenceTurnReport {
                backend_kind: this.cortex.backend_kind(),
                cold_simd_backend: cold_simd_backend_now,
                prompt_tokens: prompt_toks,
                generated_tokens: 0,
                generated_ids: Vec::new(),
                response_text: String::new(),
                validated_tool_calls: Vec::new(),
                blocked_tool_calls: Vec::new(),
                reflection_turns: this.sensory_ring.reflection_turns_used(),
                adaptive_lead_layers: this.lookahead_policy.lead_distance(),
                prefill_ms: prefill_ms_val,
                decode_ms: 0.0,
                hot_expert_evals: this.turn_hot_expert_evals,
                cold_expert_evals: this.turn_cold_expert_evals,
                vision_tokens_injected: vis_toks,
                first_token_logits: Vec::new(),
                vq_cache_active_chunks: this.gpu.vq_cache_active_chunks(),
                vq_cache_global_capacity: this.gpu.vq_cache_global_capacity(),
                vram_free_mib: this.last_vram_free_mib,
                vram_floor_mib: this.last_vram_floor_mib,
                vram_shrink_chunks: this.turn_vram_shrink_chunks,
                vram_grow_chunks: this.turn_vram_grow_chunks,
                spec_steps_m1: this.turn_spec_steps_m1,
                spec_steps_m2: this.turn_spec_steps_m2,
                spec_steps_m4: this.turn_spec_steps_m4,
                spec_proposed_drafts: this.turn_spec_proposed_drafts,
                spec_accepted_drafts: this.turn_spec_accepted_drafts,
                prefix_cache_hit_tokens: hit_toks,
                finish_by_stop: false,
                cancelled: true,
            }
        };

        if hooks.poll_cancelled_and_progress() {
            let _ = self.pending_extended_sampling.take();
            let _ = self.reset_turn_state();
            return Ok(early_cancelled_report(self, 0, 0, 0.0, 0));
        }

        // Encode optional images via GPU-resident `VisionGpuModelRuntime` (`model.daehan-vis`),
        // with a 1-slot CRC32C vision-embed cache (`0 B` ViT VRAM retained during text generation,
        // even on miss or failure).
        let img_crcs: Vec<u32> = images.iter().map(compute_rgb_image_crc32c).collect();
        let mut encoded_visions: Vec<daehan_core::VisionEncodedOutput> =
            Vec::with_capacity(images.len());
        let mut vis_image_pad_id: u32 = daehan_contract::QWEN36_IMAGE_TOKEN_ID;
        let mut vis_hdr_opt: Option<VisionWeightsHeader> = None;
        if images.len() == 1 {
            if let Some(ref hit) = self.cached_vision_embed {
                if hit.img_crc == img_crcs[0] {
                    vis_image_pad_id = hit.vis_hdr.image_token_id;
                    vis_hdr_opt = Some(hit.vis_hdr);
                    encoded_visions.push(hit.output.clone());
                }
            }
        }
        if !images.is_empty() && encoded_visions.is_empty() {
            self.ensure_vision_loaded()?;
            if let Err(e) = self.cortex.wake_p0_if_needed() {
                let _ = self.release_vision_if_loaded();
                return Err(format!("vision P0 wake failed: {e}"));
            }
            let vis_hdr = *self.vision.as_ref().expect("vision loaded").header();
            vis_image_pad_id = vis_hdr.image_token_id;
            vis_hdr_opt = Some(vis_hdr);
            let mut vision_cancelled = false;
            let encode_res: Result<(), String> = if images.len() == 1 {
                if hooks.poll_cancelled_and_progress() {
                    vision_cancelled = true;
                    Ok(())
                } else {
                    let vis = self.vision.as_mut().expect("vision loaded");
                    vis.encode_image_and_unload(&mut *self.cortex, &images[0])
                        .map(|enc| encoded_visions.push(enc))
                        .map_err(|e| {
                            format!("VisionGpuModelRuntime::encode_image_and_unload failed: {e}")
                        })
                }
            } else {
                let vis = self.vision.as_ref().expect("vision loaded");
                let mut res = Ok(());
                for img in images {
                    if hooks.poll_cancelled_and_progress() {
                        vision_cancelled = true;
                        break;
                    }
                    match vis.encode_image(&mut *self.cortex, img) {
                        Ok(enc) => encoded_visions.push(enc),
                        Err(e) => {
                            res = Err(format!("VisionGpuModelRuntime::encode_image failed: {e}"));
                            break;
                        }
                    }
                }
                res
            };
            let release_res = self.release_vision_if_loaded();
            if vision_cancelled {
                let _ = release_res;
                let _ = self.pending_extended_sampling.take();
                let _ = self.reset_turn_state();
                return Ok(early_cancelled_report(self, 0, 0, 0.0, 0));
            }
            encode_res?;
            let _ = release_res?;
            if images.len() == 1 && encoded_visions.len() == 1 {
                if let Some(vis_hdr) = vis_hdr_opt {
                    self.cached_vision_embed = Some(CachedVisionEmbedEntry {
                        img_crc: img_crcs[0],
                        vis_hdr,
                        output: encoded_visions[0].clone(),
                    });
                }
            }
        }

        let mut sys_boundary_len: Option<usize> = None;
        let mut user_boundary_len: Option<usize> = None;
        let mut pre_answer_anchor_len: Option<usize> = None;

        let text_segments: Vec<Vec<u32>> = if !encoded_visions.is_empty() {
            let vis_hdr = vis_hdr_opt.expect("vision header captured");
            let segs = plan_multimodal_chatml_segments(
                &self.tokenizer,
                system,
                user_prompt,
                encoded_visions.len(),
                opts.enable_thinking,
                vis_hdr.vision_start_token_id,
                vis_hdr.vision_end_token_id,
                vis_hdr.image_token_id,
                vocab_size,
            );
            if let Some(sys) = system {
                let sys_str = format!("{CHATML_IM_START}system\n{sys}{CHATML_IM_END}\n");
                let sys_ids = self.tokenizer.encode(&sys_str);
                if sys_ids.len() >= 4
                    && sys_ids.len() < segs[0].len()
                    && segs[0].starts_with(&sys_ids)
                {
                    sys_boundary_len = Some(sys_ids.len());
                }
            }
            segs
        } else {
            let formatted =
                format_chatml_prompt_with_thinking(system, user_prompt, opts.enable_thinking);
            let full_ids = self.tokenizer.encode(&formatted);
            if let Some(sys) = system {
                let sys_str = format!("{CHATML_IM_START}system\n{sys}{CHATML_IM_END}\n");
                let sys_ids = self.tokenizer.encode(&sys_str);
                if sys_ids.len() >= 4
                    && sys_ids.len() < full_ids.len()
                    && full_ids.starts_with(&sys_ids)
                {
                    sys_boundary_len = Some(sys_ids.len());
                }
            }
            let user_prefix_str = match system {
                Some(sys) => format!(
                    "{CHATML_IM_START}system\n{sys}{CHATML_IM_END}\n{CHATML_IM_START}user\n{user_prompt}"
                ),
                None => format!("{CHATML_IM_START}user\n{user_prompt}"),
            };
            let user_ids = self.tokenizer.encode(&user_prefix_str);
            if !user_ids.is_empty()
                && user_ids.len() < full_ids.len()
                && full_ids.starts_with(&user_ids)
            {
                user_boundary_len = Some(user_ids.len());
            }
            let assistant_open_ids = self
                .tokenizer
                .encode(&format!("{CHATML_IM_START}assistant\n"));
            let think_open_tok = self
                .tokenizer
                .token_to_id(THINK_OPEN)
                .or_else(|| self.tokenizer.encode(THINK_OPEN).first().copied());
            if let Some(pa) =
                find_pre_answer_anchor(&full_ids, &assistant_open_ids, think_open_tok)
            {
                if pa > 0 && pa < full_ids.len() {
                    pre_answer_anchor_len = Some(pa);
                }
            }
            vec![full_ids]
        };
        let text_prompt_tokens: usize = text_segments.iter().map(Vec::len).sum();
        if text_prompt_tokens == 0 {
            return Err("encoded ChatML prompt is empty".to_owned());
        }

        let vision_tokens_injected: usize = encoded_visions.iter().map(|v| v.merged_tokens).sum();
        let total_prefill_tokens = text_prompt_tokens + vision_tokens_injected;
        let max_seq = self.gpu.max_seq_len();
        if total_prefill_tokens > max_seq {
            return Err(format!(
                "encoded multimodal prompt length {total_prefill_tokens} exceeds max_seq_len {max_seq}"
            ));
        }

        // 10 ms 4-Queue Lyapunov endocrine step + adaptive lookahead fanout update.
        let action = endocrine_controller_step(
            1.1,
            self.queues.q_vram,
            self.queues.q_bus,
            self.queues.q_dram,
            self.queues.q_tbw,
            2.0,
            0.72,
            20.0,
            false,
        );
        self.queues.update_tick(&action, 0.85, 1.40, 1.60, 0.25, 0.08);
        self.lookahead_policy.set_fanout(action.b_ssd);

        // Prefill phase with Prefix KV / `DeltaNet` multi-turn snapshot reuse (`0.0` drift parity).
        let t_prefill = Instant::now();
        let mut prefill_step = 0usize;
        let mut prefix_cache_hit_tokens = 0usize;
        let ext_sampling = self.pending_extended_sampling.take();
        let has_ext_penalties = ext_sampling.is_some_and(|p| {
            p.min_p > 0.0
                || p.presence_penalty != 0.0
                || p.frequency_penalty != 0.0
                || (p.repetition_penalty - 1.0).abs() > 1e-6
        });
        self.prompt_lookup_ring.reset();
        for seg in &text_segments {
            self.prompt_lookup_ring.ingest_slice(seg);
        }
        if let Some(ref mut sampler) = self.gpu_sampler {
            let _ = sampler.reset_history(&mut *self.cortex);
        }
        self.last_prefix_match_tier = None;
        let mut park_short_side_active = false;
        if encoded_visions.is_empty() {
            let prefill_prefix_ids = &text_segments[0];
            let fp = self.gpu.model_fingerprint_crc32c();
            let layout_sig = self.park_layout_signature();

            // `M23` COLI_PARK: Auto-park an active long main conversation if a short divergent
            // side request interrupts it (e.g., Solace 1-tok, /v1/systemone, title summary, ROS 2).
            if !self.park_status().0 {
                let park_cfg = self.conversation_park.config();
                let should_auto_park = self.last_main_turn_checkpoint.as_ref().is_some_and(|m| {
                    m.snapshot.model_fingerprint_crc32c == fp
                        && m.tokens.len() >= park_cfg.min_tokens
                        && !prefill_prefix_ids.starts_with(&m.tokens)
                        && prefill_prefix_ids.len() < park_cfg.min_tokens
                        && prefill_prefix_ids.len().saturating_add(max_new_tokens)
                            <= park_cfg.max_short_gen
                });
                if should_auto_park {
                    let _ = self.park_last_main_turn();
                }
            }

            let mut restored = 0usize;
            if self.park_status().0 {
                match self.conversation_park.classify_incoming(
                    prefill_prefix_ids,
                    max_new_tokens,
                    fp,
                    layout_sig,
                    tainted,
                ) {
                    ParkDecision::RestoreParkedMain => {
                        if let Ok(parked) = self.conversation_park.try_restore(
                            prefill_prefix_ids,
                            fp,
                            layout_sig,
                            tainted,
                        ) {
                            let mtp_valid = parked
                                .mtp_companion_state
                                .as_deref()
                                .map_or(true, |b| decode_mtp_companion(b).is_ok());
                            let lcp = parked.parked_tokens.len();
                            if mtp_valid
                                && lcp < prefill_prefix_ids.len()
                                && self.restore_snapshot_to_runtime(
                                    &parked.recurrent_state,
                                    prefill_prefix_ids,
                                    lcp,
                                    false,
                                    false,
                                )?
                            {
                                restored = lcp;
                                self.last_prefix_match_tier =
                                    Some(RadixMatchTier::Tier2ExactPrefix);
                            }
                        }
                    }
                    ParkDecision::KeepParkedForShortSideRequest => {
                        park_short_side_active = true;
                    }
                    ParkDecision::DropParkedForNewLongSession => {
                        let _ = self.conversation_park.drop_parked();
                    }
                }
            }

            if restored == 0 {
                let allow_handoff_full_exact =
                    imported_exact_tokens.as_deref() == Some(prefill_prefix_ids);
                restored = if allow_handoff_full_exact {
                    self.try_restore_prefix_cache_exact(prefill_prefix_ids, tainted)?
                        .0
                } else {
                    self.try_restore_prefix_cache(prefill_prefix_ids, tainted)?
                };
            }
            prefix_cache_hit_tokens = restored;
            prefill_step = restored;

            // Collect ordered snapshot checkpoints strictly inside `(restored .. total_prefill_tokens)`:
            // (len, pinned_immutable_root, is_pre_answer).
            let mut raw_cps: Vec<(usize, bool, bool)> = Vec::with_capacity(3);
            if let Some(sb) = sys_boundary_len {
                if sb > restored && sb < prefill_prefix_ids.len() {
                    raw_cps.push((sb, true, false));
                }
            }
            if let Some(ub) = user_boundary_len {
                if ub > restored && ub < prefill_prefix_ids.len() {
                    raw_cps.push((ub, false, false));
                }
            }
            if let Some(pa) = pre_answer_anchor_len {
                if pa > restored && pa < prefill_prefix_ids.len() {
                    raw_cps.push((pa, false, true));
                }
            }
            raw_cps.sort_unstable_by_key(|&(len, _, _)| len);
            let mut checkpoints: Vec<(usize, bool, bool)> = Vec::with_capacity(raw_cps.len());
            for (len, pinned, pre_ans) in raw_cps {
                if let Some(last) = checkpoints.last_mut() {
                    if last.0 == len {
                        last.1 |= pinned;
                        last.2 |= pre_ans;
                        continue;
                    }
                }
                checkpoints.push((len, pinned, pre_ans));
            }

            let mut cursor = restored;
            for (cp, is_pinned_root, is_pre_answer) in checkpoints {
                let (last_b, prefill_cancelled) = self.prefill_text_slice(
                    &prefill_prefix_ids[cursor..cp],
                    &mut prefill_step,
                    total_prefill_tokens,
                    &hooks,
                )?;
                if prefill_cancelled {
                    let _ = self.reset_turn_state();
                    return Ok(early_cancelled_report(
                        self,
                        text_prompt_tokens,
                        vision_tokens_injected,
                        t_prefill.elapsed().as_secs_f64() * 1000.0,
                        prefix_cache_hit_tokens,
                    ));
                }
                let _ = self.capture_prefix_snapshot_opts(
                    &prefill_prefix_ids[..cp],
                    tainted,
                    last_b,
                    is_pinned_root,
                    is_pre_answer,
                    !park_short_side_active,
                );
                // Bridge MTP across split boundary `cp - 1 -> prefill_prefix_ids[cp]`.
                if self.mtp_enabled && self.mtp_gpu.is_some() && cp < prefill_prefix_ids.len() {
                    let src_m = last_b.saturating_sub(1).min(MAX_BATCH_M - 1);
                    self.advance_mtp_kv_step(prefill_prefix_ids[cp], src_m)?;
                }
                cursor = cp;
            }
            if cursor == prefill_prefix_ids.len() {
                self.gpu
                    .run_final_lm_head_on_device(&mut *self.cortex, &mut self.logits)
                    .map_err(|e| format!("0-prefill run_final_lm_head_on_device failed: {e}"))?;
                if self.lm_head_lora.is_some() && !self.gpu.has_gpu_lm_head_lora() {
                    self.apply_lm_head_lora_for_current_m0()?;
                }
            } else {
                let (_, prefill_cancelled) = self.prefill_text_slice(
                    &prefill_prefix_ids[cursor..],
                    &mut prefill_step,
                    total_prefill_tokens,
                    &hooks,
                )?;
                if prefill_cancelled {
                    let _ = self.reset_turn_state();
                    return Ok(early_cancelled_report(
                        self,
                        text_prompt_tokens,
                        vision_tokens_injected,
                        t_prefill.elapsed().as_secs_f64() * 1000.0,
                        prefix_cache_hit_tokens,
                    ));
                }
            }
        } else {
            let safe_image_pad_id = if (vis_image_pad_id as usize) < vocab_size {
                vis_image_pad_id
            } else if self.ple_eos_id != 0 {
                0
            } else {
                1u32.min(vocab_size.saturating_sub(1) as u32)
            };

            let mut seg0_cursor = 0usize;
            let mut prev_last_batch_len = 0usize;
            let mut prev_from_snapshot = false;

            let mut mm_prefix_tokens: Vec<u32> = Vec::with_capacity(
                text_segments
                    .iter()
                    .take(encoded_visions.len())
                    .map(Vec::len)
                    .sum::<usize>()
                    + vision_tokens_injected,
            );
            let mut mm_sam_text_tokens: Vec<u32> = Vec::new();
            for idx_img in 0..encoded_visions.len() {
                if let Some(seg) = text_segments.get(idx_img) {
                    mm_prefix_tokens.extend_from_slice(seg);
                    mm_sam_text_tokens.extend_from_slice(seg);
                }
                let patch_count = encoded_visions[idx_img]
                    .merged_h
                    .saturating_mul(encoded_visions[idx_img].merged_w);
                mm_prefix_tokens.resize(mm_prefix_tokens.len() + patch_count, safe_image_pad_id);
            }
            let tail_non_empty = text_segments.last().is_some_and(|s| !s.is_empty());

            // 1-slot multimodal prefix snapshot restore (`system + tools + <|vision_start|> + ViT patches`).
            let mut mm_restored = false;
            if tail_non_empty && !mm_prefix_tokens.is_empty() {
                let fp = self.gpu.model_fingerprint_crc32c();
                let cached_opt = self.cached_multimodal_prefix.as_ref().and_then(|entry| {
                    if entry.tainted == tainted
                        && entry.snapshot.model_fingerprint_crc32c == fp
                        && entry.img_crcs == img_crcs
                        && entry.prefix_tokens == mm_prefix_tokens
                    {
                        Some((
                            entry.prefix_tokens.clone(),
                            entry.sam_text_tokens.clone(),
                            entry.mrope_next_pos,
                            entry.last_batch_len.max(1),
                            entry.snapshot.clone(),
                        ))
                    } else {
                        None
                    }
                });
                if let Some((prefix_toks, sam_toks, mrope_pos, saved_b, snap)) = cached_opt {
                    let lcp = prefix_toks.len();
                    if self
                        .gpu
                        .restore_prefix_state(&mut *self.cortex, &snap)
                        .is_ok()
                    {
                        let mut mtp_ok = true;
                        if self.mtp_enabled && self.mtp_gpu.is_some() {
                            mtp_ok = false;
                            let has_hc_hidden =
                                !self.gpu.is_hc4() || !snap.last_hidden_bytes.is_empty();
                            if let Some(ref comp) = snap.mtp_companion {
                                if lcp == 1 && comp.mtp_seq_pos == 0 && has_hc_hidden {
                                    if let Some(mtp_gpu) = self.mtp_gpu.as_mut() {
                                        if mtp_gpu.reset_state(&mut *self.cortex).is_ok() {
                                            self.mtp_pos = 0;
                                            mtp_ok = true;
                                        }
                                    }
                                } else if lcp >= 2
                                    && comp.mtp_seq_pos == lcp - 1
                                    && has_hc_hidden
                                {
                                    if let Some(ref ms) = comp.mtp_snapshot {
                                        if let Some(mtp_gpu) = self.mtp_gpu.as_mut() {
                                            if mtp_gpu
                                                .restore_prefix_state(&mut *self.cortex, ms)
                                                .is_ok()
                                            {
                                                self.mtp_pos = comp.mtp_seq_pos;
                                                mtp_ok = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if mtp_ok {
                            self.advance_ple_context(&prefix_toks);
                            for &tid in &sam_toks {
                                self.sam.insert_token(tid);
                            }
                            self.pos = lcp;
                            self.mrope_next_pos = mrope_pos;
                            self.state_dirty = lcp > 0;
                            prefix_cache_hit_tokens = lcp;
                            prefill_step = lcp;
                            prev_last_batch_len = saved_b;
                            prev_from_snapshot = true;
                            mm_restored = true;
                        } else {
                            self.reset_turn_state()?;
                        }
                    } else {
                        self.reset_turn_state()?;
                    }
                }
            }

            if !mm_restored {
                // System-prompt-only prefix-cache restore & capture on multimodal turns
                // (strictly before `<|im_start|>user\n` / `<|vision_start|>`, so 0 visual KV ever enters
                // the system-only snapshot). Aligned on `&text_segments[0][..sb]` on both capture and
                // restore; on warm hit (`restored > 0 && restored == sb`), restores `last_batch_len >= 1`
                // so `1L MTP` boundary bridging executes against restored `hc_streams[0]` (`mtp_pos + 1 == pos`).
                if let Some(sb) = sys_boundary_len {
                    let (restored, restored_batch_len) =
                        self.try_restore_prefix_cache_exact(&text_segments[0][..sb], tainted)?;
                    prefix_cache_hit_tokens = restored;
                    prefill_step = restored;
                    seg0_cursor = restored;

                    if restored < sb {
                        let (last_b, prefill_cancelled) = self.prefill_text_slice(
                            &text_segments[0][restored..sb],
                            &mut prefill_step,
                            total_prefill_tokens,
                            &hooks,
                        )?;
                        if prefill_cancelled {
                            let _ = self.reset_turn_state();
                            return Ok(early_cancelled_report(
                                self,
                                text_prompt_tokens,
                                vision_tokens_injected,
                                t_prefill.elapsed().as_secs_f64() * 1000.0,
                                prefix_cache_hit_tokens,
                            ));
                        }
                        let _ = self.capture_prefix_snapshot_opts(
                            &text_segments[0][..sb],
                            tainted,
                            last_b,
                            true,
                            false,
                            false,
                        );
                        prev_last_batch_len = last_b;
                        prev_from_snapshot = false;
                        seg0_cursor = sb;
                    } else if restored > 0 && restored == sb {
                        prev_last_batch_len = restored_batch_len.max(1);
                        prev_from_snapshot = true;
                    }
                }

                for (idx_img, vis_out) in encoded_visions.iter().enumerate() {
                    let seg_slice = if idx_img == 0 {
                        &text_segments[0][seg0_cursor..]
                    } else {
                        &text_segments[idx_img][..]
                    };
                    if !seg_slice.is_empty() {
                        if prev_last_batch_len > 0
                            && self.mtp_enabled
                            && self.mtp_gpu.is_some()
                            && self.mtp_pos < self.pos
                        {
                            let src_m = if prev_from_snapshot {
                                0
                            } else {
                                prev_last_batch_len.saturating_sub(1).min(MAX_BATCH_M - 1)
                            };
                            self.advance_mtp_kv_step(seg_slice[0], src_m)?;
                        }
                        let (last_b, prefill_cancelled) = self.prefill_text_slice(
                            seg_slice,
                            &mut prefill_step,
                            total_prefill_tokens,
                            &hooks,
                        )?;
                        if prefill_cancelled {
                            let _ = self.reset_turn_state();
                            return Ok(early_cancelled_report(
                                self,
                                text_prompt_tokens,
                                vision_tokens_injected,
                                t_prefill.elapsed().as_secs_f64() * 1000.0,
                                prefix_cache_hit_tokens,
                            ));
                        }
                        prev_last_batch_len = last_b;
                        prev_from_snapshot = false;
                    }
                    if vis_out.merged_h.saturating_mul(vis_out.merged_w) > 0 {
                        if prev_last_batch_len > 0
                            && self.mtp_enabled
                            && self.mtp_gpu.is_some()
                            && self.mtp_pos < self.pos
                        {
                            let src_m = if prev_from_snapshot {
                                0
                            } else {
                                prev_last_batch_len.saturating_sub(1).min(MAX_BATCH_M - 1)
                            };
                            self.advance_mtp_kv_step(safe_image_pad_id, src_m)?;
                        }
                        let (last_b, vis_cancelled) = self.inject_visual_grid(
                            vis_out,
                            vis_image_pad_id,
                            h_dim,
                            &mut prefill_step,
                            total_prefill_tokens,
                            &hooks,
                        )?;
                        if vis_cancelled {
                            let _ = self.reset_turn_state();
                            return Ok(early_cancelled_report(
                                self,
                                text_prompt_tokens,
                                vision_tokens_injected,
                                t_prefill.elapsed().as_secs_f64() * 1000.0,
                                prefix_cache_hit_tokens,
                            ));
                        }
                        prev_last_batch_len = last_b;
                        prev_from_snapshot = false;
                    }
                }

                if tail_non_empty
                    && !mm_prefix_tokens.is_empty()
                    && self.pos == mm_prefix_tokens.len()
                {
                    let src_m = if prev_from_snapshot {
                        0
                    } else {
                        prev_last_batch_len.saturating_sub(1).min(MAX_BATCH_M - 1)
                    };
                    if let Ok(snap) =
                        self.build_prefix_snapshot_with_mtp(&mm_prefix_tokens, src_m)
                    {
                        self.cached_multimodal_prefix = Some(CachedMultimodalPrefixEntry {
                            tainted,
                            img_crcs: img_crcs.clone(),
                            prefix_tokens: mm_prefix_tokens,
                            sam_text_tokens: mm_sam_text_tokens,
                            mrope_next_pos: self.mrope_next_pos,
                            last_batch_len: prev_last_batch_len.max(1),
                            snapshot: snap,
                        });
                    }
                }
            }
            if let Some(tail_seg) = text_segments.last() {
                if !tail_seg.is_empty() {
                    if prev_last_batch_len > 0
                        && self.mtp_enabled
                        && self.mtp_gpu.is_some()
                        && self.mtp_pos < self.pos
                    {
                        let src_m = if prev_from_snapshot {
                            0
                        } else {
                            prev_last_batch_len.saturating_sub(1).min(MAX_BATCH_M - 1)
                        };
                        self.advance_mtp_kv_step(tail_seg[0], src_m)?;
                    }
                    let (_, tail_cancelled) = self.prefill_text_slice(
                        tail_seg,
                        &mut prefill_step,
                        total_prefill_tokens,
                        &hooks,
                    )?;
                    if tail_cancelled {
                        let _ = self.reset_turn_state();
                        return Ok(early_cancelled_report(
                            self,
                            text_prompt_tokens,
                            vision_tokens_injected,
                            t_prefill.elapsed().as_secs_f64() * 1000.0,
                            prefix_cache_hit_tokens,
                        ));
                    }
                }
            }
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        let first_token_logits = self.logits[..vocab_size].to_vec();

        if num_layers > 0 {
            let executed_prefill = total_prefill_tokens.saturating_sub(prefix_cache_hit_tokens).max(1);
            let prefill_per_layer_ms =
                (prefill_ms / (executed_prefill as f64) / (num_layers as f64)).max(0.05);
            self.lookahead_policy
                .observe_timings(0.7654, prefill_per_layer_ms);
        }

        // Autoregressive decode phase with Clause 8 elastic VRAM monitor, Clause 10 adaptive
        // `M = 1..4` lossless greedy verification, nucleus (`top_p`) sampling, UTF-8-safe
        // `stop_sequences`, and true per-token streaming + instant cancellation.
        let im_end_id = self.tokenizer.im_end_id();
        let eot_id = self.tokenizer.endoftext_id();
        let think_close_token_id: Option<u32> = self
            .tokenizer
            .token_to_id(THINK_CLOSE)
            .or_else(|| {
                let ids = self.tokenizer.encode(THINK_CLOSE);
                if ids.len() == 1 && self.tokenizer.id_to_token(ids[0]) == Some(THINK_CLOSE) {
                    Some(ids[0])
                } else {
                    None
                }
            })
            .filter(|&id| (id as usize) < vocab_size);
        let is_stop = |tok: u32| Some(tok) == im_end_id || Some(tok) == eot_id;
        let gen_limit = max_new_tokens.min(max_seq.saturating_sub(self.pos));
        let mut generated_ids: Vec<u32> = Vec::with_capacity(gen_limit);
        let greedy_gpu = !temperature.is_finite() || temperature <= 1e-5;
        let mut rng_state: u64 = opts
            .seed
            .unwrap_or_else(|| 0x9E37_79B9_7F4A_7C15u64 ^ (self.turn_counter as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        let has_stream_or_stop = on_token.is_some() || !opts.stop_sequences.is_empty();
        let mut stream_decoder = IncrementalUtf8StreamDecoder::new(true);
        let mut emitted_bytes = 0usize;
        let mut finish_by_stop = false;
        let mut cancelled = false;
        let mut stop_truncated_text: Option<String> = None;

        let mut gbnf_masker: Option<TokenGbnfMasker> = match opts.gbnf_grammar {
            Some(src) if !src.is_empty() => {
                Some(TokenGbnfMasker::compile(src, &self.tokenizer, vocab_size)?)
            }
            _ => None,
        };
        let t_decode = Instant::now();
        let mut ttft_ms = prefill_ms;
        if hooks.poll_cancelled_and_progress() {
            cancelled = true;
        }
        if gen_limit > 0 && !cancelled {
            for idx in 0..vocab_size {
                self.masked_logits[idx] = if self.valid_vocab_mask[idx] {
                    self.logits[idx]
                } else {
                    f32::NEG_INFINITY
                };
            }
            if let Some(ref masker) = gbnf_masker {
                masker.mask_logits(
                    &mut self.masked_logits[..vocab_size],
                    &self.valid_vocab_mask[..vocab_size],
                )?;
            }
            let (mut cur_top1_prob, cur_norm_ent) =
                logit_uncertainty_metrics(&self.masked_logits[..vocab_size]);
            let mut cur_tok = if max_new_tokens == 1 && !opts.allowed_token_ids.is_empty() {
                crate::logprob_capture::pick_constrained_argmax(
                    &self.masked_logits[..vocab_size],
                    opts.allowed_token_ids,
                )
                .unwrap_or_else(|| sample_token_f32(&self.masked_logits[..vocab_size], 0.0))
            } else if greedy_gpu && !has_ext_penalties {
                sample_token_f32(&self.masked_logits[..vocab_size], 0.0)
            } else {
                let gpu_tok = if gbnf_masker.is_none()
                    && (self.lm_head_lora.is_none() || self.gpu.has_gpu_lm_head_lora())
                {
                    let _ = self.gpu.mask_invalid_device_logits(&mut *self.cortex);
                    let (l_buf, l_off) = self.gpu.device_logits_buffer();
                    let gparams = if let Some(p) = ext_sampling {
                        GpuSamplerParams {
                            temperature: p.temperature,
                            top_p: p.top_p,
                            min_p: p.min_p,
                            presence_penalty: p.presence_penalty,
                            frequency_penalty: p.frequency_penalty,
                            repetition_penalty: p.repetition_penalty,
                            seed: rng_state,
                            auto_record_sampled: false,
                        }
                    } else {
                        GpuSamplerParams::stochastic(temperature, opts.top_p, 0.0, rng_state)
                    };
                    rng_state = xorshift64star_step(rng_state);
                    self.gpu_sampler
                        .as_mut()
                        .and_then(|s| {
                            s.sample_from_device_logits(&mut *self.cortex, l_buf, l_off, &gparams, 0)
                                .ok()
                        })
                        .filter(|&t| (t as usize) < vocab_size && self.valid_vocab_mask[t as usize])
                } else {
                    None
                };
                if let Some(tok) = gpu_tok {
                    tok
                } else if has_ext_penalties {
                    let p = ext_sampling.expect("checked");
                    sample_logits_extended_f32(
                        &self.masked_logits[..vocab_size],
                        &generated_ids,
                        &p,
                        &mut rng_state,
                    )
                } else {
                    sample_token_top_p_f32(
                        &self.masked_logits[..vocab_size],
                        temperature,
                        opts.top_p,
                        &mut rng_state,
                    )
                }
            };
            ttft_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

            let high_uncertainty0 =
                cur_top1_prob < 0.15 || cur_norm_ent > 0.72 || self.last_routing_dispersion > 0.85;
            let mut next_step_top_k: Option<usize> = None;
            if high_uncertainty0 && self.sensory_ring.try_begin_reflection_turn() {
                next_step_top_k = Some((base_top_k + 1).min(max_experts));
            }
            if let Some(ref mut masker) = gbnf_masker {
                masker.advance_token(cur_tok)?;
            }

            if is_stop(cur_tok) {
                finish_by_stop = true;
            } else {
                generated_ids.push(cur_tok);
                self.sam.insert_token(cur_tok);
                self.prompt_lookup_ring.push_token(cur_tok);
                if let Some(ref mut sampler) = self.gpu_sampler {
                    let _ = sampler.record_token(&mut *self.cortex, cur_tok);
                }
                if has_stream_or_stop {
                    let (hit_u, canc) = stream_decoder.step_check_and_emit(
                        &self.tokenizer,
                        generated_ids.len(),
                        cur_tok,
                        total_prefill_tokens,
                        opts.stop_sequences,
                        &mut emitted_bytes,
                        &mut on_token,
                        &mut stop_truncated_text,
                    );
                    if hit_u {
                        finish_by_stop = true;
                    }
                    if canc {
                        cancelled = true;
                    }
                } else {
                    let _ = stream_decoder.push_token(&self.tokenizer, cur_tok);
                }

                if !finish_by_stop && !cancelled {
                    if greedy_gpu {
                        let mut decode_iter: usize = 0;
                        let mut draft_buf = [0u32; MAX_BATCH_M - 1];
                        let mut pos_thws = [[0u32; 3]; MAX_BATCH_M];
                        let mut last_committed_m: usize = 0;

                        while generated_ids.len() < gen_limit && self.pos < max_seq {
                            if hooks.poll_cancelled_and_progress() {
                                cancelled = true;
                                break;
                            }
                            // Clause 8: Re-check live free VRAM at decode start and every 16 steps.
                            if decode_iter == 0 || (decode_iter & 15) == 0 {
                                let _ = self.sync_elastic_vq_cache_vram(4)?;
                            }
                            decode_iter += 1;

                            let remaining = gen_limit - generated_ids.len();
                            let pos_avail = max_seq - self.pos;
                            let max_batch_here = remaining
                                .min(pos_avail)
                                .min(self.runtime_max_spec_width());

                            // B0 + Cycle 2 + v3.7 + v4.0: Query 0-ms SAM/PromptLookup under
                            // SpeculativeMissGate + ConfidenceSpecGate (`M=4/8/12`), keeping 1L MTP capped at M<=4.
                            let allow_spec_here = self.speculative_enabled
                                && gbnf_masker.is_none()
                                && next_step_top_k.is_none()
                                && !self.vram_pressure
                                && max_batch_here >= 2;
                            let lookup_prop = query_lookup_drafts_decoupled_with_gates(
                                &self.sam,
                                &self.prompt_lookup_ring,
                                &self.slab_miss_gate,
                                &self.confidence_spec_gate,
                                allow_spec_here,
                                allow_spec_here,
                                allow_spec_here,
                                self.runtime_max_spec_width(),
                                max_batch_here,
                                f64::from(self.h_gpu_ema),
                            );
                            let raw_drafts = lookup_prop.len;
                            let lookup_match_len = lookup_prop.matched_ngram_len;
                            let mut draft_probs = [0.0f64; MAX_BATCH_M - 1];
                            if raw_drafts > 0 {
                                draft_buf[..raw_drafts].copy_from_slice(lookup_prop.as_slice());
                                draft_probs[..raw_drafts].copy_from_slice(lookup_prop.probs_slice());
                            }
                            let miss_cap =
                                apply_slab_miss_gate_to_width(max_batch_here, &self.slab_miss_gate);
                            let mtp_allowed_here = self.mtp_enabled
                                && self.mtp_gpu.is_some()
                                && !self.confidence_spec_gate.needs_t1_probe();
                            let gate_cap_here = resolve_spec_gate_cap(
                                allow_spec_here,
                                self.runtime_max_spec_width(),
                                miss_cap,
                                raw_drafts,
                                lookup_match_len,
                                f64::from(self.h_gpu_ema),
                                mtp_allowed_here,
                            );
                            let ema_bucket = self
                                .online_spec_gate
                                .select_bucket_capped(gate_cap_here);
                            let ema_cap = ema_bucket.as_width().min(gate_cap_here);
                            let avail_drafts = raw_drafts.min(ema_cap.saturating_sub(1));
                            let round_t0 = Instant::now();
                            let gen_before_round = generated_ids.len();

                            let h_gpu = self.h_gpu_ema;
                            let mut used_mtp = false;
                            let mut mtp_written_count: usize = 0;
                            let old_mtp_pos = self.mtp_pos;
                            let mut mtp_feats_opt: Option<[f64; 5]> = None;

                            let selected_m = if allow_spec_here
                                && next_step_top_k.is_none()
                                && ema_cap >= 2
                                && !self.vram_pressure
                            {
                                if avail_drafts >= 1 {
                                    (avail_drafts + 1).min(ema_cap)
                                } else if mtp_allowed_here {
                                    let ple_tot = self.ple_hits + self.ple_misses;
                                    let ple_hit_rate = if ple_tot > 0 {
                                        (self.ple_hits as f64) / (ple_tot as f64)
                                    } else {
                                        0.90
                                    };
                                    let mtp_conf = f64::from(cur_top1_prob).clamp(0.0, 1.0);
                                    let want = (ema_cap - 1).min(max_batch_here - 1);
                                    let got = self.run_mtp_draft_chain(
                                        cur_tok,
                                        last_committed_m,
                                        want,
                                        &mut draft_buf,
                                    )?;
                                    if got >= 1 {
                                        used_mtp = true;
                                        mtp_written_count = got;
                                        let base_p = f64::from(cur_top1_prob).clamp(0.45, 0.95);
                                        let mut decay = 1.0f64;
                                        for slot in draft_probs.iter_mut().take(got) {
                                            *slot = (base_p * decay).clamp(0.05, 0.96);
                                            decay *= f64::from(DEFAULT_MTP_DEPTH_DECAY_GAMMA);
                                        }
                                        mtp_feats_opt = Some([
                                            1.0,
                                            mtp_conf,
                                            mtp_conf,
                                            f64::from(h_gpu),
                                            ple_hit_rate,
                                        ]);
                                        self.turn_mtp_draft_steps += 1;
                                        got + 1
                                    } else {
                                        1
                                    }
                                } else {
                                    1
                                }
                            } else {
                                1
                            };
                            let m_width = selected_m.clamp(1, max_batch_here);

                            let _ = self
                                .cortex
                                .wake_p0_if_needed()
                                .map_err(|e| format!("wake_p0_if_needed failed: {e}"))?;
                            // ENG-07: On non-MTP steps, advance MTP KV for `(h_{pos-1}, cur_tok)`
                            // BEFORE trunk overwrites `hc_streams[last_committed_m]`.
                            if !used_mtp && self.mtp_enabled && self.mtp_gpu.is_some() {
                                self.advance_mtp_kv_step(cur_tok, last_committed_m)?;
                            }
                            self.gpu
                                .begin_token_hidden(cur_tok, &mut self.hidden_batch[0])
                                .map_err(|e| format!("begin_token_hidden(m=0) failed: {e}"))?;
                            self.ple_batch_tokens[0] = cur_tok;
                            let p0 = self.mrope_next_pos;
                            pos_thws[0] = [p0, p0, p0];
                            for m in 1..m_width {
                                self.gpu
                                    .begin_token_hidden(draft_buf[m - 1], &mut self.hidden_batch[m])
                                    .map_err(|e| format!("begin_token_hidden(m={m}) failed: {e}"))?;
                                self.ple_batch_tokens[m] = draft_buf[m - 1];
                                let pm = p0.saturating_add(m as u32);
                                pos_thws[m] = [pm, pm, pm];
                            }

                            let head_mode = if gbnf_masker.is_some() {
                                FinalHeadMode::FullLogits
                            } else {
                                FinalHeadMode::GreedyStats
                            };
                            let out = self.forward_current_batch_with_head_mode(
                                m_width,
                                &pos_thws[..m_width],
                                next_step_top_k,
                                head_mode,
                            )?;

                            let mut accepted_tau: usize = 1;
                            let mut hit_stop = false;
                            let mut final_next_top_k: Option<usize> = None;

                            for j in 0..m_width {
                                let (mut y_j, top1_j, ent_j) = if let Some(ref masker) = gbnf_masker {
                                    for idx in 0..vocab_size {
                                        self.masked_logits[idx] = if self.valid_vocab_mask[idx] {
                                            self.logits[idx]
                                        } else {
                                            f32::NEG_INFINITY
                                        };
                                    }
                                    masker.mask_logits(
                                        &mut self.masked_logits[..vocab_size],
                                        &self.valid_vocab_mask[..vocab_size],
                                    )?;
                                    let (t1, ent) =
                                        logit_uncertainty_metrics(&self.masked_logits[..vocab_size]);
                                    let tok = sample_token_f32(&self.masked_logits[..vocab_size], 0.0);
                                    (tok, t1, ent)
                                } else {
                                    (out.argmax_ids[j], out.top1_probs[j], out.entropies[j])
                                };
                                let disp_j = out.mean_dispersions[j];

                                let step_ms = round_t0.elapsed().as_secs_f64() * 1000.0;
                                let topk_dec = self.uncertainty_top_k.observe_step(
                                    ent_j,
                                    top1_j,
                                    disp_j,
                                    step_ms,
                                    max_experts,
                                );
                                let triggers_reflection = topk_dec.escalated
                                    && self.sensory_ring.reflection_turns_used() < MAX_REFLECTION_TURNS
                                    && self.sensory_ring.try_begin_reflection_turn();
                                final_next_top_k = if triggers_reflection {
                                    Some(topk_dec.active_top_k.max(base_top_k).min(max_experts))
                                } else {
                                    None
                                };
                                match self.tokenizer.id_to_token(y_j) {
                                    Some(THINK_OPEN) => self.thinking_budget.enter_think(),
                                    Some(THINK_CLOSE) => self.thinking_budget.exit_think(),
                                    _ => {}
                                }
                                let mut injected_think_close = false;
                                if gbnf_masker.is_none()
                                    && matches!(
                                        self.thinking_budget.observe_token(ent_j),
                                        ThinkingBudgetAction::InjectThinkClose { .. }
                                    )
                                {
                                    self.thinking_budget.exit_think();
                                    if let Some(close_id) = think_close_token_id {
                                        if y_j != close_id && !is_stop(y_j) {
                                            y_j = close_id;
                                            injected_think_close = true;
                                        }
                                    }
                                }

                                cur_top1_prob = top1_j;
                                self.last_routing_dispersion = disp_j;
                                if let Some(ref mut masker) = gbnf_masker {
                                    masker.advance_token(y_j)?;
                                }

                                if is_stop(y_j) {
                                    hit_stop = true;
                                    finish_by_stop = true;
                                    accepted_tau = j + 1;
                                    break;
                                }

                                generated_ids.push(y_j);
                                self.sam.insert_token(y_j);
                                cur_tok = y_j;
                                accepted_tau = j + 1;

                                if has_stream_or_stop {
                                    let (hit_u, canc) = stream_decoder.step_check_and_emit(
                                        &self.tokenizer,
                                        generated_ids.len(),
                                        y_j,
                                        total_prefill_tokens,
                                        opts.stop_sequences,
                                        &mut emitted_bytes,
                                        &mut on_token,
                                        &mut stop_truncated_text,
                                    );
                                    if hit_u {
                                        hit_stop = true;
                                        finish_by_stop = true;
                                        break;
                                    }
                                    if canc {
                                        hit_stop = true;
                                        cancelled = true;
                                        break;
                                    }
                                } else {
                                    let _ = stream_decoder.push_token(&self.tokenizer, y_j);
                                }

                                if generated_ids.len() >= gen_limit
                                    || j + 1 >= m_width
                                    || triggers_reflection
                                    || injected_think_close
                                    || draft_buf[j] != y_j
                                {
                                    break;
                                }
                            }

                            self.gpu
                                .commit_speculative_deltanet_step_on_device(
                                    &mut *self.cortex,
                                    m_width,
                                    accepted_tau,
                                )
                                .map_err(|e| {
                                    format!(
                                        "commit_speculative_deltanet_step_on_device(m={m_width}, tau={accepted_tau}) failed: {e}"
                                    )
                                })?;
                            let committed_ple = self.ple_batch_tokens;
                            self.advance_ple_context(&committed_ple[..accepted_tau]);
                            last_committed_m = accepted_tau.saturating_sub(1);
                            self.commit_final_layer_telemetry(accepted_tau, &out.sleep_hits_per_tok);
                            self.pos += accepted_tau;
                            self.committed_kv_tokens
                                .extend_from_slice(&committed_ple[..accepted_tau]);
                            self.last_committed_src_m = last_committed_m;
                            self.mrope_next_pos =
                                self.mrope_next_pos.saturating_add(accepted_tau as u32);
                            next_step_top_k = final_next_top_k;

                            if used_mtp {
                                let prop_drafts = m_width - 1;
                                let acc_drafts = accepted_tau.saturating_sub(1);
                                let written_end = old_mtp_pos.saturating_add(mtp_written_count);
                                let target_mtp_pos = old_mtp_pos.saturating_add(accepted_tau);
                                if written_end > target_mtp_pos {
                                    if let Some(mtp_gpu) = self.mtp_gpu.as_mut() {
                                        mtp_gpu
                                            .truncate_to_pos(
                                                &mut *self.cortex,
                                                target_mtp_pos,
                                                written_end,
                                            )
                                            .map_err(|e| {
                                                format!(
                                                    "MTP reject truncate_to_pos({target_mtp_pos}, {written_end}) failed: {e}"
                                                )
                                            })?;
                                    }
                                    self.mtp_pos = target_mtp_pos;
                                } else if written_end < target_mtp_pos {
                                    self.mtp_pos = written_end;
                                    let tail_idx = mtp_written_count.saturating_sub(1);
                                    self.advance_mtp_kv_step(draft_buf[tail_idx], tail_idx)?;
                                } else {
                                    self.mtp_pos = target_mtp_pos;
                                }
                                self.turn_mtp_proposed_drafts += prop_drafts as u64;
                                self.turn_mtp_accepted_drafts += acc_drafts as u64;
                                self.turn_spec_proposed_drafts += prop_drafts as u64;
                                self.turn_spec_accepted_drafts += acc_drafts as u64;
                                self.spec_accept_ema =
                                    update_spec_accept_ema(self.spec_accept_ema, acc_drafts, prop_drafts);
                                if let Some(mf) = mtp_feats_opt {
                                    let realized_alpha = (acc_drafts as f64) / (prop_drafts.max(1) as f64);
                                    self.hybrid_gate.mtp_rls.update(
                                        mf,
                                        realized_alpha,
                                        prop_drafts,
                                        acc_drafts,
                                        false,
                                    );
                                }
                            } else {
                                if self.mtp_enabled && self.mtp_gpu.is_some() {
                                    let n_adv = accepted_tau.saturating_sub(1);
                                    if n_adv > 0 {
                                        if self.mtp_batched_kv_prefill_enabled {
                                            let src_ms: [usize; MAX_BATCH_M] =
                                                core::array::from_fn(|m| m);
                                            self.advance_mtp_kv_batch(
                                                &draft_buf[..n_adv],
                                                &src_ms[..n_adv],
                                            )?;
                                        } else {
                                            for m in 0..n_adv {
                                                self.advance_mtp_kv_step(draft_buf[m], m)?;
                                            }
                                        }
                                    }
                                }
                                if m_width >= 2 {
                                    let prop_drafts = m_width - 1;
                                    let acc_drafts = accepted_tau.saturating_sub(1);
                                    self.turn_spec_proposed_drafts += prop_drafts as u64;
                                    self.turn_spec_accepted_drafts += acc_drafts as u64;
                                    self.spec_accept_ema = update_spec_accept_ema(
                                        self.spec_accept_ema,
                                        acc_drafts,
                                        prop_drafts,
                                    );
                                }
                            }
                            let obs_bucket = SpecWidthBucket::from_width_floor(m_width);
                            match obs_bucket {
                                SpecWidthBucket::M1 => self.turn_spec_steps_m1 += 1,
                                SpecWidthBucket::M2 => self.turn_spec_steps_m2 += 1,
                                SpecWidthBucket::M4 => self.turn_spec_steps_m4 += 1,
                                SpecWidthBucket::M8 => self.turn_spec_steps_m8 += 1,
                                SpecWidthBucket::M12 => self.turn_spec_steps_m12 += 1,
                            }
                            let round_ms = round_t0.elapsed().as_secs_f64() * 1000.0;
                            self.confidence_spec_gate.observe_forward(
                                &draft_probs[..m_width.saturating_sub(1)],
                                accepted_tau.saturating_sub(1),
                                m_width,
                                round_ms,
                            );
                            self.online_spec_gate.observe(
                                obs_bucket,
                                accepted_tau,
                                round_ms,
                            );
                            if generated_ids.len() > gen_before_round {
                                self.prompt_lookup_ring
                                    .ingest_slice(&generated_ids[gen_before_round..]);
                            }

                            if hit_stop {
                                break;
                            }
                        }
                    } else {
                        // C3 / U2-3 / v3.7: Exact `T > 0` Leviathan-Chen speculative sampling with
                        // `1L MTP` draft chain + peak-prob-gated `0-MiB` SAM + decoupled `PromptLookup`,
                        // `Dual-Slot DeltaNet` rollback, exact `(p-q)_+ / Z` residual resampling,
                        // and zero-`FullLogits`-copy compact `16 B` GPU sampler path on `M = 1`!
                        let _ = self.sync_elastic_vq_cache_vram(4)?;
                        let mut decode_iter: usize = 0;
                        let mut draft_buf = [0u32; MAX_BATCH_M - 1];
                        let mut pos_thws = [[0u32; 3]; MAX_BATCH_M];
                        let mut last_committed_m: usize = 0;

                        while generated_ids.len() < gen_limit && self.pos < max_seq {
                            if hooks.poll_cancelled_and_progress() {
                                cancelled = true;
                                break;
                            }
                            if decode_iter > 0 && (decode_iter & 15) == 0 {
                                let _ = self.sync_elastic_vq_cache_vram(4)?;
                            }
                            decode_iter += 1;

                            let remaining = gen_limit - generated_ids.len();
                            let pos_avail = max_seq - self.pos;
                            let max_batch_here = remaining
                                .min(pos_avail)
                                .min(self.runtime_max_spec_width());

                            let allow_spec_here = self.speculative_enabled
                                && gbnf_masker.is_none()
                                && next_step_top_k.is_none()
                                && !self.vram_pressure
                                && max_batch_here >= 2;
                            let sam_allowed = allow_spec_here
                                && sam_peak_prob_allows_draft(
                                    cur_top1_prob,
                                    temperature,
                                    DEFAULT_SAM_T_GT_0_MIN_PEAK_PROB,
                                );
                            // Decouple CPU PromptLookupRing fallback from `sam_allowed` so it acts
                            // as a 0-VRAM auxiliary drafter when SAM or 1L MTP is gated off or empty;
                            // `T > 0` verification still uses exact `MtpDraftDist::PointMass` (`q = 1.0`).
                            let prompt_lookup_allowed = allow_spec_here;
                            let lookup_prop = query_lookup_drafts_decoupled_with_gates(
                                &self.sam,
                                &self.prompt_lookup_ring,
                                &self.slab_miss_gate,
                                &self.confidence_spec_gate,
                                allow_spec_here,
                                sam_allowed,
                                prompt_lookup_allowed,
                                self.runtime_max_spec_width(),
                                max_batch_here,
                                f64::from(self.h_gpu_ema),
                            );
                            let raw_drafts = lookup_prop.len;
                            let lookup_match_len = lookup_prop.matched_ngram_len;
                            let mut draft_probs = [0.0f64; MAX_BATCH_M - 1];
                            if raw_drafts > 0 {
                                draft_buf[..raw_drafts].copy_from_slice(lookup_prop.as_slice());
                                draft_probs[..raw_drafts].copy_from_slice(lookup_prop.probs_slice());
                            }
                            let miss_cap =
                                apply_slab_miss_gate_to_width(max_batch_here, &self.slab_miss_gate);
                            let mtp_t_gt_0_allowed = self.mtp_enabled
                                && self.mtp_gpu.is_some()
                                && !self.confidence_spec_gate.needs_t1_probe()
                                && allow_t_gt_0_mtp_spec(
                                    temperature,
                                    cur_top1_prob,
                                    self.spec_accept_ema,
                                    f64::from(self.h_gpu_ema),
                                );
                            let gate_cap_here = resolve_spec_gate_cap(
                                allow_spec_here,
                                self.runtime_max_spec_width(),
                                miss_cap,
                                raw_drafts,
                                lookup_match_len,
                                f64::from(self.h_gpu_ema),
                                mtp_t_gt_0_allowed,
                            );
                            let ema_bucket = self
                                .online_spec_gate
                                .select_bucket_capped(gate_cap_here);
                            let ema_cap = ema_bucket.as_width().min(gate_cap_here);
                            let avail_drafts = raw_drafts.min(ema_cap.saturating_sub(1));
                            let round_t0 = Instant::now();
                            let gen_before_round = generated_ids.len();

                            let h_gpu = self.h_gpu_ema;
                            let mut used_mtp = false;
                            let mut mtp_written_count: usize = 0;
                            let old_mtp_pos = self.mtp_pos;
                            let mut mtp_feats_opt: Option<[f64; 5]> = None;

                            let selected_m = if allow_spec_here
                                && ema_cap >= 2
                                && !self.vram_pressure
                            {
                                if avail_drafts >= 1 {
                                    (avail_drafts + 1).min(ema_cap)
                                } else if mtp_t_gt_0_allowed {
                                    let ple_tot = self.ple_hits + self.ple_misses;
                                    let ple_hit_rate = if ple_tot > 0 {
                                        (self.ple_hits as f64) / (ple_tot as f64)
                                    } else {
                                        0.90
                                    };
                                    let mtp_conf = f64::from(cur_top1_prob).clamp(0.0, 1.0);
                                    let want = (ema_cap - 1).min(max_batch_here - 1);
                                    let got = self.run_mtp_draft_chain(
                                        cur_tok,
                                        last_committed_m,
                                        want,
                                        &mut draft_buf,
                                    )?;
                                    if got >= 1 {
                                        used_mtp = true;
                                        mtp_written_count = got;
                                        let base_p = f64::from(cur_top1_prob).clamp(0.45, 0.95);
                                        let mut decay = 1.0f64;
                                        for slot in draft_probs.iter_mut().take(got) {
                                            *slot = (base_p * decay).clamp(0.05, 0.96);
                                            decay *= f64::from(DEFAULT_MTP_DEPTH_DECAY_GAMMA);
                                        }
                                        mtp_feats_opt = Some([
                                            1.0,
                                            mtp_conf,
                                            mtp_conf,
                                            f64::from(h_gpu),
                                            ple_hit_rate,
                                        ]);
                                        self.turn_mtp_draft_steps += 1;
                                        got + 1
                                    } else {
                                        1
                                    }
                                } else {
                                    1
                                }
                            } else {
                                1
                            };
                            let m_width = selected_m.clamp(1, max_batch_here);

                            if m_width == 1 {
                                // v3.7 `T > 0` `M = 1` fast path: when compact GPU sampler stats
                                // (`GpuSamplerStats16` adapter) are available and no CPU-only LoRA
                                // requires host logits, skip the `1 MiB` `FullLogits` DtoH copy
                                // and the `248K` host masking + entropy scan completely!
                                if self.mtp_enabled && self.mtp_gpu.is_some() {
                                    self.advance_mtp_kv_step(cur_tok, last_committed_m)?;
                                }
                                let p = self.mrope_next_pos;
                                let cpu_only_lora =
                                    self.lm_head_lora.is_some() && !self.gpu.has_gpu_lm_head_lora();
                                let use_compact_stats = gbnf_masker.is_none()
                                    && can_use_compact_gpu_sampler_path(
                                        self.compact_sampler_provider.is_some(),
                                        cpu_only_lora,
                                    );
                                let gparams = if let Some(ep) = ext_sampling {
                                    GpuSamplerParams {
                                        temperature: ep.temperature,
                                        top_p: ep.top_p,
                                        min_p: ep.min_p,
                                        presence_penalty: ep.presence_penalty,
                                        frequency_penalty: ep.frequency_penalty,
                                        repetition_penalty: ep.repetition_penalty,
                                        seed: rng_state,
                                        auto_record_sampled: false,
                                    }
                                } else {
                                    GpuSamplerParams::stochastic(
                                        temperature,
                                        opts.top_p,
                                        0.0,
                                        rng_state,
                                    )
                                };

                                let (mut next_tok, top1, norm_ent) = if use_compact_stats {
                                    let _ = self.forward_token_with_head_mode(
                                        cur_tok,
                                        [p, p, p],
                                        next_step_top_k,
                                        FinalHeadMode::DeviceLogitsCompact,
                                    )?;
                                    last_committed_m = 0;
                                    self.turn_spec_steps_m1 += 1;
                                    rng_state = xorshift64star_step(rng_state);

                                    let t_compact = if self.profiling_enabled {
                                        Some(Instant::now())
                                    } else {
                                        None
                                    };
                                    let mut provider = self
                                        .compact_sampler_provider
                                        .take()
                                        .expect("checked is_some");
                                    let compact_res = provider.sample_compact_stats16(
                                        &mut self.gpu,
                                        &mut *self.cortex,
                                        self.gpu_sampler.as_mut(),
                                        &gparams,
                                        vocab_size,
                                    );
                                    self.compact_sampler_provider = Some(provider);
                                    if let Some(s) = t_compact {
                                        let elapsed_ms = s.elapsed().as_secs_f64() * 1000.0;
                                        self.turn_phase_timings.lm_head_ms += elapsed_ms;
                                        self.turn_phase_timings.sampler_ms += elapsed_ms;
                                    }

                                    let valid_stats = compact_res
                                        .ok()
                                        .flatten()
                                        .filter(|st| st.is_valid(vocab_size, &self.valid_vocab_mask));
                                    if let Some(st) = valid_stats {
                                        self.turn_compact_sampler_hits =
                                            self.turn_compact_sampler_hits.saturating_add(1);
                                        (st.sampled_id, st.top1_prob, st.entropy)
                                    } else {
                                        // Fail-closed fallback to full-logits download if compact provider declined.
                                        self.turn_full_logits_dtoh_copies =
                                            self.turn_full_logits_dtoh_copies.saturating_add(1);
                                        self.gpu
                                            .run_final_lm_head_on_device(
                                                &mut *self.cortex,
                                                &mut self.logits,
                                            )
                                            .map_err(|e| {
                                                format!("run_final_lm_head_on_device fallback failed: {e}")
                                            })?;
                                        for idx in 0..vocab_size {
                                            self.masked_logits[idx] = if self.valid_vocab_mask[idx]
                                            {
                                                self.logits[idx]
                                            } else {
                                                f32::NEG_INFINITY
                                            };
                                        }
                                        let (t1, ent) = logit_uncertainty_metrics(
                                            &self.masked_logits[..vocab_size],
                                        );
                                        let tok = if has_ext_penalties {
                                            let ep = ext_sampling.expect("checked");
                                            sample_logits_extended_f32(
                                                &self.masked_logits[..vocab_size],
                                                &generated_ids,
                                                &ep,
                                                &mut rng_state,
                                            )
                                        } else {
                                            sample_token_top_p_f32(
                                                &self.masked_logits[..vocab_size],
                                                temperature,
                                                opts.top_p,
                                                &mut rng_state,
                                            )
                                        };
                                        (tok, t1, ent)
                                    }
                                } else {
                                    let _ = self.forward_token_with_head_mode(
                                        cur_tok,
                                        [p, p, p],
                                        next_step_top_k,
                                        FinalHeadMode::FullLogits,
                                    )?;
                                    last_committed_m = 0;
                                    self.turn_spec_steps_m1 += 1;

                                    for idx in 0..vocab_size {
                                        self.masked_logits[idx] = if self.valid_vocab_mask[idx] {
                                            self.logits[idx]
                                        } else {
                                            f32::NEG_INFINITY
                                        };
                                    }
                                    if let Some(ref masker) = gbnf_masker {
                                        masker.mask_logits(
                                            &mut self.masked_logits[..vocab_size],
                                            &self.valid_vocab_mask[..vocab_size],
                                        )?;
                                    }
                                    let (t1, ent) =
                                        logit_uncertainty_metrics(&self.masked_logits[..vocab_size]);
                                    let gpu_tok = if gbnf_masker.is_none() && !cpu_only_lora {
                                        let _ = self
                                            .gpu
                                            .mask_invalid_device_logits(&mut *self.cortex);
                                        let (l_buf, l_off) = self.gpu.device_logits_buffer();
                                        rng_state = xorshift64star_step(rng_state);
                                        self.gpu_sampler
                                            .as_mut()
                                            .and_then(|s| {
                                                s.sample_from_device_logits(
                                                    &mut *self.cortex,
                                                    l_buf,
                                                    l_off,
                                                    &gparams,
                                                    0,
                                                )
                                                .ok()
                                            })
                                            .filter(|&t| {
                                                (t as usize) < vocab_size
                                                    && self.valid_vocab_mask[t as usize]
                                            })
                                    } else {
                                        None
                                    };
                                    let tok = if let Some(tok) = gpu_tok {
                                        tok
                                    } else if has_ext_penalties {
                                        let ep = ext_sampling.expect("checked");
                                        sample_logits_extended_f32(
                                            &self.masked_logits[..vocab_size],
                                            &generated_ids,
                                            &ep,
                                            &mut rng_state,
                                        )
                                    } else {
                                        sample_token_top_p_f32(
                                            &self.masked_logits[..vocab_size],
                                            temperature,
                                            opts.top_p,
                                            &mut rng_state,
                                        )
                                    };
                                    (tok, t1, ent)
                                };

                                cur_top1_prob = top1;
                                let step_ms = round_t0.elapsed().as_secs_f64() * 1000.0;
                                let topk_dec = self.uncertainty_top_k.observe_step(
                                    norm_ent,
                                    top1,
                                    self.last_routing_dispersion,
                                    step_ms,
                                    max_experts,
                                );
                                let triggers_reflection = topk_dec.escalated
                                    && self.sensory_ring.reflection_turns_used() < MAX_REFLECTION_TURNS
                                    && self.sensory_ring.try_begin_reflection_turn();
                                next_step_top_k = if triggers_reflection {
                                    Some(topk_dec.active_top_k.max(base_top_k).min(max_experts))
                                } else {
                                    None
                                };
                                match self.tokenizer.id_to_token(next_tok) {
                                    Some(THINK_OPEN) => self.thinking_budget.enter_think(),
                                    Some(THINK_CLOSE) => self.thinking_budget.exit_think(),
                                    _ => {}
                                }
                                if gbnf_masker.is_none()
                                    && matches!(
                                        self.thinking_budget.observe_token(norm_ent),
                                        ThinkingBudgetAction::InjectThinkClose { .. }
                                    )
                                {
                                    self.thinking_budget.exit_think();
                                    if let Some(close_id) = think_close_token_id {
                                        if next_tok != close_id && !is_stop(next_tok) {
                                            next_tok = close_id;
                                        }
                                    }
                                }
                                if let Some(ref mut masker) = gbnf_masker {
                                    masker.advance_token(next_tok)?;
                                }

                                self.confidence_spec_gate.observe_forward(&[], 0, 1, step_ms);
                                self.online_spec_gate.observe(
                                    SpecWidthBucket::M1,
                                    1,
                                    step_ms,
                                );
                                if is_stop(next_tok) {
                                    finish_by_stop = true;
                                    break;
                                }
                                generated_ids.push(next_tok);
                                self.sam.insert_token(next_tok);
                                self.prompt_lookup_ring.ingest_slice(&[next_tok]);
                                if let Some(ref mut sampler) = self.gpu_sampler {
                                    let _ = sampler.record_token(&mut *self.cortex, next_tok);
                                }
                                cur_tok = next_tok;

                                if has_stream_or_stop {
                                    let (hit_u, canc) = stream_decoder.step_check_and_emit(
                                        &self.tokenizer,
                                        generated_ids.len(),
                                        next_tok,
                                        total_prefill_tokens,
                                        opts.stop_sequences,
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
                            } else {
                                // Exact `T > 0` Leviathan-Chen batched `M = 2..=MAX_BATCH_M` verification
                                // covering `1L MTP` draft chains + `SAM` + `PromptLookup`!
                                let _ = self
                                    .cortex
                                    .wake_p0_if_needed()
                                    .map_err(|e| format!("wake_p0_if_needed failed: {e}"))?;
                                if !used_mtp && self.mtp_enabled && self.mtp_gpu.is_some() {
                                    self.advance_mtp_kv_step(cur_tok, last_committed_m)?;
                                }
                                self.gpu
                                    .begin_token_hidden(cur_tok, &mut self.hidden_batch[0])
                                    .map_err(|e| format!("begin_token_hidden(t>0 m=0) failed: {e}"))?;
                                self.ple_batch_tokens[0] = cur_tok;
                                let p0 = self.mrope_next_pos;
                                pos_thws[0] = [p0, p0, p0];
                                for m in 1..m_width {
                                    self.gpu
                                        .begin_token_hidden(draft_buf[m - 1], &mut self.hidden_batch[m])
                                        .map_err(|e| format!("begin_token_hidden(t>0 m={m}) failed: {e}"))?;
                                    self.ple_batch_tokens[m] = draft_buf[m - 1];
                                    let pm = p0.saturating_add(m as u32);
                                    pos_thws[m] = [pm, pm, pm];
                                }

                                let out = self.forward_current_batch_with_head_mode(
                                    m_width,
                                    &pos_thws[..m_width],
                                    None,
                                    FinalHeadMode::BatchLogits,
                                )?;

                                let mut target_probs: Vec<Vec<f64>> = Vec::with_capacity(m_width);
                                let mut top1_per_pos = [0.0f32; MAX_BATCH_M];
                                let mut ent_per_pos = [0.0f32; MAX_BATCH_M];
                                for m in 0..m_width {
                                    let row = &self.batch_logits[m * vocab_size..(m + 1) * vocab_size];
                                    for idx in 0..vocab_size {
                                        self.masked_logits[idx] = if self.valid_vocab_mask[idx] {
                                            row[idx]
                                        } else {
                                            f32::NEG_INFINITY
                                        };
                                    }
                                    let (t1, ent) = logit_uncertainty_metrics(&self.masked_logits[..vocab_size]);
                                    top1_per_pos[m] = t1;
                                    ent_per_pos[m] = ent;
                                    target_probs.push(softmax_probs_top_p_f64(
                                        &self.masked_logits[..vocab_size],
                                        temperature,
                                        opts.top_p,
                                    ));
                                }
                                let prob_slices: Vec<&[f64]> =
                                    target_probs.iter().map(Vec::as_slice).collect();
                                let mtp_draft_dists: Vec<MtpDraftDist> = draft_buf[..m_width - 1]
                                    .iter()
                                    .map(|&token_id| MtpDraftDist::PointMass { token_id })
                                    .collect();
                                let spec_out = verify_mtp_t_gt_0_exact(
                                    &mtp_draft_dists,
                                    &prob_slices[..m_width],
                                    temperature,
                                    &mut rng_state,
                                )
                                .map_err(|e| format!("verify_mtp_t_gt_0_exact failed: {e}"))?;

                                let mut accepted_tau: usize = 0;
                                let mut hit_stop = false;
                                let mut final_next_top_k: Option<usize> = None;
                                for (j, &raw_y_j) in spec_out.emitted_tokens.iter().enumerate() {
                                    let mut y_j = raw_y_j;
                                    let top1_j = top1_per_pos[j];
                                    let ent_j = ent_per_pos[j];
                                    let disp_j = out.mean_dispersions[j];
                                    cur_top1_prob = top1_j;
                                    self.last_routing_dispersion = disp_j;
                                    let step_ms = round_t0.elapsed().as_secs_f64() * 1000.0;
                                    let topk_dec = self.uncertainty_top_k.observe_step(
                                        ent_j,
                                        top1_j,
                                        disp_j,
                                        step_ms,
                                        max_experts,
                                    );
                                    let triggers_reflection = topk_dec.escalated
                                        && self.sensory_ring.reflection_turns_used() < MAX_REFLECTION_TURNS
                                        && self.sensory_ring.try_begin_reflection_turn();
                                    final_next_top_k = if triggers_reflection {
                                        Some(topk_dec.active_top_k.max(base_top_k).min(max_experts))
                                    } else {
                                        None
                                    };
                                    match self.tokenizer.id_to_token(y_j) {
                                        Some(THINK_OPEN) => self.thinking_budget.enter_think(),
                                        Some(THINK_CLOSE) => self.thinking_budget.exit_think(),
                                        _ => {}
                                    }
                                    let mut injected_think_close = false;
                                    if matches!(
                                        self.thinking_budget.observe_token(ent_j),
                                        ThinkingBudgetAction::InjectThinkClose { .. }
                                    ) {
                                        self.thinking_budget.exit_think();
                                        if let Some(close_id) = think_close_token_id {
                                            if y_j != close_id && !is_stop(y_j) {
                                                y_j = close_id;
                                                injected_think_close = true;
                                            }
                                        }
                                    }

                                    accepted_tau = j + 1;
                                    if is_stop(y_j) {
                                        hit_stop = true;
                                        finish_by_stop = true;
                                        break;
                                    }
                                    generated_ids.push(y_j);
                                    self.sam.insert_token(y_j);
                                    cur_tok = y_j;
                                    if has_stream_or_stop {
                                        let (hit_u, canc) = stream_decoder.step_check_and_emit(
                                            &self.tokenizer,
                                            generated_ids.len(),
                                            y_j,
                                            total_prefill_tokens,
                                            opts.stop_sequences,
                                            &mut emitted_bytes,
                                            &mut on_token,
                                            &mut stop_truncated_text,
                                        );
                                        if hit_u {
                                            hit_stop = true;
                                            finish_by_stop = true;
                                            break;
                                        }
                                        if canc {
                                            hit_stop = true;
                                            cancelled = true;
                                            break;
                                        }
                                    } else {
                                        let _ = stream_decoder.push_token(&self.tokenizer, y_j);
                                    }
                                    if generated_ids.len() >= gen_limit
                                        || triggers_reflection
                                        || injected_think_close
                                    {
                                        break;
                                    }
                                }
                                let accepted_tau = accepted_tau.max(1);
                                self.gpu
                                    .commit_speculative_deltanet_step_on_device(
                                        &mut *self.cortex,
                                        m_width,
                                        accepted_tau,
                                    )
                                    .map_err(|e| {
                                        format!(
                                            "commit_speculative_deltanet_step_on_device(t>0 m={m_width}, tau={accepted_tau}) failed: {e}"
                                        )
                                    })?;
                                let committed_ple = self.ple_batch_tokens;
                                self.advance_ple_context(&committed_ple[..accepted_tau]);
                                last_committed_m = accepted_tau.saturating_sub(1);
                                self.commit_final_layer_telemetry(accepted_tau, &out.sleep_hits_per_tok);
                                self.pos += accepted_tau;
                                self.committed_kv_tokens
                                    .extend_from_slice(&committed_ple[..accepted_tau]);
                                self.last_committed_src_m = last_committed_m;
                                self.mrope_next_pos =
                                    self.mrope_next_pos.saturating_add(accepted_tau as u32);
                                next_step_top_k = final_next_top_k;

                                let prop_drafts = m_width - 1;
                                let acc_drafts = accepted_tau.saturating_sub(1);
                                if used_mtp {
                                    let written_end = old_mtp_pos.saturating_add(mtp_written_count);
                                    let target_mtp_pos = old_mtp_pos.saturating_add(accepted_tau);
                                    if written_end > target_mtp_pos {
                                        if let Some(mtp_gpu) = self.mtp_gpu.as_mut() {
                                            mtp_gpu
                                                .truncate_to_pos(
                                                    &mut *self.cortex,
                                                    target_mtp_pos,
                                                    written_end,
                                                )
                                                .map_err(|e| {
                                                    format!(
                                                        "MTP T>0 reject truncate_to_pos({target_mtp_pos}, {written_end}) failed: {e}"
                                                    )
                                                })?;
                                        }
                                        self.mtp_pos = target_mtp_pos;
                                    } else if written_end < target_mtp_pos {
                                        self.mtp_pos = written_end;
                                        let tail_idx = mtp_written_count.saturating_sub(1);
                                        self.advance_mtp_kv_step(draft_buf[tail_idx], tail_idx)?;
                                    } else {
                                        self.mtp_pos = target_mtp_pos;
                                    }
                                    self.turn_mtp_proposed_drafts += prop_drafts as u64;
                                    self.turn_mtp_accepted_drafts += acc_drafts as u64;
                                    if let Some(mf) = mtp_feats_opt {
                                        let realized_alpha =
                                            (acc_drafts as f64) / (prop_drafts.max(1) as f64);
                                        self.hybrid_gate.mtp_rls.update(
                                            mf,
                                            realized_alpha,
                                            prop_drafts,
                                            acc_drafts,
                                            false,
                                        );
                                    }
                                } else if self.mtp_enabled && self.mtp_gpu.is_some() {
                                    let n_adv = accepted_tau.saturating_sub(1);
                                    if n_adv > 0 {
                                        if self.mtp_batched_kv_prefill_enabled {
                                            let src_ms: [usize; MAX_BATCH_M] =
                                                core::array::from_fn(|m| m);
                                            self.advance_mtp_kv_batch(
                                                &draft_buf[..n_adv],
                                                &src_ms[..n_adv],
                                            )?;
                                        } else {
                                            for m in 0..n_adv {
                                                self.advance_mtp_kv_step(draft_buf[m], m)?;
                                            }
                                        }
                                    }
                                }
                                self.turn_spec_proposed_drafts += prop_drafts as u64;
                                self.turn_spec_accepted_drafts += acc_drafts as u64;
                                self.spec_accept_ema =
                                    update_spec_accept_ema(self.spec_accept_ema, acc_drafts, prop_drafts);
                                let obs_bucket = SpecWidthBucket::from_width_floor(m_width);
                                match obs_bucket {
                                    SpecWidthBucket::M1 => self.turn_spec_steps_m1 += 1,
                                    SpecWidthBucket::M2 => self.turn_spec_steps_m2 += 1,
                                    SpecWidthBucket::M4 => self.turn_spec_steps_m4 += 1,
                                    SpecWidthBucket::M8 => self.turn_spec_steps_m8 += 1,
                                    SpecWidthBucket::M12 => self.turn_spec_steps_m12 += 1,
                                }
                                let round_ms = round_t0.elapsed().as_secs_f64() * 1000.0;
                                self.confidence_spec_gate.observe_forward(
                                    &draft_probs[..m_width.saturating_sub(1)],
                                    acc_drafts,
                                    m_width,
                                    round_ms,
                                );
                                self.online_spec_gate.observe(
                                    obs_bucket,
                                    accepted_tau,
                                    round_ms,
                                );
                                if generated_ids.len() > gen_before_round {
                                    let newly_gen = &generated_ids[gen_before_round..];
                                    self.prompt_lookup_ring.ingest_slice(newly_gen);
                                    if let Some(ref mut sampler) = self.gpu_sampler {
                                        for &tok in newly_gen {
                                            let _ = sampler.record_token(&mut *self.cortex, tok);
                                        }
                                    }
                                }
                                if hit_stop {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;

        if !generated_ids.is_empty() {
            self.session_shortlist_ring
                .observe_tokens(&generated_ids, vocab_size);
        }

        if num_layers > 0 && !generated_ids.is_empty() {
            let decode_per_layer_ms =
                (decode_ms / (generated_ids.len() as f64) / (num_layers as f64)).max(0.05);
            self.lookahead_policy
                .observe_timings(0.7654, decode_per_layer_ms);
        }
        let adaptive_lead_layers = self.lookahead_policy.lead_distance();

        let full_decoded = stream_decoder.finish();
        let response_text = if let Some(trunc) = stop_truncated_text {
            trunc
        } else {
            if !cancelled && full_decoded.len() > emitted_bytes {
                if let Some(f) = on_token.as_mut() {
                    let tail = safe_utf8_slice(&full_decoded, emitted_bytes, full_decoded.len());
                    if !tail.is_empty() {
                        let last_tok = generated_ids.last().copied().unwrap_or(0);
                        let _ = f(last_tok, tail, total_prefill_tokens, generated_ids.len());
                    }
                }
            }
            full_decoded
        };
        let raw_with_specials = self
            .tokenizer
            .decode_with_specials(&generated_ids, false)
            .map_err(|e| format!("failed to decode raw response text: {e}"))?;

        let (validated_tool_calls, blocked_tool_calls) =
            validate_tool_calls_in_text(&raw_with_specials, tainted);

        // Stage compact episode summary into 2 MiB RAM CoalescingWriteStagingRing (0 eager disk I/O),
        // unconditionally enforcing U3-5 origin/taint write firewall!
        let mut episode_summary = [0u8; 32];
        episode_summary[0..4].copy_from_slice(&(total_prefill_tokens as u32).to_le_bytes());
        episode_summary[4..8].copy_from_slice(&(generated_ids.len() as u32).to_le_bytes());
        episode_summary[8..12].copy_from_slice(&(self.pos as u32).to_le_bytes());
        episode_summary[12..16].copy_from_slice(&generated_ids.first().copied().unwrap_or(0).to_le_bytes());
        episode_summary[16..20].copy_from_slice(&(self.turn_hot_expert_evals as u32).to_le_bytes());
        episode_summary[20..24].copy_from_slice(&(self.turn_cold_expert_evals as u32).to_le_bytes());
        episode_summary[24] = self.sensory_ring.reflection_turns_used();
        episode_summary[25] = u8::from(tainted);
        self.turn_counter = self.turn_counter.wrapping_add(1);
        let turn_taint = if tainted {
            TaintLevel::UntrustedRead
        } else {
            TaintLevel::Clean
        };
        if !cancelled {
            let _ = self.staging_ring.stage_persisted_micro_expert_checked(
                ProviderOrigin::LocalAirGapped,
                turn_taint,
                (num_layers as u32).saturating_sub(1),
                num_layers as u32,
                self.turn_counter,
                &episode_summary,
            );
        }

        let cold_simd_backend = self.last_cold_simd_backend.unwrap_or_else(|| {
            if self.lut_disp.avx512_available() {
                SimdLutBackend::Avx512VbmiVnni
            } else if self.lut_disp.avx2_available() {
                SimdLutBackend::Avx2
            } else {
                SimdLutBackend::ScalarFallback
            }
        });

        if park_short_side_active {
            self.conversation_park.record_side_request_rows(
                self.pos,
                total_prefill_tokens.saturating_add(generated_ids.len()),
            );
        }

        let total_expert_evals = self.turn_hot_expert_evals + self.turn_cold_expert_evals;
        let gpu_hit_pct = if total_expert_evals > 0 {
            (self.turn_hot_expert_evals as f64) * 100.0 / (total_expert_evals as f64)
        } else {
            100.0
        };
        let executed_prefill = total_prefill_tokens.saturating_sub(prefix_cache_hit_tokens).max(1);
        let prefill_tok_s = if prefill_ms > 0.0 {
            (executed_prefill as f64) * 1000.0 / prefill_ms
        } else {
            0.0
        };
        let decode_tok_s = if decode_ms > 0.0 {
            (generated_ids.len() as f64) * 1000.0 / decode_ms
        } else {
            0.0
        };
        let caps = self.cortex.device_caps();
        let est_bytes = (self.gpu.kv_cache_allocated_bytes() as u64)
            .saturating_mul(generated_ids.len().max(1) as u64)
            .min(u64::MAX / 4);
        let est_flops = (self.gpu.header().hidden_dim as u64)
            .saturating_mul(num_layers as u64)
            .saturating_mul(generated_ids.len().max(1) as u64)
            .saturating_mul(4);
        let sol_rep = compute_sol_pct(
            est_bytes,
            est_flops,
            decode_ms / 1000.0,
            caps.estimated_vram_bw_gbs.max(1.0) as f64,
            20.0,
        );
        self.last_kv_free_pct = if max_seq > 0 {
            ((max_seq.saturating_sub(self.pos) as f32) * 100.0 / (max_seq as f32)).clamp(0.0, 100.0)
        } else {
            0.0
        };
        self.last_turn_timings = TurnTimingsReport {
            ttft_ms,
            prefill_tok_s,
            decode_tok_s,
            spec_proposed: self.turn_spec_proposed_drafts.min(u32::MAX as u64) as u32,
            spec_accepted: self.turn_spec_accepted_drafts.min(u32::MAX as u64) as u32,
            gpu_hit_pct,
            sol_pct: sol_rep.effective_sol_pct,
            cached_prompt_tokens: prefix_cache_hit_tokens.min(u32::MAX as usize) as u32,
            reasoning_tokens: self.thinking_budget.think_tokens_used().min(u32::MAX as usize) as u32,
        };

        self.finish_usage_turn_and_persist();

        Ok(InferenceTurnReport {
            backend_kind: self.cortex.backend_kind(),
            cold_simd_backend,
            prompt_tokens: text_prompt_tokens,
            generated_tokens: generated_ids.len(),
            generated_ids,
            response_text,
            validated_tool_calls,
            blocked_tool_calls,
            reflection_turns: self.sensory_ring.reflection_turns_used(),
            adaptive_lead_layers,
            prefill_ms,
            decode_ms,
            hot_expert_evals: self.turn_hot_expert_evals,
            cold_expert_evals: self.turn_cold_expert_evals,
            vision_tokens_injected,
            first_token_logits,
            vq_cache_active_chunks: self.gpu.vq_cache_active_chunks(),
            vq_cache_global_capacity: self.gpu.vq_cache_global_capacity(),
            vram_free_mib: self.last_vram_free_mib,
            vram_floor_mib: self.last_vram_floor_mib,
            vram_shrink_chunks: self.turn_vram_shrink_chunks,
            vram_grow_chunks: self.turn_vram_grow_chunks,
            spec_steps_m1: self.turn_spec_steps_m1,
            spec_steps_m2: self.turn_spec_steps_m2,
            spec_steps_m4: self.turn_spec_steps_m4,
            spec_proposed_drafts: self.turn_spec_proposed_drafts,
            spec_accepted_drafts: self.turn_spec_accepted_drafts,
            prefix_cache_hit_tokens,
            finish_by_stop,
            cancelled,
        })
    }

    fn inject_visual_grid(
        &mut self,
        vis_out: &daehan_core::VisionEncodedOutput,
        image_pad_id: u32,
        h_dim: usize,
        prefill_step: &mut usize,
        total_prefill_tokens: usize,
        hooks: &TurnExecutionHooks<'_>,
    ) -> Result<(usize, bool), String> {
        let total_patches = vis_out.merged_h.saturating_mul(vis_out.merged_w);
        if total_patches == 0 {
            return Ok((0, false));
        }
        if vis_out.visual_embeds.len() < total_patches.saturating_mul(h_dim) {
            return Err(format!(
                "inject_visual_grid visual_embeds len {} < {} * {h_dim}",
                vis_out.visual_embeds.len(),
                total_patches
            ));
        }
        let start_pos = self.mrope_next_pos;
        let vocab_size = self.gpu.header().vocab_size as usize;
        let safe_image_pad_id = if (image_pad_id as usize) < vocab_size {
            image_pad_id
        } else if self.ple_eos_id != 0 {
            0
        } else {
            1u32.min(vocab_size.saturating_sub(1) as u32)
        };

        let mut idx = 0usize;
        let mut last_batch_len = 0usize;
        while idx < total_patches {
            if hooks.poll_cancelled_and_progress() {
                return Ok((last_batch_len, true));
            }
            let remaining_in_grid = total_patches - idx;
            let remaining_total = total_prefill_tokens.saturating_sub(*prefill_step);
            let (batch_len, head_mode) = if remaining_total <= 1 {
                (1usize, FinalHeadMode::FullLogits)
            } else {
                let b = remaining_in_grid
                    .min(remaining_total - 1)
                    .min(MAX_BATCH_M);
                (b, FinalHeadMode::SkipLmHead)
            };
            if self.pos + batch_len > self.gpu.max_seq_len() {
                return Err(format!(
                    "sequence position {} + {batch_len} exceeds max_seq_len {}",
                    self.pos,
                    self.gpu.max_seq_len()
                ));
            }
            let _ = self
                .cortex
                .wake_p0_if_needed()
                .map_err(|e| format!("wake_p0_if_needed failed: {e}"))?;

            let mut pos_thws = [[0u32; 3]; MAX_BATCH_M];
            let ple_slice = [safe_image_pad_id; MAX_BATCH_M];
            for m in 0..batch_len {
                let p_idx = idx + m;
                let mh = p_idx / vis_out.merged_w;
                let mw = p_idx % vis_out.merged_w;
                let emb = &vis_out.visual_embeds[p_idx * h_dim..(p_idx + 1) * h_dim];
                self.hidden_batch[m][..h_dim].copy_from_slice(emb);
                self.ple_batch_tokens[m] = safe_image_pad_id;
                pos_thws[m] = [start_pos, start_pos + (mh as u32), start_pos + (mw as u32)];
            }
            let out = self.forward_current_batch_with_head_mode(
                batch_len,
                &pos_thws[..batch_len],
                None,
                head_mode,
            )?;
            if batch_len > 1 {
                self.gpu
                    .commit_speculative_deltanet_step_on_device(
                        &mut *self.cortex,
                        batch_len,
                        batch_len,
                    )
                    .map_err(|e| {
                        format!(
                            "commit_speculative_deltanet_step_on_device(visual m={batch_len}) failed: {e}"
                        )
                    })?;
            }
            if self.mtp_enabled && self.mtp_gpu.is_some() {
                let avail_next = total_patches.saturating_sub(idx + 1).min(batch_len);
                if avail_next > 0 {
                    if self.mtp_batched_kv_prefill_enabled {
                        let next_toks = [safe_image_pad_id; MAX_BATCH_M];
                        let src_ms: [usize; MAX_BATCH_M] = core::array::from_fn(|m| m);
                        self.advance_mtp_kv_batch(&next_toks[..avail_next], &src_ms[..avail_next])?;
                    } else {
                        for m in 0..avail_next {
                            self.advance_mtp_kv_step(safe_image_pad_id, m)?;
                        }
                    }
                }
            }
            self.advance_ple_context(&ple_slice[..batch_len]);
            self.commit_final_layer_telemetry(batch_len, &out.sleep_hits_per_tok);
            self.last_routing_dispersion = out.mean_dispersions[batch_len - 1];
            self.pos += batch_len;
            self.committed_kv_tokens
                .extend(core::iter::repeat_n(safe_image_pad_id, batch_len));
            self.last_committed_src_m = batch_len.saturating_sub(1);
            *prefill_step += batch_len;
            idx += batch_len;
            last_batch_len = batch_len;
        }
        let stride = (vis_out.grid_t.max(vis_out.merged_h).max(vis_out.merged_w).max(1)) as u32;
        self.mrope_next_pos = start_pos.saturating_add(stride);
        self.has_image_prefix = true;
        Ok((last_batch_len, false))
    }
}

/// Encode `packet` into the `<= 4096 B` CRC32C-guarded wire format, claim a free slot in `ring`,
/// and submit it (`Claimed -> Submitted`).
pub fn submit_prompt_over_ipc_ring(
    ring: &mut IpcRing,
    packet: &IpcPromptPacket,
    client_id: u32,
    client_pid: u32,
    pid_start_ticks: u64,
    now_mono_ns: u64,
) -> Result<SlotTicket, String> {
    let mut wire = [0u8; IPC_PACKET_MAX_BYTES];
    let len = packet
        .encode_into(&mut wire)
        .map_err(|e| format!("IpcPromptPacket encode failed: {e}"))?;
    let ticket = ring
        .claim_slot(client_id, client_pid, pid_start_ticks, now_mono_ns)
        .map_err(|e| format!("IpcRing claim_slot failed: {e}"))?;
    ring.submit_payload(ticket, &wire[..len])
        .map_err(|e| format!("IpcRing submit_payload failed: {e}"))?;
    Ok(ticket)
}

/// Consume a `Submitted` [`IpcPromptPacket`] slot from `ring`, execute
/// [`HeterogeneousInferenceEngine::run_prompt_turn`], and round-trip the [`IpcResponsePacket`]
/// back across `ring` with CRC32C verification.
pub fn serve_ipc_ring_turn(
    engine: &mut HeterogeneousInferenceEngine,
    ring: &mut IpcRing,
    prompt_slot_idx: usize,
    system: Option<&str>,
    now_mono_ns: u64,
) -> Result<(IpcResponsePacket, InferenceTurnReport), String> {
    let consumed = ring
        .consume_submitted(prompt_slot_idx)
        .map_err(|e| format!("IpcRing consume_submitted(prompt) failed: {e}"))?;
    let prompt_pkt = IpcPromptPacket::decode_from(&consumed.payload)
        .map_err(|e| format!("IpcPromptPacket decode failed: {e}"))?;

    let temperature = f32::from(prompt_pkt.temperature_milli) / 1000.0;
    let report = engine.run_prompt_turn(
        system,
        &prompt_pkt.prompt_utf8,
        usize::from(prompt_pkt.max_new_tokens),
        temperature,
        prompt_pkt.tainted,
    )?;

    let tool_call_cmd = report.validated_tool_calls.first().cloned();
    let max_text_bytes = IPC_PACKET_MAX_BYTES
        .saturating_sub(32)
        .saturating_sub(tool_call_cmd.as_ref().map_or(0, String::len));
    let text_utf8 = truncate_utf8_bytes(&report.response_text, max_text_bytes);

    let resp_pkt = IpcResponsePacket {
        request_id: prompt_pkt.request_id,
        tokens_generated: u16::try_from(report.generated_tokens).unwrap_or(u16::MAX),
        reflection_turns: report.reflection_turns,
        tainted: prompt_pkt.tainted,
        text_utf8,
        tool_call_cmd,
    };

    let mut resp_wire = [0u8; IPC_PACKET_MAX_BYTES];
    let resp_len = resp_pkt
        .encode_into(&mut resp_wire)
        .map_err(|e| format!("IpcResponsePacket encode failed: {e}"))?;
    let resp_ticket = ring
        .claim_slot(
            consumed.client_id,
            consumed.client_pid,
            consumed.pid_start_ticks,
            now_mono_ns,
        )
        .map_err(|e| format!("IpcRing claim_slot(response) failed: {e}"))?;
    ring.submit_payload(resp_ticket, &resp_wire[..resp_len])
        .map_err(|e| format!("IpcRing submit_payload(response) failed: {e}"))?;
    let resp_consumed = ring
        .consume_submitted(resp_ticket.slot_idx)
        .map_err(|e| format!("IpcRing consume_submitted(response) failed: {e}"))?;
    let decoded_resp = IpcResponsePacket::decode_from(&resp_consumed.payload)
        .map_err(|e| format!("IpcResponsePacket decode failed: {e}"))?;

    Ok((decoded_resp, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use daehan_core::moe_top_k_weights_f32;

    #[test]
    fn zero_alloc_top_k_matches_reference_exact() {
        let logits = [0.25f32, -1.5, 0.9, 0.9, 0.1, f32::NAN, 0.4, -0.3];
        let expected = moe_top_k_weights_f32(&logits, 3);
        let mut scratch = Vec::with_capacity(logits.len());
        compute_moe_top_k_into(&logits, 3, &mut scratch);
        assert_eq!(scratch, expected);
    }

    #[test]
    fn tool_call_validation_blocks_shell_and_allows_closed_safe_spec() {
        let malicious = "요청 처리 <|tool_call|>bash -c id</tool_call> 완료";
        let (ok1, blk1) = validate_tool_calls_in_text(malicious, false);
        assert!(ok1.is_empty());
        assert_eq!(blk1, vec!["bash -c id"]);

        // Qwen3.6 native XML `<tool_call>...</tool_call>` shell attack must ALSO be blocked!
        let xml_malicious = "실행 <tool_call>bash -c id</tool_call> 종료";
        let (ok_xml, blk_xml) = validate_tool_calls_in_text(xml_malicious, false);
        assert!(ok_xml.is_empty());
        assert_eq!(blk_xml, vec!["bash -c id"]);

        let mixed = "<|tool_call|>uname</tool_call> <tool_call>git status .</tool_call> <|tool_call|>rm -rf /</|tool_call|>";
        let (ok2, blk2) = validate_tool_calls_in_text(mixed, true);
        assert_eq!(ok2, vec!["uname", "git status ."]);
        assert_eq!(blk2, vec!["rm -rf /"]);

        let unclosed_only = "응답 <|tool_call|>uname";
        let (ok3, blk3) = validate_tool_calls_in_text(unclosed_only, false);
        assert!(ok3.is_empty());
        assert_eq!(blk3, vec!["unclosed tool_call tag rejected"]);

        let unclosed_xml = "응답 <tool_call>uname";
        let (ok3_xml, blk3_xml) = validate_tool_calls_in_text(unclosed_xml, false);
        assert!(ok3_xml.is_empty());
        assert_eq!(blk3_xml, vec!["unclosed tool_call tag rejected"]);

        let trailing_unclosed = "<|tool_call|>uname</tool_call> <tool_call>git status .";
        let (ok4, blk4) = validate_tool_calls_in_text(trailing_unclosed, false);
        assert_eq!(ok4, vec!["uname"]);
        assert_eq!(blk4, vec!["unclosed tool_call tag rejected"]);
    }

    #[test]
    fn multimodal_chatml_injects_vision_tokens_before_user_prompt_and_assistant() {
        let tok_json = r#"{
            "added_tokens": [
                {"id": 100, "content": "<|im_start|>", "special": true},
                {"id": 101, "content": "<|im_end|>", "special": true},
                {"id": 102, "content": "<|vision_start|>", "special": true},
                {"id": 103, "content": "<|vision_end|>", "special": true},
                {"id": 104, "content": "<|image_pad|>", "special": true},
                {"id": 105, "content": "<think>", "special": true},
                {"id": 106, "content": "</think>", "special": true}
            ],
            "model": {
                "vocab": {
                    "u": 0, "s": 1, "e": 2, "r": 3, "a": 4, "i": 5, "t": 6, "n": 7,
                    "D": 8, "o": 9, "g": 10, "C": 11, "y": 12, "m": 13, "Ċ": 14, "Ġ": 15,
                    "<|im_start|>": 100,
                    "<|im_end|>": 101,
                    "<|vision_start|>": 102,
                    "<|vision_end|>": 103,
                    "<|image_pad|>": 104,
                    "<think>": 105,
                    "</think>": 106
                },
                "merges": []
            }
        }"#;
        let tokenizer = TokenizerCodec::from_tokenizer_json(tok_json).expect("parse tiny tokenizer");

        // Case 1: Implicit image injection (no `<|image_pad|>` in user prompt)
        let (prefix, suffix) =
            plan_multimodal_chatml_tokens(&tokenizer, None, "Dog", 102, 103, 104, 128);
        let decoded_prefix = tokenizer.decode_with_specials(&prefix, false).unwrap();
        let decoded_suffix = tokenizer.decode_with_specials(&suffix, false).unwrap();
        assert_eq!(decoded_prefix, "<|im_start|>user\n<|vision_start|>");
        assert_eq!(
            decoded_suffix,
            "<|vision_end|>Dog<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        // Visual grid lies between `prefix` and `suffix`: strictly before user prompt & assistant!
        assert!(!decoded_prefix.contains("<|im_start|>assistant"));
        assert!(decoded_suffix.starts_with("<|vision_end|>Dog"));
        assert!(decoded_suffix.contains("<|im_start|>assistant\n"));

        // Case 2: Explicit `<|image_pad|>` in user prompt
        let (prefix2, suffix2) = plan_multimodal_chatml_tokens(
            &tokenizer,
            Some("sys"),
            "Cat <|vision_start|><|image_pad|><|vision_end|> Dog",
            102,
            103,
            104,
            128,
        );
        let dp2 = tokenizer.decode_with_specials(&prefix2, false).unwrap();
        let ds2 = tokenizer.decode_with_specials(&suffix2, false).unwrap();
        assert_eq!(
            dp2,
            "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nCat <|vision_start|>"
        );
        assert_eq!(
            ds2,
            "<|vision_end|> Dog<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );

        // Case 3: Bare `<|image_pad|>` gets wrapped cleanly
        let segs_bare = plan_multimodal_chatml_segments(
            &tokenizer,
            None,
            "Cat <|image_pad|> Dog",
            1,
            false,
            102,
            103,
            104,
            128,
        );
        assert_eq!(segs_bare.len(), 2);
        assert_eq!(
            tokenizer.decode_with_specials(&segs_bare[0], false).unwrap(),
            "<|im_start|>user\nCat <|vision_start|>"
        );
        assert_eq!(
            tokenizer.decode_with_specials(&segs_bare[1], false).unwrap(),
            "<|vision_end|> Dog<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );

        // Case 4: `num_images > splits` -> 1 prepended, 1 at explicit split
        let segs_more_imgs = plan_multimodal_chatml_segments(
            &tokenizer,
            Some("sys"),
            "Cat <|image_pad|> Dog",
            2,
            false,
            102,
            103,
            104,
            128,
        );
        assert_eq!(segs_more_imgs.len(), 3);
        assert_eq!(
            tokenizer
                .decode_with_specials(&segs_more_imgs[0], false)
                .unwrap(),
            "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\n<|vision_start|>"
        );
        assert_eq!(
            tokenizer
                .decode_with_specials(&segs_more_imgs[1], false)
                .unwrap(),
            "<|vision_end|>Cat <|vision_start|>"
        );
        assert_eq!(
            tokenizer
                .decode_with_specials(&segs_more_imgs[2], false)
                .unwrap(),
            "<|vision_end|> Dog<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );

        // Case 5: `splits > num_images` -> excess literal stripped cleanly
        let segs_more_pads = plan_multimodal_chatml_segments(
            &tokenizer,
            None,
            "Cat <|image_pad|> Dog <|image_pad|> Cat",
            1,
            false,
            102,
            103,
            104,
            128,
        );
        assert_eq!(segs_more_pads.len(), 2);
        let tail_dec = tokenizer
            .decode_with_specials(&segs_more_pads[1], false)
            .unwrap();
        assert!(!tail_dec.contains("<|image_pad|>"));
        assert_eq!(
            tail_dec,
            "<|vision_end|> Dog  Cat<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    #[test]
    fn test_eng05_final_norm_mirror_rejects_huge_tensor_count_before_alloc() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .join("target")
            .join("test_tmp")
            .join(format!("eng05_fnm_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create test dir");
        let bad_hot = dir.join("bad_tensor_count.daehan-hot");

        let mut hdr = HotWeightsHeader::from_le_bytes(&[0u8; HOT_WEIGHTS_HEADER_SIZE]);
        hdr.magic = DAEHAN_HOT_MAGIC;
        hdr.abi_version = DAEHAN_HOT_ABI_VERSION_V3;
        hdr.tensor_count = u32::MAX;
        std::fs::write(&bad_hot, hdr.to_le_bytes()).expect("write 64B header");

        let err = match FinalNormMirror::load_from_hot_file(&bad_hot, false) {
            Ok(_) => panic!("huge tensor_count must fail closed before descriptor allocation"),
            Err(e) => e,
        };
        assert!(err.contains("exceeds file length"), "unexpected err: {err}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn max_tokens_mid_utf8_cutoff_emits_zero_fffd_in_stream_and_response() {
        // Build a byte-level BPE tokenizer covering all 256 byte tokens (0..256).
        let mut b2u = ['\0'; 256];
        let mut bs: Vec<u16> = Vec::new();
        for b in b'!'..=b'~' {
            bs.push(u16::from(b));
        }
        for b in 0xA1u16..=0xAC {
            bs.push(b);
        }
        for b in 0xAEu16..=0xFF {
            bs.push(b);
        }
        let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
        let mut n = 0u32;
        for b in 0u16..256 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        for (&b, &c) in bs.iter().zip(cs.iter()) {
            b2u[b as usize] = char::from_u32(c).expect("valid gpt2 byte char");
        }
        let mut vocab_entries = Vec::with_capacity(256);
        for b in 0u16..256 {
            let mut ch_buf = [0u8; 4];
            let s = b2u[b as usize].encode_utf8(&mut ch_buf);
            vocab_entries.push(format!("{}:{}", daehan_core::json_escape_str(s), b));
        }
        let tok_json = format!(
            "{{\"model\":{{\"vocab\":{{{}}},\"merges\":[]}},\"added_tokens\":[]}}",
            vocab_entries.join(",")
        );
        let tokenizer = TokenizerCodec::from_tokenizer_json(&tok_json).expect("build byte codec");

        // Truncated right after partial 3-byte Hangul ("안녕" + first 1/2 bytes of "하")
        // and partial 4-byte emoji ("안녕" + first 1/2/3 bytes of "🚀").
        let hangul_full = "안녕하".as_bytes();
        let emoji_full = "안녕🚀".as_bytes();
        let prefix_len = "안녕".len();
        let cases: [&[u8]; 5] = [
            &hangul_full[..prefix_len + 1],
            &hangul_full[..prefix_len + 2],
            &emoji_full[..prefix_len + 1],
            &emoji_full[..prefix_len + 2],
            &emoji_full[..prefix_len + 3],
        ];

        for raw_bytes in cases {
            let generated_ids: Vec<u32> = raw_bytes.iter().map(|&b| u32::from(b)).collect();
            let stop_seqs = vec!["안녕히".to_owned()];
            let mut emitted_bytes = 0usize;
            let mut streamed = String::new();
            let mut acc = Vec::with_capacity(generated_ids.len());

            for &tok in &generated_ids {
                acc.push(tok);
                let cur_text = tokenizer
                    .decode_streaming_prefix(&acc, true)
                    .expect("streaming decode");
                if let StopMatchOutcome::Continue { safe_emit_len } =
                    check_stop_sequences(&cur_text, &stop_seqs)
                {
                    if safe_emit_len > emitted_bytes {
                        let delta = safe_utf8_slice(&cur_text, emitted_bytes, safe_emit_len);
                        assert!(
                            !delta.contains('\u{FFFD}'),
                            "streamed delta contained U+FFFD: {delta:?}"
                        );
                        streamed.push_str(delta);
                        emitted_bytes = safe_emit_len;
                    }
                }
            }

            // Final flush using `decode_streaming_prefix` (matching inference.rs & composable_engine.rs)
            let full_decoded = tokenizer
                .decode_streaming_prefix(&generated_ids, true)
                .expect("final streaming prefix decode");
            if full_decoded.len() > emitted_bytes {
                let tail = safe_utf8_slice(&full_decoded, emitted_bytes, full_decoded.len());
                assert!(
                    !tail.contains('\u{FFFD}'),
                    "final flushed tail contained U+FFFD: {tail:?}"
                );
                streamed.push_str(tail);
            }
            assert!(
                !full_decoded.contains('\u{FFFD}'),
                "final response_text contained U+FFFD: {full_decoded:?}"
            );
            assert!(
                !streamed.contains('\u{FFFD}'),
                "streamed text contained U+FFFD: {streamed:?}"
            );
            assert_eq!(full_decoded, "안녕");
            assert_eq!(streamed, "안녕");
        }
    }

    #[test]
    fn multimodal_prewarm_survives_l1_text_turn_with_exact_logits() {
        use daehan_slab::{
            convert_safetensors_to_daehan, convert_safetensors_vision_to_daehan,
            emit_deterministic_4l_fixture, emit_deterministic_vision_fixture,
        };

        let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .join("target")
            .join("test_tmp")
            .join(format!("mm_prewarm_cache_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let fix_text = base.join("fix_text");
        let fix_vis = base.join("fix_vis");
        let model_dir = base.join("model");
        fs::create_dir_all(&model_dir).expect("create model dir");

        let _ = emit_deterministic_4l_fixture(&fix_text).expect("emit 4L text");
        let _ = convert_safetensors_to_daehan(&fix_text, &model_dir, 0.5).expect("convert text");
        let _ = emit_deterministic_vision_fixture(&fix_vis, 2, 256).expect("emit vis");
        let _ = convert_safetensors_vision_to_daehan(&fix_vis, &model_dir).expect("convert vis");

        let img = RgbImage::deterministic_test_pattern(16, 16, 7);
        let system = "You are Solace planner.";
        let prewarm_prompt = "prewarm";
        let plan_prompt = "click the save button";
        let opts = PromptTurnOptions {
            enable_thinking: false,
            ..PromptTurnOptions::default()
        };

        // 1. Cold baseline multimodal plan.
        let mut cold_eng =
            HeterogeneousInferenceEngine::load(&model_dir, true, 128).expect("load cold");
        let cold_rep = cold_eng
            .run_prompt_turn_multimodal(
                Some(system),
                plan_prompt,
                std::slice::from_ref(&img),
                1,
                0.0,
                false,
                &opts,
                None,
            )
            .expect("cold multimodal plan");
        assert_eq!(cold_rep.prefix_cache_hit_tokens, 0);
        assert!(cold_rep.vision_tokens_injected > 0);

        // 2. Warm engine: prewarm -> 1-tok text turn (L1 Chow decider) -> multimodal plan.
        let mut warm_eng =
            HeterogeneousInferenceEngine::load(&model_dir, true, 128).expect("load warm");
        let prewarm_rep = warm_eng
            .run_prompt_turn_multimodal(
                Some(system),
                prewarm_prompt,
                std::slice::from_ref(&img),
                1,
                0.0,
                false,
                &opts,
                None,
            )
            .expect("prewarm turn");
        assert!(warm_eng.cached_vision_embed.is_some());
        assert!(warm_eng.cached_multimodal_prefix.is_some());
        assert_eq!(prewarm_rep.vision_tokens_injected, cold_rep.vision_tokens_injected);

        let _l1_rep = warm_eng
            .run_prompt_turn_multimodal(
                Some("Decide A or B."),
                "pick",
                &[],
                1,
                0.0,
                false,
                &opts,
                None,
            )
            .expect("L1 text turn");
        assert!(
            warm_eng.cached_vision_embed.is_some() && warm_eng.cached_multimodal_prefix.is_some(),
            "text-only L1 turn must preserve multimodal prewarm cache"
        );

        let warm_rep = warm_eng
            .run_prompt_turn_multimodal(
                Some(system),
                plan_prompt,
                std::slice::from_ref(&img),
                1,
                0.0,
                false,
                &opts,
                None,
            )
            .expect("warm multimodal plan");
        assert!(
            warm_rep.prefix_cache_hit_tokens > cold_rep.vision_tokens_injected,
            "expected multimodal prefix hit > vision tokens, got {}",
            warm_rep.prefix_cache_hit_tokens
        );
        assert_eq!(warm_rep.first_token_logits.len(), cold_rep.first_token_logits.len());
        let mut max_abs_delta = 0.0f32;
        for (&a, &b) in warm_rep
            .first_token_logits
            .iter()
            .zip(cold_rep.first_token_logits.iter())
        {
            max_abs_delta = max_abs_delta.max((a - b).abs());
        }
        assert!(
            max_abs_delta <= 1e-4,
            "warm multimodal plan first_token_logits max_abs_delta {max_abs_delta} > 1e-4"
        );

        let _ = warm_eng.clear_prefix_cache();
        assert!(warm_eng.cached_vision_embed.is_none());
        assert!(warm_eng.cached_multimodal_prefix.is_none());
        let _ = fs::remove_dir_all(&base);
    }
}
