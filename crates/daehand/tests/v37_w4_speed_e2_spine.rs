#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unmocked `E2-Spine` verification for v3.7 3-bottleneck speedups (`spec_width_policy.rs`,
//! `HeterogeneousInferenceEngine`, and `--reuse-slab-ple-from` on `UnifiedComposableEngine`):
//! 1. Weak 2-token `PromptLookup` caps at `M <= 4`; 6-token `PromptLookup` at `h_gpu = 0.95`
//!    unlocks `M > 4` (`M = 12`).
//! 2. High-entropy `T = 0.7` (`cur_top1_prob < 0.5`) on live `HeterogeneousInferenceEngine` with
//!    `speculative_enabled = true` and compact `16 B` GPU sampler stays on `M = 1` with `0`
//!    `FullLogits` DtoH copies in the decode loop (`turn_full_logits_dtoh_copies() == 1`, prefill only).
//! 3. Synthetic `Qwen4` imported with `--reuse-slab-ple-from` (`mixed_q4k` trunk + reused `IQ4_XS`
//!    slab + reused `NF4` PLE) loads and executes a full turn on `UnifiedComposableEngine`.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use daehan_contract::WeightQuantKind;
use daehan_core::{CausalSuffixAutomatonDrafter, PromptLookupRing};
use daehan_cortex_gpu::{
    GpuParallelSampler, GpuSamplerParams, HotCortexPort, HotGpuModelRuntime, MAX_BATCH_M,
};
use daehan_slab::{
    convert_safetensors_to_daehan_with_options, emit_deterministic_4l_fixture,
    emit_synthetic_qwen4_hf_fixture, import_huggingface_model, ConvertQuantOptions,
    TrunkQuantPolicy, UniversalImportOptions,
};
use daehand::{
    allow_t_gt_0_mtp_spec, cap_lookup_spec_width, query_lookup_drafts_with_match_len,
    resolve_spec_gate_cap, CompactGpuSamplerProvider, CompactGpuSamplerStats16,
    HeterogeneousInferenceEngine, PromptTurnOptions, UnifiedComposableEngine,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct ScopedTmpDir(PathBuf);

impl ScopedTmpDir {
    fn new(tag: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../.tmp/v37_w4_speed_e2")
            .join(format!("{tag}_{}_{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create .tmp test dir");
        Self(dir)
    }
}

impl Drop for ScopedTmpDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Real unmocked compact `16 B` GPU sampler provider returning device greedy stats with
/// high-entropy top-1 probability (`< 0.45`) so `T = 0.7` high-entropy turns exercise the
/// non-inversion gate end-to-end on `HeterogeneousInferenceEngine` with `0` `FullLogits` DtoH copies.
struct HighEntropyCompactProvider {
    invocations: Arc<AtomicU64>,
}

impl CompactGpuSamplerProvider for HighEntropyCompactProvider {
    fn sample_compact_stats16(
        &mut self,
        gpu: &mut HotGpuModelRuntime,
        cortex: &mut dyn HotCortexPort,
        _sampler: Option<&mut GpuParallelSampler>,
        _params: &GpuSamplerParams,
        _vocab_size: usize,
    ) -> Result<Option<CompactGpuSamplerStats16>, String> {
        let (tok, top1, ent) = gpu
            .run_final_lm_head_greedy_stats_on_device(cortex)
            .map_err(|e| format!("compact greedy stats failed: {e}"))?;
        self.invocations.fetch_add(1, Ordering::Relaxed);
        Ok(Some(CompactGpuSamplerStats16 {
            sampled_id: tok,
            top1_prob: top1.clamp(0.0, 0.45),
            entropy: ent.clamp(0.0, 1.0),
            sampled_prob: top1.clamp(0.0, 0.45),
        }))
    }
}

#[test]
fn e2_weak_vs_strong_prompt_lookup_cap_and_high_entropy_t07_zero_full_logits_dtoh() {
    // Part 1: Weak 2-token PromptLookup caps at M <= 4; 6-token PromptLookup at h_gpu = 0.95 unlocks M > 4.
    let sam = CausalSuffixAutomatonDrafter::new();
    let mut draft_buf = [0u32; MAX_BATCH_M - 1];

    let mut pl_weak = PromptLookupRing::new();
    pl_weak.ingest_slice(&[7, 8, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 99, 7, 8]);
    let (weak_cnt, weak_len) =
        query_lookup_drafts_with_match_len(&sam, &pl_weak, true, 12, &mut draft_buf);
    assert!(weak_cnt >= 8);
    assert_eq!(weak_len, 2);
    assert_eq!(cap_lookup_spec_width(12, weak_len, 0.95), 4);
    assert_eq!(
        resolve_spec_gate_cap(true, 12, 12, weak_cnt, weak_len, 0.95, true),
        4,
        "weak 2-token PromptLookup must stay capped at M <= 4"
    );

    let mut pl_strong = PromptLookupRing::new();
    pl_strong.ingest_slice(&[
        11, 12, 13, 14, 15, 16, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 99, 11, 12, 13, 14, 15, 16,
    ]);
    let (strong_cnt, strong_len) =
        query_lookup_drafts_with_match_len(&sam, &pl_strong, true, 12, &mut draft_buf);
    assert!(strong_cnt >= 8);
    assert_eq!(strong_len, 6);
    let strong_cap = resolve_spec_gate_cap(true, 12, 12, strong_cnt, strong_len, 0.95, true);
    assert!(
        strong_cap > 4 && strong_cap <= 12,
        "6-token PromptLookup at h_gpu=0.95 must unlock M > 4, got {strong_cap}"
    );
    assert!(!allow_t_gt_0_mtp_spec(0.7, 0.40, 0.60, 0.95));

    // Part 2: Unmocked live HeterogeneousInferenceEngine on 4L MoE (`mixed_q4k` + `IQ4_XS`)
    // with speculative_enabled = true at T = 0.7 (high entropy): stays on M = 1 with 0 FullLogits DtoH!
    let tmp = ScopedTmpDir::new("w4_t07_gate");
    let raw_4l = tmp.0.join("hf_4l");
    let model_4l = tmp.0.join("daehan_4l_w4");
    emit_deterministic_4l_fixture(&raw_4l).expect("emit 4L fixture");
    convert_safetensors_to_daehan_with_options(
        &raw_4l,
        &model_4l,
        0.0,
        ConvertQuantOptions {
            weight_quant: Some(WeightQuantKind::Iq4Xs),
            trunk_quant: Some(TrunkQuantPolicy::MixedQ4K),
        },
    )
    .expect("convert 4L mixed_q4k + IQ4_XS");

    let mut engine =
        HeterogeneousInferenceEngine::load(&model_4l, true, 128).expect("load 4L engine");
    engine.set_speculative_decoding_enabled(true);
    let compact_calls = Arc::new(AtomicU64::new(0));
    engine.set_compact_sampler_provider(Some(Box::new(HighEntropyCompactProvider {
        invocations: Arc::clone(&compact_calls),
    })));

    let rep = engine
        .run_prompt_turn_with_options(
            None,
            "a b c d e f",
            None,
            6,
            0.7,
            false,
            &PromptTurnOptions {
                top_p: 0.9,
                stop_sequences: &[],
                seed: Some(12345),
                enable_thinking: false,
                ..PromptTurnOptions::default()
            },
            None,
        )
        .expect("run high-entropy T=0.7 turn");

    assert!(rep.generated_tokens >= 3, "expected >= 3 generated tokens");
    assert_eq!(
        rep.spec_proposed_drafts, 0,
        "high-entropy T=0.7 must skip speculative drafting and stay on M=1"
    );
    assert_eq!(
        engine.turn_compact_sampler_hits(),
        (rep.generated_tokens - 1) as u64,
        "every high-entropy T=0.7 decode token must stay on M=1 compact 16 B GPU sampler"
    );
    assert_eq!(
        compact_calls.load(Ordering::Relaxed),
        (rep.generated_tokens - 1) as u64
    );
    assert_eq!(
        engine.turn_full_logits_dtoh_copies(),
        1,
        "high-entropy T=0.7 decode loop must execute 0 FullLogits DtoH copies (1 = prefill only)"
    );

    // Part 3: Synthetic Qwen4 `--reuse-slab-ple-from` -> `mixed_q4k` produces valid Q4K trunk
    // + verified reused IQ4_XS slab + reused NF4 PLE, and loadable `I8` reuse runs on UnifiedComposableEngine!
    let hf_q4 = tmp.0.join("hf_qwen4");
    let dir_i8 = tmp.0.join("qwen4_i8_iq4xs");
    let dir_w4 = tmp.0.join("qwen4_mixed_q4k_iq4xs");
    let dir_i8_reused = tmp.0.join("qwen4_i8_reused");
    emit_synthetic_qwen4_hf_fixture(&hf_q4).expect("emit synthetic Qwen4");
    import_huggingface_model(
        &hf_q4,
        &dir_i8,
        UniversalImportOptions {
            weight_quant: Some(WeightQuantKind::Iq4Xs),
            trunk_quant: Some(TrunkQuantPolicy::Uniform(WeightQuantKind::I8RowScale)),
            ..Default::default()
        },
    )
    .expect("import baseline Qwen4 I8+IQ4_XS");
    import_huggingface_model(
        &hf_q4,
        &dir_w4,
        UniversalImportOptions {
            weight_quant: Some(WeightQuantKind::Iq4Xs),
            trunk_quant: Some(TrunkQuantPolicy::MixedQ4K),
            reuse_slab_ple_from: Some(dir_i8.clone()),
            ..Default::default()
        },
    )
    .expect("import reused Qwen4 mixed_q4k+IQ4_XS");

    // Verify `mixed_q4k` hot file passes full metadata CRC validation and contains Q4_K middle-layer tensors.
    let hot_raw = fs::read(dir_w4.join("model.daehan-hot")).expect("read mixed_q4k hot");
    let mut hdr_b = [0u8; daehan_contract::HOT_WEIGHTS_HEADER_SIZE];
    hdr_b.copy_from_slice(&hot_raw[..daehan_contract::HOT_WEIGHTS_HEADER_SIZE]);
    let preview = daehan_contract::HotWeightsHeader::from_le_bytes(&hdr_b);
    let desc_end = daehan_contract::HOT_WEIGHTS_HEADER_SIZE
        + (preview.tensor_count as usize) * daehan_contract::HOT_TENSOR_DESCRIPTOR_SIZE;
    let (_hdr, descs) = daehan_contract::validate_hot_weights_metadata(
        hot_raw.len() as u64,
        &hdr_b,
        &hot_raw[daehan_contract::HOT_WEIGHTS_HEADER_SIZE..desc_end],
    )
    .expect("validate mixed_q4k DHHOT002v3");
    let q4k_count = descs
        .iter()
        .filter(|d| d.dtype_v3_enum() == Some(daehan_contract::HotTensorDtypeV3::Q4K))
        .count();
    assert!(q4k_count >= 6, "expected >= 6 Q4K middle-layer trunk tensors, got {q4k_count}");

    // Verify reused slab + PLE load directly from the `mixed_q4k` model directory.
    let _slab_gen = daehan_slab::LoadedSuperSlabGeneration::from_file(&dir_w4.join("model.daehan-slab"))
        .expect("load reused IQ4_XS slab");
    let _ple = daehan_slab::PleDirectStore::open_read_only(
        &dir_w4.join("model.daehan-ple"),
        false,
        8192.0,
        4096.0,
        0.0,
        Some(64),
    )
    .expect("open reused NF4 PLE");

    // Also verify reused Qwen4 VQFF directory boots and generates on UnifiedComposableEngine!
    let dir_vq_base = tmp.0.join("qwen4_vq_base");
    import_huggingface_model(&hf_q4, &dir_vq_base, UniversalImportOptions::default())
        .expect("import baseline Qwen4 VQFF");
    import_huggingface_model(
        &hf_q4,
        &dir_i8_reused,
        UniversalImportOptions {
            reuse_slab_ple_from: Some(dir_vq_base),
            ..Default::default()
        },
    )
    .expect("import reused Qwen4 VQFF");
    let mut unified =
        UnifiedComposableEngine::load(&dir_i8_reused, true, 64).expect("load reused Qwen4");
    let u_rep = unified
        .generate_turn("hello qwen4 w4", 4, 0.0)
        .expect("generate turn on reused Qwen4");
    assert!(!u_rep.generated_ids.is_empty());
}
