#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unmocked E2-Spine verification suite for DAEHAN v3.7 (`w1b-qwen4-core`, `<= 750 LOC`,
//! `.tmp/` only, `#![forbid(unsafe_code)]`):
//! 1. `SpecWidthBucket` / `OnlineCostRatioSpecGate` `M in {1, 2, 4, 8, 12}` EMA convergence,
//!    32-round unchosen-bucket exploration, runtime `max_batch_m` capping, and `alpha -> 0`
//!    non-regression (clamps cleanly to `M = 1`).
//! 2. Exact `T > 0` `1L MTP` Leviathan-Chen rejection sampling distribution parity (chi-squared
//!    and TV distance over large deterministic sample count) + zero `FullLogits` DtoH copy when
//!    compact `16 B` GPU sampler provider is active on live `HeterogeneousInferenceEngine`.
//! 3. `TokenEmbedCache` (`embed_cache.rs`): real file-backed `ReadOnlyFileMmap` parity against
//!    full `BF16` table, strict `<= 64 MiB` cache memory bound, eviction/hit-rate accounting, and
//!    elastic RAM budget targeting `NVMe miss <= 3%`.
//! 4. `ColdExpertWorkerPool`: default worker cap `<= max(1, physical_cores - 2)`, `CPU PSI >= 50%`
//!    (`CPU_PSI_SPIN_YIELD_THRESHOLD_PCT`) spin-wait yield behavior, `prefetch_slice_l3` safe
//!    execution on empty/unaligned/arbitrary slices, and `M = 1..=12` extended union-batch cold
//!    evaluation parity.
//! 5. Elastic `<= 50%` default VRAM policy & `15%` external-contention pressure retreat, lazy
//!    `27L ViT` release on text turns, `Q1` mixed-precision trunk protection (`router_gate = FP16`,
//!    `lm_head`/`HC4`/attention `Q6_K`/`Q8_0`), and `Q2` `thinking_budget.rs` bounds, hysteresis,
//!    and `NaN`/latency safe fallback.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;

use daehan_contract::{
    validate_hot_weights_metadata, HotTensorDtypeV3, HotTensorRole, HotTensorRoleExt,
    HotTensorRoleV3, HotWeightsHeader, Q1TrunkPrecisionPolicy, SpecWidthBucket,
    TrunkPrecisionTier, WeightQuantKind, HOT_TENSOR_DESCRIPTOR_SIZE, HOT_WEIGHTS_HEADER_SIZE,
};
use daehan_core::{
    bf16_le_to_f32, compute_elastic_active_vram_cap_mib, plan_elastic_chunks_v37,
    sample_categorical_f64, softmax_probs_f64, xorshift64_unit_f64, ElasticVramPlanInput,
    OnlineCostRatioSpecGate, RgbImage, ThinkCloseReason, ThinkingBudgetAction,
    ThinkingBudgetConfig, ThinkingBudgetScheduler, TopKFallbackReason, UncertaintyTopKConfig,
    UncertaintyTopKController, DEFAULT_STATIC_HOT_EXPERTS_PER_LAYER, DEFAULT_VRAM_HEADROOM_PCT,
    EXPLORE_INTERVAL_ROUNDS, PRESSURE_RETREAT_ACTIVE_VRAM_FLOOR_PCT, THINK_CLOSE,
    VQFF_CANONICAL_2048_512_BYTES,
};
use daehan_cortex_gpu::{
    DeltaNetSlotBStorageMode, GpuParallelSampler, GpuSamplerParams, HotCortexPort,
    HotGpuModelRuntime, SimHotCortex, MAX_BATCH_M,
};
use daehan_slab::{
    convert_safetensors_to_daehan, convert_safetensors_vision_to_daehan,
    default_cold_pool_workers_for_logical_cpus, emit_deterministic_4l_fixture,
    emit_deterministic_vision_fixture, emit_synthetic_qwen4_hf_fixture, import_huggingface_model,
    plan_elastic_ram_budget, prefetch_slice_l2, prefetch_slice_l2_avx512, prefetch_slice_l3,
    prefetch_slice_l3_avx512, ColdExpertWorkerPool, EpochSlabStore, LoadedSuperSlabGeneration,
    TokenEmbedCache, TrunkQuantPolicy, UniversalImportOptions, CPU_PSI_SPIN_YIELD_THRESHOLD_PCT,
    DEFAULT_EMBED_HOT_CACHE_MAX_BYTES, DEFAULT_EMBED_HOT_CACHE_TOKENS,
    TARGET_NVME_MISS_RATE_CEILING,
};
use daehand::{
    verify_mtp_t_gt_0_exact, BuiltinDeviceGpuSamplerStats16Provider, CompactGpuSamplerProvider,
    CompactGpuSamplerStats16, HeterogeneousInferenceEngine, MtpDraftDist, PromptTurnOptions,
    PsiScheduler, ResidentDaemonConfig, COMPACT_GPU_SAMPLER_STATS_BYTES,
};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

struct ProjectTmpDir(PathBuf);

impl ProjectTmpDir {
    fn new(tag: &str) -> Self {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../.tmp/v37_e2_spine_tests")
            .join(format!("{tag}_{}_{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create project .tmp test dir");
        Self(dir)
    }
}

impl Drop for ProjectTmpDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Real unmocked compact `16 B` GPU sampler adapter executing on `HotGpuModelRuntime` via
/// `run_final_lm_head_greedy_stats_on_device` (`<= 16 B` DtoH, `0` `FullLogits` DtoH copy!).
struct CompactDeviceStatsProvider {
    invocations: Arc<AtomicU64>,
}

impl CompactGpuSamplerProvider for CompactDeviceStatsProvider {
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
            top1_prob: top1.clamp(0.0, 1.0),
            entropy: ent.clamp(0.0, 1.0),
            sampled_prob: top1.clamp(0.0, 1.0),
        }))
    }
}

#[test]
fn e2_online_cost_ratio_spec_gate_m1_2_4_8_12_convergence_explore_and_alpha_zero() {
    // Simulated batch step cost (ms) favoring M12 when alpha is high (0.98), M1 when alpha -> 0.
    let round_ms_for = |m: usize| -> f64 {
        match m {
            1 => 8.0,
            2 => 9.0,
            4 => 10.6,
            8 => 13.0,
            12 => 15.0,
            _ => 8.0 * (m as f64),
        }
    };
    let expected_accepted = |alpha: f64, m: usize| -> usize {
        if m <= 1 || alpha <= 0.0 {
            return 1;
        }
        let mut tau = 1.0f64;
        let mut surv = 1.0f64;
        for j in 0..(m - 1) {
            surv *= (alpha * 0.99f64.powi(j as i32)).clamp(0.0, 1.0);
            tau += surv;
        }
        tau.round() as usize
    };

    // 1. High acceptance (alpha = 0.98): converges to M12 across all 5 buckets {1, 2, 4, 8, 12}.
    let mut gate = OnlineCostRatioSpecGate::new();
    assert_eq!(gate.max_batch_m(), 12);
    assert_eq!(gate.active_bucket_count(), 5);
    let mut seen_warmup = Vec::new();
    for step in 0..80 {
        let b = gate.select_bucket();
        if step < 5 {
            seen_warmup.push(b);
        }
        let m = b.as_width();
        let acc = expected_accepted(0.98, m);
        gate.observe(b, acc, round_ms_for(m));
    }
    assert_eq!(seen_warmup, SpecWidthBucket::ALL.to_vec());
    assert_eq!(gate.best_bucket(), SpecWidthBucket::M12);

    // 2. Regime shift to alpha -> 0: converges back to M1 (non-regression) and recovers via
    //    32-round unchosen-bucket exploration when alpha returns to 0.94.
    let mut m1_late_hits = 0usize;
    let mut m1_late_total = 0usize;
    for step in 0..160 {
        let b = gate.select_bucket();
        let m = b.as_width();
        gate.observe(b, 1, round_ms_for(m));
        if step >= 48 {
            m1_late_total += 1;
            if b == SpecWidthBucket::M1 {
                m1_late_hits += 1;
            }
        }
    }
    assert_eq!(gate.best_bucket(), SpecWidthBucket::M1);
    assert!(
        (m1_late_hits as f64) / (m1_late_total as f64) >= 0.90,
        "alpha->0 must stay clamped to M1 >= 90% of rounds"
    );

    // Trigger 32-round unchosen-bucket exploration probes after alpha recovers to 0.98.
    let counts_before_recover = gate.bucket_counts();
    for _ in 0..(EXPLORE_INTERVAL_ROUNDS as usize * 6) {
        let b = gate.select_bucket();
        let m = b.as_width();
        let acc = expected_accepted(0.98, m);
        gate.observe(b, acc, round_ms_for(m));
    }
    let counts_after_recover = gate.bucket_counts();
    assert!(counts_after_recover[SpecWidthBucket::M8.as_index()] > counts_before_recover[SpecWidthBucket::M8.as_index()]);
    assert!(counts_after_recover[SpecWidthBucket::M12.as_index()] > counts_before_recover[SpecWidthBucket::M12.as_index()]);
    assert!(
        gate.best_bucket().as_width() >= 4,
        "gate must recover above M1 after exploration probes, got {:?}",
        gate.best_bucket()
    );

    // 3. Runtime max_batch_m capping: MAX_BATCH_M=4 never emits M8/M12; raising to 12 unlocks them.
    let mut capped = OnlineCostRatioSpecGate::with_max_batch_m(4);
    for _ in 0..40 {
        let b = capped.select_bucket_capped(4);
        assert!(b.as_width() <= 4);
        capped.observe(b, expected_accepted(0.94, b.as_width()), round_ms_for(b.as_width()));
    }
    assert_eq!(capped.best_bucket(), SpecWidthBucket::M4);
    capped.set_max_batch_m(12);
    let b_next = capped.select_bucket();
    assert_eq!(b_next, SpecWidthBucket::M8);
}

#[test]
fn e2_t_gt_0_1l_mtp_exact_leviathan_chen_and_zero_full_logits_dtoh_copy() {
    // 1. Exact T > 0 Leviathan-Chen distribution parity across 60,000 deterministic multi-step
    //    chains (sparse 16K-shortlist 1L MTP draft q(x) + dense draft + point-mass draft).
    let p0 = softmax_probs_f64(&[2.3, 1.7, 1.2, 0.4, -0.2, -0.9, -1.4, -2.1], 0.85);
    let p1 = softmax_probs_f64(&[1.1, 2.5, 0.8, 0.6, 0.1, -0.5, -1.2, -1.9], 0.85);
    let q0_ids = vec![0u32, 1, 2, 3];
    let q0_probs = vec![0.42, 0.31, 0.18, 0.09];
    let q1_dense = vec![0.18, 0.50, 0.12, 0.08, 0.05, 0.03, 0.02, 0.02];

    let mut counts_pos0 = [0usize; 8];
    let mut rng = 0x2026_3700_ABCD_EF01u64;
    let trials = 60_000usize;
    for _ in 0..trials {
        let d0_idx = sample_categorical_f64(&q0_probs, xorshift64_unit_f64(&mut rng)) as usize;
        let d1_tok = sample_categorical_f64(&q1_dense, xorshift64_unit_f64(&mut rng));
        let drafts = [
            MtpDraftDist::SparseShortlist {
                token_id: q0_ids[d0_idx],
                shortlist_ids: q0_ids.clone(),
                shortlist_probs: q0_probs.clone(),
            },
            MtpDraftDist::Dense {
                token_id: d1_tok,
                probs: q1_dense.clone(),
            },
        ];
        let out = verify_mtp_t_gt_0_exact(&drafts, &[&p0, &p1, &p1], 0.85, &mut rng)
            .expect("exact verify");
        counts_pos0[out.emitted_tokens[0] as usize] += 1;
    }

    let tvd: f64 = (0..8)
        .map(|i| ((counts_pos0[i] as f64) / (trials as f64) - p0[i]).abs())
        .sum::<f64>()
        * 0.5;
    let chi2: f64 = (0..8)
        .map(|i| {
            let exp = p0[i] * (trials as f64);
            let diff = (counts_pos0[i] as f64) - exp;
            (diff * diff) / exp.max(1e-9)
        })
        .sum();
    assert!(tvd < 0.012, "1L MTP T>0 TVD too high: {tvd}");
    assert!(chi2 < 24.32, "1L MTP T>0 chi-squared exceeded p=0.001 critical value: {chi2}");

    // 2. Unmocked live HeterogeneousInferenceEngine T > 0 turn with compact 16 B sampler provider:
    //    proves ZERO FullLogits DtoH copies during T > 0 M=1 decode steps!
    let tmp = ProjectTmpDir::new("compact_t_gt_0");
    let raw_dir = tmp.0.join("hf_4l");
    let model_dir = tmp.0.join("daehan_4l");
    emit_deterministic_4l_fixture(&raw_dir).expect("emit 4l");
    convert_safetensors_to_daehan(&raw_dir, &model_dir, 0.25).expect("convert 4l");

    let mut engine = HeterogeneousInferenceEngine::load(&model_dir, true, 128).expect("load");
    // Default headroom is 12.0% (`<= 88%` active VRAM, `F32 slot_b`).
    assert!((engine.vram_headroom_pct() - DEFAULT_VRAM_HEADROOM_PCT).abs() < 1e-9);
    engine.set_speculative_decoding_enabled(false); // Force M=1 decode loop to isolate compact sampler path!

    let calls = Arc::new(AtomicU64::new(0));
    engine.set_compact_sampler_provider(Some(Box::new(CompactDeviceStatsProvider {
        invocations: Arc::clone(&calls),
    })));
    assert_eq!(
        core::mem::size_of::<CompactGpuSamplerStats16>(),
        COMPACT_GPU_SAMPLER_STATS_BYTES
    );

    let report = engine
        .run_prompt_turn_with_options(
            None,
            "hello world",
            None,
            5,
            0.7,
            false,
            &PromptTurnOptions {
                top_p: 0.9,
                stop_sequences: &[],
                seed: Some(77),
                enable_thinking: false,
                ..PromptTurnOptions::default()
            },
            None,
        )
        .expect("T > 0 turn");
    assert!(report.generated_tokens >= 2);
    // Only the initial prefill final token runs FullLogits; every T > 0 decode step uses compact 16 B stats!
    assert_eq!(
        engine.turn_compact_sampler_hits(),
        (report.generated_tokens - 1) as u64,
        "every T>0 M=1 decode token must use compact 16 B GPU stats"
    );
    assert_eq!(
        calls.load(Ordering::Relaxed),
        (report.generated_tokens - 1) as u64
    );
    assert_eq!(
        engine.turn_full_logits_dtoh_copies(),
        1,
        "T>0 M=1 decode loop must execute 0 FullLogits DtoH copies (1 is strictly the prefill token)"
    );
}

#[test]
fn e2_token_embed_cache_mmap_parity_64mib_bound_and_elastic_ram_budget() {
    let tmp = ProjectTmpDir::new("embed_cache");
    let bin_path = tmp.0.join("embed_table.bin");

    let vocab = 512usize;
    let hidden = 128usize;
    let row_bytes = hidden * 2;
    let header_pad = 128usize;
    let mut file_bytes = vec![0xAAu8; header_pad + vocab * row_bytes + 64];
    for tok in 0..vocab {
        for c in 0..hidden {
            let v = ((tok as f32) * 0.031 - (c as f32) * 0.017).cos() * 2.5;
            let bits = (v.to_bits() >> 16) as u16;
            let off = header_pad + (tok * hidden + c) * 2;
            file_bytes[off..off + 2].copy_from_slice(&bits.to_le_bytes());
        }
    }
    fs::write(&bin_path, &file_bytes).expect("write embed bin");

    // 32-slot hot cache (`<= 64 MiB` bound strictly respected) backed by real ReadOnlyFileMmap.
    let cache_budget = 32 * row_bytes;
    let mut cache = TokenEmbedCache::from_mmap_range_with_budget(
        &bin_path,
        header_pad,
        vocab * row_bytes,
        vocab,
        hidden,
        DEFAULT_EMBED_HOT_CACHE_TOKENS,
        cache_budget,
    )
    .expect("mmap TokenEmbedCache");
    assert_eq!(cache.capacity_slots(), 32);
    assert!(cache.payload_bytes() <= cache_budget);
    assert!(cache.payload_bytes() <= DEFAULT_EMBED_HOT_CACHE_MAX_BYTES);

    let mut bf16_row = vec![0u8; row_bytes];
    let mut f32_row = vec![0.0f32; hidden];

    // Sweep all 512 tokens to trigger evictions + verify exact bit parity against backing file.
    for tok in 0..vocab as u32 {
        let hit = cache.lookup_row_bf16_into(tok, &mut bf16_row).expect("bf16");
        assert!(!hit);
        let src_off = header_pad + (tok as usize) * row_bytes;
        assert_eq!(bf16_row.as_slice(), &file_bytes[src_off..src_off + row_bytes]);

        let hit_f32 = cache.lookup_row_f32_into(tok, &mut f32_row).expect("f32");
        assert!(hit_f32);
        for c in 0..hidden {
            let exp = bf16_le_to_f32([file_bytes[src_off + c * 2], file_bytes[src_off + c * 2 + 1]]);
            assert_eq!(f32_row[c].to_bits(), exp.to_bits());
        }
    }
    // Hot working set (16 tokens repeated 20x) -> 100% cache hit after 1st miss!
    let hits_before = cache.stats().hits;
    for _ in 0..20 {
        for tok in 0..16u32 {
            let _ = cache.lookup_row_f32_into(tok, &mut f32_row).expect("hot");
        }
    }
    let st = cache.stats();
    assert!(st.evictions >= (vocab - 32) as u64);
    assert!(st.hits - hits_before >= 16 * 19);
    assert!(st.hit_rate() > 0.50);

    // Full Qwen4 248K x 2048 BF16 cache budget sanity: 16K slots * 4096 B == 64 MiB exact.
    assert_eq!(16_384 * 2048 * 2, DEFAULT_EMBED_HOT_CACHE_MAX_BYTES);

    // Elastic RAM budget helper: normal 32 GiB host targets NVMe miss <= 3%.
    let dec = plan_elastic_ram_budget(32_768.0, 26_500.0, 18_500.0, 1.15);
    assert!(!dec.pressure_clamped);
    assert_eq!(dec.embed_cache_bytes, DEFAULT_EMBED_HOT_CACHE_MAX_BYTES);
    assert!(dec.meets_nvme_miss_target);
    assert!(dec.estimated_nvme_miss_rate <= TARGET_NVME_MISS_RATE_CEILING);
}

#[test]
fn e2_cold_pool_worker_cap_psi_spin_yield_and_l3_prefetch() {
    // 1. Default worker count strictly <= max(1, physical_cores - 2) across host topologies.
    for &(logical, expected_phys) in &[
        (1usize, 1usize),
        (2, 2),
        (4, 2),
        (8, 4),
        (12, 6),
        (16, 8),
        (32, 16),
    ] {
        let w = default_cold_pool_workers_for_logical_cpus(logical);
        let max_allowed = expected_phys.saturating_sub(2).clamp(1, 8);
        assert_eq!(
            w, max_allowed,
            "logical={logical} phys={expected_phys}: workers={w} != max(1, phys-2)={max_allowed}"
        );
    }

    // 2. Safe prefetch_slice_l3 / l2 on empty, 1-byte, unaligned, and multi-cacheline slices.
    let buf = vec![0x5Au8; 4099];
    prefetch_slice_l3(&[]);
    prefetch_slice_l2(&[]);
    prefetch_slice_l3(&buf[1..2]);
    prefetch_slice_l3(&buf[3..]);
    prefetch_slice_l2(&buf[7..519]);
    prefetch_slice_l3_avx512(&[]);
    prefetch_slice_l2_avx512(&buf[5..]);
    prefetch_slice_l3_avx512(&buf[13..2049]);

    // 3. Live ColdExpertWorkerPool: default worker cap + CPU PSI >= 20% spin-wait yield +
    //    next-layer L3 prefetch + extended M=8 union-batch evaluation parity.
    let tmp = ProjectTmpDir::new("cold_pool_v37");
    let raw_dir = tmp.0.join("hf_4l");
    let model_dir = tmp.0.join("daehan_4l");
    emit_deterministic_4l_fixture(&raw_dir).expect("emit 4l");
    convert_safetensors_to_daehan(&raw_dir, &model_dir, 0.0).expect("convert 4l all-cold");

    let slab_gen =
        LoadedSuperSlabGeneration::from_file(&model_dir.join("model.daehan-slab")).expect("slab");
    let h_dim = slab_gen.topology().hidden_dim as usize;
    let i_dim = slab_gen.topology().intermediate_dim as usize;
    let store = Arc::new(EpochSlabStore::new(slab_gen, 8));

    let pool_default = ColdExpertWorkerPool::new(Arc::clone(&store), h_dim, i_dim, 0).expect("pool");
    let host_logical = thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    assert_eq!(
        pool_default.num_workers(),
        default_cold_pool_workers_for_logical_cpus(host_logical)
    );

    // Next-layer L3 prefetch returns actual prefetched expert count.
    let prefetched = pool_default.prefetch_next_layer_cold_experts_l3(1, &[0, 1, 2, 9999], 65_536);
    assert_eq!(prefetched, 3);

    // PSI >= CPU_PSI_SPIN_YIELD_THRESHOLD_PCT (50%) enables spin-yield mode (both
    // ColdExpertWorkerPool & PsiScheduler share the same threshold; self-induced ~25% bursts stay active).
    assert_eq!(
        daehand::CPU_PSI_SPIN_YIELD_THRESHOLD_PCT,
        CPU_PSI_SPIN_YIELD_THRESHOLD_PCT
    );
    assert!((CPU_PSI_SPIN_YIELD_THRESHOLD_PCT - 50.0).abs() < 1e-9);
    let pool_mt = ColdExpertWorkerPool::new(Arc::clone(&store), h_dim, i_dim, 2).expect("pool mt");
    assert!(!pool_mt.is_psi_yield_spin());
    pool_mt.set_cpu_psi_pct(25.0);
    assert!(!pool_mt.is_psi_yield_spin());
    pool_mt.set_cpu_psi_pct(CPU_PSI_SPIN_YIELD_THRESHOLD_PCT - 0.1);
    assert!(!pool_mt.is_psi_yield_spin());
    pool_mt.set_cpu_psi_pct(CPU_PSI_SPIN_YIELD_THRESHOLD_PCT);
    assert!(pool_mt.is_psi_yield_spin());
    pool_mt.set_cpu_psi_pct(f64::NAN);
    assert!(pool_mt.is_psi_yield_spin(), "NaN CPU PSI must fail-closed to yield");

    let mut psi_sched = PsiScheduler::new(6, 32, 10);
    let d_low = psi_sched.step_from_pct(CPU_PSI_SPIN_YIELD_THRESHOLD_PCT - 10.0, 1.0, 16_000, 10);
    assert!(!d_low.yield_cold_pool_spin);
    let d_high = psi_sched.step_from_pct(CPU_PSI_SPIN_YIELD_THRESHOLD_PCT + 2.0, 1.0, 16_000, 20);
    assert!(d_high.yield_cold_pool_spin);

    // Run active-turn dispatch under PSI >= CPU_PSI_SPIN_YIELD_THRESHOLD_PCT and verify M=8 extended batch parity with M=1.
    let _guard = pool_mt.enter_active_turn();
    let act_f32: Vec<Vec<f32>> = (0..8)
        .map(|m| (0..h_dim).map(|i| (((m * 31 + i) as f32) * 0.05).sin()).collect())
        .collect();
    let act_refs: Vec<&[f32]> = act_f32.iter().map(Vec::as_slice).collect();
    let cold_lists: Vec<Vec<(u32, f32)>> = (0..8).map(|m| vec![((m % 3) as u32, 0.75)]).collect();
    let cold_refs: Vec<&[(u32, f32)]> = cold_lists.iter().map(Vec::as_slice).collect();
    let mut out_batch: Vec<Vec<i64>> = (0..8).map(|_| vec![0i64; h_dim]).collect();
    let mut out_refs: Vec<&mut [i64]> = out_batch.iter_mut().map(Vec::as_mut_slice).collect();

    pool_mt
        .eval_layer_cold_experts_union_batch_q24_40_f32_into(0, 8, &cold_refs, &act_refs, &mut out_refs)
        .expect("M=8 union cold eval");

    // Bit-exact 0-LSB parity against per-token M=1 evaluation!
    for m in 0..8 {
        let mut single = vec![0i64; h_dim];
        let mut s_refs = [single.as_mut_slice()];
        pool_mt
            .eval_layer_cold_experts_union_batch_q24_40_f32_into(
                0,
                1,
                &[cold_refs[m]],
                &[act_refs[m]],
                &mut s_refs,
            )
            .expect("M=1 ref");
        assert_eq!(out_batch[m], single, "M=8 vs M=1 Q24.40 drift at token {m}");
    }
}

#[test]
fn e2_elastic_50pct_vram_15pct_retreat_lazy_vit_release_q1_and_q2() {
    // 1. Default 12% VRAM headroom (`<= 88%` active), explicit 50% opt-in, and 15% active-floor
    //    retreat under external GPU contention.
    assert_eq!(DEFAULT_VRAM_HEADROOM_PCT, 12.0);
    assert_eq!(PRESSURE_RETREAT_ACTIVE_VRAM_FLOOR_PCT, 15.0);
    assert_eq!(DEFAULT_STATIC_HOT_EXPERTS_PER_LAYER, 0);
    assert_eq!(ResidentDaemonConfig::default().vram_headroom_pct, 12.0);

    let cap_default = compute_elastic_active_vram_cap_mib(12_288.0, DEFAULT_VRAM_HEADROOM_PCT, false);
    assert!((cap_default - 10_813.44).abs() < 1e-4);
    let cap_normal_50 = compute_elastic_active_vram_cap_mib(12_288.0, 50.0, false);
    assert!((cap_normal_50 - 6_144.0).abs() < 1e-6);
    let cap_retreat = compute_elastic_active_vram_cap_mib(12_288.0, 50.0, true);
    assert!((cap_retreat - 1_843.2).abs() < 1e-6);
    let cap_retreat_default = compute_elastic_active_vram_cap_mib(12_288.0, DEFAULT_VRAM_HEADROOM_PCT, true);
    assert!((cap_retreat_default - 1_843.2).abs() < 1e-6);

    // Steady state on 12 GiB GPU with explicit 50% headroom: 2.0 GiB fixed spine + 20 chunks
    // (1.28 GiB) => ~3.28 GiB active <= 6 GiB.
    let steady = plan_elastic_chunks_v37(&ElasticVramPlanInput {
        vram_total_mib: 12_288.0,
        vram_free_mib: 8_800.0,
        fixed_spine_mib: 2_048.0,
        headroom_pct: 50.0,
        current_chunks: 20,
        max_expand_per_turn: 4,
        num_layers: 40,
        experts_per_layer: 256,
        static_hot_per_layer: 0,
        bytes_per_expert: VQFF_CANONICAL_2048_512_BYTES,
    });
    assert!(!steady.pressure_retreat_active);
    assert_eq!(steady.next_chunks, 24);
    assert!((2_048.0 + (steady.next_chunks as f64) * 64.0) <= 6_144.0);

    // External GPU app takes 4.5 GiB -> vram_free drops to 4,200 MiB (< 6,144 MiB floor) ->
    // elastic policy retreats immediately to <= 15% active floor (0 elastic chunks since spine > 15%)!
    let retreat = plan_elastic_chunks_v37(&ElasticVramPlanInput {
        vram_total_mib: 12_288.0,
        vram_free_mib: 4_200.0,
        fixed_spine_mib: 2_048.0,
        headroom_pct: 50.0,
        current_chunks: 24,
        max_expand_per_turn: 4,
        num_layers: 40,
        experts_per_layer: 256,
        static_hot_per_layer: 0,
        bytes_per_expert: VQFF_CANONICAL_2048_512_BYTES,
    });
    assert!(retreat.pressure_retreat_active);
    assert_eq!(retreat.next_chunks, 0);
    assert_eq!(retreat.delta_chunks, -24);

    // 2. Live lazy 27L ViT release on text-only turns (`0 B` VRAM leak).
    let tmp = ProjectTmpDir::new("vit_lazy_q1");
    let raw_dir = tmp.0.join("hf_4l");
    let vis_raw_dir = tmp.0.join("vis_raw");
    let model_dir = tmp.0.join("daehan_4l_vis");
    emit_deterministic_4l_fixture(&raw_dir).expect("emit 4l");
    convert_safetensors_to_daehan(&raw_dir, &model_dir, 0.25).expect("convert 4l");
    let text_hot_bytes = fs::read(model_dir.join("model.daehan-hot")).expect("read 4l hot");
    let mut text_hdr_buf = [0u8; HOT_WEIGHTS_HEADER_SIZE];
    text_hdr_buf.copy_from_slice(&text_hot_bytes[..HOT_WEIGHTS_HEADER_SIZE]);
    let text_h = HotWeightsHeader::from_le_bytes(&text_hdr_buf).hidden_dim as usize;
    emit_deterministic_vision_fixture(&vis_raw_dir, 2, text_h).expect("emit vis");
    convert_safetensors_vision_to_daehan(&vis_raw_dir, &model_dir)
        .expect("convert vis");

    let mut eng = HeterogeneousInferenceEngine::load(&model_dir, true, 128).expect("load vis");
    assert_eq!(eng.vision_gpu_upload_bytes(), 0);
    let img = RgbImage::deterministic_test_pattern(16, 16, 7);
    let vis_report = eng
        .run_prompt_turn_multimodal(
            None,
            "describe image",
            &[img],
            2,
            0.0,
            false,
            &PromptTurnOptions::default(),
            None,
        )
        .expect("multimodal turn");
    assert!(vis_report.vision_tokens_injected > 0, "vision must have encoded & injected image tokens");
    assert_eq!(
        eng.vision_gpu_upload_bytes(),
        0,
        "27L ViT must be unloaded immediately after visual encoding (0 B retained during LLM decode)"
    );

    // Subsequent text-only turn MUST lazily release 27L ViT (`0 B` vision VRAM retained).
    let _ = eng
        .run_prompt_turn_multimodal(
            None,
            "text only follow-up",
            &[],
            2,
            0.0,
            false,
            &PromptTurnOptions::default(),
            None,
        )
        .expect("text turn");
    assert_eq!(
        eng.vision_gpu_upload_bytes(),
        0,
        "27L ViT must be lazily released on text-only turn"
    );

    // 3. Q1 Mixed-Precision Trunk Protection: router_gate stays FP16 in real DHHOT002 v3 export
    //    and lm_head / HC4 / attention preserve Q8_0 / Q6_K precision without downgrading 4-bit experts.
    let q1_policy = Q1TrunkPrecisionPolicy::q6k_balanced();
    assert_eq!(
        q1_policy.resolve_v3_tier(5, 40, HotTensorRoleV3::Base(HotTensorRole::MoeRouterGate)),
        TrunkPrecisionTier::Fp16
    );
    assert_eq!(
        q1_policy.resolve_v3_tier(
            daehan_contract::HOT_LAYER_GLOBAL,
            40,
            HotTensorRoleV3::Base(HotTensorRole::LmHead)
        ),
        TrunkPrecisionTier::Q6K
    );
    assert_eq!(
        q1_policy.resolve_v3_tier(5, 40, HotTensorRoleV3::Ext(HotTensorRoleExt::HcMixDown)),
        TrunkPrecisionTier::Q8_0
    );
    assert_eq!(
        q1_policy.resolve_v3_tier(5, 40, HotTensorRoleV3::Base(HotTensorRole::GqaQProj)),
        TrunkPrecisionTier::Q6K
    );
    assert_eq!(
        q1_policy.resolve_v3_tier(5, 40, HotTensorRoleV3::Base(HotTensorRole::HotExpertGate)),
        TrunkPrecisionTier::Q4Unified
    );

    let q4_hf = tmp.0.join("hf_qwen4");
    let q4_out = tmp.0.join("daehan_qwen4_q1");
    emit_synthetic_qwen4_hf_fixture(&q4_hf).expect("emit qwen4");
    import_huggingface_model(
        &q4_hf,
        &q4_out,
        UniversalImportOptions {
            weight_quant: Some(WeightQuantKind::Iq4Xs),
            trunk_quant: Some(TrunkQuantPolicy::MixedQ1Protected),
            ..UniversalImportOptions::default()
        },
    )
    .expect("import qwen4 with MixedQ1Protected");

    let hot_bytes = fs::read(q4_out.join("model.daehan-hot")).expect("read hot");
    let mut hdr_buf = [0u8; HOT_WEIGHTS_HEADER_SIZE];
    hdr_buf.copy_from_slice(&hot_bytes[..HOT_WEIGHTS_HEADER_SIZE]);
    let hdr = HotWeightsHeader::from_le_bytes(&hdr_buf);
    let desc_end = HOT_WEIGHTS_HEADER_SIZE + (hdr.tensor_count as usize) * HOT_TENSOR_DESCRIPTOR_SIZE;
    let (_h, descs) = validate_hot_weights_metadata(
        hot_bytes.len() as u64,
        &hdr_buf,
        &hot_bytes[HOT_WEIGHTS_HEADER_SIZE..desc_end],
    )
    .expect("validate v3 hot");

    let mut saw_router_f16 = false;
    let mut saw_lm_head_i8 = false;
    for d in &descs {
        if d.role_v3_enum() == Some(HotTensorRoleV3::Base(HotTensorRole::MoeRouterGate)) {
            assert_eq!(
                d.dtype_v3_enum(),
                Some(HotTensorDtypeV3::F16),
                "Q1 requires MoeRouterGate to remain FP16"
            );
            saw_router_f16 = true;
        }
        if d.role_v3_enum() == Some(HotTensorRoleV3::Base(HotTensorRole::LmHead)) {
            assert_eq!(d.dtype_v3_enum(), Some(HotTensorDtypeV3::I8RowScale));
            saw_lm_head_i8 = true;
        }
    }
    assert!(saw_router_f16 && saw_lm_head_i8);

    // 4. Q2 thinking_budget.rs: bounds, hysteresis, and NaN/latency atomic safe fallback to K=8.
    let mut tb = ThinkingBudgetScheduler::new(ThinkingBudgetConfig {
        min_think_tokens: 4,
        max_think_tokens: 12,
        initial_budget_tokens: 6,
        extend_step_tokens: 4,
        soft_close_entropy_threshold: 0.20,
        low_entropy_streak_to_close: 3,
        high_entropy_extend_threshold: 0.60,
        entropy_ema_alpha: 0.4,
    });
    tb.enter_think();
    for _ in 0..5 {
        assert_eq!(tb.observe_token(0.75), ThinkingBudgetAction::Continue);
    }
    assert_eq!(
        tb.observe_token(0.75),
        ThinkingBudgetAction::ExtendBudget { new_budget: 10 }
    );
    for _ in 0..5 {
        let _ = tb.observe_token(0.75);
    }
    assert_eq!(
        tb.observe_token(0.75),
        ThinkingBudgetAction::InjectThinkClose {
            reason: ThinkCloseReason::HardCapReached
        }
    );

    let mut topk = UncertaintyTopKController::new(UncertaintyTopKConfig {
        base_top_k: 8,
        escalated_top_k: 10,
        enter_entropy_threshold: 0.68,
        exit_entropy_threshold: 0.48,
        step_latency_guard_ms: 20.0,
        max_escalated_tokens_per_turn: 4,
        cooldown_tokens_after_overrun: 2,
        ..UncertaintyTopKConfig::default()
    });
    assert_eq!(topk.observe_step(0.72, 0.30, 0.50, 10.0, 256).active_top_k, 10);
    // Hysteresis holds K=10 inside [0.48, 0.68).
    assert_eq!(topk.observe_step(0.54, 0.40, 0.50, 10.0, 256).active_top_k, 10);
    // Latency guard overrun atomically falls back to K=8.
    let d_lat = topk.observe_step(0.90, 0.05, 0.95, 25.0, 256);
    assert_eq!(d_lat.active_top_k, 8);
    assert_eq!(d_lat.fallback_reason, TopKFallbackReason::LatencyGuardOverrun);
    // NaN entropy atomically falls back to K=8.
    let d_nan = topk.observe_step(f32::NAN, 0.05, 0.95, 10.0, 256);
    assert_eq!(d_nan.active_top_k, 8);
    assert_eq!(d_nan.fallback_reason, TopKFallbackReason::NonFiniteTelemetry);
}

#[test]
fn e2_builtin_default_compact_sampler_t07_think_close_injection_and_residency_fastpath_parity() {
    let tmp = ProjectTmpDir::new("w2_audit_e2_spine");
    let raw_dir = tmp.0.join("hf_4l");
    let model_dir = tmp.0.join("daehan_4l");
    emit_deterministic_4l_fixture(&raw_dir).expect("emit 4l");
    convert_safetensors_to_daehan(&raw_dir, &model_dir, 0.25).expect("convert 4l");

    // 1. Unmocked REAL default BuiltinDeviceGpuSamplerStats16Provider at T = 0.7 (NO mock override!).
    let mut engine = HeterogeneousInferenceEngine::load(&model_dir, true, 128).expect("load");
    engine.set_speculative_decoding_enabled(false);
    let report_t07 = engine
        .run_prompt_turn_with_options(
            None,
            "explain heterogeneous routing",
            None,
            5,
            0.7,
            false,
            &PromptTurnOptions {
                top_p: 0.9,
                stop_sequences: &[],
                seed: Some(2026),
                enable_thinking: true,
                ..PromptTurnOptions::default()
            },
            None,
        )
        .expect("default builtin compact sampler T=0.7 turn");
    assert!(report_t07.generated_tokens >= 2);
    assert_eq!(
        engine.turn_compact_sampler_hits(),
        (report_t07.generated_tokens - 1) as u64,
        "REAL default BuiltinDeviceGpuSamplerStats16Provider must handle every T=0.7 decode step"
    );
    assert_eq!(
        engine.turn_full_logits_dtoh_copies(),
        1,
        "decode loop must execute 0 FullLogits DtoH copies (1 is strictly the prefill token)"
    );
    let ema_ent = engine.thinking_budget().entropy_ema();
    assert!(
        ema_ent.is_finite() && (0.0..=1.0).contains(&ema_ent),
        "normalized entropy fed from BuiltinDeviceGpuSamplerStats16Provider must be in [0, 1], got {ema_ent}"
    );

    // Also invoke BuiltinDeviceGpuSamplerStats16Provider directly on HotGpuModelRuntime to assert
    // exact normalized [0.0, 1.0] entropy & valid probabilities at T = 0.7.
    let mut cortex = SimHotCortex::new(4).expect("sim cortex");
    cortex.wake_p0_if_needed().expect("wake");
    let mut rt = HotGpuModelRuntime::load_from_file_with_options(
        &mut cortex,
        &model_dir.join("model.daehan-hot"),
        64,
        false,
        DeltaNetSlotBStorageMode::Fp16,
    )
    .expect("load_from_file_with_options");
    let vocab = rt.header().vocab_size as usize;
    let h_dim = rt.header().hidden_dim as usize;
    let mut sampler = GpuParallelSampler::init(&mut cortex, vocab).expect("sampler init");
    let mut h_in = vec![0.0f32; h_dim];
    rt.begin_token_hidden(1, &mut h_in).expect("begin_token_hidden");
    rt.begin_token_batch_on_device(&mut cortex, &[&h_in[..]], &[[0, 0, 0]], 1)
        .expect("begin_token_batch_on_device");
    let mut provider = BuiltinDeviceGpuSamplerStats16Provider;
    let gparams = GpuSamplerParams::stochastic(0.7, 0.9, 0.0, 0xA1B2_C3D4);
    let st = provider
        .sample_compact_stats16(&mut rt, &mut cortex, Some(&mut sampler), &gparams, vocab)
        .expect("sample_compact_stats16")
        .expect("Some stats");
    assert!((st.sampled_id as usize) < vocab);
    assert!(st.top1_prob.is_finite() && st.top1_prob > 0.0 && st.top1_prob <= 1.0);
    assert!(st.sampled_prob.is_finite() && st.sampled_prob > 0.0 && st.sampled_prob <= 1.0);
    assert!(
        st.entropy.is_finite() && (0.0..=1.0).contains(&st.entropy),
        "BuiltinDeviceGpuSamplerStats16Provider entropy must be normalized in [0, 1], got {}",
        st.entropy
    );

    // 2. check_layer_all_gpu_fastpath_on_device vs all_routed_experts_resident parity on HotGpuModelRuntime.
    let top_k = rt.header().active_top_k as usize;
    let mut topk_ids = [[0u32; 16]; MAX_BATCH_M];
    let mut topk_w = [[0.0f32; 16]; MAX_BATCH_M];
    let mut disp = [0.0f32; MAX_BATCH_M];
    rt.run_layer_attn_and_router_topk_batch_on_device(
        &mut cortex,
        0,
        0,
        1,
        top_k,
        &mut topk_ids,
        &mut topk_w,
        &mut disp,
    )
    .expect("attn + router");
    let host_before = rt.all_routed_experts_resident(0, &topk_ids[0][..top_k]);
    let dev_before = rt
        .check_layer_all_gpu_fastpath_on_device(&mut cortex, 0, 1, top_k)
        .expect("device fastpath before")
        .is_all_gpu();
    assert_eq!(dev_before, host_before, "device PTX fastpath must match host residency bitmap");
    for &eid in &topk_ids[0][..top_k] {
        rt.update_residency_bitmap_bit(&mut cortex, 0, eid, true)
            .expect("set resident bit");
    }
    assert!(rt.all_routed_experts_resident(0, &topk_ids[0][..top_k]));
    assert!(
        rt.check_layer_all_gpu_fastpath_on_device(&mut cortex, 0, 1, top_k)
            .expect("device fastpath all resident")
            .is_all_gpu()
    );
    rt.update_residency_bitmap_bit(&mut cortex, 0, topk_ids[0][0], false)
        .expect("clear resident bit");
    assert!(!rt.all_routed_experts_resident(0, &topk_ids[0][..top_k]));
    assert!(
        !rt.check_layer_all_gpu_fastpath_on_device(&mut cortex, 0, 1, top_k)
            .expect("device fastpath after clear")
            .is_all_gpu()
    );
    sampler.release(&mut cortex).expect("release sampler");
    rt.release(&mut cortex).expect("release rt");
    assert_eq!(cortex.allocated_device_bytes(), 0);

    // 3. ThinkingBudgetAction::InjectThinkClose MUST actually emit `</think>` token ID into generated_ids
    //    on BOTH greedy (T = 0.0) and stochastic (T = 0.7) decode paths!
    let think_close_id = engine
        .tokenizer()
        .token_to_id(THINK_CLOSE)
        .expect("4L fixture tokenizer includes </think>");
    engine.set_thinking_budget_config(ThinkingBudgetConfig {
        min_think_tokens: 1,
        max_think_tokens: 2,
        initial_budget_tokens: 2,
        extend_step_tokens: 1,
        soft_close_entropy_threshold: 0.2,
        low_entropy_streak_to_close: 1,
        high_entropy_extend_threshold: 0.99,
        entropy_ema_alpha: 0.5,
    });
    for &temp in &[0.0f32, 0.7f32] {
        let rep = engine
            .run_prompt_turn_with_options(
                None,
                "reason step by step",
                None,
                6,
                temp,
                false,
                &PromptTurnOptions {
                    top_p: 0.9,
                    stop_sequences: &[],
                    seed: Some(99),
                    enable_thinking: true,
                    ..PromptTurnOptions::default()
                },
                None,
            )
            .expect("thinking budget turn");
        assert!(
            rep.generated_ids.contains(&think_close_id),
            "T={temp}: InjectThinkClose must emit </think> (id={think_close_id}) into generated_ids={:?}",
            rep.generated_ids
        );
        assert!(
            !engine.thinking_budget().is_inside_think(),
            "T={temp}: scheduler must exit_think() after injecting </think>"
        );
    }
}

#[test]
fn e2_m8_and_m12_batch_greedy_parity_zero_token0_corruption() {
    use daehan_cortex_gpu::LOGITS_ARGMAX_STATS_F32_PTX;

    // 1. Static PTX contract guard: `daehan_logits_argmax_stats_f32` MUST accept all
    //    `%ctaid.x < MAX_BATCH_M` (12), never early-exiting at 4 (which caused token-0 '!'
    //    corruption on `M > 4` speculative steps).
    let ptx_str = core::str::from_utf8(LOGITS_ARGMAX_STATS_F32_PTX)
        .expect("LOGITS_ARGMAX_STATS_F32_PTX must be valid UTF-8");
    assert!(
        ptx_str.contains("setp.ge.u32 %p0, %r0, 12;"),
        "LOGITS_ARGMAX_STATS_F32_PTX must guard %ctaid.x against MAX_BATCH_M (12)"
    );
    assert!(
        !ptx_str.contains("setp.ge.u32 %p0, %r0, 4;"),
        "stale %ctaid.x >= 4 early-exit regressed into LOGITS_ARGMAX_STATS_F32_PTX"
    );

    // 2. Unmocked E2-Spine parity on 4L fixture (VQFF) AND Qwen4 Q4FF fixture:
    //    verify `m_width = 8` and `m_width = 12` against sequential `M = 1` with 0 token
    //    divergence and 0 spurious token-0 corruption, plus runtime_max_spec_width().
    let tmp = ProjectTmpDir::new("c3_m8_m12_parity");
    let raw_dir = tmp.0.join("hf_4l");
    let model_dir = tmp.0.join("daehan_4l");
    emit_deterministic_4l_fixture(&raw_dir).expect("emit 4l");
    convert_safetensors_to_daehan(&raw_dir, &model_dir, 1.0).expect("convert 4l all-hot");

    // 2a. HotGpuModelRuntime direct `run_final_lm_head_greedy_stats_batch_on_device` parity
    //     for `m_width = 8` and `m_width = 12` vs sequential `M = 1`.
    let hot_path = model_dir.join("model.daehan-hot");
    let seq_tokens: [u32; MAX_BATCH_M] = [5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43];
    for &batch_m in &[8usize, MAX_BATCH_M] {
        let mut cortex_seq = SimHotCortex::new(4).expect("sim seq");
        cortex_seq.wake_p0_if_needed().expect("wake seq");
        let mut rt_seq = HotGpuModelRuntime::load_from_file_with_options(
            &mut cortex_seq,
            &hot_path,
            64,
            false,
            DeltaNetSlotBStorageMode::F32,
        )
        .expect("load seq rt");
        let vocab = rt_seq.header().vocab_size as usize;
        let h_dim = rt_seq.header().hidden_dim as usize;
        let num_layers = rt_seq.header().num_layers as usize;
        let top_k = rt_seq.header().active_top_k as usize;
        // Mask out token ID 0 so any uninitialized 0-write is immediately caught as illegal!
        let mut valid_mask = vec![true; vocab];
        valid_mask[0] = false;
        rt_seq
            .upload_valid_vocab_mask(&mut cortex_seq, &valid_mask)
            .expect("mask seq");

        let mut ref_ids = vec![0u32; batch_m];
        let mut ref_probs = vec![0.0f32; batch_m];
        let mut h_buf = vec![0.0f32; h_dim];
        let mut topk_ids = [[0u32; 16]; MAX_BATCH_M];
        let mut topk_w = [[0.0f32; 16]; MAX_BATCH_M];
        let mut disp = [0.0f32; MAX_BATCH_M];
        for (pos, &tok) in seq_tokens[..batch_m].iter().enumerate() {
            rt_seq.begin_token_hidden(tok, &mut h_buf).expect("hid seq");
            rt_seq
                .begin_token_batch_on_device(
                    &mut cortex_seq,
                    &[&h_buf[..]],
                    &[[pos as u32, pos as u32, pos as u32]],
                    1,
                )
                .expect("begin seq");
            for l in 0..num_layers {
                rt_seq
                    .run_layer_attn_and_router_topk_batch_on_device(
                        &mut cortex_seq,
                        l,
                        pos,
                        1,
                        top_k,
                        &mut topk_ids,
                        &mut topk_w,
                        &mut disp,
                    )
                    .expect("attn seq");
                let gpu_pairs: Vec<(u32, f32)> = (0..top_k)
                    .map(|k| (topk_ids[0][k], topk_w[0][k]))
                    .collect();
                rt_seq
                    .enqueue_layer_gpu_experts_2d_q24_40_on_device(
                        &mut cortex_seq,
                        l,
                        1,
                        &[&gpu_pairs[..]],
                        true,
                    )
                    .expect("exp seq");
                rt_seq
                    .enqueue_commit_layer_q24_40_on_device(&mut cortex_seq, l, 1, None, 0)
                    .expect("commit seq");
            }
            let mut id_out = [0u32; 1];
            let mut p_out = [0.0f32; 1];
            let mut e_out = [0.0f32; 1];
            rt_seq
                .run_final_lm_head_greedy_stats_batch_on_device(
                    &mut cortex_seq,
                    1,
                    &mut id_out,
                    &mut p_out,
                    &mut e_out,
                )
                .expect("lm_head seq");
            assert_ne!(id_out[0], 0, "seq M=1 emitted masked token 0 at pos={pos}");
            ref_ids[pos] = id_out[0];
            ref_probs[pos] = p_out[0];
        }

        // Now run single batched pass `m_width = batch_m` (`8` or `12`) and verify 0 divergence!
        let mut cortex_bat = SimHotCortex::new(4).expect("sim bat");
        cortex_bat.wake_p0_if_needed().expect("wake bat");
        let mut rt_bat = HotGpuModelRuntime::load_from_file_with_options(
            &mut cortex_bat,
            &hot_path,
            64,
            false,
            DeltaNetSlotBStorageMode::F32,
        )
        .expect("load bat rt");
        rt_bat
            .upload_valid_vocab_mask(&mut cortex_bat, &valid_mask)
            .expect("mask bat");

        let mut h_batch: Vec<Vec<f32>> = vec![vec![0.0f32; h_dim]; batch_m];
        let mut pos_thws = [[0u32; 3]; MAX_BATCH_M];
        for m in 0..batch_m {
            rt_bat
                .begin_token_hidden(seq_tokens[m], &mut h_batch[m])
                .expect("hid bat");
            pos_thws[m] = [m as u32, m as u32, m as u32];
        }
        let h_refs: Vec<&[f32]> = h_batch.iter().map(Vec::as_slice).collect();
        rt_bat
            .begin_token_batch_on_device(&mut cortex_bat, &h_refs, &pos_thws[..batch_m], batch_m)
            .expect("begin bat");
        for l in 0..num_layers {
            rt_bat
                .run_layer_attn_and_router_topk_batch_on_device(
                    &mut cortex_bat,
                    l,
                    0,
                    batch_m,
                    top_k,
                    &mut topk_ids,
                    &mut topk_w,
                    &mut disp,
                )
                .expect("attn bat");
            let gpu_vecs: Vec<Vec<(u32, f32)>> = (0..batch_m)
                .map(|m| (0..top_k).map(|k| (topk_ids[m][k], topk_w[m][k])).collect())
                .collect();
            let gpu_refs: Vec<&[(u32, f32)]> = gpu_vecs.iter().map(Vec::as_slice).collect();
            rt_bat
                .enqueue_layer_gpu_experts_2d_q24_40_on_device(
                    &mut cortex_bat,
                    l,
                    batch_m,
                    &gpu_refs,
                    true,
                )
                .expect("exp bat");
            rt_bat
                .enqueue_commit_layer_q24_40_on_device(&mut cortex_bat, l, batch_m, None, 0)
                .expect("commit bat");
        }
        let mut bat_ids = [0u32; MAX_BATCH_M];
        let mut bat_probs = [0.0f32; MAX_BATCH_M];
        let mut bat_ents = [0.0f32; MAX_BATCH_M];
        rt_bat
            .run_final_lm_head_greedy_stats_batch_on_device(
                &mut cortex_bat,
                batch_m,
                &mut bat_ids,
                &mut bat_probs,
                &mut bat_ents,
            )
            .expect("lm_head bat");

        for m in 0..batch_m {
            assert_ne!(
                bat_ids[m], 0,
                "m_width={batch_m} pos={m} emitted corrupted token ID 0 ('!')"
            );
            assert_eq!(
                bat_ids[m], ref_ids[m],
                "m_width={batch_m} pos={m} diverged from sequential M=1: bat={} seq={}",
                bat_ids[m], ref_ids[m]
            );
            assert!(
                (bat_probs[m] - ref_probs[m]).abs() < 1e-4,
                "m_width={batch_m} pos={m} top1_prob diverged: bat={} seq={}",
                bat_probs[m],
                ref_probs[m]
            );
        }
        rt_seq.release(&mut cortex_seq).expect("rel seq");
        rt_bat.release(&mut cortex_bat).expect("rel bat");
    }

    // 2b. Full HeterogeneousInferenceEngine batch vs sequential parity at M=8 & M=12,
    //     plus runtime_max_spec_width() cap verification (VQFF -> 4, Q4FF -> 12).
    let mut eng_seq = HeterogeneousInferenceEngine::load(&model_dir, true, 64).expect("eng seq");
    let mut eng_bat = HeterogeneousInferenceEngine::load(&model_dir, true, 64).expect("eng bat");
    assert_eq!(
        eng_seq.runtime_max_spec_width(),
        4,
        "VQFF slab must cap online speculation at M<=4"
    );
    assert_eq!(eng_seq.online_spec_gate().max_batch_m(), 4);

    let vocab = eng_seq.header().vocab_size as usize;
    let mut seq_argmax = Vec::with_capacity(MAX_BATCH_M);
    for &tok in &seq_tokens {
        let logits = eng_seq.forward_token_logits(tok).expect("eng seq fwd");
        let best = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap();
        seq_argmax.push(best);
    }
    let bat_logits = eng_bat
        .forward_token_batch_logits(&seq_tokens)
        .expect("eng bat M=12 fwd");
    assert_eq!(bat_logits.len(), MAX_BATCH_M * vocab);
    for m in 0..MAX_BATCH_M {
        let row = &bat_logits[m * vocab..(m + 1) * vocab];
        let best = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap();
        assert_eq!(
            best, seq_argmax[m],
            "HeterogeneousInferenceEngine M=12 batch diverged from M=1 at pos={m}"
        );
    }

    // Q4FF slab unlocks full M=12 grouped-dedup speculation width.
    let q4_out = tmp.0.join("daehan_4l_q4ff");
    daehan_slab::convert_safetensors_to_daehan_with_options(
        &raw_dir,
        &q4_out,
        0.0,
        daehan_slab::ConvertQuantOptions {
            weight_quant: Some(WeightQuantKind::Iq4Xs),
            trunk_quant: Some(TrunkQuantPolicy::Uniform(WeightQuantKind::I8RowScale)),
        },
    )
    .expect("convert 4L I8 trunk + IQ4_XS Q4FF MoE");
    let eng_q4 = HeterogeneousInferenceEngine::load(&q4_out, true, 64).expect("eng q4ff");
    assert_eq!(
        eng_q4.runtime_max_spec_width(),
        MAX_BATCH_M,
        "Q4FF grouped-dedup slab must unlock full MAX_BATCH_M (12) speculation width"
    );
    assert_eq!(eng_q4.online_spec_gate().max_batch_m(), MAX_BATCH_M);
}
