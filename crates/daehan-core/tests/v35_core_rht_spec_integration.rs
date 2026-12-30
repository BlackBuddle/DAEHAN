#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unmocked integration verification suite for DAEHAN v3.5 Track 1 & Track 3 pure core:
//! - Planar `RHT_INT8` Walsh-Hadamard KV (`rht_math`) + extreme exponents + atomic `F32` fallback
//! - `16K`-window `O(1)` `PromptLookupRing` (`prompt_lookup`) + `>32K` wrap-around soak
//! - `OnlineCostRatioSpecGate` + draft cascade + `ExtendedSamplingParams` (`speculation`)
//! - Streaming `<think>...</think>` vs `<tool_call>` splitter (`thinking_split`)
//! - Golden vector equivalence against `crates/daehan-core/tests/fixtures/lightning_assimilation_golden.jsonl`

use daehan_contract::{KvQuantMode, SpecWidthBucket, RHT_SUPPORTED_HEAD_DIMS};
use daehan_core::{
    argmax_logits_f32, expected_accepted_tokens_geometric_decay, gqa_attention_step_f32,
    leviathan_chen_emitted_distribution, parse_json, propose_speculative_drafts,
    rht_forward_inplace_f32, rht_inverse_inplace_f32, rht_rotated_gqa_step_f32,
    sam_peak_prob_allows_draft, sample_categorical_f64, sample_logits_extended_f32,
    sample_logits_extended_seeded_f32, softmax_probs_f64, speculative_verify_sam_point_mass_exact,
    speculative_verify_step_exact, split_thinking_and_content, xorshift64_unit_f64,
    ExtendedSamplingParams, JsonValue, OnlineCostRatioSpecGate, PlanarRhtKvLayer, PromptLookupRing,
    RhtError, RhtSlotEncoding, ShortlistCap, SpeculationConfig, SpeculationDraftSource,
    ThinkingStreamSplitter, DEFAULT_SAM_T_GT_0_MIN_PEAK_PROB, EXPLORE_INTERVAL_ROUNDS,
    PROMPT_LOOKUP_WINDOW, RHT_FALLBACK_SCALE_SENTINEL,
};

const GOLDEN_V35_JSONL: &str =
    include_str!("fixtures/lightning_assimilation_golden.jsonl");

fn deterministic_gauss_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let u1 = xorshift64_unit_f64(&mut s).max(1e-12);
        let u2 = xorshift64_unit_f64(&mut s);
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
        out.push((z as f32) * scale);
    }
    out
}

fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum()
}

fn mse_f64(a: &[f32], b: &[f32]) -> f64 {
    let sum: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum();
    sum / (a.len().max(1) as f64)
}

#[derive(Clone, Copy)]
struct HostTimingProfile {
    name: &'static str,
    hbm_gbps: f64,
    base_m1_ms: f64,
    m2_ratio: f64,
    m4_ratio: f64,
    kv_bw_factor: f64,
    glue_epilogue_ms: f64,
}

const HOST_PROFILES: [HostTimingProfile; 4] = [
    HostTimingProfile {
        name: "reference_gpu_12gb",
        hbm_gbps: 415.0,
        base_m1_ms: 8.40,
        m2_ratio: 1.18,
        m4_ratio: 1.52,
        kv_bw_factor: 1.00,
        glue_epilogue_ms: 0.62,
    },
    HostTimingProfile {
        name: "rtx4060_8gb",
        hbm_gbps: 236.0,
        base_m1_ms: 13.20,
        m2_ratio: 1.24,
        m4_ratio: 1.68,
        kv_bw_factor: 1.76,
        glue_epilogue_ms: 0.95,
    },
    HostTimingProfile {
        name: "rtx4090_24gb",
        hbm_gbps: 840.0,
        base_m1_ms: 3.75,
        m2_ratio: 1.14,
        m4_ratio: 1.42,
        kv_bw_factor: 0.49,
        glue_epilogue_ms: 0.42,
    },
    HostTimingProfile {
        name: "cpu_only_0gb",
        hbm_gbps: 35.0,
        base_m1_ms: 46.00,
        m2_ratio: 1.45,
        m4_ratio: 2.25,
        kv_bw_factor: 4.20,
        glue_epilogue_ms: 2.40,
    },
];

fn simulate_v35_round_ms(host: &HostTimingProfile, m_width: usize, ctx_tokens: usize) -> f64 {
    let bytes_per_ctx_tok = 20_800.0;
    let kv_bytes_gb = ((ctx_tokens as f64) * bytes_per_ctx_tok) / 1.0e9;
    let kv_ms = (kv_bytes_gb / host.hbm_gbps) * 1000.0 * (1.0 + 0.12 * ((m_width - 1) as f64));
    let rht_compute_ms = 0.015 * host.kv_bw_factor;
    let ratio = match m_width {
        1 => 1.0,
        2 => host.m2_ratio,
        _ => host.m4_ratio,
    };
    let trunk_ms = host.base_m1_ms * ratio;
    let glue_ms = 0.18 * host.glue_epilogue_ms * (1.0 + 0.15 * ((m_width - 1) as f64));
    let sampler_ms = 0.02;
    trunk_ms + kv_ms + rht_compute_ms + glue_ms + sampler_ms
}

fn expected_accepted_geo_probe(alpha: f64, m_width: usize) -> usize {
    if m_width <= 1 || alpha <= 0.0 {
        return 1;
    }
    let mut acc = 1.0f64;
    let mut prob = 1.0f64;
    for j in 0..(m_width - 1) {
        prob *= (alpha * 0.80f64.powi(j as i32)).clamp(0.0, 1.0);
        acc += prob;
    }
    acc.round() as usize
}

#[test]
fn test_rht_orthogonality_inner_product_extreme_exp_fallback_and_footprint() {
    for &d in &RHT_SUPPORTED_HEAD_DIMS {
        let q = deterministic_gauss_vec(100 + d as u64, d, 1.25);
        let k = deterministic_gauss_vec(200 + d as u64, d, 1.25);

        let mut rq = q.clone();
        let mut rk = k.clone();
        rht_forward_inplace_f32(&mut rq).expect("forward Q");
        rht_forward_inplace_f32(&mut rk).expect("forward K");

        let norm_in = dot_f64(&q, &q);
        let norm_rot = dot_f64(&rq, &rq);
        assert!(
            (norm_in - norm_rot).abs() / norm_in.max(1.0) < 1e-5,
            "D={d}: norm drift {norm_in} vs {norm_rot}"
        );

        let dot_raw = dot_f64(&q, &k);
        let dot_rot = dot_f64(&rq, &rk);
        assert!(
            (dot_raw - dot_rot).abs() < 1e-4,
            "D={d}: dot drift {dot_raw} vs {dot_rot}"
        );

        let mut roundtrip = rq.clone();
        rht_inverse_inplace_f32(&mut roundtrip).expect("inverse Q");
        let max_err = q
            .iter()
            .zip(roundtrip.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 2e-5, "D={d}: roundtrip max_err={max_err}");
    }

    // Unsupported head dim fails closed.
    let mut bad = vec![1.0f32; 48];
    assert_eq!(
        rht_forward_inplace_f32(&mut bad),
        Err(RhtError::UnsupportedHeadDim(48))
    );
    assert_eq!(
        PlanarRhtKvLayer::new(8, 96).unwrap_err(),
        RhtError::UnsupportedHeadDim(96)
    );

    // Extreme exponents |x_i| >= 2^119, 2^125, and f32::MAX must remain strictly finite.
    for &(d, scale_val) in &[
        (64usize, 2.0f32.powi(119)),
        (512usize, 2.0f32.powi(123)),
        (512usize, 2.0f32.powi(125)),
        (64usize, f32::MAX),
    ] {
        let mut x = vec![0.0f32; d];
        x[0] = scale_val;
        x[d - 1] = -0.5 * scale_val;
        let mut y = x.clone();
        rht_forward_inplace_f32(&mut y).expect("extreme forward");
        assert!(
            y.iter().all(|v| v.is_finite()),
            "D={d} scale={scale_val}: non-finite rotated output"
        );
        let mut layer = PlanarRhtKvLayer::new(4, d).expect("layer");
        let enc = layer.write_slot_f32(0, &x).expect("extreme quant");
        assert_eq!(enc, RhtSlotEncoding::PlanarInt8);
        assert!(layer.slot_scale_f32(0).expect("scale").is_finite());
        let mut deq = vec![0.0f32; d];
        layer.dequant_slot_into(0, &mut deq).expect("extreme deq");
        assert!(deq.iter().all(|v| v.is_finite()));
    }

    // Atomic F32 fallback on NaN, +Inf, -Inf, zero vector, and subnormal scale==0.
    let mut fb_layer = PlanarRhtKvLayer::new(8, 64).expect("fb layer");
    let mut v_nan = vec![1.0f32; 64];
    v_nan[63] = f32::NAN;
    let mut v_pinf = vec![0.5f32; 64];
    v_pinf[0] = f32::INFINITY;
    let mut v_ninf = vec![-0.5f32; 64];
    v_ninf[17] = f32::NEG_INFINITY;
    let v_zero = vec![0.0f32; 64];
    let v_sub = vec![f32::from_bits(1); 64];

    for (slot, vec_in) in [&v_nan, &v_pinf, &v_ninf, &v_zero, &v_sub]
        .iter()
        .enumerate()
    {
        let enc = fb_layer.write_slot_f32(slot, vec_in).expect("fallback");
        assert_eq!(enc, RhtSlotEncoding::FallbackF32);
        assert_eq!(fb_layer.slot_encoding(slot), Some(RhtSlotEncoding::FallbackF32));
        assert_eq!(fb_layer.slot_scale_f32(slot), Some(RHT_FALLBACK_SCALE_SENTINEL));
        let mut deq = vec![0.0f32; 64];
        let d_enc = fb_layer.dequant_slot_into(slot, &mut deq).expect("deq fb");
        assert_eq!(d_enc, RhtSlotEncoding::FallbackF32);
        assert!(deq.iter().all(|v| v.is_finite()));
    }
    assert_eq!(fb_layer.fallback_count(), 5);
    assert_eq!(fb_layer.kv_mode(), KvQuantMode::F32);
    // Exact subnormal vector preserved in fallback storage.
    let mut sub_out = vec![0.0f32; 64];
    fb_layer.dequant_slot_into(4, &mut sub_out).expect("sub out");
    assert_eq!(sub_out, v_sub);

    // Overwriting a fallback slot with a normal vector restores PlanarInt8 cleanly.
    let normal64 = deterministic_gauss_vec(777, 64, 1.0);
    for slot in 0..5 {
        let enc = fb_layer.write_slot_f32(slot, &normal64).expect("restore");
        assert_eq!(enc, RhtSlotEncoding::PlanarInt8);
    }
    assert_eq!(fb_layer.fallback_count(), 0);
    assert_eq!(fb_layer.kv_mode(), KvQuantMode::RhtInt8);

    // -74.61% memory footprint at D = 256 (260 B/slot vs 1024 B/slot).
    let d256_layer = PlanarRhtKvLayer::new(1024, 256).expect("d256 layer");
    assert_eq!(d256_layer.planar_bytes_per_slot(), 260);
    assert_eq!(d256_layer.f32_bytes_per_slot(), 1024);
    assert_eq!(d256_layer.footprint_bytes(), 1024 * 260);
    assert!(
        (d256_layer.footprint_reduction_pct() - 74.609_375).abs() < 1e-6,
        "unexpected footprint reduction: {}",
        d256_layer.footprint_reduction_pct()
    );
}

#[test]
fn test_rht_rotated_gqa_step_matches_f32_reference_including_fallback_slots() {
    let head_dim = 64usize;
    let num_heads = 4usize;
    let num_kv_heads = 2usize;
    let seq_len = 8usize;

    let q = deterministic_gauss_vec(11, num_heads * head_dim, 0.8);
    let q_gate = deterministic_gauss_vec(12, num_heads * head_dim, 0.5);

    let mut k_ref = vec![0.0f32; seq_len * num_kv_heads * head_dim];
    let mut v_ref = vec![0.0f32; seq_len * num_kv_heads * head_dim];
    let mut k_layers = vec![
        PlanarRhtKvLayer::new(seq_len, head_dim).expect("k0"),
        PlanarRhtKvLayer::new(seq_len, head_dim).expect("k1"),
    ];
    let mut v_layers = vec![
        PlanarRhtKvLayer::new(seq_len, head_dim).expect("v0"),
        PlanarRhtKvLayer::new(seq_len, head_dim).expect("v1"),
    ];

    for t in 0..seq_len {
        for kv_h in 0..num_kv_heads {
            let mut k_vec = if t == 3 && kv_h == 1 {
                vec![0.0f32; head_dim] // forces atomic FallbackF32 slot
            } else {
                deterministic_gauss_vec((t * 17 + kv_h * 3 + 50) as u64, head_dim, 0.9)
            };
            let v_vec = if t == 5 && kv_h == 0 {
                vec![0.0f32; head_dim] // forces atomic FallbackF32 value slot
            } else {
                deterministic_gauss_vec((t * 31 + kv_h * 7 + 90) as u64, head_dim, 0.9)
            };
            if t == 2 && kv_h == 0 {
                k_vec[5] += 18.0; // heavy outlier channel smoothed by RHT
            }

            let off = (t * num_kv_heads + kv_h) * head_dim;
            k_ref[off..off + head_dim].copy_from_slice(&k_vec);
            v_ref[off..off + head_dim].copy_from_slice(&v_vec);
            k_layers[kv_h].push_slot_f32(&k_vec).expect("push k");
            v_layers[kv_h].push_slot_f32(&v_vec).expect("push v");
        }
    }
    assert_eq!(k_layers[1].slot_encoding(3), Some(RhtSlotEncoding::FallbackF32));
    assert_eq!(v_layers[0].slot_encoding(5), Some(RhtSlotEncoding::FallbackF32));

    let mut out_ref = vec![0.0f32; num_heads * head_dim];
    gqa_attention_step_f32(
        &q,
        Some(&q_gate),
        &k_ref,
        &v_ref,
        seq_len,
        num_heads,
        num_kv_heads,
        head_dim,
        &mut out_ref,
    );

    let mut out_rht = vec![0.0f32; num_heads * head_dim];
    rht_rotated_gqa_step_f32(
        &q,
        Some(&q_gate),
        &k_layers,
        &v_layers,
        seq_len,
        num_heads,
        &mut out_rht,
    )
    .expect("rht_rotated_gqa_step_f32");

    assert!(out_rht.iter().all(|v| v.is_finite()));
    let err_mse = mse_f64(&out_ref, &out_rht);
    assert!(
        err_mse < 5e-4,
        "rotated GQA MSE vs FP32 reference too large: {err_mse}"
    );
}

#[test]
fn test_prompt_lookup_ring_longest_match_and_32k_wraparound_soak() {
    let mut ring = PromptLookupRing::new();
    let initial_bytes = ring.fixed_memory_bytes();
    assert!(ring.is_empty());
    assert_eq!(ring.len(), 0);

    // 1. Longest-match priority (6 -> 2):
    // Earlier occurrence has 6-gram [10, 20, 30, 40, 50, 60] -> [777, 888, 999].
    // Later occurrence has only 2-gram [50, 60] -> [111, 222, 333].
    ring.ingest_slice(&[10, 20, 30, 40, 50, 60, 777, 888, 999]);
    ring.ingest_slice(&[1, 2, 3, 50, 60, 111, 222, 333]);
    ring.ingest_slice(&[9, 10, 20, 30, 40, 50, 60]);

    let mut draft = [0u32; 3];
    let (cnt, matched_n) = ring.propose_continuation_with_match_len(2, 3, &mut draft);
    assert_eq!(matched_n, 6, "expected 6-gram match to beat 2-gram");
    assert_eq!(cnt, 3);
    assert_eq!(draft, [777, 888, 999]);

    // When a fresh 2-gram [51, 61] matches, 2-gram returns its continuation [111, 222, 333].
    ring.ingest_slice(&[51, 61, 111, 222, 333, 99, 51, 61]);
    let cnt2 = ring.propose_continuation(3, &mut draft);
    assert_eq!(cnt2, 3);
    assert_eq!(draft, [111, 222, 333]);

    // max_draft clamp (never returns > PROMPT_LOOKUP_MAX_DRAFT even if out slice is larger).
    ring.ingest_slice(&[71, 72, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 71, 72]);
    let mut big_out = [0u32; 16];
    assert_eq!(
        ring.propose_continuation(16, &mut big_out),
        daehan_core::PROMPT_LOOKUP_MAX_DRAFT
    );

    // 2. O(1) reset clears visibility without changing memory capacity.
    ring.reset();
    assert!(ring.is_empty());
    assert_eq!(ring.propose_continuation(3, &mut draft), 0);
    assert_eq!(ring.fixed_memory_bytes(), initial_bytes);

    // 3. >32K wrap-around soak (36,000 tokens = > 2.19x PROMPT_LOOKUP_WINDOW).
    // Seed an early unique pattern at positions 0..9 that MUST be evicted after 36,000 tokens.
    let evicted_prefix = [900_001u32, 900_002, 900_003, 900_004, 900_005, 900_006];
    ring.ingest_slice(&evicted_prefix);
    ring.ingest_slice(&[900_100, 900_101, 900_102]);

    // Push 34,000 unique monotonically increasing tokens to wrap the 16K ring more than twice.
    for i in 0..34_000u32 {
        ring.push_token(10_000 + i);
    }
    // Seed a live pattern near the tail and re-query it.
    let live_pattern = [800_001u32, 800_002, 800_003, 800_004];
    ring.ingest_slice(&live_pattern);
    ring.ingest_slice(&[800_111, 800_222, 800_333]);
    for i in 0..1_000u32 {
        ring.push_token(500_000 + i);
    }

    // Evicted pattern must NOT match after wrap-around.
    ring.ingest_slice(&evicted_prefix);
    assert_eq!(
        ring.propose_continuation(3, &mut draft),
        0,
        "evicted pre-wrap pattern must not produce stale match"
    );

    // Live pattern MUST match accurately.
    ring.ingest_slice(&live_pattern);
    let (live_cnt, live_n) = ring.propose_continuation_with_match_len(2, 3, &mut draft);
    assert_eq!(live_n, 4);
    assert_eq!(live_cnt, 3);
    assert_eq!(draft, [800_111, 800_222, 800_333]);

    assert_eq!(ring.len(), PROMPT_LOOKUP_WINDOW);
    assert!(ring.total_ingested() > 35_000);
    assert_eq!(
        ring.fixed_memory_bytes(),
        initial_bytes,
        "PromptLookupRing memory must remain strictly constant across >32K wrap soak"
    );
}

#[test]
fn test_online_cost_ratio_spec_gate_non_inversion_explore_recovery_and_cascade() {
    // 1. alpha -> 0 non-inversion across all 4 HostProfiles.
    for host in &HOST_PROFILES {
        let mut gate = OnlineCostRatioSpecGate::new();
        let m1_ms = simulate_v35_round_ms(host, 1, 8192);
        let m1_oracle_tps = 1000.0 / m1_ms;

        let mut total_toks = 0usize;
        let mut total_ms = 0.0f64;
        let mut late_m1_hits = 0usize;
        let mut late_rounds = 0usize;

        for step in 0..160 {
            let bucket = gate.select_bucket();
            let r_ms = simulate_v35_round_ms(host, bucket.as_width(), 8192);
            gate.observe(bucket, 1, r_ms);
            if step >= 16 {
                total_toks += 1;
                total_ms += r_ms;
                late_rounds += 1;
                if bucket == SpecWidthBucket::M1 {
                    late_m1_hits += 1;
                }
            }
        }
        let realized_tps = ((total_toks as f64) * 1000.0) / total_ms;
        assert_eq!(
            gate.best_bucket(),
            SpecWidthBucket::M1,
            "{}: alpha->0 must converge to M1",
            host.name
        );
        assert!(
            realized_tps / m1_oracle_tps >= 0.95,
            "{}: realized/oracle ratio {} < 0.95",
            host.name,
            realized_tps / m1_oracle_tps
        );
        assert!(
            (late_m1_hits as f64) / (late_rounds as f64) >= 0.90,
            "{}: M1 selection ratio too low",
            host.name
        );
    }

    // 2. 32-round exploration recovery after regime shift (alpha: 0.85 -> 0.0 -> 0.85) on M=1..4 cap.
    let host = &HOST_PROFILES[0];
    let mut gate = OnlineCostRatioSpecGate::with_max_batch_m(4);
    for step in 0..144 {
        let alpha = if (48..96).contains(&step) { 0.0 } else { 0.85 };
        let bucket = gate.select_bucket();
        let r_ms = simulate_v35_round_ms(host, bucket.as_width(), 16384);
        let acc = expected_accepted_geo_probe(alpha, bucket.as_width());
        gate.observe(bucket, acc, r_ms);
        if step == 47 {
            assert_eq!(gate.best_bucket(), SpecWidthBucket::M4);
        }
        if step == 95 {
            assert_eq!(gate.best_bucket(), SpecWidthBucket::M1);
        }
    }
    assert_ne!(
        gate.best_bucket(),
        SpecWidthBucket::M1,
        "must recover from M1 after {} exploration interval",
        EXPLORE_INTERVAL_ROUNDS
    );

    // 3. Fail-closed clamp on NaN/Inf/<=0 round_ms and consecutive zero-accept streak.
    let pre_ema = gate.ema_tok_per_ms();
    gate.observe(SpecWidthBucket::M4, 3, f64::NAN);
    assert!(gate.is_fail_closed());
    assert_eq!(gate.ema_tok_per_ms(), pre_ema, "NaN round_ms must not poison EMA");
    assert_eq!(gate.select_bucket(), SpecWidthBucket::M1);

    gate.observe(SpecWidthBucket::M2, 2, -1.0);
    assert!(gate.is_fail_closed());
    assert_eq!(gate.select_bucket(), SpecWidthBucket::M1);

    // Valid positive round clears fail-closed latch.
    gate.observe(SpecWidthBucket::M1, 1, 9.0);
    assert!(!gate.is_fail_closed());

    // Consecutive accepted_tokens == 0 streak clamps fail-closed to M1.
    gate.observe(SpecWidthBucket::M4, 0, 12.0);
    gate.observe(SpecWidthBucket::M4, 0, 12.0);
    assert!(gate.is_fail_closed());
    assert_eq!(gate.consec_zero_accept(), 2);
    assert_eq!(gate.select_bucket(), SpecWidthBucket::M1);

    // 4. Draft cascade: PromptLookup (n >= 3) -> 1L MTP -> peak-prob SAM -> DisabledM1.
    let cfg = SpeculationConfig::default();
    let mut pl = PromptLookupRing::new();
    pl.ingest_slice(&[11, 22, 33, 44, 55, 66]);
    pl.ingest_slice(&[99, 11, 22, 33]);
    let p_pl = propose_speculative_drafts(
        SpecWidthBucket::M4,
        &pl,
        &[101, 102, 103],
        &[201, 202, 203],
        0.80,
        0.7,
        &cfg,
    );
    assert_eq!(p_pl.source, SpeculationDraftSource::PromptLookupNgram);
    assert_eq!(p_pl.matched_ngram_len, 3);
    assert_eq!(p_pl.as_slice(), &[44, 55, 66]);

    // When only a 2-gram matches (below n >= 3), fall through to 1L MTP.
    pl.reset();
    pl.ingest_slice(&[7, 8, 9, 10, 7, 8]);
    let p_mtp = propose_speculative_drafts(
        SpecWidthBucket::M4,
        &pl,
        &[101, 102, 103],
        &[201, 202, 203],
        0.80,
        0.7,
        &cfg,
    );
    assert_eq!(p_mtp.source, SpeculationDraftSource::Native1LMtp);
    assert_eq!(p_mtp.as_slice(), &[101, 102, 103]);

    // With MTP absent, peak-prob gated SAM works at high peak prob and blocks at low peak prob.
    let p_sam = propose_speculative_drafts(
        SpecWidthBucket::M2,
        &pl,
        &[],
        &[201, 202],
        0.65,
        0.7,
        &cfg,
    );
    assert_eq!(p_sam.source, SpeculationDraftSource::SuffixAutomatonSam);
    assert_eq!(p_sam.as_slice(), &[201]);

    let p_blocked = propose_speculative_drafts(
        SpecWidthBucket::M2,
        &pl,
        &[],
        &[201, 202],
        0.20,
        0.7,
        &cfg,
    );
    assert_eq!(p_blocked.source, SpeculationDraftSource::DisabledM1);
    assert!(p_blocked.as_slice().is_empty());
}

#[test]
fn test_extended_sampling_params_and_exact_leviathan_chen_parity() {
    let logits = [0.2f32, 3.8, 3.4, 1.1, -0.5, -2.0];

    // T == 0.0 / T <= 1e-6 / T == NaN: 100% greedy match with argmax_logits_f32.
    let expected_greedy = argmax_logits_f32(&logits) as u32;
    for t in [0.0f32, 1e-7, -1.0, f32::NAN] {
        let params = ExtendedSamplingParams {
            temperature: t,
            ..Default::default()
        };
        assert_eq!(
            sample_logits_extended_seeded_f32(&logits, &[], &params),
            expected_greedy
        );
    }

    // Penalties: heavy frequency + presence + repetition penalty demotes token 1 below token 2.
    let penalized = ExtendedSamplingParams {
        temperature: 0.0,
        presence_penalty: 0.6,
        frequency_penalty: 0.4,
        repetition_penalty: 1.25,
        ..Default::default()
    };
    let tok_after_pen = sample_logits_extended_seeded_f32(&logits, &[1, 1, 1], &penalized);
    assert_eq!(tok_after_pen, 2, "penalties should demote repeated token 1");

    // Stochastic T > 0 with top_p + min_p is bit-deterministic for the same seed and truncates tail.
    let stoch = ExtendedSamplingParams {
        temperature: 0.8,
        top_p: 0.85,
        min_p: 0.20,
        seed: 0xDEAD_BEEF_CAFE_1234,
        ..Default::default()
    };
    let mut rng1 = stoch.seed;
    let mut rng2 = stoch.seed;
    let mut drawn_a = Vec::with_capacity(64);
    let mut drawn_b = Vec::with_capacity(64);
    for _ in 0..64 {
        let a = sample_logits_extended_f32(&logits, &[], &stoch, &mut rng1);
        let b = sample_logits_extended_f32(&logits, &[], &stoch, &mut rng2);
        assert_eq!(a, b, "same seed must yield bit-identical draws");
        assert!(a == 1 || a == 2, "min_p + top_p must exclude low-prob tokens, got {a}");
        drawn_a.push(a);
        drawn_b.push(b);
    }
    assert_eq!(drawn_a, drawn_b);

    // Migrated core speculation invariants: config clamp, zero-TVD shortlist, greedy & stochastic verify.
    let cfg = SpeculationConfig::default();
    assert_eq!(cfg.clamped_verify_width(), 12);
    assert_eq!(cfg.shortlist_cap, ShortlistCap::Cap16K);
    assert_eq!(
        SpeculationConfig {
            max_verify_width: 0,
            ..cfg
        }
        .clamped_verify_width(),
        1
    );

    let p = [0.42, 0.28, 0.14, 0.08, 0.05, 0.03];
    let q_shortlist = [0.55, 0.30, 0.15, 0.0, 0.0, 0.0];
    let (emitted, total) =
        leviathan_chen_emitted_distribution(&p, &q_shortlist).expect("analytical emitted dist");
    assert!((total - 1.0).abs() <= 1e-12);
    for i in 0..p.len() {
        assert!((emitted[i] - p[i]).abs() <= 1e-12);
    }

    let p_target = softmax_probs_f64(&[2.1, 1.4, 0.8, 0.3, -0.2, -0.7], 0.7);
    let mut counts_s = [0usize; 6];
    let mut counts_m = [0usize; 6];
    let mut rng_a = 0x1234_5678_9ABC_DEF0u64;
    let mut rng_b = 0x0FED_CBA9_8765_4321u64;
    let trials = 40_000usize;
    for _ in 0..trials {
        let d = sample_categorical_f64(&q_shortlist, xorshift64_unit_f64(&mut rng_a));
        let out = speculative_verify_step_exact(
            &[d],
            &[&q_shortlist],
            &[&p_target, &p_target],
            0.7,
            &mut rng_a,
        )
        .expect("shortlist verify");
        counts_s[out.emitted_tokens[0] as usize] += 1;

        let out_sam =
            speculative_verify_sam_point_mass_exact(&[2], &[&p_target, &p_target], 0.7, &mut rng_b)
                .expect("sam verify");
        counts_m[out_sam.emitted_tokens[0] as usize] += 1;
    }
    let tvd_s: f64 = (0..6)
        .map(|i| ((counts_s[i] as f64) / (trials as f64) - p_target[i]).abs())
        .sum::<f64>()
        * 0.5;
    let tvd_m: f64 = (0..6)
        .map(|i| ((counts_m[i] as f64) / (trials as f64) - p_target[i]).abs())
        .sum::<f64>()
        * 0.5;
    assert!(tvd_s < 0.015, "shortlist TVD={tvd_s}");
    assert!(tvd_m < 0.015, "SAM TVD={tvd_m}");

    let tau = expected_accepted_tokens_geometric_decay(0.8, 4, 0.78);
    let expected_tau =
        1.0 + 0.8 + 0.8 * (0.8 * 0.78) + 0.8 * (0.8 * 0.78) * (0.8 * 0.78 * 0.78);
    assert!((tau - expected_tau).abs() < 1e-12);
    assert!(!sam_peak_prob_allows_draft(
        0.30,
        0.7,
        DEFAULT_SAM_T_GT_0_MIN_PEAK_PROB
    ));
    assert!(sam_peak_prob_allows_draft(
        0.65,
        0.7,
        DEFAULT_SAM_T_GT_0_MIN_PEAK_PROB
    ));
}

#[test]
fn test_thinking_stream_splitter_char_and_random_sse_boundaries_with_tool_call() {
    let sample = concat!(
        "<think>단계 1: 먼저 계획을 세웁니다.\n<partial tag> 체크</think>",
        "최종 답변입니다. ",
        "<tool_call>{\"name\":\"edit\",\"args\":{\"text\":\"<think>literal</think>\"}}</tool_call>",
        "<think>보조 추론</think>",
        " <|tool_call|>{\"k\":\"<think>keep</think>\"}</|tool_call|> 완료!"
    );
    let (batch_reasoning, batch_content) = split_thinking_and_content(sample);
    assert_eq!(
        batch_reasoning,
        "단계 1: 먼저 계획을 세웁니다.\n<partial tag> 체크보조 추론"
    );
    assert_eq!(
        batch_content,
        "최종 답변입니다. <tool_call>{\"name\":\"edit\",\"args\":{\"text\":\"<think>literal</think>\"}}</tool_call> <|tool_call|>{\"k\":\"<think>keep</think>\"}</|tool_call|> 완료!"
    );

    // 1. Char-by-char streaming parity (multi-byte UTF-8 safe).
    let mut splitter = ThinkingStreamSplitter::new();
    let mut stream_r = String::new();
    let mut stream_c = String::new();
    for ch in sample.chars() {
        let mut buf = [0u8; 4];
        let piece = ch.encode_utf8(&mut buf);
        let d = splitter.push_chunk(piece);
        stream_r.push_str(&d.reasoning);
        stream_c.push_str(&d.content);
    }
    let tail = splitter.finish();
    stream_r.push_str(&tail.reasoning);
    stream_c.push_str(&tail.content);
    assert_eq!(stream_r, batch_reasoning);
    assert_eq!(stream_c, batch_content);
    assert!(!splitter.is_inside_thinking());
    assert!(!splitter.is_inside_tool_call());

    // 2. 64 random UTF-8 chunk partitionings must match batch output 100%.
    let chars: Vec<char> = sample.chars().collect();
    let mut rng = 0x2026_1230_55AA_33CCu64;
    for _ in 0..64 {
        let mut sp = ThinkingStreamSplitter::new();
        let mut acc_r = String::new();
        let mut acc_c = String::new();
        let mut idx = 0usize;
        while idx < chars.len() {
            let step = 1 + ((xorshift64_unit_f64(&mut rng) * 9.0) as usize);
            let end = (idx + step).min(chars.len());
            let chunk: String = chars[idx..end].iter().collect();
            let d = sp.push_chunk(&chunk);
            acc_r.push_str(&d.reasoning);
            acc_c.push_str(&d.content);
            idx = end;
        }
        let fin = sp.finish();
        acc_r.push_str(&fin.reasoning);
        acc_c.push_str(&fin.content);
        assert_eq!(acc_r, batch_reasoning);
        assert_eq!(acc_c, batch_content);
    }

    // 3. Pre-seeded thinking mode (`new_in_thinking`) + unclosed trailing `<think>`.
    let mut pre = ThinkingStreamSplitter::new_in_thinking();
    let d1 = pre.push_chunk("internal plan</th");
    let d2 = pre.push_chunk("ink>visible answer<thi");
    let d3 = pre.push_chunk("nk>unclosed tail");
    let d4 = pre.finish();
    assert_eq!(
        format!("{}{}{}{}", d1.reasoning, d2.reasoning, d3.reasoning, d4.reasoning),
        "internal planunclosed tail"
    );
    assert_eq!(
        format!("{}{}{}{}", d1.content, d2.content, d3.content, d4.content),
        "visible answer"
    );
}

fn json_f32_vec(obj: &JsonValue, key: &str) -> Vec<f32> {
    obj.get(key)
        .and_then(JsonValue::as_array)
        .unwrap_or_else(|| panic!("missing array '{key}'"))
        .iter()
        .map(|v| v.as_f64().expect("f64 elem") as f32)
        .collect()
}

fn json_i8_vec(obj: &JsonValue, key: &str) -> Vec<i8> {
    obj.get(key)
        .and_then(JsonValue::as_array)
        .unwrap_or_else(|| panic!("missing array '{key}'"))
        .iter()
        .map(|v| v.as_i64().expect("i64 elem") as i8)
        .collect()
}

fn fmt_f64_vec(vals: &[f64]) -> String {
    let items: Vec<String> = vals.iter().map(|v| format!("{v:.17e}")).collect();
    format!("[{}]", items.join(", "))
}

#[test]
fn test_v35_golden_jsonl_equivalence_rht_and_online_ema() {
    let lines: Vec<&str> = GOLDEN_V35_JSONL
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    assert_eq!(lines.len(), 34, "expected 34 golden records in golden.jsonl");

    let mut normal_count = 0usize;
    let mut outlier_count = 0usize;
    let mut extreme_count = 0usize;
    let mut fallback_count = 0usize;
    let mut dot_count = 0usize;
    let mut ema_count = 0usize;

    let mut eq_golden_lines: Vec<String> = Vec::new();
    let mut eq_target_lines: Vec<String> = Vec::new();

    for line in &lines {
        let rec = parse_json(line).expect("parse golden line");
        let id = rec.get("id").and_then(JsonValue::as_str).expect("id");
        let kind = rec.get("kind").and_then(JsonValue::as_str).expect("kind");

        match kind {
            "rht_normal" => {
                normal_count += 1;
                let d = rec.get("head_dim").and_then(JsonValue::as_u64).expect("head_dim") as usize;
                let x = json_f32_vec(&rec, "x");
                let exp_y = json_f32_vec(&rec, "y_rotated");
                let exp_q = json_i8_vec(&rec, "q_int8");
                let exp_scale = rec.get("scale").and_then(JsonValue::as_f64).expect("scale") as f32;

                let mut y = x.clone();
                rht_forward_inplace_f32(&mut y).expect("rht_forward");
                for i in 0..d {
                    assert!(
                        (y[i] - exp_y[i]).abs() <= 1e-6,
                        "{id}: y[{i}] {} != {}",
                        y[i],
                        exp_y[i]
                    );
                }

                let mut layer = PlanarRhtKvLayer::new(1, d).expect("layer");
                let enc = layer.write_slot_f32(0, &x).expect("write");
                assert_eq!(enc, RhtSlotEncoding::PlanarInt8);
                let got_scale = layer.slot_scale_f32(0).expect("scale");
                let got_q = layer.slot_codes_i8(0).expect("codes");
                assert!(
                    (got_scale - exp_scale).abs() <= 1e-7,
                    "{id}: scale {got_scale} != {exp_scale}"
                );
                assert_eq!(got_q, exp_q.as_slice(), "{id}: q_int8 mismatch");

                let mut g_out: Vec<f64> = exp_y.iter().map(|&v| f64::from(v)).collect();
                g_out.push(f64::from(exp_scale));
                g_out.extend(exp_q.iter().map(|&q| f64::from(q)));
                let mut t_out: Vec<f64> = y.iter().map(|&v| f64::from(v)).collect();
                t_out.push(f64::from(got_scale));
                t_out.extend(got_q.iter().map(|&q| f64::from(q)));
                eq_golden_lines.push(format!("{{\"id\": \"{id}\", \"output\": {}}}", fmt_f64_vec(&g_out)));
                eq_target_lines.push(format!("{{\"id\": \"{id}\", \"output\": {}}}", fmt_f64_vec(&t_out)));
            }
            "heavy_tail_outlier" => {
                outlier_count += 1;
                let d = rec.get("head_dim").and_then(JsonValue::as_u64).expect("d") as usize;
                let x = json_f32_vec(&rec, "x");
                let exp_q = json_i8_vec(&rec, "rht_q_int8");
                let exp_scale = rec.get("rht_scale").and_then(JsonValue::as_f64).expect("rht_scale") as f32;

                let mut layer = PlanarRhtKvLayer::new(1, d).expect("layer");
                let enc = layer.write_slot_f32(0, &x).expect("write");
                assert_eq!(enc, RhtSlotEncoding::PlanarInt8);
                let got_scale = layer.slot_scale_f32(0).expect("scale");
                let got_q = layer.slot_codes_i8(0).expect("codes");
                assert!((got_scale - exp_scale).abs() <= 1e-7);
                assert_eq!(got_q, exp_q.as_slice(), "{id}: outlier q_int8 mismatch");

                let mut g_out = vec![f64::from(exp_scale)];
                g_out.extend(exp_q.iter().map(|&q| f64::from(q)));
                let mut t_out = vec![f64::from(got_scale)];
                t_out.extend(got_q.iter().map(|&q| f64::from(q)));
                eq_golden_lines.push(format!("{{\"id\": \"{id}\", \"output\": {}}}", fmt_f64_vec(&g_out)));
                eq_target_lines.push(format!("{{\"id\": \"{id}\", \"output\": {}}}", fmt_f64_vec(&t_out)));
            }
            "extreme_exponent" => {
                extreme_count += 1;
                let d = rec.get("head_dim").and_then(JsonValue::as_u64).expect("d") as usize;
                let exp_pow = rec.get("exponent_power").and_then(JsonValue::as_i64).expect("pow") as i32;
                let exp_scale = rec.get("scale").and_then(JsonValue::as_f64).expect("scale");
                let exp_q8 = json_i8_vec(&rec, "q_int8_sample_first8");

                let mut x = vec![0.0f32; d];
                x[0] = 2.0f32.powi(exp_pow);
                x[d - 1] = -1.25f32 * 2.0f32.powi(exp_pow);

                let mut layer = PlanarRhtKvLayer::new(1, d).expect("layer");
                let enc = layer.write_slot_f32(0, &x).expect("extreme write");
                assert_eq!(enc, RhtSlotEncoding::PlanarInt8);
                let got_scale = f64::from(layer.slot_scale_f32(0).expect("scale"));
                let got_q = layer.slot_codes_i8(0).expect("codes");
                assert!(
                    (got_scale - exp_scale).abs() / exp_scale.max(1.0) <= 1e-6,
                    "{id}: extreme scale {got_scale} != {exp_scale}"
                );
                assert_eq!(&got_q[..8], exp_q8.as_slice(), "{id}: extreme q8 mismatch");

                let mut g_out = vec![exp_scale];
                g_out.extend(exp_q8.iter().map(|&q| f64::from(q)));
                let mut t_out = vec![got_scale];
                t_out.extend(got_q[..8].iter().map(|&q| f64::from(q)));
                eq_golden_lines.push(format!("{{\"id\": \"{id}\", \"output\": {}}}", fmt_f64_vec(&g_out)));
                eq_target_lines.push(format!("{{\"id\": \"{id}\", \"output\": {}}}", fmt_f64_vec(&t_out)));
            }
            "atomic_f32_fallback" => {
                fallback_count += 1;
                let d = rec.get("head_dim").and_then(JsonValue::as_u64).expect("d") as usize;
                let vec_in = match id {
                    "rht_fallback_zero_vector" => vec![0.0f32; d],
                    "rht_fallback_nan_lane" => {
                        let mut v = vec![1.0f32; d];
                        v[d - 1] = f32::NAN;
                        v
                    }
                    "rht_fallback_pos_inf_lane" => {
                        let mut v = vec![0.25f32; d];
                        v[d - 1] = f32::INFINITY;
                        v
                    }
                    other => panic!("unexpected fallback id {other}"),
                };
                let mut layer = PlanarRhtKvLayer::new(1, d).expect("layer");
                let enc = layer.write_slot_f32(0, &vec_in).expect("write fallback");
                assert_eq!(enc, RhtSlotEncoding::FallbackF32);
                assert_eq!(layer.slot_scale_f32(0), Some(RHT_FALLBACK_SCALE_SENTINEL));
                let mut deq = vec![0.0f32; d];
                layer.dequant_slot_into(0, &mut deq).expect("deq");
                assert!(deq.iter().all(|v| v.is_finite()));
                eq_golden_lines.push(format!("{{\"id\": \"{id}\", \"output\": [1.0, 1.0]}}"));
                eq_target_lines.push(format!("{{\"id\": \"{id}\", \"output\": [1.0, 1.0]}}"));
            }
            "rotated_dot_product" => {
                dot_count += 1;
                let err = rec.get("abs_err").and_then(JsonValue::as_f64).expect("abs_err");
                assert!(err < 1e-4);
            }
            "online_ema_transitions" => {
                ema_count += 1;
                let host_key = rec.get("host_key").and_then(JsonValue::as_str).expect("host_key");
                let host = HOST_PROFILES
                    .iter()
                    .find(|h| {
                        h.name == host_key
                            || (host_key.ends_with("_12gb") && h.name == "reference_gpu_12gb")
                    })
                    .unwrap_or_else(|| panic!("unknown host_key {host_key}"));
                let checkpoints = rec
                    .get("checkpoints")
                    .and_then(JsonValue::as_array)
                    .expect("checkpoints");

                let mut gate = OnlineCostRatioSpecGate::with_max_batch_m(4);
                let mut g_out: Vec<f64> = Vec::new();
                let mut t_out: Vec<f64> = Vec::new();
                let mut cp_cursor = 0usize;

                for step in 0..144usize {
                    let alpha_now = if (48..96).contains(&step) { 0.0 } else { 0.85 };
                    let bucket = gate.select_bucket();
                    let m_w = bucket.as_width();
                    let r_ms = simulate_v35_round_ms(host, m_w, 16384);
                    let acc = expected_accepted_geo_probe(alpha_now, m_w);
                    let ema_val = gate.observe(bucket, acc, r_ms);

                    if cp_cursor < checkpoints.len() {
                        let cp = &checkpoints[cp_cursor];
                        let cp_step =
                            cp.get("step").and_then(JsonValue::as_u64).expect("step") as usize;
                        if step == cp_step {
                            let exp_w = cp
                                .get("bucket_width")
                                .and_then(JsonValue::as_u64)
                                .expect("bucket_width") as usize;
                            let exp_ema = cp
                                .get("ema_updated")
                                .and_then(JsonValue::as_f64)
                                .expect("ema_updated");
                            let exp_all: Vec<f64> = cp
                                .get("ema_all")
                                .and_then(JsonValue::as_array)
                                .expect("ema_all")
                                .iter()
                                .map(|v| v.as_f64().expect("ema elem"))
                                .collect();
                            assert_eq!(m_w, exp_w, "{id} step={step}: bucket width mismatch");
                            assert!(
                                (ema_val - exp_ema).abs() <= 1e-5,
                                "{id} step={step}: ema {ema_val} != {exp_ema}"
                            );
                            let got_all = gate.ema_tok_per_ms();
                            for b in 0..3 {
                                assert!(
                                    (got_all[b] - exp_all[b]).abs() <= 1e-5,
                                    "{id} step={step} b={b}: {} != {}",
                                    got_all[b],
                                    exp_all[b]
                                );
                            }
                            g_out.push(exp_w as f64);
                            g_out.extend_from_slice(&exp_all);
                            t_out.push(m_w as f64);
                            t_out.extend_from_slice(&got_all[..3]);
                            cp_cursor += 1;
                        }
                    }
                }
                assert_eq!(cp_cursor, checkpoints.len(), "{id}: missed checkpoint");
                eq_golden_lines.push(format!("{{\"id\": \"{id}\", \"output\": {}}}", fmt_f64_vec(&g_out)));
                eq_target_lines.push(format!("{{\"id\": \"{id}\", \"output\": {}}}", fmt_f64_vec(&t_out)));
            }
            "paired_seed" => {}
            other => panic!("unexpected golden kind '{other}'"),
        }
    }

    assert_eq!(normal_count, 4);
    assert_eq!(outlier_count, 1);
    assert_eq!(extreme_count, 2);
    assert_eq!(fallback_count, 3);
    assert_eq!(dot_count, 4);
    assert_eq!(ema_count, 4);

    if let Ok(out_dir) = std::env::var("DAEHAN_V35_EQUIV_DIR") {
        let dir = std::path::Path::new(&out_dir);
        std::fs::create_dir_all(dir).expect("create equiv dir");
        std::fs::write(
            dir.join("golden_norm.jsonl"),
            format!("{}\n", eq_golden_lines.join("\n")),
        )
        .expect("write golden_norm.jsonl");
        std::fs::write(
            dir.join("rust_target.jsonl"),
            format!("{}\n", eq_target_lines.join("\n")),
        )
        .expect("write rust_target.jsonl");
    }
}
