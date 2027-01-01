#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Black-box acceptance suite for DAEHAN v4.0 R4 (Clean-Room CPU N-gram / Prompt-Lookup):
//! - `PromptLookupRing::propose_with_confidence` calibrated proposals on repetitive contexts
//! - `compose_spec_gate_with_prompt_lookup` & `query_lookup_drafts_decoupled_with_gates`:
//!   auxiliary/fallback behavior when primary drafter yields `0` tokens or `sam_allowed == false`,
//!   governed by `ConfidenceSpecGate` (`spec_gate_pick_p` / `spec_gate_deeper_p`) and
//!   `SpeculativeMissGate` (`< 0.78 => M <= 2`, `< 0.60 => M = 1`)
//! - `T > 0` exact verification parity (`speculative_verify_sam_point_mass_exact`, `q = 1.0` PointMass)
//! - End-to-end `HeterogeneousInferenceEngine` `T > 0` decoupled lookup decode smoke

use std::fs;
use std::path::PathBuf;

use daehan_core::{
    compose_spec_gate_with_prompt_lookup, speculative_verify_sam_point_mass_exact,
    CausalSuffixAutomatonDrafter, CompositeDraftKind, ConfidenceSpecGate, PromptLookupRing,
    SpeculativeMissGate,
};
use daehan_slab::{convert_safetensors_to_daehan, emit_deterministic_4l_fixture};
use daehand::{query_lookup_drafts_decoupled_with_gates, HeterogeneousInferenceEngine};

#[test]
fn r4_prompt_lookup_propose_with_confidence_on_repetitive_context() {
    let mut ring = PromptLookupRing::new();
    // Repeated pattern: [10, 20, 30, 40, 50, 60] twice, followed by [10, 20, 30]
    let seq = [
        10, 20, 30, 40, 50, 60, 99, 10, 20, 30, 40, 50, 60, 88, 10, 20, 30,
    ];
    ring.ingest_slice(&seq);

    let prop = ring.propose_with_confidence(2, 3);
    assert_eq!(prop.as_slice(), &[40, 50, 60]);
    assert!(prop.matched_ngram_len >= 3);
    assert_eq!(prop.probs_slice().len(), prop.len);
    for &p in prop.probs_slice() {
        assert!(p.is_finite() && p > 0.0 && p <= 0.99);
    }
    // Monotonically non-increasing decay when secondary confirmation doesn't invert
    assert!(prop.probs[0] >= prop.probs[2]);

    // Non-matching tail yields 0 proposals
    ring.push_token(777);
    ring.push_token(778);
    let empty_prop = ring.propose_with_confidence(2, 6);
    assert_eq!(empty_prop.len, 0);
}

#[test]
fn r4_compose_spec_gate_with_prompt_lookup_fallback_and_miss_gate() {
    let seq = [
        11, 22, 33, 44, 55, 66, 77, 11, 22, 33, 44, 55, 66, 77, 11, 22, 33,
    ];
    let mut ring = PromptLookupRing::new();
    ring.ingest_slice(&seq);
    let mut sam = CausalSuffixAutomatonDrafter::new();
    for &t in &seq {
        sam.insert_token(t);
    }

    let mut conf_gate = ConfidenceSpecGate::new();
    // Seed favorable forward observations so ConfidenceSpecGate allows deep speculation
    for _ in 0..8 {
        conf_gate.observe_forward(&[0.90, 0.85, 0.80, 0.75], 4, 5, 1.0);
    }
    let healthy_miss = SpeculativeMissGate::with_initial_and_alpha(0.95, 1.0);

    // 1. Primary yields 0 tokens -> falls back to PromptLookupRing
    let fb = compose_spec_gate_with_prompt_lookup(
        6,
        &healthy_miss,
        &conf_gate,
        &ring,
        2,
        CompositeDraftKind::DisabledM1,
        &[],
        &[],
    );
    assert_eq!(fb.source, CompositeDraftKind::PromptLookupNgram);
    assert!(fb.len >= 1 && fb.matched_ngram_len >= 3);
    assert_eq!(fb.as_slice()[0], 44);
    assert!(fb.scheduled_m >= 2 && fb.scheduled_m <= fb.effective_max_m);

    // 2. Decoupled query with sam_allowed == false -> PromptLookupRing still proposes drafts!
    let decoupled_fb = query_lookup_drafts_decoupled_with_gates(
        &sam,
        &ring,
        &healthy_miss,
        &conf_gate,
        true,
        false, // sam_allowed == false (e.g. T > 0 low top1 prob)
        true,  // prompt_lookup_allowed == true
        6,
        6,
        0.95,
    );
    assert_eq!(decoupled_fb.source, CompositeDraftKind::PromptLookupNgram);
    assert!(decoupled_fb.len >= 1);
    assert_eq!(decoupled_fb.as_slice()[0], 44);

    // 3. When sam_allowed == true and SAM matches, primary SAM takes priority
    let decoupled_sam = query_lookup_drafts_decoupled_with_gates(
        &sam,
        &ring,
        &healthy_miss,
        &conf_gate,
        true,
        true,
        true,
        6,
        6,
        0.95,
    );
    assert_eq!(decoupled_sam.source, CompositeDraftKind::SuffixAutomatonSam);
    assert!(decoupled_sam.len >= 1);

    // 4. SpeculativeMissGate bounds: < 0.78 caps M <= 2; < 0.60 forces M = 1 (len = 0)
    let mid_miss = SpeculativeMissGate::with_initial_and_alpha(0.70, 1.0);
    let mid_prop = query_lookup_drafts_decoupled_with_gates(
        &sam,
        &ring,
        &mid_miss,
        &conf_gate,
        true,
        false,
        true,
        8,
        8,
        0.70,
    );
    assert!(mid_prop.effective_max_m <= 2);
    assert!(mid_prop.scheduled_m <= 2);
    assert!(mid_prop.len <= 1);

    let low_miss = SpeculativeMissGate::with_initial_and_alpha(0.50, 1.0);
    let low_prop = query_lookup_drafts_decoupled_with_gates(
        &sam,
        &ring,
        &low_miss,
        &conf_gate,
        true,
        false,
        true,
        8,
        8,
        0.50,
    );
    assert_eq!(low_prop.effective_max_m, 1);
    assert_eq!(low_prop.scheduled_m, 1);
    assert_eq!(low_prop.len, 0);

    // Verify ConfidenceSpecGate deeper helper returns a clean bool without panicking
    let _deeper = conf_gate.spec_gate_deeper_p(&[0.9, 0.85, 0.8], 0.82, 5);
    assert!(!conf_gate.spec_gate_deeper_p(&[0.9, 0.85, 0.8], 0.82, 4));
}

#[test]
fn r4_t_gt_0_point_mass_exact_verification_preserves_target_distribution() {
    let mut ring = PromptLookupRing::new();
    ring.ingest_slice(&[1, 2, 3, 0, 1, 2, 3]);
    let prop = ring.propose_with_confidence(2, 1);
    assert_eq!(prop.as_slice(), &[0]);

    // Target distribution over 4 tokens at step 0 and bonus step 1
    let p0 = [0.40f64, 0.30, 0.20, 0.10];
    let p1 = [0.25f64, 0.25, 0.25, 0.25];
    let mut counts = [0u64; 4];
    let trials = 40_000u64;
    let mut rng = 0x1234_5678_9ABC_DEF0u64;

    for _ in 0..trials {
        let outcome =
            speculative_verify_sam_point_mass_exact(prop.as_slice(), &[&p0, &p1], 0.8, &mut rng)
                .expect("point-mass exact verify");
        let first_emitted = outcome.emitted_tokens[0] as usize;
        counts[first_emitted] += 1;
    }

    for (tok, &expected_p) in p0.iter().enumerate() {
        let emp_p = (counts[tok] as f64) / (trials as f64);
        assert!(
            (emp_p - expected_p).abs() < 0.015,
            "tok={tok}: empirical {emp_p:.4} diverged from target {expected_p:.4} (PointMass must preserve exact distribution)"
        );
    }
}

#[test]
fn r4_engine_t_gt_0_decoupled_lookup_decode_smoke() {
    let tmp = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/test_tmp")
        .join(format!("v4_r4_eng_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let fix = tmp.join("fix");
    let mod_dir = tmp.join("mod");
    emit_deterministic_4l_fixture(&fix).unwrap();
    convert_safetensors_to_daehan(&fix, &mod_dir, 0.5).unwrap();

    let mut eng = HeterogeneousInferenceEngine::load(&mod_dir, true, 256).unwrap();
    eng.set_speculative_decoding_enabled(true);
    let turn = eng
        .run_prompt_turn(
            None,
            "repeat repeat repeat repeat repeat repeat",
            8,
            0.7,
            false,
        )
        .expect("T=0.7 decoupled lookup turn");
    assert!(turn.generated_tokens >= 1);
    assert!(eng.prompt_lookup_ring().total_ingested() > 0);
    let _ = fs::remove_dir_all(&tmp);
}
