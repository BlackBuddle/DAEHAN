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
    compose_spec_gate_with_prompt_lookup, spec_gate_pick_p,
    speculative_verify_sam_point_mass_exact, CausalSuffixAutomatonDrafter, CompositeDraftKind,
    ConfidenceSpecGate, PromptLookupRing, SpeculativeMissGate,
};
use daehan_slab::{convert_safetensors_to_daehan, emit_deterministic_4l_fixture};
use daehand::{
    allow_t_gt_0_mtp_spec, query_lookup_drafts_decoupled_with_gates, HeterogeneousInferenceEngine,
};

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

#[test]
fn r4_confidence_gate_reopens_after_consecutive_rejections() {
    let mut gate = ConfidenceSpecGate::new();
    gate.observe_forward(&[], 0, 1, 1.0);
    gate.observe_forward(&[0.85], 0, 2, 1.20);

    // 24 consecutive rejections close the gate on bin 8 (0.8..0.9).
    for _ in 0..24 {
        gate.observe_forward(&[0.85], 0, 2, 1.20);
    }
    let probs = [0.85, 0.85, 0.85];
    assert_eq!(
        spec_gate_pick_p(&gate, &probs, 4),
        1,
        "gate must close after 24 consecutive rejections"
    );

    // When matching drafts resume, periodic M=2 probing + prior decay must reopen the gate.
    let mut probes = 0usize;
    let mut reopened_step = None;
    for step in 0..200 {
        let m = spec_gate_pick_p(&gate, &probs, 4);
        if m == 1 {
            gate.observe_forward(&[], 0, 1, 1.0);
        } else {
            probes += 1;
            let drafts = m - 1;
            let ms = 1.0 + 0.10 * (drafts as f64);
            gate.observe_forward(&probs[..drafts], drafts, m, ms);
            if reopened_step.is_none() && spec_gate_pick_p(&gate, &probs, 4) >= 2 {
                reopened_step = Some(step);
                break;
            }
        }
    }
    assert!(probes >= 1, "closed gate must periodically probe M=2");
    assert!(
        reopened_step.is_some(),
        "gate must reopen when matching drafts resume instead of staying permanently locked at M=1"
    );

    // Conversely, if probes keep failing, the gate stays closed between periodic probes.
    let mut stay_closed_gate = ConfidenceSpecGate::new();
    stay_closed_gate.observe_forward(&[], 0, 1, 1.0);
    for _ in 0..24 {
        stay_closed_gate.observe_forward(&[0.85], 0, 2, 1.20);
    }
    let mut probe_count = 0usize;
    for _ in 0..64 {
        let m = spec_gate_pick_p(&stay_closed_gate, &probs, 4);
        assert!(m <= 2, "rejected probes must never reopen to M={m}");
        if m == 1 {
            stay_closed_gate.observe_forward(&[], 0, 1, 1.0);
        } else {
            probe_count += 1;
            stay_closed_gate.observe_forward(&[0.85], 0, 2, 1.20);
        }
    }
    assert!(
        (1..=4).contains(&probe_count),
        "expected sparse periodic probes over 64 closed steps, got {probe_count}"
    );
}

#[test]
fn r4_allow_t_gt_0_mtp_spec_fails_closed_on_non_finite_temperature() {
    assert!(!allow_t_gt_0_mtp_spec(f32::NAN, 0.99, 0.99, 0.99));
    assert!(!allow_t_gt_0_mtp_spec(f32::INFINITY, 0.99, 0.99, 0.99));
    assert!(!allow_t_gt_0_mtp_spec(f32::NEG_INFINITY, 0.99, 0.99, 0.99));
    // Finite low temperature still permits MTP.
    assert!(allow_t_gt_0_mtp_spec(0.0, 0.10, 0.10, 0.50));
    assert!(allow_t_gt_0_mtp_spec(0.39, 0.10, 0.10, 0.50));
}

#[test]
fn r4_sam_empty_or_gated_m1_falls_through_to_prompt_lookup() {
    let healthy_miss = SpeculativeMissGate::with_initial_and_alpha(0.95, 1.0);

    // Case 1: SAM has no draft (empty), PromptLookup has a match -> falls through to PromptLookup.
    let empty_sam = CausalSuffixAutomatonDrafter::new();
    let mut ring = PromptLookupRing::new();
    let pl_seq = [
        10, 20, 30, 40, 50, 60, 70, 99, 10, 20, 30, 40, 50, 60, 70, 88, 10, 20, 30, 40,
    ];
    ring.ingest_slice(&pl_seq);
    let conf_gate = ConfidenceSpecGate::new();
    let prop_empty = query_lookup_drafts_decoupled_with_gates(
        &empty_sam,
        &ring,
        &healthy_miss,
        &conf_gate,
        true,
        true,
        true,
        8,
        8,
        0.95,
    );
    assert_eq!(prop_empty.source, CompositeDraftKind::PromptLookupNgram);
    assert!(prop_empty.len >= 1);
    assert_eq!(prop_empty.as_slice()[0], 50);

    // Case 2: SAM matches a short 2-token suffix (c0 = 0.67 -> bin 6) while PromptLookup has a
    // stronger 4-token match (higher bin). Close bin 6 via rejections so SAM is gated to M=1;
    // decoupled query must fall through to PromptLookup instead of returning empty!
    let mut short_sam = CausalSuffixAutomatonDrafter::new();
    for &t in &[30u32, 40, 501, 502, 777, 30, 40] {
        short_sam.insert_token(t);
    }
    let mut gated_conf = ConfidenceSpecGate::new();
    gated_conf.observe_forward(&[], 0, 1, 1.0);
    for _ in 0..24 {
        gated_conf.observe_forward(&[0.67], 0, 2, 1.20);
    }
    // Confirm bin 6 is closed while PromptLookup's higher bin stays open.
    assert_eq!(spec_gate_pick_p(&gated_conf, &[0.67, 0.55], 4), 1);

    let prop_fallthrough = query_lookup_drafts_decoupled_with_gates(
        &short_sam,
        &ring,
        &healthy_miss,
        &gated_conf,
        true,
        true,
        true,
        8,
        8,
        0.95,
    );
    assert_eq!(
        prop_fallthrough.source,
        CompositeDraftKind::PromptLookupNgram,
        "when SAM is gated to M=1, query must fall through to PromptLookup"
    );
    assert!(prop_fallthrough.len >= 1);
    assert_eq!(prop_fallthrough.as_slice()[0], 50);
}
