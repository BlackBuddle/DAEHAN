#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Adaptive speculation width & `T > 0` high-entropy `1L MTP` non-inversion policy (`v3.7`).
//!
//! Solves two live-hardware `daehan-4070s` runtime bottlenecks without altering output distributions:
//! 1. **Lookup Width Cap (`M = 4 / 8 / 12`)**: Short 2-3 token `SAM`/`PromptLookup` matches
//!    (`"\n    "`, `": List"`) must stay capped at `M <= 4` so cold-expert union thrashing never
//!    inflates step latency (`19.21 ms/step` in `W4 Py`); longer matches (`>= 4` / `>= 6`) with
//!    high GPU cache residency (`h_gpu_ema >= 0.86` / `>= 0.90`) unlock `M = 8` / `M = 12`.
//! 2. **`T > 0` High-Entropy `1L MTP` Non-Inversion Gate**: At `T >= 0.4`, skip `1L MTP` unless
//!    peaked confidence (`cur_top1_prob >= 0.62`), GPU residency (`h_gpu_ema >= 0.82`), and
//!    acceptance EMA (`spec_accept_ema >= 0.45`) all hold — staying on the `M = 1` `16 B` compact
//!    GPU sampler (`0` `FullLogits` DtoH copies, 100% exact target probability distribution).

use daehan_core::speculation::{
    compose_spec_gate_with_prompt_lookup, AuxPromptLookupProposal, CompositeDraftKind,
    ConfidenceSpecGate, DEFAULT_SAM_DEPTH_DECAY_GAMMA,
};
use daehan_core::{CausalSuffixAutomatonDrafter, PromptLookupRing, SpeculativeMissGate};
use daehan_cortex_gpu::MAX_BATCH_M;

/// Initial acceptance EMA seed on turn reset (just above [`T_GT_0_MTP_MIN_ACCEPT_EMA`] so peaked
/// turns can probe `1L MTP`, while a single rejected probe immediately locks out high-entropy spam).
pub const DEFAULT_INITIAL_SPEC_ACCEPT_EMA: f64 = 0.50;
/// Temperature floor at/above which the `T > 0` `1L MTP` non-inversion gate activates.
pub const T_GT_0_MTP_TEMP_THRESHOLD: f32 = 0.40;
/// Minimum top-1 probability required to invoke `1L MTP` at `T >= 0.4`.
pub const T_GT_0_MTP_MIN_TOP1_PROB: f32 = 0.62;
/// Minimum GPU hot-expert hit-rate EMA required to invoke `1L MTP` at `T >= 0.4`.
pub const T_GT_0_MTP_MIN_H_GPU_EMA: f64 = 0.82;
/// Minimum speculative acceptance-rate EMA required to keep invoking `1L MTP` at `T >= 0.4`.
pub const T_GT_0_MTP_MIN_ACCEPT_EMA: f64 = 0.45;

/// Adaptive `SAM` / `PromptLookup` speculation width cap based on matched prefix length and
/// GPU hot-expert residency EMA (`h_gpu_ema`).
///
/// - When `runtime_max_m <= 4` (`VQFF`): returns `runtime_max_m` unchanged.
/// - When `runtime_max_m > 4` (`Q4FF`):
///   - `match_len >= 6 && h_gpu_ema >= 0.90` -> `runtime_max_m.min(12)`
///   - `match_len >= 4 && h_gpu_ema >= 0.86` -> `runtime_max_m.min(8)`
///   - otherwise (`match_len <= 3` or `h_gpu_ema < 0.86` or non-finite) -> `4`.
#[inline]
#[must_use]
pub fn cap_lookup_spec_width(runtime_max_m: usize, match_len: usize, h_gpu_ema: f64) -> usize {
    if runtime_max_m <= 4 {
        return runtime_max_m;
    }
    if !h_gpu_ema.is_finite() {
        return 4;
    }
    if match_len >= 6 && h_gpu_ema >= 0.90 {
        runtime_max_m.min(12)
    } else if match_len >= 4 && h_gpu_ema >= 0.86 {
        runtime_max_m.min(8)
    } else {
        4
    }
}

/// Non-inversion gate for `T > 0` `1L MTP` neural speculative drafting (Clause 10 & 18).
///
/// For `temperature >= 0.4`, requires `cur_top1_prob >= 0.62 && h_gpu_ema >= 0.82 &&
/// spec_accept_ema >= 0.45` (fail-closed on non-finite inputs). When false, the decode loop stays
/// on `M = 1` with the `16 B` compact GPU sampler (`0` `FullLogits` DtoH copies, 100% exact target
/// probability distribution).
#[inline]
#[must_use]
pub fn allow_t_gt_0_mtp_spec(
    temperature: f32,
    cur_top1_prob: f32,
    spec_accept_ema: f64,
    h_gpu_ema: f64,
) -> bool {
    if !temperature.is_finite() {
        return false;
    }
    if temperature < T_GT_0_MTP_TEMP_THRESHOLD {
        return true;
    }
    if !cur_top1_prob.is_finite() || !spec_accept_ema.is_finite() || !h_gpu_ema.is_finite() {
        return false;
    }
    cur_top1_prob >= T_GT_0_MTP_MIN_TOP1_PROB
        && h_gpu_ema >= T_GT_0_MTP_MIN_H_GPU_EMA
        && spec_accept_ema >= T_GT_0_MTP_MIN_ACCEPT_EMA
}

/// Exponential moving average update for realized speculative draft acceptance rate (`alpha = 0.25`).
#[inline]
#[must_use]
pub fn update_spec_accept_ema(prev: f64, accepted_drafts: usize, proposed_drafts: usize) -> f64 {
    if proposed_drafts == 0 {
        return if prev.is_finite() {
            prev.clamp(0.0, 1.0)
        } else {
            DEFAULT_INITIAL_SPEC_ACCEPT_EMA
        };
    }
    let realized = (accepted_drafts as f64 / proposed_drafts as f64).clamp(0.0, 1.0);
    let base = if prev.is_finite() {
        prev.clamp(0.0, 1.0)
    } else {
        DEFAULT_INITIAL_SPEC_ACCEPT_EMA
    };
    (0.75 * base + 0.25 * realized).clamp(0.0, 1.0)
}

/// Query 0-ms `SAM` first, then `PromptLookup` fallback, normalizing their distinct return tuple
/// orders into `(draft_count, matched_len)`.
///
/// - `sam.query_draft_into(...)` returns `(suffix_len, draft_count)`.
/// - `prompt_lookup_ring.propose_continuation_with_match_len(...)` returns `(draft_count, matched_ngram_len)`.
#[inline]
pub fn query_lookup_drafts_with_match_len(
    sam: &CausalSuffixAutomatonDrafter,
    prompt_lookup_ring: &PromptLookupRing,
    allow_lookup: bool,
    max_batch_here: usize,
    draft_buf: &mut [u32; MAX_BATCH_M - 1],
) -> (usize, usize) {
    if !allow_lookup || max_batch_here < 2 {
        return (0, 0);
    }
    let (sam_suffix_len, sam_drafts) = sam.query_draft_into(MAX_BATCH_M - 1, 8, draft_buf);
    if sam_drafts > 0 {
        return (sam_drafts, sam_suffix_len);
    }
    let (pl_cnt, pl_match_len) = prompt_lookup_ring.propose_continuation_with_match_len(
        2,
        max_batch_here.saturating_sub(1),
        draft_buf,
    );
    if pl_cnt > 0 {
        (pl_cnt, pl_match_len)
    } else {
        (0, 0)
    }
}

/// Resolve the effective `OnlineCostRatioSpecGate` width cap for a decode round, applying
/// [`cap_lookup_spec_width`] to `SAM`/`PromptLookup` drafts and keeping `1L MTP` capped at `M <= 4`.
#[inline]
#[must_use]
pub fn resolve_spec_gate_cap(
    allow_spec_here: bool,
    runtime_max_m: usize,
    max_batch_here: usize,
    raw_drafts: usize,
    match_len: usize,
    h_gpu_ema: f64,
    mtp_allowed: bool,
) -> usize {
    if !allow_spec_here || max_batch_here < 2 {
        return 1;
    }
    if raw_drafts >= 1 {
        let lookup_cap = cap_lookup_spec_width(runtime_max_m, match_len, h_gpu_ema);
        max_batch_here.min(raw_drafts + 1).min(lookup_cap).max(1)
    } else if mtp_allowed {
        max_batch_here.min(4)
    } else {
        1
    }
}

/// M26: Clamp a speculative draft width through the rolling VRAM [`SpeculativeMissGate`]
/// (`hit < 0.78 -> M <= 2`, `hit < 0.60 -> M = 1`, Poison-Pill Ban #6).
#[inline]
#[must_use]
pub fn apply_slab_miss_gate_to_width(requested_m: usize, gate: &SpeculativeMissGate) -> usize {
    gate.max_verify_width(requested_m)
}

/// Decoupled lookup + [`SpeculativeMissGate`] + [`ConfidenceSpecGate`] auxiliary/fallback
/// composer (`SAM` when `sam_allowed`, else CPU `PromptLookupRing` whenever `prompt_lookup_allowed`).
///
/// Decoupling `prompt_lookup_allowed` from `sam_allowed` allows `PromptLookupRing` to act as a
/// zero-VRAM auxiliary/fallback drafter in `T > 0` decode even when `SAM` (`cur_top1_prob < 0.45`)
/// or `1L MTP` (`cur_top1_prob < 0.62`) are gated off, while width scheduling is governed by
/// [`SpeculativeMissGate`] and [`ConfidenceSpecGate`].
#[allow(clippy::too_many_arguments)]
#[inline]
#[must_use]
pub fn query_lookup_drafts_decoupled_with_gates(
    sam: &CausalSuffixAutomatonDrafter,
    prompt_lookup_ring: &PromptLookupRing,
    miss_gate: &SpeculativeMissGate,
    confidence_gate: &ConfidenceSpecGate,
    allow_spec: bool,
    sam_allowed: bool,
    prompt_lookup_allowed: bool,
    runtime_max_m: usize,
    max_batch_here: usize,
    h_gpu_ema: f64,
) -> AuxPromptLookupProposal {
    if !allow_spec || max_batch_here < 2 {
        return AuxPromptLookupProposal {
            effective_max_m: 1,
            scheduled_m: 1,
            ..AuxPromptLookupProposal::default()
        };
    }
    let miss_cap = apply_slab_miss_gate_to_width(max_batch_here, miss_gate);
    if miss_cap < 2 {
        return AuxPromptLookupProposal {
            effective_max_m: 1,
            scheduled_m: 1,
            ..AuxPromptLookupProposal::default()
        };
    }

    if sam_allowed {
        let mut sam_buf = [0u32; MAX_BATCH_M - 1];
        let (sam_suffix_len, sam_drafts) = sam.query_draft_into(MAX_BATCH_M - 1, 8, &mut sam_buf);
        if sam_drafts > 0 {
            let lookup_cap = cap_lookup_spec_width(runtime_max_m, sam_suffix_len, h_gpu_ema);
            let req_m = miss_cap.min(lookup_cap).max(1);
            let c0 = (0.55 + 0.06 * (sam_suffix_len.min(6) as f64)).clamp(0.60, 0.96);
            let mut sam_probs = [0.0f64; MAX_BATCH_M - 1];
            let mut decay = 1.0f64;
            for slot in sam_probs.iter_mut().take(sam_drafts) {
                *slot = (c0 * decay).clamp(0.05, 0.96);
                decay *= f64::from(DEFAULT_SAM_DEPTH_DECAY_GAMMA);
            }
            let mut prop = compose_spec_gate_with_prompt_lookup(
                req_m,
                miss_gate,
                confidence_gate,
                prompt_lookup_ring,
                2,
                CompositeDraftKind::SuffixAutomatonSam,
                &sam_buf[..sam_drafts],
                &sam_probs[..sam_drafts],
            );
            if prop.len > 0 {
                prop.matched_ngram_len = sam_suffix_len;
                return prop;
            }
        }
    }

    if prompt_lookup_allowed {
        let pl_peek = prompt_lookup_ring.propose_with_confidence(2, miss_cap.saturating_sub(1));
        if pl_peek.len > 0 {
            let lookup_cap =
                cap_lookup_spec_width(runtime_max_m, pl_peek.matched_ngram_len, h_gpu_ema);
            let req_m = miss_cap.min(lookup_cap).max(1);
            return compose_spec_gate_with_prompt_lookup(
                req_m,
                miss_gate,
                confidence_gate,
                prompt_lookup_ring,
                2,
                CompositeDraftKind::DisabledM1,
                &[],
                &[],
            );
        }
    }

    AuxPromptLookupProposal {
        effective_max_m: miss_cap,
        scheduled_m: 1,
        ..AuxPromptLookupProposal::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cap_lookup_spec_width_respects_vqff_and_q4ff_tiers() {
        // VQFF (runtime_max_m <= 4): pass-through unchanged.
        assert_eq!(cap_lookup_spec_width(4, 2, 0.99), 4);
        assert_eq!(cap_lookup_spec_width(4, 8, 0.99), 4);
        assert_eq!(cap_lookup_spec_width(2, 8, 0.99), 2);
        assert_eq!(cap_lookup_spec_width(1, 8, 0.99), 1);

        // Q4FF (runtime_max_m = 12): weak 2..3 token matches stay strictly <= 4 even at h_gpu=0.99!
        assert_eq!(cap_lookup_spec_width(12, 0, 0.99), 4);
        assert_eq!(cap_lookup_spec_width(12, 2, 0.99), 4);
        assert_eq!(cap_lookup_spec_width(12, 3, 0.99), 4);

        // Q4FF medium match (4..5) requires h_gpu_ema >= 0.86 for M=8.
        assert_eq!(cap_lookup_spec_width(12, 4, 0.859), 4);
        assert_eq!(cap_lookup_spec_width(12, 4, 0.86), 8);
        assert_eq!(cap_lookup_spec_width(12, 5, 0.95), 8);
        assert_eq!(cap_lookup_spec_width(6, 4, 0.90), 6);

        // Q4FF strong match (>= 6) requires h_gpu_ema >= 0.90 for M=12, else M=8 (>=0.86) or M=4.
        assert_eq!(cap_lookup_spec_width(12, 6, 0.90), 12);
        assert_eq!(cap_lookup_spec_width(12, 8, 0.95), 12);
        assert_eq!(cap_lookup_spec_width(12, 6, 0.88), 8);
        assert_eq!(cap_lookup_spec_width(12, 6, 0.80), 4);
        assert_eq!(cap_lookup_spec_width(12, 8, f64::NAN), 4);
        assert_eq!(cap_lookup_spec_width(16, 8, 0.95), 12);
    }

    #[test]
    fn allow_t_gt_0_mtp_spec_blocks_high_entropy_and_permits_peaked() {
        // Low temperature (< 0.4) always allows 1L MTP.
        assert!(allow_t_gt_0_mtp_spec(0.0, 0.10, 0.10, 0.50));
        assert!(allow_t_gt_0_mtp_spec(0.39, 0.10, 0.10, 0.50));

        // T >= 0.4 requires all three thresholds.
        assert!(allow_t_gt_0_mtp_spec(0.7, 0.62, 0.45, 0.82));
        assert!(allow_t_gt_0_mtp_spec(0.7, 0.85, 0.60, 0.95));

        // High-entropy T = 0.7 (cur_top1_prob < 0.62) must stay on M=1!
        assert!(!allow_t_gt_0_mtp_spec(0.7, 0.49, 0.60, 0.95));
        assert!(!allow_t_gt_0_mtp_spec(0.7, 0.619, 0.60, 0.95));
        // Low h_gpu_ema or low spec_accept_ema must also gate off.
        assert!(!allow_t_gt_0_mtp_spec(0.7, 0.90, 0.60, 0.81));
        assert!(!allow_t_gt_0_mtp_spec(0.7, 0.90, 0.44, 0.95));
        // Non-finite fail-closed (including temperature).
        assert!(!allow_t_gt_0_mtp_spec(f32::NAN, 0.95, 0.95, 0.95));
        assert!(!allow_t_gt_0_mtp_spec(f32::INFINITY, 0.95, 0.95, 0.95));
        assert!(!allow_t_gt_0_mtp_spec(f32::NEG_INFINITY, 0.95, 0.95, 0.95));
        assert!(!allow_t_gt_0_mtp_spec(0.7, f32::NAN, 0.60, 0.95));
        assert!(!allow_t_gt_0_mtp_spec(0.7, 0.90, f64::NAN, 0.95));
        assert!(!allow_t_gt_0_mtp_spec(0.7, 0.90, 0.60, f64::INFINITY));
    }

    #[test]
    fn lookup_tuple_order_and_gate_cap_on_real_sam_and_prompt_lookup() {
        let sam = CausalSuffixAutomatonDrafter::new();
        let mut pl = PromptLookupRing::new();
        // Ingest a long continuation after a 2-token pattern [10, 20] -> [31..41].
        let seq_weak: Vec<u32> = vec![10, 20, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 99, 10, 20];
        pl.ingest_slice(&seq_weak);
        let mut draft_buf = [0u32; MAX_BATCH_M - 1];
        let (cnt, mlen) =
            query_lookup_drafts_with_match_len(&sam, &pl, true, 12, &mut draft_buf);
        assert!(cnt >= 8, "expected long continuation from PromptLookup, got {cnt}");
        assert_eq!(mlen, 2, "must preserve PromptLookup matched_ngram_len=2");
        let weak_cap = resolve_spec_gate_cap(true, 12, 12, cnt, mlen, 0.95, true);
        assert_eq!(weak_cap, 4, "weak 2-token PromptLookup must cap at M <= 4");

        // Now ingest a 6-token repeated prefix [101..106] -> [201..211].
        let mut pl6 = PromptLookupRing::new();
        let seq_strong: Vec<u32> = vec![
            101, 102, 103, 104, 105, 106, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 999,
            101, 102, 103, 104, 105, 106,
        ];
        pl6.ingest_slice(&seq_strong);
        let (cnt6, mlen6) =
            query_lookup_drafts_with_match_len(&sam, &pl6, true, 12, &mut draft_buf);
        assert!(cnt6 >= 8, "expected long continuation from 6-gram PromptLookup, got {cnt6}");
        assert_eq!(mlen6, 6, "must preserve PromptLookup matched_ngram_len=6");
        let strong_cap = resolve_spec_gate_cap(true, 12, 12, cnt6, mlen6, 0.95, true);
        assert!(strong_cap > 4 && strong_cap <= 12, "6-gram at h_gpu=0.95 unlocks M > 4, got {strong_cap}");

        // Verify SAM tuple order `(suffix_len, draft_count)` is ALSO properly normalized!
        let mut sam_live = CausalSuffixAutomatonDrafter::new();
        for &t in &seq_strong {
            sam_live.insert_token(t);
        }
        let (sam_cnt, sam_mlen) =
            query_lookup_drafts_with_match_len(&sam_live, &PromptLookupRing::new(), true, 12, &mut draft_buf);
        assert!(sam_cnt >= 6, "expected SAM continuation drafts, got {sam_cnt}");
        assert!(sam_mlen >= 6, "expected SAM suffix_len >= 6, got {sam_mlen}");
        let sam_cap = resolve_spec_gate_cap(true, 12, 12, sam_cnt, sam_mlen, 0.95, true);
        assert!(sam_cap > 4, "6-token SAM match at h_gpu=0.95 must unlock M > 4, got {sam_cap}");

        // Acceptance EMA drops below 0.45 immediately after a single 0% rejected probe.
        let ema1 = update_spec_accept_ema(DEFAULT_INITIAL_SPEC_ACCEPT_EMA, 0, 3);
        assert!(ema1 < T_GT_0_MTP_MIN_ACCEPT_EMA, "expected ema1={ema1} < 0.45");
        assert!(!allow_t_gt_0_mtp_spec(0.7, 0.90, ema1, 0.95));
    }
}
