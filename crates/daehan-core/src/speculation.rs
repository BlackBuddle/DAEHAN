// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure zero-I/O `T >= 0` exact Leviathan-Chen speculative sampling, v3.7 online cost-ratio
//! EMA speculation width gate (`M in {1, 2, 4, 8, 12}`, zero hardcoded ms constants), and
//! `PromptLookup` -> `1L MTP` -> peak-prob `SAM` draft cascade (`#![forbid(unsafe_code)]`).

use daehan_contract::SpecWidthBucket;

use crate::prompt_lookup::PromptLookupRing;
use crate::shortlist::ShortlistCap;

pub use crate::speculation_gate::{
    compose_gbnf_or_fallback_drafts, compose_spec_gate_with_prompt_lookup, spec_gate_deeper_p,
    spec_gate_pick_p, AuxPromptLookupProposal, CompositeDraftKind, CompositeDraftProposal,
    ConfidenceSpecGate, GbnfDraftSource, SpeculativeMissGate, SLAB_MISS_GATE_EMA_ALPHA,
    SLAB_MISS_GATE_SEVERE_RATIO, SLAB_MISS_GATE_WARN_RATIO, SPEC_CONFIDENCE_BINS,
    SPEC_T1_PROBE_INTERVAL,
};
pub use crate::speculation_sampling::{
    argmax_logits_f32, argmax_probs_f64, sample_categorical_f64, sample_logits_extended_f32,
    sample_logits_extended_seeded_f32, softmax_probs_f64, softmax_probs_top_p_f64,
    xorshift64_unit_f64, ExtendedSamplingParams,
};

/// Default recursive `1L MTP` geometric depth-decay factor (`alpha_j = alpha_0 * 0.78^j`).
pub const DEFAULT_MTP_DEPTH_DECAY_GAMMA: f32 = 0.78;
/// Default deterministic `SAM` depth-decay factor (`0.82^j`).
pub const DEFAULT_SAM_DEPTH_DECAY_GAMMA: f32 = 0.82;
/// Maximum supported batched verification width (`M in 1..=12`).
pub const MAX_SPECULATIVE_VERIFY_WIDTH: usize = 12;
/// Minimum target peak probability required to enable `0-MiB` `SAM` point-mass drafting at `T > 0`.
pub const DEFAULT_SAM_T_GT_0_MIN_PEAK_PROB: f32 = 0.45;
/// Online cost-ratio EMA prior retention weight (`0.8 * old + 0.2 * new`).
pub const SPEC_EMA_OLD_WEIGHT: f64 = 0.8;
/// Online cost-ratio EMA innovation weight (`0.8 * old + 0.2 * new`).
pub const SPEC_EMA_NEW_WEIGHT: f64 = 0.2;
/// Rounds between single-shot exploration probes of unselected width buckets.
pub const EXPLORE_INTERVAL_ROUNDS: u32 = 32;
/// Minimum denominator (`ms`) guarding throughput rate calculation against division blow-up.
pub const SPEC_MIN_ROUND_MS: f64 = 1e-3;
/// Consecutive zero-accept rounds triggering immediate fail-closed clamp to `M1`.
pub const SPEC_ZERO_ACCEPT_STREAK_LIMIT: u32 = 2;

/// Legacy v3.4 sequential `Gated DeltaNet` `S`-state cost constant (unused by v3.5+ runtime).
#[deprecated(note = "v3.5 uses OnlineCostRatioSpecGate with zero hardcoded ms constants")]
pub const DELTANET_SEQUENTIAL_S_STATE_COST_MS: f64 = 0.32;

/// Draft token proposal mechanism active for the current decode step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SpeculationDraftSource {
    /// Speculation disabled or clamped to `M = 1` (`alpha -> 0` non-inversion guard).
    #[default]
    DisabledM1,
    /// `16K`-ring `O(1)` N-gram suffix match (`n = 3..=6` priority in cascade, `0` VRAM).
    PromptLookupNgram,
    /// Native `1L MTP` (`4-bit` `mtp-slab` + shortlist `lm_head`).
    Native1LMtp,
    /// `0-MiB` `O(1)` Suffix Automaton (`SAM`) peak-probability gated fallback.
    SuffixAutomatonSam,
}

/// Shared baseline configuration for exact `T >= 0` Leviathan-Chen speculative sampling (`U2-3`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeculationConfig {
    pub max_verify_width: usize,
    pub shortlist_cap: ShortlistCap,
    pub mtp_depth_decay_gamma: f32,
    pub sam_depth_decay_gamma: f32,
    pub ridge_min_accept_prob: f32,
    pub enable_mtp: bool,
    pub enable_sam_fallback: bool,
}

impl Default for SpeculationConfig {
    fn default() -> Self {
        Self {
            max_verify_width: MAX_SPECULATIVE_VERIFY_WIDTH,
            shortlist_cap: ShortlistCap::Cap16K,
            mtp_depth_decay_gamma: DEFAULT_MTP_DEPTH_DECAY_GAMMA,
            sam_depth_decay_gamma: DEFAULT_SAM_DEPTH_DECAY_GAMMA,
            ridge_min_accept_prob: 0.55,
            enable_mtp: true,
            enable_sam_fallback: true,
        }
    }
}

impl SpeculationConfig {
    /// Fail-closed verify width clamp (`1..=MAX_SPECULATIVE_VERIFY_WIDTH`).
    #[must_use]
    pub const fn clamped_verify_width(&self) -> usize {
        if self.max_verify_width == 0 {
            1
        } else if self.max_verify_width > MAX_SPECULATIVE_VERIFY_WIDTH {
            MAX_SPECULATIVE_VERIFY_WIDTH
        } else {
            self.max_verify_width
        }
    }
}

/// v3.7 online cost-ratio EMA speculation width controller (`M in {1, 2, 4, 8, 12}`, `0` hardcoded ms).
#[derive(Debug, Clone, PartialEq)]
pub struct OnlineCostRatioSpecGate {
    ema_tok_per_ms: [f64; SpecWidthBucket::NUM_BUCKETS],
    counts: [u64; SpecWidthBucket::NUM_BUCKETS],
    max_batch_m: usize,
    rounds_since_explore: u32,
    explore_cursor: usize,
    consec_zero_accept: u32,
    fail_closed_m1: bool,
}

impl Default for OnlineCostRatioSpecGate {
    fn default() -> Self {
        Self::new()
    }
}

impl OnlineCostRatioSpecGate {
    /// Create a fresh zero-prior online EMA speculation gate covering all buckets `{M1, M2, M4, M8, M12}`.
    #[must_use]
    pub const fn new() -> Self {
        Self::with_max_batch_m(MAX_SPECULATIVE_VERIFY_WIDTH)
    }

    /// Create a fresh online EMA speculation gate capped to runtime `max_batch_m` (`1..=12`).
    #[must_use]
    pub const fn with_max_batch_m(max_batch_m: usize) -> Self {
        let clamped = if max_batch_m == 0 {
            1
        } else if max_batch_m > MAX_SPECULATIVE_VERIFY_WIDTH {
            MAX_SPECULATIVE_VERIFY_WIDTH
        } else {
            max_batch_m
        };
        Self {
            ema_tok_per_ms: [0.0; SpecWidthBucket::NUM_BUCKETS],
            counts: [0; SpecWidthBucket::NUM_BUCKETS],
            max_batch_m: clamped,
            rounds_since_explore: 0,
            explore_cursor: 0,
            consec_zero_accept: 0,
            fail_closed_m1: false,
        }
    }

    /// Configured runtime `max_batch_m` ceiling (`1..=12`).
    #[inline]
    #[must_use]
    pub const fn max_batch_m(&self) -> usize {
        self.max_batch_m
    }

    /// Update the runtime `max_batch_m` ceiling (clamped to `1..=12`).
    #[inline]
    pub fn set_max_batch_m(&mut self, max_batch_m: usize) {
        self.max_batch_m = max_batch_m.clamp(1, MAX_SPECULATIVE_VERIFY_WIDTH);
    }

    /// Number of active buckets under the current `max_batch_m` ceiling (`1..=5`).
    #[inline]
    #[must_use]
    pub const fn active_bucket_count(&self) -> usize {
        SpecWidthBucket::active_count_for_max_width(self.max_batch_m)
    }

    /// Reset all bucket statistics and fail-closed latches while preserving `max_batch_m`.
    #[inline]
    pub fn reset(&mut self) {
        *self = Self::with_max_batch_m(self.max_batch_m);
    }

    /// Current per-bucket throughput EMA (`tokens / ms`) indexed by `[M1, M2, M4, M8, M12]`.
    #[inline]
    #[must_use]
    pub const fn ema_tok_per_ms(&self) -> [f64; SpecWidthBucket::NUM_BUCKETS] {
        self.ema_tok_per_ms
    }

    /// Observation counts per bucket (`[M1, M2, M4, M8, M12]`).
    #[inline]
    #[must_use]
    pub const fn bucket_counts(&self) -> [u64; SpecWidthBucket::NUM_BUCKETS] {
        self.counts
    }

    /// True iff the gate is currently latched fail-closed to `M1`.
    #[inline]
    #[must_use]
    pub const fn is_fail_closed(&self) -> bool {
        self.fail_closed_m1 || self.consec_zero_accept >= SPEC_ZERO_ACCEPT_STREAK_LIMIT
    }

    /// Consecutive zero-accepted-token rounds observed.
    #[inline]
    #[must_use]
    pub const fn consec_zero_accept(&self) -> u32 {
        self.consec_zero_accept
    }

    /// Pure `argmax` bucket across active buckets `<= eff_max_m` (ties break toward smaller `M`).
    #[inline]
    #[must_use]
    pub fn best_bucket_capped(&self, max_batch_m: usize) -> SpecWidthBucket {
        let active = SpecWidthBucket::active_count_for_max_width(self.max_batch_m.min(max_batch_m));
        let mut best_idx = 0usize;
        let mut best_val = self.ema_tok_per_ms[0];
        for i in 1..active {
            let v = self.ema_tok_per_ms[i];
            if v.is_finite() && (!best_val.is_finite() || v > best_val) {
                best_val = v;
                best_idx = i;
            }
        }
        SpecWidthBucket::from_index(best_idx)
    }

    /// Pure `argmax` bucket across all configured active buckets (ties break toward smaller `M`).
    #[inline]
    #[must_use]
    pub fn best_bucket(&self) -> SpecWidthBucket {
        self.best_bucket_capped(self.max_batch_m)
    }

    /// Select the next verification width bucket capped to runtime `max_batch_m` (`1..=12`).
    #[must_use]
    pub fn select_bucket_capped(&mut self, max_batch_m: usize) -> SpecWidthBucket {
        if self.is_fail_closed() {
            return SpecWidthBucket::M1;
        }
        let active = SpecWidthBucket::active_count_for_max_width(self.max_batch_m.min(max_batch_m));
        if active <= 1 {
            return SpecWidthBucket::M1;
        }
        for idx in 0..active {
            if self.counts[idx] == 0 {
                return SpecWidthBucket::from_index(idx);
            }
        }
        let best_idx = self.best_bucket_capped(max_batch_m).as_index();
        if self.rounds_since_explore >= EXPLORE_INTERVAL_ROUNDS {
            self.rounds_since_explore = 0;
            let mut neighbors = [0usize; SpecWidthBucket::NUM_BUCKETS - 1];
            let mut n_idx = 0usize;
            for idx in 0..active {
                if idx != best_idx {
                    neighbors[n_idx] = idx;
                    n_idx += 1;
                }
            }
            let probe_idx = neighbors[self.explore_cursor % n_idx];
            self.explore_cursor = self.explore_cursor.wrapping_add(1);
            return SpecWidthBucket::from_index(probe_idx);
        }
        self.rounds_since_explore = self.rounds_since_explore.saturating_add(1);
        SpecWidthBucket::from_index(best_idx)
    }

    /// Select the next verification width bucket across all configured active buckets.
    #[must_use]
    pub fn select_bucket(&mut self) -> SpecWidthBucket {
        self.select_bucket_capped(self.max_batch_m)
    }

/// Record a completed verification round's accepted tokens and `round_ms` (fail-closed to `M1`).
    pub fn observe(
        &mut self,
        bucket: SpecWidthBucket,
        accepted_tokens: usize,
        round_ms: f64,
    ) -> f64 {
        let idx = bucket.as_index();
        if !round_ms.is_finite() || round_ms <= 0.0 {
            self.fail_closed_m1 = true;
            return self.ema_tok_per_ms[idx];
        }
        if accepted_tokens == 0 {
            self.consec_zero_accept = self.consec_zero_accept.saturating_add(1);
        } else {
            self.consec_zero_accept = 0;
            self.fail_closed_m1 = false;
        }

        let rate = (accepted_tokens as f64) / round_ms.max(SPEC_MIN_ROUND_MS);
        if !rate.is_finite() {
            self.fail_closed_m1 = true;
            return self.ema_tok_per_ms[idx];
        }
        if self.counts[idx] == 0 {
            self.ema_tok_per_ms[idx] = rate;
        } else {
            self.ema_tok_per_ms[idx] =
                SPEC_EMA_OLD_WEIGHT * self.ema_tok_per_ms[idx] + SPEC_EMA_NEW_WEIGHT * rate;
        }
        self.counts[idx] = self.counts[idx].saturating_add(1);
        self.ema_tok_per_ms[idx]
    }
}

/// Zero-allocation draft cascade proposal returned by [`propose_speculative_drafts`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DraftProposal {
    pub source: SpeculationDraftSource,
    pub tokens: [u32; MAX_SPECULATIVE_VERIFY_WIDTH - 1],
    pub len: usize,
    pub matched_ngram_len: usize,
}

impl DraftProposal {
    /// Active proposed draft token slice (`len in 0..=11`).
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u32] {
        &self.tokens[..self.len]
    }
}

/// Combine v3.5+ draft sources in priority order: `PromptLookup` -> `1L MTP` -> peak-prob `SAM`.
#[must_use]
pub fn propose_speculative_drafts(
    bucket: SpecWidthBucket,
    prompt_lookup: &PromptLookupRing,
    mtp_drafts: &[u32],
    sam_drafts: &[u32],
    target_peak_prob: f32,
    temperature: f32,
    config: &SpeculationConfig,
) -> DraftProposal {
    let max_draft = bucket
        .as_width()
        .saturating_sub(1)
        .min(config.clamped_verify_width().saturating_sub(1));
    if max_draft == 0 {
        return DraftProposal::default();
    }

    let mut tokens = [0u32; MAX_SPECULATIVE_VERIFY_WIDTH - 1];
    let (pl_count, pl_ngram) =
        prompt_lookup.propose_continuation_with_match_len(3, max_draft, &mut tokens);
    if pl_count > 0 {
        return DraftProposal {
            source: SpeculationDraftSource::PromptLookupNgram,
            tokens,
            len: pl_count,
            matched_ngram_len: pl_ngram,
        };
    }

    if config.enable_mtp && !mtp_drafts.is_empty() {
        let count = mtp_drafts.len().min(max_draft);
        tokens[..count].copy_from_slice(&mtp_drafts[..count]);
        return DraftProposal {
            source: SpeculationDraftSource::Native1LMtp,
            tokens,
            len: count,
            matched_ngram_len: 0,
        };
    }

    if config.enable_sam_fallback
        && !sam_drafts.is_empty()
        && sam_peak_prob_allows_draft(
            target_peak_prob,
            temperature,
            DEFAULT_SAM_T_GT_0_MIN_PEAK_PROB,
        )
    {
        let count = sam_drafts.len().min(max_draft);
        tokens[..count].copy_from_slice(&sam_drafts[..count]);
        return DraftProposal {
            source: SpeculationDraftSource::SuffixAutomatonSam,
            tokens,
            len: count,
            matched_ngram_len: 0,
        };
    }

    DraftProposal::default()
}

/// Exact Leviathan-Chen acceptance probability `min(1, p_target / p_draft)` (fail-closed on NaN/Inf).
#[inline]
#[must_use]
pub fn speculative_accept_prob(p_target: f64, p_draft: f64) -> f64 {
    if !p_target.is_finite() || !p_draft.is_finite() || p_target <= 0.0 {
        return 0.0;
    }
    if p_draft <= 0.0 {
        return 1.0;
    }
    (p_target / p_draft).clamp(0.0, 1.0)
}

/// Normalized residual distribution `res(x) = max(0, p_target(x) - p_draft(x)) / Z`.
#[must_use]
pub fn leviathan_chen_residual_distribution(p_target: &[f64], p_draft: &[f64]) -> Vec<f64> {
    let n = p_target.len();
    if n == 0 {
        return Vec::new();
    }
    let mut res = vec![0.0f64; n];
    let mut z = 0.0f64;
    for i in 0..n {
        let pt = if p_target[i].is_finite() {
            p_target[i].max(0.0)
        } else {
            0.0
        };
        let pd = if i < p_draft.len() && p_draft[i].is_finite() {
            p_draft[i].max(0.0)
        } else {
            0.0
        };
        let diff = (pt - pd).max(0.0);
        res[i] = diff;
        z += diff;
    }
    if z > 1e-15 && z.is_finite() {
        let inv_z = 1.0 / z;
        for r in &mut res {
            *r *= inv_z;
        }
        return res;
    }

    let mut z_t = 0.0f64;
    for (r, &pt) in res.iter_mut().zip(p_target.iter()) {
        let v = if pt.is_finite() { pt.max(0.0) } else { 0.0 };
        *r = v;
        z_t += v;
    }
    if z_t > 0.0 && z_t.is_finite() {
        let inv = 1.0 / z_t;
        for r in &mut res {
            *r *= inv;
        }
    } else {
        res[0] = 1.0;
    }
    res
}

/// Analytical marginal emitted distribution of one Leviathan-Chen verify step.
pub fn leviathan_chen_emitted_distribution(
    p_target: &[f64],
    p_draft: &[f64],
) -> Result<(Vec<f64>, f64), &'static str> {
    if p_target.is_empty() || p_target.len() != p_draft.len() {
        return Err("target and draft probability vectors must be non-empty and equal length");
    }
    let n = p_target.len();
    let mut accepted_mass = vec![0.0f64; n];
    let mut expected_accept = 0.0f64;
    for i in 0..n {
        let pt = p_target[i];
        let pd = p_draft[i];
        if !pt.is_finite() || !pd.is_finite() || pt < 0.0 || pd < 0.0 {
            return Err("non-finite or negative probability entry");
        }
        let acc = if pd > 0.0 {
            pd * speculative_accept_prob(pt, pd)
        } else {
            0.0
        };
        accepted_mass[i] = acc;
        expected_accept += acc;
    }
    let reject_prob = (1.0 - expected_accept).max(0.0);
    let residual = leviathan_chen_residual_distribution(p_target, p_draft);
    let mut emitted = vec![0.0f64; n];
    let mut total = 0.0f64;
    for i in 0..n {
        emitted[i] = accepted_mass[i] + reject_prob * residual[i];
        total += emitted[i];
    }
    Ok((emitted, total))
}

/// Result of one batched `M = K + 1` speculative verification step (`K` draft tokens verified).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeculativeStepOutcome {
    pub accepted_drafts: usize,
    pub accepted_tau: usize,
    pub emitted_tokens: Vec<u32>,
    pub bonus_from_residual: bool,
}

/// Exact `T >= 0` batched Leviathan-Chen verification step (`M = K + 1` positions).
pub fn speculative_verify_step_exact(
    draft_tokens: &[u32],
    draft_probs_per_pos: &[&[f64]],
    target_probs_per_pos: &[&[f64]],
    temperature: f32,
    rng_state: &mut u64,
) -> Result<SpeculativeStepOutcome, &'static str> {
    let k = draft_tokens.len();
    if draft_probs_per_pos.len() != k || target_probs_per_pos.len() != k + 1 {
        return Err("speculative_verify_step_exact slice length mismatch");
    }
    let vocab = target_probs_per_pos[0].len();
    if vocab == 0 {
        return Err("empty target probability vector");
    }
    for p in target_probs_per_pos {
        if p.len() != vocab {
            return Err("inconsistent target vocab length across batch");
        }
    }
    for q in draft_probs_per_pos {
        if q.len() != vocab {
            return Err("inconsistent draft vocab length across batch");
        }
    }

    let mut emitted = Vec::with_capacity(k + 1);
    let greedy = !temperature.is_finite() || temperature <= 1e-6;
    if greedy {
        for j in 0..k {
            let target_tok = argmax_probs_f64(target_probs_per_pos[j]) as u32;
            emitted.push(target_tok);
            if draft_tokens[j] != target_tok {
                return Ok(SpeculativeStepOutcome {
                    accepted_drafts: j,
                    accepted_tau: j + 1,
                    emitted_tokens: emitted,
                    bonus_from_residual: true,
                });
            }
        }
        emitted.push(argmax_probs_f64(target_probs_per_pos[k]) as u32);
        return Ok(SpeculativeStepOutcome {
            accepted_drafts: k,
            accepted_tau: k + 1,
            emitted_tokens: emitted,
            bonus_from_residual: false,
        });
    }

    for j in 0..k {
        let d_tok = draft_tokens[j] as usize;
        let p_t = target_probs_per_pos[j].get(d_tok).copied().unwrap_or(0.0);
        let p_d = draft_probs_per_pos[j].get(d_tok).copied().unwrap_or(0.0);
        if xorshift64_unit_f64(rng_state) < speculative_accept_prob(p_t, p_d) {
            emitted.push(draft_tokens[j]);
        } else {
            let res = leviathan_chen_residual_distribution(
                target_probs_per_pos[j],
                draft_probs_per_pos[j],
            );
            emitted.push(sample_categorical_f64(&res, xorshift64_unit_f64(rng_state)));
            return Ok(SpeculativeStepOutcome {
                accepted_drafts: j,
                accepted_tau: j + 1,
                emitted_tokens: emitted,
                bonus_from_residual: true,
            });
        }
    }

    emitted.push(sample_categorical_f64(
        target_probs_per_pos[k],
        xorshift64_unit_f64(rng_state),
    ));
    Ok(SpeculativeStepOutcome {
        accepted_drafts: k,
        accepted_tau: k + 1,
        emitted_tokens: emitted,
        bonus_from_residual: false,
    })
}

/// Exact `0-MiB` `SAM` / `PromptLookup` point-mass (`q_j = delta_{d_j}`) verification step (`T >= 0`).
pub fn speculative_verify_sam_point_mass_exact(
    draft_tokens: &[u32],
    target_probs_per_pos: &[&[f64]],
    temperature: f32,
    rng_state: &mut u64,
) -> Result<SpeculativeStepOutcome, &'static str> {
    let k = draft_tokens.len();
    if target_probs_per_pos.len() != k + 1 {
        return Err("target_probs_per_pos length must equal draft_tokens.len() + 1");
    }
    let vocab = target_probs_per_pos[0].len();
    if vocab == 0 {
        return Err("empty target probability vector");
    }

    let mut emitted = Vec::with_capacity(k + 1);
    let greedy = !temperature.is_finite() || temperature <= 1e-6;
    if greedy {
        for j in 0..k {
            let target_tok = argmax_probs_f64(target_probs_per_pos[j]) as u32;
            emitted.push(target_tok);
            if draft_tokens[j] != target_tok {
                return Ok(SpeculativeStepOutcome {
                    accepted_drafts: j,
                    accepted_tau: j + 1,
                    emitted_tokens: emitted,
                    bonus_from_residual: true,
                });
            }
        }
        emitted.push(argmax_probs_f64(target_probs_per_pos[k]) as u32);
        return Ok(SpeculativeStepOutcome {
            accepted_drafts: k,
            accepted_tau: k + 1,
            emitted_tokens: emitted,
            bonus_from_residual: false,
        });
    }

    let mut res_buf = vec![0.0f64; vocab];
    for j in 0..k {
        let p = target_probs_per_pos[j];
        if p.len() != vocab {
            return Err("inconsistent target vocab length");
        }
        let d_idx = draft_tokens[j] as usize;
        let p_d = p
            .get(d_idx)
            .copied()
            .filter(|v| v.is_finite())
            .map_or(0.0, |v| v.clamp(0.0, 1.0));
        if xorshift64_unit_f64(rng_state) < p_d {
            emitted.push(draft_tokens[j]);
        } else {
            let mut z = 0.0f64;
            for (idx, (&pt, dst)) in p.iter().zip(res_buf.iter_mut()).enumerate() {
                let v = if idx == d_idx || !pt.is_finite() {
                    0.0
                } else {
                    pt.max(0.0)
                };
                *dst = v;
                z += v;
            }
            let sampled = if z > 1e-15 && z.is_finite() {
                let inv_z = 1.0 / z;
                for dst in &mut res_buf {
                    *dst *= inv_z;
                }
                sample_categorical_f64(&res_buf, xorshift64_unit_f64(rng_state))
            } else {
                d_idx as u32
            };
            emitted.push(sampled);
            return Ok(SpeculativeStepOutcome {
                accepted_drafts: j,
                accepted_tau: j + 1,
                emitted_tokens: emitted,
                bonus_from_residual: true,
            });
        }
    }

    emitted.push(sample_categorical_f64(
        target_probs_per_pos[k],
        xorshift64_unit_f64(rng_state),
    ));
    Ok(SpeculativeStepOutcome {
        accepted_drafts: k,
        accepted_tau: k + 1,
        emitted_tokens: emitted,
        bonus_from_residual: false,
    })
}

/// Peak-probability gate for `0-MiB` `SAM` drafting on non-MTP models (`U2-3`).
#[inline]
#[must_use]
pub fn sam_peak_prob_allows_draft(target_peak_prob: f32, temperature: f32, min_peak_prob: f32) -> bool {
    if !temperature.is_finite() || temperature <= 1e-6 { return true; }
    if !target_peak_prob.is_finite() || !min_peak_prob.is_finite() { return false; }
    target_peak_prob >= min_peak_prob.clamp(0.0, 1.0)
}

/// Expected accepted tokens `E[tau]` under recursive geometric depth decay.
#[must_use]
pub fn expected_accepted_tokens_geometric_decay(alpha_0: f64, m_width: usize, depth_decay_gamma: f64) -> f64 {
    if m_width <= 1 || !alpha_0.is_finite() || !depth_decay_gamma.is_finite() { return 1.0; }
    let a0 = alpha_0.clamp(0.0, 1.0);
    let gamma = depth_decay_gamma.clamp(0.0, 1.0);
    let m_eff = m_width.min(MAX_SPECULATIVE_VERIFY_WIDTH);
    let mut tau_hat = 1.0f64;
    let mut survival = 1.0f64;
    let mut gamma_pow = 1.0f64;
    for _j in 0..(m_eff - 1) {
        let alpha_j = (a0 * gamma_pow).clamp(0.0, 1.0);
        survival *= alpha_j;
        tau_hat += survival;
        gamma_pow *= gamma;
    }
    tau_hat
}

/// Legacy v3.4 sequential `Gated DeltaNet` `S`-state cost helper (unused by v3.5+ gate).
#[deprecated(note = "v3.5 uses OnlineCostRatioSpecGate with zero hardcoded ms constants")]
#[inline]
#[must_use]
pub fn deltanet_sequential_s_state_cost_ms(m_width: usize, has_deltanet: bool) -> f64 {
    if !has_deltanet || m_width <= 1 {
        return 0.0;
    }
    DELTANET_SEQUENTIAL_S_STATE_COST_MS * ((m_width - 1) as f64)
}

/// Select the next online EMA bucket and propose drafts from the v3.5 cascade in one call.
#[must_use]
pub fn propose_next_speculative_drafts(
    gate: &mut OnlineCostRatioSpecGate, pl: &PromptLookupRing, mtp: &[u32], sam: &[u32],
    peak_p: f32, temp: f32, cfg: &SpeculationConfig,
) -> (SpecWidthBucket, DraftProposal) {
    let bucket = gate.select_bucket();
    (bucket, propose_speculative_drafts(bucket, pl, mtp, sam, peak_p, temp, cfg))
}

/// Compose `GbnfDraftSource` (`0-FLOP`) -> `PromptLookup` -> `1L MTP` -> `SAM` under `SpeculativeMissGate`.
#[must_use]
pub fn propose_speculative_drafts_with_gbnf<F: FnMut(&[u8]) -> Option<(u32, usize)>>(
    bucket: SpecWidthBucket, miss_gate: &SpeculativeMissGate, gbnf: Option<&GbnfDraftSource>,
    match_prefix: F, pl: &PromptLookupRing, mtp: &[u32], sam: &[u32],
    peak_p: f32, temp: f32, cfg: &SpeculationConfig,
) -> CompositeDraftProposal {
    let req_m = bucket.as_width().min(cfg.clamped_verify_width());
    let eff_m = miss_gate.max_verify_width(req_m);
    let b = match eff_m {
        0..=1 => SpecWidthBucket::M1, 2..=3 => SpecWidthBucket::M2,
        4..=7 => SpecWidthBucket::M4, 8..=11 => SpecWidthBucket::M8, _ => SpecWidthBucket::M12,
    };
    let base = propose_speculative_drafts(b, pl, mtp, sam, peak_p, temp, cfg);
    let fb = match base.source {
        SpeculationDraftSource::DisabledM1 => CompositeDraftKind::DisabledM1,
        SpeculationDraftSource::PromptLookupNgram => CompositeDraftKind::PromptLookupNgram,
        SpeculationDraftSource::Native1LMtp => CompositeDraftKind::Native1LMtp,
        SpeculationDraftSource::SuffixAutomatonSam => CompositeDraftKind::SuffixAutomatonSam,
    };
    compose_gbnf_or_fallback_drafts(req_m, miss_gate, gbnf, match_prefix, fb, base.as_slice())
}
