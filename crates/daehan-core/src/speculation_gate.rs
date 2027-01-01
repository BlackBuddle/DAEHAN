// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! v4.0 speculative decode gates (`M25` + `M26`, `#![forbid(unsafe_code)]`, `0` OS/FS/net):
//! - [`SpeculativeMissGate`]: rolling VRAM slab-hit EMA (`< 0.78 => M <= 2`, `< 0.60 => M = 1`;
//!   enforces Poison-Pill Ban #6 — never forces `B >= 4` on cold slab).
//! - [`ConfidenceSpecGate`] (`spec_gate_pick_p` / `spec_gate_deeper_p`): 10-bin confidence-calibrated
//!   verification width scheduler with periodic `T(1)` measurement probe every `64` forwards.
//! - [`GbnfDraftSource`] composition unifying `0-FLOP` `GBNF` forced spans + `PromptLookup` +
//!   `1L MTP` + `SAM`.

use crate::gbnf_pda::{GbnfArmMode, GbnfDraftController, GbnfGrammar};
use crate::prompt_lookup::PromptLookupRing;

/// Maximum supported batched verification width (`M in 1..=12`).
pub const SPEC_GATE_MAX_WIDTH: usize = 12;

/// Rolling VRAM slab-hit ratio threshold below which speculation caps to `M <= 2` (and bypasses block drafters).
pub const SLAB_MISS_GATE_WARN_RATIO: f64 = 0.78;
/// Rolling VRAM slab-hit ratio threshold below which speculation clamps fail-closed to `M = 1`.
pub const SLAB_MISS_GATE_SEVERE_RATIO: f64 = 0.60;
/// Default EMA innovation weight for [`SpeculativeMissGate`].
pub const SLAB_MISS_GATE_EMA_ALPHA: f64 = 0.20;

/// Number of probability calibration bins (`[0.0, 0.1), ..., [0.9, 1.0]`).
pub const SPEC_CONFIDENCE_BINS: usize = 10;
/// Periodic `T(1)` single-token baseline latency probe cadence (forwards).
pub const SPEC_T1_PROBE_INTERVAL: u64 = 64;
/// Consecutive `M = 1` forwards before a closed [`ConfidenceSpecGate`] probes `M = 2`,
/// preventing a streak of rejections from permanently disabling speculation.
pub const SPEC_CLOSED_PROBE_INTERVAL: u64 = 16;
/// Initial Beta prior pseudo-count per calibration bin.
const SPEC_BIN_PRIOR_COUNT: f64 = 4.0;
/// Gentle per-`M=1`-step decay factor applied to bin counts above/below the prior.
const SPEC_M1_EXCESS_DECAY: f64 = 0.997;

/// Rolling VRAM slab-miss speculation cap enforcing Poison-Pill Ban #6:
/// - `rolling_hit_ratio >= 0.78` -> uncapped (`requested_m`)
/// - `0.60 <= rolling_hit_ratio < 0.78` -> capped at `M <= 2` (never `B >= 4` on cold slab)
/// - `rolling_hit_ratio < 0.60` (or non-finite) -> clamped to `M = 1`
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeculativeMissGate {
    rolling_hit_ratio: f64,
    ema_alpha: f64,
    observations: u64,
}

impl Default for SpeculativeMissGate {
    fn default() -> Self {
        Self::new()
    }
}

impl SpeculativeMissGate {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            rolling_hit_ratio: 1.0,
            ema_alpha: SLAB_MISS_GATE_EMA_ALPHA,
            observations: 0,
        }
    }

    #[must_use]
    pub fn with_initial_and_alpha(initial_hit_ratio: f64, ema_alpha: f64) -> Self {
        let init = if initial_hit_ratio.is_finite() {
            initial_hit_ratio.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let alpha = if ema_alpha.is_finite() {
            ema_alpha.clamp(0.01, 1.0)
        } else {
            SLAB_MISS_GATE_EMA_ALPHA
        };
        Self {
            rolling_hit_ratio: init,
            ema_alpha: alpha,
            observations: 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn rolling_hit_ratio(&self) -> f64 {
        self.rolling_hit_ratio
    }

    #[inline]
    #[must_use]
    pub const fn observations(&self) -> u64 {
        self.observations
    }

    /// Observe raw `(vram_hits, total_experts)` from one layer or decode step.
    pub fn observe_hits(&mut self, vram_hits: usize, total_experts: usize) -> f64 {
        if total_experts == 0 {
            return self.rolling_hit_ratio;
        }
        let ratio = ((vram_hits.min(total_experts)) as f64) / (total_experts as f64);
        self.observe_ratio(ratio)
    }

    /// Observe a step's VRAM slab hit ratio in `[0.0, 1.0]`. Non-finite inputs fail-closed to `0.0`.
    pub fn observe_ratio(&mut self, hit_ratio: f64) -> f64 {
        let sample = if hit_ratio.is_finite() {
            hit_ratio.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if self.observations == 0 {
            self.rolling_hit_ratio = sample;
        } else {
            self.rolling_hit_ratio =
                (1.0 - self.ema_alpha) * self.rolling_hit_ratio + self.ema_alpha * sample;
        }
        self.observations = self.observations.saturating_add(1);
        self.rolling_hit_ratio
    }

    /// Effective verification width ceiling given a requested width `requested_m`.
    #[inline]
    #[must_use]
    pub fn max_verify_width(&self, requested_m: usize) -> usize {
        let req = requested_m.clamp(1, SPEC_GATE_MAX_WIDTH);
        if !self.rolling_hit_ratio.is_finite() || self.rolling_hit_ratio < SLAB_MISS_GATE_SEVERE_RATIO {
            1
        } else if self.rolling_hit_ratio < SLAB_MISS_GATE_WARN_RATIO {
            req.min(2)
        } else {
            req
        }
    }

    /// True iff slab residency is warm enough (`>= 0.78`) to permit multi-token block drafters (e.g. `DFlash2`).
    #[inline]
    #[must_use]
    pub fn allows_block_drafter(&self) -> bool {
        self.rolling_hit_ratio.is_finite() && self.rolling_hit_ratio >= SLAB_MISS_GATE_WARN_RATIO
    }

    pub fn reset(&mut self) {
        self.rolling_hit_ratio = 1.0;
        self.observations = 0;
    }
}

/// 10-bin confidence-calibrated speculation depth scheduler (`M26`) with periodic `T(1)` latency
/// measurement probe every `64` forwards.
#[derive(Debug, Clone, PartialEq)]
pub struct ConfidenceSpecGate {
    bin_accepted: [f64; SPEC_CONFIDENCE_BINS],
    bin_proposed: [f64; SPEC_CONFIDENCE_BINS],
    t1_ema_ms: f64,
    tm_ema_ms: [f64; SPEC_GATE_MAX_WIDTH + 1],
    tm_counts: [u64; SPEC_GATE_MAX_WIDTH + 1],
    forwards_since_t1_probe: u64,
    consecutive_m1_forwards: u64,
    total_forwards: u64,
    t1_probe_interval: u64,
    marginal_cost_prior: f64,
}

impl Default for ConfidenceSpecGate {
    fn default() -> Self {
        Self::new()
    }
}

impl ConfidenceSpecGate {
    /// Construct a calibrated 10-bin gate with weakly informative Beta priors centered on each bin's midpoint.
    #[must_use]
    pub fn new() -> Self {
        let mut bin_accepted = [0.0f64; SPEC_CONFIDENCE_BINS];
        let mut bin_proposed = [0.0f64; SPEC_CONFIDENCE_BINS];
        for b in 0..SPEC_CONFIDENCE_BINS {
            let midpoint = ((b as f64) + 0.5) / (SPEC_CONFIDENCE_BINS as f64);
            // Prior pseudo-count = 4.0 keeps early estimates smooth while adapting rapidly.
            bin_proposed[b] = SPEC_BIN_PRIOR_COUNT;
            bin_accepted[b] = SPEC_BIN_PRIOR_COUNT * midpoint;
        }
        Self {
            bin_accepted,
            bin_proposed,
            t1_ema_ms: 1.0,
            tm_ema_ms: [0.0; SPEC_GATE_MAX_WIDTH + 1],
            tm_counts: [0; SPEC_GATE_MAX_WIDTH + 1],
            forwards_since_t1_probe: 0,
            consecutive_m1_forwards: 0,
            total_forwards: 0,
            t1_probe_interval: SPEC_T1_PROBE_INTERVAL,
            marginal_cost_prior: 0.14,
        }
    }

    #[inline]
    #[must_use]
    pub const fn consecutive_m1_forwards(&self) -> u64 {
        self.consecutive_m1_forwards
    }

    #[inline]
    #[must_use]
    fn should_probe_closed(&self, first_draft_prob: f64) -> bool {
        self.consecutive_m1_forwards >= SPEC_CLOSED_PROBE_INTERVAL
            && first_draft_prob.is_finite()
            && first_draft_prob > 0.0
    }

    #[inline]
    #[must_use]
    pub const fn t1_ema_ms(&self) -> f64 {
        self.t1_ema_ms
    }

    #[inline]
    #[must_use]
    pub const fn forwards_since_t1_probe(&self) -> u64 {
        self.forwards_since_t1_probe
    }

    #[inline]
    #[must_use]
    pub const fn total_forwards(&self) -> u64 {
        self.total_forwards
    }

    /// True when `64` forwards have elapsed since the last `M = 1` baseline `T(1)` probe.
    #[inline]
    #[must_use]
    pub const fn needs_t1_probe(&self) -> bool {
        self.forwards_since_t1_probe >= self.t1_probe_interval
    }

    /// Map a draft probability `p_j in [0.0, 1.0]` into its 10-bin index `0..10`.
    #[inline]
    #[must_use]
    pub fn prob_to_bin(prob: f64) -> usize {
        if !prob.is_finite() || prob <= 0.0 {
            return 0;
        }
        if prob >= 1.0 {
            return SPEC_CONFIDENCE_BINS - 1;
        }
        ((prob * (SPEC_CONFIDENCE_BINS as f64)).floor() as usize).min(SPEC_CONFIDENCE_BINS - 1)
    }

    /// Calibrated acceptance probability for bin `0..10`.
    #[inline]
    #[must_use]
    pub fn bin_accept_rate(&self, bin: usize) -> f64 {
        let idx = bin.min(SPEC_CONFIDENCE_BINS - 1);
        let denom = self.bin_proposed[idx];
        if denom > 0.0 && denom.is_finite() {
            (self.bin_accepted[idx] / denom).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// Calibrated acceptance rate for a draft probability `p_j`.
    #[inline]
    #[must_use]
    pub fn calibrated_accept_prob(&self, draft_prob: f64) -> f64 {
        if !draft_prob.is_finite() {
            return 0.0;
        }
        self.bin_accept_rate(Self::prob_to_bin(draft_prob))
    }

    /// Estimated forward latency `T(m)` in milliseconds.
    #[inline]
    #[must_use]
    pub fn estimated_forward_ms(&self, width_m: usize) -> f64 {
        let m = width_m.clamp(1, SPEC_GATE_MAX_WIDTH);
        if m == 1 {
            return self.t1_ema_ms.max(1e-3);
        }
        if self.tm_counts[m] > 0 && self.tm_ema_ms[m].is_finite() && self.tm_ema_ms[m] > 0.0 {
            return self.tm_ema_ms[m].max(1e-3);
        }
        // Fallback linear marginal ratio anchored to measured T(1).
        self.t1_ema_ms.max(1e-3) * (1.0 + self.marginal_cost_prior * ((m - 1) as f64))
    }

    /// Expected accepted tokens `E[tau(m)] = 1 + sum_{j=0}^{m-2} prod_{i=0}^{j} a_cal(p_i)`.
    #[must_use]
    pub fn expected_tokens_for_width(&self, draft_probs: &[f64], width_m: usize) -> f64 {
        let m = width_m.clamp(1, SPEC_GATE_MAX_WIDTH);
        let drafts = (m - 1).min(draft_probs.len());
        let mut expected = 1.0f64;
        let mut survival = 1.0f64;
        for &p in &draft_probs[..drafts] {
            survival *= self.calibrated_accept_prob(p);
            expected += survival;
        }
        expected
    }

    /// Pick the optimal verification width `M in 1..=max_m` maximizing `E[tau(M)] / T(M)` using
    /// 10-bin calibrated draft probabilities `p_j` (forces `M = 1` on every `64`th forward `T(1)` probe).
    #[must_use]
    pub fn spec_gate_pick_p(&self, draft_probs: &[f64], max_m: usize) -> usize {
        if self.needs_t1_probe() {
            return 1;
        }
        let ceiling = max_m
            .clamp(1, SPEC_GATE_MAX_WIDTH)
            .min(draft_probs.len().saturating_add(1));
        if ceiling <= 1 {
            return 1;
        }
        let mut best_m = 1usize;
        let mut best_rate = 1.0 / self.estimated_forward_ms(1);
        for m in 2..=ceiling {
            let e_tok = self.expected_tokens_for_width(draft_probs, m);
            let rate = e_tok / self.estimated_forward_ms(m);
            if rate.is_finite() && rate > best_rate {
                best_rate = rate;
                best_m = m;
            }
        }
        if best_m == 1
            && draft_probs
                .first()
                .copied()
                .is_some_and(|p| self.should_probe_closed(p))
        {
            return 2;
        }
        best_m
    }

    /// Decide whether drafting one additional token with probability `next_draft_prob` strictly
    /// improves expected throughput `E[tau(m+1)] / T(m+1) > E[tau(m)] / T(m)`.
    #[must_use]
    pub fn spec_gate_deeper_p(
        &self,
        current_draft_probs: &[f64],
        next_draft_prob: f64,
        max_m: usize,
    ) -> bool {
        if self.needs_t1_probe() || !next_draft_prob.is_finite() {
            return false;
        }
        let cur_m = current_draft_probs.len().saturating_add(1);
        let next_m = cur_m.saturating_add(1);
        let ceiling = max_m.clamp(1, SPEC_GATE_MAX_WIDTH);
        if next_m > ceiling {
            return false;
        }
        let cur_e = self.expected_tokens_for_width(current_draft_probs, cur_m);
        let mut survival = 1.0f64;
        for &p in current_draft_probs {
            survival *= self.calibrated_accept_prob(p);
        }
        let next_e = cur_e + survival * self.calibrated_accept_prob(next_draft_prob);
        let cur_rate = cur_e / self.estimated_forward_ms(cur_m);
        let next_rate = next_e / self.estimated_forward_ms(next_m);
        if next_rate.is_finite() && cur_rate.is_finite() && next_rate > cur_rate {
            return true;
        }
        cur_m == 1 && self.should_probe_closed(next_draft_prob)
    }

    /// Observe one completed verification forward (`width_m`, `forward_ms`) and update the 10-bin
    /// acceptance calibration and `T(1)` / `T(m)` latency EMAs.
    pub fn observe_forward(
        &mut self,
        draft_probs: &[f64],
        accepted_drafts: usize,
        width_m: usize,
        forward_ms: f64,
    ) {
        self.total_forwards = self.total_forwards.saturating_add(1);
        let m = width_m.clamp(1, SPEC_GATE_MAX_WIDTH);

        if forward_ms.is_finite() && forward_ms > 0.0 {
            let clamped_ms = forward_ms.max(1e-3);
            if m == 1 {
                if self.tm_counts[1] == 0 {
                    self.t1_ema_ms = clamped_ms;
                } else {
                    self.t1_ema_ms = 0.8 * self.t1_ema_ms + 0.2 * clamped_ms;
                }
                self.tm_ema_ms[1] = self.t1_ema_ms;
                self.tm_counts[1] = self.tm_counts[1].saturating_add(1);
                self.forwards_since_t1_probe = 0;
            } else {
                if self.tm_counts[m] == 0 {
                    self.tm_ema_ms[m] = clamped_ms;
                } else {
                    self.tm_ema_ms[m] = 0.8 * self.tm_ema_ms[m] + 0.2 * clamped_ms;
                }
                self.tm_counts[m] = self.tm_counts[m].saturating_add(1);
                self.forwards_since_t1_probe = self.forwards_since_t1_probe.saturating_add(1);
            }
        } else if m == 1 {
            self.forwards_since_t1_probe = 0;
        } else {
            self.forwards_since_t1_probe = self.forwards_since_t1_probe.saturating_add(1);
        }

        if m == 1 {
            self.consecutive_m1_forwards = self.consecutive_m1_forwards.saturating_add(1);
            self.decay_bins_toward_prior();
        } else {
            self.consecutive_m1_forwards = 0;
        }

        // Update 10-bin calibration up to first rejection (inclusive).
        let verified = draft_probs.len().min(m.saturating_sub(1));
        let acc = accepted_drafts.min(verified);
        for (j, &p) in draft_probs[..verified].iter().enumerate() {
            let bin = Self::prob_to_bin(p);
            if j < acc {
                self.update_bin(bin, true);
            } else {
                self.update_bin(bin, false);
                break; // subsequent positions were conditioned on a rejected prefix
            }
        }
    }

    fn decay_bins_toward_prior(&mut self) {
        for b in 0..SPEC_CONFIDENCE_BINS {
            let excess_n = self.bin_proposed[b] - SPEC_BIN_PRIOR_COUNT;
            if excess_n > 0.0 {
                let midpoint = ((b as f64) + 0.5) / (SPEC_CONFIDENCE_BINS as f64);
                let prior_acc = SPEC_BIN_PRIOR_COUNT * midpoint;
                self.bin_proposed[b] = SPEC_BIN_PRIOR_COUNT + excess_n * SPEC_M1_EXCESS_DECAY;
                let excess_acc = self.bin_accepted[b] - prior_acc;
                self.bin_accepted[b] = (prior_acc + excess_acc * SPEC_M1_EXCESS_DECAY)
                    .clamp(0.0, self.bin_proposed[b]);
            }
        }
    }

    fn update_bin(&mut self, bin: usize, accepted: bool) {
        // Gentle exponential cap at 256 samples keeps calibration responsive to distribution shifts.
        if self.bin_proposed[bin] >= 256.0 {
            self.bin_proposed[bin] *= 0.75;
            self.bin_accepted[bin] *= 0.75;
        }
        self.bin_proposed[bin] += 1.0;
        if accepted {
            self.bin_accepted[bin] += 1.0;
        }
    }
}

/// Free-function entry point for 10-bin confidence verification width selection (`spec_gate_pick_p`).
#[inline]
#[must_use]
pub fn spec_gate_pick_p(gate: &ConfidenceSpecGate, draft_probs: &[f64], max_m: usize) -> usize {
    gate.spec_gate_pick_p(draft_probs, max_m)
}

/// Free-function entry point for online deeper-draft decision (`spec_gate_deeper_p`).
#[inline]
#[must_use]
pub fn spec_gate_deeper_p(
    gate: &ConfidenceSpecGate,
    current_draft_probs: &[f64],
    next_draft_prob: f64,
    max_m: usize,
) -> bool {
    gate.spec_gate_deeper_p(current_draft_probs, next_draft_prob, max_m)
}

/// `0-FLOP` GBNF forced-span draft source composable with `PromptLookup`, `1L MTP`, and `SAM`.
#[derive(Debug, Clone)]
pub struct GbnfDraftSource {
    controller: GbnfDraftController,
    max_span_bytes: usize,
}

impl GbnfDraftSource {
    #[must_use]
    pub fn new(grammar: GbnfGrammar, arm_mode: GbnfArmMode) -> Self {
        Self {
            controller: GbnfDraftController::new(grammar, arm_mode),
            max_span_bytes: 256,
        }
    }

    #[must_use]
    pub fn controller(&self) -> &GbnfDraftController {
        &self.controller
    }

    #[must_use]
    pub fn controller_mut(&mut self) -> &mut GbnfDraftController {
        &mut self.controller
    }

    pub fn observe_committed_bytes(&mut self, bytes: &[u8]) {
        self.controller.observe_committed_bytes(bytes);
    }

    pub fn record_draft_verification(&mut self, proposed: usize, accepted: usize) {
        self.controller.record_draft_verification(proposed, accepted);
    }

    #[must_use]
    pub fn propose_tokens<F>(&self, max_tokens: usize, match_prefix: F) -> Vec<u32>
    where
        F: FnMut(&[u8]) -> Option<(u32, usize)>,
    {
        self.controller
            .propose_draft_tokens(max_tokens, self.max_span_bytes, match_prefix)
    }
}

/// Active draft source in the v4.0 composite cascade (`GBNF` -> `PromptLookup` -> `1L MTP` -> `SAM`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CompositeDraftKind {
    #[default]
    DisabledM1,
    /// `0-FLOP` byte-level GBNF-PDA forced deterministic span (`M25`).
    GbnfForcedSpan,
    PromptLookupNgram,
    Native1LMtp,
    SuffixAutomatonSam,
}

/// Zero-allocation composite draft proposal gated by [`SpeculativeMissGate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CompositeDraftProposal {
    pub source: CompositeDraftKind,
    pub tokens: [u32; SPEC_GATE_MAX_WIDTH - 1],
    pub len: usize,
    pub effective_max_m: usize,
}

impl CompositeDraftProposal {
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u32] {
        &self.tokens[..self.len]
    }
}

/// Compose `GbnfDraftSource` (`0-FLOP`) ahead of a fallback draft proposal under
/// [`SpeculativeMissGate`] residency capping (`<0.78 => M<=2`, `<0.60 => M=1`).
#[must_use]
pub fn compose_gbnf_or_fallback_drafts<F>(
    requested_m: usize,
    miss_gate: &SpeculativeMissGate,
    gbnf_source: Option<&GbnfDraftSource>,
    match_prefix: F,
    fallback_source: CompositeDraftKind,
    fallback_tokens: &[u32],
) -> CompositeDraftProposal
where
    F: FnMut(&[u8]) -> Option<(u32, usize)>,
{
    let effective_m = miss_gate.max_verify_width(requested_m);
    let max_draft = effective_m.saturating_sub(1);
    if max_draft == 0 {
        return CompositeDraftProposal {
            effective_max_m: 1,
            ..CompositeDraftProposal::default()
        };
    }

    if let Some(gbnf) = gbnf_source {
        let gbnf_toks = gbnf.propose_tokens(max_draft, match_prefix);
        if !gbnf_toks.is_empty() {
            let mut tokens = [0u32; SPEC_GATE_MAX_WIDTH - 1];
            let count = gbnf_toks.len().min(max_draft);
            tokens[..count].copy_from_slice(&gbnf_toks[..count]);
            return CompositeDraftProposal {
                source: CompositeDraftKind::GbnfForcedSpan,
                tokens,
                len: count,
                effective_max_m: effective_m,
            };
        }
    }

    let count = fallback_tokens.len().min(max_draft);
    let mut tokens = [0u32; SPEC_GATE_MAX_WIDTH - 1];
    tokens[..count].copy_from_slice(&fallback_tokens[..count]);
    CompositeDraftProposal {
        source: if count > 0 {
            fallback_source
        } else {
            CompositeDraftKind::DisabledM1
        },
        tokens,
        len: count,
        effective_max_m: effective_m,
    }
}

/// Zero-allocation auxiliary/fallback draft proposal combining [`SpeculativeMissGate`],
/// [`ConfidenceSpecGate`], and [`PromptLookupRing`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct AuxPromptLookupProposal {
    pub source: CompositeDraftKind,
    pub tokens: [u32; SPEC_GATE_MAX_WIDTH - 1],
    /// Calibrated predicted-acceptance priors for [`ConfidenceSpecGate`] width scheduling ONLY
    /// (MUST NOT replace `PointMass` `q = 1.0` in `T > 0` rejection verification).
    pub draft_probs: [f64; SPEC_GATE_MAX_WIDTH - 1],
    pub len: usize,
    pub matched_ngram_len: usize,
    pub effective_max_m: usize,
    pub scheduled_m: usize,
}

impl AuxPromptLookupProposal {
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u32] {
        &self.tokens[..self.len]
    }

    #[inline]
    #[must_use]
    pub fn probs_slice(&self) -> &[f64] {
        &self.draft_probs[..self.len]
    }
}

/// Connect [`SpeculativeMissGate`], [`ConfidenceSpecGate`], and [`PromptLookupRing`] so
/// `PromptLookupRing` acts as a zero-VRAM auxiliary/fallback drafter whenever primary drafters
/// (`GBNF` / `1L MTP` / `SAM`) yield `0` tokens or are gated off.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn compose_spec_gate_with_prompt_lookup(
    requested_m: usize,
    miss_gate: &SpeculativeMissGate,
    confidence_gate: &ConfidenceSpecGate,
    prompt_lookup: &PromptLookupRing,
    min_ngram: usize,
    primary_source: CompositeDraftKind,
    primary_tokens: &[u32],
    primary_probs: &[f64],
) -> AuxPromptLookupProposal {
    let effective_max_m = miss_gate.max_verify_width(requested_m);
    let max_draft = effective_max_m.saturating_sub(1);
    if max_draft == 0 {
        return AuxPromptLookupProposal {
            effective_max_m: 1,
            scheduled_m: 1,
            ..AuxPromptLookupProposal::default()
        };
    }

    let mut tokens = [0u32; SPEC_GATE_MAX_WIDTH - 1];
    let mut draft_probs = [0.0f64; SPEC_GATE_MAX_WIDTH - 1];
    let (source, raw_len, matched_ngram_len) =
        if primary_source != CompositeDraftKind::DisabledM1 && !primary_tokens.is_empty() {
            let count = primary_tokens.len().min(max_draft);
            tokens[..count].copy_from_slice(&primary_tokens[..count]);
            for j in 0..count {
                let p = primary_probs.get(j).copied().filter(|v| v.is_finite());
                draft_probs[j] = match p {
                    Some(v) => v.clamp(0.0, 1.0),
                    None if primary_source == CompositeDraftKind::GbnfForcedSpan => 0.98,
                    None => (0.72 * 0.80_f64.powi(j as i32)).clamp(0.05, 0.96),
                };
            }
            (primary_source, count, 0usize)
        } else {
            let pl = prompt_lookup.propose_with_confidence(min_ngram, max_draft);
            if pl.len == 0 {
                return AuxPromptLookupProposal {
                    effective_max_m,
                    scheduled_m: 1,
                    ..AuxPromptLookupProposal::default()
                };
            }
            let count = pl.len.min(max_draft);
            tokens[..count].copy_from_slice(&pl.tokens[..count]);
            draft_probs[..count].copy_from_slice(&pl.probs[..count]);
            (
                CompositeDraftKind::PromptLookupNgram,
                count,
                pl.matched_ngram_len,
            )
        };

    let scheduled_m = confidence_gate
        .spec_gate_pick_p(&draft_probs[..raw_len], effective_max_m)
        .clamp(1, effective_max_m);
    let final_len = raw_len.min(scheduled_m.saturating_sub(1));
    if final_len == 0 {
        return AuxPromptLookupProposal {
            effective_max_m,
            scheduled_m: 1,
            ..AuxPromptLookupProposal::default()
        };
    }

    AuxPromptLookupProposal {
        source,
        tokens,
        draft_probs,
        len: final_len,
        matched_ngram_len,
        effective_max_m,
        scheduled_m: final_len + 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::speculation_sampling::argmax_probs_f64;

    #[test]
    fn test_speculative_miss_gate_078_and_060_transitions() {
        let mut gate = SpeculativeMissGate::with_initial_and_alpha(0.95, 1.0);
        assert_eq!(gate.max_verify_width(8), 8);
        assert!(gate.allows_block_drafter());

        // Drop below 0.78 -> cap M = 2 (never B >= 4 on cold slab!).
        gate.observe_ratio(0.77);
        assert_eq!(gate.max_verify_width(8), 2);
        assert_eq!(gate.max_verify_width(4), 2);
        assert!(!gate.allows_block_drafter());

        // Drop below 0.60 -> cap M = 1 (fail-closed off).
        gate.observe_ratio(0.59);
        assert_eq!(gate.max_verify_width(8), 1);
        assert_eq!(gate.max_verify_width(2), 1);

        // NaN fails closed to M = 1.
        gate.observe_ratio(f64::NAN);
        assert_eq!(gate.max_verify_width(8), 1);

        // Recover >= 0.78 -> uncapped.
        gate.observe_ratio(0.85);
        assert_eq!(gate.max_verify_width(8), 8);
        assert!(gate.allows_block_drafter());
    }

    #[test]
    fn test_confidence_spec_gate_10_bin_calibration_and_64_forward_t1_probe() {
        let mut gate = ConfidenceSpecGate::new();
        // Establish T(1) = 1.0 ms and T(4) = 1.25 ms.
        gate.observe_forward(&[], 0, 1, 1.0);
        gate.observe_forward(&[0.95, 0.92, 0.90], 3, 4, 1.25);

        // High-confidence drafts pick M = 4 and deeper returns true.
        assert_eq!(spec_gate_pick_p(&gate, &[0.95, 0.95, 0.95], 4), 4);
        assert!(spec_gate_deeper_p(&gate, &[0.95], 0.95, 4));

        // Low-confidence drafts stay at M = 1 and deeper returns false.
        assert_eq!(spec_gate_pick_p(&gate, &[0.05, 0.05, 0.05], 4), 1);
        assert!(!spec_gate_deeper_p(&gate, &[0.05], 0.05, 4));

        // Train bin 8 (0.8..0.9) to be systematically overconfident (0% accepted) -> gate adapts downward.
        for _ in 0..24 {
            gate.observe_forward(&[0.85], 0, 2, 1.20);
        }
        assert!(gate.calibrated_accept_prob(0.85) < 0.20);
        assert_eq!(spec_gate_pick_p(&gate, &[0.85, 0.85, 0.85], 4), 1);

        // Advance until 64 speculative forwards have elapsed since last M=1 probe -> forces M=1 probe!
        while gate.forwards_since_t1_probe() < SPEC_T1_PROBE_INTERVAL {
            gate.observe_forward(&[0.95], 1, 2, 1.05);
        }
        assert!(gate.needs_t1_probe());
        assert_eq!(spec_gate_pick_p(&gate, &[0.95, 0.95, 0.95], 4), 1);
        assert!(!spec_gate_deeper_p(&gate, &[0.95], 0.95, 4));

        // Executing the M=1 probe resets the counter and re-enables multi-token speculation.
        gate.observe_forward(&[], 0, 1, 1.0);
        assert!(!gate.needs_t1_probe());
        assert_eq!(spec_gate_pick_p(&gate, &[0.95, 0.95, 0.95], 4), 4);
    }

    #[test]
    fn test_gbnf_draft_source_composition_and_lossless_greedy_parity() {
        let g = GbnfGrammar::parse(r#"root ::= "{\"ok\":true}""#).expect("grammar");
        let mut gbnf = GbnfDraftSource::new(g, GbnfArmMode::Immediate);
        let vocab: &[&[u8]] = &[b"{", b"\"ok\"", b":", b"true", b"}", b"false"];
        let matcher = |rem: &[u8]| -> Option<(u32, usize)> {
            vocab
                .iter()
                .enumerate()
                .filter(|(_, piece)| rem.starts_with(piece))
                .max_by_key(|(_, piece)| piece.len())
                .map(|(id, piece)| (id as u32, piece.len()))
        };

        let miss_gate = SpeculativeMissGate::new();
        let prop = compose_gbnf_or_fallback_drafts(
            8,
            &miss_gate,
            Some(&gbnf),
            matcher,
            CompositeDraftKind::Native1LMtp,
            &[5, 5],
        );
        assert_eq!(prop.source, CompositeDraftKind::GbnfForcedSpan);
        assert_eq!(prop.as_slice(), &[0, 1, 2, 3, 4]);

        // Lossless greedy parity: target disagrees at pos 3 (`5`="false") -> emitted matches exact argmax [0,1,2,5].
        let probs: [&[f64]; 5] = [
            &[0.9, 0.02, 0.02, 0.02, 0.02, 0.02],
            &[0.02, 0.9, 0.02, 0.02, 0.02, 0.02],
            &[0.02, 0.02, 0.9, 0.02, 0.02, 0.02],
            &[0.02, 0.02, 0.02, 0.02, 0.02, 0.9],
            &[0.02, 0.02, 0.02, 0.02, 0.9, 0.02],
        ];
        let mut emitted = Vec::new();
        let mut accepted = 0usize;
        for (j, &d_tok) in prop.as_slice().iter().enumerate() {
            let t_tok = argmax_probs_f64(probs[j]) as u32;
            emitted.push(t_tok);
            if d_tok != t_tok {
                break;
            }
            accepted += 1;
        }
        assert_eq!(accepted, 3);
        assert_eq!(emitted, vec![0, 1, 2, 5]);

        // Feed committed bytes and verify fallback to MTP when GBNF shuts off.
        gbnf.observe_committed_bytes(b"{\"ok\":false");
        gbnf.record_draft_verification(8, 2);
        assert!(gbnf.controller().is_shutoff());
        let fallback = compose_gbnf_or_fallback_drafts(
            4,
            &miss_gate,
            Some(&gbnf),
            matcher,
            CompositeDraftKind::Native1LMtp,
            &[1, 2, 3],
        );
        assert_eq!(fallback.source, CompositeDraftKind::Native1LMtp);
        assert_eq!(fallback.as_slice(), &[1, 2, 3]);
    }
}
