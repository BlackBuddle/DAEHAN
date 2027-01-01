#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Opt-in `DFlash2` block speculative drafter (`M26`, `M = 4..=7`, `#![forbid(unsafe_code)]`,
//! air-gapped with zero network I/O, `0` external crates):
//! - `DFlash2Config` with `target_layer_ids`, `TargetHiddenReduction::{NextLayerMix, StreamSum}`,
//!   and validated `block_size in 4..=7`.
//! - Strict context-tap validation (layer IDs, hidden dimension, finite values).
//! - 2-tap conditional causal convolution block (`DFlash2CondConvBlock`).
//! - 16-candidate predecessor-scored selector (`select_best_candidate_16`).
//! - Automatic zero-compute bypass via [`SpeculativeMissGate`] whenever rolling VRAM slab hit
//!   ratio drops below `0.78` (Poison-Pill Ban #6).

use core::fmt;

use daehan_core::{SpeculativeMissGate, SLAB_MISS_GATE_WARN_RATIO};

/// Minimum supported `DFlash2` draft block size (`M = 4`).
pub const DFLASH2_MIN_BLOCK_SIZE: usize = 4;
/// Maximum supported `DFlash2` draft block size (`M = 7`).
pub const DFLASH2_MAX_BLOCK_SIZE: usize = 7;
/// Candidate pool width for the predecessor-scored block selector.
pub const DFLASH2_NUM_CANDIDATES: usize = 16;
/// Causal convolution tap count (`tap0` previous + `tap1` current).
pub const DFLASH2_CONV_TAPS: usize = 2;
/// Maximum number of target model layers tapped simultaneously.
pub const DFLASH2_MAX_TARGET_TAPS: usize = 16;

/// Target hidden-state reduction mode across tapped model layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TargetHiddenReduction {
    /// Weighted linear mix emphasizing deeper (next-layer) target taps.
    #[default]
    NextLayerMix,
    /// Normalized residual stream sum (`sum(h_l) / sqrt(K)`) across all tapped layers.
    StreamSum,
}

/// Fail-closed validation and execution errors for `DFlash2`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DFlash2Error {
    InvalidBlockSize { actual: usize, min: usize, max: usize },
    InvalidTargetLayers(String),
    InvalidHiddenDim(usize),
    InvalidDraftVocabSize(usize),
    TapLayerMismatch { expected: Vec<usize>, actual: Vec<usize> },
    TapDimMismatch { layer_id: usize, expected: usize, actual: usize },
    NonFiniteInput(&'static str),
    InvalidConvWeights { expected_dim: usize },
    InvalidCandidates(String),
}

impl fmt::Display for DFlash2Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBlockSize { actual, min, max } => {
                write!(f, "DFlash2 block_size={actual} outside [{min}, {max}]")
            }
            Self::InvalidTargetLayers(msg) => write!(f, "invalid DFlash2 target_layer_ids: {msg}"),
            Self::InvalidHiddenDim(d) => write!(f, "invalid DFlash2 hidden_dim={d}"),
            Self::InvalidDraftVocabSize(v) => write!(f, "invalid DFlash2 draft_vocab_size={v}"),
            Self::TapLayerMismatch { expected, actual } => {
                write!(
                    f,
                    "DFlash2 context tap layers {actual:?} do not match configured {expected:?}"
                )
            }
            Self::TapDimMismatch {
                layer_id,
                expected,
                actual,
            } => write!(
                f,
                "DFlash2 tap layer {layer_id} dim mismatch: expected {expected}, got {actual}"
            ),
            Self::NonFiniteInput(field) => write!(f, "DFlash2 non-finite value in {field}"),
            Self::InvalidConvWeights { expected_dim } => {
                write!(f, "DFlash2 conv block weights must match hidden_dim={expected_dim}")
            }
            Self::InvalidCandidates(msg) => write!(f, "invalid DFlash2 candidates: {msg}"),
        }
    }
}

impl std::error::Error for DFlash2Error {}

/// Opt-in configuration for the `DFlash2` block speculative drafter (`M = 4..=7`).
#[derive(Debug, Clone, PartialEq)]
pub struct DFlash2Config {
    /// Strictly opt-in (`false` by default).
    pub enabled: bool,
    /// Target model layer indices tapped for conditional draft context.
    pub target_layer_ids: Vec<usize>,
    /// Reduction strategy combining tapped target layer hidden states.
    pub target_hidden_reduction: TargetHiddenReduction,
    /// Draft block length (`M in 4..=7`).
    pub block_size: usize,
    /// Model hidden dimension (`D`).
    pub hidden_dim: usize,
    /// Active draft vocabulary size.
    pub draft_vocab_size: usize,
    /// Minimum rolling VRAM slab hit ratio required to run block drafting (`>= 0.78`).
    pub min_slab_hit_ratio: f64,
}

impl Default for DFlash2Config {
    fn default() -> Self {
        Self {
            enabled: false,
            target_layer_ids: vec![8, 16, 24, 32],
            target_hidden_reduction: TargetHiddenReduction::NextLayerMix,
            block_size: DFLASH2_MIN_BLOCK_SIZE,
            hidden_dim: 2048,
            draft_vocab_size: 16_000,
            min_slab_hit_ratio: SLAB_MISS_GATE_WARN_RATIO,
        }
    }
}

impl DFlash2Config {
    /// Validate configuration fail-closed against the loaded target model's layer count.
    pub fn validate(&self, num_model_layers: usize) -> Result<(), DFlash2Error> {
        if !(DFLASH2_MIN_BLOCK_SIZE..=DFLASH2_MAX_BLOCK_SIZE).contains(&self.block_size) {
            return Err(DFlash2Error::InvalidBlockSize {
                actual: self.block_size,
                min: DFLASH2_MIN_BLOCK_SIZE,
                max: DFLASH2_MAX_BLOCK_SIZE,
            });
        }
        if self.hidden_dim == 0 {
            return Err(DFlash2Error::InvalidHiddenDim(self.hidden_dim));
        }
        if self.draft_vocab_size == 0 {
            return Err(DFlash2Error::InvalidDraftVocabSize(self.draft_vocab_size));
        }
        if self.target_layer_ids.is_empty() || self.target_layer_ids.len() > DFLASH2_MAX_TARGET_TAPS
        {
            return Err(DFlash2Error::InvalidTargetLayers(format!(
                "must contain 1..={DFLASH2_MAX_TARGET_TAPS} layer IDs"
            )));
        }
        let mut prev: Option<usize> = None;
        for &lid in &self.target_layer_ids {
            if lid >= num_model_layers {
                return Err(DFlash2Error::InvalidTargetLayers(format!(
                    "layer_id {lid} >= num_model_layers ({num_model_layers})"
                )));
            }
            if let Some(p) = prev {
                if lid <= p {
                    return Err(DFlash2Error::InvalidTargetLayers(
                        "target_layer_ids must be strictly ascending and unique".to_owned(),
                    ));
                }
            }
            prev = Some(lid);
        }
        if !self.min_slab_hit_ratio.is_finite()
            || self.min_slab_hit_ratio < SLAB_MISS_GATE_WARN_RATIO
            || self.min_slab_hit_ratio > 1.0
        {
            return Err(DFlash2Error::NonFiniteInput("min_slab_hit_ratio"));
        }
        Ok(())
    }
}

/// Borrowed hidden-state slice tapped from one target transformer layer.
#[derive(Debug, Clone, Copy)]
pub struct TargetLayerTap<'a> {
    pub layer_id: usize,
    pub hidden: &'a [f32],
}

/// Validate target-layer context taps and reduce them into a single `hidden_dim` context vector.
pub fn validate_and_reduce_context_taps(
    config: &DFlash2Config,
    taps: &[TargetLayerTap<'_>],
) -> Result<Vec<f32>, DFlash2Error> {
    let actual_ids: Vec<usize> = taps.iter().map(|t| t.layer_id).collect();
    if actual_ids != config.target_layer_ids {
        return Err(DFlash2Error::TapLayerMismatch {
            expected: config.target_layer_ids.clone(),
            actual: actual_ids,
        });
    }
    let dim = config.hidden_dim;
    for tap in taps {
        if tap.hidden.len() != dim {
            return Err(DFlash2Error::TapDimMismatch {
                layer_id: tap.layer_id,
                expected: dim,
                actual: tap.hidden.len(),
            });
        }
        if tap.hidden.iter().any(|v| !v.is_finite()) {
            return Err(DFlash2Error::NonFiniteInput("target_layer_tap"));
        }
    }

    let k = taps.len();
    let mut reduced = vec![0.0f32; dim];
    match config.target_hidden_reduction {
        TargetHiddenReduction::NextLayerMix => {
            // Linearly increasing depth weights w_i = (i + 1) / sum(1..=K) favoring deeper taps.
            let denom = ((k * (k + 1)) as f32) * 0.5;
            for (idx, tap) in taps.iter().enumerate() {
                let w = ((idx + 1) as f32) / denom;
                for (dst, &src) in reduced.iter_mut().zip(tap.hidden.iter()) {
                    *dst += w * src;
                }
            }
        }
        TargetHiddenReduction::StreamSum => {
            let inv_sqrt_k = 1.0f32 / (k as f32).sqrt();
            for tap in taps {
                for (dst, &src) in reduced.iter_mut().zip(tap.hidden.iter()) {
                    *dst += src * inv_sqrt_k;
                }
            }
        }
    }
    Ok(reduced)
}

/// 2-tap causal conditional convolution block (`DFlash2` draft mixer).
#[derive(Debug, Clone, PartialEq)]
pub struct DFlash2CondConvBlock {
    pub hidden_dim: usize,
    pub tap0_weights: Vec<f32>,
    pub tap1_weights: Vec<f32>,
    pub cond_gate_weights: Vec<f32>,
    pub bias: Vec<f32>,
}

impl DFlash2CondConvBlock {
    /// Construct an identity-safe deterministic default 2-tap conditional conv block for `hidden_dim`.
    pub fn identity_like(hidden_dim: usize) -> Result<Self, DFlash2Error> {
        if hidden_dim == 0 {
            return Err(DFlash2Error::InvalidHiddenDim(hidden_dim));
        }
        Ok(Self {
            hidden_dim,
            tap0_weights: vec![0.25; hidden_dim],
            tap1_weights: vec![0.75; hidden_dim],
            cond_gate_weights: vec![0.5; hidden_dim],
            bias: vec![0.0; hidden_dim],
        })
    }

    pub fn validate(&self) -> Result<(), DFlash2Error> {
        let d = self.hidden_dim;
        if d == 0
            || self.tap0_weights.len() != d
            || self.tap1_weights.len() != d
            || self.cond_gate_weights.len() != d
            || self.bias.len() != d
        {
            return Err(DFlash2Error::InvalidConvWeights { expected_dim: d });
        }
        let all_finite = self
            .tap0_weights
            .iter()
            .chain(self.tap1_weights.iter())
            .chain(self.cond_gate_weights.iter())
            .chain(self.bias.iter())
            .all(|v| v.is_finite());
        if !all_finite {
            return Err(DFlash2Error::NonFiniteInput("cond_conv_weights"));
        }
        Ok(())
    }

    /// Execute the 2-tap conditional causal convolution over `block_size` draft slots.
    ///
    /// - `slot_inputs`: `block_size` vectors of length `hidden_dim`.
    /// - `prev_boundary`: predecessor hidden state (`t = -1`) of length `hidden_dim`.
    /// - `reduced_context`: tapped target hidden reduction of length `hidden_dim`.
    pub fn forward_block(
        &self,
        slot_inputs: &[Vec<f32>],
        prev_boundary: &[f32],
        reduced_context: &[f32],
    ) -> Result<Vec<Vec<f32>>, DFlash2Error> {
        self.validate()?;
        let d = self.hidden_dim;
        if prev_boundary.len() != d || reduced_context.len() != d {
            return Err(DFlash2Error::InvalidConvWeights { expected_dim: d });
        }
        if prev_boundary.iter().any(|v| !v.is_finite())
            || reduced_context.iter().any(|v| !v.is_finite())
        {
            return Err(DFlash2Error::NonFiniteInput("conv_boundary_or_context"));
        }

        // Precompute sigmoid context modulation gate once across the draft block.
        let mut cond_gate = vec![0.0f32; d];
        for i in 0..d {
            let z = (self.cond_gate_weights[i] * reduced_context[i]).clamp(-20.0, 20.0);
            cond_gate[i] = 1.0 / (1.0 + (-z).exp());
        }

        let mut outputs = Vec::with_capacity(slot_inputs.len());
        for (pos, cur) in slot_inputs.iter().enumerate() {
            if cur.len() != d {
                return Err(DFlash2Error::InvalidConvWeights { expected_dim: d });
            }
            if cur.iter().any(|v| !v.is_finite()) {
                return Err(DFlash2Error::NonFiniteInput("conv_slot_input"));
            }
            let prev = if pos == 0 {
                prev_boundary
            } else {
                &slot_inputs[pos - 1]
            };
            let mut out = vec![0.0f32; d];
            for i in 0..d {
                let conv =
                    self.tap0_weights[i] * prev[i] + self.tap1_weights[i] * cur[i] + self.bias[i];
                out[i] = cur[i] + cond_gate[i] * conv;
            }
            outputs.push(out);
        }
        Ok(outputs)
    }
}

/// One of up to `16` candidate draft blocks evaluated by the predecessor-scored selector.
#[derive(Debug, Clone, PartialEq)]
pub struct DFlash2Candidate {
    /// Draft token IDs (must match `block_size`).
    pub tokens: Vec<u32>,
    /// Per-token draft probabilities in `(0, 1]`.
    pub probs: Vec<f64>,
    /// Predecessor continuity score (e.g. bigram / transition log-affinity with committed token).
    pub predecessor_score: f32,
    /// Optional hidden alignment score against the 2-tap conditional conv output.
    pub context_alignment: f32,
}

/// Winning candidate selected from the `16`-candidate pool.
#[derive(Debug, Clone, PartialEq)]
pub struct SelectedDFlash2Candidate {
    pub candidate_index: usize,
    pub combined_score: f64,
    pub tokens: Vec<u32>,
    pub probs: Vec<f64>,
}

/// Deterministically score up to `16` candidate draft blocks using predecessor continuity,
/// conditional-conv context alignment, and cumulative draft log-probability.
pub fn select_best_candidate_16(
    candidates: &[DFlash2Candidate],
    block_size: usize,
    draft_vocab_size: usize,
) -> Result<SelectedDFlash2Candidate, DFlash2Error> {
    if candidates.is_empty() || candidates.len() > DFLASH2_NUM_CANDIDATES {
        return Err(DFlash2Error::InvalidCandidates(format!(
            "candidate count {} must be in 1..={DFLASH2_NUM_CANDIDATES}",
            candidates.len()
        )));
    }
    let mut best_idx: Option<usize> = None;
    let mut best_score = f64::NEG_INFINITY;

    for (idx, cand) in candidates.iter().enumerate() {
        if cand.tokens.len() != block_size || cand.probs.len() != block_size {
            return Err(DFlash2Error::InvalidCandidates(format!(
                "candidate[{idx}] token/prob len mismatch for block_size={block_size}"
            )));
        }
        if !cand.predecessor_score.is_finite() || !cand.context_alignment.is_finite() {
            return Err(DFlash2Error::NonFiniteInput("candidate_score"));
        }
        if cand.tokens.iter().any(|&t| (t as usize) >= draft_vocab_size) {
            return Err(DFlash2Error::InvalidCandidates(format!(
                "candidate[{idx}] contains token_id >= draft_vocab_size ({draft_vocab_size})"
            )));
        }
        let mut log_p_sum = 0.0f64;
        for &p in &cand.probs {
            if !p.is_finite() || p <= 0.0 || p > 1.0 {
                return Err(DFlash2Error::NonFiniteInput("candidate_prob"));
            }
            log_p_sum += p.ln();
        }
        let mean_log_p = log_p_sum / (block_size as f64);
        let score =
            f64::from(cand.predecessor_score) + 0.5 * f64::from(cand.context_alignment) + mean_log_p;
        if score.is_finite() && (best_idx.is_none() || score > best_score) {
            best_score = score;
            best_idx = Some(idx);
        }
    }

    let winner_idx = best_idx
        .ok_or_else(|| DFlash2Error::InvalidCandidates("no finite candidate available".to_owned()))?;
    let winner = &candidates[winner_idx];
    Ok(SelectedDFlash2Candidate {
        candidate_index: winner_idx,
        combined_score: best_score,
        tokens: winner.tokens.clone(),
        probs: winner.probs.clone(),
    })
}

/// Reason `DFlash2` bypassed block drafting on the current step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DFlash2BypassReason {
    /// `DFlash2Config::enabled` is `false` (strict opt-in).
    OptInDisabled,
    /// Rolling VRAM slab hit ratio dropped below `min_slab_hit_ratio` (`< 0.78`).
    ColdSlabMissGate { hit_ratio: f64, capped_m: usize },
}

/// Outcome of one [`DFlash2BlockDrafter::propose_block`] invocation.
#[derive(Debug, Clone, PartialEq)]
pub enum DFlash2DraftOutcome {
    Bypassed(DFlash2BypassReason),
    Proposed {
        selected: SelectedDFlash2Candidate,
        reduced_context_l2: f32,
        conv_outputs: Vec<Vec<f32>>,
        effective_width_m: usize,
    },
}

/// Opt-in `DFlash2` block drafter (`M = 4..=7`) coupled directly to [`SpeculativeMissGate`].
#[derive(Debug, Clone)]
pub struct DFlash2BlockDrafter {
    config: DFlash2Config,
    conv_block: DFlash2CondConvBlock,
}

impl DFlash2BlockDrafter {
    pub fn new(
        config: DFlash2Config,
        num_model_layers: usize,
        conv_block: DFlash2CondConvBlock,
    ) -> Result<Self, DFlash2Error> {
        config.validate(num_model_layers)?;
        if conv_block.hidden_dim != config.hidden_dim {
            return Err(DFlash2Error::InvalidConvWeights {
                expected_dim: config.hidden_dim,
            });
        }
        conv_block.validate()?;
        Ok(Self { config, conv_block })
    }

    #[inline]
    #[must_use]
    pub const fn config(&self) -> &DFlash2Config {
        &self.config
    }

    /// Propose a `DFlash2` draft block (`M = 4..=7`) or bypass immediately with zero compute when
    /// disabled or when [`SpeculativeMissGate`] reports a cold VRAM slab (`hit_ratio < 0.78`).
    pub fn propose_block(
        &self,
        miss_gate: &SpeculativeMissGate,
        taps: &[TargetLayerTap<'_>],
        slot_inputs: &[Vec<f32>],
        prev_boundary: &[f32],
        candidates: &[DFlash2Candidate],
    ) -> Result<DFlash2DraftOutcome, DFlash2Error> {
        if !self.config.enabled {
            return Ok(DFlash2DraftOutcome::Bypassed(
                DFlash2BypassReason::OptInDisabled,
            ));
        }
        let hit_ratio = miss_gate.rolling_hit_ratio();
        if !miss_gate.allows_block_drafter() || hit_ratio < self.config.min_slab_hit_ratio {
            return Ok(DFlash2DraftOutcome::Bypassed(
                DFlash2BypassReason::ColdSlabMissGate {
                    hit_ratio,
                    capped_m: miss_gate.max_verify_width(self.config.block_size),
                },
            ));
        }
        if slot_inputs.len() != self.config.block_size {
            return Err(DFlash2Error::InvalidBlockSize {
                actual: slot_inputs.len(),
                min: self.config.block_size,
                max: self.config.block_size,
            });
        }

        let reduced = validate_and_reduce_context_taps(&self.config, taps)?;
        let reduced_context_l2 = reduced
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt() as f32;
        let conv_outputs = self
            .conv_block
            .forward_block(slot_inputs, prev_boundary, &reduced)?;
        let selected =
            select_best_candidate_16(candidates, self.config.block_size, self.config.draft_vocab_size)?;

        Ok(DFlash2DraftOutcome::Proposed {
            selected,
            reduced_context_l2,
            conv_outputs,
            effective_width_m: self.config.block_size + 1,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_config(enabled: bool, reduction: TargetHiddenReduction) -> DFlash2Config {
        DFlash2Config {
            enabled,
            target_layer_ids: vec![2, 6, 10],
            target_hidden_reduction: reduction,
            block_size: 4,
            hidden_dim: 4,
            draft_vocab_size: 1024,
            min_slab_hit_ratio: SLAB_MISS_GATE_WARN_RATIO,
        }
    }

    fn make_16_candidates(block_size: usize, winner_idx: usize) -> Vec<DFlash2Candidate> {
        (0..DFLASH2_NUM_CANDIDATES)
            .map(|i| DFlash2Candidate {
                tokens: (0..block_size).map(|k| (i * 10 + k) as u32).collect(),
                probs: vec![if i == winner_idx { 0.92 } else { 0.45 }; block_size],
                predecessor_score: if i == winner_idx { 1.8 } else { 0.2 },
                context_alignment: if i == winner_idx { 0.9 } else { 0.1 },
            })
            .collect()
    }

    #[test]
    fn test_dflash2_config_and_context_tap_validation() {
        let mut bad_block = sample_config(true, TargetHiddenReduction::NextLayerMix);
        bad_block.block_size = 3;
        assert!(matches!(
            bad_block.validate(16),
            Err(DFlash2Error::InvalidBlockSize { actual: 3, .. })
        ));
        bad_block.block_size = 8;
        assert!(matches!(
            bad_block.validate(16),
            Err(DFlash2Error::InvalidBlockSize { actual: 8, .. })
        ));

        let mut bad_layers = sample_config(true, TargetHiddenReduction::StreamSum);
        bad_layers.target_layer_ids = vec![6, 2]; // unsorted
        assert!(matches!(
            bad_layers.validate(16),
            Err(DFlash2Error::InvalidTargetLayers(_))
        ));

        // Both NextLayerMix and StreamSum reduce taps cleanly and reject wrong layer IDs or NaN.
        let cfg_mix = sample_config(true, TargetHiddenReduction::NextLayerMix);
        let h0 = [1.0f32, 0.0, 0.0, 0.0];
        let h1 = [2.0f32, 0.0, 0.0, 0.0];
        let h2 = [3.0f32, 0.0, 0.0, 0.0];
        let taps = [
            TargetLayerTap { layer_id: 2, hidden: &h0 },
            TargetLayerTap { layer_id: 6, hidden: &h1 },
            TargetLayerTap { layer_id: 10, hidden: &h2 },
        ];
        let mix = validate_and_reduce_context_taps(&cfg_mix, &taps).expect("mix");
        // Weighted mix = (1*1 + 2*2 + 3*3) / 6 = 14/6
        assert!((mix[0] - (14.0 / 6.0)).abs() < 1e-5);

        let cfg_sum = sample_config(true, TargetHiddenReduction::StreamSum);
        let sum = validate_and_reduce_context_taps(&cfg_sum, &taps).expect("sum");
        assert!((sum[0] - (6.0 / 3.0f32.sqrt())).abs() < 1e-5);

        let nan_h = [f32::NAN, 0.0, 0.0, 0.0];
        let bad_taps = [
            TargetLayerTap { layer_id: 2, hidden: &nan_h },
            TargetLayerTap { layer_id: 6, hidden: &h1 },
            TargetLayerTap { layer_id: 10, hidden: &h2 },
        ];
        assert!(matches!(
            validate_and_reduce_context_taps(&cfg_mix, &bad_taps),
            Err(DFlash2Error::NonFiniteInput(_))
        ));
    }

    #[test]
    fn test_dflash2_opt_in_bypass_and_cold_slab_miss_gate_and_16_candidate_selection() {
        let h = [0.5f32; 4];
        let taps = [
            TargetLayerTap { layer_id: 2, hidden: &h },
            TargetLayerTap { layer_id: 6, hidden: &h },
            TargetLayerTap { layer_id: 10, hidden: &h },
        ];
        let slot_inputs = vec![vec![0.25f32; 4]; 4];
        let prev = [0.1f32; 4];
        let cands = make_16_candidates(4, 11);

        // 1. Default opt-in disabled -> bypasses with zero work.
        let disabled_drafter = DFlash2BlockDrafter::new(
            sample_config(false, TargetHiddenReduction::NextLayerMix),
            16,
            DFlash2CondConvBlock::identity_like(4).unwrap(),
        )
        .unwrap();
        let warm_gate = SpeculativeMissGate::with_initial_and_alpha(0.92, 1.0);
        assert_eq!(
            disabled_drafter
                .propose_block(&warm_gate, &taps, &slot_inputs, &prev, &cands)
                .unwrap(),
            DFlash2DraftOutcome::Bypassed(DFlash2BypassReason::OptInDisabled)
        );

        // 2. Enabled + warm slab (>= 0.78) -> runs 2-tap conv & picks winning candidate 11 of 16.
        let enabled_drafter = DFlash2BlockDrafter::new(
            sample_config(true, TargetHiddenReduction::NextLayerMix),
            16,
            DFlash2CondConvBlock::identity_like(4).unwrap(),
        )
        .unwrap();
        let proposed = enabled_drafter
            .propose_block(&warm_gate, &taps, &slot_inputs, &prev, &cands)
            .unwrap();
        match proposed {
            DFlash2DraftOutcome::Proposed {
                selected,
                conv_outputs,
                effective_width_m,
                ..
            } => {
                assert_eq!(selected.candidate_index, 11);
                assert_eq!(selected.tokens, vec![110, 111, 112, 113]);
                assert_eq!(conv_outputs.len(), 4);
                assert_eq!(effective_width_m, 5);
            }
            other => panic!("expected Proposed, got {other:?}"),
        }

        // 3. Cold slab (< 0.78) -> automatic bypass via SpeculativeMissGate!
        let mut cold_gate = SpeculativeMissGate::with_initial_and_alpha(0.92, 1.0);
        cold_gate.observe_ratio(0.74);
        assert_eq!(
            enabled_drafter
                .propose_block(&cold_gate, &taps, &slot_inputs, &prev, &cands)
                .unwrap(),
            DFlash2DraftOutcome::Bypassed(DFlash2BypassReason::ColdSlabMissGate {
                hit_ratio: 0.74,
                capped_m: 2
            })
        );
    }
}
