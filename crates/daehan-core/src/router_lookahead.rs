// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Wave 9-A `l -> l+3..4` online Markov / co-activation router lookahead predictor with
//! conditional-entropy confidence gate, counterfactual shadow precision tracking, Game Mode
//! pause, and Safe Baseline Fallback (`NaN` / flat-routing fallback to no-speculation / LRU).
//!
//! Strictly `#![forbid(unsafe_code)]`, `0` OS/FS/net, `0` external crates, and **`0` hot-loop
//! heap allocations after construction** (flat pre-allocated fixed-stride tables & scratch).

use daehan_contract::tier3_pack::LookaheadTelemetry;

/// Default minimum lookahead horizon (`l -> l + 3`).
pub const DEFAULT_LOOKAHEAD_MIN_HORIZON: usize = 3;
/// Default maximum lookahead horizon (`l -> l + 4`).
pub const DEFAULT_LOOKAHEAD_MAX_HORIZON: usize = 4;
/// Fixed top-K Markov outgoing transition slots retained per `(horizon, layer, source_expert)`.
pub const MARKOV_TOPK_SLOTS: usize = 8;
/// Maximum active experts stored per layer per token step in the pre-allocated causal ring.
pub const MAX_TRACKED_ACTIVE_EXPERTS: usize = 16;
/// Maximum shadow predictions stored per target layer (`0` dynamic allocation).
pub const MAX_SHADOW_PREDS_PER_LAYER: usize = 16;
const EMPTY_TARGET: u16 = u16::MAX;

/// Configuration for [`RouterLookaheadPredictor`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LookaheadConfig {
    pub min_horizon: usize,
    pub max_horizon: usize,
    pub max_predictions: usize,
    pub decay: f32,
    pub min_edge_prob: f32,
    pub base_confidence_threshold: f32,
    pub shadow_precision_floor: f32,
    pub entropy_norm_ceiling: f32,
    pub min_source_observations: f32,
}

impl Default for LookaheadConfig {
    fn default() -> Self {
        Self {
            min_horizon: DEFAULT_LOOKAHEAD_MIN_HORIZON,
            max_horizon: DEFAULT_LOOKAHEAD_MAX_HORIZON,
            max_predictions: 4,
            decay: 0.88,
            min_edge_prob: 0.22,
            base_confidence_threshold: 0.50,
            shadow_precision_floor: 0.60,
            entropy_norm_ceiling: 0.82,
            min_source_observations: 1.5,
        }
    }
}

impl LookaheadConfig {
    fn sanitized(self) -> Self {
        let f = |v: f32, d: f32, lo: f32, hi: f32| if v.is_finite() { v.clamp(lo, hi) } else { d };
        let min_h = self.min_horizon.clamp(1, 4);
        Self {
            min_horizon: min_h,
            max_horizon: self.max_horizon.clamp(min_h, 4),
            max_predictions: self.max_predictions.clamp(1, MAX_SHADOW_PREDS_PER_LAYER),
            decay: f(self.decay, 0.88, 0.50, 0.999),
            min_edge_prob: f(self.min_edge_prob, 0.22, 0.05, 0.95),
            base_confidence_threshold: f(self.base_confidence_threshold, 0.50, 0.15, 0.98),
            shadow_precision_floor: f(self.shadow_precision_floor, 0.60, 0.10, 0.98),
            entropy_norm_ceiling: f(self.entropy_norm_ceiling, 0.82, 0.15, 0.99),
            min_source_observations: f(self.min_source_observations, 1.5, 0.5, 16.0),
        }
    }
}

/// Outcome of one zero-allocation [`RouterLookaheadPredictor::observe_and_predict_into`] step.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LookaheadDecision {
    pub target_layer: u16,
    pub horizon: u8,
    pub predicted_count: usize,
    pub confidence: f32,
    pub entropy_norm: f32,
    pub fallback_triggered: bool,
}

#[derive(Debug, Clone, Copy, Default)]
struct MarkovEdge { target: u16, weight: f32 }
impl MarkovEdge { const EMPTY: Self = Self { target: EMPTY_TARGET, weight: 0.0 }; }

/// Zero-hot-loop-alloc `l -> l+3..4` online Markov / co-activation lookahead predictor.
#[derive(Debug, Clone)]
pub struct RouterLookaheadPredictor {
    num_layers: usize,
    num_experts: usize,
    config: LookaheadConfig,
    game_mode_active: bool,
    ln_num_experts: f32,
    src_counts: Vec<f32>,
    src_fanout_mass: Vec<f32>,
    markov_min: Vec<MarkovEdge>,
    markov_max: Vec<MarkovEdge>,
    recent_active: Vec<u32>,
    recent_active_len: Vec<u8>,
    shadow_preds: Vec<u32>,
    shadow_preds_len: Vec<u8>,
    score_cur: Vec<f32>,
    touched_cur: Vec<u16>,
    score_prev: Vec<f32>,
    touched_prev: Vec<u16>,
    scratch_ids: Vec<u32>,
    telemetry: LookaheadTelemetry,
}

impl RouterLookaheadPredictor {
    /// Allocate all flat Markov tables and scratch buffers once (`0` hot-loop heap allocs after).
    pub fn new(num_layers: usize, num_experts: usize, config: LookaheadConfig) -> Result<Self, String> {
        if num_layers == 0 || num_experts == 0 || num_experts > (u16::MAX as usize) {
            return Err(format!("invalid RouterLookaheadPredictor geometry layers={num_layers} experts={num_experts}"));
        }
        let cfg = config.sanitized();
        let le = num_layers.checked_mul(num_experts).ok_or_else(|| "table overflow".to_owned())?;
        let table_len = le.checked_mul(MARKOV_TOPK_SLOTS).ok_or_else(|| "slot overflow".to_owned())?;
        let ln_e = if num_experts > 1 { (num_experts as f32).ln() } else { 1.0 };
        Ok(Self {
            num_layers, num_experts, config: cfg, game_mode_active: false, ln_num_experts: ln_e,
            src_counts: vec![0.0; le], src_fanout_mass: vec![0.0; le],
            markov_min: vec![MarkovEdge::EMPTY; table_len], markov_max: vec![MarkovEdge::EMPTY; table_len],
            recent_active: vec![0u32; num_layers * MAX_TRACKED_ACTIVE_EXPERTS],
            recent_active_len: vec![0u8; num_layers],
            shadow_preds: vec![0u32; num_layers * MAX_SHADOW_PREDS_PER_LAYER],
            shadow_preds_len: vec![0u8; num_layers],
            score_cur: vec![0.0; num_experts], touched_cur: Vec::with_capacity(num_experts),
            score_prev: vec![0.0; num_experts], touched_prev: Vec::with_capacity(num_experts),
            scratch_ids: Vec::with_capacity(MAX_TRACKED_ACTIVE_EXPERTS),
            telemetry: LookaheadTelemetry { shadow_precision_ema: 0.85, entropy_norm_ema: 0.45, ..LookaheadTelemetry::default() },
        })
    }

    #[must_use] pub const fn num_layers(&self) -> usize { self.num_layers }
    #[must_use] pub const fn num_experts(&self) -> usize { self.num_experts }
    #[must_use] pub const fn config(&self) -> LookaheadConfig { self.config }
    #[must_use] pub const fn telemetry(&self) -> LookaheadTelemetry { self.telemetry }
    #[must_use] pub const fn is_fallback_active(&self) -> bool { self.telemetry.fallback_active }
    pub fn set_game_mode_active(&mut self, active: bool) { self.game_mode_active = active; }
    #[must_use] pub const fn is_game_mode_active(&self) -> bool { self.game_mode_active }

    /// Clear all learned transition weights and telemetry without reallocating buffers.
    pub fn reset(&mut self) {
        self.src_counts.fill(0.0);
        self.src_fanout_mass.fill(0.0);
        self.markov_min.fill(MarkovEdge::EMPTY);
        self.markov_max.fill(MarkovEdge::EMPTY);
        self.recent_active_len.fill(0);
        self.shadow_preds_len.fill(0);
        self.telemetry = LookaheadTelemetry { shadow_precision_ema: 0.85, entropy_norm_ema: 0.45, ..LookaheadTelemetry::default() };
    }

    /// Optional offline calibration warm-start for a `(src_layer -> src_layer + horizon)` edge.
    pub fn seed_coactivation_transition(&mut self, src_layer: usize, horizon: usize, src_expert: u32, dst_expert: u32, weight: f32) {
        if src_layer >= self.num_layers || (src_expert as usize) >= self.num_experts
            || (dst_expert as usize) >= self.num_experts || !weight.is_finite() || weight <= 0.0
        {
            return;
        }
        let (use_min, use_max) = (horizon == self.config.min_horizon, horizon == self.config.max_horizon);
        if !use_min && !use_max { return; }
        let idx = src_layer * self.num_experts + (src_expert as usize);
        if self.src_counts[idx] < weight { self.src_counts[idx] = weight; }
        self.src_fanout_mass[idx] += weight;
        let sb = idx * MARKOV_TOPK_SLOTS;
        if use_min { upsert_edge(&mut self.markov_min[sb..sb + MARKOV_TOPK_SLOTS], dst_expert as u16, weight); }
        if use_max && self.config.max_horizon != self.config.min_horizon {
            upsert_edge(&mut self.markov_max[sb..sb + MARKOV_TOPK_SLOTS], dst_expert as u16, weight);
        }
    }

    /// Observe `current_layer`'s committed active experts (`0` heap alloc). Returns `false` on `NaN`/negative weights.
    pub fn observe_layer_only(&mut self, current_layer: usize, active_experts: &[(u32, f32)]) -> bool {
        if current_layer >= self.num_layers { return false; }
        self.scratch_ids.clear();
        for &(eid, w) in active_experts {
            if !w.is_finite() || w < 0.0 {
                self.telemetry.predictions_suppressed_nan_fallback = self.telemetry.predictions_suppressed_nan_fallback.saturating_add(1);
                self.telemetry.fallback_active = true;
                self.recent_active_len[current_layer] = 0;
                return false;
            }
            if (eid as usize) < self.num_experts && self.scratch_ids.len() < MAX_TRACKED_ACTIVE_EXPERTS && !self.scratch_ids.contains(&eid) {
                self.scratch_ids.push(eid);
            }
        }
        if self.scratch_ids.is_empty() {
            self.recent_active_len[current_layer] = 0;
            return true;
        }
        // 1. Evaluate counterfactual shadow prediction made earlier for `current_layer`.
        let sh_len = self.shadow_preds_len[current_layer] as usize;
        if sh_len > 0 {
            let sh_base = current_layer * MAX_SHADOW_PREDS_PER_LAYER;
            let hits = (0..sh_len).filter(|&i| self.scratch_ids.contains(&self.shadow_preds[sh_base + i])).count();
            self.telemetry.shadow_evals = self.telemetry.shadow_evals.saturating_add(1);
            self.telemetry.shadow_hits = self.telemetry.shadow_hits.saturating_add(hits as u64);
            self.telemetry.shadow_total_predicted = self.telemetry.shadow_total_predicted.saturating_add(sh_len as u64);
            self.telemetry.shadow_precision_ema = 0.85 * self.telemetry.shadow_precision_ema + 0.15 * ((hits as f32) / (sh_len as f32));
            self.shadow_preds_len[current_layer] = 0;
        }
        // 2. Store active experts in causal ring & update source counts.
        let (r_base, k_len) = (current_layer * MAX_TRACKED_ACTIVE_EXPERTS, self.scratch_ids.len());
        for i in 0..k_len {
            let eid = self.scratch_ids[i];
            self.recent_active[r_base + i] = eid;
            let s_idx = current_layer * self.num_experts + (eid as usize);
            self.src_counts[s_idx] = self.src_counts[s_idx] * self.config.decay + 1.0;
        }
        self.recent_active_len[current_layer] = k_len as u8;
        // 3. Causal Markov updates from `(l - min_horizon)` and `(l - max_horizon)`.
        let (decay, min_h, max_h) = (self.config.decay, self.config.min_horizon, self.config.max_horizon);
        if current_layer >= min_h { self.update_markov_from(current_layer - min_h, true, decay); }
        if max_h != min_h && current_layer >= max_h { self.update_markov_from(current_layer - max_h, false, decay); }
        true
    }

    fn update_markov_from(&mut self, src_layer: usize, is_min_table: bool, decay: f32) {
        let src_len = self.recent_active_len[src_layer] as usize;
        if src_len == 0 { return; }
        let (src_base, dst_len, ne) = (src_layer * MAX_TRACKED_ACTIVE_EXPERTS, self.scratch_ids.len(), self.num_experts);
        let table = if is_min_table { &mut self.markov_min } else { &mut self.markov_max };
        for si in 0..src_len {
            let se = self.recent_active[src_base + si] as usize;
            if se >= ne { continue; }
            let flat = src_layer * ne + se;
            if is_min_table { self.src_fanout_mass[flat] = self.src_fanout_mass[flat] * decay + (dst_len as f32); }
            let sb = flat * MARKOV_TOPK_SLOTS;
            let row = &mut table[sb..sb + MARKOV_TOPK_SLOTS];
            for edge in row.iter_mut() {
                if edge.target != EMPTY_TARGET {
                    edge.weight *= decay;
                    if edge.weight < 0.05 { *edge = MarkovEdge::EMPTY; }
                }
            }
            for di in 0..dst_len { upsert_edge(row, self.scratch_ids[di] as u16, 1.0); }
        }
    }

    /// Observe `current_layer` and write up to `out_targets.len()` `l -> l+3..4` lookahead
    /// `(target_layer, expert_id)` predictions with strictly **`0` heap allocations**.
    pub fn observe_and_predict_into(
        &mut self,
        current_layer: usize,
        active_experts: &[(u32, f32)],
        out_targets: &mut [(u16, u32)],
    ) -> LookaheadDecision {
        if !self.observe_layer_only(current_layer, active_experts) {
            return LookaheadDecision { fallback_triggered: true, entropy_norm: self.telemetry.entropy_norm_ema, ..LookaheadDecision::default() };
        }
        let (min_h, max_h) = (self.config.min_horizon, self.config.max_horizon);
        let primary_target = current_layer + min_h;
        if self.scratch_ids.is_empty() || out_targets.is_empty() || primary_target >= self.num_layers {
            return LookaheadDecision { entropy_norm: self.telemetry.entropy_norm_ema, fallback_triggered: self.telemetry.fallback_active, ..LookaheadDecision::default() };
        }
        let (entropy_norm, had_evidence) = self.compute_conditional_entropy_norm(current_layer);
        if had_evidence { self.telemetry.entropy_norm_ema = 0.80 * self.telemetry.entropy_norm_ema + 0.20 * entropy_norm; }

        let mut best_ids = [0u32; MAX_SHADOW_PREDS_PER_LAYER];
        let mut best_scores = [0.0f32; MAX_SHADOW_PREDS_PER_LAYER];
        let max_k = self.config.max_predictions.min(out_targets.len()).min(MAX_SHADOW_PREDS_PER_LAYER);
        let mut chosen_target = primary_target;
        let mut chosen_h = min_h;
        let mut n_cand = self.score_horizon_candidates(current_layer, true, max_k, &mut best_ids, &mut best_scores);
        if n_cand == 0 && max_h != min_h && current_layer + max_h < self.num_layers {
            let n4 = self.score_horizon_candidates(current_layer, false, max_k, &mut best_ids, &mut best_scores);
            if n4 > 0 { chosen_target = current_layer + max_h; chosen_h = max_h; n_cand = n4; }
        }
        let top_conf = if n_cand > 0 { best_scores[0] } else { 0.0 };

        if n_cand > 0 && self.shadow_preds_len[chosen_target] == 0 {
            let sb = chosen_target * MAX_SHADOW_PREDS_PER_LAYER;
            self.shadow_preds[sb..sb + n_cand].copy_from_slice(&best_ids[..n_cand]);
            self.shadow_preds_len[chosen_target] = n_cand as u8;
        }
        if self.game_mode_active {
            self.telemetry.predictions_suppressed_game_mode = self.telemetry.predictions_suppressed_game_mode.saturating_add(1);
            return LookaheadDecision { target_layer: chosen_target as u16, horizon: chosen_h as u8, predicted_count: 0, confidence: top_conf, entropy_norm: self.telemetry.entropy_norm_ema, fallback_triggered: false };
        }
        let high_entropy = had_evidence && (entropy_norm > self.config.entropy_norm_ceiling || self.telemetry.entropy_norm_ema > self.config.entropy_norm_ceiling);
        let low_precision = self.telemetry.shadow_evals >= 4 && self.telemetry.shadow_precision_ema < self.config.shadow_precision_floor;
        if high_entropy || low_precision {
            self.telemetry.fallback_active = true;
            if high_entropy { self.telemetry.predictions_suppressed_entropy = self.telemetry.predictions_suppressed_entropy.saturating_add(1); }
            if low_precision { self.telemetry.predictions_suppressed_precision = self.telemetry.predictions_suppressed_precision.saturating_add(1); }
            return LookaheadDecision { target_layer: chosen_target as u16, horizon: chosen_h as u8, predicted_count: 0, confidence: top_conf, entropy_norm: self.telemetry.entropy_norm_ema, fallback_triggered: true };
        }

        self.telemetry.fallback_active = false;
        let eff_thresh = self.config.base_confidence_threshold + 0.18 * (0.85 - self.telemetry.shadow_precision_ema).max(0.0);
        let mut emitted = 0usize;
        for i in 0..n_cand {
            if best_scores[i] < eff_thresh { break; }
            out_targets[emitted] = (chosen_target as u16, best_ids[i]);
            emitted += 1;
        }
        if emitted > 0 {
            self.telemetry.predictions_issued = self.telemetry.predictions_issued.saturating_add(1);
            self.telemetry.last_horizon_layers = chosen_h as u8;
        }
        LookaheadDecision { target_layer: chosen_target as u16, horizon: chosen_h as u8, predicted_count: emitted, confidence: top_conf, entropy_norm: self.telemetry.entropy_norm_ema, fallback_triggered: false }
    }

    fn compute_conditional_entropy_norm(&self, src_layer: usize) -> (f32, bool) {
        if self.num_experts <= 1 { return (0.0, false); }
        let (mut h_sum, mut count) = (0.0f32, 0usize);
        for &se_u32 in &self.scratch_ids {
            let flat = src_layer * self.num_experts + (se_u32 as usize);
            let (c, total_mass) = (self.src_counts[flat], self.src_fanout_mass[flat]);
            if c < self.config.min_source_observations || total_mass <= 1e-4 { continue; }
            let sb = flat * MARKOV_TOPK_SLOTS;
            let (mut covered_q, mut active_slots, mut h) = (0.0f32, 0usize, 0.0f32);
            for edge in &self.markov_min[sb..sb + MARKOV_TOPK_SLOTS] {
                if edge.target != EMPTY_TARGET && edge.weight > 0.0 {
                    let q = (edge.weight / total_mass).clamp(0.0, 1.0);
                    if q > 1e-7 { h -= q * q.ln(); covered_q += q; active_slots += 1; }
                }
            }
            let tail_q = (1.0 - covered_q).max(0.0);
            if tail_q > 1e-6 {
                let rem = self.num_experts.saturating_sub(active_slots).max(1) as f32;
                h -= tail_q * (tail_q / rem).max(1e-7).ln();
            }
            let norm = (h / self.ln_num_experts).clamp(0.0, 1.0);
            if norm.is_finite() { h_sum += norm; count += 1; }
        }
        if count == 0 { (self.telemetry.entropy_norm_ema, false) } else { (h_sum / (count as f32), true) }
    }

    fn accumulate_noisy_or(
        src_layer: usize,
        src_ids: &[u32],
        num_experts: usize,
        min_obs: f32,
        min_p: f32,
        src_counts: &[f32],
        table: &[MarkovEdge],
        scores: &mut [f32],
        touched: &mut Vec<u16>,
    ) {
        for &se_u32 in src_ids {
            let flat = src_layer * num_experts + (se_u32 as usize);
            let c = src_counts[flat];
            if c < min_obs { continue; }
            let denom = c + 0.5;
            let sb = flat * MARKOV_TOPK_SLOTS;
            for edge in &table[sb..sb + MARKOV_TOPK_SLOTS] {
                if edge.target == EMPTY_TARGET || edge.weight <= 0.0 { continue; }
                let p = (edge.weight / denom).clamp(0.0, 0.95);
                if p >= min_p {
                    let te = edge.target as usize;
                    if scores[te] == 0.0 { touched.push(edge.target); }
                    scores[te] = 1.0 - (1.0 - scores[te]) * (1.0 - p);
                }
            }
        }
    }

    fn score_horizon_candidates(
        &mut self,
        current_layer: usize,
        is_min_table: bool,
        max_k: usize,
        out_ids: &mut [u32; MAX_SHADOW_PREDS_PER_LAYER],
        out_scores: &mut [f32; MAX_SHADOW_PREDS_PER_LAYER],
    ) -> usize {
        for &idx in &self.touched_cur { self.score_cur[idx as usize] = 0.0; }
        self.touched_cur.clear();
        for &idx in &self.touched_prev { self.score_prev[idx as usize] = 0.0; }
        self.touched_prev.clear();

        let table = if is_min_table { &self.markov_min } else { &self.markov_max };
        Self::accumulate_noisy_or(
            current_layer, &self.scratch_ids, self.num_experts, self.config.min_source_observations,
            self.config.min_edge_prob, &self.src_counts, table, &mut self.score_cur, &mut self.touched_cur,
        );
        if self.touched_cur.is_empty() { return 0; }

        // Optional 2-step Bayes confirmation from `layer l-1` (`markov_max` predicts `l-1 + 4 == l + 3`).
        if is_min_table && current_layer >= 1 && self.config.max_horizon == self.config.min_horizon + 1 {
            let prev_l = current_layer - 1;
            let prev_len = self.recent_active_len[prev_l] as usize;
            if prev_len > 0 {
                let pb = prev_l * MAX_TRACKED_ACTIVE_EXPERTS;
                Self::accumulate_noisy_or(
                    prev_l, &self.recent_active[pb..pb + prev_len], self.num_experts,
                    self.config.min_source_observations, self.config.min_edge_prob,
                    &self.src_counts, &self.markov_max, &mut self.score_prev, &mut self.touched_prev,
                );
            }
        }

        let have_prev = !self.touched_prev.is_empty();
        let mut filled = 0usize;
        for &te_u16 in &self.touched_cur {
            let pc = self.score_cur[te_u16 as usize];
            let s = if have_prev {
                let pp = self.score_prev[te_u16 as usize];
                if pp > 0.0 { (pc * pp).sqrt() } else { pc * 0.75 }
            } else { pc };
            if !s.is_finite() || s <= 0.0 { continue; }
            let eid = u32::from(te_u16);
            let better = |a_s: f32, a_id: u32, b_s: f32, b_id: u32| a_s > b_s || (a_s == b_s && a_id < b_id);
            if filled < max_k || better(s, eid, out_scores[max_k - 1], out_ids[max_k - 1]) {
                let mut pos = if filled < max_k { filled += 1; filled - 1 } else { max_k - 1 };
                while pos > 0 && better(s, eid, out_scores[pos - 1], out_ids[pos - 1]) {
                    out_scores[pos] = out_scores[pos - 1];
                    out_ids[pos] = out_ids[pos - 1];
                    pos -= 1;
                }
                out_scores[pos] = s;
                out_ids[pos] = eid;
            }
        }
        filled
    }
}

fn upsert_edge(row: &mut [MarkovEdge], target: u16, add_w: f32) {
    let (mut empty_idx, mut min_idx, mut min_w) = (None, 0usize, f32::INFINITY);
    for (i, edge) in row.iter_mut().enumerate() {
        if edge.target == target { edge.weight += add_w; return; }
        if edge.target == EMPTY_TARGET { if empty_idx.is_none() { empty_idx = Some(i); } }
        else if edge.weight < min_w { min_w = edge.weight; min_idx = i; }
    }
    if let Some(ei) = empty_idx { row[ei] = MarkovEdge { target, weight: add_w }; }
    else if add_w > min_w { row[min_idx] = MarkovEdge { target, weight: add_w }; }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_structured_l3_l4_lookahead_achieves_high_hit_rate() {
        let mut pred = RouterLookaheadPredictor::new(12, 32, LookaheadConfig::default()).unwrap();
        let mut out = [(0u16, 0u32); 8];
        for tok in 0..24usize {
            let motif = tok % 4;
            for l in 0..12usize {
                let base = ((motif * 4 + l * 4) % 32) as u32;
                let active = [(base, 0.25), ((base + 1) % 32, 0.25), ((base + 2) % 32, 0.25), ((base + 3) % 32, 0.25)];
                let dec = pred.observe_and_predict_into(l, &active, &mut out);
                if tok >= 6 && l + 3 < 12 {
                    assert!(!dec.fallback_triggered);
                    assert!(dec.predicted_count > 0);
                    assert_eq!(dec.target_layer, (l + 3) as u16);
                }
            }
        }
        let tel = pred.telemetry();
        assert!(tel.predictions_issued > 40 && tel.hit_rate() >= 0.85 && !tel.fallback_active);
    }

    #[test]
    fn test_flat_high_entropy_nan_and_game_mode_safe_fallback() {
        let mut pred = RouterLookaheadPredictor::new(10, 32, LookaheadConfig::default()).unwrap();
        let mut out = [(0u16, 0u32); 8];
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut late_emitted = 0usize;
        for tok in 0..48usize {
            for l in 0..10usize {
                let mut picked = [0u32; 4];
                let mut n = 0usize;
                while n < 4 {
                    state ^= state << 13; state ^= state >> 7; state ^= state << 17;
                    let e = (state % 32) as u32;
                    if !picked[..n].contains(&e) { picked[n] = e; n += 1; }
                }
                let active = [(picked[0], 0.25), (picked[1], 0.25), (picked[2], 0.25), (picked[3], 0.25)];
                let dec = pred.observe_and_predict_into(l, &active, &mut out);
                if tok >= 32 { late_emitted += dec.predicted_count; }
            }
        }
        let tel = pred.telemetry();
        assert!(tel.fallback_active && late_emitted == 0);
        assert!(tel.predictions_suppressed_entropy > 0 || tel.predictions_suppressed_precision > 0);

        let nan_dec = pred.observe_and_predict_into(0, &[(1, f32::NAN), (2, 0.5)], &mut out);
        assert!(nan_dec.fallback_triggered && nan_dec.predicted_count == 0 && pred.telemetry().predictions_suppressed_nan_fallback >= 1);

        pred.reset();
        for _ in 0..6 { for l in 0..10 { let _ = pred.observe_and_predict_into(l, &[(0, 0.5), (1, 0.5)], &mut out); } }
        pred.set_game_mode_active(true);
        let gm_dec = pred.observe_and_predict_into(0, &[(0, 0.5), (1, 0.5)], &mut out);
        assert_eq!(gm_dec.predicted_count, 0);
        assert!(pred.telemetry().predictions_suppressed_game_mode >= 1);
    }
}
