// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Zero-GPU host `WMP1/PILOT` next-layer MoE router lookahead predictor, miss-demand gate,
//! speculative `row 1` `keep()` commit isolation, and off-critical-path 2-phase promotion
//! planner (`M16`, `#![forbid(unsafe_code)]`, `0` OS/FS/net, `0` external crates).

/// Cold-miss threshold below which lookahead prefetching automatically pauses (`< 5.0` misses/tok)
/// to avoid wasted prefetch bandwidth when experts are already resident.
pub const DEFAULT_MISS_DEMAND_GATE_THRESHOLD: f32 = 5.0;
/// Default sliding window size (tokens) for recent cold-miss-per-token tracking.
pub const DEFAULT_MISS_WINDOW_TOKENS: usize = 16;
/// Default EMA smoothing factor for per-expert routing activation history.
pub const DEFAULT_ROUTE_EMA_ALPHA: f32 = 0.25;
/// Default hysteresis multiplier `ratio` in `heat(P) > ratio * heat(V) + margin`.
pub const DEFAULT_PROMOTION_HYSTERESIS_RATIO: f32 = 1.25;
/// Default hysteresis additive margin `margin` in `heat(P) > ratio * heat(V) + margin`.
pub const DEFAULT_PROMOTION_HYSTERESIS_MARGIN: f32 = 0.5;

#[inline]
fn finite_or_zero(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

/// Linear weights for the `WMP1`-style host router lookahead model:
/// `score(e) = c + sc0 * max(0, top_logit(e) - th) + sc1 * prev1(e) + sc2 * prev2(e) + sc_ema * ema(e) + pilot_w * pilot_dot(e)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Wmp1Weights {
    pub bias_c: f32,
    pub sc0_logits: f32,
    pub sc1_prev1: f32,
    pub sc2_prev2: f32,
    pub sc_ema: f32,
    pub logit_threshold: f32,
    pub pilot_weight: f32,
}

impl Default for Wmp1Weights {
    fn default() -> Self {
        Self {
            bias_c: 0.0,
            sc0_logits: 1.0,
            sc1_prev1: 0.65,
            sc2_prev2: 0.30,
            sc_ema: 0.45,
            logit_threshold: 0.0,
            pilot_weight: 0.85,
        }
    }
}

/// Optional `PILOT` lightweight next-layer router dot-product projection hook (`[num_experts × proj_dim]`).
#[derive(Debug, Clone)]
pub struct PilotRouterHook {
    num_experts: usize,
    proj_dim: usize,
    weights: Vec<f32>,
}

impl PilotRouterHook {
    /// Construct a validated `PILOT` next-layer router projection table (`weights.len() == num_experts * proj_dim`).
    pub fn new(num_experts: usize, proj_dim: usize, weights: Vec<f32>) -> Result<Self, String> {
        let expected = num_experts
            .checked_mul(proj_dim)
            .ok_or_else(|| "PILOT router projection size overflow".to_owned())?;
        if num_experts == 0 || proj_dim == 0 || weights.len() != expected {
            return Err(format!(
                "PILOT router weights mismatch: expected {expected} ({num_experts}x{proj_dim}), got {}",
                weights.len()
            ));
        }
        Ok(Self {
            num_experts,
            proj_dim,
            weights,
        })
    }

    #[inline]
    #[must_use]
    pub fn dot_expert(&self, expert_id: usize, hidden_proj: &[f32]) -> f32 {
        if expert_id >= self.num_experts || hidden_proj.len() < self.proj_dim {
            return 0.0;
        }
        let row = &self.weights[expert_id * self.proj_dim..(expert_id + 1) * self.proj_dim];
        let mut acc = 0.0f32;
        for j in 0..self.proj_dim {
            acc += finite_or_zero(row[j]) * finite_or_zero(hidden_proj[j]);
        }
        finite_or_zero(acc)
    }
}

#[derive(Debug, Clone)]
struct LayerRouteHistory {
    prev1: Vec<f32>,
    prev2: Vec<f32>,
    ema: Vec<f32>,
}

impl LayerRouteHistory {
    fn new(num_experts: usize) -> Self {
        Self {
            prev1: vec![0.0; num_experts],
            prev2: vec![0.0; num_experts],
            ema: vec![0.0; num_experts],
        }
    }

    fn commit_step(&mut self, active_experts: &[(u32, f32)], ema_alpha: f32) {
        let n = self.prev1.len();
        self.prev2.copy_from_slice(&self.prev1);
        self.prev1.fill(0.0);
        for &(eid, w) in active_experts {
            let idx = eid as usize;
            if idx < n {
                let v = finite_or_zero(w).max(0.0);
                self.prev1[idx] = v;
            }
        }
        let keep_old = 1.0 - ema_alpha;
        for i in 0..n {
            self.ema[i] = keep_old * self.ema[i] + ema_alpha * self.prev1[i];
        }
    }
}

/// Staged speculative routing observation for one speculative draft row (e.g., `row 1`).
#[derive(Debug, Clone)]
struct StagedSpecRow {
    row_idx: usize,
    layer_updates: Vec<(usize, Vec<(u32, f32)>)>,
    cold_misses: u32,
}

/// Zero-GPU host `WMP1/PILOT` next-layer router lookahead predictor with miss-demand gating
/// and speculative `row 1` `keep()` commit isolation.
#[derive(Debug, Clone)]
pub struct RoutePredictor {
    num_layers: usize,
    num_experts: usize,
    weights: Wmp1Weights,
    ema_alpha: f32,
    miss_demand_threshold: f32,
    histories: Vec<LayerRouteHistory>,
    pilot_hooks: Vec<Option<PilotRouterHook>>,
    /// Sliding ring of committed cold misses per token.
    miss_ring: Vec<f32>,
    miss_ring_pos: usize,
    miss_ring_filled: usize,
    /// Speculative rows staged before verification; rejected rows are discarded without
    /// ever mutating `histories` or `miss_ring`.
    staged_rows: Vec<StagedSpecRow>,
    lookahead_paused_events: u64,
}

impl RoutePredictor {
    /// Create a new host `RoutePredictor` for `num_layers × num_experts`.
    pub fn new(
        num_layers: usize,
        num_experts: usize,
        weights: Wmp1Weights,
    ) -> Result<Self, String> {
        if num_layers == 0 || num_experts == 0 {
            return Err(format!(
                "RoutePredictor requires non-zero layers ({num_layers}) and experts ({num_experts})"
            ));
        }
        Ok(Self {
            num_layers,
            num_experts,
            weights,
            ema_alpha: DEFAULT_ROUTE_EMA_ALPHA,
            miss_demand_threshold: DEFAULT_MISS_DEMAND_GATE_THRESHOLD,
            histories: (0..num_layers)
                .map(|_| LayerRouteHistory::new(num_experts))
                .collect(),
            pilot_hooks: vec![None; num_layers],
            miss_ring: vec![0.0; DEFAULT_MISS_WINDOW_TOKENS],
            miss_ring_pos: 0,
            miss_ring_filled: 0,
            staged_rows: Vec::new(),
            lookahead_paused_events: 0,
        })
    }

    pub fn set_miss_demand_threshold(&mut self, threshold: f32) {
        self.miss_demand_threshold = finite_or_zero(threshold).max(0.0);
    }

    pub fn set_ema_alpha(&mut self, alpha: f32) {
        self.ema_alpha = finite_or_zero(alpha).clamp(0.01, 1.0);
    }

    /// Attach an optional `PILOT` next-layer router dot-product hook for `layer_idx`.
    pub fn attach_pilot_hook(
        &mut self,
        layer_idx: usize,
        hook: PilotRouterHook,
    ) -> Result<(), String> {
        if layer_idx >= self.num_layers {
            return Err(format!(
                "PILOT hook layer_idx={layer_idx} out of bounds (num_layers={})",
                self.num_layers
            ));
        }
        if hook.num_experts != self.num_experts {
            return Err(format!(
                "PILOT hook num_experts={} != predictor num_experts={}",
                hook.num_experts, self.num_experts
            ));
        }
        self.pilot_hooks[layer_idx] = Some(hook);
        Ok(())
    }

    /// Recent committed cold misses per token over the sliding window.
    #[must_use]
    pub fn recent_cold_misses_per_token(&self) -> f32 {
        if self.miss_ring_filled == 0 {
            return 0.0;
        }
        let sum: f32 = self.miss_ring[..self.miss_ring_filled].iter().sum();
        sum / (self.miss_ring_filled as f32)
    }

    /// True iff recent cold misses per token meet or exceed the miss-demand gate (`>= 5.0`).
    #[must_use]
    pub fn is_lookahead_active(&self) -> bool {
        self.recent_cold_misses_per_token() >= self.miss_demand_threshold
    }

    #[must_use]
    pub const fn lookahead_paused_events(&self) -> u64 {
        self.lookahead_paused_events
    }

    #[must_use]
    pub fn staged_row_count(&self) -> usize {
        self.staged_rows.len()
    }

    fn record_committed_cold_misses(&mut self, cold_misses: u32) {
        self.miss_ring[self.miss_ring_pos] = cold_misses as f32;
        self.miss_ring_pos = (self.miss_ring_pos + 1) % self.miss_ring.len();
        if self.miss_ring_filled < self.miss_ring.len() {
            self.miss_ring_filled += 1;
        }
    }

    /// Commit a non-speculative (verified) token step directly into routing history and miss gate.
    pub fn commit_token_step(
        &mut self,
        layer_updates: &[(usize, &[(u32, f32)])],
        cold_misses: u32,
    ) {
        for &(layer_idx, active) in layer_updates {
            if layer_idx < self.num_layers {
                self.histories[layer_idx].commit_step(active, self.ema_alpha);
            }
        }
        self.record_committed_cold_misses(cold_misses);
    }

    /// Zero-allocation single-layer routing update for the decode hot loop (`0 B` heap alloc).
    pub fn commit_layer_step(&mut self, layer_idx: usize, active_experts: &[(u32, f32)]) {
        if layer_idx < self.num_layers {
            self.histories[layer_idx].commit_step(active_experts, self.ema_alpha);
        }
    }

    /// Zero-allocation committed cold-miss counter update for the miss-demand gate.
    pub fn record_step_cold_misses(&mut self, cold_misses: u32) {
        self.record_committed_cold_misses(cold_misses);
    }

    /// Zero-allocation top-`top_k` lookahead prediction into caller-owned `out_ids` (`0 B` heap
    /// alloc when `out_ids.capacity() >= top_k`). Automatically skips when the miss-demand gate
    /// is closed (`recent_cold_misses_per_token() < threshold`).
    pub fn predict_next_layer_into(
        &mut self,
        next_layer: usize,
        top_k: usize,
        out_ids: &mut Vec<u32>,
    ) {
        out_ids.clear();
        if next_layer >= self.num_layers || top_k == 0 {
            return;
        }
        if !self.is_lookahead_active() {
            self.lookahead_paused_events = self.lookahead_paused_events.saturating_add(1);
            return;
        }
        let hist = &self.histories[next_layer];
        let w = self.weights;
        let k = top_k.min(self.num_experts).min(32);
        let mut best_id = [0u32; 32];
        let mut best_score = [f32::NEG_INFINITY; 32];
        let mut filled = 0usize;

        for e in 0..self.num_experts {
            let p1 = hist.prev1[e];
            let p2 = hist.prev2[e];
            let ema = hist.ema[e];
            if p1 == 0.0 && p2 == 0.0 && ema == 0.0 {
                continue;
            }
            let s = finite_or_zero(w.bias_c + w.sc1_prev1 * p1 + w.sc2_prev2 * p2 + w.sc_ema * ema);
            if s <= 0.0 {
                continue;
            }
            if filled < k {
                let mut pos = filled;
                while pos > 0 && s > best_score[pos - 1] {
                    best_score[pos] = best_score[pos - 1];
                    best_id[pos] = best_id[pos - 1];
                    pos -= 1;
                }
                best_score[pos] = s;
                best_id[pos] = e as u32;
                filled += 1;
            } else if s > best_score[k - 1] {
                let mut pos = k - 1;
                while pos > 0 && s > best_score[pos - 1] {
                    best_score[pos] = best_score[pos - 1];
                    best_id[pos] = best_id[pos - 1];
                    pos -= 1;
                }
                best_score[pos] = s;
                best_id[pos] = e as u32;
            }
        }
        for &eid in &best_id[..filled] {
            if out_ids.len() < out_ids.capacity() {
                out_ids.push(eid);
            }
        }
    }

    /// Stage a speculative draft row (e.g., `row_idx = 1`) WITHOUT mutating committed history.
    ///
    /// Call [`Self::keep`] after verification so only accepted rows commit and rejected drafts
    /// never pollute routing history.
    pub fn stage_speculative_row(
        &mut self,
        row_idx: usize,
        layer_updates: Vec<(usize, Vec<(u32, f32)>)>,
        cold_misses: u32,
    ) {
        if let Some(existing) = self.staged_rows.iter_mut().find(|r| r.row_idx == row_idx) {
            existing.layer_updates = layer_updates;
            existing.cold_misses = cold_misses;
        } else {
            self.staged_rows.push(StagedSpecRow {
                row_idx,
                layer_updates,
                cold_misses,
            });
        }
    }

    /// Commit ONLY the accepted speculative row indices listed in `accepted_row_indices` (in
    /// ascending `row_idx` order) and discard every rejected draft row cleanly.
    ///
    /// Returns the number of speculative rows committed.
    pub fn keep(&mut self, accepted_row_indices: &[usize]) -> usize {
        if accepted_row_indices.is_empty() {
            self.discard_speculative();
            return 0;
        }
        let mut staged = core::mem::take(&mut self.staged_rows);
        staged.sort_by_key(|r| r.row_idx);
        let mut committed = 0usize;
        for row in staged {
            if accepted_row_indices.contains(&row.row_idx) {
                for (layer_idx, active) in &row.layer_updates {
                    if *layer_idx < self.num_layers {
                        self.histories[*layer_idx].commit_step(active, self.ema_alpha);
                    }
                }
                self.record_committed_cold_misses(row.cold_misses);
                committed += 1;
            }
        }
        committed
    }

    /// Discard all staged speculative rows (0 accepted drafts).
    pub fn discard_speculative(&mut self) {
        self.staged_rows.clear();
    }

    /// Read committed `(prev1, prev2, ema)` history triple for `(layer_idx, expert_id)`.
    #[must_use]
    pub fn expert_history(&self, layer_idx: usize, expert_id: u32) -> Option<(f32, f32, f32)> {
        let h = self.histories.get(layer_idx)?;
        let idx = expert_id as usize;
        if idx >= self.num_experts {
            return None;
        }
        Some((h.prev1[idx], h.prev2[idx], h.ema[idx]))
    }

    /// Predict top-`top_k` expert IDs for `next_layer` using `WMP1` + optional `PILOT` dot-product.
    ///
    /// Automatically pauses and returns an empty `Vec` when `recent_cold_misses_per_token() < 5.0`.
    pub fn predict_next_layer(
        &mut self,
        next_layer: usize,
        top_logits: &[(u32, f32)],
        pilot_hidden_proj: Option<&[f32]>,
        top_k: usize,
    ) -> Vec<(u32, f32)> {
        if next_layer >= self.num_layers || top_k == 0 {
            return Vec::new();
        }
        if !self.is_lookahead_active() {
            self.lookahead_paused_events = self.lookahead_paused_events.saturating_add(1);
            return Vec::new();
        }

        let hist = &self.histories[next_layer];
        let pilot = self.pilot_hooks[next_layer].as_ref();
        let w = self.weights;

        let mut logit_vec = vec![0.0f32; self.num_experts];
        for &(eid, logit) in top_logits {
            let idx = eid as usize;
            if idx < self.num_experts {
                let adj = (finite_or_zero(logit) - w.logit_threshold).max(0.0);
                if adj > logit_vec[idx] {
                    logit_vec[idx] = adj;
                }
            }
        }

        let mut scored: Vec<(u32, f32)> = Vec::with_capacity(self.num_experts);
        for e in 0..self.num_experts {
            let pilot_term = match (pilot, pilot_hidden_proj) {
                (Some(hook), Some(hp)) => w.pilot_weight * hook.dot_expert(e, hp),
                _ => 0.0,
            };
            let s = finite_or_zero(
                w.bias_c
                    + w.sc0_logits * logit_vec[e]
                    + w.sc1_prev1 * hist.prev1[e]
                    + w.sc2_prev2 * hist.prev2[e]
                    + w.sc_ema * hist.ema[e]
                    + pilot_term,
            );
            scored.push((e as u32, s));
        }

        scored.sort_by(|a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        scored.truncate(top_k.min(self.num_experts));
        scored
    }
}

/// Hysteresis configuration for off-critical-path 2-phase promotion planning (`M16`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PromotionHysteresisConfig {
    /// Strict multiplier `ratio` in `heat(P) > ratio * heat(V) + margin`.
    pub ratio: f32,
    /// Strict additive margin `margin` in `heat(P) > ratio * heat(V) + margin`.
    pub margin: f32,
    /// Maximum cold candidates to stage in phase 1 (`prepare_ids`).
    pub max_prepare: usize,
    /// Maximum already-prepared swaps to commit in phase 2 (`issue_swaps`).
    pub max_swaps: usize,
}

impl Default for PromotionHysteresisConfig {
    fn default() -> Self {
        Self {
            ratio: DEFAULT_PROMOTION_HYSTERESIS_RATIO,
            margin: DEFAULT_PROMOTION_HYSTERESIS_MARGIN,
            max_prepare: 4,
            max_swaps: 2,
        }
    }
}

/// One approved Phase-2 promotion swap pairing hot prepared candidate `promote_id` against
/// cold resident victim `victim_id`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PromotionSwap {
    pub promote_id: u32,
    pub victim_id: u32,
    pub promote_heat: f32,
    pub victim_heat: f32,
}

/// Off-critical-path 2-phase promotion plan (`Phase 1: prepare_ids`, `Phase 2: issue_swaps`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PromotionPlan {
    pub prepare_ids: Vec<u32>,
    pub issue_swaps: Vec<PromotionSwap>,
}

/// Plan off-critical-path 2-phase expert promotions enforcing strict hysteresis
/// `heat(P) > ratio * heat(V) + margin`.
///
/// - `resident_heats`: currently GPU-resident `(expert_id, heat)` slots.
/// - `candidate_heats`: cold candidate `(expert_id, heat)` scores.
/// - `prepared_ready`: cold expert IDs already staged/DMA-ready from a prior Phase-1 `prepare_ids`.
pub fn plan_two_phase_promotions(
    resident_heats: &[(u32, f32)],
    candidate_heats: &[(u32, f32)],
    prepared_ready: &[u32],
    cfg: &PromotionHysteresisConfig,
) -> PromotionPlan {
    if resident_heats.is_empty() || candidate_heats.is_empty() {
        return PromotionPlan::default();
    }
    let ratio = finite_or_zero(cfg.ratio).max(0.0);
    let margin = finite_or_zero(cfg.margin).max(0.0);

    let mut residents: Vec<(u32, f32)> = resident_heats
        .iter()
        .filter(|(_, h)| h.is_finite())
        .copied()
        .collect();
    if residents.is_empty() {
        return PromotionPlan::default();
    }
    // Coldest victims first, deterministic tie-break by expert_id asc.
    residents.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

    let mut candidates: Vec<(u32, f32)> = candidate_heats
        .iter()
        .filter(|(id, h)| h.is_finite() && !residents.iter().any(|(rid, _)| rid == id))
        .copied()
        .collect();
    // Hottest candidates first, deterministic tie-break by expert_id asc.
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    // Phase 2: pair already-prepared candidates with coldest unused victims satisfying hysteresis.
    let mut issue_swaps = Vec::new();
    let mut used_victims: Vec<u32> = Vec::new();
    let mut swapped_candidates: Vec<u32> = Vec::new();

    for &(cand_id, cand_heat) in &candidates {
        if issue_swaps.len() >= cfg.max_swaps {
            break;
        }
        if !prepared_ready.contains(&cand_id) || swapped_candidates.contains(&cand_id) {
            continue;
        }
        if let Some(&(vic_id, vic_heat)) = residents
            .iter()
            .find(|(vid, vh)| !used_victims.contains(vid) && cand_heat > ratio * vh + margin)
        {
            issue_swaps.push(PromotionSwap {
                promote_id: cand_id,
                victim_id: vic_id,
                promote_heat: cand_heat,
                victim_heat: vic_heat,
            });
            used_victims.push(vic_id);
            swapped_candidates.push(cand_id);
        }
    }

    // Phase 1: schedule unprepared hot candidates that beat the coldest remaining resident victim.
    let mut prepare_ids = Vec::new();
    if let Some(&(_, coldest_rem_heat)) = residents
        .iter()
        .find(|(vid, _)| !used_victims.contains(vid))
    {
        for &(cand_id, cand_heat) in &candidates {
            if prepare_ids.len() >= cfg.max_prepare {
                break;
            }
            if prepared_ready.contains(&cand_id) || prepare_ids.contains(&cand_id) {
                continue;
            }
            if cand_heat > ratio * coldest_rem_heat + margin {
                prepare_ids.push(cand_id);
            }
        }
    }

    PromotionPlan {
        prepare_ids,
        issue_swaps,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_miss_demand_gate_pauses_below_five_and_activates_above() {
        let mut pred = RoutePredictor::new(2, 8, Wmp1Weights::default()).unwrap();
        // Low cold misses (< 5.0/tok): lookahead pauses cleanly.
        for _ in 0..4 {
            pred.commit_token_step(&[(0, &[(1, 1.0)])], 2);
        }
        assert!(!pred.is_lookahead_active());
        let paused = pred.predict_next_layer(0, &[(1, 4.0)], None, 2);
        assert!(paused.is_empty());
        assert_eq!(pred.lookahead_paused_events(), 1);

        // High cold misses (>= 5.0/tok): lookahead activates and ranks expert 3 via logits + history.
        for _ in 0..16 {
            pred.commit_token_step(&[(0, &[(3, 1.0)])], 7);
        }
        assert!(pred.is_lookahead_active());
        let preds = pred.predict_next_layer(0, &[(3, 2.5), (5, 1.0)], None, 2);
        assert_eq!(preds.len(), 2);
        assert_eq!(preds[0].0, 3);
    }

    #[test]
    fn test_speculative_row1_keep_commit_prevents_rejected_draft_pollution() {
        let mut pred = RoutePredictor::new(1, 8, Wmp1Weights::default()).unwrap();
        pred.commit_token_step(&[(0, &[(1, 1.0)])], 8);
        let before = pred.expert_history(0, 6).unwrap();
        assert_eq!(before, (0.0, 0.0, 0.0));

        // Stage speculative row 1 (will be accepted) and row 2 (will be rejected).
        pred.stage_speculative_row(1, vec![(0, vec![(4, 1.0)])], 6);
        pred.stage_speculative_row(2, vec![(0, vec![(6, 1.0)])], 9);
        assert_eq!(pred.staged_row_count(), 2);

        // Before keep(), neither row has mutated history.
        assert_eq!(pred.expert_history(0, 4).unwrap(), (0.0, 0.0, 0.0));
        assert_eq!(pred.expert_history(0, 6).unwrap(), (0.0, 0.0, 0.0));

        // Accept ONLY row 1; row 2 must never pollute expert 6 history.
        let committed = pred.keep(&[1]);
        assert_eq!(committed, 1);
        assert_eq!(pred.staged_row_count(), 0);
        let (p1_4, _, ema_4) = pred.expert_history(0, 4).unwrap();
        assert_eq!(p1_4, 1.0);
        assert!(ema_4 > 0.0);
        assert_eq!(pred.expert_history(0, 6).unwrap(), (0.0, 0.0, 0.0));
    }

    #[test]
    fn test_pilot_router_hook_boosts_next_layer_prediction() {
        let mut pred = RoutePredictor::new(2, 4, Wmp1Weights::default()).unwrap();
        for _ in 0..8 {
            pred.commit_token_step(&[(1, &[(0, 0.2)])], 6);
        }
        // Expert 2 aligns strongly with hidden_proj = [1.0, 1.0].
        let pilot = PilotRouterHook::new(
            4,
            2,
            vec![
                0.0, 0.0, // e0
                0.1, 0.1, // e1
                3.0, 3.0, // e2
                -1.0, 0.0, // e3
            ],
        )
        .unwrap();
        pred.attach_pilot_hook(1, pilot).unwrap();

        let top = pred.predict_next_layer(1, &[], Some(&[1.0, 1.0]), 2);
        assert_eq!(top[0].0, 2);
        assert!(top[0].1 > top[1].1);
    }

    #[test]
    fn test_two_phase_promotion_planner_enforces_strict_hysteresis() {
        let residents = vec![(0, 10.0), (1, 2.0), (2, 4.0)];
        let candidates = vec![
            (10, 8.0),  // prepared: 8.0 > 1.25 * 2.0 + 0.5 = 3.0 -> swap with victim 1
            (11, 5.4),  // unprepared: 5.4 <= 1.25 * 4.0 + 0.5 = 5.5 -> rejected by hysteresis!
            (12, 6.0),  // unprepared: 6.0 > 5.5 -> staged in prepare_ids!
            (13, f32::NAN), // non-finite rejected fail-closed
        ];
        let cfg = PromotionHysteresisConfig {
            ratio: 1.25,
            margin: 0.5,
            max_prepare: 3,
            max_swaps: 2,
        };
        let plan = plan_two_phase_promotions(&residents, &candidates, &[10], &cfg);
        assert_eq!(plan.issue_swaps.len(), 1);
        assert_eq!(plan.issue_swaps[0].promote_id, 10);
        assert_eq!(plan.issue_swaps[0].victim_id, 1);
        assert_eq!(plan.prepare_ids, vec![12]);
    }
}
