// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure `A1 + C2` policy core for HPE-BrainOS (`general_90tps`, Clauses 8–10):
//! 1. Clause 8 proportional free-VRAM floor & `64 MiB` elastic sub-arena chunk policy (`0..362`).
//! 2. Clause 9 global `W-TinyLFU` periodic `>>= 1` decay, 1-bit Doorkeeper, round-robin cursor,
//!    and canonical strict admission predicate (`cand_freq > victim_freq`).
//! 3. Clause 9 per-term `±2^19`-clamped strictly associative `Q24.40` (`i64`) cross-tier reduction.
//! 4. Clause 10 zero-allocation weight-free `CausalSuffixAutomatonDrafter` (`SAM` + fixed `[u32; 6]`
//!    bigram anchors, `0 B` post-init heap allocation).
//! 5. Clause 10 fail-closed `CausalOnlineRidgeGate` (`M in {1, 2, 4}`, `5x5` `f32` RLS, unconditional
//!    `STEP_WCET_MS` guard, `2`-streak backoff) and dual-slot zero-copy `DeltaNet` rollback planner.
//!
//! Strictly `#![forbid(unsafe_code)]`, `0` OS I/O, `0` external crates.

use crate::math::{QWEN36_NUM_EXPERTS, QWEN36_NUM_LAYERS};
use crate::speculation::{
    deltanet_sequential_s_state_cost_ms, expected_accepted_tokens_geometric_decay,
    sam_peak_prob_allows_draft, SpeculationDraftSource, DEFAULT_MTP_DEPTH_DECAY_GAMMA,
    DEFAULT_SAM_DEPTH_DECAY_GAMMA, DEFAULT_SAM_T_GT_0_MIN_PEAK_PROB,
    DELTANET_SEQUENTIAL_S_STATE_COST_MS,
};

// ============================================================================
// 1. Clause 8 — Proportional Free-VRAM Floor & 64 MiB Elastic Chunk Policy
// ============================================================================

/// Canonical `Qwen/Qwen3.6-35B-A3B` layer count (`40`).
pub const GENERAL_90TPS_NUM_LAYERS: usize = QWEN36_NUM_LAYERS as usize;
/// Canonical `Qwen/Qwen3.6-35B-A3B` routed experts per layer (`256`).
pub const GENERAL_90TPS_EXPERTS_PER_LAYER: usize = QWEN36_NUM_EXPERTS as usize;
/// Total routed experts across all layers (`40 * 256 = 10,240`).
pub const GENERAL_90TPS_TOTAL_ROUTED_EXPERTS: usize =
    GENERAL_90TPS_NUM_LAYERS * GENERAL_90TPS_EXPERTS_PER_LAYER;

/// Size of one elastic GPU sub-arena chunk in MiB (`64 MiB`).
pub const CHUNK_MIB: usize = 64;
/// Size of one elastic GPU sub-arena chunk in bytes (`67,108,864 B`).
pub const CHUNK_BYTES: usize = 67_108_864;
/// Exact `ColdExpertVqFfnHeader::canonical_layout(2048, 512)` payload size (`2,371,840 B`).
pub const VQFF_CANONICAL_2048_512_BYTES: usize = 2_371_840;
/// Global `(layer, expert)` `VQFF` slots packed per `64 MiB` chunk (`67,108,864 / 2,371,840 = 28`).
pub const SLOTS_PER_CHUNK_GLOBAL: usize = 28;
/// Unified v3.4 `4.25 bpw IQ4_XS` expert slots packed per `64 MiB` chunk (`40`).
pub const IQ4_XS_SLOTS_PER_CHUNK_GLOBAL: usize = daehan_contract::IQ4_XS_SLOTS_PER_64MIB_CHUNK;
/// Unified v3.4 `4.50 bpw Q4_K` expert slots packed per `64 MiB` chunk (`37`).
pub const Q4_K_SLOTS_PER_CHUNK_GLOBAL: usize = daehan_contract::Q4_K_SLOTS_PER_64MIB_CHUNK;
/// Sequential `Gated DeltaNet` `S`-state update cost per extra speculative token (`0.32 ms`).
pub const DELTANET_S_STATE_STEP_COST_MS: f64 = DELTANET_SEQUENTIAL_S_STATE_COST_MS;
/// Maximum `64 MiB` chunks covering `100%` of the `10,240`-expert `24.29 GB` cold table (`362`).
pub const MAX_SLAB_CHUNKS: usize = 362;

/// Static `.daehan-hot` (`DHHOT002`) pre-resident hot experts per layer across `0..48 GiB` hosts.
///
/// - `<= 0` or non-finite VRAM -> `0` (CPU-only host)
/// - `< 12,000 MiB` (e.g. `8 GiB` dGPU) -> `8` (`320` global static hot slots)
/// - `>= 12,000 MiB` (`12/24/48 GiB` dGPU) -> `16` (`640` global static hot slots)
#[must_use]
pub fn static_hot_experts_per_layer(vram_total_mib: f64) -> usize {
    if !vram_total_mib.is_finite() || vram_total_mib <= 0.0 {
        return 0;
    }
    if vram_total_mib < 12_000.0 {
        return 8;
    }
    16
}

/// Clause 8 proportional free-VRAM safety floor: `max(0.12 * V_total, 768.0)` MiB for dGPU hosts,
/// or `0.0` MiB for CPU-only / non-finite telemetry.
#[must_use]
pub fn compute_free_vram_floor_mib(vram_total_mib: f64) -> f64 {
    if !vram_total_mib.is_finite() || vram_total_mib <= 0.0 {
        return 0.0;
    }
    (0.12 * vram_total_mib).max(768.0)
}

/// Map active `64 MiB` sub-arena chunks (`28` slots/chunk) to global dynamic `VQFF` slot capacity,
/// bounded by the remaining cold experts (`40 * (256 - static_hot_per_layer)`).
#[must_use]
pub fn chunks_to_global_vq_slots(active_chunks: usize, static_hot_per_layer: usize) -> usize {
    if active_chunks == 0 {
        return 0;
    }
    let s_hot = static_hot_per_layer.min(GENERAL_90TPS_EXPERTS_PER_LAYER);
    let max_cold = GENERAL_90TPS_NUM_LAYERS * (GENERAL_90TPS_EXPERTS_PER_LAYER - s_hot);
    active_chunks
        .saturating_mul(SLOTS_PER_CHUNK_GLOBAL)
        .min(max_cold)
}

/// Pure `64 MiB` elastic sub-arena chunk policy with an explicit runtime chunk ceiling
/// (`Nit N1-r1`: e.g. `max_cold_experts.div_ceil(SLOTS_PER_CHUNK_GLOBAL)` so live hosts never
/// allocate empty chunks beyond the model's cold expert table).
///
/// Returns `(next_chunks, delta_chunks)`:
/// - Fail-closed release to `0` on non-finite or `<= 0` VRAM telemetry.
/// - Immediate 1-turn shrink whenever `vram_free_mib < free_vram_floor_mib`.
/// - Bounded expansion (by at most `max_expand_per_turn`) when `slack >= 2 * CHUNK_MIB`.
#[must_use]
pub fn plan_elastic_chunks_capped(
    vram_total_mib: f64,
    vram_free_mib: f64,
    current_chunks: usize,
    max_expand_per_turn: usize,
    max_chunks_cap: usize,
) -> (usize, isize) {
    let cap = max_chunks_cap.min(MAX_SLAB_CHUNKS);
    let cur_safe = current_chunks.min(cap);

    if !vram_total_mib.is_finite() || !vram_free_mib.is_finite() || vram_total_mib <= 0.0 {
        return (0, -(cur_safe as isize));
    }

    let floor_mib = compute_free_vram_floor_mib(vram_total_mib);
    if vram_free_mib < floor_mib {
        let deficit_mib = floor_mib - vram_free_mib;
        let release_f = (deficit_mib / (CHUNK_MIB as f64)).ceil();
        let release = if !release_f.is_finite() || release_f >= (cur_safe as f64) {
            cur_safe
        } else {
            (release_f as usize).min(cur_safe)
        };
        let nxt = cur_safe - release;
        return (nxt, (nxt as isize) - (cur_safe as isize));
    }

    let slack_mib = vram_free_mib - floor_mib;
    let two_chunks = 2.0 * (CHUNK_MIB as f64);
    if slack_mib >= two_chunks && cur_safe < cap {
        let grow_avail_f = ((slack_mib - (CHUNK_MIB as f64)) / (CHUNK_MIB as f64)).floor();
        let headroom = cap - cur_safe;
        let grow_avail = if !grow_avail_f.is_finite() || grow_avail_f >= (headroom as f64) {
            headroom
        } else if grow_avail_f <= 0.0 {
            0
        } else {
            grow_avail_f as usize
        };
        let grow = max_expand_per_turn.min(grow_avail).min(headroom);
        let nxt = cur_safe + grow;
        return (nxt, grow as isize);
    }

    (cur_safe, 0)
}

/// Pure `64 MiB` elastic sub-arena chunk policy over `0..=MAX_SLAB_CHUNKS` (`362`).
#[must_use]
pub fn plan_elastic_chunks(
    vram_total_mib: f64,
    vram_free_mib: f64,
    current_chunks: usize,
    max_expand_per_turn: usize,
) -> (usize, isize) {
    plan_elastic_chunks_capped(
        vram_total_mib,
        vram_free_mib,
        current_chunks,
        max_expand_per_turn,
        MAX_SLAB_CHUNKS,
    )
}

/// Minimum free-VRAM headroom floor percentage (`12.0%`, `docs/INVARIANTS.md` Clause 8/13).
pub const MIN_VRAM_HEADROOM_PCT: f64 = 12.0;
/// Default free-VRAM headroom floor percentage (`12.0%` => active VRAM `<= 88%`; pass
/// `--vram-headroom-pct 50` for the optional `<= 50%` VRAM diet mode).
pub const DEFAULT_VRAM_HEADROOM_PCT: f64 = 12.0;
/// v3.7 minimum active VRAM budget floor percentage (`15.0%`) during external GPU app contention
/// (elastic chunks retreat down to `<= 15%` active VRAM so foreground GPU apps never OOM).
pub const PRESSURE_RETREAT_ACTIVE_VRAM_FLOOR_PCT: f64 = 15.0;
/// v3.7 default static hot experts per layer (`0` => 100% elastic `W-TinyLFU` chunks).
pub const DEFAULT_STATIC_HOT_EXPERTS_PER_LAYER: usize = 0;
/// Maximum free-VRAM headroom floor percentage (`90.0%`).
pub const MAX_VRAM_HEADROOM_PCT: f64 = 90.0;
/// Absolute minimum free-VRAM safety floor on dGPU hosts (`768.0 MiB`).
pub const MIN_VRAM_FLOOR_MIB: f64 = 768.0;

/// Compute the active VRAM cap (`MiB`) under the v3.7 elastic budget policy:
/// - Normal steady state: `<= (100 - effective_headroom_pct)% * V_total` (default `<= 88%`,
///   or `<= 50%` when `--vram-headroom-pct 50` is selected).
/// - Under external GPU contention (`external_contention == true`): retreats to the `15%`
///   active VRAM floor (`PRESSURE_RETREAT_ACTIVE_VRAM_FLOOR_PCT`), releasing elastic chunks.
#[must_use]
pub fn compute_elastic_active_vram_cap_mib(
    vram_total_mib: f64,
    headroom_pct: f64,
    external_contention: bool,
) -> f64 {
    if !vram_total_mib.is_finite() || vram_total_mib <= 0.0 {
        return 0.0;
    }
    let effective_headroom = if !headroom_pct.is_finite() {
        DEFAULT_VRAM_HEADROOM_PCT
    } else if headroom_pct < MIN_VRAM_HEADROOM_PCT {
        MIN_VRAM_HEADROOM_PCT
    } else if headroom_pct > MAX_VRAM_HEADROOM_PCT {
        MAX_VRAM_HEADROOM_PCT
    } else {
        headroom_pct
    };
    let normal_active_pct = (100.0 - effective_headroom).max(0.0);
    let cap_pct = if external_contention {
        normal_active_pct.min(PRESSURE_RETREAT_ACTIVE_VRAM_FLOOR_PCT)
    } else {
        normal_active_pct
    };
    (cap_pct / 100.0) * vram_total_mib
}

/// Inputs for [`plan_elastic_chunks_v37`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElasticVramPlanInput {
    pub vram_total_mib: f64,
    pub vram_free_mib: f64,
    pub fixed_spine_mib: f64,
    pub headroom_pct: f64,
    pub current_chunks: usize,
    pub max_expand_per_turn: usize,
    pub num_layers: usize,
    pub experts_per_layer: usize,
    pub static_hot_per_layer: usize,
    pub bytes_per_expert: usize,
}

/// Deterministic decision emitted by [`plan_elastic_chunks_v37`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElasticVramRetreatDecision {
    pub next_chunks: usize,
    pub delta_chunks: isize,
    pub active_cap_mib: f64,
    pub free_floor_mib: f64,
    pub pressure_retreat_active: bool,
}

/// v3.7 elastic VRAM planner (default `12.0%` headroom => `<= 88%` active VRAM, optional `50%`
/// diet mode) with automatic `15%` active-floor pressure retreat under external GPU app contention
/// (`0 B` alloc, fail-closed on non-finite telemetry).
#[must_use]
pub fn plan_elastic_chunks_v37(inp: &ElasticVramPlanInput) -> ElasticVramRetreatDecision {
    if !inp.vram_total_mib.is_finite()
        || !inp.vram_free_mib.is_finite()
        || !inp.fixed_spine_mib.is_finite()
        || !inp.headroom_pct.is_finite()
        || inp.vram_total_mib <= 0.0
        || inp.fixed_spine_mib < 0.0
        || inp.num_layers == 0
        || inp.experts_per_layer == 0
        || inp.bytes_per_expert == 0
    {
        return ElasticVramRetreatDecision {
            next_chunks: 0,
            delta_chunks: -(inp.current_chunks as isize),
            active_cap_mib: 0.0,
            free_floor_mib: 0.0,
            pressure_retreat_active: true,
        };
    }

    let free_floor_mib = compute_free_vram_floor_mib_pct(inp.vram_total_mib, inp.headroom_pct);
    let current_elastic_mib = (inp.current_chunks as f64) * (CHUNK_MIB as f64);
    let own_active_mib = inp.fixed_spine_mib + current_elastic_mib;
    let total_used_mib = (inp.vram_total_mib - inp.vram_free_mib).max(0.0);
    let external_used_mib = (total_used_mib - own_active_mib).max(0.0);
    let pressure_retreat_active =
        inp.vram_free_mib < free_floor_mib && external_used_mib >= (CHUNK_MIB as f64);

    let active_cap_mib = compute_elastic_active_vram_cap_mib(
        inp.vram_total_mib,
        inp.headroom_pct,
        pressure_retreat_active,
    );
    let max_elastic_mib = (active_cap_mib - inp.fixed_spine_mib).max(0.0);
    let max_chunks_by_active_cap = (max_elastic_mib / (CHUNK_MIB as f64)).floor() as usize;

    let (dyn_next, _) = plan_elastic_chunks_dynamic(
        inp.vram_total_mib,
        inp.vram_free_mib,
        inp.headroom_pct,
        inp.current_chunks,
        inp.max_expand_per_turn,
        inp.num_layers,
        inp.experts_per_layer,
        inp.static_hot_per_layer,
        inp.bytes_per_expert,
    );
    let next_chunks = dyn_next.min(max_chunks_by_active_cap);
    let delta_chunks = (next_chunks as isize) - (inp.current_chunks as isize);

    ElasticVramRetreatDecision {
        next_chunks,
        delta_chunks,
        active_cap_mib,
        free_floor_mib,
        pressure_retreat_active,
    }
}

/// Proportional free-VRAM floor with runtime `--vram-headroom-pct` override (`clamped >= 12.0%`).
///
/// - Returns `0.0` for CPU-only (`vram_total_mib <= 0.0`) or non-finite `vram_total_mib`.
/// - Explicitly guards non-finite or `< 12.0` `headroom_pct` BEFORE clamping so `NaN` never
///   fails open to `768.0 MiB`.
#[must_use]
pub fn compute_free_vram_floor_mib_pct(vram_total_mib: f64, headroom_pct: f64) -> f64 {
    if !vram_total_mib.is_finite() || vram_total_mib <= 0.0 {
        return 0.0;
    }
    let effective_pct = if !headroom_pct.is_finite() || headroom_pct < MIN_VRAM_HEADROOM_PCT {
        MIN_VRAM_HEADROOM_PCT
    } else if headroom_pct > MAX_VRAM_HEADROOM_PCT {
        MAX_VRAM_HEADROOM_PCT
    } else {
        headroom_pct
    };
    ((effective_pct / 100.0) * vram_total_mib).max(MIN_VRAM_FLOOR_MIB)
}

/// Dynamic global VQ/expert slot capacity across `active_chunks` (`64 MiB` each) derived directly
/// from `ModelArchSpec` topology (`num_layers`, `experts_per_layer`, `bytes_per_expert`), with
/// `0` hardcoded `40L`/`256E`/`28`-slot/`MAX_SLAB_CHUNKS (362)` constants.
#[must_use]
pub fn chunks_to_global_vq_slots_dynamic(
    active_chunks: usize,
    num_layers: usize,
    experts_per_layer: usize,
    static_hot_per_layer: usize,
    bytes_per_expert: usize,
) -> usize {
    if active_chunks == 0 || num_layers == 0 || experts_per_layer == 0 || bytes_per_expert == 0 {
        return 0;
    }
    let Some(aligned_bytes) = bytes_per_expert.checked_add(63).map(|n| n & !63) else {
        return 0;
    };
    let slots_per_chunk = CHUNK_BYTES / aligned_bytes;
    if slots_per_chunk == 0 {
        return 0;
    }
    let s_hot = static_hot_per_layer.min(experts_per_layer);
    let max_cold = num_layers.saturating_mul(experts_per_layer - s_hot);
    active_chunks.saturating_mul(slots_per_chunk).min(max_cold)
}

/// Dynamic static-hot expert count per layer derived from live post-headroom free VRAM and
/// `ModelArchSpec` dimensions (`0` hardcoded `< 12_000 -> 8` / `16` tiers).
#[must_use]
pub fn static_hot_experts_dynamic(
    vram_total_mib: f64,
    vram_free_mib: f64,
    headroom_pct: f64,
    bytes_per_expert: usize,
    num_layers: usize,
    experts_per_layer: usize,
) -> usize {
    if !vram_total_mib.is_finite()
        || !vram_free_mib.is_finite()
        || vram_total_mib <= 0.0
        || vram_free_mib <= 0.0
        || bytes_per_expert == 0
        || num_layers == 0
        || experts_per_layer == 0
    {
        return 0;
    }
    let floor_mib = compute_free_vram_floor_mib_pct(vram_total_mib, headroom_pct);
    let slack_mib = vram_free_mib - floor_mib;
    if !slack_mib.is_finite() || slack_mib <= 0.0 {
        return 0;
    }
    let Some(per_slot_all_layers) = num_layers.checked_mul(bytes_per_expert) else {
        return 0;
    };
    let static_budget_bytes = (0.5 * slack_mib) * (1024.0 * 1024.0);
    let raw_f = (static_budget_bytes / (per_slot_all_layers as f64)).floor();
    if !raw_f.is_finite() || raw_f <= 0.0 {
        return 0;
    }
    if raw_f >= (experts_per_layer as f64) {
        experts_per_layer
    } else {
        raw_f as usize
    }
}

/// Dynamic `64 MiB` sub-arena chunk planner parameterized by `headroom_pct` and dynamic cold-table
/// ceiling (explicitly removing the legacy `MAX_SLAB_CHUNKS (362)` hard ceiling).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn plan_elastic_chunks_dynamic(
    vram_total_mib: f64,
    vram_free_mib: f64,
    headroom_pct: f64,
    current_chunks: usize,
    max_expand_per_turn: usize,
    num_layers: usize,
    experts_per_layer: usize,
    static_hot_per_layer: usize,
    bytes_per_expert: usize,
) -> (usize, isize) {
    if !vram_total_mib.is_finite()
        || !vram_free_mib.is_finite()
        || vram_total_mib <= 0.0
        || num_layers == 0
        || experts_per_layer == 0
        || bytes_per_expert == 0
    {
        return (0, -(current_chunks as isize));
    }
    let Some(aligned_bytes) = bytes_per_expert.checked_add(63).map(|n| n & !63) else {
        return (0, -(current_chunks as isize));
    };
    let slots_per_chunk = CHUNK_BYTES / aligned_bytes;
    if slots_per_chunk == 0 {
        return (0, -(current_chunks as isize));
    }
    let s_hot = static_hot_per_layer.min(experts_per_layer);
    let max_cold = num_layers.saturating_mul(experts_per_layer - s_hot);
    let cap = max_cold.div_ceil(slots_per_chunk);
    let cur_safe = current_chunks.min(cap);

    let floor_mib = compute_free_vram_floor_mib_pct(vram_total_mib, headroom_pct);
    if vram_free_mib < floor_mib {
        let deficit_mib = floor_mib - vram_free_mib;
        let release_f = (deficit_mib / (CHUNK_MIB as f64)).ceil();
        let release = if !release_f.is_finite() || release_f >= (cur_safe as f64) {
            cur_safe
        } else {
            (release_f as usize).min(cur_safe)
        };
        let nxt = cur_safe - release;
        return (nxt, (nxt as isize) - (current_chunks as isize));
    }

    let slack_mib = vram_free_mib - floor_mib;
    let two_chunks = 2.0 * (CHUNK_MIB as f64);
    if slack_mib >= two_chunks && cur_safe < cap {
        let grow_avail_f = ((slack_mib - (CHUNK_MIB as f64)) / (CHUNK_MIB as f64)).floor();
        let headroom = cap - cur_safe;
        let grow_avail = if !grow_avail_f.is_finite() || grow_avail_f >= (headroom as f64) {
            headroom
        } else if grow_avail_f <= 0.0 {
            0
        } else {
            grow_avail_f as usize
        };
        let grow = max_expand_per_turn.min(grow_avail).min(headroom);
        let nxt = cur_safe + grow;
        return (nxt, (nxt as isize) - (current_chunks as isize));
    }

    (cur_safe, (cur_safe as isize) - (current_chunks as isize))
}

/// Fail-closed policy parameters governing background VRAM/slab/PLE reclamation (`0 B` alloc).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackgroundReclaimPolicy {
    /// Idle seconds without inference requests before releasing VQ chunks & cold slab pages (default `30.0`).
    pub idle_reclaim_after_secs: f64,
    /// Linux `/proc/pressure/memory` `some avg10` warning threshold (`%`, default `5.0`).
    pub psi_mem_some_warn_pct: f64,
    /// Minimum desired `MemAvailable / MemTotal` ratio (default `0.25`).
    pub min_mem_available_ratio: f64,
    /// Minimum `MemAvailable` floor in MiB (default `4096.0`).
    pub min_mem_available_floor_mib: f64,
    /// Target `DHPLE001` RAM cache budget in MiB during idle reclamation (default `64.0`).
    pub idle_ple_target_mib: f64,
}

impl Default for BackgroundReclaimPolicy {
    fn default() -> Self {
        Self {
            idle_reclaim_after_secs: 30.0,
            psi_mem_some_warn_pct: 5.0,
            min_mem_available_ratio: 0.25,
            min_mem_available_floor_mib: 4096.0,
            idle_ple_target_mib: 64.0,
        }
    }
}

/// Live host RAM/PSI, GPU VRAM, idle duration, and headroom inputs for [`BackgroundReclaimPolicy::evaluate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReclaimSignals {
    pub psi_mem_some_avg10: f64,
    pub mem_available_mib: f64,
    pub mem_total_mib: f64,
    pub vram_free_mib: f64,
    pub vram_total_mib: f64,
    pub idle_secs: f64,
    pub headroom_pct: f64,
}

/// Pure deterministic reclamation actions emitted by [`BackgroundReclaimPolicy::evaluate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReclaimDecision {
    pub release_vram_chunks: bool,
    pub madvise_slab_dontneed: bool,
    pub ple_target_mib: Option<f64>,
    pub reason: &'static str,
}

impl BackgroundReclaimPolicy {
    /// Evaluate background reclamation precedence fail-closed (`0` `exp()`, `0 B` heap alloc).
    #[must_use]
    pub fn evaluate(&self, sig: &ReclaimSignals, active_vq_chunks: usize) -> ReclaimDecision {
        // Step 1: Fail-closed guard on all telemetry AND all policy threshold fields.
        if !sig.psi_mem_some_avg10.is_finite()
            || !sig.mem_available_mib.is_finite()
            || !sig.mem_total_mib.is_finite()
            || !sig.vram_free_mib.is_finite()
            || !sig.vram_total_mib.is_finite()
            || !sig.idle_secs.is_finite()
            || !sig.headroom_pct.is_finite()
            || !self.idle_reclaim_after_secs.is_finite()
            || !self.psi_mem_some_warn_pct.is_finite()
            || !self.min_mem_available_ratio.is_finite()
            || !self.min_mem_available_floor_mib.is_finite()
            || !self.idle_ple_target_mib.is_finite()
            || sig.mem_total_mib <= 0.0
            || sig.vram_total_mib < 0.0
            || self.idle_reclaim_after_secs < 0.0
            || self.psi_mem_some_warn_pct < 0.0
            || self.min_mem_available_ratio < 0.0
            || self.min_mem_available_floor_mib < 0.0
            || self.idle_ple_target_mib < 0.0
        {
            return ReclaimDecision {
                release_vram_chunks: true,
                madvise_slab_dontneed: true,
                ple_target_mib: Some(0.0),
                reason: "non_finite_telemetry_fail_closed",
            };
        }

        // Step 2: Critical PSI emergency clamp.
        if sig.psi_mem_some_avg10 >= 25.0 {
            return ReclaimDecision {
                release_vram_chunks: true,
                madvise_slab_dontneed: true,
                ple_target_mib: Some(0.0),
                reason: "psi_critical_clamp",
            };
        }

        // Step 3: Individual / combined pressure and idle triggers.
        let vram_deficit = sig.vram_total_mib > 0.0
            && sig.vram_free_mib
                < compute_free_vram_floor_mib_pct(sig.vram_total_mib, sig.headroom_pct)
            && active_vq_chunks > 0;
        let mem_floor =
            (self.min_mem_available_ratio * sig.mem_total_mib).max(self.min_mem_available_floor_mib);
        let ram_pressure =
            sig.psi_mem_some_avg10 >= self.psi_mem_some_warn_pct || sig.mem_available_mib < mem_floor;
        let is_idle = sig.idle_secs >= self.idle_reclaim_after_secs;

        let release_vram_chunks = vram_deficit || (is_idle && active_vq_chunks > 0);
        let madvise_slab_dontneed = ram_pressure || is_idle;
        let ple_target_mib = if ram_pressure {
            Some((0.125 * sig.mem_available_mib.max(0.0)).min(self.idle_ple_target_mib))
        } else if is_idle {
            Some(self.idle_ple_target_mib)
        } else {
            None
        };
        let reason = if ram_pressure && vram_deficit {
            "host_ram_and_vram_pressure"
        } else if ram_pressure {
            "host_ram_pressure"
        } else if vram_deficit {
            "vram_headroom_deficit"
        } else if is_idle {
            "idle_background_reclaim"
        } else {
            "healthy_steady_state"
        };

        ReclaimDecision {
            release_vram_chunks,
            madvise_slab_dontneed,
            ple_target_mib,
            reason,
        }
    }
}

// ============================================================================
// 2. Clause 9 — Global W-TinyLFU Periodic Right-Shift Decay & Admission
// ============================================================================

/// Canonical `W-TinyLFU` strict admission predicate (Einziger et al., ACM TOS 2017):
/// admits `cand_freq` strictly when `cand_freq > victim_freq`.
#[inline]
#[must_use]
pub const fn wtinylfu_should_admit(cand_freq: u16, victim_freq: u16) -> bool {
    cand_freq > victim_freq
}

/// Age every frequency counter in-place via logical right shift (`c >>= 1`).
#[inline]
pub fn wtinylfu_decay_shift_slice(counters: &mut [u16]) {
    for c in counters.iter_mut() {
        *c >>= 1;
    }
}

/// Periodic `W-TinyLFU` decay window `W = max(512, 8 * cap_global)`.
#[inline]
#[must_use]
pub const fn wtinylfu_decay_window(cap_global: usize) -> usize {
    let scaled = cap_global.saturating_mul(8);
    if scaled > 512 {
        scaled
    } else {
        512
    }
}

/// Coprime round-robin starting layer cursor `(token_step_idx * 7) % max(1, num_layers)`
/// ensuring every layer receives unbiased PCIe promotion opportunities across turns.
#[inline]
#[must_use]
pub const fn round_robin_start_layer(token_step_idx: u64, num_layers: usize) -> usize {
    let nl = if num_layers == 0 { 1 } else { num_layers };
    (token_step_idx.wrapping_mul(7) % (nl as u64)) as usize
}

/// Canonical 4-bit TinyLFU saturating frequency sketch ceiling (`0..=15`).
const WTINYLFU_MAX_COUNTER: u16 = 15;

/// Zero-allocation global `W-TinyLFU` routing frequency & 1-bit Doorkeeper tracker across
/// `[num_layers x experts_per_layer]` experts (`0 B` heap allocation after `new`).
#[derive(Debug, Clone)]
pub struct GlobalWTinyLfuTracker {
    num_layers: usize,
    experts_per_layer: usize,
    pub route_freqs: Vec<u16>,
    pub doorkeeper_bits: Vec<u64>,
    pub events_since_decay: usize,
    pub decay_shifts: u64,
}

impl GlobalWTinyLfuTracker {
    /// Pre-allocate frequency counters and 1-bit Doorkeeper bitset once.
    #[must_use]
    pub fn new(num_layers: usize, experts_per_layer: usize) -> Self {
        let total_slots = num_layers.saturating_mul(experts_per_layer);
        let words = total_slots.div_ceil(64);
        Self {
            num_layers,
            experts_per_layer,
            route_freqs: vec![0u16; total_slots],
            doorkeeper_bits: vec![0u64; words],
            events_since_decay: 0,
            decay_shifts: 0,
        }
    }

    #[inline]
    fn flat_index(&self, layer_idx: usize, expert_id: usize) -> Option<usize> {
        if layer_idx < self.num_layers && expert_id < self.experts_per_layer {
            Some(layer_idx * self.experts_per_layer + expert_id)
        } else {
            None
        }
    }

    /// Return whether the 1-bit Doorkeeper bit is set for `(layer_idx, expert_id)`.
    #[inline]
    #[must_use]
    pub fn doorkeeper_contains(&self, layer_idx: usize, expert_id: usize) -> bool {
        let Some(idx) = self.flat_index(layer_idx, expert_id) else {
            return false;
        };
        ((self.doorkeeper_bits[idx >> 6] >> (idx & 63)) & 1) != 0
    }

    /// Return the effective `W-TinyLFU` frequency `route_freq + doorkeeper_bit` (`0..=16`).
    #[inline]
    #[must_use]
    pub fn effective_freq(&self, layer_idx: usize, expert_id: usize) -> u16 {
        let Some(idx) = self.flat_index(layer_idx, expert_id) else {
            return 0;
        };
        let dk = ((self.doorkeeper_bits[idx >> 6] >> (idx & 63)) & 1) as u16;
        self.route_freqs[idx].saturating_add(dk)
    }

    /// Mark an expert as pre-populated at boot (sets 1-bit Doorkeeper without incrementing decay).
    #[inline]
    pub fn mark_boot_resident(&mut self, layer_idx: usize, expert_id: usize) {
        if let Some(idx) = self.flat_index(layer_idx, expert_id) {
            self.doorkeeper_bits[idx >> 6] |= 1u64 << (idx & 63);
        }
    }

    /// Immediately execute a `>>= 1` decay pass and clear the 1-bit Doorkeeper (`0 B` alloc).
    pub fn decay_now(&mut self) {
        wtinylfu_decay_shift_slice(&mut self.route_freqs);
        self.doorkeeper_bits.fill(0);
        self.events_since_decay = 0;
        self.decay_shifts = self.decay_shifts.saturating_add(1);
    }

    /// Record one routing event for `(layer_idx, expert_id)` with global dynamic capacity
    /// `cap_global`. Returns `(effective_freq_after, did_decay)` with `0 B` heap allocation.
    pub fn record_route(
        &mut self,
        layer_idx: usize,
        expert_id: usize,
        cap_global: usize,
    ) -> (u16, bool) {
        let Some(idx) = self.flat_index(layer_idx, expert_id) else {
            return (0, false);
        };
        let word = idx >> 6;
        let mask = 1u64 << (idx & 63);
        if (self.doorkeeper_bits[word] & mask) == 0 {
            self.doorkeeper_bits[word] |= mask;
        } else if self.route_freqs[idx] < WTINYLFU_MAX_COUNTER {
            self.route_freqs[idx] += 1;
        }

        self.events_since_decay = self.events_since_decay.saturating_add(1);
        let window = wtinylfu_decay_window(cap_global);
        let mut did_decay = false;
        if self.events_since_decay >= window {
            self.decay_now();
            did_decay = true;
        }
        (self.effective_freq(layer_idx, expert_id), did_decay)
    }

    /// Evaluate `W-TinyLFU` admission for a candidate expert against a victim frequency.
    #[inline]
    #[must_use]
    pub fn should_admit(
        &self,
        cand_layer: usize,
        cand_expert: usize,
        victim_freq: u16,
        cache_full: bool,
    ) -> bool {
        if !cache_full {
            return true;
        }
        wtinylfu_should_admit(self.effective_freq(cand_layer, cand_expert), victim_freq)
    }

    /// Reset all counters, Doorkeeper bits, and decay telemetry in-place (`0 B` alloc).
    pub fn reset(&mut self) {
        self.route_freqs.fill(0);
        self.doorkeeper_bits.fill(0);
        self.events_since_decay = 0;
        self.decay_shifts = 0;
    }
}

// ============================================================================
// 3. Clause 9 — Strictly Associative Per-Term Clamped Q24.40 (i64) Reduction
// ============================================================================

/// Number of fractional bits in signed `Q24.40` fixed-point accumulators.
pub const Q24_40_FRAC_BITS: u32 = 40;
/// `2^40` scaling factor for `f32 -> Q24.40` conversion.
pub const Q24_40_SCALE_F64: f64 = (1u64 << 40) as f64;
/// `2^-40` inverse scaling factor for `Q24.40 -> f32` conversion.
pub const Q24_40_INV_SCALE_F64: f64 = 1.0 / ((1u64 << 40) as f64);
/// Per-term magnitude rail (`2^19 = 524,288.0`), exact power of two in both binary32 and binary64.
pub const Q24_40_TERM_MAX_F32: f32 = 524_288.0;
/// Per-term signed `i64` rail (`1 << 59 = 576,460,752,303,423,488`).
pub const Q24_40_TERM_MAX_I64: i64 = 1i64 << 59;
/// Maximum terms per associative `Q24.40` sum (`15 * 2^59 < i64::MAX`, guaranteeing `0` overflow).
pub const Q24_40_MAX_TERMS: usize = 15;

/// Convert a single weighted `f32` contribution to signed `Q24.40` (`i64`) clamped at entry to
/// `±2^19` (`±(1 << 59)` LSB).
///
/// - Non-finite inputs (`NaN`, `±Inf`) fail closed to `(0, true)`.
/// - Finite inputs exceeding `±524,288.0` clamp to `±Q24_40_TERM_MAX_I64` and return `was_clamped = true`.
#[inline]
#[must_use]
pub fn f32_to_q24_40(val: f32) -> (i64, bool) {
    if !val.is_finite() {
        return (0, true);
    }
    let mut was_clamped = false;
    let clamped = if val > Q24_40_TERM_MAX_F32 {
        was_clamped = true;
        Q24_40_TERM_MAX_F32
    } else if val < -Q24_40_TERM_MAX_F32 {
        was_clamped = true;
        -Q24_40_TERM_MAX_F32
    } else {
        val
    };
    let mut q = (f64::from(clamped) * Q24_40_SCALE_F64).round_ties_even() as i64;
    if q > Q24_40_TERM_MAX_I64 {
        q = Q24_40_TERM_MAX_I64;
        was_clamped = true;
    } else if q < -Q24_40_TERM_MAX_I64 {
        q = -Q24_40_TERM_MAX_I64;
        was_clamped = true;
    }
    (q, was_clamped)
}

/// Convert a signed `Q24.40` (`i64`) accumulator back to `f32`.
#[inline]
#[must_use]
pub fn q24_40_to_f32(acc: i64) -> f32 {
    ((acc as f64) * Q24_40_INV_SCALE_F64) as f32
}

/// Cross-tier `0`-ULP bit-identical IEEE-754 `f32` `exp(x)` matching `VQ165_2D_GATE_UP_SWIGLU_F32_PTX`
/// (exact non-FMA `mul.rn.f32` + `add.rn.f32` Cody-Waite degree-5 polynomial + exact integer `2^k`,
/// clamped to `[-87.0, 87.0]` so `k in [-126, 126]` has zero subnormal/FTZ divergence between
/// NVIDIA `sm_89` PTX and x86-64 CPU).
#[inline]
#[must_use]
pub fn vq165_exp_deterministic_f32(x: f32) -> f32 {
    let xc = x.clamp(-87.0f32, 87.0f32);
    let k = (xc * f32::from_bits(0x3FB8_AA3B)).round_ties_even();
    let r1 = xc + (k * f32::from_bits(0xBF31_7200));
    let r = r1 + (k * f32::from_bits(0xB5BF_BE8E));
    let mut p = f32::from_bits(0x3C08_8889);
    p = (p * r) + f32::from_bits(0x3D2A_AAAB);
    p = (p * r) + f32::from_bits(0x3E2A_AAAB);
    p = (p * r) + f32::from_bits(0x3F00_0000);
    p = (p * r) + 1.0f32;
    p = (p * r) + 1.0f32;
    let ki = k as i32;
    let pow2k = f32::from_bits(((ki + 127) as u32) << 23);
    pow2k * p
}

/// Cross-tier `0`-ULP bit-identical `SwiGLU(gate, up)` element matching GPU `VQ165` PTX and CPU
/// `ColdExpertWorkerPool` (`(g * (1.0 / (1.0 + exp_det(-g)))) * u`).
#[inline]
#[must_use]
pub fn vq165_swiglu_elem_f32(g: f32, u: f32) -> f32 {
    let sig = 1.0f32 / (1.0f32 + vq165_exp_deterministic_f32(-g));
    (g * sig) * u
}

/// Strictly associative, cache-agnostic `Q24.40` cross-tier reduction of GPU and CPU contributions.
///
/// Rejects `gpu_contribs.len() + cpu_contribs.len() > Q24_40_MAX_TERMS` (`15`).
/// Because every term satisfies `|q_term| <= 2^59` and `15 * 2^59 < i64::MAX`, intermediate and
/// merged `i64` sums NEVER overflow and yield `0 LSB` drift across all GPU/CPU splits and
/// permutations, even under extreme mixed-sign `±1e9` outliers.
pub fn q24_40_cross_tier_reduce(
    gpu_contribs: &[f32],
    cpu_contribs: &[f32],
) -> Result<(f32, i64, usize), &'static str> {
    let total_terms = gpu_contribs.len().saturating_add(cpu_contribs.len());
    if total_terms > Q24_40_MAX_TERMS {
        return Err("Q24.40 reduction supports at most 15 terms");
    }
    let mut gpu_acc: i64 = 0;
    let mut cpu_acc: i64 = 0;
    let mut clamp_count: usize = 0;

    for &u in gpu_contribs {
        let (q, clamped) = f32_to_q24_40(u);
        gpu_acc += q;
        clamp_count += usize::from(clamped);
    }
    for &u in cpu_contribs {
        let (q, clamped) = f32_to_q24_40(u);
        cpu_acc += q;
        clamp_count += usize::from(clamped);
    }
    let merged_i64 = gpu_acc + cpu_acc;
    Ok((q24_40_to_f32(merged_i64), merged_i64, clamp_count))
}

// ============================================================================
// 4. Clause 10 — Zero-Alloc Weight-Free CausalSuffixAutomatonDrafter (SAM)
// ============================================================================

/// Default causal ring capacity (`4096` committed tokens).
pub const SAM_DEFAULT_MAX_RING: usize = 4096;
/// Pre-allocated SAM state table capacity (`8200 >= 2 * 4096`).
pub const SAM_DEFAULT_MAX_STATES: usize = 8200;
/// Fixed bigram anchor history depth per `(tok_a, tok_b)` key.
pub const SAM_BIGRAM_BUCKET_DEPTH: usize = 6;

const SAM_NONE: u32 = u32::MAX;

#[derive(Debug, Clone, Copy)]
struct SamEdge {
    tok: u32,
    to: u32,
    next_edge: u32,
}

#[derive(Debug, Clone, Copy)]
struct SamBigramBucket {
    key_a: u32,
    key_b: u32,
    positions: [u32; SAM_BIGRAM_BUCKET_DEPTH],
    len: u8,
    occupied: bool,
}

impl Default for SamBigramBucket {
    fn default() -> Self {
        Self {
            key_a: 0,
            key_b: 0,
            positions: [0u32; SAM_BIGRAM_BUCKET_DEPTH],
            len: 0,
            occupied: false,
        }
    }
}

#[inline]
const fn hash_bigram(a: u32, b: u32) -> usize {
    let mut x = ((a as u64) << 32) | (b as u64);
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    x ^= x >> 33;
    x = x.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    x ^= x >> 33;
    x as usize
}

/// Zero-allocation weight-free causal Suffix Automaton (SAM) drafter over prompt + committed
/// tokens `[1..t]`.
///
/// All token rings, SAM state/edge pools, tail-reset scratch, and fixed `[u32; 6]` open-addressed
/// bigram anchor tables are pre-allocated once in [`CausalSuffixAutomatonDrafter::new`],
/// guaranteeing `0 B` heap allocation during both [`insert_token`] (including ring resets) and
/// [`query_draft_into`].
#[derive(Debug, Clone)]
pub struct CausalSuffixAutomatonDrafter {
    max_ring: usize,
    tokens: Vec<u32>,
    tokens_len: usize,
    tail_scratch: Vec<u32>,
    // Fixed SAM state tables (`len == max_states`)
    head_edge: Vec<u32>,
    link: Vec<i32>,
    length: Vec<u32>,
    last_endpos: Vec<i32>,
    num_states: usize,
    last_state: usize,
    // Fixed SAM edge pool (`len == max_edges >= 3 * max_ring + 64`)
    edges: Vec<SamEdge>,
    num_edges: usize,
    // Power-of-two open-addressed bigram anchor table (`cap >= 2 * max_ring`, fixed `[u32; 6]`)
    bigram_table: Vec<SamBigramBucket>,
    bigram_mask: usize,
    occupied_slots: Vec<u32>,
    occupied_count: usize,
}

impl Default for CausalSuffixAutomatonDrafter {
    fn default() -> Self {
        Self::new()
    }
}

impl CausalSuffixAutomatonDrafter {
    /// Construct a drafter with canonical `max_ring = 4096` and `max_states = 8200`.
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(SAM_DEFAULT_MAX_RING, SAM_DEFAULT_MAX_STATES)
    }

    /// Construct a drafter with custom `max_ring` and `max_states` (clamped safely to hold
    /// `2 * max_ring + 8` states and `>= 2 * max_ring` power-of-two bigram buckets).
    #[must_use]
    pub fn with_capacity(max_ring: usize, max_states: usize) -> Self {
        let eff_ring = max_ring.max(8);
        let eff_states = max_states.max(eff_ring.saturating_mul(2).saturating_add(8));
        // Classic SAM edge upper bound: `<= 3 * L - 4` transitions even including all clones.
        let eff_edges = eff_ring.saturating_mul(3).saturating_add(64);
        let bigram_cap = eff_ring.saturating_mul(2).next_power_of_two().max(16);

        let mut head_edge = vec![SAM_NONE; eff_states];
        let mut link = vec![0i32; eff_states];
        let mut length = vec![0u32; eff_states];
        let mut last_endpos = vec![-1i32; eff_states];
        head_edge[0] = SAM_NONE;
        link[0] = -1;
        length[0] = 0;
        last_endpos[0] = -1;

        Self {
            max_ring: eff_ring,
            tokens: vec![0u32; eff_ring],
            tokens_len: 0,
            tail_scratch: vec![0u32; eff_ring],
            head_edge,
            link,
            length,
            last_endpos,
            num_states: 1,
            last_state: 0,
            edges: vec![
                SamEdge {
                    tok: 0,
                    to: 0,
                    next_edge: SAM_NONE,
                };
                eff_edges
            ],
            num_edges: 0,
            bigram_table: vec![SamBigramBucket::default(); bigram_cap],
            bigram_mask: bigram_cap - 1,
            occupied_slots: vec![0u32; eff_ring.saturating_add(16)],
            occupied_count: 0,
        }
    }

    /// Number of committed tokens currently stored in the causal ring.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.tokens_len
    }

    /// Whether the causal ring is empty.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.tokens_len == 0
    }

    /// Clear all SAM states and bigram anchors in-place (`0 B` heap allocation).
    pub fn clear(&mut self) {
        self.tokens_len = 0;
        self.num_states = 1;
        self.last_state = 0;
        self.num_edges = 0;
        self.head_edge[0] = SAM_NONE;
        self.link[0] = -1;
        self.length[0] = 0;
        self.last_endpos[0] = -1;
        for i in 0..self.occupied_count {
            let slot = self.occupied_slots[i] as usize;
            self.bigram_table[slot].occupied = false;
            self.bigram_table[slot].len = 0;
        }
        self.occupied_count = 0;
    }

    #[inline]
    fn find_edge(&self, state: usize, tok: u32) -> Option<usize> {
        let mut e = self.head_edge[state];
        while e != SAM_NONE {
            let edge = self.edges[e as usize];
            if edge.tok == tok {
                return Some(e as usize);
            }
            e = edge.next_edge;
        }
        None
    }

    #[inline]
    fn find_trans(&self, state: usize, tok: u32) -> Option<usize> {
        self.find_edge(state, tok)
            .map(|e_idx| self.edges[e_idx].to as usize)
    }

    #[inline]
    fn push_edge(&mut self, state: usize, tok: u32, to: usize) {
        if self.num_edges >= self.edges.len() {
            return;
        }
        let e_idx = self.num_edges;
        self.num_edges += 1;
        self.edges[e_idx] = SamEdge {
            tok,
            to: to as u32,
            next_edge: self.head_edge[state],
        };
        self.head_edge[state] = e_idx as u32;
    }

    #[inline]
    fn insert_bigram_pos(&mut self, key_a: u32, key_b: u32, end_pos: u32) {
        let mut idx = hash_bigram(key_a, key_b) & self.bigram_mask;
        let max_probes = self.bigram_table.len();
        for _ in 0..max_probes {
            let bucket = &mut self.bigram_table[idx];
            if !bucket.occupied {
                bucket.occupied = true;
                bucket.key_a = key_a;
                bucket.key_b = key_b;
                bucket.positions[0] = end_pos;
                bucket.len = 1;
                if self.occupied_count < self.occupied_slots.len() {
                    self.occupied_slots[self.occupied_count] = idx as u32;
                    self.occupied_count += 1;
                }
                return;
            }
            if bucket.key_a == key_a && bucket.key_b == key_b {
                let len = bucket.len as usize;
                if len < SAM_BIGRAM_BUCKET_DEPTH {
                    bucket.positions[len] = end_pos;
                    bucket.len = (len + 1) as u8;
                } else {
                    for i in 0..(SAM_BIGRAM_BUCKET_DEPTH - 1) {
                        bucket.positions[i] = bucket.positions[i + 1];
                    }
                    bucket.positions[SAM_BIGRAM_BUCKET_DEPTH - 1] = end_pos;
                }
                return;
            }
            idx = (idx + 1) & self.bigram_mask;
        }
    }

    #[inline]
    fn lookup_bigram(&self, key_a: u32, key_b: u32) -> Option<&SamBigramBucket> {
        let mut idx = hash_bigram(key_a, key_b) & self.bigram_mask;
        let max_probes = self.bigram_table.len();
        for _ in 0..max_probes {
            let bucket = &self.bigram_table[idx];
            if !bucket.occupied {
                return None;
            }
            if bucket.key_a == key_a && bucket.key_b == key_b {
                return Some(bucket);
            }
            idx = (idx + 1) & self.bigram_mask;
        }
        None
    }

    fn reset_from_tail(&mut self) {
        let keep_len = self.max_ring / 2;
        let start = self.tokens_len.saturating_sub(keep_len);
        let actual_keep = self.tokens_len - start;
        self.tail_scratch[..actual_keep].copy_from_slice(&self.tokens[start..self.tokens_len]);
        self.clear();
        for i in 0..actual_keep {
            let tok = self.tail_scratch[i];
            self.insert_token_unchecked(tok);
        }
    }

    /// Strictly causal append of one prompt or verified/committed token (`0 B` heap allocation).
    pub fn insert_token(&mut self, tok: u32) {
        if self.tokens_len >= self.max_ring || self.num_states + 2 >= self.head_edge.len() {
            self.reset_from_tail();
        }
        self.insert_token_unchecked(tok);
    }

    fn insert_token_unchecked(&mut self, tok: u32) {
        let pos = self.tokens_len;
        self.tokens[pos] = tok;
        self.tokens_len += 1;

        let cur = self.num_states;
        self.num_states += 1;
        self.head_edge[cur] = SAM_NONE;
        self.length[cur] = self.length[self.last_state] + 1;
        self.link[cur] = 0;
        self.last_endpos[cur] = pos as i32;

        let mut p: i32 = self.last_state as i32;
        while p != -1 && self.find_edge(p as usize, tok).is_none() {
            let pu = p as usize;
            if pu > 0 && pos > 0 {
                self.last_endpos[pu] = (pos - 1) as i32;
            }
            self.push_edge(pu, tok, cur);
            p = self.link[pu];
        }

        if p == -1 {
            self.link[cur] = 0;
        } else {
            let pu = p as usize;
            let q = self.find_trans(pu, tok).unwrap_or(0);
            if self.length[pu] + 1 == self.length[q] {
                if pos > 0 {
                    self.last_endpos[pu] = (pos - 1) as i32;
                }
                self.link[cur] = q as i32;
            } else {
                let clone = self.num_states;
                self.num_states += 1;
                self.head_edge[clone] = SAM_NONE;
                self.length[clone] = self.length[pu] + 1;
                self.link[clone] = self.link[q];
                self.last_endpos[clone] = self.last_endpos[q];

                // Copy outgoing edges of `q` to `clone` using the pre-allocated edge pool.
                let mut e = self.head_edge[q];
                while e != SAM_NONE {
                    let edge = self.edges[e as usize];
                    self.push_edge(clone, edge.tok, edge.to as usize);
                    e = edge.next_edge;
                }

                let mut pp = p;
                while pp != -1 {
                    let ppu = pp as usize;
                    if let Some(edge_idx) = self.find_edge(ppu, tok) {
                        if self.edges[edge_idx].to as usize == q {
                            self.edges[edge_idx].to = clone as u32;
                            pp = self.link[ppu];
                            continue;
                        }
                    }
                    break;
                }

                self.link[q] = clone as i32;
                self.link[cur] = clone as i32;
            }
        }

        self.last_state = cur;
        if pos >= 2 {
            self.insert_bigram_pos(self.tokens[pos - 2], self.tokens[pos - 1], (pos - 1) as u32);
        }
    }

    /// Match the longest causal suffix of `tokens[0..n]` appearing earlier in `tokens[0..n-1]`
    /// via SAM + fixed `[u32; 6]` bigram anchor buckets, writing up to `max_draft` continuation
    /// tokens into `out_drafts`.
    ///
    /// Returns `(best_suffix_len, draft_count)` with **`0 B` heap allocation**.
    #[must_use]
    pub fn query_draft_into(
        &self,
        max_draft: usize,
        max_match_window: usize,
        out_drafts: &mut [u32],
    ) -> (usize, usize) {
        let n = self.tokens_len;
        let eff_max_draft = max_draft.min(out_drafts.len());
        if n < 3 || eff_max_draft == 0 || max_match_window < 2 {
            return (0, 0);
        }

        let Some(bucket) = self.lookup_bigram(self.tokens[n - 2], self.tokens[n - 1]) else {
            return (0, 0);
        };
        let cand_len = bucket.len as usize;
        if cand_len == 0 {
            return (0, 0);
        }

        let w = max_match_window.min(n - 1);
        let mut best_len = 0usize;
        let mut best_end = usize::MAX;

        for ci in (0..cand_len).rev() {
            let end_inclusive = bucket.positions[ci] as usize;
            let max_k = w.min(end_inclusive + 1);
            let mut k = 2usize;
            while k < max_k && self.tokens[end_inclusive - k] == self.tokens[n - 1 - k] {
                k += 1;
            }
            let mut st = 0usize;
            let mut ok = true;
            for &t in &self.tokens[(n - k)..n] {
                match self.find_trans(st, t) {
                    Some(nxt) => st = nxt,
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && k > best_len {
                best_len = k;
                best_end = end_inclusive + 1;
                if best_len == w {
                    break;
                }
            }
        }

        if best_len < 2 || best_end >= n {
            return (0, 0);
        }

        let copy_end = n.min(best_end + eff_max_draft);
        let count = copy_end - best_end;
        out_drafts[..count].copy_from_slice(&self.tokens[best_end..copy_end]);
        (best_len, count)
    }
}

// ============================================================================
// 5. Clause 10 — Fail-Closed CausalOnlineRidgeGate & Dual-Slot DeltaNet Planner
// ============================================================================

/// Interactive dGPU per-step WCET latency ceiling (`28.0 ms`).
pub const STEP_WCET_MS: f32 = 28.0;
/// `0 GiB` CPU-only batch step WCET latency ceiling (`84.0 ms`).
pub const CPU_ONLY_STEP_WCET_MS: f32 = 84.0;

const RIDGE_TOP_K: f64 = 8.0;

/// Fail-closed `L2`-regularized Recursive Least Squares (`5x5` `f32` Online Ridge) speculative
/// verification width gate (`M in {1, 2, 4}`).
///
/// Guarantees:
/// 1. Strict `is_finite()` validation of ALL inputs and internal state BEFORE any `max`/`min`
///    clamp -> any `NaN`/`±Inf` or `step_wcet_ms <= 0.0` immediately returns `(1, 0.0, None)`.
/// 2. Fail-closed `M = 1` on `vram_pressure`, `suffix_len < 2`, `avail_drafts == 0`, or
///    `consec_zero_accept >= 2`.
/// 3. Unconditional `dt_hat > step_wcet_ms` WCET cap (`Nit N2-r1`, zero `h_gpu < 0.98` bypass).
#[derive(Debug, Clone, PartialEq)]
pub struct CausalOnlineRidgeGate {
    pub p_mat: [[f32; 5]; 5],
    pub w: [f32; 5],
    pub alpha_ema: f32,
    pub consec_zero_accept: u32,
    pub forgetting: f32,
    pub gamma_margin: f32,
}

impl Default for CausalOnlineRidgeGate {
    fn default() -> Self {
        Self::new(1.0, 0.985, 1.04)
    }
}

impl CausalOnlineRidgeGate {
    /// Construct a fresh `CausalOnlineRidgeGate` calibrated to the `general_90tps` prior.
    #[must_use]
    pub fn new(lambda_reg: f32, forgetting: f32, gamma_margin: f32) -> Self {
        let inv_lam = 1.0f32 / lambda_reg.max(1e-6);
        let mut p_mat = [[0.0f32; 5]; 5];
        for (i, row) in p_mat.iter_mut().enumerate() {
            row[i] = inv_lam;
        }
        Self {
            p_mat,
            w: [0.04, 0.52, 0.32, 0.28, 0.04],
            alpha_ema: 0.35,
            consec_zero_accept: 0,
            forgetting,
            gamma_margin,
        }
    }

    /// Return `true` iff every internal float parameter and covariance entry is finite and valid.
    #[must_use]
    pub fn state_is_finite(&self) -> bool {
        if !self.alpha_ema.is_finite()
            || !self.forgetting.is_finite()
            || self.forgetting <= 0.0
            || !self.gamma_margin.is_finite()
            || self.gamma_margin <= 0.0
        {
            return false;
        }
        for &wi in &self.w {
            if !wi.is_finite() {
                return false;
            }
        }
        for row in &self.p_mat {
            for &v in row {
                if !v.is_finite() {
                    return false;
                }
            }
        }
        true
    }

    /// Build the normalized 5D feature vector `[1, l_norm, alpha_ema, margin, h_gpu]`.
    /// Returns `None` if ANY input or internal state is non-finite (checked before any clamp).
    #[must_use]
    pub fn features(&self, suffix_len: usize, top1_margin: f32, h_gpu: f32) -> Option<[f32; 5]> {
        if !top1_margin.is_finite() || !h_gpu.is_finite() || !self.state_is_finite() {
            return None;
        }
        let l_norm = (suffix_len.min(8) as f32) / 8.0;
        let m_clamped = top1_margin.clamp(0.0, 1.0);
        let h_clamped = h_gpu.clamp(0.0, 1.0);
        Some([1.0, l_norm, self.alpha_ema, m_clamped, h_clamped])
    }

    /// Predict per-draft acceptance probability `alpha_hat in [0.0, 0.96]`, returning `0.0` on any
    /// non-finite input or state.
    #[must_use]
    pub fn predict_alpha(&self, z: &[f32; 5]) -> f32 {
        if !self.state_is_finite() || z.iter().any(|v| !v.is_finite()) {
            return 0.0;
        }
        // Mirror Python `quantize_f32=True`: multiply each term in `f32`, accumulate in `f64`.
        let mut raw = 0.0f64;
        for i in 0..5 {
            raw += f64::from(self.w[i] * z[i]);
        }
        if !raw.is_finite() {
            return 0.0;
        }
        (raw as f32).clamp(0.0, 0.96)
    }

    /// Analytical step latency proxy (`ms`) for `M in {1, 2, 4}` calibrated to `2,371,840 B`
    /// `VQFF` experts, `35.2 GB/s` sustained DDR4 (`0.0740 ms/cold miss`), and `410–504 GB/s`
    /// GDDR6X (`0.0058 ms/hit`).
    #[must_use]
    pub fn predicted_step_cost_ms(m_width: usize, h_gpu: f32, cpu_only: bool) -> f32 {
        if !h_gpu.is_finite() || m_width < 1 {
            return f32::INFINITY;
        }
        let mw = m_width as f64;
        let union_mult = if m_width == 1 {
            1.0
        } else if m_width == 2 {
            1.42
        } else {
            1.85
        };
        let num_layers = GENERAL_90TPS_NUM_LAYERS as f64;
        let experts_per_layer = GENERAL_90TPS_EXPERTS_PER_LAYER as f64;

        if cpu_only {
            let spine_cpu = 21.60 + 1.15 * (mw - 1.0);
            let u_cold = experts_per_layer.min(RIDGE_TOP_K * union_mult);
            let extra_evals = (RIDGE_TOP_K * mw - u_cold).max(0.0);
            let cost =
                spine_cpu + num_layers * (0.018 + 0.0740 * u_cold + 0.0035 * extra_evals);
            return cost as f32;
        }

        let h = f64::from(h_gpu).clamp(0.0, 1.0);
        let n_hit_1 = RIDGE_TOP_K * h;
        let n_miss_1 = RIDGE_TOP_K * (1.0 - h);
        let u_hit = experts_per_layer.min(n_hit_1 * union_mult);
        let u_miss = experts_per_layer.min(n_miss_1 * union_mult);
        let gpu_evals = n_hit_1 * mw;
        let cold_extra = (n_miss_1 * mw - u_miss).max(0.0);

        let spine = 5.55 + 0.52 * (mw - 1.0);
        let t_gpu_l = if u_hit > 1e-6 {
            0.0080 + 0.0058 * u_hit + 0.0014 * gpu_evals
        } else {
            0.0
        };
        let miss_prob_layer = 1.0 - h.powf((RIDGE_TOP_K * union_mult).min(20.0));
        let t_cpu_l = (0.0080 * miss_prob_layer) + 0.0740 * u_miss + 0.0035 * cold_extra;
        let t_dma_l = 0.055 * miss_prob_layer;
        let cost = spine + num_layers * (t_gpu_l.max(t_cpu_l) + t_dma_l) + 0.16;
        cost as f32
    }

    /// v3.4 analytical step latency proxy (`ms`) explicitly adding sequential `Gated DeltaNet`
    /// `S`-state update cost `+0.32 ms * (M - 1)` when `has_deltanet == true` (`U2-3`).
    #[must_use]
    pub fn predicted_step_cost_ms_v34(
        m_width: usize,
        h_gpu: f32,
        cpu_only: bool,
        has_deltanet: bool,
    ) -> f32 {
        let base = Self::predicted_step_cost_ms(m_width, h_gpu, cpu_only);
        if !base.is_finite() {
            return f32::INFINITY;
        }
        (f64::from(base) + deltanet_sequential_s_state_cost_ms(m_width, has_deltanet)) as f32
    }

    /// v3.4 `T >= 0` speculative batch width selector (`M in {1, 2, 3, 4}`) incorporating:
    /// 1. Recursive geometric depth decay `alpha_j = alpha_0 * gamma^j` (`0.78^j` for `1L MTP`,
    ///    `0.82^j` for `SAM`).
    /// 2. Explicit sequential `DeltaNet` `S`-state update cost `+0.32 ms * (M - 1)`.
    /// 3. Peak-probability gate for `0-MiB` `SAM` fallback when `temperature > 0.0`.
    /// 4. Unconditional `step_wcet_ms` ceiling and fail-closed `NaN`/`Inf` validation.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn select_m_v34(
        &self,
        source: SpeculationDraftSource,
        suffix_len: usize,
        avail_drafts: usize,
        top1_margin: f32,
        h_gpu: f32,
        temperature: f32,
        target_peak_prob: f32,
        has_deltanet: bool,
        vram_pressure: bool,
        step_wcet_ms: f32,
        cpu_only: bool,
    ) -> (usize, f32, Option<[f32; 5]>) {
        if !top1_margin.is_finite()
            || !h_gpu.is_finite()
            || !temperature.is_finite()
            || !target_peak_prob.is_finite()
            || !step_wcet_ms.is_finite()
            || step_wcet_ms <= 0.0
            || !self.state_is_finite()
        {
            return (1, 0.0, None);
        }

        let Some(z) = self.features(suffix_len, top1_margin, h_gpu) else {
            return (1, 0.0, None);
        };
        let alpha_hat = self.predict_alpha(&z);
        if !alpha_hat.is_finite() {
            return (1, 0.0, None);
        }

        if source == SpeculationDraftSource::DisabledM1
            || vram_pressure
            || avail_drafts == 0
            || self.consec_zero_accept >= 2
        {
            return (1, alpha_hat, Some(z));
        }

        let depth_decay_gamma: f64 = match source {
            SpeculationDraftSource::Native1LMtp => f64::from(DEFAULT_MTP_DEPTH_DECAY_GAMMA),
            SpeculationDraftSource::SuffixAutomatonSam
            | SpeculationDraftSource::PromptLookupNgram => {
                if suffix_len < 2
                    || !sam_peak_prob_allows_draft(
                        target_peak_prob,
                        temperature,
                        DEFAULT_SAM_T_GT_0_MIN_PEAK_PROB,
                    )
                {
                    return (1, alpha_hat, Some(z));
                }
                f64::from(DEFAULT_SAM_DEPTH_DECAY_GAMMA)
            }
            SpeculationDraftSource::DisabledM1 => return (1, alpha_hat, Some(z)),
        };

        let j1 = Self::predicted_step_cost_ms_v34(1, h_gpu, cpu_only, has_deltanet);
        if !j1.is_finite() || j1 <= 0.0 {
            return (1, alpha_hat, Some(z));
        }

        let mut best_m = 1usize;
        let mut best_j = j1 / self.gamma_margin;
        for m_cand in [2usize, 3usize, 4usize] {
            if avail_drafts < (m_cand - 1) {
                continue;
            }
            let dt_hat = Self::predicted_step_cost_ms_v34(m_cand, h_gpu, cpu_only, has_deltanet);
            if !dt_hat.is_finite() || dt_hat > step_wcet_ms {
                continue;
            }
            let tau_hat = expected_accepted_tokens_geometric_decay(
                f64::from(alpha_hat),
                m_cand,
                depth_decay_gamma,
            );
            let j_cand = (f64::from(dt_hat) / tau_hat.max(1.0)) as f32;
            if j_cand.is_finite() && j_cand <= best_j {
                best_j = j_cand;
                best_m = m_cand;
            }
        }

        (best_m, alpha_hat, Some(z))
    }

    /// Select verification batch width `M in {1, 2, 4}` -> `(selected_m, predicted_alpha, features)`.
    ///
    /// - Returns `(1, 0.0, None)` immediately on ANY non-finite input/state or `step_wcet_ms <= 0.0`.
    /// - Enforces fail-closed `M = 1` on `vram_pressure`, `suffix_len < 2`, `avail_drafts == 0`,
    ///   or `consec_zero_accept >= 2`.
    /// - Enforces unconditional `dt_hat > step_wcet_ms` (`Nit N2-r1`).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn select_m(
        &self,
        suffix_len: usize,
        avail_drafts: usize,
        top1_margin: f32,
        h_gpu: f32,
        vram_pressure: bool,
        step_wcet_ms: f32,
        cpu_only: bool,
    ) -> (usize, f32, Option<[f32; 5]>) {
        if !top1_margin.is_finite()
            || !h_gpu.is_finite()
            || !step_wcet_ms.is_finite()
            || step_wcet_ms <= 0.0
            || !self.state_is_finite()
        {
            return (1, 0.0, None);
        }

        let Some(z) = self.features(suffix_len, top1_margin, h_gpu) else {
            return (1, 0.0, None);
        };
        let alpha_hat = self.predict_alpha(&z);
        if !alpha_hat.is_finite() {
            return (1, 0.0, None);
        }

        if vram_pressure || suffix_len < 2 || avail_drafts == 0 || self.consec_zero_accept >= 2 {
            return (1, alpha_hat, Some(z));
        }

        let j1 = Self::predicted_step_cost_ms(1, h_gpu, cpu_only);
        if !j1.is_finite() || j1 <= 0.0 {
            return (1, alpha_hat, Some(z));
        }

        let mut best_m = 1usize;
        let mut best_j = j1 / self.gamma_margin;
        let wcet_cap = step_wcet_ms;

        for m_cand in [2usize, 4usize] {
            if avail_drafts < (m_cand - 1) {
                continue;
            }
            let dt_hat = Self::predicted_step_cost_ms(m_cand, h_gpu, cpu_only);
            if !dt_hat.is_finite() {
                continue;
            }
            // Unconditional WCET ceiling (`Nit N2-r1`, no `h_gpu < 0.98` bypass).
            if dt_hat > wcet_cap {
                continue;
            }
            let mut tau_hat = 1.0f64;
            let mut a_pow = 1.0f64;
            for _ in 1..m_cand {
                a_pow *= f64::from(alpha_hat);
                tau_hat += a_pow;
            }
            let j_cand = (f64::from(dt_hat) / tau_hat.max(1.0)) as f32;
            if j_cand.is_finite() && j_cand <= best_j {
                best_j = j_cand;
                best_m = m_cand;
            }
        }

        (best_m, alpha_hat, Some(z))
    }

    /// Causal RLS update from realized draft acceptance `realized_alpha in [0, 1]`.
    ///
    /// Includes `2`-consecutive-zero-acceptance fast backoff and instant causal shadow recovery
    /// when a backed-off shadow draft matches (`y > 1e-6`).
    pub fn update(&mut self, z: &[f32; 5], realized_alpha: f32, is_shadow: bool) {
        if !realized_alpha.is_finite()
            || z.iter().any(|v| !v.is_finite())
            || !self.state_is_finite()
        {
            return;
        }

        let y = realized_alpha.clamp(0.0, 1.0);
        let was_backed_off = self.consec_zero_accept >= 2;
        if y <= 1e-6 {
            self.consec_zero_accept = self.consec_zero_accept.saturating_add(1);
            if self.consec_zero_accept >= 2 {
                self.alpha_ema = (self.alpha_ema * 0.45).min(0.12);
                if is_shadow {
                    return;
                }
            }
        } else {
            self.consec_zero_accept = 0;
            if was_backed_off {
                self.alpha_ema = self.alpha_ema.max(0.38);
            }
        }

        let mut pz = [0.0f32; 5];
        for i in 0..5 {
            let mut acc = 0.0f64;
            for j in 0..5 {
                acc += f64::from(self.p_mat[i][j] * z[j]);
            }
            pz[i] = acc as f32;
        }

        let mut z_pz = 0.0f64;
        for i in 0..5 {
            z_pz += f64::from(z[i] * pz[i]);
        }
        let denom = (f64::from(self.forgetting) + z_pz) as f32;
        if !denom.is_finite() || denom <= 1e-8 {
            return;
        }

        let mut gain = [0.0f32; 5];
        for i in 0..5 {
            gain[i] = pz[i] / denom;
        }

        let mut pred = 0.0f64;
        for i in 0..5 {
            pred += f64::from(self.w[i] * z[i]);
        }
        let err = (f64::from(y) - pred) as f32;
        for i in 0..5 {
            self.w[i] += gain[i] * err;
        }

        let inv_f = 1.0f32 / self.forgetting;
        let mut new_p = [[0.0f32; 5]; 5];
        for i in 0..5 {
            for j in 0..5 {
                let raw = (self.p_mat[i][j] - gain[i] * pz[j]) * inv_f;
                new_p[i][j] = if i == j {
                    raw.clamp(1e-4, 10.0)
                } else {
                    raw.clamp(-10.0, 10.0)
                };
            }
        }
        self.p_mat = new_p;
        self.alpha_ema = 0.85 * self.alpha_ema + 0.15 * y;
    }
}

/// Action taken by the dual-slot (Active / Staging) zero-copy `Gated DeltaNet` commit/rollback
/// engine after verifying a speculative batch of width `M`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeltaNetCommitAction {
    /// `M == 1`: direct in-place update on active slot.
    M1Direct,
    /// `M > 1, tau == 1`: zero-copy no-op (active slot already holds step-0 anchor state).
    Tau1ZeroCopyNoop,
    /// `M > 1, tau == M`: zero-copy pointer swap (`active_slot ^= 1`).
    TauMZeroCopySwap,
    /// `M > 1, 1 < tau < M`: replay/commit partial rank-1 factors `1..tau` onto active slot.
    PartialFactorCommit,
}

impl DeltaNetCommitAction {
    /// Canonical golden-vector action tag string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::M1Direct => "m1_direct",
            Self::Tau1ZeroCopyNoop => "tau1_zero_copy_noop",
            Self::TauMZeroCopySwap => "tauM_zero_copy_swap",
            Self::PartialFactorCommit => "partial_factor_commit",
        }
    }
}

/// Pure dual-slot (`active_slot in {0, 1}`) zero-copy `DeltaNet` commit/rollback planner.
#[inline]
#[must_use]
pub const fn plan_dual_slot_deltanet_commit(
    active_slot: u8,
    m_width: usize,
    accepted_tau: usize,
) -> (u8, DeltaNetCommitAction) {
    let slot = active_slot & 1;
    if m_width <= 1 {
        return (slot, DeltaNetCommitAction::M1Direct);
    }
    if accepted_tau <= 1 {
        return (slot, DeltaNetCommitAction::Tau1ZeroCopyNoop);
    }
    if accepted_tau >= m_width {
        return (slot ^ 1, DeltaNetCommitAction::TauMZeroCopySwap);
    }
    (slot, DeltaNetCommitAction::PartialFactorCommit)
}

/// Exact rank-1 `Gated DeltaNet` update on a `2x2` state block:
/// `S' = gate * S * (I - beta * k k^T) + beta * v k^T`.
#[inline]
#[must_use]
pub fn deltanet_step_2x2(
    state: [f64; 4],
    k_vec: (f64, f64),
    v_vec: (f64, f64),
    beta: f64,
    gate: f64,
) -> [f64; 4] {
    let [s00, s01, s10, s11] = state;
    let (k0, k1) = k_vec;
    let (v0, v1) = v_vec;
    let sk0 = s00 * k0 + s01 * k1;
    let sk1 = s10 * k0 + s11 * k1;
    let n00 = gate * (s00 - beta * sk0 * k0) + beta * v0 * k0;
    let n01 = gate * (s01 - beta * sk0 * k1) + beta * v0 * k1;
    let n10 = gate * (s10 - beta * sk1 * k0) + beta * v1 * k0;
    let n11 = gate * (s11 - beta * sk1 * k1) + beta * v1 * k1;
    [n00, n01, n10, n11]
}

/// Dual-slot (Active / Staging) zero-copy `2x2` `Gated DeltaNet` verification and commit engine.
///
/// Mirrors `dual_slot_deltanet_verify_and_commit` in `probe_template.py` bit-for-bit (`0.0` drift).
pub fn dual_slot_deltanet_verify_and_commit_2x2(
    init_state: [f64; 4],
    steps: &[((f64, f64), (f64, f64), f64, f64)],
    accepted_tau: usize,
) -> Result<([f64; 4], u8, DeltaNetCommitAction), &'static str> {
    let m_width = steps.len();
    if m_width == 0 || accepted_tau == 0 || accepted_tau > m_width {
        return Err("invalid m_width or accepted_tau for dual-slot DeltaNet commit");
    }

    let mut slots = [init_state, [0.0f64; 4]];
    let active_idx = 0usize;
    let staging_idx = 1usize;

    let (k0, v0, b0, g0) = steps[0];
    slots[active_idx] = deltanet_step_2x2(slots[active_idx], k0, v0, b0, g0);

    if m_width == 1 {
        return Ok((slots[active_idx], 0, DeltaNetCommitAction::M1Direct));
    }

    let mut cur = slots[active_idx];
    for &(kf, vf, bf, gf) in &steps[1..] {
        cur = deltanet_step_2x2(cur, kf, vf, bf, gf);
    }
    slots[staging_idx] = cur;

    let (next_slot, action) = plan_dual_slot_deltanet_commit(0, m_width, accepted_tau);
    match action {
        DeltaNetCommitAction::M1Direct | DeltaNetCommitAction::Tau1ZeroCopyNoop => {
            Ok((slots[next_slot as usize], next_slot, action))
        }
        DeltaNetCommitAction::TauMZeroCopySwap => {
            Ok((slots[next_slot as usize], next_slot, action))
        }
        DeltaNetCommitAction::PartialFactorCommit => {
            let mut state_acc = slots[active_idx];
            for &(kf, vf, bf, gf) in &steps[1..accepted_tau] {
                state_acc = deltanet_step_2x2(state_acc, kf, vf, bf, gf);
            }
            slots[active_idx] = state_acc;
            Ok((slots[active_idx], next_slot, action))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clause8_elastic_chunks_and_capped_n1_r1() {
        assert_eq!(static_hot_experts_per_layer(0.0), 0);
        assert_eq!(static_hot_experts_per_layer(f64::NAN), 0);
        assert_eq!(static_hot_experts_per_layer(8192.0), 8);
        assert_eq!(static_hot_experts_per_layer(12288.0), 16);

        assert_eq!(compute_free_vram_floor_mib(0.0), 0.0);
        assert_eq!(compute_free_vram_floor_mib(4096.0), 768.0);
        assert!((compute_free_vram_floor_mib(12288.0) - 1474.56).abs() < 1e-9);

        // Nit N1-r1: max_cold = 40 * (256 - 16) = 9600 -> 9600.div_ceil(28) = 343 chunks
        let cap_9600 = (40usize * 240).div_ceil(SLOTS_PER_CHUNK_GLOBAL);
        assert_eq!(cap_9600, 343);
        let (nxt, delta) = plan_elastic_chunks_capped(49152.0, 18000.0, 341, 4, cap_9600);
        assert_eq!((nxt, delta), (343, 2));
        assert_eq!(chunks_to_global_vq_slots(nxt, 16), 9600);

        // Fail-closed on non-finite telemetry
        assert_eq!(plan_elastic_chunks(f64::NAN, 2000.0, 25, 4), (0, -25));
        assert_eq!(plan_elastic_chunks(12288.0, f64::INFINITY, 25, 4), (0, -25));
    }

    #[test]
    fn test_clause9_wtinylfu_tracker_decay_and_round_robin() {
        assert_eq!(wtinylfu_decay_window(0), 512);
        assert_eq!(wtinylfu_decay_window(840), 6720);
        assert_eq!(round_robin_start_layer(0, 40), 0);
        assert_eq!(round_robin_start_layer(1, 40), 7);
        assert_eq!(round_robin_start_layer(6, 40), 2);

        let mut tracker = GlobalWTinyLfuTracker::new(4, 16);
        assert!(!tracker.doorkeeper_contains(1, 5));
        let (f1, d1) = tracker.record_route(1, 5, 16);
        assert_eq!((f1, d1), (1, false));
        assert!(!tracker.should_admit(1, 5, 1, true));
        let (f2, d2) = tracker.record_route(1, 5, 16);
        assert_eq!((f2, d2), (2, false));
        assert!(tracker.should_admit(1, 5, 1, true));

        for _ in 0..510 {
            let _ = tracker.record_route(0, 0, 16);
        }
        assert_eq!(tracker.decay_shifts, 1);
        assert!(!tracker.doorkeeper_contains(1, 5));
        assert_eq!(tracker.effective_freq(1, 5), 0);
    }

    #[test]
    fn test_clause9_q24_40_nonfinite_and_overflow_rejection() {
        assert_eq!(f32_to_q24_40(f32::NAN), (0, true));
        assert_eq!(f32_to_q24_40(f32::INFINITY), (0, true));
        assert_eq!(f32_to_q24_40(f32::NEG_INFINITY), (0, true));
        let too_many = [1.0f32; 16];
        assert!(q24_40_cross_tier_reduce(&too_many, &[]).is_err());
    }

    #[test]
    fn test_clause10_sam_drafter_causal_match_and_ring_reset() {
        let mut sam = CausalSuffixAutomatonDrafter::with_capacity(32, 80);
        for &tok in &[10u32, 20, 30, 40, 50, 10, 20, 30] {
            sam.insert_token(tok);
        }
        let mut out = [0u32; 4];
        let (best_len, count) = sam.query_draft_into(3, 8, &mut out);
        assert_eq!(best_len, 3);
        assert_eq!(count, 3);
        assert_eq!(&out[..count], &[40, 50, 10]);

        // Stress ring reset beyond max_ring = 32
        for t in 0..100u32 {
            sam.insert_token(t % 7);
        }
        let (best_len2, count2) = sam.query_draft_into(3, 8, &mut out);
        assert!(best_len2 >= 2 && count2 >= 1);
    }

    #[test]
    fn test_clause10_online_ridge_wcet_unconditional_n2_r1_and_backoff() {
        let mut gate = CausalOnlineRidgeGate::default();
        // Nit N2-r1: even with h_gpu = 0.999 >= 0.98, dt_hat > step_wcet_ms MUST clamp to M=1!
        let (m_tight, _, _) = gate.select_m(7, 3, 0.95, 0.999, false, 1.0, false);
        assert_eq!(m_tight, 1);

        // Non-finite step_wcet_ms or <= 0.0 -> (1, 0.0, None)
        assert_eq!(gate.select_m(7, 3, 0.9, 0.8, false, 0.0, false), (1, 0.0, None));
        assert_eq!(
            gate.select_m(7, 3, 0.9, 0.8, false, f32::NAN, false),
            (1, 0.0, None)
        );

        // 2-streak zero acceptance fast backoff and shadow recovery
        let (_, _, z_opt) = gate.select_m(7, 3, 0.9, 0.8, false, STEP_WCET_MS, false);
        let z = z_opt.expect("finite features");
        gate.update(&z, 0.0, false);
        assert_eq!(gate.consec_zero_accept, 1);
        gate.update(&z, 0.0, false);
        assert_eq!(gate.consec_zero_accept, 2);
        let (m_backed, _, _) = gate.select_m(7, 3, 0.9, 0.8, false, STEP_WCET_MS, false);
        assert_eq!(m_backed, 1);

        // Shadow failure while backed off does not wind up weights
        let w_before = gate.w;
        gate.update(&z, 0.0, true);
        assert_eq!(gate.w, w_before);

        // Positive shadow recovery clears backoff
        gate.update(&z, 0.8, true);
        assert_eq!(gate.consec_zero_accept, 0);
        assert!(gate.alpha_ema >= 0.35);
    }

    #[test]
    fn test_v31_background_reclaim_and_dynamic_elasticity_fail_closed() {
        // 1. compute_free_vram_floor_mib_pct: NaN / < 12.0 MUST fail closed to 12.0%, NOT 768 MiB on 24 GiB!
        let floor_24g_nan = compute_free_vram_floor_mib_pct(24_576.0, f64::NAN);
        assert!((floor_24g_nan - 0.12 * 24_576.0).abs() < 1e-6);
        let floor_24g_low = compute_free_vram_floor_mib_pct(24_576.0, 2.0);
        assert!((floor_24g_low - 0.12 * 24_576.0).abs() < 1e-6);
        let floor_12g_25 = compute_free_vram_floor_mib_pct(12_288.0, 25.0);
        assert!((floor_12g_25 - 3072.0).abs() < 1e-6);
        assert_eq!(compute_free_vram_floor_mib_pct(0.0, 20.0), 0.0);
        assert_eq!(compute_free_vram_floor_mib_pct(f64::NAN, 20.0), 0.0);

        // 2. chunks_to_global_vq_slots_dynamic: 0-div guards & NO MAX_SLAB_CHUNKS(362) cap!
        assert_eq!(chunks_to_global_vq_slots_dynamic(10, 0, 256, 0, 1024), 0);
        assert_eq!(chunks_to_global_vq_slots_dynamic(10, 40, 0, 0, 1024), 0);
        assert_eq!(chunks_to_global_vq_slots_dynamic(10, 40, 256, 0, 0), 0);
        assert_eq!(chunks_to_global_vq_slots_dynamic(0, 40, 256, 0, 1024), 0);
        // Large MoE exceeding 362 chunks (e.g., 500 chunks of 28 slots = 14,000 slots on 64L x 256E)
        assert_eq!(
            chunks_to_global_vq_slots_dynamic(500, 64, 256, 0, VQFF_CANONICAL_2048_512_BYTES),
            500 * 28
        );

        // 3. static_hot_experts_dynamic: 0-div & non-finite guards
        assert_eq!(static_hot_experts_dynamic(f64::NAN, 8000.0, 12.0, 1024, 40, 256), 0);
        assert_eq!(static_hot_experts_dynamic(12288.0, f64::INFINITY, 12.0, 1024, 40, 256), 0);
        assert_eq!(static_hot_experts_dynamic(12288.0, 8000.0, 12.0, 0, 40, 256), 0);
        assert_eq!(static_hot_experts_dynamic(12288.0, 8000.0, 12.0, 1024, 0, 256), 0);
        let hot = static_hot_experts_dynamic(12_288.0, 9_000.0, 15.0, VQFF_CANONICAL_2048_512_BYTES, 40, 256);
        assert!(hot > 0 && hot <= 256);

        // 4. plan_elastic_chunks_dynamic scales past 362 chunks when VRAM & cold table permit
        let (nxt, delta) = plan_elastic_chunks_dynamic(
            98_304.0,
            60_000.0,
            12.0,
            400,
            32,
            64,
            256,
            0,
            VQFF_CANONICAL_2048_512_BYTES,
        );
        assert_eq!(nxt, 432);
        assert_eq!(delta, 32);
        // 0-div / NaN fail-closed release to 0
        assert_eq!(
            plan_elastic_chunks_dynamic(f64::NAN, 8000.0, 12.0, 10, 4, 40, 256, 0, 1024),
            (0, -10)
        );
        assert_eq!(
            plan_elastic_chunks_dynamic(12288.0, 8000.0, 12.0, 10, 4, 40, 256, 0, 0),
            (0, -10)
        );

        // 5. BackgroundReclaimPolicy Step 1 fail-closed on sig.headroom_pct AND self fields!
        let policy = BackgroundReclaimPolicy::default();
        let healthy = ReclaimSignals {
            psi_mem_some_avg10: 0.5,
            mem_available_mib: 24_000.0,
            mem_total_mib: 31_744.0,
            vram_free_mib: 8_500.0,
            vram_total_mib: 12_288.0,
            idle_secs: 2.0,
            headroom_pct: 15.0,
        };
        let dec_ok = policy.evaluate(&healthy, 10);
        assert_eq!(dec_ok.reason, "healthy_steady_state");
        assert!(!dec_ok.release_vram_chunks);
        assert!(!dec_ok.madvise_slab_dontneed);
        assert_eq!(dec_ok.ple_target_mib, None);

        let mut nan_headroom = healthy;
        nan_headroom.headroom_pct = f64::NAN;
        let dec_nan = policy.evaluate(&nan_headroom, 10);
        assert_eq!(dec_nan.reason, "non_finite_telemetry_fail_closed");
        assert!(dec_nan.release_vram_chunks && dec_nan.madvise_slab_dontneed);
        assert_eq!(dec_nan.ple_target_mib, Some(0.0));

        let bad_policy = BackgroundReclaimPolicy {
            idle_ple_target_mib: -1.0,
            ..BackgroundReclaimPolicy::default()
        };
        assert_eq!(
            bad_policy.evaluate(&healthy, 10).reason,
            "non_finite_telemetry_fail_closed"
        );
        let nan_policy = BackgroundReclaimPolicy {
            psi_mem_some_warn_pct: f64::INFINITY,
            ..BackgroundReclaimPolicy::default()
        };
        assert_eq!(
            nan_policy.evaluate(&healthy, 10).reason,
            "non_finite_telemetry_fail_closed"
        );

        // PSI critical clamp
        let mut crit = healthy;
        crit.psi_mem_some_avg10 = 25.0;
        let dec_crit = policy.evaluate(&crit, 5);
        assert_eq!(dec_crit.reason, "psi_critical_clamp");
        assert_eq!(dec_crit.ple_target_mib, Some(0.0));

        // Idle background reclaim
        let mut idle = healthy;
        idle.idle_secs = 35.0;
        let dec_idle = policy.evaluate(&idle, 8);
        assert_eq!(dec_idle.reason, "idle_background_reclaim");
        assert!(dec_idle.release_vram_chunks && dec_idle.madvise_slab_dontneed);
        assert_eq!(dec_idle.ple_target_mib, Some(64.0));
    }

    #[test]
    fn test_v34_q4_chunk_slots_deltanet_cost_and_peak_gated_sam() {
        // Unified 4-bit chunk capacities: 40 IQ4_XS slots / 64 MiB, 37 Q4_K slots / 64 MiB
        assert_eq!(IQ4_XS_SLOTS_PER_CHUNK_GLOBAL, 40);
        assert_eq!(Q4_K_SLOTS_PER_CHUNK_GLOBAL, 37);
        let iq4_bytes = daehan_contract::ColdExpertQ4FfnHeader::canonical_layout(
            2048,
            512,
            daehan_contract::WeightQuantKind::Iq4Xs,
        )
        .expect("IQ4_XS layout")
        .total_payload_bytes as usize;
        let q4k_bytes = daehan_contract::ColdExpertQ4FfnHeader::canonical_layout(
            2048,
            512,
            daehan_contract::WeightQuantKind::Q4K,
        )
        .expect("Q4_K layout")
        .total_payload_bytes as usize;
        assert_eq!(chunks_to_global_vq_slots_dynamic(1, 40, 256, 0, iq4_bytes), 40);
        assert_eq!(chunks_to_global_vq_slots_dynamic(1, 40, 256, 0, q4k_bytes), 37);

        // Sequential DeltaNet S-state cost = +0.32 ms * (M - 1)
        let c4_nodn = CausalOnlineRidgeGate::predicted_step_cost_ms_v34(4, 0.85, false, false);
        let c4_dn = CausalOnlineRidgeGate::predicted_step_cost_ms_v34(4, 0.85, false, true);
        assert!(((c4_dn - c4_nodn) - 0.96).abs() < 1e-4);

        // Peak-prob-gated 0-MiB SAM fallback at T > 0
        let gate = CausalOnlineRidgeGate::default();
        let (m_low_peak, _, _) = gate.select_m_v34(
            SpeculationDraftSource::SuffixAutomatonSam,
            6,
            3,
            0.90,
            0.85,
            0.7,
            0.25,
            true,
            false,
            STEP_WCET_MS,
            false,
        );
        assert_eq!(m_low_peak, 1, "T > 0 with low peak prob must gate SAM to M=1");

        let (m_high_peak, _, _) = gate.select_m_v34(
            SpeculationDraftSource::SuffixAutomatonSam,
            6,
            3,
            0.90,
            0.85,
            0.7,
            0.80,
            true,
            false,
            STEP_WCET_MS,
            false,
        );
        assert!(m_high_peak >= 2, "T > 0 with high peak prob should unlock SAM speculation");

        // Dual-slot DeltaNet rollback parity: tau=1 no-op, tau=M swap, 1<tau<M partial commit
        let init = [1.0, -0.25, 0.5, 0.75];
        let steps = [
            ((0.6, -0.4), (0.5, 0.2), 0.3, 0.9),
            ((0.2, 0.8), (-0.3, 0.7), 0.25, 0.85),
            ((-0.5, 0.5), (0.4, -0.6), 0.2, 0.88),
        ];
        let (st1, slot1, act1) =
            dual_slot_deltanet_verify_and_commit_2x2(init, &steps, 1).expect("tau=1");
        assert_eq!((slot1, act1), (0, DeltaNetCommitAction::Tau1ZeroCopyNoop));
        assert_eq!(st1, deltanet_step_2x2(init, steps[0].0, steps[0].1, steps[0].2, steps[0].3));

        let (st2, slot2, act2) =
            dual_slot_deltanet_verify_and_commit_2x2(init, &steps, 2).expect("tau=2");
        assert_eq!((slot2, act2), (0, DeltaNetCommitAction::PartialFactorCommit));
        let ref2 = deltanet_step_2x2(st1, steps[1].0, steps[1].1, steps[1].2, steps[1].3);
        assert_eq!(st2, ref2);

        let (st3, slot3, act3) =
            dual_slot_deltanet_verify_and_commit_2x2(init, &steps, 3).expect("tau=3");
        assert_eq!((slot3, act3), (1, DeltaNetCommitAction::TauMZeroCopySwap));
        let ref3 = deltanet_step_2x2(ref2, steps[2].0, steps[2].1, steps[2].2, steps[2].3);
        assert_eq!(st3, ref3);
    }
}
