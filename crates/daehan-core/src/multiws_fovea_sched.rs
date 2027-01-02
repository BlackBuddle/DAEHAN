// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure-Rust Multi-Workspace (`WS1..WS8`) Whittle-AoII Fovea Scheduler (`0` unsafe, `0` OS I/O,
//! `0` external crates), grounded on `experiments/tf_v50_multiws_fovea_sched/`:
//! - Closed-form Whittle-AoII urgency index (`Q14.6` option) across `WS1..WS8` (`<= 5.0%` GPU).
//! - Efference-copy `ActionRoiHint` subtraction + fast `ref_luma` absorption paired with
//!   **mandatory `1–2 s` slow `ref_luma` baseline resync** (`resync_interval_ms` default `1500 ms`,
//!   clamped `1000..=2000 ms`) against `encoded_ref_luma` so low-contrast ROI alerts recover.
//! - Sparse frame-to-frame `motion_ema` damping, adaptive per-WS stride `1..=8`, cross-WS tile
//!   packing, `NaN`/malformed-rect round-robin fallback, and `0.0%` Game-Mode/fullscreen `WS0`
//!   quiesce with zero silent model unload.

use core::fmt::Write as _;

pub use daehan_contract::os_bus::{ParallelWorkspaceId, MAX_PARALLEL_WORKSPACES};

use crate::fovea_tiles::{
    ActionRoiHint, TileRect, DEFAULT_FOVEA_DIFF_THRESHOLD, DEFAULT_FOVEA_TILE_SIZE,
};

pub const DEFAULT_MAX_GPU_SHARE_PCT: f64 = 5.0;
pub const HARD_MAX_GPU_SHARE_PCT: f64 = 5.0;
pub const DEFAULT_TARGET_FPS: f64 = 60.0;
pub const DEFAULT_MAX_BATCH_TILES: usize = 24;
pub const DEFAULT_PACK_TARGET_TILES: usize = 12;
pub const DEFAULT_COALESCE_MAX_WAIT_FRAMES: u32 = 4;
pub const VIT_TOKENS_PER_TILE: usize = 4;
pub const DMABUF_DIFF_MS_PER_TICK: f64 = 0.050;
pub const VIT_LAUNCH_MS: f64 = 1.09;
pub const VIT_TILE_MS: f64 = 0.185;
pub const VIT_ATTN2_MS: f64 = 0.00012;
pub const VIT_BUCKET_CAP_MS: f64 = 6.00;
/// Mandatory `v5-auditor` periodic slow `ref_luma` baseline resync bounds inside `ActionRoiHint`.
pub const DEFAULT_ROI_RESYNC_INTERVAL_MS: u64 = 1_500;
pub const MIN_ROI_RESYNC_INTERVAL_MS: u64 = 1_000;
pub const MAX_ROI_RESYNC_INTERVAL_MS: u64 = 2_000;
pub const MIN_ADAPTIVE_STRIDE: u8 = 1;
pub const MAX_ADAPTIVE_STRIDE: u8 = 8;
pub const WHITTLE_BETA_EXT: f64 = 25.0;
pub const WHITTLE_BETA_FOV: f64 = 12.0;
pub const WHITTLE_BETA_ALERT: f64 = 200.0;
pub const WHITTLE_GAMMA_MIN: f64 = 0.02;
pub const WHITTLE_GAMMA_EMA_ALPHA: f64 = 0.15;
pub const MOTION_EMA_ALPHA: f32 = 0.20;
pub const SUSTAINED_MOTION_THRESH: f32 = 0.35;

const TILE_CHANGED_PIXEL_RATIO_MIN: f32 = 0.04;
const ALERT_PIXEL_DIFF_FLOOR: u8 = 72;
const ALERT_MEAN_DIFF_MIN: f32 = 45.0;
const ALERT_PIXEL_RATIO_MIN: f32 = 0.30;
const MAX_WS_GRID_TILES: usize = 65_536;
const ROLLING_WINDOW_TICKS: usize = 60;
const BUDGET_SAFETY_FACTOR: f64 = 0.99;

/// Clamp `resync_interval_ms` strictly into `[1000, 2000]` ms (`v5-auditor` invariant).
#[inline] #[must_use]
pub const fn clamp_resync_interval_ms(ms: u64) -> u64 {
    if ms < MIN_ROI_RESYNC_INTERVAL_MS { MIN_ROI_RESYNC_INTERVAL_MS }
    else if ms > MAX_ROI_RESYNC_INTERVAL_MS { MAX_ROI_RESYNC_INTERVAL_MS }
    else { ms }
}

/// GPU time (ms) for one batched `27L ViT` dispatch over `n_tiles` cross-WS packed tiles.
#[inline] #[must_use]
pub fn vit_dispatch_ms(n_tiles: usize) -> f64 {
    if n_tiles == 0 { return 0.0; }
    let k = n_tiles as f64;
    VIT_LAUNCH_MS + k * VIT_TILE_MS + (k * k) * VIT_ATTN2_MS
}

/// Largest tile batch size `k <= max_tiles` whose `27L ViT` cost fits inside `bucket_ms`.
#[inline] #[must_use]
pub fn max_affordable_tiles(bucket_ms: f64, max_tiles: usize) -> usize {
    if !bucket_ms.is_finite() || bucket_ms < vit_dispatch_ms(1) { return 0; }
    let mut hi = max_tiles.min(64);
    while hi > 0 && vit_dispatch_ms(hi) > bucket_ms { hi -= 1; }
    hi
}

/// Unsigned `Q14.6` fixed-point quantizer matching `tf_v50_multiws_fovea_sched` `KS-QUANT`.
#[inline] #[must_use]
pub fn quantize_q14_6(val: f64) -> f64 {
    if !val.is_finite() || val <= 0.0 { return 0.0; }
    (val * 64.0).round().clamp(0.0, ((1u32 << 20) - 1) as f64) / 64.0
}

/// Closed-form Whittle-AoII urgency index. Returns `None` on `NaN`/`Inf` or negative `focus_prior`.
#[must_use]
pub fn compute_whittle_urgency(
    age_frames: f64, change_rate: f64, ext_energy: f64,
    fovea_energy: f64, alert_count: f64, focus_prior: f64, quantize_fixed: bool,
) -> Option<f64> {
    if !(age_frames.is_finite() && change_rate.is_finite() && ext_energy.is_finite()
        && fovea_energy.is_finite() && alert_count.is_finite() && focus_prior.is_finite())
        || focus_prior < 0.0
    { return None; }
    let q = |v: f64| if quantize_fixed { quantize_q14_6(v) } else { v };
    let (age, gamma) = (q(age_frames.max(0.0)), q(change_rate.clamp(WHITTLE_GAMMA_MIN, 1.0)));
    let (e_ext, e_fov, alerts) = (q(ext_energy.max(0.0)), q(fovea_energy.max(0.0)), q(alert_count.max(0.0)));
    let prior = q(if alerts > 0.0 { focus_prior.max(3.0) } else { focus_prior.max(0.1) });
    let raw = prior * 0.5 * gamma * age * (age + 2.0)
        + WHITTLE_BETA_EXT * e_ext + WHITTLE_BETA_FOV * e_fov + WHITTLE_BETA_ALERT * alerts;
    raw.is_finite().then(|| q(raw))
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultiWsFoveaConfig {
    pub tile_size: u32, pub diff_threshold: u8, pub max_gpu_share_pct: f64, pub target_fps: f64,
    pub max_batch_tiles: usize, pub pack_target_tiles: usize, pub coalesce_max_wait_frames: u32,
    pub resync_interval_ms: u64, pub quantize_whittle_q14_6: bool,
}

impl Default for MultiWsFoveaConfig {
    fn default() -> Self {
        Self {
            tile_size: DEFAULT_FOVEA_TILE_SIZE, diff_threshold: DEFAULT_FOVEA_DIFF_THRESHOLD,
            max_gpu_share_pct: DEFAULT_MAX_GPU_SHARE_PCT, target_fps: DEFAULT_TARGET_FPS,
            max_batch_tiles: DEFAULT_MAX_BATCH_TILES, pack_target_tiles: DEFAULT_PACK_TARGET_TILES,
            coalesce_max_wait_frames: DEFAULT_COALESCE_MAX_WAIT_FRAMES,
            resync_interval_ms: DEFAULT_ROI_RESYNC_INTERVAL_MS, quantize_whittle_q14_6: true,
        }
    }
}

impl MultiWsFoveaConfig {
    /// Fail-closed sanitized config (`max_gpu_share_pct <= 5.0`, `resync_interval_ms in 1000..=2000`).
    #[must_use]
    pub fn sanitized(&self) -> Self {
        let max_batch_tiles = self.max_batch_tiles.clamp(1, 64);
        Self {
            tile_size: self.tile_size.max(8), diff_threshold: self.diff_threshold,
            max_gpu_share_pct: if self.max_gpu_share_pct.is_finite() { self.max_gpu_share_pct.clamp(0.0, HARD_MAX_GPU_SHARE_PCT) } else { DEFAULT_MAX_GPU_SHARE_PCT },
            target_fps: if self.target_fps.is_finite() && self.target_fps > 0.0 { self.target_fps.clamp(1.0, 240.0) } else { DEFAULT_TARGET_FPS },
            max_batch_tiles, pack_target_tiles: self.pack_target_tiles.clamp(1, max_batch_tiles),
            coalesce_max_wait_frames: self.coalesce_max_wait_frames.clamp(1, 16),
            resync_interval_ms: clamp_resync_interval_ms(self.resync_interval_ms),
            quantize_whittle_q14_6: self.quantize_whittle_q14_6,
        }
    }
    #[inline] #[must_use] pub fn frame_ms(&self) -> f64 { 1000.0 / self.target_fps.max(1.0) }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum FoveaTileTier {
    HighContrastAlert, UnexpectedExternal, RoiResyncVerify, FoveaFocus, DampedMotion, RoundRobinFallback,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackReason { NonFiniteMetric, MalformedRect, InvalidFrameGeometry }

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PackedFoveaTile {
    pub ws_id: ParallelWorkspaceId, pub tile_index: usize, pub rect: TileRect,
    pub tier: FoveaTileTier, pub mean_abs_diff: f32,
}

#[derive(Debug, Clone)]
pub struct WsFrameInput<'a> {
    pub ws_id: ParallelWorkspaceId, pub width: u32, pub height: u32, pub luma: &'a [u8],
    pub fovea_roi: Option<TileRect>, pub expected_actions: &'a [ActionRoiHint],
    pub focus_prior: f64, pub modal_alert_hint: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WsScheduleTelemetry {
    pub ws_id: ParallelWorkspaceId, pub active: bool, pub urgency: f64, pub aoi_frames: f64,
    pub adaptive_stride: u8, pub alert_tiles: usize, pub pending_tiles: usize,
    pub last_resync_ms: u64, pub roi_resync_events: u64, pub roi_resync_tiles_recovered: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MultiWsTickReport {
    pub now_ms: u64, pub quiesced: bool, pub game_mode_active: bool, pub fullscreen_ws0_active: bool,
    pub model_unloaded: bool, pub fallback_round_robin: bool, pub fallback_reason: Option<FallbackReason>,
    pub packed_tiles: Vec<PackedFoveaTile>, pub vit_tokens_emitted: usize,
    pub deferred_tiles: usize, pub static_tiles: usize, pub efference_skipped_tiles: usize,
    pub total_tiles_evaluated: usize, pub conservation_ok: bool,
    pub roi_resync_triggered: bool, pub roi_resync_tiles_promoted: usize,
    pub tick_gpu_ms: f64, pub gpu_share_pct: f64, pub cumulative_gpu_share_pct: f64,
    pub ws_urgencies: [f64; MAX_PARALLEL_WORKSPACES], pub ws_strides: [u8; MAX_PARALLEL_WORKSPACES],
}

#[derive(Debug, Clone, Copy)]
struct TileDiffStats { changed: bool, high_contrast_alert: bool, mean_abs_diff: f32 }

#[derive(Debug, Clone, Copy)]
struct TileCandidate {
    ws_idx: usize, tile_idx: usize, rect: TileRect, tier: FoveaTileTier,
    mean_abs_diff: f32, arrival_tick: u64, oscillating: bool,
}

#[derive(Debug, Clone, Default)]
struct WsSlotState {
    ws_id_raw: u8, initialized: bool, width: u32, height: u32, grid_cols: u32, total_tiles: usize,
    ref_luma: Vec<u8>, encoded_ref_luma: Vec<u8>, absorbed_since_encode: Vec<bool>,
    resync_pending: Vec<bool>, self_roi_ttl: Vec<u8>, motion_ema: Vec<f32>,
    last_tile_hash: Vec<u64>, arrival_tick: Vec<u64>,
    aoi_frames: f64, gamma_ema: f64, urgency: f64, adaptive_stride: u8, quiet_streak: u32,
    last_alert_tiles: usize, last_pending_tiles: usize,
    last_resync_ms: u64, roi_resync_events: u64, roi_resync_tiles_recovered: u64,
}

impl WsSlotState {
    fn new(ws_idx: usize) -> Self {
        Self { ws_id_raw: (ws_idx + 1) as u8, gamma_ema: 0.05, adaptive_stride: MIN_ADAPTIVE_STRIDE, ..Self::default() }
    }

    fn init_baseline(&mut self, w: u32, h: u32, ts: u32, luma: &[u8], now_ms: u64) -> bool {
        let (cols, rows) = (w.div_ceil(ts), h.div_ceil(ts));
        let Some(tot) = u64::from(cols).checked_mul(u64::from(rows))
            .and_then(|v| usize::try_from(v).ok()).filter(|&t| t > 0 && t <= MAX_WS_GRID_TILES)
        else { return false; };
        (self.initialized, self.width, self.height, self.grid_cols, self.total_tiles) = (true, w, h, cols, tot);
        (self.ref_luma, self.encoded_ref_luma) = (luma.to_vec(), luma.to_vec());
        (self.absorbed_since_encode, self.resync_pending) = (vec![false; tot], vec![false; tot]);
        (self.self_roi_ttl, self.motion_ema, self.last_tile_hash, self.arrival_tick) = (vec![0; tot], vec![0.0; tot], vec![0; tot], vec![0; tot]);
        (self.aoi_frames, self.gamma_ema, self.urgency, self.adaptive_stride, self.quiet_streak) = (0.0, 0.05, 0.0, MIN_ADAPTIVE_STRIDE, 0);
        (self.last_alert_tiles, self.last_pending_tiles, self.last_resync_ms) = (0, 0, now_ms);
        true
    }

    fn copy_tile(dst: &mut [u8], src: &[u8], stride: usize, r: TileRect) {
        let (x0, x1) = (r.x as usize, (r.x + r.w) as usize);
        for y in (r.y as usize)..((r.y + r.h) as usize) {
            dst[(y * stride + x0)..(y * stride + x1)].copy_from_slice(&src[(y * stride + x0)..(y * stride + x1)]);
        }
    }

    fn tile_rect(&self, tile_idx: usize, ts: u32) -> TileRect {
        let (row, col) = ((tile_idx as u32) / self.grid_cols, (tile_idx as u32) % self.grid_cols);
        let (x0, y0) = (col * ts, row * ts);
        TileRect::new(x0, y0, x0.saturating_add(ts).min(self.width) - x0, y0.saturating_add(ts).min(self.height) - y0)
    }
}

#[derive(Debug, Clone, Default)]
struct SchedCounters {
    ticks: u64, dispatches: u64, tiles: u64, tokens: u64, rr_fallbacks: u64, last_rr: bool,
    conservation_violations: u64, rr_cursor: usize, game_mode: bool, fullscreen_ws0: bool, last_quiesced: bool,
}

/// Multi-workspace (`WS1..WS8`) Whittle-AoII Fovea Scheduler (`<= 5.0%` GPU, `0.0%` Game Mode).
#[derive(Debug, Clone)]
pub struct MultiWsFoveaScheduler {
    config: MultiWsFoveaConfig, slots: Vec<WsSlotState>, bucket_ms: f64, last_active_ms: Option<u64>,
    active_elapsed_ms: f64, active_gpu_ms: f64, rolling_window: [(f64, f64); ROLLING_WINDOW_TICKS],
    rolling_cursor: usize, rolling_count: usize, ctr: SchedCounters,
}

impl Default for MultiWsFoveaScheduler {
    fn default() -> Self { Self::new(MultiWsFoveaConfig::default()) }
}

impl MultiWsFoveaScheduler {
    #[must_use]
    pub fn new(config: MultiWsFoveaConfig) -> Self {
        Self {
            config: config.sanitized(),
            slots: (0..MAX_PARALLEL_WORKSPACES).map(WsSlotState::new).collect(),
            bucket_ms: 0.0, last_active_ms: None, active_elapsed_ms: 0.0, active_gpu_ms: 0.0,
            rolling_window: [(0.0, 0.0); ROLLING_WINDOW_TICKS],
            rolling_cursor: 0, rolling_count: 0, ctr: SchedCounters::default(),
        }
    }

    #[inline] #[must_use] pub const fn config(&self) -> &MultiWsFoveaConfig { &self.config }
    pub fn set_game_mode_active(&mut self, active: bool) { self.ctr.game_mode = active; }
    pub fn set_fullscreen_ws0_active(&mut self, active: bool) { self.ctr.fullscreen_ws0 = active; }
    pub fn set_quiesce_state(&mut self, game_mode: bool, fullscreen_ws0: bool) {
        (self.ctr.game_mode, self.ctr.fullscreen_ws0) = (game_mode, fullscreen_ws0);
    }
    #[inline] #[must_use] pub const fn is_quiesced(&self) -> bool { self.ctr.game_mode || self.ctr.fullscreen_ws0 }

    /// Reset a workspace's efference TTLs & force baseline resync (e.g., `SeatOwner` Handback).
    pub fn reset_efference_baseline(&mut self, ws_id: ParallelWorkspaceId) {
        if !ws_id.is_valid() { return; }
        let s = &mut self.slots[(ws_id.get() - 1) as usize];
        s.self_roi_ttl.fill(0);
        if s.initialized {
            s.ref_luma.copy_from_slice(&s.encoded_ref_luma);
            s.resync_pending.fill(true);
            s.absorbed_since_encode.fill(false);
            (s.adaptive_stride, s.quiet_streak) = (MIN_ADAPTIVE_STRIDE, 0);
        }
    }

    /// Pre-seed a workspace baseline explicitly before its first delta tick.
    pub fn seed_workspace_baseline(
        &mut self, ws_id: ParallelWorkspaceId, w: u32, h: u32, luma: &[u8], now_ms: u64,
    ) -> bool {
        if !ws_id.is_valid() || !Self::valid_luma(w, h, luma.len()) { return false; }
        let ok = self.slots[(ws_id.get() - 1) as usize].init_baseline(w, h, self.config.tile_size, luma, now_ms);
        if ok && self.last_active_ms.is_none() { self.last_active_ms = Some(now_ms); }
        ok
    }

    #[must_use]
    pub fn current_gpu_share_pct(&self) -> f64 {
        if self.is_quiesced() || self.ctr.last_quiesced { 0.0 } else { self.cumulative_gpu_share_pct() }
    }

    #[must_use]
    pub fn cumulative_gpu_share_pct(&self) -> f64 {
        if self.active_elapsed_ms <= 0.0 { return 0.0; }
        let pct = (self.active_gpu_ms / self.active_elapsed_ms) * 100.0;
        if pct.is_finite() { pct.clamp(0.0, self.config.max_gpu_share_pct) } else { 0.0 }
    }

    #[must_use]
    pub fn workspace_telemetry(&self) -> [WsScheduleTelemetry; MAX_PARALLEL_WORKSPACES] {
        core::array::from_fn(|i| {
            let s = &self.slots[i];
            WsScheduleTelemetry {
                ws_id: ParallelWorkspaceId(s.ws_id_raw), active: s.initialized,
                urgency: Self::fin(s.urgency), aoi_frames: Self::fin(s.aoi_frames),
                adaptive_stride: s.adaptive_stride, alert_tiles: s.last_alert_tiles,
                pending_tiles: s.last_pending_tiles, last_resync_ms: s.last_resync_ms,
                roi_resync_events: s.roi_resync_events, roi_resync_tiles_recovered: s.roi_resync_tiles_recovered,
            }
        })
    }

    /// Run one deterministic scheduling tick across submitted workspaces (`WS1..WS8`).
    #[must_use]
    pub fn schedule_tick(&mut self, now_ms: u64, inputs: &[WsFrameInput<'_>]) -> MultiWsTickReport {
        self.ctr.ticks = self.ctr.ticks.saturating_add(1);
        let tick_num = self.ctr.ticks;
        if self.is_quiesced() {
            (self.ctr.last_quiesced, self.ctr.last_rr, self.last_active_ms) = (true, false, Some(now_ms));
            return MultiWsTickReport {
                now_ms, quiesced: true, game_mode_active: self.ctr.game_mode,
                fullscreen_ws0_active: self.ctr.fullscreen_ws0, model_unloaded: false,
                fallback_round_robin: false, fallback_reason: None, packed_tiles: Vec::new(),
                vit_tokens_emitted: 0, deferred_tiles: 0, static_tiles: 0, efference_skipped_tiles: 0,
                total_tiles_evaluated: 0, conservation_ok: true, roi_resync_triggered: false,
                roi_resync_tiles_promoted: 0, tick_gpu_ms: 0.0, gpu_share_pct: 0.0,
                cumulative_gpu_share_pct: self.cumulative_gpu_share_pct(),
                ws_urgencies: [0.0; MAX_PARALLEL_WORKSPACES], ws_strides: self.current_strides(),
            };
        }
        self.ctr.last_quiesced = false;

        let dt_ms = self.last_active_ms.filter(|&p| now_ms > p).map_or(self.config.frame_ms(), |p| (now_ms - p) as f64);
        self.last_active_ms = Some(now_ms);
        self.active_elapsed_ms += dt_ms;
        let cap_ratio = self.config.max_gpu_share_pct / 100.0;
        let tick_budget = dt_ms * cap_ratio * BUDGET_SAFETY_FACTOR;
        let diff_ms = DMABUF_DIFF_MS_PER_TICK.min(tick_budget);
        self.bucket_ms = (self.bucket_ms + (tick_budget - diff_ms).max(0.0)).min(VIT_BUCKET_CAP_MS);
        self.active_gpu_ms += diff_ms;
        let eff_bucket = self.bucket_ms
            .min((self.active_elapsed_ms * cap_ratio - self.active_gpu_ms).max(0.0))
            .min(self.rolling_headroom_ms(dt_ms, diff_ms, cap_ratio));

        let (by_slot, mut fallback_reason) = Self::index_and_validate(inputs);
        let thresh = [
            self.config.diff_threshold,
            self.config.diff_threshold.saturating_mul(2).max(1),
            self.config.diff_threshold.saturating_mul(4).max(ALERT_PIXEL_DIFF_FLOOR),
        ];
        let mut tiers: [[Vec<TileCandidate>; MAX_PARALLEL_WORKSPACES]; 5] =
            core::array::from_fn(|_| core::array::from_fn(|_| Vec::new()));
        let mut ws_urgencies = [0.0f64; MAX_PARALLEL_WORKSPACES];
        let (mut total_eval, mut static_tiles, mut eff_skipped) = (0usize, 0usize, 0usize);
        let (mut resync_trig, mut resync_prom, mut steady_resync) = (false, 0usize, 0usize);

        for ws_idx in 0..MAX_PARALLEL_WORKSPACES {
            let Some(inp) = by_slot[ws_idx] else { continue };
            let slot = &mut self.slots[ws_idx];
            if !slot.initialized || slot.width != inp.width || slot.height != inp.height {
                if !slot.init_baseline(inp.width, inp.height, self.config.tile_size, inp.luma, now_ms) {
                    fallback_reason.get_or_insert(FallbackReason::InvalidFrameGeometry); continue;
                }
                total_eval += slot.total_tiles; static_tiles += slot.total_tiles; continue;
            }
            let total_tiles = slot.total_tiles;
            total_eval += total_tiles;
            for ttl in &mut slot.self_roi_ttl { *ttl = ttl.saturating_sub(1); }
            if fallback_reason.is_none() {
                for h in inp.expected_actions.iter().filter(|h| h.is_active() && Self::valid_rect(h.rect, inp.width, inp.height)) {
                    for t in 0..total_tiles {
                        if slot.tile_rect(t, self.config.tile_size).wholly_inside(h.rect) { slot.self_roi_ttl[t] = slot.self_roi_ttl[t].max(h.ttl_frames); }
                    }
                }
            }
            for m in &mut slot.motion_ema { let nm = *m * (1.0 - MOTION_EMA_ALPHA); *m = if nm < 0.02 { 0.0 } else { nm }; }
            if now_ms.saturating_sub(slot.last_resync_ms) >= self.config.resync_interval_ms {
                let mut checked = false;
                for t in 0..total_tiles {
                    if !slot.absorbed_since_encode[t] { continue; }
                    checked = true;
                    let rect = slot.tile_rect(t, self.config.tile_size);
                    slot.absorbed_since_encode[t] = false;
                    if Self::compute_tile_diff(&slot.encoded_ref_luma, inp.luma, slot.width as usize, rect, thresh).changed {
                        WsSlotState::copy_tile(&mut slot.ref_luma, &slot.encoded_ref_luma, slot.width as usize, rect);
                        slot.resync_pending[t] = true; resync_prom += 1;
                    }
                }
                if checked { slot.roi_resync_events = slot.roi_resync_events.saturating_add(1); resync_trig = true; }
                slot.last_resync_ms = now_ms;
            }
            let valid_fov = inp.fovea_roi.filter(|r| Self::valid_rect(*r, inp.width, inp.height));
            let (mut ext_e, mut fov_e, mut non_self) = (0.0f64, 0.0f64, 0usize);
            for t in 0..total_tiles {
                let rect = slot.tile_rect(t, self.config.tile_size);
                let st = Self::compute_tile_diff(&slot.ref_luma, inp.luma, slot.width as usize, rect, thresh);
                if !st.changed { static_tiles += 1; slot.arrival_tick[t] = 0; slot.resync_pending[t] = false; continue; }
                let h = Self::hash_tile(inp.luma, slot.width as usize, rect);
                if h != slot.last_tile_hash[t] { slot.last_tile_hash[t] = h; slot.motion_ema[t] = (slot.motion_ema[t] + MOTION_EMA_ALPHA).min(1.0); }
                if slot.arrival_tick[t] == 0 { slot.arrival_tick[t] = tick_num; }
                let (arr_t, osc) = (slot.arrival_tick[t], slot.motion_ema[t] >= SUSTAINED_MOTION_THRESH);
                let mk = |tier, o| TileCandidate { ws_idx, tile_idx: t, rect, tier, mean_abs_diff: st.mean_abs_diff, arrival_tick: arr_t, oscillating: o };
                if st.high_contrast_alert {
                    tiers[0][ws_idx].push(mk(FoveaTileTier::HighContrastAlert, false)); ext_e += f64::from(st.mean_abs_diff) / 255.0; non_self += 1;
                } else if slot.resync_pending[t] {
                    if !osc { steady_resync += 1; }
                    tiers[2][ws_idx].push(mk(FoveaTileTier::RoiResyncVerify, osc)); ext_e += f64::from(st.mean_abs_diff) / 255.0; non_self += 1;
                } else if valid_fov.is_some_and(|f| rect.intersects(f)) {
                    tiers[3][ws_idx].push(mk(FoveaTileTier::FoveaFocus, osc)); fov_e += f64::from(st.mean_abs_diff) / 255.0; non_self += 1;
                } else if fallback_reason.is_none() && slot.self_roi_ttl[t] > 0 {
                    eff_skipped += 1; WsSlotState::copy_tile(&mut slot.ref_luma, inp.luma, slot.width as usize, rect);
                    slot.absorbed_since_encode[t] = true; slot.arrival_tick[t] = 0;
                } else if osc && st.mean_abs_diff < ALERT_MEAN_DIFF_MIN {
                    tiers[4][ws_idx].push(mk(FoveaTileTier::DampedMotion, true));
                } else {
                    tiers[1][ws_idx].push(mk(FoveaTileTier::UnexpectedExternal, osc)); ext_e += f64::from(st.mean_abs_diff) / 255.0; non_self += 1;
                }
            }
            if non_self > 0 || inp.modal_alert_hint {
                slot.aoi_frames += 1.0; (slot.quiet_streak, slot.adaptive_stride) = (0, MIN_ADAPTIVE_STRIDE);
            } else {
                slot.aoi_frames = (slot.aoi_frames + 0.15).min(30.0);
                slot.quiet_streak = slot.quiet_streak.saturating_add(1);
                slot.adaptive_stride = if slot.quiet_streak < 4 { 1 } else if slot.quiet_streak < 12 { 2 } else if slot.quiet_streak < 28 { 4 } else { MAX_ADAPTIVE_STRIDE };
            }
            slot.gamma_ema = (1.0 - WHITTLE_GAMMA_EMA_ALPHA) * slot.gamma_ema
                + WHITTLE_GAMMA_EMA_ALPHA * ((non_self as f64) / (total_tiles.max(1) as f64)).max(WHITTLE_GAMMA_MIN);
            let prior = if inp.modal_alert_hint && inp.focus_prior.is_finite() { inp.focus_prior.max(3.0) } else { inp.focus_prior };
            match compute_whittle_urgency(slot.aoi_frames, slot.gamma_ema, ext_e, fov_e, tiers[0][ws_idx].len() as f64, prior, self.config.quantize_whittle_q14_6) {
                Some(u) => { slot.urgency = u; ws_urgencies[ws_idx] = u; }
                None => { fallback_reason.get_or_insert(FallbackReason::NonFiniteMetric); slot.urgency = 0.0; }
            }
            slot.last_alert_tiles = tiers[0][ws_idx].len();
            slot.last_pending_tiles = tiers.iter().map(|t| t[ws_idx].len()).sum();
        }

        let k_aff = max_affordable_tiles(eff_bucket, self.config.max_batch_tiles);
        let total_cand: usize = tiers.iter().flatten().map(Vec::len).sum();
        let fallback_rr = fallback_reason.is_some();
        let selected = if fallback_rr {
            self.ctr.rr_fallbacks = self.ctr.rr_fallbacks.saturating_add(1); self.ctr.last_rr = true;
            self.pack_round_robin(&tiers, k_aff)
        } else {
            self.ctr.last_rr = false;
            self.pack_whittle(&tiers, &ws_urgencies, tick_num, steady_resync, k_aff, eff_bucket)
        };
        let (packed_tiles, vit_cost_ms) = self.commit_packed(&selected, &by_slot, &tiers);
        let tick_gpu_ms = diff_ms + vit_cost_ms;
        self.record_rolling_tick(dt_ms, tick_gpu_ms);
        let deferred_tiles = total_cand.saturating_sub(packed_tiles.len());
        let conservation_ok = packed_tiles.len() + deferred_tiles + static_tiles + eff_skipped == total_eval;
        if !conservation_ok { self.ctr.conservation_violations = self.ctr.conservation_violations.saturating_add(1); }
        let cum_pct = self.cumulative_gpu_share_pct();
        MultiWsTickReport {
            now_ms, quiesced: false, game_mode_active: self.ctr.game_mode,
            fullscreen_ws0_active: self.ctr.fullscreen_ws0, model_unloaded: false,
            fallback_round_robin: fallback_rr, fallback_reason,
            vit_tokens_emitted: packed_tiles.len() * VIT_TOKENS_PER_TILE,
            packed_tiles, deferred_tiles, static_tiles, efference_skipped_tiles: eff_skipped,
            total_tiles_evaluated: total_eval, conservation_ok, roi_resync_triggered: resync_trig,
            roi_resync_tiles_promoted: resync_prom, tick_gpu_ms, gpu_share_pct: cum_pct,
            cumulative_gpu_share_pct: cum_pct, ws_urgencies, ws_strides: self.current_strides(),
        }
    }

    /// Deterministic JSON telemetry snapshot for `GET /v1/os/vision/fovea`.
    #[must_use]
    pub fn to_json(&self) -> String {
        let active_ws = self.slots.iter().filter(|s| s.initialized).count();
        let resync_ev: u64 = self.slots.iter().map(|s| s.roi_resync_events).sum();
        let resync_rec: u64 = self.slots.iter().map(|s| s.roi_resync_tiles_recovered).sum();
        let mut out = String::with_capacity(1024);
        let _ = write!(
            out,
            "{{\"max_workspaces\":{},\"active_workspaces\":{},\"max_gpu_share_pct\":{:.2},\"gpu_share_pct\":{:.4},\"cumulative_gpu_share_pct\":{:.4},\"quiesced\":{},\"game_mode_active\":{},\"fullscreen_ws0_active\":{},\"model_unloaded\":false,\"resync_interval_ms\":{},\"roi_resync_events\":{},\"roi_resync_tiles_recovered\":{},\"ticks_processed\":{},\"vit_dispatches\":{},\"vit_tiles_emitted\":{},\"vit_tokens_emitted\":{},\"fallback_round_robin_count\":{},\"last_fallback_round_robin\":{},\"conservation_violations\":{},\"workspaces\":[",
            MAX_PARALLEL_WORKSPACES, active_ws, Self::fin(self.config.max_gpu_share_pct),
            Self::fin(self.current_gpu_share_pct()), Self::fin(self.cumulative_gpu_share_pct()),
            self.is_quiesced(), self.ctr.game_mode, self.ctr.fullscreen_ws0, self.config.resync_interval_ms,
            resync_ev, resync_rec, self.ctr.ticks, self.ctr.dispatches, self.ctr.tiles, self.ctr.tokens,
            self.ctr.rr_fallbacks, self.ctr.last_rr, self.ctr.conservation_violations,
        );
        for (i, s) in self.slots.iter().enumerate() {
            if i > 0 { out.push(','); }
            let _ = write!(
                out,
                "{{\"ws_id\":{},\"active\":{},\"urgency\":{:.4},\"aoi_frames\":{:.2},\"adaptive_stride\":{},\"alert_tiles\":{},\"pending_tiles\":{},\"last_resync_ms\":{}}}",
                s.ws_id_raw, s.initialized, Self::fin(s.urgency), Self::fin(s.aoi_frames),
                s.adaptive_stride, s.last_alert_tiles, s.last_pending_tiles, s.last_resync_ms,
            );
        }
        out.push_str("]}");
        out
    }

    fn index_and_validate<'a>(
        inputs: &'a [WsFrameInput<'a>],
    ) -> ([Option<&'a WsFrameInput<'a>>; MAX_PARALLEL_WORKSPACES], Option<FallbackReason>) {
        let (mut by_slot, mut fb) = ([None; MAX_PARALLEL_WORKSPACES], None);
        for inp in inputs {
            if !inp.ws_id.is_valid() { fb.get_or_insert(FallbackReason::InvalidFrameGeometry); continue; }
            let idx = (inp.ws_id.get() - 1) as usize;
            if by_slot[idx].is_some() { continue; }
            if !Self::valid_luma(inp.width, inp.height, inp.luma.len()) {
                fb.get_or_insert(FallbackReason::InvalidFrameGeometry); continue;
            }
            if !inp.focus_prior.is_finite() || inp.focus_prior < 0.0 { fb.get_or_insert(FallbackReason::NonFiniteMetric); }
            if inp.fovea_roi.is_some_and(|r| !Self::valid_rect(r, inp.width, inp.height))
                || inp.expected_actions.iter().any(|h| h.expected_self_change && h.ttl_frames > 0 && !Self::valid_rect(h.rect, inp.width, inp.height))
            { fb.get_or_insert(FallbackReason::MalformedRect); }
            by_slot[idx] = Some(inp);
        }
        (by_slot, fb)
    }

    fn pack_round_robin(&mut self, tiers: &[[Vec<TileCandidate>; MAX_PARALLEL_WORKSPACES]; 5], k_aff: usize) -> Vec<TileCandidate> {
        let mut selected = Vec::new();
        if k_aff == 0 { return selected; }
        let mut chosen = None;
        for off in 0..MAX_PARALLEL_WORKSPACES {
            let ws = (self.ctr.rr_cursor + off) % MAX_PARALLEL_WORKSPACES;
            let mut ws_all: Vec<TileCandidate> = tiers.iter().flat_map(|t| t[ws].iter().copied()).collect();
            if ws_all.is_empty() { continue; }
            ws_all.sort_by(|a, b| b.mean_abs_diff.total_cmp(&a.mean_abs_diff).then_with(|| a.tile_idx.cmp(&b.tile_idx)));
            for mut c in ws_all.into_iter().take(k_aff - selected.len()) {
                if c.tier != FoveaTileTier::HighContrastAlert { c.tier = FoveaTileTier::RoundRobinFallback; }
                selected.push(c);
            }
            chosen = Some(ws);
            if selected.len() >= k_aff { break; }
        }
        self.ctr.rr_cursor = (chosen.unwrap_or(self.ctr.rr_cursor) + 1) % MAX_PARALLEL_WORKSPACES;
        selected
    }

    fn pack_whittle(
        &self, tiers: &[[Vec<TileCandidate>; MAX_PARALLEL_WORKSPACES]; 5],
        ws_urgencies: &[f64; MAX_PARALLEL_WORKSPACES], tick_num: u64,
        steady_resync: usize, k_aff: usize, eff_bucket: f64,
    ) -> Vec<TileCandidate> {
        let mut selected = Vec::new();
        if k_aff == 0 { return selected; }
        let (n_alerts, n_ext) = (tiers[0].iter().map(Vec::len).sum::<usize>(), tiers[1].iter().map(Vec::len).sum::<usize>());
        let n_urgent = n_alerts + n_ext + tiers[2].iter().map(Vec::len).sum::<usize>() + tiers[3].iter().map(Vec::len).sum::<usize>();
        let n_damped: usize = tiers[4].iter().map(Vec::len).sum();
        let oldest = tiers[1..4].iter().flatten().flatten().map(|c| tick_num.saturating_sub(c.arrival_tick)).max().unwrap_or(0);
        let max_w = u64::from(self.config.coalesce_max_wait_frames);
        let should_go = (n_alerts > 0 && k_aff >= 1)
            || (steady_resync > 0 && k_aff >= steady_resync.min(self.config.pack_target_tiles))
            || (n_urgent >= self.config.pack_target_tiles && k_aff >= self.config.pack_target_tiles)
            || (n_urgent > 0 && n_urgent < self.config.pack_target_tiles && oldest >= max_w
                && (k_aff >= n_urgent || (k_aff >= 1 && oldest >= max_w * 2)));
        if !should_go { return selected; }
        let mut ws_order: [usize; MAX_PARALLEL_WORKSPACES] = core::array::from_fn(|i| i);
        ws_order.sort_by(|&a, &b| ws_urgencies[b].total_cmp(&ws_urgencies[a]).then_with(|| a.cmp(&b)));
        Self::pack_tier(&ws_order, &tiers[0], None, k_aff, &mut selected);
        if selected.len() < k_aff && n_ext > (k_aff - selected.len()) {
            Self::pack_tier(&ws_order, &tiers[1], Some(((k_aff - selected.len()) / 2).max(2)), k_aff, &mut selected);
        }
        Self::pack_tier(&ws_order, &tiers[1], None, k_aff, &mut selected);
        Self::pack_tier(&ws_order, &tiers[2], None, k_aff, &mut selected);
        Self::pack_tier(&ws_order, &tiers[3], None, k_aff, &mut selected);
        if selected.len() < k_aff && eff_bucket > 4.5 && n_damped > 0 {
            Self::pack_tier(&ws_order, &tiers[4], Some(2), k_aff, &mut selected);
        }
        selected
    }

    fn commit_packed(
        &mut self, selected: &[TileCandidate],
        by_slot: &[Option<&WsFrameInput<'_>>; MAX_PARALLEL_WORKSPACES],
        tiers: &[[Vec<TileCandidate>; MAX_PARALLEL_WORKSPACES]; 5],
    ) -> (Vec<PackedFoveaTile>, f64) {
        if selected.is_empty() { return (Vec::new(), 0.0); }
        let vit_cost_ms = vit_dispatch_ms(selected.len());
        self.bucket_ms = (self.bucket_ms - vit_cost_ms).max(0.0);
        self.active_gpu_ms += vit_cost_ms;
        self.ctr.dispatches = self.ctr.dispatches.saturating_add(1);
        self.ctr.tiles = self.ctr.tiles.saturating_add(selected.len() as u64);
        self.ctr.tokens = self.ctr.tokens.saturating_add((selected.len() * VIT_TOKENS_PER_TILE) as u64);
        let (mut packed, mut touched, mut packed_urg) =
            (Vec::with_capacity(selected.len()), [false; MAX_PARALLEL_WORKSPACES], [0usize; MAX_PARALLEL_WORKSPACES]);
        for c in selected {
            touched[c.ws_idx] = true;
            if c.tier != FoveaTileTier::DampedMotion { packed_urg[c.ws_idx] += 1; }
            if let Some(inp) = by_slot[c.ws_idx] {
                let s = &mut self.slots[c.ws_idx];
                WsSlotState::copy_tile(&mut s.ref_luma, inp.luma, s.width as usize, c.rect);
                WsSlotState::copy_tile(&mut s.encoded_ref_luma, inp.luma, s.width as usize, c.rect);
                s.absorbed_since_encode[c.tile_idx] = false;
                if s.resync_pending[c.tile_idx] {
                    s.resync_pending[c.tile_idx] = false;
                    s.roi_resync_tiles_recovered = s.roi_resync_tiles_recovered.saturating_add(1);
                }
                s.arrival_tick[c.tile_idx] = 0;
                packed.push(PackedFoveaTile {
                    ws_id: ParallelWorkspaceId(s.ws_id_raw),
                    tile_index: c.tile_idx, rect: c.rect, tier: c.tier, mean_abs_diff: c.mean_abs_diff,
                });
            }
        }
        for w in 0..MAX_PARALLEL_WORKSPACES {
            if touched[w] {
                let urg_tot: usize = tiers[0..4].iter().map(|t| t[w].len()).sum();
                self.slots[w].aoi_frames = if packed_urg[w] >= urg_tot { 0.0 } else { self.slots[w].aoi_frames * 0.5 };
            }
        }
        (packed, vit_cost_ms)
    }

    fn pack_tier(
        ws_order: &[usize; MAX_PARALLEL_WORKSPACES], tier_lists: &[Vec<TileCandidate>; MAX_PARALLEL_WORKSPACES],
        per_ws_cap: Option<usize>, k_aff: usize, selected: &mut Vec<TileCandidate>,
    ) {
        for &ws in ws_order {
            if selected.len() >= k_aff { return; }
            if tier_lists[ws].is_empty() { continue; }
            let mut sorted = tier_lists[ws].clone();
            sorted.sort_by(|a, b| {
                a.oscillating.cmp(&b.oscillating).then_with(|| a.arrival_tick.cmp(&b.arrival_tick))
                    .then_with(|| b.mean_abs_diff.total_cmp(&a.mean_abs_diff)).then_with(|| a.tile_idx.cmp(&b.tile_idx))
            });
            let (cap, mut taken) = (per_ws_cap.unwrap_or(sorted.len()), 0usize);
            for c in sorted {
                if selected.len() >= k_aff || taken >= cap { break; }
                if !selected.iter().any(|s| s.ws_idx == c.ws_idx && s.tile_idx == c.tile_idx) {
                    selected.push(c); taken += 1;
                }
            }
        }
    }

    fn rolling_headroom_ms(&self, dt_ms: f64, diff_ms: f64, cap_ratio: f64) -> f64 {
        let (mut sum_dt, mut sum_gpu) = (dt_ms, diff_ms);
        for i in 0..self.rolling_count.min(ROLLING_WINDOW_TICKS - 1) {
            let idx = (self.rolling_cursor + ROLLING_WINDOW_TICKS - 1 - i) % ROLLING_WINDOW_TICKS;
            sum_dt += self.rolling_window[idx].0; sum_gpu += self.rolling_window[idx].1;
        }
        (sum_dt * cap_ratio - sum_gpu).max(0.0)
    }

    fn record_rolling_tick(&mut self, dt_ms: f64, gpu_ms: f64) {
        self.rolling_window[self.rolling_cursor] = (dt_ms, gpu_ms);
        self.rolling_cursor = (self.rolling_cursor + 1) % ROLLING_WINDOW_TICKS;
        if self.rolling_count < ROLLING_WINDOW_TICKS { self.rolling_count += 1; }
    }

    fn current_strides(&self) -> [u8; MAX_PARALLEL_WORKSPACES] { core::array::from_fn(|i| self.slots[i].adaptive_stride) }
    #[inline] fn fin(v: f64) -> f64 { if v.is_finite() { v } else { 0.0 } }
    #[inline] fn valid_luma(w: u32, h: u32, len: usize) -> bool {
        w > 0 && h > 0 && u64::from(w).checked_mul(u64::from(h)).and_then(|p| usize::try_from(p).ok()) == Some(len)
    }
    #[inline] fn valid_rect(r: TileRect, w: u32, h: u32) -> bool {
        !r.is_empty()
            && u64::from(r.x).checked_add(u64::from(r.w)).is_some_and(|x1| x1 <= u64::from(w))
            && u64::from(r.y).checked_add(u64::from(r.h)).is_some_and(|y1| y1 <= u64::from(h))
    }

    fn hash_tile(buf: &[u8], stride: usize, r: TileRect) -> u64 {
        let (mut h, x0, x1) = (0xcbf2_9ce4_8422_2325u64, r.x as usize, (r.x + r.w) as usize);
        for y in (r.y as usize)..((r.y + r.h) as usize) {
            let mut chs = buf[(y * stride + x0)..(y * stride + x1)].chunks_exact(8);
            for c in &mut chs {
                h = (h ^ u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])).wrapping_mul(0x0100_0000_01b3);
            }
            for &b in chs.remainder() { h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3); }
        }
        h
    }

    fn compute_tile_diff(
        reference: &[u8], current: &[u8], stride: usize, r: TileRect, [diff_t, strong_t, alert_t]: [u8; 3],
    ) -> TileDiffStats {
        let (x0, x1) = (r.x as usize, (r.x + r.w) as usize);
        let (mut sum_d, mut max_d, mut ch_px, mut al_px, mut tot_px) = (0u64, 0u8, 0usize, 0usize, 0usize);
        for y in (r.y as usize)..((r.y + r.h) as usize) {
            let (r_row, c_row) = (&reference[(y * stride + x0)..(y * stride + x1)], &current[(y * stride + x0)..(y * stride + x1)]);
            if r_row == c_row { tot_px += r_row.len(); continue; }
            for (&p, &c) in r_row.iter().zip(c_row.iter()) {
                let d = p.abs_diff(c);
                sum_d += u64::from(d); max_d = max_d.max(d);
                if (diff_t == 0 && d > 0) || (diff_t > 0 && d >= diff_t) { ch_px += 1; }
                if d >= alert_t { al_px += 1; }
                tot_px += 1;
            }
        }
        if tot_px == 0 { return TileDiffStats { changed: false, high_contrast_alert: false, mean_abs_diff: 0.0 }; }
        let inv = 1.0 / (tot_px as f32);
        let mean_abs_diff = (sum_d as f32) * inv;
        let changed = ch_px > 0 && ((ch_px as f32) * inv >= TILE_CHANGED_PIXEL_RATIO_MIN || max_d >= strong_t);
        let high_contrast_alert = changed && mean_abs_diff >= ALERT_MEAN_DIFF_MIN && (al_px as f32) * inv >= ALERT_PIXEL_RATIO_MIN;
        TileDiffStats { changed, high_contrast_alert, mean_abs_diff }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json_mini::parse_json;

    #[test]
    fn test_config_sanitization_and_resync_clamp() {
        let cfg = MultiWsFoveaConfig { max_gpu_share_pct: 99.0, resync_interval_ms: 250, target_fps: f64::NAN, ..MultiWsFoveaConfig::default() }.sanitized();
        assert_eq!(cfg.max_gpu_share_pct, HARD_MAX_GPU_SHARE_PCT);
        assert_eq!(cfg.resync_interval_ms, MIN_ROI_RESYNC_INTERVAL_MS);
        assert_eq!(cfg.target_fps, DEFAULT_TARGET_FPS);
        assert_eq!(clamp_resync_interval_ms(9_999), MAX_ROI_RESYNC_INTERVAL_MS);
        assert_eq!(MultiWsFoveaConfig::default().resync_interval_ms, DEFAULT_ROI_RESYNC_INTERVAL_MS);
    }

    #[test]
    fn test_whittle_urgency_monotonicity_and_nan_rejection() {
        let u0 = compute_whittle_urgency(1.0, 0.2, 0.5, 0.0, 0.0, 1.0, true).unwrap();
        let u1 = compute_whittle_urgency(10.0, 0.2, 0.5, 0.0, 0.0, 1.0, true).unwrap();
        let u_al = compute_whittle_urgency(1.0, 0.2, 0.5, 0.0, 1.0, 1.0, true).unwrap();
        assert!(u1 > u0 && u_al > u1);
        assert_eq!(compute_whittle_urgency(f64::NAN, 0.2, 0.0, 0.0, 0.0, 1.0, true), None);
        assert_eq!(compute_whittle_urgency(1.0, 0.2, 0.0, 0.0, 0.0, -0.5, true), None);
    }

    #[test]
    fn test_quiesce_and_deterministic_json_roundtrip() {
        let mut sched = MultiWsFoveaScheduler::default();
        sched.set_game_mode_active(true);
        let rep = sched.schedule_tick(100, &[]);
        assert!(rep.quiesced && rep.game_mode_active && !rep.model_unloaded && rep.gpu_share_pct == 0.0 && rep.packed_tiles.is_empty());
        let parsed = parse_json(&sched.to_json()).expect("valid deterministic JSON");
        assert_eq!(parsed.get("quiesced"), Some(&crate::JsonValue::Bool(true)));
        assert_eq!(parsed.get("resync_interval_ms").and_then(|v| v.as_u64()), Some(1500));
        assert_eq!(parsed.get("gpu_share_pct").and_then(|v| v.as_f64()), Some(0.0));
        assert_eq!(parsed.get("workspaces").and_then(|v| v.as_array()).map(<[_]>::len), Some(8));
    }
}
