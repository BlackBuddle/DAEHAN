// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure-Rust Fovea-Centered + Efference-Copy Self-Action ROI Subtraction + Pixel-Diff Tile Selector
//! (`0` unsafe, `0` OS I/O, `0` external crates).
//! Verified in `experiments/tf_v42_fovea_diff/` (`94.94%` ViT token reduction, `100%` popup recall).

/// Default tile edge size in luma pixels (`64x64` = `4` merged 27L ViT tokens/tile).
pub const DEFAULT_FOVEA_TILE_SIZE: u32 = 64;
/// Default per-pixel absolute luma difference threshold (`u8`).
pub const DEFAULT_FOVEA_DIFF_THRESHOLD: u8 = 12;
/// Default global changed-tile ratio above which Safe Baseline Fallback selects full-frame.
pub const DEFAULT_HIGH_MOTION_FALLBACK_RATIO: f32 = 0.60;
/// Default soft ceiling on selected tiles when not in full-frame fallback (`0` = unlimited).
pub const DEFAULT_FOVEA_MAX_TILES: usize = 512;

const TILE_CHANGED_PIXEL_RATIO_MIN: f32 = 0.04;
const ALERT_PIXEL_DIFF_FLOOR: u8 = 72;
const ALERT_MEAN_DIFF_MIN: f32 = 45.0;
const ALERT_PIXEL_RATIO_MIN: f32 = 0.30;
const MAX_FALLBACK_GRID_TILES: usize = 65_536;

/// Configuration for [`FoveaTileSelector`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoveaConfig {
    pub tile_size: u32,
    pub diff_threshold: u8,
    pub high_motion_fallback_ratio: f32,
    pub max_tiles: usize,
}

impl Default for FoveaConfig {
    fn default() -> Self {
        Self {
            tile_size: DEFAULT_FOVEA_TILE_SIZE,
            diff_threshold: DEFAULT_FOVEA_DIFF_THRESHOLD,
            high_motion_fallback_ratio: DEFAULT_HIGH_MOTION_FALLBACK_RATIO,
            max_tiles: DEFAULT_FOVEA_MAX_TILES,
        }
    }
}

/// Axis-aligned rectangle in pixel coordinates `(x, y, w, h)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

impl TileRect {
    #[must_use]
    pub const fn new(x: u32, y: u32, w: u32, h: u32) -> Self {
        Self { x, y, w, h }
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.w == 0 || self.h == 0
    }

    #[inline]
    #[must_use]
    pub const fn intersects(&self, other: Self) -> bool {
        if self.is_empty() || other.is_empty() {
            return false;
        }
        let (ax1, ay1) = ((self.x as u64) + (self.w as u64), (self.y as u64) + (self.h as u64));
        let (bx1, by1) = ((other.x as u64) + (other.w as u64), (other.y as u64) + (other.h as u64));
        (self.x as u64) < bx1 && (other.x as u64) < ax1 && (self.y as u64) < by1 && (other.y as u64) < ay1
    }

    /// Returns `true` iff `self` is wholly contained inside `outer`.
    #[inline]
    #[must_use]
    pub const fn wholly_inside(&self, outer: Self) -> bool {
        if self.is_empty() || outer.is_empty() {
            return false;
        }
        let (ax1, ay1) = ((self.x as u64) + (self.w as u64), (self.y as u64) + (self.h as u64));
        let (ox1, oy1) = ((outer.x as u64) + (outer.w as u64), (outer.y as u64) + (outer.h as u64));
        (self.x as u64) >= (outer.x as u64)
            && (self.y as u64) >= (outer.y as u64)
            && ax1 <= ox1
            && ay1 <= oy1
    }
}

/// Efference-copy hint describing an expected self-initiated UI change region.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActionRoiHint {
    pub rect: TileRect,
    pub expected_self_change: bool,
    pub ttl_frames: u8,
}

impl ActionRoiHint {
    #[inline]
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.expected_self_change && self.ttl_frames > 0 && !self.rect.is_empty()
    }
}

/// Deterministic output report from [`FoveaTileSelector::select_tiles`].
#[derive(Debug, Clone, PartialEq)]
pub struct TileSelectionReport {
    pub grid_cols: u32,
    pub grid_rows: u32,
    pub total_tiles: usize,
    pub selected_indices: Vec<usize>,
    pub skipped_static_tiles: usize,
    pub skipped_efference_tiles: usize,
    pub savings_pct: f32,
    pub fallback_full_frame: bool,
}

/// Deterministic tile selector implementing Fovea + Efference-Copy + Pixel-Diff.
#[derive(Debug, Clone)]
pub struct FoveaTileSelector {
    config: FoveaConfig,
}

#[derive(Debug, Clone, Copy)]
struct TileDiffStats {
    changed: bool,
    high_contrast_alert: bool,
    mean_abs_diff: f32,
}

impl FoveaTileSelector {
    #[must_use]
    pub const fn new(config: FoveaConfig) -> Self {
        Self { config }
    }

    #[must_use]
    pub const fn config(&self) -> &FoveaConfig {
        &self.config
    }

    /// Select luma tiles requiring 27L ViT re-encoding with Safe Baseline Fallback.
    #[must_use]
    pub fn select_tiles(
        &self,
        prev_luma: Option<&[u8]>,
        cur_luma: &[u8],
        width: u32,
        height: u32,
        fovea_roi: Option<TileRect>,
        expected_actions: &[ActionRoiHint],
    ) -> TileSelectionReport {
        if width == 0 || height == 0 || self.config.tile_size == 0 {
            return Self::empty_fallback_report();
        }
        let tile_size = self.config.tile_size;
        let grid_cols = width.div_ceil(tile_size);
        let grid_rows = height.div_ceil(tile_size);
        let (Some(total_u64), Some(px_u64)) = (
            (grid_cols as u64).checked_mul(grid_rows as u64),
            (width as u64).checked_mul(height as u64),
        ) else {
            return Self::empty_fallback_report();
        };
        let (Ok(total_tiles), Ok(expected_pixels)) =
            (usize::try_from(total_u64), usize::try_from(px_u64))
        else {
            return Self::empty_fallback_report();
        };

        if cur_luma.len() != expected_pixels {
            return Self::full_frame_fallback_report(grid_cols, grid_rows, total_tiles);
        }
        let Some(prev) = prev_luma else {
            return Self::full_frame_fallback_report(grid_cols, grid_rows, total_tiles);
        };
        if prev.len() != expected_pixels
            || !self.config.high_motion_fallback_ratio.is_finite()
            || self.config.high_motion_fallback_ratio <= 0.0
        {
            return Self::full_frame_fallback_report(grid_cols, grid_rows, total_tiles);
        }

        let diff_threshold = self.config.diff_threshold;
        let alert_px_thresh = diff_threshold.saturating_mul(4).max(ALERT_PIXEL_DIFF_FLOOR);
        let strong_px_thresh = diff_threshold.saturating_mul(2).max(1);

        let mut stats = Vec::with_capacity(total_tiles);
        let mut changed_tiles = 0usize;
        for row in 0..grid_rows {
            let y0 = row * tile_size;
            let y1 = y0.saturating_add(tile_size).min(height);
            for col in 0..grid_cols {
                let x0 = col * tile_size;
                let x1 = x0.saturating_add(tile_size).min(width);
                let st = Self::compute_tile_diff(
                    prev,
                    cur_luma,
                    width as usize,
                    [x0 as usize, y0 as usize, x1 as usize, y1 as usize],
                    [diff_threshold, strong_px_thresh, alert_px_thresh],
                );
                if st.changed {
                    changed_tiles += 1;
                }
                stats.push(st);
            }
        }

        if (changed_tiles as f32) / (total_tiles as f32) > self.config.high_motion_fallback_ratio {
            return Self::full_frame_fallback_report(grid_cols, grid_rows, total_tiles);
        }

        // Priority tiers for `max_tiles`: 3 = high-contrast alert, 2 = unexpected outside ROI, 1 = fovea.
        let mut candidates: Vec<(usize, u8, f32)> = Vec::new();
        let mut skipped_static_tiles = 0usize;
        let mut skipped_efference_tiles = 0usize;

        for row in 0..grid_rows {
            let y0 = row * tile_size;
            let h = y0.saturating_add(tile_size).min(height) - y0;
            for col in 0..grid_cols {
                let idx = (row as usize) * (grid_cols as usize) + (col as usize);
                let st = stats[idx];
                if !st.changed {
                    skipped_static_tiles += 1;
                    continue;
                }
                let x0 = col * tile_size;
                let w = x0.saturating_add(tile_size).min(width) - x0;
                let t_rect = TileRect::new(x0, y0, w, h);

                if fovea_roi.is_some_and(|f| t_rect.intersects(f)) {
                    let prio = if st.high_contrast_alert { 3 } else { 1 };
                    candidates.push((idx, prio, st.mean_abs_diff));
                    continue;
                }
                let in_expected_self = expected_actions
                    .iter()
                    .any(|hint| hint.is_active() && t_rect.wholly_inside(hint.rect));
                if in_expected_self && !st.high_contrast_alert {
                    skipped_efference_tiles += 1;
                } else {
                    let prio = if st.high_contrast_alert { 3 } else { 2 };
                    candidates.push((idx, prio, st.mean_abs_diff));
                }
            }
        }

        if self.config.max_tiles > 0 && candidates.len() > self.config.max_tiles {
            candidates.sort_by(|a, b| {
                b.1.cmp(&a.1)
                    .then_with(|| b.2.total_cmp(&a.2))
                    .then_with(|| a.0.cmp(&b.0))
            });
            skipped_efference_tiles += candidates.len() - self.config.max_tiles;
            candidates.truncate(self.config.max_tiles);
            candidates.sort_by_key(|c| c.0);
        }

        let selected_indices: Vec<usize> = candidates.into_iter().map(|c| c.0).collect();
        let savings_pct =
            ((total_tiles - selected_indices.len()) as f32 / (total_tiles as f32)) * 100.0;
        TileSelectionReport {
            grid_cols,
            grid_rows,
            total_tiles,
            selected_indices,
            skipped_static_tiles,
            skipped_efference_tiles,
            savings_pct,
            fallback_full_frame: false,
        }
    }

    fn compute_tile_diff(
        prev: &[u8],
        cur: &[u8],
        stride: usize,
        bounds: [usize; 4],
        thresholds: [u8; 3],
    ) -> TileDiffStats {
        let [x0, y0, x1, y1] = bounds;
        let [diff_threshold, strong_px_thresh, alert_px_thresh] = thresholds;
        let (mut sum_diff, mut max_diff, mut changed_px, mut alert_px, mut total_px) =
            (0u64, 0u8, 0usize, 0usize, 0usize);

        for y in y0..y1 {
            let row_start = y * stride + x0;
            let row_end = y * stride + x1;
            for (&p, &c) in prev[row_start..row_end].iter().zip(&cur[row_start..row_end]) {
                let d = p.abs_diff(c);
                sum_diff += u64::from(d);
                if d > max_diff {
                    max_diff = d;
                }
                if (diff_threshold == 0 && d > 0) || (diff_threshold > 0 && d >= diff_threshold) {
                    changed_px += 1;
                }
                if d >= alert_px_thresh {
                    alert_px += 1;
                }
                total_px += 1;
            }
        }
        if total_px == 0 {
            return TileDiffStats {
                changed: false,
                high_contrast_alert: false,
                mean_abs_diff: 0.0,
            };
        }
        let inv_px = 1.0 / (total_px as f32);
        let mean_abs_diff = (sum_diff as f32) * inv_px;
        let changed = changed_px > 0
            && ((changed_px as f32) * inv_px >= TILE_CHANGED_PIXEL_RATIO_MIN
                || max_diff >= strong_px_thresh);
        let high_contrast_alert = changed
            && mean_abs_diff >= ALERT_MEAN_DIFF_MIN
            && (alert_px as f32) * inv_px >= ALERT_PIXEL_RATIO_MIN;
        TileDiffStats {
            changed,
            high_contrast_alert,
            mean_abs_diff,
        }
    }

    fn empty_fallback_report() -> TileSelectionReport {
        TileSelectionReport {
            grid_cols: 0,
            grid_rows: 0,
            total_tiles: 0,
            selected_indices: Vec::new(),
            skipped_static_tiles: 0,
            skipped_efference_tiles: 0,
            savings_pct: 0.0,
            fallback_full_frame: true,
        }
    }

    fn full_frame_fallback_report(
        grid_cols: u32,
        grid_rows: u32,
        total_tiles: usize,
    ) -> TileSelectionReport {
        if total_tiles > MAX_FALLBACK_GRID_TILES {
            return Self::empty_fallback_report();
        }
        TileSelectionReport {
            grid_cols,
            grid_rows,
            total_tiles,
            selected_indices: (0..total_tiles).collect(),
            skipped_static_tiles: 0,
            skipped_efference_tiles: 0,
            savings_pct: 0.0,
            fallback_full_frame: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill_rect(buf: &mut [u8], w: u32, rect: TileRect, value: u8) {
        for y in rect.y..(rect.y + rect.h) {
            for x in rect.x..(rect.x + rect.w) {
                buf[(y * w + x) as usize] = value;
            }
        }
    }

    #[test]
    fn test_fovea_selector_first_frame_and_static_conservation() {
        let sel = FoveaTileSelector::new(FoveaConfig {
            tile_size: 32,
            diff_threshold: 12,
            high_motion_fallback_ratio: 0.60,
            max_tiles: 256,
        });
        let frame0 = vec![40u8; 256 * 128];
        let r0 = sel.select_tiles(None, &frame0, 256, 128, None, &[]);
        assert!(r0.fallback_full_frame && r0.total_tiles == 32 && r0.selected_indices.len() == 32);

        let r1 = sel.select_tiles(Some(&frame0), &frame0, 256, 128, None, &[]);
        assert!(!r1.fallback_full_frame && r1.selected_indices.is_empty());
        assert_eq!(r1.skipped_static_tiles, 32);
        assert!((r1.savings_pct - 100.0).abs() < 1e-4);
    }

    #[test]
    fn test_efference_subtraction_and_high_contrast_alert_override() {
        let sel = FoveaTileSelector::new(FoveaConfig {
            tile_size: 32,
            diff_threshold: 12,
            high_motion_fallback_ratio: 0.60,
            max_tiles: 256,
        });
        let prev = vec![50u8; 256 * 128];
        let mut cur = prev.clone();
        let typing_roi = TileRect::new(64, 32, 64, 32);
        fill_rect(&mut cur, 256, TileRect::new(64, 32, 16, 16), 80);
        let hint = ActionRoiHint {
            rect: typing_roi,
            expected_self_change: true,
            ttl_frames: 2,
        };
        let rep = sel.select_tiles(Some(&prev), &cur, 256, 128, None, &[hint]);
        assert!(!rep.fallback_full_frame && rep.skipped_efference_tiles == 1 && rep.selected_indices.is_empty());

        fill_rect(&mut cur, 256, TileRect::new(96, 32, 32, 32), 210);
        let rep2 = sel.select_tiles(Some(&prev), &cur, 256, 128, None, &[hint]);
        assert!(!rep2.fallback_full_frame && rep2.selected_indices.contains(&(1 * 8 + 3)));
        assert_eq!(
            rep2.selected_indices.len() + rep2.skipped_static_tiles + rep2.skipped_efference_tiles,
            rep2.total_tiles
        );
    }
}
