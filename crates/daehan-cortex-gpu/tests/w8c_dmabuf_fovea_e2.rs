// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unmocked end-to-end closed-loop verification for DAEHAN v4.2 Track W8-2A:
//! - `daehan_core::fovea_tiles::FoveaTileSelector` (efference-copy ROI subtraction, high-contrast
//!   alert override, Safe Baseline Fallback)
//! - `daehan_cortex_gpu::dmabuf_import::DmabufZeroCopyImporter` (`0 unsafe`, fail-closed validation,
//!   graceful `CpuFallback` telemetry)

use daehan_core::fovea_tiles::{
    ActionRoiHint, FoveaConfig, FoveaTileSelector, TileRect,
};
use daehan_cortex_gpu::{
    CudaDriverApi, DmabufFrameDesc, DmabufImportError, DmabufImportMode, DmabufZeroCopyImporter,
    DRM_FORMAT_XRGB8888,
};

fn build_desktop_luma(width: u32, height: u32) -> Vec<u8> {
    let mut buf = vec![0u8; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            buf[(y * width + x) as usize] = (40 + ((x * 3 + y * 5) % 100)) as u8;
        }
    }
    buf
}

fn paint_sparse_self_typing(buf: &mut [u8], width: u32, rect: TileRect, delta: u8) {
    for y in rect.y..(rect.y + rect.h) {
        for x in rect.x..(rect.x + rect.w) {
            // Sparse glyph strokes (~16% of pixels inside each tile)
            if (x % 3 == 0) && (y % 2 == 0) {
                let off = (y * width + x) as usize;
                buf[off] = buf[off].saturating_add(delta);
            }
        }
    }
}

fn paint_solid_popup(buf: &mut [u8], width: u32, rect: TileRect, luma: u8) {
    for y in rect.y..(rect.y + rect.h) {
        for x in rect.x..(rect.x + rect.w) {
            buf[(y * width + x) as usize] = luma;
        }
    }
}

fn rect_tile_indices(rect: TileRect, tile_size: u32, grid_cols: u32) -> Vec<usize> {
    let c0 = rect.x / tile_size;
    let r0 = rect.y / tile_size;
    let c1 = (rect.x + rect.w).div_ceil(tile_size);
    let r1 = (rect.y + rect.h).div_ceil(tile_size);
    let mut out = Vec::new();
    for r in r0..r1 {
        for c in c0..c1 {
            out.push((r * grid_cols + c) as usize);
        }
    }
    out
}

#[test]
fn e2_static_desktop_plus_self_action_achieves_over_70pct_savings() {
    // 1280x768 desktop with 64x64 tiles -> 20x12 = 240 tiles
    let width = 1280u32;
    let height = 768u32;
    let tile_size = 64u32;
    let selector = FoveaTileSelector::new(FoveaConfig {
        tile_size,
        diff_threshold: 12,
        high_motion_fallback_ratio: 0.60,
        max_tiles: 512,
    });

    let prev = build_desktop_luma(width, height);
    let mut cur = prev.clone();

    // Active fovea focus window: 3x2 = 6 tiles
    let fovea_roi = TileRect::new(64, 64, 192, 128);
    paint_sparse_self_typing(&mut cur, width, fovea_roi, 30);

    // Large expected self-action typing + scroll ROI: 8x5 = 40 tiles
    let typing_roi = TileRect::new(384, 128, 512, 320);
    paint_sparse_self_typing(&mut cur, width, typing_roi, 36);

    let hints = [ActionRoiHint {
        rect: typing_roi,
        expected_self_change: true,
        ttl_frames: 2,
    }];

    let report = selector.select_tiles(Some(&prev), &cur, width, height, Some(fovea_roi), &hints);
    assert!(!report.fallback_full_frame);
    assert_eq!(report.grid_cols, 20);
    assert_eq!(report.grid_rows, 12);
    assert_eq!(report.total_tiles, 240);
    assert_eq!(report.skipped_efference_tiles, 40);
    assert_eq!(report.selected_indices.len(), 6);
    assert_eq!(
        report.selected_indices.len()
            + report.skipped_static_tiles
            + report.skipped_efference_tiles,
        report.total_tiles
    );
    assert!(
        report.savings_pct >= 70.0,
        "expected >= 70% savings, got {:.2}%",
        report.savings_pct
    );
    assert!(report.savings_pct >= 95.0);
}

#[test]
fn e2_unexpected_popups_outside_and_inside_roi_achieve_100pct_recall() {
    let width = 1280u32;
    let height = 768u32;
    let tile_size = 64u32;
    let selector = FoveaTileSelector::new(FoveaConfig {
        tile_size,
        diff_threshold: 12,
        high_motion_fallback_ratio: 0.60,
        max_tiles: 512,
    });

    let prev = build_desktop_luma(width, height);
    let mut cur = prev.clone();

    // Expected self-action ROI covering 6x4 tiles
    let self_roi = TileRect::new(320, 128, 384, 256);
    paint_sparse_self_typing(&mut cur, width, self_roi, 32);

    // 1) Unexpected external toast popup OUTSIDE expected ROI (2x2 tiles)
    let popup_outside = TileRect::new(960, 512, 128, 128);
    paint_solid_popup(&mut cur, width, popup_outside, 235);

    // 2) Unexpected high-contrast modal error dialog INSIDE expected ROI (2x1 tiles)
    let popup_inside = TileRect::new(448, 192, 128, 64);
    paint_solid_popup(&mut cur, width, popup_inside, 250);

    let hints = [ActionRoiHint {
        rect: self_roi,
        expected_self_change: true,
        ttl_frames: 3,
    }];

    let report = selector.select_tiles(Some(&prev), &cur, width, height, None, &hints);
    assert!(!report.fallback_full_frame);
    assert!(report.skipped_efference_tiles > 0);
    assert!(report.savings_pct >= 70.0);

    let outside_tiles = rect_tile_indices(popup_outside, tile_size, report.grid_cols);
    let inside_tiles = rect_tile_indices(popup_inside, tile_size, report.grid_cols);
    for idx in outside_tiles.iter().chain(inside_tiles.iter()) {
        assert!(
            report.selected_indices.contains(idx),
            "missed unexpected popup tile {idx} (selected={:?})",
            report.selected_indices
        );
    }

    // Expired hint (ttl_frames == 0) must NOT suppress self-action tiles
    let expired = [ActionRoiHint {
        rect: self_roi,
        expected_self_change: true,
        ttl_frames: 0,
    }];
    let rep_expired = selector.select_tiles(Some(&prev), &cur, width, height, None, &expired);
    assert_eq!(rep_expired.skipped_efference_tiles, 0);
    assert!(rep_expired.selected_indices.len() >= 24);
}

#[test]
fn e2_safe_baseline_fallback_on_malformed_first_frame_and_high_motion() {
    let selector = FoveaTileSelector::new(FoveaConfig {
        tile_size: 64,
        diff_threshold: 12,
        high_motion_fallback_ratio: 0.60,
        max_tiles: 512,
    });

    // 1) Zero dimensions -> malformed fallback
    let r_zero = selector.select_tiles(None, &[], 0, 768, None, &[]);
    assert!(r_zero.fallback_full_frame);
    assert_eq!(r_zero.total_tiles, 0);

    // 2) Zero tile_size -> malformed fallback
    let bad_cfg = FoveaTileSelector::new(FoveaConfig {
        tile_size: 0,
        ..FoveaConfig::default()
    });
    let r_bad_tile = bad_cfg.select_tiles(None, &[0u8; 64 * 64], 64, 64, None, &[]);
    assert!(r_bad_tile.fallback_full_frame);

    // 3) Buffer length mismatch -> Safe Baseline Fallback
    let r_mismatch = selector.select_tiles(None, &[0u8; 100], 256, 256, None, &[]);
    assert!(r_mismatch.fallback_full_frame);
    assert_eq!(r_mismatch.total_tiles, 16);
    assert_eq!(r_mismatch.selected_indices.len(), 16);

    // 4) First frame (`prev_luma == None`) -> Safe Baseline Fallback
    let frame0 = build_desktop_luma(256, 256);
    let r_first = selector.select_tiles(None, &frame0, 256, 256, None, &[]);
    assert!(r_first.fallback_full_frame);
    assert_eq!(r_first.selected_indices.len(), 16);
    assert_eq!(r_first.savings_pct, 0.0);

    // 5) High global motion (> 60% of tiles changed) -> Safe Baseline Fallback
    let mut frame_cut = frame0.clone();
    paint_solid_popup(&mut frame_cut, 256, TileRect::new(0, 0, 256, 192), 240); // 12/16 = 75% > 60%
    let r_cut = selector.select_tiles(Some(&frame0), &frame_cut, 256, 256, None, &[]);
    assert!(r_cut.fallback_full_frame);
    assert_eq!(r_cut.selected_indices.len(), 16);
    assert_eq!(r_cut.skipped_static_tiles, 0);
    assert_eq!(r_cut.skipped_efference_tiles, 0);
}

#[test]
fn e2_dmabuf_importer_fail_closed_validation_and_fallback_telemetry() {
    let mut importer = DmabufZeroCopyImporter::with_api(CudaDriverApi::unavailable());
    assert!(!importer.supports_zero_copy());

    let valid = DmabufFrameDesc {
        fd: 11,
        width: 1280,
        height: 768,
        stride_bytes: 1280 * 4,
        size_bytes: 1280 * 4 * 768,
        offset_bytes: 0,
        fourcc: DRM_FORMAT_XRGB8888,
    };

    // 1) Invalid fd < 0 -> fail closed even under `import_frame_or_fallback`
    let bad_fd = DmabufFrameDesc { fd: -3, ..valid };
    assert_eq!(
        importer.import_frame_or_fallback(&bad_fd).unwrap_err(),
        DmabufImportError::InvalidFd { fd: -3 }
    );

    // 2) Zero size -> fail closed
    let bad_size = DmabufFrameDesc {
        size_bytes: 0,
        ..valid
    };
    assert_eq!(
        importer.import_frame_or_fallback(&bad_size).unwrap_err(),
        DmabufImportError::ZeroSize
    );

    // 3) Short stride (< width) -> fail closed
    let bad_stride = DmabufFrameDesc {
        stride_bytes: 640,
        ..valid
    };
    assert!(matches!(
        importer.import_frame_or_fallback(&bad_stride),
        Err(DmabufImportError::StrideTooSmall {
            stride_bytes: 640,
            width: 1280
        })
    ));

    // 4) Size smaller than offset + stride * height -> fail closed
    let bad_offset = DmabufFrameDesc {
        offset_bytes: 4096,
        ..valid
    };
    assert!(matches!(
        importer.import_frame_or_fallback(&bad_offset),
        Err(DmabufImportError::BufferTooSmall { .. })
    ));

    // 5) Strict `import_frame` on valid descriptor when CUDA unavailable -> structured Err + telemetry
    assert!(matches!(
        importer.import_frame(&valid),
        Err(DmabufImportError::CudaImportUnavailable { .. })
    ));

    // 6) Graceful `import_frame_or_fallback` on valid descriptor -> CpuFallback + telemetry
    let imported = importer
        .import_frame_or_fallback(&valid)
        .expect("valid desc degrades to CpuFallback cleanly");
    assert_eq!(imported.mode(), DmabufImportMode::CpuFallback);
    assert_eq!(imported.device_ptr(), 0);
    assert!(!imported.is_zero_copy());

    let telem = importer.telemetry();
    assert_eq!(telem.imports_attempted, 6);
    assert_eq!(telem.zero_copy_succeeded, 0);
    assert_eq!(telem.fallback_count, 6);
    assert_eq!(telem.last_device_ptr, 0);
    assert!(telem.last_error.is_some());

    // 7) Runtime probe must never panic on any host (Windows or Linux)
    let mut live_importer = DmabufZeroCopyImporter::new();
    let probe_res = live_importer.import_frame_or_fallback(&bad_fd);
    assert!(matches!(probe_res, Err(DmabufImportError::InvalidFd { fd: -3 })));
}
