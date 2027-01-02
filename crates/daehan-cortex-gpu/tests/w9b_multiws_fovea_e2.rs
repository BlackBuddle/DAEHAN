// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unmocked E2-Spine closed-loop verification for DAEHAN v4.5 Wave 9 Track W9-B (Bottleneck B):
//! - `WS1..WS8` concurrent multi-workspace Whittle-AoII Fovea Scheduler (`<= 5.0%` GPU ViT budget)
//! - `100.0%` critical popup recall across normal, idle-WS, and `all_8ws_high_motion_scroll` regimes
//! - Mandatory `v5-auditor` caveat: periodic `1500 ms` (`1000..=2000 ms`) slow `ref_luma` baseline
//!   resync recovering low-contrast alerts inside a continuously active `ActionRoiHint`
//! - `0.0%` ViT quiesce in Game Mode and fullscreen `WS0` with zero silent model unload
//! - `NaN` / malformed-rect bounded round-robin Safe Baseline Fallback
//! - Safe batch `DmabufZeroCopyImporter` (`MultiWsFrameBatch` + `schedule_multiws_fovea`, `0` unsafe)

use std::collections::BTreeSet;

use daehan_contract::os_bus::{ParallelWorkspaceId, MAX_PARALLEL_WORKSPACES};
use daehan_core::fovea_tiles::{ActionRoiHint, TileRect};
use daehan_core::json_mini::{parse_json, JsonValue};
use daehan_core::multiws_fovea_sched::{
    clamp_resync_interval_ms, FallbackReason, FoveaTileTier, MultiWsFoveaConfig,
    MultiWsFoveaScheduler, DEFAULT_ROI_RESYNC_INTERVAL_MS, HARD_MAX_GPU_SHARE_PCT,
    MAX_ADAPTIVE_STRIDE, MAX_ROI_RESYNC_INTERVAL_MS, MIN_ROI_RESYNC_INTERVAL_MS,
};
use daehan_cortex_gpu::dmabuf_import::{
    schedule_multiws_fovea, MultiWsFrameBatch, MultiWsFrameSlot,
};
use daehan_cortex_gpu::{
    CudaDriverApi, DmabufFrameDesc, DmabufImportError, DmabufZeroCopyImporter, DRM_FORMAT_XRGB8888,
};

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 768;
const TILE_SIZE: u32 = 64;
const GRID_COLS: u32 = WIDTH / TILE_SIZE; // 20
const TILES_PER_WS: usize = ((WIDTH / TILE_SIZE) * (HEIGHT / TILE_SIZE)) as usize; // 240

fn ws_id(id: u8) -> ParallelWorkspaceId {
    ParallelWorkspaceId::new(id).expect("valid ws_id 1..=8")
}

fn make_desc(fd: i32, w: u32, h: u32) -> DmabufFrameDesc {
    DmabufFrameDesc {
        fd,
        width: w,
        height: h,
        stride_bytes: w * 4,
        size_bytes: u64::from(w) * 4 * u64::from(h),
        offset_bytes: 0,
        fourcc: DRM_FORMAT_XRGB8888,
    }
}

fn build_ws_desktop_luma(ws_idx: usize, w: u32, h: u32) -> Vec<u8> {
    let mut buf = vec![0u8; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            buf[(y * w + x) as usize] = (36 + ((ws_idx as u32 * 13 + x * 3 + y * 5) % 90)) as u8;
        }
    }
    buf
}

fn paint_sparse_self_motion(buf: &mut [u8], w: u32, rect: TileRect, frame: u64, delta: u8) {
    let phase = (frame % 3) as u32;
    for y in rect.y..(rect.y + rect.h) {
        for x in rect.x..(rect.x + rect.w) {
            if ((x + phase) % 3 == 0) && (y % 2 == 0) {
                let off = (y * w + x) as usize;
                let base = buf[off];
                buf[off] = if frame % 2 == 0 {
                    base.saturating_add(delta)
                } else {
                    base.saturating_add(delta / 2)
                };
            }
        }
    }
}

fn paint_solid_rect(buf: &mut [u8], w: u32, rect: TileRect, luma: u8) {
    for y in rect.y..(rect.y + rect.h) {
        for x in rect.x..(rect.x + rect.w) {
            buf[(y * w + x) as usize] = luma;
        }
    }
}

fn paint_low_contrast_banner(buf: &mut [u8], base: &[u8], w: u32, rect: TileRect, delta: u8) {
    for y in rect.y..(rect.y + rect.h) {
        for x in rect.x..(rect.x + rect.w) {
            let off = (y * w + x) as usize;
            buf[off] = base[off].saturating_add(delta);
        }
    }
}

fn rect_tile_indices(rect: TileRect) -> Vec<usize> {
    let c0 = rect.x / TILE_SIZE;
    let r0 = rect.y / TILE_SIZE;
    let c1 = (rect.x + rect.w).div_ceil(TILE_SIZE);
    let r1 = (rect.y + rect.h).div_ceil(TILE_SIZE);
    let mut out = Vec::new();
    for r in r0..r1 {
        for c in c0..c1 {
            out.push((r * GRID_COLS + c) as usize);
        }
    }
    out
}

#[test]
fn e2_eight_concurrent_ws_streams_100pct_critical_popup_recall_and_conservation() {
    let mut importer = DmabufZeroCopyImporter::with_api(CudaDriverApi::unavailable());
    let mut sched = MultiWsFoveaScheduler::new(MultiWsFoveaConfig::default());

    let bases: Vec<Vec<u8>> = (0..MAX_PARALLEL_WORKSPACES)
        .map(|w| build_ws_desktop_luma(w, WIDTH, HEIGHT))
        .collect();
    let mut frames: Vec<Vec<u8>> = bases.clone();

    let fovea_roi = TileRect::new(64, 64, 192, 128);
    let typing_roi = TileRect::new(384, 128, 384, 256);

    // Three critical popups: (1) outside ROI on WS1, (2) INSIDE active self-ROI on WS3, (3) on idle WS8
    let popups: [(usize, TileRect, u64, u64); 3] = [
        (0, TileRect::new(960, 512, 128, 128), 20, 40),
        (2, TileRect::new(448, 192, 128, 64), 60, 80),
        (7, TileRect::new(512, 320, 128, 128), 110, 130),
    ];
    let mut caught: [BTreeSet<usize>; 3] = [BTreeSet::new(), BTreeSet::new(), BTreeSet::new()];
    let mut ws8_max_stride_before_alert = 1u8;
    let mut ws8_stride_on_alert = 8u8;

    for f in 0u64..180 {
        let now_ms = (f * 1000) / 60;
        let mut hints_per_ws: Vec<Vec<ActionRoiHint>> = vec![Vec::new(); MAX_PARALLEL_WORKSPACES];

        for ws in 0..MAX_PARALLEL_WORKSPACES {
            frames[ws].copy_from_slice(&bases[ws]);
            if f > 0 && ws == 0 && f % 6 == 0 {
                paint_sparse_self_motion(&mut frames[ws], WIDTH, fovea_roi, f, 36);
            }
            if f > 0 && (1..=4).contains(&ws) {
                paint_sparse_self_motion(&mut frames[ws], WIDTH, typing_roi, f, 30);
                hints_per_ws[ws].push(ActionRoiHint {
                    rect: typing_roi,
                    expected_self_change: true,
                    ttl_frames: 2,
                });
            }
        }
        for &(p_ws, p_rect, start_f, end_f) in &popups {
            if f >= start_f && f <= end_f {
                paint_solid_rect(&mut frames[p_ws], WIDTH, p_rect, 245);
            }
        }

        let mut batch = MultiWsFrameBatch::new(now_ms);
        for ws in 0..MAX_PARALLEL_WORKSPACES {
            batch
                .push_slot(MultiWsFrameSlot {
                    ws_id: ws_id((ws + 1) as u8),
                    desc: make_desc(20 + ws as i32, WIDTH, HEIGHT),
                    luma: &frames[ws],
                    fovea_roi: (ws == 0).then_some(fovea_roi),
                    expected_actions: &hints_per_ws[ws],
                    focus_prior: if ws == 0 { 1.5 } else if ws >= 5 { 0.7 } else { 1.0 },
                    modal_alert_hint: false,
                })
                .expect("push ws slot");
        }

        let res = schedule_multiws_fovea(&mut importer, &mut sched, &batch);
        assert!(res.all_slots_valid(), "all 8 DMA-BUF descriptors valid");
        assert_eq!(res.imported_slots.len(), MAX_PARALLEL_WORKSPACES);
        assert!(res.schedule.conservation_ok, "tile conservation violated at frame {f}");
        assert_eq!(res.schedule.total_tiles_evaluated, MAX_PARALLEL_WORKSPACES * TILES_PER_WS);
        assert!(
            res.schedule.gpu_share_pct <= HARD_MAX_GPU_SHARE_PCT + 1e-9,
            "GPU share {:.4}% exceeded 5.0% at frame {f}",
            res.schedule.gpu_share_pct
        );

        if f > 0 && f < 110 {
            ws8_max_stride_before_alert = ws8_max_stride_before_alert.max(res.schedule.ws_strides[7]);
        }
        if f == 110 {
            ws8_stride_on_alert = res.schedule.ws_strides[7];
        }

        for tile in &res.schedule.packed_tiles {
            for (pi, &(p_ws, p_rect, start_f, end_f)) in popups.iter().enumerate() {
                if f >= start_f
                    && f <= end_f
                    && tile.ws_id.get() as usize == p_ws + 1
                    && rect_tile_indices(p_rect).contains(&tile.tile_index)
                {
                    caught[pi].insert(tile.tile_index);
                }
            }
        }
    }

    // 100.0% critical popup tile recall across all 3 popups (outside ROI, inside self-ROI, idle WS8)
    for (pi, &(_, p_rect, _, _)) in popups.iter().enumerate() {
        let expected = rect_tile_indices(p_rect);
        for idx in &expected {
            assert!(
                caught[pi].contains(idx),
                "popup {pi} missed tile {idx} (caught={:?}, expected={expected:?})",
                caught[pi]
            );
        }
    }
    assert_eq!(ws8_max_stride_before_alert, MAX_ADAPTIVE_STRIDE, "idle WS8 must ramp stride to 8");
    assert_eq!(ws8_stride_on_alert, 1, "idle WS8 must snap stride to 1 on critical alert");

    // Verify deterministic JSON telemetry for /v1/os/vision/fovea
    let parsed = parse_json(&sched.to_json()).expect("valid JSON");
    assert_eq!(parsed.get("max_workspaces").and_then(JsonValue::as_u64), Some(8));
    assert_eq!(parsed.get("active_workspaces").and_then(JsonValue::as_u64), Some(8));
    assert_eq!(parsed.get("resync_interval_ms").and_then(JsonValue::as_u64), Some(1500));
    assert_eq!(parsed.get("conservation_violations").and_then(JsonValue::as_u64), Some(0));
    assert_eq!(parsed.get("model_unloaded"), Some(&JsonValue::Bool(false)));
    assert!(parsed.get("gpu_share_pct").and_then(JsonValue::as_f64).unwrap() <= 5.0);
}

#[test]
fn e2_all_8ws_high_motion_scroll_enforces_5pct_gpu_cap_and_100pct_alert_recall() {
    let mut importer = DmabufZeroCopyImporter::with_api(CudaDriverApi::unavailable());
    let mut sched = MultiWsFoveaScheduler::new(MultiWsFoveaConfig::default());

    let bases: Vec<Vec<u8>> = (0..MAX_PARALLEL_WORKSPACES)
        .map(|w| build_ws_desktop_luma(w, WIDTH, HEIGHT))
        .collect();
    let mut frames = bases.clone();
    let scroll_roi = TileRect::new(512, 64, 512, 448); // 8x7 = 56 tiles per WS!

    // Critical alerts during all-8-WS storm: inside hinted scroll WS2, inside hinted WS5, on unhinted video WS7 & WS8
    let alerts: [(usize, TileRect, u64, u64); 4] = [
        (1, TileRect::new(576, 128, 128, 64), 18, 36),
        (4, TileRect::new(640, 256, 128, 64), 58, 78),
        (6, TileRect::new(128, 512, 128, 64), 96, 116),
        (7, TileRect::new(192, 576, 128, 64), 136, 156),
    ];
    let mut caught: [BTreeSet<usize>; 4] = Default::default();
    let mut max_gpu_pct = 0.0f64;

    for f in 0u64..180 {
        let now_ms = (f * 1000) / 60;
        let mut hints_per_ws: Vec<Vec<ActionRoiHint>> = vec![Vec::new(); MAX_PARALLEL_WORKSPACES];

        for ws in 0..MAX_PARALLEL_WORKSPACES {
            frames[ws].copy_from_slice(&bases[ws]);
            if f > 0 {
                // Continuous heavy scroll across ALL 8 workspaces every frame!
                let delta = 28 + ((f * 5 + ws as u64 * 3) % 10) as u8;
                paint_sparse_self_motion(&mut frames[ws], WIDTH, scroll_roi, f + ws as u64, delta);
                // WS1..WS6 hinted agent scroll; WS7..WS8 unhinted continuous external video!
                if ws < 6 {
                    hints_per_ws[ws].push(ActionRoiHint {
                        rect: scroll_roi,
                        expected_self_change: true,
                        ttl_frames: 2,
                    });
                }
            }
        }
        for &(a_ws, a_rect, start_f, end_f) in &alerts {
            if f >= start_f && f <= end_f {
                paint_solid_rect(&mut frames[a_ws], WIDTH, a_rect, 250);
            }
        }

        let mut batch = MultiWsFrameBatch::new(now_ms);
        for ws in 0..MAX_PARALLEL_WORKSPACES {
            batch
                .push_slot(MultiWsFrameSlot {
                    ws_id: ws_id((ws + 1) as u8),
                    desc: make_desc(40 + ws as i32, WIDTH, HEIGHT),
                    luma: &frames[ws],
                    fovea_roi: None,
                    expected_actions: &hints_per_ws[ws],
                    focus_prior: if ws == 0 { 1.5 } else { 1.0 },
                    modal_alert_hint: false,
                })
                .expect("push slot");
        }

        let res = importer.schedule_multiws_fovea(&mut sched, &batch);
        assert!(res.all_slots_valid());
        assert!(res.schedule.conservation_ok, "conservation failed at frame {f}");
        max_gpu_pct = max_gpu_pct.max(res.schedule.gpu_share_pct);
        assert!(
            res.schedule.gpu_share_pct <= HARD_MAX_GPU_SHARE_PCT + 1e-9,
            "all-8-WS high-motion scroll breached 5.0% GPU cap: {:.4}% at frame {f}",
            res.schedule.gpu_share_pct
        );

        for tile in &res.schedule.packed_tiles {
            for (ai, &(a_ws, a_rect, start_f, end_f)) in alerts.iter().enumerate() {
                if f >= start_f
                    && f <= end_f
                    && tile.ws_id.get() as usize == a_ws + 1
                    && rect_tile_indices(a_rect).contains(&tile.tile_index)
                {
                    caught[ai].insert(tile.tile_index);
                }
            }
        }
    }

    assert!(max_gpu_pct <= HARD_MAX_GPU_SHARE_PCT + 1e-9);
    for (ai, &(_, a_rect, _, _)) in alerts.iter().enumerate() {
        for idx in rect_tile_indices(a_rect) {
            assert!(
                caught[ai].contains(&idx),
                "high-motion stress missed critical alert {ai} tile {idx}"
            );
        }
    }
}

#[test]
fn e2_low_contrast_alert_inside_active_roi_recovers_via_1500ms_ref_luma_resync() {
    // Verify mandatory v5-auditor 1000..=2000 ms clamp & 1500 ms default
    assert_eq!(MultiWsFoveaConfig::default().resync_interval_ms, DEFAULT_ROI_RESYNC_INTERVAL_MS);
    assert_eq!(clamp_resync_interval_ms(200), MIN_ROI_RESYNC_INTERVAL_MS);
    assert_eq!(clamp_resync_interval_ms(9_000), MAX_ROI_RESYNC_INTERVAL_MS);

    let mut importer = DmabufZeroCopyImporter::with_api(CudaDriverApi::unavailable());
    let mut sched = MultiWsFoveaScheduler::new(MultiWsFoveaConfig::default());

    let base = build_ws_desktop_luma(1, WIDTH, HEIGHT);
    let mut cur = base.clone();
    let active_roi = TileRect::new(320, 128, 384, 256);
    // Low-contrast alert INSIDE active ROI: delta=28 (< ALERT_MEAN_DIFF_MIN=45 & < ALERT_PIXEL_DIFF_FLOOR=72!)
    let low_contrast_alert = TileRect::new(448, 192, 128, 64);
    let alert_indices = rect_tile_indices(low_contrast_alert);
    assert_eq!(alert_indices.len(), 2);

    let hint = [ActionRoiHint {
        rect: active_roi,
        expected_self_change: true,
        ttl_frames: 3,
    }];

    let mut absorbed_before_resync = false;
    let mut emitted_before_1500ms = false;
    let mut resync_recovered = BTreeSet::new();
    let mut resync_trigger_ms: Option<u64> = None;

    // Run 110 frames (~1833 ms @ 60 FPS) with ActionRoiHint continuously refreshed every frame!
    for f in 0u64..110 {
        let now_ms = (f * 1000) / 60;
        if f >= 3 {
            paint_low_contrast_banner(&mut cur, &base, WIDTH, low_contrast_alert, 28);
        }

        let mut batch = MultiWsFrameBatch::new(now_ms);
        batch
            .push_slot(MultiWsFrameSlot {
                ws_id: ws_id(2),
                desc: make_desc(71, WIDTH, HEIGHT),
                luma: &cur,
                fovea_roi: None,
                expected_actions: &hint,
                focus_prior: 1.0,
                modal_alert_hint: false,
            })
            .unwrap();

        let res = schedule_multiws_fovea(&mut importer, &mut sched, &batch);
        assert!(res.schedule.conservation_ok);
        assert!(res.schedule.gpu_share_pct <= HARD_MAX_GPU_SHARE_PCT + 1e-9);

        if now_ms < DEFAULT_ROI_RESYNC_INTERVAL_MS {
            if res.schedule.efference_skipped_tiles > 0 {
                absorbed_before_resync = true;
            }
            if res.schedule.packed_tiles.iter().any(|t| alert_indices.contains(&t.tile_index)) {
                emitted_before_1500ms = true;
            }
        } else {
            if res.schedule.roi_resync_triggered && resync_trigger_ms.is_none() {
                resync_trigger_ms = Some(now_ms);
            }
            for t in &res.schedule.packed_tiles {
                if alert_indices.contains(&t.tile_index) && t.tier == FoveaTileTier::RoiResyncVerify {
                    resync_recovered.insert(t.tile_index);
                }
            }
        }
    }

    assert!(absorbed_before_resync, "low-contrast ROI alert initially absorbed by efference-copy");
    assert!(!emitted_before_1500ms, "must NOT ghost-storm before 1500 ms resync interval");
    assert!(
        resync_trigger_ms.is_some_and(|ms| (1500..=1600).contains(&ms)),
        "expected slow ref_luma resync near 1500 ms, got {resync_trigger_ms:?}"
    );
    for idx in &alert_indices {
        assert!(
            resync_recovered.contains(idx),
            "low-contrast alert tile {idx} was permanently absorbed instead of recovered at 1500 ms!"
        );
    }
    let telem = sched.workspace_telemetry()[1];
    assert!(telem.roi_resync_events >= 1);
    assert!(telem.roi_resync_tiles_recovered >= alert_indices.len() as u64);

    // Once encoded, steady subsequent ticks emit 0 redundant tiles!
    let mut batch_quiet = MultiWsFrameBatch::new(1900);
    batch_quiet
        .push_slot(MultiWsFrameSlot {
            ws_id: ws_id(2),
            desc: make_desc(71, WIDTH, HEIGHT),
            luma: &cur,
            fovea_roi: None,
            expected_actions: &hint,
            focus_prior: 1.0,
            modal_alert_hint: false,
        })
        .unwrap();
    let after = schedule_multiws_fovea(&mut importer, &mut sched, &batch_quiet);
    assert!(after.schedule.packed_tiles.is_empty(), "encoded baseline must remain quiet");
}

#[test]
fn e2_game_mode_and_fullscreen_ws0_quiesce_zero_vit_zero_unload() {
    let mut importer = DmabufZeroCopyImporter::with_api(CudaDriverApi::unavailable());
    let mut sched = MultiWsFoveaScheduler::new(MultiWsFoveaConfig::default());
    let base = build_ws_desktop_luma(0, 256, 128);
    let mut alert_frame = base.clone();
    paint_solid_rect(&mut alert_frame, 256, TileRect::new(0, 0, 128, 64), 250);

    // Warm up active baseline & observe normal non-zero GPU share
    for f in 0..4u64 {
        let mut batch = MultiWsFrameBatch::new(f * 17);
        batch
            .push_slot(MultiWsFrameSlot {
                ws_id: ws_id(1),
                desc: make_desc(80, 256, 128),
                luma: if f == 0 { &base } else { &alert_frame },
                fovea_roi: None,
                expected_actions: &[],
                focus_prior: 1.0,
                modal_alert_hint: false,
            })
            .unwrap();
        let res = schedule_multiws_fovea(&mut importer, &mut sched, &batch);
        assert!(!res.schedule.quiesced && !res.schedule.model_unloaded);
    }
    let active_ws_before = sched.workspace_telemetry()[0].active;
    assert!(active_ws_before);

    // 1) Game Mode active -> 0 ViT tiles, 0.0% GPU share, 0 CUDA imports, 0 silent model unload
    sched.set_game_mode_active(true);
    let imports_before = importer.telemetry().imports_attempted;
    let mut batch_gm = MultiWsFrameBatch::new(200);
    batch_gm
        .push_slot(MultiWsFrameSlot {
            ws_id: ws_id(1),
            desc: make_desc(80, 256, 128),
            luma: &alert_frame,
            fovea_roi: None,
            expected_actions: &[],
            focus_prior: 1.5,
            modal_alert_hint: true,
        })
        .unwrap();
    let gm_res = schedule_multiws_fovea(&mut importer, &mut sched, &batch_gm);
    assert!(gm_res.schedule.quiesced && gm_res.schedule.game_mode_active);
    assert!(!gm_res.schedule.model_unloaded);
    assert!(gm_res.schedule.packed_tiles.is_empty());
    assert_eq!(gm_res.schedule.vit_tokens_emitted, 0);
    assert_eq!(gm_res.schedule.tick_gpu_ms, 0.0);
    assert_eq!(gm_res.schedule.gpu_share_pct, 0.0);
    assert!(gm_res.imported_slots.is_empty());
    assert_eq!(importer.telemetry().imports_attempted, imports_before);

    let json_gm = parse_json(&sched.to_json()).expect("valid JSON");
    assert_eq!(json_gm.get("quiesced"), Some(&JsonValue::Bool(true)));
    assert_eq!(json_gm.get("game_mode_active"), Some(&JsonValue::Bool(true)));
    assert_eq!(json_gm.get("model_unloaded"), Some(&JsonValue::Bool(false)));
    assert_eq!(json_gm.get("gpu_share_pct").and_then(JsonValue::as_f64), Some(0.0));

    // 2) Fullscreen WS0 active -> identical 0% ViT quiesce & 0 model unload
    sched.set_quiesce_state(false, true);
    let fs_res = schedule_multiws_fovea(&mut importer, &mut sched, &batch_gm);
    assert!(fs_res.schedule.quiesced && fs_res.schedule.fullscreen_ws0_active && !fs_res.schedule.model_unloaded);
    assert!(fs_res.schedule.packed_tiles.is_empty());
    assert_eq!(fs_res.schedule.gpu_share_pct, 0.0);

    // 3) Exit quiesce -> instant resumption with baseline intact (zero silent unload!)
    sched.set_quiesce_state(false, false);
    assert!(sched.workspace_telemetry()[0].active, "baseline preserved across quiesce");
    let mut new_alert = alert_frame.clone();
    paint_solid_rect(&mut new_alert, 256, TileRect::new(128, 64, 64, 64), 255);
    let mut batch_resume = MultiWsFrameBatch::new(400);
    batch_resume
        .push_slot(MultiWsFrameSlot {
            ws_id: ws_id(1),
            desc: make_desc(80, 256, 128),
            luma: &new_alert,
            fovea_roi: None,
            expected_actions: &[],
            focus_prior: 1.5,
            modal_alert_hint: false,
        })
        .unwrap();
    let resumed = schedule_multiws_fovea(&mut importer, &mut sched, &batch_resume);
    assert!(!resumed.schedule.quiesced && !resumed.schedule.model_unloaded);
    assert!(!resumed.schedule.packed_tiles.is_empty(), "resumed scheduler must catch new alert immediately");
}

#[test]
fn e2_nan_and_malformed_rect_trigger_bounded_round_robin_fallback() {
    let mut importer = DmabufZeroCopyImporter::with_api(CudaDriverApi::unavailable());
    let mut sched = MultiWsFoveaScheduler::new(MultiWsFoveaConfig::default());

    let base1 = build_ws_desktop_luma(0, 256, 128);
    let base2 = build_ws_desktop_luma(1, 256, 128);
    assert!(sched.seed_workspace_baseline(ws_id(1), 256, 128, &base1, 0));
    assert!(sched.seed_workspace_baseline(ws_id(2), 256, 128, &base2, 0));

    let mut ch1 = base1.clone();
    let mut ch2 = base2.clone();
    paint_solid_rect(&mut ch1, 256, TileRect::new(0, 0, 128, 64), 170);
    paint_solid_rect(&mut ch2, 256, TileRect::new(64, 64, 128, 64), 180);

    // 1) NaN focus_prior -> NonFiniteMetric bounded round-robin fallback, 0 NaN in JSON/urgencies
    let mut batch_nan = MultiWsFrameBatch::new(500);
    batch_nan
        .push_slot(MultiWsFrameSlot {
            ws_id: ws_id(1),
            desc: make_desc(90, 256, 128),
            luma: &ch1,
            fovea_roi: None,
            expected_actions: &[],
            focus_prior: f64::NAN,
            modal_alert_hint: false,
        })
        .unwrap();
    batch_nan
        .push_slot(MultiWsFrameSlot {
            ws_id: ws_id(2),
            desc: make_desc(91, 256, 128),
            luma: &ch2,
            fovea_roi: None,
            expected_actions: &[],
            focus_prior: f64::INFINITY,
            modal_alert_hint: false,
        })
        .unwrap();
    let r_nan = schedule_multiws_fovea(&mut importer, &mut sched, &batch_nan);
    assert!(r_nan.schedule.fallback_round_robin);
    assert_eq!(r_nan.schedule.fallback_reason, Some(FallbackReason::NonFiniteMetric));
    assert!(r_nan.schedule.gpu_share_pct <= HARD_MAX_GPU_SHARE_PCT + 1e-9);
    assert!(!r_nan.schedule.packed_tiles.is_empty());
    assert!(r_nan.schedule.packed_tiles.iter().any(|t| t.ws_id == ws_id(1)));
    assert!(r_nan.schedule.packed_tiles.iter().any(|t| t.ws_id == ws_id(2)));
    assert!(r_nan.schedule.ws_urgencies.iter().all(|u| u.is_finite()));
    let json_str = sched.to_json();
    assert!(!json_str.contains("NaN") && !json_str.contains("inf"));
    assert!(parse_json(&json_str).is_ok());

    // Verify bounded round-robin rotates across WS1 -> WS2 under tight single-tick budget
    let mut sched_rr = MultiWsFoveaScheduler::new(MultiWsFoveaConfig::default());
    assert!(sched_rr.seed_workspace_baseline(ws_id(1), 256, 128, &base1, 0));
    assert!(sched_rr.seed_workspace_baseline(ws_id(2), 256, 128, &base2, 0));
    let mut full1 = base1.clone();
    let mut full2 = base2.clone();
    paint_solid_rect(&mut full1, 256, TileRect::new(0, 0, 256, 128), 165); // all 8 tiles changed
    paint_solid_rect(&mut full2, 256, TileRect::new(0, 0, 256, 128), 175); // all 8 tiles changed
    let mut b_rr1 = MultiWsFrameBatch::new(45); // ~2.2ms budget -> affords 5..6 tiles (< 8), hits WS1
    b_rr1.push_slot(MultiWsFrameSlot { ws_id: ws_id(1), desc: make_desc(92, 256, 128), luma: &full1, fovea_roi: None, expected_actions: &[], focus_prior: f64::NAN, modal_alert_hint: false }).unwrap();
    b_rr1.push_slot(MultiWsFrameSlot { ws_id: ws_id(2), desc: make_desc(93, 256, 128), luma: &full2, fovea_roi: None, expected_actions: &[], focus_prior: f64::NAN, modal_alert_hint: false }).unwrap();
    let rr1 = schedule_multiws_fovea(&mut importer, &mut sched_rr, &b_rr1);
    assert!(rr1.schedule.fallback_round_robin && !rr1.schedule.packed_tiles.is_empty());
    assert!(rr1.schedule.packed_tiles.iter().all(|t| t.ws_id == ws_id(1)));
    let mut b_rr2 = MultiWsFrameBatch::new(90); // next tick rotates cursor to WS2!
    b_rr2.push_slot(MultiWsFrameSlot { ws_id: ws_id(1), desc: make_desc(92, 256, 128), luma: &full1, fovea_roi: None, expected_actions: &[], focus_prior: f64::NAN, modal_alert_hint: false }).unwrap();
    b_rr2.push_slot(MultiWsFrameSlot { ws_id: ws_id(2), desc: make_desc(93, 256, 128), luma: &full2, fovea_roi: None, expected_actions: &[], focus_prior: f64::NAN, modal_alert_hint: false }).unwrap();
    let rr2 = schedule_multiws_fovea(&mut importer, &mut sched_rr, &b_rr2);
    assert!(rr2.schedule.fallback_round_robin && !rr2.schedule.packed_tiles.is_empty());
    assert!(rr2.schedule.packed_tiles.iter().any(|t| t.ws_id == ws_id(2)));
    assert!(rr2.schedule.gpu_share_pct <= HARD_MAX_GPU_SHARE_PCT + 1e-9);

    // 2) Out-of-bounds malformed fovea_roi + ActionRoiHint -> MalformedRect round-robin fallback
    let mut ch1b = ch1.clone();
    paint_solid_rect(&mut ch1b, 256, TileRect::new(128, 0, 64, 64), 220);
    let bad_hint = [ActionRoiHint {
        rect: TileRect::new(9999, 9999, 128, 128),
        expected_self_change: true,
        ttl_frames: 2,
    }];
    let mut batch_rect = MultiWsFrameBatch::new(1000);
    batch_rect
        .push_slot(MultiWsFrameSlot {
            ws_id: ws_id(1),
            desc: make_desc(90, 256, 128),
            luma: &ch1b,
            fovea_roi: Some(TileRect::new(200, 0, 128, 64)), // 200+128 > 256 -> OOB!
            expected_actions: &bad_hint,
            focus_prior: 1.0,
            modal_alert_hint: false,
        })
        .unwrap();
    let r_rect = schedule_multiws_fovea(&mut importer, &mut sched, &batch_rect);
    assert!(r_rect.schedule.fallback_round_robin);
    assert_eq!(r_rect.schedule.fallback_reason, Some(FallbackReason::MalformedRect));
    assert!(r_rect.schedule.gpu_share_pct <= HARD_MAX_GPU_SHARE_PCT + 1e-9);
    assert!(!r_rect.schedule.packed_tiles.is_empty());

    // 3) Truncated luma slice -> InvalidFrameGeometry fallback, zero panic
    let mut batch_trunc = MultiWsFrameBatch::new(1500);
    batch_trunc
        .push_slot(MultiWsFrameSlot {
            ws_id: ws_id(1),
            desc: make_desc(90, 256, 128),
            luma: &[0u8; 32],
            fovea_roi: None,
            expected_actions: &[],
            focus_prior: 1.0,
            modal_alert_hint: false,
        })
        .unwrap();
    let r_trunc = schedule_multiws_fovea(&mut importer, &mut sched, &batch_trunc);
    assert!(r_trunc.schedule.fallback_round_robin);
    assert_eq!(r_trunc.schedule.fallback_reason, Some(FallbackReason::InvalidFrameGeometry));
}

#[test]
fn e2_dmabuf_multiws_batch_fail_closed_validation_and_handback_reset() {
    let mut importer = DmabufZeroCopyImporter::with_api(CudaDriverApi::unavailable());
    let mut sched = MultiWsFoveaScheduler::new(MultiWsFoveaConfig::default());

    // 1) Batch rejects invalid fd on WS3 fail-closed while healthy 7 WS still proceed cleanly
    let luma = build_ws_desktop_luma(0, 256, 128);
    let mut batch = MultiWsFrameBatch::new(100);
    for ws in 1..=8u8 {
        batch
            .push_slot(MultiWsFrameSlot {
                ws_id: ws_id(ws),
                desc: make_desc(if ws == 3 { -5 } else { 100 + ws as i32 }, 256, 128),
                luma: &luma,
                fovea_roi: None,
                expected_actions: &[],
                focus_prior: 1.0,
                modal_alert_hint: false,
            })
            .unwrap();
    }
    assert_eq!(batch.len(), 8);
    // Pushing a 9th slot fails closed
    assert!(batch
        .push_slot(MultiWsFrameSlot {
            ws_id: ws_id(1),
            desc: make_desc(199, 256, 128),
            luma: &luma,
            fovea_roi: None,
            expected_actions: &[],
            focus_prior: 1.0,
            modal_alert_hint: false,
        })
        .is_err());

    let out = schedule_multiws_fovea(&mut importer, &mut sched, &batch);
    assert_eq!(out.imported_slots.len(), 7);
    assert_eq!(out.cpu_fallback_slot_count(), 7);
    assert_eq!(out.rejected_slots.len(), 1);
    assert_eq!(out.rejected_slots[0], (ws_id(3), DmabufImportError::InvalidFd { fd: -5 }));

    // 2) SeatOwner Handback (`reset_efference_baseline`) immediately surfaces edits absorbed in ROI
    let mut edited = luma.clone();
    let roi = TileRect::new(0, 0, 128, 64);
    paint_low_contrast_banner(&mut edited, &luma, 256, TileRect::new(0, 0, 64, 64), 26);
    let hint = [ActionRoiHint {
        rect: roi,
        expected_self_change: true,
        ttl_frames: 5,
    }];
    let mut b_abs = MultiWsFrameBatch::new(200);
    b_abs
        .push_slot(MultiWsFrameSlot {
            ws_id: ws_id(1),
            desc: make_desc(101, 256, 128),
            luma: &edited,
            fovea_roi: None,
            expected_actions: &hint,
            focus_prior: 1.0,
            modal_alert_hint: false,
        })
        .unwrap();
    let r_abs = schedule_multiws_fovea(&mut importer, &mut sched, &b_abs);
    assert_eq!(r_abs.schedule.efference_skipped_tiles, 1);
    assert!(r_abs.schedule.packed_tiles.is_empty());

    // Simulate 1-click Handback -> reset efference baseline -> immediate detection on next tick!
    sched.reset_efference_baseline(ws_id(1));
    let mut b_hb = MultiWsFrameBatch::new(300);
    b_hb.push_slot(MultiWsFrameSlot {
        ws_id: ws_id(1),
        desc: make_desc(101, 256, 128),
        luma: &edited,
        fovea_roi: None,
        expected_actions: &[],
        focus_prior: 1.0,
        modal_alert_hint: false,
    })
    .unwrap();
    let r_hb = schedule_multiws_fovea(&mut importer, &mut sched, &b_hb);
    assert!(
        r_hb.schedule.packed_tiles.iter().any(|t| t.tile_index == 0),
        "handback baseline reset must immediately re-expose previously absorbed ROI edit"
    );
}
