// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Wave 9 Track W9-A (`w2-bottleneck-a-nvme`) Unmocked Closed-Loop `E2-Spine` Verification:
//! 1. Offline `2 MiB` Ochiai Co-Activation Extent Repack (`pack_dhslab02_file`):
//!    - `DHPAK001` `64 B` `CoActivationExtentHeader` validation + CRC32C + `.dhpak` manifest round-trip
//!    - `Q24.40` `0-ULP` payload parity before/after repack across all `(layer, expert_id)`
//!    - Positive `sequential_hit_gain_pct` on non-contiguous co-activation cliques
//!    - Atomic `.tmp` write + rename (zero stray temp files; zero in-place source mutation)
//! 2. `l -> l+3..4` Online Markov/Co-Activation Lookahead (`RouterLookaheadPredictor`):
//!    - High hit rate (`>= 85%`) on structured multi-motif sequences wired into live `Tier3NvmePrefetcher`
//!    - Safe Baseline Fallback on flat / high-entropy uniform sequences & `NaN`/`Inf` router weights
//! 3. `HeterogeneousInferenceEngine` Surgical Hooks:
//!    - Default `None` zero-cost resident path (`is_tier3_zero_cost_resident_path() == true`)
//!    - `game_mode_active = true` immediately pauses speculative Tier-3 NVMe prefetch (`+0` prefetches)
//!      while preserving exact `0`-regression logits and tokens, and resumes cleanly on `false`.
//! 4. Fail-Closed Tamper & Unaligned Guard:
//!    - `0 B` mutation on source file when CRC-tampered, `2 MiB`-unaligned, or invalid align requested.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

use daehan_contract::tier3_pack::{
    validate_2mib_extent_span, CoActivationExtentHeader, Tier3PackError, DAEHAN_PACK_MAGIC,
    PACK_EXTENT_ALIGN_BYTES, PACK_EXTENT_HEADER_SIZE,
};
use daehan_contract::{crc32c, sha256};
use daehan_core::router_lookahead::{LookaheadConfig, RouterLookaheadPredictor};
use daehan_slab::pack_slab::{
    build_tier3_extents_from_dhslab02, pack_dhslab02_file, read_verified_pack_manifest,
    PackSlabConfig,
};
use daehan_slab::{
    accumulate_q24_40_le_f32_bytes, convert_safetensors_to_daehan, emit_deterministic_4l_fixture,
    serialize_dhslab02, ColdExpertBuildEntry, LayerSuperSlabBuildEntry, LoadedSuperSlabGeneration,
    Tier3NvmePrefetcher, Tier3PrefetchConfig, Tier3SlabExtent, TIER3_TEST_EXTENT_ALIGN_BYTES,
};
use daehand::{HeterogeneousInferenceEngine, PromptTurnOptions};

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .join("target")
            .join("test_tmp")
            .join(format!("w9a_e2_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn build_synthetic_4l_16e_dhslab02(path: &Path) {
    let num_layers = 4usize;
    let epl = 16u32;
    let mut layer_payloads: Vec<Vec<Vec<u8>>> = Vec::with_capacity(num_layers);
    for l in 0..num_layers {
        let mut exps = Vec::with_capacity(epl as usize);
        for e in 0..epl {
            let mut buf = vec![0u8; 512];
            for i in 0..128 {
                let v = ((l as f32) + 1.0) * (((e as f32) * 0.125) + ((i % 19) as f32 - 9.0) * 0.03125);
                buf[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            exps.push(buf);
        }
        layer_payloads.push(exps);
    }

    let cold_entries: Vec<Vec<ColdExpertBuildEntry<'_>>> = layer_payloads
        .iter()
        .map(|exps| {
            exps.iter()
                .enumerate()
                .map(|(e, raw)| ColdExpertBuildEntry::vq165(e as u32, 16, 32, raw.as_slice()))
                .collect()
        })
        .collect();
    let layers: Vec<LayerSuperSlabBuildEntry<'_>> = (0..num_layers)
        .map(|l| LayerSuperSlabBuildEntry::new(l < 3, cold_entries[l].as_slice()))
        .collect();
    let arena = serialize_dhslab02(&layers, epl, 64, 0.35, 0).expect("serialize DHSLAB02");
    fs::write(path, arena.as_slice()).expect("write DHSLAB02");
}

#[test]
fn e2_ochiai_2mib_repack_q24_40_0ulp_parity_and_sequential_gain() {
    let tmp = TempDirGuard::new("ochiai_repack");
    let src_path = tmp.path().join("model_raw.daehan-slab");
    let dst_path = tmp.path().join("model_packed.daehan-slab");
    build_synthetic_4l_16e_dhslab02(&src_path);

    let src_sha_before = sha256(&fs::read(&src_path).expect("read src"));
    let src_gen = LoadedSuperSlabGeneration::from_file(&src_path).expect("load src DHSLAB02");

    // 4 disjoint non-contiguous 4-expert co-activation cliques (raw IDs span different extents).
    let cliques = [
        vec![0u32, 5, 10, 15],
        vec![1u32, 6, 11, 14],
        vec![2u32, 7, 8, 13],
        vec![3u32, 4, 9, 12],
    ];
    let mut trace_l = Vec::new();
    for _ in 0..8 {
        for c in &cliques {
            trace_l.push(c.clone());
        }
    }
    let traces = vec![trace_l.clone(), trace_l.clone(), trace_l.clone(), trace_l];
    let cfg = PackSlabConfig {
        experts_per_extent: 4,
        ..PackSlabConfig::default()
    };

    let out = pack_dhslab02_file(&src_path, &dst_path, &traces, &cfg).expect("ochiai pack");

    // Source file must remain 100% unmodified when packing to a separate destination.
    assert_eq!(sha256(&fs::read(&src_path).expect("re-read src")), src_sha_before);
    assert_eq!(core::mem::size_of::<CoActivationExtentHeader>(), PACK_EXTENT_HEADER_SIZE);
    assert_eq!(out.header.magic, DAEHAN_PACK_MAGIC);
    assert_eq!(out.header.extent_align_bytes, PACK_EXTENT_ALIGN_BYTES);
    assert!(out.header.verify_crc32c());
    assert!(out.header.validate().is_ok());
    assert!(out.summary.q24_40_parity_verified);
    assert!(
        out.summary.mean_ochiai_similarity > 0.85,
        "expected strong Ochiai cohesion > 0.85, got {:.4}",
        out.summary.mean_ochiai_similarity
    );
    assert!(
        out.summary.sequential_hit_gain_pct > 50.0,
        "expected large sequential hit gain > 50%, got {:.2}% (base={:.3}, packed={:.3})",
        out.summary.sequential_hit_gain_pct,
        out.summary.baseline_contiguous_ratio,
        out.summary.packed_contiguous_ratio
    );

    // Sidecar .dhpak manifest verifies cleanly.
    let mpath = out.manifest_path.as_ref().expect("sidecar manifest path");
    let (mhdr, mentries) = read_verified_pack_manifest(mpath).expect("verify manifest");
    assert_eq!(mhdr, out.header);
    assert_eq!(mentries.len(), out.summary.extent_count as usize);

    // Reload packed DHSLAB02 via real mmap path & verify 0-ULP Q24.40 parity for EVERY (l, e).
    let dst_gen = LoadedSuperSlabGeneration::from_file(&dst_path).expect("load packed DHSLAB02");
    assert_eq!(dst_gen.layers().len(), 4);
    for l in 0..4usize {
        let ld = dst_gen.layers()[l];
        assert_eq!(ld.layer_offset % PACK_EXTENT_ALIGN_BYTES, 0);
        validate_2mib_extent_span(ld.layer_offset, ld.layer_span_bytes, dst_gen.arena_len() as u64)
            .expect("2 MiB extent span valid");
        for e in 0..16u32 {
            let (s_sub, s_raw) = src_gen.layer_expert_slice(l, e).expect("src expert");
            let (d_sub, d_raw) = dst_gen.layer_expert_slice(l, e).expect("dst expert");
            assert_eq!(s_sub.sub_crc32c, d_sub.sub_crc32c);
            assert_eq!(s_raw, d_raw, "byte mismatch at layer={l} expert={e}");
            for scale in [1.0f32, 0.375f32, -0.625f32] {
                assert_eq!(
                    accumulate_q24_40_le_f32_bytes(s_raw, scale),
                    accumulate_q24_40_le_f32_bytes(d_raw, scale),
                    "0-ULP Q24.40 parity violated at layer={l} expert={e} scale={scale}"
                );
            }
        }
    }

    // Bridge packed 2 MiB DHSLAB02 directly into Tier3NvmePrefetcher and verify async Q24.40 parity.
    let extents = build_tier3_extents_from_dhslab02(&dst_path).expect("build extents");
    let mut pf = Tier3NvmePrefetcher::open(&dst_path, Tier3PrefetchConfig::default()).expect("open 2MiB pf");
    pf.validate_pack_header(&out.header).expect("validate pack header");
    pf.register_extents(&extents).expect("register packed extents");
    assert_eq!(pf.prefetch_ahead(0, &[0]), 3);
    assert!(pf.wait_idle(Duration::from_secs(3)));
    for l in 1..=3u16 {
        let cached = pf.fetch_extent(l, 0).expect("prefetched hit");
        let direct = pf.read_direct_uncached(extents[l as usize]).expect("direct read");
        assert_eq!(
            accumulate_q24_40_le_f32_bytes(&cached, 0.5),
            accumulate_q24_40_le_f32_bytes(&direct, 0.5)
        );
    }

    // Verify zero stray .tmp files left behind in directory.
    let leftover_tmps: Vec<_> = fs::read_dir(tmp.path())
        .expect("read_dir")
        .flatten()
        .filter(|de| de.file_name().to_string_lossy().contains(".tmp."))
        .collect();
    assert!(leftover_tmps.is_empty(), "leftover tmp files: {leftover_tmps:?}");
}

#[test]
fn e2_router_lookahead_l3_l4_structured_hit_rate_and_flat_entropy_safe_fallback() {
    let tmp = TempDirGuard::new("lookahead");
    let slab_path = tmp.path().join("tier3_12l.slab");
    let num_layers = 12usize;
    let num_experts = 32usize;
    let stride = TIER3_TEST_EXTENT_ALIGN_BYTES as usize;
    {
        let mut f = File::create(&slab_path).expect("create slab");
        let mut blk = vec![0u8; stride];
        for l in 0..num_layers {
            for i in 0..(stride / 4) {
                let v = ((l as f32) + 0.5) * ((i % 13) as f32 - 6.0) * 0.0625;
                blk[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            f.write_all(&blk).expect("write layer block");
        }
        f.sync_data().expect("sync");
    }

    let mut pf = Tier3NvmePrefetcher::open_with_align(
        &slab_path,
        Tier3PrefetchConfig {
            lookahead_layers: 4,
            max_cached_extents: 32,
            read_only: true,
        },
        TIER3_TEST_EXTENT_ALIGN_BYTES,
    )
    .expect("open pf");
    let raw_file = fs::read(&slab_path).expect("read");
    for l in 0..num_layers {
        let off = (l as u64) * TIER3_TEST_EXTENT_ALIGN_BYTES;
        let digest = crc32c(&raw_file[off as usize..off as usize + stride]);
        pf.register_extent(Tier3SlabExtent {
            layer_idx: l as u16,
            expert_id: 0,
            offset_bytes: off,
            byte_len: stride,
            expected_crc32c: Some(digest),
        })
        .expect("reg extent");
    }

    // 1. Structured multi-path sequence -> strong l -> l+3..4 hit rate & async Tier-3 prefetches.
    let mut pred = RouterLookaheadPredictor::new(num_layers, num_experts, LookaheadConfig::default())
        .expect("predictor");
    let mut total_submitted = 0usize;
    for tok in 0..20usize {
        let motif = tok % 4;
        for l in 0..num_layers {
            let base = ((motif * 4 + l * 4) % num_experts) as u32;
            let active = [
                (base, 0.25),
                ((base + 1) % num_experts as u32, 0.25),
                ((base + 2) % num_experts as u32, 0.25),
                ((base + 3) % num_experts as u32, 0.25),
            ];
            let (dec, sub) = pf.prefetch_with_lookahead(l, &active, &mut pred);
            total_submitted += sub;
            if tok >= 5 && l + 3 < num_layers {
                assert!(!dec.fallback_triggered, "structured routing must not trigger fallback");
                assert!(dec.horizon == 3 || dec.horizon == 4);
                assert!(dec.predicted_count > 0);
            }
        }
    }
    assert!(pf.wait_idle(Duration::from_secs(2)));
    let structured_tel = pred.telemetry();
    assert!(
        structured_tel.hit_rate() >= 0.85,
        "expected structured l->l+3..4 hit rate >= 85%, got {:.3}",
        structured_tel.hit_rate()
    );
    assert!(structured_tel.predictions_issued > 40);
    assert!(total_submitted > 0);
    assert!(pf.telemetry().bytes_prefetched > 0);

    // 2. Flat / high-entropy uniform routing -> Safe Baseline Fallback engages cleanly (0 speculation).
    let mut flat_pred = RouterLookaheadPredictor::new(num_layers, num_experts, LookaheadConfig::default())
        .expect("flat predictor");
    let mut rng: u64 = 0xD1B5_4A32_D192_ED03;
    let mut late_preds = 0usize;
    for tok in 0..48usize {
        for l in 0..num_layers {
            let mut ids = [0u32; 4];
            let mut n = 0usize;
            while n < 4 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let e = (rng % num_experts as u64) as u32;
                if !ids[..n].contains(&e) {
                    ids[n] = e;
                    n += 1;
                }
            }
            let active = [(ids[0], 0.25), (ids[1], 0.25), (ids[2], 0.25), (ids[3], 0.25)];
            let (dec, _) = pf.prefetch_with_lookahead(l, &active, &mut flat_pred);
            if tok >= 32 {
                late_preds += dec.predicted_count;
            }
        }
    }
    let flat_tel = flat_pred.telemetry();
    assert!(flat_tel.fallback_active, "flat/high-entropy trace must trip Safe Baseline Fallback");
    assert_eq!(late_preds, 0, "fallback must drop speculative prefetches to 0");

    // 3. NaN / Inf router weights -> immediate Safe Baseline Fallback (0 speculative prefetches).
    let (nan_dec, nan_sub) = pf.prefetch_with_lookahead(0, &[(0, f32::NAN), (1, 0.5)], &mut pred);
    assert!(nan_dec.fallback_triggered);
    assert_eq!(nan_dec.predicted_count, 0);
    assert_eq!(nan_sub, 0);
    assert!(pred.telemetry().predictions_suppressed_nan_fallback >= 1);
}

#[test]
fn e2_inference_engine_zero_cost_resident_and_game_mode_prefetch_pause() {
    let tmp = TempDirGuard::new("engine_gamemode");
    let fix_dir = tmp.path().join("fixture_4l");
    let model_dir = tmp.path().join("model_4l");
    fs::create_dir_all(&model_dir).expect("mkdir model");
    let _ = emit_deterministic_4l_fixture(&fix_dir).expect("emit 4L");
    let _ = convert_safetensors_to_daehan(&fix_dir, &model_dir, 0.5).expect("convert 4L");

    // 1. Default resident engine exposes `None` zero-cost path.
    let mut eng_base = HeterogeneousInferenceEngine::load(&model_dir, true, 128).expect("load base");
    eng_base.set_speculative_decoding_enabled(false);
    assert!(eng_base.is_tier3_zero_cost_resident_path());
    assert!(eng_base.tier3_prefetcher().is_none());
    assert!(!eng_base.is_game_mode_active());
    let rep_base = eng_base
        .run_prompt_turn_with_options(
            Some("System"),
            "Tier3 Game Mode Check",
            None,
            3,
            0.0,
            false,
            &PromptTurnOptions::default(),
            None,
        )
        .expect("base turn");

    // 2. Attach Tier3NvmePrefetcher + RouterLookaheadPredictor on second engine.
    let hook_slab = tmp.path().join("hook_4l.slab");
    let stride = TIER3_TEST_EXTENT_ALIGN_BYTES as usize;
    fs::write(&hook_slab, vec![0x3Cu8; stride * 4]).expect("write hook slab");
    let mut pf = Tier3NvmePrefetcher::open_with_align(
        &hook_slab,
        Tier3PrefetchConfig::default(),
        TIER3_TEST_EXTENT_ALIGN_BYTES,
    )
    .expect("open pf");
    for l in 0..4u16 {
        pf.register_extent(Tier3SlabExtent {
            layer_idx: l,
            expert_id: 0,
            offset_bytes: (l as u64) * TIER3_TEST_EXTENT_ALIGN_BYTES,
            byte_len: stride,
            expected_crc32c: None,
        })
        .expect("reg");
    }
    pf.attach_lookahead_predictor(
        RouterLookaheadPredictor::new(4, 8, LookaheadConfig::default()).expect("lookahead"),
    );

    let mut eng = HeterogeneousInferenceEngine::load(&model_dir, true, 128).expect("load hooked");
    eng.set_speculative_decoding_enabled(false);
    eng.set_tier3_prefetcher(Some(pf));
    assert!(!eng.is_tier3_zero_cost_resident_path());

    // Active Game Mode BEFORE turn -> 0 speculative NVMe prefetches submitted!
    eng.set_game_mode_active(true);
    assert!(eng.is_game_mode_active());
    assert!(eng.tier3_prefetcher().unwrap().is_game_mode_active());

    let b60 = daehan_core::UserIdleBudget::clamped(60.0, 60);
    let p60 = daehan_core::compute_coupled_idle_tier_plan(b60, eng.coupled_tier_input(false));
    let rep_gm_plan = eng.apply_coupled_tier_plan(&p60).expect("apply coupled");
    assert!(rep_gm_plan.ssd_tier3_attached);
    assert!(!rep_gm_plan.ssd_tier3_active, "Game Mode must report ssd_tier3_active=false");

    let rep_gm = eng
        .run_prompt_turn_with_options(
            Some("System"),
            "Tier3 Game Mode Check",
            None,
            3,
            0.0,
            false,
            &PromptTurnOptions::default(),
            None,
        )
        .expect("game mode turn");
    assert_eq!(rep_gm.generated_ids, rep_base.generated_ids);
    assert_eq!(rep_gm.first_token_logits, rep_base.first_token_logits);
    let pf_ref = eng.tier3_prefetcher().unwrap();
    assert_eq!(
        pf_ref.telemetry().requests_submitted,
        0,
        "game_mode_active=true must pause speculative Tier-3 NVMe prefetches completely"
    );
    assert!(pf_ref.speculative_paused_skips() == 0 || pf_ref.is_game_mode_active());

    // Disable Game Mode -> speculative prefetching resumes cleanly on next turn!
    eng.set_game_mode_active(false);
    assert!(!eng.is_game_mode_active());
    assert!(!eng.tier3_prefetcher().unwrap().is_game_mode_active());
    let _ = eng
        .run_prompt_turn_with_options(
            Some("System"),
            "Resume Tier3",
            None,
            2,
            0.0,
            false,
            &PromptTurnOptions::default(),
            None,
        )
        .expect("resumed turn");
    let pf_after = eng.tier3_prefetcher().unwrap();
    assert!(pf_after.wait_idle(Duration::from_secs(2)));
    assert!(
        pf_after.telemetry().requests_submitted >= 3,
        "disabling game_mode_active must resume Tier-3 lookahead prefetches"
    );
}

#[test]
fn e2_tampered_and_unaligned_source_zero_byte_mutation() {
    let tmp = TempDirGuard::new("zero_mutation");
    let valid_path = tmp.path().join("valid.daehan-slab");
    build_synthetic_4l_16e_dhslab02(&valid_path);
    let valid_bytes = fs::read(&valid_path).expect("read valid");

    // 1. Tampered payload CRC -> fail-closed, 0 B mutation on source, 0 stray .tmp files.
    let mut tampered_bytes = valid_bytes.clone();
    let flip_idx = (PACK_EXTENT_ALIGN_BYTES as usize) + 600;
    tampered_bytes[flip_idx] ^= 0x5A;
    let tampered_path = tmp.path().join("tampered.daehan-slab");
    fs::write(&tampered_path, &tampered_bytes).expect("write tampered");
    let tampered_sha = sha256(&tampered_bytes);

    let cfg = PackSlabConfig::default();
    assert!(pack_dhslab02_file(&tampered_path, &tampered_path, &[], &cfg).is_err());
    assert_eq!(fs::read(&tampered_path).expect("re-read tampered"), tampered_bytes);
    assert_eq!(sha256(&fs::read(&tampered_path).expect("sha")), tampered_sha);

    // 2. Unaligned layer_offset (not multiple of 2 MiB) -> fail-closed, 0 B mutation on source.
    let mut unaligned_bytes = valid_bytes.clone();
    // Corrupt first LayerSuperSlabDescriptor.layer_offset (offset 64..72) from 2 MiB to 2 MiB + 4096.
    let bad_off = PACK_EXTENT_ALIGN_BYTES + 4096;
    unaligned_bytes[64..72].copy_from_slice(&bad_off.to_le_bytes());
    let unaligned_path = tmp.path().join("unaligned.daehan-slab");
    fs::write(&unaligned_path, &unaligned_bytes).expect("write unaligned");
    let unaligned_sha = sha256(&unaligned_bytes);

    assert!(pack_dhslab02_file(&unaligned_path, &unaligned_path, &[], &cfg).is_err());
    assert_eq!(fs::read(&unaligned_path).expect("re-read unaligned"), unaligned_bytes);
    assert_eq!(sha256(&fs::read(&unaligned_path).expect("sha")), unaligned_sha);

    // 3. Invalid non-2MiB PackSlabConfig alignment -> rejected before touching source.
    let bad_cfg = PackSlabConfig {
        extent_align_bytes: 4096,
        ..PackSlabConfig::default()
    };
    let valid_sha = sha256(&valid_bytes);
    assert!(pack_dhslab02_file(&valid_path, &valid_path, &[], &bad_cfg).is_err());
    assert_eq!(sha256(&fs::read(&valid_path).expect("re-read valid")), valid_sha);

    // 4. CoActivationExtentHeader rejects non-2MiB alignment fail-closed.
    let mut bad_hdr = CoActivationExtentHeader::new(4, 16, 16, 4, 0.9, 1, 2, 3, 25.0, 0);
    bad_hdr.extent_align_bytes = 4096;
    bad_hdr.header_crc32c = bad_hdr.compute_crc32c();
    assert!(matches!(
        bad_hdr.validate(),
        Err(Tier3PackError::InvalidAlignment { got: 4096, .. })
    ));

    // Confirm zero stray temp files.
    let tmps: Vec<_> = fs::read_dir(tmp.path())
        .expect("read_dir")
        .flatten()
        .filter(|de| de.file_name().to_string_lossy().contains(".tmp."))
        .collect();
    assert!(tmps.is_empty());
}
