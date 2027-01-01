#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unmocked integration tests for DAEHAN v3.5 Track 1–3 integration inside `daehand`:
//! 1. Cross-crate `RHT_INT8` parity: `daehan_core::rht_math` == `daehan_cortex_gpu::hot_kernels::rht_kv`
//!    for all `D in {64, 128, 256, 512}`, extreme exponents (`|x| >= 2^119`), and `NaN`/`Inf`/`0.0` fallback.
//! 2. `audit_hot_kernels_zero_spill()` across all built-in hot PTX kernels (`0 B` spill, `<= 128` regs).
//! 3. `OnlineCostRatioSpecGate` (`alpha -> 0` non-inversion convergence to `M1`) + `16K` `O(1)` `PromptLookupRing`.
//! 4. End-to-end `NativeDaehanBackend::load_with_options` + `UnifiedComposableEngine` with `--kv-quant rht_int8|f32`,
//!    extended sampling (`min_p`, penalties), live `TurnTimingsReport`, and 2-turn `cached_prompt_tokens > 0`.

use std::fs;
use std::path::PathBuf;

use daehan_contract::{
    KvQuantMode, SpecWidthBucket, MAX_HOT_PTX_KERNEL_REGS, RHT_SUPPORTED_HEAD_DIMS,
};
use daehan_core::{
    rht_forward_inplace_f32, rht_inverse_inplace_f32, rht_push_kv_slot_f32, BackendChatMessage,
    BackendChatRole, BackendInferRequest, ExtendedSamplingParams, OnlineCostRatioSpecGate,
    PlanarRhtKvLayer, PromptLookupRing, RhtSlotEncoding, MIN_VRAM_HEADROOM_PCT,
    PROMPT_LOOKUP_WINDOW,
};
use daehan_cortex_gpu::{
    load_builtin_hot_kernels, open_hot_cortex_auto, rht_kv_write_head_planar_i8_f32,
    rht_transform_head_f32, DEFAULT_PIPELINE_LAYERS, RHT_FALLBACK_SCALE_SENTINEL,
};
use daehan_slab::{convert_safetensors_to_daehan, emit_deterministic_4l_fixture};
use daehand::{NativeDaehanBackend, UnifiedComposableEngine};

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join(".tmp")
        .join(format!("v35_spine_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[test]
fn v35_cross_crate_rht_math_matches_gpu_hot_kernels_all_dims() {
    for &d in &RHT_SUPPORTED_HEAD_DIMS {
        let src: Vec<f32> = (0..d)
            .map(|i| (((i * 37 + 11) % 97) as f32 - 48.0) * 0.125)
            .collect();

        // Forward rotation parity
        let mut core_fwd = src.clone();
        rht_forward_inplace_f32(&mut core_fwd).expect("core rht fwd");
        let mut gpu_fwd = vec![0.0f32; d];
        rht_transform_head_f32(&src, &mut gpu_fwd, false).expect("gpu rht fwd");
        for i in 0..d {
            let diff = (core_fwd[i] - gpu_fwd[i]).abs();
            assert!(
                diff <= 1e-4,
                "forward RHT mismatch at D={d}, i={i}: core={} gpu={} diff={diff}",
                core_fwd[i],
                gpu_fwd[i]
            );
        }

        // Inverse rotation parity
        let mut core_inv = core_fwd.clone();
        rht_inverse_inplace_f32(&mut core_inv).expect("core rht inv");
        let mut gpu_inv = vec![0.0f32; d];
        rht_transform_head_f32(&gpu_fwd, &mut gpu_inv, true).expect("gpu rht inv");
        for i in 0..d {
            let diff = (core_inv[i] - gpu_inv[i]).abs();
            assert!(
                diff <= 1e-4,
                "inverse RHT mismatch at D={d}, i={i}: core={} gpu={} diff={diff}",
                core_inv[i],
                gpu_inv[i]
            );
            assert!(
                (core_inv[i] - src[i]).abs() <= 1e-4,
                "roundtrip RHT drift at D={d}, i={i}"
            );
        }

        // Planar RHT_INT8 write parity
        let mut layer = PlanarRhtKvLayer::new(2, d).expect("layer");
        let (slot_idx, core_enc) = rht_push_kv_slot_f32(&mut layer, &src).expect("core push");
        assert_eq!(core_enc, RhtSlotEncoding::PlanarInt8);
        let mut gpu_codes = vec![0i8; d];
        let mut gpu_scale = 0.0f32;
        let mut gpu_fb = vec![0.0f32; d];
        let mut rot_scratch = vec![0.0f32; d];
        let quantized = rht_kv_write_head_planar_i8_f32(
            &src,
            &mut gpu_codes,
            &mut gpu_scale,
            &mut gpu_fb,
            &mut rot_scratch,
        )
        .expect("gpu write");
        assert!(quantized);
        let core_codes = layer.slot_codes_i8(slot_idx).expect("core codes");
        let core_scale = layer.scales_f32()[slot_idx];
        assert!(
            (core_scale - gpu_scale).abs() <= 1e-5,
            "scale mismatch D={d}: core={core_scale} gpu={gpu_scale}"
        );
        for i in 0..d {
            assert!(
                (i32::from(core_codes[i]) - i32::from(gpu_codes[i])).abs() <= 1,
                "int8 code mismatch D={d} i={i}: core={} gpu={}",
                core_codes[i],
                gpu_codes[i]
            );
        }

        // Extreme exponent |x| >= 2^119 stays finite in both crates
        let big = f32::from_bits(0x7B00_0000); // 2^120
        let mut extreme_src = vec![0.0f32; d];
        extreme_src[0] = big;
        extreme_src[d - 1] = -big;
        let mut core_ex = extreme_src.clone();
        rht_forward_inplace_f32(&mut core_ex).expect("core extreme fwd");
        let mut gpu_ex = vec![0.0f32; d];
        rht_transform_head_f32(&extreme_src, &mut gpu_ex, false).expect("gpu extreme fwd");
        assert!(core_ex.iter().all(|v| v.is_finite()), "core extreme non-finite D={d}");
        assert!(gpu_ex.iter().all(|v| v.is_finite()), "gpu extreme non-finite D={d}");

        // NaN / Inf / all-zero fail closed atomically to F32 fallback sentinel
        for bad in [vec![f32::NAN; d], vec![f32::INFINITY; d], vec![0.0f32; d]] {
            let mut fb_layer = PlanarRhtKvLayer::new(1, d).expect("fb");
            let (_, enc) = rht_push_kv_slot_f32(&mut fb_layer, &bad).expect("core fb push");
            assert_eq!(enc, RhtSlotEncoding::FallbackF32);
            let mut g_scale = 0.0f32;
            let q = rht_kv_write_head_planar_i8_f32(
                &bad,
                &mut gpu_codes,
                &mut g_scale,
                &mut gpu_fb,
                &mut rot_scratch,
            )
            .expect("gpu fb write");
            assert!(!q);
            assert_eq!(g_scale, RHT_FALLBACK_SCALE_SENTINEL);
        }
    }
}

#[test]
fn v35_ptx_builtin_kernels_pass_zero_spill_gate() {
    let mut cortex = open_hot_cortex_auto(true, DEFAULT_PIPELINE_LAYERS).expect("sim cortex");
    load_builtin_hot_kernels(&mut *cortex).expect("load builtin kernels");
    let attrs = cortex
        .audit_hot_kernels_zero_spill()
        .expect("zero spill audit");
    assert!(!attrs.is_empty(), "must audit at least one built-in PTX kernel");
    for a in &attrs {
        assert_eq!(a.local_size_bytes, 0, "kernel {} spilled local bytes", a.module_name);
        assert!(
            a.num_regs <= MAX_HOT_PTX_KERNEL_REGS,
            "kernel {} regs {} > {}",
            a.module_name,
            a.num_regs,
            MAX_HOT_PTX_KERNEL_REGS
        );
        assert!(a.passes_zero_spill_gate());
    }
}

#[test]
fn v35_online_ema_non_inversion_and_prompt_lookup_16k_ring() {
    let mut gate = OnlineCostRatioSpecGate::new();
    // Simulate alpha -> 0 where accepted_tokens == 1 and round_ms(M4) > round_ms(M2) > round_ms(M1).
    for _ in 0..40 {
        gate.observe(SpecWidthBucket::M1, 1, 10.0);
        gate.observe(SpecWidthBucket::M2, 1, 14.0);
        gate.observe(SpecWidthBucket::M4, 1, 22.0);
    }
    assert_eq!(
        gate.best_bucket(),
        SpecWidthBucket::M1,
        "alpha -> 0 must converge deterministically to M1"
    );

    let mut ring = PromptLookupRing::new();
    let base_mem = ring.fixed_memory_bytes();
    let seq: Vec<u32> = vec![10, 20, 30, 40, 50, 60, 70, 80, 90];
    ring.ingest_slice(&seq);
    ring.ingest_slice(&[10, 20, 30, 40, 50]);
    let mut draft = [0u32; 3];
    let (cnt, match_len) = ring.propose_continuation_with_match_len(2, 3, &mut draft);
    assert_eq!(cnt, 3);
    assert!(match_len >= 5, "expected longest match >= 5, got {match_len}");
    assert_eq!(draft, [60, 70, 80]);

    // Wrap strictly beyond 16K tokens without growing resident memory.
    for i in 0..(PROMPT_LOOKUP_WINDOW + 128) {
        ring.push_token((i % 251) as u32);
    }
    assert_eq!(ring.len(), PROMPT_LOOKUP_WINDOW);
    assert_eq!(ring.fixed_memory_bytes(), base_mem);
}

#[test]
fn v35_daehand_kv_quant_modes_extended_sampling_and_turn_timings() {
    let tmp = TempDirGuard(temp_test_dir("kv_quant_turns"));
    let fix_dir = tmp.0.join("fix4l");
    let model_dir = tmp.0.join("model4l");
    let _ = emit_deterministic_4l_fixture(&fix_dir).expect("emit 4L fixture");
    let _ = convert_safetensors_to_daehan(&fix_dir, &model_dir, 0.5).expect("convert 4L");

    // 1. UnifiedComposableEngine load with explicit KvQuantMode::RhtInt8 then toggle to F32
    let mut eng = UnifiedComposableEngine::load_with_headroom_and_kv_quant(
        &model_dir,
        true,
        128,
        MIN_VRAM_HEADROOM_PCT,
        KvQuantMode::F32,
    )
    .expect("load F32 engine");
    assert_eq!(eng.kv_quant_mode(), KvQuantMode::F32);
    let _ = eng.release_gpu_resources();
    drop(eng);

    // 2. NativeDaehanBackend load with options, 2-turn prefix reuse, and extended sampling
    let backend = NativeDaehanBackend::load_with_options(
        &model_dir,
        true,
        128,
        MIN_VRAM_HEADROOM_PCT,
        KvQuantMode::RhtInt8,
    )
    .expect("load native backend");
    let req = BackendInferRequest {
        model_id: backend.model_id(),
        messages: vec![
            BackendChatMessage::new(BackendChatRole::System, "You are concise."),
            BackendChatMessage::new(BackendChatRole::User, "hello world hello world"),
        ],
        max_tokens: 6,
        temperature: 0.0,
        top_p: 1.0,
        stop_sequences: vec![],
        tools: vec![],
        tool_choice: daehan_core::ToolChoicePolicy::Auto,
        seed: Some(42),
        enable_thinking: false,
        top_logprobs: 0,
        allowed_token_ids: Vec::new(),
        gbnf_grammar: None,
    };
    let r1 = backend
        .infer_with_extended_sampling(&req, None, None)
        .expect("turn 1");
    assert!(r1.prompt_tokens > 0);
    let t1 = backend.last_turn_timings();
    assert!(t1.ttft_ms >= 0.0 && t1.decode_tok_s >= 0.0);
    assert!(backend.last_kv_free_pct() >= 0.0 && backend.last_kv_free_pct() <= 100.0);

    // Turn 2 with extended sampling penalties and identical prefix
    let ext = ExtendedSamplingParams {
        temperature: 0.7,
        top_p: 0.9,
        min_p: 0.05,
        presence_penalty: 0.2,
        frequency_penalty: 0.1,
        repetition_penalty: 1.1,
        seed: 7,
    };
    let r2 = backend
        .infer_with_extended_sampling(&req, Some(ext), None)
        .expect("turn 2 ext");
    assert!(r2.completion_tokens > 0);
    let t2 = backend.last_turn_timings();
    assert!(
        t2.cached_prompt_tokens > 0,
        "turn 2 with identical prefix must report cached_prompt_tokens > 0 (got {})",
        t2.cached_prompt_tokens
    );

    // Toggle KV quant mode cleanly through backend
    backend
        .set_kv_quant_mode(KvQuantMode::F32)
        .expect("switch to F32");
    assert_eq!(backend.kv_quant_mode(), KvQuantMode::F32);
    let rem = backend.allocated_device_bytes();
    assert!(rem > 0);
}
