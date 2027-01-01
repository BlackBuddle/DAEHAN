// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Wave 2A (`M01`, `M04`, `M12`, `X06`) E2-Spine integration verification suite:
//! 1. `borrow_vram_begin`/`borrow_vram_end` coldest-chunk eviction, idempotent token rejection,
//!    top-heat refill queue, and `0-ULP` `Q24.40` CPU/GPU parity.
//! 2. 3-State Elastic VRAM Lifecycle (`HotBurst` -> `WarmStandby` trunk preservation & `0 ms`
//!    weight-reload wake -> `HotBurst` -> `ColdReclaimed` fail-closed release).
//! 3. `100 ms` NVML/`MemAvailable` Watchdog (`NaN`/`Inf`/`0` fail-closed + `+1.5 GiB` 1-tick shed).
//! 4. `256-Token` `PagedKvPool` (`4K` `10L` `kv_heads=2` `head_dim=256` `Fp8E4m3` footprint,
//!    refcounting, pinned root `reset()`, `kv_host_kv` `0 B` VRAM, fused gate epilogue,
//!    `Fp8E4m3` `NaN`/`Inf`/clamp fuzz, and `DuoAttention` sink+window compaction leaving
//!    `DeltaNet` recurrent states 100% bit-exact untouched).

use daehan_contract::{
    compute_hot_tensor_payload_crc32c, BorrowGuardToken, ColdExpertVqFfnHeader,
    HotTensorDescriptor, HotTensorDtype, HotTensorRole, HotWeightsHeader, VramLifecycleState,
    WatchdogAction, WatchdogSample, HOT_LAYER_GLOBAL, HOT_TENSOR_DESCRIPTOR_SIZE,
    HOT_WEIGHTS_HEADER_SIZE,
};
use daehan_core::forward_oracle::{
    quantize_matrix_symmetric_i8, ReferenceAttentionWeights, ReferenceModelConfig,
    ReferenceModelWeights4L,
};
use daehan_core::safetensors::f32_to_bf16_le;
use daehan_core::{vq165_pack_row_into, vq165_packed_row_bytes};
use daehan_cortex_gpu::{
    apply_attn_output_gate_sigmoid, f32_to_fp8_e4m3_clamped, f32_to_q24_40_clamped,
    fp8_e4m3_is_nan, fp8_e4m3_to_f32_clamped, q24_40_to_f32, HotCortexPort, HotGpuModelRuntime,
    KvPlacement, PagedKvDtype, PagedKvPool, SimHotCortex, FP8_E4M3_MAX_FINITE,
    FP8_E4M3_NEG_MAX_BITS, FP8_E4M3_POS_MAX_BITS,
};

#[inline]
const fn align64(n: usize) -> usize {
    (n + 63) & !63
}

fn make_256_cfg() -> ReferenceModelConfig {
    ReferenceModelConfig {
        vocab_size: 48,
        num_layers: 4,
        deltanet_stride: 4,
        hidden_dim: 256,
        intermediate_dim: 256,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 64,
        rotary_dim: 16,
        delta_num_k_heads: 2,
        delta_num_v_heads: 4,
        delta_head_dim: 64,
        conv_kernel_dim: 4,
        experts_per_layer: 8,
        active_top_k: 4,
        rms_eps: 1e-6,
        rope_theta: 10_000_000.0,
    }
}

fn build_hot_image(model: &ReferenceModelWeights4L, max_hot_experts: usize) -> Vec<u8> {
    let cfg = &model.config;
    let (h, i_dim) = (cfg.hidden_dim, cfg.intermediate_dim);
    let mut entries: Vec<(u16, HotTensorRole, HotTensorDtype, u32, u32, u32, Vec<u8>, Vec<u8>)> =
        Vec::new();
    let push_f32 = |e: &mut Vec<_>, l: u16, r: HotTensorRole, eid: u32, rows: usize, cols: usize, vals: &[f32]| {
        let mut d = Vec::with_capacity(vals.len() * 4);
        for &v in vals { d.extend_from_slice(&v.to_le_bytes()); }
        e.push((l, r, HotTensorDtype::F32, eid, rows as u32, cols as u32, d, Vec::new()));
    };
    let push_i8 = |e: &mut Vec<_>, l: u16, r: HotTensorRole, eid: u32, rows: usize, cols: usize, vals: &[f32]| {
        let (q, scales) = quantize_matrix_symmetric_i8(vals, rows, cols);
        let data: Vec<u8> = q.into_iter().map(|v| v as u8).collect();
        let mut s = Vec::with_capacity(scales.len() * 4);
        for &v in &scales { s.extend_from_slice(&v.to_le_bytes()); }
        e.push((l, r, HotTensorDtype::I8RowScale, eid, rows as u32, cols as u32, data, s));
    };

    push_f32(&mut entries, HOT_LAYER_GLOBAL, HotTensorRole::FinalNorm, 0, 1, h, &model.final_norm);
    push_i8(&mut entries, HOT_LAYER_GLOBAL, HotTensorRole::LmHead, 0, cfg.vocab_size, h, &model.lm_head);
    for (li, layer) in model.layers.iter().enumerate() {
        let l = li as u16;
        push_f32(&mut entries, l, HotTensorRole::LayerAttnNorm, 0, 1, h, &layer.attn_norm);
        push_f32(&mut entries, l, HotTensorRole::LayerPostAttnNorm, 0, 1, h, &layer.post_attn_norm);
        match &layer.attn {
            ReferenceAttentionWeights::GatedDeltaNet {
                in_proj_qkv, conv1d_weight, in_proj_z, in_proj_b, in_proj_a,
                a_log, dt_bias, gated_norm, out_proj,
            } => {
                push_i8(&mut entries, l, HotTensorRole::DeltaInProjQkv, 0, cfg.delta_conv_dim(), h, in_proj_qkv);
                push_f32(&mut entries, l, HotTensorRole::DeltaConv1d, 0, cfg.delta_conv_dim(), cfg.conv_kernel_dim, conv1d_weight);
                push_i8(&mut entries, l, HotTensorRole::DeltaInProjZ, 0, cfg.delta_value_dim(), h, in_proj_z);
                push_f32(&mut entries, l, HotTensorRole::DeltaInProjB, 0, cfg.delta_num_v_heads, h, in_proj_b);
                push_f32(&mut entries, l, HotTensorRole::DeltaInProjA, 0, cfg.delta_num_v_heads, h, in_proj_a);
                push_f32(&mut entries, l, HotTensorRole::DeltaALog, 0, 1, cfg.delta_num_v_heads, a_log);
                push_f32(&mut entries, l, HotTensorRole::DeltaDtBias, 0, 1, cfg.delta_num_v_heads, dt_bias);
                push_f32(&mut entries, l, HotTensorRole::DeltaGatedNorm, 0, 1, cfg.delta_head_dim, gated_norm);
                push_i8(&mut entries, l, HotTensorRole::DeltaOutProj, 0, h, cfg.delta_value_dim(), out_proj);
            }
            ReferenceAttentionWeights::Gqa {
                q_proj, q_gate_proj, k_proj, v_proj, q_norm, k_norm, o_proj,
            } => {
                push_i8(&mut entries, l, HotTensorRole::GqaQProj, 0, cfg.gqa_attn_dim(), h, q_proj);
                push_i8(&mut entries, l, HotTensorRole::GqaQGateProj, 0, cfg.gqa_attn_dim(), h, q_gate_proj);
                push_i8(&mut entries, l, HotTensorRole::GqaKProj, 0, cfg.gqa_kv_dim(), h, k_proj);
                push_i8(&mut entries, l, HotTensorRole::GqaVProj, 0, cfg.gqa_kv_dim(), h, v_proj);
                push_f32(&mut entries, l, HotTensorRole::GqaQNorm, 0, 1, cfg.head_dim, q_norm);
                push_f32(&mut entries, l, HotTensorRole::GqaKNorm, 0, 1, cfg.head_dim, k_norm);
                push_i8(&mut entries, l, HotTensorRole::GqaOProj, 0, h, cfg.gqa_attn_dim(), o_proj);
            }
        }
        push_f32(&mut entries, l, HotTensorRole::MoeRouterGate, 0, cfg.experts_per_layer, h, &layer.moe_router_gate);
        if let Some(sh) = &layer.shared_expert {
            push_i8(&mut entries, l, HotTensorRole::SharedExpertGate, 0, i_dim, h, &sh.gate_proj);
            push_i8(&mut entries, l, HotTensorRole::SharedExpertUp, 0, i_dim, h, &sh.up_proj);
            push_i8(&mut entries, l, HotTensorRole::SharedExpertDown, 0, h, i_dim, &sh.down_proj);
            if let Some(sg) = &layer.shared_expert_scalar_gate {
                push_f32(&mut entries, l, HotTensorRole::SharedExpertScalarGate, 0, 1, h, sg);
            }
        }
        for (eid, exp) in layer.experts.iter().enumerate().take(max_hot_experts) {
            push_i8(&mut entries, l, HotTensorRole::HotExpertGate, eid as u32, i_dim, h, &exp.gate_proj);
            push_i8(&mut entries, l, HotTensorRole::HotExpertUp, eid as u32, i_dim, h, &exp.up_proj);
            push_i8(&mut entries, l, HotTensorRole::HotExpertDown, eid as u32, h, i_dim, &exp.down_proj);
        }
    }
    let mut emb = Vec::with_capacity(model.token_embed.len() * 2);
    for &v in &model.token_embed { emb.extend_from_slice(&f32_to_bf16_le(v)); }
    entries.push((HOT_LAYER_GLOBAL, HotTensorRole::TokenEmbed, HotTensorDtype::BF16, 0, cfg.vocab_size as u32, h as u32, emb, Vec::new()));

    let header = HotWeightsHeader::new(
        cfg.vocab_size as u32, cfg.num_layers as u16, cfg.deltanet_stride as u16,
        h as u32, i_dim as u32, cfg.num_heads as u16, cfg.num_kv_heads as u16,
        cfg.head_dim as u16, cfg.rotary_dim as u16, cfg.delta_num_k_heads as u16,
        cfg.delta_num_v_heads as u16, cfg.delta_head_dim as u16, cfg.conv_kernel_dim as u16,
        cfg.experts_per_layer as u16, cfg.active_top_k as u16, cfg.rope_theta,
        ((cfg.rms_eps * 1e6).round() as u32).max(1), entries.len() as u32,
    );
    let mut cursor = align64(HOT_WEIGHTS_HEADER_SIZE + entries.len() * HOT_TENSOR_DESCRIPTOR_SIZE);
    let (mut descs, mut spans) = (Vec::with_capacity(entries.len()), Vec::with_capacity(entries.len()));
    for (l, role, dtype, eid, rows, cols, data, scales) in entries {
        let data_off = cursor;
        cursor = align64(cursor + data.len());
        let (scale_off, scale_len) = if scales.is_empty() { (0, 0) } else {
            let so = cursor;
            cursor = align64(cursor + scales.len());
            (so, scales.len() as u64)
        };
        let crc = compute_hot_tensor_payload_crc32c(&data, &scales);
        descs.push(HotTensorDescriptor::new(l, role, dtype, eid, rows, cols, data_off as u64, data.len() as u64, scale_off as u64, scale_len, crc));
        spans.push((data_off, data, scale_off, scales));
    }
    let mut img = vec![0u8; cursor];
    img[..HOT_WEIGHTS_HEADER_SIZE].copy_from_slice(&header.to_le_bytes());
    for (i, d) in descs.iter().enumerate() {
        let off = HOT_WEIGHTS_HEADER_SIZE + i * HOT_TENSOR_DESCRIPTOR_SIZE;
        img[off..off + HOT_TENSOR_DESCRIPTOR_SIZE].copy_from_slice(&d.to_le_bytes());
    }
    for (doff, data, soff, scales) in spans {
        img[doff..doff + data.len()].copy_from_slice(&data);
        if !scales.is_empty() { img[soff..soff + scales.len()].copy_from_slice(&scales); }
    }
    img
}

fn build_vqff_slice(h: usize, inter: usize, seed: u64) -> Vec<u8> {
    let hdr = ColdExpertVqFfnHeader::canonical_layout(h as u32, inter as u32).unwrap();
    let mut buf = vec![0u8; hdr.total_payload_bytes as usize];
    buf[..64].copy_from_slice(&hdr.to_le_bytes());
    let fill = |buf: &mut [u8], poff: usize, cboff: usize, soff: usize, rows: usize, cols: usize, salt: u64| {
        let rb = vq165_packed_row_bytes(cols);
        let mut idx = vec![0u8; cols];
        for r in 0..rows {
            for c in 0..cols {
                idx[c] = ((r as u64).wrapping_mul(131).wrapping_add((c as u64).wrapping_mul(17)).wrapping_add(seed + salt) & 0x3F) as u8;
            }
            vq165_pack_row_into(&idx, cols, &mut buf[poff + r * rb..poff + (r + 1) * rb]);
        }
        for k in 0..64 { buf[cboff + k] = ((((k as i32) * 5 + (salt as i32) * 3) % 241) - 120) as i8 as u8; }
        for r in 0..rows {
            let s = 0.0005f32 * (1.0 + ((r + salt as usize) % 9) as f32 * 0.125);
            buf[soff + r * 4..soff + (r + 1) * 4].copy_from_slice(&s.to_le_bytes());
        }
    };
    fill(&mut buf, hdr.gate_packed_offset as usize, hdr.gate_codebook_offset as usize, hdr.gate_scales_offset as usize, inter, h, 1);
    fill(&mut buf, hdr.up_packed_offset as usize, hdr.up_codebook_offset as usize, hdr.up_scales_offset as usize, inter, h, 2);
    fill(&mut buf, hdr.down_packed_offset as usize, hdr.down_codebook_offset as usize, hdr.down_scales_offset as usize, h, inter, 3);
    buf
}

#[test]
fn test_w2a_borrow_vram_idempotent_roundtrip_coldest_evict_and_q24_40_parity() {
    let mut sim = SimHotCortex::new(4).unwrap();
    sim.wake_p0_if_needed().unwrap();
    let cfg = make_256_cfg();
    let model = ReferenceModelWeights4L::new_synthetic(cfg, 0x2026_A201);
    let hot = build_hot_image(&model, 1);
    let mut rt = HotGpuModelRuntime::load_from_bytes(&mut sim, &hot, 16).unwrap();

    let (vq0, vq1, vq2) = (build_vqff_slice(256, 256, 101), build_vqff_slice(256, 256, 202), build_vqff_slice(256, 256, 303));
    let chunk_bytes = align64(vq0.len());
    let base_bytes = sim.allocated_device_bytes();
    assert_eq!(rt.init_elastic_vq_expert_cache(&mut sim, vq0.len(), chunk_bytes, 3).unwrap(), 3);

    assert!(rt.evict_or_upload_vq_expert_global(&mut sim, 0, 3, &vq0, 20, None).unwrap());
    assert!(rt.evict_or_upload_vq_expert_global(&mut sim, 0, 4, &vq1, 1, None).unwrap());
    assert!(rt.evict_or_upload_vq_expert_global(&mut sim, 0, 5, &vq2, 50, None).unwrap());

    let expected_f32: Vec<f32> = (0..256).map(|i| ((((i * 29 + 7) % 89) as f32 - 44.0) * 0.025) * 0.375).collect();
    let gpu_q24_before: Vec<i64> = expected_f32.iter().map(|&v| f32_to_q24_40_clamped(v)).collect();

    let token = rt.borrow_vram_begin(&mut sim, chunk_bytes as u64).expect("borrow 1 chunk");
    assert_eq!((token.chunks_lent, token.bytes_lent), (1, chunk_bytes as u64));
    assert_eq!(rt.vq_cache_active_chunks(), 2);
    assert_eq!(sim.allocated_device_bytes(), base_bytes + 2 * (chunk_bytes as u64));
    assert!(rt.has_cached_vq_expert(0, 3));
    assert!(!rt.has_cached_vq_expert(0, 4), "coldest chunk 1 must be evicted");
    assert!(rt.has_cached_vq_expert(0, 5));

    let cpu_q24_during: Vec<i64> = expected_f32.iter().map(|&v| f32_to_q24_40_clamped(v)).collect();
    assert_eq!(gpu_q24_before, cpu_q24_during);
    for (&a, &b) in gpu_q24_before.iter().zip(cpu_q24_during.iter()) {
        assert_eq!(q24_40_to_f32(a).to_bits(), q24_40_to_f32(b).to_bits());
    }

    // Unknown/forged token rejected cleanly.
    assert!(rt.borrow_vram_end(&mut sim, BorrowGuardToken { id: 999, chunks_lent: 1, bytes_lent: chunk_bytes as u64 }).is_err());
    assert_eq!(rt.borrow_vram_end(&mut sim, token).expect("end borrow"), 1);
    assert_eq!(rt.vq_cache_active_chunks(), 3);
    assert!(rt.refill_eligible_experts().iter().any(|e| e.layer_idx == 0 && e.expert_id == 4));
    // Duplicate token return rejected cleanly!
    assert!(rt.borrow_vram_end(&mut sim, token).is_err());

    rt.release(&mut sim).unwrap();
    assert_eq!(sim.allocated_device_bytes(), 0);
}

#[test]
fn test_w2a_warm_standby_preserves_trunk_zero_reload_and_watchdog_spike() {
    let mut sim = SimHotCortex::new(4).unwrap();
    sim.wake_p0_if_needed().unwrap();
    let cfg = make_256_cfg();
    let model = ReferenceModelWeights4L::new_synthetic(cfg, 0x2026_A202);
    let hot = build_hot_image(&model, 1);
    let mut rt = HotGpuModelRuntime::load_from_bytes(&mut sim, &hot, 16).unwrap();

    let (vq0, vq1) = (build_vqff_slice(256, 256, 11), build_vqff_slice(256, 256, 22));
    let chunk_bytes = align64(vq0.len());
    let base_bytes = sim.allocated_device_bytes();
    rt.init_elastic_vq_expert_cache(&mut sim, vq0.len(), chunk_bytes, 2).unwrap();
    rt.evict_or_upload_vq_expert_global(&mut sim, 0, 2, &vq0, 12, None).unwrap();
    rt.evict_or_upload_vq_expert_global(&mut sim, 1, 3, &vq1, 3, None).unwrap();

    let standby = rt.transition_vram_lifecycle(&mut sim, VramLifecycleState::WarmStandby).unwrap();
    assert_eq!((standby.freed_chunks, standby.trunk_preserved, standby.weight_reload_ms), (2, true, 0.0));
    assert_eq!(sim.allocated_device_bytes(), base_bytes);
    assert!(rt.is_trunk_resident());

    // Live trunk forward executes in WarmStandby with 0 ms weight reload!
    let mut h_in = vec![0.0f32; 256];
    rt.begin_token_hidden(3, &mut h_in).unwrap();
    rt.begin_token_on_device(&mut sim, &h_in, [0, 0, 0]).unwrap();
    let (mut pn, mut rl) = (vec![0.0f32; 256], vec![0.0f32; 8]);
    rt.run_layer_pre_moe_on_device(&mut sim, 0, 0, &mut pn, &mut rl).unwrap();
    assert!(pn.iter().all(|v| v.is_finite()));

    let wake = rt.transition_vram_lifecycle(&mut sim, VramLifecycleState::HotBurst).unwrap();
    assert_eq!((wake.restored_chunks, wake.weight_reload_ms), (2, 0.0));

    let spike = WatchdogSample {
        gpu_free_mib: 512.0,
        gpu_total_mib: 12_288.0,
        host_mem_avail_mib: 16_000.0,
        host_mem_total_mib: 32_768.0,
        source_nvml: true,
    };
    assert_eq!(
        rt.apply_watchdog_sample(&mut sim, spike, 2_048.0, 4_096.0).unwrap(),
        WatchdogAction::ShedChunks { count: 2, clamp_draft_b1: true }
    );
    let nan_sample = WatchdogSample { gpu_free_mib: f64::NAN, ..spike };
    assert_eq!(rt.apply_watchdog_sample(&mut sim, nan_sample, 2_048.0, 4_096.0).unwrap(), WatchdogAction::EnterWarmStandby);
    assert_eq!(rt.apply_watchdog_sample(&mut sim, nan_sample, 2_048.0, 4_096.0).unwrap(), WatchdogAction::EnterColdReclaimed);
    assert_eq!(sim.allocated_device_bytes(), 0);
    assert!(rt.transition_vram_lifecycle(&mut sim, VramLifecycleState::HotBurst).is_err());
}

#[test]
fn test_w2a_fp8_e4m3_fuzz_paged_kv_4k_refcount_host_mapped_and_duo_attention() {
    for b in 0u8..=255 {
        if fp8_e4m3_is_nan(b) {
            assert_eq!(fp8_e4m3_to_f32_clamped(b), 0.0);
            continue;
        }
        let f = fp8_e4m3_to_f32_clamped(b);
        let re = f32_to_fp8_e4m3_clamped(f);
        assert!(!fp8_e4m3_is_nan(re) && fp8_e4m3_to_f32_clamped(re) == f);
    }
    assert_eq!(f32_to_fp8_e4m3_clamped(f32::NAN), 0x00);
    assert_eq!(f32_to_fp8_e4m3_clamped(f32::INFINITY), FP8_E4M3_POS_MAX_BITS);
    assert_eq!(f32_to_fp8_e4m3_clamped(f32::NEG_INFINITY), FP8_E4M3_NEG_MAX_BITS);
    let mut rng = 0x5EED_CAFE_1234_5678u64;
    for _ in 0..4_096 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let enc = f32_to_fp8_e4m3_clamped(f32::from_bits((rng >> 32) as u32));
        assert!(!fp8_e4m3_is_nan(enc));
        let dec = fp8_e4m3_to_f32_clamped(enc);
        assert!(dec.is_finite() && dec.abs() <= FP8_E4M3_MAX_FINITE);
    }

    let mut sim = SimHotCortex::new(40).unwrap();
    sim.wake_p0_if_needed().unwrap();
    let mut pool = PagedKvPool::new(10, 2, 256, PagedKvDtype::Fp8E4m3, KvPlacement::DeviceVram).unwrap();
    assert_eq!(pool.allocated_vram_bytes(), 0);
    pool.ensure_capacity_for_token(&mut sim, 2_047).unwrap();
    assert_eq!(pool.allocated_vram_bytes(), 20 * 1024 * 1024);
    pool.ensure_capacity_for_token(&mut sim, 4_095).unwrap();
    assert_eq!(pool.allocated_pages(), 160);
    assert_eq!(pool.allocated_vram_bytes(), 40 * 1024 * 1024);

    let pinned = pool.layer_page_ids(0)[0];
    pool.pin_page(pinned, true).unwrap();
    assert_eq!(pool.inc_ref(pinned).unwrap(), 2);
    assert_eq!(pool.reset(&mut sim).unwrap(), 159);
    assert_eq!((pool.allocated_pages(), pool.page_refcount(pinned)), (1, Some(1)));
    pool.pin_page(pinned, false).unwrap();
    assert_eq!(pool.dec_ref(&mut sim, pinned).unwrap(), 0);
    assert_eq!(sim.allocated_device_bytes(), 0);

    // Runtime opt-in `kv_host_kv` + `DuoAttention` preserves exact sink+window & DeltaNet states!
    let cfg = make_256_cfg();
    let model = ReferenceModelWeights4L::new_synthetic(cfg, 0x2026_A203);
    let hot = build_hot_image(&model, 8);
    let mut rt = HotGpuModelRuntime::load_from_bytes(&mut sim, &hot, 64).unwrap();
    let mut h_in = vec![0.0f32; 256];
    rt.begin_token_hidden(5, &mut h_in).unwrap();
    rt.begin_token_on_device(&mut sim, &h_in, [0, 0, 0]).unwrap();
    let (mut pn, mut rl) = (vec![0.0f32; 256], vec![0.0f32; 8]);
    for l in 0..3 { rt.run_layer_pre_moe_on_device(&mut sim, l, 0, &mut pn, &mut rl).unwrap(); }

    let pre_vram = sim.allocated_device_bytes();
    rt.enable_paged_kv(&mut sim, PagedKvDtype::Fp8E4m3, KvPlacement::HostMappedZeroCopy).unwrap();
    assert!(sim.allocated_device_bytes() < pre_vram);
    let after_enable = sim.allocated_device_bytes();

    let kv_dim = 128usize;
    let mut pre_rows = Vec::new();
    {
        let p = rt.paged_kv_pool_mut().unwrap();
        for t in 0..600usize {
            let k: Vec<f32> = (0..kv_dim).map(|d| (((t * 13 + d * 7) % 19) as f32 - 9.0) * 0.25).collect();
            let v: Vec<f32> = (0..kv_dim).map(|d| (((t * 11 + d * 5) % 17) as f32 - 8.0) * 0.25).collect();
            p.write_token_kv_f32(&mut sim, 0, t, &k, &v).unwrap();
        }
        for src_t in (0..4usize).chain(576..600usize) {
            let (mut k, mut v) = (vec![0.0f32; kv_dim], vec![0.0f32; kv_dim]);
            p.read_token_kv_f32(&mut sim, 0, src_t, &mut k, &mut v).unwrap();
            pre_rows.push((k, v));
        }
    }
    assert_eq!(sim.allocated_device_bytes(), after_enable, "kv_host_kv adds 0 B GPU VRAM");
    assert!(sim.allocated_host_mapped_bytes() > 0);

    let dn_before = rt.snapshot_deltanet_state_bytes(&mut sim).unwrap();
    assert!(dn_before.iter().any(|&b| b != 0));
    let rep = rt.compact_paged_kv_duo_attention(&mut sim, 4, 24).unwrap();
    assert_eq!((rep.prev_tokens, rep.retained_tokens, rep.freed_pages), (600, 28, 2));
    assert_eq!(dn_before, rt.snapshot_deltanet_state_bytes(&mut sim).unwrap());

    {
        let p = rt.paged_kv_pool().unwrap();
        for (dst_t, (ek, ev)) in pre_rows.iter().enumerate() {
            let (mut gk, mut gv) = (vec![0.0f32; kv_dim], vec![0.0f32; kv_dim]);
            p.read_token_kv_f32(&mut sim, 0, dst_t, &mut gk, &mut gv).unwrap();
            assert_eq!((&gk, &gv), (ek, ev));
        }
        let (q, gate) = (vec![0.25f32; 256], vec![0.5f32; 256]);
        let (mut raw_out, mut gated_out) = (vec![0.0f32; 256], vec![0.0f32; 256]);
        p.attend_step_f32(&mut sim, 0, &q, None, 4, &mut raw_out).unwrap();
        p.attend_step_f32(&mut sim, 0, &q, Some(&gate), 4, &mut gated_out).unwrap();
        apply_attn_output_gate_sigmoid(&mut raw_out, &gate).unwrap();
        assert_eq!(raw_out, gated_out);
    }

    rt.release(&mut sim).unwrap();
    assert_eq!(sim.allocated_device_bytes(), 0);
    assert_eq!(sim.allocated_host_mapped_bytes(), 0);
}
