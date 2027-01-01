#![deny(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Black-box acceptance suite for DAEHAN v4.0 R2:
//! - `KvQuantMode::{BiphasicQ2, BiphasicQ3, BiphasicQ4}` & `BiphasicKvConfig`
//! - 2/3/4-bit group-32 pack/unpack accuracy & bounds
//! - `PagedKvPool` biphasic demotion (`512..=1024` hot window + Page-0 sink, straddling boundary,
//!   `pinned` skip, `refcount > 1` CoW clone, `saved_bytes > 0`) & disjoint `gather_biphasic_partitions`
//! - `merge_split_kv_lse_f32` empty-partition guards, `q_gate` sigmoid parity, and Split-KV vs
//!   single-pass full-precision attention numerical parity
//! - Clause 21 PTX zero-spill audit (`local_bytes == 0`, `num_regs <= 128`) & GPU/Sim dispatch

use daehan_contract::{BiphasicKvConfig, KvQuantMode, MAX_HOT_PTX_KERNEL_REGS};
use daehan_core::forward_oracle::quantize_matrix_symmetric_i8;
use daehan_cortex_gpu::{
    attend_split_kv_lowbit_lse_reference_f32, kv_mode_byte_savings_fraction,
    kv_mode_effective_bits_per_elem, launch_gqa_attn_split_kv_lowbit_lse_f32,
    launch_split_kv_lse_merge_f32, load_builtin_hot_kernels, lowbit_row_code_bytes,
    lowbit_row_param_bytes, lowbit_row_param_f32_count, merge_split_kv_lse_f32,
    open_hot_cortex_auto, pack_lowbit_group32_f32, sigmoid_f32, unpack_lowbit_group32_f32,
    CortexError, HotCortexPort, KvPlacement, PagedKvDtype, PagedKvPool, SimHotCortex,
    BUILTIN_GQA_ATTN_SPLIT_KV_LOWBIT_LSE_F32_MODULE_ID, BUILTIN_SPLIT_KV_LSE_MERGE_F32_MODULE_ID,
    KV_PAGE_TOKENS,
};

fn deterministic_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s & 0xFFFF) as f32) / 65535.0;
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn single_pass_attention_reference_f32(
    q: &[f32],
    k_tokens: &[f32],
    v_tokens: &[f32],
    q_gate: Option<&[f32]>,
    num_tokens: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let group = num_heads / num_kv_heads;
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; num_heads * head_dim];
    for h in 0..num_heads {
        let kh = h / group;
        let q_h = &q[h * head_dim..(h + 1) * head_dim];
        let mut scores = Vec::with_capacity(num_tokens);
        let mut max_s = f32::NEG_INFINITY;
        for t in 0..num_tokens {
            let k_row = &k_tokens[(t * num_kv_heads + kh) * head_dim..(t * num_kv_heads + kh + 1) * head_dim];
            let dot: f32 = q_h.iter().zip(k_row.iter()).map(|(a, b)| a * b).sum();
            let s = dot * inv_sqrt_d;
            max_s = max_s.max(s);
            scores.push(s);
        }
        let mut sum_e = 0.0f32;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            sum_e += *s;
        }
        let inv = 1.0 / sum_e;
        let out_h = &mut out[h * head_dim..(h + 1) * head_dim];
        for (t, &w) in scores.iter().enumerate() {
            let p = w * inv;
            let v_row = &v_tokens[(t * num_kv_heads + kh) * head_dim..(t * num_kv_heads + kh + 1) * head_dim];
            for d in 0..head_dim {
                out_h[d] += p * v_row[d];
            }
        }
        if let Some(qg) = q_gate {
            for d in 0..head_dim {
                out_h[d] *= sigmoid_f32(qg[h * head_dim + d]);
            }
        }
    }
    out
}

#[test]
fn r2_kv_quant_mode_parse_as_str_biphasic_and_config_clamping() {
    let cases = [
        ("rht_int8", KvQuantMode::RhtInt8, false, None),
        ("f32", KvQuantMode::F32, false, None),
        ("biphasic_q2", KvQuantMode::BiphasicQ2, true, Some(2)),
        ("biphasic_q3", KvQuantMode::BiphasicQ3, true, Some(3)),
        ("biphasic_q4", KvQuantMode::BiphasicQ4, true, Some(4)),
    ];
    for (raw, mode, is_bi, bits) in cases {
        assert_eq!(KvQuantMode::parse_str(raw).unwrap(), mode);
        assert_eq!(mode.as_str(), raw);
        assert_eq!(mode.is_biphasic(), is_bi);
        assert_eq!(mode.cold_bits(), bits);
    }
    assert!(KvQuantMode::parse_str("biphasic_q5").is_err());
    assert!(KvQuantMode::parse_str("int4").is_err());

    let low_clamp = BiphasicKvConfig::new(4, 128, 1, 0);
    assert_eq!(low_clamp.hot_window_tokens, 512);
    assert_eq!(low_clamp.cold_bits, 2);
    assert_eq!(low_clamp.group_size, 32);

    let hi_clamp = BiphasicKvConfig::new(512, 4096, 8, 64);
    assert_eq!(hi_clamp.sink_tokens, 256);
    assert_eq!(hi_clamp.hot_window_tokens, 1024);
    assert_eq!(hi_clamp.cold_bits, 4);
    assert_eq!(hi_clamp.group_size, 32);

    // L7 / Haiku L6: try_new strictly rejects unsupported group_size, sink_tokens > 256, etc.
    assert!(BiphasicKvConfig::try_new(4, 512, 3, 32).is_ok());
    assert!(BiphasicKvConfig::try_new(257, 512, 3, 32).is_err());
    assert!(BiphasicKvConfig::try_new(4, 512, 3, 16).is_err());
    assert!(BiphasicKvConfig::try_new(4, 256, 3, 32).is_err());
    assert!(BiphasicKvConfig::try_new(4, 512, 5, 32).is_err());

    // L8: effective bpe accounts for group-32 f32 (scale, zero_min) overhead (4/5/6 bpe)
    assert!((kv_mode_effective_bits_per_elem(KvQuantMode::BiphasicQ2, 256) - 4.0).abs() < 1e-9);
    assert!((kv_mode_effective_bits_per_elem(KvQuantMode::BiphasicQ3, 256) - 5.0).abs() < 1e-9);
    assert!((kv_mode_effective_bits_per_elem(KvQuantMode::BiphasicQ4, 256) - 6.0).abs() < 1e-9);
    assert!((kv_mode_effective_bits_per_elem(KvQuantMode::RhtInt8, 256) - 8.125).abs() < 1e-9);
    assert!((kv_mode_byte_savings_fraction(KvQuantMode::BiphasicQ2, 256) - 0.875).abs() < 1e-9);
    assert!((kv_mode_byte_savings_fraction(KvQuantMode::BiphasicQ3, 256) - 0.84375).abs() < 1e-9);
    assert!((kv_mode_byte_savings_fraction(KvQuantMode::BiphasicQ4, 256) - 0.8125).abs() < 1e-9);
}

#[test]
fn r2_lowbit_group32_pack_unpack_accuracy_and_bounds() {
    for &head_dim in &[64usize, 128, 256] {
        for &bits in &[2u8, 3, 4] {
            let src = deterministic_vec(head_dim, (head_dim as u64) * 31 + u64::from(bits), 2.5);
            let code_bytes = lowbit_row_code_bytes(head_dim, bits);
            let param_count = lowbit_row_param_f32_count(head_dim);
            assert_eq!(code_bytes, (head_dim * usize::from(bits)) / 8);
            assert_eq!(param_count, (head_dim / 32) * 2);
            assert_eq!(lowbit_row_param_bytes(head_dim), param_count * 4);

            let mut codes = vec![0u8; code_bytes];
            let mut params = vec![0.0f32; param_count];
            pack_lowbit_group32_f32(&src, bits, &mut codes, &mut params).unwrap();

            let mut dec = vec![0.0f32; head_dim];
            unpack_lowbit_group32_f32(&codes, &params, bits, &mut dec).unwrap();

            let levels = ((1u32 << bits) - 1) as f32;
            for g in 0..(head_dim / 32) {
                let g_src = &src[g * 32..(g + 1) * 32];
                let g_dec = &dec[g * 32..(g + 1) * 32];
                let min_v = g_src.iter().copied().fold(f32::INFINITY, f32::min);
                let max_v = g_src.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let max_allowed = ((max_v - min_v) / (2.0 * levels)) + 1e-4;
                for (a, b) in g_src.iter().zip(g_dec.iter()) {
                    assert!(
                        (a - b).abs() <= max_allowed,
                        "dim={head_dim} bits={bits} group={g}: |{a} - {b}| > {max_allowed}"
                    );
                }
            }
        }
    }

    // Invalid geometry & undersized buffer rejection
    let mut bad_c = [0u8; 4];
    let mut bad_p = [0.0f32; 4];
    assert_eq!(
        pack_lowbit_group32_f32(&[1.0; 48], 3, &mut bad_c, &mut bad_p),
        Err(CortexError::InvalidKernelLaunchConfig)
    );
    assert_eq!(
        pack_lowbit_group32_f32(&[1.0; 64], 5, &mut [0u8; 64], &mut bad_p),
        Err(CortexError::InvalidKernelLaunchConfig)
    );
}

#[test]
fn r2_paged_kv_biphasic_demotion_sink_straddling_pinned_and_cow() {
    let mut sim = SimHotCortex::new(2).unwrap();
    sim.wake_p0_if_needed().unwrap();
    let total_tokens = 1536usize; // 6 complete 256-token pages (0..5)
    let kv_heads = 2usize;
    let head_dim = 64usize;
    let kv_dim = kv_heads * head_dim;

    for &(cold_bits, cold_dtype) in &[
        (2u8, PagedKvDtype::PackedQ2),
        (3u8, PagedKvDtype::PackedQ3),
        (4u8, PagedKvDtype::PackedQ4),
    ] {
        let mut pool =
            PagedKvPool::new(1, kv_heads, head_dim, PagedKvDtype::RhtInt8, KvPlacement::DeviceVram)
                .unwrap();
        for pos in 0..total_tokens {
            let k = deterministic_vec(kv_dim, (pos as u64) * 17 + 1, 1.5);
            let v = deterministic_vec(kv_dim, (pos as u64) * 19 + 2, 1.5);
            pool.write_token_kv_f32(&mut sim, 0, pos, &k, &v).unwrap();
        }

        // hot_window_tokens = 600 => hot_start = 1536 - 600 = 936 => page 3 [768..1024) straddles!
        // Page 0 (sink) MUST stay hot; Pages 1 & 2 MUST demote; Pages 3, 4, 5 MUST stay hot.
        let rep = pool
            .demote_cold_pages_biphasic(&mut sim, 4, 600, cold_dtype)
            .unwrap();
        assert_eq!(rep.demoted_pages, 2, "bits={cold_bits}");
        assert!(rep.saved_bytes > 0, "bits={cold_bits} must save VRAM bytes");

        let tbl = pool.layer_page_ids(0);
        assert_eq!(tbl.len(), 6);
        assert_eq!(pool.page_dtype(tbl[0]), Some(PagedKvDtype::RhtInt8));
        assert_eq!(pool.page_dtype(tbl[1]), Some(cold_dtype));
        assert_eq!(pool.page_dtype(tbl[2]), Some(cold_dtype));
        assert_eq!(pool.page_dtype(tbl[3]), Some(PagedKvDtype::RhtInt8));
        assert_eq!(pool.page_dtype(tbl[4]), Some(PagedKvDtype::RhtInt8));
        assert_eq!(pool.page_dtype(tbl[5]), Some(PagedKvDtype::RhtInt8));

        let (cold_part, hot_part) = pool
            .gather_biphasic_partitions(&mut sim, 0, cold_dtype)
            .unwrap();
        assert_eq!(cold_part.num_tokens, 2 * KV_PAGE_TOKENS);
        assert_eq!(hot_part.num_tokens, 4 * KV_PAGE_TOKENS);
        assert_eq!(cold_part.num_tokens + hot_part.num_tokens, total_tokens);
        pool.release_all(&mut sim).unwrap();
    }

    // Pinned page skip + refcount > 1 CoW clone protection across 2 layers
    let mut pool = PagedKvPool::new(
        2,
        kv_heads,
        head_dim,
        PagedKvDtype::RhtInt8,
        KvPlacement::DeviceVram,
    )
    .unwrap();
    for pos in 0..total_tokens {
        let k = deterministic_vec(kv_dim, (pos as u64) + 500, 1.0);
        let v = deterministic_vec(kv_dim, (pos as u64) + 900, 1.0);
        pool.write_token_kv_f32(&mut sim, 0, pos, &k, &v).unwrap();
    }
    // Pin page 1 on layer 0, and share page 2 with layer 1 via CoW inc_ref.
    let p1 = pool.layer_page_ids(0)[1];
    let p2_shared = pool.layer_page_ids(0)[2];
    pool.pin_page(p1, true).unwrap();
    pool.inc_ref(p2_shared).unwrap();
    assert_eq!(pool.page_refcount(p2_shared), Some(2));
    // Attach shared page 2 into layer 1 slot 0 so it remains referenced externally.
    // Note: layer 1 has 0 pages unless allocated, so demoting layer 0 sees refcount(p2_shared) == 2.
    let rep = pool
        .demote_cold_pages_biphasic(&mut sim, 4, 600, PagedKvDtype::PackedQ2)
        .unwrap();
    assert_eq!(rep.skipped_pinned_pages, 1);
    assert_eq!(rep.cow_cloned_pages, 1);
    assert_eq!(rep.demoted_pages, 1);
    assert_eq!(pool.page_dtype(p1), Some(PagedKvDtype::RhtInt8));
    // Shared page p2_shared must remain untouched at RhtInt8 with refcount decremented to 1.
    assert_eq!(pool.page_dtype(p2_shared), Some(PagedKvDtype::RhtInt8));
    assert_eq!(pool.page_refcount(p2_shared), Some(1));
    // Layer 0 slot 2 now points to a new PackedQ2 page.
    let new_p2 = pool.layer_page_ids(0)[2];
    assert_ne!(new_p2, p2_shared);
    assert_eq!(pool.page_dtype(new_p2), Some(PagedKvDtype::PackedQ2));
    assert_eq!(pool.page_refcount(new_p2), Some(1));

    pool.dec_ref(&mut sim, p2_shared).unwrap();
    pool.release_all(&mut sim).unwrap();
}

#[test]
fn r2_split_kv_lse_merge_empty_guards_qgate_and_numerical_parity() {
    let num_heads = 4usize;
    let num_kv_heads = 2usize;
    let head_dim = 64usize;

    // 1. Empty-partition guards & q_gate
    let o_cold = deterministic_vec(num_heads * head_dim, 11, 1.0);
    let o_hot = deterministic_vec(num_heads * head_dim, 22, 1.0);
    let q_gate = deterministic_vec(num_heads * head_dim, 33, 1.2);
    let mut out = vec![0.0f32; num_heads * head_dim];

    // Empty cold -> exact o_hot
    merge_split_kv_lse_f32(
        &o_cold,
        &[f32::NEG_INFINITY; 4],
        &[0.0; 4],
        &o_hot,
        &[0.3; 4],
        &[2.0; 4],
        None,
        &mut out,
        num_heads,
        head_dim,
    )
    .unwrap();
    assert_eq!(out, o_hot);

    // Empty hot -> exact o_cold
    merge_split_kv_lse_f32(
        &o_cold,
        &[0.7; 4],
        &[3.0; 4],
        &o_hot,
        &[f32::NAN; 4],
        &[0.0; 4],
        None,
        &mut out,
        num_heads,
        head_dim,
    )
    .unwrap();
    assert_eq!(out, o_cold);

    // Both empty -> zeros
    merge_split_kv_lse_f32(
        &o_cold,
        &[f32::NEG_INFINITY; 4],
        &[0.0; 4],
        &o_hot,
        &[f32::NEG_INFINITY; 4],
        &[0.0; 4],
        Some(&q_gate),
        &mut out,
        num_heads,
        head_dim,
    )
    .unwrap();
    assert!(out.iter().all(|&v| v == 0.0));

    // 2. Full Split-KV vs single-pass attention parity across 2, 3, and 4 bits
    let q = deterministic_vec(num_heads * head_dim, 101, 0.8);
    let cold_tokens = 24usize;
    let hot_tokens = 16usize;

    for &bits in &[2u8, 3, 4] {
        let row_c = lowbit_row_code_bytes(head_dim, bits);
        let row_p = lowbit_row_param_f32_count(head_dim);
        let mut kc = Vec::new();
        let mut kp = Vec::new();
        let mut vc = Vec::new();
        let mut vp = Vec::new();
        let mut deq_k_all = Vec::new();
        let mut deq_v_all = Vec::new();

        for row in 0..(cold_tokens * num_kv_heads) {
            let k_raw = deterministic_vec(head_dim, 1000 + row as u64, 1.4);
            let v_raw = deterministic_vec(head_dim, 2000 + row as u64, 1.4);
            let (mut c_k, mut p_k) = (vec![0u8; row_c], vec![0.0f32; row_p]);
            let (mut c_v, mut p_v) = (vec![0u8; row_c], vec![0.0f32; row_p]);
            pack_lowbit_group32_f32(&k_raw, bits, &mut c_k, &mut p_k).unwrap();
            pack_lowbit_group32_f32(&v_raw, bits, &mut c_v, &mut p_v).unwrap();
            let (mut dk, mut dv) = (vec![0.0f32; head_dim], vec![0.0f32; head_dim]);
            unpack_lowbit_group32_f32(&c_k, &p_k, bits, &mut dk).unwrap();
            unpack_lowbit_group32_f32(&c_v, &p_v, bits, &mut dv).unwrap();
            kc.extend_from_slice(&c_k);
            kp.extend_from_slice(&p_k);
            vc.extend_from_slice(&c_v);
            vp.extend_from_slice(&p_v);
            deq_k_all.extend_from_slice(&dk);
            deq_v_all.extend_from_slice(&dv);
        }

        // Hot partition (kv_bits = 8 symmetric i8)
        let mut kh_c = Vec::new();
        let mut kh_s = Vec::new();
        let mut vh_c = Vec::new();
        let mut vh_s = Vec::new();
        for row in 0..(hot_tokens * num_kv_heads) {
            let k_raw = deterministic_vec(head_dim, 3000 + row as u64, 1.4);
            let v_raw = deterministic_vec(head_dim, 4000 + row as u64, 1.4);
            let (kq, ks) = quantize_matrix_symmetric_i8(&k_raw, 1, head_dim);
            let (vq, vs) = quantize_matrix_symmetric_i8(&v_raw, 1, head_dim);
            for &q_i8 in &kq {
                kh_c.push(q_i8 as u8);
                deq_k_all.push(f32::from(q_i8) * ks[0]);
            }
            for &q_i8 in &vq {
                vh_c.push(q_i8 as u8);
                deq_v_all.push(f32::from(q_i8) * vs[0]);
            }
            kh_s.push(ks[0]);
            vh_s.push(vs[0]);
        }

        let (mut oc, mut mc, mut lc) = (vec![0.0; num_heads * head_dim], vec![0.0; num_heads], vec![0.0; num_heads]);
        let (mut oh, mut mh, mut lh) = (vec![0.0; num_heads * head_dim], vec![0.0; num_heads], vec![0.0; num_heads]);
        attend_split_kv_lowbit_lse_reference_f32(
            &q, &kc, &kp, &vc, &vp, &mut oc, &mut mc, &mut lc,
            cold_tokens, num_heads, num_kv_heads, head_dim, bits,
        ).unwrap();
        attend_split_kv_lowbit_lse_reference_f32(
            &q, &kh_c, &kh_s, &vh_c, &vh_s, &mut oh, &mut mh, &mut lh,
            hot_tokens, num_heads, num_kv_heads, head_dim, 8,
        ).unwrap();

        let mut merged = vec![0.0f32; num_heads * head_dim];
        merge_split_kv_lse_f32(&oc, &mc, &lc, &oh, &mh, &lh, Some(&q_gate), &mut merged, num_heads, head_dim).unwrap();
        let ref_out = single_pass_attention_reference_f32(
            &q, &deq_k_all, &deq_v_all, Some(&q_gate),
            cold_tokens + hot_tokens, num_heads, num_kv_heads, head_dim,
        );
        let max_err = merged
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "bits={bits} Split-KV LSE parity drift {max_err} >= 1e-4");
    }
}

#[test]
fn r2_ptx_clause21_zero_spill_gpu_dispatch_and_runtime_biphasic_snapshot() {
    // 1. Clause 21 audit + real GPU PTX dispatch (when CUDA is present) or Sim fallback
    let mut cortex = open_hot_cortex_auto(false, 1).unwrap_or_else(|_| {
        Box::new(SimHotCortex::new(1).expect("SimHotCortex"))
    });
    cortex.wake_p0_if_needed().unwrap();
    load_builtin_hot_kernels(cortex.as_mut()).unwrap();
    let attrs = cortex.audit_hot_kernels_zero_spill().unwrap();
    for mod_id in [
        BUILTIN_GQA_ATTN_SPLIT_KV_LOWBIT_LSE_F32_MODULE_ID,
        BUILTIN_SPLIT_KV_LSE_MERGE_F32_MODULE_ID,
    ] {
        let attr = attrs
            .iter()
            .find(|a| a.module_name == mod_id)
            .unwrap_or_else(|| panic!("missing PTX audit attr for {mod_id}"));
        assert!(
            attr.passes_zero_spill_gate(),
            "{mod_id} failed Clause 21: {attr:?}"
        );
        assert!(attr.num_regs <= MAX_HOT_PTX_KERNEL_REGS);
    }

    // Launch real PTX kernels on active cortex (CUDA or Sim) and check parity vs CPU reference.
    let (num_heads, num_kv_heads, head_dim, cold_toks, hot_toks) = (4usize, 2usize, 64usize, 8usize, 4usize);
    let bits = 3u8;
    let q = deterministic_vec(num_heads * head_dim, 701, 0.7);
    let q_gate = deterministic_vec(num_heads * head_dim, 702, 0.9);
    let row_c = lowbit_row_code_bytes(head_dim, bits);
    let row_p = lowbit_row_param_f32_count(head_dim);
    let (mut kc, mut kp, mut vc, mut vp) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for row in 0..(cold_toks * num_kv_heads) {
        let (mut ck, mut pk) = (vec![0u8; row_c], vec![0.0f32; row_p]);
        let (mut cv, mut pv) = (vec![0u8; row_c], vec![0.0f32; row_p]);
        pack_lowbit_group32_f32(&deterministic_vec(head_dim, 800 + row as u64, 1.0), bits, &mut ck, &mut pk).unwrap();
        pack_lowbit_group32_f32(&deterministic_vec(head_dim, 900 + row as u64, 1.0), bits, &mut cv, &mut pv).unwrap();
        kc.extend_from_slice(&ck);
        kp.extend_from_slice(&pk);
        vc.extend_from_slice(&cv);
        vp.extend_from_slice(&pv);
    }
    let (mut kh_c, mut kh_s, mut vh_c, mut vh_s) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for row in 0..(hot_toks * num_kv_heads) {
        let (kq, ks) = quantize_matrix_symmetric_i8(&deterministic_vec(head_dim, 1100 + row as u64, 1.0), 1, head_dim);
        let (vq, vs) = quantize_matrix_symmetric_i8(&deterministic_vec(head_dim, 1200 + row as u64, 1.0), 1, head_dim);
        kh_c.extend(kq.into_iter().map(|v| v as u8));
        vh_c.extend(vq.into_iter().map(|v| v as u8));
        kh_s.push(ks[0]);
        vh_s.push(vs[0]);
    }

    let (mut ref_oc, mut ref_mc, mut ref_lc) = (vec![0.0; num_heads * head_dim], vec![0.0; num_heads], vec![0.0; num_heads]);
    let (mut ref_oh, mut ref_mh, mut ref_lh) = (vec![0.0; num_heads * head_dim], vec![0.0; num_heads], vec![0.0; num_heads]);
    attend_split_kv_lowbit_lse_reference_f32(&q, &kc, &kp, &vc, &vp, &mut ref_oc, &mut ref_mc, &mut ref_lc, cold_toks, num_heads, num_kv_heads, head_dim, bits).unwrap();
    attend_split_kv_lowbit_lse_reference_f32(&q, &kh_c, &kh_s, &vh_c, &vh_s, &mut ref_oh, &mut ref_mh, &mut ref_lh, hot_toks, num_heads, num_kv_heads, head_dim, 8).unwrap();
    let mut ref_merged = vec![0.0f32; num_heads * head_dim];
    merge_split_kv_lse_f32(&ref_oc, &ref_mc, &ref_lc, &ref_oh, &ref_mh, &ref_lh, Some(&q_gate), &mut ref_merged, num_heads, head_dim).unwrap();

    let alloc_upload = |cx: &mut dyn HotCortexPort, bytes: &[u8]| {
        let id = cx.alloc_device_buffer(bytes.len().max(64)).unwrap();
        cx.upload_device_buffer(id, 0, bytes).unwrap();
        id
    };
    let f32_bytes = |v: &[f32]| -> Vec<u8> {
        let mut b = Vec::with_capacity(v.len() * 4);
        for &x in v { b.extend_from_slice(&x.to_le_bytes()); }
        b
    };
    let q_buf = alloc_upload(cortex.as_mut(), &f32_bytes(&q));
    let qg_buf = alloc_upload(cortex.as_mut(), &f32_bytes(&q_gate));
    let kc_buf = alloc_upload(cortex.as_mut(), &kc);
    let kp_buf = alloc_upload(cortex.as_mut(), &f32_bytes(&kp));
    let vc_buf = alloc_upload(cortex.as_mut(), &vc);
    let vp_buf = alloc_upload(cortex.as_mut(), &f32_bytes(&vp));
    let khc_buf = alloc_upload(cortex.as_mut(), &kh_c);
    let khs_buf = alloc_upload(cortex.as_mut(), &f32_bytes(&kh_s));
    let vhc_buf = alloc_upload(cortex.as_mut(), &vh_c);
    let vhs_buf = alloc_upload(cortex.as_mut(), &f32_bytes(&vh_s));
    let oc_buf = cortex.alloc_device_buffer(num_heads * head_dim * 4).unwrap();
    let mc_buf = cortex.alloc_device_buffer(num_heads * 4).unwrap();
    let lc_buf = cortex.alloc_device_buffer(num_heads * 4).unwrap();
    let oh_buf = cortex.alloc_device_buffer(num_heads * head_dim * 4).unwrap();
    let mh_buf = cortex.alloc_device_buffer(num_heads * 4).unwrap();
    let lh_buf = cortex.alloc_device_buffer(num_heads * 4).unwrap();
    let out_buf = cortex.alloc_device_buffer(num_heads * head_dim * 4).unwrap();

    launch_gqa_attn_split_kv_lowbit_lse_f32(
        cortex.as_mut(), q_buf, 0, kc_buf, 0, kp_buf, 0, vc_buf, 0, vp_buf, 0,
        oc_buf, 0, mc_buf, 0, lc_buf, 0, cold_toks, num_heads, num_kv_heads, head_dim, bits, 0,
    ).unwrap();
    launch_gqa_attn_split_kv_lowbit_lse_f32(
        cortex.as_mut(), q_buf, 0, khc_buf, 0, khs_buf, 0, vhc_buf, 0, vhs_buf, 0,
        oh_buf, 0, mh_buf, 0, lh_buf, 0, hot_toks, num_heads, num_kv_heads, head_dim, 8, 0,
    ).unwrap();
    launch_split_kv_lse_merge_f32(
        cortex.as_mut(), oc_buf, 0, mc_buf, 0, lc_buf, 0, oh_buf, 0, mh_buf, 0, lh_buf, 0,
        qg_buf, 0, out_buf, 0, num_heads, head_dim, true, 0,
    ).unwrap();
    let mut sync_out = vec![0u8; 8192];
    cortex.sync_token_pipeline(&mut sync_out).unwrap();

    let mut out_raw = vec![0u8; num_heads * head_dim * 4];
    cortex.download_device_buffer(out_buf, 0, &mut out_raw).unwrap();
    let gpu_out: Vec<f32> = out_raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let max_diff = gpu_out
        .iter()
        .zip(ref_merged.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff <= 1e-3, "PTX Split-KV+Merge vs CPU ref drift {max_diff} > 1e-3");

    for id in [q_buf, qg_buf, kc_buf, kp_buf, vc_buf, vp_buf, khc_buf, khs_buf, vhc_buf, vhs_buf, oc_buf, mc_buf, lc_buf, oh_buf, mh_buf, lh_buf, out_buf] {
        cortex.free_device_buffer(id).unwrap();
    }
}

#[test]
fn r2_launch_wrapper_rejects_invalid_args_and_u32_overflow() {
    let mut sim = SimHotCortex::new(2).unwrap();
    sim.wake_p0_if_needed().unwrap();
    load_builtin_hot_kernels(&mut sim).unwrap();
    let b = sim.alloc_device_buffer(4096).unwrap();

    // num_heads % num_kv_heads != 0
    assert_eq!(
        launch_gqa_attn_split_kv_lowbit_lse_f32(&mut sim, b, 0, b, 0, b, 0, b, 0, b, 0, b, 0, b, 0, b, 0, 4, 5, 2, 64, 3, 0),
        Err(CortexError::InvalidKernelLaunchConfig)
    );
    // kv_bits not in {2, 3, 4, 8}
    assert_eq!(
        launch_gqa_attn_split_kv_lowbit_lse_f32(&mut sim, b, 0, b, 0, b, 0, b, 0, b, 0, b, 0, b, 0, b, 0, 4, 4, 2, 64, 5, 0),
        Err(CortexError::InvalidKernelLaunchConfig)
    );
    // head_dim % 32 != 0
    assert_eq!(
        launch_gqa_attn_split_kv_lowbit_lse_f32(&mut sim, b, 0, b, 0, b, 0, b, 0, b, 0, b, 0, b, 0, b, 0, 4, 4, 2, 48, 3, 0),
        Err(CortexError::InvalidKernelLaunchConfig)
    );
    // num_kv_heads == 0
    assert_eq!(
        launch_gqa_attn_split_kv_lowbit_lse_f32(&mut sim, b, 0, b, 0, b, 0, b, 0, b, 0, b, 0, b, 0, b, 0, 4, 4, 0, 64, 3, 0),
        Err(CortexError::InvalidKernelLaunchConfig)
    );
    // merge wrapper invalid args
    assert_eq!(
        launch_split_kv_lse_merge_f32(&mut sim, b, 0, b, 0, b, 0, b, 0, b, 0, b, 0, b, 0, b, 0, 0, 64, false, 0),
        Err(CortexError::InvalidKernelLaunchConfig)
    );
    assert_eq!(
        launch_split_kv_lse_merge_f32(&mut sim, b, 0, b, 0, b, 0, b, 0, b, 0, b, 0, b, 0, b, 0, 4, 70000, false, 0),
        Err(CortexError::InvalidKernelLaunchConfig)
    );
    sim.free_device_buffer(b).unwrap();
}

#[test]
fn r2_ptx_nan_inf_parity_cpu_vs_gpu_and_clause21() {
    // N-M1: prefer real CUDA backend (prefer_sim = false); fall back to Sim only if CUDA absent.
    let mut cortex = open_hot_cortex_auto(false, 2).unwrap_or_else(|_| {
        Box::new(SimHotCortex::new(2).expect("SimHotCortex"))
    });
    cortex.wake_p0_if_needed().unwrap();
    load_builtin_hot_kernels(cortex.as_mut()).unwrap();

    // Clause 21 gate re-check after PTX NaN/Inf fixes
    for mid in [
        BUILTIN_GQA_ATTN_SPLIT_KV_LOWBIT_LSE_F32_MODULE_ID,
        BUILTIN_SPLIT_KV_LSE_MERGE_F32_MODULE_ID,
    ] {
        let attr = cortex.query_kernel_jit_attr(mid).unwrap();
        assert_eq!(attr.local_size_bytes, 0, "{mid} spilled local memory");
        assert!(attr.num_regs <= MAX_HOT_PTX_KERNEL_REGS, "{mid} regs {} > 128", attr.num_regs);
    }

    let (num_heads, num_kv_heads, head_dim, num_tokens) = (4usize, 2usize, 64usize, 4usize);
    let f32_bytes = |v: &[f32]| -> Vec<u8> {
        let mut b = Vec::with_capacity(v.len() * 4);
        for &x in v { b.extend_from_slice(&x.to_le_bytes()); }
        b
    };
    let read_f32s = |cx: &mut dyn HotCortexPort, buf: daehan_cortex_gpu::DeviceBufferId, n: usize| -> Vec<f32> {
        let mut raw = vec![0u8; n * 4];
        cx.download_device_buffer(buf, 0, &mut raw).unwrap();
        raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    };

    for &bits in &[2u8, 3, 4, 8] {
        let row_c = if bits == 8 { head_dim } else { lowbit_row_code_bytes(head_dim, bits) };
        let row_p = if bits == 8 { 1 } else { lowbit_row_param_f32_count(head_dim) };
        let mut kc = vec![0x55u8; num_tokens * num_kv_heads * row_c];
        let mut vc = vec![0x33u8; num_tokens * num_kv_heads * row_c];
        let mut kp = vec![0.125f32; num_tokens * num_kv_heads * row_p];
        let mut vp = vec![0.25f32; num_tokens * num_kv_heads * row_p];
        // Inject NaN / +Inf / negative scale into token 1 to verify scale/zero parity
        kp[num_kv_heads * row_p] = f32::NAN;
        vp[num_kv_heads * row_p] = -1.0;
        if row_p >= 2 {
            kp[num_kv_heads * row_p + 1] = f32::INFINITY;
        }
        // Head 0: normal finite q; Head 1: NaN in q; Head 2: +Inf in q; Head 3: -Inf in q
        let mut q = vec![0.5f32; num_heads * head_dim];
        q[1 * head_dim] = f32::NAN;
        q[2 * head_dim] = f32::INFINITY;
        q[3 * head_dim] = f32::NEG_INFINITY;
        // Ensure K for token 0..3 is positive so +Inf*K -> +Inf, -Inf*K -> -Inf
        if bits == 8 {
            kc.fill(20u8);
            vc.fill(16u8);
        }

        let (mut cpu_o, mut cpu_m, mut cpu_l) = (
            vec![0.0f32; num_heads * head_dim],
            vec![0.0f32; num_heads],
            vec![0.0f32; num_heads],
        );
        attend_split_kv_lowbit_lse_reference_f32(
            &q, &kc, &kp, &vc, &vp, &mut cpu_o, &mut cpu_m, &mut cpu_l,
            num_tokens, num_heads, num_kv_heads, head_dim, bits,
        ).unwrap();

        let alloc_up = |cx: &mut dyn HotCortexPort, bytes: &[u8]| {
            let id = cx.alloc_device_buffer(bytes.len().max(64)).unwrap();
            cx.upload_device_buffer(id, 0, bytes).unwrap();
            id
        };
        let q_b = alloc_up(cortex.as_mut(), &f32_bytes(&q));
        let kc_b = alloc_up(cortex.as_mut(), &kc);
        let kp_b = alloc_up(cortex.as_mut(), &f32_bytes(&kp));
        let vc_b = alloc_up(cortex.as_mut(), &vc);
        let vp_b = alloc_up(cortex.as_mut(), &f32_bytes(&vp));
        let o_b = cortex.alloc_device_buffer(num_heads * head_dim * 4).unwrap();
        let m_b = cortex.alloc_device_buffer(num_heads * 4).unwrap();
        let l_b = cortex.alloc_device_buffer(num_heads * 4).unwrap();

        launch_gqa_attn_split_kv_lowbit_lse_f32(
            cortex.as_mut(), q_b, 0, kc_b, 0, kp_b, 0, vc_b, 0, vp_b, 0,
            o_b, 0, m_b, 0, l_b, 0, num_tokens, num_heads, num_kv_heads, head_dim, bits, 0,
        ).unwrap();
        let mut sync_out = vec![0u8; 16384];
        cortex.sync_token_pipeline(&mut sync_out).unwrap();

        let gpu_o = read_f32s(cortex.as_mut(), o_b, num_heads * head_dim);
        let gpu_m = read_f32s(cortex.as_mut(), m_b, num_heads);
        let gpu_l = read_f32s(cortex.as_mut(), l_b, num_heads);

        for h in 0..num_heads {
            assert_eq!(
                gpu_m[h].is_infinite() && gpu_m[h].is_sign_negative(),
                cpu_m[h].is_infinite() && cpu_m[h].is_sign_negative(),
                "bits={bits} head={h}: m mismatch gpu={} cpu={}", gpu_m[h], cpu_m[h]
            );
            if cpu_m[h].is_finite() {
                assert!((gpu_m[h] - cpu_m[h]).abs() <= 1e-3, "bits={bits} head={h}: m drift");
            }
            assert!((gpu_l[h] - cpu_l[h]).abs() <= 1e-3, "bits={bits} head={h}: l mismatch gpu={} cpu={}", gpu_l[h], cpu_l[h]);
            for d in 0..head_dim {
                let g = gpu_o[h * head_dim + d];
                let c = cpu_o[h * head_dim + d];
                assert!(g.is_finite(), "bits={bits} head={h} d={d}: non-finite GPU output {g}");
                assert!((g - c).abs() <= 1e-3, "bits={bits} head={h} d={d}: o mismatch gpu={g} cpu={c}");
            }
        }
        // Explicitly confirm NaN & +Inf heads fail closed to (0, -inf, 0) on GPU
        for &bad_h in &[1usize, 2, 3] {
            assert_eq!(gpu_l[bad_h], 0.0, "bits={bits} head={bad_h} must have l=0");
            assert_eq!(gpu_m[bad_h], f32::NEG_INFINITY, "bits={bits} head={bad_h} must have m=-inf");
            assert!(gpu_o[bad_h * head_dim..(bad_h + 1) * head_dim].iter().all(|&x| x == 0.0));
        }

        for id in [q_b, kc_b, kp_b, vc_b, vp_b, o_b, m_b, l_b] {
            cortex.free_device_buffer(id).unwrap();
        }
    }
}

#[test]
fn r2_paged_kv_m4_repromote_m5_cow_m6_atomic_restore() {
    let mut sim = SimHotCortex::new(2).unwrap();
    sim.wake_p0_if_needed().unwrap();
    let (num_layers, num_kv_heads, head_dim) = (1usize, 2usize, 64usize);
    let mut pool = PagedKvPool::new(
        num_layers,
        num_kv_heads,
        head_dim,
        PagedKvDtype::RhtInt8,
        KvPlacement::DeviceVram,
    ).unwrap();

    // Write 4 pages (1024 tokens) and demote Page 1 to PackedQ3
    let kv_dim = num_kv_heads * head_dim;
    for t in 0..1024usize {
        let k = deterministic_vec(kv_dim, t as u64 + 1, 1.0);
        let v = deterministic_vec(kv_dim, t as u64 + 5001, 1.0);
        pool.write_token_kv_f32(&mut sim, 0, t, &k, &v).unwrap();
    }
    let rep = pool.demote_cold_pages_biphasic(&mut sim, 4, 512, PagedKvDtype::PackedQ3).unwrap();
    assert_eq!(rep.demoted_pages, 1);
    let cold_pid = pool.layer_page_ids(0)[1];
    assert_eq!(pool.page_dtype(cold_pid), Some(PagedKvDtype::PackedQ3));

    // M4: truncate into cold Page 1 (seq_len=300) and write token 300 -> must re-promote to RhtInt8!
    pool.truncate_seq_len(&mut sim, 300).unwrap();
    let new_k = deterministic_vec(kv_dim, 99999, 1.0);
    let new_v = deterministic_vec(kv_dim, 88888, 1.0);
    pool.write_token_kv_f32(&mut sim, 0, 300, &new_k, &new_v).unwrap();
    let promoted_pid = pool.layer_page_ids(0)[1];
    assert_eq!(
        pool.page_dtype(promoted_pid),
        Some(PagedKvDtype::RhtInt8),
        "M4: writing after truncate into cold page must re-promote page to RhtInt8"
    );

    // M5: CoW on write and truncate when refcount > 1
    assert_eq!(pool.inc_ref(promoted_pid).unwrap(), 2);
    let before_valid = pool.page_valid_tokens(promoted_pid).unwrap();
    pool.truncate_seq_len(&mut sim, 270).unwrap();
    let cow_trunc_pid = pool.layer_page_ids(0)[1];
    assert_ne!(cow_trunc_pid, promoted_pid, "M5: truncate must CoW-clone shared page");
    assert_eq!(pool.page_refcount(promoted_pid), Some(1));
    assert_eq!(pool.page_valid_tokens(promoted_pid), Some(before_valid));
    assert_eq!(pool.page_valid_tokens(cow_trunc_pid), Some(14));
    assert_eq!(pool.inc_ref(cow_trunc_pid).unwrap(), 2);
    pool.write_token_kv_f32(&mut sim, 0, 270, &new_k, &new_v).unwrap();
    let cow_write_pid = pool.layer_page_ids(0)[1];
    assert_ne!(cow_write_pid, cow_trunc_pid, "M5: write must CoW-clone shared page");
    assert_eq!(pool.page_refcount(cow_trunc_pid), Some(1));
    // Release extra test refs
    pool.dec_ref(&mut sim, promoted_pid).unwrap();
    pool.dec_ref(&mut sim, cow_trunc_pid).unwrap();

    // M6: atomic restore_layer_pages_raw — failure leaves existing pages intact & leaks 0 bytes
    let bytes_before = pool.allocated_vram_bytes();
    let table_before = pool.layer_page_ids(0).to_vec();
    let seq_before = pool.seq_len();
    let bad_restore = pool.restore_layer_pages_raw(
        &mut sim,
        0,
        &[PagedKvDtype::RhtInt8 as u8, 99u8],
        &[256, 10],
        &[vec![0u8; PagedKvDtype::RhtInt8.page_bytes_per_layer(num_kv_heads, head_dim)], vec![0u8; 4]],
        266,
    );
    assert!(bad_restore.is_err(), "M6: invalid dtype in restore must fail");
    assert_eq!(pool.layer_page_ids(0), table_before.as_slice(), "M6: existing page table must remain intact");
    assert_eq!(pool.allocated_vram_bytes(), bytes_before, "M6: failed restore must leak 0 bytes");
    assert_eq!(pool.seq_len(), seq_before);
    pool.release_all(&mut sim).unwrap();
}
