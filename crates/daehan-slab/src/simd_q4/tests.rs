// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unit and cross-tier 0-ULP parity tests for `simd_q4`, including explicit non-finite
//! (`f32::NAN`, `f32::INFINITY`, `f32::NEG_INFINITY`) and empty-slice boundary guards.

use daehan_contract::{
    crc32c, ColdExpertQ4FfnHeader, WeightQuantKind, IQ4_XS_CANONICAL_2048_512_EXPERT_BYTES,
    IQ4_XS_SLOTS_PER_64MIB_CHUNK, IQ4_XS_SUPERBLOCK_BYTES, Q4_EXPERT_CACHE_CHUNK_BYTES,
    Q4_K_CANONICAL_2048_512_EXPERT_BYTES, Q4_K_SLOTS_PER_64MIB_CHUNK, Q4_K_SUPERBLOCK_BYTES,
    Q4_SUPERBLOCK_WEIGHTS,
};
use daehan_core::{f64_to_f16_clamped_bits, quantize_row_symmetric_i8};

use crate::simd_avx2::{
    try_iq4_xs_block_weighted_dot_avx2, try_iq4_xs_row_dot_q24_40_avx2,
    try_q4_k_block_weighted_dots_avx2, try_q4_k_row_dot_q24_40_avx2, SimdLutBackend,
};
use crate::simd_avx512::{
    try_iq4_xs_block_weighted_dot_avx512, try_iq4_xs_row_dot_q24_40_avx512,
    try_q4_k_block_weighted_dots_avx512, try_q4_k_row_dot_q24_40_avx512,
};

use super::*;

struct XorShift64(u64);
impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f32_unit(&mut self) -> f32 {
        let u = (self.next_u64() & 0xFFFF) as f32 / 32768.0;
        u - 1.0
    }
}

#[test]
fn test_q4_block_geometry_and_64mib_chunk_slot_density() {
    assert_eq!(IQ4_XS_SUPERBLOCK_BYTES, 136);
    assert_eq!(Q4_K_SUPERBLOCK_BYTES, 144);
    assert_eq!(Q4_SUPERBLOCK_WEIGHTS, 256);

    let hdr_iq4 = ColdExpertQ4FfnHeader::canonical_layout(2048, 512, WeightQuantKind::Iq4Xs)
        .expect("IQ4_XS 2048x512 layout");
    assert_eq!(
        hdr_iq4.total_payload_bytes as usize,
        IQ4_XS_CANONICAL_2048_512_EXPERT_BYTES
    );
    assert_eq!(
        Q4_EXPERT_CACHE_CHUNK_BYTES / (hdr_iq4.total_payload_bytes as usize),
        IQ4_XS_SLOTS_PER_64MIB_CHUNK
    );
    assert_eq!(IQ4_XS_SLOTS_PER_64MIB_CHUNK, 40);

    let hdr_q4k = ColdExpertQ4FfnHeader::canonical_layout(2048, 512, WeightQuantKind::Q4K)
        .expect("Q4_K 2048x512 layout");
    assert_eq!(
        hdr_q4k.total_payload_bytes as usize,
        Q4_K_CANONICAL_2048_512_EXPERT_BYTES
    );
    assert_eq!(
        Q4_EXPERT_CACHE_CHUNK_BYTES / (hdr_q4k.total_payload_bytes as usize),
        Q4_K_SLOTS_PER_64MIB_CHUNK
    );
    assert_eq!(Q4_K_SLOTS_PER_64MIB_CHUNK, 37);
}

#[test]
fn test_iq4_xs_and_q4_k_quantize_dequantize_roundtrip_fidelity() {
    let mut rng = XorShift64(0x9E37_79B9_7F4A_7C15);
    let mut src = [0.0f32; 256];
    for (i, slot) in src.iter_mut().enumerate() {
        // Varying sub-block magnitudes to exercise all 8 sub-scales and mins.
        let sub_amp = 0.05 * ((i / 32) as f32 + 1.0);
        *slot = rng.next_f32_unit() * sub_amp;
    }

    let mut iq4_blk = [0u8; IQ4_XS_SUPERBLOCK_BYTES];
    let mut iq4_deq = [0.0f32; 256];
    iq4_xs_quantize_block_256(&src, &mut iq4_blk);
    iq4_xs_dequantize_block_256(&iq4_blk, &mut iq4_deq);

    let mut q4k_blk = [0u8; Q4_K_SUPERBLOCK_BYTES];
    let mut q4k_deq = [0.0f32; 256];
    q4_k_quantize_block_256(&src, &mut q4k_blk);
    q4_k_dequantize_block_256(&q4k_blk, &mut q4k_deq);

    let cosine = |a: &[f32; 256], b: &[f32; 256]| -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for i in 0..256 {
            dot += f64::from(a[i]) * f64::from(b[i]);
            na += f64::from(a[i]) * f64::from(a[i]);
            nb += f64::from(b[i]) * f64::from(b[i]);
        }
        dot / (na.sqrt() * nb.sqrt())
    };

    let cos_iq4 = cosine(&src, &iq4_deq);
    let cos_q4k = cosine(&src, &q4k_deq);
    assert!(cos_iq4 > 0.990, "IQ4_XS roundtrip cosine too low: {cos_iq4}");
    assert!(cos_q4k > 0.995, "Q4_K roundtrip cosine too low: {cos_q4k}");
}

#[test]
fn test_scalar_vs_avx2_vs_avx512_zero_lsb_q24_40_parity_randomized_and_adversarial() {
    let disp = Q4SimdDispatcher::new();
    let mut rng = XorShift64(0xCAFE_BABE_1337_2026);

    // 1. Adversarial single-block tests: extreme activations (-128 / +127), extreme sub-scales,
    //    subnormal f16 scales, and maximum LUT centroid magnitudes.
    let adversarial_x: [[i8; 256]; 4] = [
        [-128i8; 256],
        [127i8; 256],
        core::array::from_fn(|i| if i % 2 == 0 { -128 } else { 127 }),
        core::array::from_fn(|i| ((i as i32 * 37 - 128) & 0xFF) as i8),
    ];
    let adversarial_f16_scales: [u16; 6] = [
        0x0000, // +0.0
        0x0001, // smallest positive subnormal f16
        0x8001, // smallest negative subnormal f16
        0x3C00, // 1.0
        0xBC00, // -1.0
        0x7BFF, // max finite f16 (65504.0)
    ];

    for &d_bits in &adversarial_f16_scales {
        for x in &adversarial_x {
            // Adversarial IQ4_XS block: sc = -32 (ls = 0) and +31 (ls = 63), all nibbles 0 (-127) and 15 (+113).
            let mut iq4_blk = [0u8; 136];
            iq4_blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
            iq4_blk[2..4].copy_from_slice(&0xF00Fu16.to_le_bytes());
            iq4_blk[4..8].copy_from_slice(&[0x0F, 0xF0, 0xFF, 0x00]);
            for (k, b) in iq4_blk[8..136].iter_mut().enumerate() {
                *b = if k % 3 == 0 {
                    0x00
                } else if k % 3 == 1 {
                    0xFF
                } else {
                    0xF0
                };
            }

            let scalar_dot = iq4_xs_block_weighted_dot_scalar(&iq4_blk, x);
            if let Some(avx2_dot) = try_iq4_xs_block_weighted_dot_avx2(&iq4_blk, x) {
                assert_eq!(avx2_dot, scalar_dot, "IQ4_XS AVX2 block dot drift");
            }
            if let Some(avx512_dot) = try_iq4_xs_block_weighted_dot_avx512(&iq4_blk, x) {
                assert_eq!(avx512_dot, scalar_dot, "IQ4_XS AVX-512 block dot drift");
            }

            let scalar_q24 = iq4_xs_row_dot_q24_40_scalar(&iq4_blk, x, 0.03125, F16_ONE_BITS);
            if let Some(avx2_q24) =
                try_iq4_xs_row_dot_q24_40_avx2(&iq4_blk, x, 0.03125, F16_ONE_BITS)
            {
                assert_eq!(avx2_q24, scalar_q24, "IQ4_XS AVX2 Q24.40 LSB drift");
            }
            if let Some(avx512_q24) =
                try_iq4_xs_row_dot_q24_40_avx512(&iq4_blk, x, 0.03125, F16_ONE_BITS)
            {
                assert_eq!(avx512_q24, scalar_q24, "IQ4_XS AVX-512 Q24.40 LSB drift");
            }

            // Adversarial Q4_K block: max sc=63, max m=63, nibbles=0xFF (15, 15).
            let mut q4k_blk = [0u8; 144];
            q4k_blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
            q4k_blk[2..4].copy_from_slice(&(d_bits ^ 0x8000).to_le_bytes());
            q4k_blk[4..16].fill(0xFF);
            q4k_blk[16..144].fill(0xFF);

            let scalar_dots = q4_k_block_weighted_dots_scalar(&q4k_blk, x);
            if let Some(avx2_dots) = try_q4_k_block_weighted_dots_avx2(&q4k_blk, x) {
                assert_eq!(avx2_dots, scalar_dots, "Q4_K AVX2 block dots drift");
            }
            if let Some(avx512_dots) = try_q4_k_block_weighted_dots_avx512(&q4k_blk, x) {
                assert_eq!(avx512_dots, scalar_dots, "Q4_K AVX-512 block dots drift");
            }

            let scalar_q24_k = q4_k_row_dot_q24_40_scalar(&q4k_blk, x, 0.03125, F16_ONE_BITS);
            if let Some(avx2_q24_k) =
                try_q4_k_row_dot_q24_40_avx2(&q4k_blk, x, 0.03125, F16_ONE_BITS)
            {
                assert_eq!(avx2_q24_k, scalar_q24_k, "Q4_K AVX2 Q24.40 LSB drift");
            }
            if let Some(avx512_q24_k) =
                try_q4_k_row_dot_q24_40_avx512(&q4k_blk, x, 0.03125, F16_ONE_BITS)
            {
                assert_eq!(avx512_q24_k, scalar_q24_k, "Q4_K AVX-512 Q24.40 LSB drift");
            }
        }
    }

    // 2. Randomized multi-block rows across cols = 256, 512, 1024, 2048.
    for &cols in &[256usize, 512, 1024, 2048] {
        for case in 0..16 {
            let weights: Vec<f32> = (0..cols).map(|_| rng.next_f32_unit() * 0.35).collect();
            let x_i8: Vec<i8> = (0..cols)
                .map(|_| (rng.next_u64() & 0xFF) as i8)
                .collect();
            let act_scale = 0.004 + (case as f32) * 0.0017;
            let rs_f16 = f64_to_f16_clamped_bits(0.75 + (case as f64) * 0.05);

            let iq4_row = iq4_xs_quantize_matrix(&weights, 1, cols).unwrap();
            let q4k_row = q4_k_quantize_matrix(&weights, 1, cols).unwrap();

            disp.set_force_scalar(true);
            disp.set_force_avx2_max(false);
            let (iq4_sc, b_sc) = disp.iq4_xs_row_dot_q24_40(&iq4_row, &x_i8, act_scale, rs_f16);
            let (q4k_sc, _) = disp.q4_k_row_dot_q24_40(&q4k_row, &x_i8, act_scale, rs_f16);
            assert_eq!(b_sc, SimdLutBackend::ScalarFallback);

            disp.set_force_scalar(false);
            disp.set_force_avx2_max(true);
            let (iq4_a2, b_a2) = disp.iq4_xs_row_dot_q24_40(&iq4_row, &x_i8, act_scale, rs_f16);
            let (q4k_a2, _) = disp.q4_k_row_dot_q24_40(&q4k_row, &x_i8, act_scale, rs_f16);
            if disp.avx2_available() {
                assert_eq!(b_a2, SimdLutBackend::Avx2);
            }
            assert_eq!(
                iq4_a2, iq4_sc,
                "IQ4_XS AVX2 vs Scalar 0-LSB mismatch at cols={cols} case={case}"
            );
            assert_eq!(
                q4k_a2, q4k_sc,
                "Q4_K AVX2 vs Scalar 0-LSB mismatch at cols={cols} case={case}"
            );

            disp.set_force_avx2_max(false);
            let (iq4_best, b_best) =
                disp.iq4_xs_row_dot_q24_40(&iq4_row, &x_i8, act_scale, rs_f16);
            let (q4k_best, _) = disp.q4_k_row_dot_q24_40(&q4k_row, &x_i8, act_scale, rs_f16);
            if disp.avx512_available() {
                assert_eq!(b_best, SimdLutBackend::Avx512VbmiVnni);
            }
            assert_eq!(
                iq4_best, iq4_sc,
                "IQ4_XS AVX-512 vs Scalar 0-LSB mismatch at cols={cols}"
            );
            assert_eq!(
                q4k_best, q4k_sc,
                "Q4_K AVX-512 vs Scalar 0-LSB mismatch at cols={cols}"
            );
        }
    }
}

#[test]
fn test_pack_and_eval_cold_expert_q4_ffn_bit_exact_across_tiers() {
    const H: usize = 256;
    const I: usize = 256;
    let mut rng = XorShift64(0x1234_ABCD_5678_EF01);
    let gate: Vec<f32> = (0..I * H).map(|_| rng.next_f32_unit() * 0.15).collect();
    let up: Vec<f32> = (0..I * H).map(|_| rng.next_f32_unit() * 0.15).collect();
    let down: Vec<f32> = (0..H * I).map(|_| rng.next_f32_unit() * 0.15).collect();
    let x_f32: Vec<f32> = (0..H).map(|i| ((i as f32) * 0.13).sin()).collect();
    let mut x_i8 = [0i8; H];
    let x_scale = quantize_row_symmetric_i8(&x_f32, &mut x_i8);

    let disp = Q4SimdDispatcher::new();
    for quant in [WeightQuantKind::Iq4Xs, WeightQuantKind::Q4K] {
        let (buf, crc) =
            pack_cold_expert_q4_ffn(H as u32, I as u32, quant, &gate, &up, &down).expect("pack Q4FF");
        assert_eq!(crc, crc32c(&buf));
        assert!(is_cold_expert_q4_ffn_slice(&buf));

        let mut sg = vec![0.0f32; I];
        let mut su = vec![0.0f32; I];
        let mut sa = vec![0i8; I];
        let mut out_sc = vec![0.0f32; H];
        let mut out_best = vec![0.0f32; H];

        disp.set_force_scalar(true);
        eval_cold_expert_q4_ffn_slice(
            &buf,
            &disp,
            &x_i8,
            x_scale,
            &mut sg,
            &mut su,
            &mut sa,
            &mut out_sc,
        )
        .expect("scalar Q4FF eval");

        disp.set_force_scalar(false);
        eval_cold_expert_q4_ffn_slice(
            &buf,
            &disp,
            &x_i8,
            x_scale,
            &mut sg,
            &mut su,
            &mut sa,
            &mut out_best,
        )
        .expect("SIMD Q4FF eval");

        assert_eq!(
            out_best.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            out_sc.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "Q4FF {quant:?} SIMD vs Scalar output must be 0-ULP bit-identical!"
        );
        assert!(out_best.iter().any(|&v| v.abs() > 1e-4));
    }
}

#[test]
fn test_q24_40_term_from_decoded_f16_i64_matches_i128_oracle() {
    let f16_cases: [u16; 10] = [
        0x0000, // +0.0
        0x8000, // -0.0
        0x0001, // min subnormal
        0x8001, // -min subnormal
        0x03FF, // max subnormal
        0x0400, // min normal
        0x3C00, // 1.0
        0xBC00, // -1.0
        0x7BFF, // 65504.0
        0xFBFF, // -65504.0
    ];
    let dot_cases: [i32; 9] = [
        0,
        1,
        -1,
        127,
        -128,
        1_048_575,
        -1_048_576,
        133_169_152,
        -133_169_152,
    ];
    for &dw in &f16_cases {
        let (dw_m, dw_e) = decode_f16_mant_exp(dw).unwrap();
        for &dx in &f16_cases {
            let (dx_m, dx_e) = decode_f16_mant_exp(dx).unwrap();
            for &dot in &dot_cases {
                let oracle = q24_40_term_from_f16_pair(i64::from(dot), dw, dx);
                let fast = q24_40_term_from_decoded_f16_i64(dot, dw_m, dw_e, dx_m, dx_e);
                assert_eq!(
                    fast, oracle,
                    "i64 fast Q24.40 mismatch for dot={dot}, dw={dw:#06x}, dx={dx:#06x}"
                );
            }
        }
    }
}

#[test]
fn test_multi_token_q8_sb_stripe_and_ffn_zero_lsb_parity_and_single_call_stats() {
    const H: usize = 512;
    const I: usize = 256;
    let mut rng = XorShift64(0xBEEF_2026_7777_4242);
    let gate: Vec<f32> = (0..I * H).map(|_| rng.next_f32_unit() * 0.25).collect();
    let up: Vec<f32> = (0..I * H).map(|_| rng.next_f32_unit() * 0.25).collect();
    let down: Vec<f32> = (0..H * I).map(|_| rng.next_f32_unit() * 0.25).collect();

    let x_q8_vecs: [Vec<Q8SuperBlock256>; 4] = core::array::from_fn(|m| {
        let x_f32: Vec<f32> = (0..H)
            .map(|c| (((c + m * 31) as f32) * 0.17).sin() * (0.5 + 0.3 * m as f32))
            .collect();
        let mut dst = vec![Q8SuperBlock256::default(); H / Q4_SUPERBLOCK_WEIGHTS];
        quantize_f32_slice_to_q8_sb_into(&x_f32, &mut dst).unwrap();
        dst
    });
    let x_refs: [&[Q8SuperBlock256]; 4] = core::array::from_fn(|m| x_q8_vecs[m].as_slice());

    let disp = Q4SimdDispatcher::new();
    for quant in [WeightQuantKind::Iq4Xs, WeightQuantKind::Q4K] {
        let (buf, _) =
            pack_cold_expert_q4_ffn(H as u32, I as u32, quant, &gate, &up, &down).unwrap();
        let hdr = decode_cold_expert_q4_header(&buf).unwrap();

        // 1. Verify row-level Q24.40 parity across Scalar / AVX2 / Best.
        let g_off = hdr.gate_blocks_offset as usize;
        let row_bytes = q4_packed_row_bytes(H, quant).unwrap();
        for r in [0usize, 1, 17, I - 1] {
            let row_sl = &buf[g_off + r * row_bytes..g_off + (r + 1) * row_bytes];
            disp.set_force_scalar(true);
            disp.set_force_avx2_max(false);
            let (q_sc, _) = disp.q4_row_dot_q8_sb_q24_40(quant, row_sl, x_refs[0]);

            disp.set_force_scalar(false);
            disp.set_force_avx2_max(true);
            let (q_a2, _) = disp.q4_row_dot_q8_sb_q24_40(quant, row_sl, x_refs[0]);
            assert_eq!(q_a2, q_sc, "{quant:?} AVX2 row Q24.40 drift at row={r}");

            disp.set_force_avx2_max(false);
            let (q_best, _) = disp.q4_row_dot_q8_sb_q24_40(quant, row_sl, x_refs[0]);
            assert_eq!(q_best, q_sc, "{quant:?} best-tier row Q24.40 drift at row={r}");
        }

        // 2. Verify multi-token row-stripe AND full Q4FF evaluation for M=1..4 & sparse masks.
        for &(m_width, mask) in &[
            (1usize, 0b0001u8),
            (2, 0b0011),
            (3, 0b0111),
            (4, 0b1111),
            (4, 0b1010),
            (4, 0b0101),
        ] {
            let mut sg_sc: [Vec<f32>; 4] = core::array::from_fn(|_| vec![0.0; I]);
            let mut su_sc: [Vec<f32>; 4] = core::array::from_fn(|_| vec![0.0; I]);
            let mut sm_sc: [Vec<Q8SuperBlock256>; 4] =
                core::array::from_fn(|_| vec![Q8SuperBlock256::default(); I / 256]);
            let mut out_sc: [Vec<f32>; 4] = core::array::from_fn(|_| vec![0.0; H]);

            disp.set_force_scalar(true);
            disp.set_force_avx2_max(false);
            eval_cold_expert_q4_ffn_slice_q8_sb_multi_token(
                &buf,
                &disp,
                m_width,
                mask,
                &x_refs[..m_width],
                &mut sg_sc,
                &mut su_sc,
                &mut sm_sc,
                &mut out_sc,
            )
            .unwrap();

            let mut sg_simd: [Vec<f32>; 4] = core::array::from_fn(|_| vec![0.0; I]);
            let mut su_simd: [Vec<f32>; 4] = core::array::from_fn(|_| vec![0.0; I]);
            let mut sm_simd: [Vec<Q8SuperBlock256>; 4] =
                core::array::from_fn(|_| vec![Q8SuperBlock256::default(); I / 256]);
            let mut out_simd: [Vec<f32>; 4] = core::array::from_fn(|_| vec![0.0; H]);

            disp.set_force_scalar(false);
            disp.set_force_avx2_max(false);
            let c_before = disp.avx512_calls() + disp.avx2_calls() + disp.scalar_calls();
            eval_cold_expert_q4_ffn_slice_q8_sb_multi_token(
                &buf,
                &disp,
                m_width,
                mask,
                &x_refs[..m_width],
                &mut sg_simd,
                &mut su_simd,
                &mut sm_simd,
                &mut out_simd,
            )
            .unwrap();
            let c_after = disp.avx512_calls() + disp.avx2_calls() + disp.scalar_calls();
            // Exactly 3 matrix calls (gate, up, down) — zero per-block atomics!
            assert_eq!(
                c_after - c_before,
                3,
                "expected 3 matrix-level counter updates (0 per-block atomics), got {}",
                c_after - c_before
            );

            for m in 0..m_width {
                if (mask & (1u8 << m)) == 0 {
                    continue;
                }
                assert_eq!(
                    out_simd[m].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    out_sc[m].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{quant:?} multi-token Q4FF mismatch for m_width={m_width} mask={mask:#b} m={m}"
                );
            }

            // Also test partial stripe [32..192) directly.
            let mut st_sc: [Vec<f32>; 4] = core::array::from_fn(|_| vec![0.0; 160]);
            let mut st_simd: [Vec<f32>; 4] = core::array::from_fn(|_| vec![0.0; 160]);
            disp.set_force_scalar(true);
            eval_cold_q4_rows_range_q8_sb_multi_token(
                &buf,
                quant,
                hdr.gate_blocks_offset,
                H,
                32,
                192,
                &disp,
                m_width,
                mask,
                &x_refs[..m_width],
                &mut st_sc,
            );
            disp.set_force_scalar(false);
            let s_before = disp.avx512_calls() + disp.avx2_calls() + disp.scalar_calls();
            eval_cold_q4_rows_range_q8_sb_multi_token(
                &buf,
                quant,
                hdr.gate_blocks_offset,
                H,
                32,
                192,
                &disp,
                m_width,
                mask,
                &x_refs[..m_width],
                &mut st_simd,
            );
            let s_after = disp.avx512_calls() + disp.avx2_calls() + disp.scalar_calls();
            assert_eq!(s_after - s_before, 1);
            for m in 0..m_width {
                if (mask & (1u8 << m)) == 0 {
                    continue;
                }
                assert_eq!(
                    st_simd[m].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    st_sc[m].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{quant:?} stripe [32..192) mismatch for m_width={m_width} mask={mask:#b} m={m}"
                );
            }
        }
    }
}

#[test]
fn test_q4_non_finite_and_empty_slice_boundary_guards() {
    // 1. IEEE-754 non-finite decoders must fail closed to None / 0.
    assert_eq!(decode_f32_mant_exp(f32::NAN), None);
    assert_eq!(decode_f32_mant_exp(f32::INFINITY), None);
    assert_eq!(decode_f32_mant_exp(f32::NEG_INFINITY), None);
    assert_eq!(decode_f16_mant_exp(0x7C00), None); // +Inf
    assert_eq!(decode_f16_mant_exp(0xFC00), None); // -Inf
    assert_eq!(decode_f16_mant_exp(0x7E00), None); // qNaN

    for bad_scale in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            q24_40_term_from_int_dot(1024, F16_ONE_BITS, F16_ONE_BITS, bad_scale),
            0
        );
    }

    // 2. Non-finite activations/weights in Q8SuperBlock256 / IQ4_XS / Q4_K quantizers sanitize to 0.
    let mut dirty = [0.0f32; Q4_SUPERBLOCK_WEIGHTS];
    dirty[0] = f32::NAN;
    dirty[1] = f32::INFINITY;
    dirty[2] = f32::NEG_INFINITY;
    let all_dirty_q8 = Q8SuperBlock256::quantize_from_f32(&dirty);
    assert_eq!(all_dirty_q8.d_f16_bits, 0);
    assert_eq!(all_dirty_q8.sub_sums, [0i32; 8]);

    dirty[3] = 1.5;
    dirty[4] = -0.75;
    let mixed_q8 = Q8SuperBlock256::quantize_from_f32(&dirty);
    assert_ne!(mixed_q8.d_f16_bits, 0);
    assert_eq!(mixed_q8.qs[0], 0);
    assert_eq!(mixed_q8.qs[1], 0);
    assert_eq!(mixed_q8.qs[2], 0);

    let mut iq4_blk = [0u8; IQ4_XS_SUPERBLOCK_BYTES];
    let mut iq4_deq = [0.0f32; Q4_SUPERBLOCK_WEIGHTS];
    iq4_xs_quantize_block_256(&dirty, &mut iq4_blk);
    iq4_xs_dequantize_block_256(&iq4_blk, &mut iq4_deq);
    assert!(iq4_deq.iter().all(|v| v.is_finite()));

    let mut q4k_blk = [0u8; Q4_K_SUPERBLOCK_BYTES];
    let mut q4k_deq = [0.0f32; Q4_SUPERBLOCK_WEIGHTS];
    q4_k_quantize_block_256(&dirty, &mut q4k_blk);
    q4_k_dequantize_block_256(&q4k_blk, &mut q4k_deq);
    assert!(q4k_deq.iter().all(|v| v.is_finite()));

    // 3. Non-finite act_scale and empty slices fail closed to 0 / Err.
    let ones_i8 = [1i8; Q4_SUPERBLOCK_WEIGHTS];
    for bad_scale in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            iq4_xs_row_dot_q24_40_scalar(&iq4_blk, &ones_i8, bad_scale, F16_ONE_BITS),
            0
        );
        assert_eq!(
            q4_k_row_dot_q24_40_scalar(&q4k_blk, &ones_i8, bad_scale, F16_ONE_BITS),
            0
        );
    }

    let mut empty_q8: [Q8SuperBlock256; 0] = [];
    assert!(quantize_f32_slice_to_q8_sb_into(&[], &mut empty_q8).is_err());
    assert_eq!(iq4_xs_row_dot_q24_40_scalar(&[], &[], 1.0, F16_ONE_BITS), 0);
    assert_eq!(q4_k_row_dot_q24_40_scalar(&[], &[], 1.0, F16_ONE_BITS), 0);
    assert!(!is_cold_expert_q4_ffn_slice(&[]));
    assert!(decode_cold_expert_q4_header(&[]).is_err());
    let mut empty_u8: [u8; 0] = [];
    assert!(q4_quantize_rows_into(&[], 0, 0, WeightQuantKind::Iq4Xs, &mut empty_u8).is_err());
}
