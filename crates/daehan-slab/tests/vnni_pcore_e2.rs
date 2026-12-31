// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unmocked E2-Spine tests for Intel Hybrid P-core max-frequency topology ranking (`aligned_arena`)
//! and `0`-LSB `AVX-VNNI` (`{vex} vpdpbusd`) == `AVX2` == `Scalar` parity (`simd_avx2`).

use daehan_contract::{IQ4_XS_SUPERBLOCK_BYTES, Q4_K_SUPERBLOCK_BYTES, Q4_SUPERBLOCK_WEIGHTS};
use daehan_core::{
    pack_trits_into, ternary_dot_i32, vq165_dot_packed_scalar_i32, vq165_gemv_scalar_f32,
    vq165_pack_row_into, vq165_packed_row_bytes,
};
use daehan_slab::aligned_arena::{
    apply_worker_thread_affinity_and_nice, default_physical_p_core_worker_count,
    discover_linux_physical_p_cores, parse_linux_cpu_list, pin_caller_thread_to_primary_p_core,
    rank_physical_p_cores_from_sysfs_inputs, AlignedArena,
};
use daehan_slab::simd_avx2::{
    host_supports_avx2, host_supports_avx2_vnni, sum_i8_x128_fast,
    try_iq4_xs_block_weighted_dot_avx2, try_iq4_xs_block_weighted_dot_avx2_vnni,
    try_iq4_xs_row_dot_q24_40_avx2, try_iq4_xs_row_dot_q24_40_avx2_vnni,
    try_iq4_xs_row_dot_q8_sb_q24_40_avx2, try_iq4_xs_row_dot_q8_sb_q24_40_avx2_vnni,
    try_q4_k_block_weighted_dots_avx2, try_q4_k_block_weighted_dots_avx2_vnni,
    try_q4_k_row_dot_q24_40_avx2, try_q4_k_row_dot_q24_40_avx2_vnni,
    try_q4_k_row_dot_q8_sb_q24_40_avx2, try_q4_k_row_dot_q8_sb_q24_40_avx2_vnni, SimdLutBackend,
    TernaryLutDispatcher, Vq165LutDispatcher,
};
use daehan_slab::simd_q4::{
    iq4_xs_block_weighted_dot_scalar, iq4_xs_quantize_block_256, iq4_xs_row_dot_q24_40_scalar,
    q4_k_block_weighted_dots_scalar, q4_k_quantize_block_256, q4_k_row_dot_q24_40_scalar,
    quantize_f32_slice_to_q8_sb_into, Q8SuperBlock256, F16_ONE_BITS,
};

struct Rng64(u64);
impl Rng64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

#[test]
fn test_hybrid_p_core_topology_parsing_smt_dedup_and_max_freq_ranking() {
    // 1. parse_linux_cpu_list handles ranges, singles, whitespace, duplicates, and >=1024 bounds
    assert_eq!(parse_linux_cpu_list("0-3, 8, 10, 2-4"), vec![0, 1, 2, 3, 4, 8, 10]);
    assert_eq!(parse_linux_cpu_list("  , 1024, 5-2, 7, 7 "), vec![7]);
    assert!(parse_linux_cpu_list("").is_empty());

    // 2. Intel Hybrid i7-13700K topology: P-cores 0-15 (8 physical w/ SMT), E-cores 16-23,
    //    Favored Turbo 3.0 cores 8 and 10 at 5.4 GHz (5400000 kHz), others at 5.3 GHz (5300000 kHz).
    let siblings: Vec<(usize, &str)> = vec![
        (0, "0,1"), (1, "0,1"), (2, "2,3"), (3, "2,3"),
        (4, "4,5"), (5, "4,5"), (6, "6,7"), (7, "6,7"),
        (8, "8,9"), (9, "8,9"), (10, "10,11"), (11, "10,11"),
        (12, "12,13"), (13, "12,13"), (14, "14,15"), (15, "14,15"),
    ];
    let freqs: Vec<(usize, u64)> = (0..16)
        .map(|c| (c, if matches!(c, 8 | 9 | 10 | 11) { 5_400_000 } else { 5_300_000 }))
        .collect();
    let ranked = rank_physical_p_cores_from_sysfs_inputs(
        Some("0-15"),
        Some("0-23"),
        Some("16-23"),
        &siblings,
        &freqs,
    );
    assert_eq!(ranked, vec![8, 10, 0, 2, 4, 6, 12, 14]);

    // 3. Fallback when /sys/devices/cpu_core/cpus is absent but /sys/devices/cpu_atom/cpus exists
    let ranked_atom_excl = rank_physical_p_cores_from_sysfs_inputs(
        None,
        Some("0-23"),
        Some("16-23"),
        &siblings,
        &freqs,
    );
    assert_eq!(ranked_atom_excl, vec![8, 10, 0, 2, 4, 6, 12, 14]);

    // 4. Non-hybrid AMD/Xeon SMT deduplication without cpu_core or cpu_atom
    let amd_sibs = [(0, "0,4"), (1, "1,5"), (2, "2,6"), (3, "3,7"), (4, "0,4"), (5, "1,5"), (6, "2,6"), (7, "3,7")];
    let amd_freqs = [(0, 4_500_000), (1, 4_700_000), (2, 4_500_000), (3, 4_700_000)];
    let ranked_amd = rank_physical_p_cores_from_sysfs_inputs(
        None,
        Some("0-7"),
        None,
        &amd_sibs,
        &amd_freqs,
    );
    assert_eq!(ranked_amd, vec![1, 3, 0, 2]);

    // 5. Runtime worker count clamping & RAII caller affinity guard
    assert_eq!(default_physical_p_core_worker_count(0), 1);
    assert_eq!(default_physical_p_core_worker_count(1), 1);
    let w8 = default_physical_p_core_worker_count(8);
    assert!((1..=8).contains(&w8));
    let discovered = discover_linux_physical_p_cores();
    #[cfg(not(target_os = "linux"))]
    assert!(discovered.is_empty());
    #[cfg(target_os = "linux")]
    assert!(!discovered.is_empty());

    let rep = apply_worker_thread_affinity_and_nice(0, w8);
    let guard = pin_caller_thread_to_primary_p_core();
    #[cfg(not(target_os = "linux"))]
    {
        assert_eq!(rep.pinned_cpu, None);
        assert_eq!(guard.pinned_cpu(), None);
        assert!(!guard.will_restore_on_drop());
    }
    #[cfg(target_os = "linux")]
    {
        let _ = (rep, guard.pinned_cpu(), guard.will_restore_on_drop());
    }
    drop(guard);
}

#[test]
fn test_avx_vnni_vs_avx2_vs_scalar_zero_lsb_parity_ternary_and_vq165() {
    let mut rng = Rng64(0x2026_38B1_CAFE_1234);

    // 1. sum_i8_x128_fast parity across edge and large lengths (extreme -128/+127 values)
    for &len in &[0usize, 1, 15, 31, 32, 33, 63, 128, 255, 257, 1025] {
        let xs: Vec<i8> = (0..len)
            .map(|i| match i % 5 {
                0 => -128,
                1 => 127,
                _ => (rng.next_u64() & 0xFF) as i8,
            })
            .collect();
        let expected = xs
            .iter()
            .fold(0i32, |acc, &v| acc.wrapping_add(i32::from(v)))
            .wrapping_mul(128);
        assert_eq!(sum_i8_x128_fast(&xs), expected, "sum_i8_x128_fast mismatch at len={len}");
    }

    // 2. Ternary 1.58-bit dot: AVX-VNNI == AVX2 == Scalar (0-LSB exact)
    let t_disp = TernaryLutDispatcher::new();
    for &len in &[1usize, 31, 64, 127, 128, 129, 256, 389] {
        let weights: Vec<i8> = (0..len)
            .map(|i| match (rng.next_u64() + i as u64) % 3 {
                0 => -1,
                1 => 0,
                _ => 1,
            })
            .collect();
        let acts: Vec<i8> = (0..len)
            .map(|i| if i % 4 == 0 { -128 } else { (rng.next_u64() & 0xFF) as i8 })
            .collect();
        let mut arena = AlignedArena::new_cacheline_aligned(len.div_ceil(4).max(32)).unwrap();
        let plen = pack_trits_into(&weights, arena.as_mut_slice());
        let packed = &arena.as_slice()[..plen];
        let scalar = ternary_dot_i32(&weights, &acts);

        t_disp.set_force_scalar(false);
        t_disp.set_force_pure_avx2(false);
        let (got_best, used_best) = t_disp.dot_packed_checked(packed, &acts, None, 1.0);
        assert_eq!(got_best, scalar, "ternary VNNI/best mismatch len={len}");

        t_disp.set_force_pure_avx2(true);
        let (got_avx2, used_avx2) = t_disp.dot_packed_checked(packed, &acts, None, 1.0);
        assert_eq!(got_avx2, scalar, "ternary pure AVX2 mismatch len={len}");
        if host_supports_avx2() {
            assert!(used_best && used_avx2);
        }
    }
    if host_supports_avx2_vnni() {
        assert!(t_disp.avx2_vnni_available());
        assert!(t_disp.avx2_vnni_calls() > 0);
    }

    // 3. VQ-1.65b dot & GEMV: AVX-VNNI == AVX2 == Scalar (0-LSB exact)
    let v_disp = Vq165LutDispatcher::new();
    let mut codebook = [0i8; 64];
    for (i, slot) in codebook.iter_mut().enumerate() {
        *slot = ((i as i16 * 4) - 128).clamp(-128, 127) as i8;
    }
    codebook[63] = 127;

    let rows = 11usize;
    for &cols in &[1usize, 63, 255, 256, 257, 512, 603] {
        let rb = vq165_packed_row_bytes(cols);
        let mut mat = AlignedArena::new_cacheline_aligned(rows * rb).unwrap();
        for r in 0..rows {
            let idxs: Vec<u8> = (0..cols).map(|c| ((r * 31 + c * 13) & 0x3F) as u8).collect();
            vq165_pack_row_into(&idxs, cols, &mut mat.as_mut_slice()[r * rb..(r + 1) * rb]);
        }
        let acts: Vec<i8> = (0..cols)
            .map(|c| if c % 3 == 0 { -128 } else if c % 5 == 0 { 127 } else { ((c * 29) % 251) as i8 })
            .collect();
        let scales: Vec<f32> = (0..rows).map(|r| 0.015625 * (1.0 + r as f32 * 0.125)).collect();

        // Single-row dot parity
        let scalar_dot = vq165_dot_packed_scalar_i32(&mat.as_slice()[..rb], &codebook, &acts);
        v_disp.set_force_scalar(false);
        v_disp.set_force_avx2_max(true);
        v_disp.set_force_pure_avx2(false);
        let (dot_vnni, b_vnni) =
            v_disp.dot_packed_checked(&mat.as_slice()[..rb], &codebook, &acts, None, 1.0);
        assert_eq!(dot_vnni, scalar_dot, "VQ165 VNNI dot mismatch cols={cols}");

        v_disp.set_force_pure_avx2(true);
        let (dot_avx2, b_avx2) =
            v_disp.dot_packed_checked(&mat.as_slice()[..rb], &codebook, &acts, None, 1.0);
        assert_eq!(dot_avx2, scalar_dot, "VQ165 pure AVX2 dot mismatch cols={cols}");
        if host_supports_avx2() {
            assert_eq!(b_vnni, SimdLutBackend::Avx2);
            assert_eq!(b_avx2, SimdLutBackend::Avx2);
        }

        // Multi-row GEMV parity (tests 2-row tiled loop + odd trailing row!)
        let mut out_scalar = vec![0.0f32; rows];
        let mut out_vnni = vec![0.0f32; rows];
        let mut out_avx2 = vec![0.0f32; rows];
        vq165_gemv_scalar_f32(mat.as_slice(), &codebook, &scales, 0.0625, &acts, rows, cols, &mut out_scalar);

        v_disp.set_force_pure_avx2(false);
        let _ = v_disp.gemv_checked(mat.as_slice(), &codebook, &scales, 0.0625, &acts, rows, cols, &mut out_vnni, None);
        v_disp.set_force_pure_avx2(true);
        let _ = v_disp.gemv_checked(mat.as_slice(), &codebook, &scales, 0.0625, &acts, rows, cols, &mut out_avx2, None);
        for r in 0..rows {
            assert_eq!(out_vnni[r].to_bits(), out_scalar[r].to_bits(), "VQ165 GEMV VNNI bit mismatch cols={cols} r={r}");
            assert_eq!(out_avx2[r].to_bits(), out_scalar[r].to_bits(), "VQ165 GEMV AVX2 bit mismatch cols={cols} r={r}");
        }
    }
    if host_supports_avx2_vnni() {
        assert!(v_disp.avx2_vnni_available());
        assert!(v_disp.avx2_vnni_calls() > 0);
    }
}

#[test]
fn test_avx_vnni_iq4_xs_and_q4_k_zero_lsb_q24_40_parity() {
    let mut rng = Rng64(0x9988_7766_5544_3322);
    let n_blocks = 3usize;
    let cols = n_blocks * Q4_SUPERBLOCK_WEIGHTS;

    let mut w_f32 = vec![0.0f32; cols];
    let mut x_f32 = vec![0.0f32; cols];
    let mut x_i8 = vec![0i8; cols];
    for i in 0..cols {
        w_f32[i] = (((rng.next_u64() % 2001) as f32) - 1000.0) * 0.002;
        x_f32[i] = (((rng.next_u64() % 2001) as f32) - 1000.0) * 0.003;
        x_i8[i] = if i % 9 == 0 { -128 } else if i % 11 == 0 { 127 } else { (rng.next_u64() & 0xFF) as i8 };
    }

    let mut iq4_row = vec![0u8; n_blocks * IQ4_XS_SUPERBLOCK_BYTES];
    let mut q4k_row = vec![0u8; n_blocks * Q4_K_SUPERBLOCK_BYTES];
    for b in 0..n_blocks {
        let w_blk: &[f32; 256] = w_f32[b * 256..(b + 1) * 256].try_into().unwrap();
        let mut iq_blk = [0u8; 136];
        let mut qk_blk = [0u8; 144];
        iq4_xs_quantize_block_256(w_blk, &mut iq_blk);
        q4_k_quantize_block_256(w_blk, &mut qk_blk);
        iq4_row[b * 136..(b + 1) * 136].copy_from_slice(&iq_blk);
        q4k_row[b * 144..(b + 1) * 144].copy_from_slice(&qk_blk);

        let x_blk: &[i8; 256] = x_i8[b * 256..(b + 1) * 256].try_into().unwrap();
        let iq_scalar = iq4_xs_block_weighted_dot_scalar(&iq_blk, x_blk);
        if let Some(iq_avx2) = try_iq4_xs_block_weighted_dot_avx2(&iq_blk, x_blk) {
            assert_eq!(iq_avx2, iq_scalar, "IQ4_XS block AVX2/VNNI mismatch b={b}");
        }
        if let Some(iq_vnni) = try_iq4_xs_block_weighted_dot_avx2_vnni(&iq_blk, x_blk) {
            assert_eq!(iq_vnni, iq_scalar, "IQ4_XS block VNNI mismatch b={b}");
        }

        let qk_scalar = q4_k_block_weighted_dots_scalar(&qk_blk, x_blk);
        if let Some(qk_avx2) = try_q4_k_block_weighted_dots_avx2(&qk_blk, x_blk) {
            assert_eq!(qk_avx2, qk_scalar, "Q4_K block AVX2/VNNI mismatch b={b}");
        }
        if let Some(qk_vnni) = try_q4_k_block_weighted_dots_avx2_vnni(&qk_blk, x_blk) {
            assert_eq!(qk_vnni, qk_scalar, "Q4_K block VNNI mismatch b={b}");
        }
    }

    // Row-level Q24.40 parity + NaN/Inf fail-closed checks
    let iq_row_scalar = iq4_xs_row_dot_q24_40_scalar(&iq4_row, &x_i8, 0.03125, F16_ONE_BITS);
    if let Some(v) = try_iq4_xs_row_dot_q24_40_avx2(&iq4_row, &x_i8, 0.03125, F16_ONE_BITS) {
        assert_eq!(v, iq_row_scalar);
    }
    if let Some(v) = try_iq4_xs_row_dot_q24_40_avx2_vnni(&iq4_row, &x_i8, 0.03125, F16_ONE_BITS) {
        assert_eq!(v, iq_row_scalar);
    }
    assert_eq!(try_iq4_xs_row_dot_q24_40_avx2_vnni(&iq4_row, &x_i8, f32::NAN, F16_ONE_BITS), None);

    let qk_row_scalar = q4_k_row_dot_q24_40_scalar(&q4k_row, &x_i8, 0.03125, F16_ONE_BITS);
    if let Some(v) = try_q4_k_row_dot_q24_40_avx2(&q4k_row, &x_i8, 0.03125, F16_ONE_BITS) {
        assert_eq!(v, qk_row_scalar);
    }
    if let Some(v) = try_q4_k_row_dot_q24_40_avx2_vnni(&q4k_row, &x_i8, 0.03125, F16_ONE_BITS) {
        assert_eq!(v, qk_row_scalar);
    }
    assert_eq!(try_q4_k_row_dot_q24_40_avx2_vnni(&q4k_row, &x_i8, f32::INFINITY, F16_ONE_BITS), None);

    // Q8SuperBlock256 row-level Q24.40 parity (`AVX-VNNI == AVX2`)
    let mut x_sb = vec![Q8SuperBlock256::default(); n_blocks];
    quantize_f32_slice_to_q8_sb_into(&x_f32, &mut x_sb).expect("quantize Q8SuperBlock256");
    let iq_sb_avx2 = try_iq4_xs_row_dot_q8_sb_q24_40_avx2(&iq4_row, &x_sb);
    let iq_sb_vnni = try_iq4_xs_row_dot_q8_sb_q24_40_avx2_vnni(&iq4_row, &x_sb);
    if let (Some(a), Some(v)) = (iq_sb_avx2, iq_sb_vnni) {
        assert_eq!(a, v, "IQ4_XS Q8_SB VNNI vs AVX2 mismatch");
    }
    let qk_sb_avx2 = try_q4_k_row_dot_q8_sb_q24_40_avx2(&q4k_row, &x_sb);
    let qk_sb_vnni = try_q4_k_row_dot_q8_sb_q24_40_avx2_vnni(&q4k_row, &x_sb);
    if let (Some(a), Some(v)) = (qk_sb_avx2, qk_sb_vnni) {
        assert_eq!(a, v, "Q4_K Q8_SB VNNI vs AVX2 mismatch");
    }
    assert_eq!(try_iq4_xs_row_dot_q8_sb_q24_40_avx2_vnni(&iq4_row[..10], &x_sb), None);
    assert_eq!(try_q4_k_row_dot_q8_sb_q24_40_avx2_vnni(&q4k_row[..10], &x_sb), None);
}
