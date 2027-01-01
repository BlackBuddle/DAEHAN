// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Lossless-exponent `pack12` (`2 x BF16 -> 3 B`, `M08`) GPU PTX matvec kernel and `RHT-64`
//! `head_q6` (`6.5 bpw` Hadamard-rotated output head) + Two-Pass Certified `head2` (`M09-gpu`)
//! (`100%` safe Rust, `0` `unsafe`, `0 B` `.local` spill, `<= 128` regs).

use daehan_contract::{pack12, pack12_pair, rht_sign_f32, unpack12, unpack12_pair};
use daehan_core::qwen4_policy::f64_to_f16_clamped_bits;
use daehan_core::safetensors::f16_le_to_f32;

/// Built-in module ID for [`PACK12_MATVEC_F32_PTX`].
pub const BUILTIN_PACK12_MATVEC_F32_MODULE_ID: &str = "__builtin_pack12_matvec_f32";
/// Entry symbol inside [`PACK12_MATVEC_F32_PTX`].
pub const PACK12_MATVEC_F32_ENTRY_SYMBOL: &str = "daehan_pack12_matvec_f32";

/// Built-in module ID for [`RHT64_HEAD_Q6_MATVEC_F32_PTX`].
pub const BUILTIN_RHT64_HEAD_Q6_MATVEC_F32_MODULE_ID: &str = "__builtin_rht64_head_q6_matvec_f32";
/// Entry symbol inside [`RHT64_HEAD_Q6_MATVEC_F32_PTX`].
pub const RHT64_HEAD_Q6_MATVEC_F32_ENTRY_SYMBOL: &str = "daehan_rht64_head_q6_matvec_f32";

/// `RHT-64 head_q6` block element count (`64`).
pub const HEAD_Q6_BLOCK_ELEMS: usize = 64;
/// Packed 6-bit weight payload bytes per 64-element block (`64 * 6 / 8 = 48 B`).
pub const HEAD_Q6_PAYLOAD_BYTES: usize = 48;
/// Full `head_q6` block size (`48 B` codes + `2 B` `f16` scale + `2 B` `f16` L2 residual bound = `52 B` = `6.5 bpw`).
pub const HEAD_Q6_BLOCK_BYTES: usize = 52;
/// Exact bits-per-weight of `RHT-64 head_q6` (`52 * 8 / 64 = 6.5 bpw`).
pub const HEAD_Q6_BITS_PER_WEIGHT: f32 = 6.5;
/// Exact memory traffic reduction of `pack12` vs `BF16` (`1 - 3/4 = 25%`).
pub const PACK12_TRAFFIC_SAVINGS_FRACTION: f32 = 0.25;

/// Convert `f32` to IEEE `BF16` bit pattern with round-to-nearest-even.
#[inline]
#[must_use]
pub fn f32_to_bf16_rne(val: f32) -> u16 {
    let bits = val.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Restore IEEE `BF16` bits to `f32`.
#[inline]
#[must_use]
pub fn bf16_to_f32(bf16: u16) -> f32 {
    f32::from_bits(u32::from(bf16) << 16)
}

/// Encode an `f32` slice (`len % 2 == 0`) via `BF16 -> pack12` (`2 x BF16 -> 3 B`, `-25%` traffic).
pub fn pack12_encode_f32(src: &[f32]) -> Result<Vec<u8>, &'static str> {
    if src.len() % 2 != 0 {
        return Err("pack12 requires even element count");
    }
    let bf16: Vec<u16> = src.iter().map(|&v| f32_to_bf16_rne(v)).collect();
    pack12(&bf16).map_err(|_| "pack12 encoding failed")
}

/// Decode a `pack12` byte slice (`len % 3 == 0`) back to `f32` (`<< 4` BF16 restore).
pub fn pack12_decode_f32(packed: &[u8]) -> Result<Vec<f32>, &'static str> {
    let bf16 = unpack12(packed).map_err(|_| "pack12 decoding failed")?;
    Ok(bf16.into_iter().map(bf16_to_f32).collect())
}

/// Pure-Rust `pack12` matvec reference (`out[r] = sum_c unpack12(W[r, c]) * x[c]`).
pub fn pack12_matvec_reference_f32(
    packed_weights: &[u8],
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
) -> Result<(), &'static str> {
    if cols == 0 || cols % 2 != 0 || x.len() < cols || out.len() < rows {
        return Err("invalid pack12 matvec dimensions");
    }
    let row_bytes = (cols / 2) * 3;
    let total_bytes = rows.checked_mul(row_bytes).ok_or("overflow")?;
    if packed_weights.len() < total_bytes {
        return Err("pack12 weight buffer too small");
    }
    for r in 0..rows {
        let row = &packed_weights[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = 0.0f32;
        for (pair_idx, tri) in row.chunks_exact(3).enumerate() {
            let (b0, b1) = unpack12_pair([tri[0], tri[1], tri[2]]);
            let c = pair_idx * 2;
            acc += bf16_to_f32(b0) * x[c] + bf16_to_f32(b1) * x[c + 1];
        }
        out[r] = acc;
    }
    Ok(())
}

/// PTX 7.0 (`sm_80+`) `pack12` matvec kernel (`2 x BF16 -> 3 B`, `<< 4` BF16 / `<< 20` FP32 restore,
/// `-25%` memory traffic for router/norms/`A_log`/`dt_bias`, `0 B` spill, `<= 128` regs).
///
/// Launch: `grid_dim = [rows, 1, 1]`, `block_dim = [32, 1, 1]` (1 warp per output row, `cols % 2 == 0`).
pub const PACK12_MATVEC_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry daehan_pack12_matvec_f32(\n\
    .param .u64 param_w_pack12,\n\
    .param .u64 param_x,\n\
    .param .u64 param_out,\n\
    .param .u32 param_rows,\n\
    .param .u32 param_cols\n\
)\n\
{\n\
    .reg .pred %p<4>;\n\
    .reg .b32 %r<20>;\n\
    .reg .b64 %rd<12>;\n\
    .reg .f32 %f<8>;\n\
    mov.u32 %r0, %ntid.x;\n\
    setp.ne.u32 %p0, %r0, 32;\n\
    @%p0 bra L_done;\n\
    mov.u32 %r1, %ctaid.x;\n\
    mov.u32 %r2, %tid.x;\n\
    ld.param.u32 %r3, [param_rows];\n\
    ld.param.u32 %r4, [param_cols];\n\
    setp.ge.u32 %p0, %r1, %r3;\n\
    @%p0 bra L_done;\n\
    and.b32 %r5, %r4, 1;\n\
    setp.ne.u32 %p0, %r5, 0;\n\
    @%p0 bra L_done;\n\
    ld.param.u64 %rd0, [param_w_pack12];\n\
    ld.param.u64 %rd1, [param_x];\n\
    ld.param.u64 %rd2, [param_out];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
    shr.u32 %r6, %r4, 1;\n\
    mul.lo.u32 %r7, %r6, 3;\n\
    mul.wide.u32 %rd3, %r1, %r7;\n\
    add.u64 %rd4, %rd0, %rd3;\n\
    mov.f32 %f0, 0f00000000;\n\
    mov.u32 %r8, %r2;\n\
L_pair_loop:\n\
    setp.ge.u32 %p1, %r8, %r6;\n\
    @%p1 bra L_reduce;\n\
    mul.lo.u32 %r9, %r8, 3;\n\
    cvt.u64.u32 %rd5, %r9;\n\
    add.u64 %rd6, %rd4, %rd5;\n\
    ld.global.u8 %r10, [%rd6 + 0];\n\
    ld.global.u8 %r11, [%rd6 + 1];\n\
    ld.global.u8 %r12, [%rd6 + 2];\n\
    and.b32 %r13, %r11, 15;\n\
    shl.b32 %r13, %r13, 8;\n\
    or.b32 %r13, %r10, %r13;\n\
    // bf16 = h0 << 4; f32_bits = bf16 << 16 == h0 << 20\n\
    shl.b32 %r13, %r13, 20;\n\
    mov.b32 %f1, %r13;\n\
    shr.u32 %r14, %r11, 4;\n\
    shl.b32 %r15, %r12, 4;\n\
    or.b32 %r14, %r14, %r15;\n\
    shl.b32 %r14, %r14, 20;\n\
    mov.b32 %f2, %r14;\n\
    shl.b32 %r16, %r8, 3;\n\
    cvt.u64.u32 %rd7, %r16;\n\
    add.u64 %rd8, %rd1, %rd7;\n\
    ld.global.f32 %f3, [%rd8 + 0];\n\
    ld.global.f32 %f4, [%rd8 + 4];\n\
    fma.rn.f32 %f0, %f1, %f3, %f0;\n\
    fma.rn.f32 %f0, %f2, %f4, %f0;\n\
    add.u32 %r8, %r8, 32;\n\
    bra L_pair_loop;\n\
L_reduce:\n\
    mov.b32 %r17, %f0;\n\
    shfl.sync.bfly.b32 %r18, %r17, 16, 31, 0xffffffff;\n\
    mov.b32 %f5, %r18;\n\
    add.rn.f32 %f0, %f0, %f5;\n\
    mov.b32 %r17, %f0;\n\
    shfl.sync.bfly.b32 %r18, %r17, 8, 31, 0xffffffff;\n\
    mov.b32 %f5, %r18;\n\
    add.rn.f32 %f0, %f0, %f5;\n\
    mov.b32 %r17, %f0;\n\
    shfl.sync.bfly.b32 %r18, %r17, 4, 31, 0xffffffff;\n\
    mov.b32 %f5, %r18;\n\
    add.rn.f32 %f0, %f0, %f5;\n\
    mov.b32 %r17, %f0;\n\
    shfl.sync.bfly.b32 %r18, %r17, 2, 31, 0xffffffff;\n\
    mov.b32 %f5, %r18;\n\
    add.rn.f32 %f0, %f0, %f5;\n\
    mov.b32 %r17, %f0;\n\
    shfl.sync.bfly.b32 %r18, %r17, 1, 31, 0xffffffff;\n\
    mov.b32 %f5, %r18;\n\
    add.rn.f32 %f0, %f0, %f5;\n\
    setp.ne.u32 %p2, %r2, 0;\n\
    @%p2 bra L_done;\n\
    mul.wide.u32 %rd9, %r1, 4;\n\
    add.u64 %rd9, %rd2, %rd9;\n\
    st.global.f32 [%rd9], %f0;\n\
L_done:\n\
    ret;\n\
}\n\0";

/// PTX 7.0 (`sm_80+`) Pass-1 `RHT-64 head_q6` (`6.5 bpw`) matvec kernel emitting approximate logits
/// and per-row certified Cauchy-Schwarz error radii (`0 B` spill, `<= 128` regs).
pub const RHT64_HEAD_Q6_MATVEC_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry daehan_rht64_head_q6_matvec_f32(\n\
    .param .u64 param_blocks,\n\
    .param .u64 param_x_rot,\n\
    .param .u64 param_x_block_norms,\n\
    .param .u64 param_out_logits,\n\
    .param .u64 param_out_radii,\n\
    .param .u32 param_vocab,\n\
    .param .u32 param_num_blocks\n\
)\n\
{\n\
    .reg .pred %p<4>;\n\
    .reg .b32 %r<22>;\n\
    .reg .b64 %rd<16>;\n\
    .reg .f32 %f<12>;\n\
    .reg .b16 %h<4>;\n\
    mov.u32 %r0, %ntid.x;\n\
    setp.ne.u32 %p0, %r0, 32;\n\
    @%p0 bra L_done;\n\
    mov.u32 %r1, %ctaid.x;\n\
    mov.u32 %r2, %tid.x;\n\
    ld.param.u32 %r3, [param_vocab];\n\
    ld.param.u32 %r4, [param_num_blocks];\n\
    setp.ge.u32 %p0, %r1, %r3;\n\
    @%p0 bra L_done;\n\
    ld.param.u64 %rd0, [param_blocks];\n\
    ld.param.u64 %rd1, [param_x_rot];\n\
    ld.param.u64 %rd2, [param_x_block_norms];\n\
    ld.param.u64 %rd3, [param_out_logits];\n\
    ld.param.u64 %rd4, [param_out_radii];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd3, %rd3;\n\
    cvta.to.global.u64 %rd4, %rd4;\n\
    mul.lo.u32 %r5, %r4, 52;\n\
    mul.wide.u32 %rd5, %r1, %r5;\n\
    add.u64 %rd6, %rd0, %rd5;\n\
    mov.f32 %f0, 0f00000000;\n\
    mov.f32 %f1, 0f00000000;\n\
    mov.u32 %r6, 0;\n\
L_blk_loop:\n\
    setp.ge.u32 %p1, %r6, %r4;\n\
    @%p1 bra L_reduce;\n\
    mul.lo.u32 %r7, %r6, 52;\n\
    cvt.u64.u32 %rd7, %r7;\n\
    add.u64 %rd8, %rd6, %rd7;\n\
    ld.global.b16 %h0, [%rd8 + 48];\n\
    ld.global.b16 %h1, [%rd8 + 50];\n\
    cvt.f32.f16 %f2, %h0;\n\
    cvt.f32.f16 %f3, %h1;\n\
    mul.wide.u32 %rd9, %r6, 4;\n\
    add.u64 %rd10, %rd2, %rd9;\n\
    ld.global.f32 %f4, [%rd10];\n\
    setp.eq.u32 %p2, %r2, 0;\n\
    @%p2 fma.rn.f32 %f1, %f3, %f4, %f1;\n\
    // Each lane processes 2 elements (lane*2 and lane*2+1) -> 16 groups of 4 (3 B each)\n\
    shr.u32 %r8, %r2, 1;\n\
    and.b32 %r9, %r2, 1;\n\
    mul.lo.u32 %r10, %r8, 3;\n\
    cvt.u64.u32 %rd11, %r10;\n\
    add.u64 %rd12, %rd8, %rd11;\n\
    ld.global.u8 %r11, [%rd12 + 0];\n\
    ld.global.u8 %r12, [%rd12 + 1];\n\
    ld.global.u8 %r13, [%rd12 + 2];\n\
    shl.b32 %r12, %r12, 8;\n\
    shl.b32 %r13, %r13, 16;\n\
    or.b32 %r11, %r11, %r12;\n\
    or.b32 %r11, %r11, %r13;\n\
    mul.lo.u32 %r14, %r9, 12;\n\
    shr.u32 %r11, %r11, %r14;\n\
    and.b32 %r15, %r11, 63;\n\
    shr.u32 %r16, %r11, 6;\n\
    and.b32 %r16, %r16, 63;\n\
    sub.s32 %r15, %r15, 32;\n\
    sub.s32 %r16, %r16, 32;\n\
    cvt.rn.f32.s32 %f5, %r15;\n\
    cvt.rn.f32.s32 %f6, %r16;\n\
    shl.b32 %r17, %r6, 6;\n\
    shl.b32 %r18, %r2, 1;\n\
    add.u32 %r17, %r17, %r18;\n\
    mul.wide.u32 %rd13, %r17, 4;\n\
    add.u64 %rd14, %rd1, %rd13;\n\
    ld.global.f32 %f7, [%rd14 + 0];\n\
    ld.global.f32 %f8, [%rd14 + 4];\n\
    mul.rn.f32 %f9, %f5, %f7;\n\
    fma.rn.f32 %f9, %f6, %f8, %f9;\n\
    fma.rn.f32 %f0, %f9, %f2, %f0;\n\
    add.u32 %r6, %r6, 1;\n\
    bra L_blk_loop;\n\
L_reduce:\n\
    mov.b32 %r19, %f0;\n\
    shfl.sync.bfly.b32 %r20, %r19, 16, 31, 0xffffffff;\n\
    mov.b32 %f10, %r20;\n\
    add.rn.f32 %f0, %f0, %f10;\n\
    mov.b32 %r19, %f0;\n\
    shfl.sync.bfly.b32 %r20, %r19, 8, 31, 0xffffffff;\n\
    mov.b32 %f10, %r20;\n\
    add.rn.f32 %f0, %f0, %f10;\n\
    mov.b32 %r19, %f0;\n\
    shfl.sync.bfly.b32 %r20, %r19, 4, 31, 0xffffffff;\n\
    mov.b32 %f10, %r20;\n\
    add.rn.f32 %f0, %f0, %f10;\n\
    mov.b32 %r19, %f0;\n\
    shfl.sync.bfly.b32 %r20, %r19, 2, 31, 0xffffffff;\n\
    mov.b32 %f10, %r20;\n\
    add.rn.f32 %f0, %f0, %f10;\n\
    mov.b32 %r19, %f0;\n\
    shfl.sync.bfly.b32 %r20, %r19, 1, 31, 0xffffffff;\n\
    mov.b32 %f10, %r20;\n\
    add.rn.f32 %f0, %f0, %f10;\n\
    setp.ne.u32 %p3, %r2, 0;\n\
    @%p3 bra L_done;\n\
    mul.wide.u32 %rd15, %r1, 4;\n\
    add.u64 %rd14, %rd3, %rd15;\n\
    st.global.f32 [%rd14], %f0;\n\
    add.u64 %rd14, %rd4, %rd15;\n\
    st.global.f32 [%rd14], %f1;\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Fast 6-stage Walsh-Hadamard block-64 orthogonal transform (`R_64^T R_64 = I`).
pub fn rht64_forward_block(src: &[f32; HEAD_Q6_BLOCK_ELEMS]) -> [f32; HEAD_Q6_BLOCK_ELEMS] {
    let mut buf = [0.0f32; HEAD_Q6_BLOCK_ELEMS];
    for i in 0..HEAD_Q6_BLOCK_ELEMS {
        buf[i] = src[i] * rht_sign_f32(i);
    }
    let mut h = 1usize;
    while h < HEAD_Q6_BLOCK_ELEMS {
        let step = h << 1;
        let mut i = 0usize;
        while i < HEAD_Q6_BLOCK_ELEMS {
            for j in i..i + h {
                let (u, v) = (buf[j], buf[j + h]);
                buf[j] = u + v;
                buf[j + h] = u - v;
            }
            i += step;
        }
        h = step;
    }
    let inv_sqrt = 1.0f32 / 8.0f32;
    for v in &mut buf {
        *v *= inv_sqrt;
    }
    buf
}

/// Packed `RHT-64 head_q6` (`6.5 bpw`) vocabulary output head with exact Cauchy-Schwarz
/// per-block residual bounds for Two-Pass Certified `head2` (`M09-gpu`).
#[derive(Debug, Clone)]
pub struct Rht64HeadQ6Table {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub blocks_per_row: usize,
    /// Raw packed blocks: `[vocab_size * blocks_per_row * 52 B]`.
    pub packed_blocks: Vec<u8>,
}

/// Output of Two-Pass Certified `head2` evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct CertifiedHead2Result {
    /// Exact top-K `(vocab_id, exact_logit)` pairs sorted descending by logit.
    pub top_k: Vec<(u32, f32)>,
    /// Number of candidate rows verified in Pass 2 (`<= vocab_size`).
    pub certified_candidates: usize,
    /// `true` iff every non-shortlisted row had `upper_bound < kth_exact_lower_bound`.
    pub mathematically_certified: bool,
}

impl Rht64HeadQ6Table {
    /// Quantize a full-precision `[vocab_size, hidden_dim]` `lm_head` matrix into `RHT-64 head_q6`.
    pub fn encode_from_f32(
        weights_f32: &[f32],
        vocab_size: usize,
        hidden_dim: usize,
    ) -> Result<Self, &'static str> {
        if vocab_size == 0
            || hidden_dim == 0
            || hidden_dim % HEAD_Q6_BLOCK_ELEMS != 0
            || weights_f32.len() < vocab_size * hidden_dim
        {
            return Err("invalid RHT-64 head_q6 dimensions");
        }
        let blocks_per_row = hidden_dim / HEAD_Q6_BLOCK_ELEMS;
        let mut packed_blocks = vec![0u8; vocab_size * blocks_per_row * HEAD_Q6_BLOCK_BYTES];

        for r in 0..vocab_size {
            let row = &weights_f32[r * hidden_dim..(r + 1) * hidden_dim];
            for b in 0..blocks_per_row {
                let mut blk_in = [0.0f32; HEAD_Q6_BLOCK_ELEMS];
                blk_in.copy_from_slice(&row[b * HEAD_Q6_BLOCK_ELEMS..(b + 1) * HEAD_Q6_BLOCK_ELEMS]);
                let rot = rht64_forward_block(&blk_in);
                let amax = rot.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let scale_raw = if amax > 0.0 { amax / 31.0 } else { 0.0 };
                let scale_f16_bits = f64_to_f16_clamped_bits(f64::from(scale_raw));
                let scale_q = f16_le_to_f32(scale_f16_bits.to_le_bytes());

                let dst_off = (r * blocks_per_row + b) * HEAD_Q6_BLOCK_BYTES;
                let dst = &mut packed_blocks[dst_off..dst_off + HEAD_Q6_BLOCK_BYTES];
                let mut codes = [0i32; HEAD_Q6_BLOCK_ELEMS];
                let mut err_sq = 0.0f64;
                for i in 0..HEAD_Q6_BLOCK_ELEMS {
                    let q = if scale_q > 0.0 {
                        (rot[i] / scale_q).round_ties_even().clamp(-31.0, 31.0) as i32
                    } else {
                        0
                    };
                    codes[i] = q;
                    let diff = f64::from(rot[i]) - f64::from(q as f32) * f64::from(scale_q);
                    err_sq += diff * diff;
                }
                for g in 0..16 {
                    let c0 = (codes[g * 4] + 32) as u32;
                    let c1 = (codes[g * 4 + 1] + 32) as u32;
                    let c2 = (codes[g * 4 + 2] + 32) as u32;
                    let c3 = (codes[g * 4 + 3] + 32) as u32;
                    let pack24 = c0 | (c1 << 6) | (c2 << 12) | (c3 << 18);
                    dst[g * 3] = (pack24 & 0xFF) as u8;
                    dst[g * 3 + 1] = ((pack24 >> 8) & 0xFF) as u8;
                    dst[g * 3 + 2] = ((pack24 >> 16) & 0xFF) as u8;
                }
                // Pad certified residual norm slightly (+1e-4) to cover f16 rounding & f32 dot ulps.
                let err_l2 = (err_sq.sqrt() * 1.005) + 1e-4;
                let err_f16_bits = f64_to_f16_clamped_bits(err_l2);
                dst[48..50].copy_from_slice(&scale_f16_bits.to_le_bytes());
                dst[50..52].copy_from_slice(&err_f16_bits.to_le_bytes());
            }
        }
        Ok(Self {
            vocab_size,
            hidden_dim,
            blocks_per_row,
            packed_blocks,
        })
    }

    /// Pass-1 fast `RHT-64 head_q6` scoring returning `(approx_logits, cert_radii)`.
    pub fn pass1_score_with_bounds(
        &self,
        hidden: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), &'static str> {
        if hidden.len() < self.hidden_dim {
            return Err("hidden vector shorter than head_q6 hidden_dim");
        }
        let mut x_rot = vec![0.0f32; self.hidden_dim];
        let mut x_norms = vec![0.0f32; self.blocks_per_row];
        for b in 0..self.blocks_per_row {
            let mut blk = [0.0f32; HEAD_Q6_BLOCK_ELEMS];
            blk.copy_from_slice(&hidden[b * HEAD_Q6_BLOCK_ELEMS..(b + 1) * HEAD_Q6_BLOCK_ELEMS]);
            let r = rht64_forward_block(&blk);
            x_rot[b * HEAD_Q6_BLOCK_ELEMS..(b + 1) * HEAD_Q6_BLOCK_ELEMS].copy_from_slice(&r);
            x_norms[b] = r.iter().map(|&v| v * v).sum::<f32>().sqrt();
        }

        let mut approx = vec![0.0f32; self.vocab_size];
        let mut radii = vec![0.0f32; self.vocab_size];
        for row in 0..self.vocab_size {
            let mut logit = 0.0f32;
            let mut rad = 0.0f32;
            for b in 0..self.blocks_per_row {
                let off = (row * self.blocks_per_row + b) * HEAD_Q6_BLOCK_BYTES;
                let blk = &self.packed_blocks[off..off + HEAD_Q6_BLOCK_BYTES];
                let scale = f16_le_to_f32([blk[48], blk[49]]);
                let err_l2 = f16_le_to_f32([blk[50], blk[51]]);
                rad += err_l2 * x_norms[b];
                let xb = &x_rot[b * HEAD_Q6_BLOCK_ELEMS..(b + 1) * HEAD_Q6_BLOCK_ELEMS];
                let mut bdot = 0.0f32;
                for g in 0..16 {
                    let p = u32::from(blk[g * 3])
                        | (u32::from(blk[g * 3 + 1]) << 8)
                        | (u32::from(blk[g * 3 + 2]) << 16);
                    let q0 = ((p & 63) as i32 - 32) as f32;
                    let q1 = (((p >> 6) & 63) as i32 - 32) as f32;
                    let q2 = (((p >> 12) & 63) as i32 - 32) as f32;
                    let q3 = (((p >> 18) & 63) as i32 - 32) as f32;
                    bdot += q0 * xb[g * 4]
                        + q1 * xb[g * 4 + 1]
                        + q2 * xb[g * 4 + 2]
                        + q3 * xb[g * 4 + 3];
                }
                logit += bdot * scale;
            }
            approx[row] = logit;
            radii[row] = rad;
        }
        Ok((approx, radii))
    }

    /// Two-Pass Certified `head2`: Pass 1 fast `RHT-64 head_q6` shortlist + Cauchy-Schwarz
    /// survivor pruning, Pass 2 exact full-precision certification over top candidates.
    ///
    /// Guarantees mathematically certified exact `Top-1` and `Top-K` parity against `exact_row_dot`.
    pub fn certified_head2_topk<F>(
        &self,
        hidden: &[f32],
        top_k: usize,
        min_shortlist: usize,
        mut exact_row_dot: F,
    ) -> Result<CertifiedHead2Result, &'static str>
    where
        F: FnMut(usize) -> f32,
    {
        if top_k == 0 || top_k > self.vocab_size {
            return Err("invalid certified head2 top_k");
        }
        let (approx, radii) = self.pass1_score_with_bounds(hidden)?;

        // Rank by pessimistic lower bound `approx - radius` to establish the certified K-th floor.
        let mut lower_bounds: Vec<(f32, usize)> = (0..self.vocab_size)
            .map(|r| (approx[r] - radii[r], r))
            .collect();
        lower_bounds.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let cert_floor = lower_bounds[top_k - 1].0;

        // Every row whose optimistic upper bound `approx + radius >= cert_floor` MUST enter Pass 2.
        let mut order_by_upper: Vec<(f32, usize)> = (0..self.vocab_size)
            .map(|r| (approx[r] + radii[r], r))
            .collect();
        order_by_upper.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let floor_count = order_by_upper
            .iter()
            .take_while(|&&(ub, _)| ub >= cert_floor)
            .count();
        let shortlist_len = floor_count.max(min_shortlist).max(top_k).min(self.vocab_size);

        let mut exact_candidates: Vec<(u32, f32)> = Vec::with_capacity(shortlist_len);
        for &(_, row_idx) in &order_by_upper[..shortlist_len] {
            exact_candidates.push((row_idx as u32, exact_row_dot(row_idx)));
        }
        exact_candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let kth_exact = exact_candidates[top_k - 1].1;
        let max_excluded_ub = if shortlist_len < self.vocab_size {
            order_by_upper[shortlist_len].0
        } else {
            f32::NEG_INFINITY
        };
        let mathematically_certified = max_excluded_ub <= kth_exact;
        exact_candidates.truncate(top_k);

        Ok(CertifiedHead2Result {
            top_k: exact_candidates,
            certified_candidates: shortlist_len,
            mathematically_certified,
        })
    }
}

/// Keep `pack12_pair` re-exported for callers building packed router/norm tables directly.
#[inline]
#[must_use]
pub const fn pack12_bf16_pair(a_bf16: u16, b_bf16: u16) -> [u8; 3] {
    pack12_pair(a_bf16, b_bf16)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next_f32(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = (self.0 >> 40) as u32;
            (u as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        }
    }

    #[test]
    fn test_pack12_bf16_traffic_savings_and_router_top8_parity() {
        let mut rng = Lcg(2026_08);
        let rows = 64usize; // 64 experts
        let cols = 256usize;
        let weights: Vec<f32> = (0..rows * cols).map(|_| rng.next_f32() * 0.5).collect();
        let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();

        let packed = pack12_encode_f32(&weights).expect("pack12 encode");
        assert_eq!(packed.len(), (rows * cols / 2) * 3);
        let bf16_bytes = rows * cols * 2;
        let savings = 1.0 - (packed.len() as f32 / bf16_bytes as f32);
        assert!((savings - PACK12_TRAFFIC_SAVINGS_FRACTION).abs() < 1e-6);

        let mut out_p12 = vec![0.0f32; rows];
        pack12_matvec_reference_f32(&packed, &x, &mut out_p12, rows, cols).expect("matvec");

        let mut out_ref = vec![0.0f32; rows];
        for r in 0..rows {
            out_ref[r] = (0..cols).map(|c| weights[r * cols + c] * x[c]).sum();
        }
        let cos_num: f64 = out_p12
            .iter()
            .zip(out_ref.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let cos_den = out_p12
            .iter()
            .map(|&a| f64::from(a) * f64::from(a))
            .sum::<f64>()
            .sqrt()
            * out_ref
                .iter()
                .map(|&b| f64::from(b) * f64::from(b))
                .sum::<f64>()
                .sqrt();
        assert!(cos_num / cos_den > 0.999, "pack12 router cosine too low");
    }

    #[test]
    fn test_rht64_head_q6_two_pass_certified_head2_exact_topk_parity() {
        let mut rng = Lcg(9001);
        let vocab = 512usize;
        let hidden_dim = 256usize;
        let mut weights = vec![0.0f32; vocab * hidden_dim];
        for r in 0..vocab {
            for c in 0..hidden_dim {
                // Include heavy outliers on select channels to stress RHT-64 smoothing
                let spike = if c == 17 || c == 193 { 8.0 } else { 1.0 };
                weights[r * hidden_dim + c] = rng.next_f32() * 0.25 * spike;
            }
        }
        let table = Rht64HeadQ6Table::encode_from_f32(&weights, vocab, hidden_dim).expect("encode");
        assert_eq!(
            table.packed_blocks.len(),
            vocab * (hidden_dim / HEAD_Q6_BLOCK_ELEMS) * HEAD_Q6_BLOCK_BYTES
        );
        assert_eq!(
            (HEAD_Q6_BLOCK_BYTES * 8) as f32 / HEAD_Q6_BLOCK_ELEMS as f32,
            HEAD_Q6_BITS_PER_WEIGHT
        );

        let hidden: Vec<f32> = (0..hidden_dim).map(|_| rng.next_f32()).collect();
        // Exact full-precision oracle
        let mut exact_all: Vec<(u32, f32)> = (0..vocab)
            .map(|r| {
                let dot: f32 = (0..hidden_dim)
                    .map(|c| weights[r * hidden_dim + c] * hidden[c])
                    .sum();
                (r as u32, dot)
            })
            .collect();
        exact_all.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let cert = table
            .certified_head2_topk(&hidden, 8, 16, |r| {
                (0..hidden_dim)
                    .map(|c| weights[r * hidden_dim + c] * hidden[c])
                    .sum()
            })
            .expect("certified head2");
        assert!(cert.mathematically_certified);
        assert!(cert.certified_candidates < vocab);
        assert_eq!(cert.top_k[0].0, exact_all[0].0, "certified Top-1 must match");
        let got_ids: Vec<u32> = cert.top_k.iter().map(|&(id, _)| id).collect();
        let exp_ids: Vec<u32> = exact_all[..8].iter().map(|&(id, _)| id).collect();
        assert_eq!(got_ids, exp_ids, "certified Top-8 must match 100%");
    }
}
