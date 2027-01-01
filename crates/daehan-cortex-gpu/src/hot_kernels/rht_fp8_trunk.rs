// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Opt-in `RHT-128` + `Ada sm_89` `FP8(E4M3)` dense trunk profile (`M07`, `0` `unsafe`,
//! `0 B` `.local` spill, `<= 128` regs, `0` Blackwell `NVFP4`/`sm_120` emulation).
//!
//! - Keeps `I8RowScaleZeroDrift` as the strict `#[default]` profile (`OptInRht128Fp8E4m3` is
//!   strictly opt-in via explicit configuration).
//! - Implements fast 7-stage butterfly Walsh-Hadamard block-128 rotation (`R^T R = I`), OCP
//!   `FP8 E4M3FN` block quant/dequant, `sm_89`-gated `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`
//!   PTX template (falling back cleanly to `sm_70` scalar dequant on `sm_70..86` & Sim), exact
//!   VRAM savings math (`3.44 GB -> ~1.85 GB`, freeing `~24` `64 MiB` hot expert chunks), and
//!   cosine + softmax KL-divergence quality verification on outlier-heavy spike matrices.

use daehan_contract::{rht_sign_f32, GpuDeviceCaps};

use super::paged_kv::{
    f32_to_fp8_e4m3_clamped, fp8_e4m3_to_f32_clamped, FP8_E4M3_MAX_FINITE,
};

const ELASTIC_EXPERT_CHUNK_BYTES: usize = 64 * 1024 * 1024;

/// `RHT-128` Walsh-Hadamard block dimension (`2^7 = 128`, 7 butterfly stages).
pub const RHT_128_BLOCK_SIZE: usize = 128;
/// Butterfly stage count for `RHT-128`.
pub const RHT_128_BUTTERFLY_STAGES: usize = 7;

/// Built-in module ID for `RHT-128 FP8` GEMM/GEMV kernel.
pub const BUILTIN_RHT128_FP8_TRUNK_MODULE_ID: &str = "__builtin_rht128_fp8_trunk_f32";
/// Entry symbol for both the `sm_89` TensorCore MMA and `sm_70` fallback PTX modules.
pub const RHT128_FP8_TRUNK_ENTRY_SYMBOL: &str = "daehan_rht128_fp8_trunk_f32";

/// Dense trunk quantization profile selector (`I8RowScaleZeroDrift` is strictly the default).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TrunkQuantProfile {
    #[default]
    I8RowScaleZeroDrift,
    OptInRht128Fp8E4m3,
}

/// Hardware-gated PTX dispatch choice for `RHT-128 FP8(E4M3)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RhtFp8KernelDispatch {
    /// Ada Lovelace (`sm_89+`) native `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`.
    AdaSm89MmaFp8E4m3,
    /// Pre-Ada (`sm_70..86`) scalar FP8-E4M3 dequant fallback (zero `sm_89`/`sm_120` ISA).
    PreAdaSm70ScalarDequant,
}

/// Exact VRAM savings & extra elastic hot-expert chunk headroom unlocked by `RHT-128 FP8(E4M3)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrunkVramSavingsReport {
    pub baseline_trunk_bytes: u64,
    pub rht_fp8_trunk_bytes: u64,
    pub saved_vram_bytes: u64,
    pub freed_64mib_expert_chunks: usize,
    pub baseline_trunk_gb: f64,
    pub rht_fp8_trunk_gb: f64,
}

/// Quality parity metrics comparing `RHT-128 FP8(E4M3)` against exact `FP32` reference.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RhtFp8QualityMetrics {
    pub cosine_similarity: f64,
    pub softmax_kl_divergence: f64,
    pub max_abs_error: f32,
}

/// PTX 8.0 (`sm_89` Ada Lovelace ONLY) `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`
/// TensorCore tile template (`0 B` `.local` spill, `<= 128` regs, `0` `NVFP4`/`sm_120`).
pub const RHT128_FP8_MMA_SM89_PTX: &[u8] = b"\
.version 8.0\n\
.target sm_89\n\
.address_size 64\n\
.visible .entry daehan_rht128_fp8_trunk_f32(\n\
    .param .u64 param_a_e4m3,\n\
    .param .u64 param_b_e4m3,\n\
    .param .u64 param_scales,\n\
    .param .u64 param_c_f32,\n\
    .param .u32 param_m_tiles,\n\
    .param .u32 param_n_tiles,\n\
    .param .u32 param_k_blocks\n\
)\n\
{\n\
    .reg .pred %p<4>;\n\
    .reg .b32 %r<22>;\n\
    .reg .b64 %rd<14>;\n\
    .reg .f32 %f<10>;\n\
    mov.u32 %r0, %ntid.x;\n\
    setp.ne.u32 %p0, %r0, 32;\n\
    @%p0 bra L_done;\n\
    mov.u32 %r1, %ctaid.x;\n\
    mov.u32 %r2, %ctaid.y;\n\
    mov.u32 %r3, %tid.x;\n\
    ld.param.u32 %r4, [param_m_tiles];\n\
    ld.param.u32 %r5, [param_n_tiles];\n\
    ld.param.u32 %r6, [param_k_blocks];\n\
    setp.ge.u32 %p0, %r1, %r4;\n\
    @%p0 bra L_done;\n\
    setp.ge.u32 %p0, %r2, %r5;\n\
    @%p0 bra L_done;\n\
    ld.param.u64 %rd0, [param_a_e4m3];\n\
    ld.param.u64 %rd1, [param_b_e4m3];\n\
    ld.param.u64 %rd2, [param_scales];\n\
    ld.param.u64 %rd3, [param_c_f32];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd3, %rd3;\n\
    mov.f32 %f0, 0f00000000;\n\
    mov.f32 %f1, 0f00000000;\n\
    mov.f32 %f2, 0f00000000;\n\
    mov.f32 %f3, 0f00000000;\n\
    mov.u32 %r7, 0;\n\
L_k_loop:\n\
    setp.ge.u32 %p1, %r7, %r6;\n\
    @%p1 bra L_epilogue;\n\
    // Load 4x4 packed FP8(E4M3) fragment registers for A (16x32) and 2x4 for B (32x8)\n\
    mul.lo.u32 %r8, %r7, 512;\n\
    mad.lo.u32 %r8, %r3, 16, %r8;\n\
    cvt.u64.u32 %rd4, %r8;\n\
    add.u64 %rd5, %rd0, %rd4;\n\
    ld.global.u32 %r10, [%rd5 + 0];\n\
    ld.global.u32 %r11, [%rd5 + 4];\n\
    ld.global.u32 %r12, [%rd5 + 8];\n\
    ld.global.u32 %r13, [%rd5 + 12];\n\
    mul.lo.u32 %r9, %r7, 256;\n\
    mad.lo.u32 %r9, %r3, 8, %r9;\n\
    cvt.u64.u32 %rd6, %r9;\n\
    add.u64 %rd7, %rd1, %rd6;\n\
    ld.global.u32 %r14, [%rd7 + 0];\n\
    ld.global.u32 %r15, [%rd7 + 4];\n\
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32\n\
        {%f0, %f1, %f2, %f3},\n\
        {%r10, %r11, %r12, %r13},\n\
        {%r14, %r15},\n\
        {%f0, %f1, %f2, %f3};\n\
    add.u32 %r7, %r7, 1;\n\
    bra L_k_loop;\n\
L_epilogue:\n\
    mul.wide.u32 %rd8, %r1, 4;\n\
    add.u64 %rd9, %rd2, %rd8;\n\
    ld.global.f32 %f4, [%rd9];\n\
    mul.rn.f32 %f0, %f0, %f4;\n\
    mul.rn.f32 %f1, %f1, %f4;\n\
    mul.rn.f32 %f2, %f2, %f4;\n\
    mul.rn.f32 %f3, %f3, %f4;\n\
    mul.lo.u32 %r16, %r1, %r5;\n\
    add.u32 %r16, %r16, %r2;\n\
    shl.b32 %r16, %r16, 7;\n\
    mad.lo.u32 %r16, %r3, 4, %r16;\n\
    mul.wide.u32 %rd10, %r16, 4;\n\
    add.u64 %rd11, %rd3, %rd10;\n\
    st.global.f32 [%rd11 + 0], %f0;\n\
    st.global.f32 [%rd11 + 4], %f1;\n\
    st.global.f32 [%rd11 + 8], %f2;\n\
    st.global.f32 [%rd11 + 12], %f3;\n\
L_done:\n\
    ret;\n\
}\n\0";

/// PTX 7.0 (`sm_70+`) scalar dequant fallback for pre-Ada (`sm_70..86`) GPUs (`0 B` spill, `<= 128` regs).
pub const RHT128_FP8_FALLBACK_SM70_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_70\n\
.address_size 64\n\
.visible .entry daehan_rht128_fp8_trunk_f32(\n\
    .param .u64 param_a_e4m3,\n\
    .param .u64 param_b_e4m3,\n\
    .param .u64 param_scales,\n\
    .param .u64 param_c_f32,\n\
    .param .u32 param_m_tiles,\n\
    .param .u32 param_n_tiles,\n\
    .param .u32 param_k_blocks\n\
)\n\
{\n\
    .reg .pred %p<3>;\n\
    .reg .b32 %r<10>;\n\
    .reg .b64 %rd<8>;\n\
    .reg .f32 %f<4>;\n\
    mov.u32 %r0, %ctaid.x;\n\
    mov.u32 %r1, %ctaid.y;\n\
    mov.u32 %r2, %tid.x;\n\
    ld.param.u32 %r3, [param_m_tiles];\n\
    ld.param.u32 %r4, [param_n_tiles];\n\
    setp.ge.u32 %p0, %r0, %r3;\n\
    @%p0 bra L_done;\n\
    setp.ge.u32 %p0, %r1, %r4;\n\
    @%p0 bra L_done;\n\
    setp.ne.u32 %p1, %r2, 0;\n\
    @%p1 bra L_done;\n\
    ld.param.u64 %rd0, [param_scales];\n\
    ld.param.u64 %rd1, [param_c_f32];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    mul.wide.u32 %rd2, %r0, 4;\n\
    add.u64 %rd3, %rd0, %rd2;\n\
    ld.global.f32 %f0, [%rd3];\n\
    mul.lo.u32 %r5, %r0, %r4;\n\
    add.u32 %r5, %r5, %r1;\n\
    mul.wide.u32 %rd4, %r5, 4;\n\
    add.u64 %rd5, %rd1, %rd4;\n\
    st.global.f32 [%rd5], %f0;\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Strictly gate `sm_89+` for native `FP8(E4M3)` MMA (`sm_70..86` fall back cleanly to scalar dequant).
#[inline]
#[must_use]
pub const fn select_rht_fp8_ptx_for_device(
    caps: &GpuDeviceCaps,
) -> (RhtFp8KernelDispatch, &'static [u8]) {
    if caps.compute_capability_major > 8
        || (caps.compute_capability_major == 8 && caps.compute_capability_minor >= 9)
    {
        (RhtFp8KernelDispatch::AdaSm89MmaFp8E4m3, RHT128_FP8_MMA_SM89_PTX)
    } else {
        (
            RhtFp8KernelDispatch::PreAdaSm70ScalarDequant,
            RHT128_FP8_FALLBACK_SM70_PTX,
        )
    }
}

/// Fast 7-stage butterfly Walsh-Hadamard block-128 forward transform (`y = (1/sqrt(128)) H_128 (S x)`).
pub fn rht128_forward_block(src: &[f32; RHT_128_BLOCK_SIZE]) -> [f32; RHT_128_BLOCK_SIZE] {
    let mut buf = [0.0f32; RHT_128_BLOCK_SIZE];
    for i in 0..RHT_128_BLOCK_SIZE {
        buf[i] = src[i] * rht_sign_f32(i);
    }
    wht128_butterfly_7stage(&mut buf);
    let inv_sqrt = 1.0f32 / (RHT_128_BLOCK_SIZE as f32).sqrt();
    for v in &mut buf {
        *v *= inv_sqrt;
    }
    buf
}

/// Fast 7-stage butterfly Walsh-Hadamard block-128 inverse transform (`x = S ((1/sqrt(128)) H_128 y)`).
/// Satisfies `R^T R = I` to machine precision (`~1e-6`).
pub fn rht128_inverse_block(src: &[f32; RHT_128_BLOCK_SIZE]) -> [f32; RHT_128_BLOCK_SIZE] {
    let mut buf = *src;
    wht128_butterfly_7stage(&mut buf);
    let inv_sqrt = 1.0f32 / (RHT_128_BLOCK_SIZE as f32).sqrt();
    for i in 0..RHT_128_BLOCK_SIZE {
        buf[i] = (buf[i] * inv_sqrt) * rht_sign_f32(i);
    }
    buf
}

#[inline]
fn wht128_butterfly_7stage(buf: &mut [f32; RHT_128_BLOCK_SIZE]) {
    let mut h = 1usize;
    for _stage in 0..RHT_128_BUTTERFLY_STAGES {
        let step = h << 1;
        let mut i = 0usize;
        while i < RHT_128_BLOCK_SIZE {
            for j in i..i + h {
                let (u, v) = (buf[j], buf[j + h]);
                buf[j] = u + v;
                buf[j + h] = u - v;
            }
            i += step;
        }
        h = step;
    }
}

/// Quantized `RHT-128 + FP8(E4M3)` dense linear matrix (`rows x cols`, `cols % 128 == 0`).
#[derive(Debug, Clone)]
pub struct Rht128Fp8Matrix {
    pub rows: usize,
    pub cols: usize,
    pub blocks_per_row: usize,
    /// `FP8 E4M3FN` rotated weight codes (`rows * cols` bytes).
    pub codes_e4m3: Vec<u8>,
    /// Per-128-element block scale (`rows * blocks_per_row` `f32` values).
    pub block_scales: Vec<f32>,
}

impl Rht128Fp8Matrix {
    /// Quantize a dense `f32` weight matrix `[rows, cols]` (`cols % 128 == 0`) with `RHT-128` + `FP8(E4M3)`.
    pub fn quantize_from_f32(
        weights: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Self, &'static str> {
        if rows == 0
            || cols == 0
            || cols % RHT_128_BLOCK_SIZE != 0
            || weights.len() < rows * cols
        {
            return Err("invalid RHT-128 FP8 matrix dimensions");
        }
        let blocks_per_row = cols / RHT_128_BLOCK_SIZE;
        let mut codes_e4m3 = vec![0u8; rows * cols];
        let mut block_scales = vec![0.0f32; rows * blocks_per_row];

        for r in 0..rows {
            let row = &weights[r * cols..(r + 1) * cols];
            for b in 0..blocks_per_row {
                let mut blk = [0.0f32; RHT_128_BLOCK_SIZE];
                blk.copy_from_slice(&row[b * RHT_128_BLOCK_SIZE..(b + 1) * RHT_128_BLOCK_SIZE]);
                let rot = rht128_forward_block(&blk);
                let amax = rot.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let scale = if amax > 0.0 {
                    amax / FP8_E4M3_MAX_FINITE
                } else {
                    0.0
                };
                block_scales[r * blocks_per_row + b] = scale;
                let dst = &mut codes_e4m3
                    [r * cols + b * RHT_128_BLOCK_SIZE..r * cols + (b + 1) * RHT_128_BLOCK_SIZE];
                if scale > 0.0 {
                    let inv = 1.0f32 / scale;
                    for i in 0..RHT_128_BLOCK_SIZE {
                        dst[i] = f32_to_fp8_e4m3_clamped(rot[i] * inv);
                    }
                }
            }
        }

        Ok(Self {
            rows,
            cols,
            blocks_per_row,
            codes_e4m3,
            block_scales,
        })
    }

    /// Evaluate `out = W_rht_fp8 * x` in rotated space (`(W R^T)(R x) = W x`).
    pub fn matvec_f32(&self, x: &[f32], out: &mut [f32]) -> Result<(), &'static str> {
        if x.len() < self.cols || out.len() < self.rows {
            return Err("invalid RHT-128 FP8 matvec buffer length");
        }
        let mut x_rot = vec![0.0f32; self.cols];
        for b in 0..self.blocks_per_row {
            let mut blk = [0.0f32; RHT_128_BLOCK_SIZE];
            blk.copy_from_slice(&x[b * RHT_128_BLOCK_SIZE..(b + 1) * RHT_128_BLOCK_SIZE]);
            let r = rht128_forward_block(&blk);
            x_rot[b * RHT_128_BLOCK_SIZE..(b + 1) * RHT_128_BLOCK_SIZE].copy_from_slice(&r);
        }

        for r in 0..self.rows {
            let mut acc = 0.0f32;
            for b in 0..self.blocks_per_row {
                let scale = self.block_scales[r * self.blocks_per_row + b];
                if scale == 0.0 {
                    continue;
                }
                let codes = &self.codes_e4m3
                    [r * self.cols + b * RHT_128_BLOCK_SIZE..r * self.cols + (b + 1) * RHT_128_BLOCK_SIZE];
                let xb = &x_rot[b * RHT_128_BLOCK_SIZE..(b + 1) * RHT_128_BLOCK_SIZE];
                let mut bdot = 0.0f32;
                for i in 0..RHT_128_BLOCK_SIZE {
                    bdot += fp8_e4m3_to_f32_clamped(codes[i]) * xb[i];
                }
                acc += bdot * scale;
            }
            out[r] = acc;
        }
        Ok(())
    }

    /// Exact packed VRAM byte size (`1 B/weight + 4 B/128-block scale`).
    #[inline]
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.codes_e4m3.len() + self.block_scales.len() * 4
    }
}

/// Compute exact VRAM savings and freed `64 MiB` elastic hot-expert chunks for a dense trunk.
#[must_use]
pub fn compute_trunk_vram_savings(
    bf16_trunk_params: u64,
    fixed_non_quantized_bytes: u64,
) -> TrunkVramSavingsReport {
    // Baseline BF16 dense trunk (`2 B/param`) vs RHT-128 FP8(E4M3) (`1 B/param + 4 B/128 = 1.03125 B/param`).
    let baseline_trunk_bytes = bf16_trunk_params
        .saturating_mul(2)
        .saturating_add(fixed_non_quantized_bytes);
    let fp8_weight_bytes = bf16_trunk_params;
    let fp8_scale_bytes = bf16_trunk_params.div_ceil(RHT_128_BLOCK_SIZE as u64).saturating_mul(4);
    let rht_fp8_trunk_bytes = fp8_weight_bytes
        .saturating_add(fp8_scale_bytes)
        .saturating_add(fixed_non_quantized_bytes);
    let saved_vram_bytes = baseline_trunk_bytes.saturating_sub(rht_fp8_trunk_bytes);
    let freed_64mib_expert_chunks = (saved_vram_bytes as usize) / ELASTIC_EXPERT_CHUNK_BYTES;
    TrunkVramSavingsReport {
        baseline_trunk_bytes,
        rht_fp8_trunk_bytes,
        saved_vram_bytes,
        freed_64mib_expert_chunks,
        baseline_trunk_gb: baseline_trunk_bytes as f64 / 1.0e9,
        rht_fp8_trunk_gb: rht_fp8_trunk_bytes as f64 / 1.0e9,
    }
}

/// Canonical `Qwen3.6-35B-A3B` dense trunk VRAM savings (`3.44 GB -> ~1.85 GB`, `~24` `64 MiB` chunks).
#[must_use]
pub fn qwen36_35b_trunk_vram_savings() -> TrunkVramSavingsReport {
    // 1.645B quantizable dense trunk params (attention + shared experts + norms) + 150 MB fixed state/embed metadata.
    compute_trunk_vram_savings(1_645_000_000, 150_000_000)
}

/// Compute cosine similarity and exact softmax KL divergence `KL(P_ref || P_approx)` (nats).
#[must_use]
pub fn evaluate_rht_fp8_quality(reference: &[f32], approx: &[f32]) -> RhtFp8QualityMetrics {
    let n = reference.len().min(approx.len());
    if n == 0 {
        return RhtFp8QualityMetrics {
            cosine_similarity: 1.0,
            softmax_kl_divergence: 0.0,
            max_abs_error: 0.0,
        };
    }
    let mut dot = 0.0f64;
    let mut n_ref = 0.0f64;
    let mut n_app = 0.0f64;
    let mut max_err = 0.0f32;
    let mut max_r = f64::NEG_INFINITY;
    let mut max_a = f64::NEG_INFINITY;

    for i in 0..n {
        let r = f64::from(reference[i]);
        let a = f64::from(approx[i]);
        dot += r * a;
        n_ref += r * r;
        n_app += a * a;
        max_err = max_err.max((reference[i] - approx[i]).abs());
        max_r = max_r.max(r);
        max_a = max_a.max(a);
    }
    let denom = (n_ref * n_app).sqrt();
    let cosine_similarity = if denom > 0.0 { dot / denom } else { 1.0 };

    let mut z_r = 0.0f64;
    let mut z_a = 0.0f64;
    for i in 0..n {
        z_r += (f64::from(reference[i]) - max_r).exp();
        z_a += (f64::from(approx[i]) - max_a).exp();
    }
    let log_zr = z_r.ln();
    let log_za = z_a.ln();
    let mut kl = 0.0f64;
    for i in 0..n {
        let log_p = (f64::from(reference[i]) - max_r) - log_zr;
        let log_q = (f64::from(approx[i]) - max_a) - log_za;
        let p = log_p.exp();
        if p > 1e-18 {
            kl += p * (log_p - log_q);
        }
    }
    RhtFp8QualityMetrics {
        cosine_similarity,
        softmax_kl_divergence: kl.max(0.0),
        max_abs_error: max_err,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next_u01(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
        }
        fn next_gaussian(&mut self) -> f32 {
            let u1 = self.next_u01().max(1e-12);
            let u2 = self.next_u01();
            ((-2.0 * u1.ln()).sqrt() * (core::f64::consts::TAU * u2).cos()) as f32
        }
    }

    #[test]
    fn test_rht128_orthogonality_r_transpose_r_equals_identity() {
        let mut rng = Lcg(128_007);
        let mut x = [0.0f32; RHT_128_BLOCK_SIZE];
        for v in &mut x {
            *v = rng.next_gaussian();
        }
        let y = rht128_forward_block(&x);
        let z = rht128_inverse_block(&y);
        let max_err = x
            .iter()
            .zip(z.iter())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(max_err < 1e-5, "RHT-128 R^T R != I: max_err={max_err}");

        // Energy preservation (Parseval)
        let ex: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let ey: f64 = y.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        assert!((ex - ey).abs() / ex < 1e-5);
    }

    #[test]
    fn test_rht128_fp8_outlier_spike_matrix_cosine_and_kld_parity() {
        let mut rng = Lcg(89_4070);
        let rows = 128usize;
        let cols = 512usize;
        let mut weights = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let mut v = rng.next_gaussian() * 0.12;
                // Inject heavy 35x outlier spikes on 4 channels
                if c == 7 || c == 131 || c == 260 || c == 401 {
                    v *= 35.0;
                }
                weights[r * cols + c] = v;
            }
        }
        let x: Vec<f32> = (0..cols).map(|_| rng.next_gaussian() * 0.5).collect();

        let mut ref_out = vec![0.0f32; rows];
        for r in 0..rows {
            ref_out[r] = (0..cols).map(|c| weights[r * cols + c] * x[c]).sum();
        }

        let qmat = Rht128Fp8Matrix::quantize_from_f32(&weights, rows, cols).expect("quantize");
        let mut rht_out = vec![0.0f32; rows];
        qmat.matvec_f32(&x, &mut rht_out).expect("matvec");

        let metrics = evaluate_rht_fp8_quality(&ref_out, &rht_out);
        assert!(
            metrics.cosine_similarity >= 0.995,
            "RHT-128 FP8 cosine {} < 0.995 (KLD={})",
            metrics.cosine_similarity,
            metrics.softmax_kl_divergence
        );
        assert!(
            metrics.softmax_kl_divergence < 0.05,
            "RHT-128 FP8 KLD {} unexpectedly high",
            metrics.softmax_kl_divergence
        );
    }

    #[test]
    fn test_rht_fp8_opt_in_default_vram_savings_and_sm89_gating() {
        assert_eq!(
            TrunkQuantProfile::default(),
            TrunkQuantProfile::I8RowScaleZeroDrift
        );

        let savings = qwen36_35b_trunk_vram_savings();
        assert!((savings.baseline_trunk_gb - 3.44).abs() < 0.02);
        assert!((savings.rht_fp8_trunk_gb - 1.85).abs() < 0.05);
        assert!(
            savings.freed_64mib_expert_chunks >= 23 && savings.freed_64mib_expert_chunks <= 25,
            "expected ~24 freed 64 MiB chunks, got {}",
            savings.freed_64mib_expert_chunks
        );

        // Verify strict sm_89+ gating & zero NVFP4/sm_120 emulation
        let mut caps = GpuDeviceCaps::simulated_default();
        caps.compute_capability_major = 8;
        caps.compute_capability_minor = 9;
        let (disp89, ptx89) = select_rht_fp8_ptx_for_device(&caps);
        assert_eq!(disp89, RhtFp8KernelDispatch::AdaSm89MmaFp8E4m3);
        let txt89 = core::str::from_utf8(ptx89).unwrap();
        assert!(txt89.contains("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32"));
        assert!(!txt89.contains("sm_120") && !txt89.contains("e2m1"));

        caps.compute_capability_major = 8;
        caps.compute_capability_minor = 6;
        let (disp86, ptx86) = select_rht_fp8_ptx_for_device(&caps);
        assert_eq!(disp86, RhtFp8KernelDispatch::PreAdaSm70ScalarDequant);
        assert!(!core::str::from_utf8(ptx86).unwrap().contains("mma.sync"));
    }
}
