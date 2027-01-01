// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `C=64` Chunkwise Parallel WY Representation (`I - W Y^T`) for Gated DeltaNet prefill (`M11`,
//! `L >= 32`) with intra-chunk lower-triangular solve `(I - T_strict)`, inter-chunk state carry
//! `S_{c+1} = alpha_chunk * S_c + ...`, explicit `SafeBaselineFallback` to sequential recurrence
//! on edge dimensions or non-finite intermediates, and `sm_80+` PTX chunk kernel (pure acyclic
//! leaf module: `0 B` spill, `<= 128` regs, `0` `unsafe`).

/// Canonical WY chunk size (`C = 64`).
pub const DELTANET_WY_CHUNK_SIZE: usize = 64;
/// Minimum prefill length to engage `C=64` chunkwise parallel WY (`L >= 32`).
pub const DELTANET_WY_MIN_PREFILL_TOKENS: usize = 32;
/// Maximum head dimension supported by the WY prefill path.
pub const DELTANET_WY_MAX_HEAD_DIM: usize = 256;

/// Built-in module ID for [`DELTANET_WY_CHUNK_F32_PTX`].
pub const BUILTIN_DELTANET_WY_CHUNK_F32_MODULE_ID: &str = "__builtin_deltanet_wy_chunk_f32";
/// Entry symbol inside [`DELTANET_WY_CHUNK_F32_PTX`].
pub const DELTANET_WY_CHUNK_F32_ENTRY_SYMBOL: &str = "daehan_deltanet_wy_chunk_f32";

/// Explicit reason why [`deltanet_wy_prefill_f32`] engaged `SafeBaselineFallback`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WyFallbackReason {
    ShortSequenceBelow32,
    EdgeHeadDim,
    NonFiniteInputOrDecay,
    NonFiniteWyIntermediate,
}

/// Active execution mode reported by [`deltanet_wy_prefill_f32`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeltaNetWyDispatchMode {
    ChunkwiseWy64,
    SafeBaselineFallback(WyFallbackReason),
}

/// Telemetry emitted by [`deltanet_wy_prefill_f32`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeltaNetWyReport {
    pub seq_len: usize,
    pub head_dim: usize,
    pub chunks_processed: usize,
    pub mode: DeltaNetWyDispatchMode,
}

/// Borrowed sequence batch inputs for DeltaNet prefill (`[seq_len, head_dim]` tensors).
#[derive(Debug, Clone, Copy)]
pub struct DeltaNetPrefillInputs<'a> {
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub decay_g: &'a [f32],
    pub beta: &'a [f32],
    pub seq_len: usize,
    pub head_dim: usize,
}

/// PTX 7.0 (`sm_80+`) GPU chunkwise WY intra-chunk output + inter-chunk state carry kernel
/// (`0 B` `.local` spill, `<= 128` regs).
pub const DELTANET_WY_CHUNK_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry daehan_deltanet_wy_chunk_f32(\n\
    .param .u64 param_q, .param .u64 param_k, .param .u64 param_u,\n\
    .param .u64 param_cum_log_g, .param .u64 param_state, .param .u64 param_out,\n\
    .param .u32 param_chunk_len, .param .u32 param_head_dim\n\
)\n\
{\n\
    .shared .align 4 .f32 s_g[64]; .shared .align 4 .f32 s_u[64];\n\
    .reg .pred %p<6>; .reg .b32 %r<16>; .reg .b64 %rd<16>; .reg .f32 %f<18>;\n\
    mov.u32 %r0, %ntid.x; setp.ne.u32 %p0, %r0, 32; @%p0 bra L_done;\n\
    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %tid.x;\n\
    ld.param.u32 %r3, [param_chunk_len]; ld.param.u32 %r4, [param_head_dim];\n\
    setp.ge.u32 %p0, %r1, %r4; @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r3, 0; @%p0 bra L_done;\n\
    setp.gt.u32 %p0, %r3, 64; @%p0 bra L_done;\n\
    ld.param.u64 %rd0, [param_q]; ld.param.u64 %rd1, [param_k]; ld.param.u64 %rd2, [param_u];\n\
    ld.param.u64 %rd3, [param_cum_log_g]; ld.param.u64 %rd4, [param_state]; ld.param.u64 %rd5, [param_out];\n\
    cvta.to.global.u64 %rd0, %rd0; cvta.to.global.u64 %rd1, %rd1; cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd3, %rd3; cvta.to.global.u64 %rd4, %rd4; cvta.to.global.u64 %rd5, %rd5;\n\
    mov.u32 %r5, %r2;\n\
L_load_smem:\n\
    setp.ge.u32 %p1, %r5, %r3; @%p1 bra L_smem_done;\n\
    mul.wide.u32 %rd6, %r5, 4; add.u64 %rd7, %rd3, %rd6; ld.global.f32 %f0, [%rd7];\n\
    shl.b32 %r6, %r5, 2; st.shared.f32 [s_g + %r6], %f0;\n\
    mul.lo.u32 %r7, %r5, %r4; add.u32 %r7, %r7, %r1; mul.wide.u32 %rd8, %r7, 4;\n\
    add.u64 %rd9, %rd2, %rd8; ld.global.f32 %f1, [%rd9]; st.shared.f32 [s_u + %r6], %f1;\n\
    add.u32 %r5, %r5, 32; bra L_load_smem;\n\
L_smem_done:\n\
    bar.sync 0; mul.wide.u32 %rd10, %r1, %r4; shl.b64 %rd10, %rd10, 2; add.u64 %rd11, %rd4, %rd10;\n\
    mov.f32 %f12, 0f3FB8AA3B; mov.f32 %f13, 0fC2FC0000; mov.f32 %f14, 0f42FC0000; mov.u32 %r8, 0;\n\
L_t_loop:\n\
    setp.ge.u32 %p2, %r8, %r3; @%p2 bra L_state_carry;\n\
    shl.b32 %r6, %r8, 2; ld.shared.f32 %f2, [s_g + %r6];\n\
    mul.rn.f32 %f3, %f2, %f12; max.f32 %f3, %f3, %f13; min.f32 %f3, %f3, %f14; ex2.approx.f32 %f3, %f3;\n\
    mul.wide.u32 %rd12, %r8, %r4; shl.b64 %rd12, %rd12, 2; add.u64 %rd13, %rd0, %rd12;\n\
    mov.f32 %f4, 0f00000000; mov.u32 %r5, %r2;\n\
L_sq_loop:\n\
    setp.ge.u32 %p1, %r5, %r4; @%p1 bra L_sq_red;\n\
    mul.wide.u32 %rd6, %r5, 4; add.u64 %rd7, %rd11, %rd6; add.u64 %rd8, %rd13, %rd6;\n\
    ld.global.f32 %f5, [%rd7]; ld.global.f32 %f6, [%rd8]; fma.rn.f32 %f4, %f5, %f6, %f4;\n\
    add.u32 %r5, %r5, 32; bra L_sq_loop;\n\
L_sq_red:\n\
    mov.b32 %r9, %f4; shfl.sync.bfly.b32 %r10, %r9, 16, 31, 0xffffffff; mov.b32 %f7, %r10; add.rn.f32 %f4, %f4, %f7;\n\
    mov.b32 %r9, %f4; shfl.sync.bfly.b32 %r10, %r9, 8, 31, 0xffffffff; mov.b32 %f7, %r10; add.rn.f32 %f4, %f4, %f7;\n\
    mov.b32 %r9, %f4; shfl.sync.bfly.b32 %r10, %r9, 4, 31, 0xffffffff; mov.b32 %f7, %r10; add.rn.f32 %f4, %f4, %f7;\n\
    mov.b32 %r9, %f4; shfl.sync.bfly.b32 %r10, %r9, 2, 31, 0xffffffff; mov.b32 %f7, %r10; add.rn.f32 %f4, %f4, %f7;\n\
    mov.b32 %r9, %f4; shfl.sync.bfly.b32 %r10, %r9, 1, 31, 0xffffffff; mov.b32 %f7, %r10; add.rn.f32 %f4, %f4, %f7;\n\
    mul.rn.f32 %f8, %f4, %f3; mov.u32 %r11, 0;\n\
L_j_loop:\n\
    setp.gt.u32 %p3, %r11, %r8; @%p3 bra L_t_store;\n\
    mul.wide.u32 %rd14, %r11, %r4; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd1, %rd14;\n\
    mov.f32 %f9, 0f00000000; mov.u32 %r5, %r2;\n\
L_qk_loop:\n\
    setp.ge.u32 %p1, %r5, %r4; @%p1 bra L_qk_red;\n\
    mul.wide.u32 %rd6, %r5, 4; add.u64 %rd7, %rd13, %rd6; add.u64 %rd8, %rd15, %rd6;\n\
    ld.global.f32 %f5, [%rd7]; ld.global.f32 %f6, [%rd8]; fma.rn.f32 %f9, %f5, %f6, %f9;\n\
    add.u32 %r5, %r5, 32; bra L_qk_loop;\n\
L_qk_red:\n\
    mov.b32 %r9, %f9; shfl.sync.bfly.b32 %r10, %r9, 16, 31, 0xffffffff; mov.b32 %f7, %r10; add.rn.f32 %f9, %f9, %f7;\n\
    mov.b32 %r9, %f9; shfl.sync.bfly.b32 %r10, %r9, 8, 31, 0xffffffff; mov.b32 %f7, %r10; add.rn.f32 %f9, %f9, %f7;\n\
    mov.b32 %r9, %f9; shfl.sync.bfly.b32 %r10, %r9, 4, 31, 0xffffffff; mov.b32 %f7, %r10; add.rn.f32 %f9, %f9, %f7;\n\
    mov.b32 %r9, %f9; shfl.sync.bfly.b32 %r10, %r9, 2, 31, 0xffffffff; mov.b32 %f7, %r10; add.rn.f32 %f9, %f9, %f7;\n\
    mov.b32 %r9, %f9; shfl.sync.bfly.b32 %r10, %r9, 1, 31, 0xffffffff; mov.b32 %f7, %r10; add.rn.f32 %f9, %f9, %f7;\n\
    shl.b32 %r12, %r11, 2; ld.shared.f32 %f10, [s_g + %r12]; ld.shared.f32 %f11, [s_u + %r12];\n\
    sub.rn.f32 %f10, %f2, %f10; mul.rn.f32 %f10, %f10, %f12; max.f32 %f10, %f10, %f13; min.f32 %f10, %f10, %f14;\n\
    ex2.approx.f32 %f10, %f10; mul.rn.f32 %f9, %f9, %f10; fma.rn.f32 %f8, %f9, %f11, %f8;\n\
    add.u32 %r11, %r11, 1; bra L_j_loop;\n\
L_t_store:\n\
    setp.eq.u32 %p4, %r2, 0; @%p4 mul.lo.u32 %r13, %r8, %r4; @%p4 add.u32 %r13, %r13, %r1;\n\
    @%p4 mul.wide.u32 %rd6, %r13, 4; @%p4 add.u64 %rd7, %rd5, %rd6; @%p4 st.global.f32 [%rd7], %f8;\n\
    add.u32 %r8, %r8, 1; bra L_t_loop;\n\
L_state_carry:\n\
    sub.u32 %r14, %r3, 1; shl.b32 %r14, %r14, 2; ld.shared.f32 %f2, [s_g + %r14];\n\
    mul.rn.f32 %f3, %f2, %f12; max.f32 %f3, %f3, %f13; min.f32 %f3, %f3, %f14; ex2.approx.f32 %f3, %f3;\n\
    mov.u32 %r5, %r2;\n\
L_carry_col:\n\
    setp.ge.u32 %p1, %r5, %r4; @%p1 bra L_done;\n\
    mul.wide.u32 %rd6, %r5, 4; add.u64 %rd7, %rd11, %rd6; ld.global.f32 %f4, [%rd7];\n\
    mul.rn.f32 %f4, %f4, %f3; mov.u32 %r11, 0;\n\
L_carry_j:\n\
    setp.ge.u32 %p3, %r11, %r3; @%p3 bra L_carry_store;\n\
    shl.b32 %r12, %r11, 2; ld.shared.f32 %f10, [s_g + %r12]; ld.shared.f32 %f11, [s_u + %r12];\n\
    sub.rn.f32 %f10, %f2, %f10; mul.rn.f32 %f10, %f10, %f12; max.f32 %f10, %f10, %f13; min.f32 %f10, %f10, %f14;\n\
    ex2.approx.f32 %f10, %f10; mul.rn.f32 %f11, %f11, %f10;\n\
    mul.lo.u32 %r13, %r11, %r4; add.u32 %r13, %r13, %r5; mul.wide.u32 %rd8, %r13, 4;\n\
    add.u64 %rd9, %rd1, %rd8; ld.global.f32 %f5, [%rd9]; fma.rn.f32 %f4, %f11, %f5, %f4;\n\
    add.u32 %r11, %r11, 1; bra L_carry_j;\n\
L_carry_store:\n\
    st.global.f32 [%rd7], %f4; add.u32 %r5, %r5, 32; bra L_carry_col;\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Exact sequential Gated DeltaNet recurrence baseline (`SafeBaselineFallback` & parity oracle).
pub fn deltanet_sequential_reference_f32(
    inp: DeltaNetPrefillInputs<'_>,
    state: &mut [f32],
    out: &mut [f32],
) -> Result<(), &'static str> {
    let total = inp.seq_len.checked_mul(inp.head_dim).ok_or("overflow")?;
    let state_len = inp.head_dim.checked_mul(inp.head_dim).ok_or("overflow")?;
    if inp.head_dim == 0
        || inp.q.len() < total
        || inp.k.len() < total
        || inp.v.len() < total
        || inp.decay_g.len() < inp.seq_len
        || inp.beta.len() < inp.seq_len
        || state.len() < state_len
        || out.len() < total
    {
        return Err("invalid buffer dimensions");
    }

    let d = inp.head_dim;
    for t in 0..inp.seq_len {
        let g = inp.decay_g[t];
        let b = inp.beta[t];
        let q_t = &inp.q[t * d..(t + 1) * d];
        let k_t = &inp.k[t * d..(t + 1) * d];
        let v_t = &inp.v[t * d..(t + 1) * d];
        let o_t = &mut out[t * d..(t + 1) * d];

        for r in 0..d {
            let row = &mut state[r * d..(r + 1) * d];
            let mut sk = 0.0f32;
            for c in 0..d {
                row[c] *= g;
                sk += row[c] * k_t[c];
            }
            let delta = b * (v_t[r] - sk);
            let mut o_val = 0.0f32;
            for c in 0..d {
                row[c] += delta * k_t[c];
                o_val += row[c] * q_t[c];
            }
            o_t[r] = o_val;
        }
    }
    Ok(())
}

/// Pure-Rust `C=64` Chunkwise Parallel WY DeltaNet prefill (`I - W Y^T`) with automatic
/// `SafeBaselineFallback` on short sequences (`L < 32`), edge dimensions, or non-finite values.
pub fn deltanet_wy_prefill_f32(
    inp: DeltaNetPrefillInputs<'_>,
    state: &mut [f32],
    out: &mut [f32],
) -> Result<DeltaNetWyReport, &'static str> {
    let total = inp.seq_len.checked_mul(inp.head_dim).ok_or("overflow")?;
    let state_len = inp.head_dim.checked_mul(inp.head_dim).ok_or("overflow")?;
    if inp.head_dim == 0
        || inp.q.len() < total
        || inp.k.len() < total
        || inp.v.len() < total
        || inp.decay_g.len() < inp.seq_len
        || inp.beta.len() < inp.seq_len
        || state.len() < state_len
        || out.len() < total
    {
        return Err("invalid buffer dimensions");
    }

    if inp.seq_len < DELTANET_WY_MIN_PREFILL_TOKENS {
        deltanet_sequential_reference_f32(inp, state, out)?;
        return Ok(DeltaNetWyReport {
            seq_len: inp.seq_len,
            head_dim: inp.head_dim,
            chunks_processed: usize::from(inp.seq_len > 0),
            mode: DeltaNetWyDispatchMode::SafeBaselineFallback(
                WyFallbackReason::ShortSequenceBelow32,
            ),
        });
    }
    if inp.head_dim > DELTANET_WY_MAX_HEAD_DIM {
        deltanet_sequential_reference_f32(inp, state, out)?;
        return Ok(DeltaNetWyReport {
            seq_len: inp.seq_len,
            head_dim: inp.head_dim,
            chunks_processed: inp.seq_len.div_ceil(DELTANET_WY_CHUNK_SIZE),
            mode: DeltaNetWyDispatchMode::SafeBaselineFallback(WyFallbackReason::EdgeHeadDim),
        });
    }
    if inp.decay_g[..inp.seq_len].iter().any(|&g| !g.is_finite() || g <= 1e-12)
        || inp.beta[..inp.seq_len].iter().any(|&b| !b.is_finite())
        || inp.q[..total].iter().any(|&x| !x.is_finite())
        || inp.k[..total].iter().any(|&x| !x.is_finite())
        || inp.v[..total].iter().any(|&x| !x.is_finite())
        || state[..state_len].iter().any(|&x| !x.is_finite())
    {
        deltanet_sequential_reference_f32(inp, state, out)?;
        return Ok(DeltaNetWyReport {
            seq_len: inp.seq_len,
            head_dim: inp.head_dim,
            chunks_processed: inp.seq_len.div_ceil(DELTANET_WY_CHUNK_SIZE),
            mode: DeltaNetWyDispatchMode::SafeBaselineFallback(
                WyFallbackReason::NonFiniteInputOrDecay,
            ),
        });
    }

    let initial_state = state[..state_len].to_vec();
    let mut chunks_processed = 0usize;
    let mut start = 0usize;
    while start < inp.seq_len {
        let c_len = (inp.seq_len - start).min(DELTANET_WY_CHUNK_SIZE);
        let chunk_inp = DeltaNetPrefillInputs {
            q: &inp.q[start * inp.head_dim..(start + c_len) * inp.head_dim],
            k: &inp.k[start * inp.head_dim..(start + c_len) * inp.head_dim],
            v: &inp.v[start * inp.head_dim..(start + c_len) * inp.head_dim],
            decay_g: &inp.decay_g[start..start + c_len],
            beta: &inp.beta[start..start + c_len],
            seq_len: c_len,
            head_dim: inp.head_dim,
        };
        let ok = run_single_wy_chunk_f64_solve(
            chunk_inp,
            &mut state[..state_len],
            &mut out[start * inp.head_dim..(start + c_len) * inp.head_dim],
        );
        if !ok {
            state[..state_len].copy_from_slice(&initial_state);
            deltanet_sequential_reference_f32(inp, state, out)?;
            return Ok(DeltaNetWyReport {
                seq_len: inp.seq_len,
                head_dim: inp.head_dim,
                chunks_processed: inp.seq_len.div_ceil(DELTANET_WY_CHUNK_SIZE),
                mode: DeltaNetWyDispatchMode::SafeBaselineFallback(
                    WyFallbackReason::NonFiniteWyIntermediate,
                ),
            });
        }
        start += c_len;
        chunks_processed += 1;
    }

    Ok(DeltaNetWyReport {
        seq_len: inp.seq_len,
        head_dim: inp.head_dim,
        chunks_processed,
        mode: DeltaNetWyDispatchMode::ChunkwiseWy64,
    })
}

fn run_single_wy_chunk_f64_solve(
    chunk: DeltaNetPrefillInputs<'_>,
    state: &mut [f32],
    out_c: &mut [f32],
) -> bool {
    let c_len = chunk.seq_len;
    let d = chunk.head_dim;
    let mut cum_g = [0.0f64; DELTANET_WY_CHUNK_SIZE];
    let mut acc_g = 0.0f64;
    for t in 0..c_len {
        acc_g += f64::from(chunk.decay_g[t]).ln();
        if !acc_g.is_finite() {
            return false;
        }
        cum_g[t] = acc_g;
    }

    // Strictly lower-triangular T_strict[t, j] = -beta_t * exp(G[t] - G[j]) * (k_t . k_j) (j < t)
    let mut t_strict = vec![0.0f64; c_len * c_len];
    for t in 1..c_len {
        let bt = f64::from(chunk.beta[t]);
        let kt = &chunk.k[t * d..(t + 1) * d];
        for j in 0..t {
            let kj = &chunk.k[j * d..(j + 1) * d];
            let mut dot = 0.0f64;
            for dim in 0..d {
                dot += f64::from(kt[dim]) * f64::from(kj[dim]);
            }
            let val = -bt * (cum_g[t] - cum_g[j]).exp() * dot;
            if !val.is_finite() {
                return false;
            }
            t_strict[t * c_len + j] = val;
        }
    }

    // Forward-solve (I - T_strict) W_k = diag(beta * exp(G)) K and (I - T_strict) U_v = diag(beta) V
    let mut w_k = vec![0.0f64; c_len * d];
    let mut u_v = vec![0.0f64; c_len * d];
    for t in 0..c_len {
        let bt = f64::from(chunk.beta[t]);
        let bg = bt * cum_g[t].exp();
        if !bg.is_finite() {
            return false;
        }
        for dim in 0..d {
            let mut rhs_w = bg * f64::from(chunk.k[t * d + dim]);
            let mut rhs_u = bt * f64::from(chunk.v[t * d + dim]);
            for j in 0..t {
                let coeff = t_strict[t * c_len + j];
                rhs_w += coeff * w_k[j * d + dim];
                rhs_u += coeff * u_v[j * d + dim];
            }
            if !rhs_w.is_finite() || !rhs_u.is_finite() {
                return false;
            }
            w_k[t * d + dim] = rhs_w;
            u_v[t * d + dim] = rhs_u;
        }
    }

    // Effective update U[t, v] = U_v[t, v] - (S_0 * w_k[t])[v]
    let mut u_eff = vec![0.0f64; c_len * d];
    for t in 0..c_len {
        let wt = &w_k[t * d..(t + 1) * d];
        for r in 0..d {
            let row = &state[r * d..(r + 1) * d];
            let mut sw = 0.0f64;
            for c in 0..d {
                sw += f64::from(row[c]) * wt[c];
            }
            let u_val = u_v[t * d + r] - sw;
            if !u_val.is_finite() {
                return false;
            }
            u_eff[t * d + r] = u_val;
        }
    }

    // Intra-chunk causal output
    let mut qk_gamma = vec![0.0f64; c_len * c_len];
    for t in 0..c_len {
        let qt = &chunk.q[t * d..(t + 1) * d];
        for j in 0..=t {
            let kj = &chunk.k[j * d..(j + 1) * d];
            let mut dot = 0.0f64;
            for c in 0..d {
                dot += f64::from(qt[c]) * f64::from(kj[c]);
            }
            let w = (cum_g[t] - cum_g[j]).exp() * dot;
            if !w.is_finite() {
                return false;
            }
            qk_gamma[t * c_len + j] = w;
        }
    }
    for t in 0..c_len {
        let gamma0 = cum_g[t].exp();
        let qt = &chunk.q[t * d..(t + 1) * d];
        for r in 0..d {
            let row = &state[r * d..(r + 1) * d];
            let mut sq = 0.0f64;
            for c in 0..d {
                sq += f64::from(row[c]) * f64::from(qt[c]);
            }
            let mut o_val = gamma0 * sq;
            for j in 0..=t {
                o_val += qk_gamma[t * c_len + j] * u_eff[j * d + r];
            }
            if !o_val.is_finite() {
                return false;
            }
            out_c[t * d + r] = o_val as f32;
        }
    }

    // Inter-chunk state carry: S_{c+1} = alpha_chunk * S_c + sum_j tail_decay[j] * U[j] k[j]^T
    let alpha_chunk = cum_g[c_len - 1].exp();
    let mut tail_decay = [0.0f64; DELTANET_WY_CHUNK_SIZE];
    for j in 0..c_len {
        tail_decay[j] = (cum_g[c_len - 1] - cum_g[j]).exp();
        if !tail_decay[j].is_finite() {
            return false;
        }
    }
    for r in 0..d {
        let row = &mut state[r * d..(r + 1) * d];
        for c in 0..d {
            let mut s_new = alpha_chunk * f64::from(row[c]);
            for j in 0..c_len {
                s_new += tail_decay[j] * u_eff[j * d + r] * f64::from(chunk.k[j * d + c]);
            }
            if !s_new.is_finite() {
                return false;
            }
            row[c] = s_new as f32;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg64(u64);
    impl Lcg64 {
        fn next_f32(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let bits = (self.0 >> 40) as u32;
            (bits as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
        }
    }

    #[test]
    fn test_deltanet_wy_c64_multi_seed_numerical_parity_le_1e4() {
        let d = 32usize;
        for &seq_len in &[32usize, 64, 128, 192] {
            for &seed in &[17u64, 991, 42_007] {
                let mut rng = Lcg64(seed ^ (seq_len as u64));
                let mut q = vec![0.0f32; seq_len * d];
                let mut k = vec![0.0f32; seq_len * d];
                let mut v = vec![0.0f32; seq_len * d];
                let mut decay_g = vec![0.0f32; seq_len];
                let mut beta = vec![0.0f32; seq_len];

                for t in 0..seq_len {
                    let mut q_sq = 0.0f32;
                    let mut k_sq = 0.0f32;
                    for c in 0..d {
                        let qv = rng.next_f32();
                        let kv = rng.next_f32();
                        q[t * d + c] = qv;
                        k[t * d + c] = kv;
                        v[t * d + c] = rng.next_f32() * 0.5;
                        q_sq += qv * qv;
                        k_sq += kv * kv;
                    }
                    let q_inv = 1.0 / (q_sq.sqrt() * (d as f32).sqrt());
                    let k_inv = 1.0 / k_sq.sqrt();
                    for c in 0..d {
                        q[t * d + c] *= q_inv;
                        k[t * d + c] *= k_inv;
                    }
                    decay_g[t] = 0.85 + 0.14 * ((rng.next_f32() + 1.0) * 0.5);
                    beta[t] = 0.1 + 0.8 * ((rng.next_f32() + 1.0) * 0.5);
                }

                let init_state: Vec<f32> = (0..d * d).map(|_| rng.next_f32() * 0.1).collect();
                let mut s_wy = init_state.clone();
                let mut s_seq = init_state;
                let mut o_wy = vec![0.0f32; seq_len * d];
                let mut o_seq = vec![0.0f32; seq_len * d];
                let inp = DeltaNetPrefillInputs {
                    q: &q,
                    k: &k,
                    v: &v,
                    decay_g: &decay_g,
                    beta: &beta,
                    seq_len,
                    head_dim: d,
                };

                let rep = deltanet_wy_prefill_f32(inp, &mut s_wy, &mut o_wy).expect("WY prefill");
                assert_eq!(rep.mode, DeltaNetWyDispatchMode::ChunkwiseWy64);
                assert_eq!(rep.chunks_processed, seq_len.div_ceil(DELTANET_WY_CHUNK_SIZE));

                deltanet_sequential_reference_f32(inp, &mut s_seq, &mut o_seq).expect("seq");

                let max_o_err = o_wy
                    .iter()
                    .zip(o_seq.iter())
                    .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
                let max_s_err = s_wy
                    .iter()
                    .zip(s_seq.iter())
                    .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
                assert!(max_o_err <= 1e-4, "L={seq_len} seed={seed} out err {max_o_err}");
                assert!(max_s_err <= 1e-4, "L={seq_len} seed={seed} state err {max_s_err}");
            }
        }
    }

    #[test]
    fn test_deltanet_wy_safe_baseline_fallback_modes() {
        let d = 16usize;
        let q = vec![0.1f32; 16 * d];
        let k = vec![0.1f32; 16 * d];
        let v = vec![0.2f32; 16 * d];
        let g = vec![0.95f32; 16];
        let b = vec![0.5f32; 16];
        let mut s = vec![0.0f32; d * d];
        let mut o = vec![0.0f32; 16 * d];
        let rep = deltanet_wy_prefill_f32(
            DeltaNetPrefillInputs {
                q: &q,
                k: &k,
                v: &v,
                decay_g: &g,
                beta: &b,
                seq_len: 16,
                head_dim: d,
            },
            &mut s,
            &mut o,
        )
        .unwrap();
        assert_eq!(
            rep.mode,
            DeltaNetWyDispatchMode::SafeBaselineFallback(WyFallbackReason::ShortSequenceBelow32)
        );

        let q32 = vec![0.1f32; 32 * d];
        let k32 = vec![0.1f32; 32 * d];
        let v32 = vec![0.2f32; 32 * d];
        let mut g32 = vec![0.95f32; 32];
        g32[10] = 0.0;
        let b32 = vec![0.5f32; 32];
        let mut s32 = vec![0.0f32; d * d];
        let mut o32 = vec![0.0f32; 32 * d];
        let rep2 = deltanet_wy_prefill_f32(
            DeltaNetPrefillInputs {
                q: &q32,
                k: &k32,
                v: &v32,
                decay_g: &g32,
                beta: &b32,
                seq_len: 32,
                head_dim: d,
            },
            &mut s32,
            &mut o32,
        )
        .unwrap();
        assert_eq!(
            rep2.mode,
            DeltaNetWyDispatchMode::SafeBaselineFallback(WyFallbackReason::NonFiniteInputOrDecay)
        );
    }
}
