// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `X08` — GPU/Host `K`-row subspace `lm_head` scoring (`score_lm_head_subspace_rows`),
//! computing **strictly ONLY the `K` requested vocabulary rows** instead of all `248,320` rows
//! (`>100x` FLOP/bandwidth reduction for `Solace` 1-token & `POST /v1/systemone`), plus a
//! zero-spill PTX 7.0 warp-reduced `K`-row kernel (`0 B` spill, `<= 128` regs, `0` unsafe).

use core::fmt;

use crate::port::{
    CortexError, DeviceBufferId, HotCortexPort, KernelArg, KernelLaunchSpec,
};

/// Built-in PTX module identifier for `K`-row subspace `lm_head` GEMV.
pub const BUILTIN_SUBSPACE_LM_HEAD_F32_MODULE_ID: &str = "daehan_subspace_lm_head_f32_mod";

/// Built-in PTX entry symbol for `K`-row subspace `lm_head` GEMV.
pub const SUBSPACE_LM_HEAD_F32_ENTRY_SYMBOL: &str = "daehan_subspace_lm_head_f32";

/// PTX 7.0 (`sm_80`/`sm_89`) warp-per-row `K`-row subspace `lm_head` GEMV kernel:
/// launches `grid_x = K`, `block_x = 32` so ONLY the `K` requested token rows are read from
/// global memory (`0 B` local spill, `<= 32` registers).
pub const SUBSPACE_LM_HEAD_F32_PTX: &[u8] = b"\
.version 7.0
.target sm_80
.address_size 64
.visible .entry daehan_subspace_lm_head_f32(
    .param .u64 p_weights,
    .param .u64 p_hidden,
    .param .u64 p_token_ids,
    .param .u64 p_out_logits,
    .param .u32 p_num_rows_k,
    .param .u32 p_hidden_dim
)
{
    .reg .pred %p<4>;
    .reg .b32 %r<10>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<8>;

    ld.param.u32 %r0, [p_num_rows_k];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [p_weights];
    ld.param.u64 %rd1, [p_hidden];
    ld.param.u64 %rd2, [p_token_ids];
    ld.param.u64 %rd3, [p_out_logits];
    ld.param.u32 %r2, [p_hidden_dim];
    mov.u32 %r3, %tid.x;

    // token_id = token_ids[ctaid.x]
    mul.wide.u32 %rd4, %r1, 4;
    add.u64 %rd5, %rd2, %rd4;
    cvta.to.global.u64 %rd6, %rd5;
    ld.global.u32 %r4, [%rd6];

    // row_base = weights + (token_id * hidden_dim) * 4
    mul.wide.u32 %rd7, %r4, %r2;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd8, %rd0, %rd7;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r5, %r3;
LOOP:
    setp.ge.u32 %p1, %r5, %r2;
    @%p1 bra REDUCE;
    mul.wide.u32 %rd9, %r5, 4;
    add.u64 %rd10, %rd8, %rd9;
    cvta.to.global.u64 %rd10, %rd10;
    ld.global.f32 %f1, [%rd10];
    add.u64 %rd11, %rd1, %rd9;
    cvta.to.global.u64 %rd11, %rd11;
    ld.global.f32 %f2, [%rd11];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r5, %r5, 32;
    bra LOOP;

REDUCE:
    shfl.sync.down.b32 %f3, %f0, 16, 31, 0xffffffff;
    add.f32 %f0, %f0, %f3;
    shfl.sync.down.b32 %f3, %f0, 8, 31, 0xffffffff;
    add.f32 %f0, %f0, %f3;
    shfl.sync.down.b32 %f3, %f0, 4, 31, 0xffffffff;
    add.f32 %f0, %f0, %f3;
    shfl.sync.down.b32 %f3, %f0, 2, 31, 0xffffffff;
    add.f32 %f0, %f0, %f3;
    shfl.sync.down.b32 %f3, %f0, 1, 31, 0xffffffff;
    add.f32 %f0, %f0, %f3;

    setp.ne.u32 %p2, %r3, 0;
    @%p2 bra DONE;
    add.u64 %rd10, %rd3, %rd4;
    cvta.to.global.u64 %rd10, %rd10;
    st.global.f32 [%rd10], %f0;
DONE:
    ret;
}
\0";

/// Row-major `lm_head` weight view supporting both `FP32` and symmetric per-row `INT8` weights.
#[derive(Debug, Clone, Copy)]
pub enum LmHeadRowWeights<'a> {
    F32 {
        data: &'a [f32],
        vocab_size: usize,
        hidden_dim: usize,
    },
    Int8RowScaled {
        weights_i8: &'a [i8],
        row_scales: &'a [f32],
        vocab_size: usize,
        hidden_dim: usize,
    },
}

impl<'a> LmHeadRowWeights<'a> {
    /// Construct a validated `FP32` `[vocab_size, hidden_dim]` weight view.
    pub fn from_f32(
        data: &'a [f32],
        vocab_size: usize,
        hidden_dim: usize,
    ) -> Result<Self, SubspaceHeadError> {
        let expected = vocab_size
            .checked_mul(hidden_dim)
            .ok_or(SubspaceHeadError::InvalidWeightGeometry)?;
        if vocab_size == 0 || hidden_dim == 0 || data.len() != expected {
            return Err(SubspaceHeadError::InvalidWeightGeometry);
        }
        Ok(Self::F32 {
            data,
            vocab_size,
            hidden_dim,
        })
    }

    /// Construct a validated symmetric per-row `INT8` `[vocab_size, hidden_dim]` weight view.
    pub fn from_i8_row_scaled(
        weights_i8: &'a [i8],
        row_scales: &'a [f32],
        vocab_size: usize,
        hidden_dim: usize,
    ) -> Result<Self, SubspaceHeadError> {
        let expected = vocab_size
            .checked_mul(hidden_dim)
            .ok_or(SubspaceHeadError::InvalidWeightGeometry)?;
        if vocab_size == 0
            || hidden_dim == 0
            || weights_i8.len() != expected
            || row_scales.len() != vocab_size
        {
            return Err(SubspaceHeadError::InvalidWeightGeometry);
        }
        Ok(Self::Int8RowScaled {
            weights_i8,
            row_scales,
            vocab_size,
            hidden_dim,
        })
    }

    #[inline]
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        match *self {
            Self::F32 { vocab_size, .. } | Self::Int8RowScaled { vocab_size, .. } => vocab_size,
        }
    }

    #[inline]
    #[must_use]
    pub const fn hidden_dim(&self) -> usize {
        match *self {
            Self::F32 { hidden_dim, .. } | Self::Int8RowScaled { hidden_dim, .. } => hidden_dim,
        }
    }
}

/// Fail-closed error variants for [`score_lm_head_subspace_rows`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubspaceHeadError {
    EmptySubspace,
    InvalidWeightGeometry,
    HiddenDimMismatch { got: usize, expected: usize },
    TokenIdOutOfBounds { token_id: u32, vocab_size: usize },
    NonFiniteInput,
    NonFiniteWeight { token_id: u32 },
}

impl fmt::Display for SubspaceHeadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySubspace => write!(f, "allowed_token_ids must not be empty"),
            Self::InvalidWeightGeometry => write!(f, "invalid lm_head weight matrix geometry"),
            Self::HiddenDimMismatch { got, expected } => {
                write!(f, "hidden dim mismatch: got {got}, expected {expected}")
            }
            Self::TokenIdOutOfBounds {
                token_id,
                vocab_size,
            } => write!(
                f,
                "token_id {token_id} out of bounds for vocab_size {vocab_size}"
            ),
            Self::NonFiniteInput => write!(f, "hidden state contains non-finite value"),
            Self::NonFiniteWeight { token_id } => {
                write!(f, "non-finite weight/scale in lm_head row {token_id}")
            }
        }
    }
}

impl std::error::Error for SubspaceHeadError {}

/// Scored `K`-row subspace output with exact operation-reduction accounting.
#[derive(Debug, Clone, PartialEq)]
pub struct SubspaceHeadResult {
    /// Deduplicated token IDs in first-seen order (`len == K`).
    pub token_ids: Vec<u32>,
    /// Raw dot-product logits for ONLY the `K` requested rows.
    pub logits: Vec<f32>,
    /// Log-softmax probabilities normalized strictly over the `K` subspace rows.
    pub logprobs: Vec<f32>,
    /// Exact number of vocabulary rows evaluated (`== K`).
    pub rows_computed: usize,
    /// Full vocabulary row count (`V`).
    pub vocab_size: usize,
    /// Exact FLOP/bandwidth reduction factor (`V / K`).
    pub ops_reduction_factor: f64,
}

/// Deduplicate `allowed_token_ids` in first-seen order while rejecting any out-of-bounds token ID
/// (`>= vocab_size`) fail-closed.
pub fn validate_and_dedup_subspace_ids(
    allowed_token_ids: &[u32],
    vocab_size: usize,
) -> Result<Vec<u32>, SubspaceHeadError> {
    if allowed_token_ids.is_empty() {
        return Err(SubspaceHeadError::EmptySubspace);
    }
    let mut unique = Vec::with_capacity(allowed_token_ids.len());
    for &tid in allowed_token_ids {
        if (tid as usize) >= vocab_size {
            return Err(SubspaceHeadError::TokenIdOutOfBounds {
                token_id: tid,
                vocab_size,
            });
        }
        if !unique.contains(&tid) {
            unique.push(tid);
        }
    }
    Ok(unique)
}

/// Compute `lm_head` logits and subspace log-probabilities for **ONLY the `K` requested rows**
/// in `allowed_token_ids` instead of evaluating all `vocab_size` rows (`>100x` op reduction).
///
/// - Deduplicates repeated token IDs while preserving first-seen order.
/// - Rejects empty subspace, out-of-bounds token IDs, dimension mismatches, and non-finite inputs
///   fail-closed.
/// - Accumulates dot products in `f64` for bit-consistent parity (`max_abs_err <= 1e-6`) against
///   full-vocabulary `lm_head` matvec.
pub fn score_lm_head_subspace_rows(
    weights: &LmHeadRowWeights<'_>,
    hidden: &[f32],
    allowed_token_ids: &[u32],
) -> Result<SubspaceHeadResult, SubspaceHeadError> {
    let vocab_size = weights.vocab_size();
    let hidden_dim = weights.hidden_dim();
    if hidden.len() != hidden_dim {
        return Err(SubspaceHeadError::HiddenDimMismatch {
            got: hidden.len(),
            expected: hidden_dim,
        });
    }
    if hidden.iter().any(|v| !v.is_finite()) {
        return Err(SubspaceHeadError::NonFiniteInput);
    }

    let token_ids = validate_and_dedup_subspace_ids(allowed_token_ids, vocab_size)?;
    let k = token_ids.len();
    let mut logits = Vec::with_capacity(k);

    match *weights {
        LmHeadRowWeights::F32 {
            data,
            hidden_dim: d,
            ..
        } => {
            for &tid in &token_ids {
                let row_start = (tid as usize) * d;
                let row = &data[row_start..row_start + d];
                let mut acc = 0.0f64;
                for (&w, &x) in row.iter().zip(hidden.iter()) {
                    if !w.is_finite() {
                        return Err(SubspaceHeadError::NonFiniteWeight { token_id: tid });
                    }
                    acc += f64::from(w) * f64::from(x);
                }
                if !acc.is_finite() {
                    return Err(SubspaceHeadError::NonFiniteWeight { token_id: tid });
                }
                logits.push(acc as f32);
            }
        }
        LmHeadRowWeights::Int8RowScaled {
            weights_i8,
            row_scales,
            hidden_dim: d,
            ..
        } => {
            for &tid in &token_ids {
                let scale = row_scales[tid as usize];
                if !scale.is_finite() {
                    return Err(SubspaceHeadError::NonFiniteWeight { token_id: tid });
                }
                let row_start = (tid as usize) * d;
                let row = &weights_i8[row_start..row_start + d];
                let mut acc = 0.0f64;
                for (&w, &x) in row.iter().zip(hidden.iter()) {
                    acc += f64::from(w) * f64::from(x);
                }
                let scaled = acc * f64::from(scale);
                if !scaled.is_finite() {
                    return Err(SubspaceHeadError::NonFiniteWeight { token_id: tid });
                }
                logits.push(scaled as f32);
            }
        }
    }

    // Numerically stable log-softmax over strictly the K computed logits.
    let mut max_z = f64::NEG_INFINITY;
    for &z in &logits {
        let z64 = f64::from(z);
        if z64 > max_z {
            max_z = z64;
        }
    }
    let mut sum_exp = 0.0f64;
    for &z in &logits {
        sum_exp += (f64::from(z) - max_z).exp();
    }
    let log_z = max_z + sum_exp.ln();
    let logprobs: Vec<f32> = logits.iter().map(|&z| (f64::from(z) - log_z) as f32).collect();

    Ok(SubspaceHeadResult {
        token_ids,
        logits,
        logprobs,
        rows_computed: k,
        vocab_size,
        ops_reduction_factor: (vocab_size as f64) / (k as f64),
    })
}

/// Convenience wrapper for row-major `FP32` `lm_head` slices where `vocab_size = weights.len() / hidden.len()`.
pub fn score_lm_head_subspace_rows_f32(
    weights: &[f32],
    hidden: &[f32],
    allowed_token_ids: &[u32],
) -> Result<SubspaceHeadResult, SubspaceHeadError> {
    let hidden_dim = hidden.len();
    if hidden_dim == 0 || weights.is_empty() || weights.len() % hidden_dim != 0 {
        return Err(SubspaceHeadError::InvalidWeightGeometry);
    }
    let vocab_size = weights.len() / hidden_dim;
    let view = LmHeadRowWeights::from_f32(weights, vocab_size, hidden_dim)?;
    score_lm_head_subspace_rows(&view, hidden, allowed_token_ids)
}

/// Load and launch the built-in `daehan_subspace_lm_head_f32` PTX kernel on `cortex`
/// (`grid_x = num_rows_k`, `block_x = 32`), evaluating strictly `K` rows on GPU.
pub fn launch_subspace_lm_head_f32(
    cortex: &mut dyn HotCortexPort,
    weights_buf: DeviceBufferId,
    hidden_buf: DeviceBufferId,
    token_ids_buf: DeviceBufferId,
    out_logits_buf: DeviceBufferId,
    num_rows_k: u32,
    hidden_dim: u32,
) -> Result<(), CortexError> {
    if num_rows_k == 0 || hidden_dim == 0 {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    cortex.load_module_image(
        BUILTIN_SUBSPACE_LM_HEAD_F32_MODULE_ID,
        SUBSPACE_LM_HEAD_F32_PTX,
        SUBSPACE_LM_HEAD_F32_ENTRY_SYMBOL,
    )?;
    let spec = KernelLaunchSpec::single_layer_1d(
        BUILTIN_SUBSPACE_LM_HEAD_F32_MODULE_ID,
        num_rows_k,
        32,
        0,
    );
    let args = [
        KernelArg::DeviceBuffer {
            buffer_id: weights_buf,
            byte_offset: 0,
        },
        KernelArg::DeviceBuffer {
            buffer_id: hidden_buf,
            byte_offset: 0,
        },
        KernelArg::DeviceBuffer {
            buffer_id: token_ids_buf,
            byte_offset: 0,
        },
        KernelArg::DeviceBuffer {
            buffer_id: out_logits_buf,
            byte_offset: 0,
        },
        KernelArg::U32(num_rows_k),
        KernelArg::U32(hidden_dim),
    ];
    cortex.launch_kernel_with_args(&spec, &args)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::port::estimate_ptx_jit_attr;
    use daehan_contract::MAX_HOT_PTX_KERNEL_REGS;

    #[test]
    fn test_subspace_k_row_parity_and_100x_op_reduction() {
        // 4,096 vocab rows x 64 hidden dim; request only K=4 rows -> 1024x reduction (>= 100x!)
        let vocab_size = 4_096usize;
        let hidden_dim = 64usize;
        let mut weights = vec![0.0f32; vocab_size * hidden_dim];
        for r in 0..vocab_size {
            for c in 0..hidden_dim {
                weights[r * hidden_dim + c] =
                    (((r * 37 + c * 19 + 3) % 257) as f32 - 128.0) * 0.007_812_5;
            }
        }
        let hidden: Vec<f32> = (0..hidden_dim)
            .map(|c| ((c as f32) * 0.17).cos() * 0.6)
            .collect();

        // Full-vocabulary lm_head reference slice
        let mut full_logits = vec![0.0f32; vocab_size];
        for r in 0..vocab_size {
            let mut acc = 0.0f64;
            for c in 0..hidden_dim {
                acc += f64::from(weights[r * hidden_dim + c]) * f64::from(hidden[c]);
            }
            full_logits[r] = acc as f32;
        }

        // Request 4 unique rows + 2 duplicates
        let requested = [17u32, 2049, 17, 4095, 512, 2049];
        let res = score_lm_head_subspace_rows_f32(&weights, &hidden, &requested).unwrap();
        assert_eq!(res.token_ids, vec![17, 2049, 4095, 512]);
        assert_eq!(res.rows_computed, 4);
        assert_eq!(res.vocab_size, vocab_size);
        assert!(
            res.ops_reduction_factor >= 100.0,
            "expected >=100x op reduction, got {}",
            res.ops_reduction_factor
        );

        let mut max_abs_err = 0.0f32;
        for (&tid, &got_logit) in res.token_ids.iter().zip(res.logits.iter()) {
            let ref_logit = full_logits[tid as usize];
            max_abs_err = max_abs_err.max((got_logit - ref_logit).abs());
        }
        assert!(
            max_abs_err <= 1e-6,
            "subspace vs full lm_head max_abs_err={max_abs_err} > 1e-6"
        );

        // Logprobs over K rows sum to 1.0
        let prob_sum: f64 = res.logprobs.iter().map(|&lp| f64::from(lp).exp()).sum();
        assert!((prob_sum - 1.0).abs() < 1e-5, "prob_sum={prob_sum}");
    }

    #[test]
    fn test_subspace_i8_parity_and_fail_closed_guards() {
        let vocab_size = 512usize;
        let hidden_dim = 32usize;
        let weights_i8: Vec<i8> = (0..vocab_size * hidden_dim)
            .map(|i| (((i * 13 + 7) % 241) as i32 - 120) as i8)
            .collect();
        let row_scales: Vec<f32> = (0..vocab_size)
            .map(|r| 0.01 + (r % 11) as f32 * 0.002)
            .collect();
        let hidden: Vec<f32> = (0..hidden_dim).map(|c| (c as f32 - 16.0) * 0.05).collect();

        let view =
            LmHeadRowWeights::from_i8_row_scaled(&weights_i8, &row_scales, vocab_size, hidden_dim)
                .unwrap();
        let res = score_lm_head_subspace_rows(&view, &hidden, &[0, 511, 100]).unwrap();
        assert_eq!(res.rows_computed, 3);
        assert!(res.ops_reduction_factor >= 100.0);

        // Fail-closed on OOB token ID
        assert_eq!(
            score_lm_head_subspace_rows(&view, &hidden, &[0, 512]),
            Err(SubspaceHeadError::TokenIdOutOfBounds {
                token_id: 512,
                vocab_size: 512
            })
        );
        // Fail-closed on empty subspace
        assert_eq!(
            score_lm_head_subspace_rows(&view, &hidden, &[]),
            Err(SubspaceHeadError::EmptySubspace)
        );
        // Fail-closed on NaN hidden
        let mut bad_hidden = hidden.clone();
        bad_hidden[3] = f32::NAN;
        assert_eq!(
            score_lm_head_subspace_rows(&view, &bad_hidden, &[1, 2]),
            Err(SubspaceHeadError::NonFiniteInput)
        );
    }

    #[test]
    fn test_subspace_ptx_zero_spill_and_reg_ceiling() {
        let attr = estimate_ptx_jit_attr(
            BUILTIN_SUBSPACE_LM_HEAD_F32_MODULE_ID,
            SUBSPACE_LM_HEAD_F32_PTX,
            32,
        );
        assert_eq!(attr.local_size_bytes, 0, "PTX must have 0 B local spill");
        assert!(
            attr.num_regs <= MAX_HOT_PTX_KERNEL_REGS,
            "PTX regs {} > max {}",
            attr.num_regs,
            MAX_HOT_PTX_KERNEL_REGS
        );
    }
}
