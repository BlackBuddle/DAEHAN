#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Exact `T > 0` `1L MTP` Leviathan-Chen speculative rejection sampling helpers and compact
//! `16 B` GPU sampler stats adapter (`0` unsafe, `0` external crates, air-gapped local compute).
//!
//! Designed to consume `w1a-ptx`'s `GpuSamplerStats16` (`16 B`: `sampled_id`, `top1_prob`,
//! `entropy`, `sampled_prob`) cleanly after Wave 2 merge without copying `1 MiB` `FullLogits`
//! DtoH or running a host `248K` masking/entropy loop on `T > 0` `M = 1` decode steps.

use daehan_core::{
    argmax_probs_f64, leviathan_chen_residual_distribution, sample_categorical_f64,
    speculative_accept_prob, xorshift64_unit_f64, SpeculativeStepOutcome,
};
use daehan_cortex_gpu::{GpuParallelSampler, GpuSamplerParams, HotCortexPort, HotGpuModelRuntime};

/// Exact byte length of [`CompactGpuSamplerStats16`] (`4 x 4 B = 16 B`).
pub const COMPACT_GPU_SAMPLER_STATS_BYTES: usize = 16;

/// Compact `16 B` GPU sampler output layout matching `w1a-ptx`'s `GpuSamplerStats16` 1:1.
///
/// Replaces `1 MiB` `FullLogits` DtoH + host masking/entropy loops on `T > 0` `M = 1` steps.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CompactGpuSamplerStats16 {
    pub sampled_id: u32,
    pub top1_prob: f32,
    pub entropy: f32,
    pub sampled_prob: f32,
}

impl CompactGpuSamplerStats16 {
    /// Serialize into canonical 16-byte little-endian layout.
    #[must_use]
    pub fn to_le_bytes_16(self) -> [u8; COMPACT_GPU_SAMPLER_STATS_BYTES] {
        let mut out = [0u8; COMPACT_GPU_SAMPLER_STATS_BYTES];
        out[0..4].copy_from_slice(&self.sampled_id.to_le_bytes());
        out[4..8].copy_from_slice(&self.top1_prob.to_le_bytes());
        out[8..12].copy_from_slice(&self.entropy.to_le_bytes());
        out[12..16].copy_from_slice(&self.sampled_prob.to_le_bytes());
        out
    }

    /// Deserialize from canonical 16-byte little-endian layout.
    #[must_use]
    pub fn from_le_bytes_16(bytes: &[u8; COMPACT_GPU_SAMPLER_STATS_BYTES]) -> Self {
        Self {
            sampled_id: u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            top1_prob: f32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            entropy: f32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
            sampled_prob: f32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
        }
    }

    /// Fail-closed validation: token ID within `vocab_size` and all probabilities/entropy finite
    /// and in `[0.0, 1.0]`.
    #[must_use]
    pub fn is_valid(self, vocab_size: usize, valid_vocab_mask: &[bool]) -> bool {
        let id = self.sampled_id as usize;
        if id >= vocab_size || !valid_vocab_mask.get(id).copied().unwrap_or(false) {
            return false;
        }
        self.top1_prob.is_finite()
            && self.entropy.is_finite()
            && self.sampled_prob.is_finite()
            && (0.0..=1.0).contains(&self.top1_prob)
            && (0.0..=1.0).contains(&self.entropy)
            && (0.0..=1.0).contains(&self.sampled_prob)
    }
}

/// Typed adapter port allowing `HeterogeneousInferenceEngine` to consume compact `16 B` GPU
/// sampler stats (such as `w1a-ptx`'s `GpuSamplerStats16`) on `T > 0` `M = 1` steps while
/// skipping the `1 MiB` `FullLogits` DtoH copy and host masking/entropy scan.
pub trait CompactGpuSamplerProvider: Send + Sync {
    /// Execute final `lm_head` + GPU parallel sampling on device and return compact `16 B` stats
    /// (`Ok(None)` requests transparent fallback to the host `FullLogits` path).
    fn sample_compact_stats16(
        &mut self,
        gpu: &mut HotGpuModelRuntime,
        cortex: &mut dyn HotCortexPort,
        sampler: Option<&mut GpuParallelSampler>,
        params: &GpuSamplerParams,
        vocab_size: usize,
    ) -> Result<Option<CompactGpuSamplerStats16>, String>;
}

/// Draft proposal distribution emitted by `Qwen4` `1L MTP` (or `SAM`/`PromptLookup`) for one
/// speculative position in `T > 0` exact Leviathan-Chen rejection sampling.
#[derive(Debug, Clone, PartialEq)]
pub enum MtpDraftDist {
    /// Deterministic point-mass proposal `q = delta_{token_id}` (e.g. `1L MTP` shortlist argmax
    /// or `SAM` / `PromptLookup` continuation): exact `accept = p_target(token_id)` and exact
    /// residual `res(x) = p_target(x) / (1 - p_target(token_id))` for `x != token_id`.
    PointMass { token_id: u32 },
    /// Sparse `16K`-shortlist stochastic proposal `q(x)` supported on `shortlist_ids` (0 elsewhere).
    SparseShortlist {
        token_id: u32,
        shortlist_ids: Vec<u32>,
        shortlist_probs: Vec<f64>,
    },
    /// Full-vocabulary stochastic proposal `q(x)`.
    Dense { token_id: u32, probs: Vec<f64> },
}

impl MtpDraftDist {
    /// Proposed draft token ID.
    #[inline]
    #[must_use]
    pub const fn token_id(&self) -> u32 {
        match self {
            Self::PointMass { token_id }
            | Self::SparseShortlist { token_id, .. }
            | Self::Dense { token_id, .. } => *token_id,
        }
    }

    /// Evaluate `q(token_id)` fail-closed (returns `0.0` if missing or non-finite).
    #[must_use]
    pub fn draft_prob_at(&self, token_id: u32) -> f64 {
        match self {
            Self::PointMass { token_id: d } => {
                if *d == token_id {
                    1.0
                } else {
                    0.0
                }
            }
            Self::SparseShortlist {
                shortlist_ids,
                shortlist_probs,
                ..
            } => {
                let mut sum = 0.0f64;
                for (&id, &p) in shortlist_ids.iter().zip(shortlist_probs.iter()) {
                    if id == token_id && p.is_finite() && p > 0.0 {
                        sum += p;
                    }
                }
                sum.clamp(0.0, 1.0)
            }
            Self::Dense { probs, .. } => probs
                .get(token_id as usize)
                .copied()
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(0.0),
        }
    }
}

/// Exact `T >= 0` Leviathan-Chen batched verification for `Qwen4` `1L MTP` draft chains
/// (`M = K + 1`, `K = drafts.len()`):
/// - Accepts draft `d_j` with exact probability `min(1, p_target(d_j) / q_draft(d_j))`.
/// - On first rejection at position `j`, resamples from exact normalized residual
///   `(p_target - q_draft)_+ / Z`, preserving the exact target distribution `p_target` (`0` TVD).
/// - If all `K` drafts are accepted, draws the bonus token from `p_target[K]`.
pub fn verify_mtp_t_gt_0_exact(
    drafts: &[MtpDraftDist],
    target_probs_per_pos: &[&[f64]],
    temperature: f32,
    rng_state: &mut u64,
) -> Result<SpeculativeStepOutcome, &'static str> {
    let k = drafts.len();
    if target_probs_per_pos.len() != k + 1 {
        return Err("target_probs_per_pos length must equal drafts.len() + 1");
    }
    let vocab = target_probs_per_pos[0].len();
    if vocab == 0 {
        return Err("empty target probability vector");
    }
    for p in target_probs_per_pos {
        if p.len() != vocab {
            return Err("inconsistent target vocab length across batch");
        }
    }

    let mut emitted = Vec::with_capacity(k + 1);
    let greedy = !temperature.is_finite() || temperature <= 1e-6;
    if greedy {
        for j in 0..k {
            let target_tok = argmax_probs_f64(target_probs_per_pos[j]) as u32;
            emitted.push(target_tok);
            if drafts[j].token_id() != target_tok {
                return Ok(SpeculativeStepOutcome {
                    accepted_drafts: j,
                    accepted_tau: j + 1,
                    emitted_tokens: emitted,
                    bonus_from_residual: true,
                });
            }
        }
        emitted.push(argmax_probs_f64(target_probs_per_pos[k]) as u32);
        return Ok(SpeculativeStepOutcome {
            accepted_drafts: k,
            accepted_tau: k + 1,
            emitted_tokens: emitted,
            bonus_from_residual: false,
        });
    }

    let mut sparse_q_buf: Vec<f64> = Vec::new();
    let mut res_buf: Vec<f64> = Vec::new();

    for j in 0..k {
        let p_j = target_probs_per_pos[j];
        let d_tok = drafts[j].token_id();
        let p_t = p_j
            .get(d_tok as usize)
            .copied()
            .filter(|v| v.is_finite())
            .map_or(0.0, |v| v.clamp(0.0, 1.0));
        let p_d = drafts[j].draft_prob_at(d_tok);
        let acc_prob = speculative_accept_prob(p_t, p_d);

        if xorshift64_unit_f64(rng_state) < acc_prob {
            emitted.push(d_tok);
            continue;
        }

        let resampled = match &drafts[j] {
            MtpDraftDist::PointMass { token_id } => {
                if res_buf.len() != vocab {
                    res_buf.resize(vocab, 0.0);
                }
                let d_idx = *token_id as usize;
                let mut z = 0.0f64;
                for (idx, (&pt, dst)) in p_j.iter().zip(res_buf.iter_mut()).enumerate() {
                    let v = if idx == d_idx || !pt.is_finite() {
                        0.0
                    } else {
                        pt.max(0.0)
                    };
                    *dst = v;
                    z += v;
                }
                if z > 1e-15 && z.is_finite() {
                    let inv_z = 1.0 / z;
                    for dst in &mut res_buf {
                        *dst *= inv_z;
                    }
                    sample_categorical_f64(&res_buf, xorshift64_unit_f64(rng_state))
                } else if d_idx < vocab {
                    *token_id
                } else {
                    0
                }
            }
            MtpDraftDist::SparseShortlist {
                shortlist_ids,
                shortlist_probs,
                ..
            } => {
                if sparse_q_buf.len() != vocab {
                    sparse_q_buf.resize(vocab, 0.0);
                } else {
                    sparse_q_buf.fill(0.0);
                }
                for (&id, &qp) in shortlist_ids.iter().zip(shortlist_probs.iter()) {
                    let idx = id as usize;
                    if idx < vocab && qp.is_finite() && qp > 0.0 {
                        sparse_q_buf[idx] += qp;
                    }
                }
                let res = leviathan_chen_residual_distribution(p_j, &sparse_q_buf);
                sample_categorical_f64(&res, xorshift64_unit_f64(rng_state))
            }
            MtpDraftDist::Dense { probs, .. } => {
                if probs.len() != vocab {
                    return Err("dense draft probability vector length mismatch");
                }
                let res = leviathan_chen_residual_distribution(p_j, probs);
                sample_categorical_f64(&res, xorshift64_unit_f64(rng_state))
            }
        };

        emitted.push(resampled);
        return Ok(SpeculativeStepOutcome {
            accepted_drafts: j,
            accepted_tau: j + 1,
            emitted_tokens: emitted,
            bonus_from_residual: true,
        });
    }

    emitted.push(sample_categorical_f64(
        target_probs_per_pos[k],
        xorshift64_unit_f64(rng_state),
    ));
    Ok(SpeculativeStepOutcome {
        accepted_drafts: k,
        accepted_tau: k + 1,
        emitted_tokens: emitted,
        bonus_from_residual: false,
    })
}

/// Built-in production [`CompactGpuSamplerProvider`] wrapping `daehan-cortex-gpu`'s
/// `enqueue_final_lm_head_logits_on_device` + `mask_invalid_device_logits` +
/// `GpuParallelSampler::sample_with_stats_from_device_logits` (`16 B` DtoH, `0` `FullLogits` copy).
#[derive(Debug, Default, Clone, Copy)]
pub struct BuiltinDeviceGpuSamplerStats16Provider;

impl CompactGpuSamplerProvider for BuiltinDeviceGpuSamplerStats16Provider {
    fn sample_compact_stats16(
        &mut self,
        gpu: &mut HotGpuModelRuntime,
        cortex: &mut dyn HotCortexPort,
        sampler: Option<&mut GpuParallelSampler>,
        params: &GpuSamplerParams,
        _vocab_size: usize,
    ) -> Result<Option<CompactGpuSamplerStats16>, String> {
        let Some(sampler) = sampler else {
            return Ok(None);
        };
        gpu.enqueue_final_lm_head_logits_on_device(cortex)
            .map_err(|e| format!("enqueue_final_lm_head_logits_on_device failed: {e}"))?;
        gpu.mask_invalid_device_logits(cortex)
            .map_err(|e| format!("mask_invalid_device_logits failed: {e}"))?;
        let (l_buf, l_off) = gpu.device_logits_buffer();
        let st = sampler
            .sample_with_stats_from_device_logits(cortex, l_buf, l_off, params, 0)
            .map_err(|e| format!("sample_with_stats_from_device_logits failed: {e}"))?;
        Ok(Some(CompactGpuSamplerStats16 {
            sampled_id: st.sampled_id,
            top1_prob: st.top1_prob,
            entropy: st.entropy,
            sampled_prob: st.sampled_prob,
        }))
    }
}

/// Convenience helper checking whether `T > 0` `M = 1` decode can bypass the `1 MiB` `FullLogits`
/// DtoH transfer and host masking/entropy loop.
#[inline]
#[must_use]
pub const fn can_use_compact_gpu_sampler_path(
    has_compact_provider: bool,
    has_cpu_only_lora: bool,
) -> bool {
    has_compact_provider && !has_cpu_only_lora
}

#[cfg(test)]
mod tests {
    use super::*;
    use daehan_core::softmax_probs_f64;

    #[test]
    fn compact_stats16_wire_roundtrip_and_fail_closed_validation() {
        assert_eq!(
            core::mem::size_of::<CompactGpuSamplerStats16>(),
            COMPACT_GPU_SAMPLER_STATS_BYTES
        );
        let st = CompactGpuSamplerStats16 {
            sampled_id: 42,
            top1_prob: 0.72,
            entropy: 0.25,
            sampled_prob: 0.68,
        };
        let bytes = st.to_le_bytes_16();
        let dec = CompactGpuSamplerStats16::from_le_bytes_16(&bytes);
        assert_eq!(dec, st);

        let mask = vec![true; 64];
        assert!(dec.is_valid(64, &mask));
        assert!(!CompactGpuSamplerStats16 {
            sampled_id: 64,
            ..st
        }
        .is_valid(64, &mask));
        assert!(!CompactGpuSamplerStats16 {
            entropy: f32::NAN,
            ..st
        }
        .is_valid(64, &mask));
    }

    #[test]
    fn verify_mtp_t_gt_0_exact_sparse_and_pointmass_match_target_distribution() {
        let p_target = softmax_probs_f64(&[2.4, 1.8, 1.1, 0.5, -0.1, -0.8, -1.5, -2.0], 0.8);
        let shortlist_ids = vec![0u32, 1, 2, 3];
        let shortlist_probs = vec![0.45, 0.30, 0.15, 0.10];

        let mut counts_sparse = [0usize; 8];
        let mut counts_pm = [0usize; 8];
        let mut rng_s = 0xCAFE_BABE_1234_5678u64;
        let mut rng_p = 0x8765_4321_DEAD_BEEFu64;
        let trials = 60_000usize;

        for _ in 0..trials {
            let u = xorshift64_unit_f64(&mut rng_s);
            let idx = sample_categorical_f64(&shortlist_probs, u) as usize;
            let d = MtpDraftDist::SparseShortlist {
                token_id: shortlist_ids[idx],
                shortlist_ids: shortlist_ids.clone(),
                shortlist_probs: shortlist_probs.clone(),
            };
            let out =
                verify_mtp_t_gt_0_exact(&[d], &[&p_target, &p_target], 0.8, &mut rng_s).unwrap();
            counts_sparse[out.emitted_tokens[0] as usize] += 1;

            let d_pm = MtpDraftDist::PointMass { token_id: 1 };
            let out_pm =
                verify_mtp_t_gt_0_exact(&[d_pm], &[&p_target, &p_target], 0.8, &mut rng_p)
                    .unwrap();
            counts_pm[out_pm.emitted_tokens[0] as usize] += 1;
        }

        let tvd_sparse: f64 = (0..8)
            .map(|i| ((counts_sparse[i] as f64) / (trials as f64) - p_target[i]).abs())
            .sum::<f64>()
            * 0.5;
        let tvd_pm: f64 = (0..8)
            .map(|i| ((counts_pm[i] as f64) / (trials as f64) - p_target[i]).abs())
            .sum::<f64>()
            * 0.5;
        assert!(tvd_sparse < 0.012, "sparse 1L MTP TVD={tvd_sparse}");
        assert!(tvd_pm < 0.012, "point-mass 1L MTP TVD={tvd_pm}");

        // Chi-squared goodness-of-fit (7 dof, critical value at p=0.001 is 24.32)
        let chi2_sparse: f64 = (0..8)
            .map(|i| {
                let exp = p_target[i] * (trials as f64);
                let diff = (counts_sparse[i] as f64) - exp;
                (diff * diff) / exp.max(1e-9)
            })
            .sum();
        assert!(chi2_sparse < 24.32, "chi2_sparse={chi2_sparse}");
    }
}
