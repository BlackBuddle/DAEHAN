// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pre-allocated zero-steady-state-allocation GPU parallel sampler (`GpuParallelSampler`,
//! `post_init_alloc_bytes == 0`) with PTX 7.0 (`sm_80+`, `0` `.local` spill, `<= 128` regs) kernel
//! and exact `SimHotCortex` parity (`0` `unsafe`).
//!
//! Supports `temperature`, `top_p`, `min_p`, `presence_penalty`, `frequency_penalty`,
//! `repetition_penalty`, deterministic `xorshift64*` sampling, and `T <= 1e-6` exact greedy
//! lowest-index argmax, downloading ONLY a compact `16 B` [`GpuSamplerStats16`] record
//! `(sampled_id, top1_prob, entropy, sampled_prob)` so `T > 0` decode never copies `1 MiB`
//! `FullLogits` DtoH.

pub use crate::hot_kernels::gpu_sampler_ptx::{
    BUILTIN_GPU_SAMPLE_TOKEN_F32_MODULE_ID, GPU_SAMPLE_TOKEN_F32_ENTRY_SYMBOL,
    GPU_SAMPLE_TOKEN_F32_PTX,
};
use crate::hot_kernels::gpu_sampler_ptx::{
    sampler_cta_count, BUILTIN_GPU_SAMPLE_P1_MAX_F32_MODULE_ID,
    BUILTIN_GPU_SAMPLE_P2_EXP_HIST_F32_MODULE_ID, BUILTIN_GPU_SAMPLE_P3_FINE_HIST_F32_MODULE_ID,
    BUILTIN_GPU_SAMPLE_P4_KEPT_F32_MODULE_ID, BUILTIN_GPU_SAMPLE_P5_PICK_F32_MODULE_ID,
    GPU_SAMPLER_STAGE_BYTES,
};
use crate::port::{CortexError, DeviceBufferId, HotCortexPort, KernelArg, KernelLaunchSpec};

/// Temperature ceiling at or below which sampling executes exact greedy lowest-index argmax.
pub const GPU_SAMPLER_GREEDY_TEMP_THRESHOLD: f32 = 1e-6;

/// Number of parallel binary-search iterations for exact nucleus `top_p` threshold resolution.
pub const GPU_SAMPLER_TOP_P_BISECT_ITERS: usize = 20;

/// Exact byte size of [`GpuSamplerStats16`] (`16 B`).
pub const GPU_SAMPLER_STATS16_BYTES: usize = 16;

/// Compact `16 B` GPU sampler output written directly into device scratch (`0` `1 MiB` `FullLogits`
/// DtoH copy on `T > 0` decode).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuSamplerStats16 {
    pub sampled_id: u32,
    pub top1_prob: f32,
    pub entropy: f32,
    pub sampled_prob: f32,
}

impl GpuSamplerStats16 {
    /// Serialize to `16` little-endian bytes matching GPU PTX global store layout.
    #[inline]
    #[must_use]
    pub fn to_le_bytes(self) -> [u8; GPU_SAMPLER_STATS16_BYTES] {
        let mut out = [0u8; GPU_SAMPLER_STATS16_BYTES];
        out[0..4].copy_from_slice(&self.sampled_id.to_le_bytes());
        out[4..8].copy_from_slice(&self.top1_prob.to_le_bytes());
        out[8..12].copy_from_slice(&self.entropy.to_le_bytes());
        out[12..16].copy_from_slice(&self.sampled_prob.to_le_bytes());
        out
    }

    /// Deserialize from `16` little-endian bytes downloaded from GPU sampler scratch.
    #[inline]
    #[must_use]
    pub fn from_le_bytes(raw: [u8; GPU_SAMPLER_STATS16_BYTES]) -> Self {
        Self {
            sampled_id: u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
            top1_prob: f32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
            entropy: f32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
            sampled_prob: f32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]),
        }
    }
}

/// Sampling parameters passed to [`GpuParallelSampler::sample_from_device_logits`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuSamplerParams {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
    /// When `true`, `sample_from_device_logits` / `sample_with_stats_from_device_logits`
    /// automatically records the sampled token ID into the GPU penalty history counter.
    pub auto_record_sampled: bool,
}

impl Default for GpuSamplerParams {
    fn default() -> Self {
        Self::greedy()
    }
}

impl GpuSamplerParams {
    /// Exact deterministic greedy decoding (`temperature = 0.0`, no penalties).
    #[must_use]
    pub const fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: 0x9E37_79B9_7F4A_7C15,
            auto_record_sampled: false,
        }
    }

    /// Construct stochastic sampling parameters with explicit `temperature`, `top_p`, `min_p`, and `seed`.
    #[must_use]
    pub const fn stochastic(temperature: f32, top_p: f32, min_p: f32, seed: u64) -> Self {
        Self {
            temperature,
            top_p,
            min_p,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            seed,
            auto_record_sampled: false,
        }
    }

    /// Attach presence, frequency, and repetition penalties.
    #[must_use]
    pub const fn with_penalties(
        mut self,
        presence_penalty: f32,
        frequency_penalty: f32,
        repetition_penalty: f32,
    ) -> Self {
        self.presence_penalty = presence_penalty;
        self.frequency_penalty = frequency_penalty;
        self.repetition_penalty = repetition_penalty;
        self
    }
}

/// Canonical `xorshift64*` state transition shared bit-for-bit between Rust and GPU PTX.
#[inline]
#[must_use]
pub const fn xorshift64star_step(seed: u64) -> u64 {
    let mut x = if seed == 0 {
        0x9E37_79B9_7F4A_7C15
    } else {
        seed
    };
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

/// Deterministic uniform `f32` in `[0.0, 1.0)` derived from the top 24 bits of `xorshift64*`.
#[inline]
#[must_use]
pub fn xorshift64star_uniform_f32(seed: u64) -> (u64, f32) {
    let next = xorshift64star_step(seed);
    let u = ((next >> 40) as u32 as f32) * (1.0f32 / 16_777_216.0f32);
    (next, u)
}

/// Apply repetition, frequency, and presence penalties to a single finite logit.
#[inline]
#[must_use]
pub fn apply_token_penalties_f32(logit: f32, count: u32, params: &GpuSamplerParams) -> f32 {
    if count == 0 || !logit.is_finite() {
        return logit;
    }
    let mut v = logit;
    let rep = params.repetition_penalty;
    if rep.is_finite() && rep > 0.0 && rep != 1.0 {
        if v > 0.0 {
            v /= rep;
        } else {
            v *= rep;
        }
    }
    let freq = if params.frequency_penalty.is_finite() { params.frequency_penalty } else { 0.0 };
    let pres = if params.presence_penalty.is_finite() { params.presence_penalty } else { 0.0 };
    v - freq * (count as f32) - pres
}

/// Pure-Rust deterministic reference matching [`GPU_SAMPLE_TOKEN_F32_PTX`] including exact
/// `16 B` [`GpuSamplerStats16`] `(sampled_id, top1_prob, entropy, sampled_prob)`.
///
/// Writes normalized softmax probabilities into `probs_scratch[0..logits.len()]` (`0` heap alloc).
pub fn gpu_sample_token_with_stats_reference_f32(
    logits: &[f32],
    token_counts: &[u32],
    probs_scratch: &mut [f32],
    params: &GpuSamplerParams,
) -> Result<GpuSamplerStats16, CortexError> {
    let vocab = logits.len();
    if vocab == 0 || token_counts.len() < vocab || probs_scratch.len() < vocab {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }

    let mut best_val = f32::NEG_INFINITY;
    let mut best_idx = u32::MAX;
    for i in 0..vocab {
        let raw = logits[i];
        if !raw.is_finite() {
            probs_scratch[i] = f32::NAN;
            continue;
        }
        let v = apply_token_penalties_f32(raw, token_counts[i], params);
        if !v.is_finite() {
            probs_scratch[i] = f32::NAN;
            continue;
        }
        probs_scratch[i] = v;
        let idx = i as u32;
        if v > best_val || (v == best_val && idx < best_idx) {
            best_val = v;
            best_idx = idx;
        }
    }
    if best_idx == u32::MAX {
        return Ok(GpuSamplerStats16 {
            sampled_id: 0,
            top1_prob: 1.0,
            entropy: 0.0,
            sampled_prob: 1.0,
        });
    }

    let temp = if params.temperature.is_finite() { params.temperature } else { 0.0 };
    let is_greedy = temp <= GPU_SAMPLER_GREEDY_TEMP_THRESHOLD;
    let inv_temp = if is_greedy { 1.0f32 } else { 1.0f32 / temp };

    let mut exp_sum = 0.0f32;
    for i in 0..vocab {
        if !logits[i].is_finite() || !probs_scratch[i].is_finite() {
            probs_scratch[i] = 0.0;
            continue;
        }
        let e = ((probs_scratch[i] - best_val) * inv_temp).clamp(-88.0, 0.0).exp();
        probs_scratch[i] = e;
        exp_sum += e;
    }
    if !exp_sum.is_finite() || exp_sum <= 0.0 {
        return Ok(GpuSamplerStats16 {
            sampled_id: best_idx,
            top1_prob: 1.0,
            entropy: 0.0,
            sampled_prob: 1.0,
        });
    }
    let inv_sum = 1.0f32 / exp_sum;
    let mut entropy = 0.0f32;
    for p in &mut probs_scratch[..vocab] {
        let pv = *p * inv_sum;
        *p = pv;
        if pv > 0.0 {
            entropy -= pv * pv.ln();
        }
    }
    let entropy = if vocab > 1 && entropy.is_finite() {
        (entropy / (vocab as f32).ln()).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let max_prob = inv_sum;

    if is_greedy {
        return Ok(GpuSamplerStats16 {
            sampled_id: best_idx,
            top1_prob: max_prob,
            entropy,
            sampled_prob: probs_scratch[best_idx as usize],
        });
    }

    let min_p = if params.min_p.is_finite() { params.min_p.clamp(0.0, 1.0) } else { 0.0 };
    let top_p = if params.top_p.is_finite() { params.top_p.clamp(0.0, 1.0) } else { 1.0 };

    let min_p_thresh = min_p * max_prob;
    let mut tau = min_p_thresh;
    if top_p > 0.0 && top_p < 1.0 {
        let mut lo = min_p_thresh;
        let mut hi = max_prob;
        for _ in 0..GPU_SAMPLER_TOP_P_BISECT_ITERS {
            let mid = 0.5f32 * (lo + hi);
            let mut mass = 0.0f32;
            for (i, &p) in probs_scratch[..vocab].iter().enumerate() {
                if p >= mid || (i as u32) == best_idx {
                    mass += p;
                }
            }
            if mass >= top_p {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        tau = lo;
    } else if top_p <= 0.0 {
        return Ok(GpuSamplerStats16 {
            sampled_id: best_idx,
            top1_prob: max_prob,
            entropy,
            sampled_prob: probs_scratch[best_idx as usize],
        });
    }

    let mut kept_sum = 0.0f32;
    let mut last_kept = best_idx;
    for (i, &p) in probs_scratch[..vocab].iter().enumerate() {
        if p >= tau || (i as u32) == best_idx {
            kept_sum += p;
            last_kept = i as u32;
        }
    }
    if !kept_sum.is_finite() || kept_sum <= 0.0 {
        return Ok(GpuSamplerStats16 {
            sampled_id: best_idx,
            top1_prob: max_prob,
            entropy,
            sampled_prob: probs_scratch[best_idx as usize],
        });
    }

    let (_, u) = xorshift64star_uniform_f32(params.seed);
    let target = u * kept_sum;
    let mut cdf = 0.0f32;
    let mut chosen = last_kept;
    for (i, &p) in probs_scratch[..vocab].iter().enumerate() {
        if p >= tau || (i as u32) == best_idx {
            cdf += p;
            if cdf > target {
                chosen = i as u32;
                break;
            }
        }
    }
    Ok(GpuSamplerStats16 {
        sampled_id: chosen,
        top1_prob: max_prob,
        entropy,
        sampled_prob: probs_scratch[chosen as usize],
    })
}

/// Pure-Rust deterministic reference returning only the sampled token ID.
pub fn gpu_sample_token_reference_f32(
    logits: &[f32],
    token_counts: &[u32],
    probs_scratch: &mut [f32],
    params: &GpuSamplerParams,
) -> Result<u32, CortexError> {
    gpu_sample_token_with_stats_reference_f32(logits, token_counts, probs_scratch, params)
        .map(|s| s.sampled_id)
}

/// Pre-allocated zero-steady-state-allocation GPU parallel sampler (`post_init_alloc_bytes == 0`).
#[derive(Debug)]
pub struct GpuParallelSampler {
    vocab_size: usize,
    probs_buf: DeviceBufferId,
    token_counts_buf: DeviceBufferId,
    stage_buf: DeviceBufferId,
    out_stats_buf: DeviceBufferId,
    init_alloc_bytes: usize,
    post_init_alloc_bytes: usize,
    host_counts: Vec<u32>,
    zero_chunk: Vec<u8>,
    released: bool,
}

impl GpuParallelSampler {
    /// Allocate all fixed GPU scratch buffers ONCE at engine init (`post_init_alloc_bytes == 0`).
    pub fn init(cortex: &mut dyn HotCortexPort, vocab_size: usize) -> Result<Self, CortexError> {
        if vocab_size == 0 || u32::try_from(vocab_size).is_err() {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let vec_bytes = vocab_size
            .checked_mul(4)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let probs_buf = cortex.alloc_device_buffer(vec_bytes)?;
        let token_counts_buf = match cortex.alloc_device_buffer(vec_bytes) {
            Ok(id) => id,
            Err(e) => {
                let _ = cortex.free_device_buffer(probs_buf);
                return Err(e);
            }
        };
        let stage_buf = match cortex.alloc_device_buffer(GPU_SAMPLER_STAGE_BYTES) {
            Ok(id) => id,
            Err(e) => {
                let _ = cortex.free_device_buffer(token_counts_buf);
                let _ = cortex.free_device_buffer(probs_buf);
                return Err(e);
            }
        };
        let out_stats_buf = match cortex.alloc_device_buffer(GPU_SAMPLER_STATS16_BYTES) {
            Ok(id) => id,
            Err(e) => {
                let _ = cortex.free_device_buffer(stage_buf);
                let _ = cortex.free_device_buffer(token_counts_buf);
                let _ = cortex.free_device_buffer(probs_buf);
                return Err(e);
            }
        };
        let zero_chunk = vec![0u8; vec_bytes.min(64 * 1024)];
        let init_alloc_bytes = vec_bytes
            .saturating_mul(2)
            .saturating_add(GPU_SAMPLER_STAGE_BYTES)
            .saturating_add(GPU_SAMPLER_STATS16_BYTES);
        let mut sampler = Self {
            vocab_size,
            probs_buf,
            token_counts_buf,
            stage_buf,
            out_stats_buf,
            init_alloc_bytes,
            post_init_alloc_bytes: 0,
            host_counts: vec![0u32; vocab_size],
            zero_chunk,
            released: false,
        };
        if let Err(e) = sampler.reset_history(cortex) {
            let _ = sampler.release(cortex);
            return Err(e);
        }
        Ok(sampler)
    }

    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    #[must_use]
    pub const fn init_alloc_bytes(&self) -> usize {
        self.init_alloc_bytes
    }

    /// Bytes allocated on GPU after `init` completes (strictly `0` invariant).
    #[must_use]
    pub const fn post_init_alloc_bytes(&self) -> usize {
        self.post_init_alloc_bytes
    }

    #[must_use]
    pub const fn is_released(&self) -> bool {
        self.released
    }

    /// Reset token occurrence counts for a new turn (`0` device/host allocations).
    pub fn reset_history(&mut self, cortex: &mut dyn HotCortexPort) -> Result<(), CortexError> {
        if self.released {
            return Err(CortexError::InvalidDeviceBuffer(self.token_counts_buf));
        }
        self.host_counts.fill(0);
        let total_bytes = self.vocab_size * 4;
        let chunk = self.zero_chunk.len().max(4);
        let mut off = 0usize;
        while off < total_bytes {
            let n = (total_bytes - off).min(chunk);
            cortex.upload_device_buffer(self.token_counts_buf, off, &self.zero_chunk[..n])?;
            off += n;
        }
        Ok(())
    }

    /// Increment token occurrence count on GPU in `4 B` (`0` allocations).
    pub fn record_token(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        token_id: u32,
    ) -> Result<(), CortexError> {
        if self.released {
            return Err(CortexError::InvalidDeviceBuffer(self.token_counts_buf));
        }
        let idx = token_id as usize;
        if idx >= self.vocab_size {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let next = self.host_counts[idx].saturating_add(1);
        self.host_counts[idx] = next;
        cortex.upload_device_buffer(self.token_counts_buf, idx * 4, &next.to_le_bytes())
    }

    /// Execute multi-CTA (`B <= 112` CTAs x `256` threads) parallel GPU sampling directly on
    /// device logits and download ONLY the compact `16 B` [`GpuSamplerStats16`]
    /// `(sampled_id, top1_prob, entropy, sampled_prob)` record (`post_init_alloc_bytes == 0`,
    /// zero `1 MiB` `FullLogits` DtoH copy, zero thread-0 `248K` serial CDF scan).
    pub fn sample_with_stats_from_device_logits(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        logits_buf: DeviceBufferId,
        logits_byte_offset: usize,
        params: &GpuSamplerParams,
        target_layer: usize,
    ) -> Result<GpuSamplerStats16, CortexError> {
        if self.released {
            return Err(CortexError::InvalidDeviceBuffer(self.out_stats_buf));
        }
        let num_ctas = sampler_cta_count(self.vocab_size);
        let vocab_u32 = self.vocab_size as u32;
        let temp = if params.temperature.is_finite() {
            params.temperature
        } else {
            0.0
        };
        let is_greedy = temp <= GPU_SAMPLER_GREEDY_TEMP_THRESHOLD;
        let top_p = if params.top_p.is_finite() {
            params.top_p.clamp(0.0, 1.0)
        } else {
            1.0
        };

        // Stage 1: multi-CTA penalties + per-block max/argmax + histogram zeroing.
        let p1_spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_GPU_SAMPLE_P1_MAX_F32_MODULE_ID,
            num_ctas,
            256,
            target_layer,
        );
        cortex.launch_kernel_with_args(
            &p1_spec,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: logits_buf,
                    byte_offset: logits_byte_offset,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.token_counts_buf,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.probs_buf,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.stage_buf,
                    byte_offset: 0,
                },
                KernelArg::U32(vocab_u32),
                KernelArg::U32(num_ctas),
                KernelArg::F32(params.presence_penalty),
                KernelArg::F32(params.frequency_penalty),
                KernelArg::F32(params.repetition_penalty),
            ],
        )?;

        // Stage 2: multi-CTA global max + exp + single-pass entropy (e*x) + L1 256-bin histogram.
        let p2_spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_GPU_SAMPLE_P2_EXP_HIST_F32_MODULE_ID,
            num_ctas,
            256,
            target_layer,
        );
        cortex.launch_kernel_with_args(
            &p2_spec,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: self.probs_buf,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.stage_buf,
                    byte_offset: 0,
                },
                KernelArg::U32(vocab_u32),
                KernelArg::U32(num_ctas),
                KernelArg::F32(temp),
                KernelArg::F32(top_p),
            ],
        )?;

        if !is_greedy && top_p > 0.0 {
            if top_p < 1.0 {
                // Stage 3: multi-CTA L2 256-bin fine log-radix histogram inside winning L1 bin.
                let p3_spec = KernelLaunchSpec::single_layer_1d(
                    BUILTIN_GPU_SAMPLE_P3_FINE_HIST_F32_MODULE_ID,
                    num_ctas,
                    256,
                    target_layer,
                );
                cortex.launch_kernel_with_args(
                    &p3_spec,
                    &[
                        KernelArg::DeviceBuffer {
                            buffer_id: self.probs_buf,
                            byte_offset: 0,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: self.stage_buf,
                            byte_offset: 0,
                        },
                        KernelArg::U32(vocab_u32),
                        KernelArg::U32(num_ctas),
                        KernelArg::F32(top_p),
                    ],
                )?;
            }
            // Stage 4: multi-CTA exact tau_e resolution + per-block kept mass & last kept index.
            let p4_spec = KernelLaunchSpec::single_layer_1d(
                BUILTIN_GPU_SAMPLE_P4_KEPT_F32_MODULE_ID,
                num_ctas,
                256,
                target_layer,
            );
            cortex.launch_kernel_with_args(
                &p4_spec,
                &[
                    KernelArg::DeviceBuffer {
                        buffer_id: self.probs_buf,
                        byte_offset: 0,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: self.stage_buf,
                        byte_offset: 0,
                    },
                    KernelArg::U32(vocab_u32),
                    KernelArg::U32(num_ctas),
                    KernelArg::F32(top_p),
                    KernelArg::F32(params.min_p),
                ],
            )?;
        }

        // Stage 5: single-CTA block-prefix select + 256-thread parallel inclusive-scan CDF.
        let p5_spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_GPU_SAMPLE_P5_PICK_F32_MODULE_ID,
            1,
            256,
            target_layer,
        );
        cortex.launch_kernel_with_args(
            &p5_spec,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: self.probs_buf,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.stage_buf,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.out_stats_buf,
                    byte_offset: 0,
                },
                KernelArg::U32(vocab_u32),
                KernelArg::U32(num_ctas),
                KernelArg::F32(temp),
                KernelArg::F32(top_p),
                KernelArg::U64(params.seed),
            ],
        )?;

        let mut raw = [0u8; GPU_SAMPLER_STATS16_BYTES];
        cortex.download_device_buffer(self.out_stats_buf, 0, &mut raw)?;
        let stats = GpuSamplerStats16::from_le_bytes(raw);
        if params.auto_record_sampled && (stats.sampled_id as usize) < self.vocab_size {
            self.record_token(cortex, stats.sampled_id)?;
        }
        Ok(stats)
    }

    /// Execute parallel GPU sampling directly on device logits and return the sampled token ID
    /// (backwards-compatible thin wrapper over [`Self::sample_with_stats_from_device_logits`]).
    pub fn sample_from_device_logits(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        logits_buf: DeviceBufferId,
        logits_byte_offset: usize,
        params: &GpuSamplerParams,
        target_layer: usize,
    ) -> Result<u32, CortexError> {
        self.sample_with_stats_from_device_logits(
            cortex,
            logits_buf,
            logits_byte_offset,
            params,
            target_layer,
        )
        .map(|s| s.sampled_id)
    }

    /// Release all pre-allocated GPU scratch buffers cleanly (`0 B` VRAM leak).
    pub fn release(&mut self, cortex: &mut dyn HotCortexPort) -> Result<(), CortexError> {
        if self.released {
            return Ok(());
        }
        self.released = true;
        let r1 = cortex.free_device_buffer(self.out_stats_buf);
        let r2 = cortex.free_device_buffer(self.stage_buf);
        let r3 = cortex.free_device_buffer(self.token_counts_buf);
        let r4 = cortex.free_device_buffer(self.probs_buf);
        r1.and(r2).and(r3).and(r4)
    }
}
