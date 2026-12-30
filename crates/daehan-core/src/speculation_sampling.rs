// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure zero-I/O deterministic `xorshift64*`, greedy `argmax`, `top_p`/`min_p` softmax, and
//! OpenAI/v3.5 extended CPU sampling reference (`#![forbid(unsafe_code)]`, `0` OS I/O).

use std::collections::BTreeMap;

/// Extended OpenAI/v3.5 sampling parameters for deterministic CPU reference sampling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExtendedSamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
}

impl Default for ExtendedSamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: 0x9E37_79B9_7F4A_7C15,
        }
    }
}

/// Deterministic `xorshift64*` uniform `f64` draw in `[0.0, 1.0)` (zero I/O, reproducible).
#[inline]
#[must_use]
pub fn xorshift64_unit_f64(state: &mut u64) -> f64 {
    let mut x = if *state == 0 {
        0x9E37_79B9_7F4A_7C15
    } else {
        *state
    };
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    let mixed = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
    ((mixed >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Deterministic lowest-ID argmax over finite logits (returns `0` if empty or all non-finite).
#[must_use]
pub fn argmax_logits_f32(logits: &[f32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v.is_finite() && v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    best_idx
}

/// Deterministic lowest-ID argmax over `f64` probabilities.
#[must_use]
pub fn argmax_probs_f64(probs: &[f64]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    for (idx, &v) in probs.iter().enumerate() {
        if v.is_finite() && v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    best_idx
}

/// Sample one categorical token index from a normalized `f64` distribution using `u in [0, 1)`.
#[must_use]
pub fn sample_categorical_f64(probs: &[f64], u_unit: f64) -> u32 {
    if probs.is_empty() {
        return 0;
    }
    let target = u_unit.clamp(0.0, 1.0 - f64::EPSILON);
    let mut cdf = 0.0f64;
    let mut last_nonzero = 0usize;
    for (idx, &p) in probs.iter().enumerate() {
        if p.is_finite() && p > 0.0 {
            last_nonzero = idx;
            cdf += p;
            if cdf > target {
                return idx as u32;
            }
        }
    }
    last_nonzero as u32
}

#[inline]
fn apply_top_p_inplace(probs: &mut [f64], top_p: f32) {
    if !top_p.is_finite() || top_p <= 0.0 || top_p >= 0.999_999 {
        return;
    }
    let n = probs.len();
    let mut order: Vec<(usize, f64)> = probs
        .iter()
        .enumerate()
        .filter(|&(_, &p)| p > 0.0)
        .map(|(i, &p)| (i, p))
        .collect();
    order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let cutoff = f64::from(top_p);
    let mut kept = vec![0.0f64; n];
    let mut cum = 0.0f64;
    for (idx, p) in order {
        kept[idx] = p;
        cum += p;
        if cum >= cutoff {
            break;
        }
    }
    if cum > 0.0 && cum.is_finite() {
        let inv_cum = 1.0 / cum;
        for (dst, val) in probs.iter_mut().zip(kept.into_iter()) {
            *dst = val * inv_cum;
        }
    }
}

/// Convert raw `f32` logits at temperature `T >= 0` into a normalized `f64` probability vector.
#[must_use]
pub fn softmax_probs_top_p_f64(logits: &[f32], temperature: f32, top_p: f32) -> Vec<f64> {
    let n = logits.len();
    if n == 0 {
        return Vec::new();
    }
    if !temperature.is_finite() || temperature <= 1e-6 {
        let mut probs = vec![0.0f64; n];
        probs[argmax_logits_f32(logits)] = 1.0;
        return probs;
    }

    let mut max_l = f64::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() {
            let vf = f64::from(v);
            if vf > max_l {
                max_l = vf;
            }
        }
    }
    if !max_l.is_finite() {
        let mut probs = vec![0.0f64; n];
        probs[0] = 1.0;
        return probs;
    }

    let inv_t = 1.0 / f64::from(temperature);
    let mut probs = vec![0.0f64; n];
    let mut z = 0.0f64;
    for (dst, &v) in probs.iter_mut().zip(logits.iter()) {
        if v.is_finite() {
            let e = ((f64::from(v) - max_l) * inv_t).exp();
            if e.is_finite() && e > 0.0 {
                *dst = e;
                z += e;
            }
        }
    }
    if !z.is_finite() || z <= 0.0 {
        probs.fill(0.0);
        probs[argmax_logits_f32(logits)] = 1.0;
        return probs;
    }
    let inv_z = 1.0 / z;
    for p in &mut probs {
        *p *= inv_z;
    }
    apply_top_p_inplace(&mut probs, top_p);
    probs
}

/// Convenience wrapper for full-support `softmax_probs_top_p_f64(logits, temperature, 1.0)`.
#[must_use]
pub fn softmax_probs_f64(logits: &[f32], temperature: f32) -> Vec<f64> {
    softmax_probs_top_p_f64(logits, temperature, 1.0)
}

/// Deterministic `xorshift64*` CPU sampling reference supporting `temperature`, `top_p`, `min_p`,
/// `presence_penalty`, `frequency_penalty`, and `repetition_penalty`, with exact `T <= 1e-6`
/// greedy [`argmax_logits_f32`] parity.
#[must_use]
pub fn sample_logits_extended_f32(
    logits: &[f32],
    history_tokens: &[u32],
    params: &ExtendedSamplingParams,
    rng_state: &mut u64,
) -> u32 {
    let n = logits.len();
    if n == 0 {
        return 0;
    }

    let pres = if params.presence_penalty.is_finite() {
        params.presence_penalty
    } else {
        0.0
    };
    let freq = if params.frequency_penalty.is_finite() {
        params.frequency_penalty
    } else {
        0.0
    };
    let rep = if params.repetition_penalty.is_finite() && params.repetition_penalty > 0.0 {
        params.repetition_penalty
    } else {
        1.0
    };
    let has_penalties =
        !history_tokens.is_empty() && (pres != 0.0 || freq != 0.0 || (rep - 1.0).abs() > 1e-6);

    let greedy = !params.temperature.is_finite() || params.temperature <= 1e-6;
    if !has_penalties && greedy {
        return argmax_logits_f32(logits) as u32;
    }

    let mut adjusted_buf = Vec::new();
    let work: &[f32] = if has_penalties {
        let mut counts: BTreeMap<usize, u32> = BTreeMap::new();
        for &tok in history_tokens {
            let idx = tok as usize;
            if idx < n {
                *counts.entry(idx).or_insert(0) += 1;
            }
        }
        adjusted_buf.extend_from_slice(logits);
        for (idx, count) in counts {
            let mut v = adjusted_buf[idx];
            if !v.is_finite() {
                continue;
            }
            if (rep - 1.0).abs() > 1e-6 {
                v = if v > 0.0 { v / rep } else { v * rep };
            }
            v -= freq * (count as f32) + pres;
            adjusted_buf[idx] = v;
        }
        &adjusted_buf
    } else {
        logits
    };

    if greedy {
        return argmax_logits_f32(work) as u32;
    }

    let mut probs = softmax_probs_f64(work, params.temperature);
    if params.min_p.is_finite() && params.min_p > 0.0 {
        let peak_idx = argmax_probs_f64(&probs);
        let cutoff = f64::from(params.min_p.clamp(0.0, 1.0)) * probs[peak_idx];
        let mut sum = 0.0f64;
        for (i, p) in probs.iter_mut().enumerate() {
            if i != peak_idx && *p < cutoff {
                *p = 0.0;
            } else {
                sum += *p;
            }
        }
        if sum > 0.0 && sum.is_finite() {
            let inv = 1.0 / sum;
            for p in &mut probs {
                *p *= inv;
            }
        }
    }

    apply_top_p_inplace(&mut probs, params.top_p);
    let u = xorshift64_unit_f64(rng_state);
    sample_categorical_f64(&probs, u)
}

/// Convenience wrapper seeding a fresh `xorshift64*` state from `params.seed`.
#[inline]
#[must_use]
pub fn sample_logits_extended_seeded_f32(
    logits: &[f32],
    history_tokens: &[u32],
    params: &ExtendedSamplingParams,
) -> u32 {
    let mut state = if params.seed == 0 {
        0x9E37_79B9_7F4A_7C15
    } else {
        params.seed
    };
    sample_logits_extended_f32(logits, history_tokens, params, &mut state)
}
