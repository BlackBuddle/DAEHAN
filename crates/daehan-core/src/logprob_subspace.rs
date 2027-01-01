// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure numerical helpers for top-k log-probability extraction over full vocabulary or a
//! constrained token-ID subspace, plus temperature-scaled softmax probabilities
//! (`#![forbid(unsafe_code)]`, `0` OS/FFI, `0` application coupling).

/// Extract the top-`top_k` `(token_id, log_prob)` pairs using numerically stable
/// `z_i - max_z - ln(sum exp(z_j - max_z))`.
///
/// - When `!allowed_token_ids.is_empty()`, normalization and ranking are restricted strictly
///   to unique in-bounds finite logits within `allowed_token_ids`.
/// - When `allowed_token_ids.is_empty()`, normalization covers all finite logits in `logits`.
/// - Non-finite entries (`NaN`, `+/-Inf`) are skipped cleanly.
/// - Deterministic tie-breaking: descending `log_prob`, then ascending `token_id`.
#[must_use]
pub fn extract_top_logprobs_subspace(
    logits: &[f32],
    allowed_token_ids: &[u32],
    top_k: usize,
) -> Vec<(u32, f32)> {
    if logits.is_empty() || top_k == 0 {
        return Vec::new();
    }

    let mut candidates: Vec<(u32, f64)> = if !allowed_token_ids.is_empty() {
        let mut unique_ids: Vec<u32> = Vec::with_capacity(allowed_token_ids.len());
        for &tid in allowed_token_ids {
            if (tid as usize) < logits.len() && !unique_ids.contains(&tid) {
                unique_ids.push(tid);
            }
        }
        let mut out = Vec::with_capacity(unique_ids.len());
        for tid in unique_ids {
            let z = logits[tid as usize];
            if z.is_finite() {
                out.push((tid, f64::from(z)));
            }
        }
        out
    } else {
        let mut out = Vec::with_capacity(logits.len());
        for (idx, &z) in logits.iter().enumerate() {
            if z.is_finite() {
                out.push((idx as u32, f64::from(z)));
            }
        }
        out
    };

    if candidates.is_empty() {
        return Vec::new();
    }

    let mut max_z = f64::NEG_INFINITY;
    for &(_, z) in &candidates {
        if z > max_z {
            max_z = z;
        }
    }

    let mut sum_exp = 0.0f64;
    for &(_, z) in &candidates {
        sum_exp += (z - max_z).exp();
    }
    if !sum_exp.is_finite() || sum_exp <= 0.0 {
        return Vec::new();
    }
    let log_z = max_z + sum_exp.ln();

    let mut scored: Vec<(u32, f32)> = candidates
        .drain(..)
        .map(|(tid, z)| (tid, (z - log_z) as f32))
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(top_k);
    scored
}

/// Compute numerically stable temperature-scaled softmax probabilities `softmax(logits / T)`.
///
/// - If `logits` is empty, returns an empty vector.
/// - Non-finite logits receive probability `0.0`.
/// - Non-finite or non-positive `temperature` falls back cleanly to `1.0`.
#[must_use]
pub fn softmax_temp_probs(logits: &[f32], temperature: f32) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let temp = if temperature.is_finite() && temperature > 1e-6 {
        f64::from(temperature)
    } else {
        1.0f64
    };

    let mut max_s = f64::NEG_INFINITY;
    for &z in logits {
        if z.is_finite() {
            let s = f64::from(z) / temp;
            if s > max_s {
                max_s = s;
            }
        }
    }
    if !max_s.is_finite() {
        return vec![0.0f32; logits.len()];
    }

    let mut exps = Vec::with_capacity(logits.len());
    let mut sum = 0.0f64;
    for &z in logits {
        let e = if z.is_finite() {
            (f64::from(z) / temp - max_s).exp()
        } else {
            0.0f64
        };
        exps.push(e);
        sum += e;
    }
    if !sum.is_finite() || sum <= 0.0 {
        return vec![0.0f32; logits.len()];
    }
    exps.into_iter().map(|e| (e / sum) as f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_subspace_handles_ties_nonfinite_and_normalization() {
        let logits = [10.0, 2.0, 2.0, f32::NAN, f32::INFINITY, -1.0];
        let sub = extract_top_logprobs_subspace(&logits, &[2, 1, 3, 4, 5, 2, 99], 3);
        assert_eq!(sub.len(), 3);
        // Tie between id=1 and id=2 -> ascending token_id puts 1 before 2
        assert_eq!(sub[0].0, 1);
        assert_eq!(sub[1].0, 2);
        assert_eq!(sub[2].0, 5);
        assert!((sub[0].1 - sub[1].1).abs() < 1e-6);
        let prob_sum: f32 = sub.iter().map(|&(_, lp)| lp.exp()).sum();
        assert!((prob_sum - 1.0).abs() < 1e-5);

        let full = extract_top_logprobs_subspace(&logits, &[], 2);
        assert_eq!(full[0].0, 0);
        assert!(full[0].1 <= 0.0 && full[0].1 > -1e-2);
    }

    #[test]
    fn softmax_temp_probs_matches_reference_values() {
        let p = softmax_temp_probs(&[2.0, 2.0, 0.0, 0.0], 1.05);
        assert_eq!(p.len(), 4);
        assert!((p[0] - 0.43521477).abs() < 1e-6);
        assert!((p[1] - 0.43521477).abs() < 1e-6);
        let sum: f32 = p.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);

        assert!(softmax_temp_probs(&[], 1.08).is_empty());
        assert_eq!(softmax_temp_probs(&[f32::NAN, f32::NEG_INFINITY], 1.0), vec![0.0, 0.0]);
    }
}
