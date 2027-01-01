// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Zero-loss Virtual-MoE slicing for Dense SwiGLU/GeGLU FFNs (`0` unsafe, `0` external crates).
//!
//! Computes a deterministic, balanced cosine-similarity clustering permutation `P` over `W_gate`
//! rows (`[I, H]`), applies the exact same permutation `P` to `W_gate` rows, `W_up` rows, and
//! `W_down` columns, packs the `K` balanced slices (`I / K` neurons each) into standard `DHSLAB02`
//! `Q4FF` (`IQ4_XS` / `Q4_K`) cold virtual experts, and emits L2-normalized cluster centroids
//! `[K, H]` for `DHHOT002` `MoeRouterGate`.

use daehan_contract::{WeightQuantKind, Q4_SUPERBLOCK_WEIGHTS};

use crate::simd_q4::pack_cold_expert_q4_ffn;

/// Maximum deterministic balanced spherical k-means iterations at import time.
const BALANCED_COSINE_MAX_ITERS: usize = 8;

/// Validated Virtual-MoE slicing configuration for Dense FFN import.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VirtualMoeConfig {
    /// Number of balanced virtual experts `K` (`0` = disabled / standard Dense FFN).
    pub num_experts: u16,
    /// Number of active virtual experts `M` (`0` = default to `K`, mathematically lossless).
    pub active_top_k: u16,
}

impl VirtualMoeConfig {
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        self.num_experts > 0
    }

    /// Resolve effective `(K, M, slice_inter)` with fail-closed validation against Dense FFN dims.
    pub fn resolve_and_validate(
        self,
        hidden_dim: u32,
        intermediate_dim: u32,
        require_q4_alignment: bool,
    ) -> Result<Option<(u16, u16, u32)>, String> {
        if self.num_experts == 0 {
            if self.active_top_k != 0 {
                return Err(format!(
                    "--virtual-moe-topk={} requires --virtual-moe-experts > 0",
                    self.active_top_k
                ));
            }
            return Ok(None);
        }
        let k = self.num_experts;
        let top_k = if self.active_top_k == 0 { k } else { self.active_top_k };
        if top_k == 0 || top_k > k {
            return Err(format!(
                "invalid Virtual-MoE active_top_k={top_k} for num_experts={k} (must satisfy 1 <= top_k <= K)"
            ));
        }
        if hidden_dim == 0 || intermediate_dim == 0 {
            return Err(format!("invalid Dense FFN dims H={hidden_dim}, I={intermediate_dim}"));
        }
        if intermediate_dim % u32::from(k) != 0 {
            return Err(format!(
                "Virtual-MoE requires intermediate_dim ({intermediate_dim}) evenly divisible by K ({k})"
            ));
        }
        let slice_inter = intermediate_dim / u32::from(k);
        if require_q4_alignment {
            let align = Q4_SUPERBLOCK_WEIGHTS as u32;
            if hidden_dim % align != 0 {
                return Err(format!(
                    "Virtual-MoE DHSLAB02 Q4FF requires hidden_dim ({hidden_dim}) divisible by {align}"
                ));
            }
            if slice_inter % align != 0 {
                return Err(format!(
                    "Virtual-MoE DHSLAB02 Q4FF requires per-expert intermediate_dim ({slice_inter} = {intermediate_dim}/{k}) divisible by {align}"
                ));
            }
        }
        Ok(Some((k, top_k, slice_inter)))
    }
}

/// Deterministic balanced cosine-similarity clustering permutation `P` and `[K, H]` unit centroids.
#[derive(Debug, Clone, PartialEq)]
pub struct VirtualMoePermutation {
    pub num_experts: u16,
    pub slice_intermediate_dim: u32,
    /// `perm[new_row] = original_row` (`len == intermediate_dim`, bijection on `0..I`).
    pub perm: Vec<usize>,
    /// `inv_perm[original_row] = new_row` (`len == intermediate_dim`).
    pub inv_perm: Vec<usize>,
    /// L2-normalized cluster centroids `[K, H]` in row-major `f32` (`len == K * H`).
    pub centroids: Vec<f32>,
    /// Mean cosine similarity of `W_gate` rows to their assigned cluster centroid.
    pub mean_intra_cosine: f32,
}

/// Permuted Dense FFN slice corresponding to one virtual expert `k in 0..K`.
#[derive(Debug, Clone, PartialEq)]
pub struct VirtualMoeSlicedExpert {
    pub expert_id: u32,
    pub w_gate: Vec<f32>,
    pub w_up: Vec<f32>,
    pub w_down: Vec<f32>,
}

/// Complete packed Virtual-MoE layer ready for `DHHOT002` (`MoeRouterGate`) and `DHSLAB02` (`Q4FF`).
#[derive(Debug, Clone)]
pub struct VirtualMoePackedLayer {
    pub slice_intermediate_dim: u32,
    pub centroids: Vec<f32>,
    pub packed_experts: Vec<(u32, Vec<u8>, u32)>,
    pub permutation: VirtualMoePermutation,
}

#[inline]
fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum()
}

#[inline]
fn normalize_row_f32(src: &[f32], dst: &mut [f32]) -> f64 {
    let norm = dot_f64(src, src).sqrt();
    if norm > 1e-12 && norm.is_finite() {
        let inv = 1.0 / norm;
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = (f64::from(s) * inv) as f32;
        }
        norm
    } else {
        dst.fill(0.0);
        0.0
    }
}

/// Compute a deterministic balanced cosine-similarity clustering permutation `P` of Dense FFN
/// `W_gate` (`[I, H]`) rows into `K` equal clusters of size `I / K`.
pub fn compute_cosine_cluster_permutation(
    w_gate: &[f32],
    intermediate_dim: usize,
    hidden_dim: usize,
    num_experts: u16,
) -> Result<VirtualMoePermutation, String> {
    let k = usize::from(num_experts);
    if k == 0 || hidden_dim == 0 || intermediate_dim == 0 {
        return Err(format!("invalid Virtual-MoE args: I={intermediate_dim}, H={hidden_dim}, K={k}"));
    }
    if intermediate_dim % k != 0 {
        return Err(format!("intermediate_dim ({intermediate_dim}) not divisible by K ({k})"));
    }
    let expected = intermediate_dim
        .checked_mul(hidden_dim)
        .ok_or_else(|| "W_gate dimensions overflow usize".to_owned())?;
    if w_gate.len() != expected {
        return Err(format!("W_gate len {} != {}x{}", w_gate.len(), intermediate_dim, hidden_dim));
    }

    let cap = intermediate_dim / k;
    let mut unit_rows = vec![0.0f32; expected];
    let mut row_norms = vec![0.0f64; intermediate_dim];
    for r in 0..intermediate_dim {
        row_norms[r] = normalize_row_f32(
            &w_gate[r * hidden_dim..(r + 1) * hidden_dim],
            &mut unit_rows[r * hidden_dim..(r + 1) * hidden_dim],
        );
    }

    // Deterministic farthest-first cosine seeding (max-norm first seed, then min max-cosine).
    let mut centroids = vec![0.0f32; k * hidden_dim];
    let mut chosen = vec![false; intermediate_dim];
    let mut seed0 = 0usize;
    let mut best_norm = -1.0f64;
    for (r, &n) in row_norms.iter().enumerate() {
        if n > best_norm {
            best_norm = n;
            seed0 = r;
        }
    }
    chosen[seed0] = true;
    centroids[0..hidden_dim].copy_from_slice(&unit_rows[seed0 * hidden_dim..(seed0 + 1) * hidden_dim]);
    if row_norms[seed0] <= 1e-12 {
        centroids[0] = 1.0;
    }

    let mut max_sim_to_seeds = vec![f64::NEG_INFINITY; intermediate_dim];
    for c_idx in 1..k {
        let prev_c = &centroids[(c_idx - 1) * hidden_dim..c_idx * hidden_dim];
        for r in 0..intermediate_dim {
            let sim = dot_f64(&unit_rows[r * hidden_dim..(r + 1) * hidden_dim], prev_c);
            if sim > max_sim_to_seeds[r] {
                max_sim_to_seeds[r] = sim;
            }
        }
        let mut next_seed = 0usize;
        let mut min_sim = f64::INFINITY;
        for r in 0..intermediate_dim {
            if !chosen[r] && max_sim_to_seeds[r] < min_sim {
                min_sim = max_sim_to_seeds[r];
                next_seed = r;
            }
        }
        chosen[next_seed] = true;
        let dst = &mut centroids[c_idx * hidden_dim..(c_idx + 1) * hidden_dim];
        dst.copy_from_slice(&unit_rows[next_seed * hidden_dim..(next_seed + 1) * hidden_dim]);
        if row_norms[next_seed] <= 1e-12 {
            dst.fill(0.0);
            dst[c_idx % hidden_dim] = 1.0;
        }
    }

    // Balanced spherical k-means refinement (margin-prioritized exact-capacity assignment).
    let mut assignments = vec![usize::MAX; intermediate_dim];
    let mut sims = vec![0.0f64; intermediate_dim * k];
    let mut row_order: Vec<(f64, f64, usize)> = Vec::with_capacity(intermediate_dim);
    let mut counts = vec![0usize; k];
    let mut sum_vecs = vec![0.0f64; k * hidden_dim];

    for _ in 0..BALANCED_COSINE_MAX_ITERS {
        row_order.clear();
        for r in 0..intermediate_dim {
            let u_r = &unit_rows[r * hidden_dim..(r + 1) * hidden_dim];
            let (mut best1, mut best2) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
            for c in 0..k {
                let s = dot_f64(u_r, &centroids[c * hidden_dim..(c + 1) * hidden_dim]);
                sims[r * k + c] = s;
                if s > best1 {
                    best2 = best1;
                    best1 = s;
                } else if s > best2 {
                    best2 = s;
                }
            }
            row_order.push((if k > 1 { best1 - best2 } else { 0.0 }, best1, r));
        }
        row_order.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| b.1.total_cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
        });

        counts.fill(0);
        let mut changed = false;
        for &(_, _, r) in &row_order {
            let mut chosen_c = 0usize;
            let mut best_s = f64::NEG_INFINITY;
            for c in 0..k {
                if counts[c] < cap && sims[r * k + c] > best_s {
                    best_s = sims[r * k + c];
                    chosen_c = c;
                }
            }
            counts[chosen_c] += 1;
            if assignments[r] != chosen_c {
                assignments[r] = chosen_c;
                changed = true;
            }
        }

        sum_vecs.fill(0.0);
        for r in 0..intermediate_dim {
            let c = assignments[r];
            let u_r = &unit_rows[r * hidden_dim..(r + 1) * hidden_dim];
            let dst = &mut sum_vecs[c * hidden_dim..(c + 1) * hidden_dim];
            for j in 0..hidden_dim {
                dst[j] += f64::from(u_r[j]);
            }
        }
        for c in 0..k {
            let src = &sum_vecs[c * hidden_dim..(c + 1) * hidden_dim];
            let norm = src.iter().map(|&v| v * v).sum::<f64>().sqrt();
            if norm > 1e-12 && norm.is_finite() {
                let inv = 1.0 / norm;
                let dst = &mut centroids[c * hidden_dim..(c + 1) * hidden_dim];
                for j in 0..hidden_dim {
                    dst[j] = (src[j] * inv) as f32;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut clusters: Vec<Vec<usize>> = vec![Vec::with_capacity(cap); k];
    for (r, &c) in assignments.iter().enumerate() {
        clusters[c].push(r);
    }
    let mut perm = Vec::with_capacity(intermediate_dim);
    let mut inv_perm = vec![0usize; intermediate_dim];
    let mut cos_sum = 0.0f64;
    for (c, members) in clusters.iter_mut().enumerate() {
        members.sort_unstable();
        if members.len() != cap {
            return Err(format!("Virtual-MoE cluster {c} len {} != {cap}", members.len()));
        }
        let cent = &centroids[c * hidden_dim..(c + 1) * hidden_dim];
        for &orig_r in members.iter() {
            let new_idx = perm.len();
            perm.push(orig_r);
            inv_perm[orig_r] = new_idx;
            cos_sum += dot_f64(&unit_rows[orig_r * hidden_dim..(orig_r + 1) * hidden_dim], cent);
        }
    }

    Ok(VirtualMoePermutation {
        num_experts,
        slice_intermediate_dim: u32::try_from(cap).map_err(|_| "slice_inter overflow".to_owned())?,
        perm,
        inv_perm,
        centroids,
        mean_intra_cosine: (cos_sum / (intermediate_dim as f64)) as f32,
    })
}

/// Apply permutation `P` identically to `W_gate` rows, `W_up` rows, and `W_down` columns.
pub fn apply_permutation_to_dense_ffn(
    w_gate: &[f32],
    w_up: &[f32],
    w_down: &[f32],
    hidden_dim: usize,
    intermediate_dim: usize,
    perm: &VirtualMoePermutation,
) -> Result<Vec<VirtualMoeSlicedExpert>, String> {
    let k = usize::from(perm.num_experts);
    let cap = perm.slice_intermediate_dim as usize;
    if perm.perm.len() != intermediate_dim || k.checked_mul(cap) != Some(intermediate_dim) {
        return Err(format!("permutation len {} incompatible with I={intermediate_dim}, K={k}", perm.perm.len()));
    }
    let expected = intermediate_dim
        .checked_mul(hidden_dim)
        .ok_or_else(|| "Dense FFN size overflow".to_owned())?;
    if w_gate.len() != expected || w_up.len() != expected || w_down.len() != expected {
        return Err(format!(
            "Dense FFN len mismatch (gate={}, up={}, down={}, expected={expected})",
            w_gate.len(),
            w_up.len(),
            w_down.len()
        ));
    }

    let slice_elems = cap.checked_mul(hidden_dim).ok_or_else(|| "slice size overflow".to_owned())?;
    let mut experts = Vec::with_capacity(k);
    for c in 0..k {
        let cluster_rows = &perm.perm[c * cap..(c + 1) * cap];
        let mut g_slice = vec![0.0f32; slice_elems];
        let mut u_slice = vec![0.0f32; slice_elems];
        let mut d_slice = vec![0.0f32; slice_elems];
        for (local_r, &orig_r) in cluster_rows.iter().enumerate() {
            let (s_off, d_off) = (orig_r * hidden_dim, local_r * hidden_dim);
            g_slice[d_off..d_off + hidden_dim].copy_from_slice(&w_gate[s_off..s_off + hidden_dim]);
            u_slice[d_off..d_off + hidden_dim].copy_from_slice(&w_up[s_off..s_off + hidden_dim]);
        }
        for h in 0..hidden_dim {
            let src_row = &w_down[h * intermediate_dim..(h + 1) * intermediate_dim];
            let dst_row = &mut d_slice[h * cap..(h + 1) * cap];
            for (local_r, &orig_r) in cluster_rows.iter().enumerate() {
                dst_row[local_r] = src_row[orig_r];
            }
        }
        experts.push(VirtualMoeSlicedExpert {
            expert_id: c as u32,
            w_gate: g_slice,
            w_up: u_slice,
            w_down: d_slice,
        });
    }
    Ok(experts)
}

/// Deterministically cluster, permute, slice, and pack one Dense FFN layer into `K` standard
/// `DHSLAB02` `Q4FF` (`IQ4_XS` or `Q4_K`) cold virtual experts plus `[K, H]` unit centroids.
pub fn slice_and_pack_virtual_moe_layer_q4(
    w_gate: &[f32],
    w_up: &[f32],
    w_down: &[f32],
    hidden_dim: u32,
    intermediate_dim: u32,
    num_experts: u16,
    quant: WeightQuantKind,
) -> Result<VirtualMoePackedLayer, String> {
    if !quant.is_unified_4bit() {
        return Err(format!("Virtual-MoE Q4FF requires Iq4Xs or Q4K, got {quant:?}"));
    }
    let cfg = VirtualMoeConfig {
        num_experts,
        active_top_k: num_experts,
    };
    let (_, _, slice_inter) = cfg
        .resolve_and_validate(hidden_dim, intermediate_dim, true)?
        .ok_or_else(|| "num_experts must be > 0".to_owned())?;
    let perm = compute_cosine_cluster_permutation(
        w_gate,
        intermediate_dim as usize,
        hidden_dim as usize,
        num_experts,
    )?;
    let experts = apply_permutation_to_dense_ffn(
        w_gate,
        w_up,
        w_down,
        hidden_dim as usize,
        intermediate_dim as usize,
        &perm,
    )?;
    let mut packed_experts = Vec::with_capacity(experts.len());
    for exp in &experts {
        let (payload, crc) = pack_cold_expert_q4_ffn(
            hidden_dim,
            slice_inter,
            quant,
            &exp.w_gate,
            &exp.w_up,
            &exp.w_down,
        )?;
        packed_experts.push((exp.expert_id, payload, crc));
    }
    Ok(VirtualMoePackedLayer {
        slice_intermediate_dim: slice_inter,
        centroids: perm.centroids.clone(),
        packed_experts,
        permutation: perm,
    })
}

#[inline]
fn act_fn_f64(v: f64, is_geglu: bool) -> f64 {
    if is_geglu {
        let c = (2.0f64 / core::f64::consts::PI).sqrt();
        0.5 * v * (1.0 + (c * (v + 0.044715 * v * v * v)).tanh())
    } else {
        v / (1.0 + (-v).exp())
    }
}

/// Evaluate Dense SwiGLU/GeGLU FFN with `f64` accumulation rounded once to `f32`.
#[must_use]
pub fn eval_dense_ffn_f32_exact(
    x: &[f32],
    w_gate: &[f32],
    w_up: &[f32],
    w_down: &[f32],
    hidden_dim: usize,
    intermediate_dim: usize,
    is_geglu: bool,
) -> Vec<f32> {
    let mut act = vec![0.0f64; intermediate_dim];
    for i in 0..intermediate_dim {
        let g = dot_f64(&w_gate[i * hidden_dim..(i + 1) * hidden_dim], x);
        let u = dot_f64(&w_up[i * hidden_dim..(i + 1) * hidden_dim], x);
        act[i] = act_fn_f64(g, is_geglu) * u;
    }
    let mut out = vec![0.0f32; hidden_dim];
    for h in 0..hidden_dim {
        let row = &w_down[h * intermediate_dim..(h + 1) * intermediate_dim];
        out[h] = row.iter().zip(act.iter()).map(|(&w, &a)| f64::from(w) * a).sum::<f64>() as f32;
    }
    out
}

/// Evaluate Dense FFN in explicit permutation order `perm` using pure `f32` accumulation.
#[must_use]
pub fn eval_dense_ffn_f32_permuted_order(
    x: &[f32],
    w_gate: &[f32],
    w_up: &[f32],
    w_down: &[f32],
    hidden_dim: usize,
    perm: &VirtualMoePermutation,
    is_geglu: bool,
) -> Vec<f32> {
    let slice_inter = perm.slice_intermediate_dim as usize;
    let k = usize::from(perm.num_experts);
    let intermediate_dim = perm.perm.len();
    let mut out = vec![0.0f32; hidden_dim];
    let mut act = vec![0.0f32; slice_inter];
    for c in 0..k {
        for local_i in 0..slice_inter {
            let orig_i = perm.perm[c * slice_inter + local_i];
            let (mut g, mut u) = (0.0f32, 0.0f32);
            for h in 0..hidden_dim {
                g += w_gate[orig_i * hidden_dim + h] * x[h];
                u += w_up[orig_i * hidden_dim + h] * x[h];
            }
            act[local_i] = (act_fn_f64(f64::from(g), is_geglu) as f32) * u;
        }
        for h in 0..hidden_dim {
            let mut partial = 0.0f32;
            for local_i in 0..slice_inter {
                partial +=
                    w_down[h * intermediate_dim + perm.perm[c * slice_inter + local_i]] * act[local_i];
            }
            out[h] += partial;
        }
    }
    out
}

/// Route input `x` against L2-normalized `[K, H]` centroids via cosine similarity.
#[must_use]
pub fn route_virtual_moe_cosine_topk(
    x: &[f32],
    centroids: &[f32],
    num_experts: usize,
    hidden_dim: usize,
    top_k: usize,
) -> Vec<(usize, f32)> {
    let x_norm = dot_f64(x, x).sqrt();
    let inv_x = if x_norm > 1e-12 && x_norm.is_finite() { 1.0 / x_norm } else { 0.0 };
    let mut scores: Vec<(usize, f32)> = (0..num_experts)
        .map(|k| (k, (dot_f64(x, &centroids[k * hidden_dim..(k + 1) * hidden_dim]) * inv_x) as f32))
        .collect();
    scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scores.truncate(top_k.min(num_experts));
    scores
}

/// Evaluate Virtual-MoE `K` sliced experts (`active_top_k == K` is `0-ULP` lossless vs Dense FFN).
#[must_use]
pub fn eval_virtual_moe_f32_exact(
    x: &[f32],
    experts: &[VirtualMoeSlicedExpert],
    centroids: &[f32],
    hidden_dim: usize,
    slice_inter: usize,
    active_top_k: usize,
    is_geglu: bool,
) -> Vec<f32> {
    let k = experts.len();
    let selected: Vec<usize> = if active_top_k >= k {
        (0..k).collect()
    } else {
        route_virtual_moe_cosine_topk(x, centroids, k, hidden_dim, active_top_k)
            .into_iter()
            .map(|(eid, _)| eid)
            .collect()
    };
    let mut acc_out = vec![0.0f64; hidden_dim];
    let mut act = vec![0.0f64; slice_inter];
    for &eid in &selected {
        let exp = &experts[eid];
        for i in 0..slice_inter {
            let g = dot_f64(&exp.w_gate[i * hidden_dim..(i + 1) * hidden_dim], x);
            let u = dot_f64(&exp.w_up[i * hidden_dim..(i + 1) * hidden_dim], x);
            act[i] = act_fn_f64(g, is_geglu) * u;
        }
        for h in 0..hidden_dim {
            let row = &exp.w_down[h * slice_inter..(h + 1) * slice_inter];
            acc_out[h] += row.iter().zip(act.iter()).map(|(&w, &a)| f64::from(w) * a).sum::<f64>();
        }
    }
    acc_out.into_iter().map(|v| v as f32).collect()
}

/// Evaluate pure `f32` sum of all `K` Virtual-MoE experts (`0-ULP` equal to permuted Dense FFN).
#[must_use]
pub fn eval_virtual_moe_f32_raw_sum(
    x: &[f32],
    experts: &[VirtualMoeSlicedExpert],
    hidden_dim: usize,
    slice_inter: usize,
    is_geglu: bool,
) -> Vec<f32> {
    let mut out = vec![0.0f32; hidden_dim];
    let mut act = vec![0.0f32; slice_inter];
    for exp in experts {
        for i in 0..slice_inter {
            let (mut g, mut u) = (0.0f32, 0.0f32);
            for h in 0..hidden_dim {
                g += exp.w_gate[i * hidden_dim + h] * x[h];
                u += exp.w_up[i * hidden_dim + h] * x[h];
            }
            act[i] = (act_fn_f64(f64::from(g), is_geglu) as f32) * u;
        }
        for h in 0..hidden_dim {
            let mut partial = 0.0f32;
            for i in 0..slice_inter {
                partial += exp.w_down[h * slice_inter + i] * act[i];
            }
            out[h] += partial;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det_weights(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            out.push((((s & 0xFFFF) as f32 / 32768.0) - 1.0) * scale);
        }
        out
    }

    #[test]
    fn test_virtual_moe_0_ulp_float_identity_and_determinism() {
        let (h, i_dim, k) = (64usize, 128usize, 4u16);
        let w_gate = det_weights(i_dim * h, 101, 0.25);
        let w_up = det_weights(i_dim * h, 202, 0.25);
        let w_down = det_weights(h * i_dim, 303, 0.25);
        let x = det_weights(h, 404, 0.8);

        let perm1 = compute_cosine_cluster_permutation(&w_gate, i_dim, h, k).expect("perm1");
        let perm2 = compute_cosine_cluster_permutation(&w_gate, i_dim, h, k).expect("perm2");
        assert_eq!(perm1, perm2, "cosine clustering permutation must be bit-deterministic");
        assert_eq!(perm1.slice_intermediate_dim, 32);

        let mut seen = vec![false; i_dim];
        for (new_idx, &orig_idx) in perm1.perm.iter().enumerate() {
            assert!(!seen[orig_idx]);
            seen[orig_idx] = true;
            assert_eq!(perm1.inv_perm[orig_idx], new_idx);
        }

        let experts =
            apply_permutation_to_dense_ffn(&w_gate, &w_up, &w_down, h, i_dim, &perm1).unwrap();
        assert_eq!(experts.len(), usize::from(k));

        for is_geglu in [false, true] {
            let ref_out = eval_dense_ffn_f32_exact(&x, &w_gate, &w_up, &w_down, h, i_dim, is_geglu);
            let vmoe_out = eval_virtual_moe_f32_exact(
                &x, &experts, &perm1.centroids, h, 32, usize::from(k), is_geglu,
            );
            for (idx, (&a, &b)) in ref_out.iter().zip(vmoe_out.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "0-ULP mismatch at dim {idx}");
            }
            let ref_perm = eval_dense_ffn_f32_permuted_order(
                &x, &w_gate, &w_up, &w_down, h, &perm1, is_geglu,
            );
            let vmoe_raw = eval_virtual_moe_f32_raw_sum(&x, &experts, h, 32, is_geglu);
            for (idx, (&a, &b)) in ref_perm.iter().zip(vmoe_raw.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "pure f32 0-ULP mismatch at dim {idx}");
            }
        }
    }

    #[test]
    fn test_virtual_moe_fail_closed_validation() {
        assert!(VirtualMoeConfig { num_experts: 3, active_top_k: 3 }
            .resolve_and_validate(256, 1024, true)
            .is_err());
        assert!(VirtualMoeConfig { num_experts: 4, active_top_k: 5 }
            .resolve_and_validate(256, 1024, true)
            .is_err());
        assert!(VirtualMoeConfig { num_experts: 4, active_top_k: 4 }
            .resolve_and_validate(256, 512, true)
            .is_err());
        assert_eq!(
            VirtualMoeConfig { num_experts: 4, active_top_k: 4 }
                .resolve_and_validate(256, 1024, true)
                .unwrap(),
            Some((4, 4, 256))
        );
    }
}
