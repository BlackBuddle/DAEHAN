<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 | Copyright (c) 2026 BlackBuddle -->
# Locked Experiment Spec — `/theory-forge` (apply)

- **Date**: `2027-01-01` | **Slug**: `w7_virtual_moe` | **Mode**: `apply`
- **Project Dir**: `D:\Project_Dir\AOS-wt-w7b` | **Workspace Dir**: `experiments/tf_w7_virtual_moe`
- **Goal**: Dense FFN cosine-clustered Virtual-MoE permutation equivalence (`top_k = K` 0-ULP lossless invariant) and sparse cone-routing falsification (`top_k = K/2, 3K/4`).

## 1. Canonical Form ($x, u, y, w, \mathcal{C}, J$)

| Symbol | Role | Domain / Dimensions | Units / Data Type | Notes |
|---|---|---|---|---|
| $x$ | Hidden activation input | $\mathbb{R}^{H}$ | `f32` / `f64` | Post-attention normalized hidden state |
| $u$ | Permutation $P \in S_I$ & routing top-$M$ | $S_I \times \{1,\dots,K\}^M$ | `usize`, `u16` | Balanced cosine-clustered partition of $W_{\text{gate}}$ rows into $K$ equal experts + $[K, H]$ unit centroids |
| $y$ | FFN output / next-token logit distribution | $\mathbb{R}^{H}$, $\Delta^{V-1}$ | `f32`, nats | Exact Dense FFN reference vs Virtual-MoE sum |
| $w$ | Disturbance / stress regime | Isotropic weights, activation shift | `f32` | Tests unstructured Dense FFNs (`isotropic=True`) and `+0.25` distribution shift |
| $\mathcal{C}$ | Hard feasible & safety constraints | `top_k == K` $\implies$ `0-ULP`, sparse KLD `< 0.10` | Hard bounds | `I % K == 0`, `H % 256 == 0`, `(I/K) % 256 == 0` for `DHSLAB02 Q4FF` |
| $J(x, u, w)$ | Primary objective functional | Output KLD (nats) & MSE (`lower is better`) | nats / $L_2^2$ | Paired against equal-size random-slicing baseline over `N = 12` seeds |

## 2. Fundamental Limit Gap Table (`KS-U1` Guard)

| Metric | Random-Slice Baseline | Fundamental Limit | Measured Gap | Action |
|---|---|---|---|---|
| `top_k = K` Exact Identity | `0-ULP` (any bijection $P$) | `0-ULP` exact sum | `0` | `KEEP` (default lossless Virtual-MoE) |
| Sparse `top_k = K/2` KLD (clustered) | `0.0944` nats | `0.0` nats (full Dense) | `-77.12%` (`0.0216` nats) | `KEEP` as opt-in (`Wilcoxon p=0.000244`) |
| Sparse `top_k = 3K/4` KLD (clustered) | `0.0387` nats | `0.0` nats (full Dense) | `-74.84%` (`0.0097` nats) | `KEEP` as opt-in (`Wilcoxon p=0.000244`) |
| Sparse `top_k < K` KLD (isotropic stress) | `0.4326` (`K/2`) / `0.1947` (`3K/4`) | ETHOS ceiling `< 0.10` nats | `0.3461` (`K/2`) / `0.1555` (`3K/4`) | **`REJECT` universal default**; keep `top_k == K` default |

## 3. Three Falsifiable Predictions & Results

1. **P1 (Lossless `top_k = K` Invariant)**: Balanced permutation $P$ applied identically to `W_gate` rows, `W_up` rows, and `W_down` columns yields `0-ULP` `f32` equivalence (`max_f64_abs_err = 2.22e-16`, `max_f32_ulp_diff = 0`). **Result**: `PASS`.
2. **P2 (Relative Superiority of Cosine Clustering vs Random Slicing)**: Across `N = 12` paired seeds, cosine-clustered `P` beats random slicing on KLD with `Wilcoxon p < 0.05` (`p_one_sided = 0.000244`, `+77.12%` at `K/2`, `+74.84%` at `3K/4`), `0.00%` `f32` quant drop, and latency ratio `<= 1.12x`. **Result**: `probe_gate.py PASS`.
3. **P3 (Universal Default ETHOS `KLD < 0.10` Survival on Isotropic Dense FFNs)**: On unstructured isotropic weights, sparse `top_k < K` breaches the ETHOS `0.10` KLD ceiling (`0.3461` at `K/2`, `0.1555` at `3K/4`). **Result**: **`REJECT` for default enabling** — sparse `top_k < K` remains strictly opt-in (`--virtual-moe-topk <M>`), while default `--virtual-moe-experts K` uses lossless `top_k = K`.
