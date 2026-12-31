<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
<!-- Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN) -->
# Candidate Formulations, Ablations & Complexity-Adjusted ROI — `general_90tps` (`retry = 1/1`)

All candidates respect **Decomposition Option `A1`** (`ETHOS.md` Clauses 8–10): pure elastic VRAM policy, `W-TinyLFU` decay/admission, fail-closed Online Ridge gating, and `Q24.40` fixed-point math live in `daehan-core` (`0` OS/CUDA FFI, `#![forbid(unsafe_code)]`), GPU `64 MiB` sub-arena chunks (`28` global `VQFF` slots/chunk at exact `2,371,840 B`/expert) and 2D multi-expert PTX live in `daehan-cortex-gpu`, and multi-token union-expert `AVX-512` cold sweeps live in `daehan-slab`.

---

## 1. Candidate & Baseline Lineup

### `Legacy_65209b9` (Reference Production Anchor — Diagnostic Only, Not Used as `B0` Gate Baseline)
- **VRAM Policy**: Monolithic single `cuMemAlloc` capped by hardcoded `(2,880 MiB, 320 MiB)` (`crates/daehand/src/inference.rs#L567`), yielding `31 × 40 = 1,240` dynamic `VQFF` slots (`2,804.8 MiB`) on top of `640` static `.daehan-hot` experts (`1,880` resident total). Cannot shrink during turns (**`900` OOM events** under `+1.5 GiB` desktop spike on `12 GiB`) and under-utilizes `24–48 GiB` GPUs (`2,880 MiB << 22.62 GiB` full cold table).
- **Cache Eviction & Reduction**: Undecayed cumulative `u32` LFU (`route_hits.saturating_add(1)` in `hot_kernels.rs#L3570`) + non-associative `f32` GPU-then-CPU summation.
- **Dispatch**: `M=1`, `40 × 9 KiB` DtoH syncs (`9.90 ms` spine), `3` separate `cuLaunchKernel` calls/hit (`0.0223 ms`/hit), `0.0740 ms`/cold miss -> **`20.006 ms/tok` (`49.98 tok/s`)** calibrated to `daehan-4070s` `E3` (`19.87 ms/tok`, `50.33 tok/s`).

### `B0` (`B0_equal_budget_elastic_lru_m1` — Fair Equal-Budget Simple Baseline)
- **VRAM Policy (Identical to `C1`/`C2`)**: Pure `daehan-core` proportional headroom floor:
  $$F_{\text{floor}}(V_{\text{total}}) = \begin{cases} 0 & V_{\text{total}} = 0 \\ \max\!\left(\lceil 0.12 \, V_{\text{total}} \rceil,\; 768\text{ MiB}\right) & V_{\text{total}} > 0 \end{cases}$$
  with `GlobalChunkedExpertCache` partitioned into $C_t \in [0..362]$ global sub-arena chunks of `64 MiB` (`28` `(layer, expert)` slots/chunk at `2,371,840 B`/expert, `98.96%` chunk utilization; never collapsing to `0` when $C_t = 1$) on top of the static `.daehan-hot` tier (`16`/L on `>= 12 GiB`, `8`/L on `8 GiB`, `0` on `0 GiB`). Releases $\Delta C_t = \lceil (F_{\text{floor}} - V_{\text{free},t}) / 64\text{ MiB} \rceil$ chunks via `cuMemFree` within `1` turn (`0` OOM) and expands by `1..4` chunks/turn when $V_{\text{free},t} \ge F_{\text{floor}} + 128\text{ MiB}$.
- **Cache Eviction & Reduction**: Global recency-ordered `LRU` with identical `12` uploads/token round-robin layer cursor (`start_l = (token_step_idx * 7) % 40`) + `f32` tier summation (`20.424 ms/tok` = `48.96 tok/s`, `0` OOM).
- **Dispatch**: Current `M=1` per-expert 1D PTX launches (`0.0223 ms`/hit) + `9.90 ms` spine.

### `C1` (`C1_fused2d_wtinylfu_q24_40_m1` — Single-Token `M=1` Structural Ceiling)
1. **Elastic `64 MiB`-Chunked Global `W-TinyLFU` Cache (`Clause 8 + Clause 9`)**:
   - Shared global pool `cap_global = min(max_cold, C_t * 28)` across all `40` layers with 1-bit Doorkeeper warmup and single-cycle bitwise halving (`c >>= 1`, reset Doorkeeper) every **`W = max(512, 8 * cap_global)`** routing events.
   - **Round-Robin Layer Promotion Cursor (`N1`)**: Scans `l_idx = ((token_step_idx * 7) + offset) % 40` per committed token so the `12`-upload/token PCIe budget never starves layers `12..39`.
   - **Single Canonical Admission Predicate (`wtinylfu_should_admit`)**: Used identically across simulator, `golden_vectors.jsonl`, `get_invariants()`, and Rust `daehan-core`:
     $$\text{admit}(e^*, v) \iff \text{empty slot} \;\lor\; \text{eff\_freq}(e^*) > \text{eff\_freq}(v), \qquad \text{eff\_freq}(e) = c_e + \text{doorkeeper}_e$$
     Rejects 1-hit scan noise (`1 > 1` is `False`) while repeat working-set candidates (`>= 2`) evict aged stale-topic victims (`<= 1`) and dead victims (`0`). Outperforms BOTH undecayed `LFU` (`76.04% / 64.82%`) and `B0_LRU` (`81.37% / 77.68%`) on `three_topic_shift_code_kr_gui` (**`82.32% / 78.49%`** overall/post-shift).
2. **Per-Term `±2^19`-Clamped `Q24.40` `i64` Strictly Associative Cross-Tier Accumulation (`Clause 9`)**:
   - Converts each weighted expert term $u_{e,i} = w_e \cdot y_{e,i}$ at entry via `f32_to_q24_40`: non-finite (`NaN`/`±Inf`) maps to `(0, clamped=True)`; finite values clamp to $\pm R_{\text{term}} = \pm 2^{19} = \pm 524,288.0$ (`±1 << 59` LSB, incrementing `clamp_count`):
     $$q_{e,i} = \operatorname{round\_ties\_even}\!\left(\operatorname{clamp}\!\left(u_{e,i},\; -2^{19},\; +2^{19}\right) \cdot 2^{40}\right) \in [-2^{59},\; +2^{59}]$$
   - Because summing up to `Q24_40_MAX_TERMS = 15` terms (`1` shared + `8` routed + residual + `DHSLEEP1` micro-expert) satisfies **`15 * 2^59 < 2^63 - 1 = i64::MAX`**, exact signed `i64` addition (`add.s64` PTX / `i64` Rust) **NEVER overflows intermediate accumulators** and achieves **`0 LSB` permutation drift** across ALL splits even on extreme mixed-sign outliers (`[+1e9, +1e9, -1e9, +1e7, -1e7, ...]`).
3. **GPU Router Top-K (`16 B` Mask DtoH) & Per-Layer 2D Fused Multi-Expert `VQ165/I8` PTX (`Clause 10`, `M=1`)**:
   - Eliminates `40 × 9 KiB` syncs (`spine_ms = 5.55 ms`) and dispatches **1** 2D launch/layer (`0.0080 ms` launch + `0.0058 ms`/unique GPU expert + `0.0014 ms`/FMA).
   - **Structural Ceiling**: Reaches **`13.319 ms/tok` (`75.08 tok/s`, `+34.79%` over `B0`)** on `daehan-4070s` `12 GiB` — confirming single-token `M=1` cannot cross `90+ tok/s`.
   - **Optional Phase 2 PTX Optimization (`N2`)**: Intra-layer Gated DeltaNet PTX kernel fusion (`Conv1D + SiLU + rank-1 state update + query proj` across the `30` DeltaNet layers) is an orthogonal Phase 2 spine reduction that further lowers both `C1` and `C2` latency without changing `daehan-core` contracts.

### `C2` (`C2_fused2d_wtinylfu_q24_40_online_ridge_m1_4` — Primary `90+ tok/s` Candidate)
Builds strictly on `C1` with four orthogonal, zero-weight, lossless extensions:
1. **Causal Weight-Free Suffix-Automaton (`SAM`) Drafter (`0 B` Weights, `256 KiB` Ring)**: Queries longest causal suffix over prefix $[1..t]$ ($L_{\text{suffix},t} \ge 2$) and proposes $K = M_t - 1 \in \{1, 3\}$ drafts with zero future peeking.
2. **`M \in \{1, 2, 4\}` Batched 2D PTX & `daehan-slab` Union-Expert `AVX-512` Sweep**: Reads `508 MiB` `DHHOT002+LmHead` once and sweeps each unique `2,371,840 B` cold miss in $\mathcal{U}_{\text{miss},l} = \bigcup_{m=1}^{M_t} E_{\text{miss},l}(m)$ once from DDR4 (`0.0740 ms`/unique miss + `0.0035 ms`/extra token eval).
3. **Zero-Copy Dual-Slot `DeltaNet` Recurrent State Commit/Rollback (`2 × 63 MiB + 2.81 MiB` factors)**: Anchor $m=1$ updates `slot[active]` in-place; drafts $m=2..M_t$ stream into `slot[staging]`. Commit takes `O(1)` no-op ($\tau=1$), `O(1)` index swap ($\tau=M_t$), or exact rank-1 factor commit ($1 < \tau < M_t$, `0.0` drift).
4. **Fail-Closed Causal Online Ridge (`RLS`) Step-Efficiency Gate & 2-Streak Fast Backoff**:
   - **Fail-Closed Guard (`B2`)**: Checks `isfinite(...)` on ALL inputs (`suffix_len`, `avail_drafts`, `top1_margin`, `h_gpu`, `vram_pressure`, `step_wcet_ms`) and internal state (`w`, `p_mat`, `alpha_ema`, `gamma_margin`) **BEFORE** any `max`/`min` comparison, immediately returning `(M=1, 0.0, [])` on any `NaN`/`Inf`.
   - **2-Consecutive-Zero-Acceptance Fast Backoff (`M2`)**: Whenever `consec_zero_accept >= 2`, clamps $M_t = 1$ until a zero-cost causal shadow draft matches (`shadow_alpha == 1.0`), bounding `Code -> Repeating-2gram Korean Prose` cliff overshoot to **`<= 2` steps** (`12 GB` and `48 GB`) and repeating-2gram `alpha = 0` overhead to **`+0.55%`** vs `C1`.
   - **Causal Hit-Rate & Interactive WCET Guard**: Evaluates $\widehat{J}_t(M) = \widehat{\Delta t}(M, \tilde{h}_{\text{gpu},t}) / \hat{\tau}(M)$ using asymmetric fast-attack causal hit estimate $\tilde{h}_{\text{gpu},t} = \min(\bar{h}_{\text{ema},t},\; 0.5\bar{h}_{\text{ema},t} + 0.5 h_{t-1})$ and interactive `STEP_WCET_MS = 28.0 ms` (`84.0 ms` on `0 GiB`), selecting $M_t \in \{2,4\}$ only if $\widehat{J}_t(M_t) \le \widehat{J}_t(1) / 1.04$.

### Ablation `C2_fixed_M4` (Un-gated Always `M=4`)
- Disables Online Ridge gating and $L_{\text{suffix}} \ge 2$ clamping ($M_t \equiv 4$). Suffers **`+107.33%` throughput inversion** (`27.863 ms/tok` vs `C1` `13.439 ms/tok`) on repeating-2gram $\alpha = 0$ Korean prose -> **`REJECT`**.

---

## 2. Complexity-Adjusted ROI Classification (`falsification-protocol.md` Section 3, `N3` Honest Footprint)

| Candidate | Realistic Phase 2 Footprint (`Rust + PTX LOC`) | New External Deps | Sensitive Params | Measured `ci_low` Gain vs `B0` ($\Delta J_{\text{rel,low}}$) | Hard Invariants Unlocked | Complexity Tier & Gate Ruling |
|---|---|---|---|---|---|---|
| **`C1`** (`M=1` 2D PTX + Global `W-TinyLFU` + `Q24.40`) | `~185 LOC` (`daehan-core` `70` + `daehan-cortex-gpu` `80` + `daehan-slab` `35`) | `0` | `1` (`W = max(512, 8 * cap)` self-scaled) | **`+34.79%`** (`13.319 ms/tok` = `75.08 tok/s` `< 90 tok/s`) | `0` OOM (`64 MiB` chunks) + `0 LSB` `Q24.40` drift (incl. `±1e9` outliers) | **Tier 2 — Bounded Module** (Safe `M=1` conservative fallback `Option B`) |
| **`C2`** (`C1` + SAM + Union `AVX-512` + Dual-Slot `DeltaNet` + Fail-Closed Online Ridge `M=1..4`) | **`~380–450 LOC`** (`daehan-core` `~140` + `daehan-cortex-gpu` `~165` + `daehan-slab` `~95–145`; each crate stays `<= 165 LOC` bounded) | `0` | `2` ($\lambda_0 = 1.0$, $\gamma_{\text{margin}} = 1.04$, self-calibrating RLS + 2-streak `M=1` circuit breaker) | **`+49.83%` `ci_low` / `+50.00%` mean** (`+50.02%` unseen seeds `100..107`; crosses **`97.92 tok/s > 90+ tok/s`**) | Unlocks `90+ tok/s` on `12 GiB` WITH `100%` lossless greedy parity, `0` OOM, `0 LSB` `Q24.40` drift, and $\alpha = 0$ non-inversion (`+0.55%`) | **Strong Production Win (`> 50%` latency cut, `2.5×` above Tier-3 `20%` floor; per-crate Tier-2 bounded / coordinated multi-adapter Stage 4 `A/B` User Gate — Recommended `Option A`)** |
| **`C2_fixed_M4`** (Un-gated `M=4`) | `~310 LOC` | `0` | `0` | **INVERTS (`+107.33%` slower vs `C1`) on repeating-2gram $\alpha = 0$ prose** | Violates Anti-Slop Rule 1 (Single-Point Regime Win) | **`REJECT` (Killed by Anti-Slop Rule 1 & $\alpha = 0$ stress)** |
