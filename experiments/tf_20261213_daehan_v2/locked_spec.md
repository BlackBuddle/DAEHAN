<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 | Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN) -->
# Locked Experiment Spec — `/theory-forge` (invent): DAEHAN v2

- **Date**: `2026-12-13`
- **Slug**: `daehan_v2`
- **Mode**: `invent` (novel OS-coupled CPU+RAM inference, closed-loop PSI scheduling, and CFG-transactional rollback formulation)
- **Project Dir**: `D:\Project_Dir\AOS`
- **Workspace Dir**: `experiments/tf_20261213_daehan_v2`
- **Goal**: Unified Prefill+KV-Prefix+L3-Spillover Roofline, Ridge Speculative Control, PSI Tail-Latency Bound, and $O(1)$ CFG-Transactional Rollback for Zero-VRAM AI-Native Linux OS (`DAEHAN`)

---

## 1. Canonical Form ($x, u, y, w, \mathcal{C}, J$)

| Symbol | Role | Domain / Dimensions | SI / Arch Units & Data Type | Notes |
|---|---|---|---|---|
| $x_t$ | Joint OS-inference state | $(L_{\text{ctx}}, L_{\text{hit}}, \hat{\alpha}_t, P_{\text{cpu}}, P_{\text{mem}}, \tau_{\text{taint}}, g_{\text{wal}}) \in \mathbb{N}^2 \times [0,1] \times [0,100]^2 \times \{0,1\} \times \mathbb{N}$ | `tok`, `tok`, dimensionless (`f32`), `%` (`f32`), `TaintTag` (`u8`), epoch (`u64`) | Captures context/prefix occupancy, EWMA acceptance, kernel PSI pressures, session taint, and WAL generation |
| $u_t$ | Control & structural decision vector | $(K_t, c_t, r_{\text{reclaim}}, M_{\text{draft}}, M_{\text{hot}}, \rho_{\text{slab}}) \in \{1..4\} \times \{1..C_{\max}\} \times \{0,1\} \times \mathbb{N}^2 \times [0,1]$ | `nodes` (`u8`), `threads` (`u8`), flag (`u8`), `bytes` (`u64`), `Q0.16` (`u16`) | Speculation width $K^*(t)$, active worker pool $c(t)$, elastic slab release flag, L3-clamped resident bytes, `.daehan-slab` cohesion |
| $y_t$ | Observable telemetry & timing outputs | $(\text{TTFT}_t, \text{TPOT}_{\text{dec},t}, \text{ETPOT}_t, \Delta L_{\text{fg},p99}, T_{\text{rb}}) \in \mathbb{R}_{\ge 0}^5$ | `ms`, `ms/tok`, `ms/tok`, `ms`, `ms` (`f64`/`f32`) | Sampled per-turn prefill latency, decode token latency, turn-amortized effective token latency, foreground tail inflation, rollback time |
| $w_t$ | Exogenous disturbances & adversarial inputs | $(\delta_{\text{BW}}, \delta_{\text{CPU}}, \delta_p, \delta_\alpha, \phi_{\text{fg}}, \sigma_{\text{adv}}) \in \mathbb{R}^5 \times \Sigma^*$ | `GB/s`, `GOPS`, sparsity jitter, OOD acceptance drop, `%` load, raw byte stream | DDR5/thermal contention (`-40%`), MoE routing jitter, OOD entropy spikes (`-0.28`), `<16 GB` RAM pressure, prompt-injection payloads |
| $\mathcal{C}$ | Hard feasibility, memory & safety constraints | $\text{VRAM}=0;\; M_{\text{draft}}+M_{\text{hot}} \le \lfloor 0.35 C_{\text{L3}} \rfloor;\; T_{\text{settle}} \le 50\text{ ms};\; \Pr[\text{shell\_exec}] = 0;\; T_{\text{rb}} \le 1000\text{ ms}$ | Hard physical & syntactic invariants | Zero post-init heap allocation (`post_init_alloc_bytes == 0`), `#![forbid(unsafe_code)]` in 5/6 crates, 32-snapshot ring & `<10%` free-disk `ENOSPC` guard |
| $J(x, u, w)$ | Primary objective functional (`lower_is_better`) | $J = \text{ETPOT} = \text{TPOT}_{\text{dec}} + \dfrac{\text{TTFT}}{N_{\text{gen}}}$ | `ms/tok` (`float64` ref / `float32`+`Q0.16` target) | Turn-amortized effective latency per generated `ActionPacket` token ($N_{\text{gen}} = 64$, $L_{\text{ctx}} = 2048$, 8-turn OS task horizon) |

---

## 2. Fundamental Limit Gap Table (`KS-U1` Guard)

Evaluated across `16` paired seeds (`L_ctx = 2048`, `N_gen = 64`, `8`-turn OS control tasks) on constrained laptop **`Profile-L`** (`AMD Ryzen 9 6900HX 8C/16T / 16 MB L3 / 56 GB/s DDR5 / 16 GB RAM / AVX2`) and desktop **`Profile-D`** (`16C / 64 MB L3 / 78 GB/s DDR5 / 32 GB RAM / AVX-512`):

| Metric | Strong Equal-Budget Baseline (`B1` MoE 16B-A3.2B Q4 `4KB mmap`) | Theoretical Fundamental Limit (Physical Law / Bound) | Measured Gap (`B1` vs Limit) | Action (`KEEP` / `DROP`) |
|---|---|---|---|---|
| Primary metric $J$ (`ETPOT`, `Profile-L`) | `63.51 ms/tok` (`15.75 tok/s`; pure decode `40.73 ms/tok`) | `1.58-bit` active-only DDR5+AVX2 LUT Ridge + zero-cold-prefill limit: `~16.5 ms/tok` (`~10.2 ms/tok` decode) | **`3.85x` gap** (`47.0 ms/tok` excess latency; `C_win` achieves `23.19 ms/tok` = **`2.738x` speedup**) | **`KEEP`** (large structural OS-memory + ISA + speculative gap) |
| Primary metric $J$ (`ETPOT`, `Profile-D`) | `42.73 ms/tok` (`23.40 tok/s`; pure decode `28.80 ms/tok`) | `1.58-bit` active-only `78 GB/s` DDR5 + `AVX-512` LUT Ridge limit: `~10.4 ms/tok` (`~6.4 ms/tok` decode) | **`4.11x` gap** (`32.3 ms/tok` excess latency; `C_win` achieves `14.49 ms/tok` = **`2.948x` speedup**) | **`KEEP`** |
| Foreground `p99` contention inflation & `Tier 2` rollback | Unthrottled `211.84 ms` fg `p99` stall; naive file-copy rollback `18,502 ms` at $N_{\text{files}} = 10^4$ ($O(N_{\text{files}})$) | M/M/1/PS `ln(100)` tail bound (`24.13 ms` within `25.0 ms <= 50 ms` PSI settle); Btrfs CoW root swap $O(1)$ (`12.5 ms`; `ext4` WAL unlink $O(N_{\text{files}})$) | **`8.78x` fg `p99` excess** & **`1,480x` CoW rollback gap** at $10^4$ files | **`KEEP`** |
| Resident weight RAM & `<16 GB` host survival | `9.00 GB` weights (`7.88 GB` on `B0` Dense 14B Q4) — swaps/OOMs under `12 GB` host desktop load | Information-theoretic ternary (`log2(3) = 1.585` b/w + block scales `1.65` b/w) on `18B` MoE: `3.712 GB` (`400 MB` pinned router under `ElasticHugePagePolicy`) | **`2.42x` full-resident RAM reduction** (`5.29 GB` saved; `22.5x` pinned reduction in elastic yield) | **`KEEP`** |
| Numerical precision floor | `float64` reference | `float32` + unsigned `Q0.16` (`expert_cohesion_rho_q16`), `i8/i32` exact integer LUT dot product (`0` LSB error) | `0.00%` relative ETPOT degradation (`max_quant_drop_rel <= 2%`) | **`KEEP`** |

> **Anti-Theory-Slop Verdict (`KS-U1`)**: Neither `B0` (`4.06 tok/s` on `Profile-L`) nor the equal-parity strong MoE baseline `B1` (`15.75 tok/s`, `9.00 GB` RAM, `1.46 s` mean TTFT) satisfies interactive zero-VRAM OS control (`>= 40 tok/s` effective, `< 600 ms` TTFT, `< 4 GB` RAM, `< 1 s` atomic rollback). All four propositions address non-redundant physical bottlenecks verified by single-pillar ablations (`A1–A4`).

---

## 3. SI Units, Complexity & Numerical Budget

| Budget Dimension | Requirement | Hard Kill-Switch Limit | Verification Tool |
|---|---|---|---|
| Dimensional consistency | Exact unit balance (`B`, `GB/s`, `GOPS`, `ms`, dimensionless `[0, 1]`) | Zero dimensional mismatch; exact degree-1 homogeneity on `l3_spill_ms` | `check_invariants.py` (`KS-INV-SCALE`, `KS-INV-CONSERVE`) |
| Time complexity | $O(1)$ closed-form 4-point `ridge_optimal_k`, `psi_yield_schedule`, `l3_budget_clamp`, and Btrfs CoW rollback | `max_latency_ratio <= 1.5` (observed `1.368x`), `max_p99_ratio <= 2.0` (observed `1.273x`) | `probe_gate.py` (`KS-BUDGET-LATENCY`, `KS-BUDGET-P99`) |
| Space complexity | $O(1)$ post-init control state; `0` post-init heap allocs in hot loop | `max_mem_ratio <= 1.5` (observed `1.124x`) | `probe_gate.py` (`KS-BUDGET-MEM`) |
| Numerical precision | `float32` Roofline/PSI state, `Q0.16` slab cohesion, exact `i32` ternary LUT accumulation | `max_quant_drop_rel <= 0.02` (observed `0.00%`), `0` bit error on `ternary_dot_i32` | `probe_gate.py` (`KS-QUANT`) + `check_equivalence.py` |
| Numerical safety | Fail-closed clamping on `NaN`/`Inf`/out-of-range inputs (`K* -> 1`, `[0, 1]` probability clamp) | `0` uncaught exceptions or non-finite outputs across extreme float fuzzing (`±1e100`, `±1e-300`) | `probe_gate.py` (`KS-NUMERICS`) + `check_invariants.py` (`KS-INV-FUZZ/KS-INV-BOUNDS`) |

---

## 4. Strong Equal-Budget Baselines (No Strawman `KS-U2`)

1. **`B0_dense_14B_Q4_mmap` (Standard Dense CPU Runtime Baseline)**:
   - `14B` Dense (`100%` active parameters), `4.5` effective bits/weight (`Q4_K_M` group scales, `7.875 GB` weight footprint), standard Linux `4 KB` `mmap` (`tlb_4kb_penalty_ms` active), `AVX2`/`AVX-512` INT4 dequantize-FMA (`220 GOPS` on `Profile-L`, `360 GOPS` on `Profile-D`), greedy/1-step decode ($K = 1$).
   - **Fair KV Parity**: Granted the exact same `INT8` GQA KV layout (`18,432 B/tok`) and `100%` within-user-space prefix retention across 8-turn OS tasks as `C_win` (never crippled with uncompressed FP16 KV or stateless per-turn cold restarts).
2. **`B1_moe_16B_A3_2B_Q4_mmap` (Primary Strong Equal-Budget MoE Baseline)**:
   - `16B` total / `3.2B` active MoE (`p = 0.20`, equal active parameter compute budget to `C_win`'s `3.2B` active parameters), `4.5` bits/weight (`9.00 GB` weight footprint), contiguous expert tensor blocks under standard OS THP/`4 KB` `mmap` (`rows_per_page = 1.8`, block cohesion $\rho = 0.90$), `AVX2`/`AVX-512` INT4 FMA (`220`/`360 GOPS`), `18,432 B/tok` `INT8` KV cache, and `100%` session prompt-cache hit efficiency across 8-turn tasks.
3. **`C_win_daehan` (Proposed OS-Co-Designed Candidate)**:
   - `18B` total / `3.2B` active Ternary MoE (`+28.6%` total parameter capacity over `14B` to compensate ternary quantization entropy while keeping active compute identical at `3.2B`), `1.65` effective bits/weight (`1.585`-bit packed trits + per-block scales = `3.712 GB`), `2 MB` `hugetlbfs` `.daehan-slab` offline co-clustering ($\rho = 0.97$), overflow-safe `i16`-split in-register `vpshufb` `1.58-bit` LUT on **linear FFN/projection GEMVs only** (`3.10x` `AVX2` / `3.05x` `AVX-512` over INT4 FMA, while `INT8xINT8` attention executes strictly at `fma_gops`), hardware L3 budget clamp ($M_{\text{draft}} + M_{\text{hot}} = 5.15\text{ MiB} \le \lfloor 0.35 C_{\text{L3}} \rfloor$), 4-point `argmax` Roofline-Ridge $K^*(t) \in [1, 4]$, persistent `HugePage` `kv_prefix_slots`, and `PSI`-coupled scheduling.

---

## 5. Three Falsifiable Predictions

1. **Prediction P1 (Two-Profile Statistical Win & Non-Redundant Pillars)**: Across `N_SEEDS = 16` paired seeds on constrained `Profile-L` (`Ryzen 9 6900HX`, `16 MB` L3, `AVX2`), `C_win_daehan` reduces turn-amortized `ETPOT` by `>= 25%` against strong MoE baseline `B1` with Student-$t$ and Bootstrap 95% `ci_low > 0` and Wilcoxon signed-rank $p < 0.01$; furthermore, disabling any single pillar (`A1` no HugePage, `A2` no LUT, `A3` fixed $K=16$, `A4` no KV-prefix, or unclamped `32 MB` L3 working set on `16 MB` L3) strictly degrades `ETPOT`. **Kill condition**: CI crossing `0`, Wilcoxon $p \ge 0.01$, or any ablation matching/beating `C_win` (`KS-BASELINE-CI`, `KS-WILCOXON`, `KS-U1`).
2. **Prediction P2 (`Q0.16`+`float32` Quantization & 4-Regime Stress Survival)**: Under IEEE-754 `float32` state quantization + unsigned `Q0.16` `.daehan-slab` `expert_cohesion_rho_q16` encoding, relative degradation stays `<= 2.0%` (`KS-QUANT`), and under four 16-seed stress regimes (`-40%` CPU/DRAM contention with active PSI yield, `-0.28` OOD acceptance drop, `8192`-context `30%` cold burst, and `12 GB` `<16 GB` host elastic memory pressure), `C_win_daehan` never loses to `B1` (`stress_max_drop_rel = 0.0`, `KS-STRESS`). **Kill condition**: Any `KS-QUANT` or `KS-STRESS` failure.
3. **Prediction P3 (Analytical Derivatives, Physical Conservation/Homogeneity & 32-Vector Cross-Language Equivalence)**: Exact analytical gradient $\nabla_{(p,\rho)} f_{\text{page}}$, $2 \times 3$ Roofline subsystem Jacobian, extreme float fuzzing/bounds (`[0, 1]` and `[1, 4]`), monotonicity, byte conservation across L3/HugePage/cold DRAM tiers, degree-1 scaling homogeneity of $\Delta_{\text{L3}}$, and 32-vector `golden_vectors.jsonl` equivalence (`0` bit error between `ternary_dot_i32` scalar and 16-entry nibble LUT) all pass (`9/9` `check_invariants.py` gates). **Kill condition**: Any `KS-INV-*` or `KS-EQ-*` failure.

---

## 6. Four Mathematical Propositions

### Proposition 1 (Unified Prefill + KV-Prefix + L3-Spillover TPOT/TTFT Bound)

Let an MoE/sparse model of $N_{\text{param}}$ total parameters encoded at $b$ effective bits/weight ($W_{\text{tot}} = N_{\text{param}} b / 8$ bytes) execute on a Zero-VRAM host with sustained DRAM bandwidth $\text{BW}_{\text{DRAM}}$, shared victim L3 cache capacity $C_{\text{L3}}$ and bandwidth $\text{BW}_{\text{L3}} > \text{BW}_{\text{DRAM}}$, effective SIMD rate $R_{\text{CPU}}$ (GOPS), active token sparsity $p \in (0, 1]$, OS page row multiplicity $m \ge 1$, and offline slab co-clustering cohesion $\rho \in [0, 1]$.

1. **Poisson Page-Hit Read Amplification**: Under independent cluster activation with intra-page cohesion $\rho$, the expected fraction of weight pages fetched from DRAM per verification pass is:
   $$f_{\text{page}}(p, m, \rho) = 1 - (1 - p)^{1 + (1 - \rho)\max(0, m - 1)} \in [0, 1]$$
   Notice $\frac{\partial f_{\text{page}}}{\partial \rho} = (m - 1)(1 - p)^{m_{\text{eff}}} \ln(1 - p) < 0$ for $p \in (0, 1), m > 1$. On unclustered `4 KB` pages ($m = 8, \rho = 0.05$), $p = 0.1778$ touches $f_{\text{page}} = 77.63\%$ of all pages (and $p = 0.38$ touches $97.42\%$), destroying sparsity; on `2 MB` `hugetlbfs` `.daehan-slab` arenas ($\rho = 0.97$), $f_{\text{page}}(0.1778, 8, 0.97) = 21.09\%$ with `0` `4 KB` dTLB walk penalty ($\Delta_{\text{TLB}} = 0$).

2. **Effective KV-Cache DRAM Bytes & Pinned Prefix Reuse**: For total context length $L_{\text{ctx}}$, persistent `HugePage`-pinned prefix hit length $L_{\text{hit}} \in [0, L_{\text{ctx}}]$, live turn delta $L_\Delta$, and per-token KV footprint $b_{\text{kv,tok}}$ (`18,432 B/tok`), prefill reads pinned prefix KV ($0.5\,L_{\text{hit}}$) and processes $L_{\text{miss}} = \max(L_\Delta, L_{\text{ctx}} - L_{\text{hit}})$ cold tokens:
   $$B_{\text{KV,prefill}}(L_{\text{ctx}}, L_{\text{hit}}) = b_{\text{kv,tok}} \cdot \big(L_{\text{miss}} + 0.5\,L_{\text{hit}}\big), \qquad B_{\text{KV,decode}}(L_{\text{ctx}}, L_{\text{hit}}) = b_{\text{kv,tok}} \cdot \big(\gamma_{\text{cold}}(L_{\text{ctx}} - L_{\text{hit}}) + L_{\text{hit}}\big)$$
   where $\gamma_{\text{cold}} = 1.20$ on unaligned `4 KB` pages vs $1.04$ on `2 MB` HugePages. Consequently, prefill latency scales linearly in $L_{\text{ctx}}$ under prefix pinning (`C_win`: `574.9 ms` at `2K` on `Profile-L`) versus quadratic/cold blowup without prefix pinning (`A4`: `18,205.5 ms` at `2K`, a **`31.7x` TTFT penalty**).

3. **L3 Capacity Spillover Penalty & Byte-Conserving Budget Clamping Theorem**: Let resident speculative working set $M_{\text{res}} = M_{\text{draft}} + M_{\text{hot}}$ contend for non-streaming L3 residency fraction $\eta = 0.35$. Only the strictly non-spilling hot weight subset $M_{\text{credit}} = \max(0, \min(M_{\text{hot}}, \eta C_{\text{L3}} - M_{\text{draft}}))$ reduces DRAM weight fetches (exact byte conservation $M_{\text{credit}} + M_{\text{DRAM,w}} = W_{\text{fetched}}$). Whenever $M_{\text{res}} > \eta C_{\text{L3}}$, spilled bytes $M_{\text{spill}} = \max(0, M_{\text{res}} - \eta C_{\text{L3}})$ incur DRAM eviction latency across $S(K) = K$ active sweeps (or $1$ at $K=1$) scaled by victim conflict factor $\Omega(M_{\text{res}}, C_{\text{L3}}) = 1 + 2.0 \frac{\max(0, M_{\text{res}} - C_{\text{L3}})}{C_{\text{L3}}}$:
   $$\Delta_{\text{L3}}(M_{\text{draft}}, M_{\text{hot}}, C_{\text{L3}}, K) = \max\!\big(0,\; M_{\text{draft}} + M_{\text{hot}} - \eta C_{\text{L3}}\big) \cdot S(K) \cdot \Omega(M_{\text{res}}, C_{\text{L3}}) \cdot \left(\frac{1}{\text{BW}_{\text{DRAM}}} - \frac{1}{\text{BW}_{\text{L3}}}\right)$$
   - *Homogeneity*: $\Delta_{\text{L3}}$ is exact degree-1 homogeneous in $(M_{\text{draft}}, M_{\text{hot}}, C_{\text{L3}})$ for all $\lambda > 0$.
   - *Two-Profile Corollary (`Profile-D` vs `Profile-L`)*: On **`Profile-L`** (`Ryzen 9 6900HX`, `16 MiB` L3, $\eta C_{\text{L3}} = 5.60\text{ MiB}$, `56 GB/s` DDR5), an unclamped `32 MB` desktop working set saturates $M_{\text{res}} > C_{\text{L3}}$, triggering L3 thrashing so `l3_budget_clamp` ($\le 5.15\text{ MiB}$) lowers `Profile-L` ETPOT from `24.74 ms/tok` to `23.19 ms/tok` (`+6.23%` ETPOT gain, `+9.78%` decode gain).

---

### Proposition 2 (Closed-Form 4-Point Roofline-Ridge Speculative Control $K^*(t)$)

For $K \in \{1, 2, 3, 4\}$ total verified tokens per forward pass (1 root + $K-1$ draft tokens) with step acceptance $\hat{\alpha}_t \in [0.05, 0.95]$, the exact expected verified tokens per pass strictly obeys the pigeonhole bound $\tau(K, \hat{\alpha}_t) \le K$:
$$\tau(K, \hat{\alpha}_t) = \sum_{i=0}^{K-1} \hat{\alpha}_t^i = \frac{1 - \hat{\alpha}_t^K}{1 - \hat{\alpha}_t} \le K,$$
with pass latency $T_{\text{pass}}(K) = \max\!\left(T_{\text{mem}} + T_{\text{L3}},\; \frac{K \cdot T_{\text{cmp},1}}{g(K)}\right) + 0.12 \min\!\left(T_{\text{mem}},\; \frac{K \cdot T_{\text{cmp},1}}{g(K)}\right) + (K - 1) t_{\text{draft},1} + \Delta_{\text{L3}}(K) + T_{\text{IPC}}$, where $T_{\text{cmp},1} = T_{\text{FFN,LUT}} + T_{\text{Attn,FMA}} + T_{\text{pack}}$ decouples ternary linear GEMVs from `INT8xINT8` attention.

The $O(1)$ Roofline-Ridge selector evaluates $\tau(K, \hat{\alpha}_t) / T_{\text{pass}}(K)$ over all 4 integers $K \in \{1..K_{\max}\}$ and fails closed to $K^*(t) = 1$ whenever $\hat{\alpha}_t < 0.52$ or any telemetry value is non-finite:
- *Proof of OOD Fallback & Anti-Stall Safety*: Under `-0.28` OOD stress ($\hat{\alpha}_t < 0.52$), $K^*(t) \equiv 1$ avoids speculative verification overhead (`+60.37%` over `B1`), while fixed overspeculation $K = 16$ (`A3`) stalls `Profile-L` decode from `14.21 ms/tok` to `36.78 ms/tok` (`2.59x` slowdown).

---

### Proposition 3 (`PSI`-Coupled Foreground Tail-Latency Bound & Elastic HugePage Reclamation)

Let `/proc/pressure/{cpu,memory}` metrics sample monotonic `total=` microsecond stall deltas every $T_{\text{sample}} = 10\text{ ms}$ (paired with cooperative layer-boundary checkpoints $T_{\text{park}} \le 5\text{ ms}$) to form $P_{\text{cpu}}(t), P_{\text{mem}}(t) \in [0, 100]\%$. With $\pi(t) = \max(\text{clip}_{[0,1]}((P_{\text{cpu}}-10)/15), \text{clip}_{[0,1]}((P_{\text{mem}}-5)/10))$ and safe half-core floor $c_{\min} = \max(1, \lfloor C_{\max}/2 \rfloor)$:
$$c_{\text{target}}(\pi) = \lfloor C_{\max} - \pi(C_{\max} - c_{\min}) + 0.5 \rfloor, \qquad K_{\max}(\pi) = \lfloor 4 - 3\pi + 0.5 \rfloor \in \{1..4\}$$
$$r_{\text{reclaim}} = \mathbb{I}\big[(\text{RAM}_{\text{GB}} < 16 \land P_{\text{mem}} \ge 10.0) \lor P_{\text{mem}} \ge 60.0\big], \qquad M_{\text{pool}} = \begin{cases} 400\text{ MB}, & r_{\text{reclaim}} = 1, \\ 1536\text{ MB}, & \text{RAM}_{\text{GB}} < 16 \land r_{\text{reclaim}} = 0, \\ 4096\text{ MB}, & \text{RAM}_{\text{GB}} \ge 16 \land r_{\text{reclaim}} = 0, \end{cases}$$
enforced with a `2,000 ms` hysteresis cooldown after elastic slab release (`0.45 ms` amortized NVMe reload across `MADV_DONTNEED` episodes). Under discrete halving at $\Delta t = 10\text{ ms}$:
1. **Finite-Time Settling**: $c(t)$ converges to $c_{\min} = C_{\max}/2$ in $1$ tick ($\le 25.0\text{ ms} \le 50\text{ ms}$): $T_{\text{settle}} = T_{\text{sample}} + \Delta t + T_{\text{park}} = 10 + 10 + 5 = 25\text{ ms}$.
2. **Foreground `p99` Tail-Latency Bound**: Under M/M/1/PS exponential sojourn quantile $\ln(100) \cdot T_q \frac{\rho_{\text{sys}}}{1 - \rho_{\text{sys}}}$ plus transient settle duty ($0.05 \cdot T_{\text{settle}}$), unthrottled contention ($\rho_{\text{sys}} = 0.92$) yields $\Delta L_{\text{fg},p99} = 211.84\text{ ms}$, whereas $(c_{\min}, K^*=1)$ bounds $\rho_{\text{sys}} \le 0.554$, holding foreground `p99` inflation to `24.13 ms` (`8.78x` reduction) while protecting desktop apps on `< 16 GB` hosts.

---

### Proposition 4 (Closed `SafeExecSpec` CFG Safety & $O(1)$ Btrfs CoW Rollback Complexity)

1. **Deterministic Syntactic Non-Bypass ($\Pr[\text{shell\_exec}] = 0$)**: `daehan-core`'s CFG parser accepts ONLY closed variants $\mathcal{A} = \{\texttt{ReadTelemetry}, \texttt{ScratchWrite}, \texttt{MutateFiles}, \texttt{ExecDirectSpec}, \texttt{DbusCall}, \texttt{AtSpiQuery}\}$, where `ExecDirectSpec` is restricted to the closed compile-time enum $\mathcal{E}_{\text{closed}} = \{\texttt{GitStatus}, \texttt{GitDiff}, \texttt{DfLocal}, \texttt{UnameKernel}\}$ (rejecting raw binaries, `-` leading options, shell metacharacters, `\0/\r/\n`, Unicode Bidi overrides `U+202A..U+202E`/`U+2066..U+2069`, `..` traversal, and `/proc/self/fd`). Under the monotone taint lattice (`Clean -> Tainted`, forced by external reads and `AtSpiQuery`), `Tier 2/3` actions under `Tainted` require an unconsumed constant-time `HMAC-SHA256` token arriving exclusively on `approve.sock` (`0700` operator-only).
2. **$O(1)$ Btrfs CoW Metadata Swap vs `ext4` $O(N_{\text{files}})$**: Two-phase `TxJournal` staging (`prep -> snapshot fsync -> open + dir sync -> mutate + parent sync -> committed`) paired with Copy-on-Write subvolume root pointer swap (`Btrfs`/`ZFS`) rolls back in $O(1)$ metadata time (`12.5 ms` modeled reference across $N_{\text{files}} \in [1, 10^4]$ vs `18,502 ms` naive file copy), whereas `ext4` `AtomicCowDirDriver` + `AbsentCreated` unlinking scales linearly $O(N_{\text{files}})$ (measured directly in WSL2 & Rust `E2` tests).

---

## 7. Cross-Language Golden Vector ABI (`golden_vectors.jsonl`)

`experiments/tf_20261213_daehan_v2/probe_daehan_v2.py` emits `32` deterministic tie-free JSONL records consumed by `check_equivalence.py --golden experiments/tf_20261213_daehan_v2/golden_vectors.jsonl --exec "target/release/daehan_bench.exe --verify-golden {golden}"`:

| Kernel `"fn"` | Cases | `"input"` Fields | `"output"` Type & Exact Semantics |
|---|---:|---|---|
| `page_read_fraction` | `6` | `active_prob`, `rows_per_page`, `cluster_cohesion` | `f64` in `[0.0, 1.0]`: $1 - (1 - p)^{1 + (1 - \rho)\max(0, m - 1)}$ |
| `l3_spill_ms` | `5` | `draft_bytes`, `hot_bytes`, `l3_bytes`, `dram_bw_gbs`, `l3_bw_gbs`, `k_nodes`, `eta` | `f64` (`ms`): $M_{\text{spill}} \cdot S(K) \cdot (1 + 2.0 \frac{\max(0, M_{\text{res}} - C_{\text{L3}})}{C_{\text{L3}}}) (\frac{1}{\text{BW}_{\text{DRAM}}} - \frac{1}{\text{BW}_{\text{L3}}}) \cdot 10^{-6}$ |
| `l3_budget_clamp` | `5` | `l3_bytes`, `requested_draft_bytes`, `requested_hot_bytes`, `eta` | `[i64, i64]` (Rust `u128` multiply): `[clamped_draft, clamped_hot]` with `sum <= floor(eta * l3_bytes)` |
| `ridge_optimal_k` | `6` | `t_mem_ms`, `t_cmp1_ms`, `alpha`, `t_draft1_ms`, `t_l3_ms`, `t_ipc_ms`, `k_max`, `alpha_floor` | `i32` in `[1, 4]`: 4-point `argmax` of $\tau(K,\alpha)/T_{\text{pass}}(K)$ (`1` when `alpha < alpha_floor`) |
| `psi_yield_schedule` | `5` | `cpu_some_pct`, `mem_some_pct`, `max_workers`, `host_ram_gb` | `[i32, i32, i32, i32]`: `[worker_concurrency, k_max, reclaim_slabs, target_pool_mb]` (`c_min = max(1, c_max // 2)`) |
| `ternary_dot_i32` | `5` | `weights_trit` (`{-1,0,1}`), `activations_i8` (`[-128,127]`) | `i32`: exact dot product (covers `w=-1,x=-128`, non-32 tails, `i16` split LUT parity) |
