<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
<!-- Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN) -->
# Theory Forge Locked Problem Specification — `general_90tps` (`retry = 1/1`)

- **Slug**: `general_90tps`
- **Mode**: `apply` (`ETHOS.md` Clauses 8–10, Decomposition Option `A1`, Stage 3 Refinement `retry = 1/1` resolving Judge `B1–B3`, `M1–M3`, `N1–N3`)
- **Project Dir**: `D:\Project_Dir\AOS` (`HEAD = 65209b9`)
- **Workspace Dir**: `D:\Project_Dir\AOS\experiments\tf_20261215_general_90tps`
- **Goal**: Universal `0–48 GB` proportional-headroom `64 MiB`-chunked global `W-TinyLFU` cache (`2,371,840 B` exact `VQFF` layout, `28` global slots/chunk), per-term `±2^19`-clamped `Q24.40` strictly associative determinism, 2D fused MoE PTX, and fail-closed online-Ridge adaptive `M=1..4` lossless verification breaking `90+ tok/s` (`<= 11.11 ms/tok`) on `daehan-4070s`.

---

## 1. Canonical Form ($x, u, y, w, \mathcal{C}, J$)

| Symbol | Role | Domain / Dimensions | SI Units / Data Type | Notes |
|---|---|---|---|---|
| $x_t$ | Heterogeneous decode runtime state | $(C_t, \mathbf{c}_t, \mathbf{d}_t, S_t^{\text{active}}, S_t^{\text{staging}}, \mathcal{A}_t, \Theta_t)$ | Bytes / `u16` counters + `1`-bit Doorkeeper / `f32` `2×63 MiB` DeltaNet / `f32` Ridge `(5×5)` | `64 MiB` active GPU chunks $C_t \in [0..362]$ (`28` global `(layer, expert)` slots/chunk on top of `.daehan-hot` static hot tier), global `W-TinyLFU` frequencies $\mathbf{c}_t \in \mathbb{N}^{40\times 256}$ (`W = max(512, 8 * cap_global)`), dual-slot `30L` DeltaNet state, causal suffix automaton $\mathcal{A}_t$, RLS state $\Theta_t$ with 2-streak backoff counter. |
| $u_t$ | Pure `daehan-core` per-step control action | $(\Delta C_t, \mathcal{P}_t, M_t) \in \mathbb{Z} \times 2^{[40]\times[256]} \times \{1,2,4\}$ | Chunks (`64 MiB`) / round-robin slot ops / batch width `[tokens]` | Elastic chunk resize $\Delta C_t$, round-robin `W-TinyLFU` admissions/evictions $\mathcal{P}_t$ (`start_l = (token_step_idx * 7) % 40`), and verification batch width $M_t \in \{1,2,4\}$ (`1` committed anchor + $M_t-1$ suffix drafts). |
| $y_t$ | Causal runtime telemetry & verified output | $(V_{\text{free},t}, h_{\text{gpu},t}, L_{\text{suffix},t}, m_{\text{top1},t}, \tau_t, \mathbf{h}^{\text{Q24.40}}_t)$ | `[B]`, `[1]`, `[tokens]`, `[1]`, `[tokens]`, `i64` (`Q24.40`) | Strictly causal observations: free VRAM bytes, asymmetric fast-attack GPU hit rate, suffix match depth, top-1 logit margin, accepted tokens $\tau_t \in [1..M_t]$, exact `i64` associative `Q24.40` hidden sum (`clamp_count` telemetry). |
| $w_t$ | Non-stationary workload & multi-tenant disturbances | $(V_{\text{ext},t}, \text{topic}_t, H_{\text{ent},t}, V_{\text{total}})$ | `[B]`, categorical regime, `[bits/tok]`, `0..48 GiB` | External Wayland/browser VRAM spikes (`+1.5 GiB`), abrupt 3-topic routing shifts (`Code -> Repeating-2gram Korean Prose -> GUI <tool_call>`), $\alpha = 0$ repeating-2gram cliffs (`L_suffix >= 2`), host VRAM diversity (`0, 8, 12, 24, 48 GiB`). |
| $\mathcal{C}$ | Hard feasible, safety & determinism constraints | $F_t \ge \max(0.12 V_{\text{total}}, 768\text{ MiB})$ (for $V_{\text{total}}>0$); $\text{OOM}=0$; $\varepsilon_{\text{Q24.40}}=0\text{ LSB}$; $\text{tok}_{M_t} \equiv \text{tok}_{M=1}$; $\Delta t_{\text{wcet}} = 28.0\text{ ms}$ | `[B]`, count `0`, `0 LSB`, `100%` greedy parity, `[ms]` | Zero hardcoded VRAM byte caps, `1`-turn `64 MiB` chunk release on spike, per-term `±2^19` clamped associative `Q24.40` (`0 LSB` even under `±1e9` outliers), fail-closed `NaN`/`Inf` clamp to `M=1` before any `max`/`min`, $\alpha \to 0$ non-inversion (`<= 2%` vs `C1`, `<= 2` cliff steps). |
| $J(x, u, w)$ | Primary objective functional | $J = \frac{\sum_t \Delta t_{\text{step}}(x_t, u_t, w_t)}{\sum_t \tau_t} \times 10^3$ (`higher_is_better = false`) | `ms / accepted_token` (`ms/tok`) | Target SLA on `daehan-4070s` (`12 GiB` mixed 3-phase workload): $J \le 11.11\text{ ms/tok}$ (`>= 90.0 tok/s`). |

---

## 2. Exact Physical Byte Layout & Fundamental Limit Gap Table (`KS-U1` Guard)

Calibrated to exact `ColdExpertVqFfnHeader::canonical_layout(2048, 512)` in `crates/daehan-contract/src/hot_format.rs#L33-L40, #L530-L625` running `Qwen/Qwen3.6-35B-A3B` (`40L` [`30` Gated DeltaNet + `10` Full-Attn], `256E Top-8 + 1 shared`, `d_model=2048`, `d_ff=512`) on `daehan-4070s` (`RTX 4070 SUPER 12 GiB`, `504 GB/s` GDDR6X [`~410 GB/s` eff] + 8-core `AVX-512` `35.2 GB/s` sustained / `45.4 GB/s` peak DDR4):
- **Single Cold Expert (`VQFF`)**: `gate` (`512 × 1,536 = 786,432 B`) + `up` (`786,432 B`) + `down` (`2,048 × 384 = 786,432 B`) + `3 × 64 B` codebooks + `(512+512+2,048) × 4 B` scales + `64 B` header = **`2,371,840 B` (`2.262 MiB`)**.
- **Full `40 × 256` Routed Expert Table**: `10,240 × 2,371,840 B = 24,287,641,600 B` (**`22.62 GiB`**).
- **`64 MiB` Global Sub-Arena Chunk (`67,108,864 B`)**: **`28` global `(layer, expert)` slots/chunk** (`98.96%` chunk utilization; `362` chunks cover `100.0%` of all `10,240` experts on `48 GiB`).
- **Pre-Resident `.daehan-hot` (`DHHOT002`) Tier**: `508 MiB` spine + `LmHead` + static `HotExpert` tier (`16`/layer = `640` slots on `>= 12 GiB` yielding `17.87%` base hit rate calibrated to `~18.2%` `ce2e945`; `8`/layer = `320` on `8 GiB`; `0` on `0 GiB`).
- **Strictly Monotonic Per-Expert Cost Hierarchy**: `t_cpu_miss` (`2.37184 MB / 35.2 GB/s + 0.0066 ms LUT = 0.0740 ms`) **`>`** `t_gpu_hit_B0` (`0.0165 ms` 3× `cuLaunchKernel` + `0.0058 ms` GDDR6X = `0.0223 ms`) **`>`** `t_gpu_hit_C1` (`0.0058 ms` GDDR6X + `0.0014 ms` FMA = `0.0072 ms` inside a single `0.0080 ms` 2D PTX launch).
- **`0 GiB` CPU-Only DDR4 Physical Lower Bound**: `M=1` reads `~1.68 GB` (`>= 37.0 ms` @ `45.4 GB/s` peak -> measured `B0 = 47.08 ms/tok`, `C1 = 46.00 ms/tok`); `M=1..4` union batching (`> 16.5 ms/tok` theoretical `M=4` peak bound -> measured `C2 = 28.97 ms/tok`).

| Metric | Measured `HEAD=65209b9` / Equal-Budget `B0` | Theoretical Fundamental Limit ($J_{\lim}$, Roofline Law) | Measured Gap | Action (`KEEP` / `DROP`) |
|---|---|---|---|---|
| Primary metric $J$ (`ms/tok`, mixed 3-phase `12 GiB`) | `20.006 ms/tok` (`49.98 tok/s`, `Legacy` twin vs `19.87 ms/tok` `E3`) / `20.424 ms/tok` (`48.96 tok/s`, `B0`) | `M=1` hybrid roofline (`79%` hit -> `1.68` miss/L): $\frac{0.667\text{ GB}}{435\text{ GB/s}} + 40 \cdot \frac{1.68 \cdot 2.372\text{ MB}}{35.2\text{ GB/s}} \approx 6.06\text{ ms/tok}$; `M=4` union-batch roofline ($\bar{\tau} \approx 2.4$): **`~3.75 ms/tok`** | **`70%–82%` structural headroom** (`B0` wastes `~7.1 ms/tok` in serialized per-expert launches + `40 × 9 KiB` syncs, and `C1` `M=1` saturates at `13.319 ms/tok` = `75.08 tok/s` `< 90 tok/s` SLA) | **`KEEP`** (Both 2D MoE fusion AND gated `M=1..4` verification are structurally required to cross `<= 11.11 ms/tok`) |
| Tail step latency (`p99_step_ms`) | `30.57 ms` mean / `30.82 ms` `p99-of-p99` (`B0`) | `max_p99_ratio <= 1.20x` (`STEP_WCET_MS = 28.0 ms` dGPU / `84.0 ms` CPU-only) | `C1 = 25.69 ms` (`0.841x` mean, `0.847x` gate); `C2 = 34.27 ms` (`1.121x` mean) / `35.48 ms` (`1.151x` gate `<= 1.20x`) | **`KEEP`** |
| Peak engine memory (`VRAM + State`) | `7,956,584 KiB` (`7,770.1 MiB`: `5,850 MiB` static + `1,920 MiB` 30-chunk sub-arena) | `<= 1.15x` baseline (`+66.06 MiB` in `C2` for staging `63 MiB` DeltaNet + `2.81 MiB` factors + `256 KiB` SAM = `1.009x`) | `+0.85%` (`<< 15%` cap) | **`KEEP`** |
| Cross-tier & quantization precision | `f32` non-associative tier sum (`147` drifted splits, max `1.22e-4`) | Per-term `±2^19` (`±1<<59`) clamped `Q24.40` `i64` (`15 × 2^59 < i64::MAX` -> **`0 LSB`** drift even on `±1e9` outliers) + `f32` RLS (`<= 2%` drop) | `0.0` drift (`0 LSB`), `+0.00%` `f32` quant drop | **`KEEP`** |

---

## 3. SI Units, Complexity & Numerical Budget

| Budget Dimension | Requirement | Hard Kill-Switch Limit | Verification Tool |
|---|---|---|---|
| Dimensional consistency | Bytes `[B]`, bandwidth `[B/s]`, latency `[ms]`, dimensionless `[1]` inside `RLS` / thresholds | Zero dimensional mismatch; `degree=1.0` linear scaling on `2.37184 MB` byte/bandwidth laws & inner products | `check_invariants.py` (`KS-INV-SCALE`) |
| Time complexity | `O(1)` amortized SAM draft + `5×5` RLS (`< 1.5 us`); `1` 2D GPU MoE launch/layer (`~220` launches/step vs `~1,200`) | `max_latency_ratio <= 1.10` (measured `0.920x`), `max_p99_ratio <= 1.20` (measured `1.151x`) | `probe_gate.py` (`KS-BUDGET-LATENCY`, `KS-BUDGET-P99`) |
| Space complexity | `O(L \cdot E)` counters (`20 KiB` `u16` + `1.28 KiB` Doorkeeper), `256 KiB` SAM ring, `2×63 MiB` Dual-Slot DeltaNet (`+0.85%`) | `max_mem_ratio <= 1.15` (measured `1.009x`) | `probe_gate.py` (`KS-BUDGET-MEM`) |
| Numerical precision | Per-term `±2^19` (`±524,288.0`, `±1<<59 LSB`) clamped `Q24.40` `i64` (`<= 15` terms -> zero `i64` overflow) + `float32` Online Ridge | `max_quant_drop_rel <= 0.02` (`+0.00%`), `0 LSB` `Q24.40` drift (normal + `±1e9` outliers), `0` greedy mismatch vs `M=1` | `probe_gate.py` (`KS-QUANT`) + `check_invariants.py` (`KS-INV-CONSERVE`) |
| Numerical & VRAM safety | Fail-closed `M=1` BEFORE any `max`/`min` on `NaN`/`Inf`, `vram_pressure`, `consec_zero_accept >= 2`, or $\widehat{\Delta t}(M) > 28.0\text{ ms}$; `1`-turn `64 MiB` `cuMemFree` shrink | `0` `NaN`/`Inf`, `0` OOM under `+1.5 GiB` spike, `<= 2` cliff steps (`12 GB` & `48 GB`), `<= 2%` $\alpha=0$ overhead | `probe_gate.py` (`KS-NUMERICS`, `KS-BUDGET-P99`, `KS-STRESS`) + `check_invariants.py` (`KS-INV-FUZZ`, `KS-INV-BOUNDS`) |

---

## 4. Three Falsifiable Predictions (Verified `E2` `retry = 1/1`)

1. **Prediction P1 (Breaking `90+ tok/s` Over Fair Equal-Budget Baseline `B0` and Single-Token Ceiling `C1`)**: Across `min_seeds = 16` contiguous pre-registered paired seeds (`0..15`, 3-phase `Code -> Repeating-2gram Korean Prose -> Agent/GUI <tool_call>` on `daehan-4070s` `12 GiB` with exact `2,371,840 B` `VQFF` physics), `C1` cuts `B0` from `20.424 ms/tok` (`48.96 tok/s`) to `13.319 ms/tok` (`75.08 tok/s`, confirming `M=1` cannot cross `90 tok/s`), while `C2` achieves **`10.213 ms/tok` (`97.92 tok/s > 90+ tok/s` SLA)** with **`+50.00%`** latency cut (Student-$t$ 95% CI `[10.177, 10.247]`, Bootstrap `[10.181, 10.244]`, Wilcoxon `p = 0.000482`, `W = 0`) and unseen held-out seeds `100..107` reproduce **`10.202 ms/tok` (`98.02 tok/s`, `+50.02%`, `OOM = 0`)**.
2. **Prediction P2 (Elastic `+1.5 GiB` OOM Survival, Global `W-TinyLFU` Dominance, Repeating-2gram $\alpha = 0$ Non-Inversion & Strict `0..48 GB` Monotonicity)**:
   - Under `"desktop_vram_spike_1.5gib"`, `B0`/`C1`/`C2` incur **`0` OOM** (`314` `64 MiB` chunk resizes in `C2`) vs **`900` OOM** in `Legacy_65209b9`.
   - Under `"three_topic_shift_code_kr_gui"`, global `W-TinyLFU` (`W = max(512, 8 * cap_global)`, round-robin layer cursor) beats BOTH undecayed `LFU` (`76.04% / 64.82%`) AND `B0_LRU` (`81.37% / 77.68%`) in BOTH `C1` (**`82.32% / 78.49%`**) and `C2` (**`82.18% / 78.45%`**) overall and post-shift.
   - Under `"alpha_zero_high_entropy_prose"` (repeating 2-gram particles triggering `L_suffix >= 2` on `27.5%` of steps with $\alpha = 0$), `C2_fixed_M4` inverts by **`+107.33%`** (`27.863 ms/tok`), whereas `C2` stays within **`+0.55%`** of `C1` (`13.512` vs `13.439 ms/tok`) and clamps within **`<= 2`** steps on `code_to_prose_cliff` across both `12 GB` and `48 GB` (`100%` cache hit).
   - Across `0 GB > 8 GB > 12 GB > 24 GB > 48 GB`, latency is **strictly monotonically decreasing** for ALL arms (`B0`, `C1`, `C2`), `0 GB` respects DDR4 lower bounds (`47.08 / 46.00 > 37.0 ms`, `C2 = 28.97 > 16.5 ms`), and `48 GB` holds `10,240/10,240` (`100.0%`, `362` chunks).
3. **Prediction P3 (Bit-Exact `Q24.40` Associativity Under Extreme Outliers, Dual-Slot `DeltaNet` State Conservation & Analytical Invariants)**: Per-term `±2^19` clamped `Q24.40` `i64` yields **`0 LSB`** drift across `64` normal splits AND adversarial mixed-sign `[+1e9, +1e9, -1e9, +1e7, -1e7, ...]` permutations (`clamp_count = 8` accurately counted), Dual-Slot `DeltaNet` yields **`0.0`** state drift for $\tau \in \{1..4\}$, `100%` (`5,760/5,760`) emitted tokens match `M=1` greedy parity, all `6/6` `*fail_closed_m1*` golden vectors output `M=1`, and all `12/12` checks across `7` `check_invariants.py` categories pass (`exit 0`).

---

## 5. Strong Equal-Budget Simple Baseline Contract (No Strawman, Zero Oracle Leak)

- **Baseline Algorithm (`B0_equal_budget_elastic_lru_m1`)**: Granted the **exact same** proportional VRAM headroom floor $F_t \ge \max(0.12 V_{\text{total}}, 768\text{ MiB})$, the **exact same** `64 MiB` global sub-arena chunk pool (`28` slots/chunk), static `.daehan-hot` tier, round-robin promotion cap (`12`/tok), and a global recency-ordered `LRU` eviction cache (`0` OOM on `+1.5 GiB` spike), executing the current `M=1` per-expert 1D PTX pipeline (`0.0223 ms`/hit, `9.90 ms` spine).
- **Zero Oracle Leak Enforcement**: Neither `B0`, `C1`, nor `C2` accesses future tokens, ground-truth acceptance $\alpha$, or future topic boundaries; token routing derives causally from each input token's disjoint vocabulary range (`_token_to_domain`), `SAM` reads strictly prefix $[1..t]$, and Online Ridge updates strictly from realized causal verification outcomes.
- **Artifact Outputs**:
  - Candidates & ROI matrix: `D:\Project_Dir\AOS\experiments\tf_20261215_general_90tps\candidates.md`
  - Prior-art literature audit: `D:\Project_Dir\AOS\experiments\tf_20261215_general_90tps\prior_art_audit.md`
  - Digital-twin probe harness: `D:\Project_Dir\AOS\experiments\tf_20261215_general_90tps\probe_template.py`
  - Quantitative gate payload: `D:\Project_Dir\AOS\experiments\tf_20261215_general_90tps\results.json`
  - Phase 2 Rust equivalence vectors (`34` vectors): `D:\Project_Dir\AOS\experiments\tf_20261215_general_90tps\golden_vectors.jsonl` (and `golden.jsonl`)
  - Stage 4 Korean decision card: `D:\Project_Dir\AOS\experiments\tf_20261215_general_90tps\decision_card.md`
