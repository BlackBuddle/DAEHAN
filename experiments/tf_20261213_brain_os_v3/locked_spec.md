<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# Locked Experiment Spec — `/theory-forge` (`invent`)

- **Date**: `2026-12-13`
- **Slug**: `brain_os_v3`
- **Mode**: `invent`
- **Project Dir**: `D:\Project_Dir\AOS`
- **Workspace Dir**: `D:\Project_Dir\AOS\experiments\tf_20261213_brain_os_v3`
- **Goal**: Homeostatic Primal-Dual Endocrine Brain-OS: Asymmetric GPU-INT4/CPU-1.65b-HugePage MoE Co-Execution, Foveated DMA-BUF Retina, and Sleep-Consolidated Direct-NVMe Hippocampus on 8GB-VRAM+32GB-DDR5 Host

---

## 1. Canonical Form ($x, u, y, w, \mathcal{C}, J$)

| Symbol | Role | Domain / Dimensions | SI Units / Data Type | Notes |
|---|---|---|---|---|
| $x_t$ | System state | $\mathcal{X}_{\text{vram}} \times \mathbb{R}_+ \times \mathcal{X}_{\text{nvme}} \times \mathbb{R}_+^4$ | Hot expert set, `2 MB` RAM staging fill (B), `128K` landmark index, 4 Lyapunov virtual queues $(Q_{\text{vram}}, Q_{\text{bus}}, Q_{\text{dram}}, Q_{\text{tbw}})$ | Initialized at $Q_r(0)=0$; updates at `10 ms` endocrine tick |
| $u_t$ | Control decision | $\{3,\dots,8\} \times \{0,\dots,8\} \times [0.15, 0.90] \times \{0,1\}^2$ | Active top-$k_t$, sparse NVMe landmark slabs $B_{\text{ssd},t}$, retina innovation gate $\tau_{\text{ret},t}$, background promote/sleep-flush flags | $O(1)$ discrete selection (`< 2 us`, 0 heap alloc) |
| $y_t$ | Causal observation | $\mathbb{R}_+^5$ | Noisy layer entropy $\hat{\xi}_t$, lagged `/proc/pressure` `PSI` `10 ms` delta, free VRAM bytes, inflight PCIe/NVMe bytes, patch temporal innovation norm | Zero oracle leak (no future burst/difficulty knowledge) |
| $w_t$ | Exogenous disturbance | Stochastic / bursty process | Zipfian expert topic shifts ($s \in [0.85, 1.10]$), `60 fps` `DMA-BUF` sensory bursts, `-40%` foreground `PSI` CPU/DRAM contention, $\pm 25\%$ Colab KL miscalibration | Non-stationary workload + hardware contention |
| $\mathcal{C}$ | Hard constraints | Feasible safety & resource set | Usable VRAM $\le 7.0\text{ GiB}$ (on `8 GiB` RTX 3070 Ti), daily NVMe writes $\le 16.0\text{ GB/day}$ (`>= 100 yr` on `600 TBW`), `0` post-init heap alloc, brainstem clamp $k^* \in [3,8]$ | Enforced by deterministic Brainstem Hard Clamp on `NaN`/overload |
| $J(x, u, w)$ | Objective functional | Scalar (`lower` is better) | `Q-ETPOT` (`ms / quality-adjusted token`) | $\frac{T_{\text{e2e,turn}} / N_{\text{gen}}}{\exp(-D_{\text{KL,excess}}) \cdot \text{Recall}_{\text{KV}}} + P_{\text{SLA}}(\text{VRAM/TBW overflow})$ |

---

## 2. Fundamental Limit Gap Table (`KS-U1` Guard)

Target Host Hardware (`E3` observed): `AMD Ryzen 9 6900HX` (`8C/16T`, `16 MiB` L3 @ `480 GB/s`, `32 GiB` DDR5 @ `56 GB/s`) + `NVIDIA RTX 3070 Ti Laptop GPU` (`8,192 MiB` GDDR6, `7.0 GiB` usable, `448 GB/s`, `58,000 GOPS INT4`) + PCIe Gen4 (`22 GB/s` shared) + NVMe Gen4 (`6.4 GB/s` seq `2 MB` / `0.45 GB/s` rand `4 KB`, `600 TBW`).

| Metric | Strong Equal-Budget Simple Baseline (`B1`) | Theoretical Fundamental Limit (Law / Bound) | Measured / Analytical Gap | Action (`KEEP` / `DROP`) |
|---|---|---|---|---|
| Primary metric `Q-ETPOT` | `B1` (`Fiddler`+`Quest` homogeneous `Q4.5`): `~28–38 ms/tok` | Roofline bound (`GPU 448 GB/s` + `DDR5 56 GB/s` + `PCIe 22 GB/s`): `~3.35 ms/tok` | `> 85%` structural headroom (`>= 20%`) | `KEEP` |
| Daily NVMe write endurance | Fragmented `4 KB` / eager offload: `> 200 GB/day` | Adenosine `2 MB` sleep-coalesced quota: `<= 16.0 GB/day` (`> 100 yr` @ `600 TBW`) | `> 92%` write reduction headroom | `KEEP` |
| Usable VRAM hard cap | `7.0 GiB` (`8 GiB` physical minus OS/`DMA-BUF`/CUDA) | Exact `7.0 GiB` invariant across all arms | `0` OOM tolerance | `KEEP` |
| Precision floor | `float64` ref | `float32` control + `1.65-bit` cold LUT / `4.5-bit` hot (`<= 2%` drift) | `< 1%` control drift | `KEEP` |

---

## 3. Prior-Art Differentiation (`KS-U5` Guard) & Candidate Arms

- **Prior-Art Collision Check**:
  - `Fiddler` (`arXiv:2402.07033`) / `KTransformers`: Homogeneous `Q4/FP16` activation shipping from GPU to CPU; leaves `~79%` cold experts saturating DDR5 bandwidth and FMA compute on `8 GiB` VRAM hosts.
  - `Quest` / `ShadowKV` / `InfiniGen`: Query-aware KV page landmark fetch without Lyapunov dual endurance control or predictive-coding `DMA-BUF` retina suppression.
- **Novel Synthesis (`HPE-BrainOS`)**:
  1. **Decoupled Colab Geometry vs Local Endocrine Dual Prices**: Colab learns hardware-agnostic normalized marginal KL distortion $\hat{D}_{\text{KL}}(k, B_{\text{ssd}}, \tau_{\text{ret}}; \xi_t)$; local `10 ms` Lyapunov Drift-Plus-Penalty controller updates 4 virtual deficit queues $\mathbf{Q}(t)$ (`vram`, `bus`, `dram`, `tbw`) to price shared PCIe Kingman queueing delay and NVMe TBW endurance online with zero `Sim2Real` gap.
  2. **Asymmetric Dual-Precision Cortex**: Hot `21.3%` routed experts (`5.74B`, `3.23 GiB`) + `3.5B` shared omni-attention/stems (`1.97 GiB`) stay `Q4.5` in GPU VRAM; cold `78.7%` experts (`21.26B`) pack into `4.38 GiB` `2 MB HugePage` DDR5 at `1.65-bit` ($\rho = 0.97$) for parallel `AVX2` LUT execution (`682 GOPS`) with only `~384 KB/tok` activation DMA.
  3. **S3-Landmark Direct-NVMe Hippocampus + Adenosine Sleep Consolidation**: Frozen cortex K/V coordinate space (`0` drift), `1.5%` RAM landmark index (`~70 MB` for `128K` ctx), layer-$l \to l+2$ `io_uring` prefetch, and low-`PSI` `2 MB` sequential sleep coalescing gated by $\mu_{\text{tbw}}(t)$.
  4. **Foveated Predictive-Coding `DMA-BUF` Retina**: Emits sensory patch tokens only when temporal innovation exceeds $\tau_{\text{ret}}(\boldsymbol{\mu}_t)$ or inside top-down cortical fovea ROI (`~92%` idle burst suppression).

### Evaluated Arms (Equal `7.0 GiB` Usable VRAM + `32 GiB` DDR5)
- `B0_llamacpp_layer_offload_q4`: Layer-split `Q4.5` + OS page-cache KV SSD swap + fixed `2 fps` full-frame vision.
- `B1_fiddler_quest_homogeneous_q4`: **Primary Strong Equal-Budget Simple Baseline** (`Fiddler`/`KTransformers` homogeneous `Q4.5` + `Quest` sparse page fetch + fixed sensory patching).
- `B2_static_lambda_offline_router`: **Mandatory Simple Feature Control** (same asymmetric dual-precision cortex + `DMA-BUF` retina + SSD KV, but static offline fixed-$\lambda$ Colab loss without Lyapunov virtual queues or sleep write-coalescing).
- `A1_no_asymmetric_lut`: Cold RAM experts at `Q4.5` FMA instead of `1.65-bit` `2 MB` HugePage `AVX2` LUT.
- `A2_no_lyapunov_endocrine`: Static heuristic rules instead of Lyapunov Drift-Plus-Penalty dual prices.
- `A3_no_retina_innovation_gate`: Unfiltered sensory patch stream ($\tau_{\text{ret}} = 0$).
- `A4_no_sleep_coalescing`: Immediate `4 KB` SSD flushes + unprefetched SSD KV reads.
- `C_win_hpe_brain_os`: Full Homeostatic Primal-Dual Endocrine Brain-OS.

---

## 4. SI Units, Complexity & Numerical Budget

| Budget Dimension | Requirement | Hard Kill-Switch Limit | Verification Tool |
|---|---|---|---|
| Dimensional consistency | Every Hamiltonian/latency term matches SI/ms/bytes | Zero mismatch | `check_invariants.py` (`KS-INV-SCALE`, `KS-INV-CONSERVE`) |
| Time complexity | $O(1)$ per `10 ms` tick (`< 2 us`) | `max_latency_ratio <= 1.5`, `max_p99_ratio <= 2.0` | `probe_gate.py` (`KS-BUDGET-LATENCY`, `KS-BUDGET-P99`) |
| Space complexity | `0` post-init heap alloc; static `4`-float queue state | `max_mem_ratio <= 1.5` | `probe_gate.py` (`KS-BUDGET-MEM`) |
| Numerical precision | `float32` control stability | `max_quant_drop_rel <= 0.02` | `probe_gate.py` (`KS-QUANT`) |
| Numerical safety | Brainstem clamp on `NaN`/`Inf`/extremes | `0` violations | `probe_gate.py` (`KS-NUMERICS`) + `check_invariants.py` |

---

## 5. Three Falsifiable Predictions

1. **Prediction P1 (Primary Metric Win)**: Across `16` contiguous pre-registered seeds (`0..15`) on `Profile-Host-3070Ti`, `C_win_hpe_brain_os` improves `Q-ETPOT` over equal-VRAM `B1_fiddler_quest_homogeneous_q4` by at least `45%` (`>= 2.5x` speedup, `min_improvement_rel = 0.45`, Student-$t$ & Bootstrap 95% `ci_low > 0`, Wilcoxon $p < 0.01$).
2. **Prediction P2 (Non-Stationary Stress & Endurance Survival)**: Static-$\lambda$ (`B2`) degrades under `-40%` `PSI` contention and `60 fps` sensory bursts or exceeds `16 GB/day` NVMe writes, whereas `C_win_hpe_brain_os` keeps `0` VRAM OOM, `<= 16.0 GB/day` NVMe writes (`> 90%` reduction vs `B1`), `< 2%` `float32` quantization drift, and strictly beats `B1` across all `4` stress suites (`stress_max_drop_rel = 0.0`).
3. **Prediction P3 (Structural Invariants)**: All `7` invariant checks (`KS-INV-GRAD`, `KS-INV-JAC`, `KS-INV-FUZZ`, `KS-INV-BOUNDS`, `KS-INV-MONO`, `KS-INV-CONSERVE`, `KS-INV-SCALE`) pass with `0` violations, and `32` deterministic golden vectors are emitted cleanly.

---

## 6. Artifact Outputs
- Probe harness: `D:\Project_Dir\AOS\experiments\tf_20261213_brain_os_v3\probe_brain_os_v3.py`
- Quantitative gate input: `D:\Project_Dir\AOS\experiments\tf_20261213_brain_os_v3\results.json`
- Equivalence golden vectors: `D:\Project_Dir\AOS\experiments\tf_20261213_brain_os_v3\golden_vectors.jsonl`
