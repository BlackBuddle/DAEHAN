<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# Locked Experiment Spec — `/theory-forge` (`invent`) — `brain_os_v31`

- **Date**: `2026-12-14`
- **Slug**: `brain_os_v31`
- **Mode**: `invent` (Opus Wave 2 excluded per user directive; coordinator performs adversarial isomorphism/fairness/non-ideality audit)
- **Project Dir**: `D:\Project_Dir\AOS`
- **Workspace Dir**: `D:\Project_Dir\AOS\experiments\tf_20261214_brain_os_v31`
- **Ethos Anchor**: `D:\Project_Dir\AOS\docs\ETHOS.md` (`Option A`: Dual-Daemon + `7-Crate` Port-Adapter DAG + `DHSLAB02` `40L` SuperSlab)
- **Goal**: `HPE-BrainOS v3.1` calibrated to live `E3` target `daehan-4070s` (`i7-11700K AVX-512 VBMI/VNNI` + `RTX 4070 SUPER 12 GiB` + `32 GiB DDR4-3200` + `970 EVO Plus Gen3` `128 GiB` raw `daehan-hippocampus`), incorporating 2-Stage `P8 15.13W / DeepSleep` GPU Power FSM, `CacheBlend` (`5–10%`) Selective Discontinuous-KV Boundary Stitching, and direct SOTA comparison against `KTransformers` (SOSP '25) static hybrid execution.

---

## 1. Canonical Form ($x, u, y, w, \mathcal{C}, J$)

| Symbol | Role | Domain / Dimensions | SI Units / Data Type | Notes |
|---|---|---|---|---|
| $x_t$ | System state | $\mathcal{X}_{\text{vram}} \times \mathbb{R}_+ \times \mathcal{X}_{\text{nvme}} \times \mathbb{R}_+^4 \times \{\text{P0},\text{P8},\text{Deep}\}$ | Hot expert set (`~42.6–48%` in `10.8 GiB` VRAM), `2 MB` RAM staging fill, `128 GiB` raw NVMe landmark index, 4 Lyapunov deficit queues $(Q_{\text{vram}}, Q_{\text{bus}}, Q_{\text{dram}}, Q_{\text{tbw}})$, 2-Stage dGPU power state | `Q_r(0) = 0`; updates every `10 ms` (`< 2 us`, `0 B` heap alloc) |
| $u_t$ | Control decision | $\{3,\dots,8\} \times \{1,2,4,6\} \times [0.20, 0.85] \times [0.0, 0.12] \times \{0,1\}^2$ | Active top-$k_t$, prefetched NVMe `2 MB` slabs $B_{\text{ssd},t}$ (`l -> l+3..4`), retina gate $\tau_{\text{ret},t}$, `CacheBlend` boundary stitch ratio $\alpha_{\text{cb},t}$, sleep-flush & `P8/DeepSleep` flags | $O(1)$ convex threshold decisions (`0` `exp()`) + deterministic power FSM |
| $y_t$ | Causal observation | $\mathbb{R}_+^6 \times \{0,1\}$ | Noisy entropy $\hat{\xi}_t$, lagged `/proc/pressure` `PSI`, free VRAM bytes, inflight PCIe/NVMe bytes, frame temporal innovation, idle duration $t_{\text{idle}}$, active display `scanout_active` | Zero oracle leak (causal noisy observations only) |
| $w_t$ | Exogenous disturbance | Non-stationary desktop process | Zipfian topic shifts ($s \in [0.82, 1.12]$), `60 fps` `DMA-BUF` bursts, `-40%` foreground `PSI` CPU/DDR4 contention, $\pm 25\%$ Colab KL miscalibration, discontinuous KV multi-hop boundary jumps, interactive idle-to-wake transitions | Models real desktop developer + agent coexistence on `daehan-4070s` |
| $\mathcal{C}$ | Hard constraints | Safety & physical envelope | Usable VRAM $\le 10.8\text{ GiB}$ (`daehan-4070s`), daily NVMe writes $\le 16.0\text{ GB/day}$ (`>= 100 yr` on `600 TBW` 970 EVO Plus), `0` `D3cold` entry when `scanout_active == 1`, Brainstem Hard Clamp `(3, 1, 0.85, 0)` on `NaN`/`PSI>=25%`/`VRAM>=98%` | Enforced in deterministic code (`docs/ETHOS.md` Contracts 3–6) |
| $J(x, u, w)$ | Objective functional | Scalar (`lower` is better) | `Q-ETPOT` (`ms / quality-adjusted token`) | $\frac{(T_{\text{step}} + T_{\text{wake\_amort}}) / N_{\text{gen}}}{\exp(-0.85 D_{\text{KL,exc}}) \cdot \text{Recall}_{\text{KV,cb}}} + P_{\text{SLA}}(\text{VRAM OOM, TBW}>16\text{GB/d, idle W})$ |

---

## 2. Live `E3`-Anchored Target Hardware (`daehan-4070s`) & Fundamental Limit Gap (`KS-U1`)

Measured `daehan-4070s` parameters (`E3` SSH telemetry verified 2026-12-14):
- **GPU**: `RTX 4070 SUPER` (`12,282 MiB` physical, `10.8 GiB` usable VRAM, `504.0 GB/s`, `142,000 GOPS INT4`, `PCIe Gen4 x16` `25.0 GB/s` effective; measured idle `P8 = 15.13 W` @ `0%` fan / `36°C`, `TDP = 220 W`).
- **CPU**: `Intel Core i7-11700K` (`8C/16T`, `16 MiB L3`, `AVX-512F/BW/VL/VBMI/VBMI2/VNNI` active; `245.0 ± 16.0 GOPS` scalar/FMA baseline, `3.85x` `AVX-512 vpermb/vpdpbusd` `1.65-bit` LUT speedup -> `~943 GOPS`).
- **DRAM**: `32 GiB` Dual-Channel `DDR4-3200` (`28.0 GiB` usable, swap `0 B`, effective `44.0 ± 3.2 GB/s`).
- **Storage**: `Samsung 970 EVO Plus 1TB` (`PCIe Gen3 x4`, `600 TBW`; sequential `2 MB` `O_DIRECT` on raw `128 GiB` `daehan-hippocampus` partition = `3.50 GB/s` [`0.571 ms / 2 MB`], random `4 KB` = `0.38 GB/s`; lookahead prefetch `l -> l+3..4` hides `80%` of sequential read latency).
- **Backbone**: `Qwen/Qwen3.6-35B-A3B` (`35.0B` total = `2.8B` shared attention/ViT/MTP + `32.2B` across `40L × 256E`, `3:1 Gated DeltaNet` -> only `10` full-attention layers grow KV at `10,240 B/tok @ INT8`).

| Metric (`daehan-4070s`) | Equal-Budget Baselines (`B1` / `B1b_KT`) | Theoretical Fundamental Floor | Headroom Gap | Gate |
|---|---|---|---|---|
| Primary `Q-ETPOT` (normal + burst/wake) | `B1` (`Q4.5` homog.): `~22–29 ms/tok`; `B1b_KT` (`KTransformers` static `AVX-512`): `~7.8–11.5 ms/tok` (`16–24 ms` under stress) | Roofline bound (`GPU 504 GB/s` || `DDR4 44 GB/s` @ `1.65b` `DHSLAB02` $\rho=0.97$): `~3.25 ms/tok` | `> 35–80%` vs `B1b_KT` & `B1` (`>= 20%`) | `KEEP` |
| Daily NVMe writes (`600 TBW`) | Uncoalesced `B1`/`B1b_KT`/`B2`: `65–115 GB/day` (`14–25 yr`) | `2 MB` sleep-coalesced quota: `<= 16.0 GB/day` (`>= 102 yr`) | `> 85%` write reduction | `KEEP` |
| Discontinuous KV recall (`B_ssd` slabs) | Unstitched discontinuous KV (`A5`/`B1b_KT`): `11–16%` cross-attention boundary drop | `CacheBlend` top-`8%` selective boundary recompute on GPU (`+0.22 ms`): `< 1.8%` drop | `> 85%` boundary error recovery | `KEEP` |
| Desktop idle/wake penalty | Naive `D3cold` (`A6`): `~430–520 ms` `10.8 GiB` PCIe reload stall on wake; `P0` spin: `52 W` | `2-Stage P8 (15.13 W, 0% fan, <1.8 ms wake) + DPMS-off DeepSleep` | `> 99%` wake-stall elimination | `KEEP` |

---

## 3. Evaluated Arms (`Equal 10.8 GiB Usable VRAM + 28.0 GiB Usable DDR4-3200` on `daehan-4070s`)

1. **`B0_llamacpp_layer_offload_q4`** *(baseline)*: Layer-split `Q4.5` PCIe streaming + OS `4 KB` page-cache KV swap + unfiltered sensory frames.
2. **`B1_fiddler_quest_homogeneous_q4`** *(primary homogeneous baseline)*: `Fiddler`+`Quest` homogeneous `Q4.5` GPU+CPU co-execution (`10.40 GB` cold DDR4, `4 KB` pages $\rho=0.72$), sparse KV fetch without boundary stitching or sleep coalescing.
3. **`B1b_ktransformers_sosp25_static`** *(mandatory SOTA hybrid baseline — `KS-U5`)*: `KTransformers` (SOSP '25) + `T-MAC` asymmetric `GPU Q4.5 + CPU 1.65-bit AVX-512` co-execution (`3.81 GB` cold RAM), **but** static `k=8`, standard `4 KB` non-SuperSlab pages ($\rho=0.78$ + `TLB`/sub-slice scatter), unfiltered `DMA-BUF` stream, discontinuous NVMe KV without `CacheBlend` boundary stitching, uncoalesced KV writes, and no `10 ms` Lyapunov `PSI`/`TBW` controller.
4. **`B2_static_lambda_offline_router`** *(feature control baseline)*: Asymmetric `DHSLAB02` + `DMA-BUF` gate + `CacheBlend`, but static offline Colab fixed-$\lambda$ router (no local Lyapunov queues or sleep write-coalescing).
5. **`A1_no_asymmetric_lut`** *(ablation)*: `C_win` with cold experts at `Q4.5` FMA instead of `1.65-bit` `DHSLAB02` `AVX-512` LUT.
6. **`A2_no_lyapunov_endocrine`** *(ablation)*: `C_win` with fixed `(k=6, B=4, tau=0.35)` instead of 4-queue Lyapunov Drift-Plus-Penalty pricing.
7. **`A3_no_retina_innovation_gate`** *(ablation)*: `C_win` with $\tau_{\text{ret}} = 0$ (unfiltered sensory patch bursts).
8. **`A4_no_sleep_coalescing`** *(ablation)*: `C_win` with eager `4 KB` SSD writes and unprefetched NVMe KV reads.
9. **`A5_no_cacheblend_stitching`** *(ablation)*: `C_win` with discontinuous NVMe KV injection ($\alpha_{\text{cb}} = 0.0$, isolating `CacheBlend` selective boundary cross-attention stitching).
10. **`A6_naive_d3cold_desktop_power`** *(ablation)*: `C_win` applying laptop `D3cold 0W` policy on desktop `daehan-4070s` (incurring amortized `10.8 GiB` VRAM PCIe reload stalls across interactive wake events instead of `P8 15.13 W` retention).
11. **`C_win_hpe_brain_os_v31`** *(proposed)*: Full `HPE-BrainOS v3.1` (`DHSLAB02` `40L` `2 MiB` SuperSlab + `AVX-512 VBMI` `1.65b` LUT + `10 ms` 4-Queue Lyapunov Endocrine & Brainstem Clamp + `l -> l+3..4` `Gen3` Raw-NVMe Prefetch + `CacheBlend` `8%` Selective Stitching + `2 MB` Sleep Coalescing + `2-Stage P8/DeepSleep` FSM).

*(Also evaluate `Profile-Host-3070Ti` [`AVX2` `3.10x`, `DDR5 56 GB/s`, `Gen4 6.4 GB/s`] and `Profile-Desktop-4080` in `profiles_summary` to prove cross-host portability.)*

---

## 4. Three Falsifiable Predictions & Hard Budgets

1. **P1 (Dual Baseline Win on `daehan-4070s`)**: Across `16` contiguous seeds (`0..15`) on `Profile-Target-daehan-4070s`, `C_win_hpe_brain_os_v31` beats `B1_fiddler_quest_homogeneous_q4` by `>= 60%` (`min_improvement_rel = 0.60`, Wilcoxon $p < 0.01$) **and** beats `B1b_ktransformers_sosp25_static` by `>= 25%` on normal traces and `>= 45%` under combined `PSI`+`60fps`+discontinuous-KV stress (Wilcoxon $p < 0.01$, Student-$t$ & Bootstrap 95% `ci_low > 0`).
2. **P2 (Endurance, Boundary Recall & 2-Stage Power Survival)**: `C_win_hpe_brain_os_v31` keeps daily NVMe writes `<= 16.0 GB/day` (`>= 100 yr` on `600 TBW`), `0` VRAM OOMs, `float32` controller quantization drift `<= 2%`, recovers `>= 85%` of discontinuous-KV cross-attention loss vs `A5_no_cacheblend_stitching` at `< 0.35 ms` GPU stitching cost, and eliminates `A6_naive_d3cold_desktop_power` wake reload stalls while holding idle dGPU power at `15.13 W` (`P8`).
3. **P3 (10 Mathematical/Physical Invariants & 36 Golden Vectors)**: `check_invariants.py` passes `10/10` invariants (`Grad`, `Jac`, `Bounds/Fuzz` on $k$, retina, and 2-Stage Power FSM, `Monotonicity` on $k(Q_{\text{dram}})$, $\text{flush}(Q_{\text{tbw}})$, and $\text{Recall}_{\text{cb}}(\alpha_{\text{cb}})$, `Conservation` of VRAM+RAM+NVMe bytes, `Scaling Homogeneity` of `daehan-4070s` tier transfer floor, and `DHSLAB02` `< 1%` SuperSlab padding bound), emitting `36` deterministic golden vectors in `golden_vectors.jsonl` and full per-seed arm metrics in `per_seed_arms.jsonl` for `/evidence-forge`.

---

## 5. Hygiene & License Rules (`T0` Compliance)
- Use `SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0` on all new files in `experiments/tf_20261214_brain_os_v31/`.
- Never hardcode OS user home names (use `Path.home()`) and never embed non-PolyForm copyleft headers.
