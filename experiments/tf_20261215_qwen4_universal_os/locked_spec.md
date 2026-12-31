<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
<!-- Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN) -->
# Theory Forge Locked Problem Specification — `qwen4_universal_os` (Option `U-A`)

- **Slug**: `qwen4_universal_os`
- **Mode**: `apply` (`docs/ETHOS.md` Clauses 11–12, Option `U-A`: Universal `InferenceBackendPort` + Composable Native Engine + `Qwen4-35B-A3B` `DHPLE001` `O_DIRECT` + `HC4`/`QSA` + Lossless `SAM + 1L MTP` `90+ tok/s`)
- **Project Dir**: `D:\Project_Dir\AOS` (`HEAD` refined on `main`)
- **Workspace Dir**: `D:\Project_Dir\AOS\experiments\tf_20261215_qwen4_universal_os`
- **Reference Equations**: `D:\Project_Dir\AOS\experiments\tf_20261215_qwen4_universal_os\qwen4_reference_math.md` (`E1`/`E3` verified against `Qwen/Qwen4-35B-A3B` `config.json`, `model.safetensors.index.json`, safetensors headers/bytes, HF `modeling_qwen4_moe.py` exact `SplitMix64` `+gamma` pre-mix, and vLLM `Qwen4ExpMTP`)

---

## 1. Canonical Form ($x, u, y, w, \mathcal{C}, J$)

| Symbol | Role | Domain / Dimensions | SI Units / Data Type | Notes |
|---|---|---|---|---|
| $x_t$ | Heterogeneous `Qwen4` OS runtime state | $(B^{\text{ple}}_t, \mathcal{C}^{\text{ple}}_t, C^{\text{vram}}_t, S^{\text{active}}_t, S^{\text{staging}}_t, \mathcal{A}_t, \Theta^{\text{sam}}_t, \Theta^{\text{mtp}}_t)$ | `[B]`, `W-TinyLFU` slots (`76 B/row`), `64 MiB` VRAM chunks, `2×63 MiB` `f32` DeltaNet, `256 KiB` SAM, `2×(5×5)` `f32` RLS | Bounded PLE RAM cache $B^{\text{ple}}_t \le \min(2\text{ GiB}, 0.25 R_{\text{free},t})$ (`28.26M` rows steady -> `17.88M`/`16.11M` spiked out of `160,003,584`), `DHPLE001` `4 KiB`-aligned `NF4_G32` NVMe store (`10.92 GB`), full `mtp.layers.0` `256E VQFF` (`579.06 MiB`: `542.87 MiB` RAM + `36.19 MiB` GPU hot + `155.81 MiB` spine/DeltaNet = `734.87 MiB` total), `64 MiB` GPU chunks, Dual-Slot `30L` `GatedDeltaNet`, `O(1)` hash-indexed SAM $\mathcal{A}_t$, single-path dual Online Ridge $(\Theta^{\text{sam}}_t, \Theta^{\text{mtp}}_t)$. |
| $u_t$ | Pure `daehan-core` per-step control action | $(\Delta B^{\text{ple}}_t, d_t, M_t) \in \mathbb{Z} \times \{\text{NONE}, \text{SAM}, \text{MTP}\} \times \{1,2,3,4\}$ | `[MiB]`, discrete mode `{0,1,2}`, batch width `[tokens]` | Dynamic PLE RAM cache resize/eviction $\Delta B^{\text{ple}}_t$, lossless draft source $d_t$ (`0=NONE(M=1)`, `1=SAM(M in {2,4})`, `2=1L_MTP(M in {2,3})`), and `Layer-0`-overlapped `io_uring` `O_DIRECT` batch gather for cold `16 × M_t` PLE n-gram rows. |
| $y_t$ | Causal telemetry & verified decode output | $(R_{\text{free},t}, V_{\text{free},t}, h_{\text{ple},t}, h_{\text{gpu},t}, L_{\text{suf},t}, m_{\text{top1},t}, c_{\text{mtp},t}, \tau_t)$ | `[B]`, `[B]`, `[1]`, `[1]`, `[tokens]`, `[1]`, `[1]`, `[tokens]` | Strictly causal free host RAM / VRAM, `160M`-row Zipf PLE & GPU expert hit rates, SAM match depth, trunk top-1 logit margin, `1L MTP` draft confidence, accepted tokens $\tau_t \in [1..M_t]$, net exposed & unhidden PLE I/O latency. |
| $w_t$ | Host & workload disturbances | $(\Delta R_{\text{desk},t}, \Delta V_{\text{desk},t}, \text{regime}_t, H_{\text{ent},t}, L_{\text{ctx},t})$ | `[B]`, `[B]`, categorical, `[bits/tok]`, `[tokens]` | `+4.0 GiB` desktop IDE/browser RAM spike on `31 GiB` RAM `0 B` swap host (`9.12 GiB -> 5.12 GiB` free), `+1.5 GiB` VRAM spike, Code/Tool-call (`330` tok) vs Korean/English free prose (`330` tok) vs adversarial $\alpha \to 0$ entropy (`330` tok), context length $L_{\text{ctx}} \in [512..1,048,576]$. |
| $\mathcal{C}$ | Hard safety, memory & lossless constraints | $B^{\text{ple}}_t \le \min(2\text{ GiB}, 0.25 R_{\text{free},t})$; $\text{OOM}=0$; $\text{Thrash}=0$; $\Delta t_{\text{ple,net}} \le 0.15\text{ ms}$; $1-\cos(\text{Q4}) \le 0.01$; $\text{tok}_{d_t,M_t} \equiv \text{tok}_{M=1}$ | `[B]`, count `0`, count `0`, `[ms]`, `[1]`, `100%` greedy parity | `0` OS page-cache thrashing (`O_DIRECT`), `0` OOM on `31 GiB` `0 B` swap under `+4 GiB` spike, GPU-fused `HC4` (`4`-stream $\alpha_c$), `QSA` exact for $L \le 2048$ and $O(2048)$ to `1M`, fail-closed `(NONE, M=1)` on `NaN`/`Inf`/pressure (explicit `isfinite` guards), `FP16 [-65504, 65504]` scale clamp, $\alpha \to 0$ non-inversion (`<= 2%` vs `M=1` `O_DIRECT`). |
| $J(x, u, w)$ | Primary objective functional | $J = \frac{\sum_t \Delta t_{\text{step}}(x_t, u_t, w_t)}{\sum_t \tau_t} \times 10^3$ (`higher_is_better = false`) | `ms / accepted_token` (`ms/tok`) | Target SLA on `daehan-4070s` across mixed Code/Tool-call + Korean/English free prose: $J \le 11.11\text{ ms/tok}$ (`>= 90.0 tok/s`). |

---

## 2. Exact `daehan-4070s` `E3` Hardware Calibration & Physical Roofline (`KS-U1` Guard)

Calibrated directly to `daehan-4070s` (`62af757` / `6a811df` `E3` telemetry) with **Clause 10 2D PTX enabled identically on ALL arms** (zero strawman handicaps):
- **Host RAM Budget (`31.00 GiB = 31,744 MiB` DDR4-3200, `0 B` Swap)**:
  - `DHSLAB02` cold MoE RSS (`40L × 256E` `VQFF`): `19.68 GiB` (`20,152.32 MiB`, `~503.8 MiB/layer` avg).
  - Desktop GNOME + IDE baseline RSS: `2.20 GiB` (`2,252.80 MiB`).
  - Available RAM prior to PLE: **`9.12 GiB` (`9,338.88 MiB`)** steady-state; **`5.12 GiB` (`5,242.88 MiB`)** under **`+4.00 GiB` desktop RAM pressure**.
  - Adding `mtp.layers.0` `240` cold RAM experts (`542.87 MiB`, out of full `256E VQFF = 579.06 MiB`) shrinks spiked PLE cache honestly from `1,296 MiB` (`17.88M` rows) to **`1,168 MiB` (`16.11M` rows)**.
- **Track 1 (`20.48B PLE` Storage & Real `160,003,584`-Row Zipf `s=1.08/0.94` Physics)**:
  - `B0_mlock_I8` (`21.10 GB` pinned/mlocked `I8` + metadata): non-reclaimable -> **hard Linux OOM (`1,024` events)** on `31 GiB` `0 B` swap host.
  - `B0_mmap_Q4` (`10.92 GB` read-only file-backed `mmap Q4`): clean reclaimable file cache -> **`0` hard OOM**, but triggers severe **Linux page-cache eviction thrashing (`1,024` events under `+4 GiB` spike, `1.995 ms` `DHSLAB02` cold expert NVMe re-read stalls, `PSI = 37.5% >= 25%`, `2.003 ms` steady / `4.717 ms` spiked)**.
  - `C1_DHPLE001_ODirect` (`10.92 GB`, `4 KiB`-aligned `NF4_G32` `68 B/row`, `60` rows/sector, `76 B/slot` RAM cache -> `28.26M` rows @ `2,048 MiB` steady / `17.88M` rows @ `1,296 MiB` spiked): `Layer-0`-overlapped `io_uring O_DIRECT` yields genuine nonzero `unhidden_io_ms` rising under pressure (`0.0057 ms -> 0.0271 ms`) while keeping net exposed PLE latency **`0.0687 ms` steady / `0.0901 ms` spiked (`max_seed = 0.1003 <= 0.15 ms`)**, **`0` OOM, `0` thrash**, `Q4` cosine error `mean = 0.00388, max = 0.00642 <= 0.01`.
- **Track 2 (Equal-GPU `2D PTX` + Honest `1L MTP` `509.6 MB` `I8RowScale lm_head` Roofline)**:
  - `mtp.layers.0` physical footprint: `256 × 2,371,840 B = 579.06 MiB` `VQFF` (`542.87 MiB` RAM + `36.19 MiB` GPU hot) + `155.81 MiB` spine/DeltaNet staging = **`734.87 MiB`** (`+0.95 MiB` vocab remap for `C2`), honestly displacing `2` trunk `64 MiB` elastic chunks (`h_gpu: 0.788 -> 0.784`).
  - Full `248,320`-vocab `I8RowScale lm_head` (`509.55 MB` -> `1.243 ms` GDDR6X min @ `410 GB/s`, **`1.81 ms` measured** on `daehan-4070s`) makes naive full-vocab `1L MTP` (`C1_full_lmhead_mtp`) cost **`2.55 ms/draft`** (`0.74 ms` body + `1.81 ms` `lm_head`), stalling at **`80.86–86.68 tok/s` (`< 90 tok/s`)** on 330-token free prose!
  - **`C2_shortlist_16k_draft_mtp`** evaluates ONLY the top-`16,384` hot-vocab rows of the already-resident `lm_head` during drafting (**`33.62 MB`** -> `0.082 ms` min / **`0.12 ms` measured**, total **`0.86 ms/draft`**, with an honest `4%` rare-token prose shortlist miss discount), while target verification ALWAYS evaluates the **FULL `248,320`-vocab `lm_head`** (`100%` lossless greedy parity) — achieving **`90.15 tok/s` on 330-token free prose**, **`127.51 tok/s` on 330-token Code/Tool-call**, and **`111.16 tok/s` (`8.996 ms/tok <= 11.11 ms/tok`)** on mixed 3-phase!

---

## 3. Candidate Formulations & Equal-Budget Baselines (Equal GPU `2D PTX` Across All Arms)

1. **`B0` (`M=1` + Equal Clause 10 `2D PTX` + Naive `mmap Q4` PLE)**: Equal `64 MiB` elastic GPU cache + `2D PTX` + GPU-fused `HC4` + `QSA` + read-only `10.92 GB` `mmap Q4` PLE (`61.53 tok/s` [`16.253 ms/tok`] steady; suffers `4.717 ms` page-cache eviction thrashing + `37.5%` PSI under `+4 GiB` spike).
2. **`B0_odirect_m1` (`M=1` + Equal `2D PTX` + `DHPLE001` `O_DIRECT`)**: Track-1 isolation (`66.74 tok/s` [`14.983 ms/tok`], `0` OOM, `0` thrash), proving `M=1` cannot reach `90 tok/s`.
3. **`B1` (`DHPLE001` `O_DIRECT` + `SAM`-Only Adaptive)**: Fast on Code (`120.33 tok/s`, `Qwen3.6` compat `136.47 tok/s`), stalls at **`66.57 tok/s` (`< 90 tok/s`)** on 330-token free prose.
4. **`C1_full_lmhead_fixed_m2` (Ungated `M=2` Full `248,320`-Vocab `lm_head` MTP, `2.55 ms/draft`)**: `86.68 tok/s` prose (`< 90`), `89.00 tok/s` code, and **`+38.58%` inversion** vs `M=1` under $\alpha \to 0$ (`REJECT`).
5. **`C1_full_lmhead_mtp` (Single-Path `HybridSamMtpGate` + Full `248,320`-Vocab `lm_head` MTP, `2.55 ms/draft`)**: Safe under $\alpha \to 0$ (`66.25 tok/s`), `124.60 tok/s` code, `106.32 tok/s` mixed, but blocked below `90 tok/s` on 330-token free prose (**`80.86 tok/s`**) by the `1.81 ms` full `lm_head` read.
6. **`C2_shortlist_16k_draft_mtp` (Single-Path `HybridSamMtpGate` + Lossless Top-`16,384` Hot-Vocab Shortlist Draft `0.86 ms/draft` + Full `248,320`-Vocab Verification — Candidate Winner)**: **`111.16 tok/s` (`8.996 ms/tok`)** mixed (`+44.65%` vs equal-GPU `B0`, Wilcoxon `p = 0.000482`), **`127.51 tok/s`** code, **`90.15 tok/s`** 330-token free prose, **`+0.78% <= 2.0%`** overhead vs `B0_odirect_m1` on 330-token $\alpha \to 0$ (`+7.21%` faster than equal-GPU `B0`), `benchmark_callables` `0.740x` mean / `0.827x` p99, genuine nonzero `f32`/`Q4`/`Q24.40` drift (`+0.01% <= 2%`), `0` greedy divergences.

---

## 4. Three Falsifiable Predictions

1. **P1 (Track 1 `160M`-Row Zipf `DHPLE001` Survival & Sub-`0.15 ms` Overlap)**: Across `16` paired seeds on `31 GiB` RAM (`0 B` swap), `B0_mlock_I8` (`21.1 GB`) triggers hard OOM (`1,024`), `B0_mmap_Q4` triggers `0` OOM but severe Linux page-cache thrashing (`1,024` events, `1.995 ms` `DHSLAB02` NVMe re-reads, `PSI 37.5%`), whereas `DHPLE001` `O_DIRECT` shrinks `2,048 MiB` (`28.26M` rows) -> `1,296 MiB` (`17.88M` rows) / `1,168 MiB` (`16.11M` rows w/ MTP) with **`0` OOM, `0` thrash**, genuine nonzero `unhidden_io_ms` (`0.0057 -> 0.0271 ms`), exposed PLE `0.0687 -> 0.0901 ms <= 0.15 ms`, and `Q4` cosine error `<= 0.01`.
2. **P2 (Track 2 Breaking `90+ tok/s` Honestly Under Full `1L MTP` Physics)**: Across `16` paired seeds (`330` tokens/regime), full-`lm_head` `C1_full_lmhead_mtp` stalls below `90 tok/s` on prose (`80.86 tok/s`), whereas lossless `16K`-shortlist `C2_shortlist_16k_draft_mtp` clears **`90.15 tok/s` on prose**, **`127.51 tok/s` on code**, and **`111.16 tok/s` (`8.996 ms/tok`) mixed** (`Wilcoxon p = 0.000482`, held-out seeds `400..407` = `9.079 ms/tok` [`110.15 tok/s`]).
3. **P3 (Single-Path Equivalence, `NaN`/FP16 Safety & $\alpha \to 0$ Non-Inversion)**: Zero override divergence in `HybridSamMtpGate`, fail-closed `(NONE, M=1, h_gpu=0)` on `NaN`/`Inf`, zero `OverflowError` on `>= 1e6..1e300` FP16 scale clamp, `+0.78% <= 2%` $\alpha \to 0$ overhead vs `B0_odirect_m1` (vs `+38.58%` fixed MTP inversion), `14/14` `check_invariants.py` `PASS`, and `36/36` `check_equivalence.py` `PASS` (including `4`-stream `alpha_c` `hc4_00` and exact small-int `ple_hash`).
