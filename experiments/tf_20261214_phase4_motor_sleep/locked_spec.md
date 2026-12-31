<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# Locked Experiment Spec — `/theory-forge` (`apply`) — `phase4_motor_sleep`

- **Date**: `2026-12-14`
- **Slug**: `phase4_motor_sleep`
- **Mode**: `apply` (`Opus` completely excluded per user directive; Gemini 4 + deterministic `probe_gate.py` / `check_invariants.py` / `check_equivalence.py` falsification)
- **Project Dir**: `D:\Project_Dir\AOS`
- **Workspace Dir**: `D:\Project_Dir\AOS\experiments\tf_20261214_phase4_motor_sleep`
- **Ethos Anchor**: `D:\Project_Dir\AOS\docs\ETHOS.md` (`E-A` `7-Crate` Dual-Daemon + Seat-Isolated Motor Gate + `T-A+` `DHSLEEP1` Multi-Extent `Post-Attn(40) MoE(40)` Sleep Bank)
- **Goal**: Verify mathematical, physical, and real-time guarantees for Phase 4: (1) Linux Wayland `VirtWayland`/`SharedPrimary` seat isolation & `< 10 ms` `evdev` spinal preemption, (2) `< 0.24 s` metacognitive atomic process+`TxJournal` rollback with failure-episode tagging, and (3) `DHSLEEP1` (`M_max = 16`, `I8RowScale` `r = 64` modular SwiGLU micro-expert bank strictly downstream of `Attn(40)` at `l = 39`) achieving `0.0` bit-exact `L1..L40` KV/`30L DeltaNet` drift, `< 1e-3` anchor KL interference, and `<= 16.0 GB/day` total NVMe writes.

---

## 1. Canonical Form ($x, u, y, w, \mathcal{C}, J$)

| Symbol | Role | Domain / Dimensions | SI Units / Data Type | Notes |
|---|---|---|---|---|
| $x_t$ | Coupled motor + memory state | $\{\text{Virt},\text{Shared}\} \times \{0,1\}^{16} \times \mathcal{X}_{\text{WAL}} \times \mathcal{M}_{\text{NVMe}} \times \Theta_{\text{sleep}}^{(39)}$ | Surface mode, `uinput` pressed key bitmap, `TxJournal` phase, `128 GiB` frozen `L1..L40` KV/`30L DeltaNet` coordinates, `DHSLEEP1` `16`-slot micro-expert bank | Base `DHHOT002` + `DHSLAB02` (`256` experts + `PleLookupPort`) + `DHVIS001` are 100% immutable |
| $u_t$ | Control & sleep update | $\{0,1\}^3 \times \mathbb{R}^{16 \times (3 H r + H + 2)}$ | `(allow_actuation, emit_all_keys_up, trigger_rollback)` + nightly `Layer 39` sparse cosine-margin micro-expert delta $\Delta\Theta_{\text{sleep}}^{(39)}$ | `0` `exp()` in `< 10 ms` spinal path; single-layer contrastive residual update during idle sleep |
| $y_t$ | Causal observation | $\mathbb{R}_+^5 \times \mathbb{Z}$ | `evdev` elapsed $\Delta t_{\text{evdev}}$ (`ms`), `epoll` wakeup (`us`), post-action visual error $\Delta_{\text{vis}}$, logit entropy $H_{\text{norm}}$, hippocampus grounded similarity $s_{\text{mem}}$, `exit_code` | Virtual self-events (`BUS_VIRTUAL` / `0xDAE4`) filtered causally |
| $w_t$ | Exogenous disturbance | Desktop + adversarial process | Unscheduled `seat0` human mouse/key bursts, GUI app hangs/faults, `Btrfs/ext4` `fsync` jitter, `TaintTag::Tainted` prompt injections, non-stationary multi-day failure clusters | Simulated across `16` paired seeds (`30` operational cycles/seed) |
| $\mathcal{C}$ | Hard safety & physical constraints | Deterministic bounds | `p99_yield_ms < 10.0`, `p99_rollback_ms < 240.0`, `seat0_hijack_events == 0`, `L1..L40` KV & `30L DeltaNet` drift `== 0.0` (`bit-exact`), `daily_nvme_gb <= 16.0`, `anchor_kl <= 1e-3` | Fail-closed clamp + Safe Baseline Fallback ($\Delta y^{(39)} = \mathbf{0}$) on `NaN` or norm overrun |
| $J(x, u, w)$ | Composite Phase-4 penalty | Scalar (`lower` is better) | Effective episode failure & disruption cost (`ms-equiv`) | $J = 100 \cdot R_{\text{repeat\_fail}} + 50 \cdot R_{\text{corrupt\_state}} + T_{\text{yield\_excess}} + 0.1 T_{\text{rollback}} + 500 \cdot (\text{Drift}_{\text{KV}} + D_{\text{KL,anc}})$ |

---

## 2. Fundamental Limit Gap Table (`KS-U1` Guard)

| Metric | Equal-Budget Simple Baseline (`B0`) | Physical / Mathematical Limit $J_{\lim}$ | Headroom | Verdict |
|---|---|---|---|---|
| `evdev` yield latency (`p99`) | `192.4 ms` (inference-step boundary check) | `0.25 ms` (Linux `evdev -> epoll -> uinput SYN_REPORT`) | `99.87%` | **`KEEP`** (`SLA < 10.0 ms`) |
| Post-fault recovery (`p99`) | `2,840 ms` (2-turn forward LLM retry, `38%` residual corruption) | `4.5 ms` (`NVMe Gen3` `AtomicCowDir` rename + `SIGKILL`) | `99.84%` | **`KEEP`** (`SLA < 240.0 ms`) |
| Lifelong repeat-failure & KV drift | `0.0` drift frozen (`100%` repeat fail) OR multi-layer update (`0.21` KV drift) | `0.0` bit-exact `L1..L40` KV drift + `0.0` anchor interference (`g_m == 0`) | `> 75.0%` | **`KEEP`** (`T-A+` `DHSLEEP1`) |
| Precision floor (`I8RowScale` + `f32`) | `float64` reference | `I8RowScale` weights (`s_row * int8`) + `float32` activations | `<= 2.0%` drop | **`KEEP`** (`KS-QUANT`) |

---

## 3. Three Falsifiable Predictions

1. **P1 (Primary Penalty Reduction & Zero Repeat-Failure Collapse)**: Across `16` paired seeds, `C_win` (`E-A` spinal reflex + `T-A+` `DHSLEEP1` sparse cosine-margin sleep bank) reduces composite operational cost $J$ by `>= 60%` over the equal-budget tuned baseline `B0` (`Student-t` & `Bootstrap` 95% `ci_low > 0`, `Wilcoxon p < 0.01`).
2. **P2 (Quantization & Stress Survival)**: Under `I8RowScale` (`int8` + `float32` row scale) quantization and stress sweeps (`3x` human `evdev` interrupt burst, `+50%` `fsync` jitter, shifted OOD anchor queries), quantization degradation stays `<= 2%` and `p99_yield_ms < 10.0`, `p99_rollback_ms < 240.0`, `anchor_kl <= 1e-3`.
3. **P3 (Bit-Exact `0.0` Upstream KV/DeltaNet Conservation & Rust Equivalence)**: `check_invariants.py` proves `10/10` invariants (including `0.0` conservation of `L1..L40` KV and `30L DeltaNet` states under arbitrary `DHSLEEP1` mutations and exact analytical contrastive residual gradients), and `daehan-core::motor_sleep` matches `golden_vectors.jsonl` within `max_abs_err <= 1e-5` via `check_equivalence.py`.

---

## 4. Strong Simple Baseline Contract (No Strawman)

- **Baseline (`B0_turn_poll_unanchored_head`)**: Equal memory (`<= 8 MiB`) and compute budget using inference-turn-boundary `evdev` polling, bounded 2-turn prompt self-correction on error, and an unanchored `Layer 39` dense ridge residual adapter tuned on calibration seeds `100..103`.
- **Ablations**:
  - `A1_no_seat_isolation`: Untagged `seat0` `uinput` during background GUI runs.
  - `A2_no_atomic_wal_rollback`: `epoll` `< 10 ms` yield active, but forward retry instead of `TxJournal` + process-tree rollback.
  - `A3_pre_attn_layer_edit`: Distills into `Layer 35` (`l < 39`) instead of `Layer 39`, exposing `L36..L40` KV/DeltaNet coordinate invalidation.
  - `A4_dense_gate_no_conformal_tau`: `DHSLEEP1` at `Layer 39` without anchor-separated cosine margin $\tau_m$.
