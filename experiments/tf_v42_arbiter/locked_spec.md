<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 | Copyright (c) 2026 BlackBuddle -->
# Locked Experiment Spec — `/theory-forge` (apply)

- **Date**: `2027-01-02` | **Slug**: `v42_arbiter` | **Mode**: `apply`
- **Workspace Dir**: `experiments/tf_v42_arbiter`
- **Goal**: Falsify 3-Tier Causal-Separation + Critical Damping (`ζ = 1.0`, `200 ms` hysteresis) + Reload-Cost-Aware (`GD-Size`) VRAM/CPU Arbitration against an equal-budget Single-Threshold Immediate Eviction + Frequency-Only Baseline across `N = 16` paired mixed-workload seeds.

## 1. Canonical Form ($x, u, y, w, \mathcal{C}, J$)

| Symbol | Role | Domain / Dimensions | Units / Data Type | Notes |
|---|---|---|---|---|
| $x$ | Measured telemetry & workload state | $(\Delta V_{\text{ext}}, r_{\text{free}}, m_{\text{cold}}, p_{\text{therm}}, s_{\text{turn}}, s_{\text{seat0}}, s_{\text{rt}})$ | MiB, ratio, `[0,1]`, bool | Zero hardcoded app names |
| $u$ | Control output `(vram_delta_chunks, cpu_ai_core_pct, power_state, victim_mask)` | $\mathbb{Z} \times [0,100] \times \{0,1,2\} \times \{0,1\}^C$ | `64 MiB` chunks, `%`, enum, mask | Exported via `64 B` `DHARB001` shm |
| $y$ | Episode overhead (wasted reload latency + false eviction + oscillation chatter) | $\mathbb{R}_{\ge 0}$ | ms-equivalent (`lower is better`) | Measured over `10 ms` ticks (`300` ticks/seed) |
| $w$ | Workload disturbances | Mouse/typing, `+120..180 MiB` bursts, `LEASE_PINNED` turns, `>256 MiB / >=200 ms` contention, oscillating bursts, cold misses, thermal/TBW | Mixed stochastic trace | `N = 16` paired seeds + 2 stress regimes |
| $\mathcal{C}$ | Hard invariants | `0` false evictions on lightweight actions; `0` cache oscillation; `HARD_FLOOR` (`r_free < 0.12`) OOM protection; finite fallback on `NaN`/`Inf` | Hard bounds | Verified by `probe_gate.py` & `check_invariants.py` |
| $J(x, u, w)$ | Primary cost functional | Total wasted reload latency + false-eviction & chatter cost (ms) | ms (`lower is better`) | Paired Wilcoxon signed-rank `p < 0.05` |

## 2. Fundamental Limit Gap Table (`KS-U1` Guard)

| Metric | Simple Baseline (Immediate + Freq-Only) | Fundamental Limit (Oracle / Belady-Cost) | Target Gap |
|---|---|---|---|
| Lightweight-action false evictions | High (`> 0` on `+120..180 MiB` / `seat0`) | `0` evictions | `100%` elimination |
| Cache oscillation reversals | High on alternating bursts | `0` reversals | `100%` elimination (`ζ = 1.0`, `200 ms` hysteresis) |
| Reload latency per evicted MiB | Frequency-only ignores reload cost & size | `GD-Size` (`freq * reload_us / bytes`) lower bound | `>= 35%` reduction in wasted reload latency |

## 3. Three Falsifiable Predictions

1. **P1 (Zero False Evictions on Lightweight Actions)**: Mouse moves, prompt typing, and `+120..180 MiB` lightweight launches incur exactly `0` chunk evictions across all `N = 16` seeds.
2. **P2 (Zero Oscillation Under Bursty Contention)**: Critical damping (`ζ = 1.0`) + `200 ms` hysteresis produces `0` direction reversals (chatter) during oscillating contention bursts while still yielding smoothly under sustained `> 256 MiB / >= 200 ms` contention and strictly protecting `VRAM_free < 12%` (`HARD_FLOOR`).
3. **P3 (Statistical & Quantized Superiority)**: Across `N = 16` paired seeds, the candidate achieves `>= 30%` lower composite reload/chatter penalty than the equal-budget baseline (`Wilcoxon p < 0.05`, `Q8` quantized score drop `< 5%`, latency ratio within budget, `6/6` invariants PASS).
