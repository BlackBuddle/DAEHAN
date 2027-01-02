<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# DAEHAN v4.2 `/theory-forge` Falsification & Institutional Memory Archive

- **Date**: `2027-01-02`
- **Baseline Commit**: `15c075e` (Wave 7) -> `v4.2` AI-Native OS Core (`Wave 8-1` + `Wave 8-2`)
- **Verification Harness**: `probe_gate.py` (`N = 16` paired seeds, Student-$t$ & Bootstrap 95% CI, Wilcoxon signed-rank `p < 0.05`, latency/p99/RAM/quantization/stress budgets) + `check_invariants.py` (`6/6` numerical & physical invariants).

---

## 1. Proven Win #1 — `tf_v42_arbiter` (3-Tier Causal Resource Arbiter + `GD-Size` Reload-Cost Cache)

- **Artifact**: `experiments/tf_v42_arbiter/{locked_spec.md,probe_arbiter.py,results.json,summary.json,decision_card.md}`
- **Production Port**: `crates/daehan-contract/src/arbiter_shm.rs` (`64 B` `DHARB001`), `crates/daehan-core/src/arbiter.rs`, `crates/daehan-cortex-gpu/src/hot_kernels/{borrow_vram.rs,runtime.rs}`, `crates/daehand/src/{endocrine_tick.rs,daemon.rs}`, `probes/daehan_sched_ext.{bpf.c,loader.c}`.
- **Fair Non-Strawman Baseline Audit Fix**: Initial baseline used lower trigger (`115 MiB`) and artificial cold-miss/thermal evictions; independent `Carbon High` review flagged this, and we replaced it with a fair equal-budget baseline (`256 MiB` / `free < 0.15`, restore `>= 0.25`, zero artificial cold-miss/thermal eviction).

| Metric (`N = 16` paired seeds) | Fair Baseline | Candidate (`4-Factor Causal + ζ=1.0 + GD-Size`) | Result |
|---|---:|---:|---|
| Mean Episode Overhead Cost | `3,825.72 ms` | **`357.71 ms`** | **`-90.65%`** (`+3,468.01 ms` saved), **PASS** |
| 95% CI (Student-$t$ / Bootstrap) | — | `[3272.89, 3663.12]` / `[3303.04, 3639.26]` | Excludes `0`, **PASS** |
| Wilcoxon Signed-Rank (`W+ = 136, W- = 0`) | — | **`p_one_sided = 0.000241`** | `p < 0.05`, **PASS** |
| Cache Oscillations (`16` seeds total) | `240` | **`0`** | `100%` eliminated, **PASS** |
| Light-Action False Evictions / OOM Breaches | `0` / `0` | **`0` / `0`** | **PASS** |
| Latency / `p99` / RAM Ratio | `1.000x` | `0.997x` / `0.998x` / `0.975x` | **PASS** |
| `Q8` Causal Quantization Drop | — | `+0.00%` | **PASS** |
| Stress (`oscillating_bursty` / `thermal_cold_miss`) | — | `+95.53%` / `+90.22%` | **PASS** |
| Invariants (`check_invariants.py`) | — | **`6/6 PASS`** (`GRAD/JAC/FUZZ/MONO/CONSERVE/SCALE`) | **PASS** |

### Live Hardware Lesson (`daehan-4070s` RTX 4070 SUPER, `12,282 MiB` VRAM)
- Resident `Qwen4-35B-A3B` intentionally packs VRAM to `1,515 MiB` free (`12.34% >= 12.0%` floor).
- Initial `arbiter.rs` used `external_vram_delta_mib > 256.0 || vram_free_ratio < 0.15`, which treated DAEHAN's own `12.34%` steady-state headroom as external contention (`delta=-1` at idle).
- **Root-Cause Fix**: Gated `soft_free_ratio (0.15)` strictly on real measured external demand (`external_vram_delta_mib > trigger_mib`), while keeping `HARD_FLOOR (< 12%)` unconditional for OOM protection. Verified live on `daehan-4070s`: `vram_target_delta_chunks == 0`, `evicted_bytes_last_tick == 0` at idle `12.34%` free VRAM, and `daehan_sched_ext_loader --verify-shm` `DHARB001 OK`.

---

## 2. Proven Win #2 — `tf_v42_fovea_diff` (Fovea + Efference-Copy Self-Action Subtraction Tile Selector)

- **Artifact**: `experiments/tf_v42_fovea_diff/{locked_spec.md,probe_fovea.py,results.json,summary.json,decision_card.md}`
- **Production Port**: `crates/daehan-core/src/fovea_tiles.rs`, `crates/daehan-cortex-gpu/src/{cuda_driver_ffi.rs,dmabuf_import.rs}`, `crates/daehanctl/src/os_bus_http_v42.rs`.

| Metric (`N = 16` paired seeds) | Full-Frame `27L ViT` | Naive Global Diff | Candidate (`Fovea + Efference-Copy`) | Result |
|---|---:|---:|---:|---|
| Mean ViT Patch Token Cost | `47,100.0` | `5,913.5` | **`2,383.5`** | **`-94.94%`** vs Full / **`-59.69%`** vs Diff, **PASS** |
| Wilcoxon Signed-Rank (`W+ = 136, W- = 0`) | — | — | **`p_one_sided = 0.000241`** | `p < 0.05`, **PASS** |
| Unexpected Popup / Error Recall (Outside + Inside ROI) | `100.0%` | `100.0%` | **`100.0%` (`834/834`, `0` missed)** | **PASS** |
| `u8` Quantization Drop | — | — | `+0.00%` | **PASS** |
| Stress (`high_motion_scroll` / `popup_inside_self_roi`) | — | — | `+90.96%` / `+94.94%` (`0` missed) | **PASS** |
| Invariants (`check_invariants.py`) | — | — | **`6/6 PASS`** | **PASS** |

---

## 3. Pruned / Rejected Dead-Ends (Never Repeat)
1. **App-Name Hardcoding for Resource Arbitration**: Rejected in favor of 3-tier structure (4 fixed *workload-state* rules + measured contention + optional external `arbiter_policy.json`).
2. **Duplicate Guard Wrapper Beside `daehan-gate`**: Rejected; unified `daehan-gate` taint/approval and Solace `GoalHijackGuard` under one `GuardMode::{Off, Audit, Enforce}` (`Desktop` default `Audit`, `Saebyeok` default `Enforce` with `Off` forbidden) while keeping `seat0` physical brake and `< 0.24 s` `TxJournal` rollback permanently active.
3. **Passing Raw `fd` Directly to `cuImportExternalMemory` (`OPAQUE_FD`)**: Caught by independent audit — CUDA assumes ownership of `fd` on success, risking double-`close`; fixed by passing `dup(fd)` (closing `dup_fd` on error).
4. **64-Bit `BlockKey` Hash Round-Trip as JSON Float**: Caught in live `E3` (`tip_hi > 2^53` lost low bits through `f64` JSON parsing); fixed via exact `tip_hi_hex` / `tip_lo_hex` string encoding.

---

## 4. Coupled User Idle / Reserve Dial (`VRAM ↔ RAM ↔ NVMe SSD ↔ CPU/tok/s`) — Live `E3` (`29dd589`)

- **Production Modules**: `crates/daehan-core/src/idle_budget.rs` (`269 LOC`, pure safe, `0` IO), `crates/daehand/src/{inference.rs,daemon.rs}`, `crates/daehanctl/src/{os_bus_http_v42.rs,os_bus_http.rs}`, `crates/daehand/tests/{w8a_arbiter_e2.rs,w8d_tier3_kv_hub_e2.rs}`.
- **Audit Lessons Fixed Before `E3`**:
  1. **Recoverable-VRAM Baseline Invariance**: Initial `baseline_vram_free_mib` ratcheted upward when the user dial freed VQ chunks (`60%`), causing `ResourceArbiter` to misinterpret restoring chunks (`60% -> 12%`) as external contention and wipe caches `200 ms` later. Fixed by measuring `recoverable_vram_free_mib = vram_free_mib + active_vq_chunks * 64.0` and re-anchoring after `apply_coupled_tier_plan`.
  2. **Wake Reserve Preservation**: Idle expiry (`80%` standby) initially overwrote `vram_headroom_pct` and cleared `coupled_ple_budget_cap_mib`. Fixed by keeping `active_user_reserve_pct` / `coupled_ple_budget_cap_mib` separate so `prepare_for_turn_wake()` restores the user's exact configured reserve (`12%` or `60%`).
  3. **Honest Tier-3 Reporting & Safety Clamping**: `coupled_ssd_tier3_gate` genuinely gates `prefetch_ahead`, unattached `Tier3NvmePrefetcher` reports `attached: false` / `ssd_tier3_prefetch_active: false`, `cpu_ai_core_pct` uses `.min()` clamping protecting `FLAG_HARD_FLOOR | FLAG_LEASE_PINNED | FLAG_RT_ROBOT_ACTIVE`, and `v42_telemetry.json` writes atomically via rename.

### Live Bare-Metal Results (`daehan-4070s` RTX 4070 SUPER `12,282 MiB`, Resident `Qwen4-35B-A3B`)

| Dial Step (`POST /v1/os/arbiter`) | `nvidia-smi` Free VRAM | GPU VQ Chunks | RAM Slab Reclaim / PLE Cap | `cpu_ai_core_pct` | Chat Completion (`HTTP 200`, `max_tokens=64`) |
|---|---:|---:|---|---:|---|
| `A_12pct` (`12.0%`) | `1,451 MiB` | `110 / 256` | `false` / `2,048 MiB` | `60%` | `64 tok / 2.557 s` (`25.03 wall tok/s`) |
| `B_45pct` (`45.0%`) | **`5,355 MiB`** (`+3,904 MiB`) | `49 / 256` | `false` / `2,048 MiB` | `59%` | `64 tok / 2.073 s` (`30.88 wall tok/s`) |
| `C_60pct` (`60.0%`) | **`7,147 MiB`** (`+5,696 MiB`) | `21 / 256` | `true` / `1,536 MiB` (`-512 MiB`) | `45%` | `64 tok / 6.705 s` (`9.54 wall tok/s`) |
| `D_12pct_recovery` (`12.0%`, `+2.5 s`) | **`1,451 MiB`** | **`110 / 256`** | `false` / `2,048 MiB` | `60%` | `38 tok / 2.069 s` (`18.37 wall tok/s`), `evicted=0`, `delta=0` |

- **`SharedKvHub` 64-Bit Hex Branching `E3`**: `attach(200)` (`0x2a061e4447f074b7` / `0x1843a3e4a42a6902`) -> `fork(201, 3 branches)` -> `append(200)` -> `commit(200, promoted=1, pruned=2, copy_bytes=0)`.
- **Tier-3 / Safety**: `raw_partlabel_present=true`, `attached=false`, `lookahead_layers=0`, `model.daehan-sleep = 16,777,216 B` untouched, 3 services (`daehan-gated`, `daehand`, `daehan-openai`) `active`.
