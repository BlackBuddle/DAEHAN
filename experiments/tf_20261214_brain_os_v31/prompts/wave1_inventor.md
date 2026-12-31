<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# Wave 1A Brief — `tf-v31-inv` (HPE-BrainOS v3.1 Mathematical Formulation & `daehan-4070s` `E2` Probe)

## Scope & Strict File Ownership
- **Role**: `tf-v31-inv` (`gemini-4-carbon-high`)
- **Project Dir (read-only outside owned files)**: `D:\Project_Dir\AOS`
- **Read First (Max `<= 10` `read_file` calls total, `< 120K` context budget)**:
  1. `D:\Project_Dir\AOS\experiments\tf_20261214_brain_os_v31\locked_spec.md`
  2. `D:\Project_Dir\AOS\docs\ETHOS.md`
  3. `D:\Project_Dir\AOS\experiments\tf_20261213_brain_os_v3\probe_brain_os_v3.py` (reference v3 baseline probe to evolve cleanly into v3.1)
  4. `D:\Project_Dir\AOS\docs\BRAIN-OS-Literature-Review.md` (Section 4 reinforcements)
- **Owned Writable Files ONLY**:
  - `D:\Project_Dir\AOS\experiments\tf_20261214_brain_os_v31\probe_brain_os_v31.py`
  - `D:\Project_Dir\AOS\experiments\tf_20261214_brain_os_v31\results.json`
  - `D:\Project_Dir\AOS\experiments\tf_20261214_brain_os_v31\golden_vectors.jsonl`
  - `D:\Project_Dir\AOS\experiments\tf_20261214_brain_os_v31\per_seed_arms.jsonl`
  - `D:\Project_Dir\AOS\tmp\reports\tf-v31-inv.md`
- **NEVER** modify `crates/`, `openspec/`, `docs/`, or `experiments/tf_20261213_brain_os_v3/`.
- **Hygiene (`T0`)**: Use `# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0`, resolve `theory-forge/scripts` via `Path.home() / ".gemini" / "config" / "plugins" / "migrated-settings" / "skills" / "theory-forge" / "scripts"` (never hardcode literal Windows usernames or non-PolyForm license strings anywhere).

## Mandatory Mathematical & Physical Upgrades in `probe_brain_os_v31.py`
1. **Live `E3` `Profile-Target-daehan-4070s` as Primary Target**:
   - `RTX 4070 SUPER`: `vram_usable_gb = 10.8`, `vram_bw_gbs = 504.0`, `gpu_int4_gops = 142_000.0`, `pcie_bw_gbs = 25.0`, `p8_idle_watts = 15.13`, `p0_idle_watts = 52.0`.
   - `i7-11700K` + `32 GiB DDR4-3200`: `dram_usable_gb = 28.0`, `dram_bw_gbs = 44.0`, `dram_bw_std = 3.2`, `cpu_fma_gops = 245.0`, `cpu_fma_std = 16.0`, `cpu_lut_speedup = 3.85` (`AVX-512 VBMI vpermb + VNNI` `1.65-bit` LUT -> `~943 GOPS`; keep `3.10` on `Profile-Host-3070Ti` `AVX2`).
   - `Samsung 970 EVO Plus 1TB` (`Gen3 x4`, `600 TBW`, `128 GiB` raw `daehan-hippocampus`): `nvme_seq_2mb_gbs = 3.50`, `nvme_rand_4kb_gbs = 0.38`, `daily_tbw_quota_gb = 16.0`, widened `io_uring O_DIRECT` prefetch lookahead `l -> l+3..4` (hiding `80%` of `2 MB` sequential read time when `use_prefetched_landmark_kv=True`).
2. **`DHSLAB02` `40L` SuperSlab Packing Law (`dhslab_layout_efficiency`)**:
   - Model exact `DHSLAB01` (`1 Expert = 1 Slab`, `2 MiB` alignment across `40 * 256 = 10,240` experts -> `MAX_SLABS=4096` overflow & `2 MiB` per-expert tail waste) vs `DHSLAB02` (`40` layer-wise `2 MiB` SuperSlabs + `64 B`-aligned `ExpertSubSlice` table -> `< 0.5%` alignment overhead, `rho = 0.97` HugePage cohesion vs `0.78` on `KTransformers` `4 KB` non-SuperSlab pages and `0.72` on `Q4.5` `4 KB` mmap).
3. **`CacheBlend` Selective Boundary Cross-Attention Stitching (`cacheblend_stitched_recall` & `cacheblend_gpu_cost_ms`)**:
   - When `b_ssd >= 2` discontinuous NVMe KV slabs are recalled across multi-hop topic jumps (`discont_severity` $\in [0.15, 0.85]$ per step), unstitched KV concatenation (`alpha_cb = 0.0`, as in `B1`, `B1b_ktransformers_sosp25_static`, `A5_no_cacheblend_stitching`) suffers a physically grounded cross-attention boundary recall penalty $\Delta R_{\text{disc}} = 0.16 \cdot \text{discont\_severity} \cdot (1 - 1/\max(1, b_{\text{ssd}}))$.
   - Selective boundary recomputation of top $\alpha_{\text{cb}} \in [0, 0.25]$ (`0.08` default in `C_win`) high-deviation tokens on GPU hot cortex recovers $1 - \exp(-28.0 \cdot \alpha_{\text{cb}})$ of $\Delta R_{\text{disc}}$ (`~89.4%` recovery at $\alpha_{\text{cb}} = 0.08$) while paying exact GPU attention recompute latency $t_{\text{cb\_ms}}$ proportional to $\alpha_{\text{cb}} \cdot b_{\text{ssd}}$ (`~0.18–0.28 ms` on `RTX 4070 SUPER`). No free lunch: both the latency cost and recall recovery must appear honestly in `step_ms` and `kv_recall`!
4. **2-Stage Desktop GPU Sleep Power FSM (`gpu_sleep_power_fsm_step`)**:
   - Deterministic function `(idle_sec, scanout_active, deep_sleep_thresh_sec=1800.0) -> (state_code, idle_watts, wake_latency_ms, vram_reload_gb)`:
     - Active (`idle_sec <= 0.05`): `state=0 (P0)`, `52.0 W`, `0.0 ms`, `0.0 GB`.
     - Short/Display-Active Sleep (`scanout_active == 1` or `idle_sec < deep_sleep_thresh_sec`): `state=1 (P8)`, `15.13 W` (`0%` fan), `1.65 ms` wake, `0.0 GB` VRAM reload (`0` `D3cold` transitions while `scanout_active == 1`!).
     - Long-Absence Deep Sleep (`scanout_active == 0` and `idle_sec >= deep_sleep_thresh_sec`): `state=2 (DeepSleep)`, `1.20 W`, sequential `DHSLAB02` + hot VRAM restore over PCIe (`vram_loaded_gb / pcie_bw_gbs * 1000.0 + 35.0 ms`).
   - In trace steps with interactive pause-then-wake events (`is_wake_transition`, ~6% of steps), `A6_naive_d3cold_desktop_power` forces `D3cold` on short idle pauses and pays the amortized PCIe VRAM reload latency spike, whereas `C_win` holds `P8 (15.13 W)` and wakes in `1.65 ms`!
5. **All 11 Arms (`B0`, `B1`, `B1b_ktransformers_sosp25_static`, `B2`, `A1`..`A6`, `C_win_hpe_brain_os_v31`) + Dual Statistical Proof**:
   - Set primary `probe_gate.py` `results.json` comparison on `Profile-Target-daehan-4070s` (`16` seeds `0..15`, `min_improvement_rel = 0.60`, `wilcoxon_alpha = 0.01`) comparing `C_win_hpe_brain_os_v31` vs `B1_fiddler_quest_homogeneous_q4`, **AND** include a dedicated `sota_ktransformers_comparison` block in `results.json` running `probe_gate.evaluate_gate` directly on `C_win_hpe_brain_os_v31` vs `B1b_ktransformers_sosp25_static` (`min_improvement_rel = 0.20`, `wilcoxon_alpha = 0.01`, normal + all 4 stress suites) and asserting **BOTH** `gate["verdict"] == "PASS"` and `kt_gate["verdict"] == "PASS"` in `main()`!
   - Emit `per_seed_arms.jsonl`: one canonical JSON object per `(profile_id, arm_id, seed)` containing `q_etpot_ms`, `raw_tpot_ms`, `p99_step_ms`, `kv_recall_mean`, `cold_ram_gb`, `daily_nvme_gb`, `ssd_life_years`, `avg_idle_watts`, `vram_oom_events` so Stage 3 `/evidence-forge` ingests exact per-seed raw records with zero hand-editing.
   - Implement **10 invariants** in `get_invariants()` (all 8 updated to `daehan-4070s` constants + `CacheBlend` recall monotonicity + Power FSM wake bounds/fuzz) and **36 deterministic golden vectors** in `golden_vectors.jsonl`.

## Required `E2` Verification Commands (Must Exit `0`)
```powershell
python "D:\Project_Dir\AOS\experiments\tf_20261214_brain_os_v31\probe_brain_os_v31.py"
python "$HOME\.gemini\config\plugins\migrated-settings\skills\theory-forge\scripts\probe_gate.py" --input "D:\Project_Dir\AOS\experiments\tf_20261214_brain_os_v31\results.json"
python "$HOME\.gemini\config\plugins\migrated-settings\skills\theory-forge\scripts\check_invariants.py" --module "D:\Project_Dir\AOS\experiments\tf_20261214_brain_os_v31\probe_brain_os_v31.py"
```

## Report Output (`D:\Project_Dir\AOS\tmp\reports\tf-v31-inv.md`)
Write concise Korean summary starting with:
- Line 1: `STATUS: DONE` (or `FAILED` / `NEEDS_USER`)
- Line 2: `EVIDENCE: E2 — probe_gate PASS (vs B1 & vs B1b_KTransformers) + check_invariants 10/10 PASS`
Include exact numbers across all 11 arms on `Profile-Target-daehan-4070s` (plus `3070Ti` and `4080` summary), stress comparison (`C_win` vs `B1b_KT` and `B2`), and any `Blocker / Major / Nit` notes.
