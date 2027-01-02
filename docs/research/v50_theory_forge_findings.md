<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# DAEHAN v5.0 `/theory-forge` Falsification & Institutional Memory Archive

- **Date**: `2027-01-02`
- **Target Architecture**: `docs/ETHOS-v5.md` (`4-A + Conditional 4-B Hybrid OS`, `8-Crate` `daehan-comp`, `NVIDIA RTX 4070 SUPER / nvidia-open LTS` + `x86_64`)
- **Verification Harness**: `probe_gate.py` (`N = 16` paired seeds, Student-$t$ & Bootstrap 95% CI, Wilcoxon signed-rank `p < 0.05`, latency/p99/RAM/quantization/stress budgets) + `check_invariants.py` (`6/6` or `7/7` invariants) + independent `Gemini Carbon (High)` cross-audit (`v5-auditor`).

---

## Summary Table (All 4 Bottlenecks Independently Re-Verified)

| Lab (`experiments/`) | Milestone | Fair Equal-Budget Baseline | Candidate | Primary Metric Delta | Wilcoxon `p` (1-sided) | Invariants | Status |
|---|---|---|---|---|---:|---|---|
| `tf_v50_tier3_nvme_pack` (**A**) | `v4.5` (`W9A`) | `Base-1L` (`241.00 ms`, `< LRU 243.17 ms`) | Ochiai `2 MiB` Packing + `l -> l+3..4` Lookahead | `242.97 -> 180.71 ms/tok` (**`-25.63%`**, `4.12 -> 5.53 tok/s`) | `0.000241` | `6/6 PASS` | **PROMOTE** |
| `tf_v50_multiws_fovea_sched` (**B**) | `v4.5` (`W9B`) | `RR-GlobalDiff` (`<= 5.0%` GPU) | Whittle-AoII + `ref_luma` Efference + Cross-WS Pack | AoII `349.52 -> 57.98 ms` (**`-83.41%`**, `100.0%` recall `146/146`, GPU `4.05%`) | `0.000241` | `6/6 PASS` | **PROMOTE** |
| `tf_v50_sleep_consolidate` (**C**) | `v4.8` (`W10A`) | `fixed_r32_periodic_replay` (`<= 16 GB/day`) | Lyapunov TBW + KL-Trust-Region + Fisher/EWC Rank | Risk `J`: `0.7997 -> 0.1749` (**`-78.13%`**, KL `0.0366 -> 0.0059`, TBW `12.38 GB/d`) | `0.000241` | `7/7 PASS` | **PROMOTE** |
| `tf_v50_rt_vla_sched_ext` (**D**) | `v4.8` (`W10B`) | `baseline_fifo_shared` (`M=4` cores) | EDF-Slack + Hard-CBS + Pre-Decode Yield (`DHARB001.reserved[12]`) | Loss `J`: `1,001.72 -> 576.40 ms` (**`-42.46%`**, VLA `p99 0.947 ms`, `0` misses) | `0.000241` | `6/6 PASS` | **PROMOTE** |

---

## Independent Audit Findings & Porting Caveats (`v5-auditor`)

1. **Bottleneck A (`tf_v50_tier3_nvme_pack`) — Packing Drives Saturated Gain**
   - In NVMe-saturated regimes (`T_io ≈ 4–5 × T_comp`), offline `2 MiB` **Ochiai co-activation packing** (`84.8%` purity in synthetic traces) drives `-24.88%` of the `-25.63%` latency reduction; `l -> l+3..4` lookahead alone adds hit rate (`92.8%`) and cuts CPU/RAM to `0.432x` / `0.340x`.
   - **Porting Requirement (`W9A`)**: Real `100B~235B` checkpoints have softer co-activation purity than 4-clique synthetic traces, and un-repacked GGUF uses raw ID order — ship an offline `DHSLAB02` extent-repacking tool (`pack-slab`) before expecting full `25%` gains.
   - **Safe Fallback Verified**: On `pure_uniform_zero_mi`, prefetch drops cleanly to `0.0/tok` (`-0.058%`).

2. **Bottleneck B (`tf_v50_multiws_fovea_sched`) — Honest CPU Trade-off & Low-Contrast ROI Guard**
   - Popup/error recall improved `95.89% -> 100.0%` (`146/146`, `0` missed) at `4.05%` mean GPU share (`max 4.24% <= 5.0%`), with stress `all_8ws_high_motion_scroll` `-81.69%` (`71.1% -> 100.0%`) and `critical_error_on_idle_ws` `-83.03%`.
   - **Honest Trade-off**: CPU scheduling overhead is `1.546x` (`p99 1.599x`) in Python due to per-tick 8-WS metadata updates (`< 15 us/frame` once ported to Rust).
   - **Porting Requirement (`W9B.2`)**: Add slow (`1–2 s`) baseline `ref_luma` resync inside `ActionRoiHint` so low-contrast (`delta_luma ~ 30`) alerts overlapping self-scroll regions cannot be permanently absorbed.

3. **Bottleneck C (`tf_v50_sleep_consolidate`) — RAM-First KL Gate Before Flush**
   - Zero base-slab mutation, separated `cal_anchors(24)` vs `test_anchors(32)` (`0` anchor violations, `max TBW 13.66 <= 16.0 GB/day`), stress `corrupted_episode_burst` `-87.84%` (`160 -> 0` bad commits).
   - **Porting Requirement (`W10A.2`)**: Evaluate the `cal_anchors` KL trust-region gate in RAM *before* issuing `DHSLEEP1` disk writes so rejected attempts consume `0 B` NVMe TBW. Align OpenSpec rank notation with `{0, 16, 32, 64, 96, 128}`.

4. **Bottleneck D (`tf_v50_rt_vla_sched_ext`) — Pre-Decode Yield + CBS Isolation**
   - VLA `p99` jitter dropped `2.108 -> 0.947 ms` (`max 0.985 < 2.0 ms`, `0` RT misses) while LLM decode held `42.38 tok/s` (`81.50%`, `-2.57%p` vs SLA-failing `baseline_fifo_shared` `43.72 tok/s`, and `+12.2%..+66.8%` above SLA-passing static baselines).
   - Fits strictly inside existing `DHARB001.reserved[12]` (`+0 B` ABI change, `u16/Q0.8` quantization drop `+0.01%`).
   - **Porting Requirement (`W10B.2`)**: Publish explicit `saebyeok` timer period/phase into `DHARB001.reserved` for causal `next_nom_wake` prediction.
