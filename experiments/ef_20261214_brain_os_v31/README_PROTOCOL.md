<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# Experiment Protocol: `brain_os_v31`

- **Directory**: `ef_20261214_brain_os_v31`
- **Domain**: `general` (sub-profile: `systems`)
- **Mode**: `camera-ready` (pre-registered lock `1d7d1c7a510f7850900d58a4309456152082b741a0556bc7ffa1a9783d7a87cd`)
- **Alpha / Correction**: `0.01` / `holm` (`min_effect_delta = 0.33`)
- **Minimum Seeds**: `16` (`11` arms × `16` paired seeds = `176` trials on `Profile-Target-daehan-4070s`)

## Registered Claims
- **H1 (`H1_qetpot_vs_fiddler_q4`)**: `C_win_hpe_brain_os_v31` vs `B1_fiddler_quest_homogeneous_q4` on `q_etpot_ms` (lower is better)
- **H2 (`H2_qetpot_vs_ktransformers_sosp25`)**: `C_win_hpe_brain_os_v31` vs `B1b_ktransformers_sosp25_static` on `q_etpot_ms` (lower is better)
- **H3 (`H3_nvme_endurance_vs_static_lambda`)**: `C_win_hpe_brain_os_v31` vs `B2_static_lambda_offline_router` on `daily_nvme_gb` (lower is better)
- **H4 (`H4_cacheblend_boundary_recall`)**: `C_win_hpe_brain_os_v31` vs `A5_no_cacheblend_stitching` on `kv_recall_mean` (higher is better)
- **H5 (`H5_p8_sleep_fsm_vs_naive_d3cold`)**: `C_win_hpe_brain_os_v31` vs `A6_naive_d3cold_desktop_power` on `q_etpot_ms` (lower is better)

## Quickstart Commands
1. Edit `protocol_lock.json` (fill `domain_metadata`, claims, and `threats_to_validity`).
2. Freeze the protocol before collecting trials:
```bash
python protocol_scaffold.py lock --exp-dir "D:\Project_Dir\AOS\experiments\ef_20261214_brain_os_v31"
```
3. Append raw trial records to `raw/*.jsonl` and run statistical verification:
```bash
python stats_oracle.py --protocol "D:\Project_Dir\AOS\experiments\ef_20261214_brain_os_v31\protocol_lock.json" --raw-dir "D:\Project_Dir\AOS\experiments\ef_20261214_brain_os_v31\raw" --out "D:\Project_Dir\AOS\experiments\ef_20261214_brain_os_v31\derived\verdict.json"
```
4. Compile lineage-verified manuscript tables and figures:
```bash
python provenance_compiler.py --protocol "D:\Project_Dir\AOS\experiments\ef_20261214_brain_os_v31\protocol_lock.json" --verdict "D:\Project_Dir\AOS\experiments\ef_20261214_brain_os_v31\derived\verdict.json" --raw-dir "D:\Project_Dir\AOS\experiments\ef_20261214_brain_os_v31\raw" --format gfm --out "D:\Project_Dir\AOS\experiments\ef_20261214_brain_os_v31\derived\tables_figures.md"
```
