# Experiment Protocol: `daehan_paper`

- **Directory**: `ef_20261213_daehan_paper`
- **Domain**: `general` (sub-profile: `systems`)
- **Mode**: `camera-ready`
- **Alpha / Correction**: `0.05` / `holm`
- **Minimum Seeds**: `16`

## Registered Claims
- **C1**: `proposed` vs `baseline` on `primary_metric` (continuous)
- **C2**: `proposed` vs `baseline` on `primary_metric_2` (continuous)
- **C3**: `proposed` vs `baseline` on `primary_metric_3` (continuous)
- **C4**: `proposed` vs `baseline` on `primary_metric_4` (continuous)
- **C5**: `proposed` vs `baseline` on `primary_metric_5` (continuous)

## Quickstart Commands
1. Edit `protocol_lock.json` (fill `domain_metadata`, claims, and `threats_to_validity`).
2. Freeze the protocol before collecting trials:
```bash
python protocol_scaffold.py lock --exp-dir "D:\Project_Dir\AOS\experiments\ef_20261213_daehan_paper"
```
3. Append raw trial records to `raw/*.jsonl` and run statistical verification:
```bash
python stats_oracle.py --protocol "D:\Project_Dir\AOS\experiments\ef_20261213_daehan_paper\protocol_lock.json" --raw-dir "D:\Project_Dir\AOS\experiments\ef_20261213_daehan_paper\raw" --out "D:\Project_Dir\AOS\experiments\ef_20261213_daehan_paper\derived\verdict.json"
```
4. Compile lineage-verified manuscript tables and figures:
```bash
python provenance_compiler.py --protocol "D:\Project_Dir\AOS\experiments\ef_20261213_daehan_paper\protocol_lock.json" --verdict "D:\Project_Dir\AOS\experiments\ef_20261213_daehan_paper\derived\verdict.json" --raw-dir "D:\Project_Dir\AOS\experiments\ef_20261213_daehan_paper\raw" --format gfm --out "D:\Project_Dir\AOS\experiments\ef_20261213_daehan_paper\derived\tables_figures.md"
```
