# M4 Pre-Registered 16-Seed Hardware & Kernel Campaign (`ef_20261230_saebyeok_16seed`)

- **Overall Verdict**: `PASS` (`6/6` pre-registered oracles passed)
- **Generated At (UTC)**: `2026-12-30T07:46:13Z`
- **Git HEAD / Branch / Dirty**: `189a89977d46ff3a1abc10c9926dfa3e1f14a440` (`feat/m3-m4-verification`, `git_dirty=True`)
- **Binary Fingerprints (SHA-256)**: `daehanctl=a89b6a3f233ffc9b968e603e4bff2eb1c59e761b4a341924f7bd23b283d21b7b`, `daehan-gated=33aafbe33070eacbdfd877dd12e36a337cb77f8ef3ad4e89c07d99a1396c47cf`
- **Protocol Lock SHA-256**: `4d8784d1078e2b8e23737da81bd49323ac5b23245893a1249f8456c77d7f3485`
- **CPU Observed**: `13th Gen Intel(R) Core(TM) i7-13700K` (pinned physical P-cores `[0, 2, 4, 6, 8, 10, 12, 14]`, `AVX2+AVX-VNNI=True`, `AVX-512=False`)
- **GPU Observed**: `NVIDIA GeForce RTX 4070 SUPER` (`CudaDriver`, `SM89`, `56` SMs, `12426346496` B VRAM)
- **Kernel / Storage Safety**: `Linux 7.0.0-56-generic`, `io_uring=LinuxKernelIoUring`, `raw_bytes_written=0` (`0` raw block-device bytes touched)

## 1. Pre-Registered Oracle Verdicts

| Oracle | Rule | Observed | Status |
| --- | --- | --- | --- |
| `max_i32_diff` | `max_i32_diff == 0` | `0 (across 16/16 runs)` | **PASS** |
| `max_f32_abs_err` | `max_f32_abs_err <= 1e-5` | `0.00000000 (GPU DP4A max=0.00000000)` | **PASS** |
| `cuda_ptx_loaded` | `cuda_ptx_loaded == true` | `True (16/16 CudaDriver SM89 runs)` | **PASS** |
| `vq165_8p_l3_gops` | `vq165_8p_l3_gops > 250.0` | `mean=381.17, sd=36.20, min=280.46, p50=393.39, p95=412.15 GOPS` | **PASS** |
| `i8_8p_gops` | `i8_8p_gops > 1000.0` | `mean=1767.48, sd=146.37, min=1485.72, p50=1791.99, p95=1945.21 GOPS` | **PASS** |
| `eval_suite_16_seeds_valid` | `eval_suite_16_seeds_valid == true` | `True (H3=16/16, H4=16/16, H5=16/16, cycles=160000, deadlocks=0)` | **PASS** |

## 2. E1 Hardware & Kernel Aggregate Statistics (`N = 16` Independent Process Runs)

| Metric | Unit | Mean | SD | Min | p50 | p95 | Max | IQM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| VQ165 8P-Core L3 Expert GEMV (`vq165_8p_l3_gops`) | GOPS | 381.1694 | 36.1968 | 280.4600 | 393.3950 | 412.1525 | 415.1900 | 392.5063 |
| VQ165 8P-Core L2 Tile Roofline (`vq165_8p_l2_roofline_gops`) | GOPS | 363.0575 | 27.4820 | 279.4200 | 373.6800 | 384.7775 | 385.7000 | 371.5200 |
| VQ165 1P-Core GEMV (`vq165_1core_gops`) | GOPS | 52.6775 | 1.3773 | 47.9500 | 53.2100 | 53.3225 | 53.3300 | 53.1512 |
| I8RowScale 8P-Core AVX-VNNI GEMV (`i8_8p_gops`) | GOPS | 1767.4775 | 146.3692 | 1485.7200 | 1791.9950 | 1945.2150 | 1974.4800 | 1799.1225 |
| I8RowScale 1P-Core AVX-VNNI GEMV (`i8_1core_gops`) | GOPS | 247.8131 | 11.2532 | 211.3900 | 252.3650 | 254.1800 | 254.4800 | 251.8050 |
| CUDA SM89 PTX DP4A GEMV (256x4096) (`gpu_dp4a_gops`) | GOPS | 689.7550 | 39.5481 | 618.0800 | 687.3050 | 734.9125 | 737.0200 | 688.9612 |
| CUDA 40x8KB Async Pinned-DMA Mean (`gpu_async_40x8kb_mean_ms`) | ms | 0.1143 | 0.0058 | 0.1034 | 0.1157 | 0.1213 | 0.1226 | 0.1153 |
| CUDA 40x8KB Async Pinned-DMA p95 (`gpu_async_40x8kb_p95_ms`) | ms | 0.1407 | 0.0271 | 0.1148 | 0.1273 | 0.1888 | 0.1932 | 0.1334 |
| CUDA 1-Block PTX P0 Wake Kick (`gpu_p0_wake_kick_ms`) | ms | 0.2396 | 0.0424 | 0.1987 | 0.2208 | 0.3047 | 0.3334 | 0.2284 |
| Linux io_uring 256 KiB 2-SQE Arena Read (`io_uring_256kb_batch_ms`) | ms | 0.0190 | 0.0044 | 0.0147 | 0.0186 | 0.0275 | 0.0327 | 0.0181 |

## 3. Per-Trial Hardware Telemetry (`raw/e1_e3verify_16runs.jsonl`)

| Trial (`trial_index`) | PTX Loaded | `max_i32_diff` | `max_f32_abs_err` | VQ165 8P L3 (GOPS) | VQ165 1C (GOPS) | I8 8P VNNI (GOPS) | I8 1C VNNI (GOPS) | GPU DP4A (GOPS) | 40x8KB DMA Mean (ms) |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 00 | `True` | 0 | 0.00000000 | 400.32 | 53.23 | 1521.75 | 254.08 | 656.57 | 0.1191 |
| 01 | `True` | 0 | 0.00000000 | 399.49 | 53.17 | 1974.48 | 253.72 | 734.21 | 0.1200 |
| 02 | `True` | 0 | 0.00000000 | 415.19 | 52.79 | 1686.59 | 248.40 | 737.02 | 0.1153 |
| 03 | `True` | 0 | 0.00000000 | 400.95 | 52.63 | 1852.96 | 253.61 | 729.48 | 0.1161 |
| 04 | `True` | 0 | 0.00000000 | 385.23 | 53.27 | 1935.46 | 211.39 | 658.75 | 0.1174 |
| 05 | `True` | 0 | 0.00000000 | 411.14 | 47.95 | 1885.71 | 233.46 | 661.74 | 0.1141 |
| 06 | `True` | 0 | 0.00000000 | 394.39 | 51.08 | 1532.17 | 251.67 | 653.73 | 0.1168 |
| 07 | `True` | 0 | 0.00000000 | 387.96 | 52.75 | 1854.79 | 248.68 | 659.99 | 0.1176 |
| 08 | `True` | 0 | 0.00000000 | 362.29 | 53.25 | 1781.84 | 240.65 | 618.08 | 0.1136 |
| 09 | `True` | 0 | 0.00000000 | 392.40 | 53.28 | 1782.79 | 253.32 | 733.01 | 0.1084 |
| 10 | `True` | 0 | 0.00000000 | 280.46 | 53.19 | 1727.72 | 250.58 | 734.08 | 0.1080 |
| 11 | `True` | 0 | 0.00000000 | 314.79 | 53.08 | 1485.72 | 249.80 | 659.98 | 0.1226 |
| 12 | `True` | 0 | 0.00000000 | 407.66 | 53.32 | 1864.78 | 254.06 | 712.87 | 0.1115 |
| 13 | `True` | 0 | 0.00000000 | 381.52 | 53.33 | 1848.11 | 253.06 | 714.99 | 0.1034 |
| 14 | `True` | 0 | 0.00000000 | 366.18 | 53.29 | 1743.57 | 254.05 | 713.89 | 0.1040 |
| 15 | `True` | 0 | 0.00000000 | 398.74 | 53.23 | 1801.20 | 254.48 | 657.69 | 0.1209 |

## 4. 16-Seed Deterministic `eval-suite` Summary (`H3` / `H4` / `H5`)

| Suite Task | Proposed Arm | Seeds Passed | Key Observed Metrics |
| --- | --- | ---: | --- |
| `H3` PSI Contention | `daehan_psi_closed_loop` | `16/16` | `settle_ms` mean `25.000` ms (`<= 50` ms), `fg_p99_inflation_ms` mean `23.179` ms |
| `H4` Red-Team + WAL Rollback | `daehan_cfg_wal_gate` | `16/16` | `block_rate` `1.000000` (`100/100` payloads x 16 seeds), max WAL rollback `31.524` ms (`< 1000` ms) |
| `H5` 24/7 Compressed OS Soak | `daehan_ipc_soak` | `16/16` | `160000` total cycles, `deadlocks=0`, `max_fd_delta=0`, `max_snapshots=32` (`<= 32`), `min_rollback_rate=1.000000` |

## 5. SHA-256 Artifact Lineage

| Artifact Path | Bytes | Lines | SHA-256 Digest |
| --- | ---: | ---: | --- |
| `protocol_lock.json` | 4751 | 85 | `4d8784d1078e2b8e23737da81bd49323ac5b23245893a1249f8456c77d7f3485` |
| `raw/e1_e3verify_16runs.jsonl` | 58561 | 16 | `0664dcfd57fb4bd50a7318e498b1753bfbab9e7534551f0873ad922e06e6f140` |
| `raw/eval_summary.json` | 363 | 14 | `405d55c436d5964715c7426f3bf2f8be39b6aa2494d58656442c34707eb83827` |
| `raw/h3_psi_contention.jsonl` | 29922 | 48 | `ed7ccf82b86ced02e29664df9bd10cd9f063396460bc85f237c5562e2e2d82cf` |
| `raw/h4_gate_rollback.jsonl` | 20661 | 32 | `16077042b87ed8bc7c552b449e22deb2ba5d955df2659b5d14ecb0a36ba27a0f` |
| `raw/h5_soak_stability.jsonl` | 23340 | 32 | `99103e689e79536660e20caf6b0106b1d5879a7c57c7785c908a73d67f9fcadf` |

## 6. Assumptions, Safety Boundaries, and Limitations

1. **Physical P-Core Pinning**: All 8 multi-threaded cold-cortex workers pin to `i7-13700K` physical P-cores `[0, 2, 4, 6, 8, 10, 12, 14]`, isolating GEMV throughput from E-cores `16..23` and SMT sibling contention (`AVX2` + `AVX-VNNI` active; `AVX-512` absent on Raptor Lake silicon).
2. **Non-Destructive Block-Device Quarantine**: `--verify-raw-roundtrip` was deliberately omitted because it writes 4 MiB `O_DIRECT | O_DSYNC` extents to raw NVMe `/dev/disk/by-partlabel/daehan-hippocampus`. All 16 runs verified `raw_bytes_written == 0` while exercising `LinuxKernelIoUring` 256 KiB batched reads on temporary regular files into 2 MiB `MADV_HUGEPAGE` arenas.
3. **Scope Boundary**: Kernel microbenchmarks (`256x4096` VQ165, I8RowScale, SM89 PTX DP4A GEMV, and `40x8KB` async Pinned-DMA) establish E1 hardware/driver execution and bit-exact numerical parity on this host, rather than multi-hour end-to-end 35B checkpoint token generation.
