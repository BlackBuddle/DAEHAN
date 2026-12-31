# 새벽(SAEBYEOK) 컴팩트 인계 (`HANDOFF.compact.md`, 2026-12-30)

- **경로**: `/home/young/orca/projects/saebyeok` (`BlackBuddle/DAEHAN` 인플레이스 복제, 1차 38파일 +6,997/-630 패치 적용)
- **실측 증거 (`e3-verify` V2, `i7-13700K` + `RTX 4070 SUPER 12GB`, `T0 PASS`)**:
  - `VQ165` 1-P코어: `23.25 → 49.32~53.11 GOPS` (`2.12x~2.28x`)
  - `VQ165` 8-P코어 L3: `102.44 → 355.25 GOPS` (**`3.47x`**) / L2: `80.23 → 301.33 GOPS` (**`3.76x`**)
  - `I8RowScale` 1-P코어: `14.83 → 219.16~253.96 GOPS` (**`14.8x~17.1x`**) / 8-P코어: **`1,366.96~1,662.81 GOPS`** (`1.37~1.66 TOPS`)
  - GPU `dp4a_gemv`: `676.86 GOPS`, `p0_wake_kick_ms`: `0.2918 → 0.2316 ms`, 정확도 `max_i32_diff == 0`, `f32_err == 0.00000000`
- **코드 변경**: `45 files changed, +11,236 / -1,298` (외부 크레이트 `0`개, `T0 PASS`, 7-Crate `--lib` 100% 통과)
- **완료(2차 패치)**: `Cargo.toml` `[profile.release]`(`lto="thin"`, `codegen-units=1`), `t0_boundary_check.py` `PASS`, `daehand` 증분 `O(1)` 디코딩 + `ResidentPleWorker`(0-spawn) + 3단계 원자적 `HotSwapModel`, `daehan-slab` `F8_E4M3` + `pread64` `ShardReaderCache` + `Mixtral` 스트리밍 + `ple_store` `O(1)` lazy decay, `e3_verify.rs` P코어 8코어 고정·I8 계측
- **결재 대기**: `branding/`·`theme/` 삭제, `chrony` 설치, git 커밋 여부 / 다음 단계: M3 `NOVA`·ROS 2 독립 `Apache-2.0` 어댑터 3종
