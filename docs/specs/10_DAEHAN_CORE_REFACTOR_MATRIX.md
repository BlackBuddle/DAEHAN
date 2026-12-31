# `DAEHAN` 7-Crate 코어 개조 매트릭스 및 실기 4대 병목 해법

> 작성: Carbon 워커 1 (`DAEHAN Core Refactor Architect`, 2026-12-30)
> 검증 대상: `BlackBuddle/DAEHAN` 7-Crate + `i7-13700K` (`8P+8E`, `AVX2+AVX_VNNI`) + `RTX 4070 SUPER 12GB`

---

## 1. 실증 확인된 핵심 병목 4건

1. **하이브리드 CPU SMT 충돌 & 5.4GHz P코어 절반 유휴 (`aligned_arena.rs:2736`)**:
   - Linux P코어 SMT 형제는 연속 번호 `(0,1), (2,3)...(14,15)`이며 부스트 선호 코어는 `CPU 8, 10` (`5400 MHz`).
   - 원본 `apply_worker_thread_affinity_and_nice`는 `CPU 1..7` 단순 비트 순회 + `nice +5` 강등 → 물리 P코어 3.5개에서 SMT 충돌 + **5.4GHz 포함 P코어 4개 완전 유휴**.
   - **해법**: `discover_linux_hybrid_cpus` 3계층 버킷 정렬 (`Bucket 0 [8, 10, 0, 2, 4, 6, 12, 14]` P-Primary 1:1 고정 + `nice 0`, 백그라운드 임포트/수면 증류만 E코어 `16..23` + `nice +10`).
2. **비-AVX-512 호스트에서 `I8` 커널의 즉시 `ScalarFallback` 추락 (`simd_avx512.rs:525,909`)**:
   - `gemv_i8_rows_f32_fast`와 `gemm_i8_multi_token_f32_fast`에 **`AVX2` 분기가 아예 없어** `i7-13700K`에서 바이트 단위 스칼라 루프로 직행.
   - **해법**: `simd_avx2.rs`에 `AVX-VNNI` (`#[target_feature(enable = "avx2,avxvnni")]`, `_mm256_dpbusd_epi32`, 4-row 언롤링) + 순수 `AVX2` 2단 경로 및 멀티토큰 `vq165_gemm_multi_token_avx2` 추가 (`0` ULP 비트 동치).
3. **임포트 RAM 폭발 · FD 30,000회 재오픈 · `F8_E4M3` 미지원 (`universal_import.rs:1889`, `checkpoint_stream.rs:360`)**:
   - `256`-엔트리 컴파일 타임 LUT `F8_E4M3`(+ `Fp8ScaleIndex` `weight_scale_inv` `128x128` 블록/채널 역양자화) + `ShardReaderCache` (`<= 2` FD, 완료 샤드 `POSIX_FADV_DONTNEED`) + 전 모델 `StreamingSuperSlabWriter` 통합 → 피크 RSS `< 1.0 GiB`.
   - **2계층 스토리지 배치**: 대용량 원본 HF 샤드는 `p3` (`ntfs3`, 469G 여유)에 보관, 변환된 활성 런타임 산출물(`model.daehan-*`, 22~32 GiB)은 `p4` (`ext4`, 100G 여유)에 배치해 `MADV_HUGEPAGE` + `io_uring O_DIRECT` `EINVAL` 회피.
4. **포트 불일치 및 VRAM 재확장 방지 (`openai_server.rs`, `general_90tps.rs`, `daemon.rs`)**:
   - `IpcControlOp` `11..=13` (`RuntimeStatus`, `RuntimeVramLease`, `RuntimeVramRelease`) + `VramLeaseTable` (최대 16개 동시 임대, `500 ms` TTL 만료, `floor_eff_mib = base_floor + active_leased_mib`)로 추론 중 `64 MiB` VQ 청크가 임대 VRAM을 재침범하지 못하게 잠금.

---

## 2. 7-Crate 수정 매트릭스 (신규 크레이트 0개, 외부 크레이트 0개 유지)

- **`daehan-contract`**: `HardwareProfile::saebyeok_13700k_4070s` (`has_avx_vnni`, `physical_p_cores=8`, `l3=30MiB`), `CpuCoreClass`, `VramLeaseSpec`/`Receipt`, `IpcControlOp::{11,12,13}`, `DEFAULT_HTTP_PORT`.
- **`daehan-core`**: `safetensors.rs` (`F8E4M3`/`F8E5M2` LUT + `Fp8ScaleScheme`), `general_90tps.rs` (`VramLeaseTable`, `plan_elastic_chunks_with_leases`), `backend_port.rs` (런타임 Lease/Status 기본 메서드).
- **`daehan-slab`**: `aligned_arena.rs` (`HybridCpuTopology`, `advise_file_dontneed`), `cold_pool.rs` (P코어 8워커 고정), `simd_avx2.rs` (`AVX-VNNI` + `AVX2` I8/VQ165 멀티토큰), `simd_avx512.rs` (AVX2 폴백 연결), `checkpoint_stream.rs` (`ShardReaderCache`, `Fp8ScaleIndex`), `universal_import.rs` (`Mixtral` 스트리밍 통합).
- **`daehan-cortex-gpu`**: `hot_kernels/runtime.rs` (`evict_vq_chunks_for_lease`, `evictable_vram_bytes`).
- **`daehan-gate`**: `Cargo.toml` (`desktop-motor` feature 기본 off), `motor.rs` / `ipc_server.rs` / `daehan-gated.rs` (`#[cfg(feature = "desktop-motor")]` 격리, 비활성 시 `GateError::MotorFeatureDisabled` Fail-Closed).
- **`daehand`**: `inference.rs` (`apply_caller_pcore_affinity`, `apply_vram_lease`), `composable_engine.rs`, `daemon.rs` (`VramLeaseTable` + `IpcControlOp 11..=13`).
- **`daehanctl`**: `openai_server.rs` (`/v1/runtime/{status,lease,release,unload}`, `GET /ui`, 포트 분리), `webui.rs` + `assets/ui.html` (무의존 `<= 24 KiB` 내장 대시보드), `e3_verify.rs` (P코어 핀닝 + `avx_vnni_supported`/`i8_gemv_gops` 계측).

---

## 3. 단계별 검증 오라클 (M0 ~ M4)
1. **M0**: `python3 scripts/t0_boundary_check.py` + `cargo test --workspace --release` (`theme/`·`branding/` 제거, `experiments/` 로그 비움).
2. **M1**: `cargo test --workspace --release` (headless) + `cargo test --workspace --release --all-features` (`desktop-motor`).
3. **M2**: `cargo test -p daehan-slab --test zero_alloc_hotloop --release` (`post_init_alloc_bytes == 0`, `0` ULP 동치) + `./target/release/daehanctl e3-verify` (`avx_vnni_supported == true`, `i8_gemv_backend != "ScalarFallback"`).
4. **M3**: FP8 `128x128` 합성 다중 샤드 임포트(코사인 유사도 `>= 0.999`, `0x7F` NaN Fail-Closed, 피크 RSS `< 1.0 GiB`).
5. **M4**: `/v1/runtime/lease` (`4096 MiB`) → `nvidia-smi` 청크 방출 및 추론 중 임대 VRAM 무침범 확인 → `/v1/runtime/release` → `/v1/runtime/unload`.
