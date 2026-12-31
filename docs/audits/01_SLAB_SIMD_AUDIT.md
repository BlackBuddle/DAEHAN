# `daehan-slab` 전수 줄단위 감사 보고서 (`01_SLAB_SIMD_AUDIT`)

> **작성**: Helium 워커 1 (`daehan-slab` 전수 감사)
> **대상**: `/home/young/orca/projects/saebyeok/crates/daehan-slab/src/` 전체 12개 파일 (`23,307`줄) + `Cargo.toml` (`13`줄) — 합계 **`23,320`줄**
> **대조 스펙**: `08_EXTREME_PERFORMANCE_OPTIMIZATION.md`, `10_DAEHAN_CORE_REFACTOR_MATRIX.md`, `11_FP8_AND_SHARD_STREAMING_IMPORTER.md`
> **대상 실기 기준**: `i7-13700K` (`8P+8E 24T`, `avx2 + fma + avx_vnni`, P코어 L1d `48 KiB` / L2 `2 MiB`, 공유 L3 `30 MiB`) · `RTX 4070 SUPER` (`12,282 MiB`) · `31,850 MiB RAM` · `SK hynix P31 NVMe`

---

## 1. 결론 (Executive Summary)

`daehan-slab` 실코드 전수 감사 결과, `i7-13700K` 실기 성능과 장기 안정성을 직접 가로막는 **P0 결함 7건, P1 결함 14건, P2 경량화·모듈화 과제 9건**을 정확한 `파일:줄번호` 근거와 함께 식별하였다.

가장 시급한 병목 4건은 ① **`simd_avx512.rs:525,909`의 `AVX2`/`AVX-VNNI` 분기 부재로 인한 `I8`·`DenseFFN`·오프로딩 전문가의 `ScalarFallback` 직행 추락**, ② **`simd_avx2.rs:738-907`의 `Avx2Vnni` 부재(`3-way maddubs` 13명령어/32w) 및 `vq165_gemm_multi_token_avx2_vnni` 부재**, ③ **`aligned_arena.rs:2719-2777`의 논리 CPU 비트 순회(`cpu1..7`) + `nice +5` 강등으로 인한 P코어 SMT 충돌 및 5.4GHz 선호 코어(`8,10`) 유휴**, ④ **`checkpoint_stream.rs:307,361,463`의 텐서·전문가 서브레인지별 `File::open` 반복(30,000+회 FD 재오픈)과 `universal_import.rs:1780-1934`(`Mixtral`) 비스트리밍 RAM 폭발 및 `F8_E4M3` 미지원**이다.

추가로 스펙 문서가 미반영으로 기재한 **`aligned_arena.rs:2463` (`ReadOnlyFileMmap::open_arena` 내 `MADV_HUGEPAGE` 호출)은 실코드에 이미 구현**되어 있음을 확인하였다(단, NTFS 등 파일-THP 미지원 FS에서는 비치명 `EINVAL` 폴백).

| 심각도 | 건수 | 핵심 영향 요약 |
| :---: | :---: | :--- |
| **P0 (즉시 수정)** | `7` | `I8` Scalar 추락, `Avx2Vnni` 미구현, 하이브리드 SMT 충돌+`nice +5`, `FD` 3만회 재오픈, `Mixtral` RAM 폭발, `F8_E4M3`/공유 스케일 미지원, `io_uring` `DMA` provenance·`seen_mask` 제약 |
| **P1 (핵심 보강)** | `14` | `io_uring` 고정 버퍼/`SQPOLL`/`QD=128`, `L3SentinelBudget::DEFAULT_ETA` (`0.35→0.60`), `cold_pool` 스핀·스트라이프·반복 `acquire_reader`, `ple_store` 전수 `decay` 스파이크, `slab_store`/`sleep_bank` 이중 CRC 검증, `SharedMemoryArena` TOCTOU, 정수 오버플로·`assert!`/`unwrap()`/`abort()`, 비전 3중 파싱/오류 삼킴 |
| **P2 (경량화·분리)** | `9` | `align_up_u64` 4중 중복, `Q/Gate` 분할 3중 중복, `eval_cold_*_multi_token` `take().unwrap()` 4중 중복, `import_huggingface_model` 1,880줄 분리, `convert_safetensors_to_daehan` 575줄 분리, `KvPrefixRing` 선형 탐색, `SharedMemoryArena` 바이트 루프, `cold_pool` 중복 배리어 코드 |

---

## 2. 근거 · 가정 · 한계

### 2.1 실측·코드 대조 근거
1. **전수 열람 범위**: `Cargo.toml`(13), `lib.rs`(78), `aligned_arena.rs`(3,058), `checkpoint_stream.rs`(4,454), `cold_pool.rs`(3,630), `dense_ffn.rs`(587), `ple_store.rs`(1,058), `simd_avx2.rs`(1,491), `simd_avx512.rs`(1,241), `slab_store.rs`(1,446), `sleep_bank.rs`(1,557), `universal_import.rs`(3,688), `vision_stream.rs`(1,019).
2. **`unsafe` 격리 상태**: `Cargo.toml:12` 및 `lib.rs:1`에서 `unsafe_code = "deny"`가 강제되며, `#![allow(unsafe_code)]`는 `aligned_arena.rs:7`, `simd_avx2.rs:7`, `simd_avx512.rs:8` 3개 모듈에만 격리되어 있다.
3. **프로덕션 `unwrap()`/`expect()`/`assert!`/`abort()` 전수 스캔**: 테스트 블록(`#[cfg(test)]`)을 제외한 프로덕션 코드에서 `std::process::abort()` 3건, `unwrap()`/`expect()` 42건, `assert!`/`assert_eq!` 14건, `debug_assert!` 8건을 줄번호 단위로 확인하였다.
4. **스펙 대 실코드 차이**: `08_EXTREME_PERFORMANCE_OPTIMIZATION.md` §6.1은 `ReadOnlyFileMmap::open`에 `MADV_HUGEPAGE` 추가가 필요하다고 적었으나, 실코드 `aligned_arena.rs:2459-2465`에 이미 best-effort `madvise(..., LINUX_MADV_HUGEPAGE)`가 구현되어 있다. Carbon 워커는 해당 호출을 중복 추가할 필요 없으며, `EINVAL` 시 로깅/텔레메트리 노출 여부만 판단하면 된다.

### 2.2 가정
1. 빌드·실행 환경은 Linux `x86_64`, `i7-13700K` (`avx2`, `fma`, `avx_vnni` 지원, `avx512*` 미지원), `rustc 1.101.0`으로 가정한다.
2. `daehan-slab`의 공용 API(`lib.rs` re-export) 및 바이너리 포맷(`DHHOT002`, `DHSLAB02`, `DHPLE001`, `DHVIS001`, `DHSLEEP1`) 호환성은 유지한다.
3. 후속 Carbon 패치 시 `daehan-core`(`safetensors.rs` `F8_E4M3` LUT 및 스케일)와 `daehan-contract`의 타입 변경이 동반되는 항목(예: `FP8` 역양자화)은 인터페이스 정합 후 진행한다.

### 2.3 한계
1. 본 감사는 정적 전수 열람과 라인 교차 검증에 기반하며, `cargo test` / 프로파일링 벤치마크는 수정 권한 외이므로 실행하지 않았다(미실행).
2. `daehan-cortex-gpu`, `daehand`, `daehanctl` 등 타 크레이트 호출부(예: `ColdExpertWorkerPool::new` 호출 인자, `Gemma` RMSNorm `+1.0` 런타임 fold 여부)는 감사 범위 밖이다. Carbon 워커는 해당 항목 패치 전 호출부를 반드시 교차 확인해야 한다.

---

## 3. 영역별 상세 감사 결과

### 3.1 성능 병목 (Performance Bottlenecks)

| ID | 파일:줄번호 | 병목 유형 | 현재 문제 | 정량·실행 영향 |
| :--- | :--- | :--- | :--- | :--- |
| **PERF-01** | `simd_avx512.rs:525-589`, `909-988` | **`ScalarFallback` 추락** | `gemv_i8_rows_f32_fast` 및 `gemm_i8_multi_token_f32_fast`에 `AVX2`/`AVX-VNNI` 분기가 전혀 없어 `host_supports_avx512_vbmi_vnni()==false` 호스트에서 곧장 스칼라 바이트 루프(`569-589`)로 직행. `ColdI8ExpertMmapStore`(`cold_pool.rs:331-583`) 및 `DenseFfn`(`dense_ffn.rs:172-415`) 전량 영향. | `8P` 기준 `I8` 연산량 **`~16 GOPS → 4,070+ GOPS` (`>250x`)** 손실 |
| **PERF-02** | `simd_avx2.rs:738-928` | **`AVX-VNNI` 누락 / 비타일링** | `SimdLutBackend`에 `Avx2Vnni` 티어 없음. `vq165_dot_packed_avx2`(`755-882`)가 3-way `_mm256_maddubs_epi16` 분할 MAC(`13` 명령어/32w) + `vpand/vpcmpeqb`(`4` 명령어 + 2 YMM)를 사용. `vq165_gemv_avx2`(`893-928`)는 단일 행 비타일링 + 프리페치 0회. | `VQ165` 블록 명령어 **`240→122`개 (`-49.2%`)** 절감 기회 상실, `M=2/4` 구간 Compute-Stall |
| **PERF-03** | `simd_avx512.rs:995-1047`, `checkpoint_stream.rs:3651,3812,3891,3987` | **멀티토큰 VQ165 미가속** | `try_vq165_gemm_multi_token_avx512`가 `!dispatcher.can_use_avx512()` 시 즉시 `None` 반환 → `i7-13700K`에서 `M=2..4` 투기 검증이 단일 토큰 루프로 추락. | `M=4` 가중치 재사용 4배 이득 상실 |
| **PERF-04** | `simd_avx2.rs:176-304` | **Ternary VNNI 누락** | `ternary_dot_packed_avx2`가 `cvtepi8_epi16` + `madd_epi16` 다단 확장 사용(`+1` bias 무부호 LUT + `vpdpbusd` 미적용). | 128w당 누산 명령어 `32→4`개(`-87.5%`) 기회 상실 |
| **PERF-05** | `aligned_arena.rs:2719-2777` | **P/E코어 SMT 충돌 & `nice +5`** | `sched_getaffinity`의 비트 순서를 그대로 순회해 `(worker_idx + 1) % allowed_count`에 고정(`2740-2757`)하고 `setpriority(..., 5)`(`2770`)로 강등. `i7-13700K`에서 워커 7개가 `cpu1..7`에 몰려 물리 P코어 0..3 SMT 경합 + 선호 부스트 코어 `8,10` 포함 P코어 4개 완전 유휴. | L1d/L2/포트 경합 + 부스트 클럭 손실 + E코어/OS 간섭 |
| **PERF-06** | `checkpoint_stream.rs:289-319`, `324-398`, `420-480` | **FD 30,000+회 재오픈** | `read_tensor_raw_bytes`(`307`), `read_tensor_subrange_f32`(`361`), `read_tensor_subrange_bf16_le`(`463`) 호출마다 `File::open(shard_path)` 실행. FD 캐시 및 완료 샤드 `POSIX_FADV_DONTNEED` 없음. | `40L×256E×3` 기준 `30,720+`회 open/close 오버헤드 + 페이지 캐시 오염 |
| **PERF-07** | `aligned_arena.rs:845-1015`, `1350`, `1541` | **`io_uring` 미등록·`QD` 제한** | `IORING_REGISTER_BUFFERS/FILES` 및 `IORING_OP_READ_FIXED` 미구현(매 I/O마다 `pin_user_pages`). `SQPOLL`/`COOP_TASKRUN`/`SINGLE_ISSUER` 미구현. `queue_depth`가 `64`로 하드캡(`1010,1350,1541`). | IOPS당 CPU 오버헤드 `~28%` 상승, 대량 프리페치 병목 |
| **PERF-08** | `cold_pool.rs:594-595`, `889,919,976,1086`, `2391-2394` | **워커풀 스핀·락·분할 비효율** | ① `WORKER_SPIN_BUDGET=32_768`(5.3 GHz `pause` 기준 `~0.86 ms`)로 GPU 구간 대기 중 워커 재수면 위험. ② `execute_claimed_slots`가 슬롯마다 `slab_store.acquire_reader()` 반복 호출(`RwLock` read + `AtomicU32` 왕복). ③ `eval_layer_cold_experts_union_batch_q24_40_into`(`2391-2394`)는 `num_workers=8`일 때 `U=5,6`에서도 2-barrier `UnionRowStripes` 실행(스펙 `U<=4` 대비 과도 배리어). | 레이어당 futex 깨우기/배리어 지터 및 락 왕복 오버헤드 |
| **PERF-09** | `slab_store.rs:945-961` | **L3 Sentinel 예산 과소** | `L3SentinelBudget::DEFAULT_ETA = 0.35` (`i7-11700K` `16 MiB` L3 기준) 하드코딩 → `30 MiB` 공유 L3에서 `10.5 MiB`만 허용(스펙 `08` §4.3 목표 `18 MiB` / `60%`). | L3 Sentinel/Cold 캐시 용량 `-7.5 MiB` 손실 |
| **PERF-10** | `ple_store.rs:256-282` | **W-TinyLFU Decay 전수 순회** | `record_access` 내 decay 시 `self.meta` **전체**를 선형 순회(`for m in &mut self.meta { m.freq >>= 1; }`)하고 `doorkeeper`(`32 KiB`) 전체 zeroing. `2 GiB` 캐시(`~2,700만` 슬롯) 시 decay 틱마다 수십~수백 ms 정지. | `p99`/`p999` 테일 지연 대규모 스파이크 |
| **PERF-11** | `ple_store.rs:747-755` | **불필요 섹터 스택 복사** | `lookup_rows_into`가 `io_scratch`의 `4 KiB` 섹터를 검증할 때마다 `let mut sec_buf = [0u8; PLE_SECTOR_BYTES]; sec_buf.copy_from_slice(...)` 수행(최대 `64 KiB`/토큰 불필요 복사). | 핫루프 L1d 오염 및 CPU 사이클 낭비 |
| **PERF-12** | `slab_store.rs:523-532`, `752-770`, `sleep_bank.rs:791-815`, `971-972` | **이중 전수 CRC 검증** | `EpochSlabStore::hot_swap`(`753`)이 `deserialize_dhslab02` 후 `from_bytes`에서 또 `deserialize_dhslab02` 수행. `LoadedSuperSlabGeneration::from_file`(`525`)은 기동 시 수십 GB 전체 CRC 후 `reclaim_cold_pages()`로 전량 폐기. `sleep_bank`도 `validate_sleep_bank_image` 직후 `deserialize_dhsleep1_generation`에서 중복 검증. | 기동·핫스왑·커밋 시간 `2배` 증가 |
| **PERF-13** | `checkpoint_stream.rs:2771`, `universal_import.rs:1342` | **비전 3~4중 헤더 파싱·변환** | `convert_safetensors_to_daehan`(`2771`)에서 `open_vision_only` 후 `convert_safetensors_vision_to_daehan`이 내부에서 또 `open_vision_only`(`vision_stream.rs:459`). 이어서 `universal_import.rs:1342`(`Qwen36Moe`)가 `maybe_convert_vision`으로 동일 작업을 **한 번 더** 반복(총 4회 오픈+파싱, 2회 파일 쓰기). | 임포트 시간·I/O 낭비 |
| **PERF-14** | `universal_import.rs:1137-1138`, `1240-1244`, `2500-2525`, `2975-3005` | **임포트 불필요 대용량 복사** | ① `stream_qwen4_ple_to_dhple001`가 `read_buf`→`pending_f32` 이중 버퍼(`extend_from_slice`) 복사. ② `Qwen4Moe`/`MTP`의 Q/Gate 분할 시 `fused` + `q_split` + `g_split` 3배 `f32` 버퍼 동시 상주. ③ `checkpoint_stream.rs:1978` `fit_layer_cold_experts_parallel`가 매 레이어마다 `thread::scope`로 8스레드 생성/파기(40L=320회). | 피크 RSS 및 임포트 지연 증가 |
| **PERF-15** | `simd_avx2.rs:1012-1037`, `1069-1086` | **불필요 정렬 거부·매호출 CRC** | `Vq165LutDispatcher`가 `AVX2` 미정렬 안전(`_mm256_loadu_si256`)임에도 `ptr_addr % 32 == 0`을 강제해 `ScalarFallback`으로 추락 가능. 또한 `expected_crc32c: Some(exp)` 전달 시 호출마다 전체 행렬 CRC32C 계산. | 우발적 Scalar 추락 위험 |
| **PERF-16** | `aligned_arena.rs:2127-2180`, `slab_store.rs:1060-1105`, `sleep_bank.rs:885-955` | **기타 핫/I/O 비효율** | ① `SharedMemoryArena::{read,write}_bytes_atomic`/`zeroize_atomic`이 바이트 단위 `AtomicU8` 루프(`4 MiB` 시 400만회 원자 연산). ② `KvPrefixRing::lookup`/`lookup_verified`가 `O(N)` 선형 탐색. ③ `commit_next_generation_direct_aligned`가 1회 커밋에 파일 4회 오픈 + `io_uring` 2회 생성/파기. | I/O·IPC 지연 증가 |

---

### 3.2 안정성 · 메모리 · UB 감사 (Safety, Memory, UB)

| ID | 파일:줄번호 | 분류 | 현재 문제 | 위험도 |
| :--- | :--- | :--- | :--- | :---: |
| **SAFE-01** | `aligned_arena.rs:1023-1029`, `1267` | **`unsafe` Provenance UB 잠재** | `LinuxIoUringState::submit_and_wait_ops`가 `arena_base: *const u8`를 받고, `submit_and_wait_reads`(`1267`)는 `arena.as_mut_slice().as_mut_ptr().cast_const()`로 변환해 커널 `IORING_OP_READ` DMA가 해당 주소에 쓰도록 전달. Stacked/Tree Borrows 모델에서 `*const u8`를 통한 write는 provenance 위반 위험. | **P0** |
| **SAFE-02** | `aligned_arena.rs:1156`, `1211` | **`QD > 64` 시 비트시프트 UB** | `seen_mask: u64`와 `1u64 << idx` 사용. `queue_depth`를 스펙 `08`대로 `128`로 확장하면서 `seen_mask`를 `[u64; 2]` 또는 `u128`로 바꾸지 않으면 `idx >= 64`에서 시프트 오버플로/오탐지. | **P0** |
| **SAFE-03** | `universal_import.rs:1780-1934` | **OOM / RAM 폭발** | `Mixtral` 분기가 전 레이어×전 전문가 `VQFF` 바이트를 `slab_payloads: Vec<Vec<...>>`에 모두 적재한 뒤 `serialize_dhslab02_with_topology`로 `AlignedArena`에 2배 복사하고 `fs::write` 실행. `8x7B`/`8x22B`에서 즉시 OOM. | **P0** |
| **SAFE-04** | `checkpoint_stream.rs:384`, `universal_import.rs:887-1100` | **`F8_E4M3` 미지원 / PLE 공유 스케일 누락** | `Qwen4-35B-A3B-FP8` 등 실제 모델 임포트 시 `F8_E4M3` 무스케일 호출 거부로 실패하며, `model-00001`의 공유 스칼라 `.ngram_embedding.weight_scale` 및 `F32|BF16|F16` 다형 스케일 미지원. 또한 `ImportStep`/`ShardCleanupMode`(`StageAndClean`) 미구현으로 100 GB 디스크 `ENOSPC` 위험. | **P0** |
| **SAFE-05** | `aligned_arena.rs:1142,1168,1188` | **무로그 즉시 프로세스 종료** | `submit_and_wait_ops`에서 비-`EINTR` 대기 오류, `corrupt_seen`+빈 CQ, `post_consumed` 불일치 시 진단 로그·텔레메트리 없이 `std::process::abort()` 호출(DMA UAF 방지용 fail-stop 자체는 타당하나 운영 사후 추적 불가). | **P1** |
| **SAFE-06** | `aligned_arena.rs:1874-1905` | **TOCTOU 파일 삭제 경합** | `SharedMemoryArena::open_impl`이 `existed_before = path.exists()` 확인 후 실패 시 `remove_file(path)` 호출(`1880,1890`). 동시 기동 프로세스가 방금 생성한 파일을 삭제할 수 있는 TOCTOU. | **P1** |
| **SAFE-07** | `slab_store.rs:734-750`, `785-816` | **Epoch 리더 획득 TOCTOU** | `acquire_reader()`가 `active_idx`를 읽고 `active_readers.fetch_add(1)`하기 전에 `hot_swap()`/`try_reclaim_standby()`가 구 슬롯을 `None`으로 드롭할 수 있는 좁은 경합 창 존재 → 간헐적 `generation() == None` 오류 유발 가능. | **P1** |
| **SAFE-08** | `aligned_arena.rs:904-910`, `simd_avx2.rs:28-38,44,353,604-610,650-656`, `checkpoint_stream.rs:908,1150,1235,1558,1785,3385,3445`, `slab_store.rs:175,208,241-269,1010`, `vision_stream.rs:175,237,287,441`, `universal_import.rs:425,537,604,2682` | **정수 오버플로 (`unchecked` 연산)** | `align_up_u64`/`align_up_64`/`KvPrefixRing::new`에서 `(val + (align - 1))` unchecked add, `sq_ring_size`/`cq_ring_size`/`sqes_size`, `f32_chunk`, `bf16_buf`, `gate_packed_len`, `conv_ch * conv_k`, `pack_gemv_tiled_into`(`saturating_mul`) 등에 unchecked/부적절 산술 산재. | **P1** |
| **SAFE-09** | `simd_avx2.rs:44,48,85,353-356,604-610,650-656` | **라이브러리 `assert!` 패닉** | `ternary_gemv_lut_avx2`(`unsafe pub fn`), `int4_dequant_fma_gemv_avx2`(`unsafe pub fn`), `pack_gemv_tiled_into`, `build_i16_split_luts` 등이 오류 반환 대신 `assert!`/`assert_eq!`로 프로세스 패닉 유발. | **P1** |
| **SAFE-10** | `cold_pool.rs:394-397,415-418,456-459,531-534,563-566`, `checkpoint_stream.rs:1970-1971,3632-3640,3799-3807,3878-3886,3974-3982`, `universal_import.rs:945-947,1014,1119,2687` | **프로덕션 `unwrap()`/`expect()`** | 프로덕션 경로에 42건의 `unwrap()`/`expect()` 잔존(특히 `cold_pool.rs` 20건, `checkpoint_stream.rs` 18건, `universal_import.rs` 6건). 대부분 선행 조건으로 보호되나 리팩토링 시 패닉 취약점으로 전이 가능. | **P1** |
| **SAFE-11** | `universal_import.rs:798-808`, `1091`, `1066-1071`, `1693,1720,1960,2000-2040` | **오류 삼킴 · 체크섬 누락 · `as` 절단** | ① `maybe_convert_vision`이 `.ok()?`로 변환 실패를 조용히 무시. ② `stream_qwen4_ple_to_dhple001`의 `shard_crc32c`가 항상 `0`. ③ `total_rows < 16`일 때 `per_head = (total_rows / 16).max(1)`로 `offs[h] + vs[h] > total_rows` 범위 초과 가능. ④ 다수 config 정수 필드를 `try_from` 없이 `as u16`/`as u32` 절단 캐스팅. | **P1** |
| **SAFE-12** | `simd_avx512.rs:538,923,956`, `cold_pool.rs:349,480`, `checkpoint_stream.rs:3587,3742,4024` | **빈 입력 시 백엔드 오보** | 비-AVX-512 호스트(`i7-13700K`)에서도 `n_rows == 0 || cols == 0` 또는 `k == 0`일 때 `SimdLutBackend::Avx512VbmiVnni`를 반환하여 텔레메트리/E3 검증을 오염시킴. | **P1** |
| **SAFE-13** | `checkpoint_stream.rs:289-305`, `905`, `1693`, `vision_stream.rs:188`, `universal_import.rs:444`, `109-125` | **오류 시 고아 파일·크기 미제한·NUL** | ① `HotWeightsFileWriter`/`StreamingSuperSlabWriter`/`VisionWeightsFileWriter`/`HotV3FileWriter` 생성 후 중간 실패 시 부분 생성 파일 삭제(cleanup) 없음. ② `read_tensor_raw_bytes`에 `MAX_SINGLE_TENSOR_F32_BYTES` 상한 없음. ③ `index.json` 파일명 검증 시 `\0`·symlink 차단 없음(`ConsumeTempInput` 모드 도입 전 필수). | **P1** |
| **SAFE-14** | `slab_store.rs:1098-1140` | **`KvPrefixRing` 절단·오염 잔존** | `lookup_verified`에서 CRC 불일치 시 슬롯을 무효화(`occupied = false`)하지 않고 유지. `insert`에서 `byte_len: kv_bytes.len() as u32` unchecked 캐스팅. | **P1** |
| **SAFE-15** | `aligned_arena.rs:265,271,2463` | **대용량 zero-fill · `madvise` errno 유실** | `new_zeroed`의 `write_bytes(..., 0, len)`은 수십 GB 할당 시 즉시 전 페이지 fault-in(OOM 주의, `mlock2` 예산 상한 없음). `ReadOnlyFileMmap::open_arena`(`2463`)의 `madvise` 실패 errno가 버려져 진단 불가. `aligned_addr` 계산(`271`)의 `raw_addr + (align - 1)` unchecked add. | **P2** |
| **SAFE-16** | `universal_import.rs:1458-1650` | **`Gemma` RMSNorm `+1.0` fold 불일치 확인 필요** | `checkpoint_stream.rs`의 Qwen3.6 경로는 임포트 시점에 `fold_zero_centered_rmsnorm`을 수행하나, `universal_import.rs`의 `Gemma` 분기는 원본 값을 그대로 기록하고 `gemma_rms_norm_offset: true`만 사이드카에 저장. 런타임과 규약 일치 여부 교차 확인 필수. | **P1** |

---

### 3.3 경량화 · 모듈화 (Deduplication & Modularity)

| ID | 대상 파일:줄번호 | 유형 | 현재 상태 및 분리/통합 제안 |
| :--- | :--- | :--- | :--- |
| **MOD-01** | `checkpoint_stream.rs:908`, `slab_store.rs:175`, `universal_import.rs:425`, `vision_stream.rs:175` (+ `cold_pool.rs:34` `align_up_64`) | **4중 중복** | `align_up_u64`가 4개 파일에 중복 정의(모두 unchecked). `daehan-slab` 내부 공통 `pub(crate) const fn align_up_u64_checked` / `align_up_64_checked` 1개로 통합. |
| **MOD-02** | `universal_import.rs:1327-3220` | **거대 함수 (`~1,890`줄)** | `import_huggingface_model` 단일 함수에 `Dense`, `Mixtral`, `Qwen4Moe`, `1L MTP` 임포트가 모두 내장. `import_dense_family`, `import_mixtral`, `import_qwen4_moe`, `import_qwen4_mtp` 서브모듈/함수로 분리. |
| **MOD-03** | `checkpoint_stream.rs:2207-2790` | **거대 함수 (`~580`줄)** | `convert_safetensors_to_daehan`의 글로벌/레이어별 어텐션(`DeltaNet`/`GQA`)/MoE/검증 단계를 책임별 헬퍼로 분리. |
| **MOD-04** | `checkpoint_stream.rs:2456-2472`, `universal_import.rs:2508-2523`, `2991-3003` | **3중 중복 (`Q/Gate` 분할)** | 인터리브드 `[2*Q_dim, H]` 분할 로직이 3곳에 복붙됨 → 스트리밍 행 단위 공통 헬퍼로 통합하여 RAM 사용량 `3x → 1x` 절감. |
| **MOD-05** | `cold_pool.rs:394-566`, `checkpoint_stream.rs:3632-3982` | **9곳 중복 (`all_opts.take().unwrap()`)** | 4-토큰 출력 슬라이스 배열 조립 코드가 2개 파일 9개 블록에 복붙됨 → `collect_active_out_slices` 헬퍼 1개로 통합하고 `unwrap()` 전량 제거. |
| **MOD-06** | `cold_pool.rs:1650-1850`, `2030-2280` | **배리어 코드 중복 & 메모리 상주** | `eval_row_striped_pair_into`와 `eval_union_row_striped_pair_q24_40_into`의 2-phase barrier 패턴 500+줄 중복. `ColdExpertWorkerPool`의 24개 고정 슬롯 스크래치가 `Dense 14B`(`I=14336, H=5120`)에서 `~21 MiB` 상시 상주 → 실제 `num_workers` 만큼만 할당하도록 축소 가능. |
| **MOD-07** | `universal_import.rs:1145-1290` | **3중 중복 (PLE 인코더)** | `flush_full_sectors` 병렬 분기, 단일 분기, tail 분기에 `Nf4G32`/`I8RowScale` 인코딩 본문이 3중 작성됨 → `encode_ple_sector_into` 공통 함수로 통합. |
| **MOD-08** | `cold_pool.rs:75-87` vs `134-168`, `slab_store.rs:752-890` | **검증·핫스왑 중복** | `ColdI8ExpertMmapStore::packed_slot_layout`과 `open()` 내 checked 계산 중복; `EpochSlabStore::hot_swap`과 `hot_swap_file` 60줄 중복; `ple_store.rs:143,189,225` power-of-two 세트 계산 3중 중복. |
| **MOD-09** | `universal_import.rs:1250`, `3090`, `3180`, `checkpoint_stream.rs:1115`, `universal_import.rs:480` | **라이브러리 부수효과·임시 버퍼** | 라이브러리 내부 `eprintln!` 직접 출력(콜백/리포터 분리 권장). `HotV3FileWriter::create`의 `vec![0u8; payload_start]`와 `HotWeightsFileWriter::write_i8_row_scale_tensor` 중복 로직을 스택 버퍼 스트리밍으로 통합. |

---

## 4. Carbon 구현 워커용 우선순위별 패치 지시서 (`P0` / `P1` / `P2`)

### 4.1 P0 — 즉시 패치 (성능 `1.8x~250x`, SMT 충돌, OOM/FD/FP8, UB)

#### `[P0-1]` `SimdLutBackend::Avx2Vnni` 구현 및 `I8`/`VQ165`/`Ternary` 멀티토큰 VNNI 연결
- **대상 파일 및 줄 범위**:
  - `crates/daehan-slab/src/simd_avx2.rs:176-304`, `738-928`, `1005-1140`
  - `crates/daehan-slab/src/simd_avx512.rs:525-589`, `909-988`, `995-1047`
  - `crates/daehan-slab/src/checkpoint_stream.rs:3562-4030`
- **현재 문제**: `i7-13700K`(`avx2+avx_vnni`)에서 `gemv_i8_rows_f32_fast`/`gemm_i8_multi_token_f32_fast`가 `ScalarFallback`으로 추락하고, `VQ165` 단일·멀티토큰이 3-way `maddubs` 경로를 타며, `try_vq165_gemm_multi_token_avx512`가 `None`을 반환.
- **수정 방향**:
  1. `simd_avx2.rs:738` `SimdLutBackend`에 `Avx2Vnni` variant와 `host_supports_avx2_vnni()` 추가.
  2. `simd_avx2.rs`에 스펙 `08` §3.4 명세대로 `sum_i8_slice_avx2_vnni`, `lut64_u8_shift_blend_avx2`(Shift-MSB `vpblendvb`), 4-Row 타일링 `vq165_gemv_avx2_vnni` (`+384B T0 / +768B T1` 프리페치), `2R×4T` `vq165_gemm_multi_token_avx2_vnni`, `gemv_i8_rows_avx2_vnni`, `gemm_i8_multi_token_avx2_vnni`, `+1`-bias `ternary_dot_packed_avx2_vnni` 구현. (순수 `AVX2` 2단 폴백도 병행.)
  3. `simd_avx512.rs:525,909`에 `else if host_supports_avx2_vnni()` / `else if avx2` 디스패치를 연결하고, `995`에 `Avx2Vnni` 멀티토큰 디스패치 연결(또는 `try_vq165_gemm_multi_token_fast`로 개명).
  4. `simd_avx2.rs:1005-1140`에서 미정렬 안전한 `AVX2`/`Avx2Vnni`의 불필요한 `ptr_addr % 32 == 0` 거부 제거.
  5. 빈 입력(`n_rows==0 || cols==0 || k==0`) 시 현재 호스트의 실제 최상위 백엔드를 반환하도록 수정(`simd_avx512.rs:538,923`, `cold_pool.rs:349,480`, `checkpoint_stream.rs:3587,3742,4024`).
- **검증 명령**:
  ```bash
  cargo test -p daehan-slab --release simd_
  cargo test -p daehan-slab --test zero_alloc_hotloop --release
  ```

#### `[P0-2]` 하이브리드 `8P+8E` 물리 P코어 1:1 핀닝 및 `nice +5` 제거
- **대상 파일 및 줄 범위**:
  - `crates/daehan-slab/src/aligned_arena.rs:2719-2777`
  - `crates/daehan-slab/src/cold_pool.rs:1348-1350`, `1446-1465`
- **현재 문제**: 연속 논리 CPU 비트 순회(`cpu1..7`)로 물리 P코어 SMT 충돌 및 `5.4 GHz` 코어(`8,10`) 유휴, `setpriority(..., 5)` 강등.
- **수정 방향**:
  1. `aligned_arena.rs`에 `discover_physical_p_cores_linux()` / `HybridCpuTopology` 추가(`/sys/devices/cpu_core/cpus` + `topology/thread_siblings_list` + `cpufreq/cpuinfo_max_freq` 파싱 → P-Primary 선호순 `[8, 10, 0, 2, 4, 6, 12, 14]`, E코어 `16..23` 분리).
  2. 외부 `taskset` 마스크와 교집합 적용 후 1:1 핀닝, 추론 워커는 `nice 0`(현행 `+5` 제거), 백그라운드 임포트/증류만 E코어 + `nice +10`.
  3. `cold_pool.rs:1446`의 `requested_workers == 0` 기본값을 `physical_p_cores.clamp(1, 8)`로 연동.
- **검증 명령**:
  ```bash
  cargo test -p daehan-slab --release test_read_only_file_mmap_and_worker_thread_control
  ```
  (런타임: `ps -L -p <pid> -o tid,psr,ni,comm` 또는 `/proc/<pid>/task/<tid>/status`의 `Cpus_allowed_list`로 `{0,2,4,6,8,10,12,14}` 1:1 확인)

#### `[P0-3]` `SafetensorsDirectoryStreamer` `ShardReaderCache` (`<= 2` FD) + `POSIX_FADV_DONTNEED`
- **대상 파일 및 줄 범위**:
  - `crates/daehan-slab/src/checkpoint_stream.rs:90-100`, `289-480`
- **현재 문제**: 매 텐서·전문가 서브레인지 읽기마다 `File::open(shard_path)` 반복(`30,000+`회) 및 페이지 캐시 미회수.
- **수정 방향**:
  1. 스펙 `10`·`11`에 따라 `ShardSlotState::{Unopened, Loaded, Evicted}` + `Mutex<ShardReaderCache>`(LRU 최대 `2` FD 유지, 락 밖 `seek`+`read_exact`) 도입으로 기존 `&self` 8스레드 병렬 API 호환 유지.
  2. 완료/축출 샤드에 `aligned_arena::advise_file_dontneed` 호출로 페이지 캐시 즉시 반환.
  3. `read_tensor_raw_bytes`(`289-305`)에 크기 상한 검증 추가, `open_filtered`(`109-125`)에 NUL·symlink 검증 추가.
- **검증 명령**:
  ```bash
  cargo test -p daehan-slab --release checkpoint_stream::tests
  ```

#### `[P0-4]` `F8_E4M3` 역양자화 + 공유 `.weight_scale` 캐시 + `ImportStep`/`StageAndClean`
- **대상 파일 및 줄 범위**:
  - `crates/daehan-slab/src/checkpoint_stream.rs:324-398`, `2207-2790`
  - `crates/daehan-slab/src/universal_import.rs:887-1325`
  - `crates/daehan-slab/src/vision_stream.rs:449-465`
- **현재 문제**: `F8_E4M3` 체크포인트(`Qwen4-35B-A3B-FP8`, `Qwen3.6-35B-A3B-FP8`) 임포트 불가, `model-00001` 공유 `.ngram_embedding.weight_scale` 미지원, 비순차 샤드 미정리로 `100 GB` 디스크 `ENOSPC` 위험.
- **수정 방향**:
  1. `daehan-core` `F8_E4M3` LUT 및 `dequantize_fp8_e4m3_subrange_to_f32`와 연동하여 `Fp8ScaleIndex`(`F32|BF16|F16` 다형 스케일, `<= 8.1 MiB` 인메모리 캐시) 구축.
  2. `ImportStep` 전순서(`InitMeta` → `PleSubShard` → `Vision` → `GlobalHotHead` → `BackboneLayer` → `HostTailEmbed` → `Mtp`) + `ShardCleanupMode::{KeepAll, StageAndClean, ConsumeTempInput}` 구현(오류·`Drop` 시 잔여 `.part` 즉시 삭제, HF 캐시 symlink 감지 시 Fail-Closed 거부).
  3. `vision_stream.rs`에 `convert_safetensors_vision_with_streamer` 분리.
- **검증 명령**:
  ```bash
  cargo test -p daehan-slab --release universal_import
  cargo test -p daehan-slab --release vision_stream
  ```

#### `[P0-5]` `Mixtral` 임포트 `StreamingSuperSlabWriter` 통합 (RAM 폭발 제거)
- **대상 파일 및 줄 범위**:
  - `crates/daehan-slab/src/universal_import.rs:1711-1985`
- **현재 문제**: `slab_payloads: Vec<Vec<...>>`에 전 레이어×전 전문가 페이로드를 RAM에 누적 후 `serialize_dhslab02_with_topology`로 2배 복사.
- **수정 방향**: `Qwen4Moe` 분기와 동일하게 `StreamingSuperSlabWriter` + `fit_layer_cold_experts_parallel`로 전환하여 레이어 단위 스트리밍 기록 및 즉시 `drop(packed_cold)`. 피크 RSS `< 1.0 GiB` 유지.
- **검증 명령**:
  ```bash
  cargo test -p daehan-slab --release mixtral
  ```

#### `[P0-6]` `LinuxIoUringState` `DMA` Provenance 정비 및 `seen_mask` `u128` 확장 선행 수정
- **대상 파일 및 줄 범위**:
  - `crates/daehan-slab/src/aligned_arena.rs:1023-1029`, `1156`, `1211`, `1267`, `1285`
- **현재 문제**: `IORING_OP_READ` DMA 타깃 포인터를 `*const u8`로 캐스팅해 넘김(`provenance` 위험), `seen_mask: u64`라 `QD > 64` 확장 시 즉시 시프트 오버플로.
- **수정 방향**: `submit_and_wait_ops`의 `arena_base`를 `*mut u8`(또는 `read`/`write` 함수 분리)로 변경하고, `seen_mask`를 `[u64; 2]`(최대 `QD=128`)로 확장. `sq_ring_size`/`cq_ring_size`/`sqes_size`(`904-910`)도 `checked_mul`/`checked_add` 적용.
- **검증 명령**:
  ```bash
  cargo test -p daehan-slab --release test_direct_arena_
  ```

#### `[P0-7]` `L3SentinelBudget` `30 MiB` 공유 L3(`0.60`) 예산 정렬
- **대상 파일 및 줄 범위**:
  - `crates/daehan-slab/src/slab_store.rs:945-961`
- **현재 문제**: `DEFAULT_ETA = 0.35`(`i7-11700K` `16 MiB` L3 기준)로 하드코딩되어 `i7-13700K` `30 MiB` L3에서 `18 MiB` 목표 대비 `-7.5 MiB` 과소.
- **수정 방향**: `L3SentinelBudget::clamp_for_l3_with_eta(l3_bytes, ..., eta)` 추가 및 `HardwareProfile` 연동(기본값 `0.35` 하위호환 유지 또는 `i7-13700K` 프로필에서 `0.60` 전달).
- **검증 명령**:
  ```bash
  cargo test -p daehan-slab --release test_epoch_hot_swap_and_l3_sentinel_budgeter
  ```

---

### 4.2 P1 — 핵심 보강 (성능 최적화, 안정성, 무오류, OOM/TOCTOU)

| ID | 대상 파일:줄 범위 | 현재 문제 | 수정 방향 | 검증 명령 |
| :--- | :--- | :--- | :--- | :--- |
| **P1-1** | `aligned_arena.rs:845-1015`, `1350`, `1541` | `io_uring` 미등록 버퍼/파일, `SQPOLL`/`COOP_TASKRUN` 미구현, `QD=64` 캡 | `IORING_REGISTER_BUFFERS/FILES` + `IORING_OP_READ_FIXED` 추가. `SQPOLL\|SQ_AFF(cpu23)` 1차 시도 후 `EPERM` 시 `SINGLE_ISSUER\|COOP_TASKRUN\|SUBMIT_ALL` 폴백. `QD` 상한 `128`(`P0-6` 선행 필수). | `cargo test -p daehan-slab --release test_direct_arena_` |
| **P1-2** | `cold_pool.rs:594-595`, `889,919,976,1086`, `2391-2394` | `WORKER_SPIN_BUDGET=32_768` 짧음, 슬롯별 반복 `acquire_reader`, `U=5,6` 과도 행 분할 | 스핀 예산 실기 튜닝(`~2 ms` 또는 configurable), 배치당 1회 `acquire_reader()` 후 워커에 참조/세대 공유, `UnionRowStripes` 임계값을 `U_miss <= 4`로 정렬. | `cargo test -p daehan-slab --release cold_pool::tests` |
| **P1-3** | `ple_store.rs:256-282`, `747-755` | Decay 시 `self.meta` 전수 순회 스파이크 + `4 KiB` `sec_buf` 스택 복사 | 세대 카운터(lazy decay) 또는 청크 분할 decay로 테일 스파이크 제거; `validate_ple_sector_bytes`에 `&scratch_slice[off..off+PLE_SECTOR_BYTES]` 직접 슬라이스 전달. | `cargo test -p daehan-slab --release ple_store::tests` |
| **P1-4** | `slab_store.rs:734-750`, `785-816` | `acquire_reader`와 `hot_swap`/`try_reclaim_standby` 간 좁은 TOCTOU 창 | `active_idx` 재확인 루프(acquire 후 `active_idx` 변경 시 drop 후 재시도) 또는 단일 `epoch_slot` Atomic 패킹으로 `generation() == None` 경합 제거. | `cargo test -p daehan-slab --release test_cold_pool_concurrent_hot_swap` |
| **P1-5** | `slab_store.rs:523-532`, `752-770`, `sleep_bank.rs:791-815`, `971-972` | 이중 CRC 검증 + 기동 시 24 GiB 전수 CRC | `hot_swap` 내 중복 `deserialize_dhslab02` 제거, `sleep_bank` `deserialize_verified` 내부 헬퍼 분리, `LoadedSuperSlabGeneration::from_file_fast` (헤더+디스크립터+푸터 매직 검증, 전문가 CRC는 지연/옵션). | `cargo test -p daehan-slab --release slab_store::tests sleep_bank::tests` |
| **P1-6** | `aligned_arena.rs:1874-1905` | `SharedMemoryArena` `existed_before` TOCTOU 파일 삭제 | `O_CREAT \| O_EXCL` 시도로 "내가 새로 생성했는지" 원자 판별 후 실패 시에만 `remove_file`. | `cargo test -p daehan-slab --release aligned_arena::tests` |
| **P1-7** | `aligned_arena.rs:1142,1168,1188` | 무로그 `std::process::abort()` | abort 직전 `eprintln!` 또는 원자적/무할당 stderr 기록으로 errno·CQE 상태·`post_consumed` 진단 흔적 남김. | `cargo check -p daehan-slab --release` |
| **P1-8** | `checkpoint_stream.rs:2771`, `universal_import.rs:798-808`, `1342` | 비전 3~4중 파싱·변환 + `.ok()?` 오류 삼킴 | `convert_safetensors_to_daehan` 내 `open_vision_only` 1회화, `universal_import.rs:1342` 중복 `maybe_convert_vision` 제거, 실패 시 `Err` 전파(또는 명시 경고 리포트). | `cargo test -p daehan-slab --release test_convert_4l_fixture` |
| **P1-9** | `universal_import.rs:1066-1071`, `1091`, `1693-2040` | `shard_crc32c == 0`, `total_rows < 16` 범위 초과, `as u16/u32` 절단 캐스팅 | 샤드별 실제 CRC32C 누적·기록(헤더 재기록), 소규모 PLE 분할 상한 클램프, 모든 `config.json` 정수 `u16::try_from`/`u32::try_from` 전환. | `cargo test -p daehan-slab --release universal_import` |
| **P1-10** | `simd_avx2.rs:44-85,353-356,604-656` | `assert!` 패닉 + `saturating_mul` 오검증 | `checked_mul` + `Result` 반환 API(`*_checked`)로 전환(기존 시그니처는 호환 래퍼 유지). | `cargo test -p daehan-slab --release simd_avx2::tests` |
| **P1-11** | `checkpoint_stream.rs:1150,1235,1558,1785,3385,3445`, `slab_store.rs:208,241-269,1010`, `vision_stream.rs:237,287,441`, `universal_import.rs:425,537,604,2682` | unchecked 곱셈/덧셈 산재 | 전수 `checked_mul`/`checked_add` 적용(특히 `align_up_u64` 및 버퍼 할당 크기 계산). | `cargo test -p daehan-slab --release` |
| **P1-12** | `checkpoint_stream.rs:905,1693`, `vision_stream.rs:188`, `universal_import.rs:444` | 생성 실패 시 고아 파일 잔존 | `.part` 임시 파일로 작성 후 검증 완료 시 `rename`, 오류/`Drop` 시 즉시 `unlink`. | `cargo test -p daehan-slab --release` |
| **P1-13** | `slab_store.rs:1098-1140` | `KvPrefixRing` CRC 불일치 슬롯 미무효화·`byte_len as u32` | CRC 실패 시 `occupied = false`로 즉시 무효화, `u32::try_from(kv_bytes.len())` 검증. | `cargo test -p daehan-slab --release slab_store::tests` |
| **P1-14** | `universal_import.rs:1458-1650` | `Gemma` RMSNorm `+1.0` fold 규약 교차 확인 | `daehan-cortex-gpu`/`daehand` 런타임이 `gemma_rms_norm_offset`을 직접 더하는지 확인 후 단일 규약으로 고정(이중 `+1.0` 방지). | `cargo test --workspace --release gemma` |

---

### 4.3 P2 — 경량화 · 모듈화 · 유지보수성

| ID | 대상 파일:줄 범위 | 작업 내용 | 기대 효과 |
| :--- | :--- | :--- | :--- |
| **P2-1** | `checkpoint_stream.rs:908`, `slab_store.rs:175`, `universal_import.rs:425`, `vision_stream.rs:175`, `cold_pool.rs:34` | `align_up_u64_checked` / `align_up_64_checked` 단일 `pub(crate)` 헬퍼로 통합 | 5중 중복·overflow 제거 |
| **P2-2** | `universal_import.rs:1327-3220` | `import_huggingface_model`을 `import_{dense,mixtral,qwen4_moe,qwen4_mtp}`로 분할 | `1,890`줄 거대 함수 해체 |
| **P2-3** | `checkpoint_stream.rs:2207-2790` | `convert_safetensors_to_daehan` 단계별 헬퍼 분리 + `fit_layer_cold_experts_parallel` 재사용 스레드 풀 옵션화 | 320회 스레드 생성/파기 제거 |
| **P2-4** | `checkpoint_stream.rs:2456`, `universal_import.rs:2508,2991` | 인터리브드 `Q/Gate` 분할 공통 스트리밍 헬퍼로 통합 | 3중 중복 제거, RAM `3x→1x` |
| **P2-5** | `cold_pool.rs:394-566`, `checkpoint_stream.rs:3632-3982` | `collect_active_out_slices` 공통 헬퍼 도입, 프로덕션 `unwrap()` 38건 일괄 제거 | 패닉 안전성 및 가독성 개선 |
| **P2-6** | `cold_pool.rs:1650-2280`, `1465-1505` | 2-phase row-stripe 배리어 공통화 + `slots`를 `num_workers` 크기에 맞춰 동적 상한 할당 | 500줄 중복 제거, `Dense 14B` RSS 절감 |
| **P2-7** | `universal_import.rs:1137-1290`, `1250` | PLE `pending_f32` 직접 read(이중 복사 제거) + `encode_ple_sector_into` 3중 중복 제거 + `eprintln!` 콜백화 | 임포트 복사 50% 절감 |
| **P2-8** | `aligned_arena.rs:2127-2180`, `slab_store.rs:1060-1105`, `sleep_bank.rs:885-955` | `SharedMemoryArena` 8B `AtomicU64` 청크 복사, `KvPrefixRing` 오픈 어드레싱/해시 인덱스, `sleep_bank` 커밋 시 FD·링 재사용 | IPC/KV/Sleep 지연 절감 |
| **P2-9** | `cold_pool.rs:75-168`, `slab_store.rs:752-890`, `ple_store.rs:143,189,225`, `aligned_arena.rs:2463` | 중복 검증·핫스왑·pow2 헬퍼 통합, `ReadOnlyFileMmap::open_arena` `madvise` errno 기록 | 유지보수성·진단성 향상 |

---

## 5. 권장 패치 실행 순서 (Carbon 구현 워커용)

1. **1단계 (CPU SIMD + 하이브리드 토폴로지)**: `[P0-1]` → `[P0-2]` → `[P0-7]` → `[P1-2]`.
2. **2단계 (`io_uring` + 메모리 안전성)**: `[P0-6]` → `[P1-1]` → `[P1-4]` → `[P1-6]` → `[P1-7]` → `[P1-10]` → `[P1-11]`.
3. **3단계 (스트리밍 임포터 + FP8 + PLE)**: `[P0-3]` → `[P0-4]` → `[P0-5]` → `[P1-3]` → `[P1-8]` → `[P1-9]` → `[P1-12]` → `[P1-14]`.
4. **4단계 (검증 최적화 + 경량화)**: `[P1-5]` → `[P1-13]` → `[P2-1]..[P2-9]`.
5. **최종 게이트**:
   ```bash
   cargo test -p daehan-slab --release
   cargo test -p daehan-slab --test zero_alloc_hotloop --release
   cargo clippy -p daehan-slab --all-targets -- -D warnings
   ```
   (`zero_alloc_hotloop`에서 `post_init_alloc_bytes == 0`, `e3-verify`에서 `avx_vnni_supported == true` 및 `i8_gemv_backend != "ScalarFallback"` 확인 필수.)
