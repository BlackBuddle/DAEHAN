# 01. Neon 교차 리뷰 보고서: SIMD · GPU · 성능 및 메모리 안전성 줄단위 검증

- **작성**: Neon 교차 리뷰어 1 (`Gemini Neon (High)`, 2026-12-30)
- **검토 시점 상태**: `git diff crates/daehan-slab crates/daehan-cortex-gpu` = **비어 있음(코드 패치 미적용)**. 구현 착수 직전 스펙(`08`, `10`, `11`, `01`) · 감사서(`01`, `02`, `03`) · 실기 베이스라인(`00_BASELINE_E3_BEFORE.json`) · 실코드 교차 검증 수행.
- **수정 범위**: 본 리뷰 문서 단독 생성 (소스 코드 및 타 문서 무수정).

---

## 0. 결론 (Executive Summary)

**판정: 조건부 구현 보류 (Conditional Hold — 아래 치명적 결함 7건 해소 후 착수 권고).**

현재 스펙과 감사서를 그대로 구현에 옮기면 **① 컴파일 오류/SIGILL (`_mm256_dpbusd_epi32` 오기), ② AVX2 16-YMM 대량 스택 스필로 인한 Roofline 붕괴, ③ Ternary VNNI 128-bit in-lane 침묵 데이터 손상, ④ 실기 VRAM(`11,850.7 MiB`) 대비 `317~437 MiB` 유령 초과 할당으로 인한 부팅 OOM, ⑤ `CPUAffinity`와 `SQPOLL_CPU=23` 충돌 및 `CUDA Graph` × `cuMemUnmap` GPU 페이지 폴트(Xid 31), ⑥ `ShardReaderCache` 공유 FD 병렬 `seek` 오프셋 경합(가중치 침묵 손상), ⑦ `IpcControlOp 11..=13`·Tier 번호·포트 스펙 3중 불일치**가 연쇄 발생한다.

| 심각도 | 건수 | 핵심 적발 요약 |
| :---: | :---: | :--- |
| **치명 (Blocker)** | **7건** | ① `10` 스펙 `_mm256_dpbusd_epi32` 오기(EVEX `SIGILL`), ② `08` §3.4 `4-Row`/`2R×4T` 25+ YMM 스필(16-YMM 초과), ③ `08` §3.2.3 Ternary `unpack` 128-bit 레인 불일치(Silent Corruption), ④ 실기 `11,850.7 MiB`(`185`청크) vs 스펙 `12,168~12,288 MiB`(`192`청크) 초과 할당, ⑤ `CPUAffinity`×`SQPOLL_CPU=23` 충돌·`CUDA Graph`×`cuMemUnmap` UAF·단일 락 Lease 데드락, ⑥ `ShardReaderCache` 공유 FD `seek+read` 8스레드 경합 및 `StageAndClean` 조기 삭제 복구 불능, ⑦ 스펙 간 `IpcControlOp 11..=13`·Tier·포트 3중 충돌 |
| **중대 (Major)** | **5건** | ① `I8` AVX-VNNI `simd_cols = cols & !31`·`mul_scales_first` 0-ULP·단축 행 zero-fill 누락, ② `01` 감사서 `PERF-15` 정렬 제거 시 기존 테스트 계약 충돌 주의, ③ `FP8` 스케일 `NaN/Inf/<=0` 미검증·`F8E5M2` 스펙 불일치·`weight_scale_inv` 곱셈 규약 미고정, ④ `00_BASELINE` `active_pstate: 2` (P2 다운클럭) 미반영, ⑤ `daehand` 핫루프 10×~100× 병목(`thread::scope` 매 토큰 생성, `O(N²)` 재디코딩, `HC4` 80회 PCIe 왕복)이 `08` 스펙에서 누락 |
| **과잉 설계 정리** | **4건** | ① `SaebyeokTelemetryAlloc` 프로덕션 전역 상시 장착, ② MoE `CUDA Graph` 조기 전면 도입, ③ `io_uring SQPOLL` 기본 활성화, ④ KV 캐시까지 포함한 5-Tier `192`-청크 VMM 일괄 구현 |

---

## 1. 근거 · 가정 · 한계

### 1.1 직접 검증 근거 (`E1/E3`)
- **문서 대조**: `docs/specs/{01_WEB_UI_AND_VRAM_LEASE, 08_EXTREME_PERFORMANCE_OPTIMIZATION, 10_DAEHAN_CORE_REFACTOR_MATRIX, 11_FP8_AND_SHARD_STREAMING_IMPORTER}.md`, `docs/audits/{00_BASELINE_E3_BEFORE.json, 01_SLAB_SIMD_AUDIT.md, 02_GPU_CORTEX_AUDIT.md, 03_DAEMON_CORE_AUDIT.md}`.
- **실코드 줄단위 대조**:
  - `crates/daehan-slab/src/{simd_avx2.rs:150-320,720-1150, simd_avx512.rs:1-1050, aligned_arena.rs:980-1310,2420-2520,2700-2800, cold_pool.rs:585-630,1310-1520,2365-2415, checkpoint_stream.rs:1-490,1950-2040, universal_import.rs:1050-1150}`
  - `crates/daehan-cortex-gpu/src/{cuda_driver_ffi.rs:700-1340, hot_kernels/runtime.rs:2400-2550,7340-7395}`
  - `crates/daehan-core/src/{safetensors.rs:1-620, general_90tps.rs:1240-1430}`
- **실기 환경 실측**: `rustc 1.101.0 (4fe83d837 2026-12-22)`, `i7-13700K` (`avx2, fma, avx_vnni`, `avx512*` 부재), `cpuinfo_max_freq` 실측 **`cpu8, cpu10 = 5,400,000 kHz`** / `cpu0,2,4,6,12,14 = 5,300,000 kHz` / `cpu16 = 4,200,000 kHz`, RAM `31,850 MiB` (가용 `20,923 MiB`, Swap 사용 `773 MiB`).

### 1.2 가정
1. 타깃 실기는 Linux `x86_64`, `i7-13700K` (`8P+8E`, 16 YMM 레지스터, `avx2+fma+avx_vnni`), `RTX 4070 SUPER` (드라이버 `595.112.07`, `cuDeviceTotalMem = 12,426,346,496 B` = `11,850.69 MiB`)이다.
2. `crates.io` 외부 의존성 `0`개, `unsafe`는 기존 격리 모듈(`aligned_arena.rs`, `simd_avx2.rs`, `simd_avx512.rs`, `cuda_driver_ffi.rs`)에만 허용된다.

### 1.3 한계
1. 읽기 전용 리뷰 제약에 따라 `cargo test`, `cargo clippy`, 실기 GPU/SIMD 벤치마크는 실행하지 않았다(미실행).
2. `00_BASELINE_E3_BEFORE.json`에 호스트 DRAM 대역폭 실측치가 없어 DDR4(`~42 GB/s`) 대 DDR5(`~78 GB/s`) 판별은 부팅 시 64 MiB 프로브 추가 구현 후 확정되어야 한다.

---

## 2. 관점 1: `AVX-VNNI` 비트-정확성 · 오버플로 · 레지스터 스필 줄단위 검토

### 2.1 수학적 건전성 검증 (통과 항목)
1. **`{vex} vpdpbusd` 래핑 환 항등식**: `_mm256_dpbusd_avx_epi32`는 포화 명령(`vpdpbusds`)이 아니라 `mod 2^32` 래핑 32-bit 가산이다. `u8 = (w as u8) ^ 0x80 = w + 128 in [0, 255]`, `x in [-128, 127]`에 대해 4-원소 항은 `[-130,560, +129,540]`이며, `K <= 65,793`에서 `|S| <= 2,147,483,520 < 2^31 - 1`로 부호 있는 `i32` 오버플로가 없고, 임의의 `K`에서도 $\mathbb{Z}/2^{32}\mathbb{Z}$ 환에서 `hsum256(acc).wrapping_sub(bias_128_sum_x)`는 `vq165_dot_packed_scalar_i32`의 `wrapping_add`와 정확히 동치(`max_i32_diff == 0`)이다.
2. **Shift-MSB `vpblendvb` (`08` §3.2.2)**: 16-bit 워드 `(H << 8) | L`에 `_mm256_slli_epi16::<3>(ix)`를 적용하면 하위 바이트의 bit 7..5는 상위 바이트의 bit 10..8로만 이동하고 상위 바이트의 bit 7(MSB)은 정확히 `H`의 원래 bit 4가 된다(`::<2>`는 bit 5 → bit 7). 따라서 `lut64_u8_shift_blend_avx2`의 비트 논리는 100% 건전하다(단, `lo = ix & 0x0F`로 `vpshufb` 인덱스의 bit 7=0을 유지하는 전제가 필수).

### 2.2 적발된 치명 · 중대 결함

#### `[BLK-01]` 스펙 `10`의 잘못된 Intrinsic 명칭 (`_mm256_dpbusd_epi32` → 컴파일 실패 / EVEX `SIGILL`)
- **근거**: `10_DAEHAN_CORE_REFACTOR_MATRIX.md:15`는 `#[target_feature(enable = "avx2,avxvnni")]`에 **`_mm256_dpbusd_epi32`**를 명시했고, `08_EXTREME_PERFORMANCE_OPTIMIZATION.md:27, 224`는 **`_mm256_dpbusd_avx_epi32`**를 명시했다.
- **원인**: Rust `core::arch::x86_64`에서 `_mm256_dpbusd_epi32`는 **EVEX 인코딩(`avx512vnni + avx512vl`)** 전용이다. `avx2,avxvnni` 함수에서 호출하면 컴파일 에러가 나거나 EVEX가 방출되어 `i7-13700K`에서 즉시 `SIGILL`로 크래시한다.
- **수정**: 전 스펙·구현에서 VEX 인코딩 **`_mm256_dpbusd_avx_epi32`**로 통일.

#### `[BLK-02]` `08` §3.4 `vq165_gemv_avx2_vnni`의 "16 YMM 스필 0 B" 허위 및 `2R×4T` 타일링 불가
- **근거**: `08_EXTREME_PERFORMANCE_OPTIMIZATION.md:283-387` (`vq165_gemv_avx2_vnni`), §3.3 표(`46.00 cycles`, `13.50 cycles`).
- **원인**: `x86_64` AVX2/AVX-VNNI 물리 레지스터는 **16개(`ymm0..ymm15`)**뿐이다. 그러나 `08` §3.4의 4-Row 루프 내부에서 동시 생존 YMM 값은:
  - `utbl0..utbl3` (`4`) + `mask_0f, mask_3f, mask_03, mask_3c, mask_30` (`5`) + `acc0..acc3` (`4`) + `x0..x3` (`4`) = **이미 17개**
  - 여기에 `accum_row!` 내부 `b0, b1, b2` (`3`) + `lut64_u8_shift_blend_avx2` 임시값 `lo, r0..r3, m4, m5, r01, r23` (`>= 6`)을 더하면 **25~26개 YMM 동시 생존**.
  - 마찬가지로 §3.4.3의 `2R×4T`(`M=4`)도 `acc0[0..4]`(`4`) + `acc1[0..4]`(`4`) + `utbl0..3`(`4`) + `mask_*`(`5`) = **17개**로 가중치/활성값을 1개도 올리기 전에 이미 16 YMM을 초과한다. `simd_avx512.rs`(32 ZMM + 1-ZMM `vpermb`)의 타일 기하를 16-YMM AVX2에 그대로 옮긴 설계 오류다.
- **영향**: 매 half-block마다 스택 스필/리로드(`vmovdqu [rsp+...]`)가 발생해 `46.00 cycles` Roofline 추정이 무너지고 L1 로드/스토어 포트가 포화된다.
- **수정**:
  1. `M=1` 4-Row 타일은 `simd_avx512.rs:297-335`처럼 **행별(`accum_row!`)이 아니라 서브벡터 `q = 0,1,2,3`별로 4행을 인터리빙**해 활성값 YMM을 `4개 → 1개`로 줄인다.
  2. 5개 마스크 상수(`mask_0f..30`)는 메모리 피연산자(`vpand ymm, ymm, [rip+const]`)로 두거나 1~2개만 레지스터 상주시켜 `5 YMM`을 회수한다(`acc(4) + utbl(4) + x(1) + b(2) + lut_tmp(4) = 15 YMM <= 16`).
  3. `M=4` 멀티토큰은 `2R×4T` 대신 **`1R×4T` (누산기 4개)** 또는 **`2R×2T` (누산기 4개)**로 설계해 실제 스필 `0 B`를 달성한다.

#### `[BLK-03]` `08` §3.2.3 Ternary `+1`-Bias VNNI의 128-bit In-Lane Unpack 침묵 데이터 손상
- **근거**: `08_EXTREME_PERFORMANCE_OPTIMIZATION.md:173-174` vs `crates/daehan-slab/src/simd_avx2.rs:216-225`.
- **원인**: `simd_avx2.rs:216-225`의 `_mm256_unpacklo/hi_epi8/16`은 128-bit 레인 내부에서만 섞이므로 `q0`의 `[low128 | high128]`은 원소 **`[0..16 | 64..80]`**이다(연속 `[0..32]`가 아님). `q0..q3`에 연속 `_mm256_loadu_si256(xp)`를 그대로 `vpdpbusd`로 곱하면 상위 128-bit가 원소 `64..80 × 16..32`를 곱해 **침묵 데이터 손상**이 일어난다.
- **수정**: `vperm2i128` 4회로 연속 `[0..32]..[96..128]`을 재정렬하거나 활성값을 `_mm256_set_m128i(x[64..80], x[0..16])`로 로드해야 한다. 또한 바이어스 `1 * sum(x)`는 반드시 **SIMD 처리 구간 `[0..simd_len]`만** 합산해 스칼라 꼬리(`[simd_len..len]`) 이중 차감을 방지한다.

#### `[MAJ-01]` `AVX-VNNI` `I8`/`VQ165` 경계·`0 ULP`·배치 일치 함정 4건
1. **`I8` 꼬리 바이어스 오프셋**: `simd_avx512.rs:428`은 `simd_cols = cols & !63`을 사용한다. 32B 루프인 `gemv_i8_rows_avx2_vnni`에 이를 복붙하면 `cols % 64 in 32..63` 구간에서 `max_i32_diff != 0`이 된다 → 반드시 **`simd_cols = cols & !31`** 사용.
2. **`mul_scales_first` 0-ULP 계약**: `simd_avx512.rs:515, 769`는 GPU `I8_2D` PTX와 0 ULP 일치를 위해 `(dot as f32) * (rs * act_scale)` vs `((dot as f32) * rs) * act_scale`을 분리한다. `Avx2Vnni` I8 커널도 이 분기를 그대로 보존해야 한다.
3. **`08` §3.4 `vq165_gemv_avx2_vnni` 미검사 곱셈 및 단축 행 계약 불일치**: `(r + 4) * row_bytes`가 unchecked 곱셈(`simd_avx512.rs:265`은 `checked_add`/`checked_mul` 사용)이며, `eff_cols == 0` 또는 `packed_matrix` 단축 행에서 `out_f32`를 `0.0`으로 채우지 않아 `simd_avx2.rs:902`·`simd_avx512.rs:235` 계약과 어긋난다.
4. **열거형 서열 & `PERF-15` 정렬 제거 주의**: `SimdLutBackend::Avx2Vnni` 추가 시 `cold_pool.rs:597` `weakest_simd_backend`와 `simd_avx512.rs:965`의 서열을 `Avx512VbmiVnni > Avx2Vnni > Avx2 > ScalarFallback`로 정합시켜야 한다. 또한 `01_SLAB_SIMD_AUDIT.md` `PERF-15`가 권고한 `simd_avx2.rs:1012`의 `ptr_addr % 32 == 0` 제거는 기존 단위 테스트가 의도적 비정렬 슬라이스로 `ScalarFallback`을 검증하고 있는지 확인 후 적용해야 한다.

---

## 3. 관점 2: `i7-13700K` P/E코어 핀닝 × `RTX 4070 SUPER` `64 MiB` VRAM Lease/Evict 경합·데드락·누수

### 3.1 실기 베이스라인(`00_BASELINE_E3_BEFORE.json`)이 입증한 2가지 물리 사실
1. **SMT 충돌 정량 입증**: `rust_1core_gops: 23.25` 대비 `rust_8core_l3_expert_gops: 102.44` (**`4.41×`**), `rust_8core_l2_roofline_gops: 80.23`(**L3보다 낮음**). `aligned_arena.rs:2740`이 7개 워커를 `cpu1..7`에 핀닝해 물리 P코어 0..3에서 SMT 형제가 L2 `2 MiB`를 스래싱하고 P코어 4..7(`cpu8,10,12,14`)이 유휴 상태였음이 실측으로 증명되었다.
2. **가용 총 VRAM 및 P2 클럭 실측**: `total_vram_bytes = 12,426,346,496 B` (**`11,850.69 MiB` = `185`청크**)이며, `p0_ptx_kick_fired: true` 이후에도 **`active_pstate: 2`**(P2 클럭 제한)로 머물러 있다.

### 3.2 적발된 치명 · 중대 결함

#### `[BLK-04]` 실기 VRAM(`11,850.7 MiB`) 대비 `317~437 MiB` 유령 초과 할당 (부팅 OOM / `debug_assert!` 패닉 확정)
- **근거**: `00_BASELINE_E3_BEFORE.json:7` (`12,426,346,496 B` = `11,850.69 MiB` = `185`청크) vs `01_WEB_UI_AND_VRAM_LEASE.md:247` (`TOTAL_CHUNKS == 192`, `12,288 MiB` `debug_assert!`) vs `08_EXTREME_PERFORMANCE_OPTIMIZATION.md:453-460` (`1,024 + 768 + 1,474 + 2,870 + 400 + 5,632 = 12,168 MiB`).
- **원인**: `nvidia-smi` 총량(`12,282 MiB`)과 `12 GiB` 명목치(`12,288 MiB`)를 그대로 예산 분모로 삼았으나, 드라이버 `595.112.07`에서 `cuDeviceTotalMem_v2`가 실제 프로세스에 허용하는 총량은 GSP/커널 예약분을 뺀 **`11,850.69 MiB`**다.
- **영향**: `08`의 `88`청크(`5,632 MiB`) 배정은 `cuDeviceTotalMem`을 `317 MiB`(`5`청크) 초과해 부팅 시 Clause-8 바닥(`1,474 MiB`)을 즉시 위반하거나 OOM을 일으키며, `01`의 `TOTAL_CHUNKS == 192` 단언은 `7`청크(`437 MiB`) 유령 용량을 계상한다.
- **수정**:
  - `TOTAL_CHUNKS` 하드코딩 폐기 → 부팅 시 `floor(cuDeviceTotalMem / 64 MiB)`(실기 `185`청크)로 동적 초기화.
  - `08` §5.3.1의 탄력 아레나 상한을 `88`청크 → **`80~83`청크 (`5,120~5,312 MiB`)**로 즉시 하향 조정.

#### `[BLK-05]` 3중 교착·자원 충돌: `CPUAffinity`×`SQPOLL`, `CUDA Graph`×`cuMemUnmap` UAF, 단일 뮤텍스 Lease 데드락
1. **`systemd` `CPUAffinity`와 `SQPOLL_CPU=23`·E코어 스레드 핀닝 정면 충돌**:
   - `08` §6.3 `saebyeokd.service`는 프로세스 전체에 `CPUAffinity=0 2 4 6 8 10 12 14`를 걸고 동시에 `SAEBYEOK_SQPOLL_CPU=23`을 설정한다.
   - Linux에서 자식 스레드의 `sched_setaffinity`와 `io_uring_setup(IORING_SETUP_SQ_AFF)`는 프로세스의 허용 cpuset을 벗어날 수 없으므로 **`cpu23` 및 E코어 `16..23` 핀닝이 `EINVAL`로 전부 실패**한다.
   - **수정**: `systemd` `CPUAffinity`는 `0 2 4 6 8 10 12 14 20 21 22 23`으로 열고(SMT 형제 `1,3,5,7,9,11,13,15` 및 하트비트/비전 E코어 `16..19`만 제외), `daehand` 내부 스레드 생성 시 추론 워커만 P-Primary(`8,10,0,2,4,6,12,14` — `5.4 GHz` 코어 `8,10` 최우선!), HTTP/임포트/Lease 제어 스레드만 `20..23`에 개별 핀닝한다.
2. **`CUDA Graph` (`08` §5.1) × `64 MiB` VMM `cuMemUnmap` (`01` §4.3 · `02` `P0-4`) 치명적 GPU 페이지 폴트(Xid 31)**:
   - 감사서 `02`와 스펙 `08`/`01` 어디에도 **둘의 상호작용 방어가 없다**.
   - `CUgraphExec` 또는 비동기 `promo_stream` DMA가 참조 중인 `64 MiB` VQ 청크 가상 주소를 `cuMemUnmap`으로 언매핑하거나 `cuMemFree_v2`로 해제하면, 다음 그래프 재실행 또는 진행 중 DMA가 **`CUDA_ERROR_ILLEGAL_ADDRESS` / GPU Xid 31**로 CUDA 컨텍스트 전체를 회복 불능 상태로 파괴한다.
   - **수정**: 청크 축출 프로토콜에 **`compute_stream` + `stream_dtoh` + `promo_stream` 3-스트림 완전 동기화 → `vq_cache.lookup_slot` 무효화 → `vmm_epoch` 증가(구 `CUgraphExec` 무효화) → `cuMemUnmap` + `cuMemRelease`** 순서를 불변식으로 강제.
3. **`daehand` 단일 뮤텍스 + `CU_CTX_SCHED_SPIN` → Lease SLA(`< 100~250 ms`) 파탄 및 데드락**:
   - `backend.rs:480`의 `self.inner.lock()` 장시간 독점 + `daemon.rs:1454`의 단일 스레드 루프 + `cuda_driver_ffi.rs:513`의 `CU_CTX_SCHED_SPIN (0x01)`이 겹치면, 장문 Prefill/Decode 중 들어온 `POST /v1/runtime/lease`가 **수 초 이상 블로킹**되어 `01` §4.3 Step 1(`150 ms` 스텝 경계 드레이닝) 자체가 성립하지 않는다.
   - **수정**: ① `daemon.rs`의 Lease/Cancel/Status 제어 경로를 추론 스레드와 분리하고 `AtomicU8::PreemptRequested` + `SLOT_OFF_CANCEL_EPOCH`를 **매 레이어/스텝 경계**에서 폴링, ② `cuda_driver_ffi.rs:513`의 `CU_CTX_SCHED_SPIN` 기본값을 `CU_CTX_SCHED_AUTO (0x00)` 또는 `BLOCKING_SYNC (0x04)`로 전환, ③ `runtime.rs:2447-2453`에서 `free_device_buffer`/`cuMemUnmap` 성공 이후 메타데이터 제거 및 `2479` `Err(_) => break`를 OOM 전용으로 제한(`02` `P0-4` 재확인).

#### `[BLK-07]` 스펙·감사서 간 프로토콜 3중 충돌 (구현 시 즉시 파손)
| 충돌 항목 | `01` 스펙 | `08` 스펙 | `10` 스펙 | `03` 감사서 | **권고 단일 정본** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`IpcControlOp 11..=13`** | 미명시 | 미명시 | `11=Status, 12=Lease, 13=Release` | `11=Acquire, 12=Release, 13=Status` | **`11=RuntimeStatus, 12=RuntimeVramLease, 13=RuntimeVramRelease`** (`10` 기준, `daehan-contract` 단일 정의) |
| **Tier 번호 정의** | T0=OS, T1=비전, T2=Lease, T3=LLM, T4=KV | T0=비전, T1=LLM, T2=Lease | 미명시 | `01` 추종 | **`01` 5-Tier 번호로 통일** (`08`의 스트림 우선순위만 `High(-1)`/`Normal(0)` 명칭으로 분리) |
| **HTTP 포트** | `:8081` | `:18080` | 포트 분리 | `:18080` | `daehan-contract::net::DEFAULT_HTTP_PORT` 단일 상수로 통일 |
| **Lease 반환 SLA** | `< 250 ms` | `< 80 ms` (§5.3.1) / `< 100 ms` (§7 O4) | 미명시 | 미명시 | 부분 축출 목표 **`<= 100 ms`**, 하드 SLA **`<= 250 ms`**로 2단 명문화 |
| **P코어 순서** | `0,2,4,6,8,10,12,14` | `0,2,4,6,8,10,12,14` | **`8,10,0,2,4,6,12,14`** (`5.4 GHz` 우선) | 미명시 | **`8,10,0,2,4,6,12,14`** (`sysfs` `cpuinfo_max_freq` 내림차순 실측 검증됨) |

---

## 4. 관점 3: `FP8 (F8_E4M3)` LUT 및 `StageAndClean` 샤드 조기 삭제 경합·오류 복구 검토

#### `[BLK-06]` `ShardReaderCache` 공유 FD 병렬 `seek` 데이터 손상 + `StageAndClean` 조기 삭제 복구 불능
1. **POSIX 공유 FD `seek + read_exact` 8스레드 침묵 손상 (치명)**:
   - `11_FP8_AND_SHARD_STREAMING_IMPORTER.md:27`과 `10` §1.3은 `Mutex<ShardReaderCache>` (`<= 2` FD)로 FD를 캐싱하되 "`File::open`+`seek`+`read_exact` `16 MiB` 청크는 락 밖 병렬 실행"하여 기존 `&self` 8스레드 병렬 VQ 피팅(`checkpoint_stream.rs:1978`)과 호환한다고 설계했다.
   - **원인**: Linux에서 같은 오픈 파일 기술(open file description)을 공유하는 `File`은 커널 파일 오프셋을 공유한다. 락 밖에서 8스레드가 동일 `File`에 `seek()` + `read_exact()`를 동시 실행하면 오프셋이 서로 덮어쓰여 **가중치 텐서가 에러 없이 침묵 손상**된다. 또한 LRU 축출로 `File`이 `close`되는 순간 다른 스레드가 읽고 있으면 `EBADF`가 발생한다.
   - **수정**: 캐시 엔트리를 **`Arc<File>`**로 보관하고, 락 밖 병렬 읽기는 반드시 오프셋 무상태 **`std::os::unix::fs::FileExt::read_exact_at(&buf, abs_start)` (`pread64`)**로 수행한다. 축출 시 캐시 맵에서 `Arc`만 제거하면 진행 중인 스레드의 `Arc<File>`이 마지막에 안전하게 `close`된다.
2. **`StageAndClean` 헤더 사전 파싱 모순 & 조기 삭제 후 복구 불능**:
   - **선행 의존성 모순**: `11` §1은 `model-00001`의 공유 스케일 `...ngram_embedding.weight_scale`을 `fp8_scale_cache`(`<= 8.1 MiB`)에 캐시하고, `ImportStep` 전순서로 `last_step <= step` 샤드를 즉시 `unlink`한다. 그러나 `SafetensorsDirectoryStreamer::open_all`(`checkpoint_stream.rs:110-210`)은 기동 시 **모든 샤드 파일의 헤더를 열어 파싱**한다. 지연 스테이징(`StageAndClean`)에서는 `InitMeta` 시점에 **아직 스테이징되지 않은 샤드는 로컬에 존재하지 않으므로**, ① `model.safetensors.index.json`의 `weight_map`만으로 `shard_idx -> last_step`과 스케일 텐서 보유 샤드를 먼저 계산하고, ② 각 샤드 헤더는 해당 샤드가 처음 스테이징될 때 지연 파싱(`ShardSlotState::Unopened -> Loaded`)하되, ③ `model-00001`(및 임의 공유 스케일 보유 샤드)은 `InitMeta`에서 스케일 텐서를 `fp8_scale_cache`로 완전 복사 완료한 뒤에만 `unlink` 후보가 되어야 한다.
   - **병렬 스코프 & `ConsumeTempInput` 영구 손실 위험**: `complete_step`은 반드시 해당 스텝의 모든 `thread::scope` 워커가 `join`된 뒤 단일 스레드 경계에서만 호출되어야 한다. 또한 `ConsumeTempInput` 모드에서 `BackboneLayer(25)` 도중 오류(`0x7F` NaN, I/O 오류 등)가 나면 이미 `unlink`된 `1..24` 샤드가 영구 소실되어 재실행이 불가능하다. 따라서 ① `ConsumeTempInput`은 입력 경로가 `canonicalize` 후 HF 캐시/원본 디렉터리가 아님을 검증하고 symlink를 Fail-Closed 차단하며, ② `Drop`에서는 스테이징 디렉터리 내 자신이 생성한 `.part` 파일만 정리하고, 원본 입력 삭제는 명시적 opt-in + 경고 없이는 절대 기본 활성화하지 말아야 한다.

#### `[MAJ-03]` `FP8 (F8_E4M3)` LUT · 스케일 검증 누락 및 스펙 불일치
1. **스케일 텐서 Fail-Closed 누락**: `11` §2는 `FP8` 데이터 바이트의 `0x7F`/`0xFF`(NaN)만 검사한다. 그러나 `weight_scale` / `weight_scale_inv` (`F32|BF16|F16`)에 **`NaN`, `±Inf`, 또는 `<= 0.0`**이 포함된 경우를 차단하지 않으면 역양자화 결과에 `NaN`/`0`이 침투해 VQ-1.65b 코드북 피팅이 붕괴한다 → 모든 스케일 원소 `s.is_finite() && s > 0.0` (또는 `0.0` 허용 시 명시적 zero-tensor 가드) Fail-Closed 검증 필수.
2. **`weight_scale_inv` 연산 방향 명시 필수**: DeepSeek/Qwen FP8 체크포인트의 `.weight_scale_inv`는 이름과 달리 **곱셈(`w_f32 = fp8_lut[b] * scale_inv`)**이다(`11` §1의 `0x3BA8 = 0.005126953125`도 곱셈 기준 `448 * 0.005127 ≈ 2.3`). 구현 워커가 `inv` 이름만 보고 나눗셈(`/`)을 쓰지 않도록 `safetensors.rs` API 명칭을 `scale_mul`로 못 박고 단위 테스트에 명시해야 한다.
3. **Subnormal · `-0.0` · `F8E5M2` 불일치**: `10` §2는 `F8E4M3`/`F8E5M2` 2종을 요구하나 `11` §2는 `F8_E4M3`만 정의한다. `F8_E4M3` LUT는 subnormal(`exp=0, mant=1..7 -> ±m * 2^-9`), 정규수 `0x78..=0x7E`(`256..448`), `-0.0`(`0x80`)을 IEEE/OCP FP8 E4M3FN 규격과 비트-정확 대조해야 하며, `F8_E5M2`를 수용할지 Fail-Closed 거부할지 구현 전 단일 확정해야 한다.

---

## 5. 관점 4: 빠진 치명적 최적화 vs 과잉 설계 (100배 안정성 · 실효 성능 관점)

### 5.1 스펙 `08`에서 누락된 최대 효과 최적화 5건
1. **`daehand` 핫루프 3대 병목 (`03_DAEMON_CORE_AUDIT.md` 교차 적발, 최우선)**:
   - `inference.rs:2743` & `composable_engine.rs:1680`: **매 토큰 `std::thread::scope`로 PLE OS 스레드 생성/조인** (상주 스레드/채널로 교체 시 토큰당 수십~수백 µs 즉시 절감).
   - `inference.rs:3763-3798` & `composable_engine.rs:2262-2299`: **매 토큰 전체 `gen_ids` `O(N²)` 재디코딩** (장문 응답 시 TPS 급락의 주범 → 증분 UTF-8 버퍼로 `O(1)` 전환).
   - `composable_engine.rs:1765-1986` & `1461-1635`: **매 레이어×2회 `HC4` GPU↔CPU 동기 전송(토큰당 80+회 PCIe 왕복)** + 수십 회 `vec!` 할당. 이를 제거하지 않으면 `08` §7 `O7 (Zero-Alloc)`은 절대 통과 불가.
2. **`cuda_driver_ffi.rs` 비동기 링 슬롯 이벤트 부재 & 교차 스트림 레이스 (`02` `P0-3`)**:
   - `cuda_driver_ffi.rs:1077-1230`의 128-슬롯 링이 `CUevent` 완료 확인 없이 덮어쓰는 **실존 Silent Data Corruption**. `CUDA Graph`보다 훨씬 먼저 수정해야 할 최우선 안정성 결함이다.
3. **`ple_store.rs:256-282` W-TinyLFU Decay 전수 순회 (`01` `PERF-10`)**:
   - `2 GiB` 캐시(`~2,700만` 슬롯)에서 decay 틱마다 전 슬롯을 순회해 수십~수백 ms `p99.9` 테일 스파이크 유발 → 지연 세대(lazy epoch) 감쇠로 `O(1)` 전환 필수.
4. **GPU `P2` 다운클럭 실측 반영 (`00_BASELINE_E3_BEFORE.json:14-18`)**:
   - `p0_ptx_kick_fired: true` 이후에도 `active_pstate == 2`로 유지된다. `RidgeGate` 비용 모델은 이론 `504.2 GB/s`가 아닌 **부팅 시 실측 GPU/DRAM 대역폭**을 자동 주입해야 오판이 없다.
5. **`runtime.rs:3138-3164, 8559-8616` `reset_state`/`truncate_to_pos` `64 KiB` 동기 복사 루프 (`02` `P0-5`)**:
   - 턴 전환 시 수천 회 `cuStreamSynchronize` 유발 → `cuMemsetD8Async` 1회로 TTFT 수백 ms 즉시 단축.

### 5.2 과잉 설계 (YAGNI / 단계화 권고) 4건
1. **`SaebyeokTelemetryAlloc` (`08` §6.4) 프로덕션 상시 장착 금지**: `#[global_allocator]`에 TLS+Atomic 카운터를 상시 걸면 모든 비-추론 할당에 오버헤드가 붙는다 → `#[cfg(feature = "alloc-telemetry")]` 및 `zero_alloc_hotloop` 테스트 전용으로 격리.
2. **MoE `CUDA Graph` (`08` §5.1) 1차 단계 보류**: 40L MoE는 매 레이어 라우터 DtoH 분기 + `64 MiB` VMM 동적 축출 때문에 `120`개 그래프 관리와 VMM 주소 무효화 복잡도가 폭증한다. 1단계에서는 **① `M=4` 루프 단일 그리드화(`runtime.rs:3644-3954`), ② `cuMemsetD8Async`, ③ 이중 sync 제거, ④ KV `Q8_0`**을 먼저 적용해 안전하게 대폭 가속하고, `CUDA Graph`는 2단계(Dense 및 고정 스파인 한정)로 분리.
3. **`io_uring SQPOLL` (`08` §6.2) 기본 비활성(opt-in)**: `CAP_SYS_NICE` 요구 + `CPUAffinity` 충돌 + 코어 점유 리스크 대비 실익이 작다. 비특권 `SINGLE_ISSUER | COOP_TASKRUN | SUBMIT_ALL` + `IORING_REGISTER_BUFFERS/FILES` (`READ_FIXED`)를 1차 표준으로 고정.
4. **Tier 4 KV 캐시까지 `64 MiB` VMM 청크 분할 (`01` §4.1)**: 1단계 Lease는 이미 청크 구조가 있는 **탄력 VQ 전문가 캐시(`runtime.rs:2432`)의 VMM `cuMemUnmap` + `nvmlDeviceGetMemoryInfo_v2` 검증 게이트 + 전량 `unload`**로 완결하고, KV 청크 VMM화는 `Q8_0` 전환 후속 단계로 분리.

---

## 6. 구현 착수 전 필수 조치 체크리스트 (총괄/Carbon 워커 전달용)

1. **[규약 확정 1분]** `IpcControlOp 11..=13`, Tier 번호(`01` 기준), 기본 HTTP 포트, `F8_E5M2` 수용 여부를 `daehan-contract` 단일 정본으로 확정.
2. **[수치 보정]** `TOTAL_CHUNKS`를 `floor(cuDeviceTotalMem / 64 MiB)`(실기 `185`)로 동적화하고 `08` §5.3.1 탄력 아레나 상한을 `80~83`청크로 하향.
3. **[SIMD 설계 보정]** `10`의 `_mm256_dpbusd_epi32` → `_mm256_dpbusd_avx_epi32` 정정; `08` §3.4 4-Row 서브벡터 인터리빙 + `M=4` `1R×4T`(스필 `0 B`); Ternary `vperm2i128`/in-lane 정렬 + `I8` `simd_cols = cols & !31` + `mul_scales_first` 보존.
4. **[P/E + VMM 안전성]** `systemd` `CPUAffinity`에 E코어 `20..23` 포함(또는 `SQPOLL` opt-in), P코어 순서 `8,10,0,2,4,6,12,14` 통일, `CU_CTX_SCHED_SPIN` 제거, `cuMemUnmap` 전 3-스트림 동기화 + `vmm_epoch` 무효화, `cuda_driver_ffi.rs` 128-슬롯 링 `CUevent` 추가.
5. **[FP8/임포터 안전성]** `ShardReaderCache`를 `Arc<File>` + `pread64` (`read_exact_at`)로 설계, `StageAndClean` 지연 헤더 파싱 + `weight_scale` `is_finite() && > 0` 검증 + `thread::scope` 조인 후 `complete_step` 호출 강제.
6. **[우선순위 재배치]** `daehand` 핫루프 3대 병목(`thread::scope` 매 토큰 생성, `O(N²)` 디코딩, `HC4` PCIe 왕복)과 `ple_store` decay 스파이크를 1차 성능 스프린트 최상단에 편입.
