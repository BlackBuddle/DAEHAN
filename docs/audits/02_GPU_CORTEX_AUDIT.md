# 02. `daehan-cortex-gpu` 전수 줄단위 감사 보고서 (성능 · 안정성 · VRAM 탄력성)

- **작성**: Helium 워커 2 (`Gemini Helium (High)`, 2026-12-30)
- **감사 대상 (실파일 직접 완독 및 검증)**:
  - `crates/daehan-cortex-gpu/Cargo.toml` (13줄)
  - `crates/daehan-cortex-gpu/src/lib.rs` (834줄)
  - `crates/daehan-cortex-gpu/src/cuda_driver_ffi.rs` (2,027줄)
  - `crates/daehan-cortex-gpu/src/port.rs` (2,499줄)
  - `crates/daehan-cortex-gpu/src/hot_kernels/mod.rs` (378줄)
  - `crates/daehan-cortex-gpu/src/hot_kernels/vq_cache.rs` (202줄)
  - `crates/daehan-cortex-gpu/src/hot_kernels/runtime.rs` (8,619줄)
  - `crates/daehan-cortex-gpu/src/hot_kernels/ptx_src.rs` (5,574줄)
- **대조 스펙**:
  - `docs/specs/01_WEB_UI_AND_VRAM_LEASE.md` (`64 MiB` 탄력 청크, CUDA VMM `cuMemUnmap`/`cuMemRelease`, `nvmlDeviceGetMemoryInfo_v2` 검증 게이트, Tier 1 비전 우선순위)
  - `docs/specs/08_EXTREME_PERFORMANCE_OPTIMIZATION.md` (`CUDA Graph`, `sm_89` 3-Stream 우선순위·L2 persisting `24 MiB`, KV `Q8_0`, CTA `<= 120 µs`, `Zero-Alloc`)
- **수정 범위**: 본 감사 문서 단독 생성 (`crates/` 및 타 문서 무수정).

---

## 0. 결론 (Executive Summary)

`daehan-cortex-gpu`는 `unsafe`를 `cuda_driver_ffi.rs` 한 파일에 격리하고 PTX 서명·`DeviceBufferId` 범위 검사를 갖춘 견고한 골격이나, **`RTX 4070 SUPER`(`12,282 MiB`, `sm_89`) 실기에서 목표 SLA(`CUDA Graph`, Tier 0 비전 `p99 <= 12 ms`, `64 MiB` 청크 `< 250 ms` 물리 반환, Zero-Alloc 디코드)를 직접 위반하는 결함이 다수 실재**한다.

| 심각도 | 건수 | 핵심 결함 요약 |
| :---: | :---: | :--- |
| **P0 (즉시 수정)** | **6건** | ① `port.rs:1827-1960` 7개 커널 계약의 비-`checked` 곱셈(오버플로 래핑/패닉·범위 검증 우회), ② `cuda_driver_ffi.rs:769` `Drop`의 `TLS_BOUND_CTX_GEN` 무조건 `0` 초기화 및 `1077-1230` 비동기 링 슬롯 이벤트 부재(덮어쓰기 경합), ③ `cuda_driver_ffi.rs:910-980` `stream`/`stream_dtoh` 간 이벤트 동기화 부재(데이터 레이스), ④ `cuda_driver_ffi.rs:1308-1319` `cuMemFree_v2`만 호출하고 `cuMemUnmap`/`cuMemRelease`·`nvmlDeviceGetMemoryInfo_v2` 검증 게이트 부재 + `device_buffers` `Vec` 영구 누수, ⑤ `runtime.rs:2479` `Err(_) => break`로 비-OOM 오류 삼킴, ⑥ `runtime.rs:3138-3164` `reset_state` & `8559-8616` `truncate_to_pos`의 `64 KiB` 동기 CPU→GPU 복사 루프 |
| **P1 (성능 핵심)** | **6건** | ① `cuda_driver_ffi.rs:116-244` `CUDA Graph`·스트림 우선순위·`L2 persisting`(`CUaccessPolicyWindow`) 심볼 전무, ② `cuda_driver_ffi.rs:513` `cuCtxCreate(..., 0x01, dev)` (`CU_CTX_SCHED_SPIN`) CPU 100% 스핀 점유, ③ `cuda_driver_ffi.rs:1005-1334` 동기 `upload`/`download`의 이중 `cuStreamSynchronize` 스톨 & `sync_token_pipeline:1624` `stream_sync_calls: 1` 허위 보고, ④ `ptx_src.rs:1381-2035` KV 캐시 `f32`(4 B/elem, `Q8_0` 대비 3.76× 낭비) 및 `GQA` 단일 블록 `seq_len` 순차 순회(`<= 120 µs` 위반 위험), ⑤ `ptx_src.rs:4652, 5149` `I8_2D_*` 스칼라 `ld.global.u32` (128-bit `v4.u32` 미사용), ⑥ `runtime.rs:8214` `download_hc_streams_row_f32` 및 `8263-8357` 힙 할당 + `load_from_file` 동기 업로드 |
| **P2 (경량화·품질)** | **4건** | ① `runtime.rs`(8,619줄) 7개 서브모듈 분할 및 5곳 중복 SwiGLU/로더/배치 코드 통합, ② `ptx_src.rs`(5,574줄) `build_gated_deltanet_step_sigmoid_ptx:62-97` 취약한 문자열 치환·`assert!` 제거 및 `L_hd256_store:1729` 중복 정리, ③ `port.rs:647-2007` 1,360줄 계약 검증기 테이블화 및 8바이트 정렬 검사 보강, ④ `cuda_driver_ffi.rs:995` `next_buf_id.saturating_add(1)` 및 `evaluate_power_transition:827-858` 가짜 DeepSleep 상태 정리 |

---

## 1. 근거 · 가정 · 한계

### 1.1 직접 확인 근거 (`E1`)
- `crates/daehan-cortex-gpu/src/` 위 7개 소스 파일과 `Cargo.toml`을 전수 읽기 및 `grep`/`wc`로 정확한 줄 번호와 PTX 명령어 빈도(`ptx_src.rs`: `dp4a.s32.s32` 57, `div.rn.f32` 50, `ld.global.nc` 34, `bar.sync` 20, `sqrt.rn.f32` 11, `ld.global.v4` 6, `membar.cta` 4, `mma.sync` **0**, `cp.async` **0**, `ld.global.cs`/`cg` **0**)를 확인하였다.
- `docs/specs/01_WEB_UI_AND_VRAM_LEASE.md` §4.3 및 `docs/specs/08_EXTREME_PERFORMANCE_OPTIMIZATION.md` §5와 1:1 대조하였다.

### 1.2 가정 (Assumptions)
1. **CUDA Driver ABI 플래그 기준**: `cuda_driver_ffi.rs:513`의 `cuCtxCreate(..., 0x01, dev)`는 표준 CUDA Driver API의 `CU_CTX_SCHED_SPIN = 0x01`로, `cuMemHostAlloc(..., 0)`은 기본(`CU_MEMHOSTALLOC_DEFAULT`)으로 해석한다.
2. **하드웨어 전제**: `08_EXTREME_PERFORMANCE_OPTIMIZATION.md` 기준 `NVIDIA GeForce RTX 4070 SUPER` (`sm_89`, `48 MiB` L2, `12,282 MiB` VRAM, 드라이버 `595.112.07`, Dual Copy Engine)를 대상으로 평가한다.
3. **형제 파일 경계**: `composable_kernels.rs`, `sim.rs`, `vision_kernels.rs`, `hot_kernels/tests.rs`는 지시서 범위 밖으로 직접 감사하지 않았으며, 본 감사에서 참조하는 상수/엔트리 심볼만 `lib.rs`/`port.rs`/`ptx_src.rs`를 통해 교차 확인하였다.

### 1.3 한계 (Limits)
- 본 감사에서는 빌드·실기 GPU 벤치마크·NVML 실측(`E3`)을 실행하지 않았다(정적 줄 단위 감사 전용). 따라서 지연 시간 수치(`~3.2 µs/launch`, `<= 120 µs` 등)는 `08` 스펙의 Roofline 및 드라이버 특성 모델에 근거한 추정치다.
- 후속 Carbon 구현 워커는 각 P0/P1 패치 적용 후 `cargo test -p daehan-cortex-gpu` 및 실기 GPU 환경에서 `E3` 계측으로 효과를 확정해야 한다.

---

## 2. 성능 병목 정밀 감사

### 2.1 `cuLaunchKernel` 오버헤드 및 CUDA Graph 미지원
- **`cuda_driver_ffi.rs:116-143`, `167-244` (`CudaDriverVtable`)**:
  - `cuStreamBeginCapture_v2`, `cuStreamEndCapture`, `cuGraphInstantiateWithFlags`, `cuGraphLaunch`, `cuGraphDestroy`, `cuGraphExecDestroy` 심볼이 **전혀 로드되지 않는다**.
- **`runtime.rs:3391-4058` (`run_layer_attn_and_router_topk_batch_on_device`)**:
  - `M = 4` 배치 경로임에도 **`GQA`에서 `for m in 0..m_width`로 `rmsnorm(q)`, `rope(q)`, `rope(k)`, `gqa_attn_step`을 토큰마다 개별 런치**한다(GQA 1층당 최대 16회 `cuLaunchKernel`).
  - `DeltaNet` (`runtime.rs:3644-3686`)도 `m = 1..m_width`에 대해 `conv + step`을 3회 반복 개별 런치한다.
  - `PLE` (`runtime.rs:4835-4870`)도 `m = 1..m_width` 개별 런치를 반복한다.
- **`runtime.rs:5145`, `5492`, `6153`, `4060`**:
  - 레이어별 라우터 Top-K DtoH(`4060`)가 40회 동기화되어 스텝 전체를 단일 `CUgraphExec`로 캡처하는 것을 막는다. `08` 스펙 §5.1대로 **레이어 전단 Spine 그래프 `G_pre[l, M]` + `d_step_ctrl` 고정 주소**로 1차 전환해야 한다.

### 2.2 `sm_89` L2 Persisting Window 및 캐시 제어 힌트 부재
- **`cuda_driver_ffi.rs:116-244`**: `cuStreamSetAttribute` 및 `CUaccessPolicyWindow` 구조체/상수(`CU_ACCESS_PROPERTY_PERSISTING`, `CU_ACCESS_PROPERTY_STREAMING`)가 없다.
- **`ptx_src.rs` 전역**: `ld.global.cs`(streaming) / `ld.global.cg` 명령어가 **0건**이다. `64 MiB` 탄력 청크 전문가 가중치 스트리밍 읽기가 `RTX 4070 SUPER`의 `48 MiB` L2 캐시를 오염시켜 `GatedDeltaNet` 상태 행렬·최근 KV 핫 블록·라우터 가중치를 밀어낸다.
- **`cuda_driver_ffi.rs:513` (`cuCtxCreate`)**: 플래그 **`0x01` (`CU_CTX_SCHED_SPIN`)**이 고정되어 있어 드라이버 동기화 대기 중 추론 스레드가 CPU를 100% 스핀 점유한다(비전/하트비트/전력 효율 저하). `CU_CTX_SCHED_AUTO`(`0x00`) 또는 `CU_CTX_SCHED_BLOCKING_SYNC`(`0x04`) 선택 옵션(기본은 P코어 격리 환경에 맞춘 정책화)이 필요하다.

### 2.3 동기화 스톨 및 허위 텔레메트리
- **`cuda_driver_ffi.rs:1032-1064` (`upload_device_buffer`)**: 매 호출마다 **`cuStreamSynchronize(stream_dtoh)` + `cuStreamSynchronize(stream)` 총 2회 강제 동기화**를 수행한다.
  - 또한 `src.len() > SYNC_IO_STAGING_BYTES` (`3.5 MiB`, `line 51`)인 경우 pageable 호스트 메모리에 대해 `cuMemcpyHtoDAsync`를 호출한 뒤 즉시 sync하여 `nvidia.ko` 내부 스테이징 스톨을 유발한다.
- **`cuda_driver_ffi.rs:1259-1293` (`download_device_buffer`)**: 동일하게 `stream_dtoh` sync → `cuMemcpyDtoHAsync` → `stream` sync로 **호출당 2회 블로킹 동기화**.
- **`cuda_driver_ffi.rs:1579-1607`, `1624` (`sync_token_pipeline`)**:
  - 실제로는 `cuStreamSynchronize(self.stream)` (`1581`) + `cuStreamSynchronize(self.stream_dtoh)` (`1585`) + 조건부 `cuStreamSynchronize(self.stream_dtoh)` (`1603`)로 **2~3회 동기화**하지만 반환값은 **`stream_sync_calls: 1` (`1624`)**로 하드코딩되어 텔레메트리가 왜곡된다.
- **`runtime.rs:3138-3164` (`reset_state`)**: `self.zero_chunk`(`<= 64 KiB`)로 `state_buf` + `deltanet_slot_b_buf` + `q24_40_accum` 전체를 동기 `upload_device_buffer` 루프로 CPU→PCIe→GPU 전송한다. `300 MiB` 기준 ~4,800회 루프 × 2회 sync = **수천~만 회 `cuStreamSynchronize`** 발생 (`cuMemsetD8Async` 또는 `ZERO_F32_PTX` 1회 호출로 교체 시 수백 ms → `< 0.2 ms`).
- **`runtime.rs:8559-8616` (`truncate_to_pos`)**: 동일한 `64 KiB` 동기 업로드 루프로 KV 꼬리를 0으로 채운다.
- **`runtime.rs:1686-1708` (`finish_runtime_init` `zero_centered_rms_norm`)**: 레이어마다 `q_norm`/`k_norm`을 GPU→CPU 다운로드 후 `1.0 + w` 수정 뒤 재업로드(동기 왕복 `2 × num_gqa_layers`). 파일 업로드 전 호스트에서 프리폴딩하면 GPU 왕복 0회.

### 2.4 Pinned DMA / 스트림 우선순위 / 비동기 링 경합
- **`cuda_driver_ffi.rs:527-534`**: `stream`, `stream_dtoh` 모두 `cuStreamCreate(..., CU_STREAM_NON_BLOCKING)`으로 생성되어 **하드웨어 우선순위 분리(`cuStreamCreateWithPriority`, `cuCtxGetStreamPriorityRange`) 및 독립 DMA 승격 스트림(`promo_stream`)이 부재**하다.
- **`cuda_driver_ffi.rs:542-550`**: `cuMemHostAlloc` 플래그가 `0` (`CU_MEMHOSTALLOC_PORTABLE` 미지정). 단일 컨텍스트에서는 동작하나 향후 다중 컨텍스트/비전 컨텍스트 공유 시 재매핑 비용이 발생한다.
- **`cuda_driver_ffi.rs:1077-1137` (`upload_device_buffer_async`), `1139-1230` (`stage_typed_ptr_table_async`)**:
  - `ring_slot % ASYNC_STAGING_RING_SLOTS` (`128`)로 링 슬롯을 선택하면서 **`cuEventRecord`/`cuEventQuery` 완료 확인이 전혀 없다**.
  - `runtime.rs:7360-7378` (`upload_bytes_chunked_async`)에서 `total_bytes > 512 KiB` (`128 × 4 KiB`)이거나 고속 연속 스텝이 `128` 슬롯을 한 바퀴 돌면 GPU DMA가 아직 읽는 중인 Pinned 호스트 메모리를 CPU가 덮어쓰는 **Silent Data Corruption**이 발생한다.
- **`cuda_driver_ffi.rs:910-980` (`submit_layer_activation_dma`)**:
  - `self.stream`에 `cuMemcpyHtoDAsync`, `self.stream_dtoh`에 `cuMemcpyDtoHAsync`를 **상호 `cuEventRecord`/`cuStreamWaitEvent` 없이** 독립 발행한다.
  - `launch_kernel_with_args`가 `self.stream`에서 `d_act_out`에 쓰는 도중 `self.stream_dtoh`가 먼저 읽어버릴 수 있는 **교차 스트림 데이터 레이스**가 존재한다. (`sync_token_pipeline:1588-1605`에서 사후 재복사로 덮어쓰고 있으나, 중간에 불필요한 DtoH 트래픽이 중복 발생하고 `h_pinned_dtoh` 경합 위험이 남는다.)

### 2.5 KV `Q8_0` 기회 및 PTX `sm_89` 최적화 여지
- **KV 캐시 `f32` 고정 (`runtime.rs:1197-1201`, `ptx_src.rs:1381-2035`)**:
  - 현재 GQA KV 캐시는 `f32` (`4 B/elem`)다. `08` 스펙 §5.3.1의 **`Q8_0` (`34 B / 32 elems = 1.0625 B/elem`)** 대비 **VRAM 3.76배 낭비**(FP16 대비도 2배)이며, 메모리 대역폭 바운드인 어텐션 디코드 읽기량을 ~3.7× 줄일 수 있는 최대 단일 VRAM·대역폭 기회다.
- **GQA 단일 블록 `seq_len` 순차 루프 (`ptx_src.rs:1487-1605`, `1835-1954`)**:
  - `daehan_gqa_attn_step_f32`는 헤드당 단일 CTA가 `0..seq_len` 전체를 순차 순회하고 `membar.cta` + `bar.sync 0` (`1603`, `1644`, `1891`, `1954`)를 사용한다. `seq_len = 8K~32K`에서 단일 커널 실행 시간이 `08` 스펙의 **`<= 120 µs` SLA**를 초과해 Tier 0 비전(`saebyeok-edge`) 선점을 지연시킬 수 있다 → Split-KV (FlashDecoding 스타일) 도입 필수.
- **128-bit 벡터화 누락 및 Tensor Core 미활용 (`ptx_src.rs`)**:
  - `I8_2D_GATE_UP_SWIGLU_F32_PTX` (`ptx_src.rs:4652-4665`) 및 `I8_2D_DOWN_Q24_40_ADD_PTX` (`ptx_src.rs:5149-5160`): 핵심 2D MoE 핫 커널이 **스칼라 `ld.global.u32`**만 사용한다 (`DP4A_GEMV_DSCALE_PTX`처럼 16B 정렬 분기 `ld.global.v4.u32` + `ld.global.nc.v4.u32` 미적용).
  - `GATED_DELTANET_STEP_F32_PTX` (`ptx_src.rs:728`, `854`, `954`, `1104`): 3개 분기 모두 `ld.global.f32`/`st.global.f32` 스칼라 접근 + `L_hd128_upd`에서 `128×128` 상태 행렬을 매 토큰 2회 읽기·1회 쓰기.
  - `VQ165_GEMV_DSCALE_PTX` (`ptx_src.rs:2658-2672`): `64 B` 코드북을 32배 복제한 `s_cb[2048]` (`8 KiB`)을 **매 CTA가 매 런치마다 루프 로딩 + `bar.sync 0`** 수행하며 `ld.global.u32` 스칼라 로드 사용.
  - `mma.sync` (`sm_89` INT8/FP8 Tensor Core) **0건**: `M >= 4` 투기 검증 및 Prefill TTFT 가속 경로 부재.

---

## 3. VRAM 탄력성 & 안정성 정밀 감사

### 3.1 `64 MiB` 청크 즉시 방출(`cuMemFree`/`cuMemUnmap`) 연결 지점 결함
- **`runtime.rs:2432-2486` (`resize_vq_expert_cache_chunks`)**:
  - 축소 시 `cache.chunks.pop()` → `clear_slot_metadata` → `global_slots.truncate` → `cortex.free_device_buffer(chunk_buf)?`를 호출한다.
  - **결함 A (오류 삼킴)**: `runtime.rs:2479` **`Err(_) => break`** — OOM뿐 아니라 `P0WakeKickRequiredBeforeDma`, `CudaCallFailed` 등 치명적 오류까지 조용히 무시하고 `Ok(...)`를 반환한다.
  - **결함 B (청크 누수 위험)**: `runtime.rs:2447-2453`에서 `chunks.pop()` 및 메타데이터 삭제를 `cortex.free_device_buffer(chunk_buf)?` **이전**에 수행한다. 드라이버 해제 실패 시 해당 `DeviceBufferId`가 영구 유실(누수)된다.
  - **결함 C (`c_idx as u16`)**: `runtime.rs:2473`에서 범위 검사 없이 절단 캐스팅(현재 12GB VRAM은 ~192 청크로 안전하나 `u16::try_from` 권장).
- **`cuda_driver_ffi.rs:116-244`, `1308-1320` (`free_device_buffer`)**:
  - `01_WEB_UI_AND_VRAM_LEASE.md` §4.3 Step 2가 요구하는 **CUDA VMM API (`cuMemAddressReserve`, `cuMemCreate`, `cuMemMap`, `cuMemUnmap`, `cuMemRelease`)**가 전혀 없으며 단순 `cuMemFree_v2`만 호출한다. 드라이버 풀링/단편화 시 물리 VRAM이 즉시 커널로 반환되는지 검증할 수 없다.
- **`cuda_driver_ffi.rs:285-353` (`OptionalNvml`)**:
  - **`nvmlDeviceGetMemoryInfo_v2`가 로딩되지 않는다**. 따라서 `01` 스펙 §4.3 Step 3의 NVML 실측 `memory.free` 검증 게이트를 `daehan-cortex-gpu` 내부에서 수행할 수 없다.
- **`port.rs:2361-2499` (`HotCortexPort`)**:
  - `64 MiB` 청크 언매핑·NVML 실측 조회를 위한 포트 메서드(`query_nvml_memory_info`, `unmap_chunk` 또는 VMM-backed `free_device_buffer` 계약)가 없다.

### 3.2 CUDA FFI `unsafe` 누수 · 드롭 순서 결함
- **`cuda_driver_ffi.rs:769` (`Drop for LinuxCudaDriverCortex`)**:
  - **`TLS_BOUND_CTX_GEN.with(|c| c.set(0));`** — 컨텍스트 파괴 시 해당 스레드 TLS를 **무조건 `0`으로 리셋**한다. 동일 스레드에 다른 살아있는 `LinuxCudaDriverCortex` 인스턴스가 있으면 캐시 무효화 오류를 유발하고, 반대로 `self.ctx`가 현재 바인딩되어 있는지 확인(`get() == self.ctx_gen`)하지 않는다.
  - 또한 `Drop` 733행에서 `cu_ctx_set_current(self.ctx)`의 반환값을 버린 채 후속 `cu_mem_free`/`cu_module_unload`/`cu_stream_destroy`를 호출한다.
- **`cuda_driver_ffi.rs:647-656`, `1317-1319` (`device_buffers` 영구 누수)**:
  - `free_device_buffer`가 `self.device_buffers[idx].alive = false; d_ptr = 0;`만 설정하고 슬롯을 재사용(프리리스트)하거나 제거하지 않는다. 장시간 실행하며 `64 MiB` 청크 할당/해제를 반복하면 `Vec`이 무한 성장하고 `find_live_buffer`가 매 커널 런치마다 **O(N) 선형 탐색**으로 느려진다.
- **`cuda_driver_ffi.rs:995` (`next_buf_id`)**:
  - `self.next_buf_id.saturating_add(1)` — `u32::MAX` 도달 시 ID 충돌로 기존 살아있는 버퍼와 ID가 별칭(aliasing)될 수 있다. `checked_add(1)` 에러 반환 또는 `u64`/세대 번호 프리리스트가 안전하다.
- **`cuda_driver_ffi.rs:827-858` (`evaluate_power_transition`)**:
  - `DeepSleep` 진입 시 실제 GPU 버퍼를 언매핑하지 않고 `self.resident_vram_bytes` 숫자만 `DEEPSLEEP_VRAM_THRESHOLD_BYTES - 32 MiB`로 변경한다. 실제 NVML/드라이버 VRAM과 런타임 상태가 불일치한다.
- **정상 확인 사항**: `try_open_with_config` (`513-595`)의 초기화 실패 롤백 순서(module → d_out → d_in → pinned host → streams → ctx → dlclose)와 `Drop` (`731-779`)의 해제 순서는 역순으로 올바르게 구현되어 있다. `OptionalNvml::try_load` (`285-353`) 실패 경로의 `sd()`/`dlclose()` 정리도 누수 없음.

### 3.3 정수 오버플로 · 패닉 · 오류 코드 무시 위험
- **`port.rs:1827-1960` (`validate_builtin_hot_kernel_contract` — 치명적 P0)**:
  - 앞선 17개 커널은 모두 `checked_mul`을 쓰는데, 마지막 7개 커널은 **raw `*` 곱셈**을 사용하여 큰 `u32` 입력 시 **디버그 패닉 / 릴리스 오버플로 래핑(범위 검사 우회)**이 발생한다:
    - `HC4_REPLICATE_F32_ENTRY_SYMBOL` (`port.rs:1844-1845`): `m_width * h_dim * 4`, `m_width * hc_count * h_dim * 4`
    - `HC4_SCALE_SILU_F32_ENTRY_SYMBOL` (`port.rs:1859`): `len * 4`
    - `HC4_GATE_REDUCE_F32_ENTRY_SYMBOL` (`port.rs:1878-1879`): `m_width * hc_count * h_dim * 4`, `m_width * h_dim * 4`
    - `HC4_POST_INJECT_BATCH_F32_ENTRY_SYMBOL` (`port.rs:1899-1901`): `m_width * hc_count * h_dim * 4`, `m_width * h_dim * 4`, `m_width * hc_count * 4`
    - `PLE_GATE_VFLAT_F32_ENTRY_SYMBOL` (`port.rs:1925-1926`): `m_width * hc_count * h_dim * 4`, `m_width * h_dim * 4`
    - `PLE_DILATED_CONV_ADD_F32_ENTRY_SYMBOL` (`port.rs:1940-1942`): `ch * 4`, `ch * 4 * 4`, `9 * ch * 4`
    - `ZERO_F32_ENTRY_SYMBOL` (`port.rs:1958`): `len * 4`
- **`port.rs:514-518` (`check_typed_ptr_arg`) & `cuda_driver_ffi.rs:1505` (`launch_kernel_with_args`)**:
  - `byte_offset % 4 != 0`만 검사하므로 `u64`/`i64`/`f64`(예: `Q24.40` `i64` 누적 버퍼, `ptr_table`)의 **8바이트 자연 정렬 위반**을 놓칠 수 있다. 또한 `cuda_driver_ffi.rs:1506`은 계약 함수가 없는 사용자 커스텀 커널에 대해 `len: 1`만 확인한다.
- **`cuda_driver_ffi.rs:1009-1010`, `1495`, `1590`**:
  - `1u128 << layer_idx` 시프트는 현재 `MAX_PIPELINE_LAYERS = 128`(`port.rs:47`)과 `layer_idx < n_layers` 가드로 안전하나, `MAX_LAYERS`가 추후 확장되면 즉시 패닉한다. 상수 `const _: () = assert!(MAX_PIPELINE_LAYERS <= 128);` 컴파일 타임 가드가 필요하다.
- **`cuda_driver_ffi.rs:1487-1511` (`AlignedParamBuffer`)**:
  - 검증 결과: 각 인자 `i`가 최대 8바이트 정렬 패딩 후 8바이트를 차지하므로 `off + width <= (i + 1) * 8 <= MAX_KERNEL_ARGS * 8`이 수학적으로 보장되어 슬라이스 OOB 패닉은 발생하지 않는다(오보 방지 확인).
- **`runtime.rs:8214` (`download_hc_streams_row_f32`)**:
  - `&self` 시그니처 때문에 사전 할당된 `host_byte_scratch`를 못 쓰고 매 호출마다 `let mut raw = vec![0u8; byte_len];` 힙 할당을 발생시킨다(`08` 스펙 Zero-Alloc 위배).
- **`runtime.rs:2479` (`resize_vq_expert_cache_chunks`)**: 위 3.1 결함 A 참조.
- **`cuda_driver_ffi.rs:459-461` (`query_gpu_device_caps`)**: `cu_mem_get_info` 반환 코드 무시(`let _ = ...`). 실패 시 `free_vram_bytes = 0, total_vram_bytes = 0`이 조용히 전파된다.
- **`ptx_src.rs:62-97` (`build_gated_deltanet_step_sigmoid_ptx`)**: PTX 텍스트 문자열 치환 + `assert!` 3개. PTX 공백/레지스터 번호 1글자 변경 시 런타임 패닉.

---

## 4. 경량화 · 모듈화 분석

### 4.1 `runtime.rs` (8,619줄) 중복 및 분할 제안
| 중복 그룹 | 정확한 줄 범위 | 개선 방향 |
| :--- | :--- | :--- |
| 파일 헤더·디스크립터 읽기 + 전 디스크립터 CRC32C 검증 루프 | `load_from_file` (`1795-1900`), `load_mtp_from_file` (`1901-1986`), `load_from_file_elastic_spine` (`1987-2177`) | 공통 헬퍼 `open_and_verify_hot_file()` 1개로 통합 (~160줄 절감) |
| 단일 전문가 SwiGLU FFN 실행 시퀀스 | `enqueue_shared_expert_on_device` (`5770-5865`), `enqueue_hot_expert_ffn_accum_on_device` (`5897-5970`), `run_layer_attention_and_router_with_pos_thw` (`6280-6355`), `run_hot_expert_ffn` (`6407-6508`), `enqueue_single_expert_fallback_to_hidden` (`8081-8176`) | `enqueue_expert_swiglu_ffn(...)` 1개로 통합 (~200줄 절감) |
| 탄력 캐시 업로드/축출 | `evict_or_upload_vq_expert_global` (`2491-2570`), `evict_or_upload_i8_expert_global` (`2571-2665`) | 공통 슬롯 선택·메타 초기화·원자 커밋 헬퍼 추출 (~80줄 절감) |
| 2D fused `Q24.40` 배치 플러시 | `flush_vq165_2d_q24_40_batch` (`7789-7940`), `flush_i8_2d_q24_40_batch` (`7941-8079`) | 공통 `quantize + meta + down_launch` 헬퍼로 통합 |
| 선형 투영 런처 | `launch_linear_dscale_to_buf` (`7322-7464`), `launch_linear_batch_m4` (`7465-7549`) | `m_width = 1` 경로를 `launch_linear_batch_m4`로 일원화 |

**권장 서브모듈 분할안** (`crates/daehan-cortex-gpu/src/hot_kernels/`):
1. `layout.rs`: `TensorRef`, `ScratchOffsets`, `parse_hot_descriptors_layout` (`1-1500줄` 영역)
2. `loader.rs`: `load_from_file*`, `load_from_bytes`, `finish_runtime_init` (`1501-2260줄`)
3. `vq_ops.rs`: `init_elastic_*`, `resize_*`, `evict_or_upload_*`, `init_vq_expert_cache` (`2340-3137줄`)
4. `forward_batch.rs`: `M = 1..4` 배치·2D MoE·`Q24.40` 커밋 (`3391-4606`, `7789-8176줄`)
5. `hc4_ple_mtp.rs`: `PLE`, `HC4`, `1L MTP` (`4607-5660줄`)
6. `forward_legacy.rs`: 레거시 `M = 1` 호스트 왕복 경로 (`5661-7200줄`)
7. `snapshot.rs`: `PrefixStateSnapshot` 저장/복원/절단 (`8177-8619줄`)

### 4.2 `ptx_src.rs` (5,574줄) 정리 포인트
- `build_gated_deltanet_step_sigmoid_ptx()` (`62-97`)의 취약한 문자열 치환을 **명시적 정적 PTX 또는 `include_bytes!` 기반 빌드타임 생성**으로 전환한다.
- `GQA_ATTN_STEP_F32_PTX`의 `L_hd256_store` (`1729-1819`)는 동일 `sigmoid` 계산식을 8회 복붙한다 — 루프 또는 매크로/템플릿 생성으로 압축한다.
- `VQ165_GEMV_DSCALE_PTX` (`2615-2917`), `VQ165_2D_GATE_UP_SWIGLU_F32_PTX` (`4063-4579`), `VQ165_2D_DOWN_Q24_40_ADD_PTX` (`4756-5076`)의 6-bit 언패킹·2048-entry `s_cb` 코드가 3곳에 대량 중복된다.

### 4.3 `port.rs` (2,499줄) 정리 포인트
- `validate_builtin_hot_kernel_contract` (`647-2007`, 약 1,360줄)를 커널 패밀리별 서브 헬퍼(또는 디스크립터 테이블)로 분리하여 체크 로직 누락(예: `1827-1960`의 `checked_mul` 누락)을 구조적으로 방지한다.

---

## 5. Carbon 구현 워커용 우선순위별 패치 지시서

> **규칙**: 각 패치는 독립적으로 빌드·시험 통과 후 다음 단계로 진행한다. 모든 변경 후 `cargo test -p daehan-cortex-gpu` 실행 필수.

### P0 — 보안 · 정확성 · 물리 VRAM 반환 (즉시 착수)

1. **`P0-1`: `port.rs` 비-`checked` 정수 곱셈 7개 커널 수정**
   - 대상: `crates/daehan-cortex-gpu/src/port.rs:1827-1960` (`HC4_REPLICATE`, `HC4_SCALE_SILU`, `HC4_GATE_REDUCE`, `HC4_POST_INJECT_BATCH`, `PLE_GATE_VFLAT`, `PLE_DILATED_CONV_ADD`, `ZERO_F32`)
   - 방향: 모든 `*`를 `.checked_mul(...)` 및 `.ok_or(CortexError::InvalidKernelLaunchConfig)?`로 교체하고, 경계값(`u32::MAX`) 단위 테스트 추가.
   - 검증: `cargo test -p daehan-cortex-gpu --lib port` (또는 해당 신규 테스트명)

2. **`P0-2`: `cuda_driver_ffi.rs` FFI 안정성 (`TLS_BOUND_CTX_GEN`, `device_buffers` 누수, `next_buf_id`, `cu_mem_get_info`)**
   - 대상: `crates/daehan-cortex-gpu/src/cuda_driver_ffi.rs:459-461`, `647-656`, `733-779`, `995`, `1308-1320`
   - 방향:
     - `Drop:769`에서 `TLS_BOUND_CTX_GEN.with(|c| if c.get() == self.ctx_gen { c.set(0); });`로 조건부 초기화.
     - `device_buffers`를 슬롯 프리리스트(`free_slots: Vec<usize>`) + `O(1)` 인덱스 기반 핸들(세대 번호 포함)로 교체하여 무한 증가 및 `O(N)` 탐색 제거.
     - `next_buf_id`를 `checked_add(1)` 에러 반환(또는 `u64` 세대 번호)으로 변경.
     - `query_gpu_device_caps:460`에서 `cu_mem_get_info` 반환값 검사 추가.
     - 컴파일 타임 가드 `const _: () = assert!(crate::port::MAX_PIPELINE_LAYERS <= 128);` 추가.
   - 검증: `cargo test -p daehan-cortex-gpu` + 반복 alloc/free 10,000회 단위 테스트로 `device_buffers.len()` 상수 유지 확인.

3. **`P0-3`: `cuda_driver_ffi.rs` 비동기 링 이벤트 동기화 & 교차 스트림 데이터 레이스 차단**
   - 대상: `crates/daehan-cortex-gpu/src/cuda_driver_ffi.rs:116-244`, `910-980`, `1077-1230`
   - 방향:
     - `cuEventCreate`, `cuEventDestroy_v2`, `cuEventRecord`, `cuEventSynchronize`, `cuStreamWaitEvent`를 `CudaDriverVtable`에 추가.
     - `ASYNC_STAGING_RING_SLOTS` (`128`) 각 슬롯에 `CUevent`를 연결해 `upload_device_buffer_async`/`stage_typed_ptr_table_async`가 슬롯 재사용 직전에만 필요 시 완료 대기(`0` 불필요 sync).
     - `submit_layer_activation_dma` + `launch_kernel_with_args` ↔ `stream_dtoh` 간에 `cuEventRecord` + `cuStreamWaitEvent`를 삽입해 교차 스트림 레이스 제거.
   - 검증: `cargo test -p daehan-cortex-gpu test_live_or_auto_hot_cortex_40x8kb_dma_and_ptx_p0_kick`

4. **`P0-4`: `64 MiB` 청크 즉시 물리 방출 (CUDA VMM + NVML 검증 게이트)**
   - 대상: `crates/daehan-cortex-gpu/src/cuda_driver_ffi.rs:116-353`, `1308-1320`, `crates/daehan-cortex-gpu/src/port.rs:2361-2499`, `crates/daehan-cortex-gpu/src/hot_kernels/runtime.rs:2432-2486`
   - 방향:
     - `CudaDriverVtable`에 `cuMemAddressReserve`, `cuMemCreate`, `cuMemMap`, `cuMemSetAccess`, `cuMemUnmap`, `cuMemRelease`, `cuMemAddressFree`, `cuMemGetAllocationGranularity` 추가 (`64 MiB` 청크 전용 VMM 풀).
     - `OptionalNvml`에 `nvmlDeviceGetMemoryInfo_v2` 추가 및 `HotCortexPort::query_nvml_memory_info(&self)` 노출 (`01` 스펙 §4.3 Step 3 검증 게이트).
     - `runtime.rs:2479`에서 `Err(e) =>`를 OOM(`CUDA_ERROR_OUT_OF_MEMORY`)일 때만 `break`하고 타 오류는 즉시 전파.
     - `runtime.rs:2447-2453`에서 `free_device_buffer` 성공 확인 후 메타데이터 pop/truncate 수행(누수 방지).
   - 검증: `cargo test -p daehan-cortex-gpu` + 실기 `RTX 4070 SUPER`에서 `resize_vq_expert_cache_chunks` 축소 직후 `nvmlDeviceGetMemoryInfo_v2` `free` 증가 실측(`< 250 ms`).

5. **`P0-5`: `reset_state` & `truncate_to_pos` 고속 디바이스 초기화**
   - 대상: `crates/daehan-cortex-gpu/src/cuda_driver_ffi.rs:116-244`, `crates/daehan-cortex-gpu/src/hot_kernels/runtime.rs:3138-3164`, `8559-8616`
   - 방향: `cuMemsetD8Async` 심볼 추가 또는 `ZERO_F32_PTX` 1회 런치로 `64 KiB` 동기 CPU→GPU 복사 루프 전면 교체.
   - 검증: `cargo test -p daehan-cortex-gpu`

### P1 — `sm_89` 극한 성능 최적화 (`08` 스펙 정합)

1. **`P1-1`: `CUDA Graph` + 3-Stream 우선순위 + `24 MiB` L2 Persisting**
   - 대상: `crates/daehan-cortex-gpu/src/cuda_driver_ffi.rs:116-244`, `513-534`, `crates/daehan-cortex-gpu/src/hot_kernels/runtime.rs:3391-4058`
   - 방향:
     - `cuCtxCreate` 플래그를 `0x00` 또는 설정 가능(`CU_CTX_SCHED_SPIN` 하드코딩 제거).
     - `cuStreamCreateWithPriority`, `cuCtxGetStreamPriorityRange`, `cuStreamSetAttribute`(`CUaccessPolicyWindow`, `24 MiB` persisting), `cuStreamBeginCapture_v2`/`cuStreamEndCapture`/`cuGraphInstantiateWithFlags`/`cuGraphLaunch`/`cuGraphDestroy`/`cuGraphExecDestroy` 추가.
     - `d_step_ctrl` 고정 GPU 버퍼 기반 `G_pre[l, M]` (`M in {1,2,4}`) 캡처 및 `GQA`/`DeltaNet` 배치 루프(`runtime.rs:3644-3686`, `3883-3954`) 그래프화.
   - 검증: `E3` 실기에서 스텝당 직접 `cuLaunchKernel` 횟수 감소 및 Tier 0 비전 동시 `server_infer_ms p99 <= 12.0 ms`.

2. **`P1-2`: `upload`/`download` 이중 sync 제거 및 `stream_sync_calls` 정확화**
   - 대상: `crates/daehan-cortex-gpu/src/cuda_driver_ffi.rs:1032-1064`, `1259-1293`, `1579-1624`
   - 방향: `sync_token_pipeline`의 `stream_sync_calls`를 실제 호출 카운터로 반환하고, `upload`/`download` 내 불필요한 `stream_dtoh` 교차 동기화를 이벤트 기반으로 최소화.
   - 검증: `cargo test -p daehan-cortex-gpu`

3. **`P1-3`: KV 캐시 `Q8_0` 전환 및 `GQA` Split-KV (`<= 120 µs` CTA 상한)**
   - 대상: `crates/daehan-cortex-gpu/src/hot_kernels/runtime.rs:1197-1201`, `crates/daehan-cortex-gpu/src/hot_kernels/ptx_src.rs:1381-2035`
   - 방향: KV `f32`(4 B/elem) → `Q8_0`(34 B / 32 elems, -73% vs `f32` / -47% vs `f16`) 및 장문맥(`seq_len > 2048`)용 Split-KV 커널 추가.
   - 검증: `cargo test -p daehan-cortex-gpu` + FP32 참조 대비 코사인/오차 검증.

4. **`P1-4`: `I8_2D_*` 128-bit `ld.global.v4.u32` 벡터화 & `download_hc_streams_row_f32` Zero-Alloc**
   - 대상: `crates/daehan-cortex-gpu/src/hot_kernels/ptx_src.rs:4652-4665`, `5149-5160`, `crates/daehan-cortex-gpu/src/hot_kernels/runtime.rs:8184-8218`
   - 방향: `I8_2D_GATE_UP_SWIGLU_F32_PTX`와 `I8_2D_DOWN_Q24_40_ADD_PTX`에 16B 정렬 `ld.global.v4.u32` + `ld.global.nc.v4.u32` 경로 추가; `download_hc_streams_row_f32`를 호출자 제공 `&mut [u8]` 또는 `&mut self` + `host_byte_scratch`로 변경.
   - 검증: `cargo test -p daehan-cortex-gpu`

### P2 — 경량화 · 모듈화 · 유지보수성

1. **`P2-1`**: `runtime.rs`(8,619줄) → §4.1의 7개 서브모듈 분할 + 중복 로더/SwiGLU/2D 플러시/VQ 축출 헬퍼 통합.
2. **`P2-2`**: `ptx_src.rs:62-97` 런타임 문자열 치환·`assert!` 제거 및 `L_hd256_store:1729` 중복 정리, `VQ165` 코드북 상수/언패킹 공통화.
3. **`P2-3`**: `port.rs:647-2007` 계약 검증기 패밀리별 분할 및 8바이트 정렬(`byte_offset % 8 == 0`) 검증 보강.
4. **`P2-4`**: `cuda_driver_ffi.rs:827-858` `evaluate_power_transition`의 모의 `resident_vram_bytes` 축소를 실제 VMM 언매핑 또는 명시적 `sim_only` 분리로 정리.
