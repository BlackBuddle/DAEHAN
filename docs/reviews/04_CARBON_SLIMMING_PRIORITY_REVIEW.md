# 04. 경량화 · 모듈화 · `ponytail-review` 관점 과잉 설계(YAGNI) 절삭 및 최단 실행 우선순위 검토서

- **검토 역할**: Carbon 교차 리뷰어 2 (경량화 · 모듈화 · `ponytail-review` 과잉 설계 및 실행 우선순위 판정)
- **모델 / 노력 수준**: `Gemini Carbon (High)` / 높음
- **검토 일자**: 2026-12-30
- **검토 대상**: `PLAN.md`, `ROADMAP.md`, `docs/결정_기록.md`, `docs/함정_기록.md`, `docs/specs/01~11` (`5,356`줄), `docs/audits/00~04` (`1,191`줄), 실코드 교차 대조(`Cargo.toml`, `scripts/t0_boundary_check.py`, `crates/*/Cargo.toml`, `crates/daehanctl/src/*`)
- **수정 범위**: 본 리뷰 문서 단독 생성 (소스 코드 및 타 문서 무수정)

---

## 0. 결론 (Executive Summary)

1. **핵심 판정 — `조건부 진행 (YAGNI 8대 과잉 설계 절삭 및 4대 스펙 충돌 즉시 단일화 후 착수)`**:
   - 현재 `BlackBuddle/DAEHAN` 실코드(`125,602`줄)에는 **PTX나 아키텍처를 갈아엎지 않고도 수십~수백 줄 패치만으로 성능이 `1.8x ~ 250x` 뛰고 크래시·보안 구멍·데이터 손상이 즉시 사라지는 치명적 결함 10건(§2 Top 10)**이 실재한다.
   - 반면 병렬 작성된 `docs/specs/01~11`(`5,356`줄)에는 **"순수 성능·안정성·경량화" 목표와 정면충돌하는 8대 과잉 설계(§3 YAGNI)**와 **4대 스펙 간 자가당착(포트 `8081` vs `18080`, 토큰 `sbt_` vs `sbk_`, VRAM Tier 번호 역전, 하트비트 코어 `0,2` vs `16,17`)**이 섞여 있다.
   - 특히 `SPEC-07`의 **9-Crate 분해·리네이밍(`daehan-* → saebyeok-*` + `xtask`)**, `SPEC-02`의 **6계층 자체 컨테이너 런타임(`CLONE_NEWUSER` + `pivot_root` + `seccomp-bpf`) 및 `PaddleOCR`/`SQLite` 내장**, `SPEC-01/02/09`의 **존재하지 않는 외부 크레이트(`tokio`, `serde_json`, `jsonc-parser`, `toml_edit`, `subtle`) 전제 설계**, `SPEC-08`의 **`mma.sync` 수작업 PTX 전면 재작성 선행**을 그대로 강행하면 **기존 테스트와 `T0` 게이트가 첫날부터 붕괴하고 추정 `~11,500`줄 이상의 불필요한 신규 코드 부채**가 발생한다.
2. **경량화 절삭 효과 (`Ponytail Lean Estimate`)**:
   - 기존 코드 삭제·피처 격리: `theme/`·`branding/` 에셋 `77`개 파일 영구 삭제 + `desktop-motor` 기본 `OFF` 격리로 헤드리스 기본 빌드에서 **`~3,100`줄(`motor.rs`, `solace_bridge.rs` 등) 컴파일 제외** + 기존 코어 중복 코드(`runtime.rs`, `cold_pool.rs`, `universal_import.rs`) 통합 시 추가 **`-1,200`줄** 감축 가능.
   - 스펙 대비 미작성 절감(Best code is code never written): §3의 YAGNI 8개 항목을 쳐내면 구현해야 할 신규 코드가 **`~16,000`줄 → `~4,300`줄(`-73%`)**로 줄어들며, 외부 크레이트 `0`개·`unsafe` 5파일 동결 불변식을 단 1건의 예외 없이 지킬 수 있다.
3. **최단 크리티컬 패스 (`M0 → M1 → M2 → M3`)**:
   - **7-Crate 골격 동결(`SPEC-10` 채택)** 위에서 **M0(상수 정본화·블로트 제거·`chrony`) → M1(3트랙 병렬: `Avx2Vnni`+P코어 핀닝 / GPU FFI·핫루프 `O(N²)`·스레드 스폰 제거 / `FP8` 스트리밍 임포트) → M2(인플레이스 `0-Byte Pre-Auth` 게이트웨이·NVML 검증 VRAM Lease·`/ui`·`opencode2` 직결) → M3(E코어 독립 `Apache-2.0` 어댑터 3종 & 300초 무ESTOP 검증)** 순서로 직행하는 것이 유일한 최단 경로다(§4).

---

## 1. 근거 · 가정 · 한계

### 1.1 직접 확인 근거 (`E1` 문서 · 실코드 교차 대조)
- **마스터 문서**: `PLAN.md`(`1-81`줄), `ROADMAP.md`(`1-20`줄), `docs/결정_기록.md`(`1-9`줄), `docs/함정_기록.md`(`1-15`줄).
- **설계 스펙 전수**: `docs/specs/01_WEB_UI_AND_VRAM_LEASE.md`(`799`줄), `02_AGENT_CLI_MCP_ACP.md`(`1,192`줄), `03_REMOTE_SECURITY_GATEWAY.md`(`594`줄), `04_M0_EXECUTION_RUNBOOK.md`(`81`줄), `05_NOVA_ROS2_AND_E3_ORACLE.md`(`48`줄), `06_ORCA_ACP_AND_SECURITY_AUDIT.md`(`41`줄), `07_LAYERED_ARCHITECTURE_AND_XTASK.md`(`1,413`줄), `08_EXTREME_PERFORMANCE_OPTIMIZATION.md`(`542`줄), `09_TEST_MATRIX_AND_REDTEAM_PLAN.md`(`454`줄), `10_DAEHAN_CORE_REFACTOR_MATRIX.md`(`42`줄), `11_FP8_AND_SHARD_STREAMING_IMPORTER.md`(`39`줄).
- **실코드 및 줄단위 감사서 전수**: `docs/audits/00_BASELINE_E3_BEFORE.json`(`90`줄), `01_SLAB_SIMD_AUDIT.md`(`256`줄), `02_GPU_CORTEX_AUDIT.md`(`253`줄), `03_DAEMON_CORE_AUDIT.md`(`301`줄), `04_GATE_CTL_AUDIT.md`(`291`줄), 루트 `Cargo.toml`(`20`줄), `crates/*/Cargo.toml`, `scripts/t0_boundary_check.py`(`257`줄), `crates/daehanctl/src/{main.rs,e3_verify.rs,eval.rs,openai_server.rs}`의 `use daehand::*` 실제 결합 지점.

### 1.2 전제 가정 (Assumptions)
1. **단일 운영자 로컬 + 개인 Tailnet 부하 규모 (`ponytail-review` §1 Expected Load)**:
   - 본 시스템은 수천 명 멀티테넌트 SaaS가 아니라, **1인의 개발자/연구자가 단일 데스크톱(`i7-13700K` 8P+8E, `RTX 4070 SUPER 12,282 MiB`, `31 GiB RAM`, Ubuntu 24.04+)과 원격 노트북(Tailscale HTTPS), 로컬 로봇 스택(`NOVA` L3 비전 `15 Hz`, `10 Hz` 안전 하트비트, `omx` 디지털 트윈, `Auraji` 강화학습)**을 동시에 구동하는 환경이다.
   - 따라서 **멀티테넌트급 복잡도(4~5계층 RBAC 스코프, SSE 티켓 서버, 컨테이너 런타임 자작)**는 과잉이며, 대신 **단일 GPU/CPU 자원 격리, 물리 VRAM 즉시 반환, `0-Byte Pre-Auth` 원격 방어, 로봇 실시간 데드라인(`10 Hz` 무ESTOP, 비전 `<= 80 ms`)**이 절대적 생명선이다.
2. **불변 제약 유지**: 외부 `crates.io` 의존성 `0`개(Layer 0~3 코어), `#![forbid(unsafe_code)]`(격리 5파일 외), 클라우드 API 자동 폴백 영구 금지, `/cmd_vel*` 발행 영구 금지는 타협 불가 불변식으로 유지한다.

### 1.3 검토 한계 (Limitations)
1. 본 검토는 읽기 전용 정적 아키텍처·코드 교차 리뷰이므로 `cargo test` 재실행이나 패치 후 실기 GPU/NVML 벤치마크(`E3`) 측정은 수행하지 않았다(`미실행`).
2. `docs/audits/02_GPU_CORTEX_AUDIT.md:36`에 명시된 바와 같이 `daehan-cortex-gpu`의 `composable_kernels.rs`, `sim.rs`, `vision_kernels.rs` 세부 본문은 줄단위 감사서 범위 밖이므로, M1 패치 시 호출부 시그니처 호환 확인이 필요하다.
3. Layer 4 `adapters/`(`saebyeok-edge`, `saebyeok-ai-gate`, `saebyeok-ros2-reader`)는 아직 저장소에 생성되기 전(M3 예정)이므로 호스트 실측 수치(`SPEC-05`, `함정_기록.md`)와 인터페이스 계약을 기준으로 판정했다.

---

## 2. 즉각 성능 · 안정성 효과가 가장 큰 Top 10 패치 (ROI 순위)

> **선정 기준 (`ponytail-review` 중요도 순: 정확성·안전 → 실부하 생존 → 속도 → 간결함)**:
> 대규모 리팩토링이나 PTX 전면 재작성 없이 **가장 적은 줄 수로 지금 당장 10~250배 성능 도약 또는 치명적 장애(크래시·데이터 오염·보안 침해·로봇 ESTOP·OOM)를 즉시 제거하는 패치 Top 10**이다.

| 순위 | 패치 항목 | 정확한 파일 : 줄번호 근거 | 현재 문제 (그대로 둘 때 발생하는 실제 사고) | 최소 수정 해법 (Smallest Complete Fix) | 정량 기대 효과 |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | **`i7-13700K` `ScalarFallback` 추락 복구 및 `Avx2Vnni` 디스패치 직결** | `crates/daehan-slab/src/simd_avx512.rs:525-589, 909-988, 995-1047`<br>`simd_avx2.rs:738-928, 1012-1037`<br>(`01_SLAB_SIMD_AUDIT.md:45-47`) | `i7-13700K`(`avx512 == false`, `avx_vnni == true`)에서 `gemv_i8_rows_f32_fast`와 `gemm_i8_multi_token`에 `AVX2` 분기가 아예 없어 **바이트 단위 스칼라 루프로 추락**하고, 멀티토큰(`M=2..4`) `VQ165`가 `None`을 반환해 투기 검증 이득이 증발함. | `SimdLutBackend::Avx2Vnni`(`_mm256_dpbusd_avx_epi32` + Shift-MSB `vpblendvb` + 4-Row / `2R×4T` 타일링) 추가 후 `simd_avx512.rs:525,909,995` `else if` 체인에 직결. 미정렬 안전한 `AVX2`의 `ptr_addr % 32 == 0` 거부 제거. | **`I8` `~16 → 4,070+ GOPS` (`>250x`)**, `VQ165` 명령어 **`-49.2%`** (`M=4` `1,608 GOPS`), `max_i32_diff == 0` |
| **2** | **물리 P코어(`8,10,0,2,4,6,12,14`) 1:1 핀닝 + `nice +5` 제거 + `13700K` 계수 보정** | `crates/daehan-slab/src/aligned_arena.rs:2719-2777`<br>`cold_pool.rs:1446-1465`<br>`slab_store.rs:945-961`<br>`daehan-contract/src/types.rs:24-40`<br>`daehan-core/src/general_90tps.rs:1270-1317` | 논리 `cpu1..7` 순차 배정으로 물리 P코어 4개에서 SMT 형제끼리 L1d/L2/포트를 경합하고 **5.4 GHz 부스트 코어(`8,10`) 포함 물리 P코어 4개가 유휴** 방치됨 + `nice +5` 자해 강등 + `taskset` 시 워커 4개 반감 + 구형 `11700K/DDR4/16MB L3` 하드코딩. | `/sys/devices/cpu_core/cpus` + `thread_siblings_list` 파싱으로 물리 P-Primary 8코어 1:1 핀닝, 추론 워커 `nice 0` 복원, `default_physical_p_core_worker_count(8)` 고정, L3 예산 `0.35 → 0.60`(`18 MiB`), `saebyeok_13700k_4070s()` 프로파일 주입. | 유효 물리 P코어 **`3.5개(SMT 충돌) → 8개(독점)`**, L3 캐시 **`+7.5 MiB`**, 투기 폭 `M` 오판 제거 |
| **3** | **추론 핫루프 `O(N²)` 재디코딩 · 매 토큰 스레드 스폰 · GPU 80회 왕복 · 100% 스핀 제거** | `crates/daehand/src/inference.rs:2743, 3415, 3737, 3763-3798`<br>`composable_engine.rs:125, 1461-1986, 2262-2299`<br>`daehan-cortex-gpu/src/cuda_driver_ffi.rs:513`<br>`runtime.rs:3138-3164, 8559-8616` | 매 토큰마다 `thread::scope`로 PLE OS 스레드를 생성/파기하고, 전체 `gen_ids`를 `O(N²)` 재디코딩하며, `HC4`가 토큰당 80회 GPU↔CPU 동기 복사 + 수백 회 `vec!` 할당을 일으킴. `CU_CTX_SCHED_SPIN`(`0x01`)이 CPU 100% 스핀 점유, `reset_state`가 `64 KiB`씩 수천 회 동기 업로드. | ① 상주 PLE 워커 1개 재사용, ② 증분 슬라이딩 디코더(`O(1)`), ③ `V3TurnScratch` 재사용 + `HC4` GPU 상주화 + `.unwrap()` 2건 제거, ④ `cuCtxCreate` 플래그 `0x00`(AUTO) 전환, ⑤ `ZERO_F32_PTX`/`cuMemsetD8Async` 1회 리셋. | 장문 생성 후반 **TPS 급락(`O(N²)`) 완전 소멸**, 상태 리셋 **`수백 ms → <0.2 ms`**, 핫루프 `0 B` 할당 |
| **4** | **`127.0.0.1:18080` 포트 통일 + `0-Byte Pre-Auth` 수문장 + 무인증 `/shutdown`·클라우드·Fail-Open 차단** | `crates/daehanctl/src/openai_server.rs:48-67, 429-447, 618-716, 785-808, 837-905, 1091`<br>`solace_bridge.rs:483-501, 537-555`<br>`mcp_server.rs:17-18, 171-180, 228-279`<br>`daehan-gate/src/crypto.rs:256-277` | `:8080`이 `omx-digital-twin`과 충돌, 인증 전 `8 MiB` 본문 선적재 DoS, 무인증 원격 `/v1/shutdown` 및 임의 경로 `/v1/models/load`, `mcp_server` `chunk_len` 정수 오버플로 패닉, 시계+PID 예측 가능 Nonce, 게이트 오류 시 `200 OK` Fail-Open. | `127.0.0.1:18080` 고정(`0.0.0.0`·`:8080` 거부), 헤더(`<=16 KiB`, `5 s` 마감) 직후 `TE(411)→Host(421)→Origin(403)→SHA-256 상수시간 Bearer(401/403/429)→CL캡(413)` 통과 전 바디 `0 B` 읽기, `/shutdown`·`ExternalOpenAi` 삭제, `/models/load` SHA-256 핀 ID만 허용, `/dev/urandom` 강제, `mcp` `256 KiB` 캡 + `checked_add`. | 무인증 종료·임의 파일 로드·스머글링·패닉·클라우드 유출·포트 충돌 **즉시 `0`건** |
| **5** | **GPU FFI Silent Data Corruption(비동기 링·교차 스트림 레이스) & 커널 계약 오버플로 차단** | `crates/daehan-cortex-gpu/src/cuda_driver_ffi.rs:769, 910-980, 995, 1077-1230, 1308-1319`<br>`port.rs:1827-1960`<br>`daehan-slab/src/aligned_arena.rs:1023-1029, 1156, 1211` | `128`-슬롯 Pinned HtoD 링이 `CUevent` 완료 확인 없이 덮어써 조용한 수치 오염 유발; `stream`↔`stream_dtoh` 이벤트 미동기화 레이스; `port.rs` 7개 커널 raw `*` 오버플로; `device_buffers` 영구 누수(`O(N)` 탐색); `io_uring` `*const u8` DMA provenance UB 및 `seen_mask: u64` 한계. | ① 128 링 슬롯별 `CUevent` 기록/대기 및 `stream`↔`stream_dtoh` `cuStreamWaitEvent` 삽입, ② `port.rs` 7개 커널 전수 `checked_mul`, ③ `device_buffers` 세대 번호 프리리스트(`O(1)`) 및 `Drop` TLS 조건부 리셋, ④ `io_uring` `*mut u8` & `seen_mask: [u64; 2]`. | 장시간 추론 시 **Silent Data Corruption · 버퍼 누수 · FFI UB `0`건** |
| **6** | **실질 `< 50 ms` `StreamCancel`(`SLOT_OFF_CANCEL_EPOCH`) + 데몬 `5 s` 블로킹·비원자 스왑·PLE 스파이크 제거** | `crates/daehand/src/daemon.rs:1285-1307, 1454-1495, 1632-1645, 2125-2180, 2267-2280`<br>`ipc_ring.rs:609-615, 1495-1565`<br>`backend.rs:480-483`<br>`daehan-slab/src/ple_store.rs:256-282`<br>`slab_store.rs:734-750` | `StreamCancel`이 아무것도 안 하고 `"cancelled":true`를 반환하는 가짜 No-Op; 느린 스트림 1개가 데몬 전체를 `5 s` 정지; `HotSwapModel`이 구 모델을 먼저 파괴해 실패 시 `Unloaded` 추락; `ple_store` decay가 `2,700만` 슬롯을 선형 순회해 수백 ms 정지. | ① `IpcSlotHeader` offset `32`에 `cancel_epoch: AtomicU64` 신설 + Prefill(256토큰)/Decode 매 스텝 즉시 중단, ② 회수/제어 루프 스레드 분리 + `HotSwapModel` 선검증/복구 + Watchdog 최대 시간 상한, ③ `ple_store` 세대 카운터(lazy decay) 전환, ④ `acquire_reader` `active_idx` 재확인 루프. | 단절 후 **`< 50 ms` GPU 즉시 해제**, 스왑 실패 무중단, **`p999` 수백 ms 테일 스파이크 소멸** |
| **7** | **`F8_E4M3` 역양자화 + 공유 `.weight_scale` + `ShardReaderCache`(`<=2` FD) + `StageAndClean` + `Mixtral` 스트리밍** | `crates/daehan-core/src/safetensors.rs:21-76, 405-458`<br>`daehan-slab/src/checkpoint_stream.rs:289-480`<br>`universal_import.rs:887-1325, 1780-1934`<br>(`11_FP8_AND_SHARD_STREAMING_IMPORTER.md:8-33`) | `F8_E4M3` 및 `model-00001` 공유 `.ngram_embedding.weight_scale`(`BF16`) 미지원으로 `Qwen4-35B-A3B-FP8` 임포트 불가; 서브레인지마다 `File::open` **30,720+회 반복**; 일괄 보관 시 `100 GB` `/` 파티션 `ENOSPC`; `Mixtral` 전 레이어 RAM 적재 `OOM`. | `F8_E4M3` 256-LUT(`0x7F/0xFF`만 NaN Fail-Closed) + 다형 스케일 캐시(`<=8.1 MiB`) + `ShardReaderCache`(`<=2` FD, 완료 샤드 `POSIX_FADV_DONTNEED`) + `StageAndClean` 완료 샤드 즉시 `unlink` + `Mixtral` `StreamingSuperSlabWriter` 통합. | `100 GB` 디스크에서 `35B-FP8` **피크 디스크 `48.2 GB`, 피크 RSS `< 1 GiB`**, FD 오픈 **`3만 회 → 33회`** |
| **8** | **NVML 실측 검증형 물리 VRAM Lease/Evict + 2초 `DeadHolderReaper`** | `crates/daehan-cortex-gpu/src/cuda_driver_ffi.rs:285-353, 1308-1320`<br>`hot_kernels/runtime.rs:2432-2486`<br>`daehan-contract/src/ipc.rs:588-631`<br>`daehand/src/daemon.rs:1989` | 유저 공간 슬롯만 비우면 드라이버가 물리 VRAM을 안 놓아 외부 `Auraji` RL(`PyTorch`)·`Gazebo`가 즉시 `CUDA OOM` 발생. 또한 `runtime.rs:2479`가 `Err(_) => break`로 비-OOM 오류를 삼키고 `free` 전에 `pop()`하여 실패 시 청크가 영구 누수됨. | `64 MiB` 청크 물리 해제(`CUDA VMM` `cuMemUnmap`/`cuMemRelease` 또는 `cuMemFree_v2`) 후 **`nvmlDeviceGetMemoryInfo_v2` 실측 `free` 증가 확인 시에만 `200 OK`**, `free` 성공 후 `pop()` 순서 교정, `(pid, starttime_ticks)` 2초 주기 고아 Lease 자동 회수(`IpcControlOp 11..13`). | 단일 `12 GB` 카드에서 LLM ↔ RL/시뮬레이터 전환 **`< 250 ms`**, 외부 크래시 **2초 내 복구**, `OOM 0건` |
| **9** | **호스트 무스왑(`MemorySwapMax=0`) + `chrony < 10 ms` + E코어(`16,17`) 순수 CPU `10 Hz` 하트비트 분리** | `docs/함정_기록.md:7` (오프셋 `-33.918 ms`)<br>`docs/specs/08_*.md:45, 258, 444` (활성 스왑 `773 MiB`)<br>`docs/specs/05_*.md:17, 37-39` (`300 ms` lock / `450 ms` ESTOP) | 현재 호스트 시계가 `-33.9 ms` 틀어져 `-50 ms` 영구 ESTOP 직전이며, 호스트 스왑 `773 MiB` 활성 상태에서 GPU/메모리 스파이크가 나면 Major Fault로 하트비트가 멈춰 로봇이 영구 ESTOP 래치에 걸림. | ① M0 즉시 `chrony` 전환 + `ExecStartPre` `< 10 ms` 게이트, ② 전 데몬 `MemorySwapMax=0`, ③ `saebyeok-ai-gate`를 `libcuda` 미로드 순수 CPU 프로세스로 분리하고 **E코어(`CPUAffinity=16 17`, `FIFO 50`, `mlockall`)에 격리**. | LLM OOM · 핫스왑 · GPU 100% 풀부하 중 하트비트 지터 **`< 5 ms`**, **영구 ESTOP `0`건** |
| **10** | **`theme/`·`branding/` 영구 삭제 + `desktop-motor` 기본 `OFF` 분리 + 기동 이중 전수 CRC 제거** | `theme/`(64), `branding/`(11)<br>`crates/daehan-gate/src/motor.rs:49, 627-737`<br>`daehanctl/src/solace_bridge.rs:1-1378`<br>`daehan-slab/src/slab_store.rs:523-532, 752-770`<br>`sleep_bank.rs:791-815` | 헤드리스 서버/추론에 불필요한 스킨 77개와 Wayland/evdev/Solace 코드 `~3,100`줄이 상시 컴파일·노출됨. 또한 기동 시 수십 GB 슬랩 전체를 2번 연속 CRC32C 계산한 직후 `reclaim_cold_pages()`로 페이지를 버려 기동·스왑 시간이 2배 낭비됨. | `theme/`·`branding/` 삭제; `motor.rs`에서 WAL 롤백 4개 타입(`110`줄)만 `rollback.rs`로 분리 후 모터·Solace 전량을 `#[cfg(feature = "desktop-motor")]`(기본 `OFF`)로 격리; `hot_swap` 중복 `deserialize` 제거 및 빠른 헤더/푸터 검증 경로 분리. | 기본 빌드 **`-3,100`줄 공격면 제외**, 에셋 `77`개 제거, 기동·핫스왑 시간 **`50%+` 단축** |

---

## 3. `ponytail-review` 관점 과잉 설계(YAGNI) · 스펙 자가당착 판정표 (반드시 쳐내야 할 항목)

> **판정 원칙 (`ponytail`)**: *"The best code is the code never written. Keep the structure the codebase already has: its layers, interfaces and conventions. Deletion beats addition."*

### 3.1 즉시 절삭(Delete) 또는 동결(Freeze)해야 할 8대 과잉 설계

#### 1. [MUST CUT] 7-Crate → 9-Crate 대규모 분해·리네이밍(`saebyeok-*`) 및 `xtask` 이중 구현
- **스펙 위치**: `docs/specs/07_LAYERED_ARCHITECTURE_AND_XTASK.md:10-15, 108-193, 211-235, 1138-1228` vs `docs/specs/10_DAEHAN_CORE_REFACTOR_MATRIX.md:24` (*"7-Crate 수정 매트릭스 (신규 크레이트 0개)"*).
- **무엇인가**: 기존 `daehan-contract/core/gate`를 `saebyeok-*`로 개명하고 패키지 별칭(`daehan-contract = { package = "saebyeok-contract" }`)을 쓰며, `daehanctl`에서 `daehand` 의존을 완전히 끊고 `saebyeok-gateway`와 `crates/xtask`를 신규 크레이트로 쪼개는 설계.
- **실코드 대조 시 깨지는 지점 (`Concrete Failure Case`)**:
  1. `crates/daehanctl/src/main.rs:48-58`, `e3_verify.rs:33-38`, `eval.rs:10-13`, `openai_server.rs:28-33`, `tests/cli_e2.rs:443-457`을 직접 확인한 결과, `daehanctl`은 단순 IPC 클라이언트가 아니라 `HeterogeneousInferenceEngine`, `execute_full_brain_token_step`, `run_soak_test`, `run_resident_daemon`, `SharedIpcRing` 등 **30개 이상의 `daehand` 심볼을 직접 호출**하고 있다. 의존성을 끊으려면 수만 줄의 데몬·검증·테스트 코드를 대수술해야 하며 추론 성능 이득은 **`0.0%`**다.
  2. `scripts/t0_boundary_check.py:32-64, 103-111`은 기존 7-Crate 이름과 단순 `dep =` 파서를 강제하므로 패키지 리네임 순간 `T0` 게이트 자체가 깨진다.
  3. 이미 `scripts/t0_boundary_check.py`(`257`줄, `< 0.5 s`, 외부 의존성 `0`개)가 완벽히 동작 중인데, 외부 크레이트 `0`개 제약 아래 `crates/xtask`에 자체 TOML/JSON/토큰 파서와 위상 정렬기를 Rust로 중복 작성하는 것은 순수 유지보수 부채다.
- **최소 해법**: **`SPEC-10:24`를 정본으로 채택하여 기존 7-Crate 이름과 DAG를 그대로 유지**하라. 사용자 명령어(`saebyeok`, `saebyeokd`)는 바이너리 출력명/심볼릭 링크로만 제공하고, `openai_server.rs`는 `daehanctl` 내부 서브모듈로 정리하되 IPC 클라이언트 모드로 띄우면(`libcuda.so.1`은 런타임 `dlopen`이므로 미호출 시 로드 `0`건) 프로세스 격리 효과가 100% 동일하다. `xtask`는 만들지 말고 `t0_boundary_check.py`에 `G03/G06/G07/G08/G09` 검사 `~80`줄만 추가하라. (**절감: 신규·이관 코드 `~3,500`줄 제거**)

#### 2. [MUST CUT] Zero-Dep 워크스페이스에서 컴파일 불가능한 "유령 외부 크레이트" 전제 설계
- **스펙 위치**: `01_WEB_UI_AND_VRAM_LEASE.md:220`(`tokio::sync::broadcast`), `02_AGENT_CLI_MCP_ACP.md:98`(`nix/rustix`), `297, 1081`(`serde_json`), `325`(`http_body_util::Limited`), `328`(`subtle::ConstantTimeEq`), `768`(`jsonc-parser` CST), `847`(`toml_edit`), `09_TEST_MATRIX_AND_REDTEAM_PLAN.md:204, 249, 275`(`#[serde(deny_unknown_fields)]`, `cargo-fuzz`, `proptest`, `jsonschema`).
- **문제**: 루트 `Cargo.toml`과 `T0-1`(`scripts/t0_boundary_check.py:43-64`)은 외부 크레이트를 단 1개도 허용하지 않는다. 구현 워커가 스펙 의사코드를 그대로 베끼면 즉시 컴파일이 실패하거나, 반대로 `jsonc-parser`/`toml_edit`을 순수 Rust로 자작하느라 수천 줄 파서 늪에 빠진다.
- **최소 해법**: 기존 코드베이스에 이미 구현된 표준 도구만 재사용하라 — JSON 파싱/이스케이프는 `daehan_core::{parse_json, json_escape_str}`, 상수시간 비교는 `daehan_gate::crypto::ct_eq_32`, SSE 브로드캐스트는 표준 `Mutex<Vec<mpsc::SyncSender<_>>>` 링, 설정 병합(`opencode.json`, `models.json`)은 표준 JSON 트리 병합(`150`줄 이내, 주석 파일 감지 시 `.bak` 백업 후 안전 병합)으로 제한하라. (**절감: `~2,000`줄**)

#### 3. [MUST FIX] 4대 스펙 간 정면 충돌(자가당착) — 착수 전 단일 정본으로 즉시 통일
구현 워커들이 서로 다른 스펙 문서를 보고 코딩하면 첫 통합에서 100% 충돌하는 4곳이다:
1. **게이트웨이 포트 (`8081` vs `18080`)**: `PLAN.md:75`, `ROADMAP.md:10`, `SPEC-01:13`, `SPEC-02:27`, `SPEC-03:13`, `SPEC-04:39`는 `127.0.0.1:8081`인데, `PLAN.md:36`, `SPEC-04:79`, `SPEC-05:16`, `SPEC-07:95`는 `127.0.0.1:18080`이고 심지어 `SPEC-09:30, 73`은 `:8081`을 T0 위반으로 차단한다. → **`127.0.0.1:18080` 단일 상수로 통일(`8081` 전면 폐기)**.
2. **토큰 포맷 및 과잉 RBAC (`sbt_` vs `sbk_`, 2-Scope vs 4-Scope + Admin 추론 금지)**: `SPEC-03:137, 211`은 `sbk_inf_...` 81B 포맷에 **"Admin 토큰으로 추론 호출 시 `403` 거부"**라는 기괴한 상호배타 규칙을 넣었고, `SPEC-01:319`(`lease`), `SPEC-02:328`(`mcp:call`), `SPEC-07:690`(`Viewer/Infer/Mcp/Admin`), `SPEC-09:73`(`sbt_<id>.<secret>`)이 모두 다르다. → 단일 사용자 환경에서 4~5개 스코프와 Admin 추론 차단은 운영 실수만 유발하는 YAGNI다. **`sbt_<id>.<secret>` 포맷 + `Infer`(추론·MCP·조회) / `Admin`(`Infer` 전체 포함 + 모델 로드·Lease·토큰 폐기) 2단계 상위호환 계층**으로 통일하라.
3. **VRAM Tier 번호 역전**: `SPEC-05:31-34`·`SPEC-08:384`는 `Tier 0 = 비전(768 MiB), Tier 1 = LLM`인데, `SPEC-01:237`·`SPEC-07:565`는 `Tier 0 = OS(1,280 MiB), Tier 1 = 비전, Tier 3 = LLM, Tier 4 = KV`다. → 코드와 API에서 숫자 `Tier 0..4` 명칭을 폐기하고 의미 기반 열거형(`SystemMargin`, `VisionPinned`, `ExternalLease`, `LlmWeights`, `LlmKvCache`)만 사용하라.
4. **10Hz 하트비트 코어 배정 충돌 (`0, 2` vs `16, 17`)**: `SPEC-05:38`·`SPEC-07:169`는 `saebyeok-ai-gate`를 `CPUAffinity=0 2`에 배정했으나, `0, 2`는 `saebyeokd` P코어 스핀 워커(`0,2,4,6,8,10,12,14`) 코어다! → **`SPEC-08:258`대로 `CPUAffinity=16 17`(E코어 전용)으로 확정**하라.

#### 4. [MUST CUT] `saebyeokctl` 내 6계층 자체 컨테이너 런타임(`userns` + `pivot_root` + `seccomp-bpf` + `D-Bus cgroup`)
- **스펙 위치**: `docs/specs/02_AGENT_CLI_MCP_ACP.md:107, 161-200` (`linux_sandbox.rs`).
- **문제**: `#![forbid(unsafe_code)]` 및 외부 크레이트 `0`개인 `daehanctl` 안에서 `unshare(5종 네임스페이스)` + `pivot_root` + 바인드 마운트 10개 + 원시 `seccomp-bpf` 필터 + D-Bus `systemd1` 호출을 직접 구현하는 것은 `T0-2`(`unsafe` 5파일 격리) 위반이자 `bubblewrap`을 맨손 재발명하는 일이다. 더구나 Ubuntu 24.04 기본 설정(`apparmor_restrict_unprivileged_userns=1`)에서는 루트 AppArmor 프로필 배포 전까지 **100% `exit 77`로 작동 불능**(`SPEC-02:56`)이다.
- **최소 해법**: 파일 경계 격리는 이미 구현·검증된 `crates/daehan-gate/src/confinement.rs`(`Landlock` + `SandboxRoot`) 및 `SafeExecSpec`을 그대로 재사용하고, 네트워크/메모리 격리가 필요한 서브프로세스 실행은 OS 내장 `systemd-run --user --pipe -p MemoryMax=2G -p MemorySwapMax=0` 위임으로 해결하라. (**절감: `~1,200`줄 + `unsafe` 위반 `0`건**)

#### 5. [MUST CUT] 추론 엔진 본질과 무관한 MCP 만물상 도구 3종 (`PaddleOCR` CPU ONNX, `SQLite` 벡터 검색, SNS 500자 윤문기)
- **스펙 위치**: `docs/specs/02_AGENT_CLI_MCP_ACP.md:492-710` (`saebyeok_korean_polish`, `saebyeok_vision_ocr` `paddleocr_cpu`, `saebyeok_embed_query` `.sqlite`).
- **문제**: 외부 의존성 `0`개 Rust 워크스페이스에 `PaddleOCR-v4` ONNX 런타임과 `SQLite` 벡터 인덱스를 넣을 방법이 없으며(넣는 순간 C/C++ FFI 및 라이선스·빌드 폭발), SNS 500자 글자 수 세기(`threads_500`)는 로컬 추론 엔진 코어 책임이 아니다.
- **최소 해법**: `saebyeok mcp`는 이미 `crates/daehanctl/src/mcp_server.rs`에 있는 로컬 추론·코드 리뷰·런타임 상태 조회 본연의 얇은 브리지로 유지하라. 이미지 OCR은 VLM 모델에 `/v1/chat/completions` 이미지 입력을 넘기면 되고, 볼트 검색은 기존 `clew` 도구가 담당한다. (**절감: `~1,100`줄**)

#### 6. [MUST FREEZE → M4 이후] `saebyeok acp` 자체 에이전트 프로토콜 서버 & `local.saebyeok-orca` 별도 플러그인
- **스펙 위치**: `PLAN.md:45`, `docs/specs/02_AGENT_CLI_MCP_ACP.md:863-1037`, `06_ORCA_ACP_AND_SECURITY_AUDIT.md:21-24`.
- **문제**: `SPEC-06:11-20` 실증에서 이미 **`saebyeok connect opencode2`로 `~/.config/opencode/opencode.json`에 프로바이더 블록 30줄만 병합하면 Orca UI에서 로컬 모델 선택·Effort 조절·도구 호출·스트리밍이 100% 네이티브 동작**함이 증명되었다. 여기에 더해 `saebyeok acp`(자체 세션 JSONL, 역방향 `fs/read_text_file`, `session/request_permission` 승인 루프를 가진 풀 에이전트 하네스)와 별도 UI 플러그인(`local.saebyeok-orca`)까지 만드는 것은 완벽한 중복 투자다.
- **최소 해법**: M2는 `connect opencode2,pi` + 내장 `/ui` 웹 대시보드만으로 완결하고, `saebyeok acp`와 Orca 플러그인은 M0~M3 범위에서 완전 제외(동결)하라. (**절감: `~1,500`줄**)

#### 7. [SHOULD CUT] 프로토콜·운영상 불필요한 4대 장식 (Gemini `:generateContent`, HTTP `/mcp` 2차 서버, `sse-ticket` 발급기, 동적 `systemd-inhibit cat` 스폰 & 30초 `tailscale` 폴링)
- **스펙 위치**: `PLAN.md:38`, `SPEC-01:145, 217, 669`, `SPEC-02:314-330`, `SPEC-03:103-105, 175, 494-496`, `SPEC-09:270`.
- **문제 및 최소 해법**:
  1. **Gemini `:generateContent` 에뮬레이션 삭제**: OpenAI `/v1/chat/completions` + `/v1/responses` + Anthropic `/v1/messages`(이미 `openai_server.rs`·`agent_compat.rs`에 구현됨!) 3종이면 충분하다. `x-goog-api-key` 인증 예외와 Google 전용 JSON 변환기를 추가하지 말고 클라이언트(`OPIC` 등) 엔드포인트를 OpenAI `/v1`로 맞춰라.
  2. **Streamable HTTP `POST /mcp` 2차 서버 삭제**: 로컬 에이전트는 전부 `stdio` MCP를 쓰고 원격은 `ssh -- saebyeok mcp`(이미 `agent_connect.rs`에 존재)로 동작한다. 브라우저 CSRF 표적이 되는 HTTP `/mcp`를 열지 마라.
  3. **`POST /v1/runtime/sse-ticket` 1회용 티켓 저장소 삭제**: `/ui`의 `ui.js`에서 `EventSource` 대신 표준 `fetch('/ui/events', { headers: { Authorization } })` `ReadableStream` 리더(15줄)를 쓰면 URL 토큰 노출도 없고 서버 티켓 상태머신도 `0`줄이 된다.
  4. **동적 `ActiveJobInhibitGuard`(`cat` 자식 스폰) 및 30초 주기 `tailscale serve status` 서브프로세스 폴링 삭제**: 절전 방지는 `systemd` 유닛 `ExecStart=/usr/bin/systemd-inhibit ...` 1줄(`SPEC-03:485`)로 끝내고, Funnel 감지는 게이트웨이 기동 시 1회 + `saebyeok doctor` 실행 시에만 수행해 상시 런타임 서브프로세스 스폰 지터를 `0`으로 유지하라. (**합산 절감: `~900`줄**)

#### 8. [DEFER TO M4 RESEARCH] 수작업 `sm_89 mma.sync` Tensor Core PTX 작성 · 전 커널 `d_step_ctrl` 시그니처 교체 · `Q8_0` KV 캐시 동시 전환
- **스펙 위치**: `docs/specs/08_EXTREME_PERFORMANCE_OPTIMIZATION.md:295-380`, `02_GPU_CORTEX_AUDIT.md:27, 94-103`.
- **문제**: 외부 라이브러리 없이 순수 문자열 PTX(`ptx_src.rs` `5,574`줄)로 `mma.sync.aligned.m16n8k32` 워프 행렬 레이아웃을 새로 짜고, 동시에 24개 커널의 런치 인자를 `d_step_ctrl` 포인터로 바꾸며(`port.rs` `2,499`줄 + `runtime.rs` `8,619`줄 연쇄 수정), KV 포맷까지 `f32 → Q8_0`으로 한 번에 바꾸면 **수치 오차·레지스터 스필·그래프 캡처 데드락 디버깅에 수 주일이 증발**할 위험이 크다.
- **최소 해법**: M1에서는 §2의 **확실하고 안전한 실코드 병목 제거(`Avx2Vnni`, P코어 핀닝, `CU_CTX_SCHED_SPIN` 제거, `CUevent` 링 동기화, `reset_state` GPU 제로화, `I8_2D_*` `v4.u32` 벡터 로드, 핫루프 `O(N²)`/스레드 스폰/`HC4` 왕복 제거)**만 먼저 적용하고 실측하라. 그것만으로 성능과 안정성이 극적으로 개선된다. `CUDA Graph` / `Q8_0` KV / `mma.sync`는 M1 실측 후 여전히 병목으로 남는 항목만 M4에서 단일 실험 브랜치로 진행하라. (**M1~M3 위험 코드 회피: `~1,500+`줄 고위험 PTX/FFI 변이 보류**)

---

### 3.2 기존 실코드 내부에서 병합·정리할 모듈화 대상 (과잉 분해 금지 원칙)

> `ponytail-review` 규칙: *"Split by job, never by line count, and never into helpers that exist only to make a function shorter. Merge near-copies that must change together."*

1. **즉시 병합할 복붙 코드 (버그 온상 제거)**:
   - `daehan-slab`: 5개 파일에 복붙된 unchecked `align_up_u64`/`align_up_64`(`checkpoint_stream.rs:908`, `slab_store.rs:175`, `universal_import.rs:425`, `vision_stream.rs:175`, `cold_pool.rs:34`) → `pub(crate) const fn align_up_u64_checked` **단 1개로 통합** (`01_SLAB_SIMD_AUDIT.md:83`).
   - `daehan-slab`: 9곳에 복붙된 4-토큰 출력 슬라이스 `take().unwrap()` 블록(`cold_pool.rs:394-566`, `checkpoint_stream.rs:3632-3982`) → `collect_active_out_slices` **1개로 병합하며 프로덕션 `unwrap()` 38건 동시 소거** (`01_SLAB_SIMD_AUDIT.md:87`).
   - `daehan-cortex-gpu`: `runtime.rs` 내 3중 복붙된 핫 파일 로더/CRC 루프(`1795-2177`)와 5중 복붙된 단일 전문가 SwiGLU 런처(`5770-8176`) → 공통 헬퍼 2개로 병합해 **`~360`줄 즉시 삭제** (`02_GPU_CORTEX_AUDIT.md:166-171`).
2. **거대 파일 분할은 "이번 마일스톤에서 건드리는 책임 경계"만 최소 분리**:
   - `runtime.rs`(`8,619`줄)를 지금 당장 7개 파일로 쪼개거나 `universal_import.rs`(`3,688`줄) 전체를 해체하는 순수 미관 리팩토링은 **M1~M2에서 금지**한다(`git blame` 단절 및 머지 충돌 방지).
   - 오직 실제 기능 수정이 일어나는 **`daehan-gate/src/rollback.rs`(`motor.rs`에서 110줄 분리 — `desktop-motor` 격리 필수)**와 **`daehanctl/src/openai_server.rs`의 보안 게이트/런타임 API/UI 에셋 모듈 분리(M2 신규 코드 격리)**만 수행한다.

---

## 4. `M0 → M1 → M2 → M3` 최단 크리티컬 패스 실행 순서

```mermaid
flowchart LR
    M0["M0 (0.5~1일)<br/>상수 단일화(:18080)<br/>chrony + 블로트 삭제<br/>desktop-motor OFF<br/>E3 베이스라인"] --> M1A["M1-A (daehan-slab)<br/>Avx2Vnni + P코어 1:1<br/>io_uring UB/L3/PLE"]
    M0 --> M1B["M1-B (gpu + daehand)<br/>CUevent 링 + port checked<br/>SPIN/O(N^2)/스레드 제거"]
    M0 --> M1C["M1-C (core + importer)<br/>F8_E4M3 256-LUT<br/>2-FD 캐시 + StageAndClean"]
    M1A --> M2["M2 (2일)<br/>SLOT_OFF_CANCEL_EPOCH<br/>NVML 검증 VRAM Lease<br/>0-Byte Pre-Auth (:18080)<br/>/ui + opencode2 직결"]
    M1B --> M2
    M1C --> M2
    M2 --> M3["M3 (2일)<br/>E코어 10Hz ai-gate<br/>Domain 96 ros2-reader<br/>:8444 saebyeok-edge<br/>300s 무ESTOP 공존 오라클"]
```

### 4.1 단계별 실행 명세 · 파일 소유권 · 통과 게이트

#### **Phase M0 — 단일 정본 잠금 · 블로트 절삭 · 시계/베이스라인 확보 (직렬, 0.5~1일)**
1. **호스트 안전 선행 조건**:
   - `chrony` 설치 및 `|offset| + root_dispersion < 10.0 ms` 확인 (`함정_기록.md:7` `-33.918 ms` 즉시 해소).
2. **단일 정본 상수 고정 (`crates/daehan-contract`)**:
   - `DEFAULT_GATEWAY_BIND_ADDR = "127.0.0.1:18080"`, 금지 포트 `[8080, 8443, 7447, 18765]`, `HardwareProfile::saebyeok_13700k_4070s()`, 의미 기반 `VramRegionKind` 정의. (`docs/specs/01,02,03,04`의 `8081` 및 `SPEC-05`의 `CPUAffinity=0 2` 오기는 `PLAN.md` 정본 메모로 무효화).
3. **블로트 삭제 & `desktop-motor` 격리 (`daehan-gate`, `daehanctl`, `scripts/t0_boundary_check.py`)**:
   - `branding/`(11), `theme/`(64), 테마 스크립트 2개 삭제 (`experiments/tf_*/golden*.jsonl`, `locked_spec.md`, `probes/*.c` 절대 보존).
   - `crates/daehan-gate/src/motor.rs:49,627-737` 롤백 코어 4종을 `src/rollback.rs`로 이동 후 `daehan-gate`·`daehanctl`에 `desktop-motor`(기본 `OFF`) 적용(`Cargo.toml` `[dependencies]` 1줄 인라인 테이블 유지).
   - `scripts/t0_boundary_check.py`에 평문 `sbt_`/시크릿/이메일/금지 포트/`:8081`/`0.0.0.0` 정적 차단 추가(`xtask` 미생성).
4. **M0 통과 게이트**:
   - `python3 scripts/t0_boundary_check.py` 종료 코드 `0`
   - `cargo test --workspace --release` (기본 헤드리스) 및 `--features desktop-motor` 양방향 `0 fail`
   - `./target/release/daehanctl e3-verify` 실행 및 `00_BASELINE_E3_BEFORE.json` 기준선 대조 완료.

---

#### **Phase M1 — 코어 성능 대폭 증폭 · FFI 무결성 · FP8 스트리밍 임포트 (3개 워커 무충돌 병렬, 2~3일)**
> 세 트랙은 편집 파일 집합이 100% 분리되어 동시 작업 및 독립 검증이 가능하다.

- **M1-Track A (`daehan-slab` 런타임 커널 워커)** — *편집 소유: `aligned_arena.rs`, `simd_avx2.rs`, `simd_avx512.rs`, `cold_pool.rs`, `slab_store.rs`, `ple_store.rs`, `sleep_bank.rs`*
  1. `[Top #2]` 물리 P코어 `[8,10,0,2,4,6,12,14]` 1:1 핀닝 + `nice 0` + 8워커 기본값 + L3 예산 `18 MiB`(`0.60`).
  2. `[Top #5 일부]` `aligned_arena.rs:1023-1285` `io_uring` `*mut u8` provenance 수정 + `seen_mask: [u64; 2]` + `align_up_u64_checked` 통합.
  3. `[Top #1]` `SimdLutBackend::Avx2Vnni`(`I8`, `VQ165` 4-Row & `2R×4T`, `Ternary`) 구현 및 `simd_avx512.rs:525,909,995` 폴백 연결 + 빈 입력 백엔드 오보(`SAFE-12`) 수정.
  4. `[Top #6/#10 일부]` `ple_store.rs:256,747` 세대 기반 lazy decay + `4 KiB` 스택 복사 제거, `slab_store.rs:523,734,752` `acquire_reader` TOCTOU 재확인 루프 + 이중 CRC 제거, `collect_active_out_slices`로 `unwrap()` 일괄 제거.

- **M1-Track B (`daehan-cortex-gpu` + `daehand` 핫루프 워커)** — *편집 소유: `crates/daehan-cortex-gpu/src/*`, `crates/daehand/src/{inference.rs, composable_engine.rs}`, `crates/daehan-core/src/general_90tps.rs`*
  1. `[Top #5]` `port.rs:1827-1960` 7개 커널 `checked_mul`; `cuda_driver_ffi.rs` `Drop` TLS 조건부 리셋, `device_buffers` 세대 프리리스트(`O(1)`), 128-슬롯 Pinned 링 `CUevent` 완료 확인 및 `stream`↔`stream_dtoh` `cuStreamWaitEvent` 동기화.
  2. `[Top #3]` `cuda_driver_ffi.rs:513` `CU_CTX_SCHED_SPIN` 제거; `runtime.rs:3138,8559` `ZERO_F32_PTX`/`cuMemsetD8Async` 고속 리셋; `ptx_src.rs:4652,5149` `I8_2D_*` `ld.global.v4.u32` 벡터화; `runtime.rs:8214` Zero-Alloc 스크래치화.
  3. `[Top #3]` `inference.rs` & `composable_engine.rs`: 상주 PLE 워커(`thread::scope` 제거), 증분 디코딩(`O(N²)` 제거), `V3TurnScratch` 재사용 + `HC4` GPU 상주화 + `PrefixCache` 클론 제거 + `.unwrap()` 2건 제거; `general_90tps.rs` `StepCostModel` 실기 프로파일 연동.

- **M1-Track C (`FP8` & 샤드 스트리밍 임포터 워커)** — *편집 소유: `crates/daehan-core/src/safetensors.rs`, `crates/daehan-slab/src/{checkpoint_stream.rs, universal_import.rs, vision_stream.rs}`, `crates/daehanctl/src/e3_verify.rs`*
  1. `[Top #7]` `safetensors.rs` `F8_E4M3` 256-LUT(`0x78..=0x7E` 정규수, `0x7F/0xFF` NaN Fail-Closed) + `F32|BF16|F16` 블록/공유 스칼라 역양자화.
  2. `[Top #7]` `checkpoint_stream.rs` `ShardReaderCache`(`<= 2` FD) + `POSIX_FADV_DONTNEED` + `StageAndClean` 즉시 `unlink` + `.part` 실패 자동 정리.
  3. `[Top #7]` `universal_import.rs` `Mixtral` `StreamingSuperSlabWriter` 전환 + 비전 중복 파싱(`PERF-13`) 제거 + `e3_verify.rs` P코어 핀닝/VNNI 계측 필드 추가.

- **M1 통과 게이트**:
  - `cargo test --workspace --release` + `zero_alloc_hotloop` (`post_init_alloc_bytes == 0`)
  - `e3-verify`: `active_backend == "Avx2Vnni"`, `max_i32_diff == 0`, `ScalarFallback` `0`건, P코어 `{0,2,4,6,8,10,12,14}` 1:1 매핑 확인
  - `FP8` 256패턴 비트 동치 및 합성/실제 샤드 스트리밍 변환(`피크 디스크 < 50 GB`, `피크 RSS < 1.0 GiB`, 고아 `.part` `0`개) 통과.

---

#### **Phase M2 — `0-Byte Pre-Auth` 보안 게이트웨이 · 물리 VRAM Lease · `/ui` · Orca 직결 (2일)**
1. **데몬 제어 & 물리 VRAM Lease (`daehan-contract/src/ipc.rs`, `daehand/src/{ipc_ring.rs, daemon.rs, backend.rs}`, `daehan-cortex-gpu`)**:
   - `[Top #6]` `SLOT_OFF_CANCEL_EPOCH = 32` + Prefill/Decode `< 50 ms` 즉시 취소, 회수 스레드 분리, 원자적 `HotSwapModel`, `backend.rs` 루프백 강제 및 뮤텍스 점유 축소.
   - `[Top #8]` `nvmlDeviceGetMemoryInfo_v2` 로딩 + `64 MiB` 청크 물리 반환 검증 게이트(`runtime.rs:2447-2479` 누수/오류 삼킴 교정 포함) + `IpcControlOp 11..=13` `VramLeaseTable` + 2초 `(pid, starttime)` 고아 회수기.
2. **인플레이스 게이트웨이 & MCP 하드닝 (`daehan-gate`, `daehanctl/src/{openai_server.rs, mcp_server.rs, solace_bridge.rs}`)**:
   - `[Top #4]` `/dev/urandom` CSPRNG Nonce·토큰 발급(`sbt_` + `Infer`/`Admin` 2-Scope SHA-256 해시 저장, `--hmac-key-hex` 제거).
   - `[Top #4]` `openai_server.rs`: `127.0.0.1:18080` 단독 바인딩, `/shutdown`·클라우드 백엔드 삭제, `/v1/models/load` `models.toml` SHA-256 핀 화이트리스트화, **Pre-Body 수문장**(`0-Byte Pre-Auth`, 헤더 `5 s` 마감, 제어 8슬롯 예약 + 추론 큐 `1 active + 4 queued` `429 Retry-After`), `/healthz`(HMAC) vs `/readyz` 분리, SSE `15 s` keepalive + `250 ms` 단절 감시, `Token Pulse` 호환 밀리초 `usage` 직렬화(OpenAI/Responses/Anthropic). (`solace_bridge.rs` `desktop-motor` 경로도 Fail-Closed 교정).
   - `[Top #4]` `mcp_server.rs` (`stdio` 전용): `256 KiB` 파싱 전 `poisoned` 래치, `checked_add`, `8,800 B`/`16,384 B` UTF-8 안전 캡, `<data>` 경계 태그 + `256 B` 슬라이딩 스크러버.
3. **내장 `/ui` · `connect opencode2,pi` · `doctor` · `systemd` 격리 (`daehanctl`)**:
   - 무번들러 `include_bytes!` `/ui`(`<= 64 KiB`, `fetch` Bearer 스트림 사용), `connect opencode2,pi` 원자적 `0600` 무비밀 병합(평문 예시 시크릿 삭제), 1줄 `doctor` 핵심 프로브, `systemd` 유닛(`MemorySwapMax=0`, `IPAddressDeny=any`, `IPAddressAllow=127.0.0.1/32`, 게이트웨이 `CPUAffinity=16-23`).
4. **M2 통과 게이트**:
   - 미인증/오류 헤더 `10 MiB` 요청 시 `body_bytes_read == 0` 증명 + 핵심 레드팀 게이트 `100%` 통과
   - 클라이언트 소켓 `close()` 후 GPU 슬롯 `Free` 복귀 `< 50 ms`
   - `POST /v1/runtime/lease`(`7,168 MiB`) 호출 시 NVML `free` 증가 `< 250 ms` & 임대 PID `kill -9` 후 `<= 2.5 s` 자동 회수
   - `omx-digital-twin:8080` 무충돌 + Orca UI(`OpenCode 2`) 로컬 `새벽` 모델 대화 성공.

---

#### **Phase M3 — `NOVA` 독립 `Apache-2.0` 어댑터 3종 & 실차 무ESTOP 공존 실증 (2일)**
1. **`adapters/saebyeok-ai-gate` (`[Top #9]` 최우선 배치)**:
   - 코어 미링크·`libcuda` 미로드 순수 CPU 10Hz `/nova_real/ai_gate/heartbeat` 데몬, **`CPUAffinity=16 17`(E코어 고정)**, `FIFO 50`, `MemorySwapMax=0`, `mlockall`, `ExecStartPre` `chronyc < 10 ms` 강제.
2. **`adapters/saebyeok-ros2-reader`**:
   - `ROS_DOMAIN_ID=96`, `rmw_cyclonedds_cpp`, `LOCALHOST`, `CPUAffinity=20-23`, `/nova_real/*` 9개 토픽 구독 전용 `ReadOnlyNode`(`create_publisher` 진입 시 `os._exit(77)`), 단방향 `O_WRONLY` 감각 링(`daehand`는 `O_RDONLY` + `TaintedEnvelope`), `t0_boundary_check.py` AST `Ros2ReadOnlyAstAudit` 가동.
3. **`adapters/saebyeok-edge` (`:8444/v1/infer`)**:
   - `edge_protocol.py` 정본 와이어 스키마, TLS 1.3 + 상수시간 Bearer Pre-Body 인증, ONNX SHA-256 핀, TensorRT FP16(`768 MiB` 절대 보호, `MAX_INFLIGHT = 1` 초과 즉시 `503 Retry-After: 0`, `> 300 ms` 노후 프레임 `422` 거부, 금지 제어 키 15종 차단).
4. **M3 통과 게이트 (`300초` 복합 부하 & 카오스 오라클)**:
   - `omx:8080(Domain 32)` + `nova_gateway:8443(Domain 96)` + `saebyeok:18080/:8444(Domain 96)` 동시 가동 + LLM 연속 추론 + `1.5 GiB` VRAM 스파이크 + `saebyeokd` `SIGKILL` 주입 중:
     - `/v1/infer` 왕복 `p99 <= 80.0 ms` (`server_infer_ms p99 <= 12.0 ms`)
     - `/nova_real/ai_gate/heartbeat` 간격 `p99.9 <= 120.0 ms`, `max < 150.0 ms`, **`gate_lock == 0`, `estop == 0`**
     - `ros2 node info` 비허용 `Publishers == 0`, `adapters/` 단독 추출 클린룸 시험 통과, 전 프로세스 `VmSwap == 0 kB`.

---

## 5. 최종 판정 요약 (`ponytail-review` Verdict)

- **Verdict**: **Fix Spec Conflicts (`:18080`, `2-Scope sbt_`, `VramRegionKind`, `ai-gate E-core 16,17`) & Cut 8 YAGNI items first, then Ship `M0 → M1 → M2 → M3` on the frozen 7-Crate DAG.**
- **Lean**: 기존 코드/에셋 **`-3,100`줄 컴파일 격리(`desktop-motor` OFF) + `-1,200`줄 중복 병합 + 테마 `77`파일 삭제**, 스펙 과잉 설계 절삭으로 **미작성 신규 부채 `-11,700`줄(`~16,000 → ~4,300`줄) 사전 제거**.
- **Not checked**: 정적 리뷰 제약으로 `cargo test` 실실행, `RTX 4070 SUPER` `cuMemUnmap` 실기 지연, 메인보드 Wake-on-LAN 하드웨어 지원 여부는 실행하지 않았음(`미확인` — 각 마일스톤 E3 게이트에서 실측 확정).
