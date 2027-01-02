<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# HPE-BrainOS (DAEHAN) v4–v5 중장기 로드맵

> **기준일**: `2027-01-01` · **대상 버전**: `v4.0` 완결 → `v4.2` → `v4.5` → `v5.0` · **정본 계약**: [`docs/INVARIANTS.md`](INVARIANTS.md), [`docs/ARCHITECTURE.md`](ARCHITECTURE.md)

이 문서는 `HPE-BrainOS (DAEHAN)`의 차기 4단계(`v4.0`–`v5.0`) 기술 로드맵과 컨트리뷰터 참여 기준을 정리한다. 모든 마일스톤은 단일 `7-Crate` 4계층 신경계 엔진 위에 4개 병렬 트랙을 올리며 `OpenSpec → E2-Spine → E3` 검증 오라클을 통과한 항목만 본선에 승격한다.

---

## 1. 북극성 및 4트랙 병렬 방향성

단일 소비자용 `12 GiB` GPU 호스트에서 데스크톱 앱을 방해하지 않으면서 `100B~235B`급 대형 모형과 `50~200 Hz` 피지컬 AI 제어를 동시에 감당하는 AI-Native Linux 런타임이 북극성이다. 단일 엔진 코어를 쪼개지 않고 4개 트랙을 병렬로 추진한다.

| 트랙 | 역할 | 핵심 목표 | 주요 소유 계층 |
|---|---|---|---|
| **Track 1 · 이기종 추론 엔진** | 신경계 연산 코어 | `12 GiB` GPU에서 `100B~235B` 3계층 실행, `7B~35B` `TTFT < 100 ms` / `150~200+ tok/s`, `ARM64`·`Vulkan 1.3` 확장 | `daehan-contract`, `daehan-core`, `daehan-slab`, `daehan-cortex-gpu`, `daehand` |
| **Track 2 · `Solace` 자율 데스크톱·기억/수면** | 지각·조작·장기 기억 | `CDP/D-Bus/MCP → AT-SPI → 27L ViT` 하이브리드 다단계 루프, `VirtWayland` 격리, `DHSLEEP1` 야간 수면 증류 | `daehanctl/src/apps/solace`, `desktop/daehan_solace`, `daehan-gate` |
| **Track 3 · `Saebyeok` 피지컬 AI·VLA 로보틱스** | 체화된 제어·실시간 안전 | `Nav2/MoveIt2` 연동, `50~200 Hz` VLA 폐루프, 듀얼-브레인 `ACP v1`, 해마 블랙박스 리플레이 | `daehanctl/src/apps/saebyeok`, `adapters/saebyeok-*` (`Apache-2.0`) |
| **Track 4 · 배포형 Ubuntu AI-Native OS·벤치마크** | 커널·패키징·공정 평가 | Linux 6.12+ HWE `eBPF sched_ext`, `DMA-BUF→CUDA`, 멀티에이전트 5계층 Radix KV 허브, `.deb`/ISO, `DAEHAN-Bench` | `probes/`, `scripts/`, `theme/`, `experiments/`, `openspec/` |

---

## 2. 현재 위치 (`2027-01-01` 기준)

| 단계 | 상태 | 완료 및 진행 핵심 내역 |
|---|---|---|
| `v3.6` 기반선 | 본선 완료 | `32K` `RHT_INT8` KV(`-74.6%`), `0-Spill` `<= 128`-레지스터 PTX, GPU `xorshift64*` 샘플러, `PNG`/`BMP`/`DHSENS02` `27L ViT`, 3라우트 통합 게이트웨이, 5종 에이전트 커넥터 |
| `v3.7` `Solace` | 본선 완료 | 범용 `1-Token` 부분공간 `top_logprobs` IPC/엔진, `Solace` `L0/L1/L2` 고속 척수, `0-VRAM` CPU 양방향 음성(`PBFDAF` AEC), `DHSENS02` 무복사·비밀번호 ROI 마스킹, 하단 플로팅 미니바 |
| `v3.8` `Saebyeok` | 본선 완료 | 이중 보안 프로파일(`desktop`/`saebyeok`), `sbt_`/`dht_` RBAC, `Pre-Body` 방패, `daehanctl::apps::saebyeok` L4 격리, `Apache-2.0` 독립 어댑터(`adapters/saebyeok-{ai-gate,ros2-reader,edge}`) |
| `v4.0` Wave 0~3A | 본선 병합 완료 | 실시간 내분비 텔레메트리(`X01`), 배치 `1L MTP` KV 프리필(`X02`), `simd_q4/` 모듈 분할(`X03`), 범용 `NeuralGraphSpec`·동적 `(L,E)` 비트맵·무변환 `GGUF`/`safetensors` 탑재(`M02`, `M03`, `X04`, `X05`), 3상태 `borrow_vram`·페이지드 KV·5계층 Radix/`COLI_PARK`(`M01`, `M04`, `M12`, `M21`–`M24`, `X06`), Wave 3A 연산·SIMD 기초 병합 |
| `v4.1` Wave 7 | 본선 완료 (`E3`) | 단일 GPU Hot Spine (`Dense = 0-Routed MoE`), 무손실 Virtual-MoE 분할(`DHSLAB02`), IPC 라이브 GBNF 토큰 마스킹, GGUF `Q5_0`/`Q5_1`/`Q4_1`/`Q5_K`/`Q8_0` 네이티브 임포트 및 Llama/Mistral Interleaved RoPE 보정 |
| `v4.2` Wave 8 | 본선 완료 (`E3`) | 3계층 원인 분리·임계 감쇠 조율기(`64 B DHARB001` SHM + `eBPF sched_ext` 로더 + `GD-Size` 캐시), 유휴·여유 자원 통합 다이얼(`VRAM ↔ RAM ↔ NVMe SSD ↔ CPU/tok/s`, `12%–80%` 실시간 무재시작 조율), 착탈식 단일 `GuardHarness(Off\|Audit\|Enforce)`, 병렬 `N<=8` 워크스페이스·`/proc/net` 포트 제어기·`/v1/os/*` OS 버스, `Fovea + Efference-Copy` 타일 선택기·`DMA-BUF -> CUDA` 동적 FFI, 멀티클라이언트 공유 Radix KV 허브(64비트 헥스 키 투기 분기)·`O(log N)` 3계층 해마 인덱스·`l -> l+3` 원시 NVMe 3계층 프리페처 |

---

## 3. 불변 아키텍처 가드레일 (7대 원칙)

로드맵 전 구간에서 아래 7개 원칙은 예외 없이 유지한다.

1. **4계층 단방향 `7-Crate` DAG**: `daehan-contract` → `daehan-core` → `{daehan-slab, daehan-cortex-gpu, daehan-gate}` → `{daehand, daehanctl}` 방향으로만 의존한다. L1/L2 코어는 OS I/O, C/CUDA FFI, L4 앱 도메인 결합을 모두 금지한다.
2. **Rust 외부 크레이트 `0`개**: `Cargo.toml`과 모든 하위 크레이트는 표준 라이브러리만 사용한다. HTTP/TLS/이미지/정규식/비동기 런타임은 순수 Rust 또는 격리된 시스템 경계로 처리한다.
3. **`5/7` `#![forbid(unsafe_code)]` 및 이중 `unsafe` 격리**: `daehan-contract`, `daehan-core`, `daehan-gate`, `daehand`, `daehanctl` 5개 크레이트는 `unsafe`를 전면 금지한다. `unsafe`는 `daehan-slab`과 `daehan-cortex-gpu` 내 허용 목록 파일에만 둔다.
4. **`daehand` 네트워크 에어갭 (`0 std::net`)**: 상주 연산 데몬 `daehand`는 `AF_UNIX` 공유 메모리 링만 사용하며 `RestrictAddressFamilies=AF_UNIX`로 격리한다. 외부 네트워크 통신은 `daehanctl` 경계에서만 수행한다.
5. **`Q24.40` 고정소수점 무오차 합산**: GPU와 CPU 교차 계층의 MoE 가중 합산은 `i64` `Q24.40` 고정소수점으로 누적한다. 계층 배치(`0%`~`100%` VRAM 적중률)와 무관하게 `0-ULP` 동치성을 보장한다.
6. **`0 B` 스필 `<= 128`-레지스터 PTX**: 모든 상주 GPU PTX 커널은 `daehanctl self-verify`에서 `LOCAL_SIZE_BYTES == 0`과 `NUM_REGS <= 128`을 통과해야 한다. 레지스터 스필이나 비유한 VRAM 독점을 허용하지 않는다.
7. **라이선스 경계 분리**: 코어 런타임(`crates/`, `desktop/`, `docs/`, `scripts/`)은 `PolyForm-Noncommercial-1.0.0`을 유지하고 로보틱스·에지 어댑터(`adapters/saebyeok-*`)는 `crates/` 임포트 `0`건 조건으로 `Apache-2.0` 독립 경계를 지킨다.

---

## 4. 아키텍처 및 컨트리뷰터 참여 구조

```mermaid
flowchart TD
    subgraph CORE["PolyForm-Noncommercial-1.0.0 코어 (7-Crate 4계층 DAG)"]
        L1["Layer 1 Pure Core (daehan-contract, daehan-core)"]
        L2S["Layer 2 CPU Slab (daehan-slab, unsafe 격리)"]
        L2G["Layer 2 GPU Cortex (daehan-cortex-gpu, unsafe 격리)"]
        L2K["Layer 2 Spinal Gate (daehan-gate, forbid unsafe)"]
        L3["Layer 3 Air-Gapped Compute (daehand, 0 std::net)"]
        L4["Layer 4 Control and Apps (daehanctl, Solace, VLM, Saebyeok)"]
        L1 --> L2S
        L1 --> L2G
        L1 --> L2K
        L2S --> L3
        L2G --> L3
        L2K --> L3
        L3 --> L4
    end

    subgraph ADAPT["Apache-2.0 독립 어댑터 경계 (crates 임포트 0건)"]
        ROS["saebyeok-ros2-reader (Nav2, MoveIt2, 센서)"]
        GATE["saebyeok-ai-gate (ACP v1 브리지)"]
        EDGE["saebyeok-edge (Jetson, ARM64 에지)"]
    end

    subgraph TRACKS["4개 병렬 컨트리뷰터 트랙"]
        T1["Track 1 이기종 추론 엔진"]
        T2["Track 2 Solace 데스크톱과 기억 수면"]
        T3["Track 3 Saebyeok 피지컬 AI VLA"]
        T4["Track 4 Ubuntu OS와 DAEHAN-Bench"]
    end

    L4 -->|"AF_UNIX / HTTP / SHM 계약"| GATE
    ROS --> GATE
    EDGE --> GATE

    T1 --> L1
    T1 --> L2S
    T1 --> L2G
    T1 --> L3
    T2 --> L4
    T2 --> L2K
    T3 --> L4
    T3 --> ADAPT
    T4 --> L3
    T4 --> L4
```

---

## 5. 마일스톤 타임라인 (`v4.0` → `v5.0`)

```mermaid
flowchart LR
    V40["v4.0 완결 (Wave 3B, 4A, 4B 마감 및 레퍼런스 E3 인증)"]
    V42["v4.2 확장 (100B+ 3계층, Vulkan 1.3 lavapipe, Solace 다단계, 50Hz VLA)"]
    V45["v4.5 통합 (ARM64 Jetson, eBPF sched_ext, 멀티에이전트 KV 허브, 야간 수면)"]
    V50["v5.0 배포 (235B 3계층, 200Hz VLA, Live/Install ISO, DAEHAN-Bench 공개)"]

    V40 -->|"E2-Spine 및 sec-redteam 통과"| V42
    V42 -->|"교차 백엔드 및 커널 E3 통과"| V45
    V45 -->|"재현성 벤치 및 ISO 인수 통과"| V50
```

---

## 6. 4트랙 × 4단계 마일스톤 및 검증 오라클

모든 항목은 `OpenSpec` 계약 확정 → 비모킹 `E2-Spine` 폐루프 통과 → 레퍼런스 `12 GiB` GPU 호스트(또는 대상 에지/시뮬레이터) `E3` 실측 순서로 승격한다. 원시 NVMe 경로는 `/dev/disk/by-partlabel/daehan-hippocampus` 별칭만 사용한다.

| 트랙 | `v4.0` 완결 (`Wave 3B/4A/4B`) | `v4.2` 성능·호환성 확장 | `v4.5` 커널·멀티모달·자율성 고도화 | `v5.0` 배포형 OS·대형 모형 완성 |
|---|---|---|---|---|
| **Track 1 · 이기종 추론 엔진** | `Wave 3B` `sm_89` L2/WY/`CUgraph`·`Zero-Weight-DMA` 모의·실측 정리, `Wave 4A` `GBNF-PDA`·`draft_vocab`/`spec_gate`/`DFlash2`·`/v1/systemone`·`0-token` `VlaLatentFrame`, `Wave 4B` `sec-redteam` 및 레퍼런스 `E3` 인증 | `7B~35B` 급 `TTFT < 100 ms` 및 `150~200+ tok/s` 구간 확보, `100B`급 3계층(`GPU+RAM+Raw NVMe io_uring`) 프로토타입, `0`-Crate `Vulkan 1.3 SPIR-V` 컴퓨트 백엔드(타사 물리 GPU 없이 NVIDIA Vulkan 1.3 + Mesa `lavapipe`로 정합성 선행 검증) | `ARM64 NEON` 및 `Jetson` 에지 백엔드 병행(단일 `Q24.40` 동치), `100B~150B` 3계층 `io_uring` 프리페치 숨김률 최적화, `Vulkan 1.3` 실장 드라이버 교차 검증 준비 | 단일 `12 GiB` GPU `100B~235B` 3계층 상용급 안정 운용(`VRAM >= 12%` 여유 유지), `7B~35B` `TTFT < 100 ms` / `150~200+ tok/s` 회귀 게이트 고정, `NVIDIA`/`Vulkan 1.3`/`ARM64 NEON` 단일 바이너리 호환 |
| **Track 2 · `Solace` 자율 데스크톱·기억/수면** | `borrow_vram` 기반 `27L ViT` + 8슬롯 SHA-256 LRU 캐시 마감, `<think>` `Pre-Answer` 앵커와 `COLI_PARK` 인터럽트 복귀 실측 | `CDP/D-Bus/MCP → AT-SPI → 27L ViT` 하이브리드 다단계 실행 루프(구조화 API 우선, 시각 접지는 최후 수단), `VirtWayland` 비-`seat0` 배경 작업장 상시 격리 | `DHSLEEP1` 야간 수면 증류 자동화(`l = num_layers - 1` 직교 슬롯, `0.0` KV/`DeltaNet` 드리프트, 일일 `TBW <= 16 GB`), 장시간 대화 회상·복원력 강화 | 멀티앱 장기 과업 무중단 수행, 사용자 입력 `< 10 ms` 선점 및 `< 0.24 s` 원자 롤백 상시 보장, 야간 수면 증류-주간 추론 폐루프 장기 소크 통과 |
| **Track 3 · `Saebyeok` 피지컬 AI·VLA 로보틱스** | `0-token` `VlaLatentFrame` 공유 메모리 링 및 `/v1/vla/latent` 종단 배선, `saebyeok` 보안 프로파일 레드팀 재검증 | 듀얼-브레인 `ACP v1` 안정화(저주파 심층 추론 + 고주파 반사 제어 분리), `Nav2/MoveIt2` 시뮬레이션 연동 및 `50 Hz` VLA 폐루프 `E2-Spine` 실증 | `Jetson`/`ARM64` 에지 노드-워크스테이션 이중 토폴로지, 해마 기반 블랙박스 에피소드 리플레이(`CRC32C` 무결성·장애 직후 시점 재현), `100 Hz` 제어 지터 상한 단축 | `Nav2/MoveIt2` 통합 `50~200 Hz` VLA 폐루프 실시간성 인증, 비상 정지·인간 개입 우선권 Fail-Closed 검증, `Apache-2.0` 독립 어댑터 정식 릴리스 |
| **Track 4 · 배포형 Ubuntu AI-Native OS·벤치마크** | `v4.0` 전 Wave 감사 로그·문서 드리프트 정합성 점검, `/dev/disk/by-partlabel/daehan-hippocampus` 표준 경로 일원화 | `DAEHAN-Bench` 평가 하네스 초안(동일 하드웨어 공존 RSS/VRAM, `TTFT`, `tok/s`, `evdev` 선점, 롤백 SLA, 멀티모달 접지 포함), 멀티에이전트 공유 5계층 Radix KV 허브 API 설계 | Linux 6.12+ HWE `eBPF sched_ext` 추론/대화형 스케줄러 프로브 및 `DMA-BUF→CUDA` 화면/카메라 무복사 직결 경로, 멀티에이전트 공유 5계층 Radix KV 허브 연동, `.deb` 패키징 자동화 | Ubuntu 24.04 기반 `.deb` 저장소 및 Live/Install ISO 이미지 재현 빌드, `eBPF sched_ext` + `DMA-BUF→CUDA` 기본 활성화, `DAEHAN-Bench` 공개 기준표 및 재현 스크립트 동결 |

### 단계별 정량 검증 오라클 (`OpenSpec → E2-Spine → E3`)

| 단계 | `OpenSpec` 계약 게이트 | `E2-Spine` 비모킹 폐루프 게이트 | `E3` 실기기 / 대상 환경 게이트 |
|---|---|---|---|
| **`v4.0` 완결** | `openspec/changes/v40-neural-universal-breakthrough/` 36개 항목 1:1 매핑 | 6개 모델 패밀리 적합성(`atol <= 1e-5`), `Q24.40` `0-ULP`, `GBNF-PDA` 100% greedy 동치, `VlaLatentFrame` `< 18 ms` | 레퍼런스 `12 GiB` GPU 호스트 `self-verify`(`0 B` spill, `<= 128` regs), `sec-redteam` 0 Blocker, `VRAM >= 12%` |
| **`v4.2` 확장** | Vulkan 1.3 SPIR-V·3계층 `io_uring`·`CDP/D-Bus/MCP`·`ACP v1` 스펙 추가 | Mesa `lavapipe` 기반 `Vulkan 1.3` `Q24.40` 0-ULP 교차 검증, `Solace` 다단계 루프 및 `Nav2/MoveIt2` `50 Hz` sim 폐루프 | 레퍼런스 `12 GiB` GPU 호스트 NVIDIA Vulkan 1.3 정합성, `7B~35B` `TTFT < 100 ms`·`150~200+ tok/s`, `100B` 3계층 OOM 0건 |
| **`v4.5` 통합** | `ARM64 NEON`·`eBPF sched_ext`·`DMA-BUF→CUDA`·공유 Radix KV 허브 계약 | `DHSLEEP1` 야간 수면 증류 `0.0` 드리프트, 멀티에이전트 KV 허브 분기 적중률 및 해마 블랙박스 재현 검증 | Linux 6.12+ HWE 커널 `sched_ext`·`DMA-BUF` 실측, `Jetson`/`ARM64` 실기기 추론, `.deb` 클린 설치·제거·롤백 |
| **`v5.0` 배포** | `DAEHAN-Bench` 평가 규약 및 ISO 빌더 보안 체크섬 계약 | ISO 무인 부팅→`init --auto`→3서비스 기동→멀티모달·로보틱스 시나리오 일괄 폐루프 | 레퍼런스 `12 GiB` GPU 호스트 `100B~235B` 3계층 장시간 소크, `50~200 Hz` VLA 지터 통과, `DAEHAN-Bench` 전 지표 재현 |

---

## 7. 컨트리뷰터 트랙별 참여 가이드

### 트랙별 진입 지점 및 요구 역량

| 트랙 | 진입 디렉터리 | 핵심 요구 역량 | 라이선스 경계 |
|---|---|---|---|
| **Track 1 · 추론 엔진** | `crates/daehan-contract/`, `crates/daehan-core/`, `crates/daehan-slab/`, `crates/daehan-cortex-gpu/`, `crates/daehand/` | Rust 시스템 프로그래밍, SIMD(`AVX-512`/`AVX2`/`NEON`), CUDA PTX 또는 Vulkan 1.3 SPIR-V, `io_uring` 및 메모리 정렬 | `PolyForm-Noncommercial-1.0.0` |
| **Track 2 · `Solace`·기억/수면** | `crates/daehanctl/src/apps/solace/`, `desktop/daehan_solace/`, `crates/daehan-gate/` | GTK4/GTK3/Cairo, Wayland(`VirtWayland`/XDG Portal), `AT-SPI2`/`CDP`/`D-Bus`/`MCP`, 오디오 신호처리(`PBFDAF`), 기억·증류 알고리즘 | `PolyForm-Noncommercial-1.0.0` |
| **Track 3 · `Saebyeok`·VLA** | `crates/daehanctl/src/apps/saebyeok/`, `adapters/saebyeok-{ai-gate,ros2-reader,edge}/` | ROS 2(`Nav2`, `MoveIt2`), 실시간 제어 루프, `ACP v1`, VLA 잠재공간 브리지, 보안 프로파일 | 코어 `PolyForm-Noncommercial-1.0.0` / `adapters/` `Apache-2.0` |
| **Track 4 · OS·벤치마크** | `probes/`, `scripts/`, `theme/`, `experiments/`, `openspec/` | Ubuntu 24.04 패키징(`.deb`, ISO), Linux 6.12+ HWE `eBPF sched_ext`, `DMA-BUF`, 성능 측정 및 통계 검증 | `PolyForm-Noncommercial-1.0.0` |

### 하드웨어 없이 시작하는 크로스플랫폼 개발 경로

- **시뮬레이션 모드 (`--mode sim`)**: 전용 GPU, Wayland 세션, 로봇 하드웨어가 없어도 `SimHotCortex`와 Python `desktop.daehan_solace.main --self-check --sim` 및 어댑터 테스트로 로직과 계약 검증을 수행할 수 있다.
- **Vulkan 1.3 소프트웨어 검증 (`lavapipe`)**: 타사 물리 GPU(AMD/Intel)가 없는 개발 환경에서는 Mesa `lavapipe` ICD로 `Vulkan 1.3 SPIR-V` 파이프라인과 `Q24.40` 비트 동치성을 선행 검증한다.
- **원시 NVMe 경로 치환**: 로컬 개발·테스트에서는 `/dev/disk/by-partlabel/daehan-hippocampus` 별칭 또는 `FS_NOCOW_FL` 검증된 파일 아레나를 사용하며 파티션 번호를 코드나 문서에 하드코딩하지 않는다.

### 모듈성 규칙 및 PR 필수 게이트

- **파일 크기 상한**: 새로 추가하거나 분할하는 프로덕션 소스 파일은 `<= 750 LOC`를 지킨다. 거대 단일 파일에 기능을 계속 누적하지 말고 역할별 하위 모듈로 분리한다.
- **단일 경로 원칙**: 폐기된 포맷(`DHSLAB01`, `DHSCRN01` 등)의 호환 심이나 중복 래퍼 계층을 만들지 않는다.
- **PR 제출 전 필수 통과 명령**:
  1. `python scripts/check_architecture.py` (`7-Crate` DAG, `unsafe` 격리, `daehand` `0 std::net`, PTX ISA, 문서 드리프트, 개인 경로·라이선스 위생 점검)
  2. `cargo test --workspace --release` (전 크레이트 단위·통합·`Q24.40` 동치성 검증)
  3. 변경 트랙에 대응하는 비모킹 `E2-Spine` 검증 (`adapters/` 변경 시 `pytest adapters/`, 데스크톱 변경 시 `python -m unittest discover -s tests -p "test_*.py"`, 테마 변경 시 `python scripts/verify_theme.py`)
  4. PTX 커널·GPU 경로 변경 시 레퍼런스 `12 GiB` GPU 호스트 `daehanctl self-verify` 결과(`LOCAL_SIZE_BYTES == 0`, `NUM_REGS <= 128`, `SOL%`) 첨부
