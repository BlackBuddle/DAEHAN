<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# HPE-BrainOS (DAEHAN) v4–v5 중장기 로드맵

> **기준일**: `2027-01-02` · **대상 버전**: `v4.2` (본선 완료) → `v4.5` → `v4.8` → `v5.0` → `v5.1+` (교차 실리콘 확장 유예) · **정본 계약**: [`docs/ETHOS-v5.md`](ETHOS-v5.md), [`docs/ETHOS.md`](ETHOS.md), [`docs/INVARIANTS.md`](INVARIANTS.md), [`docs/ARCHITECTURE.md`](ARCHITECTURE.md)

이 문서는 `HPE-BrainOS (DAEHAN)`의 `v4.2` 본선 완료 이후 `v4.5` → `v4.8` → `v5.0` 주권형 AI-Native OS 완성 및 `v5.1+` 확장 단계에 걸친 기술 로드맵과 컨트리뷰터 참여 기준을 정의한다. `v4.2`의 `7-Crate` 4계층 신경계 코어에서 출발해 `v4.5`에서 전용 Wayland/DRM/EGL 컴포지터 크레이트(`crates/daehan-comp`)를 Layer 3에 병렬 추가한 단일 `8-Crate` 4계층 DAG로 진화하며, 모든 항목은 `OpenSpec / theory-forge → E2-Spine → E3` 검증 오라클을 통과한 경우에만 본선에 승격한다.

---

## 1. 북극성 및 4트랙 병렬 방향성

단일 소비자용 `12 GiB` NVIDIA `sm_89` (`RTX 4070 SUPER` + `nvidia-open` LTS) 및 `x86_64` (`AVX-512`/`AVX2`) 호스트에서 `144 Hz` 무복사 데스크톱 주사율과 기존 Linux 앱 공존을 해치지 않으면서, `WS1..WS8` 60 FPS 라이브 병렬 작업장 관제·1클릭 개입, `100B~235B` 3계층 대형 모형 추론, 자율 야간 수면 증류(`DHSLEEP1`), `50~200 Hz` 피지컬 AI 제어를 동시에 완결하는 주권형 AI-Native Linux OS가 `v5.0`의 북극성이다. `Vulkan 1.3 SPIR-V`(AMD/Intel)와 `ARM64 NEON / Jetson` 네이티브 백엔드는 `HotCortexPort` 경계를 깨끗하게 유지한 채 **`v5.1+`**로 명시 유예하여 `v5.0` 실기기 완성도에 역량을 집중한다.

| 트랙 | 역할 | 핵심 목표 (`v4.5` → `v4.8` → `v5.0` / `v5.1+`) | 주요 소유 계층 |
|---|---|---|---|
| **Track 1 · 이기종 추론 엔진** | 신경계 연산 코어 | `sm_89 + x86_64` 집중: `100B~235B` 3계층 NVMe `l -> l+3..4` 예측·`2 MiB` 패킹·`io_uring` 중첩(`tf_v50_tier3_nvme_pack`), `7B~35B` 고속 회귀 고정 (`v5.1+`: `Vulkan 1.3`·`ARM64 NEON` 확장) | `daehan-contract`, `daehan-core`, `daehan-slab`, `daehan-cortex-gpu`, `daehand` |
| **Track 2 · `daehan-comp` 컴포지터·`Solace`·수면** | 디스플레이 주권·지각·장기 기억 | 8번째 크레이트 `daehan-comp`(`144 Hz` Direct Scanout + 1-pass `DMA-BUF`, 8대 프로토콜, `WS1..WS8` 60 FPS 무복사 PiP & 1클릭 Takeover/Handback), `<= 5%` GPU 시각 스케줄러(`tf_v50_multiws_fovea_sched`), 웹 `/ui`·GTK4 관제 동기화, `DHSLEEP1` 수면 증류(`tf_v50_sleep_consolidate`, `<= 16 GB/day`) | `daehan-comp`, `daehan-gate`, `daehanctl/src/apps/solace`, `desktop/daehan_solace`, `ui/os-console` |
| **Track 3 · `Saebyeok` 피지컬 AI·VLA 로보틱스** | 체화된 제어·실시간 마감 보장 | `eBPF sched_ext` `EDF-Slack + CBS` 공존 스케줄러(`tf_v50_rt_vla_sched_ext`, `50~200 Hz` `VlaLatentFrame`, `p99 < 2.0 ms`, 마감 실패 `0`건), `Nav2/MoveIt2` 폐루프, 해마 `CRC32C` 블랙박스 리플레이 | `daehanctl/src/apps/saebyeok`, `probes/`, `adapters/saebyeok-*` (`Apache-2.0`) |
| **Track 4 · 주권형 불변 OS·ABI 게이트·벤치마크** | 커널 정책·A/B 배포·공정 평가 | `4-A + 조건부 4-B` 커널·드라이버 주권(`>= 20%` 한계 격차 증명 시에만 외과적 패치 + ABI-Drift 자동 패치·QEMU 부팅 게이트), Btrfs A/B 불변 루트(`.deb` 및 Live/Install ISO), `DAEHAN-Bench`, `README.md`·`PROVENANCE.json` 드리프트 게이트 | `probes/`, `scripts/`, `benchmarks/`, `experiments/`, `openspec/` |

---

## 2. 현재 위치 (`2027-01-02` 기준)

| 단계 | 상태 | 완료 및 검증 핵심 내역 |
|---|---|---|
| `v3.6` 기반선 | 본선 완료 | `32K` `RHT_INT8` KV(`-74.6%`), `0-Spill` `<= 128`-레지스터 PTX, GPU `xorshift64*` 샘플러, `PNG`/`BMP`/`DHSENS02` `27L ViT`, 3라우트 통합 게이트웨이, 5종 에이전트 커넥터 |
| `v3.7` `Solace` | 본선 완료 | 범용 `1-Token` 부분공간 `top_logprobs` IPC/엔진, `Solace` `L0/L1/L2` 고속 척수, `0-VRAM` CPU 양방향 음성(`PBFDAF` AEC), `DHSENS02` 무복사·비밀번호 ROI 마스킹, 하단 플로팅 미니바 |
| `v3.8` `Saebyeok` | 본선 완료 | 이중 보안 프로파일(`desktop`/`saebyeok`), `sbt_`/`dht_` RBAC, `Pre-Body` 방패, `daehanctl::apps::saebyeok` L4 격리, `Apache-2.0` 독립 어댑터(`adapters/saebyeok-{ai-gate,ros2-reader,edge}`) |
| `v4.0` Wave 0~6 | 본선 완료 (`E3`) | 실시간 내분비 텔레메트리, 배치 `1L MTP` KV 프리필, 범용 `NeuralGraphSpec`·무변환 `GGUF`/`safetensors` 탑재, 3상태 `borrow_vram`·페이지드 KV·5계층 Radix/`COLI_PARK`, 무손실 `GBNF-PDA`·`spec_gate`·`0-token` `VlaLatentFrame` |
| `v4.1` Wave 7 | 본선 완료 (`E3`) | 단일 GPU Hot Spine (`Dense = 0-Routed MoE`), 무손실 Virtual-MoE 분할(`DHSLAB02`), IPC 라이브 GBNF 토큰 마스킹, GGUF `Q5_0`/`Q5_1`/`Q4_1`/`Q5_K`/`Q8_0` 네이티브 임포트 및 Interleaved RoPE 보정 |
| `v4.2` Wave 8 | 본선 완료 (`E3`) | `Qwen4-35B-A3B` 상주(`51.97 tok/s`), 3계층 원인 분리·임계 감쇠 조율기(`64 B DHARB001` SHM + `eBPF sched_ext` 로더 + `GD-Size` 캐시: `-90.65%` 오버헤드, 진동 `0`건), 통합 유휴·여유 자원 다이얼(`12% → 45% → 60% → 12%`, 모델 언로드 `0`건), 착탈식 `GuardHarness(Off\|Audit\|Enforce)`, MCP-Free 병렬 `WS1..WS8`·포트 버스(`/v1/os/*`), 루프백 웹 관제 콘솔(`/ui`)·`/v1/os/settings`·GTK4 OS 관제 패널, `Fovea + Efference-Copy`(`-94.94%` ViT 토큰, 팝업 재현율 `100.0%`)·`DMA-BUF -> CUDA` FFI, 64비트 헥스 분기 `SharedKvHub`·`O(log N)` 해마 인덱스·읽기 전용 `l -> l+3` 원시 NVMe 프리페처 |

---

## 3. 불변 아키텍처 가드레일 (8대 원칙)

`v4.2`에서 `v5.0` 및 `v5.1+`에 이르는 전 구간에서 아래 8개 구조 원칙을 예외 없이 강제한다.

1. **4계층 단방향 DAG (`v4.2` `7-Crate` → `v4.5+` `8-Crate`)**: `daehan-contract` → `daehan-core` → `{daehan-slab, daehan-cortex-gpu, daehan-gate}` → `{daehand, daehan-comp}` → `daehanctl` 단방향 의존만 허용한다. L1 코어는 OS I/O, C/CUDA/DRM FFI, L4 앱 도메인 결합을 전면 금지한다.
2. **Rust 외부 크레이트 `0`개**: 워크스페이스 전 크레이트(`daehan-comp` Wayland/DRM/EGL 컴포지터 포함)는 표준 라이브러리만 사용하며 `smithay`, `wlroots`, `tokio`, `axum` 등 외부 의존성을 일절 도입하지 않는다.
3. **`#![forbid(unsafe_code)]` 척수 보호 및 파일 단위 `unsafe` 격리**: `daehan-contract`, `daehan-core`, `daehan-gate`, `daehand`, `daehanctl` (`v4.2` `5/7`, `v4.5+` `5/8`)은 `#![forbid(unsafe_code)]`를 영구 유지한다. `unsafe`는 `daehan-slab`, `daehan-cortex-gpu`, `daehan-comp`(`crates/daehan-comp/src/drm_egl_ffi.rs` 단일 `dlopen` 파일)의 `ALLOWED_UNSAFE_FILES`에만 격리한다.
4. **Layer 3 이중 네트워크 에어갭 (`0 std::net`)**: 상주 연산 데몬 `daehand`와 상주 컴포지터 `daehan-comp`는 모두 `std::net`을 금지하고 `AF_UNIX` 및 공유 메모리/`DMA-BUF` FD 전달만 사용한다. 모든 HTTP(`/v1/*`, `/v1/os/*`, 루프백 `/ui`)와 외부 라우팅은 `daehanctl`에서만 수행한다.
5. **`4-A + 조건부 4-B` 커널·드라이버 주권**: 고정 LTS Linux 커널과 업스트림 드라이버(`nvidia-open`, `nvme`, USB/Wi-Fi)를 유지한 채 스케줄링(`eBPF sched_ext`, `1 ms` 안전 폴백)·메모리(`cgroup v2`)·컴포지팅·A/B 롤백 정책을 DAEHAN이 소유한다. 커널 C 또는 `nvidia-open` 패치(`4-B`)는 `/theory-forge`로 `>= 20%` 근본 한계 격차를 입증하고 무패치 `4-A` 런타임 폴백과 **ABI-Drift 자동 패치·QEMU 부팅 게이트**를 통과한 `<= 300 LOC` 외과적 패치만 허용한다.
6. **`Q24.40` 무오차 합산 및 `0 B` 스필 `<= 128`-레지스터 PTX**: 교차 계층 MoE 합산은 `i64` `Q24.40` 고정소수점으로 `0-ULP` 비트 동치성을 보장하며, 모든 상주 PTX 커널은 `daehanctl self-verify`에서 `LOCAL_SIZE_BYTES == 0`과 `NUM_REGS <= 128`을 통과해야 한다.
7. **척수 안전 최우선 및 착탈식 가드**: 물리 `seat0` `evdev` `< 10 ms` 즉시 제동, `< 0.24 s` `TxJournal` 원자 롤백, `VRAM >= 12%` 하드 바닥선, `Saebyeok` 프로파일의 `GuardMode::Off` 금지는 어떠한 처리량·수면·합성 최적화보다 우선한다.
8. **라이선스 경계 및 릴리스 위생**: 코어 런타임(`crates/`, `desktop/`, `ui/`, `docs/`, `scripts/`)은 `PolyForm-Noncommercial-1.0.0`, 로보틱스 어댑터(`adapters/saebyeok-*`)는 `crates/` 임포트 `0`건 조건의 `Apache-2.0` 경계를 유지하며, 모든 버전 릴리스는 `README.md`, `docs/ARCHITECTURE.md`, `docs/ROADMAP-v4-v5.md`, `PROVENANCE.json`(`100.0%` Merkle) 동기화 게이트를 통과해야 한다.

---

## 4. 목표 아키텍처 및 컨트리뷰터 참여 구조 (`v4.5`–`v5.0` `8-Crate` 기준)

```mermaid
flowchart TD
    subgraph CORE["PolyForm-Noncommercial-1.0.0 코어 (8-Crate 4계층 단방향 DAG)"]
        L1["Layer 1 Pure Core (daehan-contract, daehan-core, forbid unsafe)"]
        L2S["Layer 2 CPU & NVMe Slab (daehan-slab, 2MiB io_uring, DHSLEEP1)"]
        L2G["Layer 2 GPU Cortex (daehan-cortex-gpu, sm_89 PTX, DMA-BUF FFI)"]
        L2K["Layer 2 Spinal Gate (daehan-gate, <10ms Brake, TxJournal, forbid unsafe)"]
        L3D["Layer 3 Air-Gapped Compute (daehand, 0 std::net, forbid unsafe)"]
        L3C["Layer 3 Sovereign Compositor (daehan-comp, v4.5+, 0 std::net, drm_egl_ffi.rs 격리)"]
        L4["Layer 4 Control, UI & Apps (daehanctl, /v1/os/*, /ui, Solace, VLM, Saebyeok)"]

        L1 --> L2S
        L1 --> L2G
        L1 --> L2K
        L2S --> L3D
        L2G --> L3D
        L2K --> L3D
        L2S --> L3C
        L2G --> L3C
        L2K --> L3C
        L3D --> L4
        L3C --> L4
    end

    subgraph ADAPT["Apache-2.0 독립 어댑터 경계 (crates 임포트 0건)"]
        ROS["saebyeok-ros2-reader (Nav2, MoveIt2, 센서)"]
        GATE["saebyeok-ai-gate (ACP v1 브리지)"]
        EDGE["saebyeok-edge (로보틱스 에지 노드)"]
    end

    subgraph TRACKS["4개 병렬 컨트리뷰터 트랙"]
        T1["Track 1 이기종 추론 엔진 (sm_89 + x86_64)"]
        T2["Track 2 daehan-comp 컴포지터·Solace·수면"]
        T3["Track 3 Saebyeok 실시간 VLA 로보틱스"]
        T4["Track 4 A/B 불변 OS·ABI 게이트·DAEHAN-Bench"]
    end

    L4 -->|"AF_UNIX / HTTP / SHM ACP v1"| GATE
    ROS --> GATE
    EDGE --> GATE

    T1 --> L1
    T1 --> L2S
    T1 --> L2G
    T1 --> L3D
    T2 --> L3C
    T2 --> L2K
    T2 --> L4
    T3 --> L4
    T3 --> ADAPT
    T4 --> L3D
    T4 --> L3C
    T4 --> L4
```

---

## 5. 마일스톤 타임라인 (`v4.2` 완료 → `v4.5` → `v4.8` → `v5.0` → `v5.1+`)

```mermaid
flowchart LR
    V42["v4.2 완료 (Wave 8: 조율기, 유휴 다이얼, /v1/os 버스, /ui·GTK4 관제 E3)"]
    V45["v4.5 Wave 9 (daehan-comp 중첩 60FPS PiP, 2MiB NVMe 패킹, 8-WS Fovea 스케줄러)"]
    V48["v4.8 Wave 10 (DHSLEEP1 수면 증류, 200Hz VLA sched_ext, Btrfs A/B 루트)"]
    V50["v5.0 Wave 11 (주 DRM/KMS 144Hz 컴포지터, 235B 3계층, ISO 및 DAEHAN-Bench 동결)"]
    V51["v5.1+ 확장 (Vulkan 1.3 SPIR-V 및 ARM64 NEON / Jetson 네이티브 백엔드)"]

    V42 -->|"tf_v50 A·B 및 8-Crate E3 통과"| V45
    V45 -->|"tf_v50 C·D 및 QEMU A/B 롤백 통과"| V48
    V48 -->|"주 DRM/KMS·235B 소크·DAEHAN-Bench 통과"| V50
    V50 -->|"HotCortexPort 무변경 교차 실리콘 확장"| V51
```

---

## 6. 4트랙 × 단계별 마일스톤 및 검증 오라클

모든 항목은 `OpenSpec` 및 `/theory-forge` 수리 검증(`N = 16` 시드, `Wilcoxon p < 0.05`, `6/6` 불변량) → 비모킹 `E2-Spine` 폐루프 → 레퍼런스 `12 GiB` `sm_89` 호스트(`daehan-4070s`) `E3` 실측 순서로 승격한다. 원시 NVMe 경로는 `/dev/disk/by-partlabel/daehan-hippocampus` 별칭만 사용한다.

| 트랙 | `v4.2` 본선 완료 (`Wave 8`) | `v4.5` 컴포지터 관제·3계층 패킹 (`Wave 9`) | `v4.8` 자율 수면·실시간 VLA·A/B 루트 (`Wave 10`) | `v5.0` 주권형 AI-Native OS 완성 (`Wave 11`) | `v5.1+` 교차 실리콘 유예 확장 (`Wave 12+`) |
|---|---|---|---|---|---|
| **Track 1 · 이기종 추론 엔진** | `Qwen4-35B-A3B` 상주(`51.97 tok/s`), `64 B DHARB001` 원인 분리 조율기(`-90.65%` 오버헤드), `12%–80%` 통합 유휴 다이얼, `SharedKvHub` 64비트 분기, 읽기 전용 `l -> l+3` 프리페처 | **병목 A (`tf_v50_tier3_nvme_pack`)**: 온라인 마르코프/공동활성 라우터 예측(`l -> l+3..4`) + `2 MiB` 공동활성 익스텐트 패킹 + `io_uring` 연산-I/O 이중버퍼 중첩(`100B~150B` 3계층 실증) | 수면 증류 `DHSLEEP1` `Gen A/B`와 상주 추론 간 무간섭 핫스왑, `HotCortexPort`/`SlabPort` 벤더 중립 트레이트 경계 고정 | 단일 `12 GiB` `sm_89` GPU + `x86_64`에서 `100B~235B` 3계층 장시간 안정 운용(`VRAM >= 12%` 여유 유지, `Q24.40` `0-ULP`), `7B~35B` `TTFT < 100 ms` 회귀 게이트 동결 | `0`-Crate `Vulkan 1.3 SPIR-V` 컴퓨트 백엔드(Mesa `lavapipe` + AMD/Intel GPU) 및 `ARM64 NEON / Jetson` 네이티브 실행 확장 |
| **Track 2 · `daehan-comp`·`Solace`·수면** | `Fovea + Efference-Copy`(`-94.94%` 토큰, 팝업 재현율 `100%`), `DMA-BUF -> CUDA` `dup(fd)` 안전 임포트, 착탈식 `GuardHarness`, 루프백 `/ui` 콘솔 및 GTK4 OS 관제 패널 | **8번째 크레이트 `daehan-comp` (`--backend nested`)**: 8대 프로토콜(`wl_*`, `xdg_shell`, `linux-dmabuf-v1`, `zwlr_layer_shell_v1`, `zwp_text_input_v3`/`fcitx5`, `wl_data_device`, `Xwayland`, `daehan_ai_surface_v1`), `WS1..WS8` 60 FPS 무복사 PiP 관제 & 1클릭 `SeatOwner` Takeover/Handback, **병목 B (`tf_v50_multiws_fovea_sched`, `<= 5%` GPU, `100%` 재현율)** | **병목 C (`tf_v50_sleep_consolidate`)**: 유휴·야간 `DHSLEEP1`(`l = num_layers - 1`) 리아푸노프 TBW(`<= 16 GB/day`) 제약 KL-신뢰영역 + 대각 Fisher/EWC 앵커 보호 미세랭크 할당기(기본 슬랩 변이 `0.0`), `/v1/os/sleep` 관제 연동 | **`daehan-comp` (`--backend drm-kms`) 주 물리 `seat0` 컴포지터 승격**: `144 Hz` Direct Scanout + 1-pass `DMA-BUF`(`0 B` CPU 복사), `Xwayland` 루트리스 호환, `fcitx5` 한글 IME 종단 무결성, 주간 다중작업-야간 수면 장기 소크 완결 | 타사 GPU(`DRM/GBM` AMD/Intel) 및 `ARM64` 디스플레이 컨트롤러 위 `daehan-comp` KMS 호환성 확장 |
| **Track 3 · `Saebyeok` 피지컬 AI·VLA** | `0-token` `VlaLatentFrame` SHM 브리지, `saebyeok` 프로파일(`GuardMode::Off` 원천 차단, `sbt_`/`dht_` RBAC), `Apache-2.0` 독립 어댑터 정합성 유지 | 다중 작업장 실행 중 `Saebyeok` RT 리스 격리(`FLAG_RT_ROBOT_ACTIVE`) 및 `Nav2/MoveIt2` `50~100 Hz` 시뮬레이션 벤치 기반 구축 | **병목 D (`tf_v50_rt_vla_sched_ext`)**: `eBPF sched_ext` `EDF-Slack + CBS` 격리 스케줄러 및 디코드 전 양보 창(`50~200 Hz` VLA `p99 < 2.0 ms`, RT 마감 실패 `0`건), 해마 `CRC32C` 에피소드 블랙박스 리플레이 | `Nav2/MoveIt2` 통합 `50~200 Hz` VLA + 대형 LLM 동시 구동 실시간성 인증, 비상 정지·인간 개입 Fail-Closed 최종 레드팀 통과, `Apache-2.0` 어댑터 정식 배포 | `Jetson` / `ARM64` 에지 온보드 네이티브 추론 노드와 워크스테이션 간 듀얼-브레인 `ACP v1` 토폴로지 확장 |
| **Track 4 · 불변 OS·ABI·벤치마크** | `/dev/disk/by-partlabel/daehan-hippocampus` 표준화, `PROVENANCE.json`(`393/393 = 100.0%`), `scripts/check_architecture.py` 버전 드리프트 게이트 기초 | `4-A/4-B` **ABI-Drift 자동 패치 및 QEMU 부팅 검증 파이프라인**(`scripts/abi_drift_gate.py`), 재현 가능한 `.deb` 패키징(`scripts/build_deb.sh`) | Btrfs `@root_a`/`@root_b` A/B 불변 루트 스냅샷·전환기(`scripts/ab_root_ctl.py`), 부팅 15초 내 4데몬 헬스 체크 실패 시 `< 10 s` 자동 슬롯 롤백(`/v1/os/ab-root`) | 고정 LTS Linux + `nvidia-open` 기반 A/B 불변 Live/Install ISO(`daehanctl init --auto`), **`DAEHAN-Bench` (`B1..B6`)** 공개 기준표·재현 스크립트 동결, 전 문서·`PROVENANCE.json` 릴리스 게이트 완결 | `ARM64` 디바이스 트리/ISO 이미지 및 교차 벤더 GPU `DAEHAN-Bench` 비교 매트릭스 발행 |

### 단계별 정량 검증 오라클 (`T0 / OpenSpec → E2-Spine → E3`)

| 단계 | `T0` / `OpenSpec` / `/theory-forge` 계약 게이트 | `E2-Spine` 비모킹 폐루프 게이트 | `E3` 레퍼런스 실기기 (`daehan-4070s`) 게이트 |
|---|---|---|---|
| **`v4.2` (완료)** | `openspec/changes/v42-ai-native-os-core/`, `tf_v42_arbiter`·`tf_v42_fovea_diff` `probe_gate.py` 통과, `7-Crate` DAG `0` 드리프트 | `w8a_arbiter_e2`, `w8b_os_bus_e2`, `w8c_dmabuf_fovea_e2`, `w8d_tier3_kv_hub_e2`, `v42_os_settings_e2`, `test_os_control_ui.py` 통과 | `Qwen4-35B-A3B` `51.97 tok/s`, 유휴 다이얼 `1,451 → 5,355 → 7,147 → 1,451 MiB` 무중단 복원, `SharedKvHub` `0 B` 복사 분기 |
| **`v4.5` (Wave 9)** | `docs/ETHOS-v5.md`, `v50-ai-native-os` 스펙, `tf_v50_tier3_nvme_pack`·`tf_v50_multiws_fovea_sched` `N=16` `Wilcoxon p<0.05` & `6/6` 불변량, `8-Crate` DAG·`drm_egl_ffi.rs` 격리 통과 | `w9a_tier3_pack_e2`(`Q24.40` `0-ULP`), `w9b_multiws_fovea_e2`, `w9c_comp_wire_e2`(8종 프로토콜 + `<10 ms` `SeatOwner` 전환), `abi_drift_gate.py --selftest`, `.deb` 클린 설치 | `daehan-comp --backend nested` `WS1..WS8` 60 FPS 무복사 `DMA-BUF` PiP(`<= 5%` GPU, `100%` 팝업 재현율), `100B~150B` 3계층 OOM `0`건 |
| **`v4.8` (Wave 10)** | `tf_v50_sleep_consolidate`·`tf_v50_rt_vla_sched_ext` `N=16` `Wilcoxon p<0.05` & `6/6` 불변량, `64 B DHARB001` 크기·CRC32C 정합성 통과 | `w10a_sleep_consolidate_e2`(기본 슬랩 변이 `0.0`, 앵커 퇴행 시 `Gen A/B` 자동 롤백), `w10b_rt_vla_sched_e2` + `pytest adapters/`, QEMU 부팅 장애 주입 `< 10 s` A/B 자동 롤백 | 야간 `DHSLEEP1` `<= 16.0 GB/day` TBW 및 `0.0` KV/`DeltaNet` 드리프트, `200 Hz` VLA + LLM 동시 구동 `p99 < 2.0 ms`·마감 실패 `0`건 |
| **`v5.0` (Wave 11)** | `DAEHAN-Bench` `B1..B6` 규약 동결, `CURRENT_RELEASE_VERSION = "v5.0"` 문서 동기화(`README.md`, `ARCHITECTURE.md`, `ROADMAP-v4-v5.md`), `PROVENANCE.json` `100.0%` | QEMU 무인 ISO 부팅 → `init --auto` → 4대 데몬(`daehan-gated`, `daehand`, `daehan-comp`, `daehan-openai`) `< 15 s` 헬스 확정 폐루프, 100-페이로드 `sec-redteam` `0` Blocker | `daehan-comp --backend drm-kms` `144 Hz` 물리 주사(`0 B` CPU 복사) + `fcitx5`/`Xwayland`, `100B~235B` 3계층 장시간 소크(`VRAM >= 12%`), `DAEHAN-Bench` 전 지표 재현 |
| **`v5.1+` (Wave 12+)** | `HotCortexPort`/`SlabPort` 무변경 상태에서 `Vulkan 1.3 SPIR-V` 및 `ARM64 NEON` 백엔드 스펙 확정 | Mesa `lavapipe` 및 `ARM64` 에뮬레이션 `Q24.40` `0-ULP` 비트 동치성 통과 | 타사 물리 GPU(AMD/Intel) 및 `Jetson` 실기기 `E3` 추론·제어 인증 |

---

## 7. 컨트리뷰터 트랙별 참여 가이드

### 트랙별 진입 지점 및 요구 역량

| 트랙 | 진입 디렉터리 | 핵심 요구 역량 | 라이선스 경계 |
|---|---|---|---|
| **Track 1 · 추론 엔진** | `crates/daehan-contract/`, `crates/daehan-core/`, `crates/daehan-slab/`, `crates/daehan-cortex-gpu/`, `crates/daehand/` | Rust 시스템 프로그래밍, `x86_64` SIMD(`AVX-512`/`AVX2`), NVIDIA `sm_89` CUDA/PTX, `io_uring` `O_DIRECT` `2 MiB` 정렬 (`v5.1+`: `Vulkan 1.3 SPIR-V`, `ARM64 NEON`) | `PolyForm-Noncommercial-1.0.0` |
| **Track 2 · 컴포지터·`Solace`·수면** | `crates/daehan-comp/`(`v4.5+`), `crates/daehan-gate/`, `crates/daehanctl/src/apps/solace/`, `desktop/daehan_solace/`, `ui/os-console/` | 순수 Rust Wayland 와이어 프로토콜, `DRM/KMS`/`GBM`/`EGL`/`DMA-BUF`, `Xwayland`, `fcitx5`(`zwp_text_input_v3`), GTK4/웹 콘솔(`DESIGN.md` Couture Ottchil), 신뢰영역 수면 증류 | `PolyForm-Noncommercial-1.0.0` |
| **Track 3 · `Saebyeok`·VLA** | `crates/daehanctl/src/apps/saebyeok/`, `probes/daehan_sched_ext*`, `adapters/saebyeok-{ai-gate,ros2-reader,edge}/` | Linux `eBPF sched_ext`(`EDF-Slack`/`CBS`), ROS 2(`Nav2`, `MoveIt2`), `50~200 Hz` 실시간 제어 루프, `ACP v1`, `VlaLatentFrame` SHM | 코어 `PolyForm-Noncommercial-1.0.0` / `adapters/` `Apache-2.0` |
| **Track 4 · 불변 OS·벤치마크** | `scripts/`, `probes/`, `benchmarks/`, `experiments/tf_v50_*/`, `openspec/changes/v50-ai-native-os/` | LTS 커널 BTF/ABI 검증, QEMU/KVM 자동 부팅 게이트, Btrfs A/B 불변 스냅샷, `.deb`/ISO 재현 빌드, `/theory-forge` 다중 시드 통계 검증 | `PolyForm-Noncommercial-1.0.0` |

### 하드웨어 없이 시작하는 크로스플랫폼 개발 경로

- **시뮬레이션 모드 (`--mode sim`)**: 전용 NVIDIA GPU, 물리 DRM/Wayland 세션, 로봇 하드웨어가 없는 개발 환경에서도 `SimHotCortex`, `daehan-comp` 인메모리 소켓 시뮬레이터, `python -m desktop.daehan_solace.main --self-check --sim`, 루프백 `/ui` 오프라인 정직성(`OFFLINE · 미연결`) 검증으로 전 계층 계약 테스트를 수행할 수 있다.
- **QEMU A/B 부팅 및 수리 실험실**: 커널·패키징 트랙은 QEMU 가상 블록·디스플레이 환경에서 `scripts/abi_drift_gate.py` 및 A/B 롤백을 검증하며, 알고리즘 병목 트랙은 `experiments/tf_v50_*/`에서 Python 표준 라이브러리 기반 `probe_gate.py`와 `check_invariants.py`로 선행 반증 실험을 수행한다.
- **원시 NVMe 경로 치환**: 모든 코드와 문서에서 파티션 번호 하드코딩을 금지하고 `/dev/disk/by-partlabel/daehan-hippocampus` 별칭 또는 `FS_NOCOW_FL == true` 검증 파일 아레나만 사용한다.

### 모듈성 규칙 및 PR 필수 게이트

- **파일 크기 및 단일 경로 원칙**: 새로 추가하거나 수정하는 프로덕션 소스 파일은 `<= 750 LOC`를 지키며, 폐기된 포맷(`DHSLAB01`, `DHSCRN01` 등)의 호환 심이나 중복 가드 래퍼를 두지 않는다.
- **PR 및 릴리스 제출 전 필수 통과 명령**:
  1. `python scripts/check_architecture.py` (계층 DAG, `unsafe` 파일 격리, Layer 3 `0 std::net`, PTX ISA, 개인 경로·라이선스 누출 `0`건, `README.md`·`ARCHITECTURE.md`·`ROADMAP-v4-v5.md` 버전 드리프트 점검)
  2. `cargo test --workspace --release` (전 크레이트 단위·`E2-Spine`·`Q24.40` `0-ULP` 동치성 검증)
  3. 트랙별 비모킹 검증 (`/theory-forge` 변경 시 `probe_gate.py` + `check_invariants.py`, `adapters/` 변경 시 `pytest adapters/`, 데스크톱·관제 UI 변경 시 `python -m unittest discover -s tests -p "test_*.py"` 및 `python scripts/verify_theme.py`)
  4. 릴리스 승격 시 레퍼런스 `12 GiB` `sm_89` 호스트 `daehanctl self-verify`(`LOCAL_SIZE_BYTES == 0`, `NUM_REGS <= 128`) 실측 및 `PROVENANCE.json`(`100.0%` Merkle) 갱신
