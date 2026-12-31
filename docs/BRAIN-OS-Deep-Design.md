<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# HPE-BrainOS (DAEHAN v3.1): 뇌형 통합 신경 AI-OS 마스터 심층설계 청사진

- **문서 상태**: `v3.1` 정식 마스터 블루프린트 (`2026-12-14`, `daehan-4070s` `E3` 실측 보정 및 `/evidence-forge` `camera-ready` `10/10 PASS` 잠금)
- **대상 프로젝트**: `DAEHAN (대한)` -> **HPE-BrainOS (`Homeostatic Primal-Dual Endocrine Brain-OS`)**
- **주력 실물 타겟 (`daehan-4070s`, `E3` 마이크로벤치 확인)**: `Intel Core i7-11700K` (`8C/16T`, `16 MiB` L3, `AVX-512 VBMI+VNNI` `7,176.82 GOPS @ 4.40 GHz`) + `NVIDIA GeForce RTX 4070 SUPER` (`12,282 MiB` VRAM, 가용 `10.8 GiB`, `504 GB/s`, `P8 14.93 W @ 팬 0%`, `PCIe Gen4 x16`) + `32 GiB DDR4-3200` (`45.30 GB/s`, 비특권 `MADV_HUGEPAGE` `45.40 GB/s`) + `Samsung 970 EVO Plus 1TB Gen3` (`128 GiB` 원시 `/dev/nvme0n1p7`, 콜드 `2 MiB` `2.740 GB/s` / `0.7654 ms`, `600 TBW`) · `Ubuntu 24.04.5 LTS` (`Linux 7.0.0-44-generic`)
- **이식성 부타겟 (`Profile-Host-3070Ti`, `E3`/`E2` 확인)**: `AMD Ryzen 9 6900HX` (`AVX2`, `32 GiB DDR5` `56 GB/s`) + `RTX 3070 Ti Laptop` (`8 GiB` VRAM, 가용 `7.0 GiB`) + `NVMe Gen4` (`6.4 GB/s`)
- **검증 및 정식 계약 아티팩트**:
  - 분해 불변량 계약 (`Option A` `7-Crate` DAG): [`docs/ETHOS.md`](ETHOS.md) · 선행연구 대조: [`docs/BRAIN-OS-Literature-Review.md`](BRAIN-OS-Literature-Review.md)
  - `daehan-4070s` 비파괴 `E3` 마이크로벤치: [`probes/daehan_4070s_e3_microbench.c`](../probes/daehan_4070s_e3_microbench.c) · [`e3_daehan_4070s_telemetry.json`](../experiments/tf_20261214_brain_os_v31/e3_daehan_4070s_telemetry.json)
  - `E3` 보정 11-Arm 프로브(`10/10` 불변량·`36` 골든벡터) 및 `camera-ready` 계보(`10/10 KS-EF-* PASS`): [`experiments/tf_20261214_brain_os_v31/decision_card.md`](../experiments/tf_20261214_brain_os_v31/decision_card.md) · [`experiments/ef_20261214_brain_os_v31/derived/tables_figures.md`](../experiments/ef_20261214_brain_os_v31/derived/tables_figures.md)

---

## 0. 패러다임 전환 선언과 기본 명제 (`OS = AI 신경 엔진`)

### 0.1 방향 재구성의 출발점 (`E1`)

기존 DAEHAN(`v1/v2`)은 [DAEHAN-Architecture-Brief.md](DAEHAN-Architecture-Brief.md)와 [ETHOS.md](ETHOS.md) 기준으로 "`VRAM = 0 GB` 순수 CPU 추론 데몬"과 "셸·파일 변이 차단용 보안 샌드박스(`daehan-gate`)" 축에 집중되어 있었다. 그 결과 원래 목표였던 **외장 GPU의 VRAM 용량 한계를 넘어 거대 멀티모달 모델을 고속 구동하는 문제**와 **지각·기억·추론·자원 배분·행동이 뇌처럼 단일 신경 루프로 맞물려 성장하는 구조**는 본체 밖으로 밀려났다. 본 문서는 이 방향을 원래의 근본 목표로 되돌려 아키텍처 전체를 재구성한다.

### 0.2 OS의 재정의와 기본 명제

고전 운영체제는 하드웨어 자원을 공정하게 분할하는 세 가지 역할로 정의된다.

| 고전 OS 역할 | 기능 | 리눅스 커널 구현 |
|---|---|---|
| **심판 (보호·격리)** | 프로세스 간 메모리 침범과 무단 권한 상승을 차단 | Ring 0/3 분리, MMU 주소공간, LSM (`Landlock`) |
| **환상술사 (추상화·가상화)** | 한정된 CPU·RAM·디스크를 독점 사용하듯 추상화 | CFS/`EEVDF` 스케줄러, 가상메모리, VFS |
| **접착제 (공통 서비스)** | 모든 프로그램에 표준 입출력 인터페이스 제공 | System Call, IPC, 디바이스 드라이버 |

기존 AI 엔진(`vLLM`, `llama.cpp`, `Ollama`)은 이 OS 위에서 돌아가는 일반 응용 프로세스에 머문다. 반면 본 설계가 선언하는 기본 명제는 다음과 같다.

> **HPE-BrainOS 기본 명제**: *"OS는 컴퓨터 내 물리 자원을 배분하는 주체이며 본 아키텍처의 OS는 AI 신경망의 내부 구조 및 실시간 대사 상태와 직결되어 CPU·RAM·VRAM·NVMe SSD를 신경망에 우선 배정하고 모델 스스로 자원 분배에 참여하는 통합 신경 엔진이다."*

단순히 프로세스 우선순위(`nice`)만 높여도 물리 메모리 총량이 늘어나지는 않는다. 같은 하드웨어에서 기존 엔진보다 **더 큰 모델을 실용 속도로 돌리는 진짜 근거**는 우선순위 자체가 아니라 **할당자가 모델 내부 구조를 알고 있다는 점**에 있다. 일반 OS는 응용 프로그램 내부의 희소성, 다음 토큰의 활성 경로, 장기기억 참조 패턴을 읽을 수 없으나 본 엔진은 신경망 출력과 자원 할당이 한 몸으로 묶여 움직인다.

### 0.3 실제 뇌의 물리 경계 원칙: 합칠 것과 분리할 것

"퍼셉트론 자체가 뇌이므로 모든 기능을 나누지 말고 하나로 합쳐야 한다"는 통찰은 **추론·감각·기억·자원 배분·행동** 영역에서는 정확하다. 그러나 실제 동물의 뇌에서도 대뇌피질(인지·기억)과 뇌간(심장 박동·호흡·혈압 반사)은 신호를 주고받되 물리 회로와 장애 경계는 분리되어 있다. 전두엽이 환각에 빠지거나 마취되어도 뇌간이 생명 유지를 멈추지 않는 이유가 여기에 있다.

실리콘 컴퓨터에서는 이 경계 조건이 더욱 엄격하다.

- **속도 격차 ($10^4 \sim 10^5$배)**: 커널 인터럽트와 MMU 페이지 폴트 처리는 나노초~마이크로초(`ns~us`) 단위로 돌지만 거대 신경망 추론 한 스텝은 밀리초(`ms`) 단위다. 빠른 경로에 신경망을 얹으면 시스템 전체가 정지한다.
- **결정성 붕괴 위험**: 메모리 주소 매핑이나 PCIe DMA 경계 검사까지 확률적 신경망에 맡기면 단일 비트·토큰 오차가 즉시 커널 패닉이나 파일시스템 파손으로 번진다.

따라서 물리 법칙에 따라 계층을 두 영역으로 갈라 세운다.

1. **결정적 최소 경계 (뇌간·척수)**: 리눅스 커널 하드웨어 드라이버, 주소 경계 검사, 과부하 하드 클램프(Brainstem Clamp), `0.24초` 파일 롤백 게이트는 결정적 코드로 격리한다.
2. **단일 신경 루프 본체 (피질·뇌하수체·해마·망막·운동피질)**: 3중 감각 지각, 비대칭 이중 피질 추론, 쌍대 호르몬 자원 배분, 메타인지 되먹임, Direct-NVMe 기억 주입 및 수면 시냅스 증류, 컴퓨터유즈 제어는 하나의 통합 신경 엔진으로 결합한다.

---

## 1. 기반 OS 전략과 실물 하드웨어 메모리 지도

### 1.1 왜 백지 커널이 아닌 '리눅스 커널 바이패스 직결'인가

밑바닥부터 새 커널을 작성하는 방식은 세 가지 현실 장벽 때문에 기각한다.

1. **GPU·VRAM 드라이버 장벽**: 외장 GPU 텐서코어와 VRAM을 제어하는 `nvidia.ko` + GSP 펌웨어, `amdgpu` + ROCm 스택은 수천만 줄 규모의 비공개·반공개 하드웨어 명세에 묶여 있다.
2. **하드웨어 초기화 비용**: PCIe DMA, NVMe 컨트롤러, DDR5 초기화, 멀티코어 부팅을 새로 짜면 핵심 목표인 신경망 통합과 학습에 도달하기 전에 수년이 소모된다.
3. **학습 생태계 단절**: 코랩(Colab) 및 로컬 GPU에서 PyTorch·Triton·CUDA 기반 조절 회로 학습 및 수면 시냅스 증류를 수행하려면 표준 Linux ABI와 드라이버가 필수다.

대신 **리눅스 커널을 하드웨어 드라이버 공급자(뇌간)로만 취급하고 범용 OS의 임의 개입은 Kernel-Bypass 직결 수단으로 차단**해 엔진이 자원을 직접 통제한다.

| 물리 자원 | 범용 리눅스 개입 차단 및 직결 수단 | 확보되는 제어권 |
|---|---|---|
| **VRAM ↔ RAM 메모리** | `DHSLAB02` `2 MiB` 슈퍼슬랩 (`hugetlbfs` / 비특권 `MADV_HUGEPAGE` `100%` PMD 매핑) + CUDA 비동기 스트림 파이프라인 Pinned-DMA (`0.4574 ms/tok`) | 커널 `4 KB` 페이지 폴트·STLB 미스와 임의 스왑 개입 `0%` 차단 |
| **CPU 코어·스케줄링** | Linux `7.0+` `sched_ext` (eBPF 커스텀 스케줄러) + `cgroup v2` / `cpuset` | 신경망 각성 신호에 따른 OS 전역 CPU 지분 즉시 조정 (`10 ms` 반응) |
| **NVMe ↔ RAM 스토리지** | 루트 Btrfs `compress=zstd:1` 우회 **전용 원시 파티션 `/dev/nvme0n1p7` (`udev 0660`)** + `io_uring` `O_DIRECT` 연속 `2 MiB` LBA 슬랩 | Btrfs 압축 복호화 페이지 캐시 폴백 원천 차단 및 `l -> l+3..4` 선행 읽기 |
| **감각·입력 버스** | `DRM/KMS` · Wayland `DMA-BUF` · `V4L2` · `PipeWire` 링 · `uinput`/`libei`/`evdev` | 스크린샷/파일 복사 `0회` 감각 직결 및 가상 포인터 독립 조작 |

#### 배포 형태 진화 경로 (`2단계`)
- **1단계 (표준 Ubuntu 24.04.5+ 커널-직결 이중 데몬 — `daehand` + `daehan-gated`)**: 기존 데스크톱 앱 및 PyTorch/ROS 2 도구와 공존하며 커널 바이패스 직결 엔진과 신경계 학습을 완성한다.
- **2단계 (전용 경량 리눅스 OS 이미지 — SteamOS 방식)**: 불필요한 백그라운드 데몬을 걷어내고 부팅 직후 본 신경 엔진이 시스템 자원의 최상위 제어권(`PID 1`급 오케스트레이터)을 쥐는 전용 AI-Native Linux 배포판으로 패키징한다.

### 1.2 주력 타겟(`daehan-4070s`, `E3`) 및 `Qwen/Qwen3.6-35B-A3B` 하이브리드 메모리 지도

주력 실물 타겟은 네이티브 `Ubuntu 24.04.5 LTS`(`Linux 7.0.0-44-generic`, 5대 커널 플래그 전부 활성)와 전용 원시 파티션을 구축·실측한 **`daehan-4070s` (`RTX 4070 SUPER 12 GiB` + `i7-11700K AVX-512` + `32 GiB DDR4-3200` + `970 EVO Plus Gen3`)**(`E3`)다. 주력 백본은 **`Qwen/Qwen3.6-35B-A3B` (`Apache-2.0`)**로 확정했다 (`35.0B` = 공유 어텐션·`27L ViT`·`MTP` `2.8B` + `40L × 256` 라우팅 Expert `32.2B`; **`3:1 Gated DeltaNet` 하이브리드** 구조라 `30`개 레이어는 $O(1)$ 고정 순환상태로 작동하고 오직 `10`개 Full-Attention 레이어만 `10,240 B/tok @ INT8`로 KV가 자람; 차세대 `Qwen4 20.5B PLE` 호환용 `PleLookupPort` `640 KiB/L` 슬롯 예약).

| 물리 계층 (`daehan-4070s`) | `E3` 실측 대역폭 / 연산 천장 | 상주 데이터 및 정밀도 (`Qwen3.6-35B-A3B`) | 점유 용량 | 역할 |
|---|---|---|---|---|
| **GPU VRAM** (`12 GiB`, 가용 `10.8 GiB`) | `504 GB/s`, `142,000 GOPS` (`INT4`), 비동기 `40×8KB` DMA `0.4574 ms/tok` | 공유 어텐션 + `27L ViT` + `MTP` 스템 (`2.8B @ Q4.5`)<br>`30L DeltaNet` 작업 상태 + `10L` 작업 KV + `DMA-BUF`<br>상위 **`42.6%` (`~109/256`) 핫 Expert** (`13.72B @ Q4.5`) | `1.58 GiB`<br>`1.50 GiB`<br>**`7.72 GiB`** | Zipf(`s=0.96`) 기준 활성 요청의 **`83.2%`**를 초고속 텐서코어로 즉시 직결 처리 |
| **CPU `2 MiB HugePage` DDR4-3200** (`32 GiB`) | 순차 `45.30 GB/s`, 비특권 `MADV_HUGEPAGE` **`45.40 GB/s`**, **`AVX-512 VBMI+VNNI` `7,176.82 GOPS`** (`4.40 GHz`, `Q4` 대비 **`28.89x`**) | 하위 **`57.4%` (`147/256`) 콜드 Expert** (`18.48B @ 1.65-bit`, **`DHSLAB02` `40`개 레이어 슈퍼슬랩**, 패딩 `0.484%`, $\rho=0.97$)<br>해마 랜드마크 색인 + `PleLookupPort` 예약 슬롯<br>`2 MiB` 단기 에피소드 스테이징 링 | **`3.83 GB`**<br>`~95 MB`<br>`64~256 MB` | PCIe 가중치 복사 없이 RAM 제자리에서 GPU와 동시 병렬 연산(`0.693 ms` 스윕) + 단기 기억 버퍼링 |
| **CPU `16 MiB L3` 캐시** | `~480 GB/s` | `1.58-bit` 상시 예측 파수꾼 신경망<br>`10 ms` 4-큐 호르몬 제어 테이블·핫 색인 | `3~5.6 MiB`<br>`< 1 MiB` | **외장 GPU `P8 14.93W`(팬 `0%`) 경수면** 또는 `DPMS-Off DeepSleep` 상태에서 3중 시야 상시 감시 |
| **Direct-NVMe 원시 파티션** (`/dev/nvme0n1p7`, `128 GiB`) | 콜드 `2 MiB` 순차 **`2.740 GB/s` (`0.7654 ms/슬랩`)**, `600 TBW` | `~1,200만+` 토큰 영구 동결 `10L` KV 슬랩 + **슬랩 푸터 `30L DeltaNet` 상태 요약** (`2 MiB` 정렬)<br>`Post-Attn(40) MoE(40)` 신생 마이크로 Expert 체크포인트 | `128 GiB` 전용 원시 파티션 (`udev 0660`) | 루트 Btrfs `zstd` 폴백이 없는 무오버헤드 영구 신경 기억 (`6.87 GB/day <= 16 GB/day`, 기대 수명 **`239.2년`**) |

---

## 2. 전체 생체 모사 아키텍처와 CPU·GPU 양날개 역할론

### 2.1 전체 시스템 순환 아키텍처

```mermaid
flowchart TB
    subgraph SENSORY["감각 및 L3 파수꾼 계층 (3중의 눈)"]
        CAM["외부의 눈 (V4L2 캠 + PipeWire 오디오)"]
        SCR["화면의 눈 (DRM/DMA-BUF + 가상/메인 화면)"]
        INT["내부의 눈 (엔트로피 + PSI + 호르몬 압력)"]
        RET["망막 차분 게이트 & L3 상시 파수꾼 (1.58b)"]
        CAM --> RET
        SCR --> RET
        INT --> RET
    end

    subgraph BRAIN["중추 피질 및 대사 제어 계층 (Qwen3.6-35B-A3B)"]
        PIT["뇌하수체 제어기 (코랩 KL 지도 + 7-임계값 4대 Lyapunov 큐)"]
        GPU["전두엽 핫 피질 (10.8GiB VRAM Q4.5 + 3:1 DeltaNet/Attn + PTX P0-Kick)"]
        CPU["전두엽 콜드 피질 (DHSLAB02 40L SuperSlab + AVX-512 VBMI/VNNI 1.65b LUT)"]
        META["메타인지 되먹임 루프 (최대 3회 재성찰 상한)"]
        RET -->|"예측 오차 각성 (P8 0.115ms 웜 기상)"| PIT
        PIT -->|"호르몬 배분 u*"| GPU
        PIT -->|"호르몬 배분 u*"| CPU
        GPU <-->|"40x8KB 비동기 Pinned-DMA (0.457ms/tok)"| CPU
        GPU --> META
        META -->|"엔트로피/신뢰도 신호"| INT
    end

    subgraph MEMORY["해마 기억 및 무표류 수면 진화 계층"]
        IDX["HugePage 랜드마크 색인 & 2MB 스테이징 링"]
        NVME["원시 /dev/nvme0n1p7 해마 (10L KV + 푸터 30L DeltaNet 요약)"]
        SLEEP["2단계 수면 루프 (2MB 병합 + Post-Attn40 MoE40 증류)"]
        GPU <-->|"l -> l+3..4 프리페치 & CacheBlend 8-15%"| IDX
        CPU <--> IDX
        IDX <-->|"io_uring O_DIRECT (udev 0660)"| NVME
        META -->|"오답/핵심 에피소드 표지"| SLEEP
        NVME --> SLEEP
        SLEEP -->|"MoE(40) 신생 마이크로 Expert (하류 KV 표류 0.0)"| GPU
    end

    subgraph MOTOR["운동 및 척수 반사 계층 (컴퓨터유즈)"]
        ACT["이중 운동 실행기 (SafeExecSpec + Wayland 가상 uinput)"]
        GATE["daehan-gate 척수 반사 (Taint + Landlock + 0.24s WAL 롤백)"]
        BRAINSTEM["뇌간 하드 클램프 & 리눅스 커널 (sched_ext + hugetlbfs)"]
        GPU --> ACT
        ACT --> GATE
        GATE -->|"실행 및 실패 시 즉시 원복"| BRAINSTEM
        GATE -->|"행동 결과 피드백"| SCR
        PIT -->|"자원 가중치 집행"| BRAINSTEM
    end
```

### 2.2 CPU와 GPU의 근본적 역할 재정의

기존 시스템에서 CPU는 GPU에 가중치와 데이터를 떠먹이는 보조 장치였다. 본 아키텍처에서는 두 장치의 물리적 강점(GPU = 대규모 행렬 병렬 근육, CPU = 거대 RAM 직접 주인 · 저전력 상시 감시 · 분기/색인/커널 제어)에 따라 **3대 작동 국면**으로 역할을 나눈다.

| 작동 국면 | **CPU (`i7-11700K AVX-512` + `16 MiB L3` + `32 GiB DDR4`)** | **GPU (`RTX 4070 SUPER` + `10.8 GiB` 가용 VRAM)** | 전력·성능 효과 (`E3`/`E2`) |
|---|---|---|---|
| **① 평시 대기 (시간의 ~95%)** | **단독 상시 가동**: `L3 캐시` 상주 `1.58-bit` 파수꾼으로 외부·화면·OS 상태의 예측 오차를 초저전력 감시 + 호르몬/메모리 정리 | **2단 수면 FSM**: ① 화면 활성 시 **`P8` 경수면 (`14.93 W`, 팬 `0%`, VRAM 보존, `0.1155 ms` 웜 기상)** · ② 장기 부재(`DPMS Off`) 시 **`DPMS-Off DeepSleep`** (복귀 시 **1-블록 PTX `P0` 킥**으로 `P2 Gen2` `1.70s` 스톨 회피) | `P0` 대기(`52 W`) 대비 `71.3%` 절전 및 단순 `D3cold` 대비 **`22.87x` 테일 단축** |
| **② 각성 집중 추론** | `DHSLAB02` `2 MiB` 슈퍼슬랩 제자리에서 **`57.4%` 콜드 피질 `1.65-bit` `AVX-512 VBMI+VNNI` LUT 연산 (`7,176.82 GOPS`)** + 원시 NVMe `l -> l+3..4` 프리페치 + `sched_ext` 제어 | `VRAM` 안의 **공유 스템/`3:1 DeltaNet` + `42.6%` 핫 피질 `Q4.5` 연산(`83.2%` 히트)** + `CacheBlend 8~15%` 경계 재정렬 + `40×8KB` 비동기 DMA 합산(`0.4574 ms/tok`) | `B1` 대비 **`2.96x` (`+66.21%`)**, `KTransformers` 대비 정상 **`+43.41%` / 스트레스 `+75.82%`** |
| **③ 유휴 수면 진화** | 하루 치 원시 NVMe 기억 스캔, `2 MiB` 병합(`6.87 GB/day`), **메타인지 표지 에피소드 선별 및 교보재 정제** | 정제된 핵심 에피소드만 받아 **`Attn(40)` 이후 `MoE(40)` 신생 마이크로 Expert 슬롯에만 무표류 증류** 후 재취침 | 저장 KV 표류 **`0.0`** 보존 및 기대 수명 **`239.2년`** 확보 |

---

## 3. 5대 핵심 기관 심층 메커니즘 설계

### 3.1 감각·각성·메타인지계: 3중의 눈, 예측 오차 각성, 내부 시야

기존 멀티모달 에이전트는 화면을 캡처해 PNG로 압축한 뒤 별도 비전 인코더(`ViT`)와 MLP 어댑터를 거쳐 언어 모델에 붙인다. 이 방식은 수백 밀리초의 복사 지연을 만들고 전두엽이 원하는 지점만 자세히 보는 역방향 주의(Top-down Attention)를 막으며 텍스트와 감각 표현 공간을 분리한다.

#### 3중 시야의 OS 바닥 직결
1. **외부의 눈 (물리 세계)**: `V4L2` 웹캠 버퍼와 `PipeWire` 오디오 링을 복사 없이 연결해 사용자 표정·시선·호출 음성을 읽는다.
2. **화면의 눈 (디지털 세계)**: 리눅스 `DRM/KMS` 및 Wayland `DMA-BUF` 버퍼를 텐서 주소에 직결(`Zero-Copy`)하고 창/접근성 트리를 함께 참조해 작업 맥락과 실행 결과를 즉시 대조한다.
3. **내부의 눈 (자기 성찰 및 신체 고유감각)**: 토큰 출력 엔트로피, 레이어 간 은닉 상태 흔들림, Expert 라우팅 분산, 해마 기억 유사도 최고점 같은 **인지 지표**와 `PSI` 압박·잔여 VRAM·PCIe 큐 길이·SSD 일일 쓰기량 같은 **신체 지표**를 다음 스텝 입력으로 되먹임한다.

#### 코랩 한계를 넘는 감각 스템 이식법
감각 입력단을 백지에서 학습하려면 수백만 장의 정렬 데이터가 필요해 단일 코랩 GPU로는 불가능하다. 따라서 조기 융합 네이티브 멀티모달 백본(`Qwen/Qwen3.6-35B-A3B` 내장 `27L ViT` + `PipeWire` 경량 ASR 스템)이 이미 보유한 **최전방 패치·오디오 투영 가중치를 떼어 `DMA-BUF`/`PipeWire` 버퍼 뒤에 그대로 직결**하고 코랩에서는 그 위에 얹히는 **시간 차분 필터 + 중심와 주의 게이트**만 학습한다.

#### 감각 홍수 차단과 `L3` 예측 각성
실제 인간 망막은 빛 정보의 `99%` 이상을 뇌로 올리기 전에 걸러낸다. 본 엔진에서도 정지 화면이나 침묵 구간에서는 **토큰 발행 0개**를 유지하고 패치 변화량 $\|z_{t,r} - z_{t-1,r}\|_2$이 호르몬 임계값 $\tau_{\text{ret}}(\boldsymbol{\mu}_t)$을 넘거나 전두엽이 찍은 중심와 ROI 내부일 때만 토큰을 통과시킨다. 평시에는 CPU `L3 캐시` 안의 초소형 파수꾼이 3중 시야를 감시하다가 **예측 오차(Surprise)가 임계치를 돌파하는 순간** 관련 원시 NVMe 기억을 선장전한 뒤 `P8`(`0.1155 ms`) 또는 `DPMS-Off DeepSleep`(1-블록 PTX `P0` 킥) 상태의 GPU를 깨운다.

#### 메타인지 작동 규칙과 2대 안전장치
내부의 눈이 *"출력 엔트로피가 높고 해마 기억 일치도도 낮다"*고 감지하면 즉답을 보류하고 ① 활성 Expert `k` 확장, ② 해마 재검색, ③ 화면 중심와 고해상도 재판독 순으로 사고 깊이를 동적 확장한다. 다만 강박적 재사고 무한 루프를 막기 위해 **뇌간에 재성찰 상한(`2~3회`)**을 강제하며 확률값만 높은 환각을 걸러내기 위해 내부 확신도는 반드시 **해마 실제 기억 일치율 및 화면 실행 결과**와 3각 교차 대조한다.

---

### 3.2 중추 연산·대사계: `DHSLAB02` 비대칭 이중 피질과 뇌하수체 쌍대 호르몬 제어

#### PCIe 병목 돌파 원리: `DHSLAB02` 슈퍼슬랩 + `AVX-512` 제자리 연산 + 비동기 결과 합산
`10.8 GiB` 가용 VRAM 밖의 콜드 Expert(`57.4%`, `147/256`개/레이어)를 매 토큰 GPU로 복사하면 레이어 스왑 지연(`B0` `348.42 ms/tok`)으로 추론이 무너진다. 또한 기존 `DHSLAB01`(`1 Expert = 1 Slab`, `2 MiB` 개별 정렬)은 `40L × 256E = 10,240`개 Expert에서 `MAX_SLABS(4096)` 한도를 넘고 `69.07%` 패딩 낭비를 일으킨다. 본 구조는 이를 **`DHSLAB02` `40`개 레이어 단위 `2 MiB` 정렬 슈퍼슬랩(내부 `64 B` 정렬 `ExpertSubSlice` 테이블 + `PleLookupPort` `640 KiB/L` 슬롯, 패딩 `0.484% < 0.5%`, $\rho = 0.97$)**으로 개편하고 콜드 가중치를 옮기지 않는다. GPU가 VRAM 내 핫 Expert(`42.6%`, `Q4.5`, 활성 요청 `83.2%` 직결)를 계산하는 바로 그 순간, CPU가 비특권 `MADV_HUGEPAGE` `DDR4-3200`(`45.40 GB/s`) 제자리에서 **`1.65-bit` `AVX-512 VBMI+VNNI` (`vpermb` 64B LUT + `vpdpbusd`, `7,176.82 GOPS @ 4.40 GHz`, `Q4` FMA 대비 `28.89x`)** 병렬 연산을 수행한 뒤 **`40 × 8 KB` 활성 벡터만 CUDA 비동기 스트림 파이프라인 Pinned-DMA(`E3` 실측 `0.4574 ms/tok` vs 레이어별 블로킹 동기 `0.5956 ms/tok`)로 쏘아 합산**한다.

#### 2단 GPU 수면 전원 FSM과 `P2 Gen2` 복사 링크 함정 회피 (`E3` 확정 계약)
데스크탑 외장 GPU(`RTX 4070 SUPER`)에서 모니터 스캔아웃(`scanout_active == 1`) 중 `D3cold`를 강제하면 커널 드라이버가 차단하거나 `10.8 GiB` VRAM 소실로 재적재 스톨(`A6` `p99 155.26 ms`)이 터지며, SM 커널 없이 `cuMemcpyHtoDAsync`만 호출하면 드라이버가 **`P2 Gen2 x16`(`7.51 GB/s`, `10.8 GiB` 복원 `1.54s` + 컨텍스트 `0.15s` = `1.70초`)**에 갇힌다(`E3` 발견). 따라서 전원 제어는 ① **`scanout_active == 1` 또는 단기 유휴 시 `P8` 경수면(`14.93 W`, 팬 `0%`, VRAM 온전 유지, `0.1155 ms` 웜 기상, `D3cold` 전이 `0`회)**과 ② **장기 부재(`DPMS Off`) 시 `DPMS-Off DeepSleep`(VRAM `<= 200 MB` 언로드 + Best-Effort RTD3 `D3hot`/`D3cold` 또는 Host `S3`, 복원 직전 반드시 `1-블록 더미 PTX 커널`로 `P0 Gen4 x16`을 깨운 뒤 벌크 DMA 수행)**의 2단 결정적 FSM으로 잠근다.

#### 코랩 고정 `λ`의 실패와 분리형 Lyapunov 호르몬 제어 (`7`-임계값 $O(1)$ 해법)
코랩에서 $\mathcal{L} = D_{\text{KL}} + \lambda T$처럼 고정 스칼라 `λ`로 라우터를 학습하면, 실제 로컬 PC에서 전경 앱 `PSI` 경합이 치솟거나 `60 fps` 감각 폭주가 닥쳤을 때 자원 붕괴(PCIe 포화·일일 NVMe `86.9~103.2 GB/day` 쓰기 폭주)가 일어난다.

이를 해결하기 위해 **코랩 지오메트리와 로컬 호르몬 가격을 완전히 분리**한다.

1. **코랩 학습 대상 (`~15M` 파라미터, 하드웨어 독립)**: 본체 가중치는 동결한 채 현재 은닉 난이도 $\xi_t$에 따른 **정규화 한계 KL 왜곡 지도** $\hat{D}_{\text{KL}}(k, B_{\text{ssd}}, \tau_{\text{ret}}; \xi_t)$만 학습한다.
2. **로컬 `10 ms` Lyapunov Drift-Plus-Penalty 제어기 (`< 2 us`, 힙 할당 `0 B`, `exp()` `0회`)**: 커널 센서(`NVML/DRM`, PCIe 인플라이트 바이트, `/proc/pressure` `10 ms` `total=` 차분, 일일 NVMe 쓰기 쿼터 `16 GB/day`)로부터 4대 가상 적자 큐("호르몬 농도" $\mathbf{Q}(t) = [Q_{\text{vram}}, Q_{\text{bus}}, Q_{\text{dram}}, Q_{\text{tbw}}]$)를 갱신하고 가법 분리된 **단 `7`회의 볼록 임계값 비교**만으로 제어 해밀토니안을 닫힌 형태($O(1)$)로 즉시 푼다.

$$Q_r(t+1) = \max\!\big(0,\; Q_r(t) + c_r(u_t) - C_r(t)\big)$$

$$u_t^* = \arg\min_{u \in \mathcal{U}} \left[V \cdot \hat{D}_{\text{KL}}(u; \hat{\xi}_t) + \sum_{r \in \{\text{vram,bus,dram,tbw}\}} Q_r(t)\,c_r(u)\right]$$

만약 `NaN`/`Inf`, `PSI_mem >= 25%`, 또는 `VRAM >= 98%`에 도달하면 **뇌간 하드 클램프**가 즉시 안전 상태 `(k=3, B_ssd=1, tau_ret=0.85, flush=0)`으로 고정한다.

---

### 3.3 기억·성장계: 원시 파티션 해마, `CacheBlend + 30L DeltaNet` 정합, 무표류(`Zero-Drift`) 수면 증류

#### 텍스트 RAG 폐기, 원시 파티션 강제, `3:1 DeltaNet` + `CacheBlend` 위상 정합
본 엔진은 과거 대화를 텍스트로 재연산하지 않고 **`Qwen3.6-35B-A3B`의 `10`개 Full-Attention 동결 KV 텐서와 슬랩 푸터의 `30`개 `Gated DeltaNet` 말단 순환상태 체크포인트 요약**을 `2 MiB` 정렬 슬랩으로 영구 보관한다.

- **루트 `Btrfs zstd` 함정 차단 계약 (`E3`)**: `daehan-4070s` 루트 파일시스템(`nvme0n1p6`, `Btrfs compress=zstd:1`) 위 일반 파일에서 `O_DIRECT`를 열면 압축 복호화를 위해 커널 페이지 캐시로 폴백한다. 따라서 해마 스토리지는 파일 폴백을 금지하고 **전용 `128 GiB` 원시 파티션 `/dev/nvme0n1p7`(`PARTLABEL=daehan-hippocampus`) + `udev` 그룹 권한(`0660 daehan`)**만 사용한다.
- **`l -> l+3..4` 선행 프리페치 및 `CacheBlend` 경계 재정렬**: `970 EVO Plus Gen3` 실측 콜드 `2 MiB` 읽기 지연(`2.740 GB/s`, `0.7654 ms/슬랩`)을 연산 뒤로 숨기기 위해 `io_uring O_DIRECT` 선행 읽기 창을 **`l -> l+3..4`**로 넓힌다. 또한 비연속 과거 슬랩 $B_{\text{ssd}}$개를 이어 붙일 때 발생하는 경계 교차 어텐션 손실과 순환상태 위상차는 슬랩 푸터 `30L DeltaNet` 요약 복원 및 GPU 핫 피질의 **상위 `8~15%` 고편차 경계 토큰 선택 재정렬(`CacheBlend` Selective Stitching, `+0.17~0.23 ms`, 손실 `89.4%` 복구)**로 해결한다.

#### 2단계 수면 루프와 `Post-Attn(40) MoE(40)` 무표류 정리 (`Zero-Drift Theorem`)
1. **1단계 — 해마 수면 병합 기록 (SSD TBW 보호)**: 추론 중 `4 KB` 랜덤 쓰기를 금지하고 RAM `2 MiB` 스테이징 링에만 모았다가 $Q_{\text{tbw}}$와 `PSI`가 낮아진 유휴 구간에만 `2 MiB` 순차 익스텐트로 병합 기록해 일일 쓰기량을 **`6.87 GB/day <= 16 GB/day`**(`600 TBW` 기준 기대 수명 **`239.2년`**)로 억제한다.
2. **2단계 — `Post-Attn(40) MoE(40)` 피질 수면 시냅스 증류 (`0.0` KV 표류 보장)**:
   - **물리 정리**: 40층 하이브리드 신경망에서 어텐션 투영 행렬 $W_K^{(l')}, W_V^{(l')}$를 영구 동결하더라도 하위·중간 레이어 $l < l'$의 영속 FFN/MoE 가중치를 바꾸면 잔차 스트림 변이 $\Delta h^{(l)}$가 전파되어 모든 하류 어텐션 $l' > l$의 $K^{(l')} = W_K^{(l')} (h^{(l')} + \Delta h^{(l')})$와 `30L DeltaNet` 상태를 오염시키고 `128 GiB` 원시 NVMe에 저장된 과거 KV 슬랩을 무효화한다.
   - **불변량 계약 (`ETHOS` Contract 6)**: 수면 시냅스 증류로 갱신되는 사용자 전용 **'신생 마이크로 Expert' 슬롯은 반드시 마지막 Full-Attention 레이어(`Attn(40)`) 이후 최상위 `MoE(40)` 블록에만 영속 배치**한다($l < 40$ 주입은 NVMe에 KV를 기록하지 않는 비영속 query-only 디코드 및 잔차 KL 앵커 $\|\Delta h^{(l)}\|_2 \le \epsilon$ 조건으로만 허용). 이로써 `L1..L40`의 저장 KV 좌표 표류가 수학적으로 **정확히 `0.0`**이 되어 영구 해마 기억과 지속 가중치 진화가 모순 없이 양립한다.

---

### 3.4 운동·반사계: 이중 컴퓨터유즈와 척수 `0.24초` 롤백 안전망

지각과 기억만 갖추고 손발이 없으면 OS 제어는 불가능하다. 본 구조는 기존 DAEHAN의 `daehan-gate`를 버리지 않고 운동계의 **척수 반사 신경**으로 결합한다.

1. **이중 운동 경로**:
   - **1순위 (구조화 신경 고속로)**: 파일·프로세스·창 제어, `D-Bus`, 브라우저 CDP, 접근성 트리는 `SafeExecSpec` 정형 패킷으로 마이크로초 단위에 실행하며 자유 셸(`sh -c`)은 전면 차단한다.
   - **2순위 (눈-손 협응 GUI 제어)**: API가 없는 GUI 앱은 커널 `uinput`/`libei` 가상 입력을 `DMA-BUF` 화면의 눈과 직접 묶어 소뇌처럼 실시간 커서·UI 피드백 루프를 돌린다.
2. **사람과 마우스를 뺏지 않는 이중 화면 운용**:
   - **백그라운드 가상 작업실**: AI가 긴 조작을 수행할 때는 VRAM 내 **AI 전용 독립 Wayland 가상 화면(`DMA-BUF` 직결) + 전용 가상 포인터**에서 작업하므로 사람은 메인 화면을 방해받지 않고 쓴다.
   - **메인 화면 공유 시 `10 ms` 양보**: 메인 화면 조작 중 물리 `evdev` 마우스·키보드 입력이 감지되면 `10 ms` 안에 운동 출력을 멈추고 제어권을 사람에게 넘긴다.
3. **메타인지 결합형 `0.24초` 롤백**: 외부 웹·문서를 읽은 뒤 오염(`Taint`)이 찍힌 세션의 파괴적 변이는 `Landlock` + `approve.sock` `HMAC-SHA256` 승인으로 막는다. 행동 직후 화면의 눈과 내부의 눈이 오작동이나 에러를 포착하면, 그 위에 덧대어 수습하지 않고 **`TxJournal` 2단계 WAL 및 CoW 스냅샷으로 `0.24초` 만에 실행 직전 상태로 원복**한 뒤 그 실패 기록을 밤(2단계 수면)의 오답 노트로 넘긴다.

---

## 4. `daehan-4070s` 비파괴 `E3` 실측 및 `/evidence-forge` `camera-ready` (`10/10 PASS`) 검증 결과

물리 상수 추측을 배제하기 위해 실물 타겟 `daehan-4070s`에서 비파괴 C 마이크로벤치([`probes/daehan_4070s_e3_microbench.c`](../probes/daehan_4070s_e3_microbench.c), 디스크 쓰기 `0 B`)로 CPU·RAM·CUDA·NVMe 4대 경계를 실측(`E3`)한 뒤, 그 실측치를 [`probe_brain_os_v31.py`](../experiments/tf_20261214_brain_os_v31/probe_brain_os_v31.py)에 주입하여 `11`개 비교군 × `16`개 연속 시드(`176` 트라이얼, 사전등록 `lock_sha256: 1d7d1c7a...`) `/evidence-forge` `camera-ready` 다중가설 검증(`10/10 KS-EF-* PASS`)을 완료했다 ([`tables_figures.md`](../experiments/ef_20261214_brain_os_v31/derived/tables_figures.md)).

### 4.1 `daehan-4070s` 비파괴 `E3` 하드웨어 마이크로벤치 실측 상수

| 실측 계층 (`daehan-4070s` 라이브 `E3`) | 실측 지표 | 아키텍처 반영 결과 |
|---|---|---|
| **CPU 8코어 지속 연산** (`i7-11700K`) | `Q4_0` 언팩+FMA `248.42 GOPS`(`4.60 GHz`) · `AVX2` `1.65b` LUT `1,380.40 GOPS`(`4.60 GHz`) · **`AVX-512 VBMI+VNNI` `7,176.82 GOPS`(`4.40 GHz`, `28.89x` 가속)** | `AVX-512` 클럭 감쇠 단 `-4.3%`에 불과; 콜드 연산(`~0.21 ms`)이 `DDR4` 대역폭 지배로 수렴 |
| **`DDR4-3200` `2.0 GiB` 아레나** | 순차 피크 `45.30 GB/s` · 비특권 `MADV_HUGEPAGE`(`AnonHugePages 2,048 MiB`) `120` Expert 동적 스윕 **`45.40 GB/s`(`0.693 ms`)** vs `4 KB` 산개 `43.05 GB/s`(`0.731 ms`) | 루트 권한 없이 `DHSLAB02` `2 MiB` 슈퍼슬랩이 피크 `DDR4` 대역폭 `100%` 포화 |
| **`RTX 4070 SUPER` Pinned-DMA & 전원** | 휴지 **`P8 14.93 W`**(팬 `0%`, `Gen1` ASPM) · 웜 기상 **`0.1155 ms`** · `40×8KB` 동기 `0.5956 ms` vs **비동기 파이프라인 `0.4574 ms/tok`** · 복사 전용 `P2 Gen2`(`7.51 GB/s`, `10.8 GiB` `1,544 ms` + 컨텍스트 `152 ms`) | `HotCortexPort` 비동기 스트림 파이프라인 기본 채택 + 심수면 복원 시 **1-블록 PTX `P0` 킥** 강제 |
| **`970 EVO Plus Gen3` & 루트 `Btrfs`** | 콜드 `2 MiB` 순차 **`2.740 GB/s`(`0.7654 ms/슬랩`)** · `4 KB` 랜덤 `O_DIRECT` `0.2087 GB/s`(`19.63 us`) · 루트 `nvme0n1p6` `compress=zstd:1` `O_DIRECT` 폴백 확인 | 원시 파티션 `/dev/nvme0n1p7`(`udev 0660`) 전용화 및 선행 프리페치 **`l -> l+3..4`** 확정 |

### 4.2 `Profile-Target-daehan-4070s` 11-Arm 정량 대조 (`camera-ready`, `n = 16` Paired Seeds)

| 비교군 (Arm, 동등 가용 `10.8 GiB VRAM + 28.0 GiB DDR4`) | `Q-ETPOT` IQM / Mean (ms) | `Raw TPOT` Mean (ms) | `p99` 지연 (ms) | `KV Recall` | 콜드 RAM (GB) | 일일 NVMe 쓰기 (수명) | 유휴 전력 (W) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`B0` 레이어 오프로드 (`Q4.5` + `4KB` 스왑)** | `348.39` / `348.42` | `307.78` | `366.93` | `0.9162` | `10.40` | `111.28 GB/d` (`14.8 yr`) | `52.00` |
| **`B1` `Fiddler`+`Quest` 동질 `Q4.5` 기준선** | `17.60` / `17.61` | `13.18` | `35.27` | `0.9162` | `10.40` | `111.28 GB/d` (`14.8 yr`) | `52.00` |
| **`B1b` `KTransformers` (SOSP'25) 정적 `AVX-512` 혼합** | `10.51` / `10.51` | `7.00` | `17.06` | `0.9162` | `3.83` | `111.28 GB/d` (`14.8 yr`) | `52.00` |
| **`B2` 코랩 정적 `λ` 오프라인 라우터** | `7.89` / `7.87` | `5.73` | `8.70` | `0.9692` | `3.83` | `86.92 GB/d` (`18.9 yr`) | `14.93` |
| **`A1` 비대칭 `1.65b` LUT 제거 (`Q4.5` 콜드)** | `11.84` / `11.88` | `10.07` | `22.75` | `0.9857` | `10.40` | `6.87 GB/d` (`239.2 yr`) | `14.93` |
| **`A2` `10ms` Lyapunov 호르몬 제거 (고정 휴리스틱)** | `6.13` / `6.13` | `5.64` | `6.60` | `0.9733` | `3.83` | `6.80 GB/d` (`242.0 yr`) | `14.93` |
| **`A3` 망막 시간 차분 게이트 제거 (`τ_ret = 0`)** | `6.48` / `6.48` | `5.45` | `7.25` | `0.9498` | `3.83` | `8.74 GB/d` (`188.0 yr`) | `52.00` |
| **`A4` `2MB` 수면 병합 & 프리페치 제거** | `38.31` / `38.24` | `33.33` | `66.85` | `0.9498` | `3.83` | `87.48 GB/d` (`18.8 yr`) | `14.93` |
| **`A5` `CacheBlend` 경계 스티칭 제거 (`α_cb = 0`)** | `6.04` / `6.05` | `5.26` | `6.95` | **`0.9061`** | `3.83` | `6.87 GB/d` (`239.2 yr`) | `14.93` |
| **`A6` 데스크탑 단순 `D3cold` 정책 (`10.8 GiB` 재적재)** | `12.76` / `13.05` | `11.88` | **`155.26`** | `0.9498` | `3.83` | `6.87 GB/d` (`239.2 yr`) | `1.20` |
| **`C_win` `HPE-BrainOS v3.1` (최종 통합)** | **`5.95` / `5.95`** | **`5.42`** | **`6.79`** | **`0.9498`** | **`3.83`** | **`6.87 GB/d` (`239.2 yr`)** | **`14.93`** |

- **사전등록 5대 가설(`H1~H5`) 및 다중검정 게이트 (`10/10 KS-EF-* PASS`, `dirty_flag = false`)**:
  - `H1`(`vs B1` `+66.21%`), `H2`(`vs B1b_KTransformers` 정상 **`+43.41%` / 복합 스트레스 `+75.82%` [`6.69 ms` vs `27.67 ms`, `VRAM OOM 0` vs `22`건]**), `H3`(`vs B2` 일일 NVMe `86.92 -> 6.87 GB/day`), `H4`(`vs A5` `CacheBlend` 회상률 `0.9061 -> 0.9498`), `H5`(`vs A6` 단순 `D3cold` 대비 `p99` `22.87x` 단축) **5개 가설 전원 Wilcoxon `p_raw = 0.000482`, Holm 보정 `p_adj = 0.002412 < 0.01`, `|Cliff's δ| = 1.0000` PASS**.
  - 수리·물리 불변량 **`10/10 PASS`** (`float32` 양자화 드리프트 `0.00% <= 2%`, 러스트 동치 검증용 결정적 골든 벡터 **`36`건** 생성).
  - **교차 호스트 이식성**: `Profile-Host-3070Ti`(`8 GiB` 노트북, `AVX2`) `Q-ETPOT 5.85 ms` (`vs B1` `3.33x`, `vs B1b_KT` `1.76x`) · `Profile-Desktop-4080`(`16 GiB` 데스크탑) `Q-ETPOT 3.69 ms` (`vs B1` `2.12x`, `vs B1b_KT` `1.72x`).

---

## 5. `Option A` 7-Crate 자산 승계 지도 및 4단계 구현 로드맵

### 5.1 4-계층 단방향 `7-Crate` 포트-어댑터 아키텍처 매핑 (`ETHOS.md` 동결 계약)

| 계층 · 크레이트 | `unsafe` 정책 | 승계할 핵심 자산 | `v3.1` 재편 및 신설 계약 |
|---|---|---|---|
| **L1 [`daehan-contract`](../crates/daehan-contract)** | `#![forbid(unsafe_code)]`<br>(`0` OS/FFI) | `ActionPacket` / `SafeExecSpec` / `DHSLAB01` 헤더 / `CRC32C` | **`DHSLAB02` `40L` 슈퍼슬랩 헤더 + `64 B` 정렬 `ExpertSubSlice` + `PleLookupPort` 슬롯 + 슬랩 푸터 `30L DeltaNet` 상태 요약 + 4대 호르몬/전원 FSM 스키마** |
| **L2 [`daehan-core`](../crates/daehan-core)** | `#![forbid(unsafe_code)]`<br>(`0` OS/FFI) | `PSI` 스케줄러, CFG 파서, `TaintTag`, Roofline·3진 참조 수식 | **코랩 KL 왜곡 지도 + `10 ms` `7`-임계값 Lyapunov 제어기(`exp() 0회`) + 뇌간 클램프 + `CacheBlend`·2단 전원 FSM 순수 수식 (`36` 골든 벡터 `100%` 동치)** |
| **L3 [`daehan-slab`](../crates/daehan-slab)** | 화이트리스트 격리<br>(`aligned_arena`, `simd_*`) | `2 MiB` 정렬 아레나, Epoch Hot-Swap, `AVX2 i16` LUT, 스칼라 폴백 | **`DHSLAB02` 로더(`0 B` 추론 힙 할당) + `AVX-512 VBMI+VNNI` (`vpermb`+`vpdpbusd`, `7,176.8 GOPS`) 런타임 CPUID 디스패치(`AVX-512 -> AVX2 -> Scalar`)** |
| **L3 `daehan-cortex-gpu` *(신설)*** | 화이트리스트 격리<br>(CUDA Driver FFI만 허용) | *(신설 7번째 어댑터 크레이트 — `daehan-slab`과 FFI 장애 완전 격리)* | **`HotCortexPort` 트레이트 + 결정적 `SimHotCortex`(`--mode sim`) + `libcuda` 비동기 스트림 파이프라인 `40×8KB` Pinned-DMA(`0.457 ms`) + 심수면 복원 1-블록 PTX `P0` 킥** |
| **L3 [`daehan-gate`](../crates/daehan-gate)** | `#![forbid(unsafe_code)]` | `TxJournal` 2단계 WAL(`0.24s`), `Landlock`, `openat2`, `HMAC` 승인 | **운동계 척수 반사 데몬(`daehan-gated`) 결합** + 메타인지 실패 판정 시 `< 0.24s` 즉시 자동 롤백 및 `MoE(40)` 수면 증류용 오답 태깅 |
| **L4 [`daehand`](../crates/daehand)** | `#![forbid(unsafe_code)]` | 락프리 Epoch IPC 링, `10 ms PSI` 루프, 장기 소크 프레임워크 | 비특권 통합 신경 루프 오케스트레이터: `HotCortexPort` + `daehan-slab` 동시 실행, `P8/DeepSleep` 전원 제어, `/dev/nvme0n1p7` `io_uring O_DIRECT` `l -> l+3..4` 해마 워커 |
| **L4 [`daehanctl`](../crates/daehanctl)** | `#![forbid(unsafe_code)]` | `status`, `doctor`, `tx-demo`, `eval-suite` 진단 CLI | 호르몬 큐·`P8` 전력 텔레메트리 조회, `/dev/nvme0n1p7` `udev 0660` 상태 점검(`doctor`), 프라이버시 단일 킬스위치 및 `v3.1` 골든 검증 CLI |

### 5.2 4단계 구현 로드맵

1. **Phase 1 — `7-Crate` 기반 `DHSLAB02` 이중 피질 & `10 ms` 호르몬 엔진**: `daehan-contract`(`DHSLAB02`), `daehan-core`(`36` 골든 벡터 동치 호르몬/전원/스티칭 수식), `daehan-slab`(`AVX-512 VBMI+VNNI` + `AVX2` 디스패치), 신설 `daehan-cortex-gpu`(`SimHotCortex` + `libcuda` 비동기 `40×8KB` Pinned-DMA & 1-블록 PTX `P0` 킥)를 구현하고 로컬 `E2` 및 `daehan-4070s` 실물 `E3` 검증을 통과시킨다.
2. **Phase 2 — 코랩 KL 지오메트리 추출 & `/dev/nvme0n1p7` 원시 해마 파이프라인**: `Qwen/Qwen3.6-35B-A3B`에서 정규화 KL 왜곡 지도를 코랩 1회 추출하고 전용 원시 파티션(`/dev/nvme0n1p7`, `udev 0660`) 위 `io_uring O_DIRECT` `l -> l+3..4` 프리페치, 슬랩 푸터 `30L DeltaNet` 요약 복원, `CacheBlend 8~15%` 경계 스티칭, `2 MiB` 1단계 수면 병합을 연결한다.
3. **Phase 3 — `L3` 파수꾼 & 3중 시야 메타인지 루프**: `DRM/DMA-BUF` · `V4L2` · `PipeWire` 무복사 감각 스템과 CPU `16 MiB L3` `1.58-bit` 파수꾼을 올려 `P8 14.93W`(`0.1155 ms` 기상) / `DPMS-Off DeepSleep` 상시 대기와 `최대 3회` 재성찰 메타인지 고리를 닫는다.
4. **Phase 4 — 이중 컴퓨터유즈 & `Post-Attn(40) MoE(40)` 무표류 수면 증류**: 독립 Wayland 가상 화면 + `uinput`/`libei`(`evdev` `< 10 ms` 양보)에 `daehan-gate` `0.24초` 자동 롤백을 결합하고 장기 유휴 시 메타인지 오답 에피소드를 `MoE(40)` 예비 마이크로 Expert 슬롯에만 무표류(`0.0` KV drift) 증류하는 폐루프를 완성한다.

---

## 6. 핵심 설계 결정 및 불변량 관리 원장 (ID Ledger)

| ID | 항목 | 확정 계약 (`Status: Locked`) | 검증 오라클 및 강제 규율 (`T0` / `E2` / `E3`) |
|---|---|---|---|
| **D-01** | **주력 멀티모달 MoE 백본** | **`Qwen/Qwen3.6-35B-A3B`** (`Apache-2.0`, `40L×256E`, `3:1 Gated DeltaNet + MTP + 27L ViT`) 확정 | `DHSLAB02`에 `PleLookupPort`(`640 KiB/L`) 예약 슬롯을 두어 추후 `Qwen4-35B-A3B`(`20.5B PLE`) 무개편 수용 |
| **D-02** | **슬랩 바이너리 포맷** | **`DHSLAB02` `40L` `2 MiB` 슈퍼슬랩** (`64 B` 정렬 `ExpertSubSlice`, 패딩 `0.484% < 0.5%`, $\rho=0.97$) | `CRC32C`/`64 B` 경계 검증(`daehan-contract`) + `zero_alloc_hotloop`(`post_init_alloc_bytes == 0`) (`E2`) |
| **D-03** | **모듈 분해 및 `unsafe` 격리** | **`Option A` 이중 데몬 + `7-Crate` 단방향 DAG** (`5/7` `forbid(unsafe_code)`, `daehan-cortex-gpu` 분리) | `scripts/t0_boundary_check.py` `0` DAG 위반·`0` 비격리 `unsafe` + Windows `--mode sim` `36` 골든 동치 (`T0`/`E2`) |
| **D-04** | **수면 증류 무표류 정리** | 신생 마이크로 Expert는 **`Attn(40)` 이후 최상위 `MoE(40)` 슬롯에만 영속 배치** (`l < 40`은 비영속 query-only 한정) | `L1..L40` 저장 KV 좌표 표류 `0.0` 비트 동치 테스트 + 잔차 KL 앵커 제약 (`E2`) |
| **D-05** | **2단 GPU 전원 및 `P0` 킥** | `scanout_active == 1` 시 **`P8 14.93W`** 유지(`D3cold 0`회); 심수면 복원 시 **1-블록 더미 PTX `P0` 킥** 선행 | 전원 FSM 불변량(`0` `D3cold` on scanout) + `daehan-4070s` 벌크 복원 시 `P2 Gen2`(`7.51 GB/s`) 함정 회피 확인 (`E2`/`E3`) |
| **D-06** | **원시 파티션 해마 & 위상 정합** | 루트 Btrfs `zstd` 파일 폴백 금지 → **`/dev/nvme0n1p7` 원시 파티션(`udev 0660`) + `l -> l+3..4` 프리페치 + 푸터 `30L DeltaNet` 요약 + `CacheBlend 8~15%`** | `daehanctl doctor` 원시 파티션·권한 검증 + 일일 쓰기 `<= 16.0 GB/day` 및 경계 회상 복구 검증 (`E2`/`E3`) |
| **D-07** | **3중 시야 프라이버시 & 운동 안전** | 감각 링 휘발성 RAM 전용(단일 하드 킬스위치), 재성찰 `<= 3`회, `sh -c` 전면 금지, `evdev < 10 ms` 양보, `< 0.24s` WAL 롤백 | `t0_boundary_check.py` `0` 셸 심볼 + `100` 적대적 페이로드 `100%` 차단 + 장애 주입 `< 0.24s` 원복 (`T0`/`E2`) |
| **D-08** | **리눅스 배포 진화 단계** | 1단계 `Ubuntu 24.04.5+` 커널 직결 이중 데몬 완성 후 2단계 전용 경량 AI-Native OS 이미지화 | Phase 1–4 실물 `daehan-4070s` `E3` 장기 소크 통과를 2단계 패키징 진입 게이트로 강제 |
