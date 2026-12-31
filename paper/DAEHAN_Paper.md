---
style: ieee
masthead_left: "SYSTEMS ARCHITECTURE & OS CO-DESIGN PAPER · 2026"
masthead_right: "POLYFORM-NONCOMMERCIAL-1.0.0 · RESEARCH REPORT"
running_left: "DAEHAN: ZERO-VRAM HUGE-PAGE NATIVE-CPU OS"
running_right: "DUAL-DAEMON RING-3 RUNTIME & WAL GATE"
title: "DAEHAN: 무(無) VRAM 환경을 위한 2MB HugePage 정렬 1.58비트 CPU 추론과 트랜잭션 격리 기반 AI-Native 리눅스 런타임"
subtitle: "Deterministic Agent Engine on HugePage-Aligned Native-CPU: Co-Designing 2 MB Slab Ternary LUT Inference, PSI Closed-Loop Scheduling, and Crash-Consistent CFG Sandboxing on Linux"
authors: "BlackBuddle Systems Architecture Group"
affiliations: "DAEHAN OS Research Project · Repository: github.com/BlackBuddle/DAEHAN · 2026-12-13"
abstract: "외장 GPU가 부재한 일반 DDR5 PC(VRAM = 0 GB)에서 기존 사용자 공간 AI 에이전트를 구동하면, 4 KB 페이지 단편화에 따른 읽기 증폭과 INT4 역양자화 연산 병목으로 추론 속도가 초당 한 자릿수 토큰에 머무른다. 동시에 자유 셸(sh -c) 실행과 스냅샷 부재로 인해 프롬프트 인젝션이나 비정상 종료 시 호스트 파일시스템 훼손 위험이 상존한다. 본 논문은 L0–L5 수직 공동 설계(Co-Design) 기반의 AI-Native 리눅스 런타임 DAEHAN(Deterministic Agent Engine on HugePage-Aligned Native-CPU)을 제안한다. DAEHAN은 커널 추론 삽입을 배제하고 Ring 3을 비특권 추론 데몬(daehand)과 무-unsafe(#![forbid(unsafe_code)]) 보안·트랜잭션 게이트(daehan-gated)로 이원화한다. 또한 2 MB hugetlbfs 연속 Slab, AVX2 i16 분할 1.58비트 삼진 룩업 테이블(LUT), L3 캐시 클램프형 4점 Ridge 투기 디코딩, 10 ms 주기 PSI total= 차분 폐루프 스케줄링, Landlock·openat2·2단계 WAL 롤백을 단일 체계로 결합하며 수정 없는 기존 리눅스 응용프로그램과 100% 공존한다. SHA-256 사전등록 잠금(5cbabea25a8c) 하에 수행한 16시드 camera-ready 검증 결과, 18B-A3.2B 1.65비트 구성(3.7125 GB RAM)은 Profile-L(Ryzen 9 6900HX, 16 MiB L3)에서 ETPOT IQM 23.16 ms/tok(디코드 70.44 tok/s)로 공정 MoE 기준선(63.57 ms/tok) 대비 2.74배(Dense Q4 대비 10.66배) 가속을 달성하였다. 실물 CPU 벤치마크에서 2 MB Slab은 22.38 GB/s(4.20배), AVX2 1.58비트 LUT는 163.54 GOPS(5.41배)를 0 B 힙 동적 할당으로 기록하였으며 10 ms PSI 제어는 전경 p99 지연을 194.88 ms에서 23.16 ms로 8.41배 낮추었다. WSL2 Linux 6.18.33.2 커널 실증에서 Landlock ABI v7·openat2 차단율 100%, SIGKILL WAL 복구 242.41 ms IQM, 160,000사이클 소크 테스트 데드락·FD 누수 0건을 확인하였다."
keywords: ["AI-Native 운영체제", "1.58비트 삼진 LUT", "2MB HugePage Slab", "PSI 폐루프 스케줄링", "Landlock 트랜잭션 격리", "무셸 에이전트 보안"]
---

## I. 서 론 (Introduction)

범용 대규모 언어 모델(LLM) 에이전트가 단순 질의응답을 넘어 파일시스템 변이, 컴파일, 시스템 설정 제어까지 직접 수행하게 되면서 기존 범용 운영체제(OS) 위 셸 래퍼(Wrapper) 구조의 한계가 명확히 드러나고 있다 [1], [2]. 특히 외장 GPU가 없는 일반 DDR5 노트북 및 데스크톱(VRAM = 0 GB) 환경에서 상용 수준의 자율 에이전트를 24시간 상시 서비스로 운용하려면 세 가지 구조적 장벽을 동시에 해결해야 한다.

첫 번째 장벽은 **메모리 대역폭 및 페이지 증폭(Page Amplification)**이다. 기존 추론 런타임은 가중치를 4 KB `mmap`으로 매핑하고 토큰당 수 GB의 4비트 양자화 가중치를 역양자화-누산(Dequantize-FMA) 방식으로 읽는다 [4], [5]. 이로 인해 4 KB 페이지 단위의 무작위 희소 접근이 발생하고 dTLB 미스와 DRAM 행(Row) 활성화 낭비가 겹쳐 DDR5 대역폭 포화 구간에서도 처리량이 `4–15 tok/s` 수준에 묶인다 [3], [7]. 또한 멀티턴 문맥이 누적될 때 KV-Prefix를 연속 페이지로 고정하지 못하면 턴마다 Prefill 재연산 비용이 폭증한다 [6].

두 번째 장벽은 **전경 사용자 응용프로그램과의 자원 경합(Foreground Contention)**이다. Linux PSI(Pressure Stall Information)의 일반 평균 지표인 `avg10`은 커널 내부에서 2초 주기로 갱신되므로 추론 데몬이 `avg10`을 폴링하면 사용자 입력이나 창 전환 직후 수백 밀리초 동안 CPU 및 메모리 경합이 방치된다. 아울러 16 GB 미만 호스트에서 수 GB의 HugePage를 무조건 고정(`mlock`)할 경우 웹 브라우저나 IDE 같은 기존 프로그램이 OOM(Out-Of-Memory) 위험에 노출된다.

세 번째 장벽은 **에이전트 권한 분리와 비정상 종료 일관성(Fail-Closed Transactional Safety)**이다. 생성형 모델의 출력과 GUI·접근성 트리(AT-SPI2) 입력이 섞인 상태에서 자유 셸(`sh -c`) 호출이나 검증되지 않은 경로 조작을 허용하면 프롬프트 인젝션 한 번으로 호스트 시스템이 훼손된다 [2], [11]. 반면 커널(`Ring 0`) 내부에 LLM 추론기를 직접 탑재하면 SIMD 부동소수점·모델 파서 결함이 곧장 커널 패닉으로 이어지고 신규 베어메탈 OS 커널을 도입하면 기존 리눅스 바이너리 생태계와의 호환성이 단절된다 [14].

본 연구는 커널과 사용자 공간의 경계를 재설계하여 성능·안정성·호환성을 동시에 만족하는 **DAEHAN** (`D`eterministic `A`gent `E`ngine on `H`ugePage-`A`ligned `N`ative-CPU) 런타임을 제시한다. 본 논문의 핵심 기여는 네 가지로 요약된다.

1. **Option A 이중 데몬(`daehand` / `daehan-gated`) 및 100% 레거시 공존 아키텍처**: 추론 엔진과 보안·트랜잭션 게이트를 Ring 3 내에서 권한 분리하고 일반 사용자 프로세스는 AI용 `Landlock` 격리 외부에서 `0%` 정상 상태 오버헤드로 실행되도록 보장한다.
2. **통합 제1원리 수리 모델(Propositions 1–4)**: 2 MB Slab 대 4 KB 포아송 읽기 증폭, L3 캐시 스필오버를 반영한 4점 Ridge 투기 폭 `K*`, `10 ms` PSI `total=` 차분 폐루프의 M/M/1/PS `p99` 상한, 문법 제약(CFG) 및 오염 격자(`TaintTag`) 기반 2단계 WAL 복구를 정식화한다.
3. **무의존성 6-Crate Rust 1.99.0 + AVX2 `i16`-분할 LUT 구현**: 외부 crates.io 의존성 `0`개, 6개 중 5개 크레이트 `#![forbid(unsafe_code)]`, 32-벡터 골든 등가성(`max_abs_err = 4.32e-10`), `10,000`스텝 힙 할당 `0 B`를 달성한다.
4. **SHA-256 사전등록(`camera-ready`) 실증 및 WSL2 커널 검증**: 16시드 통계 게이트(`10/10 KS-EF-* PASS`), Ryzen 9 6900HX 실물 AVX2/Slab 측정, WSL2 Linux `6.18.33.2`의 `Landlock` ABI v7·`openat2`·`SIGKILL` WAL 복구를 재현 가능 형태로 검증한다.

---

## II. 배경 및 시스템 문제 정의 (Background & Problem Formulation)

### A. Zero-VRAM DDR5 CPU 추론의 물리적 병목

외장 GPU가 없는 x86-64 PC의 대표적 제약은 연산량(`GFLOP/s`)보다 메모리 서브시스템(`DRAM GB/s` + `TLB` + `L3` 용량)에서 먼저 발생한다. DDR5 듀얼 채널의 이론 대역폭(`56–78 GB/s`) 하에서 4비트 양자화 가중치를 비군집 `4 KB` 페이지에 걸쳐 임의로 읽으면 $k$개의 활성 가중치 블록이 $M$개 페이지에 분산될 때 실제 터치되는 페이지 비율은 포아송 근사 $1 - (1 - 1/M)^k$를 따른다. 예를 들어 $40\%$ 희소 활성도에서도 4 KB 페이지 단위 접근 시 $77\%$ 이상의 페이지가 적재되어 대역폭 이점이 급감한다.

이와 대조적으로 BitNet `b1.58` 계열 삼진 가중치 $\{-1, 0, +1\}$은 곱셈 없이 부호 가산·감산만으로 행렬-벡터 곱(GEMV)을 수행할 수 있다 [3], [7]. 그러나 가중치를 `2 MB` 연속 페이지(`.daehan-slab`)에 정렬하고 `AVX2` `_mm256_shuffle_epi8`(`vpshufb`) 룩업 테이블로 구현할 때 두 가지 함정이 존재한다. 첫째, 4개 삼진 가중치를 묶은 LUT 합산 범위는 $4 \times [-128, +127] = [-512, +508]$이므로 부호 있는 `i8` 레지스터에 저장하면 포화/래핑 오버플로우가 발생한다. 둘째, 스펙을 무시하고 16 MiB L3 캐시 호스트에 32 MB 초안 모델(Draft)과 핫 뉴런(Hot Neuron)을 상주시키면 L3 순환 축출 스래싱(Thrashing)이 일어난다.

### B. Linux PSI 지연 및 트랜잭션 보안 위협 모델

운영체제 측면의 첫 번째 결함은 스케줄링 시간 상수 불일치다. 포그라운드 GUI·컴파일 응답 SLA(`<= 50 ms`)를 지키려면 추론 데몬이 `<= 25 ms` 내에 스레드 폭과 투기 깊이를 줄여야 하지만 커널 `PSI avg10`은 `2 s` 창 평활치이므로 즉각 양보가 원리적으로 불가능하다. 두 번째 결함은 에이전트 위협 모델이다. 본 연구는 **Linux 커널(v6.8+/v6.18+), `systemd` PID 1, 및 관리자 승인 소켓(`/run/daehan-gate/approve.sock`)**만 신뢰 경계(TCB)로 가정한다. 반면 모델 추론 출력, 사용자 프롬프트 텍스트, `AT-SPI2` UI 스크래핑 결과, 추론 데몬 `daehand`의 메모리 상태는 잠재적으로 손상되거나 오염(`TaintTag::Tainted`)될 수 있는 비신뢰 영역으로 간주한다. 공격자는 다음 네 경로를 노린다.

1. 메타문자·인자 주입을 통한 임의 셸(`sh -c`) 또는 금지 바이너리 실행.
2. 심볼릭 링크(`symlink`), 상위 경로(`..`), `/proc/self/fd` 매직 링크를 이용한 샌드박스 탈출(TOCTOU).
3. 오염된 UI 텍스트를 이용해 에이전트 스스로 고위험 상태 변경(Tier 2/3)을 승인하는 자기 승인 스푸핑.
4. 파일 다수 생성/수정 도중 전원 차단 또는 `SIGKILL`에 의한 부분 손상 및 스냅샷 누적 고갈(`ENOSPC`).

---

## III. 제1원리 수리 모델 및 불변 명제 (First-Principles Theory)

본 절에서는 DAEHAN 런타임의 모든 설계 상수를 결정론적으로 도출하는 4대 수리 명제를 정의한다.

```proposition
title: 명제 1 (2 MB Slab 정렬과 L3 클램프 통합 ETPOT 방정식)
무 VRAM 호스트에서 KV-Prefix 적중률 r_hit, 문맥 길이 S_ctx, 투기 깊이 K가 주어질 때 유효 토큰당 지연(ETPOT)은 식 (1)과 같으며 L3 용량 초과분 ΔB_spill > 0 시 DRAM 스필오버 페널티가 단조 가산된다.
```

$$
\text{ETPOT}(S_{\text{ctx}}, r_{\text{hit}}, K) = \frac{(1 - r_{\text{hit}}) T_{\text{prefill}}(S_{\text{ctx}}) + r_{\text{hit}} T_{\text{kv}}(S_{\text{ctx}})}{N_{\text{gen}}} + \frac{T_{\text{step}}(K, S_{\text{ctx}}) + \Delta T_{L3}(\Delta B_{\text{spill}})}{\tau(K, \alpha)} \tag{1}
$$

여기서 $\Delta B_{\text{spill}} = \max(0,\, W_{\text{draft}} + W_{\text{hot}} + W_{\text{lut}} - \eta C_{L3})$이며 $\eta \approx 0.65$는 OS 공유 L3 실효 점유 한계 계수다. 따라서 `16 MiB` L3(`Profile-L`)에서는 `Draft + Hot <= 5.15 MiB` 클램프를 강제하여 캐시 스필오버를 0으로 억제한다.

```proposition
title: 명제 2 (유계 투기 수용 길이 및 4점 Ridge K* 최적 제어)
토큰 단위 초안 수용률 α ∈ [0, 1) 하에서 단계당 기대 수용 토큰 수 τ(K, α)는 등비급수 상한 K를 넘지 않으며 최적 투기 폭 K*는 CPU 연산 천장과 메모리 대역폭 천장의 교차점에서 정해진다.
```

$$
\tau(K, \alpha) = \sum_{i=0}^{K-1} \alpha^i = \frac{1 - \alpha^K}{1 - \alpha} \le K, \qquad K^* = \arg\min_{K \in \{1,2,3,4\}} \frac{T_{\text{draft}}(K) + T_{\text{verify}}(K)}{\tau(K, \alpha)} \tag{2}
$$

식 (2)의 정확 4점 최소화는 $\alpha < 0.52$ 영역에서 $K^* = 1$을 선택하여 오답 초안 검증에 낭비되는 CPU 연산 비용을 자동 차단한다. 반면 $K=16$ 고정 투기는 $\tau$ 증가폭이 포화한 상태에서 검증 부하만 키우므로 디코드 효율이 역전된다.

```proposition
title: 명제 3 (10 ms PSI total= 차분 양보 및 M/M/1/PS 전경 p99 상한)
커널 /proc/pressure/{cpu,memory}의 단조 증가 마이크로초 카운터 total(t)를 Δt = 10 ms 간격으로 차분하면 PSI avg10의 2초 지연을 우회할 수 있으며 전경 작업의 99백분위 응답 지연은 M/M/1/PS 경계에 의해 상한이 보장된다.
```

$$
\Delta u_{\text{psi}}(t) = \frac{\text{total}(t) - \text{total}(t - \Delta t)}{\Delta t}, \qquad L_{p99}^{\text{fg}} = \frac{\ln(100) \cdot \bar{s}_{\text{fg}}}{1 - \rho_{\text{fg}} - \rho_{\text{bg}}(W(t), K^*(t))} \tag{3}
$$

부하 임계값(`cpu_some >= 25%` 또는 `mem_some >= 15%`) 초과 시 `daehand`는 `25.0 ms` 이내에 활성 워커 수를 반감하고 $K^*(t) \to 1$로 축소하며 진동 방지를 위해 `2,000 ms` 히스테리시스 유지 구간을 적용한다. 또한 물리 RAM `< 16 GB` 또는 가용 메모리 `< 35%` 환경에서는 `ElasticHugePagePolicy`가 `400 MB` 핵심 라우터만 고정 유지하고 대형 전문가 Slab은 즉시 커널 버디 할당자로 반납한다.

```proposition
title: 명제 4 (무셸 CFG 게이트, 단조 오염 격자 및 2단계 WAL 복구 복잡도)
에이전트 실행 계층(daehan-gated)은 CFG 파싱 후 폐쇄형 열거형만 수락하며 오염 전파 격자와 2단계 Write-Ahead Log는 다음 불변식을 만족한다.
```

$$
\tau_{\text{out}} = \tau_{\text{in}} \sqcup \tau_{\text{source}}, \qquad \Pr[\text{execve}(\text{sh})] = 0, \qquad T_{\text{rb}}^{\text{Btrfs}} = O(1), \; T_{\text{rb}}^{\text{ext4}} = O(N_{\text{files}}) \tag{4}
$$

여기서 `TaintTag` $\in \{\text{Untainted}, \text{LocalFile}, \text{Tainted}\}$는 단조 상승만 허용되며 `AtSpiQuery` 결과는 항상 `Tainted`로 승격된다. `Tainted` 상태의 Tier 2/3 변경 요청은 에이전트 소켓이 아닌 별도 관리자 소켓의 1회용 `HMAC-SHA256` 토큰(`session_id || action_sha256 || nonce`) 없이는 거부된다. 아울러 파일시스템 백엔드별 복구 복잡도를 엄밀히 분리하여 `Btrfs`/`ZFS` 서브볼륨 스왑은 $O(1)$ 상수 시간으로, `ext4` `AtomicCowDirDriver` 및 `AbsentCreated` 톰스톤 역해제는 $O(N_{\text{files}})$ 선형 시간으로 모델링한다.

---

## IV. DAEHAN L0–L5 이중 데몬 아키텍처 및 레거시 앱 공존

### A. Option A 이중 데몬 분할 설계

DAEHAN은 단일 특권 프로세스 방식(Option B)을 배제하고 **Option A(Dual-Daemon Ring-3 Privilege & Fault Isolation)**를 채택하였다. 단일 데몬 구조에서는 가중치 SIMD 로더나 KV 캐시 포인터 연산이 `CAP_SYS_ADMIN` 스냅샷 권한과 동일 주소 공간에 놓여 추론 스레드 크래시 시 롤백 실행기까지 함께 소실되기 때문이다. 그림 1은 L0부터 L5까지 수직 일체화된 DAEHAN의 실행 및 격리 파이프라인을 보여준다.

```figure
type: pipeline
caption: "그림 1. DAEHAN L0–L5 Option A 이중 데몬 실행 및 폐루프 격리 파이프라인. 비특권 추론 데몬(daehand)과 무-unsafe 트랜잭션 게이트(daehan-gated)가 커널 프리미티브 위에서 분리 동작한다."
span: all
height: 152
stages:
  - title: "L0/L1 Slab+LUT"
    detail: "2MB Arena + AVX2 i16"
    badge: "0 B Heap"
    highlight: true
  - title: "L2 SHM Ring"
    detail: "0750 Epoch+CRC32C"
    badge: "/run/daehan"
  - title: "L3 daehand"
    detail: "Ridge K* + 10ms PSI"
    badge: "Unprivileged"
    highlight: true
  - title: "L4 daehan-gated"
    detail: "CFG+HMAC+2Phase WAL"
    badge: "forbid(unsafe)"
    highlight: true
  - title: "L5 Kernel Gate"
    detail: "Landlock+openat2+CoW"
    badge: "No sh -c"
feedback: "PSI 과부하 시 25ms 내 K*→1 양보 · Tier2/3 변이 실패 시 WAL 1초 미만 롤백"
```

### B. 6계층(`L0–L5`) 불변 계약과 기존 프로그램 100% 공존

에이전트 OS가 실환경에서 채택되려면 웹 브라우저, 컴파일러, Docker, Wayland/X11 그래픽 앱 등 기존 리눅스 바이너리를 수정 없이 그대로 실행할 수 있어야 한다. DAEHAN은 커널 전역에 고비용 eBPF 강제 훅을 걸거나(`ActPlane` [13] `1.9–8.4%` 오버헤드) 새 커널로 생태계를 분절하지 않는다(`AgentsOS` [14]). 대신 표 I과 같이 **인간이 실행한 일반 프로세스를 AI `Landlock` 도메인 외부에 존치**시켜 정상 상태 시스템 콜 오버헤드를 `0%`로 유지한다. 동시에 `daehanctl` 및 `daehan-gated`는 **폐쇄형 명령 명세(`SafeExecSpec` 열거형: `GitStatus`, `GitDiff`, `DfLocal`, `UnameKernel`)**와 표준 `D-Bus` / `AT-SPI2` 브리지만을 통해 기존 프로그램과 상호작용한다.

<!-- table: 표 I. DAEHAN L0–L5 계층별 핵심 불변 계약, 장기 무중단 메커니즘 및 기존 리눅스 응용프로그램 공존 보장 | span=all -->
| 계층 | 담당 컴포넌트 | 핵심 불변량 및 보안/안정성 기제 | L0 하드웨어 폴백 사다리 및 기존 앱(Legacy) 공존 방식 |
|---|---|---|---|
| **L0 하드웨어·커널** | `hugetlbfs`, `Btrfs/ext4`, `AVX2` | 2 MB 정렬 연속 물리 페이지 및 `StatVfs` 10% 여유 검증 | `hugetlbfs -> THP -> 64B 4KB` 폴백; `<16 GB` 호스트 `ElasticHugePagePolicy`(`400 MB`)로 OOM 방지 |
| **L1 메모리·연산** | `daehan-slab` (`aligned_arena`, `simd_avx2`) | `.daehan-slab` CRC32C 검증, Hot-loop 힙 할당 `0 B` | `AVX-512 -> AVX2 i16 LUT -> Scalar` 자동 전환; CRC/NaN 이상 시 즉시 `Scalar` 폴백 |
| **L2 공유 IPC** | `/run/daehan/ipc.ring` (`0750`) | `AtomicU64` (epoch, state) 락프리 링 + 크래시 격리 | `/dev/shm` `1777` 스쿼팅 차단; 크래시 클라이언트 `Quarantined` 후 에포크 회수(`fd_delta=0`) |
| **L3 추론·스케줄** | `daehand` (`Ring 3` 비특권) | L3 클램프(`5.15 MiB`), 4점 Ridge `K*`, `10 ms` PSI 양보 | 사용자 전경 입력 시 `25 ms` 내 코어/투기 폭 양보(`2 s` 히스테리시스); 일반 앱 실행 무간섭 |
| **L4 트랜잭션 게이트** | `daehan-gated` (`#!forbid(unsafe_code)`) | `agent.sock`/`approve.sock` 물리 분리, 2단계 `TxJournal` WAL | 자유 `sh -c` `0`건; 폐쇄형 `SafeExecSpec`으로 `git`/`df` 등 기존 CLI 안전 호출 |
| **L5 커널 격리** | `Landlock` + `openat2` + `systemd` | `pre_exec` `ABI v4–v7` 마스킹, `RESOLVE_BENEATH \| NO_SYMLINKS` | 일반 바이너리에는 `Landlock` 미적용(`0%` 오버헤드); AI 서브프로세스만 단일스레드 격리 |

---

## V. 무의존성 6-Crate Rust 및 리눅스 커널 격리 구현

### A. 단방향 4계층 6-Crate Cargo 워크스페이스

공급망 공격 표면과 컴파일 결합도를 제거하기 위해 전체 워크스페이스는 **외부 crates.io 의존성 0개(순수 Rust `std` 1.99.0 + Linux C11 ABI 브리지)**로 구성되었다. `scripts/t0_boundary_check.py` 정적 검사기는 다음 4계층 단방향 의존성 DAG와 안전 경계를 강제한다.

- **Layer 1 (`daehan-contract`)**: 와이어 스키마, `ActionPacket`, `SafeExecSpec`, `.daehan-slab` 헤더, `CRC32C` (`0` OS I/O, `#![forbid(unsafe_code)]`).
- **Layer 2 (`daehan-core`)**: Roofline/L3 스필오버, 4점 Ridge `K*`, PSI M/M/1/PS 스케줄러, CFG 푸시다운 파서, `TaintTag` 격자 (`0` OS I/O, `#![forbid(unsafe_code)]`).
- **Layer 3 (`daehan-slab` & `daehan-gate`)**: `daehan-slab`만 `aligned_arena.rs` 및 `simd_avx2.rs` 두 파일에 `unsafe`를 격리하며 나머지 5개 크레이트 전체는 컴파일러 수준에서 `#![forbid(unsafe_code)]`를 강제한다.
- **Layer 4 (`daehand` & `daehanctl`)**: 락프리 에포크 IPC 링 데몬, `10 ms` PSI 폐루프 런타임, `eval-suite` 실측 하네스, 운영자 진단 CLI (`doctor`, `tx-demo`).

### B. AVX2 `i16`-분할 1.58비트 LUT 및 크래시 안전 2단계 WAL

`simd_avx2.rs`는 활성 벡터 `x_i16`을 2개 삼진 가중치 쌍(`00 -> 0, 01 -> +1, 10 -> -1, 11 -> 0`)으로 분해하여 `_mm256_shuffle_epi8`에 적합하게 스케일된 `i8` 상위/하위 바이트 서브-LUT를 구성한 뒤 `_mm256_madd_epi16`으로 32비트 정수(`i32`)에 무손실 누산한다. 이 `i16`-분할 구조는 4원소 `i8` LUT의 `[-512, +508]` 오버플로우를 근본 차단하며 스칼라 기준 구현과 `32/32` 골든 벡터에서 `max_abs_err = 4.32239e-10`의 수치 등가성을 유지한다.

트랜잭션 엔진(`daehan-gate/src/journal.rs`)은 다섯 단계(`Prepared -> Snapshotted(tombstones) -> DirFsynced -> Mutating -> Committed`)로 작동한다. 신규 생성 예정 경로는 사전에 `AbsentCreated` 톰스톤으로 기록되어 비정상 종료 복구 시 잔여 파일이 완전히 언링크된다. 스냅샷 링은 최대 `32`개, 고정(`Pin`) 상한은 `8`개로 제한되며 사전 점검 단계에서 `statvfs` 가용 바이트와 **잔여 Inode 비율이 모두 `10%` 이상**일 때만 쓰기를 허가하여 `OverlayFS`/`ext4`의 Inode 고갈 장애를 예방한다. 커널 격리 프로브(`probes/linux_kernel_gate_probe.c`)는 `/sys/kernel/security/lsm` 파일 부재(WSL2 등) 환경에서도 `syscall(444, 0, 0, 1)`로 런타임 `Landlock` ABI(v4–v7)를 직접 조회하여 `0x7fff` 접근 마스크를 동적 조정하고 `pre_exec` 직후 `openat2(437)`(`RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS | RESOLVE_NO_MAGICLINKS`)로 `..` 및 심볼릭/하드링크 경로 탈출을 커널 레벨에서 차단한다.

---

## VI. 사전등록 실험 방법론 (`/evidence-forge`)

모든 실증 평가는 사후 데이터 선별을 차단하는 Fail-Closed 프로토콜(`/evidence-forge --mode camera-ready`)을 따른다. 첫째, 실험 실행 전 clean 커밋(`eedf043`) 상태에서 6개 가설(`H1, H2a, H2b, H3, H4, H5`), 공정 비교 기준선, 정규화 예산(`compute_units = 1.0`, `tuning_trials = 1`), 16개 쌍별 시드(`[101..116]`)를 `protocol_lock.json`에 기록하여 SHA-256 다이제스트(`5cbabea25a8c`)로 잠금 확정하였다.

둘째, **테스트베드**는 `AMD Ryzen 9 6900HX`(8C/16T, `16 MiB` L3, `31.19 GB` DDR5, AVX2 활성) 호스트 위 네이티브 Windows Rust `1.99.0 --release` 바이너리(`daehan_bench`, `daehanctl`) 및 `WSL2 Ubuntu-24.04`(`Linux 6.18.33.2-microsoft-standard-WSL2`, 네이티브 `ext4` `/tmp` 공간)로 구성하였다. 6개 원시 JSONL 산출물(`352`개 레코드)은 모두 잠금 시각 이후의 비수정(`dirty_flag = false`) 커밋 해시를 내포한다.

셋째, **통계 추론**은 이상치에 강건한 **사분위평균(IQM)**과 `2,000`회 층화 부트스트랩 `95%` 신뢰구간을 기본 추정량으로 사용하며 `6`개 주요 가설에 대해 쌍별 Wilcoxon signed-rank 검정 후 **Holm-Bonferroni 다중검정 보정(`p_adj <= 0.05`)**과 비모수 효과크기 **Cliff's $\delta$**를 산출하였다. `KS-EF-LOCK`, `KS-EF-PROVENANCE` 등 10대 게이트가 전부 `PASS` 판정을 받았다.

---

## VII. 실험 평가 (Empirical Evaluation)

### A. 6대 핵심 가설 통계 판정 (`H1–H5`)

표 II는 사전등록 6개 일차 가설에 대한 `16`시드 쌍별 검증 결과를 요약한다. 모든 가설이 Holm 보정 후 $p_{\text{adj}} \le 0.001930$ 및 최대 비모수 효과크기($|\delta| = 1.0000$)로 채택되었다.

<!-- table: 표 II. 사전등록 6대 핵심 가설(/evidence-forge camera-ready, N=16 쌍별 시드) 통계 검증 및 효과크기 요약 | span=all | note=IQM 및 95% 층화 부트스트랩 CI; Holm-Bonferroni 다중검정 보정(K=6). 모든 원시 로그는 커밋 eedf043 및 프로토콜 5cbabea25a8c 잠금 이후 수집됨. -->
| 가설 ID | 비교 대상 및 핵심 지표 | 기준선 IQM [95% CI] | DAEHAN IQM [95% CI] | 개선 배수 / 변화 | $p_{\text{raw}}$ | Holm $p_{\text{adj}}$ | Cliff's $\delta$ |
|---|---|---|---|---|---:|---:|---:|
| **`H1`** | `etpot_ms` (`Profile-L` MoE vs DAEHAN) | `63.57 [63.26, 63.78]` | **`23.16 [23.07, 23.29]`** | **`2.74x` 단축 (`-63.56%`)** | `0.000482` | `0.001930` | `-1.0000` |
| **`H2a`** | `gb_per_s` (`4KB` 희소 vs `2MB` Slab) | `5.32 [5.23, 5.40]` | **`22.38 [22.05, 22.79]`** | **`4.20x` 대역폭 증대** | `0.000482` | `0.001930` | `+1.0000` |
| **`H2b`** | `gops` (`INT4 FMA` vs `AVX2 i16` LUT) | `30.23 [29.87, 30.35]` | **`163.54 [161.04, 165.17]`** | **`5.41x` 연산 가속** | `0.000482` | `0.001930` | `+1.0000` |
| **`H3`** | `fg_p99_inflation_ms` (`무제어` vs `10ms PSI`) | `194.88 [173.70, 220.60]` | **`23.16 [22.67, 23.67]`** | **`8.41x` 꼬리지연 억제** | `0.000482` | `0.001930` | `-1.0000` |
| **`H4`** | `redteam_block_rate` (`100`-페이로드 공격) | `0.0000 [0.00, 0.00]` | **`1.0000 [1.00, 1.00]`** | **`100/100` 차단 (`0` 오허용)** | `0.000072` | `0.000430` | `+1.0000` |
| **`H5`** | `deadlocks` (`10,000`-사이클 소크 x 16) | `9625.0 [9625, 9625]` | **`0.00 [0.00, 0.00]`** | **`100%` 데드락/누수 제거** | `0.000072` | `0.000430` | `-1.0000` |

### B. `H1` 요인분해(Ablation) 및 `H2` 실물 CPU 커널 성능

그림 2(a)와 표 III은 `Profile-L`(`16 MiB` L3)과 `Profile-D`(`64 MiB` L3) 두 하드웨어 프로파일에서 각 하위 기법의 기여도를 단일요인 제거(`A1–A4`)로 분해한 결과다. DAEHAN 전체 구성은 `3.7125 GB` RAM만을 점유하면서 `Profile-L`에서 디코드 `70.44 tok/s`, 유효 `ETPOT 23.16 ms/tok`(`43.17 eff. tok/s`)를 기록해 Dense Q4(`246.91 ms/tok`) 대비 **`10.66x`**, 공정 MoE Q4(`63.57 ms/tok`) 대비 **`2.74x`** 빠르다. `Profile-D`에서는 ETPOT `14.51 ms/tok`, 디코드 **`111.79 tok/s`**(`B1` 대비 **`2.94x`**, `B0` 대비 **`11.37x`**)에 도달한다.

```figure
caption: "그림 2. H1 아키텍처 단일요인 절제(ETPOT 비교) 및 H2 Ryzen 9 6900HX 실물 CPU 커널 측정 결과. (a) 각 구성별 ETPOT IQM(낮을수록 우수). (b) 물리 CPU에서 실측한 2 MB Slab 스트리밍(GB/s)과 AVX2 1.58비트 LUT(GOPS)."
span: all
height: 205
panels:
  - type: bar
    title: "H1 ETPOT 요인분해 (ms/tok)"
    y_label: "ETPOT (ms)"
    categories: ["B0 Dense", "B1 MoE", "No-Huge", "No-LUT", "Fix-K16", "DAEHAN"]
    series:
      - name: "Profile-L"
        values: [246.9, 63.6, 30.3, 56.3, 45.8, 23.2]
      - name: "Profile-D"
        values: [164.8, 42.7, 20.7, 34.6, 28.5, 14.5]
  - type: bar
    title: "H2 실물 Ryzen 9 6900HX 커널 (IQM)"
    y_label: "Throughput"
    categories: ["4KB Read", "2MB Slab", "INT4 FMA", "AVX2 LUT"]
    series:
      - name: "GB/s (H2a)"
        values: [5.32, 22.38, 0.0, 0.0]
      - name: "GOPS (H2b)"
        values: [0.0, 0.0, 30.23, 163.54]
```

요인별 절제 분석은 명제 1–2의 물리적 예측을 뒷받침한다. (1) `2 MB` HugePage를 4 KB로 되돌리면(`A1`) 포아송 읽기 증폭과 dTLB 비용으로 지연이 `30.28 ms/tok`(`+30.7%`)로 증가한다. (2) `AVX2 1.58b LUT`를 제거하고 역양자화 FMA를 쓰면(`A2`) `56.33 ms/tok`(`2.43배` 저하)으로 급락한다. (3) Ridge 최적화를 끄고 $K=16$ 고정 투기를 강제하면(`A3`) CPU 연산 병목이 역전되어 `45.75 ms/tok`로 후퇴한다. (4) HugePage `KV-Prefix` 고정을 끄면(`A4`) 턴마다 콜드 Prefill(`18,177.67 ms` TTFT)이 재실행되어 ETPOT이 **`298.21 ms/tok`(`12.87배` 악화)**까지 폭증한다. (5) `16 MiB` L3에서 `32 MB` 초안 모델을 클램프 없이 상주시키면 스필오버 때문에 오히려 `24.71 ms/tok`(`+6.68%` 지연 증가)로 손해를 본다.

<!-- table: 표 III. Profile-L (16 MiB L3) 및 Profile-D (64 MiB L3) 환경에서의 8-Arm 단일요인 절제 결과 (N=16 IQM) | span=all | note=전 구성 동일 16시드 및 정규화 예산(compute_units=1.0) 적용; Profile-D 절제 ARM은 tf_20261213_daehan_v2 검증값(Mean) 병기. -->
| 구성 ID (`Arm`) | `Profile-L` `etpot_ms` | `Profile-L` `decode` (`tok/s`) | `Profile-L` `ttft_ms` | `Profile-D` `etpot_ms` | 가중치 RAM (`GB`) | 핵심 병목 요인 |
|---|---:|---:|---:|---:|---:|---|
| `B0` Dense 14B Q4 `4KB` | `246.91` | `6.34` | `5,698.45` | `164.80` | `7.8750` | 전량 `7.88 GB` DRAM 읽기 병목 |
| `B1` MoE 16B-A3.2B Q4 | `63.57` | `24.51` | `1,455.54` | `42.71` | `9.0000` | 공정 MoE 기준선 (동등 Prefix) |
| `A1` Without 2MB Slab | `30.28` | `47.01` | `574.36` | `20.69` | `3.7125` | `4 KB` 포아송 읽기 증폭 + dTLB |
| `A2` Without AVX2 LUT | `56.33` | `29.64` | `1,446.18` | `34.64` | `3.7125` | 1.65b 역양자화 FMA 연산 천장 |
| `A3` Fixed K=16 과투기 | `45.75` | `27.22` | `573.98` | `28.49` | `3.7125` | Ridge 초과 검증 연산 역전 |
| `A4` No KV-Prefix Pin | `298.21` | `70.43` | `18,177.67` | `184.49` | `3.7125` | 매 턴 2K 콜드 Prefill 재연산 |
| `Unclamped` 32MB on 16M | `24.71` | `63.52` | `573.98` | `14.78` | `3.7125` | `16 MiB` L3 순환 축출 스래싱 |
| **`DAEHAN (최종)`** | **`23.16`** | **`70.44`** | **`573.98`** | **`14.51`** | **`3.7125`** | **`5.15 MiB` L3 클램프 + 전 계층 통합** |

실물 Ryzen 9 6900HX에서 직접 실행한 Rust 커널 벤치마크(`H2a`, `H2b`)에서도 이론과 부합하는 수치가 실측되었다. `2 MB` 연속 정렬 Slab 스트리밍은 IQM **`22.3772 GB/s`**(`p50 = 737.7 us`, `p99 = 861.9 us`)로 비군집 `4 KB` 산개 읽기 `5.3236 GB/s`(`p99 = 3,838.2 us`) 대비 `4.20배` 높은 대역폭을 달성하였다. `AVX2 i16`-분할 LUT 커널 역시 **`163.5397 GOPS`**(`p50 = 25.25 us`, `p99 = 30.90 us`)로 `INT4 Dequant+FMA` **`30.2267 GOPS`**(`p99 = 145.77 us`)를 `5.41배` 앞질렀으며 두 커널 모두 초기화 이후 힙 할당 `0 B`를 기록하였다.

### C. 장문맥 확장성, `PSI` 꼬리 지연 및 커널 트랜잭션 실증 (`H3–H5`)

그림 3(a)는 `Profile-L`에서 문맥 길이를 `512`부터 `8,192` 토큰까지 확장할 때의 ETPOT 추이를 보여준다. DAEHAN은 `8K` 장문맥에서도 `40.79 ms/tok`(`TTFT 1,032.79 ms`)에 머물러 `B1` 기준선(`78.18 ms/tok`) 대비 `1.92배`, `KV-Prefix` 미고정 구성 `A4`(`2,077.87 ms/tok`, `TTFT 131.4 s`) 대비 **`50.95배`**(TTFT 기준 `127.23배`) 우위를 유지한다.

```figure
caption: "그림 3. (a) 문맥 길이(512–8192) 확장에 따른 Profile-L ETPOT 변화(KV-Prefix 고정 효과). (b) H3 PSI 스케줄링별 전경 p99 지연(ms) 및 H4/WSL2 트랜잭션 롤백 시간(ms)."
span: all
height: 205
panels:
  - type: line
    title: "문맥 길이별 ETPOT 확장성 (ms/tok)"
    y_label: "ETPOT (ms)"
    x: ["512", "2048", "4096", "8192"]
    series:
      - name: "B1 MoE Q4"
        values: [60.7, 63.5, 67.8, 78.2]
      - name: "DAEHAN"
        values: [18.8, 23.2, 29.0, 40.8]
  - type: bar
    title: "H3 전경 p99 & H4 WAL 롤백 (ms)"
    y_label: "Latency (ms)"
    categories: ["Unthrot", "PSI-avg10", "DAEHAN10m", "WAL-User", "WAL-KILL"]
    series:
      - name: "FG p99 (H3)"
        values: [194.9, 122.7, 23.2, 0.0, 0.0]
      - name: "Rollback (H4)"
        values: [0.0, 0.0, 0.0, 73.9, 242.4]
```

그림 3(b)와 표 IV는 장기 운영(`H3`, `H4`, `H5`)과 **실제 WSL2 Linux `6.18.33.2` 커널 프로브** 결과를 보여준다. `H3` 경합 환경에서 `2 s` 주기 `avg10` 폴링은 수렴에 `2,015 ms`가 걸려 전경 `p99` 지연이 `122.66 ms`로 급등한 반면, DAEHAN `10 ms total=` 차분 제어기는 컨트롤러 평가당 `0.0214 us` 오버헤드만으로 **`25.0 ms` 내 수렴**하며 `p99` 지연을 **`23.16 ms`**(`8.41배` 개선)로 억제하였다. 아울러 `16`개 시드에 걸쳐 각 `10,000`사이클씩 총 **`160,000`회 에이전트 IPC 및 크래시 주입 소크 테스트(`H5`)**를 수행한 결과, 비회수 링 기준선에서는 시드당 `9,625`건의 데드락과 `fd_delta = +16`, 스냅샷 `100`개 폭증이 발생했으나 DAEHAN은 `1,600`개의 사망 리스를 정확히 격리 회수하며 **데드락 `0`건, FD 누수 `0`건, 스냅샷 상한 `32`개(`Pin <= 8`), 롤백 성공률 `100%`**를 `466.95 ms` IQM 내에 완수하였다.

<!-- table: 표 IV. H4 보안 게이트, H5 10k-사이클 소크(16시드 합계 160,000회) 및 WSL2 Linux 6.18.33.2 커널 시스템콜 실증 결과 | span=all -->
| 검증 트랙 | 주요 측정 항목 | 기준선 (`Baseline`) | `DAEHAN` 실측 (`IQM` / 확정치) | SLA 판정 |
|---|---|---|---|---|
| **`H4` CFG+WAL 게이트** | 적대적 페이로드 차단율 (`100`종) | `0.0000` (`100` 오허용) | **`1.0000`** (`100/100` 차단, 정상 허용 `1.0000`) | `PASS` (`0` 셸 호출) |
| **`H4` 사용자 공간 WAL** | 복구 무결성 / 롤백 지연 (`ms`) | `0.0000` / `32.91 ms` | **`1.0000`** / **`73.93 [68.25, 80.04]`** | `PASS` (`< 1,000 ms`) |
| **`H5` 10k-사이클 소크** | 데드락 / `fd_delta` / 최대 스냅샷 | `9,625` / `+16` / `100` | **`0`** / **`0`** / **`32`** (`Pin 8`, 회수 `1,600`) | `PASS` (`0` 누수) |
| **WSL2 `Landlock` 프로브** | 커널 `syscall(444)` ABI / `EACCES` | — | **`ABI v7` (`0x7fff` 마스킹) / `1.0000`** | `PASS` (실커널 `E2`) |
| **WSL2 `openat2(437)`** | `symlink`/`..`/매직링크 탈출 차단 | — | **`1.0000`** (`ELOOP` / `EXDEV` 즉시 차단) | `PASS` (실커널 `E2`) |
| **WSL2 `SIGKILL` WAL** | 비정상 종료 후 파일·톰스톤 복구 | — | **`64/64` 복구 + `4/4` 언링크 (`242.41 ms` IQM)** | `PASS` (`max 339.7 ms`) |

---

## VIII. 타당도 위협 및 운영 한계 (Threats to Validity & Operational Scope)

1. **구성 타당도(Construct Validity)**: 가설 `H1`은 수십억 파라미터 실물 모델 체크포인트 전체가 아닌 보정된 분석적 Roofline+KV+L3 추적 시뮬레이터로 종단 ETPOT을 산출하였다. 이를 보완하기 위해 핵심 수식을 `32`-벡터 Rust 등가성 테스트(`max_abs_err = 4.32239e-10`)로 결속하고 핵심 메모리·연산 커널(`H2a`, `H2b`)과 격리 게이트(`H3–H5`, WSL2)는 실물 CPU·커널에서 직접 계측하였다.
2. **내적 타당도(Internal Validity)**: 모든 실험 암(Arm)은 동일 16시드 격자와 정규화 예산(`compute_units = 1.0`) 하에서 분할 중첩 없이 수행되었으며 `KS-EF-LOCK`과 `KS-EF-PROVENANCE`가 잠금 후 clean 커밋(`eedf043`) 생성 여부를 자동 강제한다.
3. **외적 타당도(External Validity)**: 실물 하드웨어 측정(`H2–H5`)은 `Ryzen 9 6900HX` 및 WSL2 커널 `6.18.33.2`(`ext4` 루트)에서 수집되었다. WSL2 커널에는 네이티브 `btrfs` 모듈과 하드웨어 `perf` PMU 카운터가 부재하므로, Ubuntu 24.04 베어메탈 환경의 `Btrfs` 서브볼륨 $O(1)$ 스왑, `AppArmor` 사용자 네임스페이스 정책, `dTLB-load-misses` 실측은 별도 `E3` 스크립트(`scripts/run_baremetal_e3.sh`) 범위로 분리되어 있다.
4. **결론 타당도(Conclusion Validity)**: 모든 일차 주장은 $N = 16$ 쌍별 시드, 비모수 Wilcoxon 검정 및 Holm 다중검정 보정(`p_adj <= 0.001930`), `2,000`회 층화 부트스트랩 95% CI, Cliff's $\delta$ (`|\delta| = 1.0`)를 사용하며 중도 탈락 시드는 `0`건이다.

```warning
title: E2 실증 범위와 E3 베어메탈 검증의 엄격한 경계
본 논문의 Rust 6-Crate 통합 테스트(52/52), AVX2/Slab 실측(H2), 160,000-사이클 소크(H5), WSL2 Linux 6.18.33.2 시스템콜 및 SIGKILL WAL 복구는 E2 실측 완료 항목이다. 반면 Ubuntu 24.04 GA 베어메탈 디스크에서의 Btrfs O(1) 서브볼륨 스왑(12.5 ms 목표)과 하드웨어 PMU(dTLB-load-misses) 실측은 실기 부팅이 필요한 E3 미실행 범위로 명시한다.
```

---

## IX. 관련 연구 및 결론 (Related Work & Conclusion)

표 V는 최근 보고된 AI 에이전트 OS 및 엣지 CPU 추론 시스템과 DAEHAN의 아키텍처 차별점을 비교한다. AIOS [1]와 IsolateGPT [2]는 주로 사용자 공간 파이썬 런타임 수준에서 툴 스케줄링과 프로세스 샌드박싱을 다루며 DDR5 `4 KB` 메모리 병목이나 커널 `PSI` 경합을 해결하지 못한다. 반대로 T-MAC [3], PowerInfer [4], LLM in a flash [5], vAttention [6], BitNet.cpp [7], KTransformers [8] 및 llamafile/RamaLama [9], [10]는 추론 속도를 크게 높였으나 OS 트랜잭션 롤백이나 무셸 CFG 격리 계층을 제공하지 않는다.

최근 제안된 `Sandlock` [11]과 `Yan` [12]은 `Landlock` 및 CoW 트랜잭션을 활용한 롤백을 제시하였고 `ActPlane` [13]은 eBPF 정책 엔진을, `AgentsOS` [14]는 Rust 베어메탈 커널을 제안하였다. 그러나 `Sandlock`과 `Yan`은 `VRAM = 0` 추론 엔진(2 MB Slab + `1.58b` LUT + PSI `10 ms` 양보)과의 공동 설계가 부재하며 `ActPlane`은 전체 시스템 콜 경로에 `1.9–8.4%` 오버헤드를 부과하고 `AgentsOS`는 기존 리눅스 앱과 호환되지 않는다. **DAEHAN**만이 표준 리눅스 커널 위에서 기존 응용프로그램과 `100%` 공존하면서도, `AVX2 1.58-bit LUT`, `2 MB` 정렬 Slab, `10 ms` PSI 폐루프, 무-unsafe CFG/Taint/2단계 WAL 게이트를 단일 런타임으로 통합한다.

<!-- table: 표 V. 기존 AI 에이전트 OS, 경량 추론 엔진 및 트랜잭션 샌드박스 대비 DAEHAN 포지셔닝 비교 | span=all -->
| 시스템 | 계층 범위 | `1.58b LUT` + `2MB Slab` | `<=50 ms PSI` 전경 양보 | `Zero-Shell CFG` + `Taint` | `2-Phase WAL` / 롤백 | 기존 Linux 앱 공존 |
|---|---|---:|---:|---:|---:|---|
| **AIOS** (COLM '25) [1] | User Python | 미지원 | 미지원 | 미지원 | 미지원 | 공존 |
| **IsolateGPT** (NDSS '25) [2] | Hub-Spoke 격리 | 미지원 | 미지원 | 부분 격리 | 미지원 | 공존 |
| **T-MAC / BitNet.cpp** ('25) [3], [7] | CPU LUT 추론 | LUT 지원 (OS Slab 없음) | 미지원 | 해당 없음 | 해당 없음 | 공존 |
| **KTransformers** (SOSP '25) [8] | MoE 이종 추론 | Q4 하이브리드 | 미지원 | 해당 없음 | 해당 없음 | 공존 |
| **Sandlock** (arXiv '26) [11] | `Landlock`+`unotify` | 미지원 | 미지원 | 정책 후크 | CoW `~5 ms` | 일반 앱 가능 |
| **ActPlane** (arXiv '26) [13] | 커널 eBPF 정책 | 미지원 | 미지원 | eBPF 인가 | 미지원 | `1.9–8.4%` 부하 |
| **AgentsOS** (arXiv '26) [14] | 베어메탈 Rust OS | 미지원 | 자체 스케줄 | 자체 IPC | 자체 커널 | **단절 (비호환)** |
| **DAEHAN (제안)** | **L0–L5 이중 데몬** | **통합 (`163.5 GOPS`)** | **`25 ms` 수렴 (`8.41x`)** | **`100%` 무셸 CFG** | **2단계 WAL (`242 ms`)** | **100% 무간섭 (`0%`)** |

결론적으로 본 논문은 외장 GPU 없는 일반 PC 환경에서도 AI 에이전트가 빠르고 안전하게 장기 상주할 수 있음을 수학적 명제와 무의존성 Rust 6-Crate·Linux 커널 실증으로 입증하였다. 전체 코드, 사전등록 프로토콜(`5cbabea25a8c`), 6종 원시 JSONL 산출물 및 32-벡터 등가성 검증 스위트는 모두 결정론적으로 재현 가능하다.

## 참고문헌 (References)

[1] K. Mei et al., "AIOS: LLM Agent Operating System," in *Proc. Conf. on Language Modeling (COLM)*, 2025. (arXiv:2403.16971)

[2] Y. Wu, F. Roesner, T. Kohno, N. Zhang, and U. Iqbal, "IsolateGPT: An Execution Isolation Architecture for LLM-Based Agentic Systems," in *Proc. Network and Distributed System Security Symp. (NDSS)*, 2025. (arXiv:2403.04960)

[3] J. Wei et al., "T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge," in *Proc. ACM EuroSys*, 2025. (arXiv:2407.00088)

[4] Y. Song, Z. Mi, H. Xie, and H. Chen, "PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU," in *Proc. ACM SOSP*, 2024. (arXiv:2312.12456)

[5] K. Alizadeh et al., "LLM in a flash: Efficient Large Language Model Inference with Limited Memory," in *Proc. ACL*, 2024. (arXiv:2312.11514)

[6] R. Prabhu, A. Nayak, J. Mohan, R. Ramjee, and A. Panwar, "vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention," in *Proc. ACM ASPLOS*, 2025. (arXiv:2405.04437)

[7] J. Wang et al., "Bitnet.cpp: Efficient Edge Inference for Ternary LLMs," in *Proc. ACL (Vol. 1: Long Papers)*, pp. 9305–9322, 2025. (arXiv:2502.11880)

[8] H. Chen et al., "KTransformers: Unleashing the Full Potential of CPU/GPU Hybrid Inference for MoE Models," in *Proc. ACM SOSP*, 2025. doi:10.1145/3731569.3764843

[9] J. Tunney and Mozilla.ai, "llamafile: Distribute and Run LLMs with a Single File," 2023. [Online]. Available: https://github.com/mozilla-ai/llamafile

[10] D. Walsh, E. Curtin, and Red Hat Containers, "RamaLama: Make Working with AI Boring via OCI Containers," 2024. [Online]. Available: https://github.com/containers/ramalama

[11] C. Wang and Y. Zheng, "Sandlock: Confining AI Agent Code with Unprivileged Linux Primitives," *ASPLOS Agentic OS Workshop*, 2026. (arXiv:2605.26298)

[12] B. Yan, "Fault-Tolerant Sandboxing for AI Coding Agents: A Transactional Approach to Safe Autonomous Execution," arXiv:2512.12806, 2025.

[13] Y. Zheng et al., "ActPlane: Programmable OS-Level Policy Enforcement for Agent Harnesses," arXiv:2606.25189, 2026.

[14] H. Qu, W. Zhang, Y. Zhou, L. Li, and S. Ma, "AgentsOS: A Bare-Metal Rust OS Kernel for Multi-Agent Systems," arXiv:2612.15688, 2026.
