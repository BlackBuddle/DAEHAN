---
style: ieee
masthead_left: "SYSTEMS ARCHITECTURE & OS CO-DESIGN PAPER · 2026"
masthead_right: "POLYFORM-NONCOMMERCIAL-1.0.0 · RESEARCH REPORT"
running_left: "DAEHAN v3.6.0: DUAL-REGIME AI-NATIVE LINUX OS"
running_right: "7-CRATE 3-PLANE AIR-GAPPED RUNTIME"
title: "DAEHAN v3.6.0: 이중 레짐 GPU+CPU AI-Native 리눅스 런타임과 3-평면 에어갭 OS"
subtitle: "Dual-Regime (Zero-VRAM Native-CPU & 12 GiB Bounded-VRAM Heterogeneous GPU+CPU) 7-Crate AI-Native Linux Runtime with Planar RHT_INT8 32K KV, Q24.40 Determinism, Elastic Desktop Coexistence, and Crash-Consistent Zero-Shell Isolation"
authors: "BlackBuddle Systems Architecture Group"
affiliations: "DAEHAN OS Research Project · Repository: github.com/BlackBuddle/DAEHAN · 2026-12-30"
abstract: "자율 AI 에이전트를 개인 워크스테이션과 노트북에서 상시 OS 서비스로 운용하려면 외장 GPU가 없는 무(無) VRAM 환경(Regime A)과 12 GiB 유계 VRAM 소비자 GPU 환경(Regime B) 모두에서 메모리 벽, 비결정론적 이종 MoE 누산, 데스크톱 자원 기아, 자유 셸(sh -c) 보안 위협을 일괄 해결해야 한다. 본 논문은 7-Crate 4계층 단방향 무의존성 Rust 워크스페이스와 3-평면 에어갭(Plane 1 daehanctl / Plane 2 0 std::net daehand / Plane 3 #![forbid(unsafe_code)] daehan-gated) 구조로 두 레짐을 단일 체계에 통합한 DAEHAN v3.6.0 AI-Native 리눅스 런타임을 제안한다. DAEHAN은 Regime A에서 2 MB hugetlbfs Slab, AVX2 i16 분할 1.65비트 삼진 LUT 및 L3 클램프를 결합하며, Regime B에서는 30L Gated DeltaNet + 10L GQA Planar RHT_INT8 32K KV(1.0156 B/dim, -74.6% 대역폭), Q24.40 0-ULP 캐시 불변 MoE 누산, 온라인 비용비 투기(M ∈ {1,2,4}) + 16K PromptLookup + 1L MTP, ReadOnlyFileMmap 웜 예산(-27.0% RSS), 64 MiB 탄력 VRAM 반납, 0.190 ms VirtWayland/evdev 선점, 20.6–31.0 ms 2단계 TxJournal WAL 및 DHSLEEP1 Layer-39 0.0-드리프트 수면 통합을 단일 폐루프로 결속한다. 사전등록 16시드 검증(5cbabea25a8c) 결과, Regime A(Ryzen 9 6900HX, 16 MiB L3)는 ETPOT 23.16 ms/tok(70.44 tok/s, 공정 MoE 대비 2.74배·Dense Q4 대비 10.66배), 2 MB Slab 22.38 GB/s(4.20배), AVX2 LUT 163.54 GOPS(5.41배), 10 ms PSI 전경 p99 23.16 ms(8.41배), 160,000-사이클 소크 데드락·FD 누수 0건 및 WSL2 SIGKILL WAL 복구 242.41 ms를 입증하였다. 동등 하드웨어 Regime B(RTX 4070 SUPER 12 GiB, i7-11700K AVX-512) 실증에서 DAEHAN v3.6.0은 8배 확장된 32K 문맥으로 M=1 44.50 tok/s(최대 47.74), 멀티턴 SPEC 106.61–124.86 tok/s(100% 무손실 그리디 등가)와 8.33배 빠른 웜 32K TTFT(682.4 ms)를 달성하면서 유휴 여유 VRAM 66.4%(8,150 MiB, 회수 후 8.98 GiB), 활성 여유 12.16%(>=12%), 피크 호스트 RSS 15,667.4 MiB(llama.cpp Fit 대비 -27.0%, Max 대비 -38.6%)를 기록하였다."
keywords: ["AI-Native 리눅스 런타임", "이중 레짐 MoE 추론", "Planar RHT_INT8 32K KV", "Q24.40 결정론", "3-평면 에어갭 격리", "탄력 VRAM·PSI 공존"]
---

## I. 서 론 (Introduction)

대규모 언어 모델(LLM)과 멀티모달 에이전트가 대화형 질의응답을 넘어 코드 수정, GUI 조작, 다중 에이전트 오케스트레이션까지 상시 수행하면서 기존 사용자 공간 셸 래퍼(Wrapper) 기반 추론 스택의 구조적 한계가 뚜렷해지고 있다 [1], [2]. 현실의 로컬 컴퓨팅 환경은 두 가지 대표 레짐으로 양분된다. 하나는 외장 GPU가 없는 일반 DDR5 노트북 및 데스크톱의 **무 VRAM 레짐(Regime A: VRAM = 0 GB)**이며, 다른 하나는 `12 GiB` 소비자 GPU 위에서 `35B`급 희소 MoE 하이브리드 모델(`40L×256E`, `30L Gated DeltaNet + 10L GQA`)과 데스크톱 컴포지터·개발 도구를 함께 구동하는 **유계 VRAM 이종 레짐(Regime B: 12 GiB Bounded-VRAM)**이다.

두 레짐에서 상용 수준의 자율 에이전트를 24시간 상시 OS 서비스로 운용하려면 네 가지 물리적·보안 장벽을 동시에 해결해야 한다.

첫 번째 장벽은 **메모리 대역폭 증폭과 VRAM 용량 벽**이다. Regime A에서 `4 KB` `mmap`으로 가중치를 역양자화-누산(Dequantize-FMA)하면 포아송 페이지 읽기 증폭과 dTLB 미스로 DDR5 대역폭이 고갈된다 [3], [4]. Regime B에서는 `20 GB`를 넘는 MoE 가중치와 `32K` 장문맥 `F32` KV 캐시가 `12 GiB` VRAM을 초과하여 정적 오프로딩(`llama.cpp -ot Fit/Max`)이 유휴 상태에도 `10.3–11.4 GiB` VRAM을 24시간 점유하고 호스트 RSS를 `21.5–25.5 GiB`까지 팽창시킨다 [8], [9].

두 번째 장벽은 **이종 MoE 누산 비결정론과 정적 투기 역전**이다. GPU 캐시 적중 여부와 CPU 오프로드 배치 순서에 따라 부동소수점 덧셈 결합 순서가 바뀌면 동일 입력에서도 토큰 분기가 발생한다. 또한 고정 깊이 투기 디코딩은 수용률 $\alpha$가 낮은 구간에서 검증 연산 비용이 역전되어 단일 토큰 디코드보다 느려진다.

세 번째 장벽은 **전경 데스크톱 기아(Foreground Starvation)**이다. 리눅스 `PSI avg10`은 `2 s` 창 평활 지표이므로 사용자 입력이나 창 전환 직후 수백 밀리초 동안 CPU·메모리 경합이 방치된다. 아울러 `Max` 오프로딩은 데스크톱 여유 VRAM을 `412 MiB`(`3.35%`)까지 고갈시켜 Wayland 컴포지터와 그래픽 응용프로그램을 멈추게 만든다.

네 번째 장벽은 **네트워크 노출 추론 엔진과 무셸 트랜잭션 보안 부재**이다. 추론 엔진이 직접 외부 소켓을 열고 자유 셸(`sh -c`) 호출을 허용하면 프롬프트 인젝션이나 GUI 텍스트 오염 한 번으로 호스트가 장악된다 [2], [13]. 반대로 커널(`Ring 0`)에 추론기를 삽입하거나 새 베어메탈 커널을 도입하면 기존 리눅스 응용 생태계와 단절된다 [16].

본 논문은 두 레짐의 수직 공동 설계를 하나의 `7-Crate` `3-평면 에어갭` 런타임으로 통합한 **DAEHAN v3.6.0**을 제안한다. 본 연구의 핵심 기여는 다섯 가지다.

1. **이중 레짐 통합 및 3-평면 에어갭 아키텍처**: 네트워크 종단(`Plane 1: daehanctl`), `0 std::net` 이종 추론(`Plane 2: daehand`), `#![forbid(unsafe_code)]` 트랜잭션 게이트(`Plane 3: daehan-gated`)를 락프리 공유 메모리 링(`/run/daehan/ipc.ring`, `0750`)으로 분리하고 기존 리눅스 앱과 `0%` 정상 상태 오버헤드로 공존한다.
2. **제1원리 5대 불변 명제(Propositions 1–5)**: `Planar RHT_INT8` `32K` KV 및 `2 MB` Slab ETPOT, `Q24.40` `0`-ULP MoE 누산과 `0`-Spill PTX, 온라인 비용비 투기 `M ∈ {1,2,4}` + `16K` `PromptLookup`, `10 ms PSI`·`64 MiB` 탄력 VRAM·`0.190 ms` 인간 선점, 무셸 CFG·`TaintLattice`·2단계 WAL·`DHSLEEP1` 수면 통합을 수리적으로 정식화한다.
3. **무의존성 `7-Crate` 4계층 단방향 Rust 구현**: 외부 크레이트 `0`개, `5/7` 크레이트 `#![forbid(unsafe_code)]`를 컴파일러 수준에서 강제하며 `daehan-slab`과 `daehan-cortex-gpu`에만 SIMD/CUDA `unsafe`를 격리한다.
4. **이중 레짐 실증(Regime A + Regime B Option P-B+)**: SHA-256 사전등록 `16`시드 Regime A 검증(`10/10 PASS`)과 동등 하드웨어 `12 GiB` Bounded-VRAM Regime B 벤치마크에서 `M=1`, `SPEC`, 유휴 VRAM, 피크 RSS, `32K` 웜/콜드 TTFT를 투명하게 분리 보고한다.
5. **6대 오픈소스 MoE·에이전트 OS 비교 매트릭스**: `KTransformers` [8], `llama.cpp`/`ik_llama.cpp` [9], `PowerInfer`/`PowerInfer-2` [4], [5], `vLLM`/`SGLang` [10], [11], `Ollama` [12], `Sandlock`/`AgentsOS` [13], [16] 대비 DAEHAN v3.6.0의 시스템 위치를 명확히 규명한다.

---

## II. 배경 및 이중 레짐 시스템 문제 정의

### A. 이중 레짐 메모리·대역폭 병목 (`VRAM = 0` vs `12 GiB` VRAM)

Regime A(외장 GPU 부재 DDR5 호스트)의 병목은 연산량보다 메모리 서브시스템(`DRAM GB/s`, `dTLB`, `L3`)에서 먼저 발생한다. 비군집 `4 KB` 페이지 $M$개에 $k$개 활성 가중치 블록이 산재할 때 실제 터치되는 페이지 비율은 포아송 근사 $1 - (1 - 1/M)^k$를 따른다. 삼진 가중치 $\{-1, 0, +1\}$을 `2 MB` 연속 페이지(`.daehan-slab`)에 정렬하고 `AVX2` `vpshufb` LUT로 계산할 때도 두 가지 함정이 나타난다 [3], [7]. 4원소 삼진 합산 범위는 $[-512, +508]$이므로 `i8` 레지스터에 담으면 오버플로우가 발생하며, `16 MiB` L3 호스트에 `32 MB` 초안 모델을 무제한 상주시키면 L3 순환 축출 스래싱이 일어난다.

Regime B(`12 GiB` 소비자 GPU + `31 GiB` 호스트 RAM, `0 B` 스왑)에서는 `35B-A3B`급 하이브리드 MoE 모델(`30L Gated DeltaNet` [17] + `10L GQA`, `40L×256E`)을 `32K` 장문맥으로 운용할 때 세 가지 병목이 겹친다. 첫째, `10L GQA`의 `F32` KV 캐시는 장문맥에서 VRAM과 메모리 대역폭을 급격히 소모한다. 둘째, 정적 레이어 오프로딩은 유휴 구간에도 `10 GiB` 이상을 붙잡아 데스크톱 그래픽 앱을 압박하고, 전체 모델 `mmap` 페이지 폴트는 호스트 RSS를 `21–25 GiB`까지 끌어올린다. 셋째, GPU 상주 전문가와 CPU 스트리밍 전문가의 혼합 배치 시 부동소수점 덧셈 순서가 바뀌어 재현성이 깨진다.

### B. 데스크톱 공존 지연 및 3-평면 위협 모델

운영체제 스케줄링 관점에서 포그라운드 GUI·개발 도구 응답 SLA(`<= 50 ms`)와 인간 입력 선점(`<= 10 ms`)을 지키려면 `2 s` 주기 `PSI avg10`에 의존해서는 안 된다. 또한 에이전트 실행 환경의 신뢰 컴퓨팅 기반(TCB)은 **리눅스 커널(`v6.8+/v6.18+`), `systemd` PID 1, 대역외 관리자 승인 소켓(`/run/daehan-gate/approve.sock`)**으로 한정한다. 외부 API 요청, 프롬프트 문자열, VLM/GUI 스크린샷, 추론 데몬(`daehand`)의 내부 메모리는 모두 오염 가능 영역(`TaintLattice`)으로 취급한다. 공격자는 (1) 추론 엔진의 직접 네트워크 유출, (2) 메타문자 주입을 통한 `sh -c` 실행, (3) 심볼릭 링크·`..`·`/proc/self/fd` 매직 링크를 이용한 TOCTOU 탈출, (4) 오염 텍스트 기반 자기 승인 스푸핑, (5) `SIGKILL`·전원 차단 시 파일시스템 부분 손상 및 Inode 고갈을 노린다.

---

## III. 제1원리 수리 모델 및 5대 불변 명제 (Propositions 1–5)

본 절에서는 DAEHAN v3.6.0의 이중 레짐 실행·결정론·공존·격리·수면 통합 상수를 결정론적으로 규정하는 5대 불변 명제를 정식화한다.

```proposition
title: 명제 1 (Planar RHT_INT8 직교 Walsh-Hadamard KV 캐시 및 2 MB Slab ETPOT)
헤드 차원 D ∈ {64, 128, 256, 512}에 대해 직교 무작위 아다마르 변환 R = D^(-1/2) H_D S를 적용하면 어텐션 내적이 정확히 보존되며, 극단 지수 가드(|x_i| >= 2^119 시 2^-9 스케일링)와 결합된 Planar RHT_INT8은 D=256 기준 1.0156 B/dim(-74.6% 대역폭, 32K 문맥 ~165 MiB)으로 압축된다. 이는 Regime A의 2 MB Slab·L3 클램프 ETPOT 방정식과 통합된다.
```

$$
y = D^{-1/2} H_D S x, \quad ⟨Rq, Rk⟩ = ⟨q, k⟩, \quad \mathrm{ETPOT} = ((1 - r_{\mathrm{hit}}) T_{\mathrm{prefill}} + r_{\mathrm{hit}} T_{\mathrm{kv}}) / N_{\mathrm{gen}} + (T_{\mathrm{step}}(K, S_{\mathrm{ctx}}) + \Delta T_{L3}(\Delta B_{\mathrm{spill}})) / \tau(K, \alpha) \tag{1}
$$

여기서 $S = \mathrm{diag}(\pm 1)$은 결정론적 부호 대각행렬이며, $H_D^T H_D = D I_D$이므로 직교 회전 $R$은 채널별 이상치(Outlier) 에너지를 균등 분산시켜 INT8 양자화 오차를 억제한다 [18]. `D=256`에서 `256 B` 정수 페이로드와 `4 B` `fp32` 스케일을 Planar 구조로 분리 배치하면 `260 / 256 = 1.0156 B/dim`이 되어 `F32`(`4 B/dim`) 대비 KV VRAM과 메모리 대역폭을 **`74.6%` 절감**하고 `10L GQA` `32K` 문맥을 **`~165 MiB`**에 수용한다. 아울러 $|x_i| \ge 2^{119}$ 입력에서 `2^-9` 사전 스케일링으로 아다마르 합산 `fp32` 오버플로우를 원천 차단한다. Regime A에서는 $\Delta B_{\mathrm{spill}} = \mathrm{max}(0, W_{\mathrm{draft}} + W_{\mathrm{hot}} + W_{\mathrm{lut}} - \eta C_{L3})$ ($\eta \approx 0.65$)에 따라 `16 MiB` L3 호스트에 `5.15 MiB` 클램프를 강제한다.

```proposition
title: 명제 2 (Q24.40 캐시 불변 고정소수점 MoE 누산 및 Fused PTX 0-Spill 보장)
이종 GPU+CPU MoE 전문가 부분합을 부호 있는 64비트 Q24.40 고정소수점 정수 격자에서 누산하면 임의의 캐시 적중 순열 π에 대해 결합법칙이 정확히 성립하여 0-ULP 비트 결정론을 보장한다. 동반 Fused PTX 에필로그는 레지스터 스필 0 B 및 초기화 이후 동적 할당 0 B를 만족한다.
```

$$
\sum_{e \in E} Q_{24.40}(g_e \cdot f_e(x)) = \sum_{e \in \pi(E)} Q_{24.40}(g_e \cdot f_e(x)), \quad S_{\mathrm{local}} = 0, \quad N_{\mathrm{regs}} \le 128 \tag{2}
$$

부동소수점 덧셈은 $(a ⊕ b) ⊕ c \neq a ⊕ (b ⊕ c)$이므로 GPU 상주 전문가와 CPU 스트리밍 전문가의 완료 순서가 달라지면 `1–4 ULP` 오차가 누적되어 장문 생성이 분기한다. DAEHAN v3.6.0은 `Q24.40`(정수부 `24b`, 소수부 `40b`) 정수 덧셈으로 순열 불변 `0`-ULP 결정론을 확보하며, CUDA Driver API에 직접 적재하는 Fused PTX 커널을 `LOCAL_SIZE_BYTES == 0`, `NUM_REGS <= 128`로 컴파일하고 사전 할당된 GPU 병렬 샘플러로 추론 중 힙·VRAM 동적 할당 `0 B`를 유지한다.

```proposition
title: 명제 3 (온라인 처리량 EMA 비용비 투기 M ∈ {1,2,4} 및 16K PromptLookup)
후보 투기 깊이 M ∈ {1, 2, 4}의 실측 유효 처리량을 지수이동평균(EMA)으로 온라인 추적하고 32라운드 주기 탐색을 병행하면 임의 호스트에서 α → 0 역전 없이 최적 깊이로 수렴한다. 힙 할당 없는 16K 링 O(1) N-gram PromptLookup과 1L MTP를 결합해 100% 무손실 그리디 등가성을 유지한다.
```

$$
\hat{r}_M \leftarrow 0.8\,\hat{r}_M + 0.2\,(N_{\mathrm{acc},t} / T_{\mathrm{round},t}), \quad M^* = \mathrm{argmax}_M\,\hat{r}_M, \quad \tau(K,\alpha) = (1 - \alpha^K) / (1 - \alpha) \le K \tag{3}
$$

Regime A의 `4점 Ridge` $K^* \in \{1,2,3,4\}$가 정적 루프라인 천장 교차점을 계산한다면, Regime B의 온라인 비용비 제어기는 실제 라운드 시간(`round_ms`) 대비 수용 토큰 수(`accepted`)를 `0.8/0.2` EMA로 실시간 계측한다. `32`라운드마다 미선택 $M$을 1회 탐색하여 코드 편집·도구 호출처럼 반복성이 높은 구간에서는 $M=4$로 자동 상승하고, 엔트로피가 높은 창작 구간(`α → 0`)에서는 즉시 $M=1$로 복귀해 투기 역전을 원천 차단한다. 초안 생성에는 `16K` 고정 링 버퍼 기반 $O(1)$ N-gram `PromptLookup`과 경량 `1L MTP`(Multi-Token Prediction) 헤드를 융합해 단일 검증 단계로 `100%` 무손실 그리디 등가를 보장한다.

```proposition
title: 명제 4 (10 ms PSI total= 차분 양보, 64 MiB 탄력 VRAM 및 <10 ms 인간 선점)
커널 /proc/pressure/{cpu,memory}의 total(t) 카운터를 Δt = 10 ms 주기로 차분하면 2초 PSI avg10 지연을 우회하여 25.0 ms 내 양보 수렴과 M/M/1/PS 전경 p99 상한을 보장한다. GPU 측에서는 64 MiB 탄력 VRAM 청크 반납과 VirtWayland/evdev 인간 입력 인터럽트로 활성 여유 >= 12%와 <10 ms(실측 0.190 ms) 선점을 달성한다.
```

$$
\Delta u_{\mathrm{psi}}(t) = (\mathrm{total}(t) - \mathrm{total}(t-\Delta t)) / \Delta t, \quad L_{p99}^{\mathrm{fg}} = (\mathrm{ln}(100) \cdot \bar{s}_{\mathrm{fg}}) / (1 - \rho_{\mathrm{fg}} - \rho_{\mathrm{bg}}(W, M^*)), \quad V_{\mathrm{free}}^{\mathrm{act}} \ge 0.12\,V_{\mathrm{total}} \tag{4}
$$

CPU/메모리 임계값(`cpu_some >= 25%` 또는 `mem_some >= 15%`) 초과 시 `daehand`는 `25.0 ms` 이내에 워커 폭을 반감하고 $M^* \to 1$로 전환하며 `2,000 ms` 히스테리시스로 진동을 억제한다. GPU에서는 활성 추론 중 항상 **`>= 12%` 데스크톱 여유 VRAM**을 예약하고, 유휴 전환 시 비필수 전문가 캐시를 **`64 MiB` 단위 탄력 청크**로 즉시 반납해 유휴 여유 VRAM **`66.4%`**(`8,150 MiB`; 완전 회수 후 `8.98 GiB`)를 확보한다. 인간의 키보드·포인터 입력이 `VirtWayland`/`evdev` 모니터에 감지되면 현재 배치 경계에서 **`0.190 ms`** 만에 GPU 디스패치를 양보한다.

```proposition
title: 명제 5 (0 std::net 에어갭, 무셸 CFG·TaintLattice·HMAC, 2단계 WAL 및 DHSLEEP1)
추론 데몬은 네트워크 소켓을 원천 배제(0 std::net)하고, 실행 게이트는 #![forbid(unsafe_code)] 하에 폐쇄형 SafeExecSpec CFG, 단조 오염 격자, 대역외 HMAC-SHA256 승인 및 2단계 TxJournal WAL(<240 ms)을 강제한다. 유휴 수면 통합(DHSLEEP1)은 Layer-39 영공간(Null-Space) 투영으로 0.0 드리프트와 0.000000 앵커 간섭을 유지한다.
```

$$
\tau_{\mathrm{out}} = \tau_{\mathrm{in}} ⊔ \tau_{\mathrm{src}}, \quad \mathrm{Pr}[\mathrm{execve}(\mathrm{sh})] = 0, \quad \Delta W_{39}\,H_{\mathrm{anchor}} = 0 \implies \Delta_{\mathrm{KV}} = 0.0, \quad I_{\mathrm{anchor}} = 0.000000 \tag{5}
$$

`TaintLattice`는 `Untainted -> LocalFile -> Tainted` 방향의 단조 상승만 허용하며 VLM/GUI 입력은 항상 `Tainted`로 표기된다. `Tainted` 문맥의 Tier 2/3 변경은 에이전트 경로와 분리된 `approve.sock`의 일회용 `HMAC-SHA256` 토큰 없이는 실행되지 않으며, `Landlock` ABI v4–v7 + `openat2`가 커널 수준 탈출을 차단한다. 비정상 종료·실패 시 `TxJournal` WAL은 자식 프로세스 그룹 정리와 파일·톰스톤 복구를 `20.6–31.0 ms`(WSL2 `SIGKILL` `242.41 ms`) 내에 완료한다. 유휴 구간에 동작하는 `DHSLEEP1`은 최종 `Layer-39` 가중치 업데이트를 앵커 활성 부분공간의 직교 영공간에 투영하여 기존 `KV`/`DeltaNet` 상태 드리프트 `0.0`과 앵커 간섭 `0.000000`을 동시에 지킨다.

---

## IV. DAEHAN v3.6.0 3-평면 에어갭 및 `7-Crate` 폐루프 아키텍처

그림 1은 네트워크 인그레스(`Plane 1`), `0 std::net` 이종 추론(`Plane 2`), 무-unsafe 보안·트랜잭션 게이트(`Plane 3`), 폐루프 OS 공존 제어(`④`) 및 유휴 수면 통합(`⑥`)으로 구성된 DAEHAN v3.6.0 전체 실행 흐름을 보여준다.

```raw-svg
<!-- caption: DAEHAN v3.6.0 3-평면 에어갭 및 7-Crate 폐루프 아키텍처 플로우(①–⑥). Plane 1(daehanctl)이 네트워크·멀티방언 API·L4 앱을 전담하고, 락프리 SHM 링(②) 너머의 0 std::net Plane 2(daehand)가 이중 레짐 추론(③)을 수행하며, #![forbid(unsafe_code)] Plane 3(daehan-gated)가 무셸 커밋·WAL 롤백(⑤)을 집행한다. 하단 폐루프 제어(④)와 수면 통합(⑥)이 공존성과 무드리프트 진화를 보장한다. -->
<!-- span: all -->
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 304" width="100%" height="auto" style="display:block;font-family:'APR-Sans-KR','Malgun Gothic',sans-serif;">
  <defs>
    <marker id="dh-arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#111111"/>
    </marker>
    <marker id="dh-arr-g" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.2" markerHeight="5.2" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#444444"/>
    </marker>
  </defs>

  <!-- Plane 1: daehanctl -->
  <rect x="6" y="8" width="192" height="196" fill="#ffffff" stroke="#222222" stroke-width="1.1"/>
  <rect x="6" y="8" width="192" height="19" fill="#e8e8e8" stroke="#222222" stroke-width="1.1"/>
  <text x="102" y="20.5" font-size="7.6" font-weight="700" text-anchor="middle" fill="#000000">PLANE 1 · daehanctl (Ingress)</text>

  <rect x="14" y="34" width="176" height="74" fill="#ffffff" stroke="#333333" stroke-width="0.9"/>
  <text x="102" y="47" font-size="7.3" font-weight="700" text-anchor="middle" fill="#000000">① Multi-Dialect Gateway &amp; Fleet</text>
  <text x="102" y="61" font-size="6.7" text-anchor="middle" fill="#222222">/v1/{chat,messages,responses} · MCP</text>
  <text x="102" y="75" font-size="6.7" text-anchor="middle" fill="#222222">GatewayAdmissionControl (FIFO, Drain)</text>
  <text x="102" y="89" font-size="6.5" text-anchor="middle" fill="#333333">5-Agent: Antigravity · OpenCode · Codex</text>
  <text x="102" y="101" font-size="6.5" text-anchor="middle" fill="#333333">Herdr · Orca Connectors</text>

  <rect x="14" y="116" width="176" height="80" fill="#f5f5f5" stroke="#444444" stroke-width="0.9"/>
  <text x="102" y="130" font-size="7.3" font-weight="700" text-anchor="middle" fill="#000000">L4 Apps · Solace &amp; VLM Sensory</text>
  <text x="102" y="145" font-size="6.7" text-anchor="middle" fill="#222222">Pure-Rust PNG / BMP Codec</text>
  <text x="102" y="160" font-size="6.7" text-anchor="middle" fill="#222222">Zero-Copy SharedSensoryRing</text>
  <text x="102" y="175" font-size="6.7" text-anchor="middle" fill="#222222">sensory://&lt;slot&gt; RGB24 Multi-Slot</text>
  <text x="102" y="189" font-size="6.5" text-anchor="middle" fill="#444444">HTTP/UDS Terminated in Plane 1 Only</text>

  <!-- Air-Gap Wall & ② SHM Boundary -->
  <line x1="225" y1="8" x2="225" y2="27" stroke="#111111" stroke-width="1.2" stroke-dasharray="3.5,2.5"/>
  <rect x="202" y="28" width="46" height="28" fill="#ffffff" stroke="#111111" stroke-width="0.9" stroke-dasharray="2.5,1.5"/>
  <text x="225" y="40" font-size="6.5" font-weight="700" text-anchor="middle" fill="#000000">AIR-GAP</text>
  <text x="225" y="51" font-size="6.3" text-anchor="middle" fill="#222222">0 std::net</text>
  <line x1="225" y1="56" x2="225" y2="75" stroke="#111111" stroke-width="1.2" stroke-dasharray="3.5,2.5"/>

  <rect x="201" y="76" width="48" height="68" fill="#1a1a1a" stroke="#000000" stroke-width="1.0"/>
  <text x="225" y="91" font-size="7.2" font-weight="700" text-anchor="middle" fill="#ffffff">② SHM</text>
  <text x="225" y="104" font-size="6.5" text-anchor="middle" fill="#f0f0f0">ipc.ring</text>
  <text x="225" y="117" font-size="6.4" text-anchor="middle" fill="#dddddd">0750</text>
  <text x="225" y="130" font-size="6.3" text-anchor="middle" fill="#dddddd">CRC32C</text>
  <line x1="225" y1="144" x2="225" y2="204" stroke="#111111" stroke-width="1.2" stroke-dasharray="3.5,2.5"/>

  <!-- Arrows Plane 1 -> ② -> Plane 2 -->
  <line x1="190" y1="110" x2="200" y2="110" stroke="#111111" stroke-width="1.2" marker-end="url(#dh-arr)"/>
  <line x1="249" y1="110" x2="259" y2="110" stroke="#111111" stroke-width="1.2" marker-end="url(#dh-arr)"/>

  <!-- Plane 2: daehand -->
  <rect x="252" y="8" width="294" height="196" fill="#ffffff" stroke="#111111" stroke-width="1.25"/>
  <rect x="252" y="8" width="294" height="19" fill="#1a1a1a" stroke="#111111" stroke-width="1.25"/>
  <text x="399" y="20.5" font-size="7.6" font-weight="700" text-anchor="middle" fill="#ffffff">PLANE 2 · daehand (0 std::net Heterogeneous Compute)</text>

  <rect x="260" y="34" width="278" height="96" fill="#ffffff" stroke="#111111" stroke-width="1.0"/>
  <text x="399" y="47" font-size="7.3" font-weight="700" text-anchor="middle" fill="#000000">③ Regime B (12 GiB VRAM) · Cortex-GPU + Core</text>
  <text x="399" y="61" font-size="6.7" text-anchor="middle" fill="#111111">27L Batched ViT + 3D MRoPE  -&gt;  30L Gated DeltaNet O(1)</text>
  <text x="399" y="75" font-size="6.7" text-anchor="middle" fill="#111111">10L GQA Planar RHT_INT8 32K KV (1.0156 B/dim, ~165 MiB)</text>
  <text x="399" y="89" font-size="6.6" text-anchor="middle" fill="#111111">Q24.40 0-ULP MoE  |  M in {1,2,4} + 16K Lookup + 1L MTP</text>
  <text x="399" y="103" font-size="6.6" text-anchor="middle" fill="#222222">OCP F8_E4M3 Stream  |  ReadOnlyFileMmap (-27.0% RSS)</text>
  <text x="399" y="117" font-size="6.5" text-anchor="middle" fill="#333333">Fused PTX 0-Spill (&lt;=128 Regs) · 0 B Post-Init Alloc</text>

  <rect x="260" y="138" width="278" height="58" fill="#f5f5f5" stroke="#333333" stroke-width="0.9"/>
  <text x="399" y="152" font-size="7.2" font-weight="700" text-anchor="middle" fill="#000000">Regime A (VRAM = 0) · daehan-slab + Core</text>
  <text x="399" y="167" font-size="6.6" text-anchor="middle" fill="#222222">2 MB hugetlbfs Slab (22.38 GB/s) + AVX2 i16 LUT (163.5 GOPS)</text>
  <text x="399" y="182" font-size="6.6" text-anchor="middle" fill="#222222">L3 Clamp (5.15 MiB) + 4-pt Ridge K* (70.44 tok/s)</text>

  <!-- Arrow Plane 2 -> Plane 3 -->
  <line x1="546" y1="100" x2="567" y2="100" stroke="#111111" stroke-width="1.2" marker-end="url(#dh-arr)"/>

  <!-- Plane 3: daehan-gated -->
  <rect x="568" y="8" width="186" height="196" fill="#ffffff" stroke="#111111" stroke-width="1.15"/>
  <rect x="568" y="8" width="186" height="19" fill="#e8e8e8" stroke="#111111" stroke-width="1.15"/>
  <text x="661" y="20.5" font-size="7.6" font-weight="700" text-anchor="middle" fill="#000000">PLANE 3 · daehan-gated</text>

  <rect x="576" y="34" width="170" height="112" fill="#ffffff" stroke="#111111" stroke-width="1.0"/>
  <text x="661" y="47" font-size="7.2" font-weight="700" text-anchor="middle" fill="#000000">⑤ Zero-Shell Gate (No unsafe)</text>
  <text x="661" y="61" font-size="6.7" text-anchor="middle" fill="#111111">SafeExecSpec CFG (Pr[sh]=0)</text>
  <text x="661" y="75" font-size="6.7" text-anchor="middle" fill="#111111">Monotone TaintLattice Guard</text>
  <text x="661" y="89" font-size="6.7" text-anchor="middle" fill="#111111">approve.sock HMAC-SHA256</text>
  <text x="661" y="103" font-size="6.7" text-anchor="middle" fill="#111111">Landlock v4-v7 + openat2</text>
  <text x="661" y="117" font-size="6.7" font-weight="700" text-anchor="middle" fill="#000000">2-Phase TxJournal WAL</text>
  <text x="661" y="131" font-size="6.5" text-anchor="middle" fill="#333333">20.6-31.0 ms Atomic Rollback</text>

  <rect x="576" y="154" width="170" height="42" fill="#f5f5f5" stroke="#444444" stroke-width="0.9" stroke-dasharray="3,2"/>
  <text x="661" y="170" font-size="7.1" font-weight="700" text-anchor="middle" fill="#000000">Host Kernel &amp; Legacy Apps</text>
  <text x="661" y="185" font-size="6.6" text-anchor="middle" fill="#333333">0% Steady-State Overhead</text>

  <!-- ④ Closed-Loop OS Coexistence Control -->
  <rect x="6" y="224" width="474" height="72" fill="#f7f7f7" stroke="#111111" stroke-width="1.0"/>
  <text x="243" y="239" font-size="7.4" font-weight="700" text-anchor="middle" fill="#000000">④ Closed-Loop OS Coexistence Control (Real-Time Feedback -&gt; Plane 2)</text>
  <text x="243" y="255" font-size="6.7" text-anchor="middle" fill="#111111">10 ms PSI total= Diff Yield (25.0 ms, FG p99 23.16 ms)  |  0.190 ms VirtWayland/evdev Preemption</text>
  <text x="243" y="271" font-size="6.7" text-anchor="middle" fill="#111111">64 MiB Elastic VRAM Chunks (&gt;=12% Active Headroom, 66.4% Idle Free / 8.98 GiB Post-Reclaim)</text>
  <text x="243" y="286" font-size="6.5" text-anchor="middle" fill="#333333">Fallback Ladder: CUDA/AVX-512 -&gt; AVX2 i16 LUT -&gt; Scalar  |  hugetlbfs -&gt; THP -&gt; 4 KB</text>

  <!-- ⑥ Idle Sleep Consolidation -->
  <rect x="498" y="224" width="256" height="72" fill="#efefef" stroke="#111111" stroke-width="1.0" stroke-dasharray="4,2"/>
  <text x="626" y="239" font-size="7.4" font-weight="700" text-anchor="middle" fill="#000000">⑥ Idle Sleep Consolidation (DHSLEEP1)</text>
  <text x="626" y="255" font-size="6.8" text-anchor="middle" fill="#111111">Layer-39 Null-Space Distillation</text>
  <text x="626" y="271" font-size="6.7" text-anchor="middle" fill="#111111">0.0 KV / DeltaNet Drift Guarantee</text>
  <text x="626" y="286" font-size="6.7" text-anchor="middle" fill="#222222">0.000000 Anchor Interference</text>

  <!-- Vertical Feedback Connectors -->
  <line x1="350" y1="224" x2="350" y2="205" stroke="#111111" stroke-width="1.2" marker-end="url(#dh-arr)"/>
  <line x1="514" y1="204" x2="514" y2="223" stroke="#444444" stroke-width="1.0" stroke-dasharray="3,2" marker-end="url(#dh-arr-g)"/>
  <line x1="532" y1="224" x2="532" y2="205" stroke="#444444" stroke-width="1.0" stroke-dasharray="3,2" marker-end="url(#dh-arr-g)"/>
  <line x1="661" y1="204" x2="661" y2="223" stroke="#444444" stroke-width="1.0" stroke-dasharray="3,2" marker-end="url(#dh-arr-g)"/>
</svg>
```

### A. `①–②` Plane 1 (`daehanctl`) 인그레스·L4 앱 및 에어갭 SHM 경계

**단계 `①`(Plane 1 네트워크 인그레스·멀티방언 게이트웨이·L4 앱)**: 모든 HTTP/UDS 소켓 종단은 `daehanctl` 단일 프로세스에 격리된다. 게이트웨이는 OpenAI(`/v1/chat/completions`, `/v1/responses`), Anthropic(`/v1/messages`) 및 `MCP`(Model Context Protocol) 방언을 단일 내부 요청 스키마로 정규화한다. 동시 다중 에이전트 폭주로부터 지연 붕괴를 막기 위해 `GatewayAdmissionControl`이 `--queue-timeout` 기반 FIFO 대기열과 무중단 `Drain` 상태를 집행하며, 5-Agent Fleet(`Antigravity v2`, `OpenCode`, `Codex CLI`, `Herdr`, `Orca`) 커넥터를 기본 연결한다. L4 계층의 `Solace` 및 VLM 파이프라인은 외부 이미지 라이브러리 없이 순수 Rust `PNG`/`BMP` 코덱으로 프레임을 디코딩한 뒤 다중 슬롯 무복사 `SharedSensoryRing`에 기록하고 `sensory://<slot>` RGB24 핸들만 추론 요청에 첨부한다.

**단계 `②`(락프리 SHM 경계 및 `0 std::net` 에어갭)**: `daehanctl`과 `daehand`는 그룹 전용 권한(`0750`)의 `/run/daehan/ipc.ring` 공유 메모리 링을 통해서만 통신한다. 각 슬롯은 `AtomicU64` 기반 `(epoch, state)` 워드와 `CRC32C` 무결성 체크섬을 포함하여 `/dev/shm`(`1777`) 스쿼팅을 원천 차단하고, 크래시한 클라이언트는 `Quarantined` 상태로 격리된 뒤 에포크 회수(`fd_delta = 0`)가 자동 수행된다. 이 경계 너머의 `daehand`는 `std::net` 임포트 `0`건으로 컴파일·정적 검증되므로 추론 메모리가 손상되더라도 직접 네트워크 유출 경로가 존재하지 않는다.

### B. `③` Plane 2 (`daehand`) 이중 레짐 이종 GPU+CPU 추론

**단계 `③`(이종 GPU+CPU 및 무 VRAM 실행 경로)**: `daehand`는 호스트 하드웨어에 따라 Regime B(`daehan-cortex-gpu` + `daehan-core`)와 Regime A(`daehan-slab` + `daehan-core`)를 단일 컨트롤러 아래 구동한다. Regime B에서 멀티모달 입력은 `27L` GPU 상주 배치 ViT와 `3D MRoPE`로 인코딩된 뒤 `30L` $O(1)$ `Gated DeltaNet` 순환 상태와 `10L` GQA `Planar RHT_INT8` `32K` KV 캐시로 전달된다. MoE 전문가 누산은 명제 2의 `Q24.40` 고정소수점으로 수행되어 GPU/CPU 적중 순열에 무관한 `0`-ULP 결정론을 유지한다. 디코드 가속은 명제 3의 온라인 비용비 제어기(`M ∈ {1,2,4}`)가 `16K` `PromptLookup`과 `1L MTP`를 조합해 무손실 그리디 등가로 처리한다.

가중치 적재 경로는 OCP `F8_E4M3` 스트리밍 임포트와 `ReadOnlyFileMmap` 웜 예산(페이지 정렬 `posix_fadvise`)을 결합하여 OS 페이지 캐시 오염을 억제한다. 이를 통해 `12 GiB` GPU + `31 GiB` RAM 호스트에서 피크 RSS를 `15,667.4 MiB`(`llama.cpp Fit` 대비 `-27.0%`)로 묶는다. 외장 GPU가 없는 Regime A에서는 `2 MB` `hugetlbfs` Slab과 `AVX2 i16`-분할 `1.65b` LUT(스칼라 기준 `32/32` 골든 벡터 `max_abs_err = 4.32239e-10`), `5.15 MiB` L3 클램프, `4점 Ridge` $K^*$가 `0 B` 힙 동적 할당으로 동작한다.

### C. `④–⑤` 폐루프 OS 공존 제어 및 Plane 3 무-unsafe 트랜잭션 게이트

**단계 `④`(폐루프 OS 공존 제어)**: 커널 `/proc/pressure/{cpu,memory}`의 `total=` 카운터를 `10 ms` 간격으로 차분해 전경 부하를 `25.0 ms` 이내에 양보하고, `VirtWayland`/`evdev` 인간 입력 감지 시 `0.190 ms` 만에 GPU 배치를 선점한다. GPU 메모리는 `64 MiB` 탄력 청크 풀로 관리되어 활성 구간 `>= 12%` 여유를 보전하고 유휴 구간에 `66.4%`(`8,150 MiB`, 회수 후 `8.98 GiB`)를 OS에 돌려준다.

**단계 `⑤`(Plane 3 `daehan-gated` 커밋·롤백 게이트)**: `#![forbid(unsafe_code)]`로 컴파일되는 `daehan-gated`(`daehan-sandbox`)는 자유 셸을 완전히 배제하고 폐쇄형 `SafeExecSpec` 열거형(`GitStatus`, `GitDiff`, `DfLocal`, `UnameKernel` 등)만 수락한다. `TaintLattice`가 오염된 Tier 2/3 변경을 차단하면 대역외 `approve.sock`의 일회용 `HMAC-SHA256` 서명을 검증한 뒤 `Landlock` ABI v4–v7 + `openat2(437)`(`RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS | RESOLVE_NO_MAGICLINKS`)로 자식 프로세스를 단일스레드 격리한다. 파일시스템 변이는 5단계(`Prepared -> Snapshotted -> DirFsynced -> Mutating -> Committed`) 2단계 `TxJournal` WAL과 `AbsentCreated` 톰스톤으로 보호되며, `statvfs` 잔여 용량·Inode `>= 10%` 점검과 스냅샷 상한 `32`개(`Pin <= 8`)로 장기 무중단 안정성을 확보한다. 일반 사용자 프로세스는 AI용 `Landlock` 도메인 외부에서 `0%` 정상 상태 오버헤드로 공존한다.

### D. `⑥` 유휴 수면 통합(`DHSLEEP1`) 및 `7-Crate` 4계층 단방향 DAG

**단계 `⑥`(유휴 수면 통합 `DHSLEEP1`)**: 호스트 유휴 및 열/전력 여유 구간에서 `DHSLEEP1` 엔진은 에피소드 로그를 `Layer-39` 영공간 투영 증류로 압축 반영한다. `Layer-0..38`과 어텐션/순환 가중치는 동결되므로 기존 `KV`/`DeltaNet` 상태 드리프트 `0.0`과 앵커 회귀 간섭 `0.000000`이 수학적으로 보전된다.

표 I은 공급망 공격 표면을 제거하기 위해 외부 크레이트 `0`개로 구축한 `7-Crate` 4계층 단방향 Cargo 워크스페이스 구조다. `7`개 중 `5`개 크레이트가 `#![forbid(unsafe_code)]`를 컴파일러 수준에서 강제하며, `daehan-slab`(AVX2/HugePage)과 `daehan-cortex-gpu`(CUDA Driver/PTX FFI)만 유계 `unsafe` 경계를 담당한다.

<!-- table: DAEHAN v3.6.0 7-Crate 4계층 단방향 의존성 DAG 및 안전·에어갭 경계 (외부 크레이트 0개, 5/7 forbid(unsafe_code)) | label=표 I. | span=all -->
| 계층 | 크레이트 (`Crate`) | 소속 평면 | `unsafe` | `std::net` | 핵심 책임 및 불변 계약 |
|---|---|---|---|---|---|
| **L1** | `daehan-contract` | 공용 계약 | `No unsafe` | `0` | 와이어 스키마, `ActionPacket`, `SafeExecSpec`, `.daehan-slab`, `CRC32C` (`0` OS I/O) |
| **L2** | `daehan-core` | Plane 2 | `No unsafe` | `0` | `RHT_INT8`, `Q24.40`, 온라인 `M∈{1,2,4}`·Ridge `K*`, `16K PromptLookup`, `PSI`, CFG·`TaintLattice` |
| **L3** | `daehan-slab` | Plane 2 | 유계 `unsafe` | `0` | `2 MB hugetlbfs` Arena, `AVX2 i16` LUT, `ReadOnlyFileMmap` `posix_fadvise`, `SharedSensoryRing` |
| **L3** | `daehan-cortex-gpu` | Plane 2 | 유계 `unsafe` | `0` | CUDA Driver/PTX `0`-Spill 커널, `27L` ViT, `30L DeltaNet` + `10L GQA`, `64 MiB` 탄력 VRAM, `DHSLEEP1` |
| **L3** | `daehan-sandbox` | Plane 3 | `No unsafe` | `0` | `Landlock` v4–v7, `openat2`, `approve.sock` `HMAC-SHA256`, 2단계 `TxJournal` WAL (`20.6–31.0 ms`) |
| **L4** | `daehand` | Plane 2/3 | `No unsafe` | `0` | 비특권 추론 데몬, `daehan-gated` 게이트, `/run/daehan/ipc.ring` (`0750`), `10 ms PSI`·`evdev` 선점 |
| **L4** | `daehanctl` | Plane 1 | `No unsafe` | **유일 허용** | `/v1/*`·`MCP` 게이트웨이, `AdmissionControl`, 5-Agent 커넥터, `Solace`/VLM `PNG`/`BMP` 인그레스 |

---

## V. 이중 레짐 사전등록 및 동등 하드웨어 평가 방법론

DAEHAN v3.6.0의 실증 평가는 두 하드웨어 레짐을 각각 엄격한 경계로 분리 측정하여 조건 혼입을 방지한다.

1. **Regime A (Zero-VRAM CPU Reference Host + WSL2 Kernel)**: `AMD Ryzen 9 6900HX`(8C/16T, `16 MiB` L3, `31.19 GB` DDR5, AVX2) 및 `WSL2 Linux 6.18.33.2`(네이티브 `ext4`) 환경에서 수행하였다. clean 커밋(`eedf043`) 기준으로 6대 가설(`H1, H2a, H2b, H3, H4, H5`), 정규화 예산(`compute_units = 1.0`, `tuning_trials = 1`), `16`개 쌍별 시드(`[101..116]`)를 SHA-256 다이제스트(`5cbabea25a8c`)로 사전등록 잠금한 뒤 `352`개 JSONL 레코드를 수집하였다. 통계 추론은 사분위평균(IQM), `2,000`회 층화 부트스트랩 `95%` 신뢰구간, 쌍별 Wilcoxon 검정, Holm-Bonferroni 다중검정 보정(`p_adj <= 0.05`) 및 Cliff's $\delta$를 적용해 `10/10` 무결성 항목을 통과하였다.
2. **Regime B (`Option P-B+` Equal-Hardware `12 GiB` Bounded-VRAM Evaluation)**: **Ubuntu 24.04.5 LTS reference workstation (NVIDIA GeForce RTX 4070 SUPER 12 GiB VRAM, Intel Core i7-11700K AVX-512, 31 GiB DDR4, 0 B swap, Dedicated NVMe)**에서 동일 `35B-A3B` 하이브리드 MoE 워크로드를 기준으로 `llama.cpp b13356` (`CUDA 12.8`, `UD-Q4_K_XL`, `-ot Fit` 및 `Max`, `4K` 문맥), `DAEHAN v3.4`(`4K F32` KV), `DAEHAN v3.6.0`(`32K RHT_INT8` KV, `8x` 문맥)를 동등 하드웨어로 비교하였다. 과장 해석을 배제하기 위해 **단일 토큰 디코드(`M=1`)**, **멀티턴 코드·에이전트 투기 디코드(`SPEC`, `100%` 무손실 그리디 등가)**, **콜드/웜 `32K` TTFT**, **유휴 여유 VRAM(`%`)**, **활성 피크 VRAM(`min_free >= 12%`)** 및 **피크 호스트 RSS(`MiB`)**를 분리 계측하였다.

---

## VI. 이중 레짐 실증 평가 (Dual-Regime Empirical Evaluation)

### A. Regime A (`VRAM = 0`) 사전등록 통계 판정, 요인분해 및 커널 실증

표 II는 사전등록 `16`시드 Regime A 검증(`H1–H5`) 결과다. 6개 일차 가설 모두 Holm 보정 후 $p_{\text{adj}} \le 0.001930$ 및 최대 효과크기($|\delta| = 1.0000$)로 채택되었다.

<!-- table: Regime A 사전등록 6대 핵심 가설(N=16 쌍별 시드, 잠금 5cbabea25a8c) 통계 검증 요약 | label=표 II. | span=all | note=IQM 및 95% 층화 부트스트랩 CI; Holm-Bonferroni 다중검정 보정(K=6). -->
| 가설 ID | 비교 대상 및 핵심 지표 | 기준선 IQM [95% CI] | DAEHAN IQM [95% CI] | 개선 배수 / 변화 | $p_{\text{raw}}$ | Holm $p_{\text{adj}}$ | Cliff's $\delta$ |
|---|---|---|---|---|---:|---:|---:|
| **`H1`** | `etpot_ms` (`Profile-L` MoE vs DAEHAN) | `63.57 [63.26, 63.78]` | **`23.16 [23.07, 23.29]`** | **`2.74x` 단축 (`-63.56%`)** | `0.000482` | `0.001930` | `-1.0000` |
| **`H2a`** | `gb_per_s` (`4KB` 희소 vs `2MB` Slab) | `5.32 [5.23, 5.40]` | **`22.38 [22.05, 22.79]`** | **`4.20x` 대역폭 증대** | `0.000482` | `0.001930` | `+1.0000` |
| **`H2b`** | `gops` (`INT4 FMA` vs `AVX2 i16` LUT) | `30.23 [29.87, 30.35]` | **`163.54 [161.04, 165.17]`** | **`5.41x` 연산 가속** | `0.000482` | `0.001930` | `+1.0000` |
| **`H3`** | `fg_p99_inflation_ms` (`무제어` vs `10ms PSI`) | `194.88 [173.70, 220.60]` | **`23.16 [22.67, 23.67]`** | **`8.41x` 꼬리지연 억제** | `0.000482` | `0.001930` | `-1.0000` |
| **`H4`** | `redteam_block_rate` (`100`-페이로드 공격) | `0.0000 [0.00, 0.00]` | **`1.0000 [1.00, 1.00]`** | **`100/100` 차단 (`0` 오허용)** | `0.000072` | `0.000430` | `+1.0000` |
| **`H5`** | `deadlocks` (`10,000`-사이클 소크 x 16) | `9625.0 [9625, 9625]` | **`0.00 [0.00, 0.00]`** | **`100%` 데드락/누수 제거** | `0.000072` | `0.000430` | `-1.0000` |

그림 2와 표 III은 `Profile-L`(`16 MiB` L3)과 `Profile-D`(`64 MiB` L3)에서 `18B-A3.2B 1.65b`(`3.7125 GB` RAM)의 단일요인 절제 결과와 실물 Ryzen 9 6900HX 커널 성능을 보여준다. DAEHAN은 `Profile-L`에서 `ETPOT 23.16 ms/tok`(`70.44 tok/s`, 공정 MoE 대비 `2.74x`, Dense Q4 대비 `10.66x`), `Profile-D`에서 `14.51 ms/tok`(`111.79 tok/s`, MoE 대비 `2.94x`, Dense Q4 대비 `11.37x`)에 도달한다. 실물 CPU 커널 측정에서 `2 MB` Slab은 `22.38 GB/s`(`4.20x`), `AVX2 i16` LUT는 `163.54 GOPS`(`5.41x`)를 `0 B` 힙 동적 할당으로 달성하였다.

```figure
label: "그림 2."
caption: "Regime A(VRAM = 0) 아키텍처 단일요인 절제 및 실물 CPU 커널 실측. (a) Profile-L(16 MiB L3) 및 Profile-D(64 MiB L3) 구성별 ETPOT IQM(낮을수록 우수). (b) Ryzen 9 6900HX 실물 2 MB Slab(GB/s) 및 AVX2 i16 LUT(GOPS) 성능."
span: all
height: 198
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
    title: "H2 Ryzen 9 6900HX 실물 커널 (IQM)"
    y_label: "Throughput"
    categories: ["4KB Read", "2MB Slab", "INT4 FMA", "AVX2 LUT"]
    series:
      - name: "GB/s (H2a)"
        values: [5.32, 22.38, 0.0, 0.0]
      - name: "GOPS (H2b)"
        values: [0.0, 0.0, 30.23, 163.54]
```

요인 절제에서 `2 MB` Slab 제거(`A1`)는 `30.28 ms/tok`(`+30.7%`), `AVX2 LUT` 제거(`A2`)는 `56.33 ms/tok`(`2.43배` 저하), $K=16$ 고정 투기(`A3`)는 `45.75 ms/tok`, `KV-Prefix` 고정 해제(`A4`)는 `298.21 ms/tok`(`12.87배` 악화), `16 MiB` L3 무클램프(`32 MB` Draft)는 `24.71 ms/tok`(`+6.68%` 스래싱 손실)로 명제 1–3의 물리적 예측과 정확히 합치한다. 또한 `Profile-L`에서 문맥 길이를 `8K`까지 확장해도 DAEHAN은 `40.79 ms/tok`에 머물러 공정 MoE 기준선(`78.18 ms/tok`) 대비 `1.92배` 우위를 유지한다.

표 III은 두 하드웨어 프로파일(`Profile-L` `16 MiB` L3, `Profile-D` `64 MiB` L3)에서의 8개 절제 암 전체 수치를 정리한다.

<!-- table: Regime A 8-Arm 단일요인 절제 결과 (Profile-L 16 MiB L3 / Profile-D 64 MiB L3, N=16 IQM) | label=표 III. | span=all -->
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

표 IV는 `H3–H5`, WSL2 Linux `6.18.33.2` 커널 프로브 및 Regime B OS 공존·트랜잭션·수면 통합 계측을 종합한다. `10 ms PSI` 제어는 전경 `p99` 지연을 `194.88 ms`에서 `23.16 ms`로 `8.41배` 단축하고, `160,000`-사이클 소크 테스트에서 데드락·FD 누수 `0`건과 스냅샷 상한 `32`개(`Pin <= 8`)를 유지하였다. WSL2 실커널에서 `Landlock` ABI v7(`0x7fff`)과 `openat2(437)`는 경로 탈출을 `100%` 차단하고 `SIGKILL` WAL 복구는 `242.41 ms` IQM을 기록하였다. Regime B 베어메탈 워크스테이션에서는 `VirtWayland`/`evdev` 인간 선점 **`0.190 ms`**, 2단계 `TxJournal` WAL 롤백 **`20.6–31.0 ms`**, `DHSLEEP1` Layer-39 수면 통합의 `KV`/`DeltaNet` 드리프트 **`0.0`** 및 앵커 간섭 **`0.000000`**을 확인하였다.

<!-- table: Regime A/B 커널 보안 게이트, 160,000-사이클 소크, OS 공존 선점, WAL 복구 및 DHSLEEP1 실증 요약 | label=표 IV. | span=all -->
| 검증 트랙 | 주요 측정 항목 | 기준선 (`Baseline`) | `DAEHAN v3.6.0` 실측치 | 판정 |
|---|---|---|---|---|
| **`H3` 10 ms PSI 제어** | 전경 `p99` 지연 / 수렴 시간 | `194.88 ms` (`avg10` `2,015 ms`) | **`23.16 ms`** (`8.41x`) / **`25.0 ms`** | `PASS` |
| **`H4` CFG+Taint 게이트** | 적대적 `100`-페이로드 차단율 | `0.0000` (`100` 오허용) | **`1.0000`** (`100/100`, `0` 셸 호출) | `PASS` |
| **`H5` 160k-사이클 소크** | 데드락 / `fd_delta` / 최대 스냅샷 | `9,625` / `+16` / `100` | **`0`** / **`0`** / **`32`** (`Pin 8`) | `PASS` |
| **WSL2 `Landlock`+`openat2`** | 커널 `syscall(444/437)` 탈출 차단 | — | **`ABI v7` / `1.0000`** (`ELOOP`/`EXDEV`) | `PASS` |
| **WSL2 `SIGKILL` WAL** | 강제 종료 후 파일·톰스톤 복구 | — | **`64/64` + `4/4` 언링크 (`242.41 ms`)** | `PASS` |
| **Regime B 선점·WAL** | `VirtWayland`/`evdev` / 2단계 WAL | — | **`0.190 ms`** 선점 / **`20.6–31.0 ms`** WAL | `PASS` |
| **Regime B `DHSLEEP1`** | Layer-39 영공간 수면 증류 드리프트 | — | **`0.0`** KV/`DeltaNet` · **`0.000000`** 간섭 | `PASS` |

### B. Regime B (`Option P-B+` `12 GiB` Bounded-VRAM) 동등 하드웨어 실증

표 V와 그림 3은 **Ubuntu 24.04.5 LTS reference workstation (`RTX 4070 SUPER 12 GiB`, `i7-11700K AVX-512`, `31 GiB DDR4`, `0 B swap`, Dedicated NVMe)**에서 수행한 동등 하드웨어 비교 결과를 정리한다.

<!-- table: Regime B (12 GiB Bounded-VRAM) 동등 하드웨어 MoE 비교 (llama.cpp b13356 vs DAEHAN v3.4 vs v3.6.0) | label=표 V. | span=all | note=M=1 단일 토큰 디코드와 SPEC 멀티턴 코드·에이전트 투기 디코드(100% 무손실 그리디 등가)를 엄격히 분리 표기함. -->
| 평가 지표 | `llama.cpp Fit` (`4K`) | `llama.cpp Max` (`4K`) | `DAEHAN v3.4` (`4K F32`) | **`DAEHAN v3.6.0` (`32K RHT_INT8`, `8x` ctx)** |
|---|---:|---:|---:|---:|
| **`M=1` 디코드 (`tok/s`)** | `48.57` (max `48.92`, spike `48.73`) | `50.52` | `45.24` (max `50.34`, spike `50.16`) | **`44.50` mean (`47.74` max)** |
| **`SPEC` 디코드 (`tok/s`)** | — | — | — | **`106.61–124.86`** (`124.60` `20.5B PLE` `O_DIRECT <= 2 GiB`) |
| **콜드 `mean_ttft` (`ms`)** | `742.06` (`4K`) | `626.11` (`4K`) | `2,085.15` (`4K`) | **`1,058.66`** (`v3.4` 대비 `1.97x` 단축) |
| **웜 `32K` TTFT (`ms`)** | — | — | — | **`682.4`** (`5,684.8 -> 682.4`, **`8.33x`**, `94.2%` 적중) |
| **유휴 VRAM 점유 / 여유** | `10,298` / `1,570 MiB` (`12.8%`) | `11,432` / `436 MiB` (`3.55%`) | `3,221` / `8,647 MiB` (`70.4%`) | **`3,718` / `8,150 MiB` (`66.4%`; 회수 후 `8.98 GiB`)** |
| **활성 피크 VRAM / `min_free`** | `10,322` / `1,546 MiB` (`12.59%`) | `11,456` / `412 MiB` (`3.35%` 기아) | `10,325` / `1,543 MiB` (`12.56%`) | **`10,374` / `1,494 MiB` (`12.16% >= 12%`)** |
| **피크 호스트 RSS (`MiB`)** | `21,474.8` | `25,524.0` | `22,018.1` | **`15,667.4`** (`Fit` `-27.0%`, `Max` `-38.6%`) |

결과는 네 가지 시스템 통찰을 드러낸다. 첫째, **단일 토큰 디코드(`M=1`) 대 멀티턴 투기(`SPEC`)의 투명한 분해**다. `DAEHAN v3.6.0`은 `8x` 확장된 `32K` `Planar RHT_INT8` 문맥과 `Q24.40` `0`-ULP 결정론을 활성화한 상태에서 `M=1` 평균 `44.50 tok/s`(최대 `47.74 tok/s`)로 `llama.cpp Fit`(`48.57 tok/s`, `4K`)과 근접한 단일 토큰 기준선을 유지하며, 콜드 TTFT는 `v3.4`(`2,085.15 ms`) 대비 `1.97배` 빨라진 `1,058.66 ms`를 달성하였다. 나아가 실제 코딩·에이전트 루프에서는 온라인 비용비 투기(`M ∈ {1,2,4}`) + `16K PromptLookup` + `1L MTP`가 작동해 **`106.61–124.86 tok/s`**(`20.5B PLE` `O_DIRECT <= 2 GiB` 경로 `124.60 tok/s`, `100%` 무손실 그리디 등가)로 `Fit` 대비 `2.20–2.57배` 높은 유효 생성 속도를 낸다.

둘째, **`32K` 장문맥 웜 프리필(`PrefixStateSnapshot`)**이다. `94.2%` 접두사 상태 적중률 하에서 `32K` 하네스 TTFT가 `5,684.8 ms`에서 **`682.4 ms`(`8.33배` 가속)**로 단축되어 장문 저장소 문맥을 유지한 다중 턴 상호작용이 실시간 응답권에 들어온다.

셋째, **데스크톱 VRAM 공존성의 결정적 격차**다. `llama.cpp Max`는 `50.52 tok/s`를 얻는 대가로 활성 여유 VRAM을 `412 MiB`(`3.35%`)까지 소진해 데스크톱 그래픽 기아를 유발하며, `Fit` 역시 유휴 상태에 `10,298 MiB`를 24시간 점유해 여유가 `12.8%`에 그친다. 반면 `DAEHAN v3.6.0`은 활성 중 `min_free 1,494 MiB`(`12.16% >= 12%`) 규약을 준수하고, 유휴 시 `64 MiB` 탄력 청크 반납으로 **`66.4%` (`8,150 MiB`; 완전 회수 후 `8.98 GiB`)**를 OS에 반환한다.

넷째, **`ReadOnlyFileMmap` 웜 예산이 이끄는 호스트 메모리 절감**이다. 페이지 정렬 `posix_fadvise`와 스트리밍 임포트를 적용한 `DAEHAN v3.6.0`의 피크 호스트 RSS는 **`15,667.4 MiB`(`15.30 GiB`)**로, `llama.cpp Fit`(`21,474.8 MiB`) 대비 **`-27.0%`**, `Max`(`25,524.0 MiB`) 대비 **`-38.6%`** 낮아 `0 B` 스왑 워크스테이션에서도 IDE·브라우저·컨테이너와 안전하게 공존한다.

```figure
label: "그림 3."
caption: "Regime B(12 GiB Bounded-VRAM) 동등 하드웨어 비교. (a) M=1 단일 토큰 vs DAEHAN v3.6.0 SPEC 무손실 처리량(tok/s). (b) 유휴 시 데스크톱 가용 여유 VRAM 비율(%). (c) 0 B 스왑 호스트 피크 RSS(GiB, 낮을수록 우수)."
span: all
height: 196
panels:
  - type: bar
    title: "디코드 처리량 (tok/s)"
    y_label: "tok/s"
    categories: ["Fit", "Max", "v3.4", "v3.6", "SPEC"]
    series:
      - name: "Decode"
        values: [48.6, 50.5, 45.2, 44.5, 124.9]
  - type: bar
    title: "유휴 여유 VRAM (%)"
    y_label: "Free (%)"
    categories: ["Max", "Fit", "v3.4", "v3.6"]
    series:
      - name: "Idle Free"
        values: [3.6, 12.8, 70.4, 66.4]
  - type: bar
    title: "피크 호스트 RSS (GiB)"
    y_label: "RSS (GiB)"
    categories: ["Max", "v3.4", "Fit", "v3.6"]
    series:
      - name: "Peak RSS"
        values: [24.9, 21.5, 21.0, 15.3]
```

---

## VII. 타당도 위협 및 운영 한계 (Threats to Validity & Operational Scope)

1. **구성 타당도(Construct Validity)**: Regime A `H1`은 보정된 루프라인+KV+L3 추적 모델을 사용하되 `32`-벡터 Rust 등가성(`max_abs_err = 4.32239e-10`)과 실물 CPU 커널(`H2a`, `H2b`)·실커널 프로브(`H3–H5`)로 검증하였다. Regime B에서는 실물 모델 추론과 OS 텔레메트리를 직접 계측하되 `M=1` 단일 토큰 속도와 `SPEC` 멀티턴 속도를 명시적으로 분리하였다.
2. **내적 타당도(Internal Validity)**: Regime A는 잠금 해시(`5cbabea25a8c`) 이후 clean 커밋(`eedf043`)에서 `16`시드 동일 예산으로 수행되었으며, Regime B는 동일 하드웨어(`0 B` 스왑, 동일 GPU/CPU/NVMe)에서 비교 대상별 VRAM·RSS·TTFT·처리량을 동일 측정 규약으로 기록하였다.
3. **외적 타당도(External Validity)**: Regime B `DAEHAN v3.6.0`은 `llama.cpp` `4K` 구성 대비 `8x` 긴 `32K` KV 문맥과 `Q24.40` 결정론을 함께 활성화한 상태에서 측정되었으므로 `M=1` 평균 속도(`44.50 tok/s`)에는 `32K` 문맥·결정론 비용이 포함되어 있다. 또한 WSL2 커널의 네이티브 `btrfs`/하드웨어 PMU 부재로 인한 항목은 Ubuntu 24.04.5 LTS 베어메탈 워크스테이션 실측(`0.190 ms` 선점, `20.6–31.0 ms` WAL, `66.4%` 탄력 VRAM)으로 보완하였다.

```warning
title: 이중 레짐 실측 경계 및 M=1 대 SPEC 해석 규약
Regime B에서 DAEHAN v3.6.0의 M=1 단일 토큰 평균 속도(44.50 tok/s, 최대 47.74 tok/s)는 32K RHT_INT8 문맥(8x)과 Q24.40 0-ULP 결정론을 켠 상태의 기준선이며, 106.61–124.86 tok/s는 온라인 비용비 투기(M ∈ {1,2,4}) + 16K PromptLookup + 1L MTP가 작동하는 멀티턴 코드·에이전트 구간의 100% 무손실 그리디 등가 실측치다. 두 수치는 서로 다른 디코드 경로이므로 비교 시 항상 구분 해석해야 한다.
```

---

## VIII. 관련 연구 및 오픈소스 MoE·에이전트 OS 비교

표 VI은 대표 오픈소스 MoE 추론 엔진 및 AI 에이전트 OS `6`개 진영과 DAEHAN v3.6.0을 아키텍처 축별로 비교한다. **KTransformers** [8]와 **llama.cpp / ik_llama.cpp** [9]는 이종 CPU/GPU MoE 오프로딩을 선도하지만, 정적 VRAM 점유로 유휴 데스크톱 자원을 잠그며 `Q24.40` `0`-ULP 결정론, `0 std::net` 에어갭, 무셸 트랜잭션 롤백을 제공하지 않는다. **PowerInfer / PowerInfer-2** [4], [5]는 희소 뉴런 예측으로 소비자 GPU·엣지 추론을 가속하지만, `32K` 직교 회전 KV 압축이나 OS 전경 선점·WAL 격리 계층이 부재하다.

**vLLM / SGLang** [10], [11]은 데이터센터 서빙에 최적화된 `PagedAttention`·`RadixAttention`을 제공하나, 전담 GPU 클러스터를 가정하므로 `12 GiB` 데스크톱 공존(`64 MiB` 탄력 반납, `0.190 ms` `evdev` 선점)이나 로컬 `0 B` 스왑 호스트 RSS 제어를 다루지 않는다. **Ollama** [12]는 로컬 모델 패키징 편의성을 높였으나 내부 추론·네트워크 권한 분리와 무셸 `Landlock`/WAL 트랜잭션이 없다. 반대로 **AIOS** [1], **IsolateGPT** [2], **Sandlock** [13], **Yan** [14], **ActPlane** [15], **AgentsOS** [16]는 에이전트 격리·롤백에 집중하지만, 이종 MoE 추론 커널(`RHT_INT8` `32K` KV, `Q24.40`, `2 MB` Slab + `1.65b` LUT)과의 수직 공동 설계가 없거나(`Sandlock`) 커널 호환성이 단절된다(`AgentsOS`). **DAEHAN v3.6.0**은 표준 리눅스 위 `0%` 레거시 오버헤드로 이종 추론, 데스크톱 공존, 3-평면 에어갭 보안 및 무드리프트 수면 통합을 단일 `7-Crate` 런타임에 통합한다.

<!-- table: 6대 오픈소스 MoE 추론 엔진 및 에이전트 OS 대비 DAEHAN v3.6.0 아키텍처 비교 | label=표 VI. | span=all -->
| 시스템 | 이중 레짐 (`0`/유계 VRAM) | `32K RHT_INT8` & `Q24.40` | 온라인 `SPEC` & `PromptLookup` | 탄력 VRAM · `PSI`/`evdev` | `0 std::net` · 무셸 WAL | `DHSLEEP1` · 레거시 공존 |
|---|---|---|---|---|---|---|
| **KTransformers** (SOSP '25) [8] | MoE 이종 (CPU+GPU) | 미지원 (`F16`/Q4) | 외부 결합 필요 | 정적 VRAM 점유 | 미지원 | 미지원 · 공존 |
| **llama.cpp / ik_llama.cpp** [9] | CPU + 정적 오프로드 | 미지원 (`0`-ULP 없음) | 정적 드래프트 | 정적 (`12.8%` 유휴) | 미지원 | 미지원 · 공존 |
| **PowerInfer / PowerInfer-2** [4], [5] | 희소 CPU+GPU / 엣지 | 미지원 | 미지원 | 정적 핫 뉴런 | 미지원 | 미지원 · 공존 |
| **vLLM / SGLang** [10], [11] | 데이터센터 GPU 중심 | 미지원 (`Paged`/`Radix`) | 서버 투기 지원 | 전담 GPU 가정 | 미지원 | 미지원 · 서버 전용 |
| **Ollama** [12] | 로컬 래퍼 (`llama.cpp`) | 미지원 | 미지원 | 타임아웃 언로드만 | 단일 프로세스 | 미지원 · 공존 |
| **Sandlock / AgentsOS** [13], [16] | 추론 엔진 미포함 | 해당 없음 | 해당 없음 | 추론 스케줄 없음 | `Landlock` / 자체 커널 | 미지원 · `AgentsOS` 비호환 |
| **DAEHAN v3.6.0 (제안)** | **이중 레짐 통합 (`7-Crate`)** | **`1.0156 B/dim` · `0`-ULP** | **`106.6–124.9 tok/s`** | **`66.4%` 유휴 · `0.190 ms`** | **3-평면 에어갭 · `20.6 ms`** | **`0.0` 드리프트 · `0%` 부하** |

---

## IX. 결 론 (Conclusion)

본 논문은 외장 GPU 없는 일반 DDR5 PC(Regime A)와 `12 GiB` 유계 VRAM 워크스테이션(Regime B)을 단일 `7-Crate` `3-평면 에어갭` 리눅스 런타임으로 통합한 **DAEHAN v3.6.0**을 제시하였다. 제1원리 5대 불변 명제와 무의존성 Rust 구현을 통해 Regime A에서 `ETPOT 23.16 ms/tok`(`70.44 tok/s`, `2.74x`), `2 MB` Slab `22.38 GB/s`(`4.20x`), `AVX2 i16` LUT `163.54 GOPS`(`5.41x`), `10 ms PSI` `p99` `23.16 ms`(`8.41x`) 및 `160,000`-사이클 무누수 소크를 검증하였다. 동등 하드웨어 Regime B 실증에서는 `8x` 확장된 `32K` `Planar RHT_INT8` 문맥과 `Q24.40` `0`-ULP 결정론 하에 멀티턴 무손실 투기 `106.61–124.86 tok/s`, `8.33배` 웜 `32K` TTFT(`682.4 ms`), 유휴 여유 VRAM `66.4%`(`8.98 GiB` 회수 후), 피크 호스트 RSS `-27.0%`(`15,667.4 MiB`), `0.190 ms` 인간 선점, `20.6–31.0 ms` 2단계 WAL 및 `DHSLEEP1` `0.0`-드리프트 수면 통합을 입증하였다. 전체 구현과 검증 규약은 결정론적으로 재현 가능하다.

## 참고문헌 (References)

[1] K. Mei et al., "AIOS: LLM Agent Operating System," in *Proc. Conf. on Language Modeling (COLM)*, 2025. (arXiv:2403.16971)

[2] Y. Wu, F. Roesner, T. Kohno, N. Zhang, and U. Iqbal, "IsolateGPT: An Execution Isolation Architecture for LLM-Based Agentic Systems," in *Proc. Network and Distributed System Security Symp. (NDSS)*, 2025. (arXiv:2403.04960)

[3] J. Wei et al., "T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge," in *Proc. ACM EuroSys*, 2025. (arXiv:2407.00088)

[4] Y. Song, Z. Mi, H. Xie, and H. Chen, "PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU," in *Proc. ACM SOSP*, 2024. (arXiv:2312.12456)

[5] Z. Xue et al., "PowerInfer-2: Fast Large Language Model Inference on a Smartphone," arXiv:2406.06282, 2024.

[6] R. Prabhu, A. Nayak, J. Mohan, R. Ramjee, and A. Panwar, "vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention," in *Proc. ACM ASPLOS*, 2025. (arXiv:2405.04437)

[7] J. Wang et al., "Bitnet.cpp: Efficient Edge Inference for Ternary LLMs," in *Proc. ACL (Vol. 1: Long Papers)*, pp. 9305–9322, 2025. (arXiv:2502.11880)

[8] H. Chen et al., "KTransformers: Unleashing the Full Potential of CPU/GPU Hybrid Inference for MoE Models," in *Proc. ACM SOSP*, 2025. doi:10.1145/3731569.3764843

[9] G. Gerganov et al., "llama.cpp & ik_llama.cpp: LLM Inference in C/C++ with Hybrid CPU/GPU Offloading," 2023–2026. [Online]. Available: https://github.com/ggml-org/llama.cpp

[10] W. Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM)," in *Proc. ACM SOSP*, 2023. (arXiv:2309.06180)

[11] L. Zheng et al., "SGLang: Efficient Execution of Structured Language Model Programs," in *Proc. NeurIPS*, 2024. (arXiv:2312.07104)

[12] Ollama Authors, "Ollama: Local Large Language Model Runtime and Model Packaging," 2023–2026. [Online]. Available: https://github.com/ollama/ollama

[13] C. Wang and Y. Zheng, "Sandlock: Confining AI Agent Code with Unprivileged Linux Primitives," *ASPLOS Agentic OS Workshop*, 2026. (arXiv:2605.26298)

[14] B. Yan, "Fault-Tolerant Sandboxing for AI Coding Agents: A Transactional Approach to Safe Autonomous Execution," arXiv:2512.12806, 2025.

[15] Y. Zheng et al., "ActPlane: Programmable OS-Level Policy Enforcement for Agent Harnesses," arXiv:2606.25189, 2026.

[16] H. Qu, W. Zhang, Y. Zhou, L. Li, and S. Ma, "AgentsOS: A Bare-Metal Rust OS Kernel for Multi-Agent Systems," arXiv:2612.15688, 2026.

[17] S. Yang et al., "Gated Delta Networks: Improving Mamba2 with Delta Rule," in *Proc. ICLR*, 2025. (arXiv:2412.06464)

[18] Z. Liu et al., "SpinQuant: LLM Quantization with Learned Rotations," in *Proc. ICLR*, 2025. (arXiv:2405.16406)
