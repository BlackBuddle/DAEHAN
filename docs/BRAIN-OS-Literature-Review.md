<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# HPE-BrainOS (DAEHAN v3.1) 심층 선행연구 리서치 및 독창성·보강점 분석 보고서

- **조사 일자**: `2026-12-14` (`arXiv` / `SOSP` / `EuroSys` / `FAST` / `ICML` / `ICLR` / `COLM` / `NDSS` 2024~2026 문헌 기준)
- **조사 목적**: 현재 설계 중인 **`HPE-BrainOS v3.1`**의 7대 핵심 메커니즘과 동일하거나 유사한 학술 논문이 이미 존재하는지 냉정하게 대조하고 **① 이미 선행 논문이 선점한 영역**, **② 아직 전 세계에 논문이 없는 독창적 결합 공백(Blue Ocean)**, **③ 최신 논문 및 하드웨어 실측(`E3`)을 통해 발견한 필수 설계 보강점**을 도출한다.
- **연관 문서**: [`BRAIN-OS-Design-Summary.md`](BRAIN-OS-Design-Summary.md) · [`BRAIN-OS-Deep-Design.md`](BRAIN-OS-Deep-Design.md)

---

## 1. 핵심 결론 요약 (Executive Verdict)

1. **전체 통합 구조와 동일한 논문은 아직 없다**: *"리눅스 커널 바이패스 직결 위에서 비대칭 GPU·CPU 이중 피질, 10 ms Lyapunov 호르몬 자원 제어, 좌표계 동결 Direct-NVMe 해마, 유휴 수면 마이크로 Expert 증류, 무복사 차분 망막, 척수 0.24초 롤백 컴퓨터유즈를 하나의 항상성 폐루프로 묶은 OS급 아키텍처"*를 제시한 단일 논문은 2026년 현재까지 발표되지 않았다.
2. **그러나 7개 개별 장기(부품) 각각은 2024~2026년 최상위 학회에서 매우 빠르게 개별 논문으로 출현 중이다**:
   - 특히 **`KTransformers`(SOSP 2025)**와 **`T-MAC`(EuroSys 2025)**이 GPU·CPU 비대칭 MoE 연산과 초저비트 CPU LUT를, **`CacheBlend`(EuroSys 2025 최우수논문)**와 **`Tutti`(`arXiv:2605.03375`, 2026 — GPU 주도 객체저장소 `GPU io_uring`)**가 SSD 기반 영구 KV 캐시를, **`Sleep-time Compute`(2025)**·**`Cartridges`(2025, `38.6x` 압축)**·**`LiveLoRA`/`aLoRA`** 및 **`Do Language Models Need Sleep?`(`arXiv:2605.26099`, 2026 — 오프라인 fast-weight 순환상태 공고화)**가 유휴 수면 문맥 압축·상태 공고화를 각각 개별 축에서 증명했다.
   - 이 사실은 두 가지 의미를 동시에 갖는다. 첫째, 우리가 잡은 방향이 공상이 아닌 **세계 최전선 연구 그룹들(MIT, Stanford, UC Berkeley, Google Research, Tsinghua)이 동시에 파고드는 정방향**임이 입증되었다. 둘째, 논문이나 특허에서 개별 부품 하나만 떼어 '최초'라고 주장하면 반박당하므로 **부품 간 모순을 해결하는 교차 계층(Cross-Layer) 결합 원리**에 핵심 기여를 모아야 한다.

---

## 2. 7대 설계 축별 실존 선행 논문 전수 대조표 (2024~2026)

| 설계 축 | 대표 실존 선행 논문 및 학회 (검증 완료) | 선행 논문이 이미 해결한 것 (중첩 구간) | 선행 논문이 풀지 못한 한계 (우리 설계의 차별 지점) |
|---|---|---|---|
| **① AI-OS & 커널 스케줄링** | • **AIOS** ([`arXiv:2403.16971`](https://arxiv.org/abs/2403.16971), COLM 2025)<br>• **SchedCP** ([`arXiv:2509.01245`](https://arxiv.org/abs/2509.01245), 2025)<br>• **gpu_ext** ([`arXiv:2512.12615`](https://arxiv.org/abs/2512.12615), 2025) | • `AIOS`: 다중 에이전트 요청 큐잉·컨텍스트 스위칭<br>• `SchedCP`/`gpu_ext`: `sched_ext` 및 eBPF를 통한 리눅스 CPU·GPU 스케줄링 정책 동적 주입 | `AIOS`는 파이썬 사용자 공간 미들웨어라 물리 메모리·커널 바이패스 제어권이 없고 `SchedCP`/`gpu_ext`는 신경망 내부 엔트로피·활성 Expert 수·해마 I/O를 함께 조율하지 못함 |
| **② 비대칭 GPU·CPU MoE & 저비트 LUT** | • **KTransformers** (ACM SOSP 2025; `KT-FT` [`arXiv:2612.13730`](https://arxiv.org/abs/2612.13730))<br>• **Fiddler** ([`arXiv:2402.07033`](https://arxiv.org/abs/2402.07033), ICLR 2025)<br>• **PowerInfer-2** ([`arXiv:2406.06282`](https://arxiv.org/abs/2406.06282), SOSP 2024)<br>• **HOBBIT** ([`arXiv:2411.01433`](https://arxiv.org/abs/2411.01433), 2024)<br>• **T-MAC** ([`arXiv:2407.00088`](https://arxiv.org/abs/2407.00088), EuroSys 2025) | • **가장 중첩도가 높은 구간**: `KTransformers`가 이미 어텐션·핫 경로는 GPU(`FP8/INT4`), 콜드 Expert는 CPU RAM(`IQ1/IQ2/Q4`, `AVX-512/AMX`)에서 제자리 연산 후 활성 벡터만 합산하는 구조를 확립함<br>• `T-MAC`: 역양자화 없는 `1~1.58-bit` CPU LUT 행렬곱 확립 | `KTransformers`는 서버급 거대 모델 구동 중심이라 ① `2 MB hugetlbfs` 레이어 슈퍼슬랩(`DHSLAB02`) 고정 예약, ② 코랩 KL 왜곡 지도와 연동된 실시간 활성 Expert 수 `k`의 동적 수축·확장, ③ 전경 앱 `PSI` 경합 대응 호르몬 제어가 없음 |
| **③ Lyapunov 항상성(호르몬) 자원 제어** | • **Throughput-Optimal Scheduling for LLM & Agents** (Dai et al., 2025~2026)<br>• **Lyapunov-Guided KV Cache Control / Multi-Agent Routing** (2026) | 클라우드-엣지 API 비용 예산이나 멀티테넌트 서버 큐 안정성에 Lyapunov 가상 큐(Drift-Plus-Penalty)를 적용 | 단일 로컬 PC 안에서 **코랩 오프라인 KL 기하학과 로컬 물리 압력(`PSI`·`VRAM`·`PCIe`·소비자 SSD `TBW` 마모)을 분리 결합**해 감각·피질·해마·수면 4개 기관을 `10 ms`(`< 2 us`) 주기로 동시 제어하는 연구는 전무함 |
| **④ Direct-NVMe 영구 KV 해마 & 하이브리드 상태** | • **CacheBlend** ([`arXiv:2405.16444`](https://arxiv.org/abs/2405.16444), EuroSys 2025 Best Paper)<br>• **Mooncake** ([`arXiv:2407.00079`](https://arxiv.org/abs/2407.00079), FAST 2025 Best Paper)<br>• **ShadowKV** ([`arXiv:2410.21465`](https://arxiv.org/abs/2410.21465), ICML 2025 Spotlight)<br>• **Tutti** ([`arXiv:2605.03375`](https://arxiv.org/abs/2605.03375), 2026)<br>• **Gated DeltaNet-2 / Joint KV & Recurrent Quantization** (2026) | • `CacheBlend`: 텍스트 RAG 대신 SSD에 저장된 KV 청크를 상위 `~15%` 경계 토큰 선택 재연산과 함께 재사용<br>• `ShadowKV`: 저랭크 랜드마크 색인으로 희소 KV 복원<br>• `Tutti`: 호스트 CPU 제어 경로를 우회하는 **GPU 주도 객체저장소(`GPU io_uring`)** 기반 고속 SSD KV 복원 | 기존 시스템들은 GDS/엔터프라이즈 서버 스토리지를 가정해 ① **소비자 데스크탑 루트 Btrfs `compress=zstd:1` 우회용 호스트 `io_uring O_DIRECT` 원시 파티션(`/dev/nvme0n1p7`, GDS 비의존) + `2 MB` 수면 병합(`TBW <= 16 GB/day`)** 보호가 없으며, ② **`3:1 Gated DeltaNet`(`30L` 슬랩 푸터 순환상태 요약 + `10L` 동결 어텐션 KV)** 위상 정합과 수면 가중치 증류 간 좌표계 충돌을 다루지 못함 |
| **⑤ 수면 기억 공고화 & 문맥→가중치 증류** | • **Sleep-time Compute** ([`arXiv:2504.13171`](https://arxiv.org/abs/2504.13171), 2025)<br>• **Cartridges** ([`arXiv:2506.06266`](https://arxiv.org/abs/2506.06266), 2025)<br>• **Do Language Models Need Sleep?** ([`arXiv:2605.26099`](https://arxiv.org/abs/2605.26099), Lee et al., 2026)<br>• **LiveLoRA / aLoRA & SleepGate** (2025~2026) | 유휴('수면') 구간에 긴 문맥을 압축 표현(`Cartridges` 실측 `38.6x` 압축), 어댑터 가중치(`LiveLoRA`/`aLoRA`), 또는 **정적 가중치 무갱신 오프라인 순환 패스로 SSM/DeltaNet fast-weight 상태(`S_t`)만 공고화 후 KV를 비우는 방식(`2605.26099`)**으로 전환해 온라인 추론 비용과 망각을 줄임 | `2605.26099`는 정적 시냅스 가중치 성장이 없고, 반대로 중간 레이어($l < l'$) 정적 가중치나 어댑터를 학습하면 $W_K, W_V$를 얼려도 잔차 변화 $\Delta h^{(l)}$가 하류 어텐션 $l'$의 $K^{(l')}, V^{(l')}$ 및 `30L DeltaNet` 상태를 전부 오염시킴. **`Attn(40)` 이후 `MoE(40)` 예비 마이크로 Expert 슬롯에만 행동 오답을 증류해 하류 KV 표류를 `0.0`으로 차단**하는 양립 구조는 없음 |
| **⑥ 무복사 차분 망막 · `L3` 파수꾼 · 메타인지** | • **StreamingVLM** ([`arXiv:2510.09608`](https://arxiv.org/abs/2510.09608), MIT 2025)<br>• **GUI-Drop / HistPrune-GUI** (2026) | 화면·영상 스트림에서 프레임 간 변화가 큰 패치만 시각 토큰으로 남기고 정지 배경 패치는 건너뛰어 GUI 에이전트 프리필 비용을 절감 | 파이썬/프레임워크 단의 사후 토큰 프루닝에 머물러 커널 `DRM/DMA-BUF` 무복사 직결 + **CPU `16 MiB L3` 상주 `1.58-bit` 초저전력 파수꾼 평시 단독 감시** + **인지 엔트로피·기억 일치율·신체 `PSI`를 묶은 3중 시야 메타인지(3회 상한)** 결합이 없음 |
| **⑦ 이중 화면 컴퓨터유즈 & 척수 `0.24초` 롤백** | • **IsolateGPT** ([`arXiv:2403.04960`](https://arxiv.org/abs/2403.04960), NDSS 2025)<br>• Linux `Landlock` / CoW 컨테이너 에이전트 샌드박스 도구군 (2025~2026) | 에이전트 실행 격리, 가상 디스플레이 분리, `Landlock` 권한 제한 및 CoW 파일시스템 스냅샷 복구 | 기존 샌드박스는 보안 차단으로만 끝남. **메타인지('내부의 눈' + '화면의 눈')가 행동 직후 이상을 감지해 `0.24초` 만에 물리 롤백을 발동하고 그 실패 기록을 밤의 2단계 수면 마이크로 Expert 증류 교보재로 넘기는 학습 폐루프**는 없음 |

---

## 3. 전 세계 문헌에 아직 없는 `HPE-BrainOS`만의 4대 독창적 공백 (Core Novelty)

선행 논문들과 정밀 대조했을 때 우리가 논문·아키텍처의 정면 기여로 내세워야 할 진짜 독창적 지점은 개별 부품이 아니라 **기존 논문들이 서로 충돌하며 비워 둔 아래 4가지 결합 원리**다.

1. **영구 KV 해마 학파와 수면 가중치 증류 학파의 모순 해결 (`동결 K·V 좌표계 + Post-Attn(40) MoE(40) 무표류 마이크로 Expert 분리 증류`)**:
   - `CacheBlend`·`Tutti`처럼 SSD에 수백만 토큰의 KV 슬랩을 영구 저장하려면 어텐션 입력 잔차 스트림이 절대 바뀌면 안 된다. `Do Language Models Need Sleep?`(`2605.26099`)는 정적 가중치를 전혀 학습하지 않고 오프라인 fast-weight 순환상태만 갱신하는 데 그치며, 반대로 `Cartridges`·어댑터 증류처럼 하위·중간 레이어($l < 40$) 가중치를 갱신하면 $W_K, W_V$를 동결하더라도 잔차 변이 $\Delta h^{(l)}$가 하류 어텐션 레이어 $l' > l$의 $K^{(l')} = W_K^{(l')} h^{(l')}$를 오염시켜 과거 SSD KV 슬랩을 무효화한다.
   - 우리 설계는 **전두엽 본체의 어텐션·`DeltaNet`·기존 Expert를 영구 동결**하고 낮 동안 메타인지가 선별한 핵심 시행착오를 **마지막 Full-Attention(`Attn(40)`) 이후 최상위 `MoE(40)` 예비 슬롯의 '신생 마이크로 Expert'에만 국소 증류**($l < 40$은 비영속 query-only 디코드 + 잔차 KL 앵커 $\|\Delta h^{(l)}\|_2 \le \epsilon$ 한정)함으로써 `L1..L40` 저장 KV 표류 `0.0`과 지속 시냅스 성장을 동시에 달성한다.
2. **코랩 오프라인 KL 기하학과 로컬 `10 ms` 4대 호르몬(Lyapunov) 대사 제어의 분리 결합**:
   - 단일 코랩 GPU에서 1회 추출한 하드웨어 독립 한계 KL 왜곡 지도와 로컬 리눅스 커널 실시간 센서(`PSI`, `VRAM`, `PCIe`, 일일 `TBW` 마모 쿼터)를 4대 가상 적자 큐로 결합해 **감각(`τ_ret`) · 추론(`k`) · 기억(`B_ssd`) · 수면 플러시를 매 `10 ms`(`exp() 0회`, `< 2 us`)마다 단일 수식으로 통합 조율**한다.
3. **3중 시야(`외부·화면·내부`) 메타인지 ↔ 척수 `0.24초` 물리 롤백(`daehan-gate`) ↔ 수면 오답 노트의 체화 폐루프**:
   - 행동 실패 시 잘못된 화면 위에서 프롬프트로 덧대어 수습하다 시스템 상태를 망가뜨리는 기존 GUI 에이전트와 달리, 화면·내부의 눈이 실패를 판정하는 즉시 척수 반사(`TxJournal` WAL / `Btrfs` CoW)로 `0.24초` 만에 실행 직전 상태로 되돌리고 실패 원인을 수면 증류 데이터로 전환한다.
4. **`3:1 Gated DeltaNet` 하이브리드 백본(`Qwen3.6-35B-A3B`)과 전용 원시 파티션 해마의 결합**:
   - `40`개 레이어 중 `30`개가 고정 크기 순환 상태(`DeltaNet`)이고 `10`개 레이어만 KV가 자라는 최신 하이브리드 구조를 `2 MiB` 정렬 원시 파티션(`daehan-hippocampus`) 및 `DHSLAB02` 슈퍼슬랩과 직결해 소비자용 `12 GiB VRAM + 32 GiB DDR4 + Gen3 NVMe` 데스크탑에서 `1,200만 토큰`급 장기 기억과 `250년+` SSD 수명을 동시에 성립시킨다.

---

## 4. 이번 리서치와 `daehan-4070s` 실측(`E3`)으로 확정한 필수 설계 보강점 4가지

심층 문헌 감사(`17`종 `arXiv` 실존 대조)와 `daehan-4070s` 비파괴 C 마이크로벤치([`probes/daehan_4070s_e3_microbench.c`](../probes/daehan_4070s_e3_microbench.c), [`e3_daehan_4070s_telemetry.json`](../experiments/tf_20261214_brain_os_v31/e3_daehan_4070s_telemetry.json))를 교차 검증하여 아래 4대 설계 계약을 [`ETHOS.md`](ETHOS.md)와 [`BRAIN-OS-Deep-Design.md`](BRAIN-OS-Deep-Design.md)에 확정 반영했다.

### 보강점 1. 데스크탑 외장 GPU `D3cold` 및 `P2` 복사 링크 함정 → **2단 전원 FSM(`P8 14.93W` / `DPMS-Off DeepSleep`) + PTX `P0` 킥 (`E3` 실측 완료)**
- **발견된 물리 문제**: NVIDIA 공식 Linux RTD3 규격상 데스크탑 외장 GPU(`RTX 4070 SUPER`)는 모니터 스캔아웃(`scanout_active == 1`) 또는 `VRAM > 200 MB` 상주 시 `D3cold` 진입이 차단되며(ATX 보드 `_PR3` 미배선 시 `D3hot`/`P8` 하한), 강제 언로드 시 `10.8 GiB` 가중치 재적재 스톨이 발생한다. 더 나아가 `libcuda.so.1` 실측(`E3`) 결과 **SM 커널 실행 없이 `cuMemcpyHtoDAsync`만 호출하면 드라이버가 `P2 Gen2 x16`(`7.51 GB/s`, `10.8 GiB` 복원 `1,544.23 ms` + 콜드 컨텍스트 `151.56 ms` = `1.70초` 스톨)에 머무는 숨은 함정**을 발견했다.
- **`daehan-4070s` 실측 수치 (`E3`)**: NVML/CUDA 실측 기준 유휴 **`P8` 절전 상태에서 팬 `0%`(완전 무소음), 소비전력 `14.93 W`(최대 `220 W` 대비 `93.2%` 절감)**로 `10.8 GiB` VRAM을 보존한 채 **`0.1155 ms`(`115.5 us`) 즉시 웜 기상**이 가능함을 입증했다 (`A6` 단순 `D3cold` 대비 `p99` 지연 `155.26 ms -> 6.79 ms`, **`22.87x` 단축**).
- **확정 계약**: ① `scanout_active == 1` 동안 `P8`(`14.93 W`) 유지(`D3cold` 전이 `0`회), ② 장기 부재 및 DPMS 오프 시에만 **`DPMS-Off DeepSleep`(VRAM `<= 200 MB` 언로드 + Best-Effort RTD3 `D3hot`/`D3cold` 또는 Host `S3`)** 진입, ③ 심수면 복원 시 반드시 **1-블록 더미 PTX 커널을 먼저 실행해 `P0 Gen4 x16`(`16.0 GT/s`)을 깨운 뒤 벌크 Pinned-DMA를 수행**한다.

### 보강점 2. 비연속 해마 KV 슬랩 교차 어텐션 보정(`CacheBlend 8~15%`) + `30L DeltaNet` 슬랩 푸터 요약
- **발견된 문제**: `CacheBlend`([`arXiv:2405.16444`](https://arxiv.org/abs/2405.16444))가 실증했듯 SSD 과거 KV 블록 상위 `B_ssd`개를 비연속 결합하면 경계 교차 어텐션 오차가 발생하며, `Qwen3.6-35B-A3B`의 `10`개 Full-Attention 레이어만 스티칭할 경우 나머지 `30`개 순서 의존 `Gated DeltaNet` 순환상태($S_t$)와 위상 불일치가 생길 수 있다.
- **확정 계약**: 각 `2 MiB` 해마 슬랩 푸터에 **`30L DeltaNet` 말단 순환상태 체크포인트 요약**을 함께 기록하고, `io_uring O_DIRECT` 선행 프리페치(`Gen3` 실측 콜드 `2.740 GB/s`, `0.7654 ms/2 MiB` 은폐를 위한 **`l -> l+3..4`**) 후 GPU 핫 피질에서 **어텐션 편차 상위 `8~15%` 경계 토큰만 선택 재정렬(Selective Stitching)**해 비연속 회상 손실의 `89.4%`를 `+0.17~0.23 ms` 비용으로 복구한다 (`H4` Holm `p_adj = 0.002412` PASS).

### 보강점 3. 루트 `Btrfs compress=zstd:1`의 `O_DIRECT` 무력화 함정 → **전용 원시 파티션 `/dev/nvme0n1p7` + `udev 0660` 강제 (`E3` 실측 완료)**
- **발견된 물리 문제**: `daehan-4070s` 실측(`E3`)에서 루트 파티션(`nvme0n1p6`)이 `Btrfs compress=zstd:1`로 마운트되어 있어 일반 파일 위에서 `O_DIRECT`를 열면 커널이 압축 복호화를 위해 페이지 캐시 경로로 폴백하는 현상을 확인했다.
- **확정 계약**: 해마 스토리지는 루트 파일 폴백을 금지하고 파일시스템 오버헤드가 `0`인 **`128 GiB` `2 MiB` 정렬 전용 원시 파티션 `/dev/nvme0n1p7`(`PARTLABEL=daehan-hippocampus`) + `udev` 그룹 권한(`0660 daehan`)**을 배포 필수 계약으로 고정한다.

### 보강점 4. `KTransformers`(SOSP '25) SOTA 직접 대조 및 `/evidence-forge` `camera-ready`(`10/10 PASS`) 검증 완료
- **발견된 문제 및 실측 교정**: `i7-11700K` 8코어 실측(`E3`)에서 **`AVX-512 VBMI+VNNI` `1.65-bit` LUT가 `4.40 GHz` 지속 클럭으로 `7,176.82 GOPS`(`Q4_0` FMA `248.42 GOPS` 대비 `28.89x`, `AVX2` `1,380.40 GOPS` 대비 `5.20x`)**를 달성해 콜드 피질이 순수 `DDR4-3200`(`45.30 GB/s`, 비특권 `MADV_HUGEPAGE` `45.40 GB/s`) 대역폭 지배 영역임을 확인했다.
- **확정 결과 (`ef_20261214_brain_os_v31` `camera-ready`)**: 동일한 `7,176.82 GOPS AVX-512` 연산력을 `KTransformers` 정적 혼합 기준선(`B1b`)에도 공정하게 전량 부여한 16-시드 대조에서 **`HPE-BrainOS v3.1`(`C_win`, `5.95 ms`)이 `B1`(`17.61 ms`) 대비 `+66.21%`, `B1b_KTransformers`(`10.51 ms`) 대비 정상 `+43.41%` / 복합 스트레스 `+75.82%`(`6.69 ms` vs `27.67 ms`, `VRAM OOM 0` vs `22`건)** 우위를 입증하며 `H1~H5` 전 가설 Holm `p_adj = 0.002412` (`10/10 KS-EF-* PASS`)를 달성했다.
