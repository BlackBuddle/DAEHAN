<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# Stage 4 의사결정 카드 (`NEEDS_USER`) — `brain_os_v3` (`HPE-BrainOS`)

- **작성일**: `2026-12-13` | **모드**: `invent`
- **대상 프로젝트**: `D:\Project_Dir\AOS`
- **실험 워크스페이스**: `D:\Project_Dir\AOS\experiments\tf_20261213_brain_os_v3`
- **실물 기준 호스트 (`E3`)**: `AMD Ryzen 9 6900HX` (`8C/16T`, `16 MiB` L3) + `NVIDIA GeForce RTX 3070 Ti Laptop GPU` (`8,192 MiB` VRAM, 가용 `7.0 GiB`, PCIe Gen4) + `32 GiB` DDR5 + NVMe SSD
- **목표**: Homeostatic Primal-Dual Endocrine Brain-OS (`HPE-BrainOS`) — 비대칭 `GPU Q4.5 / CPU 1.65b HugePage` Co-Execution, 예측부호화 `DMA-BUF` 망막, 아데노신 수면 공고화 `Direct-NVMe` 해마 통합

---

## 1. 정량 검증 요약 (`E2` — `probe_gate.py` & `check_invariants.py` PASS)

| 항목 | 강건 베이스라인 (`B1` `Fiddler`+`Quest` 동질 `Q4.5`) | 통과 후보 (`C_win` `HPE-BrainOS`) | 변화량 / 판정 | 근거 (`E2`) |
|---|---|---|---|---|
| 핵심 지표 `Q-ETPOT` (`Profile-Host-3070Ti`) | `41.6183 ms` (`Raw 23.76 ms`) | **`7.2027 ms`** (`Raw 5.75 ms`) | **`+82.69%` (`5.78x` 가속)**, Student-t 95% CI `[33.699, 35.1321]` / Bootstrap `[33.823, 35.0818]` | `probe_gate.py` (`PASS`) |
| 핵심 지표 `Q-ETPOT` (`Profile-Desktop-4080`) | `21.64 ms` (`Raw 10.92 ms`) | **`4.72 ms`** (`Raw 3.77 ms`) | **`4.58x` 가속** (정적 `λ` `B2` 대비 `2.57x`) | `probe_brain_os_v3.py` |
| Wilcoxon Signed-Rank | — | `p = 0.000482403` (`W = 0`, `n = 16`) | **`PASS`** (`alpha = 0.01`) | `probe_gate.py` |
| 컨트롤러 평균 / `p99` 비율 | `1.00x` | `1.392x` / `1.118x` | **`PASS`** (가법 분리 14-연산 $O(1)$, 한도 `1.5x` / `2.0x`) | `probe_gate.py` |
| 피크 메모리 비율 | `1.00x` | `1.038x` (콜드 RAM `12.26 GB -> 4.37 GB`) | **`PASS`** (`64.4%` RAM 절감, OOM `0`건) | `probe_gate.py` |
| 일일 NVMe 쓰기량 / SSD 수명 | `111.28 GB/day` (`14.8 yr`) | **`6.57 GB/day` (`250.3 yr`)** | **`94.1%` 쓰기 절감** (`<= 16 GB/day` 상한 준수) | `probe_brain_os_v3.py` |
| 양자화 (`float32` 제어) | — | 손실 `-0.00%` (`7.20274 ms`) | **`PASS`** (`KS-QUANT <= 2%`) | `probe_gate.py` |
| Stress Sweep 4종 (`PSI -40%`, `60fps`, `KL +25%`, 복합) | `84.8–85.1 ms` 수준 열화 | 최악 대비도 **`+82.50% ~ +89.58%` 우위** | **`PASS`** (`stress_max_drop_rel = 0.0`) | `KS-STRESS` |
| 수치·물리 불변량 (`8/8`) | — | Grad / Jac / Fuzz / Bounds / Mono(2) / Conserve / Scale | **`PASS` (`8/8`)** | `check_invariants.py` |
| 정적 `λ` 코랩 대조군 (`B2`) 복합 스트레스 | `B2`: `24.25 ms`, NVMe **`102.58 GB/day`** (SLA 초과) | `C_win`: **`8.42 ms`**, NVMe **`0.0 GB/day`** (유휴 지연 플러시) | 정적 `λ`의 비정상 붕괴 반증 | `probe_brain_os_v3.py` |

*(주의: 평온 상태 기본 시나리오에서 고정 휴리스틱 `A2_no_lyapunov_endocrine`는 `Q-ETPOT 7.15 ms`로 `C_win` `7.20 ms`와 동률이나, `C_win`은 Raw 지연 `5.75 ms` vs `6.62 ms`로 `13%` 더 빠르며 비정상 `PSI`/`60fps` 폭주 시 `TBW`·큐 폭주를 동적으로 억제합니다.)*

---

## 2. 복잡도 보정 ROI (Complexity-Adjusted ROI)

| 평가 축 | 단순 베이스라인 (`B1`/`B2`) | `HPE-BrainOS` 도입 | 비고 |
|---|---|---|---|
| 핵심 성능·내구 이득 | 기준선 (`0%`) | `Q-ETPOT` **`+82.7%`**, RAM `-64.4%`, NVMe 쓰기 `-94.1%` | 8 GiB VRAM 한계 실질 돌파 |
| 구현 및 유지보수 복잡도 | 기존 추론기 수준 | 제어기 핵심 `~140 LOC` (`Tier 2 Bounded Module`), 0 외부 의존성 | 가법 분해 1D 탐색 3회로 단순화 |
| 런타임·하드웨어 마진 | `p99` 지연 `68.84 ms`, SSD `14.8 yr` | `p99` **`9.60 ms`**, SSD **`250.3 yr`**, OOM `0` | `float32` 무손실 |
| 실패 시 폴백 용이성 | N/A | `Brainstem Hard Clamp` (`NaN`/`PSI>=25%`/`VRAM>=98%` 시 `(k=3, b=1, tau=0.85, flush=0)` 즉시 복귀) | 결정적 안전선 보장 |
| **복잡도 보정 ROI 판정** | 기준선 | **`높음 (PASS — Tier 2)`** | Theory-Slop 배제 기준 충족 |

---

## 3. 기각된 대안 및 선행연구 차별화 (`KS-U5`)

- **`B0_llamacpp_layer_offload_q4` (`720.52 ms`, 기각)**: 레이어 스왑 PCIe 병목 + OS 페이지 캐시 NVMe 스래싱으로 실용성 상실.
- **`B1_fiddler_quest_homogeneous_q4` (`41.62 ms`, 비교 베이스라인)**: 기존 `Fiddler`+`Quest` 동질 `Q4.5` 분할은 `8 GiB` VRAM에서 콜드 Expert `78.7%`가 `12.26 GB` DDR5 대역폭과 FMA 연산(`220 GOPS`)을 포화시키고 NVMe `111.28 GB/day`를 소모합니다.
- **`B2_static_lambda_offline_router` (`19.63 ms`, 복합 스트레스 `24.25 ms` / `102.58 GB/day`, 기각)**: 코랩에서 고정 `λ`로 학습한 라우터는 로컬 `PSI` 압박과 `TBW` 수명 제약을 인식하지 못해 스트레스 상황에서 붕괴합니다.
- **`A1_no_asymmetric_lut` (`16.27 ms`) / `A4_no_sleep_coalescing` (`29.94 ms`, 기각)**: 비대칭 `1.65-bit` `2 MB` HugePage LUT와 아데노신 수면 병합 중 하나만 빠져도 지연·SSD 수명이 `2.3x~4.1x` 악화됩니다.

---

## 4. 사용자 선택안 (`STATUS: NEEDS_USER`)

- **A안 (아키텍처 재구성 착수)**: `HPE-BrainOS`를 새 프로젝트 정체성으로 확정하고, 기존 `docs/` 및 `openspec/` 개편(기존 `daehan-slab`/`daehan-core`를 콜드 HugePage 피질·내분비 제어기로 재편)으로 진입합니다.
- **B안 (2-Wave 외부 적대적 심사 선행)**: 본문 포팅 전에 `/theory-forge` `invent` 2-Wave 심사(`prior-art-killer` + `claude-opus-5-5-high` `theory-judge`, 별도 서브에이전트 쿼터 사용 승인 필요)를 먼저 통과시켜 논문/특허급 논리 허점을 1회 더 털어냅니다.
- **C안 (기관별 프로토타입 우선 착수)**: 전체 OS 통합 전 [① 뇌하수체 코랩 KL 민감도 추출+Lyapunov 제어기 / ② 해마 Direct-NVMe `2 MB` 수면 슬랩 포맷 / ③ 망막 `DMA-BUF` 차분 게이트] 중 하나를 골라 실제 코드/모델 프로토타입부터 검증합니다.

> **승인 요청**: 위 **A / B / C**안 중 진행 방향을 회신해 주시기 바랍니다. (프로덕션 코드 변경 및 물리 하드웨어 `E3` 실험은 사용자 승인 전까지 보류합니다.)
