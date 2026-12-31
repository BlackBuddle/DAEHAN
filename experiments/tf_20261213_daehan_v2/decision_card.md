<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 | Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN) -->
# Stage 4 의사결정 카드 (`E2 Verified` — Wave 2 Max-1 보정 완료) — `daehan_v2`

- **작성일**: `2026-12-13` | **모드**: `invent`
- **대상 프로젝트**: `D:\Project_Dir\AOS`
- **실험 워크스페이스**: `experiments/tf_20261213_daehan_v2`
- **목표**: Unified Prefill+KV-Prefix+L3-Spillover Roofline, Ridge Speculative Control, PSI Tail-Latency Bound, and CFG-Transactional Rollback for Zero-VRAM AI-Native Linux OS (`DAEHAN`)

---

## 1. 정량 검증 요약 (`E2` — `Profile-L` 16-시드 주 게이트)

| 항목 | 공정 강력 기준선 (`B1` MoE 16B-A3.2B Q4, 동등 Prefix) | 통과 후보 이론 (`C_win_daehan`) | 변화량 / 판정 | 근거 (`E2`) |
|---|---|---|---|---|
| 핵심 지표 ($J = \text{ETPOT}$, 낮을수록 우수) | `63.5140 ms/tok` (`15.75 tok/s`) | **`23.1947 ms/tok`** (`43.11 tok/s`) | **`+40.3193 ms/tok` 단축 (`+63.48%` 개선, `2.738x` 가속)**<br>Student-$t$ 95% CI `[40.1093, 40.5293]`<br>Bootstrap 95% CI `[40.1206, 40.4932]` | `probe_gate.py` (`PASS`) |
| Wilcoxon Signed-Rank (`n = 16`) | — | `p = 0.000482403` (`W = 0`, `16/16` 전승) | **`PASS`** (`alpha = 0.01` 대비 20배 하회) | `probe_gate.py` (`PASS`) |
| 제어 커널 평균 / `p99` 연산 지연 비율 | `1.000x` | `1.368x` / `1.273x` | **`PASS`** (상한 `1.500x` / `2.000x` 이내) | `probe_gate.py` (`PASS`) |
| 제어 커널 피크 메모리 비율 | `1.000x` | `1.124x` | **`PASS`** (상한 `1.500x` 이내; 모델 상주 RAM `9.00 GB -> 3.71 GB`) | `probe_gate.py` (`PASS`) |
| 양자화 (`float32` + `.daehan-slab` `Q0.16`) | — | 평균 `23.1947 ms/tok` (손실 `-0.00%`) | **`PASS`** (상한 `2.00%` 이내, `B1` 대비 `+40.3193 ms/tok`) | `KS-QUANT` (`PASS`) |
| 최악 Stress Margin (4종 전수 `n = 16`) | `105.16 ms/tok` (`-40%` CPU/DRAM 경합) | `76.08 ms/tok` (`+29.08 ms/tok`, **`+27.66%` 우위**) | **`PASS`** (OOD `-0.28`: `+60.37%`, `8K` 30% 콜드: `+46.66%`, `12GB` 압박: `+38.65%`) | `KS-STRESS` (`PASS`) |
| 수치·물리 불변량 (`9`종 게이트) | — | **`9/9 PASS`** | **`PASS`** (해석적 기울기, `2x3` 야코비안, 극한 퍼징 `[0,1]`/`[1,4]`, 단조성 3종, 실제 L3/DRAM 바이트 보존, 1차 동차성) | `check_invariants.py` (`PASS`) |
| 32-벡터 골든 등가성 스키마 검증 | — | `32/32` 레코드 (반올림 타이 제거, `-128`·비32배수 포함) | **`PASS`** (6종 커널 ABI 확정; Rust `daehan_bench` 직결 준비 완료) | `build_golden_vectors` (`PASS`) |

---

## 2. 2-프로파일(`Profile-D` & `Profile-L`) 8-Arm 단일요인 Ablation (`E2`)

| Arm ID | `Profile-D` (`16C / 64 MiB L3 / 78 GB/s / AVX-512`)<br>`ETPOT` (`Decode` / `TTFT`) | `Profile-L` (`Ryzen 9 6900HX 8C / 16 MiB L3 / 56 GB/s / AVX2`)<br>`ETPOT` (`Decode` / `TTFT`) | 가중치 RAM | 물리적 검증 결과 |
|---|---|---|---|---|
| `B0_dense_14B_Q4_mmap` | `164.80 ms/tok` (`110.48 ms` / `3476.7 ms`) | `246.57 ms/tok` (`157.43 ms` / `5704.8 ms`) | `7.88 GB` | 매 토큰 `7.88 GB` 순차 DRAM 읽기 병목 (`6.1` / `4.1 tok/s`) |
| `B1_moe_16B_A3_2B_Q4_mmap` | `42.73 ms/tok` (`28.80 ms` / `891.5 ms`) | `63.51 ms/tok` (`40.73 ms` / `1458.1 ms`) | `9.00 GB` | 공정 MoE 기준선 (`23.4` / `15.7 tok/s`, 연속 전문가+100% 세션 Prefix) |
| `A1_ablation_no_hugepage` | `20.69 ms/tok` (`15.13 ms` / `355.7 ms`) | `30.26 ms/tok` (`21.27 ms` / `575.2 ms`) | `3.71 GB` | `4KB` 포아송 읽기 증폭(`77.6%` 터치) + dTLB 패널티로 `C_win` 대비 `+30~43%` 지연 증가 |
| `A2_ablation_no_tmac_lut` | `34.64 ms/tok` (`20.81 ms` / `884.7 ms`) | `56.40 ms/tok` (`33.77 ms` / `1448.7 ms`) | `3.71 GB` | 동일 `1.65b` 삼진 가중치에서 LUT 제거 시 `Profile-L` `2.43x` 저하 |
| `A3_ablation_fixed_k16` | `28.49 ms/tok` (`22.94 ms` / `355.4 ms`) | `45.76 ms/tok` (`36.78 ms` / `574.9 ms`) | `3.71 GB` | 과투기($K=16 > K_{\text{ridge}}$)가 CPU 연산 천장을 돌파해 디코드 `2.59x` 역전 |
| `A4_ablation_no_kv_prefix` | `184.49 ms/tok` (`8.94 ms` / `11235.1 ms`) | `298.68 ms/tok` (`14.21 ms` / `18205.5 ms`) | `3.71 GB` | 무상태 콜드 Prefill 재연산으로 멀티턴 유효 지연 `12.7~12.9x` 폭증 |
| `C_win_unclamped_32MB_on_16MB_L3` | `14.78 ms/tok` (`9.22 ms` / `355.4 ms`) | `24.74 ms/tok` (`15.75 ms` / `574.9 ms`) | `3.71 GB` | `16 MiB` L3에서 `32 MB` 상주 시 순환 축출 스래싱 발생 |
| **`C_win_daehan` (최종 후보)** | **`14.49 ms/tok`** (`8.94 ms` / `355.4 ms`)<br>**`69.0 tok/s`** (디코드 **`111.88 tok/s`**) | **`23.19 ms/tok`** (`14.21 ms` / `574.9 ms`)<br>**`43.1 tok/s`** (디코드 **`70.38 tok/s`**) | **`3.71 GB`** | **`B0` 대비 `11.37x`/`10.63x`, `B1` 대비 `2.95x`/`2.74x` 가속**; L3 클램프(`<= 5.15 MiB`)로 `Profile-L` `+6.23%` ETPOT (`+9.78%` 디코드) 개선 |

- **Proposition 3 (`PSI` `25.0 ms <= 50 ms` 수렴 & M/M/1/PS `p99` 보호)**: `cpu_some = 32%`, `mem_some = 18%` 부하 주입 시 `25.0 ms` 내에 워커를 `50%`(`8->4` / `16->8`)로 감축하고 $K^* \to 1$로 전환하여 포그라운드 `p99` 지연을 `211.84 ms -> 24.13 ms`(`8.78x` 단축)로 억제합니다. `12 GB` 호스트에서는 `ElasticHugePagePolicy`가 작동해 `400 MB` 라우터로 축소 생존합니다.
- **Proposition 4 (폐쇄형 `SafeExecSpec` + `HMAC` + Btrfs $O(1)$ vs `ext4` $O(N_{\text{files}})$)**: 적대적 셸·인자주입·Bidi·미승인 `Tainted` 패킷 `7/7` 전수 차단($\Pr[\text{shell\_exec}] = 0$) 및 정상 `SafeExecSpec::GitStatus` 통과를 확인했습니다.

---

## 3. 후속 실행 권고안

- **A안 (채택 — Stage 3 6-Crate Rust 구현 및 `check_equivalence.py` + WSL2 커널 검증)**: 본 Wave 2 Max-1 보정 사양과 32개 `golden_vectors.jsonl`을 기준으로 `daehan-contract -> daehan-core -> {daehan-slab, daehan-gate} -> {daehand, daehanctl}` 병렬 구현 및 `E2` 검증을 즉시 착수합니다.
