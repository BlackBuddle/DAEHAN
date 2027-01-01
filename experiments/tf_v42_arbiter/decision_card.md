<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 | Copyright (c) 2026 BlackBuddle -->
# `/theory-forge` 판정 카드 — `v42_arbiter`

- **작성일**: `2027-01-02` | **모드**: `apply` (공정 비-스트로맨 베이스라인 보정 완료)
- **실험 워크스페이스**: `experiments/tf_v42_arbiter`
- **목표**: 3계층 워크로드 상태 규칙 + 4요인 인과 분리 + 임계 감쇠(`ζ = 1.0`, `200 ms` 히스테리시스) + 재적재 비용 인식 캐시(`GD-Size`) 조율기를 동일 임계(`256 MiB` / `free < 0.15`, 복원 `>= 0.25`, 무관 퇴거 제거) 단순 베이스라인 대비 `N = 16` 쌍 시드에서 반증 검증

## 1. 정량 검증 요약 (`E2`)

| 항목 | 공정 베이스라인 (동일 `256 MiB`/`0.15` 임계, 히스테리시스·임대·비용 미적용) | 후보 조율기 (4요인 인과 + `ζ=1.0` + `GD-Size`) | 변화량 / 판정 | 근거 (`E2`) |
|---|---|---|---|---|
| 에피소드 총 오버헤드 평균 (`N = 16`) | `3825.72 ms` | `357.71 ms` | **`-90.65%`** (`+3468.01 ms` 절감), **`PASS`** | `probe_gate.py --input results.json` |
| 95% 신뢰구간 (`Student-t` / `Bootstrap`) | — | `[3272.89, 3663.12]` / `[3303.04, 3639.26]` | `0` 미포함, **`PASS`** | `KS-BASELINE-CI` |
| Wilcoxon 부호순위 검정 (`N = 16`) | — | `p_one_sided = 0.000241` (`p_two_sided = 0.000482`, `W+ = 136`, `W- = 0`) | `p < 0.05`, **`PASS`** | `KS-WILCOXON` |
| 경량 동작 오회수 (`mouse`/`typing`/`+120..180 MiB`) | `0` 회 | **`0` 회** | 오발동 `0`, **`PASS`** | `summary.json` |
| 캐시 진동 반전 횟수 | `240` 회 (`16` 시드 합계) | **`0` 회** | `100%` 제거, **`PASS`** | `summary.json` |
| `HARD_FLOOR` OOM 돌파 횟수 | — | **`0` 회** | OOM 방어 성립, **`PASS`** | `summary.json` |
| 평균 / `p99` 연산 지연 및 메모리 비율 | `0.431 ms` / `0.523 ms` / `1.234 KiB` | `0.429 ms` (`0.997x`) / `0.522 ms` (`0.998x`) / `1.203 KiB` (`0.975x`) | 예산 이내, **`PASS`** | `KS-BUDGET-LATENCY/P99/MEM` |
| `Q8` 인과 점수 양자화 손실 | — | 평균 `357.71 ms` (`+0.00%` drop) | `< 5%`, **`PASS`** | `KS-QUANT` |
| 스트레스 2종 (`oscillating_bursty` / `thermal_cold_miss`) | — | `+95.53%` / `+90.22%` 이득 | **`PASS`** | `KS-STRESS` |
| 수치·물리 불변량 (`6/6`) | — | `GRAD/JAC/FUZZ/MONO/CONSERVE/SCALE` | **`PASS` (`6/6`)** | `check_invariants.py` |

## 2. 최종 공학 판정

- **승격 (`PROMOTE`)**: 공정 비-스트로맨 베이스라인에서도 `-90.65%` 오버헤드 절감(`Wilcoxon p = 0.000241`), 진동 `240 -> 0회`, 불변량 `6/6`을 통과하여 프로덕션 유지합니다.
