<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 | Copyright (c) 2026 BlackBuddle -->
# `/theory-forge` 판정 카드 — `w7_virtual_moe`

- **작성일**: `2027-01-01` | **모드**: `apply`
- **실험 워크스페이스**: `experiments/tf_w7_virtual_moe`
- **목표**: Dense FFN 코사인 클러스터링 Virtual-MoE 순열 등가성(`top_k = K`) 및 희소 라우팅(`top_k = K/2, 3K/4`) 반증 검증

## 1. 정량 검증 요약 (`E2`)

| 항목 | 랜덤 슬라이싱 베이스라인 | 코사인 클러스터링 순열 `P` | 변화량 / 판정 | 근거 (`E2`) |
|---|---|---|---|---|
| 무손실 `top_k = K (4/4)` 등가성 | `0-ULP` | `max_f64_abs=2.22e-16`, `0-ULP` | **`PASS`** (수학적 항등) | `probe_w7_virtual_moe.py` |
| 희소 `top_k = K/2 (2/4)` KLD (구조화 FFN) | `0.09441` nats | `0.02160` nats (`MSE 0.00708`) | `-77.12%`, `Wilcoxon p=0.000244`, **`PASS`** | `probe_gate.py --input results_topk_half.json` |
| 희소 `top_k = 3K/4 (3/4)` KLD (구조화 FFN) | `0.03869` nats | `0.00973` nats (`MSE 0.00290`) | `-74.84%`, `Wilcoxon p=0.000244`, **`PASS`** | `probe_gate.py --input results_topk_3q.json` |
| 등방성 비구조화 Stress KLD (`ETHOS < 0.10`) | `0.4326` (`K/2`) / `0.1947` (`3K/4`) | `0.3461` (`K/2`) / `0.1555` (`3K/4`) | 상대 이득 `+20%`이나 **절대 KLD `>= 0.10` -> 기본값 `REJECT`** | `summary.json` |
| 평균 / `p99` 지연 비율 (`K/2` / `3K/4`) | `1.00x` | `1.024x / 1.088x` (`K/2`), `1.115x / 1.283x` (`3K/4`) | **`PASS`** | `probe_gate.py` |
| 피크 메모리 및 `f32` 양자화 손실 | `1.000x` | `1.000x` / `0.00%` drop | **`PASS`** | `KS-BUDGET-MEM`, `KS-QUANT` |
| 수치·구조 불변량 (`6/6`) | — | `GRAD/JAC/FUZZ/MONO/CONSERVE/SCALE` | **`PASS` (`6/6`)** | `check_invariants.py` |

## 2. 최종 공학 판정 (ETHOS Cut 2 정합)

1. **`--virtual-moe-experts K` 기본값 (`top_k = K`)**: `PASS` — 수학적 `0-ULP` 무손실 항등성 및 `DHSLAB02 Q4FF` 호환성 확보.
2. **희소 `top_k < K` (`--virtual-moe-topk M`)**:
   - **상대 검증 (`probe_gate.py`)**: `PASS` (코사인 클러스터링 순열 `P`가 랜덤 슬라이싱 대비 KLD를 `74.8~77.1%` 유의하게 절감, `p = 0.000244`).
   - **보편 기본값 승격 (`ETHOS KLD < 0.10`)**: **`REJECT`** (등방성 Dense 가중치 스트레스에서 `KLD = 0.346` / `0.156`으로 `0.10` 상한 초과). 따라서 희소 `top_k < K`는 기본 비활성화 상태를 유지하며 명시적 `--virtual-moe-topk <M>` 옵트인 + `model_arch.json` 메타데이터 기록으로만 허용합니다.
