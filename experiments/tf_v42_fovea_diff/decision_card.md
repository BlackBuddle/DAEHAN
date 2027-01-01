<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 | Copyright (c) 2026 BlackBuddle -->
# `/theory-forge` 판정 카드 — `v42_fovea_diff`

- **작성일**: `2027-01-02` | **모드**: `apply` (공정 Full-Frame 27L ViT 베이스라인 + Naive Global Diff 비교 검증 완료)
- **실험 워크스페이스**: `experiments/tf_v42_fovea_diff`
- **목표**: 중심와(Fovea) 우선 + 원심복사(Efference-Copy) 자기동작 ROI 차감 + 픽셀 차분 타일 선택기를 Full-Frame 27L ViT 및 공정 Naive Global Pixel-Diff 대비 `N = 16` 쌍 시드에서 반증 검증

## 1. 정량 검증 요약 (`E2`)

| 항목 | 공정 베이스라인 (Full-Frame 27L ViT) | 공정 비교군 (Naive Global Diff) | 후보 선택기 (Fovea + Efference-Copy + Diff) | 변화량 / 판정 | 근거 (`E2`) |
|---|---|---|---|---|---|
| 에피소드당 ViT 패치 토큰 평균 (`N = 16`) | `47,100.0` | `5,913.5` | **`2,383.5`** | Full-Frame 대비 **`-94.94%`** (`+44,716.5` 절감), Naive Diff 대비 **`-59.69%`**, **`PASS`** | `probe_gate.py --input results.json` |
| 95% 신뢰구간 (`Student-t` / `Bootstrap`) | — | — | `[42,671.1, 46,761.9]` / `[42,934.3, 46,554.3]` | `0` 미포함, **`PASS`** | `KS-BASELINE-CI` |
| Wilcoxon 부호순위 검정 (`N = 16`) | — | — | `p_one_sided = 0.000241` (`p_two_sided = 0.000481`, `W+ = 136`, `W- = 0`) | `p < 0.05`, **`PASS`** | `KS-WILCOXON` |
| 비예상 팝업·오류 다이얼로그 재현율 (ROI 외부 + 내부 포함) | `100.0%` (`834/834`) | `100.0%` (`834/834`) | **`100.0%`** (`834/834`, 미검출 **`0`건**) | 미검출 `0`, **`PASS`** | `summary.json` |
| 스트레스 시나리오 팝업 미검출 (`high_motion` / `popup_inside_roi`) | — | — | **`0`건** (`+90.96%` / `+94.94%` 토큰 절감) | **`PASS`** | `KS-STRESS` + `summary.json` |
| 평균 / `p99` 연산 지연 및 메모리 비율 | `84.57 ms` / `92.11 ms` / `51.38 KiB` | — | `137.95 ms` (`1.631x`) / `141.71 ms` (`1.539x`) / `39.84 KiB` (`0.776x`) | 예산(`<= 2.0x`) 이내, **`PASS`** | `KS-BUDGET-LATENCY/P99/MEM` |
| `u8` 정수 휘도 양자화 손실 (`u8` vs `f64`) | — | — | 평균 `2,383.5` (`+0.00%` drop, 미검출 `0`건) | `< 5%`, **`PASS`** | `KS-QUANT` |
| 원심복사 차감 / 정적 스킵 / 안전 풀프레임 폴백 | — | — | 정적 `164,746` / 원심복사 `14,120` 타일 스킵, 풀프레임 폴백 `32`프레임 | 타일 보존 법칙 일치 | `summary.json` |
| 수치·물리 불변량 (`6/6`) | — | — | `GRAD/JAC/FUZZ-BOUNDS/MONO/CONSERVE/SCALE` | **`PASS` (`6/6`)** | `check_invariants.py` |

## 2. 최종 공학 판정

- **승격 (`PROMOTE`)**: Full-Frame 27L ViT 대비 **`-94.94%`** 토큰 절감(`>= 70%` 목표 초과, `Wilcoxon p = 0.000241`), Naive Global Diff 대비 추가 **`-59.69%`** 절감, 비예상 팝업·오류 재현율 **`100%` (`0` 미검출)**, 불변량 `6/6`을 모두 통과하여 `crates/daehan-core/src/fovea_tiles.rs`로 프로덕션 승격합니다.
