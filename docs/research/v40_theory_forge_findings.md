<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# DAEHAN v4.0 `/theory-forge` 커널 정량 반증 및 트레이드오프 아카이브

- **일자**: `2027-01-01` | **대상**: `DAEHAN (HPE-BrainOS v4.0)` `M01`–`M28`, `X01`–`X08`
- **검증 도구**: `experiments/tf_20261231_v40_kernels/probe_template.py` (`N = 12` paired seeds), `probe_gate.py` (`PASS`), `check_invariants.py` (`6/6 PASS`), Rust `E2-Spine` (`crates/daehand/tests/v40_spine_e2.rs`)

## 1. 핵심 판정 요약 (Primary Gate: `X08` `K`-행 부분공간 `lm_head`)

`POST /v1/systemone`(`noul`/`choice`/`score`)의 병목은 전체 어휘(`V`) 행렬-벡터 곱($O(VD)$) 후 소수 선택지(`K`)만 취하는 구조적 낭비입니다. `X08` `K`-행 부분공간 투영(`score_lm_head_subspace_rows_f32`)은 허용된 $K$개 행만 직접 계산하여 정보이론적 하한($O(KD)$)에 도달하며, `probe_gate.py` 9개 킬스위치 및 `check_invariants.py` 6개 불변량을 모두 통과하였습니다.

| 지표 | 전체 어휘 `lm_head` (기준선) | `K`-행 부분공간 `lm_head` (`X08`) | 개선 / 판정 |
|---|---|---|---|
| 평균 지연 ($N=12$, `12`회 반복) | `37.2086 ms` | `0.2101 ms` | **`+99.44%`** (`177.1x` 단축) |
| 95% 신뢰구간 (Student-$t$ / Bootstrap) | — | `[32.89, 41.10] ms` / `[33.61, 40.48] ms` | **`PASS`** (`ci_low > 0`) |
| Wilcoxon Signed-Rank (단측) | — | `p = 0.000244` (`W+ = 78, W- = 0`, exact) | **`PASS`** (`p < 0.05`) |
| 평균 / `p99` 지연 비율 | `1.000x` / `1.000x` | `0.006x` / `0.006x` (`0.211 ms` / `0.296 ms`) | **`PASS`** |
| 피크 메모리 비율 | `1.000x` | `0.061x` | **`PASS`** |
| `FP32` 양자화 생존 (`KS-QUANT`) | — | `0.2039 ms` (`drop = -2.94%`, `max_abs <= 1e-5`) | **`PASS`** |
| 스트레스 스위프 (`KS-STRESS`) | — | `large_vocab_2x`: `+99.69%`, `wide_subspace_k32`: `+98.12%` | **`PASS`** |
| Rust `E2-Spine` (`V=1024, K=8, D=64`) | `1024` rows | `8` rows (`128.0x` 연산 절감, `<= 1e-6` 오차) | **`PASS`** |

## 2. 왜 `M07` `RHT-128 FP8 (E4M3)`은 옵트인으로 유지하고 `I8RowScale`을 기본값으로 고수하는가

`sm_89` (Ada Lovelace) 하드웨어는 `FP8 E4M3` 텐서코어를 제공하지만, DAEHAN v4.0의 기존 트렁크 기본 포맷은 행 단위 대칭 스케일 `I8RowScale` (`1 B/elem + 4 B/row`)입니다. 헤비테일 채널 아웃라이어(`10x`)가 포함된 `12`개 시드 정량 비교 결과는 다음과 같습니다.

| 트렁크 양자화 프로파일 | 평균 코사인 유사도 | 평균 소프트맥스 KLD | VRAM 절감 vs `FP16` | VRAM 절감 vs `I8RowScale` | 최종 판정 |
|---|---|---|---|---|---|
| **`I8RowScale` (기본값)** | **`0.999935`** | **`9.96e-5`** | `-50.0%` | `0.0%` (기준) | **기본값 유지 (무드리프트)** |
| **`RHT-128 FP8 (E4M3)` (`M07`)** | `0.999621` | `5.65e-4` (**`5.67x` 열화**) | `-50.0%` | **`0.0%`** | **옵트인 전용 (`TrunkQuantProfile::OptInRht128Fp8E4m3`)** |

**핵심 결론**: `I8RowScale` 대비 추가 VRAM 절감은 `0%`이면서 3-bit 가수(`E4M3`) 양자화 잡음으로 KLD가 `5.67x` 증가하므로, `RHT-128 FP8`을 기본값으로 강제하는 것은 정확도-대비-이득이 역전됩니다. 따라서 `I8RowScale`을 기본값으로 고정하고, `sm_89` FP8 텐서코어 처리량이 필수적인 워크로드에서만 명시적 옵트인으로 활성화합니다.

## 3. 교차 커널 정량 검증 요약 (`M08`, `M11`, `M15`, `M25`, `X07`)

| 메커니즘 | 실측 수치 (`probe_template.py`, `N=12`) | 불변량 / 정확도 | 프로덕션 배선 위치 |
|---|---|---|---|
| **`M08` `pack12` (`2x BF16 -> 3 B`)** | 메모리 트래픽 **`-25.0%`** 절감 | Top-8 라우터 일치 **`100.0%`**, 코사인 `0.9970` | `daehan-contract/layout_tag.rs`, `daehan-cortex-gpu/hot_kernels/head2_q6.rs` |
| **`X07` `DHCE0002` Compact Arena** | `99,072 B -> 24,880 B` (**`3.982x`** 압축, `75%` 사멸 유닛) | `0-ULP` `Q24.40` 비트 등가 | `daehan-slab/compact_arena.rs`, `cold_pool.rs` |
| **`M11` `C=64` Chunkwise WY DeltaNet** | `L=128, C=64, d=16` 청크 병렬 정합 | 순차 점화식 대비 `max_abs_err = 1.25e-16` | `daehan-cortex-gpu/hot_kernels/deltanet_wy.rs` |
| **`M15` 단일 패스 융합 `Gate+Up+SwiGLU`** | 중간 `f32` 스크래치 `4,096 B -> 0 B` (**`100%`** 제거) | 비융합 대비 `max_abs_diff = 0.0` (`0-ULP`) | `daehan-slab/simd_q4/fused_gate_up.rs`, `cold_pool.rs` |
| **`M25` `GBNF-PDA` 강제 스팬** | 구조화 JSON 바이트 **`73.43%`** 확정 주입 | 드래프터 **`0 FLOPs`**, 탐욕 `100%` 일치 | `daehan-core/gbnf_pda.rs`, `daehanctl/openai_server.rs` |

## 4. 수치·물리 불변량 검증 (`check_invariants.py`, `6/6 PASS`)

1. **`KS-INV-GRAD`**: SystemOne `log-sum-exp` 자유에너지 기울기 vs 중심 차분 (`PASS`).
2. **`KS-INV-JAC`**: Gated DeltaNet 선형 상태 전이 $S_{t+1} = \alpha(I - \beta kk^T)S_t$ 야코비안 검증 (`PASS`).
3. **`KS-INV-FUZZ/BOUNDS`**: `VlaLatentFrame` 강성 클램프 극단값(`0`, `±1e-300`, `±1e100`) 퍼징 `[0.1, 1.0]` 경계 유지 (`PASS`).
4. **`KS-INV-MONO`**: `SpeculativeMissGate` 적중률 증가에 따른 검증 폭 $M$ 단조 비감소(`0.60`/`0.78` 임계) (`PASS`).
5. **`KS-INV-CONSERVE`**: 직교 Randomized Hadamard Transform (`RHT`) $L_2$ 에너지 보존(`tol = 1e-9`) (`PASS`).
6. **`KS-INV-SCALE`**: `K`-행 부분공간 `lm_head` 선형 투영 1차 동차 스케일 불변성(`tol = 1e-6`) (`PASS`).
