<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
<!-- Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN) -->
# Stage 4 의사결정 카드 (Decision Card) — `qwen4_universal_os` (Option `U-A`: 범용 AI-Native OS 엔진, R1 정제)

- **상태 (`Stage 1 Max-1 Refinement`)**: `STATUS: DONE` (`ua-p1-adversarial-judge` Blocker `3`건·Major `4`건·Nit `4`건 전수 해소, `docs/ETHOS.md` `37줄 <= 80줄`, 프로덕션 Rust 코드 수정 `0`건)
- **검증 근거 (`T0` / `E1` / `E2` / `E3`)**:
  - `t0_boundary_check.py`: **`PASS`** (`docs/ETHOS.md` `37줄 <= 80줄` [L16 `DHPLE001` 보강], 7-크레이트 단방향 DAG·금지 토큰 `0`건)
  - `qwen4_reference_math.md`: **`E1`/`E3` 검증 완료** (`SplitMix64` 혼합 전 `+0x9E3779B97F4A7C15` 명시 및 HF `layer_multipliers` 바이트 일치, `mtp.layers.0` `256E VQFF 579.06 MiB` 및 `I8RowScale lm_head 509.55 MB` vs `16K` 쇼트리스트 `33.62 MB` 물리 루프라인 반영)
  - `check_invariants.py`: **`PASS (14/14, 7대 불변량 전원 통과 — NaN 페일클로즈 및 FP16 1e6..1e300 오버플로 클램프 포함)`**
  - `probe_gate.py --min-seeds 16`: **`VERDICT: PASS (9/9 킬스위치 전원 통과, 동등 GPU 2D PTX 기준선 대비 +44.65%, Wilcoxon p = 0.000482, W = 0, benchmark_callables 0.740x / p99 0.827x, 실 양자화 드리프트 +0.01%)`**
  - `check_equivalence.py` (`golden_vectors_numeric.jsonl`, `36`개 벡터 / `168`개 스칼라): **`PASS (max_abs_err = 0, max_rel_err = 0)`** (`subsystem` `input` 내장, `ple_hash` 1-행 오차 검출 분할 인코딩, 단일 경로 `HybridSamMtpGate`, 4-스트림 `alpha_c` `hc4_00`)

---

## 1. Track 1 (`20.48B PLE` 메모리 계층: 실규모 `160,003,584`행 Zipf `s=1.08/0.94` 모델, 16 Paired Seeds)

호스트 물리 조건(`31.00 GiB` RAM `0 B` Swap, `DHSLAB02` `19.68 GiB` + 데스크톱 `2.20 GiB` -> 평시 가용 `9.12 GiB`, `+4.00 GiB` 압박 시 `5.12 GiB`)과 실규모 `160,003,584`행(`76 B/슬롯` -> 평시 `2,048 MiB` `28.26M`행, `+4 GiB` 압박 시 `1,296 MiB` `17.88M`행 / MTP 포함 시 `1,168 MiB` `16.11M`행) 기준 실측 결과입니다.

| 비교군 (`Track 1`) | 디스크 / 고정 점유 | 평시 / `+4 GiB` 압박 시 노출 지연 (`ms/step`) | 미은폐 NVMe I/O (`unhidden_io_ms`) | `+4 GiB` `DHSLAB02` 재읽기 / `PSI` | `+4 GiB` 하드 OOM / 페이지캐시 스래싱 | `Q4` 코사인 오차 (`1,024`행) | 판정 |
|---|---|---|---|---|---|---|---|
| **`B0_mlock_I8` (`21.10 GB` 고정/mlock)** | `21.10 GB` (비가용) | `~3.85 ms` / `7.607 ms` | 전량 동기 | — / `85.0%` | **OOM `1,024`건** / `0`건 | `< 0.0004` | **`REJECT` (하드 OOM)** |
| **`B0_mmap_Q4` (읽기전용 `mmap Q4`)** | `10.92 GB` (회수가능) | `2.003 ms` / `4.717 ms` | 전량 동기 | **`1.995 ms` / `37.5%`** | **OOM `0`건 / 스래싱 `1,024`건** | `mean 0.00388` | **`REJECT` (캐시 스래싱·PSI)** |
| **`C1` (`DHPLE001` `NF4_G32` + `Layer-0` `O_DIRECT`)** | **`10.92 GB`** (`4 KiB` 정렬, `68 B/행`) | **`0.0687 ms` / `0.0901 ms`** (`max_seed 0.1003 <= 0.15 ms`, Wilcoxon `p = 0.000482`) | **`0.0057 ms` -> `0.0271 ms`** (`spiked > steady`) | **`0.000 ms` / `2.8%`** | **OOM `0`건 / 스래싱 `0`건** | **`mean 0.00388`, `max 0.00642 <= 0.01`** | **`PASS` (채택)** |

---

## 2. Track 2 (`Qwen4-35B-A3B` 동등 GPU `2D PTX` + `1L MTP` 실물 루프라인 비교, 16 Seeds × `330`토큰/구간)

- **동등 기준선 보장**: 모든 비교군(`B0` 포함)에 조항 10 `2D PTX`를 동일 적용하였으며(`+7.54 ms` 허수아비 페널티 완전 삭제), `mtp.layers.0` 전량 물리 용량(**`256E VQFF 579.06 MiB` [`240E 542.87 MiB` RAM + `16E 36.19 MiB` VRAM] + 스파인·DeltaNet `155.81 MiB` = `734.87 MiB`**, 트렁크 탄력 청크 `2`개 점유 `h_gpu 0.788->0.784`)과 `I8RowScale lm_head` 실측 대역폭(`509.55 MB` -> GDDR6X 최소 `1.243 ms` / 실측 `1.81 ms`, 상위 `16,384` 핫 어휘 쇼트리스트 `33.62 MB` -> 최소 `0.082 ms` / 실측 `0.12 ms`)을 정직하게 반영하였습니다.

| 비교군 (`Track 2`, 전원 `2D PTX` 동일 적용) | `1L MTP` 드래프트 비용 / 총 물리 점유 | 혼합 3단계 (`ms/tok` / `tok/s`) | 코드·`<tool_call>` (`330`토큰 `tok/s`) | 한·영 자유 산문 (`330`토큰 `tok/s`) | 적대적 $\alpha \to 0$ (`330`토큰 `ms/tok` / `M=1 O_DIRECT` 대비) | Step `p99` / `max` (`<= 28 ms` WCET) | 그리디 토큰 불일치 (`5,280`토큰) | 판정 |
|---|---|---|---|---|---|---|---|---|
| **`B0` (`M=1` + `2D PTX` + `mmap Q4`)** | — / `0 MiB` | `16.253` / `61.53` | `61.47` | `61.60` | `16.269` (`61.47 tok/s`) | `16.80` / `17.06 ms` | `0`건 | 동등 GPU 기준선 (`90` 미달) |
| **`B0_odirect_m1` (`M=1` + `2D PTX` + `DHPLE001`)** | — / `0 MiB` | `14.983` / `66.74` | `66.78` | `66.74` | `14.979` (`0.00%`) | `15.32` / `15.38 ms` | `0`건 | `M=1` 천장 (`90` 미달) |
| **`B1` (`SAM` 단독 + `DHPLE001`)** | `0.002 ms` / `66 MiB` | `10.838` / `92.27` | `120.33` (`Qwen3.6` `136.47`) | **`66.57` (`< 90` 정체)** | — | `25.11` / `25.38 ms` | `0`건 | 자유 산문 `90 tok/s` 미달 |
| **`C1_full_lmhead_fixed_m2` (무게이트 전체 `lm_head` `M=2`)** | `2.55 ms` / `734.9 MiB` | `11.383` / `87.85` | `89.00` | `86.68` (`< 90`) | **`20.758` (`+38.58%` 역전)** | `21.30` / `21.41 ms` | `0`건 | **`REJECT` ($\alpha \to 0$ 역전·`90` 미달)** |
| **`C1_full_lmhead_mtp` (단일 게이트 + 전체 `248K` `lm_head`)** | `2.55 ms` / `734.9 MiB` | `9.405` / `106.32` | `124.60` | **`80.86` (`< 90` 벽)** | `15.095` (`+0.77%`) | `27.14` / `27.29 ms` | `0`건 | 전체 `lm_head` 대역폭 한계로 산문 `90` 미달 |
| **`C2_shortlist_16k_draft_mtp` (단일 게이트 + 무손실 `16K` 쇼트리스트 드래프트 + 전체 `248K` 타깃 검증)** | **`0.86 ms`** (`0.74+0.12`) / **`735.8 MiB`** | **`8.996` / `111.16`** (`f32/Q4/Q24.40`: `8.997` / `111.15`, `+0.01%`) | **`127.51`** (`SAM M=4` 우선) | **`90.15`** (`> 90+ tok/s` 돌파!) | **`15.096` (`+0.78% <= 2%`, 동등 `B0` 대비 `+7.21%` 고속)** | **`25.40` / `25.58 ms`** (`<= 28 ms`) | **`0`건 (`100%` 무손실)** | **`PASS` (최종 채택)** |

- **정책·디코드 오버헤드 (`probe_gate.benchmark_callables`, 동등 GPU `B0` vs `C2` `f32/Q4/Q24.40`)**: 평균 `0.740x <= 1.15x` (`73.73 ms / 99.58 ms`), `p99` `0.827x <= 1.20x` (`97.32 ms / 117.69 ms`), 물리 메모리 비율 `0.622x <= 1.05x` (`10.81M KiB / 17.39M KiB`, `tracemalloc` `147.3 KB / 167.1 KB`).
- **홀드아웃 미관측 시드(`400..407`, `results.json` 동기화)**: `B0 = 16.259 ms/tok` (`61.51 tok/s`) -> `C1_full_lmhead = 9.281 ms/tok` (`107.75 tok/s`) -> **`C2 = 9.079 ms/tok` (`110.15 tok/s`, 그리디 불일치 `0`건)**.

---

## 3. Stage 2 프로덕션 Rust/PTX 이식 권고안 (`Option U-A`)

- **`Option U-A [권장]`: `ETHOS.md` 조항 11~12 + 무손실 `16K` 쇼트리스트 `1L MTP` 이식**
  1. `daehan-core`: 순수 `InferenceBackendPort`, `PleRamCachePolicy` (`<= min(2 GiB, 25% free RAM)`, `16 MiB` 서브아레나, `76 B/슬롯`), 단일 경로 `HybridSamMtpGate` (`CONSEC_ZERO_BACKOFF_LIMIT = 2`, `NaN`/`Inf` 명시적 `isfinite` 페일클로즈 `h_gpu=0`/`M=1`).
  2. `daehan-contract` & `daehan-slab`: `4 KiB` 정렬 `DHPLE001` (`NF4_G32` `68 B/행`, `FP16 [-65504, 65504]` 스케일 클램프, 섹터당 `60`행 + `CRC32C`), `Layer-0` 중첩 `io_uring` `O_DIRECT` 수집기, `mtp.layers.0` `240E` 콜드 슬랩(`542.87 MiB`).
  3. `daehan-cortex-gpu` & `daehand`: 조합형 블록(`HC4` 4-스트림 개별 $\alpha_c$ `[4,8192]` GPU 융합 PTX, `QSA` `budget=2048`/`compress=4`, `GatedDeltaNet` `sigmoid` 게이트, `1L MTP` 상위 `16,384` 핫 어휘 쇼트리스트 드래프트 + 전체 `248,320` 어휘 타깃 검증) 및 외부 백엔드 어댑터 연결.
