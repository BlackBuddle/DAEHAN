<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# Stage 4 의사결정 카드 (`E3` 실측 보정 완료) — `brain_os_v31` (`HPE-BrainOS v3.1` on `daehan-4070s`)

- **작성·보정일**: `2026-12-14` | **모드**: `invent` + **`daehan-4070s` 라이브 `E3` 마이크로벤치 실측 보정 완료**
- **대상 프로젝트**: `D:\Project_Dir\AOS` (`ETHOS.md` Option A `7-Crate` 계약 연동)
- **실측 텔레메트리**: `D:\Project_Dir\AOS\experiments\tf_20261214_brain_os_v31\e3_daehan_4070s_telemetry.json` (`probes/daehan_4070s_e3_microbench.c`)

---

## 1. `daehan-4070s` 비파괴 `E3` 마이크로벤치 핵심 실측치 및 `openspec/` v2.0 필수 계약 5건

| 계측 영역 (`daehan-4070s` 실물 `E3`) | 실측 결과 | 아키텍처 및 `openspec/` v2.0 직결 결론 |
|---|---|---|
| **① CPU `AVX-512` 지속 클럭·연산** (`8C` 물리 코어) | `Q4_0` 언팩+FMA **`248.42 GOPS`** (`4.60 GHz`) vs `AVX2` `1.65b` LUT **`1,380.40 GOPS`** (`4.60 GHz`) vs **`AVX-512 VBMI+VNNI` `7,176.82 GOPS`** (`4.40 GHz`, 클럭 오프셋 단 `-4.3%`, **`28.89x` 가속**) | `i7-11700K` `AVX-512` 스로틀링 우려 해소(`4.40 GHz` 유지). 콜드 `1.65b` 연산 시간은 `~0.21 ms`로 수렴하여 **완전한 `DDR4-3200` 대역폭 지배 영역**임을 실증 |
| **② `DDR4-3200` & `2 MiB` THP 매핑** (`2.0 GiB` 아레나) | 순차 피크 **`45.30 GB/s`** · 비특권 `madvise(MADV_HUGEPAGE)`만으로 `AnonHugePages = 2,048.0 MiB` (`100%` `2 MiB` PMD 매핑) · 동적 `120`개 Expert 스윕 **`45.40 GB/s`** vs `4 KB` 산개 `43.05 GB/s` | Ubuntu `24.04.5` 기본 `[madvise]` 정책 위에서 루트 예약 없이도 `DHSLAB02` `2 MiB` 슈퍼슬랩이 피크 `DDR4` 대역폭(`45.3 GB/s`)을 `100%` 포화시킴 |
| **③ `40`개 레이어 `8 KB` Pinned-DMA** (`libcuda.so.1`) | 레이어별 동기(`SCHED_AUTO`) **`0.5956 ms/tok`** (`14.9 us/L`) vs 스트림 파이프라이닝 비동기 **`0.4574 ms/tok`** (`11.4 us/L`) | `daehan-cortex-gpu`의 `HotCortexPort`는 레이어별 블로킹 `StreamSync` 대신 **CUDA 이벤트/스트림 파이프라이닝(`0.457 ms/tok`)**을 기본 계약으로 채택해야 함 |
| **④ `P8` 전력·웜 기상 vs 복사 전용 `P2` 링크 함정** | 휴지 **`P8 14.93 W`** (`PCIe Gen1 x16` `2.5 GT/s`, 팬 `0%`) · 상주 컨텍스트 웜 기상 **`0.1155 ms`** (`115.5 us`) · **주의**: SM 커널 없이 `cuMemcpyHtoDAsync`만 호출하면 `P2 Gen2 x16`(`7.51 GB/s`, `10.8 GiB` 복원 **`1,544.23 ms`** + 콜드 컨텍스트 `151.56 ms`)에 머묾 | ① 평시 `P8(14.93 W)` VRAM 유지의 실익이 **`1.70초` 스톨 제거**로 더 커짐. ② 장기 심수면 복원 시 반드시 **1-블록 더미 PTX 커널로 `P0 Gen4 x16`(`16.0 GT/s`)을 먼저 깨운 뒤 `DHSLAB02`/VRAM 벌크 DMA를 수행**하도록 `daehan-cortex-gpu`에 강제 |
| **⑤ `970 EVO Plus Gen3` & 루트 `Btrfs zstd` 함정** | 콜드 `2 MiB` 순차 **`2.740 GB/s` (`0.7654 ms/슬랩`)**, `4 KB` 랜덤 `O_DIRECT` **`0.2087 GB/s` (`19.63 us`)** · 루트 `nvme0n1p6` Btrfs는 `compress=zstd:1` 마운트로 `O_DIRECT`가 페이지캐시 복호화로 폴백됨; `nvme0n1p7`은 `root:disk 0660` | ① 해마 프리페치 창은 `0.765 ms/슬랩` 은폐를 위해 **`l -> l+3..4` 필수**. ② 루트 Btrfs 파일 폴백은 `O_DIRECT` 무력화를 일으키므로 **전용 원시 파티션 `/dev/nvme0n1p7` + `udev` 그룹 권한(`0660 daehan`)**을 배포 필수 요건으로 확정 |

---

## 2. `E3` 실측 상수 반영 후 16-시드 정량 반증 요약 (`probe_gate.py` & `check_invariants.py 10/10` PASS)

| 평가 지표 (`daehan-4070s`, `E3`-Calibrated `E2`) | 동질 `Q4.5` (`B1` `Fiddler`+`Quest`) | SOTA 혼합 정적 (`B1b` `KTransformers` SOSP'25) | 통과 후보 (`C_win` `HPE-BrainOS v3.1`) | 개선율 / 통계 판정 |
|---|---|---|---|---|
| **정상 `Q-ETPOT`** (`ms / q-tok`) | `17.6071 ms` (`Raw 13.18 ms`) | `10.5141 ms` (`Raw 7.00 ms`) | **`5.9497 ms`** (`Raw 5.42 ms`) | vs `B1` **`+66.21%` (`2.96x`)**, vs `B1b_KT` **`+43.41%` (`1.77x`)** (`PASS`) |
| **Wilcoxon & Bootstrap 95% CI** | 기준선 1 (`248.42 GOPS` 전량 부여) | 기준선 2 (`7,176.8 GOPS AVX-512` 동일 부여) | `W = 0`, `n = 16` | `p = 0.0004824` (`< 0.01`), vs `B1b_KT` CI `[4.459, 4.671]` (`PASS`) |
| **테일 지연 (`p99`)** | `35.27 ms` | `17.06 ms` (`A6_d3cold`: **`155.26 ms`**) | **`6.79 ms`** | `B1b_KT` 대비 `2.51x`, 단순 `D3cold`(`A6`) 대비 **`22.87x` 테일 단축** (`PASS`) |
| **복합 스트레스 `Q-ETPOT`** | `46.54 ms` | `27.67 ms` (`VRAM OOM 22`건) | **`6.69 ms`** (`VRAM OOM 0`건) | vs `B1` **`+85.62%`**, vs `B1b_KT` **`+75.82%` (`4.14x`)**, vs `B2` **`+69.86%`** (`PASS`) |
| **해마 회상률 · NVMe 수명 · 유휴 전력** | `0.9162` · `111.3 GB/d` (`14.8 yr`) · `52 W` | `0.9162` · `111.3 GB/d` (`14.8 yr`) · `52 W` | **`0.9499` · `6.87 GB/d` (`239.2 yr`) · `14.93 W`** | `A4_no_sleep`(`38.24 ms`, `18.8 yr`) 대비 **`6.43x` 지연·`12.7x` 수명 개선** (`PASS`) |

---

## 3. 확정된 다음 단계 (새 세션 인계 권장 지점)

`E3` 마이크로벤치 실측으로 모든 물리 상수와 숨은 커널/드라이버 함정 5건까지 검증 완료되었습니다. 이제 새 대화창(`/relay`)에서:
1. 본 카드와 `ETHOS.md`의 확정 사양(`MoE(40)` 무표류 정리, `0.457 ms` 비동기 Pinned-DMA, 심수면 복원 시 PTX `P0` 킥, `nvme0n1p7` `udev` 원시 파티션 계약, 문헌 교정 2건)을 `BRAIN-OS-Deep-Design.md` · `BRAIN-OS-Literature-Review.md` 및 `openspec/` v2.0에 단번에 반영하고,
2. `7-Crate` Phase 1(`DHSLAB02` + `AVX-512 VBMI` 디스패치 + `daehan-cortex-gpu`) 코드 구현으로 직행합니다.
