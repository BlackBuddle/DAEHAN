<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# Stage 4 의사결정 카드 (`E2` 정량 반증 완료) — `phase4_motor_sleep` (`HPE-BrainOS v3.1` Phase 4)

- **작성일**: `2026-12-14` | **모드**: `apply` (`Opus` 전면 제외, `16` 시드 쌍대 검정 + `10/10` 수리·물리 불변량 게이트)
- **대상 프로젝트**: `D:\Project_Dir\AOS` (`E-A` `7-Crate` 이중 데몬·Seat 격리 + `T-A+` `DHSLEEP1` 독립 수면 뱅크)

## 확정 아키텍처 핵심 결정
1. **`E-A` `7-Crate` 유지 & 리눅스 Wayland `Seat` 격리**: `crates/daehan-gate` 내부 `daehan-gated`(`#![forbid(unsafe_code)]`) 바이너리가 `VirtWayland`(메인 좌석 `seat0` 간섭 `0%`)와 `SharedPrimary`(`evdev` `< 10 ms` 즉시 양보 + `EV_KEY=0` 해제) 및 `< 0.24 s` 프로세스+`TxJournal` 원자 롤백을 통합 관장하며, 커널 `ioctl`은 `probes/linux_motor_wayland_probe.c`로 격리합니다.
2. **`T-A+` `DHSLEEP1` 다중 익스텐트 무표류 수면 뱅크**: 본체 3종(`DHHOT002`, `DHSLAB02` `256E`+`PleLookupPort`, `DHVIS001`)을 `100%` 읽기 전용으로 동결하고, `Layer 39`(`Post-Attn(40) MoE(40)`) 하류에만 최대 `16`슬롯(`I8RowScale` `r = 64`, 슬롯당 `410,176 B`, 세대당 `4 × 2 MiB = 8 MiB` `Gen A/B` 이중 버퍼 `CRC32C`) 코사인 마진 신뢰영역 마이크로 Expert 뱅크를 두어 **`L1..L40` KV·`30L DeltaNet` 표류 `0.0`** 및 **앵커 간섭 `0.0`**을 달성합니다.
