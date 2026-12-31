<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# Changelog — HPE-BrainOS (DAEHAN)

## [3.1.0] - 2026-12-15

### Added
- **커널 회수 가능 `DHSLAB02` & 백그라운드 자동 회수 (ETHOS Clause 13)**:
  - 읽기 전용 `DHSLAB02` 콜드 전문가를 단일 경로 파일 기반 `ReadOnlyFileMmap` (`MAP_SHARED` + `MADV_HUGEPAGE`)으로 전환하여 익명 전체 복사를 제거하고 `MADV_DONTNEED` 즉시 회수 지원.
  - `daehand` 내부 `500 ms` 주기 백그라운드 `PSI`/`MemAvailable`/VRAM/유휴 회수 루프 및 `daehanctl reclaim-memory` 추가 (`daehan-4070s` 유휴 회수 후 `MemAvailable 27.65 GiB`, 가용 VRAM `8.98 GiB`, `0` OOM 기상 복귀).
  - `ModelArchSpec` + 실시간 가용 VRAM 기반 동적 청크 슬롯·핫 전문가 배분 정책 구현 (고정 `40L`/`256E` 하드코딩 제거, `--vram-headroom-pct >= 12`).
- **`4 MiB` 프레임 IPC, 진정한 토큰 SSE 스트리밍 & 상주 OpenAI 게이트웨이 (ETHOS Clause 14)**:
  - `MAP_SHARED` 링의 `4 KiB` 단일 패킷 상한을 극복하는 바운드 `<= 4 MiB` 프레임 IPC(`DHFR`) 및 토큰 단위 스트리밍(`DHST`) 프로토콜 도입.
  - 바운드 16-워커 `daehanctl serve-openai` (`top_p`, `stop`, `tools`/`tool_calls`, 클라이언트 단선 즉시 취소) 및 상주 `daehan-openai.service` (`http://127.0.0.1:8080/v1`) 구축 (`TTFT 776.98 ms < total 1553.94 ms`, 동시 `GET /v1/models` `3.04 ms`).
- **멀티턴 Prefix KV / `DeltaNet` 재사용 & 무재시작 라이브 핫스왑**:
  - 최장 일치 프리픽스 KV 및 `DeltaNet` 상태를 `0.0` 드리프트로 복원하는 `PrefixStateSnapshot` 구현 (`Qwen3.6` `4.13x`, `Qwen4` `3.65x` 프리필 가속, 비트-정확 동치).
  - `daehanctl model-swap` / `model-unload` 무재시작 라이브 35B 모델 핫스왑 및 장시간 프리필·스왑 중 `systemd WatchdogSec=15s` 유지 스레드 추가.
- **범용 `InferenceBackendPort`, `Qwen4-35B-A3B` (`20.5B PLE` + `HC4`/`QSA`/`1L MTP`) 및 `hot_kernels/` 모듈화 (ETHOS Clauses 11–12)**:
  - `daehan-core::InferenceBackendPort`로 네이티브(`Qwen3.6`/`Qwen4`/Dense)와 외부(`Ollama`/`llama-server`/OpenAI) 백엔드를 통합 OS 루프 아래 일원화.
  - `DHPLE001` `O_DIRECT` 바운드(`<= 2 GiB`) `W-TinyLFU` 캐시, GPU 융합 `HC4`/`QSA`/`1L MTP` 커널, `daehanctl import` 범용 임포터 구현 (`Qwen3.6` **`124.86 tok/s`**, `Qwen4` **`124.60 tok/s`**, `100%` 무손실 greedy 동치).
  - `crates/daehan-cortex-gpu/src/hot_kernels/` 5모듈 분리로 단일 모놀리스 해소.

### Verified (`E2` / `E3` on `daehan-4070s`)
- **종단 OS 폐루프 `E3` 실증 (라이브 `Qwen4-35B-A3B` + `daehan-gated` + `DHSLEEP1`)**:
  - 지각(`SensoryRing` `DHSENS01`/`DHVIS001`): 정적 `10/10` 프레임 `0` 토큰 억제(`P8LightSleep`, `0` 디스크 쓰기) 및 유의 변화 즉시 기상(`P0Active`, `435.7 MiB` ViT 지연 적재).
  - 척수 보안: 라이브 `<tool_call>` 실행, `Tainted` 쓰기 Fail-Closed(`APPROVAL_REQUIRED` `HMAC-SHA256`, 단조 오염), `VirtWayland` `seat_daehan` 격리(`0.200 ms`), 물리 `evdev` `< 10 ms` 선점(`0.190 ms`, `0` stuck keys), `100/100` 레드팀 차단.
  - 원자 롤백: 라이브 명령 오류 `20.600 ms`, 파일 변이 오류 `25.908 ms` (SHA-256 `100%` 복원), 격리 `TxJournal` WAL + 가상 자식 프로세스 종료 `31.046 ms` (`terminated_children=1`, `orphan_tombstones=0`, Layer 39 CRC32C 에피소드).
  - 수면 증류(`DHSLEEP1`, `Post-Attn(40) MoE(40)`): `generation_epoch 0 -> 4` (`GenB`, `3` 활성 슬롯, `104.69–167.96 ms`), `kv_drift = 0.0`, `anchor_interference = 0.000000`.

### Security & Hardening
- Wave 3 감사 Major 4건·Nit 4건 해소: `DHFR` 조립기/대기 응답 바운드 및 `30 s` TTL 만료 회수, HTTP 요청 라인/헤더/바디 DoS 상한(`8 KiB` / `64 KiB` / `8 MiB`), `PrefixStateSnapshot` 경계 검증, `t0_boundary_check.py` 전 항목 통과.
