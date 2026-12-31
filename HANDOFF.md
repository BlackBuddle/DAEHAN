# 인계 (2026-12-31, `대한-새벽` 전수 개편 · `DAEHAN v3.6.0` 초월 이식 · 상주 재배포 및 실측 대조 완료)

## 지금 위치
- 단계: M5 (`대한-새벽 (DAEHAN-SAEBYEOK)` 7-Crate + 3-Adapter 5대 원칙 전면 개편 · 상주 재기동 · 오리지널 `DAEHAN v3.6.0` 실측 벤치마크) — **판정 대기 (커밋 · `saebyeok` 브랜치 push 결재 대기)**
- 마지막 커밋: `0c5a18a` (push: 안 함 — 현재 브랜치 `feat/rename-all-saebyeok` 미커밋 개편분 결재 대기)
- 작업 트리: 커밋 안 한 변경 있음 (`대한-새벽` 7-Crate 개명·개편, 순수 Rust JPEG 코덱, Orca `ACP v1`, Landlock ABI v8, 어댑터 3종·`systemd` 6종 격리 — 사용자 `결재:` 후 커밋 예정)
- 자동 시험: **Rust `432/432` + Python 어댑터 `102/102` = 총 `534/534` 통과** (명령: `cargo test --workspace --release --all-features` 및 3개 어댑터 `pytest -q`)

## 완료 (증거 있음)
- 정식 브랜드 · 모델 ID 통일 (`대한-새벽 (DAEHAN-SAEBYEOK)` / `daehan-saebyeok`) — `GET http://127.0.0.1:18080/v1/models` → `HTTP 200` (`id="daehan-saebyeok"`, `saebyeok-resident`·`daehan-resident`·`default` 별칭 호환)
- Orca `ACP v1` 내장 및 `OpenCode 2` 1번 줄 최상단 고정 — `saebyeokctl --version` → `daehan-saebyeok 2.1.0 (saebyeokctl, acp-1)`, `opencode2 acp` `session/new` → `row #1: DAEHAN-SAEBYEOK (대한-새벽) / 대한-새벽 · Qwen4-35B-A3B (Local 4070S)` 기본 선택 확인
- 아키텍처 경계 · 공개 위생 · `systemd` 6-유닛 불변식 검증 — `python3 scripts/verify_release_hygiene.py --strict-git-history` → `7/7 PASS` (`197/197` `.rs` 헤더, 비밀값·이메일·개인경로 `0`건), `./scripts/deploy_saebyeok_stack.sh --verify-units` → `INV-1..INV-6 PASS`
- 독립 교차 검토 Blocker/High 전수 수리 — `systemd/saebyeok-gateway.service` `saebyeok-ros` 그룹 추가, `IpcRingOpenAiBackend` `multimodal_stage_lock` 직렬화, `probes/saebyeok_landlock_exec.c` ABI v5+ 마스크 및 런타임 배선(`SAEBYEOK_LANDLOCK_ABI=8 NET_TCP_AIRGAP=1`), `saebyeok-edge.service` 기본 세션 ID 명시
- 상주 `systemd --user` 6종 안전 재기동 및 원격 보안 진단 — `systemctl --user is-active saebyeok-gated saebyeokd saebyeok-gateway saebyeok-ai-gate saebyeok-edge saebyeok-ros2-reader` → `6/6 active` (부팅 `15 s`), `python3 scripts/saebyeok_doctor_remote.py --check-rbac` → `10/10 PASS`
- 라이브 OMX VLM · JPEG 멀티모달 · 오리지널 `DAEHAN v3.6.0`(`47a07bc`) 대조 실측 — OMX 483토큰 JSON 계획 `18.75 s` (`TTFT 675 ms`, `decode 9.92 tok/s`), `image/jpeg` 멀티모달 `HTTP 200` (`5.87 s`, `'파란색'`), `27L ViT` `3,222.07 ms → 36.79 ms` (`87.58x`), `TopP` `7,738.5 µs → 291.6 µs` (`26.54x`), `CRC32C` `0.585 → 2.220 GiB/s` (`3.80x`), `gated` 무언 연결 지연 `10,139.2 ms → 2.093 ms`

## 다음 세션이 할 일 (순서대로)
1. 사용자 `결재:` 승인 후 개편 변경분을 커밋하고 `saebyeok` 브랜치(`origin` 및 권한 부여 시 `upstream` 또는 PR)에 업로드한 뒤 `/tmp/daehan_orig_*` 임시 참조 클론을 정리한다.

## 미리 승인된 것 (다음 1개 세션만 유효)
- 없음

## 사용자 확인이 필요한 것
- `feat/rename-all-saebyeok` 변경분 로컬 커밋 및 원격 `saebyeok` 브랜치 업로드 방식(`origin` push 후 `BlackBuddle/DAEHAN` PR 생성 vs `upstream` 쓰기 권한 전환 후 직접 push) 결재

## 확인하지 못한 것
- 원격 Windows 노트북에서 Tailscale HTTPS(`yb.tail1a70c9.ts.net`) 경유 실트래픽 왕복
- 루트 시스템 모드(`/etc/systemd/system`) 실설치 기동 (현재 호스트는 `systemd --user` 6종 상시 기동으로 검증 완료)

## 꼭 알아야 할 사실 · 주의
- 실행 중인 하위 에이전트 · 자식 세션: **없음 (`0`개)**
- `saebyeok-ros2-reader.service`는 이제 `RuntimeDirectory=saebyeok-ros2`(`%t/saebyeok-ros2/ros2_state.json`)로 물리 격리되어 단독 재시작해도 `saebyeokd`의 `%t/saebyeok/ipc.ring`을 지우지 않는다.
- 호스트 `:8080`(`omx_server`), `:8443`(`nova_gateway`), `:7447`(`rmw_zenohd`), `/nova_real/ai_gate/heartbeat`는 절대 건드리지 않는다.

## 최근 함정 색인 (사본)
- 원본: `docs/함정_기록.md` (마지막 10줄 사본)
- 2026-12-30 | `t0_boundary_check.py` `[dependencies]` 1줄 파서 제약: `Cargo.toml`의 `[dependencies]` 항목은 반드시 1줄 인라인 테이블 유지.
- 2026-12-30 | `taskset` 워커 수 반감 함정: 물리 P코어 8개 핀닝 시 `default_physical_p_core_worker_count(8)` 사용 필수.
- 2026-12-30 | `tailscale serve status --json` 다중 행 JSON `grep` 우회 함정: `python3` JSON 파서 + Fail-Closed 검증 사용.
- 2026-12-30 | CLI 토큰 폐기 미반영 및 덮어쓰기 부활 함정: `TokenStore` `.lock` 배타 잠금 + inode/mtime 자동 리로드 적용.
- 2026-12-30 | 라이브 `nova_station_gate` 프로덕션 하트비트 토픽 간섭 함정: 상시 대기 시 `/saebyeok/ai_gate/heartbeat` 격리 토픽 사용.
- 2026-12-30 | `systemd` `RestrictAddressFamilies` 하 CycloneDDS `AF_NETLINK` 누락 함정: `AF_NETLINK` 필수 포함.
- 2026-12-31 | 상주 `180 s` 유휴 `MADV_DONTNEED` 캐시 증발 함정: 메모리 압박·외부 VRAM 임대 시에만 선택 회수하도록 `turn_helpers.rs` 개편.
- 2026-12-31 | `RuntimeDirectory=saebyeok` 공유 삭제 및 `saebyeok-ros` 그룹 단절 함정: `RuntimeDirectory=saebyeok-ros2` 분리 및 게이트웨이 `saebyeok-ros` 보조 그룹 부여.
- 2026-12-31 | 동시 멀티모달 `DHSENS02` `ipc_0..ipc_7` 덮어쓰기 함정: `openai_server.rs` `multimodal_stage_lock` 직렬화 적용.
- 2026-12-31 | Orca `OpenCode 2` 모델 목록 알파벳순 정렬 함정: `DAEHAN-SAEBYEOK (대한-새벽)`(`daehan-saebyeok/daehan-saebyeok`)으로 1번 줄 최상단 고정.

## 코드 위치
- `crates/saebyeok-contract`, `crates/saebyeok-core`: 와이어 스키마, 순수 Rust Baseline JPEG/PNG 코덱(`jpeg_codec.rs`), `0-alloc` `TopPSamplerScratch`, Slicing-by-8 `CRC32C`
- `crates/saebyeok-slab`, `crates/saebyeok-cortex-gpu`: `i7-13700K` `cpu8` 5.4GHz 핀닝, `AVX-VNNI` `IQ4_XS`/`Q4_K`/`VQ165`, 67개 무스필(`0 B`) CUDA PTX 커널, 7-커널 배치 `27L ViT`, GPU `LmHead` LoRA
- `crates/saebyeok-gate`, `probes/saebyeok_landlock_exec.c`: 비차단 액터 IPC 게이트, `.git`/`scratch` RCE 차단, Landlock ABI v8 TCP 에어갭 헬퍼
- `crates/saebyeokd`, `crates/saebyeokctl`: `180 s` 캐시 보존, `< 50 ms` `SLOT_OFF_CANCEL_EPOCH` 취소, Pre-Body 5단 보안 게이트웨이, Orca `ACP v1`(`acp_cmd.rs`), `desktop-motor` 피처 격리
- `adapters/saebyeok-{ai-gate,edge,ros2-reader}`, `systemd/`: 독립 `Apache-2.0` 어댑터 3종 및 물리 격리된 6-데몬 유닛

## 노력 수준·모델 제안
- 출하 커밋 · 브랜치 업로드 · PR 생성: 노력 수준 **낮음**
