# 02. Neon 교차 리뷰어 2: 계층 아키텍처 · 보안 · ROS 2 물리 안전 줄단위 검토서

- **작성**: Neon 교차 리뷰어 2 (`Gemini Neon (High)` / 노력 수준: 높음)
- **작성일**: 2026-12-30
- **검토 대상**:
  1. `PLAN.md`, `docs/specs/01..11` (전 11개 스펙 문서 전수 대조, 중점: `03`, `05`, `07`, `09`)
  2. `docs/audits/03_DAEMON_CORE_AUDIT.md`, `docs/audits/04_GATE_CTL_AUDIT.md`
  3. `scripts/t0_boundary_check.py`, `Cargo.toml`, `docs/ARCHITECTURE.md`, `docs/ETHOS.md`, `crates/daehan-gate`, `crates/daehanctl`, `crates/daehan-contract`, `crates/daehan-core`, `crates/daehand` (`git diff` 실측 포함)
- **수정 범위**: 본 리뷰 문서 단독 생성 (소스 파일 및 타 문서 미수정, 비밀값·이메일 `0`건).

---

## 0. 결론 · 근거 · 가정 · 한계

### 0.1 핵심 결론 (Executive Summary)

1. **구현 착수 전 SSOT 단일화 필수 (현재 `git diff = 0`줄, 문서 모순 `12`개 축 적발)**:
   - `git diff crates/daehan-gate crates/daehanctl crates/daehan-contract crates/daehan-core crates/daehand`는 현재 **`0`줄 변경(`HEAD = 5332e99`, `BlackBuddle/DAEHAN` 원본 직후 상태)**이다. 지금이 구현 착수 전 드리프트를 봉합할 유일한 골든타임이다.
   - 11개 스펙 문서와 `PLAN.md` 사이에서 **게이트웨이 포트 5중 혼재(`8080`/`8088`/`8081`/`18080`/`47900`)**, **크레이트명·DAG 3파전(`daehan-*` 7-crate vs `saebyeok-*` 9-crate vs `09` 역전 DAG)**, **토큰 형식·스코프 충돌(`sbk_` 2스코프 vs `sbt_` 3스코프 vs `view` 무인증)**, **VRAM Tier 역전(3-Tier vs 5-Tier & `12,288` vs 실측 `12,282 MiB`)**, **10 Hz 하트비트 CPU 코어 충돌(`CPUAffinity=0 2` vs `16 17`)**, **외부 크레이트 `0`개 위반(`tokio`/`serde`/`libc`/`nix` 혼입)**, **`unsafe` 5파일 화이트리스트 불일치** 등 총 **12개 구조적 모순**을 전수 적발했다.
2. **치명적(P0) 보안·물리 안전 논리 허점 3대 영역 발견**:
   - **Pre-Body 보안 게이트**: `tailscale serve` 경유 모든 원격 연결의 TCP `peer_addr`은 `127.0.0.1`이므로, 소켓 피어 기준 10회 실패 300초 차단은 **원격 공격자 1명이 로컬 CLI·`Auraji`·정상 노트북 전체를 300초 마비시키는 Self-DoS 허점**이 된다. 또한 `01`의 루프백 무인증 `/ui`·`?ticket=` 쿼리 티켓은 `03`/`09`의 불변식과 정면 충돌하며, `BufReader` 기본 버퍼링은 `VerifiedBodyPermit` Typestate의 `0-Byte Pre-Auth` 보증을 런타임에서 우회할 수 있다.
   - **`daehan-gated` Fail-Closed**: 현행 `solace_bridge.rs:466-501, 537-555`는 1회용 토큰 선소비 + Best-effort Fail-Open이며, `crypto.rs:256-277` 및 `daehan-gated.rs:229-266`은 예측 가능 논스·키를 사용한다. 신규 설계(`03`)에서도 `daehan-gated` 일시 재시작 시 순수 추론(`Tier 0`) 전체를 `/readyz 503`으로 막을지 부작용 경로(`Tier 2/3`)만 막을지 내부 모순이 있고, `02`의 `saebyeokctl` 내부 Linux 커널 샌드박스(`unshare`/`pivot_root`/`seccomp`)는 `#![forbid(unsafe_code)]` + 외부 크레이트 `0`개 조건에서 컴파일 자체가 불가능하다.
   - **NOVA 10 Hz 하트비트 ESTOP 방어**: `05` §3과 `09` §5.1이 `saebyeok-ai-gate.service`를 **`CPUAffinity=0 2`**에 배치했으나, `cpu0, cpu2`는 `saebyeokd`의 GPU Graph 메인 런처 및 100% 영구 스핀 P코어(`08` §4.2)와 **정면 충돌**해 지터·ESTOP 위험을 유발한다. 또한 `chronyc` `< 10 ms`를 기동 시(`ExecStartPre`) 1회만 검사해 런타임 시계 드리프트를 방치하고 있으며, `saebyeokd` 장애 시와 `saebyeok-edge` 비전 장애 시의 하트비트 의미 분리가 누락되어 있다.
3. **`T0` 게이트(`scripts/t0_boundary_check.py`)는 현재 시점에서도 즉시 `FAIL` (`EXIT=1`)**:
   - 실측 실행 결과 `docs/specs/07_LAYERED_ARCHITECTURE_AND_XTASK.md` 등 3개 문서가 `LEAK_PATTERNS`에 걸려 즉시 실패했다. 아울러 현행 `t0_boundary_check.py`는 `daehan-*` 7개 크레이트, 1줄 `[dependencies]` 파서, `docs/ARCHITECTURE.md`·`docs/ETHOS.md(<=80줄)`를 하드코딩하고 있어 `07`의 9-Crate 개편·패키지 별칭·`09`의 가상 `unsafe` 5파일 목록과 **7개 지점에서 정면 충돌**한다.
4. **권고**: 구현 코드 수정 전 **§5의 14항목 SSOT 체크리스트**를 먼저 단일 정본으로 확정하고, `PLAN.md`·`docs/specs/*`·`scripts/t0_boundary_check.py`를 동기화한 뒤 M0~M3 구현에 진입해야 한다.

### 0.2 근거 (실측 및 직접 열람)

- **직접 실행 검증**:
  - `git status -s` / `git diff crates/daehan-gate crates/daehanctl crates/daehan-contract crates/daehan-core crates/daehand`: 추적 코드 변경 `0`줄 (`HEAD = 5332e99`).
  - `python3 scripts/t0_boundary_check.py`: `EXIT=1` (`T0 BOUNDARY CHECK: FAIL`, 3개 문서 패턴 매칭 실측).
  - 정적 스캔: `crates/**/*.rs` 98개 파일 중 상단 5줄 `SPDX-License-Identifier` 보유 78개(20개 미보유), `crates/daehan-gate/src/ipc_server.rs` 내 `SO_PEERCRED`/`peer_cred` 호출 `0`건.
- **직접 열람 근거**: `PLAN.md`, `docs/specs/01..11`, `docs/audits/03_DAEMON_CORE_AUDIT.md`, `docs/audits/04_GATE_CTL_AUDIT.md`, `docs/design_input/reports/07_carbon_deep1_ai_code.md:245-280`, `docs/결정_기록.md`, `docs/함정_기록.md`, `docs/ARCHITECTURE.md`, `docs/ETHOS.md`, `scripts/t0_boundary_check.py:1-257`, `Cargo.toml`, `crates/{daehan-gate,daehand,daehanctl}/Cargo.toml`, `crates/daehanctl/src/openai_server.rs:755-850`, `crates/daehanctl/src/solace_bridge.rs:460-560`, `crates/daehan-gate/src/confinement.rs:1-160`.

### 0.3 가정 (Assumptions)

1. 본 프로젝트는 `docs/결정_기록.md`에 따라 **Linux 전용, 안 A(`DAEHAN` 직접 개조), 외부 크레이트 `0`개 코어 원칙**을 유지한다.
2. 실기 호스트는 `Ubuntu 24.04+`, `i7-13700K` (물리 P코어 `0,2,4,6,8,10,12,14` / SMT `1,3,5,7,9,11,13,15` / E코어 `16..23`, `AVX2+AVX-VNNI`, `AVX-512` 미지원), `RTX 4070 SUPER` (실측 `12,282 MiB` VRAM), 기존 점유 포트 `8080`(`omx-digital-twin`), `8443`(`nova_gateway`), `7447`(`rmw_zenohd`, `Domain 32`), `18765`(`omx-mychew-pick`) 환경이다.
3. `03_DAEMON_CORE_AUDIT.md`와 `04_GATE_CTL_AUDIT.md`가 보고한 소스 줄번호 중 본 리뷰에서 직접 재열람한 핵심 보안 경로(`openai_server.rs`, `solace_bridge.rs`, `confinement.rs`, `t0_boundary_check.py`) 외 나머지 항목은 해당 감사서의 실측 근거를 교차 인용한다.

### 0.4 한계 (Limitations)

1. 본 리뷰는 읽기 전용 정적 교차 검토이며 `cargo test`, `cargo build`, ROS 2 런타임(`nova_gateway` 실구동 토폴로지), Tailscale/systemd 실기 테스트는 수행하지 않았다(미확인 런타임 전제는 본문에 "미확인" 명시).
2. `docs/specs/01`, `02`, `08`의 대용량 파일은 핵심 섹션 직접 열람과 전수 정규식 교차 스캔을 병행했으며, `PLAN.md`·`03`·`04`·`05`·`06`·`07`·`09`·`10`·`11`·`03_AUDIT`·`04_AUDIT`·`t0_boundary_check.py`는 전문 열람했다.

---

## 1. 11개 스펙 문서 + `PLAN.md` 모순 · 드리프트 전수 적발표

| 번호 | 드리프트 축 | 충돌 스펙 및 정확한 위치 | 충돌 내용 (실측 인용) | 심각도 |
| :---: | :--- | :--- | :--- | :---: |
| **D-01** | **게이트웨이 기본 포트 5중 혼재** | • `design_input/07`:254,263 (`47900`)<br>• 현행 코드 `openai_server.rs:61` (`8088`), `mcp_server.rs:17` (`8080`)<br>• `01` §0, `02` §0, `03` §0, `04` §2.3, `PLAN.md` §4 M2 (`8081`)<br>• `PLAN.md` §2.2, `04` §4, `05` §1, `07` §1.3, `08` §4.2, `09` §0.3 (`18080`) | `01`/`02`/`03`은 `127.0.0.1:8081`(+ SSH 터널 `18081:8081`)로 설계한 반면, `05`/`07`/`08`/`09`는 `127.0.0.1:18080`으로 확정. 특히 **`09` `T0-5`는 `:8081` 문자열 잔존 자체를 `Exit 15` 오류로 차단**해 `01`/`02`/`03`/`PLAN.md` M2와 정면 충돌. | **P0** |
| **D-02** | **크레이트명 · 개수 · DAG 3파전** | • `PLAN.md` §2.1 & `10` §2: **신규 크레이트 0개**, `daehan-*` 7-Crate 유지 (`openai_server.rs`는 `daehanctl` 내)<br>• `07` §2.2~2.3: **9-Crate 5계층** (`saebyeok-contract/core/gate/d/gateway/ctl` + `xtask`, `daehan-slab/cortex-gpu`만 유지, L3 수평 의존 0건)<br>• `09` `T0-1`: `daehan-contract`(L0) → `daehan-core`(L1) → `{slab,gpu,gate}`(L2) → **`saebyeok-gateway`(L3) → `{saebyeokd, saebyeokctl}`(L4)** | ① 7-Crate 유지 vs 9-Crate 개편 미합의. ② `07`은 `saebyeok-gateway`가 `saebyeokd`를 비링크 분리(둘 다 L3 병렬)하는 반면, `09` `T0-1`은 **`saebyeokd`가 `saebyeok-gateway` 상위(L4→L3 의존)로 역전된 DAG**를 오라클로 강제. | **P0** |
| **D-03** | **독립 어댑터 프로세스 명칭 드리프트** | • `PLAN.md` §2.2, `05`, `07`, `08`, `09`: `saebyeok-edge`, `saebyeok-ai-gate`, `saebyeok-ros2-reader`<br>• `PLAN.md` §4 M3 표, `01` §2, `02` §0, `04` §2.4: `saebyeok-nova-vision`, `saebyeok-heartbeat`, `saebyeok-ros-ro` | 같은 `PLAN.md` 내부에서도 §2.2와 §4 M3 표의 서비스명이 다름. `systemd` 유닛명·`pidof` 스크립트(`09` §5.3)·`T0` 경로 규칙이 깨짐. | **P1** |
| **D-04** | **`PolyForm` ↔ `Apache-2.0` 경계 허점 (4건)** | • `03` §3.4, §4.3: `PolyForm` `saebyeok-gateway`가 `/v1/infer` (`512 KiB`) 직접 라우팅<br>• `05` §1~2, `07` §4.2, `09` §5.1: `/v1/infer`는 `Apache-2.0` `saebyeok-edge`(`:8444`, `2 MiB`) 단독<br>• `07` §4.2: `/run/saebyeok/ros2_sensory.ring` C-ABI 링 공유<br>• `07` `G03`: `crates/**/*.rs` 전수 `SPDX` 상단 5줄 강제 (실측 98개 중 20개 미보유) | ① `03`대로 게이트웨이가 `/v1/infer`를 중계하면 `PolyForm` 프로세스가 `NOVA` L3 비전 경로에 개입해 라이선스·지연(`<=80 ms`)·바디 상한(`512 KiB` vs `2 MiB`)이 동시에 깨짐. ② 공유메모리 바이너리 레이아웃을 `PolyForm` 크레이트에서 복사하면 파생 저작물 시비 소지. | **P0** |
| **D-05** | **토큰 형식 · 스코프 · 저장 파일 3중 충돌** | • `03` §3.1~3.4: `sbk_<scope>_<8hex>_<64hex>` (`81 B`), `tokens.json`, **2스코프 상호 배타**(`Infer`로 `/mcp` 허용, `Admin`으로 추론 `403`)<br>• `06` §2, `07` `G06`, `09` `T0-5`/`RT-047..048`: `sbt_<id>.<secret>`, `tokens.toml`, **3스코프**(`infer`/`mcp`/`admin`, `infer`로 `/mcp` 호출 시 `403`)<br>• `01` §2~§3.1: `view`/`infer`/`admin` 3스코프 + 루프백 `/ui` 무인증 + `?ticket=` SSE 쿼리 | 접두사(`sbk_` vs `sbt_`), 스코프 체계(`infer`의 `/mcp` 허용 여부, `admin`의 추론 허용 여부), 저장 포맷(`tokens.json` vs `tokens.toml`), `/ui` 인증 여부(`01` 무인증 허용 vs `03` `401` 필수)가 정면 충돌. | **P0** |
| **D-06** | **Pre-Body 게이트 단계 · 헤더/바디 상한 · 타임아웃 불일치** | • 단계 수: `PLAN`/`06`/`07`/`09` = **5단**, `03` = **7단계** (`Stage 0..6`)<br>• 헤더 총 상한: `07` = `8 KiB`, `09`(`RT-001`) = `16 KiB`, `03` = `32 KiB`<br>• 헤더/바디 타임아웃: `09` = `2 s`/`5 s`, `03` = `5 s`/`10 s`<br>• 텍스트 바디 상한: `03` = `1 MiB`, `06`/`07`/`09`(`RT-005`) = `2 MiB`<br>• 이미지 해상도 상한: `03` = `12 MP`, `09`(`RT-084`) = `16 MP` | `03` 스펙대로 구현하면 `09`의 레드팀 테스트(`RT-001` 16KiB, `RT-003` 2s, `RT-005` 2MiB, `RT-084` 16MP)가 자동으로 실패하고, 반대로 `09`대로 구현하면 `03` 계약을 위반함. | **P0** |
| **D-07** | **VRAM Tier 번호 체계 & 물리 용량 역전** | • `01` §4.1, `07` §3.2: **5-Tier** (`Tier 0` = OS `1,280 MiB`, **`Tier 1` = 비전 `768 MiB`**, `Tier 2` = Lease, `Tier 3` = LLM 가중치, `Tier 4` = KV), `TOTAL_CHUNKS == 192` (`12,288 MiB`)<br>• `PLAN.md` §2.2, `05` §2, `08` §5.3, `09` §5.1: **3-Tier** (**`Tier 0` = 비전 `768 MiB`**, `Tier 1` = LLM `6,656 MiB`, `Tier 2` = Lease 최대 `8,192 MiB`), 실측 **`12,282 MiB`** (`191 × 64 + 58 MiB`) | 같은 "Tier 0"가 `01`/`07`에서는 OS 마진, `05`/`08`/`09`에서는 비전 추론을 의미함. 또한 실측 `12,282 MiB` 환경에서 `01` §4.1의 `TOTAL_CHUNKS == 192` (`12,288 MiB`) `debug_assert!`는 물리 용량보다 6 MiB 커서 불변식 실패 위험. | **P0** |
| **D-08** | **10 Hz 하트비트 CPU 코어 정면 충돌 (실차 안전)** | • `05` §3, `09` §5.1: `saebyeok-ai-gate.service`에 **`CPUAffinity=0 2`**, `Nice=-10`<br>• `04` §2.4: E코어 `16-23`<br>• `08` §4.2: **`CPUAffinity=16 17`**, `CPUSchedulingPolicy=fifo`, `CPUSchedulingPriority=50` (E-Cluster 0 전용) | `PLAN`/`04`/`07`/`08`/`10` 전부 `cpu0, cpu2`를 `saebyeokd` 추론 물리 P코어(`0,2,4,6,8,10,12,14`)로 점유(`08`에서는 영구 스핀 루프). `05`/`09`대로 `cpu0,2`에 하트비트를 얹으면 추론 스핀과 정면 경합해 ESTOP 위험. | **P0** |
| **D-09** | **런타임 제어 HTTP 경로 & `IpcControlOp 11..13` 순서 불일치** | • HTTP: `01` (`/v1/runtime/{status,lease,release,unload,swap,events,sse-ticket}`), `03` (`/v1/runtime/{status,lease,release,evict}` + `/v1/models/{load,unload}` + `/ui/events`), `05` (`/v1/vram/lease`), `PLAN`/`09`/`10` (`/v1/runtime/{status,lease,release,unload}`)<br>• `IpcControlOp`: `10` §1 (`11=Status, 12=Lease, 13=Release`) vs `03_DAEMON_CORE_AUDIT.md` §3.2 (`11=Acquire, 12=Release, 13=Status`) | 같은 번호 `11, 12, 13`에 문서마다 다른 연산을 매핑. `daehan-contract`와 `daehand`/`daehanctl`을 각기 다른 문서를 보고 구현하면 IPC 와이어가 즉시 손상됨. | **P1** |
| **D-10** | **외부 크레이트 `0`개 원칙 위반 스펙 혼입** | • `01` §3.3 (`208`행): `tokio::sync::broadcast::channel`<br>• `02` §1 (`57`행): `libc`, `nix`/`rustix`<br>• `09` (`RT-063`, `RT-071`, `FZ-2`): `#[serde(deny_unknown_fields)]`, `serde_json`, `jsonschema::is_valid`, `cargo-fuzz`/`proptest` | `PLAN.md`, `07` `G01`, `t0_boundary_check.py:110`은 코어 워크스페이스 외부 크레이트 `0`개를 절대 불변식으로 강제. 위 스펙은 컴파일·T0 통과 불가. | **P0** |
| **D-11** | **`unsafe` 5파일 격리 화이트리스트 불일치** | • `t0_boundary_check.py:23-29` & `07` §5.3: `daehan-slab/src/{aligned_arena.rs, simd_avx2.rs, simd_avx512.rs}`, `daehan-slab/tests/zero_alloc_hotloop.rs`, `daehan-cortex-gpu/src/cuda_driver_ffi.rs` (실존 5파일)<br>• `09` §1.2 `ALLOWLIST_UNSAFE_5`: `daehan-contract/src/ipc_shm.rs`, `daehan-slab/src/slab_mmap_odirect.rs`, `daehan-slab/src/vq_lut_simd.rs`, `daehan-cortex-gpu/src/cuda_driver_ffi.rs`, `daehan-gate/src/os_sandbox_ffi.rs` | `09` §1.2의 5개 중 4개는 존재하지 않는 파일명이며, 심지어 `#![forbid(unsafe_code)]` 크레이트인 **`daehan-contract`(Layer 0)**와 **`daehan-gate`(Layer 2)**에 `unsafe`를 허용하는 치명적 위반. | **P0** |
| **D-12** | **런타임 소켓/IPC 경로 드리프트** | • 현행 코드: `/run/daehan/ipc.ring`, `/run/daehan-gate/agent.sock`<br>• `01`/`02`/`design_input/07`: `/run/user/$UID/saebyeok.sock`<br>• `03`/`07`: `/run/saebyeok/ipc.ring`, `/run/saebyeok/control.sock`, `/run/saebyeok/ros2_sensory.ring`, `/run/daehan-gate/agent.sock` | 시스템 서비스(`User=saebyeok`, `/run/saebyeok/*`)와 사용자 세션(`$UID`, `/run/user/$UID/saebyeok.sock`) 경로가 혼용되어 `Auraji`/`saebyeokctl` 연동 시 `ENOENT` 발생. | **P1** |

---

## 2. 보안 게이트 · `daehan-gated` Fail-Closed · `NOVA` 10Hz 하트비트 방어 논리 허점 심층 분석

### 2.1 Pre-Body 보안 게이트 방어 논리 허점 (5건)

1. **[P0] 루프백 역프록시(`tailscale serve`) 환경에서의 피어 기반 `429` 브루트포스 Self-DoS (`03` §3.3, `09` `RT-051..053`)**:
   - **허점**: `tailscale serve`가 역프록시로 트래픽을 `127.0.0.1:18080`에 전달하므로 게이트웨이가 보는 TCP `peer_addr`은 **모든 원격 기기와 로컬 프로세스가 동일하게 `127.0.0.1`**이다. 그런데 `09` `RT-053`은 전달 헤더를 무시하고 소켓 피어 기준으로 10회 실패 시 `429` 잠금을 요구하며, `RT-052`는 잠금 기간(`300 s`) 중 **유효한 토큰까지 차단**하도록 규정한다. 결과적으로 오설정된 클라이언트 1대 또는 원격 공격 시도가 무효 토큰을 10회만 보내면 **로컬 `saebyeokctl`, `Auraji` VRAM Lease, 정상 노트북 전체가 300초간 동시 마비(Self-DoS)**된다.
   - **보완**: ① 로컬 UDS(`/run/saebyeok/control.sock`, `SO_PEERCRED` UID 검증)를 로컬 CLI/Lease 제어 경로로 분리해 HTTP 브루트포스 잠금의 영향을 받지 않게 격리하고, ② HTTP 인증 실패 버킷은 `(token_id_prefix)` 단위(`10회/60s` → 해당 `token_id`만 `300 s` 잠금)와 미등록 `token_id` 전용 버킷(`unknown_id` 전역 `30회/60s` → 미등록 ID 시도만 `429` 차단, 등록·유효한 타 기기 `token_id`의 정상 추론은 영향 없음)으로 분리해야 한다.
2. **[P0] `01`의 루프백 무인증 `/ui` 및 `?ticket=` 쿼리 인증의 신뢰 모델 붕괴 (`01` §3.1 vs `03` §2.3, §3.3)**:
   - **허점**: `01` §3.1은 "`Tailscale-User-Login` 및 프록시 헤더가 없는 루프백 접속은 읽기 전용 조회(`view`) 무인증 허용"이라 설계했다. 그러나 `03` §2.3이 정확히 지적했듯 프록시 헤더는 비특권 로컬 프로세스(악성 브라우저 확장·로컬 스크립트 등)가 임의로 생략하거나 위조할 수 있으므로 **헤더 부재 = 로컬 신뢰 사용자**라는 가정은 거짓이다. 또한 `GET /v1/runtime/events?ticket=<id>`는 `03` §3.3과 `09` `RT-041..042`의 "URL 쿼리 인증 영구 금지" 불변식에 위배되며 프록시 로그 노출 위험을 만든다.
   - **보완**: `GET /ui` 정적 셸(HTML/CSS/JS, 민감 데이터 `0 B`)만 무인증 허용하고, `/v1/runtime/status` 및 `/v1/runtime/events`는 **루프백 포함 전면 Bearer 헤더 필수**로 통일한다. 브라우저 SSE는 `EventSource` 대신 `fetch()` + `ReadableStream`으로 `Authorization: Bearer` 헤더를 직접 전송하면 `?ticket=` 쿼리가 완전히 불필요해진다.
3. **[P1] `VerifiedBodyPermit` Typestate와 `BufReader` 선읽기 누수 (`07` §3.3 vs `openai_server.rs:761-785`)**:
   - **허점**: `07` §3.3은 `VerifiedBodyPermit`으로 컴파일 타임 `0-Byte Pre-Auth`를 보증한다고 했으나, `openai_server.rs:761`처럼 `BufReader::new(stream)`(기본 `8 KiB` 내부 버퍼)으로 헤더를 읽으면 단일 `read()` syscall이 헤더 끝 `\r\n\r\n` 뒤의 요청 본문 바이트를 이미 유저스페이스 버퍼로 읽어 들인다. 또한 이후 `03` §5.3의 `250 ms` 피어 단절 감시를 원본 `TcpStream::peek`로 수행하면 `BufReader` 버퍼와 소켓 커서 불일치가 발생한다.
   - **보완**: Pre-Body 단계에서는 `BufReader`를 쓰지 않고 고정 상한(`16 KiB`) 바이트 슬라이스에 직접 `read()`하며(또는 `read` 후 남은 바디 슬라이스 포인터를 `VerifiedBodyPermit` 통과 시에만 소비), Stage 0~6 실패 시 버퍼를 즉시 폐기하고 `stream.shutdown(Shutdown::Both)` 후 `drop`한다.
4. **[P1] `FunnelGuard` 30초 감시 공백 및 샌드박스 내부 실행 실패 시 Fail-Open 누락 (`03` §2.3, §6.2)**:
   - **허점**: `03` §6.2의 `saebyeok-gateway.service`는 `ProtectSystem=strict`, `IPAddressDeny=any`, `User=saebyeok`을 적용하는데, §2.3의 `FunnelGuard`가 매 `30 s`마다 `/usr/bin/tailscale serve status --json`을 실행하려면 `/run/tailscale/tailscaled.sock` 접근 권한이 필요하다. 권한 부족이나 `tailscale` 바이너리 오류로 명령이 실패했을 때 `FunnelLatchedLockdown`으로 Fail-Closed할지, 경고를 낼지 명세가 빠져 있어 **침묵 Fail-Open** 가능성이 있다.
   - **보완**: `saebyeok-gateway` 기동 시 1회 + 주기 감사에서 `tailscale serve status --json` 파싱 자체가 실패(단, 오프라인 로컬 전용 `--local-only` 모드 제외)하면 경보 + Fail-Closed 정책을 명시하고, 유닛에 `ReadOnlyPaths=/run/tailscale/tailscaled.sock` 및 최소 그룹 ACL을 선언해야 한다.
5. **[P1] `Scope::Admin` 상호 배타 규칙과 `opencode2`/`/ui` 실사용 마찰 (`03` §3.4 vs `09` `RT-047..048`)**:
   - **허점**: `03` §3.4는 `Scope::Admin` 토큰으로 `/v1/chat/completions` 호출 시 `403`, `Scope::Infer` 토큰으로 `/mcp` 호출 시 허용인 반면, `09` `RT-047`은 `Scope::Infer`로 `/mcp` 호출 시 `403`을 요구한다. 이대로 두면 `saebyeokctl`·`opencode2`·`/ui` 간 토큰 배포 정책이 꼬인다.
   - **보완**: 3스코프(`infer`, `mcp`, `admin`)를 명확히 분리하되 **상호 배타(최소 권한)**를 유지: `infer` = 추론/조회 전용, `mcp` = `/mcp` + 조회 전용, `admin` = 모델 스왑/VRAM Lease/토큰 관리/조회 전용(추론 불가).

### 2.2 `daehan-gated` Fail-Closed 방어 논리 허점 (4건)

1. **[P0] 현행 코드의 이중 Fail-Open 및 1회용 토큰 선소비 (`crates/daehanctl/src/solace_bridge.rs:466-501, 537-555`)**:
   - 직접 열람 확인 결과, `handle_approve`는 `466-468`행에서 `fsm.approve()`로 1회용 승인 토큰을 **먼저 소비**한 뒤 `483-501`행에서 `// Best-effort spinal audit hook`으로 `gate_agent_sock` 미존재·연결 실패·`submit_action` 실패(`let _ = ...`)를 모두 무시하고 `200 OK`를 반환한다. `handle_rollback` (`537-555`) 역시 `ReleaseAll` IPC 실패를 무시한다. `04_GATE_CTL_AUDIT.md`의 지적(`SEC-SOL-01`, `SEC-SOL-02`)이 100% 사실임을 재확인했다.
2. **[P0] `saebyeokctl` Linux 커널 샌드박스(`02` §2.2)의 `#![forbid(unsafe_code)]` 구현 불가능 모순**:
   - **허점**: `02` §2.2는 `crates/saebyeokctl/src/runtime/linux_sandbox.rs`에서 `unshare(CLONE_NEWUSER|...)`, `pivot_root`, `prctl(PR_SET_NO_NEW_PRIVS)`, `Landlock`, `seccomp-bpf`를 직접 호출하고 외부 크레이트 `libc`/`nix`/`rustix`를 쓴다고 명세했다. 그러나 `saebyeokctl`(`daehanctl`)은 `#![forbid(unsafe_code)]` + 외부 크레이트 `0`개 크레이트다. 순수 `std`만으로는 해당 커널 syscall을 호출할 수 없으므로 **현재 아키텍처 불변식 하에서 컴파일 자체가 불가능**하다.
   - **보완**: 선택지 2개 중 1개를 SSOT로 확정해야 한다 — **(추천안 A)** 기존 `probes/*.c` 패턴처럼 독립 C11 최소 샌드박스 래퍼 바이너리(`saebyeok-sandbox-exec`, `execve` 직접 호출, `0` 셸, `T0` C11 프로브 감사 대상) 또는 `systemd-run --user --scope` + `bwrap`/전용 헬퍼로 커널 격리를 분리해 Rust 코어 `#![forbid(unsafe_code)]`와 외부 크레이트 `0`개를 100% 유지; **(대안 B)** `daehan-gate`를 `unsafe` 격리 크레이트로 격하(`ETHOS.md` Revision Trigger 재개정 필요 — 비권장).
3. **[P1] `daehan-gated` 재시작 시 `Tier 0` 순수 추론 차단 모순 (`03` §5.2 vs §6.3)**:
   - **허점**: `03` §5.2는 `/readyz`의 6대 조건 중 3번에 `gate_connected == true && !gate_latched_fault`를 넣어 `daehan-gated`가 2초간 재시작되는 동안 **부작용이 전혀 없는 순수 추론(`Tier 0`)까지 `503`으로 거부**되게 했다. 반면 `03` §6.3 5번은 "부작용 수반 요청 처리 중" `daehan-gated` 오류 시 `503` 차단이라 기술해 내부 모순이 존재한다.
   - **보완**: `gate_latched_fault == true`(롤백 실패·파일 무결성 불확실)일 때는 전체 잠금(`503`)하되, 부작용 `0`건인 순수 추론(`Tier 0`)의 가용성 정책과 부작용 도구(`Tier 2/3`)의 Fail-Closed 정책을 `/readyz` 필드(`inference_ready` vs `actuation_gate_ready`)로 분리 명시한다.
4. **[P1] Unix 도메인 소켓 `SO_PEERCRED` 부재 & 예측 가능 암호화 원시함수 (`daehan-gate`)**:
   - 실측 확인 결과 `crates/daehan-gate/src/ipc_server.rs`에는 `SO_PEERCRED`/`peer_cred` 검증이 **`0`건**이다. 디렉터리 권한(`0700`) 설정 실수 시 `agent.sock` ↔ `approve.sock` 경계가 무너질 수 있다. 또한 `crypto.rs:256-277`(`generate_nonce_16`) 및 `daehan-gated.rs:229-266`의 의사난수 생성은 `/dev/urandom` Fail-Closed 읽기로 즉시 교체해야 한다.

### 2.3 `NOVA` 10 Hz 하트비트 ESTOP 방어 논리 허점 (5건)

1. **[P0 — 실차 ESTOP 직접 위험] `saebyeok-ai-gate`의 `CPUAffinity=0 2` 배치 오류 (`05` §3, `09` §5.1)**:
   - `05` §3과 `09` §5.1은 `saebyeok-ai-gate.service`에 `CPUAffinity=0 2`, `Nice=-10`을 배정했다. 그러나 `cpu0, cpu2`는 `saebyeokd` 추론 물리 P코어(`0,2,4,6,8,10,12,14`, 특히 `08` §4.2의 GPU Graph 메인 런처 `cpu0` 및 `zero-futex` 100% 영구 스핀 워커 `cpu2`)와 **정확히 겹친다**.
   - **수정 필수**: `08` §4.2대로 **`CPUAffinity=16 17` + `CPUSchedulingPolicy=fifo` + `CPUSchedulingPriority=50` + `MemorySwapMax=0`**으로 E-Cluster 0에 물리 격리해야 P코어 스핀·L1/L2 캐시 스래싱·GPU 인터럽트와 100% 분리된다.
2. **[P0] `chrony` `< 10 ms`의 `ExecStartPre` 단발 검증 한계 (런타임 시계 드리프트 미감지)**:
   - **허점**: `05` §1·§3과 `09` `RT-099`는 `chronyc -c tracking` `< 10 ms`를 서비스 기동 전(`ExecStartPre`) 1회만 검증한다. 데스크톱이 수 시간 가동되며 NTP 단절·서스펜드 복귀 등으로 시계 오프셋이 실측 `-33.918 ms` 수준을 넘어 `-50 ms`에 도달해도 실행 중인 `saebyeok-ai-gate`는 이를 모른 채 비정상 타임스탬프를 계속 발행해 실차 급정지(ESTOP)를 유발할 수 있다.
   - **보완**: 하트비트 데몬 내부에 `5 s` 주기 비차단 시계 건강 감시(Linux `adjtimex(2)` / `clock_adjtime` 또는 별도 비실시간 감시 스레드의 `chronyc` 조회 — 실시간 10 Hz 송신 루프를 절대 블로킹하지 않음)를 추가해 `|offset| + root_dispersion >= 10 ms` 시 경고 비트, `>= 25 ms` 시 안전 degraded 전이를 강제해야 한다.
3. **[P0] `saebyeokd` 장애 vs `saebyeok-edge` 비전 장애의 하트비트 의미 미분리 (`05` §3, `09` `RT-100`)**:
   - **허점**: `09` `RT-100`은 `saebyeokd` `SIGKILL` 중에도 10 Hz 하트비트를 정상 유지(`gate_lock == 0`, `estop == 0`)하게 요구한다. LLM(`saebyeokd`) 재기동으로 로봇이 급정지하지 않는 것은 타당하나, 하트비트 페이로드에 **`l3_vision_ok` (Tier 0 `saebyeok-edge` 생존 여부)**와 **`l4_planner_ok` (`saebyeokd` 생존 여부)**가 분리되어 있지 않으면, 정작 장애물 탐지를 담당하는 `saebyeok-edge`까지 죽었을 때도 로봇이 정상 주행을 계속하는 위험이 발생한다.
   - **보완**: `/nova_real/ai_gate/heartbeat` 메시지에 `link_alive` (데몬 생존), `l3_vision_healthy` (`:8444/healthz` 2 Hz 비차단 확인), `l4_llm_healthy` (`:18080/healthz`) 비트를 명확히 분리하고, `saebyeokd` 단독 장애는 `l4_llm_healthy=false`로만 표시(주행 ESTOP 미유발), `saebyeok-edge` 장애는 로봇 측 안전 정책과 연동되도록 계약을 명시한다.
4. **[P1] `MemorySwapMax=0`만으로는 파일 페이지 폴트·Python GC Pause 미방어**:
   - **허점**: `MemorySwapMax=0`은 익명 메모리 스왑만 막을 뿐, 메모리 압박 시 파일 기반 페이지 캐시(`.so`, Python 바이트코드)가 회수되었다가 재로드되는 **Major Page Fault(`10~200 ms`)**와 Python `rclpy`의 주기적 GC Pause는 막지 못한다. `10 Hz` (`100 ms` 주기)에서 `p99.9 <= 120 ms` (`max < 150 ms`)를 보증하려면 이 둘이 치명적 지터 원인이 된다.
   - **보완**: `saebyeok-ai-gate.service`에 `MemoryLow=256M`, `LimitMEMLOCK=infinity`를 부여하고, 구현체 초기화 완료 후 `mlockall(MCL_CURRENT | MCL_FUTURE)` + (Python 구현 시) `gc.disable()` 정적 할당 루프 또는 C++(`rclcpp`)/Rust 경량 데몬 채택을 권장한다.
5. **[P1] `saebyeok-ros2-reader`의 `LOCALHOST` 설정과 실차(RPi5) 토픽 수신 토폴로지 전제 미확인**:
   - **허점**: `PLAN.md` §2.2와 `05` §3은 `saebyeok-ros2-reader`에 `ROS_DOMAIN_ID=96` + `rmw_cyclonedds_cpp` + `LOCALHOST`를 지정했다. 이 설정이 성립하려면 데스크톱 상주 `nova_gateway`(`:8443`, `Domain 96`)가 원격 RPi5의 `/nova_real/*` 9개 토픽을 데스크톱 로컬 DDS로 재발행(브리지)하고 있어야 한다. [미확인]: `nova_gateway`가 실제로 9개 토픽 전부를 로컬 DDS에 재발행하는지 M3 착수 전 `ros2 topic list`로 실기 확인이 필요하다.

---

## 3. `T0` 게이트(`scripts/t0_boundary_check.py`)와 신규 설계 간 충돌 분석 (7건)

현재 저장소에서 `python3 scripts/t0_boundary_check.py`를 직접 실행한 결과 **이미 `EXIT=1` 실패 상태**이며, 신규 스펙 적용 시 아래 7개 충돌이 발생한다.

| 충돌 ID | `t0_boundary_check.py` 위치 | 현행 규칙 | 신규 설계와의 구체적 충돌 | 해결 방향 |
| :---: | :--- | :--- | :--- | :--- |
| **T0-C1** | `70-74`, `203-220` | `git ls-files --others` 전 파일에 금지 라이선스 문자열(`A`+`GPL`) 광역 매칭 | **[실측 즉시 FAIL 확인]** `docs/specs/07_LAYERED_ARCHITECTURE_AND_XTASK.md`, `docs/design_input/reports/03_opus1_robotics.md`, `08_carbon_deep2_robotics_code.md` 3개 문서가 정책 설명 문구 때문에 즉시 `EXIT=1` 실패. | `LEAK_PATTERNS`의 라이선스 침투 검사는 `Cargo.toml`, `LICENSE*`, `crates/**`, `adapters/**`, `scripts/**` 코드/매니페스트 범위로 한정(또는 문서의 금지 정책 문구 오탐 분리). |
| **T0-C2** | `15-58` | `EXPECTED_WORKSPACE_CRATES` = `daehan-*` 7개 고정, `ALLOWED_CRATE_DEPS`에 `daehanctl -> daehand` 포함 | `07`대로 `saebyeok-*` 9개 크레이트(`saebyeok-gateway`, `xtask` 신설)로 개편하거나 `10`대로 `daehan-*` 7개를 유지하되 `daehanctl -> daehand`를 끊을 때 테이블 불일치로 즉시 `FAIL`. | SSOT(D-02)에서 **M0~M2 7-Crate 유지 vs M2 `saebyeok-gateway` 분리** 단계별 마이그레이션 일정을 확정하고 `t0_boundary_check.py`와 동시 갱신. |
| **T0-C3** | `98-112` | `[dependencies]`를 1줄 문자열 `line.split("=", 1)[0]`로만 파싱 | ① `07` §1.2의 Cargo 패키지 리네임(`daehan-contract = { package = "saebyeok-contract", ... }`)은 좌변 키(`daehan-contract`)가 `ALLOWED_CRATE_DEPS`의 `saebyeok-contract`와 불일치해 즉시 `DAG violation`. ② 멀티라인 `[dependencies.foo]` 파싱 불가. | Python 3.12 표준 `tomllib.loads()`로 `Cargo.toml` 파서를 교체하고, `package` 리네임 키와 실제 패키지명을 정확히 해석하도록 개조. |
| **T0-C4** | `224-239` | `docs/ARCHITECTURE.md`에 7개 `daehan-*` 존재 확인 + `docs/ETHOS.md <= 80줄` 강제 | 크레이트 리네임·`saebyeok-gateway` 추가 시 `docs/ARCHITECTURE.md` 미갱신이면 즉시 `doc-drift` 실패. (`ETHOS.md`는 현재 40줄로 여유 있음). | 크레이트 구성 변경 커밋에서 `docs/ARCHITECTURE.md`와 `t0_boundary_check.py`를 원자적으로 동시 갱신. |
| **T0-C5** | `23-29`, `154-184` | `5/7` 크레이트 `#![forbid(unsafe_code)]`, `ALLOWED_UNSAFE_FILES` 실존 5개 파일 고정 | ① `09` §1.2의 가상 5파일(`daehan-contract/src/ipc_shm.rs`, `daehan-gate/src/os_sandbox_ffi.rs` 등)은 `T0`와 정면 충돌. ② `02` §2.2의 `saebyeokctl/src/runtime/linux_sandbox.rs` syscall 직접 호출도 `forbid(unsafe_code)` 충돌. | `ALLOWED_UNSAFE_FILES`는 현행 실존 5파일(`aligned_arena.rs`, `simd_avx2.rs`, `simd_avx512.rs`, `zero_alloc_hotloop.rs`, `cuda_driver_ffi.rs`)로 영구 동결하고 `09` §1.2를 즉시 수정. `02` 샌드박스는 별도 C11 헬퍼 또는 외부 격리 실행기로 분리. |
| **T0-C6** | `110` | `ALLOWED_CRATE_DEPS` 외 모든 의존성 차단 (외부 크레이트 `0`개) | `01`(`tokio`), `02`(`libc`/`nix`/`rustix`), `09`(`serde`/`serde_json`/`jsonschema`)가 그대로 구현되면 즉시 `DAG violation`. | 코어 워크스페이스(`crates/*`) 외부 크레이트 `0`개 불변식을 재확인하고, `01`/`02`/`09`의 외부 크레이트 의존 문구를 `std` + `daehan-core::json_mini` 기반 구현으로 정정. |
| **T0-C7** | `143-151`, `07` `G03` | `_strip_comments_and_strings`가 `/* ... */` 블록 주석과 `r#"..."#` Raw 문자열 미처리; `07` `G03`은 `crates/**/*.rs` 전수 상단 5줄 `SPDX` 강제 | ① 내장 `/ui` HTML/JS나 다중행 Raw 문자열 내 토큰 오탐/미탐 위험. ② 실측 결과 현행 `crates/**/*.rs` 98개 중 20개 파일에 상단 5줄 `SPDX`가 없어 `07` `G03`을 그대로 켜면 20건 즉시 실패. | 상태기계 기반 Rust 주석/문자열 스트리퍼(블록 주석 + `r#*"..."#*` 처리)로 보강하고, `G03` `SPDX` 검사는 신규/수정 파일 또는 일괄 헤더 정비 이후 활성화. |

---

## 4. `03_DAEMON_CORE_AUDIT.md` · `04_GATE_CTL_AUDIT.md` 교차 검증 소견

두 감사서(Helium 워커 3, 4)는 실제 코드 줄번호(`openai_server.rs`, `solace_bridge.rs`, `confinement.rs`, `ipc_ring.rs`, `daemon.rs`)에 기반해 매우 높은 정확도를 보였으나, 아키텍처 관점에서 아래 **3건의 보완·정정**이 필요하다:

1. **`03_DAEMON_CORE_AUDIT.md` §3.2의 `IpcControlOp 11..13` 순서 정정 필요**:
   - `10_DAEHAN_CORE_REFACTOR_MATRIX.md` §1은 `11 = RuntimeStatus, 12 = RuntimeVramLease, 13 = RuntimeVramRelease`로 정의했으나, `03_DAEMON_CORE_AUDIT.md` §3.2는 `11 = VramLeaseAcquire, 12 = VramLeaseRelease, 13 = VramLeaseStatus`로 다르게 적었다. Carbon 구현 착수 전 하나로 통일해야 한다(§5 SSOT #9 참조).
2. **`04_GATE_CTL_AUDIT.md` §2.2의 `motor.rs` → `rollback.rs` 분리 지적은 핵심적 발견**:
   - `daehan-gate/src/motor.rs`에 WAL 롤백 코어(`VirtualProcessRegistry`, `ActionOutcomeTelemetry`, `MetacognitiveRollbackReport`, `ATOMIC_ROLLBACK_SLA_MS`)가 동거 중이므로, 단순 `#[cfg(feature = "desktop-motor")] pub mod motor;`만 붙이면 헤드리스 빌드가 깨진다. 이 분리는 M0 첫 커밋에 반드시 선행 반영되어야 한다.
3. **`04_GATE_CTL_AUDIT.md` §1.1 `SEC-OAI-04`의 브루트포스 `429` 설계에 Self-DoS 보완 추가 필요**:
   - `04_GATE_CTL_AUDIT.md`는 `03`의 "실패 `10회/60s` 시 `429 Retry-After: 300`"을 그대로 인용했으나, §2.1에서 적발한 `tailscale serve` 단일 `127.0.0.1` 피어 Self-DoS 방지(버킷 분리 + 로컬 UDS 제어 분리)를 함께 패치 지시서에 반영해야 한다.

---

## 5. 즉시 통일해야 할 단일 진실 공급원(SSOT) 체크리스트 (14항목)

구현 워커(Carbon)에게 패치 지시서를 내리기 전, 총괄이 아래 **14개 정본 값**을 `PLAN.md` 상단 SSOT 표로 고정하고 충돌 문서를 일괄 정합화해야 한다.

| # | 항목 | 확정 정본 (SSOT 권고안) | 폐기/수정할 충돌 표기 및 대상 문서 | 검증 오라클 |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **게이트웨이 포트** | **`127.0.0.1:18080`** (SSH 비상 터널 `127.0.0.1:18081:127.0.0.1:18080`), 금지 포트 `8080, 8443, 7447, 18765` | `8081`(`01`,`02`,`03`,`04`§2,`PLAN`§4), `47900`(`design_input/07`), `8088`/`8080`(현행 코드) | `daehan-contract::net::DEFAULT_GATEWAY_PORT == 18080` + `T0` 스캔 `0`건 |
| **2** | **L3 비전 포트 & 소유 프로세스** | **`https://<host>:8444/v1/infer`** — `Apache-2.0` 독립 `saebyeok-edge` 단독 소유 (`saebyeok-gateway` 경유 금지) | `03` §3.4·§4.3의 게이트웨이 `/v1/infer` (`512 KiB`) 항목 삭제 | `saebyeok-gateway` 라우터에 `/v1/infer` `0`건, `:8444` 바디 상한 `2 MiB` |
| **3** | **크레이트 구성 & 단계별 리네임** | **M0~M1**: 기존 `daehan-*` 7-Crate 유지(`T0` 무파손) + `desktop-motor` 피처 분리<br>**M2**: `daehanctl`에서 `saebyeok-gateway` 분리 여부(7-Crate 유지 vs 8-Crate 분리) **사용자/총괄 1회 확정** (단, `09` `T0-1`의 `saebyeokd -> saebyeok-gateway` 역전 DAG는 즉시 폐기) | `PLAN`§2.1/`10`(7-Crate) vs `07`(9-Crate 전면 리네임) vs `09`(역전 DAG) 충돌 해소 | `t0_boundary_check.py` `ALLOWED_CRATE_DEPS` 단일 정본 |
| **4** | **Layer 4 어댑터 명칭** | **`saebyeok-edge`**, **`saebyeok-ai-gate`**, **`saebyeok-ros2-reader`** (`Apache-2.0`, `adapters/*`, 루트 `Cargo.toml` `exclude`) | `saebyeok-nova-vision`, `saebyeok-heartbeat`, `saebyeok-ros-ro` (`01`,`02`,`04`,`PLAN`§4 M3) | `systemd` 유닛명·`09` E2E 스크립트 100% 일치 |
| **5** | **토큰 와이어 형식 & 저장소** | **`sbt_<id_8hex>.<secret_64hex>`** (`SHA-256` 해시만 저장, `tokens.toml` `0600`, `ct_eq_32` 전수 비교) | `sbk_<scope>_<id>_<secret>` / `tokens.json` (`03` §3.1~3.2) | `T0` 평문 토큰 스캔 + `RT-041..050` 통과 |
| **6** | **토큰 스코프 & `/ui` 인증** | **3스코프 상호 배타**: `infer`(추론/조회), `mcp`(`/mcp`/조회), `admin`(모델/VRAM/토큰/조회; 추론 `403`). `GET /ui` 정적 셸만 무민감 공개, `/v1/*`·`/ui/events`는 **루프백 포함 Bearer 필수**(`fetch` 스트림 사용, `?ticket=` 폐기) | `01` §3.1 루프백 무인증 & `?ticket=`, `03` §3.4 `Infer`의 `/mcp` 허용 | `RT-045..048` + `0-Byte Pre-Auth` 테스트 통과 |
| **7** | **Pre-Body 게이트 상수** | **5단(+Stage 0 헤더 읽기)**: 헤더 총 `<= 16 KiB`(≤64개, 마감 `2 s`), 바디 마감 `5 s`, 라우트별 캡 `0 B` / `16 KiB`(제어) / `256 KiB`(MCP) / `2 MiB`(텍스트) / `12 MiB`(멀티모달), 이미지 `<= 16 MP`(`4096×4096`) | `03`(`32 KiB`, `5s/10s`, 텍스트 `1 MiB`, `12 MP`), `07`(`8 KiB`) | `RT-001..009`, `RT-084` 100% 통과 |
| **8** | **브루트포스 `429` Self-DoS 방지** | `(token_id)` 단위 `10회/60s` → 해당 ID만 `300 s` `429`; 미등록 ID는 전역 `unknown` 버킷(`30회/60s`) 격리; 로컬 제어는 `SO_PEERCRED` UDS로 분리 | `09` `RT-052..053`의 단일 `127.0.0.1` 피어 전역 잠금 문구 정정 | `RT-051..060` + 타 정상 기기 무영향 테스트 |
| **9** | **런타임 API & `IpcControlOp 11..13`** | HTTP: `/v1/runtime/{status,lease,release,unload}` + `/v1/models/{load,unload}` + `/ui/events`<br>IPC: **`11 = RuntimeStatus`**, **`12 = RuntimeVramLease`**, **`13 = RuntimeVramRelease`** (+ `SLOT_OFF_CANCEL_EPOCH = 32`) | `05` `/v1/vram/lease`, `03` `/v1/runtime/evict`, `01` `/v1/runtime/swap`, `03_AUDIT` Op 번호 순서 | `daehan-contract` 단위 시험 + `daehand`/`daehanctl` 왕복 시험 |
| **10** | **VRAM Tier 체계 & 물리 용량** | **5-Tier 단일 체계**(`Tier 0` = OS `1,280 MiB`, `Tier 1` = `saebyeok-edge` `768 MiB` 절대 보호, `Tier 2` = 외부 Lease, `Tier 3` = LLM 가중치, `Tier 4` = LLM KV) + **동적 `total_chunks = nvml_total_mib / 64`** (`12,282 MiB` → `191` 청크, 하드코딩 `192` 금지) | `PLAN`/`05`/`08`/`09`의 3-Tier("Tier 0 = 비전"), `01`/`07`의 `TOTAL_CHUNKS == 192` 고정 어서션 | `VramArbiter` 불변식 시험 + 실기 NVML `12,282 MiB` 부팅 통과 |
| **11** | **10 Hz 하트비트 CPU/실시간 격리** | **`saebyeok-ai-gate`**: **`CPUAffinity=16 17`**, `CPUSchedulingPolicy=fifo`, `CPUSchedulingPriority=50`, `MemorySwapMax=0`, `MemoryLow=256M`, `mlockall`, `libcuda` `0`건, **`ExecStartPre` + 런타임 `5 s` 주기 `chrony`/`adjtimex` `< 10 ms` 감시**, 페이로드에 `l3_vision_healthy` / `l4_llm_healthy` 분리 | `05` §3 & `09` §5.1의 `CPUAffinity=0 2` (P코어 추론 충돌) 즉시 삭제 | `ROB-01` 300s 풀부하 `p99.9 <= 120 ms`, `gate_lock == 0`, `estop == 0` |
| **12** | **외부 크레이트 `0`개 & `unsafe` 5파일 동결** | `crates/*` 외부 크레이트 **`0`개** (`tokio`/`serde`/`libc`/`nix` 금지). `ALLOWED_UNSAFE_FILES`는 현행 실존 **5파일**(`aligned_arena.rs`, `simd_avx2.rs`, `simd_avx512.rs`, `zero_alloc_hotloop.rs`, `cuda_driver_ffi.rs`) 영구 동결. `02` Linux 샌드박스는 독립 C11 헬퍼 바이너리(`probes/` 계열) 또는 `systemd-run`으로 분리 | `01` `tokio`, `02` `libc`/`nix`/`rustix` 직접 syscall, `09` `serde`/`jsonschema` 및 §1.2 가상 5파일 목록 | `t0_boundary_check.py` `0` 오류 + `cargo check --offline` |
| **13** | **`PolyForm` ↔ `Apache-2.0` 와이어 정본** | `adapters/WIRE_SPEC.md` (`Apache-2.0` / `CC0-1.0`)에 HTTPS `:8444/v1/infer`, UDS JSON, 단방향 감각 링(JSON-Lines 또는 독자 헤더) 규격을 독립 선언해 `crates/` 코드 비참조 보장 | `07` §4.2의 코어 C-ABI 링 공유 모호성 제거 | `adapters/` 단독 추출 클린룸 테스트 + `nm -D`/`ldd` 교차 `0`건 |
| **14** | **`t0_boundary_check.py` 현대화** | ① `tomllib` 기반 `Cargo.toml` 파서 교체, ② `LEAK_PATTERNS`의 문서 오탐 범위 조정(코드·매니페스트 대상 엄격화), ③ 블록 주석/`r#"..."#` 지원 스트리퍼, ④ `adapters/` ROS 2 AST + `libcuda` 검사 추가 | 현행 `t0_boundary_check.py`의 즉시 `EXIT=1` 실패 상태 및 1줄 파서 한계 | `python3 scripts/t0_boundary_check.py` `EXIT=0` (`< 1 s`) |

---

## 6. 후속 검토 제안

SSOT 14항목 확정 및 M0 초기화(`t0_boundary_check.py` 정비 + `desktop-motor` 분리 + `rollback.rs` 추출) 완료 직후, **구현자와 독립된 리뷰 세션에서 `desktop-motor` OFF/ON 양방향 빌드·`0-Byte Pre-Auth` 실측 카운터·`t0_boundary_check.py` 회귀 검증**을 1회 수행할 것을 권장한다.
