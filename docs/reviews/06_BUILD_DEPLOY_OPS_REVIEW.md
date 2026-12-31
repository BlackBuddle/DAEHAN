# 06. 빌드 · 배포 · `systemd` · 운영 자동화 · 깃허브 공개 품질 감사서

- **작성**: Helium 추가 리뷰어 5 (`Gemini Helium (High)` / 노력 수준: 높음)
- **작성일**: 2026-12-30
- **감사 대상**: [PLAN.md](file:///home/young/orca/projects/saebyeok/PLAN.md), [ROADMAP.md](file:///home/young/orca/projects/saebyeok/ROADMAP.md), [04_M0_EXECUTION_RUNBOOK.md](file:///home/young/orca/projects/saebyeok/docs/specs/04_M0_EXECUTION_RUNBOOK.md), [05_NOVA_ROS2_AND_E3_ORACLE.md](file:///home/young/orca/projects/saebyeok/docs/specs/05_NOVA_ROS2_AND_E3_ORACLE.md), [Cargo.toml](file:///home/young/orca/projects/saebyeok/Cargo.toml), `scripts/` 전체 9개 스크립트 (+ 교차 대조: `03_REMOTE_SECURITY_GATEWAY.md`, `07_LAYERED_ARCHITECTURE_AND_XTASK.md`, `08_EXTREME_PERFORMANCE_OPTIMIZATION.md`, `daemon.rs`, `ipc_server.rs`, `e3_verify.rs`, `cuda_driver_ffi.rs`)
- **수정 권한**: 본 보고서 단독 생성 (소스 파일 및 타 문서 수정 0건)
- **보안 확인**: 비밀값 · 토큰 · API 키 · 이메일 미포함

---

## 0. 결론 · 근거 · 가정 · 한계

### 0.1 핵심 결론 (Executive Summary)

1. **`Cargo.toml` 릴리스 프로파일 전면 부재 (P1)**: 현재 [Cargo.toml](file:///home/young/orca/projects/saebyeok/Cargo.toml#L1-L20)에 `[profile.release]` 설정이 0줄이다. `lto = "thin"`, `codegen-units = 1`, `debug = "line-tables-only"`를 즉시 도입하되, **`panic = "abort"`는 `saebyeok-gateway`와 초기 M0~M2에서 보류하고 `panic = "unwind"`를 유지**해야 한다(단, 코드베이스 내 `#[should_panic]`·`catch_unwind`는 `0`건 확인).
2. **`systemd` 5-데몬은 `--user` 유닛에서 시스템 유닛(`/etc/systemd/system/`)으로 승격 필수 (P0)**: 실측 결과 호스트는 `systemd 255`이며 `user@1000` 위임 컨트롤러가 `cpu memory pids`뿐이다. 현 [deploy_daehan_4070s.sh](file:///home/young/orca/projects/saebyeok/scripts/deploy_daehan_4070s.sh#L87-L129)의 `--user` 방식에서는 `IPAddressDeny=any`, `OOMScoreAdjust=-200`, `Nice=-10`, `CPUSchedulingPolicy=fifo`가 거부되거나 조용히 무시된다. 아울러 **`daehand` 워치독(`daemon.rs:1296-1305`)이 `wd_in_long_op == true` 중 영구 `WATCHDOG=1`을 송신해 진짜 데드락을 은폐하는 결함**과 **문서 간 포트(`8081` vs `18080`)·코어(`0,2` vs `16,17`) 충돌**을 즉시 수정해야 한다.
3. **`scripts/t0_boundary_check.py`의 `'AGPL'` 오탐 실패(실측 `EXIT=1`, 3건)는 영역·문맥 분리 + `tomllib` 전환으로 해결 (P0)**: 단순 부분문자열 정규식을 문서(`docs/`)와 코드/매니페스트에 똑같이 적용한 것이 원인이다. 문서 전체를 예외 처리하면 실제 라이선스 혼입과 비밀값을 놓치므로, **코드/매니페스트 엄격 차단 + 산문 문서의 정책/제외 언급 허용(단, SPDX·라이선스 선언형은 계속 차단) + `G06` 비밀값/이메일 검사 추가 + Python 표준 `tomllib` 파서 교체**를 적용해야 한다.
4. **배포 스크립트 정리 및 하드코딩 제거 (P0/P1)**: [deploy_daehan_4070s.sh](file:///home/young/orca/projects/saebyeok/scripts/deploy_daehan_4070s.sh#L18)에 `/home/kccistc/models/...` 경로, 무조건 Wayland 헬퍼 컴파일(`#L43-L46`), `install_daehan_solace.sh` 호출(`#L158-L161`)이 남아 있다. `chrony`도 호스트에 미설치 상태다(실측 확인).
5. **깃허브 공개용 타 PC 원클릭 UX 설계 (P1)**: 현재 `.github/`, `Dockerfile`, `docker-compose.yml`, 통합 부트스트랩 스크립트가 전무하다. **베이스라인 ISA 컴파일 + 런타임 CPUID 4티어 디스패치(`AVX-512` / `AVX-VNNI` / `AVX2` / `Scalar`) + `dlopen("libcuda.so.1")` 비-NVIDIA 폴백 + 멀티스테이지 `Dockerfile`(CPU/CUDA) + `scripts/quickstart.sh` + GitHub Actions 매트릭스**로 원클릭 검증 UX를 구축할 수 있다.

| 우선순위 | 영역 | 현재 상태 (실측 근거) | 제안 개선 | 기대 효과 |
| :---: | :--- | :--- | :--- | :--- |
| **P0** | `systemd` 권한/격리 | `--user` 유닛, `OOMScoreAdjust=-200`, `chrony` 미설치 | 시스템 유닛 승격 + `chrony` `ExecStartPre` + `IPAddressDeny=any` 검증 | 조용한 보안·실시간 격리 무력화 100% 제거 |
| **P0** | `systemd` 워치독 | `daemon.rs:1296` `wd_in_long_op` 무한 keepalive | 단조 진행률 기반 `WATCHDOG=1` + `EXTEND_TIMEOUT_USEC` | 추론·핫스왑 데드락 미감지 0건 |
| **P0** | `T0` 게이트 | `t0_boundary_check.py` `EXIT=1` (문서 `AGPL` 3건 오탐) | 문맥/영역 분리 + `tomllib` + `G06` 비밀값 검사 | 오탐 0건 + 진짜 라이선스/비밀값 누출 탐지 강화 |
| **P0** | 문서/설정 충돌 | 포트 `8081`/`18080`, `ai-gate` 코어 `0,2`/`16,17` 충돌 | 포트 `18080`, `ai-gate` E코어 `16,17` 단일 정본화 | P코어 스핀 경합·포트 오설정 원천 차단 |
| **P1** | 릴리스 빌드 | `[profile.release]` 0줄, 기본 `codegen-units=16`, LTO 없음 | `lto = "thin"`, `codegen-units = 1`, `debug = "line-tables-only"` | 바이너리·인라이닝 최적화 + 크래시 스택 추적 확보 |
| **P1** | 공개/타 PC UX | `.github/`·`Dockerfile`·`quickstart.sh` 없음 | 멀티스테이지 Docker(CPU/CUDA) + CI + `quickstart.sh` | 비-NVIDIA/`AVX2`/Docker 타 PC 5분 내 재현·검증 |

### 0.2 근거 (Evidence)

- **직접 실행 확인 (`E3` 실측)**:
  - `python3 scripts/t0_boundary_check.py` → `EXIT=1` (`docs/design_input/reports/03_opus1_robotics.md`, `08_carbon_deep2_robotics_code.md`, `docs/specs/07_LAYERED_ARCHITECTURE_AND_XTASK.md` 3건).
  - `rustc 1.101.0 (4fe83d837 2026-12-22)` / `cargo 1.101.0 (6b5fa4792 2026-12-16)`.
  - `systemctl --version` → `systemd 255 (255.4-1ubuntu8.19)`, `-BPF_FRAMEWORK`, `default-hierarchy=unified`.
  - `/sys/fs/cgroup/user.slice/user-$(id -u).slice/user@$(id -u).service/cgroup.controllers` → `cpu memory pids`.
  - `which chronyc` → 미설치 (`chronyc NOT installed`).
  - `ss -tlnp` → `127.0.0.1:8080`, `127.0.0.1:8443`, `*:7447` 점유 확인 (`18080`, `8444` 비어 있음).
  - `grep -rnE "should_panic|catch_unwind" crates/` → `should_panic` `0`건, `catch_unwind` `0`건.
  - `which docker nvidia-smi` → `/usr/bin/docker`, `/usr/bin/nvidia-smi` 존재.
- **정적 코드 확인 (`E1` 줄번호)**:
  - [Cargo.toml](file:///home/young/orca/projects/saebyeok/Cargo.toml#L1-L20), `crates/*/Cargo.toml` 7종.
  - [t0_boundary_check.py](file:///home/young/orca/projects/saebyeok/scripts/t0_boundary_check.py#L1-L257).
  - [deploy_daehan_4070s.sh](file:///home/young/orca/projects/saebyeok/scripts/deploy_daehan_4070s.sh#L1-L163) 외 `scripts/` 8개 전수 열람.
  - [daemon.rs](file:///home/young/orca/projects/saebyeok/crates/daehand/src/daemon.rs#L1207-L1307), [e3_verify.rs](file:///home/young/orca/projects/saebyeok/crates/daehanctl/src/e3_verify.rs#L1-L80), [cuda_driver_ffi.rs](file:///home/young/orca/projects/saebyeok/crates/daehan-cortex-gpu/src/cuda_driver_ffi.rs#L164-L299).
  - `include_str!` 골든 벡터 참조 2곳: [general_90tps_equivalence.rs](file:///home/young/orca/projects/saebyeok/crates/daehan-core/tests/general_90tps_equivalence.rs#L15) 및 [motor_sleep.rs](file:///home/young/orca/projects/saebyeok/crates/daehan-core/src/motor_sleep.rs#L599) (`docs/함정_기록.md`에 누락되어 있던 추가 발견).

### 0.3 가정 (Assumptions)

1. 1차 실기 타깃은 Ubuntu 24.04+ (`systemd 255`, Linux 6.8+, cgroup v2 unified hierarchy) · `i7-13700K` (`8P+8E 24T`, `avx2 + avx_vnni`) · `RTX 4070 SUPER 12GB`다.
2. 코어 Rust 워크스페이스(`crates/*`)는 외부 크레이트 의존성 `0`개 원칙과 `PolyForm-Noncommercial-1.0.0`을 유지하고, 독립 어댑터 3종(`adapters/*`: `saebyeok-edge`, `saebyeok-ai-gate`, `saebyeok-ros2-reader`)은 `Apache-2.0` 비링크 프로세스로 분리한다.
3. 공개 배포 시에도 기본 바이너리는 타 PC(`AVX-512` / `AVX2` / 비-NVIDIA)에서 크래시 없이 기동·자가 검증되어야 한다.

### 0.4 한계 (Limitations)

1. 본 감사는 읽기 전용 제약에 따라 **`cargo build --release` 프로파일별 실제 컴파일 시간·바이너리 크기·`tok/s` 차이, `systemd-analyze verify/security`, `IPAddressDeny=any`의 커널 실제 차단 동작, Docker 이미지 빌드**는 미실행(미확인) 상태다.
2. 호스트가 `-BPF_FRAMEWORK` 플래그로 빌드된 `systemd 255`이나 `IPAddressDeny=`는 일반적으로 직접 `BPF_PROG_TYPE_CGROUP_SKB` 시스템 콜을 사용하므로 동작 가능성이 높다. 단, 실기 적용 직후 반드시 `systemd-analyze` 및 `curl` 네거티브 테스트로 검증해야 한다.
3. `adapters/` 디렉터리는 현 저장소에 아직 생성되지 않았으며 설계 스펙(`05`, `07`) 기준으로 유닛을 설계했다.

---

## 1. `Cargo.toml` 릴리스 프로파일 최적화 감사

### 1.1 현황 (`Cargo.toml:1-20`)

현재 루트 [Cargo.toml](file:///home/young/orca/projects/saebyeok/Cargo.toml#L1-L20)에는 `[profile.release]` 블록이 전혀 없다. 따라서 기본값(`opt-level = 3`, `lto = false`, `codegen-units = 16`, `panic = "unwind"`, `strip = "none"`, `debug = false`)으로 빌드되고 있다. 또한 `repository = "https://github.com/BlackBuddle/DAEHAN"`, `version = "0.3.1"`이 원본 그대로 남아 있다.

### 1.2 옵션별 적용 가능성 · 테스트 영향 · 운영 리스크 평가

| 옵션 | 권장값 | 성능/크기 영향 | 테스트 · 운영 영향 | 최종 판정 |
| :--- | :---: | :--- | :--- | :---: |
| **`opt-level`** | `3` | 기본값과 동일(최대 속도 최적화) | 영향 없음 | **채택** |
| **`lto`** | `"thin"` | 크레이트 경계(`daehan-core` ↔ `daehan-slab` ↔ `daehand`) 인라이닝 활성화. `fat` 대비 링크 시간 크게 단축하며 성능은 근접 | 단위/통합 시험 영향 없음. **외부 크레이트 0개라 전체 워크스페이스 링크도 빠름** | **채택** (`fat`는 릴리스 아티팩트 전용 선택) |
| **`codegen-units`** | `1` | 단일 LLVM 모듈 최적화로 레지스터 할당·SIMD 루프 효율 개선(단, 병렬 코드젠 비활성으로 컴파일 시간 증가) | 기능·테스트 영향 없음 | **채택** (개발/CI 반복 빌드엔 별도 `[profile.ci]` 분리) |
| **`panic`** | **`"unwind"`** (기본) / `"abort"` (선택 프로파일) | `abort`는 언와인딩 테이블(`.eh_frame`) 제거로 바이너리 소폭 축소·분기 코드 경량화. 단, **핫루프 SIMD/GPU 계산 자체의 TPS 이득은 사실상 미미** | • 코드베이스 `#[should_panic]` **0건**, `catch_unwind` **0건** 확인<br>• `cargo test --release` 시 Cargo는 테스트 하네스에서 `panic = "abort"`를 **무시하고 경고** 출력<br>• **치명적 운영 차이**: `saebyeok-gateway`는 요청 1건 패닉 시 `abort`면 전체 32개 동시 연결이 즉시 종료(`SIGABRT`). `saebyeokd`는 `abort`면 `Drop` 미실행으로 `ipc.ring` 슬롯/소켓/`cuda_driver_ffi` 정리 생략 | **기본 `[profile.release]`는 `"unwind"` 유지**.<br>`saebyeokd` 단독 초경량 릴리스가 필요할 때만 `[profile.release-abort]` 분리 |
| **`debug`** | `"line-tables-only"` (운영) / `false` (최소 배포) | `.text` 실행 경로 성능 영향 `0%`. 프로덕션 크래시·`perf record`·`gdb` 백트레이스에서 정확한 `파일:줄번호` 복원 | 바이너리 디스크 크기 약간 증가(메모리 실행 코드 크기 영향 거의 없음) | **운영 기본 `"line-tables-only"` 권장** |
| **`strip`** | `"none"` (로컬 운영) / `"symbols"` (공개 배포 + 별도 `.debug` 아카이브) | `strip = "symbols"`와 `debug = "line-tables-only"`를 동시에 켜면 줄번호가 제거됨. **로컬 운영은 `strip = "none"`, 공개 릴리스만 별도 프로파일에서 `strip = "symbols"`** | 크래시 사후 분석 가능성 보존 | **프로파일 분리** |
| **`incremental`** | `false` | 릴리스 결정론적 재현 빌드 및 최적화 품질 보존 | 릴리스 빌드 기본값이 이미 `false` | **명시 고정** |
| **`overflow-checks`** | `false` (기본) + 보안 파서 검사 | 핫루프 오버헤드 0 유지 | `mcp_server.rs:171-180` 등 미수정 정수 오버플로가 있으므로 M0~M1 중 `checked_add` 수정 완료 전에는 `test`/`dev`에서 `true` 필수 | **유지 (`dev`/`test`는 `true`)** |
| **`-C target-cpu=native`** | **전역 금지** (로컬 소스 빌드 opt-in만) | 현재 호스트(`i7-13700K`) 전용으로 컴파일하면 `AVX-VNNI`/`GFNI`/`VAES` 명령어가 스칼라 경로에까지 섞여 구형 PC에서 **`SIGILL`** 즉시 크래시 | `daehan-slab`이 이미 `#[target_feature]` 런타임 CPUID 디스패치를 사용하므로 **공개 바이너리는 `x86-64-v2` 또는 기본 `x86-64` 유지 필수** | **전역 `.cargo/config.toml` 금지** |

> [!IMPORTANT]
> **`panic = "abort"` 적용 전 선행 조건**: `daehan-core/src/tokenizer.rs`(9건), `daehand/src/backend.rs:534`, `daehanctl/src/main.rs:1731` 등에 비테스트 `.expect()`/`unwrap()`이 남아 있다(`docs/audits/03`, `04` 확인). 이를 모두 `Result`로 치환하기 전에는 프로덕션 `panic = "abort"`를 기본값으로 올리지 말아야 한다.

### 1.3 권장 `Cargo.toml` 프로파일 블록 (복사 적용안)

```toml
# /home/young/orca/projects/saebyeok/Cargo.toml 하단 추가안

[profile.release]
opt-level = 3
lto = "thin"
codegen-units = 1
panic = "unwind"          # gateway 연결 격리 및 daehand/gated Drop 정리 보장
debug = "line-tables-only" # perf / 크래시 백트레이스 줄번호 유지 (실행 성능 영향 0)
incremental = false
overflow-checks = false

# 공개 배포 바이너리 전용 (최소 크기, 심볼 제거)
[profile.release-dist]
inherits = "release"
lto = "fat"
debug = false
strip = "symbols"

# 단일-목적 추론 데몬 실험용 (비테스트 expect/unwrap 0건 확인 후 opt-in)
[profile.release-abort]
inherits = "release"
panic = "abort"

# CI 빠른 검증용 (lto/codegen-units=1 비용 회피)
[profile.ci]
inherits = "release"
lto = "off"
codegen-units = 16
debug = "line-tables-only"
```

- **주의 (`t0_boundary_check.py` 호환성)**: 현행 파서는 `[dependencies]` / `[build-dependencies]` 섹션만 검사하므로 `[profile.*]` 추가는 안전하다. 단, `[dependencies]` 항목은 1줄 인라인 테이블 규칙을 유지해야 한다(`docs/함정_기록.md`).

### 1.4 추가 빌드 함정 발견

- **`include_str!` 골든 벡터가 2곳 존재**: `docs/함정_기록.md`에는 `general_90tps_equivalence.rs:15`만 기록되어 있으나, 실제로는 [motor_sleep.rs](file:///home/young/orca/projects/saebyeok/crates/daehan-core/src/motor_sleep.rs#L599)도 `experiments/tf_20261214_phase4_motor_sleep/golden_vectors.jsonl`을 컴파일 타임에 포함한다. M0에서 과거 실험 결과물을 비울 때 **두 파일 모두 삭제하면 즉시 컴파일 실패**한다.

---

## 2. `systemd` 5-데몬 유닛 정밀 설계

### 2.1 사전 치명 함정 3건 (실측 및 문서 교차 대조)

1. **`systemd --user` vs 시스템 유닛(`/etc/systemd/system/`)**:
   - 실측 `user@1000.service/cgroup.controllers` = `cpu memory pids`.
   - 현 [deploy_daehan_4070s.sh](file:///home/young/orca/projects/saebyeok/scripts/deploy_daehan_4070s.sh#L87-L129)의 `--user` 서비스는 `OOMScoreAdjust=-200`, `Nice=-10`, `CPUSchedulingPolicy=fifo`, `CAP_SYS_NICE`, `CAP_IPC_LOCK`, `IPAddressDeny=any`를 안전하게 강제할 수 없다(`systemd --user`는 부모 `user@1000.service`보다 낮은 OOM 점수 설정 불가, `CAP_BPF`/`CAP_NET_ADMIN` 부재로 `IPAddressDeny` 무력화 또는 기동 실패).
   - **해결**: 5개 운영 데몬은 **전용 비특권 시스템 계정(`saebyeok`, 로그인 불가 `/usr/sbin/nologin`, `video`/`render` 및 필요 시 `saebyeok-ros` 그룹 분리)으로 구동되는 `/etc/systemd/system/*.service` 시스템 유닛**으로 승격한다. (`desktop-motor` opt-in 기능만 별도 사용자 세션 유닛 유지.)
2. **문서 간 코어·포트 충돌 (즉시 단일화 필수)**:
   - **포트 충돌**: `03_REMOTE_SECURITY_GATEWAY.md`, `04_M0_EXECUTION_RUNBOOK.md` §2.3, `PLAN.md` §4 표는 `127.0.0.1:8081`이나, `PLAN.md` §2.2, `05_NOVA_ROS2_AND_E3_ORACLE.md`, `07_LAYERED_ARCHITECTURE_AND_XTASK.md`는 **`127.0.0.1:18080`**이다. `ss -tlnp` 실측상 `18080`과 `8444` 모두 비어 있으므로 **`127.0.0.1:18080`(게이트웨이) / `:8444`(L3 비전)**으로 단일화한다.
   - **CPU 코어 충돌**: `05_NOVA_ROS2_AND_E3_ORACLE.md` §3은 `saebyeok-ai-gate`에 `CPUAffinity=0 2`를 배정했으나, `PLAN.md`·`04`·`08`은 물리 P코어 `0,2,4,6,8,10,12,14`를 **`saebyeokd` 추론 스핀 워커**에 1:1 배정한다. `ai-gate`를 `0,2`에 두면 추론 스핀 루프와 L1/L2·스케줄러 경합이 발생한다. **해결**: [08_EXTREME_PERFORMANCE_OPTIMIZATION.md](file:///home/young/orca/projects/saebyeok/docs/specs/08_EXTREME_PERFORMANCE_OPTIMIZATION.md#L211-L216)대로 **`saebyeok-ai-gate`는 E-클러스터 0(`CPUAffinity=16 17`, `CPUSchedulingPolicy=fifo`, `CPUSchedulingPriority=50`)으로 물리 완전 격리**한다.
3. **`daehand` 워치독 데드락 은폐 버그 (`daemon.rs:1296-1305`)**:
   - 현재 워치독 스레드는 `if long_c.load(Ordering::Acquire) || cur != last_seen` 조건으로 `long_op` 중에는 진행 여부와 무관하게 4초마다 영구히 `WATCHDOG=1`을 보낸다. 또한 `else` 분기에서도 `stale_secs < 10` 동안 무조건 ping한다. 추론 CUDA 커널 행(hang)이나 `HotSwapModel` 교착 상태가 발생해도 `systemd`가 영원히 복구하지 못한다.
   - **해결**: (a) `wd_deadline_mono_ms: AtomicU64`를 도입해 **정상 장기 작업 시작 시 유한 데드라인**(예: 모델 적재 `EXTEND_TIMEOUT_USEC=240000000` 및 적재 단계 진행 시 갱신, 추론은 토큰/프리필 청크 완료 시마다 갱신)을 갱신하게 바꾸고, (b) 워치독 스레드는 `now <= wd_deadline_mono_ms`이면서 `cur != last_seen`일 때만 `WATCHDOG=1`을 송신하도록 고친다.

### 2.2 5-데몬 핵심 `systemd` 파라미터 정밀 설계표 (`i7-13700K` + `RTX 4070 SUPER 12GB` + `31GiB RAM`)

> 공통 원칙: `WatchdogSec`은 실제 `WATCHDOG=1` 송신 주기의 **3배 이상** 여유(네트워크/GC/단일 스케줄 지터 오탐 방지). `OOMScoreAdjust`는 **하트비트/안전(`-900`) < L3 비전(`-600`) < 게이트웨이(`-300`) < ROS2 리더(`-200`) < 대용량 추론 데몬(`+300`)** 순으로 정렬해 메모리 압박 시 커널이 `saebyeokd`를 가장 먼저 희생시켜 하트비트·안전 감시를 끝까지 보존한다. (`daehan-gated`는 기존 `-200` 유지 또는 `-500` 승격 권장.)

| 항목 | `saebyeokd` (추론 코어) | `saebyeok-gateway` (`:18080` + `/ui`) | `saebyeok-edge` (`:8444` L3 비전) | `saebyeok-ai-gate` (10 Hz 하트비트) | `saebyeok-ros2-reader` (`DOMAIN_ID=96`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **역할 / 라이선스** | GPU+CPU 추론·IPC (`PolyForm`) | Pre-Body 보안 HTTP (`PolyForm`) | TRT FP16 비전 (`Apache-2.0`) | 순수 CPU 10Hz HB (`Apache-2.0`) | 읽기 전용 ROS2 구독 (`Apache-2.0`) |
| **`Type`** | `notify` | `notify` | `notify` | `notify` | `notify` (또는 `exec`+래퍼) |
| **`TimeoutStartSec`** | `300s` (초기 슬랩 매핑) | `15s` | `120s` (TRT 엔진 로드) | `15s` (`chrony` 검사 포함) | `30s` (DDS 초기화) |
| **`WatchdogSec`** | `30s` (10s 내 진전 갱신 / 핫스왑은 `EXTEND_TIMEOUT_USEC`) | `15s` (5s 핑) | `10s` (3s 핑, `<=80ms` SLA) | **`3s`** (1s 핑, 300ms lock 방어 대비 빠른 복구) | `15s` (5s 핑) |
| **`MemorySwapMax`** | **`0`** (`VmSwap=0 kB`) | **`0`** (토큰/TLS 지연 방지) | **`0`** (추론 지연 스파이크 방지) | **`0`** (+ `mlockall` `<16MiB`) | **`0`** |
| **`MemoryHigh` / `MemoryMax`** | `24G` / `27G` (`31G` 호스트 OOM 방지) | `256M` / `512M` | `3G` / `4G` | `64M` / `128M` | `512M` / `1G` |
| **`CPUAffinity`** | **`0 2 4 6 8 10 12 14`** (물리 P코어 8개, SMT `1,3..15` 비움) | **`20 21 22`** (E-Cluster 1) | **`18 19`** (E-Cluster 0 후반) | **`16 17`** (E-Cluster 0 전반, 완전 격리) | **`20 21 22`** (E-Cluster 1, I/O 공유) |
| **스케줄링 / `Nice`** | `Nice=-5`, `CAP_SYS_NICE CAP_IPC_LOCK` | `Nice=5`, `CPUWeight=50` | `Nice=-5` (GPU prio `-1` 호스트) | **`CPUSchedulingPolicy=fifo`**, **`CPUSchedulingPriority=50`** | `Nice=5`, `CPUWeight=50` |
| **`OOMScoreAdjust`** | **`+300`** (OOM 시 1순위 희생) | **`-300`** (제어·상태 조회 유지) | **`-600`** (Tier 0 비전 보호) | **`-900`** (ESTOP 방지 최후 생존) | **`-200`** (텔레메트리 유지) |
| **`IPAddressDeny` / `Allow`** | `IPAddressDeny=any`<br>`IPAddressAllow=localhost` | `IPAddressDeny=any`<br>`IPAddressAllow=localhost` (`tailscale serve` 역프록시 전용) | `IPAddressDeny=any`<br>`IPAddressAllow=localhost 100.64.0.0/10` *(로봇 LAN 대역만 명시 추가)* | `IPAddressDeny=any`<br>`IPAddressAllow=localhost` *(ROS2/DDS 별도 요구 시 최소 IP만 허용)* | `IPAddressDeny=any`<br>`IPAddressAllow=localhost 239.255.0.0/16` *(CycloneDDS LOCALHOST 전용; 멀티캐스트 비활성화 시 `localhost` 단독)* |
| **`Restart` / `RestartSec`** | `on-failure` / `5s` (VRAM 회수 대기) | `on-failure` / `1s` (빠른 제어 복구) | `on-failure` / `2s` (TRT 재로드) | **`always`** / **`0.2s`** (300ms `gate_lock` 마진!) | `on-failure` / `2s` |
| **`StartLimitIntervalSec` / `Burst`** | `120s` / `5` | `60s` / `10` | `60s` / `5` | `60s` / `20` *(짧은 순단 복구 허용)* | `60s` / `5` |
| **`KillMode` / `TimeoutStopSec`** | `mixed` / `30s` | `mixed` / `10s` | `mixed` / `15s` | `process` / `3s` | `mixed` / `10s` |
| **핵심 `ExecStartPre`** | `libcuda` 존재 점검 + 모델 SHA-256 핀(선택) | 바인딩 포트(`18080`) 비점유 및 `tokens.json` `0600` 점검 | ONNX SHA-256 핀 검증 + NVML 여유 확인 | **`chronyc -c tracking` `\|offset\|+root_dispersion < 10 ms` 하드 게이트** | `ROS_DOMAIN_ID=96` + `O_RDONLY` IPC 확인 |

> [!WARNING]
> **`saebyeok-ai-gate`의 `RestartSec=0.2s`와 `OOMScoreAdjust=-900` 주의**:
> `0.2s`(200 ms) 재기동은 `gate_watchdog`의 `300 ms` `gate_lock` / `450 ms` 영구 ESTOP 한계 안에 복구를 시도하기 위한 설계다. 그러나 `saebyeok-ai-gate`가 `libcuda`를 로드하거나 `ExecStartPre`에 느린 명령을 두면 `200 ms` 안에 절대 기동하지 못한다. 따라서 `ExecStartPre`의 `chrony` 검사는 **`timeout 0.5s` / 경량 바이너리**로 구성하고, 런타임 `RestartSec=200ms`는 시작 후 크래시에 대비해 유지하되 `chrony` 실패 시에는 `RestartPreventExitStatus=78`로 설정해 무한 재시작 루프를 차단해야 한다.

### 2.3 `IPAddressDeny=any` 세부 주의사항 (3가지)

1. **`localhost` vs `127.0.0.1/32`**: `systemd`에서 `IPAddressAllow=localhost`는 `127.0.0.0/8` + `::1/128`을 모두 허용해 루프백 내부 IPC와 `tailscale serve` 역프록시가 안정적으로 통과한다. IPv4 단독으로 더 좁히려면 `IPAddressAllow=127.0.0.1/32`를 사용한다.
2. **호스트 `systemd 255` (`-BPF_FRAMEWORK`) 검증 필수**: `IPAddressDeny=`는 `BPF_PROG_TYPE_CGROUP_SKB`를 사용하므로 Ubuntu 24.04 커널에서 작동해야 하지만, 배포 직후 반드시 아래 네거티브 시험으로 확인한다.
   ```bash
   sudo systemd-run --wait --rm -p IPAddressDeny=any -p IPAddressAllow=127.0.0.1/32 \
     /usr/bin/python3 -c "import socket; s=socket.create_connection(('1.1.1.1',443),2)"
   # 기대 결과: PermissionError (EPERM) — 실패하면 cgroup BPF 필터 미적용 상태!
   ```
3. **`saebyeok-edge` LAN/Tailnet 예외**: [05_NOVA_ROS2_AND_E3_ORACLE.md](file:///home/young/orca/projects/saebyeok/docs/specs/05_NOVA_ROS2_AND_E3_ORACLE.md#L12)는 `https://<host>:8444/v1/infer`를 로봇(`RPi5`)에서 호출한다. 따라서 `saebyeok-edge`를 `IPAddressAllow=127.0.0.1/32`만으로 잠그면 로봇 요청이 전부 차단된다. `tailscale serve --https=8444`로 루프백 종단할 경우에만 `127.0.0.1/32` 단독 허용을 유지하고, 직접 수신 시에는 `100.64.0.0/10` 및 지정된 로봇 IP/32만 허용해야 한다.

### 2.4 표준 유닛 파일 골격 (복사 적용안)

#### (1) `/etc/systemd/system/saebyeokd.service`
```ini
[Unit]
Description=SAEBYEOK Core Heterogeneous Inference Daemon (saebyeokd)
Documentation=file:///opt/saebyeok/PLAN.md
After=network-online.target daehan-gated.service
Wants=daehan-gated.service
StartLimitIntervalSec=120s
StartLimitBurst=5

[Service]
Type=notify
User=saebyeok
Group=saebyeok
SupplementaryGroups=video render
RuntimeDirectory=saebyeok
RuntimeDirectoryMode=0750
StateDirectory=saebyeok
StateDirectoryMode=0700
CPUAffinity=0 2 4 6 8 10 12 14
Nice=-5
CapabilityBoundingSet=CAP_SYS_NICE CAP_IPC_LOCK
AmbientCapabilities=CAP_SYS_NICE CAP_IPC_LOCK
MemorySwapMax=0
MemoryHigh=24G
MemoryMax=27G
LimitMEMLOCK=infinity
LimitNOFILE=65536
OOMScoreAdjust=300
IPAddressDeny=any
IPAddressAllow=127.0.0.1/32
TimeoutStartSec=300s
TimeoutStopSec=30s
WatchdogSec=30s
KillMode=mixed
Restart=on-failure
RestartSec=5s
Environment=SAEBYEOK_P_CORES=0,2,4,6,8,10,12,14
Environment=SAEBYEOK_SQPOLL_CPU=23
ExecStart=/opt/saebyeok/bin/saebyeokd --model-dir /var/lib/saebyeok/models/runtime --ipc-ring %t/saebyeok/ipc.ring --sensory-ring %t/saebyeok/sensory.ring --gate-sock %t/daehan-gate/agent.sock

# Hardening
NoNewPrivileges=yes
PrivateTmp=yes
ProtectSystem=strict
ProtectHome=yes
ReadWritePaths=/var/lib/saebyeok /run/saebyeok
ReadOnlyPaths=/var/lib/saebyeok/models
RestrictAddressFamilies=AF_UNIX AF_INET
RestrictSUIDSGID=yes
LockPersonality=yes
SystemCallArchitectures=native

[Install]
WantedBy=saebyeok.target
```

#### (2) `/etc/systemd/system/saebyeok-gateway.service`
```ini
[Unit]
Description=SAEBYEOK Pre-Body Security HTTP/SSE Gateway (127.0.0.1:18080)
After=saebyeokd.service daehan-gated.service tailscaled.service
Wants=saebyeokd.service
StartLimitIntervalSec=60s
StartLimitBurst=10

[Service]
Type=notify
User=saebyeok
Group=saebyeok
CPUAffinity=20 21 22
CPUWeight=50
Nice=5
MemorySwapMax=0
MemoryHigh=256M
MemoryMax=512M
LimitNOFILE=16384
OOMScoreAdjust=-300
IPAddressDeny=any
IPAddressAllow=127.0.0.1/32
TimeoutStartSec=15s
TimeoutStopSec=10s
WatchdogSec=15s
KillMode=mixed
Restart=on-failure
RestartSec=1s
ExecStartPre=/usr/bin/test -f /var/lib/saebyeok/auth/tokens.json
ExecStart=/opt/saebyeok/bin/saebyeok-gateway --bind 127.0.0.1:18080 --ipc-ring %t/saebyeok/ipc.ring --gate-sock %t/daehan-gate/agent.sock --token-store /var/lib/saebyeok/auth/tokens.json

NoNewPrivileges=yes
PrivateTmp=yes
ProtectSystem=strict
ProtectHome=yes
ReadOnlyPaths=/var/lib/saebyeok/auth
ReadWritePaths=/run/saebyeok
RestrictAddressFamilies=AF_UNIX AF_INET
RestrictSUIDSGID=yes
LockPersonality=yes
SystemCallArchitectures=native

[Install]
WantedBy=saebyeok.target
```

#### (3) `/etc/systemd/system/saebyeok-edge.service` (Apache-2.0 독립 프로세스)
```ini
[Unit]
Description=SAEBYEOK NOVA L3 Vision Server (TensorRT FP16, :8444, Tier 0 VRAM)
After=network-online.target
StartLimitIntervalSec=60s
StartLimitBurst=5

[Service]
Type=notify
User=saebyeok-edge
Group=saebyeok-edge
SupplementaryGroups=video render
RuntimeDirectory=saebyeok-edge
RuntimeDirectoryMode=0750
CPUAffinity=18 19
Nice=-5
CapabilityBoundingSet=CAP_SYS_NICE
AmbientCapabilities=CAP_SYS_NICE
MemorySwapMax=0
MemoryHigh=3G
MemoryMax=4G
LimitMEMLOCK=infinity
LimitNOFILE=8192
OOMScoreAdjust=-600
# tailscale serve --https=8444 http://127.0.0.1:8444 구성을 기본으로 가정
IPAddressDeny=any
IPAddressAllow=127.0.0.1/32
TimeoutStartSec=120s
TimeoutStopSec=15s
WatchdogSec=10s
KillMode=mixed
Restart=on-failure
RestartSec=2s
Environment=SAEBYEOK_EDGE_BIND=127.0.0.1:8444
ExecStartPre=/opt/saebyeok-adapters/bin/verify_onnx_sha256 --manifest /etc/saebyeok/edge_model.sha256
ExecStart=/opt/saebyeok-adapters/bin/saebyeok-edge --config /etc/saebyeok/edge.toml

NoNewPrivileges=yes
PrivateTmp=yes
ProtectSystem=strict
ProtectHome=yes
ReadOnlyPaths=/etc/saebyeok /opt/saebyeok-adapters
RestrictAddressFamilies=AF_UNIX AF_INET
RestrictSUIDSGID=yes
LockPersonality=yes

[Install]
WantedBy=saebyeok.target
```

#### (4) `/etc/systemd/system/saebyeok-ai-gate.service` (Apache-2.0, `libcuda` 절대 금지)
```ini
[Unit]
Description=SAEBYEOK 10Hz AI Gate Heartbeat (Pure CPU, Zero-CUDA, E-Core Isolated)
After=chrony.service network-online.target
Wants=chrony.service
StartLimitIntervalSec=60s
StartLimitBurst=20

[Service]
Type=notify
User=saebyeok-gate
Group=saebyeok-gate
CPUAffinity=16 17
CPUSchedulingPolicy=fifo
CPUSchedulingPriority=50
MemorySwapMax=0
MemoryHigh=64M
MemoryMax=128M
LimitMEMLOCK=infinity
OOMScoreAdjust=-900
IPAddressDeny=any
IPAddressAllow=127.0.0.1/32
Environment=CUDA_VISIBLE_DEVICES=""
TimeoutStartSec=15s
TimeoutStopSec=3s
WatchdogSec=3s
KillMode=process
Restart=always
RestartSec=200ms
RestartPreventExitStatus=78
# |offset| + root_dispersion < 10 ms 하드 게이트 (chrony CSV: 필드는 버전별 검증 필수)
ExecStartPre=/opt/saebyeok-adapters/bin/check_chrony_offset --max-ms 10.0
ExecStart=/opt/saebyeok-adapters/bin/saebyeok-ai-gate --hz 10

NoNewPrivileges=yes
PrivateTmp=yes
ProtectSystem=strict
ProtectHome=yes
RestrictAddressFamilies=AF_UNIX AF_INET
RestrictSUIDSGID=yes
LockPersonality=yes

[Install]
WantedBy=saebyeok.target
```

#### (5) `/etc/systemd/system/saebyeok-ros2-reader.service` (Apache-2.0, 읽기 전용 ROS 2)
```ini
[Unit]
Description=SAEBYEOK Read-Only ROS 2 Telemetry Reader (ROS_DOMAIN_ID=96, Publishers==0)
After=network-online.target saebyeokd.service
Wants=saebyeokd.service
StartLimitIntervalSec=60s
StartLimitBurst=5

[Service]
Type=notify
User=saebyeok-ros
Group=saebyeok-ros
SupplementaryGroups=saebyeok
CPUAffinity=20 21 22
CPUWeight=50
Nice=5
MemorySwapMax=0
MemoryHigh=512M
MemoryMax=1G
OOMScoreAdjust=-200
IPAddressDeny=any
# rmw_cyclonedds_cpp LOCALHOST 전용 (필요 시 peers=127.0.0.1 XML 적용으로 멀티캐스트 제거)
IPAddressAllow=127.0.0.1/32
Environment=ROS_DOMAIN_ID=96
Environment=RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
Environment=ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
Environment=CYCLONEDDS_URI=file:///etc/saebyeok/cyclonedds_localhost.xml
TimeoutStartSec=30s
TimeoutStopSec=10s
WatchdogSec=15s
KillMode=mixed
Restart=on-failure
RestartSec=2s
ExecStart=/opt/saebyeok-adapters/bin/saebyeok-ros2-reader --sensory-ring /run/saebyeok/sensory.ring

NoNewPrivileges=yes
PrivateTmp=yes
ProtectSystem=strict
ProtectHome=yes
ReadOnlyPaths=/etc/saebyeok /opt/saebyeok-adapters
ReadWritePaths=/run/saebyeok
RestrictAddressFamilies=AF_UNIX AF_INET
RestrictSUIDSGID=yes
LockPersonality=yes

[Install]
WantedBy=saebyeok.target
```

#### (6) `/etc/systemd/system/saebyeok.target` (통합 관리)
```ini
[Unit]
Description=SAEBYEOK Local AI + Robotics Integrated Runtime Target
Wants=daehan-gated.service saebyeokd.service saebyeok-gateway.service saebyeok-edge.service saebyeok-ai-gate.service saebyeok-ros2-reader.service

[Install]
WantedBy=multi-user.target
```

> **참고 (`saebyeok-ros2-reader`의 `O_WRONLY` vs `O_RDONLY` IPC 표기 확인)**: `PLAN.md` §2.2는 `O_RDONLY` IPC라고 적었으나, `07_LAYERED_ARCHITECTURE_AND_XTASK.md` §2.1은 ROS2 리더가 `O_WRONLY`로 감각 링에 쓰고 `saebyeokd`가 `O_RDONLY`로 읽는다고 적었다. 두 방향이 엇갈려 있으므로 구현 전에 단방향 채널 이름(`sensory.ring`: 리더→데몬, `status.ring`: 데몬→리더)과 파일 권한(`ReadWritePaths` vs `ReadOnlyPaths`)을 확정해야 한다.

---

## 3. `scripts/t0_boundary_check.py` `'AGPL'` 오탐 실패 해결책

### 3.1 실측 실패 로그 및 근본 원인

2026-12-30 직접 실행 결과(`EXIT=1`):
```text
T0 BOUNDARY CHECK: FAIL
  - Leak/license pattern 'AGPL' matched in docs/design_input/reports/03_opus1_robotics.md
  - Leak/license pattern 'AGPL' matched in docs/design_input/reports/08_carbon_deep2_robotics_code.md
  - Leak/license pattern 'AGPL' matched in docs/specs/07_LAYERED_ARCHITECTURE_AND_XTASK.md
```

**매칭 문맥 확인 (3건 모두 실제 의존성이 아닌 '금지/배제 사유' 언급)**:
1. `docs/design_input/reports/03_opus1_robotics.md:141`: Ultralytics YOLO11이 카피레프트 배포임을 설명하며 `rfdetr_nano`(Apache-2.0) 선정을 권장.
2. `docs/design_input/reports/08_carbon_deep2_robotics_code.md:253, 372`: 해당 라이선스 오염 방지 격리 주의사항.
3. `docs/specs/07_LAYERED_ARCHITECTURE_AND_XTASK.md:1211, 1214`: `G03`/`G06` 차단 규칙 명세표 자체에 금지 토큰을 기술.

**근본 원인 (`scripts/t0_boundary_check.py:73-77, 196-211`)**:
- `LEAK_PATTERNS`가 `AGPL`을 **단순 대소문자 무시 부분문자열**로 정의하고, `git ls-files --cached --others --exclude-standard`로 수집한 **모든 파일(코드·매니페스트·산문 문서·신규 리뷰 보고서)**에 동일한 차단을 건다.
- 같은 스크립트의 추가 취약점 3건:
  1. **비밀값·이메일 스캐너(`G06`) 미구현**: 레거시 2개 리터럴만 찾고 실제 API 키(`sk-`, `ghp_`, `AIza`, `AKIA`), 새벽 토큰(`sbt_`, `sbk_`), PEM 개인키, 이메일 주소를 전혀 검사하지 않는다.
  2. **취약한 줄 단위 `Cargo.toml` 파서(`#L103-L111`)**: 여러 줄 인라인 테이블·`[dev-dependencies]`·`[workspace.dependencies]`·`exclude`를 정확히 파싱하지 못한다.
  3. **자기 제외 하드코딩(`#L202`)**: `if rel == "scripts/t0_boundary_check.py": continue` 한 줄로 해당 파일 전체를 스캔에서 빼 버려, 그 파일에 실수로 비밀값이 들어가도 통과한다.

### 3.2 대안 비교

| 방안 | 설명 | 장점 | 단점 | 판정 |
| :--- | :--- | :--- | :--- | :---: |
| A. `docs/` 전체 제외 | `if rel.startswith("docs/"): continue` | 1줄 수정으로 즉시 PASS | 문서에 실수로 붙은 실제 카피레프트 선언·비밀값·이메일까지 전부 놓침 | **비권장** |
| B. 특정 3파일 하드코딩 예외 | 3개 파일 경로만 allowlist | 최소 변경 | 새 리뷰(`06_*` 등)나 설계 문서가 추가될 때마다 즉시 재실패 | **비권장** |
| **C. 영역·문맥 분리 + `tomllib` + `G06` 분리** | ① 코드/매니페스트는 카피레프트 토큰 무조건 차단<br>② 산문 문서는 선언형(`SPDX-License-Identifier`, `license =`, `ultralytics`)은 차단하되 정책/배제 언급 문맥만 허용<br>③ 비밀값/이메일은 문서 포함 **전 파일 무예외 차단**<br>④ `Cargo.toml`은 표준 `tomllib` 사용 | 오탐 0건, 진짜 라이선스 혼입·비밀값 탐지율 대폭 상승, 외부 의존성 0개 유지 | 약 50~70줄 리팩토링 | **강력 권장** |

### 3.3 깔끔한 패치 설계안 (`scripts/t0_boundary_check.py` 핵심 교체 코드)

```python
import tomllib

# 1. 비밀값/이메일/레거시 유출 패턴 — 문서·스크립트 자기 자신 포함 전 파일 무예외 검사 (G06)
SECRET_AND_LEAK_PATTERNS = [
    ("legacy_token", re.compile(r"<LEGACY_LEAK_PATTERNS>", re.IGNORECASE)),
    ("saebyeok_token", re.compile(r"\bsb[tk]_[A-Za-z0-9_-]{4,}[._][A-Za-z0-9_-]{16,}")),
    ("openai_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b")),
    ("github_pat", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b")),
    ("google_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----")),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
]

# 2. 카피레프트 금지 검사 — 코드/매니페스트 vs 산문 문서 문맥 분리 (G03)
PROSE_DOC_DIRS = ("docs/", "openspec/", "paper/")
PROSE_DOC_FILES = {"README.md", "CHANGELOG.md", "PLAN.md", "ROADMAP.md", "HANDOFF.md", "DESIGN.md"}
COPYLEFT_TOKEN = re.compile(r"\bA?GPL(?:[- ]v?[23](?:\.\d+)?)?\b", re.IGNORECASE)
COPYLEFT_DECLARATION = re.compile(
    r"(?:SPDX-License-Identifier\s*:\s*.*A?GPL|"
    r"\blicense\s*[:=]\s*['\"]?.*A?GPL|"
    r"\blicensed\s+under\s+.*A?GPL|"
    r"\bultralytics\s*[=<>~])",
    re.IGNORECASE,
)
POLICY_MENTION_HINT = re.compile(
    r"(?:금지|배제|제외|차단|오염\s*방지|격리|미사용|대체|권장|forbidden|prohibited|banned|"
    r"excluded?|quarantine|avoid|disallow|reject|not\s+allowed|LEAK_PATTERNS|G0[36])",
    re.IGNORECASE,
)
ALLOW_MARKER = "t0-allow: license-policy"

def _is_prose_doc(rel: str) -> bool:
    return (
        rel in PROSE_DOC_FILES
        or (rel.startswith(PROSE_DOC_DIRS) and rel.endswith(".md"))
    )

def _check_license_tokens(rel: str, content: str) -> list[str]:
    errs: list[str] = []
    if rel == "scripts/t0_boundary_check.py":
        return errs  # 규칙 정의 파일의 정규식 리터럴만 제외 (비밀값 검사는 계속 수행!)
    is_doc = _is_prose_doc(rel)
    for lineno, line in enumerate(content.splitlines(), start=1):
        if ALLOW_MARKER in line:
            continue
        if COPYLEFT_DECLARATION.search(line):
            errs.append(f"[G03] Forbidden copyleft declaration in {rel}:{lineno}")
            continue
        if COPYLEFT_TOKEN.search(line):
            if is_doc and POLICY_MENTION_HINT.search(line):
                continue
            errs.append(f"[G03] Forbidden copyleft token in {rel}:{lineno}")
    return errs

# 3. stdlib tomllib 기반 Cargo.toml DAG 검증 (여러 줄 테이블·exclude·외부 크레이트 0개 정확 검사)
def _check_crate_deps_tomllib() -> list[str]:
    errs: list[str] = []
    root_data = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    members = set(root_data.get("workspace", {}).get("members", []))
    for crate in EXPECTED_WORKSPACE_CRATES:
        if f"crates/{crate}" not in members:
            errs.append(f"[G01] Workspace missing member 'crates/{crate}'")
    for crate, allowed in ALLOWED_CRATE_DEPS.items():
        path = ROOT / "crates" / crate / "Cargo.toml"
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        for sec in ("dependencies", "build-dependencies"):
            for dep, spec in data.get(sec, {}).items():
                real_pkg = spec.get("package", dep) if isinstance(spec, dict) else dep
                if real_pkg not in allowed:
                    errs.append(f"[G01] DAG/external dep violation in {crate} [{sec}]: '{dep}' -> '{real_pkg}'")
                if isinstance(spec, dict) and "path" not in spec:
                    errs.append(f"[G01] External crates.io dependency forbidden in {crate}: '{dep}'")
    return errs
```

- **효과**: 기존 오탐 3건 즉시 해소, 새 리뷰/설계 문서에서도 배제 사유를 자유롭게 기술 가능, `Cargo.toml`·`.rs`·`.py`·`.sh` 및 문서 내 실제 선언형 혼입(`SPDX-License-Identifier: ...`)은 100% 차단, 이메일·토큰은 스크립트 자기 자신 포함 전수 차단.

---

## 4. `scripts/` 하위 9개 스크립트 전수 운영 감사

| 스크립트 | 심각도 | 발견 사항 | 개선안 |
| :--- | :---: | :--- | :--- |
| [deploy_daehan_4070s.sh](file:///home/young/orca/projects/saebyeok/scripts/deploy_daehan_4070s.sh) | **P0** | • `#L18` `/home/kccistc/models/...` 타 호스트 하드코딩<br>• `#L43-L46` `linux_motor_wayland_probe.c` 무조건 빌드(`desktop-motor` 미반영)<br>• `#L87-L129` `systemd --user` + `OOMScoreAdjust=-200` + `MemorySwapMax`/`CPUAffinity`/`IPAddressDeny` 누락<br>• `#L158-L161` 삭제 예정 `install_daehan_solace.sh` 자동 실행<br>• 배포 전 `chrony`·포트·여유 디스크 preflight 및 실패 롤백 없음 | `scripts/deploy_saebyeok.sh`로 개편: `--mode system\|user`, `--with-desktop-motor`, `--model-dir` 필수 인자(또는 XDG 기본), preflight 검증, 원자적 바이너리 교체(`/opt/saebyeok/releases/<sha>` 심볼릭 링크 스왑 → 즉시 롤백), `systemd-analyze verify` 게이트 |
| [t0_boundary_check.py](file:///home/young/orca/projects/saebyeok/scripts/t0_boundary_check.py) | **P0** | `'AGPL'` 문서 오탐 `EXIT=1`, `G06` 비밀값/이메일 미검사, 줄 단위 TOML 파서, 자기 제외로 비밀값 사각지대 | §3.3 패치 적용 (`tomllib` + 문맥/영역 분리 + `G06` 전수) |
| [install_hippocampus_udev.sh](file:///home/young/orca/projects/saebyeok/scripts/install_hippocampus_udev.sh) | **P1** | 방어 로직 매우 우수(`disk` 그룹 거부, `findmnt`/`swaps`/`holders`/`blkid`/2MiB 정렬/UUID 핀). 단, `--partlabel daehan-hippocampus`·`--group daehan` 기본값 구형 명칭, 듀얼부팅 Windows 파티션 안내 부족 | 기본값/문구 `saebyeok` 병행 지원(`--partlabel`, `--group`), `dry-run` 요약에 `model`/`serial` 출력 추가 |
| [emit_h1_raw.py](file:///home/young/orca/projects/saebyeok/scripts/emit_h1_raw.py) | **P1** | `#L15-L19` `experiments/tf_20261213_daehan_v2/probe_daehan_v2.py`를 직접 임포트. M0/M4에서 과거 `DAEHAN` 실험 폴더 정리 시 즉시 `ModuleNotFoundError` | `새벽` 실증 실험 경로로 갱신하거나 레거시 보존 여부 명시 |
| [run_baremetal_e3.sh](file:///home/young/orca/projects/saebyeok/scripts/run_baremetal_e3.sh) | **P2** | `#L20, #L101` `/tmp/daehan_e3_*_$$` 예측 가능 경로(심볼릭 링크 경합 가능), `cpufreq` 거버너·`chrony`·GPU `sm_89`·`avx_vnni` 출력 누락 | `mktemp -d` + `trap` 정리로 교체, `avx_vnni`/`chronyc`/`nvidia-smi` 프로파일 출력 추가 |
| [run_wsl2_e2.sh](file:///home/young/orca/projects/saebyeok/scripts/run_wsl2_e2.sh) | **P2** | `#L10-L14` `/tmp/daehan_*_$$` 예측 가능 경로, `linux_motor_wayland_probe.c` 무조건 컴파일 | `mktemp -d` 적용, 헤드리스 검증용 `--skip-motor` 플래그 추가 |
| [install_daehan_solace.sh](file:///home/young/orca/projects/saebyeok/scripts/install_daehan_solace.sh) | **P2** | `Najeon` 테마·`desktop/daehan_solace` 전용 | M0 `theme/`·`branding/` 제거 시 함께 삭제하거나 `desktop-motor` opt-in 하위로 격리 |
| [build_wallpaper_assets.py](file:///home/young/orca/projects/saebyeok/scripts/build_wallpaper_assets.py) | **P2** | `branding/`·`theme/` 자산 생성 전용 | `04_M0_EXECUTION_RUNBOOK.md` §4대로 M0에서 제거 확정 |
| [verify_theme_e2.py](file:///home/young/orca/projects/saebyeok/scripts/verify_theme_e2.py) | **P2** | `branding/`·`theme/` 검증 전용 | `04_M0_EXECUTION_RUNBOOK.md` §4대로 M0에서 제거 확정 |

---

## 5. 깃허브 공개 시 타 PC 원클릭 검증 · 설치 UX 개선안

### 5.1 지원 하드웨어 매트릭스 및 폴백 계약

| 타깃 PC 유형 | CPU 커널 (런타임 자동 선택) | GPU 백엔드 (`dlopen`) | Docker 지원 | `quickstart.sh` / `e3-verify` 최종 판정 라벨 |
| :--- | :--- | :--- | :--- | :--- |
| **`AVX-512 VBMI+VNNI` + NVIDIA** | `Avx512VbmiVnni` | `CudaDriver` (`libcuda.so.1`) | `--gpus all` | `PASS_AVX512_CUDA` |
| **Intel Hybrid (`i7-13700K` 등) + NVIDIA** | **`Avx2Vnni`** + 물리 P코어 핀닝 | `CudaDriver` (`libcuda.so.1`) | `--gpus all` | `PASS_AVX2VNNI_CUDA` |
| **`AVX2` 일반 (AMD Ryzen/구형 Intel) + 비-NVIDIA** | `Avx2` | **`SimFallback` / CPU-Only** | **표준 CPU 이미지** | `PASS_AVX2_CPU_ONLY` *(오류 아님!)* |
| **비-AVX2 구형 x86_64 / ARM64** | `ScalarFallback` | `SimFallback` / CPU-Only | 멀티아치(`amd64`/`arm64`) | `PASS_SCALAR_CPU_ONLY` |
| **WSL2 (Windows + NVIDIA)** | `Avx2*` / `Scalar` | `CudaDriver` (WSL CUDA) | Docker Desktop GPU | `PASS_WSL2_CUDA` *(THP/PMU 항목은 `SKIP_HYPERVISOR`)* |

> **핵심 UX 개선점**: [cuda_driver_ffi.rs](file:///home/young/orca/projects/saebyeok/crates/daehan-cortex-gpu/src/cuda_driver_ffi.rs#L164)는 이미 `-lcuda` 하드 링크 없이 런타임 `dlopen("libcuda.so.1")`으로 동작하며 미존재 시 `SimFallback`으로 떨어진다. 따라서 공개 `e3-verify`는 `avx512 == false`나 `CUDA == missing`을 실패(`EXIT 1`)로 보지 않고 **`--profile auto --json`에서 환경별 기대 티어로 등급 판정(`EXIT 0`)**해야 한다.

### 5.2 원클릭 검증 · 설치 엔트리포인트 (`scripts/quickstart.sh`)

```bash
# 공개 README 최상단 3줄 UX 목표:
git clone https://github.com/<ORG>/saebyeok.git && cd saebyeok
bash scripts/quickstart.sh --verify          # 비파괴: 의존성 0개, 5분 내 빌드+자체 검증
# 또는 Docker (비-NVIDIA PC 포함, 호스트 Rust 불필요):
docker compose --profile cpu up --build      # 비-NVIDIA: 127.0.0.1:18080
docker compose --profile cuda up --build     # NVIDIA: --gpus all, 127.0.0.1:18080
```

**`scripts/quickstart.sh` 필수 동작 단계**:
1. **1-화면 환경 진단 표 출력**: OS/커널, CPU 모델, ISA(`avx512f/vbmi/vnni`, `avx_vnni`, `avx2`), 하이브리드 P/E 토폴로지, RAM/Swap/THP, NVMe 가용 공간, `libcuda.so.1`/`nvidia-smi`, `chronyc`, 포트 충돌(`8080/8443/7447/18080/8444`).
2. **모드 자동 선택**: `--verify`(기본, 비파괴), `--install-systemd`(root 확인 후 시스템 유닛 배포 + `systemd-analyze verify`), `--docker-cpu` / `--docker-cuda`, `--uninstall`.
3. **안전 불변식**: 절대 `sudo` 없이 시스템을 건드리지 않으며, `--verify`는 저장소 밖 파일 생성 0건(`.tmp/` 또는 `mktemp -d`만 사용 후 삭제).
4. **결과 요약**: 마지막 5줄에 `TIER`, `SIMD_BACKEND`, `GPU_BACKEND`, `T0_STATUS`, `NEXT_STEP` 1줄씩 출력.

### 5.3 멀티스테이지 `Dockerfile` & `docker-compose.yml` 설계

```dockerfile
# syntax=docker/dockerfile:1.7
FROM rust:1.86-bookworm AS builder
# ※ 실제 공개 시 프로젝트 최소 지원 rustc(MSRV)로 고정 (현재 호스트: 1.101.0)
WORKDIR /src
COPY Cargo.toml Cargo.lock LICENSE NOTICE ./
COPY crates ./crates
COPY experiments/tf_20261214_phase4_motor_sleep/golden_vectors.jsonl ./experiments/tf_20261214_phase4_motor_sleep/
COPY experiments/tf_20261215_general_90tps/golden_vectors.jsonl ./experiments/tf_20261215_general_90tps/
# 기본 빌드: 헤드리스(desktop-motor OFF), 외부 크레이트 0개 → 완전 오프라인 재현 가능
# -C target-cpu=native 금지 (타 PC SIGILL 방지)
RUN cargo build --workspace --profile release-dist --locked

FROM ubuntu:24.04 AS runtime-cpu
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system saebyeok && useradd --system --gid saebyeok --home /nonexistent --shell /usr/sbin/nologin saebyeok \
    && mkdir -p /run/saebyeok /var/lib/saebyeok && chown -R saebyeok:saebyeok /run/saebyeok /var/lib/saebyeok
COPY --from=builder /src/target/release-dist/saebyeokd /src/target/release-dist/saebyeok-gateway /src/target/release-dist/saebyeokctl /usr/local/bin/
USER saebyeok
EXPOSE 18080
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
  CMD ["saebyeokctl", "health-check", "--url", "http://127.0.0.1:18080/healthz"]
ENTRYPOINT ["/usr/local/bin/saebyeokctl", "e3-verify", "--portable"]

# NVIDIA CUDA 드라이버는 호스트 NVIDIA Container Toolkit이 libcuda.so.1 마운트로 주입 (이미지 경량 유지)
FROM runtime-cpu AS runtime-cuda
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
```

```yaml
# docker-compose.yml (127.0.0.1 단독 바인딩 · read_only · 무권한 기본값)
services:
  saebyeok-cpu:
    profiles: ["cpu"]
    build: { context: ., target: runtime-cpu }
    ports: ["127.0.0.1:18080:18080"]
    read_only: true
    tmpfs: ["/run/saebyeok:rw,noexec,nosuid,size=64m", "/tmp:rw,noexec,nosuid,size=128m"]
    security_opt: ["no-new-privileges:true"]
    cap_drop: ["ALL"]
    restart: unless-stopped

  saebyeok-cuda:
    profiles: ["cuda"]
    build: { context: ., target: runtime-cuda }
    ports: ["127.0.0.1:18080:18080"]
    read_only: true
    tmpfs: ["/run/saebyeok:rw,noexec,nosuid,size=64m", "/tmp:rw,noexec,nosuid,size=128m"]
    security_opt: ["no-new-privileges:true"]
    cap_drop: ["ALL"]
    deploy:
      resources:
        reservations:
          devices: [{ driver: nvidia, count: 1, capabilities: [gpu] }]
    restart: unless-stopped
```

> **주의**: 현재 코드베이스는 아직 `saebyeokd`/`saebyeok-gateway`/`saebyeokctl` 리네임 전(`daehand`/`daehanctl`)이며, `golden_vectors.jsonl` 2개와 `Cargo.toml`의 `[profile.release-dist]` 추가가 선행되어야 위 `Dockerfile`이 그대로 빌드된다.

### 5.4 GitHub Actions CI 매트릭스 (`.github/workflows/ci.yml` 최소 구성)

1. **`t0-gate` (`ubuntu-24.04`, `< 10s`)**: `python3 scripts/t0_boundary_check.py` (문맥 분리 + `tomllib` + `G06` 비밀값/이메일 스캔 + 향후 `cargo xtask guard`).
2. **`rust-matrix` (`ubuntu-24.04`)**:
   - 기본 헤드리스: `cargo test --workspace --locked --profile ci`
   - 피처 조합: `cargo build --workspace --locked --features desktop-motor`
   - 크로스 ISA 스모크: `RUSTFLAGS="-C target-feature=-avx2"` 또는 `qemu`/`x86-64-v2` 타깃 확인으로 `ScalarFallback` 컴파일 깨짐 방지
3. **`docker-smoke` (`ubuntu-24.04`, 비-NVIDIA)**: `docker build --target runtime-cpu .` + 컨테이너 내 `e3-verify --portable` (`PASS_*_CPU_ONLY` 확인).
4. **`release-artifacts` (태그 push 시)**: `release-dist` 빌드 → `SHA256SUMS.txt` + `cargo metadata --no-deps --format-version 1` 기반 SBOM(외부 크레이트 `0`개 증빙) 첨부.

### 5.5 공개 전 필수 위생 체크리스트

- [ ] `README.md`를 `DAEHAN` / `i7-11700K` / `:8080` 기준에서 `새벽(SAEBYEOK)` / 다중 PC 매트릭스 / `:18080` 기준으로 갱신
- [ ] `scripts/deploy_daehan_4070s.sh`의 `/home/kccistc/...` 등 개인·특정 호스트 경로 완전 제거
- [ ] `Cargo.toml`의 `repository`, `version`, `license-file` 갱신 및 `NOTICE` 보존 확인 (`PolyForm-Noncommercial-1.0.0` ↔ `adapters/` `Apache-2.0` 명시)
- [ ] `SECURITY.md`(취약점 보고, `0.0.0.0`/Funnel 금지 정책) 및 `CONTRIBUTING.md`(원클릭 검증 방법) 추가
- [ ] 전 파일 비밀값·이메일·로컬 절대경로 스캔 `0`건 (`G06` 통과)
- [ ] `PLAN.md` §4 / `03` / `04` / `05` / `07` 간 포트(`18080`)·코어(`ai-gate`: `16,17`) 드리프트 해소

---

## 6. 단계별 적용 로드맵 & 검증 오라클

| 단계 | 작업 항목 | 결정론적 검증 명령 (DoD) |
| :--- | :--- | :--- |
| **M0 (즉시)** | • `chrony` 설치<br>• `t0_boundary_check.py` §3.3 패치 (`tomllib` + 문맥 분리 + `G06`)<br>• `Cargo.toml` `[profile.release]` + `[profile.ci]` 추가<br>• 문서 포트(`18080`)·`ai-gate` 코어(`16,17`) 단일화<br>• `motor_sleep.rs:599` 골든 벡터 보존 명시 | `chronyc tracking`<br>`python3 scripts/t0_boundary_check.py` (EXIT 0)<br>`cargo test --workspace --locked --profile ci`<br>`cargo build --workspace --release` |
| **M1~M2** | • `daemon.rs:1296` 워치독 데드락 은폐 수정<br>• `deploy_daehan_4070s.sh` → `deploy_saebyeok.sh` (시스템 유닛 + 원자적 롤백)<br>• `systemd` 5-데몬 유닛 배포 + `IPAddressDeny=any` cgroup 실증 | `systemd-analyze verify /etc/systemd/system/saebyeok*.service`<br>`systemd-analyze security saebyeok-gateway.service`<br>`systemd-run --wait --rm -p IPAddressDeny=any ...` (`EPERM` 확인) |
| **M3** | • `saebyeok-ai-gate` `RestartSec=200ms` / `WatchdogSec=3s` / `fifo 50` + GPU 100% 부하 중 0 ESTOP 실증<br>• `saebyeok-ros2-reader` `Publishers==0` + `cyclonedds_localhost.xml` | `ros2 node info` `Publishers == 0`<br>`grep VmSwap /proc/$(pidof saebyeokd)/status` (`0 kB`) |
| **M4 (공개)** | • `scripts/quickstart.sh`, `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`<br>• `e3-verify --portable --json` 티어별 판정<br>• 비-NVIDIA Docker 스모크 + `SHA256SUMS.txt` | `docker compose --profile cpu build`<br>`bash scripts/quickstart.sh --verify` (EXIT 0) |

---

## 7. 제안하는 다음 검토 1건

- **추천 검토**: M0에서 `t0_boundary_check.py` 패치와 `Cargo.toml` 프로파일을 반영한 직후, **`systemd` 5-데몬 시스템 유닛 실배포 전 보안·권한 감사(`systemd-analyze security` + `IPAddressDeny=any` `EPERM` 실측 + `saebyeok-ai-gate` `chrony` `ExecStartPre` 실측)** 1회를 실행할 것을 제안한다.
