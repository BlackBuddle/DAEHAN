# 07. 단방향 5계층 아키텍처 · 헥사고날 포트 계약 · 라이선스 격리 · `xtask` DAG 가드 명세

- **문서 ID**: `SAEBYEOK-SPEC-07`
- **상태**: 확정 아키텍처 계약 (M0 구조 기준선 ~ M4 공개 배포 게이트)
- **기반 코드베이스**: `BlackBuddle/DAEHAN` v0.3.1 (순수 Rust, 외부 크레이트 `0`개 코어 원칙)
- **대상 환경**: Ubuntu 24.04+ Linux 전용 · `rustc 1.101.0` · `Python 3.12` (AST 경계 감사 및 ROS 2 Jazzy 독립 어댑터) · `NVIDIA RTX 4070 SUPER 12GB` · `Intel Core i7-13700K`

---

## 0. 결론 (Executive Summary)

1. **단방향 5계층 DAG 재편 (`DAEHAN` 4계층 결합 부채 해체)**:
   - 기존 `DAEHAN`에서 `daehanctl`이 `daehand`에 역결합되고 단일 파일(`openai_server.rs` 1,535줄)에 HTTP·보안·추론 제어가 혼재하던 구조를 해체하여, **Layer 0 (`saebyeok-contract`) → Layer 1 (`saebyeok-core`) → Layer 2 (`daehan-slab`, `daehan-cortex-gpu`, `saebyeok-gate`) → Layer 3 (`saebyeokd`, `saebyeok-gateway`, `saebyeokctl`) → Layer 4 (비링크 독립 `Apache-2.0` 프로세스 3종: `saebyeok-edge`, `saebyeok-ai-gate`, `saebyeok-ros2-reader`)**의 엄격한 단방향 5계층 비순환 그래프(DAG)로 고정한다.
   - 같은 계층(Layer 2 내부 형제 간, Layer 3 내부 형제 간)의 **수평 의존(Horizontal Coupling)까지 전면 금지**한다. `saebyeok-gateway`와 `saebyeokctl`은 `saebyeokd`를 라이브러리로 링크하지 않고 `/run/saebyeok/ipc.ring`(`4 MiB` `MAP_SHARED`) 및 `/run/saebyeok/control.sock`(UDS)으로만 통신한다.
2. **외부 크레이트 `0`개 순수 코어 & 5대 헥사고날 포트 트레이트**:
   - Layer 0~3 전체 Rust 워크스페이스는 `crates.io` 외부 의존성 `0`개 원칙을 유지하여 공급망 오염 위험을 `0%`로 봉쇄한다.
   - Layer 1(`saebyeok-core`, `#![forbid(unsafe_code)]`, `0` OS I/O)에 **`InferenceBackendPort`**, **`VramArbiterPort`**, **`PreBodySecurityPort`**, **`SensoryRingPort`**, **`AgentConnectorPort`** 5대 포트 트레이트와 값 기반 에러 타입을 정의한다. 특히 `PreBodySecurityPort`는 비공개 생성자를 가진 **`VerifiedBodyPermit` Typestate 토큰**을 반환하여 인증·헤더 검증 전 HTTP 바디 선읽기를 컴파일 타임에 원천 차단한다.
3. **`PolyForm-Noncommercial-1.0.0` ↔ `Apache-2.0` 컴파일·링크 완전 격리**:
   - 루트 Cargo 워크스페이스(`crates/*`, `PolyForm-Noncommercial-1.0.0`)는 `exclude = ["adapters/*"]`로 Layer 4 어댑터(`Apache-2.0`)를 물리적으로 배제한다.
   - Layer 4 어댑터 3종(`saebyeok-edge`, `saebyeok-ai-gate`, `saebyeok-ros2-reader`)은 코어 크레이트에 대한 소스 임포트, 정적(`.rlib`/`.a`)·동적(`.so`/`cdylib`/`PyO3`/`ctypes`) 링크, `build.rs` 공유를 일절 금지하고 오직 공개 와이어 규격(HTTPS JSON, UDS JSON, `O_WRONLY`/`O_RDONLY` 고정 레이아웃 파일)으로만 통신한다.
4. **`cargo xtask guard` + `scripts/t0_boundary_check.py` 10대 결정론적 CI 게이트 (`G01~G10`)**:
   - 순환·역방향·수평 의존(`G01`), Layer 0/1 OS·FFI 침투(`G02`), 라이선스 경계 침범(`G03`), 허용 5개 파일 외 `unsafe` 사용(`G04`), `sh -c` 등 셸 호출(`G05`), 평문 토큰·비밀값·식별자 유출(`G06`), ROS 2 `create_publisher` 및 `/cmd_vel*` 발행(`G07`), `saebyeok-ai-gate`의 CUDA 라이브러리 로드(`G08`), `0.0.0.0`/`/dev/shm`/충돌 포트 하드코딩(`G09`), `desktop-motor` 피처 누수 및 문서 드리프트(`G10`)를 `< 3 s` 내에 결정론적으로 차단한다.

---

## 1. 근거 · 가정 · 한계 및 스펙 간 정합성 조정

### 1.1 실증 근거 (`E1` 코드 및 설계 문서 대조)
1. **`BlackBuddle/DAEHAN` 원본 감사 근거**:
   - `Cargo.toml`: 7개 크레이트 워크스페이스(`daehan-contract`, `daehan-core`, `daehan-slab`, `daehan-cortex-gpu`, `daehan-gate`, `daehand`, `daehanctl`), `[workspace.lints.rust] unsafe_code = "forbid"`, 외부 의존성 `0`개 확인.
   - `scripts/t0_boundary_check.py`: `ALLOWED_CRATE_DEPS`에서 `daehanctl`이 `daehand`를 포함한 상위 6개 크레이트 전체에 의존하고 있음을 확인(Layer 4 수평 결합 부채). `ALLOWED_UNSAFE_FILES` 5개 파일 격리, `PURE_CORE_CRATES` OS/FFI 차단 정규식, `BANNED_SHELL_PATTERNS` 확인.
   - `crates/daehan-core/src/backend_port.rs`: `0` OS I/O 순수 `InferenceBackendPort` 및 `BackendInferRequest::validate()` Fail-Closed 검증 구조 확인(단, GBNF `json_schema`, `reasoning_effort`, 즉시 취소 시그널, SHA-256 핀 모델 적재 인터페이스 부재).
   - `crates/daehand/src/ipc_ring.rs` & `crates/daehan-contract/src/ipc.rs`: `#[repr(C, align(64))]` `IpcSlotHeader` (`epoch_u48` ABA 방어, `CRC32C`, `/run/daehan/ipc.ring` `0750`, `/dev/shm` 금지) 확인.
   - `LICENSE`: `PolyForm-Noncommercial-1.0.0` 전문 및 `Notices`(`Required Notice:` 보존 의무) 조항 확인.
2. **`새벽(SAEBYEOK)` 상위 계획 및 형제 스펙 근거**:
   - `PLAN.md` §1~§2, `docs/결정_기록.md`, `docs/함정_기록.md`: 안 A(순수 성능 직접 개조), `theme/`·`branding/` 제거, `desktop-motor` 피처 선택화, P코어(`0,2,4,6,8,10,12,14`) 추론 핀닝 및 E코어(`16..23`) 어댑터 격리.
   - `01_WEB_UI_AND_VRAM_LEASE.md`: `192 × 64 MiB` 청크 5-Tier VRAM 우선순위, NVML 실측 기반 Lease/Evict, `pid` + `starttime` 기반 2초 주기 Dead-Holder Reaper.
   - `05_NOVA_ROS2_AND_E3_ORACLE.md`: 포트/도메인 무충돌 배치(`:18080`, `:8444`, `ROS_DOMAIN_ID=96`), `saebyeok-ai-gate` `libcuda` 미로드 + `chrony < 10 ms`, `saebyeok-ros2-reader` 4중 안전 잠금, `Apache-2.0` 독립 프로세스 분리.
   - `06_ORCA_ACP_AND_SECURITY_AUDIT.md`: `openai_server.rs` 보안 결함 4건 해체, Pre-Body 5단 보안 게이트, `saebyeok connect opencode2` / `saebyeok acp` / `saebyeok mcp` 규격.

### 1.2 가정 (Assumptions)
1. **동결 코어 최소 수정 가정**: `daehan-slab`(AVX-512/AVX2/Scalar VQ-LUT, `DHSLAB02`, `DHPLE001`)과 `daehan-cortex-gpu`(PTX 7.0 `sm_80+`, 런타임 `dlopen("libcuda.so.1")`)는 내부 모듈 경로와 `daehan_contract`/`daehan_core` 심볼 참조가 방대하므로, Cargo의 패키지 별칭(`daehan-contract = { package = "saebyeok-contract", ... }`)을 사용하여 동결 코어 내부 `use` 문을 대규모 치환하지 않고도 새 계층에 무결하게 편입한다.
2. **툴체인 가용성 가정**: CI 및 개발 호스트에 `rustc 1.101.0+`(`edition = "2021"` 호환 유지, 필요 시 개별 신규 크레이트 `2021`/`2024` 선택 가능하되 워크스페이스 통일성을 위해 M0에서는 `2021` 기준선 유지)와 표준 라이브러리 내장 `python3 (3.12+)`가 설치되어 있어, 외부 `pip` 패키지나 `crates.io` 다운로드 없이 에어갭(Air-gapped) 상태에서 모든 빌드와 `xtask`/`T0` 감사가 실행된다고 가정한다.
3. **런타임 디렉토리 권한 가정**: `systemd` 서비스 기동 시 `RuntimeDirectory=saebyeok` 및 `RuntimeDirectoryMode=0750`을 통해 `/run/saebyeok/`이 생성되며, 동일 그룹(`saebyeok`) 내 허가된 프로세스만 파일 모드(예: `ros2_sensory.ring` 소비자 `O_RDONLY`)에 따라 접근한다고 가정한다.

### 1.3 한계 및 스펙 간 드리프트 해소 규약 (Limitations & Drift Resolution)
1. **정적 AST/정규식 가드의 이론적 한계와 다중 방어**:
   - `xtask` 및 `t0_boundary_check.py`의 정적 분석만으로는 런타임 동적 코드 생성(`eval`, `getattr`)이나 커널 수준 권한 오용을 100% 단독 증명할 수 없다. 따라서 본 아키텍처는 `G05`/`G07`에서 Python `eval`/`exec`/`getattr` 동적 디스패치까지 함께 차단하고, 런타임 `Landlock` 샌드박스(Layer 2), `ReadOnlyNode` 런타임 트랩(`os._exit(77)`), `systemd` `MemorySwapMax=0` 및 `ros2 node info` `Publishers == 0` E3 오라클을 겹쳐 다층 방어(Defense-in-Depth)를 구성한다.
2. **[스펙 간 드리프트 해소 — 게이트웨이 기본 포트 단일 정본화]**:
   - 초기 문서(`01`, `04`, `PLAN.md` §4 표)의 임시 분리 포트(`127.0.0.1:8081`)와 실기 전수 포트 스캔 후 확정된 `PLAN.md` §2.2 및 `05_NOVA_ROS2_AND_E3_ORACLE.md` §1의 확정 포트(`127.0.0.1:18080`) 간 표기 차이를 해소하기 위해, **`saebyeok-contract::net::DEFAULT_GATEWAY_PORT = 18080` (`127.0.0.1:18080`)을 유일한 코드 상수 정본**으로 확정한다 (`--bind 127.0.0.1:<port>` 런타임 오버라이드 허용, 단 호스트 점유 포트 `8080`, `8443`, `7447`, `18765`는 `FORBIDDEN_BIND_PORTS`로 지정하여 기동 시 즉시 거부).

---

## 2. 단방향 5계층 크레이트 & 프로세스 DAG 아키텍처

### 2.1 전체 5계층 토폴로지 다이어그램

화살표(`──▶`)는 **컴파일 타임 의존 방향(`A ──▶ B`는 `A`가 `B`를 `Cargo.toml`에서 의존함)**을 뜻하며, 이중선(`══▷`)은 **링크 없는 프로세스 간 와이어 통신(IPC/HTTP/UDS)**을 뜻한다. 모든 화살표는 위에서 아래(상위 계층 → 하위 계층)로만 흐르며 역방향·수평 화살표는 `0`개다.

```text
╔════════════════════════════════════════════════════════════════════════════════════════╗
║ Layer 4 : 독립 Apache-2.0 프로세스 어댑터 (Cargo workspace exclude, 코어 링크 0건)     ║
║  ┌──────────────────────────┐ ┌──────────────────────────┐ ┌─────────────────────────┐ ║
║  │ saebyeok-edge (:8444)    │ │ saebyeok-ai-gate (10 Hz) │ │ saebyeok-ros2-reader    │ ║
║  │ TRT FP16 RF-DETR-Nano    │ │ 순수 CPU (libcuda 금지)  │ │ DOMAIN_ID=96, LOCALHOST │ ║
║  │ Tier 0/1 768MiB, <=80ms  │ │ chrony <10ms, 0 Swap     │ │ 9 토픽 구독, 발행 0건   │ ║
║  └────────────╥─────────────┘ └────────────╥─────────────┘ └────────────╥────────────┘ ║
╚═══════════════╬════════════════════════════╬════════════════════════════╬══════════════╝
                ║ UDS 상태/VRAM 조율          ║ UDS 읽기 전용 헬스         ║ O_WRONLY 링 기록
                ▼                            ▼                            ▼ (saebyeokd O_RDONLY)
╔════════════════════════════════════════════════════════════════════════════════════════╗
║ Layer 3 : 데몬 · 보안 게이트웨이 · 에이전트 CLI (PolyForm-Noncommercial-1.0.0)         ║
║  ┌──────────────────────────┐ ┌──────────────────────────┐ ┌─────────────────────────┐ ║
║  │ saebyeokd (P코어 핀닝)   │ │ saebyeok-gateway (E코어) │ │ saebyeokctl (CLI/하네스)│ ║
║  │ 상주 추론·수면·VRAM 회수 │ │ 127.0.0.1:18080 + /ui    │ │ agent / mcp / acp /     │ ║
║  │ 4MiB IPC 서버 & 감각 링  │ │ Pre-Body 5단 보안 게이트 │ │ connect / import / e3   │ ║
║  └─────┬──────────┬─────────┘ └────────────┬─────────────┘ └──────┬───────────┬──────┘ ║
║        │          │      4MiB IPC / UDS    │   HTTP / UDS / IPC   │           │        ║
║        │          └────────────────────────┼──────────────────────┘           │        ║
╚════════┼───────────────────────────────────┼──────────────────────────────────┼────────╝
         │                                   │                                  │
         ▼                                   ▼                                  ▼
╔════════════════════════════════════════════════════════════════════════════════════════╗
║ Layer 2 : 동결 추론 커널 & 보안·샌드박스 어댑터 (형제 간 수평 의존 0건)                ║
║  ┌──────────────────────────┐ ┌──────────────────────────┐ ┌─────────────────────────┐ ║
║  │ daehan-slab (동결+FP8)   │ │ daehan-cortex-gpu (동결) │ │ saebyeok-gate           │ ║
║  │ DHSLAB02 2MB HugePage    │ │ dlopen(libcuda/libnvml)  │ │ Pre-Body 게이트 상태기계│ ║
║  │ AVX-512/AVX2/Scalar LUT  │ │ PTX sm_80+, 64MiB VMM    │ │ HMAC, Landlock, WAL     │ ║
║  │ #![deny(unsafe_code)]    │ │ #![deny(unsafe_code)]    │ │ [feature: desktop-motor]│ ║
║  └────────────┬─────────────┘ └────────────┬─────────────┘ └────────────┬────────────┘ ║
╚═══════════════┼────────────────────────────┼────────────────────────────┼────────────══╝
                │                            │                            │
                └────────────────────────────┼────────────────────────────┘
                                             ▼
╔════════════════════════════════════════════════════════════════════════════════════════╗
║ Layer 1 : 순수 도메인 정책 & 5대 헥사고날 포트 계층 (0 OS I/O, 외부 크레이트 0개)      ║
║  ┌───────────────────────────────────────────────────────────────────────────────────┐ ║
║  │ saebyeok-core (#![forbid(unsafe_code)])                                           │ ║
║  │  • Ports: InferenceBackendPort, VramArbiterPort, PreBodySecurityPort,             │ ║
║  │           SensoryRingPort, AgentConnectorPort                                     │ ║
║  │  • Pure Domain: 5-Tier VRAM FSM, Q24.40, PSI/Lyapunov, GBNF 검증, json_mini       │ ║
║  └─────────────────────────────────────────┬─────────────────────────────────────────┘ ║
╚════════════════════════════════════════════┼═══════════════════════════════════════════╝
                                             ▼
╔════════════════════════════════════════════════════════════════════════════════════════╗
║ Layer 0 : 불변 와이어 · 메모리 레이아웃 · 순수 암호학 계약 (0 OS I/O, 의존성 0개)      ║
║  ┌───────────────────────────────────────────────────────────────────────────────────┐ ║
║  │ saebyeok-contract (#![forbid(unsafe_code)])                                       │ ║
║  │  • Formats: DHHOT002, DHSLAB02, DHPLE001, DHVIS001, DHSLEEP1                      │ ║
║  │  • IPC ABI: #[repr(C, align(64))] IpcSlotHeader (epoch_u48), 4MiB 프레임 규격     │ ║
║  │  • Crypto & Profiles: CRC32C, SHA-256, HMAC-SHA256, ct_eq, HardwareProfile        │ ║
║  └───────────────────────────────────────────────────────────────────────────────────┘ ║
╚════════════════════════════════════════════════════════════════════════════════════════╝
```

### 2.2 계층별 상세 책임 · 허용 의존성 · `unsafe` 정책 매트릭스

| 계층 | 단위명 (`경로`) | 라이선스 | 허용 내부 의존성 (`ALLOWED_CRATE_DEPS`) | 외부 크레이트 | OS I/O · FFI | `unsafe` 정책 | CPU 코어 배치 (`i7-13700K`) |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **L0** | `saebyeok-contract` (`crates/saebyeok-contract`) | `PolyForm-NC-1.0.0` | 없음 (`∅`) | `0`개 | **금지** (`0`) | `#![forbid(unsafe_code)]` | N/A (순수 라이브러리) |
| **L1** | `saebyeok-core` (`crates/saebyeok-core`) | `PolyForm-NC-1.0.0` | `saebyeok-contract` | `0`개 | **금지** (`0`) | `#![forbid(unsafe_code)]` | N/A (순수 라이브러리) |
| **L2** | `daehan-slab` (`crates/daehan-slab`) | `PolyForm-NC-1.0.0` | `saebyeok-contract`, `saebyeok-core` | `0`개 | `mmap`, `O_DIRECT`, SIMD | `#![deny(unsafe_code)]` (4개 파일 격리) | 물리 P코어 `0,2,4,6,8,10,12,14` |
| **L2** | `daehan-cortex-gpu` (`crates/daehan-cortex-gpu`) | `PolyForm-NC-1.0.0` | `saebyeok-contract`, `saebyeok-core` | `0`개 | 런타임 `dlopen` (`libcuda`/`libnvml`) | `#![deny(unsafe_code)]` (1개 파일 격리) | P코어 디스패치 + GPU `sm_89` |
| **L2** | `saebyeok-gate` (`crates/saebyeok-gate`) | `PolyForm-NC-1.0.0` | `saebyeok-contract`, `saebyeok-core` | `0`개 | `Landlock`, WAL 파일, (`desktop-motor` 시 `evdev`) | `#![forbid(unsafe_code)]` | 호출 프로세스 상속 |
| **L3** | `saebyeokd` (`crates/saebyeokd`) | `PolyForm-NC-1.0.0` | `saebyeok-contract`, `saebyeok-core`, `daehan-slab`, `daehan-cortex-gpu`, `saebyeok-gate` | `0`개 | `MAP_SHARED` 링, UDS, 루프백 소켓 | `#![forbid(unsafe_code)]` | 물리 P코어 `0,2,4,6,8,10,12,14` |
| **L3** | `saebyeok-gateway` (`crates/saebyeok-gateway`) | `PolyForm-NC-1.0.0` | `saebyeok-contract`, `saebyeok-core`, `saebyeok-gate` | `0`개 | TCP `127.0.0.1:18080`, UDS/IPC 클라이언트 | `#![forbid(unsafe_code)]` | E코어 `16..23` 격리 |
| **L3** | `saebyeokctl` (`crates/saebyeokctl`) | `PolyForm-NC-1.0.0` | `saebyeok-contract`, `saebyeok-core`, `daehan-slab`, `daehan-cortex-gpu`, `saebyeok-gate` | `0`개 | stdio, 설정 파일, UDS/HTTP 클라이언트 | `#![forbid(unsafe_code)]` | 단발 CLI / E코어 권고 |
| **Dev** | `xtask` (`crates/xtask`) | `PolyForm-NC-1.0.0` | 없음 (`∅`, 어떤 런타임 크레이트도 역의존 금지) | `0`개 | 로컬 소스 트리 읽기, `git`/`cargo` 호출 | `#![forbid(unsafe_code)]` | CI / 빌드 호스트 |
| **L4** | `saebyeok-edge` (`adapters/saebyeok-edge`) | **`Apache-2.0`** | **코어 링크 0건** (독립 빌드/런타임) | 독립 관리 | HTTPS `:8444`, TensorRT FP16 | 코어 비결합 | E코어 + GPU 최고 우선 스트림(`-1`) |
| **L4** | `saebyeok-ai-gate` (`adapters/saebyeok-ai-gate`) | **`Apache-2.0`** | **코어 링크 0건**, **`libcuda` 로드 0건** | 독립 관리 | 10Hz 하트비트, `chronyc` 검증 | 코어 비결합 | 전용 코어 `0,2` (`Nice=-10`) |
| **L4** | `saebyeok-ros2-reader` (`adapters/saebyeok-ros2-reader`) | **`Apache-2.0`** | **코어 링크 0건** (독립 Python/Rust) | `rclpy` (Jazzy) | `ROS_DOMAIN_ID=96` 구독, `O_WRONLY` 감각 링 | 코어 비결합 | E코어 `16..23` 격리 |

> **핵심 아키텍처 이점 (`saebyeok-gateway`의 GPU/Slab 비링크 분리)**:
> `saebyeok-gateway`는 `daehan-slab`, `daehan-cortex-gpu`, `saebyeokd`를 의존성에서 완전히 배제한다. 결과적으로 외부 네트워크(`tailscale serve` 역프록시)와 맞닿는 게이트웨이 프로세스 주소 공간에는 CUDA 드라이버(`libcuda.so.1`)도, `2 MiB` 모델 가중치 슬랩도 존재하지 않는다. 보안 패치로 `saebyeok-gateway`를 무중단 재기동해도 `saebyeokd`에 상주 중인 수십 GB 모델 가중치와 KV 캐시는 단 1바이트도 언로드되지 않는다.

### 2.3 표준 디렉토리 레이아웃 & 루트 `Cargo.toml` 정본

동결 코어(`daehan-slab`, `daehan-cortex-gpu`) 내부의 기존 `use daehan_contract::*;` 및 `use daehan_core::*;` 코드를 수정하지 않고 그대로 컴파일하기 위해, 동결 코어의 `Cargo.toml`에서는 Cargo 표준 패키지 리네임(`daehan-contract = { package = "saebyeok-contract", path = "../saebyeok-contract" }`)을 사용한다.

```text
/home/young/orca/projects/saebyeok/
├── Cargo.toml                      # PolyForm-Noncommercial-1.0.0 워크스페이스 (9 members, adapters 제외)
├── LICENSE                         # PolyForm-Noncommercial-1.0.0 원문 보존
├── .cargo/
│   └── config.toml                 # alias: xtask = "run --package xtask --"
├── crates/
│   ├── saebyeok-contract/          # [Layer 0] 와이어·포맷·IPC 헤더·암호학 원시함수 (0 I/O)
│   ├── saebyeok-core/              # [Layer 1] 5대 포트 트레이트·VRAM 중재·보안 정책 (0 I/O)
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── ports/
│   │       │   ├── mod.rs
│   │       │   ├── inference.rs    # InferenceBackendPort
│   │       │   ├── vram_arbiter.rs # VramArbiterPort
│   │       │   ├── security_gate.rs# PreBodySecurityPort (VerifiedBodyPermit Typestate)
│   │       │   ├── sensory_ring.rs # SensoryRingPort (발행 메서드 0개, TaintedEnvelope)
│   │       │   └── agent_conn.rs   # AgentConnectorPort (CLI/MCP/ACP/Connect)
│   │       └── ...                 # 기존 math, cfg_validator, json_mini, safetensors, tokenizer
│   ├── daehan-slab/                # [Layer 2] 동결 슬랩·AVX2/AVX-512 LUT + FP8 스트리밍 임포터
│   ├── daehan-cortex-gpu/          # [Layer 2] 동결 PTX·dlopen CUDA + 64MiB VMM 청크 실행기
│   ├── saebyeok-gate/              # [Layer 2] HMAC·Landlock·WAL·감사로그 + [feature: desktop-motor]
│   ├── saebyeokd/                  # [Layer 3] 통합 추론·VRAM 회수·4MiB IPC 상주 데몬
│   ├── saebyeok-gateway/           # [Layer 3] 127.0.0.1:18080 Pre-Body 게이트웨이 & 내장 /ui
│   ├── saebyeokctl/                # [Layer 3] 운영·임포트·e3-verify·agent·mcp·acp·connect CLI
│   └── xtask/                      # [Dev Gate] 순수 Rust 계층·보안·라이선스 결정론적 감사기
├── adapters/                       # [Layer 4] 루트 Cargo.toml exclude 대상 (전원 Apache-2.0)
│   ├── LICENSE-APACHE              # Apache License 2.0 전문
│   ├── saebyeok-edge/              # :8444/v1/infer L3 비전 어댑터 (edge_protocol.py 정본)
│   ├── saebyeok-ai-gate/           # 10 Hz /nova_real/ai_gate/heartbeat 순수 CPU 데몬
│   └── saebyeok-ros2-reader/       # ROS_DOMAIN_ID=96 읽기 전용 9토픽 구독기 (ReadOnlyNode)
├── scripts/
│   └── t0_boundary_check.py        # Python AST(ROS 2 create_publisher 차단) + xtask 교차 게이트
├── experiments/                    # E1/E2/E3 사전등록 실증 결과 (과거 DAEHAN 데이터 비움)
├── probes/                         # 비파괴 ext4 O_DIRECT 및 마이크로벤치 프로브
└── docs/                           # PLAN, specs/01..07, 결정_기록, 함정_기록
```

루트 `Cargo.toml` 정본은 다음과 같다:

```toml
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)

[workspace]
resolver = "2"
members = [
    "crates/saebyeok-contract",
    "crates/saebyeok-core",
    "crates/daehan-slab",
    "crates/daehan-cortex-gpu",
    "crates/saebyeok-gate",
    "crates/saebyeokd",
    "crates/saebyeok-gateway",
    "crates/saebyeokctl",
    "crates/xtask",
]
# Layer 4 Apache-2.0 어댑터는 PolyForm 워크스페이스 및 Cargo.lock에서 완전 분리한다.
exclude = [
    "adapters/saebyeok-edge",
    "adapters/saebyeok-ai-gate",
    "adapters/saebyeok-ros2-reader",
]

[workspace.package]
version = "0.4.0"
edition = "2021"
license-file = "LICENSE"

[workspace.lints.rust]
unsafe_code = "forbid"
```

> **주의 (`daehan-slab` 및 `daehan-cortex-gpu`의 `Cargo.toml`)**: 격리된 5개 파일에 한해 `unsafe`를 허용해야 하는 두 동결 크레이트만 `[lints]`에서 워크스페이스 `forbid`를 상속하지 않고 크레이트 루트 `src/lib.rs` 상단에 `#![deny(unsafe_code)]`를 명시하며, `G04` 게이트가 허용 파일 5개 외 모든 `#[allow(unsafe_code)]` 및 `unsafe` 토큰을 차단한다.

### 2.4 원본 `DAEHAN` 구조 부채 해체 대조표

| 원본 `DAEHAN` 구조 부채 | 위험 및 문제점 | `새벽(SAEBYEOK)` 5계층 해체 결과 |
| :--- | :--- | :--- |
| `daehanctl` → `daehand` 직접 의존 | CLI 빌드에 상주 데몬 전체가 링크되고 Layer 3 수평 결합 발생 | `saebyeokctl`에서 `saebyeokd` 의존 완전 제거 (IPC/HTTP 와이어로만 통신) |
| `daehanctl/src/openai_server.rs` (1,535줄) | 무인증 `/v1/shutdown`, 임의 경로 모델 로드, 인증 전 `8 MiB` 선읽기 | 전용 크레이트 `saebyeok-gateway`로 분리 + Layer 1 `PreBodySecurityPort` 강제 |
| `theme/`(Najeon) · `branding/` 내장 | 헤드리스 로컬 추론 성능과 무관한 자산 결합 | M0에서 디렉토리 완전 제거 |
| `VirtWayland` · `evdev` 상시 컴파일 | 서버/헤드리스 구동 시 불필요한 데스크톱 모터 코드 포함 | `saebyeok-gate`의 `desktop-motor` Cargo feature(기본 `off`)로 격리 |
| `127.0.0.1:8080` 하드코딩 | 호스트 `omx-digital-twin.service`(`:8080`)와 즉시 충돌 | `saebyeok-contract` 정본 상수 `127.0.0.1:18080` + 예약 포트 바인딩 차단 |

---

## 3. 5대 핵심 포트 트레이트 & 에러 타입 명세 (`saebyeok-core`)

### 3.0 공통 설계 불변식
1. **외부 크레이트 `0`개**: `serde`, `thiserror`, `anyhow`, `tokio`, `async-trait`, `bytes`, `http` 등 어떠한 외부 크레이트 타입도 시그니처에 등장하지 않는다. 오직 `core::*`, `std::string::String`, `std::vec::Vec`, `std::error::Error` 및 `saebyeok_contract::*`만 사용한다.
2. **`0` OS I/O 및 결정론적 시간 주입**: Layer 1의 모든 포트 메서드는 내부에서 시스템 시계(`Instant::now`, `SystemTime::now`)나 파일시스템(`/proc`), 소켓을 직접 호출하지 않고, 호출자(Layer 2/3)로부터 단조 증가 시각(`now_mono_ms: u64`)이나 생존 확인 클로저를 인자로 주입받는다. 덕분에 단위 시험에서 시간 경과·만료·레이트리밋을 `100%` 결정론적으로 재현할 수 있다.
3. **`Send + Sync` 스레드 안전성**: 모든 포트 트레이트는 `Send + Sync`를 요구하여 P코어/E코어 워커 간 안전한 공유 참조(`&dyn Port`) 전달을 보장한다.

---

### 3.1 `InferenceBackendPort` (`crates/saebyeok-core/src/ports/inference.rs`)

기존 `DAEHAN`의 `InferenceBackendPort`를 상위 호환하면서 **GBNF JSON Schema 제약**, **`ReasoningEffort`**, **SHA-256 핀 모델 적재**, **`<= 50 ms` 취소 토큰(`CancelSignal`)**, **`Token Pulse` 정밀 사용량**, **비-자동 클라우드 폴백**을 강제한다.

```rust
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
#![forbid(unsafe_code)]

use core::fmt;
use core::sync::atomic::{AtomicBool, Ordering};
use saebyeok_contract::ModelArchSpec;

/// 추론 실행 백엔드 종류. 클라우드 원격 호스트는 설계상 열거형 자체에 존재하지 않는다.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendKind {
    /// DHHOT002 + DHSLAB02 + 64MiB 탄력 VRAM 네이티브 이기종 커널.
    NativeSaebyeok = 1,
    /// 로컬 루프백(127.0.0.1 / ::1 / UDS) 전용 llama-server 또는 Ollama 폴백 엔진.
    LocalLoopbackEngine = 2,
}

/// OpenCode 2 / OpenAI `reasoning_effort` 및 Anthropic thinking budget 정규화 수준.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ReasoningEffort {
    None = 0,
    Low = 1,
    #[default]
    Medium = 2,
    High = 3,
}

/// 구조화 출력(Constrained Decoding) 문법 제약 명세.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ResponseFormatSpec {
    #[default]
    Text,
    JsonObject,
    /// GBNF 상태기계로 강제되는 JSON Schema (`validate()`에서 오브젝트 루트 문법 검증 필수).
    JsonSchema {
        schema_name: String,
        schema_json: String,
        strict: bool,
    },
}

/// `models.toml` 화이트리스트에서 검증된 SHA-256 핀 고정 모델 적재 명세.
/// 임의 파일시스템 경로 문자열을 직접 받지 않고 검증된 매니페스트 레코드만 허용한다.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinnedModelSpec {
    /// 정규화된 로컬 모델 식별자 (예: `"saebyeok/qwen4-35b-a3b-fp8"`).
    pub model_id: String,
    /// 가중치 매니페스트의 예상 SHA-256 다이제스트 (32바이트).
    pub expected_sha256: [u8; 32],
    /// 최대 허용 VRAM 청크 수 (`64 MiB` 단위).
    pub max_vram_chunks: u16,
    /// 최대 컨텍스트 길이.
    pub max_context_tokens: u32,
}

/// 클라이언트 TCP 단절 시 `<= 50 ms` 이내 GPU 디코드 루프를 즉시 중단시키기 위한 0-I/O 취소 신호.
#[derive(Debug, Default)]
pub struct CancelSignal {
    cancelled: AtomicBool,
}

impl CancelSignal {
    #[must_use]
    pub const fn new() -> Self {
        Self { cancelled: AtomicBool::new(false) }
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

/// 백엔드 정적 기능 플래그.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BackendCapabilities {
    pub supports_streaming: bool,
    pub supports_tools: bool,
    pub supports_vision: bool,
    pub supports_json_schema_gbnf: bool,
    pub supports_reasoning_effort: bool,
    pub supports_embeddings: bool,
    pub supports_speculative: bool,
    pub supports_ple: bool,
    pub max_context_tokens: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelDescriptor {
    pub id: String,
    pub display_name: String,
    pub backend: BackendKind,
    pub arch_spec: Option<ModelArchSpec>,
    pub capabilities: BackendCapabilities,
    pub quantization_label: String,
    pub manifest_sha256: [u8; 32],
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendChatRole {
    System = 1,
    User = 2,
    Assistant = 3,
    Tool = 4,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendChatMessage {
    pub role: BackendChatRole,
    pub content: String,
    pub name: Option<String>,
    pub tool_call_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendToolDef {
    pub name: String,
    pub description: String,
    pub parameters_json: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendToolCall {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendFinishReason {
    Stop = 1,
    Length = 2,
    ToolCalls = 3,
    Cancelled = 4,
}

/// `Token Pulse` · OpenAI · Anthropic · Gemini 4종 정규화를 위한 정밀 토큰/시간 계측치.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TokenUsageBreakdown {
    pub prompt_tokens: u32,
    pub cached_prompt_tokens: u32,
    pub completion_tokens: u32,
    pub reasoning_tokens: u32,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub elapsed_ms: f64,
    pub tokens_per_sec: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BackendInferRequest {
    pub model_id: String,
    pub messages: Vec<BackendChatMessage>,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub stop_sequences: Vec<String>,
    pub tools: Vec<BackendToolDef>,
    pub response_format: ResponseFormatSpec,
    pub reasoning_effort: ReasoningEffort,
    pub seed: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamTokenChunk {
    pub token_id: Option<u32>,
    pub text_delta: String,
    pub is_reasoning_delta: bool,
    pub is_final: bool,
    pub finish_reason: Option<BackendFinishReason>,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BackendInferResponse {
    pub model_id: String,
    pub content: String,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<BackendToolCall>,
    pub finish_reason: BackendFinishReason,
    pub usage: TokenUsageBreakdown,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendEmbedRequest {
    pub model_id: String,
    pub inputs: Vec<String>,
    pub dimensions: Option<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BackendEmbedResponse {
    pub model_id: String,
    pub vectors: Vec<Vec<f32>>,
    pub prompt_tokens: u32,
}

/// 추론 포트 결정론적 에러 표면 (`fallback_performed`는 영구적으로 `false`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendError {
    InvalidRequest(String),
    ModelNotFound(String),
    ManifestHashMismatch {
        model_id: String,
        expected: [u8; 32],
        actual: [u8; 32],
    },
    NonLoopbackUpstreamForbidden(String),
    /// 외부 RL/Gazebo 등에 VRAM이 임대되어 모델이 축출된 상태 (클라우드 자동 우회 절대 금지).
    VramLeasedByExternal {
        holder: String,
        retry_after_ms: u64,
    },
    BackendUnavailable(String),
    RateLimited {
        retry_after_ms: u64,
    },
    GrammarConstraintViolation(String),
    CancelledByClient {
        abort_latency_ms: u64,
    },
    Timeout {
        elapsed_ms: u64,
    },
    InferenceFailed(String),
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRequest(m) => write!(f, "invalid inference request: {m}"),
            Self::ModelNotFound(id) => write!(f, "pinned model not found: {id}"),
            Self::ManifestHashMismatch { model_id, .. } => {
                write!(f, "SHA-256 pin mismatch for model '{model_id}'")
            }
            Self::NonLoopbackUpstreamForbidden(ep) => {
                write!(f, "non-loopback upstream endpoint permanently forbidden: {ep}")
            }
            Self::VramLeasedByExternal { holder, retry_after_ms } => write!(
                f,
                "vram_leased_by_training (holder='{holder}', retry_after_ms={retry_after_ms}, fallback_performed=false)"
            ),
            Self::BackendUnavailable(m) => write!(f, "backend unavailable: {m}"),
            Self::RateLimited { retry_after_ms } => {
                write!(f, "rate limited (retry_after_ms={retry_after_ms})")
            }
            Self::GrammarConstraintViolation(m) => write!(f, "GBNF schema violation: {m}"),
            Self::CancelledByClient { abort_latency_ms } => {
                write!(f, "cancelled by client disconnect in {abort_latency_ms} ms")
            }
            Self::Timeout { elapsed_ms } => write!(f, "inference timed out after {elapsed_ms} ms"),
            Self::InferenceFailed(m) => write!(f, "inference failed: {m}"),
        }
    }
}

impl std::error::Error for BackendError {}

/// Layer 1 핵심 추론 포트 트레이트.
pub trait InferenceBackendPort: Send + Sync {
    fn backend_kind(&self) -> BackendKind;
    fn capabilities(&self) -> BackendCapabilities;
    fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError>;
    fn health_check(&self) -> Result<(), BackendError>;

    /// `models.toml` 화이트리스트와 SHA-256이 검증된 모델만 적재한다.
    fn load_pinned_model(&self, spec: &PinnedModelSpec) -> Result<ModelDescriptor, BackendError>;

    /// 지정 모델을 언로드하고 반환된 VRAM 바이트 수를 돌려준다.
    fn unload_model(&self, model_id: &str) -> Result<u64, BackendError>;

    /// 단발 추론 실행 (`cancel.is_cancelled()` 감지 시 `<= 50 ms` 내 즉시 중단).
    fn infer(
        &self,
        req: &BackendInferRequest,
        cancel: &CancelSignal,
    ) -> Result<BackendInferResponse, BackendError>;

    /// 토큰 단위 스트리밍 추론. `on_chunk`가 `false`를 반환하거나 `cancel`이 켜지면 즉시 중단한다.
    fn infer_stream(
        &self,
        req: &BackendInferRequest,
        cancel: &CancelSignal,
        on_chunk: &mut dyn FnMut(&StreamTokenChunk) -> bool,
    ) -> Result<BackendInferResponse, BackendError>;

    /// 로컬 임베딩 생성 (`/v1/embeddings` 및 `saebyeok_embed_query`).
    fn embed(&self, req: &BackendEmbedRequest) -> Result<BackendEmbedResponse, BackendError>;
}
```

---

### 3.2 `VramArbiterPort` (`crates/saebyeok-core/src/ports/vram_arbiter.rs`)

`RTX 4070 SUPER`의 `12,288 MiB` 물리 VRAM을 `192 × 64 MiB` 논리 청크로 분할하고, **5-Tier 절대 우선순위**와 **NVML 실측 2단계 커밋**, **0-I/O 콜백 기반 Dead-PID Reaper**를 규정한다.

```rust
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
#![forbid(unsafe_code)]

use core::fmt;

/// 단일 VRAM 중재 청크 크기 (`64 MiB`). `12,288 MiB = 192` 청크.
pub const VRAM_CHUNK_BYTES: u64 = 64 * 1024 * 1024;

/// 5-Tier VRAM 보호 및 축출 우선순위 (숫자가 작을수록 절대 보호, 클수록 먼저 축출).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VramTier {
    /// Tier 0: Ubuntu OS / 디스플레이 / WebGL 안전 마진 (기본 1,280 MiB = 20 청크, 축출 불가).
    SystemReserve = 0,
    /// Tier 1: `saebyeok-edge` L3 비전 (`RF-DETR-Nano` TRT FP16, 768 MiB = 12 청크, 축출 불가).
    L3VisionPinned = 1,
    /// Tier 2: 외부 승인 임대 (`Auraji` RL 학습, `Gazebo`, `omx-mychew-pick` — TTL 및 PID 바인딩).
    ExternalLease = 2,
    /// Tier 3: `saebyeokd` LLM/VLM 핫 가중치 (축출 시 `DHSLAB02` 2MB HugePage RAM으로 웜 대기).
    LlmWeights = 3,
    /// Tier 4: LLM KV 캐시 및 `PrefixStateSnapshot` (1순위 즉시 축출 대상).
    LlmKvCache = 4,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VramLeaseRequest {
    pub holder_name: String,
    pub holder_pid: u32,
    /// `/proc/<pid>/stat` 필드 22(`starttime`) 틱 값 — PID 재사용 레이스 방어용.
    pub holder_start_ticks: u64,
    pub requested_mib: u32,
    pub ttl_ms: u64,
    pub caller_token_hash: [u8; 32],
}

/// Layer 1 중재기가 계산한 축출 계획. Layer 2(`daehan-cortex-gpu`)가 물리 언매핑을 수행한다.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VramEvictionPlan {
    pub lease_id: u64,
    pub target_chunks: u16,
    pub evict_kv_chunks: u16,
    pub evict_weight_chunks: u16,
    pub min_expected_nvml_free_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VramLeaseGrant {
    pub lease_id: u64,
    pub granted_chunks: u16,
    pub granted_bytes: u64,
    pub expires_at_mono_ms: u64,
    pub observed_nvml_free_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VramStatusSnapshot {
    pub total_chunks: u16,
    pub system_reserve_chunks: u16,
    pub l3_vision_pinned_chunks: u16,
    pub external_lease_chunks: u16,
    pub llm_weight_chunks: u16,
    pub llm_kv_chunks: u16,
    pub unmanaged_external_bytes: u64,
    pub free_allocatable_chunks: u16,
    pub l3_vision_active: bool,
    pub active_leases: u16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReapedLeaseRecord {
    pub lease_id: u64,
    pub holder_name: String,
    pub holder_pid: u32,
    pub reclaimed_chunks: u16,
    pub reason: ReapReason,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReapReason {
    TtlExpired = 1,
    HolderProcessDead = 2,
    AdminForceUnload = 3,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VramArbiterError {
    InvalidRequest(String),
    ProtectedTierImmutable(VramTier),
    /// `L3_VISION_ACTIVE` 상태에서 비전 안전 예산을 침범하는 대규모 임대 요청 시 `409 Conflict`.
    L3VisionActiveConflict {
        requested_mib: u32,
        max_allowed_while_l3_active_mib: u32,
    },
    InsufficientEvictableVram {
        requested_chunks: u16,
        available_plus_evictable_chunks: u16,
    },
    LeaseNotFound(u64),
    CallerTokenMismatch(u64),
    /// `cuMemUnmap` 후에도 NVML 실측 여유 메모리가 목표치에 도달하지 못한 경우 Fail-Closed.
    PhysicalFreeVerificationFailed {
        expected_free_bytes: u64,
        observed_free_bytes: u64,
    },
}

impl fmt::Display for VramArbiterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRequest(m) => write!(f, "invalid VRAM lease request: {m}"),
            Self::ProtectedTierImmutable(t) => write!(f, "VRAM tier {t:?} cannot be evicted"),
            Self::L3VisionActiveConflict { requested_mib, max_allowed_while_l3_active_mib } => {
                write!(
                    f,
                    "L3 vision active conflict: requested {requested_mib} MiB exceeds safe cap {max_allowed_while_l3_active_mib} MiB"
                )
            }
            Self::InsufficientEvictableVram { requested_chunks, available_plus_evictable_chunks } => {
                write!(
                    f,
                    "insufficient evictable VRAM: need {requested_chunks} chunks, max {available_plus_evictable_chunks}"
                )
            }
            Self::LeaseNotFound(id) => write!(f, "VRAM lease {id} not found"),
            Self::CallerTokenMismatch(id) => write!(f, "token mismatch for VRAM lease {id}"),
            Self::PhysicalFreeVerificationFailed { expected_free_bytes, observed_free_bytes } => {
                write!(
                    f,
                    "NVML free verification failed: expected >= {expected_free_bytes} B, observed {observed_free_bytes} B"
                )
            }
        }
    }
}

impl std::error::Error for VramArbiterError {}

/// Layer 1 GPU VRAM 중재 포트 트레이트.
pub trait VramArbiterPort: Send + Sync {
    /// NVML 실측 사용량을 주입받아 비관리 외부 점유량(`unmanaged_external_bytes`)을 역산한 스냅샷을 반환한다.
    fn snapshot(&self, observed_nvml_used_bytes: u64) -> VramStatusSnapshot;

    /// `saebyeok-edge` L3 비전 활성 상태를 갱신한다 (Tier 1 절대 보호 스위치).
    fn set_l3_vision_active(&self, active: bool);

    /// 1단계: 임대 가능 여부를 판정하고 Tier 4 -> Tier 3 순서의 결정론적 축출 계획을 산출한다.
    fn plan_lease(
        &self,
        req: &VramLeaseRequest,
        observed_nvml_free_bytes: u64,
        now_mono_ms: u64,
    ) -> Result<VramEvictionPlan, VramArbiterError>;

    /// 2단계: Layer 2 GPU 어댑터가 `cuMemUnmap` 완료 후 실측한 NVML 여유 바이트를 검증하고 임대를 확정한다.
    fn commit_lease(
        &self,
        plan: &VramEvictionPlan,
        req: &VramLeaseRequest,
        post_unmap_nvml_free_bytes: u64,
        now_mono_ms: u64,
    ) -> Result<VramLeaseGrant, VramArbiterError>;

    /// 임대 자진 반납 (`POST /v1/runtime/release`).
    fn release_lease(
        &self,
        lease_id: u64,
        caller_token_hash: &[u8; 32],
    ) -> Result<u16, VramArbiterError>;

    /// 2초 주기 워치독: TTL 만료 또는 죽은 프로세스(`is_pid_alive(pid, start_ticks) == false`) 임대를 즉시 회수한다.
    fn reap_dead_and_expired(
        &self,
        now_mono_ms: u64,
        is_pid_alive: &dyn Fn(u32, u64) -> bool,
    ) -> Vec<ReapedLeaseRecord>;
}
```

---

### 3.3 `PreBodySecurityPort` (`crates/saebyeok-core/src/ports/security_gate.rs`)

`DAEHAN` `openai_server.rs`의 4대 보안 결함(무인증 `/v1/shutdown`, 임의 경로 `/v1/models/load`, `Host`/`Origin` 미검증, 인증 전 `8 MiB` 본문 선읽기)을 구조적으로 재발 불가능하게 만드는 **Typestate 기반 Pre-Body 5단 보안 포트**다.

```rust
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
#![forbid(unsafe_code)]

use core::fmt;

/// 기기별 Bearer 토큰 RBAC 권한 범위.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TokenScope {
    /// `/ui` 상태 조회 및 `/v1/runtime/status` 읽기 전용.
    Viewer = 1,
    /// `/v1/chat/completions`, `/v1/messages`, `:generateContent`, `/v1/embeddings` 추론 실행.
    Infer = 2,
    /// `saebyeok mcp` Streamable HTTP 도구 호출.
    Mcp = 3,
    /// `/v1/models/load` (핀 화이트리스트), `/v1/runtime/{lease,release,unload}`, 토큰 관리.
    Admin = 4,
}

/// 엔드포인트 등급별 `Content-Length` 하드 상한.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndpointBodyClass {
    /// 본문 없음 (`GET /healthz`, `GET /readyz`, `GET /v1/models`). 상한 `0 B`.
    NoBody = 0,
    /// 제어 명령 (`/v1/runtime/lease`, `/v1/models/load`). 상한 `16 KiB`.
    ControlSmall = 1,
    /// MCP JSON-RPC 프레임. 상한 `256 KiB`.
    McpJsonRpc = 2,
    /// 일반 텍스트 채팅/임베딩 요청. 상한 `2 MiB`.
    ChatText = 3,
    /// 비전/멀티모달 base64 포함 요청. 상한 `12 MiB`.
    VisionMultimodal = 4,
}

impl EndpointBodyClass {
    #[must_use]
    pub const fn max_body_bytes(self) -> usize {
        match self {
            Self::NoBody => 0,
            Self::ControlSmall => 16 * 1024,
            Self::McpJsonRpc => 256 * 1024,
            Self::ChatText => 2 * 1024 * 1024,
            Self::VisionMultimodal => 12 * 1024 * 1024,
        }
    }
}

/// 소켓에서 `\r\n\r\n` 헤더 끝(최대 8 KiB)까지만 읽은 Pre-Body 메타데이터.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpHeaderEnvelope<'a> {
    pub method: &'a str,
    pub raw_path_and_query: &'a str,
    pub peer_ip_loopback: bool,
    pub host_header: Option<&'a str>,
    pub origin_header: Option<&'a str>,
    pub transfer_encoding_present: bool,
    pub content_length: Option<usize>,
    pub authorization_header: Option<&'a str>,
    pub required_scope: TokenScope,
    pub body_class: EndpointBodyClass,
    pub rate_limit_bucket_key: &'a str,
}

/// Pre-Body 5단 게이트를 모두 통과했을 때만 발급되는 비공개 생성자 Typestate 증표.
/// Layer 3 게이트웨이의 `BoundedBodyReader::read_exact_body(&VerifiedBodyPermit, ...)`는
/// 이 타입의 참조를 필수 인자로 요구하므로, 게이트 통과 전 바디 읽기는 컴파일 타임에 불가능하다.
#[derive(Debug, PartialEq, Eq)]
pub struct VerifiedBodyPermit {
    token_key_id: String,
    granted_scope: TokenScope,
    approved_content_length: usize,
    _private_seal: (),
}

impl VerifiedBodyPermit {
    pub(crate) fn issue(
        token_key_id: String,
        granted_scope: TokenScope,
        approved_content_length: usize,
    ) -> Self {
        Self {
            token_key_id,
            granted_scope,
            approved_content_length,
            _private_seal: (),
        }
    }

    #[must_use]
    pub fn token_key_id(&self) -> &str {
        &self.token_key_id
    }

    #[must_use]
    pub const fn granted_scope(&self) -> TokenScope {
        self.granted_scope
    }

    #[must_use]
    pub const fn approved_content_length(&self) -> usize {
        self.approved_content_length
    }
}

/// 프롬프트 및 응답 원문 필드가 구조체 정의 자체에 존재하지 않는 감사 로그 레코드 (`audit.jsonl`, `0600`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditMetaRecord {
    pub timestamp_ms: u64,
    pub endpoint_path: String,
    pub token_key_id: Option<String>,
    pub http_status: u16,
    pub latency_us: u64,
    pub decision_tag: &'static str,
}

/// 256바이트 슬라이딩 윈도우 기반 실시간 시크릿 마스킹 버퍼 (SSE / MCP 출력 경계용).
#[derive(Debug, Clone, Default)]
pub struct SecretScrubState {
    carry_tail: String,
}

/// Pre-Body 5단 보안 게이트 실패 사유 및 결정론적 HTTP 상태 코드.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SecurityGateError {
    /// `0.0.0.0` 바인딩 시도 또는 호스트 예약 포트(`8080`, `8443`, `7447`, `18765`) 충돌.
    ForbiddenBindAddress(String),
    /// 쿼리스트링에 `?key=` / `?token=` 노출 또는 영구 제거된 `/v1/shutdown` 호출 (`400` / `404`).
    MalformedOrRetiredEndpoint { http_status: u16, reason: &'static str },
    /// 1단: `Transfer-Encoding` 청크 전송 거부 또는 `Content-Length` 누락 (`411 Length Required`).
    TransferEncodingRejected,
    /// 2단: `Host` 헤더 화이트리스트 불일치 (`421 Misdirected Request`).
    HostNotAllowed,
    /// 3단: `Origin` 헤더 화이트리스트 불일치 (`403 Forbidden`).
    OriginNotAllowed,
    /// 4단-A: 연속 10회 인증 실패 쿨다운 (`429 Too Many Requests`, `Retry-After: 300`).
    AuthRateLimited { retry_after_secs: u32 },
    /// 4단-B: Bearer 토큰 누락, 형식 오류, 또는 상수시간 SHA-256 해시 불일치 (`401 Unauthorized`).
    Unauthorized,
    /// 4단-C: 유효한 토큰이나 요구 `TokenScope` 미달 (`403 Forbidden`).
    InsufficientScope { required: TokenScope, actual: TokenScope },
    /// 5단: 엔드포인트별 `Content-Length` 상한 초과 (`413 Payload Too Large`).
    PayloadTooLarge { content_length: usize, max_allowed: usize },
}

impl SecurityGateError {
    #[must_use]
    pub const fn http_status(&self) -> u16 {
        match self {
            Self::ForbiddenBindAddress(_) => 500,
            Self::MalformedOrRetiredEndpoint { http_status, .. } => *http_status,
            Self::TransferEncodingRejected => 411,
            Self::HostNotAllowed => 421,
            Self::OriginNotAllowed => 403,
            Self::AuthRateLimited { .. } => 429,
            Self::Unauthorized => 401,
            Self::InsufficientScope { .. } => 403,
            Self::PayloadTooLarge { .. } => 413,
        }
    }
}

impl fmt::Display for SecurityGateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "security gate blocked request (HTTP {}): {:?}", self.http_status(), self)
    }
}

impl std::error::Error for SecurityGateError {}

/// Layer 1 Pre-Body 보안 게이트 포트 트레이트.
pub trait PreBodySecurityPort: Send + Sync {
    /// 기동 시 루프백 전용 주소(`127.0.0.1` / `::1`) 및 비충돌 포트인지 검증한다 (`0.0.0.0` 즉시 거부).
    fn validate_bind_address(&self, bind_addr: &str) -> Result<(), SecurityGateError>;

    /// 본문 1바이트 읽기 전 5단 순서(`411 -> 421 -> 403 Origin -> 429/401/403 Bearer -> 413 Cap`)로
    /// 헤더를 검증하고, 성공 시에만 `VerifiedBodyPermit`을 발급한다.
    fn inspect_pre_body(
        &self,
        envelope: &HttpHeaderEnvelope<'_>,
        now_mono_ms: u64,
    ) -> Result<VerifiedBodyPermit, SecurityGateError>;

    /// 출력 스트림(MCP / SSE / 로그)에서 256B 경계에 걸친 토큰·비밀키 패턴을 `[REDACTED]`로 마스킹한다.
    fn scrub_stream_chunk(&self, state: &mut SecretScrubState, chunk: &str) -> String;

    /// 프롬프트 원문 없이 감사 로그 레코드를 생성한다.
    fn build_audit_meta(
        &self,
        path: &str,
        result: Result<&VerifiedBodyPermit, &SecurityGateError>,
        latency_us: u64,
        now_unix_ms: u64,
    ) -> AuditMetaRecord;
}
```

---

### 3.4 `SensoryRingPort` (`crates/saebyeok-core/src/ports/sensory_ring.rs`)

`saebyeok-ros2-reader`(`ROS_DOMAIN_ID=96`, `/nova_real/*` 9개 토픽 구독 전용)가 단방향으로 기록한 감각 데이터를 `saebyeokd`가 **`O_RDONLY`로만 읽도록 제한**하는 포트다. **트레이트에 쓰기/발행 메서드가 물리적으로 존재하지 않으며**, 반환값은 반드시 `TaintedEnvelope<T>`로 감싸져 프롬프트 인젝션 권한 상승을 차단한다.

```rust
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
#![forbid(unsafe_code)]

use core::fmt;

/// 허용된 `/nova_real/*` 9개 읽기 전용 구독 토픽 식별자 (`05_NOVA_ROS2_AND_E3_ORACLE.md` 정본).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AllowedRos2Topic {
    SafetyState = 1,          // /nova_real/safety/state
    LinkState = 2,            // /nova_real/link/state
    MissionState = 3,         // /nova_real/mission/state
    MissionEvents = 4,        // /nova_real/mission/events
    LocalizationHealth = 5,   // /nova_real/nova/localization/health
    SystemState = 6,          // /nova_real/nova/system_state
    Odom = 7,                 // /nova_real/odom
    PerceptionTracks = 8,     // /nova_real/perception/tracks
    ViewImageCompressed = 9,  // /nova_real/view/image/compressed
}

/// 외부 감각 입력 오염 표식 (`Admin` 명령이나 파일/셸 도구 직결 금지 강제 래퍼).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaintedEnvelope<T> {
    source_label: &'static str,
    seq: u64,
    capture_mono_ms: u64,
    payload: T,
}

impl<T> TaintedEnvelope<T> {
    #[must_use]
    pub const fn new(source_label: &'static str, seq: u64, capture_mono_ms: u64, payload: T) -> Self {
        Self { source_label, seq, capture_mono_ms, payload }
    }

    #[must_use]
    pub const fn seq(&self) -> u64 {
        self.seq
    }

    #[must_use]
    pub const fn capture_mono_ms(&self) -> u64 {
        self.capture_mono_ms
    }

    /// 오염된 원본 데이터를 소비할 때는 명시적으로 `expose_tainted()`를 호출해야 한다.
    #[must_use]
    pub const fn expose_tainted(&self) -> &T {
        &self.payload
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SensoryTopicSnapshot {
    pub topic: AllowedRos2Topic,
    pub payload_json_or_bytes: Vec<u8>,
    pub crc32c: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SensoryRingHealth {
    pub mapped_read_only: bool,
    pub last_seq: u64,
    pub dropped_corrupt_frames: u64,
    pub producer_alive: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SensoryRingError {
    RingUnavailable,
    /// 매핑 파일 디스크립터가 `O_RDONLY`가 아닐 경우 즉시 기동/읽기 거부.
    WritePermissionDetectedOnReadOnlyRing,
    Crc32cMismatch { expected: u32, actual: u32 },
    NonMonotonicSequence { last_seq: u64, observed_seq: u64 },
    /// 기본 TTL(`300 ms`)을 초과한 오래된 센서 프레임 거부.
    StaleFrame { age_ms: u64, max_ttl_ms: u64 },
    /// 금지된 제어/액추에이션 키 15종(`cmd_vel`, `twist`, `estop_release` 등)이 감지될 경우 차단.
    ForbiddenActuationKeyDetected(String),
}

impl fmt::Display for SensoryRingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "sensory ring error: {:?}", self)
    }
}

impl std::error::Error for SensoryRingError {}

/// 읽기 전용 감각 링 포트 (쓰기/발행 메서드 0개).
pub trait SensoryRingPort: Send + Sync {
    /// 링이 `O_RDONLY`로 매핑되었는지와 생산자 상태를 점검한다.
    fn health(&self, now_mono_ms: u64) -> Result<SensoryRingHealth, SensoryRingError>;

    /// 지정 토픽의 최신 프레임을 `CRC32C` 및 `max_ttl_ms`(기본 `300 ms`) 검증 후 오염 래퍼로 반환한다.
    fn read_latest_topic(
        &self,
        topic: AllowedRos2Topic,
        now_mono_ms: u64,
        max_ttl_ms: u64,
    ) -> Result<TaintedEnvelope<SensoryTopicSnapshot>, SensoryRingError>;
}
```

---

### 3.5 `AgentConnectorPort` (`crates/saebyeok-core/src/ports/agent_conn.rs`)

`saebyeokctl`의 4대 에이전트 접점(`saebyeok agent`, `saebyeok mcp`, `saebyeok acp`, `saebyeok connect`)의 프레임 상한·출력 캡·경계 태그·무평문 토큰 참조 규칙을 통합 검증하는 포트다.

```rust
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
#![forbid(unsafe_code)]

use core::fmt;

/// MCP JSON-RPC 입력 프레임 하드 상한 (`256 KiB` — `Beot`/`Auraji`/`SPEC-06` 공통 불변식).
pub const MCP_MAX_FRAME_BYTES: usize = 256 * 1024;
/// MCP 도구 단일 응답 본문 하드 캡 (`8,800 B` — `clew-sh` 컨텍스트 폭주 방지 상한).
pub const MCP_MAX_RESPONSE_BYTES: usize = 8_800;
/// Orca ACP 지원 프로토콜 버전 (`protocolVersion: 1`).
pub const ORCA_ACP_PROTOCOL_VERSION: u32 = 1;

/// `saebyeok connect` 자동 등록 대상 로컬 하네스 종류.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConnectTargetHarness {
    /// 1순위 정석 경로: `~/.config/opencode/opencode.json` (`OpenCode 2` 로컬 프로바이더).
    OpenCode2 = 1,
    PiCli = 2,
    ClaudeCode = 3,
    CodexCli = 4,
    OrcaAcpSlotOverride = 5,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentOutputFormat {
    PlainText = 1,
    Json = 2,
    StreamJson = 3,
}

/// `saebyeok agent -p ...` (`Beot`/`clew`/`Auraji` 서브프로세스 규격) 정규화 요청.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentCliInvocation {
    pub prompt: String,
    pub model_id: Option<String>,
    pub output_format: AgentOutputFormat,
    pub json_schema: Option<String>,
    pub strict_mcp_config: bool,
    pub read_only_sandbox: bool,
}

/// `saebyeok connect`가 생성하는 무평문 설정 패치 계획.
/// 평문 토큰 문자열 대신 반드시 `{file:~/.config/saebyeok/local_infer.token}` 참조식만 허용한다.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderConfigPatch {
    pub target: ConnectTargetHarness,
    pub target_config_rel_path: String,
    pub base_url: String,
    pub token_file_ref_expr: String,
    pub merged_json_preview: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConnectorError {
    McpFrameTooLarge { observed: usize, limit: usize },
    UnsupportedAcpProtocolVersion { requested: u32, supported: u32 },
    /// 설정 파일 병합 시 평문 토큰 리터럴 삽입이 감지되면 즉시 차단.
    PlaintextTokenInConfigForbidden,
    InvalidJsonRpcEnvelope(String),
    SandboxViolation(String),
    UpstreamGatewayError(String),
}

impl fmt::Display for ConnectorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "agent connector error: {:?}", self)
    }
}

impl std::error::Error for ConnectorError {}

/// Layer 1 에이전트 연동 포트 트레이트.
pub trait AgentConnectorPort: Send + Sync {
    /// MCP 수신 프레임 바이트 길이를 파싱 전에 검사하고 JSON-RPC 요청을 정규화한다.
    fn validate_mcp_frame(&self, raw_frame: &[u8]) -> Result<(), ConnectorError>;

    /// MCP 도구 출력을 `8,800 B`로 안전 절단(UTF-8 경계 보존)하고 시크릿 스크러빙 후
    /// `<data source="saebyeok-mcp" tainted="true">...</data>` 경계 태그로 감싼다.
    fn wrap_and_cap_mcp_output(&self, tool_name: &str, raw_output: &str) -> String;

    /// Orca ACP (`initialize`, `session/new`, `session/prompt`, `session/cancel`) JSON-RPC 2.0 메시지를 처리한다.
    fn handle_acp_rpc(&self, raw_rpc_line: &str) -> Result<String, ConnectorError>;

    /// 외부 에이전트 설정 JSON에 새벽 로컬 프로바이더를 무파괴 병합한다 (평문 토큰 삽입 영구 금지).
    fn plan_provider_connect(
        &self,
        target: ConnectTargetHarness,
        existing_config_content: Option<&str>,
        gateway_port: u16,
    ) -> Result<ProviderConfigPatch, ConnectorError>;
}
```

---

## 4. 라이선스 격리 아키텍처 (`PolyForm-Noncommercial-1.0.0` ↔ `Apache-2.0`)

### 4.1 라이선스 양립성 위협 모델

1. **`PolyForm-Noncommercial-1.0.0` (Layer 0~3 코어 워크스페이스)**:
   - `BlackBuddle/DAEHAN` 원본 라이선스로서 개인 연구·실험·학습·비영리 기관 사용은 자유로우나 상업적 목적 사용·재배포가 제한되며, 배포 시 라이선스 사본과 `Required Notice:` 고지문을 반드시 보존해야 한다.
2. **`Apache-2.0` (Layer 4 어댑터 3종 및 `Project NOVA` 로봇 본선 스택)**:
   - `NOVA` 로봇 본선(`edge_protocol.py`, `nova_ai_gate`, `ROS 2 Jazzy` 패키지군)은 `Apache-2.0` 클린룸 스택이다.
   - 만약 Layer 4 어댑터(`saebyeok-edge`, `saebyeok-ai-gate`, `saebyeok-ros2-reader`)가 `saebyeok-contract`나 `daehan-cortex-gpu`를 정적/동적 링크하거나 소스 파일을 공유하면, 어댑터 바이너리가 `PolyForm-Noncommercial-1.0.0` 파생 저작물(Derivative Work)로 간주되어 `NOVA` 스택 전체의 `Apache-2.0` 순수성을 오염시킬 위험이 발생한다.

### 4.2 컴파일 타임 · 링크 타임 · 런타임 · 패키징 타임 6중 격리 규칙

| 격리 차원 | 강제 규칙 (불변식) | 검증 수단 (오라클) |
| :--- | :--- | :--- |
| **1. 워크스페이스 격리** | 루트 `Cargo.toml`은 `exclude = ["adapters/*"]`를 선언한다. `adapters/*`는 루트 `Cargo.lock`을 공유하지 않으며 각각 독립 `Cargo.toml` 또는 `pyproject.toml`을 가진다. | `G03` 정적 매니페스트 검사 |
| **2. 소스 의존 0건** | `adapters/**` 내부에서 `saebyeok_contract`, `saebyeok_core`, `daehan_*`, `../crates/` 경로 참조, 심볼릭 링크, `include_str!("../crates/...")` 사용을 전면 금지한다. | `G03` 파일시스템 심볼릭 링크 & 임포트 스캔 |
| **3. 링크/FFI 0건** | 코어 크레이트는 `cdylib`/`staticlib` 타깃을 생성하지 않는다(순수 `rlib`/`bin`만 허용). `adapters/**`에서 `ctypes.CDLL`, `cffi`, `PyO3`, `dlopen`으로 코어 산출물을 로드하는 행위를 영구 금지한다. | `ldd`, `readelf -d`, `nm -D` 심볼 교차 `0`건 |
| **4. 역방향 ROS 무오염** | 반대로 `crates/**`(Layer 0~3) 내부에는 `rclpy`, `rclrs`, `rosidl`, `zenoh`, `cyclonedds` 관련 코드나 바인딩을 단 1줄도 넣지 않는다 (`saebyeokd` 본체-로봇 무관성). | `G03` 코어 역오염 스캔 |
| **5. 클린룸 와이어 경계** | 코어와 어댑터 간 데이터 교환은 본 공개 명세서(`SPEC-05`, `SPEC-07`)에 문서화된 **표준 와이어 포맷 3종**으로만 수행한다:<br>① HTTPS/HTTP JSON (`:8444/v1/infer`, `127.0.0.1:18080/v1/*`)<br>② 로컬 UDS JSON (`/run/saebyeok/control.sock`)<br>③ 고정 C-ABI 바이트 파일 (`/run/saebyeok/ros2_sensory.ring`: 어댑터 `O_WRONLY` ↔ 데몬 `O_RDONLY`) | 와이어 스키마 계약 시험 (`adapters/` 단독 기동 가능성 검증) |
| **6. 독립 추출 빌드** | `adapters/` 디렉토리만 `/tmp/clean_apache_verify`로 단독 복사(코어 `crates/` 완전 삭제 상태)한 뒤 빌드·단위 시험을 실행해도 `100%` 성공해야 한다. | CI 독립 추출 빌드 잡 (`cleanroom-adapter-check`) |

### 4.3 바이너리 링크 및 런타임 주소 공간 검증 명령

M3/M4 릴리스 게이트에서 아래 명령은 모두 종료 코드 `0`을 반환해야 한다:

```bash
# 1. Layer 4 바이너리/확장 모듈에 PolyForm 코어 심볼이 0건인지 확인
! grep -rnE 'saebyeok_(contract|core|gate)|daehan_' adapters/

# 2. adapters/ 단독 추출 클린룸 테스트 (crates/ 없이 100% 독립 동작 증명)
tmpdir="$(mktemp -d)"
cp -r adapters "$tmpdir/adapters"
python3 -m unittest discover -s "$tmpdir/adapters" -p "test_*.py"
rm -rf "$tmpdir"

# 3. 실행 중인 saebyeok-ai-gate 프로세스에 libcuda.so 매핑이 0건인지 확인 (런타임 불변식)
AI_GATE_PID="$(systemctl show --property MainPID --value saebyeok-ai-gate.service)"
if [ "$AI_GATE_PID" -gt 0 ]; then
  ! grep -iE 'libcuda|libnvidia-ml|tensorrt' "/proc/${AI_GATE_PID}/maps"
fi
```

---

## 5. `cargo xtask guard` & `scripts/t0_boundary_check.py` 자동 계층 감사 명세

### 5.1 이중 결정론적 감사 엔진 구조

`Beot`/`clew`의 Rust `xtask` 전통과 `DAEHAN`의 `< 5 s` `t0_boundary_check.py` 전통을 결합하여 **외부 패키지 설치가 전혀 필요 없는 이중 결정론적 감사 체계**를 운영한다:

1. **`cargo xtask guard` (`crates/xtask/src/main.rs`)**:
   - 순수 Rust 표준 라이브러리(`std::fs`, `std::process`, 자체 TOML/토큰 스캐너)만으로 작성된 정본 아키텍처 가드.
   - `cargo metadata --no-deps --format-version 1` 출력과 `Cargo.toml` 원문을 대조하여 **위상 정렬(Kahn's Algorithm) 순환 의존 탐지**, **5계층 역방향·수평 의존 차단**, **`unsafe` 파일 격리**, **0 OS/FFI 코어 검사**, **무셸 검사**, **비밀값/평문 토큰/식별자 검사**, **포트/바인딩 위생 검사**를 수행한다.
2. **`python3 scripts/t0_boundary_check.py`**:
   - Rust 컴파일러가 돌기 전(`pre-commit` 및 M0 초기 단계) `< 1 s` 내에 모든 `G01~G10` 규칙을 1차 차단하고, 특히 Python 표준 `ast` 모듈을 이용해 **`adapters/saebyeok-ros2-reader`의 `create_publisher` / `/cmd_vel*` 호출을 구문 트리(AST) 수준에서 100% 정밀 차단**한다.

### 5.2 10대 자동 차단 규칙 (`G01 ~ G10`) 정밀 명세표

| 규칙 ID | 검사 명칭 | 검사 대상 범위 | 결정론적 차단 조건 (1건이라도 위반 시 `EXIT 1`) |
| :---: | :--- | :--- | :--- |
| **`G01`** | **5계층 단방향 DAG & 외부 크레이트 0개** | 루트 `Cargo.toml`, `crates/*/Cargo.toml`, `cargo metadata` | • `ALLOWED_CRATE_DEPS`에 정의되지 않은 내부/외부 의존성 출현 (외부 크레이트 `> 0` 즉시 차단)<br>• 의존 그래프 내 순환(Cycle) 존재, 역방향(하위→상위) 의존, 또는 동일 계층 수평 의존(`daehan-slab ↔ daehan-cortex-gpu`, `saebyeokctl → saebyeokd`, `saebyeok-gateway → saebyeokd` 등)<br>• `-lcuda` 또는 `rustc-link-lib=cuda` 정적 링크 플래그 출현 |
| **`G02`** | **순수 코어 0 OS/FFI 격리** | `crates/saebyeok-contract/src/**/*.rs`, `crates/saebyeok-core/src/**/*.rs` | 주석·문자열 제거 후 다음 패턴 매칭 시 차단:<br>• `\bstd::(?:fs|net|process|env)\b`<br>• `\bstd::os::` / `\bstd::time::(?:Instant|SystemTime)\b`<br>• `\bextern\s+"C"` / `\blibc::` |
| **`G03`** | **라이선스 경계 & 역오염 차단** | `Cargo.toml`, `crates/**`, `adapters/**` | • 루트 `Cargo.toml`의 `exclude`에 `adapters/*` 누락 또는 `members`에 `adapters/*` 포함<br>• `crates/**/*.rs` 상단 5줄 내 `SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0` 또는 `Required Notice:` 누락<br>• `adapters/**/*.{rs,py}` 상단 5줄 내 `SPDX-License-Identifier: Apache-2.0` 누락<br>• `adapters/**` 내 `PolyForm`, `AGPL`, `saebyeok_contract`, `saebyeok_core`, `daehan_`, `../crates` 참조 출현, 또는 `crates/*/Cargo.toml`에 `cdylib`/`staticlib` 선언<br>• `crates/**` 내 `rclpy`, `rclrs`, `rosidl`, `ament` 참조 출현 |
| **`G04`** | **이중 `unsafe` 격리 (Dual Quarantine)** | `crates/**/*.rs` 전수 | • 금지 크레이트 7종(`saebyeok-contract`, `saebyeok-core`, `saebyeok-gate`, `saebyeokd`, `saebyeok-gateway`, `saebyeokctl`, `xtask`) 루트에 `#![forbid(unsafe_code)]` 누락<br>• 격리 크레이트 2종(`daehan-slab`, `daehan-cortex-gpu`) 루트에 `#![deny(unsafe_code)]` 누락<br>• 허용된 5개 파일(`ALLOWED_UNSAFE_FILES`) 외부에서 `unsafe` 블록/함수/트레이트/구현/FFI 또는 `allow(unsafe_code)` 출현<br>• 허용 5개 파일 내부라도 `unsafe` 블록 직전 3줄 이내 `// SAFETY:` 정당화 주석 누락 시 차단 |
| **`G05`** | **무셸(`sh -c`) 실행 차단** | `crates/**/*.rs`(비테스트), `adapters/**/*.{rs,py}` | • Rust: `Command::new` 인자에 `"sh"`, `"bash"`, `"zsh"`, `"dash"`, `"/bin/sh"`, `"/bin/bash"`, `"cmd"`, `"powershell"`, `"pwsh"` 사용 또는 `libc::system(`<br>• Python: `shell\s*=\s*True`, `os\.system\s*\(`, `os\.popen\s*\(`, `pty\.spawn`, `eval\s*\(`, `exec\s*\(` |
| **`G06`** | **평문 토큰 · 비밀값 · 레거시 누출 차단** | `git ls-files` 추적 및 비추적 전체 파일 (`.pdf` 제외) | • 새벽 기기 토큰 원문 리터럴: `\bsbt_[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{16,}\b`<br>• 외부 API 키/개인키: `\bsk-[A-Za-z0-9]{20,}\b`, `\bghp_[A-Za-z0-9]{30,}\b`, `\bAIza[0-9A-Za-z_-]{35}\b`, `\bAKIA[0-9A-Z]{16}\b`, `-----BEGIN (?:RSA \|EC \|OPENSSH \|PRIVATE )?KEY-----`<br>• 설정 생성 코드에서 `{file:` 참조식이 아닌 리터럴 `apiKey` 값 주입<br>• 전자우편 주소 패턴 및 퇴역 포맷(`DHSLAB01`)·금지 라이선스(`AGPL`) 문자열 |
| **`G07`** | **ROS 2 `create_publisher` & `/cmd_vel*` 차단** | `adapters/saebyeok-ros2-reader/**`, `crates/**` | • Python `ast.NodeVisitor` 검사: `ReadOnlyNode.create_publisher` 차단 트랩 메서드 정의 1곳을 제외한 모든 `create_publisher`, `publish`, `create_client`, `create_service`, `ActionClient` 속성 접근 및 `getattr` 동적 우회 호출 차단<br>• 문자열 리터럴에 `cmd_vel`, `ackermann_cmd`, `joy_vel`, `twist_mux` 출현 시 차단<br>• 구독 토픽 집합이 확정된 `/nova_real/*` 9개 화이트리스트의 부분집합이 아니면 차단 |
| **`G08`** | **10 Hz 하트비트 GPU/CUDA 무의존성** | `adapters/saebyeok-ai-gate/**` | 코드·매니페스트·유닛 파일 어디에서든 `torch`, `tensorrt`, `pycuda`, `cupy`, `onnxruntime`, `libcuda`, `libnvidia-ml`, `cuda` 임포트/링크 매칭 시 즉시 차단 |
| **`G09`** | **네트워크 · IPC · 보안 경로 위생** | `crates/**`, `adapters/**`, `systemd/**` | • 비테스트 코드에서 `"0.0.0.0"` 또는 `"[::]"` 바인딩 주소 출현<br>• `tailscale funnel` 문자열 출현 (`tailscale serve`만 허용)<br>• `"/dev/shm"` 공유 메모리 경로 출현 (`/run/saebyeok/` 전용)<br>• `"/v1/shutdown"` 라우트 핸들러 출현<br>• 호스트 점유 포트(`8080`, `8443`, `7447`, `18765`)를 기본 바인딩 상수로 지정 |
| **`G10`** | **피처 격리 & 문서 드리프트 차단** | `crates/saebyeok-gate/**`, `PLAN.md`, `docs/specs/07_*.md` | • `crates/saebyeok-gate/src/motor.rs` 외부에서 `VirtWayland`, `evdev`, `uinput`, `seat0` 심볼 출현 또는 `#[cfg(feature = "desktop-motor")]` 가드 누락<br>• `Cargo.toml`의 `members` 목록과 아키텍처 문서의 크레이트 목록 불일치 |

### 5.3 `ALLOWED_CRATE_DEPS` · `ALLOWED_UNSAFE_FILES` · ROS 2 AST 가드 정본 명세

`scripts/t0_boundary_check.py` (및 `crates/xtask/src/main.rs` 동일 테이블)에 탑재할 결정론적 규칙 정의는 다음과 같다:

```python
#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""SAEBYEOK T0 Structural Boundary, 5-Layer Unidirectional DAG, License Isolation,
Dual Unsafe Quarantine, Zero-Shell, Zero-Secret, and ROS 2 Read-Only AST Gate (G01..G10).
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

# [G01] Strict 5-Layer Unidirectional Crate DAG (Zero external crates, zero sibling coupling)
ALLOWED_CRATE_DEPS: dict[str, set[str]] = {
    # Layer 0: Pure Contract
    "saebyeok-contract": set(),
    # Layer 1: Pure Hexagonal Ports & Policies
    "saebyeok-core": {"saebyeok-contract"},
    # Layer 2: Frozen Compute Kernels & Security/Sandbox Adapters (no L2<->L2 horizontal edges)
    "daehan-slab": {"saebyeok-contract", "saebyeok-core"},
    "daehan-cortex-gpu": {"saebyeok-contract", "saebyeok-core"},
    "saebyeok-gate": {"saebyeok-contract", "saebyeok-core"},
    # Layer 3: Daemon, Gateway, Operator/Agent CLI (no L3<->L3 horizontal edges!)
    "saebyeokd": {
        "saebyeok-contract",
        "saebyeok-core",
        "daehan-slab",
        "daehan-cortex-gpu",
        "saebyeok-gate",
    },
    "saebyeok-gateway": {
        "saebyeok-contract",
        "saebyeok-core",
        "saebyeok-gate",
    },
    "saebyeokctl": {
        "saebyeok-contract",
        "saebyeok-core",
        "daehan-slab",
        "daehan-cortex-gpu",
        "saebyeok-gate",
    },
    # Dev Audit Runner (std-only, never depended upon by runtime crates)
    "xtask": set(),
}

# Cargo package rename aliases permitted ONLY inside frozen L2 crates
FROZEN_PACKAGE_ALIASES: dict[str, str] = {
    "daehan-contract": "saebyeok-contract",
    "daehan-core": "saebyeok-core",
}

# [G02] Pure Zero-I/O Core Crates
PURE_CORE_CRATES: tuple[str, ...] = ("saebyeok-contract", "saebyeok-core")

# [G04] Dual Unsafe Quarantine (7/9 crates #![forbid(unsafe_code)], exactly 5 files quarantined)
FORBIDDEN_UNSAFE_CRATES: tuple[str, ...] = (
    "saebyeok-contract",
    "saebyeok-core",
    "saebyeok-gate",
    "saebyeokd",
    "saebyeok-gateway",
    "saebyeokctl",
    "xtask",
)

ALLOWED_UNSAFE_FILES: frozenset[str] = frozenset({
    "crates/daehan-slab/src/aligned_arena.rs",
    "crates/daehan-slab/src/simd_avx2.rs",
    "crates/daehan-slab/src/simd_avx512.rs",
    "crates/daehan-slab/tests/zero_alloc_hotloop.rs",
    "crates/daehan-cortex-gpu/src/cuda_driver_ffi.rs",
})

# [G07] Frozen Read-Only ROS 2 Topic Whitelist & AST Publisher Ban
FROZEN_ALLOWED_ROS2_TOPICS: frozenset[str] = frozenset({
    "/nova_real/safety/state",
    "/nova_real/link/state",
    "/nova_real/mission/state",
    "/nova_real/mission/events",
    "/nova_real/nova/localization/health",
    "/nova_real/nova/system_state",
    "/nova_real/odom",
    "/nova_real/perception/tracks",
    "/nova_real/view/image/compressed",
})

BANNED_ROS2_AST_ATTRS: frozenset[str] = frozenset({
    "create_publisher",
    "publish",
    "create_client",
    "create_service",
    "ActionClient",
})

BANNED_ACTUATION_TOKENS: re.Pattern[str] = re.compile(
    r"(?:/|^)(?:cmd_vel\w*|ackermann_cmd\w*|joy_vel\w*|twist_mux\w*)",
    re.IGNORECASE,
)


class Ros2ReadOnlyAstAudit(ast.NodeVisitor):
    """Deterministically blocks any ROS 2 publisher, service/action client, dynamic getattr,
    or /cmd_vel* string literal inside adapters/saebyeok-ros2-reader/."""

    def __init__(self, rel_path: str) -> None:
        self.rel_path = rel_path
        self.errors: list[str] = []
        self._class_stack: list[str] = []
        self._func_stack: list[str] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._class_stack.append(node.name)
        self.generic_visit(node)
        self._class_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if node.name == "create_publisher":
            # Only ReadOnlyNode.create_publisher hard-trap override is allowed to exist
            if self._class_stack[-1:] != ["ReadOnlyNode"]:
                self.errors.append(
                    f"[G07] {self.rel_path}:{node.lineno}: illegal create_publisher definition outside ReadOnlyNode trap"
                )
        self._func_stack.append(node.name)
        self.generic_visit(node)
        self._func_stack.pop()

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in BANNED_ROS2_AST_ATTRS:
            self.errors.append(
                f"[G07] {self.rel_path}:{node.lineno}: banned ROS 2 actuation symbol '.{node.attr}' referenced"
            )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in {"getattr", "eval", "exec"}:
            self.errors.append(
                f"[G07] {self.rel_path}:{node.lineno}: dynamic reflection '{node.func.id}()' forbidden in ROS 2 reader"
            )
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str):
            if BANNED_ACTUATION_TOKENS.search(node.value):
                self.errors.append(
                    f"[G07] {self.rel_path}:{node.lineno}: forbidden actuation topic literal '{node.value}'"
                )
            elif node.value.startswith("/nova_real/") and node.value not in FROZEN_ALLOWED_ROS2_TOPICS:
                self.errors.append(
                    f"[G07] {self.rel_path}:{node.lineno}: unapproved /nova_real/ topic '{node.value}'"
                )
```

### 5.4 위상 정렬 순환 검증 및 CI 파이프라인 실행 순서

모든 PR 및 마일스톤 커밋 게이트(`ship` 점검 포함)는 외부 네트워크 차단 상태(`--offline`)에서 다음 6단계를 순서대로 통과해야 한다:

```bash
# Step 1: Python 정적 T0 + ROS 2 AST + 라이선스 + 시크릿 게이트 (< 1 s)
python3 scripts/t0_boundary_check.py

# Step 2: 순수 Rust xtask 5계층 DAG 위상 정렬 & cargo metadata 교차 검증 (< 2 s)
cargo xtask guard

# Step 3: 기본 헤드리스 빌드 & desktop-motor 피처 격리 양방향 타입/린트 검증
cargo check --workspace --release --offline
cargo check --workspace --release --features desktop-motor --offline

# Step 4: Layer 0~3 전체 단위·통합·골든 동치 시험
cargo test --workspace --release --offline

# Step 5: Layer 4 Apache-2.0 어댑터 클린룸 독립 추출 시험 (crates/ 미존재 환경)
cargo xtask verify-cleanroom-adapters

# Step 6: 실기 베어메탈 AVX2 비트 동치 및 PTX 로드 검증 (데스크톱 타깃)
./target/release/saebyeokctl e3-verify
```

---

## 6. 마일스톤별(M0~M4) 계층 아키텍처 완료 기준 (DoD)

| 마일스톤 | 본 명세(`SPEC-07`) 적용 범위 | 정량 완료 기준 (DoD 오라클) |
| :--- | :--- | :--- |
| **M0: 초기화 & 베이스라인** | 루트 `Cargo.toml` 5계층 골격 편성, `theme/`·`branding/` 제거, `desktop-motor` 피처 분리, `G01/G02/G04/G05/G06` 가동 | `t0_boundary_check.py` 및 `cargo xtask guard` 오류 `0`건, 외부 크레이트 `0`개, 기본/피처 양방향 릴리스 빌드 성공 |
| **M1: 하드웨어 최적화 & FP8** | `saebyeok-contract` 내 `saebyeok_13700k_4070s()` 프로파일 추가, `daehan-slab` P코어 핀닝 및 `FP8` 스트리밍 임포터(허용 `unsafe` 4개 파일 한도 준수) | `ALLOWED_UNSAFE_FILES` 추가 `0`건(기존 5개 유지), `saebyeok-core` `0` OS I/O 유지 |
| **M2: 게이트웨이 · UI · Orca** | `saebyeok-gateway` 독립 크레이트 분리(`saebyeokd` 비링크), `PreBodySecurityPort`(`VerifiedBodyPermit`), `VramArbiterPort`, `AgentConnectorPort` 구현 | `saebyeok-gateway` 바이너리에 `libcuda` 참조 `0`건, Pre-Body 5단 상태코드(`411/421/403/401/429/413`) 단위 시험 `100%` 통과, 평문 토큰 스캔 `0`건 |
| **M3: NOVA & ROS 2 어댑터** | `adapters/` 3종(`Apache-2.0`) 구축, `SensoryRingPort`(`O_RDONLY` + `TaintedEnvelope`), `G03/G07/G08/G09` 전면 활성화 | `adapters/` 단독 추출 시험 통과, `Ros2ReadOnlyAstAudit` 위반 `0`건, 런타임 `ros2 node info` `Publishers == 0`, `saebyeok-ai-gate` `/proc/<pid>/maps` 내 `libcuda` `0`건 |
| **M4: 연구 실증 & 공개 준비** | `G01~G10` 전 항목 엄격 모드 및 `cargo xtask guard --release-audit` 실행 | 비밀값·식별자·라이선스 오염 `0`건, 문서-매니페스트 드리프트 `0`건, 재현 스크립트 종료 코드 `0` |
