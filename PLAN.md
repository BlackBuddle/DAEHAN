# 대한-새벽 (DAEHAN-SAEBYEOK) 아키텍처 마스터 계획 (PLAN)

> **정식 명칭**: **`대한-새벽 (DAEHAN-SAEBYEOK)`** — API · 화면 기본 모델 ID `daehan-saebyeok` (`saebyeok-resident` · `daehan-resident` 호환), 크레이트 · CLI · 폴더 슬러그 `saebyeok`
> **기반 저장소**: `BlackBuddle/DAEHAN` (순수 Rust 7-Crate 포크 출처, 외부 크레이트 0개 코어 원칙)
> **목표**: 순수 성능(처리량·지연·VRAM 효율) 최우선의 **Linux 전용 로컬 AI 추론 + ROS 2/에이전트 통합 엔진**
> **대상 하드웨어 (1차 기준 실기)**: Ubuntu 24.04+ · `NVIDIA RTX 4070 SUPER 12GB` (드라이버 `595.112.07`) · `Intel Core i7-13700K` (P코어 `0..15` 5.3~5.4GHz / E코어 `16..23` 4.2GHz, `AVX2`) · `31GiB RAM` · `SK hynix P31 1TB NVMe` (`p4` `/` 100G 여유 + `p3` 469G 여유) · `rustc 1.101.0` · `ROS 2 Jazzy` · `tailscale 1.106.6`

---

## 1. 확정 설계 원칙 (불변식)

1. **Linux 전용 · 순수 성능 최우선 (안 A 경량화)**:
   - `DAEHAN`의 `DHHOT002` + `DHSLAB02`(2MB HugePage mmap) + `DHPLE001`(NVMe `O_DIRECT`) + `64MiB` 탄력 VRAM 아레나 + `4MiB` `MAP_SHARED` IPC 링 0-copy 구조를 그대로 유지한다.
   - `InferenceBackendPort`로 **Native 고속 커널(`Qwen4/3.6`)**과 **외부 `llama-server`/`Ollama` 폴백**을 모두 지원한다.
2. **깃허브 공개 호환성 & 다중 모델 보존**:
   - `AVX-512` · `AVX2` · `Scalar` 3종 커널 + `e3-verify` 자가 검증을 모두 유지한다.
   - 다중 모델 임포터(`Qwen`, `Llama`, `Gemma`, `Mistral`, `Mixtral`)를 유지하고, **`FP8 (F8_E4M3)` 입력 + 샤드 단위 스트리밍 임포트**를 추가한다.
   - `i7-13700K` 등 하이브리드 CPU에서는 **P코어 물리 코어(`0,2,4,6,8,10,12,14`)에 추론 워커 핀닝**, **E코어(`16..23`)에 하트비트·ROS 2·웹 대시보드 격리**를 적용한다.
3. **유지 · 제거 · 선택화 경계**:
   - **제거**: `theme/`(Najeon 스킨), `branding/`만 제거.
   - **선택화 (Cargo feature flag)**: `VirtWayland` · `evdev` (`< 10 ms` 사람 즉시 선점) · 오버레이는 `desktop-motor` feature flag(기본 off)로 유지.
   - **연구 실증 유지**: `experiments/`, `probes/`, `e3-verify`, `paper/` 틀은 유지하되 과거 `DAEHAN` 결과물은 비우고 `새벽` 실측 데이터(`E1/E2/E3`)로 채운다.
4. **비목표 (Non-goals)**:
   - Windows/macOS 네이티브 포팅, DirectML/Metal/ROCm 백엔드.
   - `0.0.0.0` 공개 바인딩, Tailscale Funnel, 클라우드 API 자동 우회 폴백.
   - 본체(`saebyeokd`) 내부에 `rclpy` 직접 결합 또는 `/cmd_vel*` 발행 (영구 금지).

---

## 2. 크레이트 & 프로세스 경계

### 2.1 동결 코어 (`BlackBuddle/DAEHAN` 기반 포크, `saebyeok-*` 일원화)
- `saebyeok-contract`: 와이어 스키마, `DHHOT002`/`DHSLAB02`/`DHPLE001`/`DHVIS001`/`DHSLEEP1`, `4MiB` IPC, `CRC32C`
- `saebyeok-core`: `InferenceBackendPort`, VRAM 회수 정책, `Q24.40`, `PSI`/Lyapunov, `TaintTag`
- `saebyeok-slab`: `DHSLAB02` mmap, `AVX-512`/`AVX2`/`Scalar` VQ-LUT(+ P코어 핀닝), `DHPLE001`, `checkpoint_stream`/`universal_import`(+ `FP8`/샤드 스트리밍)
- `saebyeok-cortex-gpu`: `libcuda.so.1` PTX, `64MiB` 탄력 청크 아레나(+ VRAM Lease/Evict), `PrefixStateSnapshot`
- `saebyeok-gate` (`saebyeok-gated`): `HMAC-SHA256`, `Landlock`, `TxJournal` WAL (`VirtWayland`/`evdev`는 `#[cfg(feature = "desktop-motor")]`)
- `saebyeokd`: 통합 추론·지각·수면·회수 데몬

### 2.2 새벽 전용 확장 계층
- **`saebyeok-gateway` (포트 `127.0.0.1:18080`, `omx-digital-twin:8080` 및 `nova_gateway:8443`과 완전 분리)**:
  - `DAEHAN` `openai_server.rs` 보안 결함 해소: `/v1/shutdown` 제거, `/v1/models/load` `models.toml` SHA-256 화이트리스트, **Pre-Body 5단 게이트**(`Transfer-Encoding` 411 → `Host` 421 → `Origin` 403 → Bearer 상수시간 해시 RBAC → `Content-Length` 캡)
  - OpenAI `/v1` (+ GBNF JSON Schema, `reasoning_effort`, `usage`/TPS), Anthropic `/v1/messages`, Gemini `:generateContent`
  - 원격 보안: `tailscale serve` HTTPS + 기기별 Bearer 토큰(SHA-256 해시 저장, 추론/관리 권한 분리) + 클라우드 자동 우회 영구 금지
  - GPU VRAM Lease/Evict API (`/v1/runtime/{status,lease,release,unload}`)
  - 내장 경량 웹 대시보드 (`/ui`: VRAM, `tok/s`, 모델 스왑, Lease/Evict, ROS 2/하트비트 상태)
- **`saebyeokctl` (CLI · MCP · 에이전트 연동)**:
  - `saebyeokctl agent` (`Beot`/`clew`/`Auraji` 서브프로세스 규격)
  - `saebyeokctl mcp` (stdio 1차 + Streamable HTTP 2차, 256KiB 상한, 8,800B 응답 캡)
  - `saebyeokctl connect` (`opencode2` 1순위 로컬 프로바이더 자동 등록 + `pi`/Claude/Codex/Antigravity)
  - 2단계: `saebyeokctl acp` (stdio JSON-RPC 2.0 `protocolVersion: 1`, `agentCmdOverrides` 직결) + `local.saebyeok-orca` 패널/StatusBar 플러그인
  - `saebyeokctl doctor` (노트북/데스크톱 10항목 1줄 진단)
- **독립 프로세스 어댑터 (`crates/` 코어 미링크 독립 `Apache-2.0` 프로세스, E코어 `16..23` 또는 전용 P코어 격리)**:
  1. **`saebyeok-edge` (`https://<host>:8444/v1/infer`)**: `edge_protocol.py` 스키마(`frame_seq`, `capture_stamp_s`, `class_id`, `footprint`, `bbox_px`)로 통일 + mTLS/Bearer 인증 + ONNX SHA-256 핀 고정 + TensorRT FP16(`RF-DETR-Nano`, `<= 80 ms` 왕복, `300 ms` TTL, Tier 0 VRAM `768 MiB` 절대 보호).
  2. **`saebyeok-ai-gate` (10 Hz `/nova_real/ai_gate/heartbeat`)**: `libcuda` 미로드 순수 CPU 데몬, `MemorySwapMax=0`, GPU 추론 지연과 100% 격리(300ms `gate_lock` / 450ms 영구 ESTOP 래치 방지, `chrony` `< 10 ms` `ExecStartPre` 강제).
  3. **`saebyeok-ros2-reader` (읽기 전용 ROS 2 어댑터)**: `ROS_DOMAIN_ID=96` + `rmw_cyclonedds_cpp` + `LOCALHOST`, `/nova_real/*` 9개 토픽 구독 전용, 4중 잠금(`T0` AST + `ReadOnlyNode` + `O_RDONLY` IPC + `ros2 node info` `Publishers==0`)으로 `/cmd_vel*` 발행 영구 금지.

---

## 3. 상세 스펙 문서 링크 (병렬 작성)
- 설계 입력 원본: [docs/design_input/00_README_SUMMARY.md](docs/design_input/00_README_SUMMARY.md)
- 웹 대시보드 & VRAM Lease: [docs/specs/01_WEB_UI_AND_VRAM_LEASE.md](docs/specs/01_WEB_UI_AND_VRAM_LEASE.md)
- Agent CLI · MCP · Orca/ACP: [docs/specs/02_AGENT_CLI_MCP_ACP.md](docs/specs/02_AGENT_CLI_MCP_ACP.md)
- 원격 보안 게이트웨이: [docs/specs/03_REMOTE_SECURITY_GATEWAY.md](docs/specs/03_REMOTE_SECURITY_GATEWAY.md)
- M0 실행 런북: [docs/specs/04_M0_EXECUTION_RUNBOOK.md](docs/specs/04_M0_EXECUTION_RUNBOOK.md)
- NOVA · ROS 2 · E3 오라클: [docs/specs/05_NOVA_ROS2_AND_E3_ORACLE.md](docs/specs/05_NOVA_ROS2_AND_E3_ORACLE.md)
- Orca ACP 실증 & 보안 감사: [docs/specs/06_ORCA_ACP_AND_SECURITY_AUDIT.md](docs/specs/06_ORCA_ACP_AND_SECURITY_AUDIT.md)
- 결정 기록: [docs/결정_기록.md](docs/결정_기록.md)
- 함정 기록: [docs/함정_기록.md](docs/함정_기록.md)

---

## 4. 마일스톤 & 숫자 기반 완료 기준 (DoD)

| 마일스톤 | 핵심 작업 | 완료 기준 (DoD) |
| :--- | :--- | :--- |
| **M0: 초기화 & 베이스라인 실측** | `DAEHAN` 포크/복제 → `theme/`·`branding/` 제거 → `desktop-motor` feature flag → `chrony` 설치 → `T0` + `cargo test --release` + `e3-verify` | `T0` 0 오류, `cargo test` 100% 통과, `i7-13700K` AVX2 `max_i32_diff_avx2 == 0`, 베이스라인 `tok/s` 실측 기록 |
| **M1: 하드웨어 최적화 & FP8 임포트** | P코어(`0,2,4,6,8,10,12,14`) 핀닝 + E코어(`16..23`) 격리, `FP8 (F8_E4M3)` 블록 역양자화 + 샤드 스트리밍 임포터 | AVX2 처리량 개선 실측, 100GB 이하 디스크에서 `Qwen4-35B-A3B-FP8` 변환 성공, 단위 시험 100% 통과 |
| **M2: 게이트웨이 · 웹 UI · Orca 직결** | `127.0.0.1:8081` 분리, Tailscale+Bearer 보안, `/ui` 대시보드, VRAM Lease/Evict, `saebyeok agent`/`mcp`/`connect` (`opencode2`/`pi`) | `omx-digital-twin:8080` 무충돌, 원격 인증 우회 0건, Orca UI에서 로컬 `새벽` 채팅 실행 확인, VRAM Evict `< 1s` |
| **M3: NOVA & ROS 2 독립 어댑터** | `saebyeok-heartbeat` 10Hz 분리, `POST /v1/infer` 스키마 통일 + 인증, `saebyeok-ros-ro` (`ROS_DOMAIN_ID=96`) | GPU 100% 부하 중 하트비트 지터 `< 50 ms`(0 ESTOP), `/v1/infer` 왕복 `<= 80 ms`, `/cmd_vel*` 발행자 0건 |
| **M4: 연구 실증 & 깃허브 공개 준비** | `experiments/` 사전등록 실증(`E1/E2/E3`) + SHA-256 계보 + 2단계 `saebyeok acp` 검토 | 비밀값 스캔 0건, 재현 스크립트 100% 통과 |
