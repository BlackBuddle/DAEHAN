# 04. `daehan-gate` · `daehanctl` 전수 줄단위 감사서

> 노력 수준: 높음 (`Gemini Helium (High)`) — 22개 소스 파일(총 `18,485`줄) 전수 보안·아키텍처·피처 분리·성능 계측 감사 및 Carbon 구현 워커용 패치 지시서 작성
> 감사 기준: 로컬 실파일 직접 열람(`crates/daehan-gate/src/*`, `crates/daehanctl/src/*`, `Cargo.toml`) · 참고 스펙(`docs/specs/02_AGENT_CLI_MCP_ACP.md`, `03_REMOTE_SECURITY_GATEWAY.md`, `06_ORCA_ACP_AND_SECURITY_AUDIT.md`, `05_NOVA_ROS2_AND_E3_ORACLE.md`, `07_LAYERED_ARCHITECTURE_AND_XTASK.md`) · 기준선(`docs/audits/00_BASELINE_E3_BEFORE.json`)
> 수정 범위: 본 감사서 단독 생성 (소스·타 문서 미수정)

---

## 0. 결론 · 근거 · 가정 · 한계

### 0.1 핵심 결론

1. **즉시 차단 필수(P0) 보안 결함 10건 확인**: `openai_server.rs`는 무인증 상태의 `POST /v1/shutdown`·임의 경로 `POST /v1/models/load`, `0-Byte Pre-Auth` 위반(인증·라우팅 전 최대 `8 MiB` 본문 선읽기), `Host`/`Origin`/`Transfer-Encoding` 미검증, 중복 `Content-Length` 덮어쓰기, Slowloris 스레드 고갈, 외부 클라우드 우회(`ExternalOpenAiBackend`)를 모두 안고 있다. `solace_bridge.rs`는 `daehan-gated` 미연결·오류 시 200 OK를 반환하는 Fail-Open 결함 2곳을 가진다. `mcp_server.rs`는 `4 MiB` 과대 프레임 상한(스펙 `256 KiB` 위반), `decode_chunked_body` 정수 오버플로 패닉 위험, 출력 경계 태그·시크릿 스크러버 부재를 가진다.
2. **`desktop-motor` feature flag 분기 경계 확정**: `daehan-gate`와 `daehanctl` 양쪽 `Cargo.toml`에 `[features] default = []` 및 `desktop-motor = [...]`를 신설해야 한다. `VirtWayland`/`evdev`/`GuiMotorSpec`/`Solace` 관련 코드의 정확한 줄 범위를 §2에 전수 매핑했다.
3. **포트 통일(`18080`) 드리프트 발견**: 현행 코드는 `8088`(`serve-openai`), `8080`(`mcp-serve`, `connect` — 호스트 `omx-digital-twin.service`와 충돌)으로 파편화되어 있다. 또한 참고 스펙 간에도 `01/02/03`은 `8081`, `05/07`과 본 지시서는 `18080`으로 갈려 있다. **후속 구현은 `127.0.0.1:18080` 단일 정본으로 통일**하고 `01/02/03` 문서는 후속 정합성 패치 대상으로 기록한다.
4. **Orca 직결 · 내장 `/ui` · E3 계측 삽입 지점 확정**: `agent_connect.rs`에 `opencode2` (`~/.config/opencode/opencode.json`) 및 `pi` (`~/.pi/agent/models.json`) 타깃을 추가하고 예시 시크릿 출력을 제거한다. `openai_server.rs` 라우터에 정적 내장 `/ui` 및 `/v1/runtime/*` 진입점을 연결한다. `e3_verify.rs`의 1T/MT/L2 벤치마크 3곳에 P코어(`0,2,4,6,8,10,12,14`) 핀닝과 `AVX-VNNI` 탐지·분기를 삽입한다.

### 0.2 근거 (직접 열람 파일 목록 — 22개, `18,485`줄)

- `crates/daehan-gate/Cargo.toml` (13줄) · `src/{lib(72), error(52), channel(350), confinement(309), crypto(327), taint(123), cfg(681), gate(540), journal(850), storage(576), redteam(608), motor(1162), ipc_server(2384), bin/daehan-gated(749)}.rs`
- `crates/daehanctl/Cargo.toml` (17줄) · `src/{agent_compat(776), agent_connect(574), e3_verify(1360), eval(638), main(2707), mcp_server(734), openai_server(1535), solace_bridge(1378)}.rs`
- `Cargo.toml` (20줄, `unsafe_code = "forbid"` 워크스페이스 린트 확인) · `docs/audits/00_BASELINE_E3_BEFORE.json` (90줄)
- `crates/daehan-slab/src/aligned_arena.rs:2719-2734` (`apply_worker_thread_affinity_and_nice`), `simd_avx512.rs:1-120` (`host_supports_avx512_vbmi_vnni`)

### 0.3 가정 (Assumptions)

1. 대상 호스트는 Ubuntu 24.04+ Linux(`i7-13700K` P코어 `0,2,4,6,8,10,12,14` / E코어 `16..23`, `RTX 4070 SUPER 12GB`)다.
2. 워크스페이스는 `#![forbid(unsafe_code)]` 및 코어 외부 크레이트 `0`개 계약을 유지한다.
3. 기본 빌드는 헤드리스(`default = []`, `desktop-motor` OFF)이며, `Solace`/`VirtWayland`/`evdev`는 `--features desktop-motor` 선택 빌드에서만 활성화한다.
4. `daehan-contract`의 정본 포트 상수를 `18080`으로 확정하는 것은 본 지시서(`포트 통일(18080)`)와 `SPEC-05`/`SPEC-07`의 최신 합의를 따른다.

### 0.4 한계 (Limitations)

1. 본 감사에서는 소스 파일 수정 및 `cargo test` 재실행을 수행하지 않았다(정적 줄단위 감사 전용).
2. `daehanctl/tests/*` 및 `daehan-gate/tests/*`는 grep으로 영향 범위만 확인했고 전수 줄단위 감사는 `src/*`에 한정했다.
3. `daehan-slab` 내부 `simd_avx2.rs` / `Vq165LutDispatcher` 구현부는 `AVX-VNNI` 커널 추가 시 별도 감사가 필요하다(현 `00_BASELINE_E3_BEFORE.json` 기준 `avx512_vbmi_vnni_supported: false`, `active_backend: "Avx2"`, `rust_8core_l3_expert_gops: 102.44`).
4. `docs/specs/01/02/03` 문서의 `8081` 표기는 본 감사서 수정 권한 밖이므로 Carbon 문서 정합 패치로 별도 분리한다.

---

## 1. 보안 · 안정성 결함 전수 감사표 (`파일:줄번호`)

### 1.1 `crates/daehanctl/src/openai_server.rs` (1,535줄)

| ID | 심각도 | 줄번호 | 결함 내용 | 수정 방향 |
| :--- | :---: | :--- | :--- | :--- |
| **SEC-OAI-01** | **P0** | `837-840` | **무인증 원격 종료**: `POST /v1/shutdown` 및 `POST /shutdown`이 인증 없이 `shutdown_flag.store(true)` 실행 | 라우트 영구 삭제(`404`). `systemctl stop`으로만 제어 |
| **SEC-OAI-02** | **P0** | `866-905` | **무인증 임의 경로 모델 로드**: `POST /v1/models/load`가 요청 본문의 `model_dir` 문자열을 검증 없이 `backend.hot_swap_model(&model_dir)`에 전달 (임의 디렉터리 탐색·리소스 고갈) | `Scope::Admin` Bearer 인가 필수 + `models.toml` SHA-256 핀 고정 `model_id` 화이트리스트 조회만 허용 (원시 경로 입력 금지) |
| **SEC-OAI-03** | **P0** | `785-808` | **`0-Byte Pre-Auth` 위반 (Pre-Body 선읽기)**: 라우트·인증·`Host`·`Origin`·큐 검사 **전에** 최대 `8 MiB` 본문을 `read_to_end(&mut body_bytes)`로 메모리에 선적재 | `read_http_request_head` 직후 7단계 Pre-Body 수문장(`TE 411` → `Host 421` → `Origin/Sec-Fetch-Site 403` → `Bearer/Scope 401/403` → `Content-Length 캡 413` → `큐/Lease 429 Retry-After`) 통과 후에만 본문 읽기 |
| **SEC-OAI-04** | **P0** | `824-1065` | **전 라우트 무인증 노출**: `/v1/models`, `/v1/models/unload`, `/v1/messages`, `/v1/responses`, `/v1/chat/completions`에 Bearer 토큰 검증 및 `Scope::Infer`/`Scope::Admin` 분리 부재 | `SHA-256` 해시 저장소 + `daehan_gate::crypto::ct_eq_32` 조기 종료 없는 전체 스캔 인증 도입. 실패 `10회/60s` 시 `429 Retry-After: 300`. `?key=`/`?token=` 쿼리스트링 전달 시 `400` 거부 |
| **SEC-OAI-05** | **P0** | `618-622`, `655-716` | **보안 헤더 폐기 & 요청 스머글링**: `ParsedHttpHead`가 `method`, `path`, `content_length`만 보존하고 쿼리 문자열(`?n=<nonce>`), `Host`, `Origin`, `Authorization`, `Transfer-Encoding`, `Content-Type`, `Sec-Fetch-Site`를 폐기. `699-705`는 중복 `Content-Length`를 조용히 덮어씀 | `ParsedHttpHead`에 필수 헤더·`raw_query` 보존(상한 `<= 32 KiB`, 헤더 `<= 64개`). `Transfer-Encoding` 존재 시 `411`, 중복 `Host`/`Content-Length` 시 `400` 거부 |
| **SEC-OAI-06** | **P0** | `48-50`, `65-67`, `429-447` | **외부 클라우드 우회 경로 잔존**: `DaemonBackendMode::ExternalOpenAi`, `openai_endpoint`, `openai_api_key_env`, `ExternalOpenAiBackend`가 컴파일·실행 가능 | 클라우드 백엔드 분기·플래그 삭제. 로컬 `AF_UNIX` 또는 `127.0.0.1` 닫힌 열거형만 허용 |
| **SEC-OAI-07** | **P0** | `1091`, `61` | **비-루프백 바인딩 및 포트 파편화**: `bind_addr` 기본값이 `127.0.0.1:8088`이고 `TcpListener::bind(&cfg.bind_addr)`가 `0.0.0.0`/LAN/`100.64.0.0/10`/포트 `8080`을 차단하지 않음. `accept` 후 피어 IP 재검증(`1122`) 누락 | 기본값을 `127.0.0.1:18080`으로 통일. `validate_loopback_bind_addr()`로 `Ipv4Addr::LOCALHOST` 리터럴 외 및 포트 `8080`/`< 1024` 기동 거부. `accept()` 직후 `peer.ip() != 127.0.0.1`이면 즉시 `drop` |
| **SEC-OAI-08** | **P1** | `639-646`, `759-760`, `1126-1135` | **Slowloris 스레드 고갈**: `CLIENT_READ_TIMEOUT_SECS = 15`는 `read()` 시스템콜 단위 리셋이므로 헤더 전체 마감 시간이 없다. `14초` 간격 `1 B` 전송 연결 `16개`만으로 `MAX_CONCURRENT_HTTP_WORKERS = 16` 전원 고갈 및 `/health` 마비 | 헤더 읽기 총 마감 `5 s`(`Instant` deadline), 본문 읽기 총 마감 `10 s` 강제. 연결 풀(`32`, 제어 라우트 `8`슬롯 예약)과 GPU 추론 큐(`active=1, queue_cap=4`, 초과 시 `429 Retry-After`) 분리 |
| **SEC-OAI-09** | **P1** | `152` | **원격 요청 Taint 미격상**: `IpcRingOpenAiBackend::build_large_prompt`가 `tainted: false`를 하드코딩함 (`SPEC-03 INV-GATE-7` 위반) | HTTP/원격 유입 요청은 항상 `tainted: true`로 설정해 `daehan-gated` 단조 오염 격자에서 보호 |
| **SEC-OAI-10** | **P1** | `824-836`, `963-1038` | **프로브 미분리 & SSE 취소 지연**: `/health` 단일 라우트뿐이며 `?n=<nonce>` HMAC 증명 및 `/readyz` 없음. SSE는 토큰 출력 시점에만 TCP 쓰기 오류를 확인하므로 긴 Prefill 중 keepalive(`15 s`) 미발송 및 피어 단절 `< 50 ms` 취소 불가 | `/healthz`(무인증 + `?n=<nonce>` `HMAC-SHA256`)와 `/readyz`(인증 필수 + 텔레메트리 스냅샷) 분리. `250 ms` 틱 비차단 `peek` 단절 감시 + `15 s` `: keepalive` + Prefill 취소 원자 플래그 연동 |
| **SEC-OAI-11** | **P2** | `808`, `555-558` | **비엄격 UTF-8 및 정수 캐스팅**: `808`은 `from_utf8_lossy`로 잘못된 UTF-8을 묵인하고 재할당함. `555-558`의 `max_tokens as u32`는 `u64` 상위 비트를 절단(`4294967297 -> 1`)하고 `temperature`/`top_p`의 `NaN`/`Inf` 검사가 없음 | `std::str::from_utf8` 실패 시 `400` 반환. `u32::try_from` + 상한 검증 및 `is_finite()` 검증 추가 |
| **SEC-OAI-12** | **P2** | `1108-1112`, `1168` | **프로덕션 `--sim` 및 종료 대기 불균형**: `prefer_sim`을 서버 모드에서 무제한 허용. 드레인 대기 `5 s`는 백엔드 `infer` 타임아웃 `180 s` 대비 짧아 강제 절단 가능 | 프로덕션에서 `--sim` 거부(시험용 플래그 분리). 드레인 시 취소 플래그 선전파 |

### 1.2 `crates/daehanctl/src/solace_bridge.rs` (1,378줄)

| ID | 심각도 | 줄번호 | 결함 내용 | 수정 방향 |
| :--- | :---: | :--- | :--- | :--- |
| **SEC-SOL-01** | **P0** | `483-501` | **`handle_approve` Fail-Open**: `// Best-effort spinal audit hook` 주석 아래 `gate_agent_sock`이 `None`이거나 미존재, `connect_agent` 실패, `submit_action` 실패(`let _ = ...`) 시에도 `200 OK` 승인 응답을 그대로 반환 | `#[cfg(feature = "desktop-motor")]` 격리 + Fail-Closed 전환. `daehan-gated` 미연결·타임아웃·오류 시 `fsm.approve()` 확정 전에 거부(`503 gate_fail_closed` / `403 gate_policy_rejected`) |
| **SEC-SOL-02** | **P0** | `537-555` | **`handle_rollback` Fail-Open**: `gate_agent_sock` 미연결 또는 `submit_action` 실패(`let _ = ...`)를 무시하고 `rolled_back: true` (`200 OK`) 반환 | Fail-Closed 전환. `ReleaseAll` IPC 실패 시 `503` 및 `gate_latched_fault` 안전 잠금 보고 |
| **SEC-SOL-03** | **P1** | `73-86` | **예측 가능한 Challenge Nonce**: `next_challenge_nonce`가 `/dev/urandom` 대신 `sha256(prefix || plan_sha || now_unix_ms || seq || pid)` 사용 | `/dev/urandom` `32 B` 중 `16 B` CSPRNG 읽기로 교체 (실패 시 Fail-Closed) |
| **SEC-SOL-04** | **P1** | `115-127` | **HMAC 키 파일 심볼릭 링크·소유자 미검증**: `read_hmac_key_file`이 `fs::metadata`로 심볼릭 링크를 따라가며 `nlink > 1` 및 소유자(`uid == geteuid()`)를 확인하지 않음 | `fs::symlink_metadata` + `daehan_gate::confinement::verify_file_security_info` + 소유자 일치 검증 적용 |
| **SEC-SOL-05** | **P1** | `169-176`, `205` | **무인증 & 하드코딩 가짜 텔레메트리**: `handle_solace_route`가 루프백 여부만 보고 토큰/`Host`/`Origin`을 미검사. `205`는 `vram_free_pct: 15.2 / 15.0` 고정값 반환 | `openai_server.rs` Pre-Body 게이트 하위로 편입. 고정 가짜 VRAM 수치 제거 후 실측 스냅샷 사용 |
| **SEC-SOL-06** | **P2** | `330`, `371`, `466-468` | **FSM 결과 폐기 및 선소비**: `330`·`371`에서 `let _ = fsm.submit_plan(...)` 무시. `466-468`은 `daehan-gated` 전달 성공 전에 1회용 승인 토큰을 먼저 소비함 | 반환값 확인 및 에러 전파. 2단계 검증 또는 실패 시 명시적 무효화·에러 기록 |

### 1.3 `crates/daehanctl/src/mcp_server.rs` (734줄)

| ID | 심각도 | 줄번호 | 결함 내용 | 수정 방향 |
| :--- | :---: | :--- | :--- | :--- |
| **SEC-MCP-01** | **P0** | `18`, `228`, `275`, `279` | **과대 프레임 상한 (`4 MiB`) & `poisoned` 래치 부재**: `MAX_MCP_MESSAGE_BYTES = 4 * 1024 * 1024`로 스펙 상한(`262,144 B`, `256 KiB`)의 16배 허용. `228`에서 개행 없는 초과 줄을 절단한 채 파서에 넘길 위험이 있으며, `279`는 `vec![0u8; len]` 선할당 | `MAX_MCP_FRAME_BYTES = 262_144`로 축소. `BoundedFrameReader` 도입해 `262,145 B` 도달 시 `serde`/JSON 파서 호출 `0회` 상태에서 `poisoned = true` 영구 래치 + `-32600` 응답 후 종료(`exit 74`) |
| **SEC-MCP-02** | **P0** | `171-180` | **정수 오버플로 패닉 위험 (`decode_chunked_body`)**: `pos + chunk_len + 2 > input.len()`에서 `chunk_len`이 `usize::MAX` 부근이면 덧셈 오버플로로 경계 검사를 우회해 `input[pos..pos + chunk_len]` 슬라이스 패닉 가능(릴리스에서는 래핑 후 패닉/오독) | `pos.checked_add(chunk_len).and_then(|v| v.checked_add(2))`로 교체하고 초과 시 즉시 `Err` 반환 |
| **SEC-MCP-03** | **P0** | `17`, `629` | **포트 충돌 (`8080`)**: `DEFAULT_BRIDGE_URL = "http://127.0.0.1:8080"`으로 `omx-digital-twin.service`와 충돌 | `http://127.0.0.1:18080`으로 통일하고 `LocalBridgeClient::from_url`에서 포트 `8080` 및 비-숫자 호스트(`localhost` 등) 차단 검토 |
| **SEC-MCP-04** | **P1** | `319-324`, `330-336` | **응답 캡·경계 태그·스크러버 부재**: `mcp_tool_result`가 출력 바이트를 제한하지 않으며(AGY `8,800 B` / 기본 `16,384 B` 위반), `<data source="...">` 경계 태그와 `256 B` 슬라이딩 시크릿·이메일 스크러빙이 없음 | `initialize`의 `clientInfo.name` 기반 `8,800 B` / `16,384 B` UTF-8 안전 절단 + `<data source="...">` 래핑 + `StreamScrubber` 적용 |
| **SEC-MCP-05** | **P1** | `265-272` | **중복 `Content-Length` 덮어쓰기**: LSP 프레이밍에서 중복 `Content-Length` 헤더가 와도 마지막 값으로 조용히 덮어씀 | 중복 또는 불일치 `Content-Length` 수신 시 즉시 오류 반환 |
| **SEC-MCP-06** | **P1** | `326-328`, `409-484`, `514-535` | **비격리 Solace 도구 및 임의 `model_dir` 스왑**: `daehan_solace_*` 3종이 `desktop-motor` 없이 상시 노출됨. `daehan_models_manage(action="swap")`이 임의 `model_dir`을 전달함. 브리지 요청(`120-141`)에 Bearer 토큰 헤더 미첨부 | `daehan_solace_*`는 `#[cfg(feature = "desktop-motor")]` 분기. `swap`은 `model_id`만 허용. `LocalBridgeClient`에 Bearer 토큰(파일 참조) 지원 추가 |

### 1.4 `crates/daehanctl/src/agent_connect.rs` (574줄)

| ID | 심각도 | 줄번호 | 결함 내용 | 수정 방향 |
| :--- | :---: | :--- | :--- | :--- |
| **SEC-CON-01** | **P0** | `375`, `391` | **예시 시크릿 평문 출력**: `ANTHROPIC_API_KEY=daehan-local`(`375`) 및 `DAEHAN_API_KEY=daehan-local`(`391`) 더미 시크릿을 stdout에 출력 | 하드코딩 예시 값 삭제. 토큰 파일 참조(`{file:~/.config/saebyeok/local_infer.token}`) 또는 환경변수명만 안내 |
| **SEC-CON-02** | **P1** | `106-127`, `321-325` | **SSH 옵션 인젝션**: `ssh_host` 검사에 공백·제어문자만 막고 선행 `-`를 허용해 `ssh -o BatchMode=yes -oProxyCommand=...` 옵션 주입 가능 | `^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$` 검증 및 `--` 구분자 삽입, 원격 경로 하드코딩(`~/.local/bin/daehanctl`) 인자화 |
| **SEC-CON-03** | **P1** | `248-288` | **임시파일/백업 권한·심볼릭 링크 취약점**: `write_file_atomic_with_backup`이 예측 가능한 `.{name}.daehan_tmp_{pid}` 사용(심볼릭 링크 추종 가능), `.bak` 및 신규 파일에 `0600` 미적용, `sync_all()` 및 디렉터리 `fsync` 누락 | `O_NOFOLLOW`/`create_new(true)` 또는 `OpenOptions` + 난수 접미사 + `0600` 권한 + `sync_all()` + 부모 `sync_dir()` 적용 |
| **SEC-CON-04** | **P1** | `22-27`, `328-401`, `17` | **`opencode2`·`pi` 미지원 & 포트 `8080` 상속**: `ConnectTarget`이 `Antigravity|ClaudeCode|Codex|All`뿐이며 `DEFAULT_BRIDGE_URL`(`8080`) 사용. Codex `wire_api`는 `"responses"`(`180`), `env_key`는 `"DAEHAN_API_KEY"`(`181`) | §3.2 명세대로 `OpenCode2`, `Pi` 타깃 추가 및 포트 `18080` 통일, `--disconnect` 복원 옵션 추가 |

### 1.5 `crates/daehanctl/src/agent_compat.rs` (776줄) · `main.rs` (2,707줄) · `eval.rs` (638줄)

| ID | 심각도 | 파일:줄번호 | 결함 내용 | 수정 방향 |
| :--- | :---: | :--- | :--- | :--- |
| **SEC-CMP-01** | **P1** | `agent_compat.rs:140-156`, `455-464` | `max_tokens`/`max_output_tokens`의 `u64 as u32` 절단, `temperature`/`top_p` `NaN`/`Inf` 미검증 | `u32::try_from` + 상한 클램프, `is_finite()` 검증 추가 |
| **SEC-CMP-02** | **P1** | `agent_compat.rs:107-130`, `165-166` | `tool_use` 블록을 문자열 `<tool_call>`로 직렬화(인젝션 경계 없음), `messages` 내 비신뢰 `system` 역할 수용 | 구조화 경계 검증 및 `system` 역할 정책 정돈 |
| **SEC-CMP-03** | **P1** | `agent_compat.rs:295-363`, `560-578` | SSE 스트리밍에 `15 s` keepalive 및 Prefill 단절 감시 부재. `handle_openai_responses` 스트리밍(`560-578`)은 `function_call` 델타 미방출 | `openai_server.rs` 공용 SSE 워처 재사용 및 `response.output_item.added`/인자 델타 방출 보완 |
| **SEC-CLI-01** | **P0** | `main.rs:1481-1513` | **CLI argv 비밀값 노출 & 키 파일 미검증**: `load_operator_hmac_key`가 `--hmac-key-hex <64HEX>`를 argv로 수신(`/proc/<pid>/cmdline` 노출). `--hmac-key-file`도 `0600`·심볼릭 링크·소유자 미검사 | `--hmac-key-hex` 제거(또는 stdin/fd/파일 전용화). `--hmac-key-file`에 `0600` + `verify_file_security_info` + 소유자 검증 적용 |
| **SEC-CLI-02** | **P1** | `main.rs:125-127`, `2605-2633` | 도움말 포트 파편화(`8088`, `8080`). `--backend openai`, `--openai-endpoint`, `--openai-api-key-env` 클라우드 플래그 잔존 | 포트 `18080` 통일, 클라우드 플래그 제거 |
| **SEC-CLI-03** | **P2** | `main.rs:1731` | `nonce_hex.expect("checked above")` 패닉 패턴 | `ok_or_else(...)`로 안전한 에러 반환 통일 |

### 1.6 `crates/daehan-gate/src/*` (14개 파일, `9,165`줄)

| ID | 심각도 | 파일:줄번호 | 결함 내용 | 수정 방향 |
| :--- | :---: | :--- | :--- | :--- |
| **SEC-GAT-01** | **P0** | `crypto.rs:256-277` | **예측 가능한 Nonce (`generate_nonce_16`)**: `NONCE_COUNTER` + `SystemTime` + `pid`만 SHA-256 해시하여 생성(`ApprovalGate::issue_challenge` `channel.rs:177`가 직접 사용) | Linux `/dev/urandom` `read_exact(&mut [0u8; 16])` CSPRNG 사용 (읽기 실패 시 Fail-Closed 에러 반환; 의사난수 폴백 금지) |
| **SEC-GAT-02** | **P0** | `bin/daehan-gated.rs:229-266` | **CLI argv HMAC 키 노출·키 파일 미검증·예측 가능 기본 키**: `resolve_daemon_hmac_key`가 `--hmac-key-hex` 허용, `--hmac-key-file` 권한/심볼릭 링크 미검증, 미지정 시 `pid+ns` 기반 예측 가능 임시 키 생성 | `--hmac-key-hex` 폐기, 키 파일 `0600`·`O_NOFOLLOW`·소유자 검사, 미지정 시 `/dev/urandom` 32 B CSPRNG 사용(`--serve` 운영 시 필수 지정 강제) |
| **SEC-GAT-03** | **P1** | `cfg.rs:248-369` | **`git` 외부 실행 훅 위험 & `execute` 심볼릭 링크 재검증 누락**: `SafeExecSpec::GitStatus`/`GitDiff`가 비신뢰 리포지터리 `.git/config`의 `core.fsmonitor`/`diff.external`/`core.pager`를 비활성화하지 않고 `git -C` 실행. `join_validated_rel`(`429-439`) 단독 호출 시 `SandboxRoot` 미통과 | `git` 실행 인자에 `-c core.hooksPath=/dev/null -c core.fsmonitor=false -c core.pager=cat -c diff.external=` 고정(`--no-ext-diff` 포함). `SafeExecSpec::execute` 진입 시 `SandboxRoot` 재검증 |
| **SEC-GAT-04** | **P1** | `storage.rs:342-357`, `390-405` | **예측 가능 임시파일명 & `0600` 기본 모드 누락**: `AtomicCowDirDriver::atomic_write_file`이 `.{name}.daehan_tmp_{pid}`를 `File::create`로 생성(사전 심볼릭 링크 공격 가능, `set_permissions`는 `write` 이후 호출). `capture_snapshot` 백업(`entry_XXXX.bak`)도 `0600` 미설정 | `OpenOptions::new().write(true).create_new(true).mode(0o600)` + 난수 접미사 사용 |
| **SEC-GAT-05** | **P1** | `ipc_server.rs:1431-1455` | **`BoundEndpoint::bind` 디렉터리 권한 순서 & `verify_endpoint_ready`**: `create_dir_all` 뒤 `set_permissions(0o700)` 전 짧은 경합 구간 및 `approve.sock`/`agent.sock` 피어 UID(`SO_PEERCRED`) 검증 부재 | `DirBuilder::new().mode(0o700)` 사용, 소켓 `metadata().permissions() & 0o077 == 0` 및 가능 시 `peer_cred` 검증 추가 |
| **SEC-GAT-06** | **P1** | `ipc_server.rs:1726-1748` | **비-Unix(미사용) 경로의 `descriptor_path` 안전성**: 현재 Linux 전용이므로 문제 작으나 `tcp` 폴백 분기는 운영 바이너리에서 제거 권장 | Linux 전용 빌드 시 `#[cfg(unix)]` 외 경로 제한 또는 테스트 전용화 |
| **SEC-GAT-07** | **P2** | `confinement.rs:189-208` | **TOCTOU 경합 여지**: `symlink_metadata` 후 별도 `canonicalize` 호출(동일 디렉터리 내 동시 변경 시 경합) | Linux 전용 `openat` + `O_NOFOLLOW` 경로로 점진 강화(단기: 현 가드 유지 + 문서화) |
| **SEC-GAT-08** | **P2** | `journal.rs:738-785`, `810-845` | **WAL 파서 방어**: `rel_path`에 `|` 또는 `\n` 포함 시 직렬화/역직렬화 구분자 충돌 가능(`validate_cfg_arg_token`이 `\n`은 막으나 `|`는 막음 -> 현재 안전). 단 `SNAPSHOT_BYTES` `unwrap_or(0)`은 손상 감지를 CRC32C에만 의존 | `parse::<u64>()` 실패 시 즉시 `JournalError` 반환 |

> **양호 확인 항목**: `daehan-gate/src/taint.rs` 단조 오염 격자(`Clean -> Tainted`, 강등 메서드 부재), `channel.rs` 물리 소켓 분리 및 상수시간 `ct_eq_32`, `crypto.rs` NIST SHA-256 / RFC 4231 HMAC-SHA256 / CRC32C 벡터 검증, `ipc_server.rs` `DHG1` `65,536 B` 상한·`ensure_eof()`·CRC32C 프레임 검증, `redteam.rs` 100종 페이로드 구조는 설계 의도에 부합한다.

---

## 2. `desktop-motor` Feature Flag 분리 경계 (기본 `OFF`)

### 2.1 Cargo.toml 변경

1. **`crates/daehan-gate/Cargo.toml`**:
   ```toml
   [features]
   default = []
   desktop-motor = []
   ```
2. **`crates/daehanctl/Cargo.toml`**:
   ```toml
   [features]
   default = []
   desktop-motor = ["daehan-gate/desktop-motor"]
   ```

### 2.2 `crates/daehan-gate/src/` 분기 정확한 줄 범위

| 파일 | 줄 범위 | 분리 조치 |
| :--- | :--- | :--- |
| `src/lib.rs` | `11-14` | `BoundedGuiOp`, `MotorSurfaceMode`, `DAEHAN_VIRTUAL_INPUT_*`, `LINUX_BUS_VIRTUAL` 재수출을 `#[cfg(feature = "desktop-motor")]`로 가드(`FailureEpisodeRecord`는 유지) |
| `src/lib.rs` | `25`, `53-60` | `#[cfg(feature = "desktop-motor")] pub mod motor;` 및 `pub use motor::{...};` 가드 |
| `src/cfg.rs` | `4`, `8`, `479-481`, `502-505`, `558-561`, `675-678` | `MotorSurfaceMode`, `GuiMotorSpec` 임포트 및 `ActionPacket::GuiMotorAct` 변형·`tier()`·`validate_syntax()`·`action_sha256()` 분기에 `#[cfg(feature = "desktop-motor")]` 적용 |
| `src/gate.rs` | `7`, `16-20`, `47`, `56-59`, `91-94`, `111-146`, `152-176`, `253-260`, `325-351`, `356-485` | `MotorSpinalController`, `ActuatorHelperBridge`, `VirtualProcessRegistry`, `GateOutcome::GuiMotorExecuted`, `on_evdev_event`, `hold_virtual_key`, `escalate_tainted_virt_wayland`, `GuiMotorAct` 처리 분기를 `#[cfg(feature = "desktop-motor")]`로 가드. **주의**: `ActionOutcomeTelemetry`, `MetacognitiveRollbackReport`, `ATOMIC_ROLLBACK_SLA_MS`, `VirtualProcessRegistry`가 `motor.rs`에 동거 중이므로 **롤백 코어 타입을 `src/rollback.rs`로 분리 이동**해야 헤드리스 `TxJournal` 롤백이 `desktop-motor` 없이 컴파일됨 |
| `src/ipc_server.rs` | `15`, `27-32`, `109-121`, `134-136`, `144-146`, `162-168`, `205-209`, `467-513`, `613-616`, `759-761`, `822-860`, `907-929`, `1005-1037`, `1093-1129`, `1216-1226`, `1293-1296`, `1346-1350`, `1401-1404`, `1804-1820`, `1840-1895`, `2037-2050`, `2100-2110`, `2198-2214`, `2280-2295` | `GuiMotorSpec`, `EvdevInputEvent`, `PreemptEventReceipt`, `GateRpcRequest::InjectPhysicalEvdev`, `GateRpcResponse::PreemptOutcome`, `ActuatorHelperBridge` 스폰/상태 집계 코드를 `#[cfg(feature = "desktop-motor")]`로 가드. (와이어 태그 번호 `8`/`7`/`6`은 **결번 유지**해 호환성 보장; 미지원 빌드 수신 시 `Error("desktop_motor_disabled")` 반환) |
| `src/bin/daehan-gated.rs` | `18-28`, `61`, `119`, `335-345`, `448-590` | `VirtWayland`/`SharedPrimary`/`evdev` CLI 옵션·상태 필드·`--self-test` 1·2단계를 `#[cfg(feature = "desktop-motor")]`로 가드. 헤드리스 빌드 `--self-test`는 소켓 분리(`MutateFiles` 기준) + WAL 롤백 + `redteam-100`만 수행 |

> **구조 리팩토링 필수 메모**: `crates/daehan-gate/src/motor.rs`에 `VirtualProcessRegistry`(`627-705`), `ActionOutcomeTelemetry`(`707-722`), `MetacognitiveRollbackReport`(`724-737`), `ATOMIC_ROLLBACK_SLA_MS`(`49`)가 같이 들어 있다. 이 4개(총 ~110줄)는 GUI 모터가 아닌 WAL 롤백 코어이므로 `src/rollback.rs`로 옮겨 `desktop-motor` 없이 상시 활성화한다.

### 2.3 `crates/daehanctl/src/` 분기 정확한 줄 범위

| 파일 | 줄 범위 | 분리 조치 |
| :--- | :--- | :--- |
| `src/main.rs` | `10`, `20-25`, `28`, `35-39`, `82`, `130-131`, `285-332`, `1540-1599`, `1624-1627`, `1796-1889`, `1987-2270`, `2595-2603` | `mod solace_bridge;`, `GuiMotorSpec`/`EvdevInputEvent`/`DEFAULT_VIRT_WAYLAND_DISPLAY` 임포트, `"motor-act"` 서브커맨드, `cmd_gate_approve`의 `gui-shared:` 분기, `cmd_doctor`의 `motor` 자체시험 부분을 `#[cfg(feature = "desktop-motor")]`로 가드. 헤드리스 빌드에서 `motor-act` 호출 시 `"desktop-motor feature disabled"` 에러 반환 |
| `src/openai_server.rs` | `36`, `56-57`, `71-72`, `724`, `755`, `810-820`, `1112-1116`, `1348`, `1373`, `1513` | `solace_bridge` 임포트·필드·`handle_solace_route` 호출을 `#[cfg(feature = "desktop-motor")]`로 가드. 헤드리스 빌드에서 `/v1/solace/*` 요청은 `501 Not Implemented` (`{"error":{"code":"desktop_motor_disabled"}}`) 반환 |
| `src/mcp_server.rs` | `326-328`, `409-484` | `tools_list_result_json()` 및 `exec_tool_call()`에서 `daehan_solace_plan`, `daehan_solace_cancel`, `daehan_solace_rollback` 3종을 `#[cfg(feature = "desktop-motor")]`로 분기 |
| `src/solace_bridge.rs` | `1-1378` (파일 전체) | `main.rs`의 `#[cfg(feature = "desktop-motor")] mod solace_bridge;` 선언으로 컴파일 제외 |

---

## 3. 포트 통일(`18080`) · `opencode2` 자동 연동 · 내장 `/ui` · `e3_verify.rs` 계측 위치

### 3.1 포트 `127.0.0.1:18080` 단일 통일 지점

1. **정본 상수 신설**: `daehan-contract` (또는 `openai_server.rs` 상수 재수출)에 `pub const DEFAULT_GATEWAY_PORT: u16 = 18080;`, `pub const DEFAULT_GATEWAY_BIND_ADDR: &str = "127.0.0.1:18080";`, `pub const DEFAULT_GATEWAY_URL: &str = "http://127.0.0.1:18080";`를 정의한다.
2. **치환 대상 정확한 줄번호**:
   - `crates/daehanctl/src/openai_server.rs:61` (`"127.0.0.1:8088"` → `DEFAULT_GATEWAY_BIND_ADDR`)
   - `crates/daehanctl/src/mcp_server.rs:17`, `629`, `669-677` (`"http://127.0.0.1:8080"` → `DEFAULT_GATEWAY_URL`)
   - `crates/daehanctl/src/agent_connect.rs:533`, `560` (테스트 기본 URL `8080` → `18080`)
   - `crates/daehanctl/src/main.rs:125`, `126`, `127` (usage 문자열 `8088`/`8080` → `18080`)
   - `crates/daehanctl/tests/agent_cli_bridge_e2.rs:489`, `505`, `518`, `583` (`8080` → `18080`)
3. **충돌 포트 차단**: `validate_loopback_bind_addr`에서 `port == 8080`(`omx-digital-twin.service`) 및 `port < 1024` 바인딩을 기동 시 즉시 거부한다.
4. **스펙 드리프트 기록**: `docs/specs/01`, `02`, `03`의 `8081` 표기를 `SPEC-05`/`SPEC-07` 및 본 지시서의 `18080`으로 맞추는 후속 문서 패치가 필요하다.

### 3.2 `opencode2` (+ `pi`) 자동 연동 (`crates/daehanctl/src/agent_connect.rs`)

1. `ConnectTarget` 열거형(`22-27`)에 `OpenCode2`, `Pi` 추가(`All`에 포함).
2. `cmd_connect`(`398-420`) 및 `run_connect`(`335-343`)에 `"opencode2"`, `"pi"` 파싱·디스패치 추가.
3. **`opencode2` 타깃 (`~/.config/opencode/opencode.json`)**:
   - `provider.saebyeok`에 `"npm": "@ai-sdk/openai-compatible"`, `"options": { "baseURL": "http://127.0.0.1:18080/v1", "apiKey": "{file:~/.config/saebyeok/local_infer.token}" }` 병합 (`SPEC-06` §1 정본; 평문 시크릿 금지).
   - `models`에 `saebyeok-fast`, `saebyeok-deep`, `saebyeok-vision` 및 `reasoning: true`, `tool_call: true`, `capabilities.reasoning.effort` 스키마 병합.
   - 기존 `provider`의 타 항목·사용자 키 보존(`JSON` 파싱 전 주석 제거 또는 보존 처리) + `0600` 원자적 쓰기 + `.saebyeok.bak` 백업 + `--disconnect` 복원 지원.
4. **`pi` 타깃 (`~/.pi/agent/models.json`)**:
   - `providers.saebyeok`에 `baseUrl: "http://127.0.0.1:18080/v1"`, `api: "openai-completions"`, `apiKey: "$SAEBYEOK_API_KEY"`, `cost: {0,0,0,0}` 병합 (`SPEC-02` §4.1.(3)).
   - 미설치 디렉터리(`~/.config/opencode`, `~/.pi/agent`) 임의 생성 금지(`SKIPPED_NOT_INSTALLED` 보고).

### 3.3 내장 `/ui` 대시보드 삽입 지점 (`crates/daehanctl/src/openai_server.rs`)

1. **정적 에셋 분리**: 무번들러 `include_str!` 기반 `ui_assets.rs`(HTML/CSS/JS 합계 `<= 64 KiB`, `CSP: default-src 'self'`, 인라인 스크립트/외부 CDN 금지)를 신설한다.
2. **라우터 삽입 위치**: `openai_server.rs:822` (`match (method, path)` 블록 상단)에 아래 라우트 추가:
   - `("GET", "/ui")` → `Scope::Infer | Scope::Admin` 인증(또는 루프백 명시 정책) + `text/html; charset=utf-8` 정적 응답
   - `("GET", "/ui/events")` → `1 Hz` 텔레메트리 SSE(비차단 `Arc<RwLock<TelemetrySnapshot>>` 읽기 + `15 s` `: keepalive`)
   - `("GET", "/v1/runtime/status")` → VRAM·온도·큐·모델·Lease 상태 JSON
   - `("POST", "/v1/runtime/lease")`, `("POST", "/v1/runtime/release")`, `("POST", "/v1/runtime/evict")` → `Scope::Admin` 전용, `Content-Length <= 16 KiB`
3. **워커 분리**: `/ui`, `/healthz`, `/readyz`, `/v1/runtime/status`는 추론 큐(`active=1, queue_cap=4`)가 가득 차도 제어 예약 `8`슬롯에서 `< 5 ms` 내 응답하도록 보장한다.

### 3.4 `e3_verify.rs` P코어 핀닝 · `AVX-VNNI` 계측 삽입 위치

기준선(`docs/audits/00_BASELINE_E3_BEFORE.json`): `avx512_vbmi_vnni_supported: false`, `active_backend: "Avx2"`, `rust_1core_gops: 23.25`, `rust_8core_l3_expert_gops: 102.44`, `rust_8core_l2_roofline_gops: 80.23`.

| 삽입 위치 (`crates/daehanctl/src/e3_verify.rs`) | 현재 동작 | 추가할 계측 코드 방향 |
| :--- | :--- | :--- |
| `49-54` (`simd_name`) | `Avx512VbmiVnni`, `Avx2`, `ScalarFallback` 3종뿐 | `daehan-slab`에 `Avx2Vnni`/`AvxVnni` 커널 추가 시 열거형 변형 매핑 추가 |
| `254-305` (Cold Cortex CPUID & 패리티) | `host_supports_avx512_vbmi_vnni()`만 호출 | `std::is_x86_feature_detected!("avxvnni")` (x86_64) 기반 `avx_vnni_supported` 탐지 및 `i32` 비트-정확 패리티(`max_i32_diff_avxvnni == 0`) 검증 추가 |
| `333-348` (단일 스레드 벤치마크) | OS 자유 스케줄링(P/E코어 마이그레이션 가능) | 벤치마크 진입 직후 `daehan_slab::apply_worker_thread_affinity_and_nice(0, 1)` 호출 및 실제 고정된 CPU ID 기록(i7-13700K P코어 `0` 확인) |
| `350-383` (멀티 스레드 L3 벤치마크) | `available_parallelism() / 2`로 `8`스레드 스폰, 핀닝 없음 | 각 `s.spawn` 클로저 선두에 `apply_worker_thread_affinity_and_nice(worker_idx, worker_threads)` 호출 + `pcore_pinned_cpus` `Vec<usize>` 수집 (`0,2,4,6,8,10,12,14` 검증) |
| `385-417` (L2 타일 루프라인 벤치마크) | 동일(핀닝 없음) | 각 스레드에 `apply_worker_thread_affinity_and_nice(worker_idx, worker_threads)` 호출 |
| `1159-1174` (`cold_cortex_vq165` JSON 리포트) | `avx512_vbmi_vnni_supported`, `active_backend`만 출력 | `avx_vnni_supported`, `pcore_pinned_threads`, `pinned_cpu_ids`, `e_core_spill_detected` 필드 추가해 BEFORE/AFTER JSON 결정론 비교 가능화 |

> **참고**: `daehan_slab::apply_worker_thread_affinity_and_nice` (`crates/daehan-slab/src/aligned_arena.rs:2719`)는 현재 전체 allowed CPU에서 인덱스를 고르는 구조일 수 있으므로, Carbon 워커가 `/sys/devices/system/cpu/cpu*/topology/core_type` 또는 `0,2,4,6,8,10,12,14` P코어 필터를 확인한 뒤 핀닝해야 E코어(`16..23`) 유입이 `0`건이 된다.

---

## 4. Carbon 구현 워커용 우선순위별 패치 지시서 (`P0` / `P1` / `P2`)

### P0 — 즉시 차단 (보안 치명·패닉·Fail-Open·포트 충돌)

1. **`crates/daehanctl/src/openai_server.rs`** (`48-50, 61-72, 429-447, 618-716, 785-808, 837-840, 866-934, 1091-1135`)
   - `ExternalOpenAiBackend` 및 클라우드 플래그 제거.
   - `DEFAULT_GATEWAY_BIND_ADDR = "127.0.0.1:18080"` 통일 + `validate_loopback_bind_addr()` (`0.0.0.0`, LAN, `100.64.0.0/10`, 포트 `8080`/`<1024` 거부) + `accept()` 피어 IP 검증.
   - `POST /v1/shutdown`, `POST /shutdown` 삭제.
   - `POST /v1/models/load`를 `Scope::Admin` + SHA-256 핀 `model_id` 화이트리스트 조회로 교체.
   - `ParsedHttpHead` 확장 + `Transfer-Encoding` `411`, 중복 `Host`/`Content-Length` `400`.
   - `read_http_request_head` 직후 Pre-Body 7단계 수문장 삽입(`0-Byte Pre-Auth`), Bearer SHA-256 상수시간 인증(`Scope::Infer`/`Scope::Admin` 분리, 10회 실패 `429 Retry-After: 300`, 쿼리스트링 토큰 `400`).
2. **`crates/daehanctl/src/solace_bridge.rs`** (`483-501, 537-555, 73-86, 115-127`)
   - `handle_approve`, `handle_rollback`의 Best-effort Fail-Open을 Fail-Closed(`503`/`403`)로 교체하고 `fsm.approve()` 소비 순서를 정정.
   - `next_challenge_nonce`를 `/dev/urandom` CSPRNG로 교체.
   - `read_hmac_key_file`에 `symlink_metadata` + `verify_file_security_info` + 소유자 검사 추가.
3. **`crates/daehanctl/src/mcp_server.rs`** (`17-18, 171-180, 216-288, 629`)
   - `DEFAULT_BRIDGE_URL = "http://127.0.0.1:18080"`.
   - `MAX_MCP_FRAME_BYTES = 262_144` (`256 KiB`) + 파싱 전 `poisoned = true` 래치(`exit 74`).
   - `decode_chunked_body` `checked_add`로 정수 오버플로 패닉 차단.
   - 중복 `Content-Length` 거부.
4. **`crates/daehanctl/src/agent_connect.rs`** (`375, 391`)
   - 예시 시크릿(`daehan-local`) stdout 출력 제거.
5. **`crates/daehan-gate/src/crypto.rs`** (`256-277`) & **`crates/daehan-gate/src/bin/daehan-gated.rs`** (`229-266`) & **`crates/daehanctl/src/main.rs`** (`1481-1513, 2605-2633`)
   - `generate_nonce_16` 및 데몬 기본 키를 `/dev/urandom` CSPRNG로 교체(실패 시 Fail-Closed).
   - `--hmac-key-hex` argv 수령 제거, `--hmac-key-file` `0600`·심볼릭 링크·소유자 검증.
   - `main.rs` 도움말 포트 `18080` 통일 및 클라우드 플래그 제거.

### P1 — 구조 분리 · DoS 방어 · Orca 직결 · `desktop-motor` 격리

1. **`desktop-motor` feature flag 분리** (§2 참조)
   - `crates/daehan-gate/Cargo.toml`, `crates/daehanctl/Cargo.toml`에 `default = []`, `desktop-motor` 추가.
   - `daehan-gate/src/motor.rs`에서 롤백 코어(`VirtualProcessRegistry`, `ActionOutcomeTelemetry`, `MetacognitiveRollbackReport`, `ATOMIC_ROLLBACK_SLA_MS`)를 `src/rollback.rs`로 분리.
   - `daehan-gate/src/{lib.rs, cfg.rs, gate.rs, ipc_server.rs, bin/daehan-gated.rs}` 및 `daehanctl/src/{main.rs, openai_server.rs, mcp_server.rs}`에 `#[cfg(feature = "desktop-motor")]` 적용.
2. **Slowloris · 큐 · 프로브 · SSE 취소** (`openai_server.rs:639-646, 824-836, 963-1038, 1126-1135`, `agent_compat.rs:295-363, 560-578`)
   - 헤더 총 마감 `5 s`, 본문 총 마감 `10 s`.
   - 제어 예약 `8`슬롯 + GPU 큐(`active=1, queue_cap=4`, `429 Retry-After`).
   - `/healthz`(`?n=<nonce>` HMAC) vs `/readyz`(인증 필수) 분리.
   - SSE `15 s` `: keepalive` + `250 ms` 피어 FIN 감시 + `< 50 ms` 취소 플래그 연동.
   - `IpcRingOpenAiBackend::build_large_prompt`(`152`) `tainted: true` 고정.
3. **MCP 경계 방어 · 인증 연동** (`mcp_server.rs:120-141, 319-336, 514-535`)
   - 응답 `8,800 B`/`16,384 B` UTF-8 안전 캡 + `<data source="...">` 태그 + `256 B` 스크러버 + Bearer 토큰 전달 + `swap`의 `model_id` 제한.
4. **Orca `opencode2` · `pi` 연동 & 파일 안전화** (`agent_connect.rs:22-27, 106-127, 248-288, 321-420`)
   - `OpenCode2`/`Pi` 타깃, `--disconnect`, `ssh_host` 정규식 검증, 난수 임시파일 + `O_NOFOLLOW`/`0600`/`sync_all()`.
5. **`daehan-gate` 하드닝** (`cfg.rs:248-369`, `storage.rs:342-405`, `ipc_server.rs:1431-1455`)
   - `git` 안전 옵션 고정(`core.hooksPath=/dev/null`, `core.fsmonitor=false`, `core.pager=cat`, `diff.external=`), `SafeExecSpec::execute` 내 `SandboxRoot` 재검증.
   - `AtomicCowDirDriver` 임시파일 `create_new(true).mode(0o600)`.
   - `BoundEndpoint::bind` `DirBuilder::mode(0o700)`.

### P2 — 내장 `/ui` · E3 계측 · 정합성

1. **내장 `/ui` 대시보드** (`openai_server.rs:822` + 신규 `ui_assets.rs`): 무번들러 `<= 64 KiB`, `CSP: default-src 'self'`, `/ui`, `/ui/events`, `/v1/runtime/{status,lease,release,evict}`.
2. **`e3_verify.rs` P코어 핀닝 · `AVX-VNNI` 계측** (`49-54, 254-305, 333-417, 1159-1174`): §3.4 참조.
3. **입력 엄격화 & 테스트 갱신**: `openai_server.rs:808, 555-558`, `agent_compat.rs:140-156, 455-464`, `main.rs:1731`, `journal.rs:738-845`, `crates/daehanctl/tests/agent_cli_bridge_e2.rs:489, 505, 518, 583`.

### 4.1 필수 검증 명령 (Carbon 패치 완료 후 실행)

```bash
# 1) 기본 헤드리스(desktop-motor OFF) 및 desktop-motor ON 양방향 빌드·린트
cargo clippy -p daehan-gate -p daehanctl --all-targets -- -D warnings && \
cargo check -p daehan-gate -p daehanctl --release && \
cargo check -p daehan-gate -p daehanctl --release --features desktop-motor

# 2) 단위·통합 시험 (0 fail)
cargo test -p daehan-gate -p daehanctl --release && \
cargo test -p daehan-gate -p daehanctl --release --features desktop-motor

# 3) 포트 잔존(8080/8088) · 예시 시크릿 · 비밀값/이메일 정적 스캔
! grep -rnE '127\.0\.0\.1:(8080|8088)|ANTHROPIC_API_KEY=daehan-local|DAEHAN_API_KEY=daehan-local' \
    crates/daehanctl/src/ crates/daehan-gate/src/

# 4) E3 P코어/AVX-VNNI 계측 전후 비교 (실기기)
target/release/daehanctl e3-verify --json-out docs/audits/00_BASELINE_E3_AFTER.json
```

---

## 5. 검토 제안

후속 Carbon 구현 워커 패치 완료 후, 구현자와 다른 리뷰 세션에서 **`0-Byte Pre-Auth` 실측 테스트(10 MiB 본문 주입 시 `bytes_read == 0`) 및 `desktop-motor` OFF/ON 양방향 바이너리 심볼 점검** 교차 리뷰 1회를 권장한다.
