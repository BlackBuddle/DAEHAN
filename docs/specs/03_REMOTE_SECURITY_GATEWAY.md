# 03. 원격 보안 게이트웨이 & Fail-Closed 상세 스펙 (`saebyeok-gateway`)

> **문서 상태**: M0 확정 설계 스펙 (M2 구현 계약 정본)
> **대상 경로**: `/home/young/orca/projects/saebyeok` (`BlackBuddle/DAEHAN` 리빌딩 — `#![forbid(unsafe_code)]`, 코어 외부 크레이트 `0`개)
> **호출 토폴로지**: Windows 개발 노트북 (`Windows NT 10.0.26300.0`, `Tailscale 1.106.6`, `OpenSSH 9.5p2`) ──▶ Ubuntu 데스크톱 `새벽` (`Ubuntu 24.04+`, `RTX 4070 SUPER 12GB`, `i7-13700K`, `31GiB RAM`, `Tailscale 1.106.6`)
> **적용 범위**: `saebyeok-gateway` (현행 `crates/daehanctl/src/openai_server.rs` · `solace_bridge.rs` · `mcp_server.rs` 개조/분리 계층) 및 `daehan-gated` (`crates/daehan-gate/src/bin/daehan-gated.rs`) 연동 경계

---

## 0. 결론 및 7대 보안 불변식 (Invariants)

**결론**: `새벽`의 원격 호출 게이트웨이(`saebyeok-gateway`)는 **외부 포트 노출 `0`개(`127.0.0.1:8081` 단독 바인딩 + `tailscale serve` HTTPS 단일 진입로)**, **바디 읽기 전(`0-Byte Pre-Auth`) 7단계 수문장**, **SHA-256 해시 전용 기기별 스코프 분리 토큰**, **클라이언트 단절 `< 50 ms` 이내 GPU 생성 즉시 취소**, **커널(`IPAddressDeny=any`) + 코드 이중 클라우드 우회 봉쇄**, **`daehan-gated` 100% Fail-Closed 결합**을 강제한다.

1. **[INV-NET-1] 루프백 단독 바인딩 & 단일 원격 경로**: 게이트웨이 소켓은 오직 IPv4 루프백 `127.0.0.1:8081`(`omx-digital-twin.service:8080`과 무충돌 분리)에만 바인딩한다. `0.0.0.0`, `[::]`, LAN IP, Tailscale 인터페이스(`100.64.0.0/10`) 직접 평문 바인딩 및 `Tailscale Funnel` 공개 노출은 기동·런타임 양단에서 거부한다. 비상시에는 OpenSSH 로컬 포워딩(`ssh -L 127.0.0.1:18081:127.0.0.1:8081`)만 허용한다.
2. **[INV-AUTH-2] 평문 토큰 무저장 & 추론/관리 권한 분리**: 토큰은 `/dev/urandom` 256-bit CSPRNG로 발급 시 **단 1회만 출력**하고 디스크(`0700`/`0600`)에는 `SHA-256` 해시만 저장하며 `daehan_gate::crypto::ct_eq_32` 상수시간 비교로 검증한다. `Scope::Infer`(추론·상태 조회)와 `Scope::Admin`(모델 적재/해제·VRAM Lease 강제 회수·토큰 관리)을 엄격히 분리하고 원격 `/shutdown` 라우트는 영구 삭제한다.
3. **[INV-HTTP-3] 인증·헤더·큐 검증 전 바디 읽기 금지 (`0-Byte Pre-Auth`)**: 요청 라인과 헤더(`<= 32 KiB`)만 읽은 상태에서 `Transfer-Encoding` 차단(`411`), `Host` 정확 일치(`421`), `Origin`/`Sec-Fetch-Site` 정확 일치(`403`), Bearer 인증·스코프 인가(`401`/`403`), 라우트별 `Content-Length` 상한(`413`), 추론 큐·VRAM 가용성(`429 Retry-After`)을 **모두 통과하기 전에는 요청 본문을 단 1바이트도 읽지 않는다**.
4. **[INV-PROBE-4] 생존(`/healthz`)과 준비(`/readyz`) 분리**: `GET /healthz`는 블로킹 `0`회로 생존 여부와 `?n=<nonce>` 도메인 분리 `HMAC-SHA256` 정체 증명만 반환한다. `GET /readyz`(인증 필수)는 모델 적재 상태, NVML VRAM 여유, GPU 온도(`83°C` 서킷 브레이커), 큐 길이, `daehan-gated` 연결 상태를 종합해 실제 추론 가능할 때만 `200 OK`(미준비 시 `503`)를 반환한다.
5. **[INV-SSE-5] SSE Keepalive & 단절 즉시 GPU 취소**: 스트리밍 중 `15 s` 주기로 `: keepalive` 코멘트를 송신하고 `250 ms` 주기로 TCP 피어 단절(`FIN`/`RST`/`EPIPE`) 및 토큰 폐기 세대(`auth_epoch`)를 감시한다. 단절 감지 즉시 `SharedIpcRing` 취소 원자 플래그(또는 로컬 `llama-server` 업스트림 소켓 `shutdown(Both)`)를 세팅해 **`< 50 ms` 이내**에 GPU 커널 디스패치를 중단하고 VRAM/KV 슬롯을 회수한다.
6. **[INV-NOFALLBACK-6] 장애 투명성 & 클라우드 자동 우회 영구 금지**: `DAEHAN`의 `ExternalOpenAiBackend` 원격 URL 기능을 제거하고 `systemd` `IPAddressDeny=any` + `IPAddressAllow=127.0.0.1/32`로 외부 인터넷 송신을 커널 수준에서 원천 봉쇄한다. 장애 시 기계 판독 가능한 오류 코드만 반환하며 클라이언트·서버 어느 쪽도 클라우드 API로 프롬프트를 자동 우회 전송하지 않는다.
7. **[INV-GATE-7] `systemd-inhibit` 절전 방어 & `daehan-gated` Fail-Closed**: 활성 추론·모델 적재·VRAM 임대 중 `systemd-inhibit`(`sleep:idle:handle-lid-switch`) 잠금을 유지한다. 원격 유입 세션은 무조건 `TaintTag::Tainted`로 격상하며, `daehan-gated`(`agent.sock`) 미연결·타임아웃·CRC32C 오류·거부 시 `solace_bridge.rs`의 기존 Best-effort 무시(`let _ =`)를 폐기하고 **100% 실행 거부(Fail-Closed)**한다.

---

## 1. 현행 `BlackBuddle/DAEHAN` 줄단위 보안 감사 및 개조 매핑 (`E1` 근거)

`BlackBuddle/DAEHAN` 원본(`v0.3.1`)의 HTTP/게이트 구현을 줄단위로 감사한 결과, 로컬 단일 개발용으로 작성된 아래 8개 지점을 `새벽` M2에서 반드시 교정해야 한다.

| 감사 ID | 원본 파일 : 줄번호 (`E1`) | 현행 동작 및 원격 노출 시 취약점 | `새벽(SAEBYEOK)` 줄단위 개조 명세 |
| :--- | :--- | :--- | :--- |
| **GAP-01** | `crates/daehanctl/src/openai_server.rs:61, 1091`<br>`crates/daehanctl/src/main.rs:125-127` | 기본 포트가 `8088`(`serve-openai`)과 `8080`(`mcp-serve`, `connect`)으로 파편화되어 있고 `:8080`은 `omx-digital-twin.service`와 충돌함. 또한 `TcpListener::bind(&cfg.bind_addr)`가 `0.0.0.0`·LAN IP 바인딩을 막지 않음. | 기본 바인딩을 **`127.0.0.1:8081`**로 단일 통일하고 `validate_loopback_bind_addr()`에서 `Ipv4Addr::LOCALHOST` 외 모든 바인딩 주소를 기동 즉시 `Err`로 차단(§2.1). |
| **GAP-02** | `crates/daehanctl/src/openai_server.rs:618-622, 655-716` | `ParsedHttpHead`가 `method`, `path`, `content_length` 3개 필드만 남기고 쿼리 문자열(`?n=<nonce>`), `Host`, `Origin`, `Authorization`, `Transfer-Encoding`, `Content-Type`, `Sec-Fetch-Site`를 전부 폐기함. | `ParsedHttpHead`를 확장해 보안 필수 헤더와 `raw_query`를 고정 상한 내에서 보존하고, 중복 `Content-Length`/`Host` 및 `Transfer-Encoding` 존재 시 즉시 거부(§4.1~4.2). |
| **GAP-03** | `crates/daehanctl/src/openai_server.rs:785-808` | `handle_http_connection`이 라우트·인증 검사 **전에** 최대 `8 MiB` 본문을 `read_to_end(&mut body_bytes)`로 메모리에 먼저 적재함(미인증 메모리 소진·파서 공격 노출). | **Pre-Body 7단계 수문장**을 `read_http_request_head` 직후에 배치하여 인증·권한·`Host`/`Origin`·바디 상한·큐 슬롯을 통과하기 전에는 바디를 `0 B`만 읽고 소켓 종료(§4.1). |
| **GAP-04** | `crates/daehanctl/src/openai_server.rs:837-840, 866-916` | Bearer 토큰 인증이 전혀 없으며 `POST /v1/shutdown`, `POST /v1/models/load`, `POST /v1/models/unload`가 무인증 노출됨. | `/v1/shutdown`, `/shutdown` 라우트 **영구 삭제**. 기기별 SHA-256 해시 토큰 저장소 도입 및 `Scope::Infer` / `Scope::Admin` 분리 인가 강제(§3). |
| **GAP-05** | `crates/daehanctl/src/openai_server.rs:1126-1135` | `MAX_CONCURRENT_HTTP_WORKERS = 16` 초과 시에만 `503`을 줄 뿐, 단일 12GB GPU 추론 큐 길이 제한과 `429 Retry-After` 헤더가 없음. | HTTP 연결 워커 풀(`32`, 프로브·취소 비차단)과 **GPU 추론 세마포어/대기열(`active=1, queue_cap=4`)**을 분리하고 큐 초과 시 동적 `429 Retry-After` 반환(§4.4). |
| **GAP-06** | `crates/daehanctl/src/openai_server.rs:824-836, 963-1038`<br>`crates/daehand/src/ipc_ring.rs:626-633, 1174` | `/health` 단일 라우트뿐이며 `?n=<nonce>` HMAC 증명과 `/readyz`가 없음. SSE는 토큰 출력 시에만 소켓 쓰기를 수행해 긴 Prefill 중 keepalive 미발송 및 피어 단절 즉시 감지가 불가능함. | `/healthz`(무인증 + HMAC nonce)와 `/readyz`(인증 + VRAM/온도/큐/게이트 상태)를 분리. `250 ms` 소켓 감시 + `15 s` keepalive + Prefill/Decode 양단 `< 50 ms` 취소 플래그 직결(§5). |
| **GAP-07** | `crates/daehanctl/src/openai_server.rs:48-50, 65-67, 432-447` | `DaemonBackendMode::ExternalOpenAi`와 `--openai-endpoint`, `OPENAI_API_KEY` 환경변수 로더가 내장되어 외부 클라우드 엔드포인트 우회 가능성이 존재함. | `ExternalOpenAi` 클라우드 모드를 **영구 삭제**. 폴백 엔진(`LocalSubprocessBackend`: `llama-server`)은 `127.0.0.1` 또는 로컬 `AF_UNIX`만 허용하고 `systemd` `IPAddressDeny=any`로 커널 봉쇄(§6.1). |
| **GAP-08** | `crates/daehanctl/src/solace_bridge.rs:483-498, 538-553` | `// Best-effort spinal audit hook` 주석과 함께 `gate_agent_sock` 미설정·미존재·연결 실패·`submit_action` 실패(`let _ = ...`)를 모두 무시하고 통과시키는 **Fail-Open 결함**이 존재함. | Best-effort 분기와 프로덕션 `--sim` 허용을 전면 제거. `daehan-gated` 소켓 미연결·타임아웃·거부 시 **100% `503`/`403` Fail-Closed 거부** 및 원격 세션 `TaintTag::Tainted` 강제(§6.3). |

---

## 2. 네트워크 토폴로지 & 단일 경로 바인딩 스펙

### 2.1 데이터 평면 및 제어 평면 아키텍처

```text
[Windows 노트북 (NT 10.0.26300.0)]                    [Ubuntu 24.04+ 데스크톱 '새벽']
  Orca / Codex / Claude / saebyeokctl / PWA
        │                                             ┌─ tailscaled (1.106.6, Funnel=OFF 강제)
        │ (주경로) Tailscale WireGuard + HTTPS (:443) │    └─ tailscale serve ──▶ http://127.0.0.1:8081
        ├────────────────────────────────────────────▶┤
        │ (비상 경로) OpenSSH 9.5p2 (-L 18081:..:8081) │  ┌─ sshd (공개키 전용, 공유기 포트포워딩 0개)
        └ - - - - - - - - - - - - - - - - - - - - - - ▶  └─▶ 127.0.0.1:8081
                                                                │
                                                      ┌─────────▼───────────────────────────────────┐
                                                      │ saebyeok-gateway (127.0.0.1:8081 단독 바인딩) │
                                                      │  - systemd: IPAddressDeny=any               │
                                                      │             IPAddressAllow=127.0.0.1/32     │
                                                      │  - Pre-Body 7단계 수문장 (Host/Origin/Auth) │
                                                      │  - 추론 대기열 (Active 1 / Queue 4 / 429)   │
                                                      │  - SSE Keepalive (15s) & 단절 취소 (<50ms)  │
                                                      └────┬─────────────────────────┬──────────────┘
                                      4MiB MAP_SHARED IPC  │                         │ DHG1 CRC32C Unix RPC
                                      (/run/saebyeok/ipc)  ▼                         ▼ (/run/daehan-gate/agent.sock)
                                              ┌──────────────────────┐   ┌──────────────────────────┐
                                              │ saebyeokd            │   │ daehan-gated (FailClosed)│
                                              │ (P코어 핀닝 + CUDA)  │   │ - Taint 격자 & SafeExec  │
                                              │ 또는 llama-server    │   │ - TxJournal 2-Phase WAL  │
                                              │ (127.0.0.1 전용 자식)│   │ - OOMScoreAdjust = -200  │
                                              └──────────────────────┘   └──────────────────────────┘
```

### 2.2 루프백(`127.0.0.1:8081`) 하드 바인딩 검증 규칙

1. **포트 고정 사유**: 데스크톱에서 상시 가동 중인 `omx-digital-twin.service`(`127.0.0.1:8080`)와의 포트 충돌을 원천 회피하기 위해 `saebyeok-gateway`의 정본 바인딩 주소는 **`127.0.0.1:8081`**로 고정한다. `saebyeokctl mcp`, `saebyeokctl connect`, `saebyeokctl doctor`의 기본 업스트림 주소도 모두 `http://127.0.0.1:8081`로 단일화한다.
2. **기동 시 바인딩 주소 검증 함수 (`validate_loopback_bind_addr`)**:
   - 설정 파일이나 CLI `--bind <ADDR>` 입력을 `std::net::SocketAddr`로 파싱한다(DNS 호스트명 `localhost` 문자열조차 `/etc/hosts` 오염·IPv6 분기 방지를 위해 허용하지 않고 숫자 리터럴 `127.0.0.1:<PORT>`만 허용한다).
   - 아래 조건 중 하나라도 위반하면 `TcpListener::bind`를 호출하기 전에 즉시 `FatalBindError::NonLoopbackForbidden`으로 종료(`ExitCode::from(78)`)한다:
     - `SocketAddr::V4(v4)`가 아닌 경우 (`[::]:8081`, `[::1]:8081` 거부 — IPv4 루프백 단일 스택으로 공격 표면 축소)
     - `*v4.ip() != std::net::Ipv4Addr::new(127, 0, 0, 1)` (`0.0.0.0`, `127.0.0.2..=255`, `192.168.*`, `10.*`, `172.16..31.*`, 그리고 **Tailscale `100.64.0.0/10` 직접 바인딩까지 전부 거부** — TLS가 없는 평문 HTTP가 Tailnet 인터페이스에 직접 노출되는 것을 막는다)
     - `v4.port() == 8080` (`omx-digital-twin` 보호를 위해 명시 차단) 또는 `v4.port() < 1024`
3. **수락(Accept) 시 런타임 피어 검증**:
   - `listener.accept()` 직후 `peer_addr.ip() != IpAddr::V4(Ipv4Addr::LOCALHOST)`이면 HTTP 파서를 기동하지 않고 즉시 TCP 소켓을 `drop`하고 보안 경보 카운터(`non_loopback_peer_drops`)를 증가시킨다.

### 2.3 `tailscale serve` HTTPS 단일 경로 및 `Funnel` 영구 금지

1. **데스크톱 `tailscale serve` 구성 명령**:
   ```bash
   # MagicDNS + Let's Encrypt TLS 인증서를 tailscaled가 종단하고 루프백 127.0.0.1:8081로만 역프록시
   sudo tailscale serve --bg --https=443 http://127.0.0.1:8081
   sudo tailscale serve status
   ```
   - 외부 네트워크 및 Tailnet 상에서는 오직 `https://<TAILNET_HOST_FQDN>` (`TLS 1.2+` / `TLS 1.3`) 단일 경로만 열리며, Ubuntu `ufw`/`nftables`에 별도 인바운드 TCP 포트 개방이나 공유기 포트포워딩을 **0개**로 유지한다.
2. **`Tailscale Funnel` 영구 금지 (3중 잠금)**:
   - **정책 잠금 (Tailnet ACL)**: Tailnet ACL 정책에서 `새벽` 노드에 `funnel` nodeAttr을 부여하지 않는다.
   - **기동·주기 감사 (`FunnelGuard`, `30 s` 주기)**: `saebyeok-gateway` 기동 시 및 백그라운드 모니터 스레드(`30 s` 주기)가 `/usr/bin/tailscale serve status --json`(셸 경유 없이 `Command::new("/usr/bin/tailscale").args(["serve", "status", "--json"])`) 출력을 검사하여 `"AllowFunnel"` 키에 `true`가 단 1건이라도 존재하면 **즉시 게이트웨이를 `FunnelLatchedLockdown` 상태로 전환**하고 모든 요청(`GET /healthz` 제외)에 `503 Service Unavailable` (`error.code = "funnel_detected_lockdown"`)을 반환한다.
   - **인증 잠금**: Funnel 트래픽에도 의존하지 않도록 Tailscale이 주입하는 프록시 신원 헤더(`Tailscale-User-Login`, `Tailscale-User-Name`, `X-Forwarded-For`)는 **인증 수단으로 절대 신뢰하지 않는다**. 루프백 내 다른 비특권 프로세스가 `Tailscale-User-Login` 헤더를 위조해 `127.0.0.1:8081`에 보낼 수 있으므로, 모든 요청은 반드시 §3의 **기기별 Bearer 토큰**을 제시해야 한다. (감사 로그 기록 시에도 이메일 보존 금지 원칙에 따라 `Tailscale-User-Login` 원문은 절대 기록하지 않고 `sha256(val)[..4]` 8자 hex 지문만 남긴다.)

### 2.4 비상용(Break-Glass) OpenSSH `-L` 터널 규격

`tailscaled` 장애 또는 Tailscale 컨트롤 플레인 점검 시에만 Windows 노트북(`OpenSSH_for_Windows_9.5p2`)에서 아래 명령으로 루프백 대 루프백 암호화 터널을 수동 수립한다:

```powershell
ssh -F ~/.ssh/config -N -T `
  -o BatchMode=yes `
  -o ExitOnForwardFailure=yes `
  -o StrictHostKeyChecking=yes `
  -o UserKnownHostsFile=~/.ssh/known_hosts_saebyeok `
  -o ForwardAgent=no `
  -o ForwardX11=no `
  -o PermitLocalCommand=no `
  -o ClearAllForwardings=yes `
  -o ServerAliveInterval=15 `
  -o ServerAliveCountMax=3 `
  -L 127.0.0.1:18081:127.0.0.1:8081 `
  saebyeok-lan
```

- **노트북 측 노출 차단**: `-L 18081:...` 대신 반드시 `127.0.0.1:18081:127.0.0.1:8081`로 로컬 바인딩 주소를 명시하여 Windows 노트북이 연결된 공용 Wi-Fi LAN에 터널 포트가 노출되지 않게 한다.
- **동일 인증 적용**: SSH 터널로 진입한 트래픽도 게이트웨이 입장에서는 `127.0.0.1:8081` 연결이므로 Bearer 토큰 검증, `Host` 허용 목록(`127.0.0.1:18081`, `127.0.0.1:8081`), 바디 상한, Fail-Closed 정책이 **예외 없이 100% 동일하게 적용**된다.
- **자동 호스트 전환 금지**: `saebyeok-lan` 연결 실패 시 `~/.ssh/config`에 등록된 타 장비(`jetson`, `zemma-tc`, `nova-train`)로 자동 전환하지 않는다.

---

## 3. 기기별 Bearer 토큰 인증 및 권한 분리 스펙

### 3.1 토큰 구조, 엔트로피 및 1회 표시 원칙

1. **토큰 와이어 형식**:
   ```text
   sbk_<scope_tag>_<token_id_8hex>_<secret_64hex>
   ```
   - `<scope_tag>`: `inf` (`Scope::Infer`), `adm` (`Scope::Admin`) — 총 길이 `81 B` 고정 ASCII.
   - `<token_id_8hex>`: 공개 식별자 `4 B` (`8 hex`, 예: `a1b2c3d4`) — 로그·목록·개별 폐기 시 평문 비밀값 없이 대상을 특정하는 용도.
   - `<secret_64hex>`: `/dev/urandom`에서 `File::open("/dev/urandom")` → `read_exact(&mut [0u8; 32])`로 읽은 **순수 256-bit CSPRNG 난수**의 소문자 hex 인코딩.
   - **Fail-Closed 난수 보장**: `/dev/urandom` 열기 또는 `32 B` 읽기가 실패하면 시계·PID 기반 의사난수(`generate_nonce_16` 등)로 절대 폴백하지 않고 즉시 토큰 발급을 실패 처리한다.
2. **발급 시 1회 표시 (One-Time Display)**:
   - 토큰 생성은 데스크톱 로컬 CLI `saebyeokctl token issue --device <LABEL> --scope <infer|admin> [--ttl-days <1..365>]`로만 수행한다(원격 HTTP로 새 `Admin` 토큰을 생성하는 엔드포인트는 두지 않아 원격 권한 증식을 차단한다).
   - `<LABEL>`은 `^[a-z0-9][a-z0-9_-]{1,31}$` 정규식을 만족해야 하며(이메일 `@` 기호, 공백, Unicode Bidi 제어문자 전면 거부), 기기 단위(예: `win-laptop-orca`, `win-laptop-opic`, `rpi5-nova-l3`, `desktop-local-admin`)로 1개씩 개별 발급한다.
   - 발급 직후 전체 평문 토큰 문자열을 표준 출력에 **단 1회 출력**한 뒤 생성 버퍼를 `0u8`로 덮어쓰고, 디스크에는 **전체 토큰 문자열에 대한 `SHA-256` 다이제스트(`daehan_gate::crypto::sha256(full_token.as_bytes())`)**만 기록한다. 이후 어떤 명령이나 API로도 평문을 다시 조회할 수 없다.

### 3.2 해시 저장소 스키마 및 원자적 파일 무결성

- **저장 경로**: `/var/lib/saebyeok/auth/tokens.json` (사용자 서비스 구동 시 `$XDG_STATE_HOME/saebyeok/auth/tokens.json`).
- **파일시스템 권한 강제 (`daehan_gate::confinement` 재사용)**:
  - 부모 디렉터리 모드 `0700`, 파일 모드 `0600`, 소유자 `uid == geteuid()`, 심볼릭 링크(`S_ISLNK`) 및 하드링크(`nlink > 1`) 감지 시 **기동 즉시 Fail-Closed 거부(`GateError::ConfinementViolation`)**.
  - 갱신 절차: 같은 디렉터리에 `.tokens.json.tmp.<pid>`를 `0600`으로 생성 → 직렬화 기록 → `File::sync_all()` → `fs::rename` 원자적 교체 → `daehan_gate::confinement::sync_dir(parent_dir)` 호출.
- **레코드 스키마**:
  ```json
  {
    "schema_version": 1,
    "auth_epoch": 7,
    "tokens": [
      {
        "token_id": "a1b2c3d4",
        "device_label": "win-laptop-orca",
        "scope": "infer",
        "token_sha256": "<64_LOWERCASE_HEX_SHA256_DIGEST>",
        "created_unix_s": 1798590000,
        "expires_unix_s": 1806366000,
        "revoked_unix_s": null
      }
    ]
  }
  ```

### 3.3 상수시간 검증 알고리즘 및 브루트포스 방어

1. **인증 헤더 추출**:
   - 표준 경로: `Authorization: Bearer <RAW_TOKEN>` (선행 `Bearer ` 대소문자 구분 없이 단일 공백 구분, 앞뒤 여분 공백·제어문자 불허, 길이 정확히 `81 B`가 아니면 해시 계산 후 더미 비교 경로로 진입해 길이 오라클 완화).
   - Gemini 호환 라우트(`/v1beta/models/*`) 한정: `Authorization` 헤더가 없을 때 `x-goog-api-key: <RAW_TOKEN>`을 동일 검증기로 처리(`OPIC` PWA URL 교체 호환).
   - URL 쿼리 문자열(`?token=...`, `?api_key=...`)을 통한 토큰 전달은 로그·리퍼러 유출 방지를 위해 **영구 금지**한다(발견 시 `400 Bad Request`).
2. **조기 종료 없는 상수시간 전체 스캔 (`verify_bearer_token`)**:
   ```rust
   pub fn verify_bearer_token(
       store: &TokenStoreSnapshot,
       raw_token: &str,
       now_unix_s: u64,
   ) -> Result<AuthenticatedPrincipal, AuthError> {
       let candidate_digest: [u8; 32] = daehan_gate::crypto::sha256(raw_token.as_bytes());
       let mut matched_idx: Option<usize> = None;

       // 타이밍 부채널 방지를 위해 레코드 수(상한 MAX_TOKENS = 64) 전체를 조기 종료 없이 순회
       for (idx, rec) in store.tokens.iter().enumerate() {
           if daehan_gate::crypto::ct_eq_32(&candidate_digest, &rec.token_sha256) {
               matched_idx = Some(idx);
           }
       }

       let rec = matched_idx
           .map(|i| &store.tokens[i])
           .ok_or(AuthError::InvalidToken)?;

       if rec.revoked_unix_s.is_some() {
           return Err(AuthError::TokenRevoked);
       }
       if rec.expires_unix_s.is_some_and(|exp| now_unix_s >= exp) {
           return Err(AuthError::TokenExpired);
       }
       Ok(AuthenticatedPrincipal {
           token_id: rec.token_id,
           device_label: rec.device_label.clone(),
           scope: rec.scope,
           issued_epoch: store.auth_epoch,
       })
   }
   ```
3. **인증 실패 쓰로틀링 (`AuthFailureLimiter`)**:
   - 슬라이딩 `60 s` 윈도우 내 인증 실패(`401`)가 **10회** 누적되면 `300 s` 동안 신규 인증 시도를 해시 비교 전에 `429 Too Many Requests` (`Retry-After: 300`, `error.code = "auth_rate_limited"`)로 차단한다. (단, 이미 유효성이 확인될 정상 운영과 격리하기 위해 `(source_tag, token_id_prefix)` 버킷 및 전역 실패 상한 `30회/60s` 이중 버킷을 적용한다.)

### 3.4 추론(`Scope::Infer`) vs 관리(`Scope::Admin`) 권한 분리 매트릭스 및 즉시 폐기

`Scope::Infer`와 `Scope::Admin`은 **최소 권한 분리 원칙**을 따른다. 노트북의 코딩 에이전트(`Orca`, `Codex`, `Claude`), MCP 클라이언트, `OPIC` PWA, `NOVA` 로봇에는 오직 **`Scope::Infer`** 토큰만 배포한다.

| 엔드포인트 / 기능 | 무인증 | `Scope::Infer` | `Scope::Admin` | 비고 |
| :--- | :---: | :---: | :---: | :--- |
| `GET /healthz` (`?n=<nonce>` 포함) | **허용** | 허용 | 허용 | 민감 정보 `0`개, `< 1 ms` 생존·HMAC 응답 |
| `GET /readyz`, `GET /v1/models`, `GET /v1/runtime/status` | `401` | **허용** | **허용** | 모델·VRAM·온도·큐 조회 |
| `POST /v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/v1/embeddings` | `401` | **허용** | `403` | **관리 토큰으로 추론 호출 금지**(상호 배타 분리로 오배포 방지) |
| `POST /v1beta/models/*:generateContent`, `/v1/vision/ocr`, `/v1/audio/*`, `/v1/infer` | `401` | **허용** | `403` | 멀티모달·NOVA L3 추론 전용 |
| `POST /mcp` (Streamable HTTP MCP, 2차) | `401` | **허용** | `403` | 읽기/추론 도구 전용, `Origin` 검증 필수 |
| `GET /ui`, `GET /ui/events` (SSE 대시보드 읽기) | `401` | **허용** | **허용** | 상태 모니터링은 `Infer`/`Admin` 모두 가능 |
| `POST /v1/models/load`, `POST /v1/models/unload` | `401` | **`403`** | **허용** | 모델 스왑·언로드는 `Admin` 전용 |
| `POST /v1/runtime/lease`, `/v1/runtime/release`, `/v1/runtime/evict` | `401` | **`403`** | **허용** | `Auraji` 학습용 로컬 VRAM 임대·강제 Evict는 `Admin` 전용 |
| `GET /v1/admin/tokens`, `POST /v1/admin/tokens/{id}/revoke` | `401` | **`403`** | **허용** | 토큰 목록(해시 제외) 조회 및 개별 폐기 |
| `POST /v1/shutdown`, `POST /shutdown` (기존 `DAEHAN` 라우트) | **`404`** | **`404`** | **`404`** | **영구 제거** (`systemctl stop`으로만 제어) |

- **개별 즉시 폐기(`Revocation`)**: `saebyeokctl token revoke --id <token_id>` 또는 `POST /v1/admin/tokens/<token_id>/revoke` 실행 시 `revoked_unix_s` 기록 + `auth_epoch += 1` 원자 갱신이 즉시 일어나며, 현재 열려 있는 해당 `token_id`의 모든 활성 SSE 추론 스트림도 다음 틱(`<= 250 ms`)에서 즉시 취소(`CancelToken` 발화)된다.

---

## 4. Pre-Body 7단계 수문장: `Host`/`Origin`, 바디 상한, 큐 `429 Retry-After`

### 4.1 인증 전 본문 읽기 금지(`0-Byte Pre-Auth`) 실행 순서

`crates/daehanctl/src/openai_server.rs:766-808`의 기존 `헤더 읽기 → 바디 전체 읽기 → 라우팅` 순서를 폐기하고, 아래 **7단계 결정론적 파이프라인**을 순서대로 통과하기 전에는 소켓 수신 버퍼에서 본문 바이트를 읽지 않는다. 단계 `0..6` 중 어디서든 거부되면 해당 오류 응답에 `Connection: close`를 붙여 송신하고 즉시 `TcpStream`을 닫는다(Keep-Alive 연결 재사용을 통한 미독 바디 스머글링 원천 방지).

```text
[TCP Accept (127.0.0.1 확인)]
   │
   ▼ Stage 0: Bounded Head Read (타임아웃 5s, 요청줄 <=4KiB, 헤더 <=64개 / 총 <=32KiB; 초과 시 431)
   ▼ Stage 1: HTTP/1.1 프레이밍 검사 (Transfer-Encoding 존재 시 411, 중복 Host/CL 시 400)
   ▼ Stage 2: Host 정확 일치 검사 (허용 목록 외 421 Misdirected Request)
   ▼ Stage 3: Origin & Sec-Fetch-Site 정확 일치 검사 (불일치 시 403 Forbidden)
   ▼ Stage 4: Bearer 토큰 SHA-256 상수시간 인증 & 라우트 Scope 인가 (/healthz 외 실패 시 401/403)
   ▼ Stage 5: 라우트별 Content-Type & Content-Length 사전 상한 검사 (초과 시 413 Payload Too Large)
   ▼ Stage 6: 추론 큐 슬롯 / VRAM Lease / 온도(83°C) 선점 가드 (초과·잠금 시 429 Retry-After)
   │  (여기까지 요청 본문 0 Byte 읽음!)
   ▼ Stage 7: Bounded Body Read (정확히 Content-Length 바이트, 타임아웃 10s, JSON 깊이 <=32, 이미지 헤더 검증)
   ▼ 백엔드 실행 / daehan-gated Fail-Closed 연동
```

### 4.2 `Host` 및 `Origin` 정확 일치 검증 규격

1. **`Host` 정확 일치 (DNS Rebinding 차단, 실패 시 `421 Misdirected Request`)**:
   - HTTP/1.1 요청에 `Host` 헤더가 없거나 2개 이상이면 `400 Bad Request`를 반환한다.
   - `GatewaySecurityConfig.allowed_hosts`에 명시 등록된 ASCII 소문자 정규화 문자열과 **바이트 단위 정확 일치(`==`)**해야 한다(접미사 `.ts.net` 와일드카드 매칭 영구 금지).
   - 기본 허용 집합:
     - `"127.0.0.1:8081"` (로컬 직접 호출 및 `tailscale serve` 역프록시 기본 `Host`)
     - `"<CONFIGURED_TAILNET_FQDN>"` 및 `"<CONFIGURED_TAILNET_FQDN>:443"` (`tailscale serve`가 원본 `Host` 보존 시, `/etc/saebyeok/gateway.toml`에 단일 기기 FQDN 명시)
     - `"127.0.0.1:18081"` (비상용 SSH `-L` 포트 포워딩 프로필 활성 시)
   - 일치하지 않으면 즉시 **`421 Misdirected Request`** (`{"error":{"code":"invalid_host","message":"Host header is not in allowed_hosts"}}`)를 반환한다.

2. **`Origin` 및 `Sec-Fetch-Site` 정확 일치 (CSRF · 교차 출처 브라우저/MCP 공격 차단, 실패 시 `403 Forbidden`)**:
   - **규칙 A (`Origin` 헤더가 존재하는 모든 요청 — 브라우저, `/ui`, `OPIC` PWA, Streamable HTTP `/mcp`)**:
     - `Origin: null` (샌드박스 `iframe`, `file://`, `data:` URI 발원)은 무조건 **`403 Forbidden`**으로 거부한다.
     - `GatewaySecurityConfig.allowed_origins` 배열(와일드카드 `"*"` 설정 시 게이트웨이 기동 자체를 거부!)에 **스킴+호스트+포트까지 정확히 일치**하는 항목만 허용한다:
       - 기본값: `["https://<CONFIGURED_TAILNET_FQDN>", "http://127.0.0.1:8081", "http://127.0.0.1:18081"]` (PWA 연동이 필요할 때만 배포된 정적 PWA 단일 HTTPS 출처를 설정 파일에 명시 추가).
     - 불일치 시 즉시 **`403 Forbidden`** (`error.code = "origin_not_allowed"`)을 반환하며 어떠한 `Access-Control-Allow-*` 헤더도 붙이지 않는다.
   - **규칙 B (`Origin` 헤더가 없는 요청 — `curl`, `saebyeokctl`, `Codex`, `Claude Code` 등 비-브라우저 CLI)**:
     - 브라우저가 `Origin`을 생략한 교차 출처 내비게이션/폼 제출인지 판별하기 위해 `Sec-Fetch-Site` 헤더를 함께 검사한다: `Sec-Fetch-Site` 값이 존재하면서 `"same-origin"` 또는 `"none"`이 아니면(`"cross-site"`, `"same-site"`) 즉시 **`403 Forbidden`**으로 차단한다.
     - 쿠키 기반 세션 인증을 **영구 미지원**(오직 `Authorization: Bearer` 또는 `x-goog-api-key` 커스텀 헤더만 허용)하고, 모든 `POST` 라우트에 `Content-Type: application/json`(오디오 업로드 전용 라우트 제외)을 강제하므로 브라우저 Simple Request CSRF가 성립할 수 없다.
   - **규칙 C (Streamable HTTP `/mcp` 추가 가드)**:
     - MCP Streamable HTTP 명세에 따라 `POST /mcp`는 `Origin` 헤더가 존재할 때 허용 목록 정확 일치를 강제하며, `Accept` 및 `Content-Type: application/json`을 사전 검증한다.

### 4.3 라우트별 요청·이미지 바디 크기 상한 및 압축 폭탄(Decompression Bomb) 방어

1. **Stage 5 사전 `Content-Length` 상한표 (바디 읽기 전 `413 Payload Too Large` 판정)**:

   | 라우트 분류 | 대상 경로 | 허용 `Content-Type` | 최대 `Content-Length` |
   | :--- | :--- | :--- | :--- |
   | 무바디 조회·제어 | `GET *`, `POST /v1/models/unload`, `POST /v1/runtime/evict`, `POST /v1/admin/tokens/*/revoke` | (없음) | **`0 B`** (`> 0`이면 `400`/`413`) |
   | 런타임·모델 관리 | `POST /v1/models/load`, `POST /v1/runtime/{lease,release}` | `application/json` | **`16 KiB` (`16,384 B`)** |
   | Streamable HTTP MCP | `POST /mcp` | `application/json` | **`256 KiB` (`262,144 B`)** |
   | NOVA L3 초저지연 비전 | `POST /v1/infer` (`edge_protocol.py` 규격) | `application/json` | **`512 KiB` (`524,288 B`)** |
   | 텍스트 추론·임베딩 | `POST /v1/embeddings`, 텍스트 전용 `/v1/chat/completions` · `/v1/messages` · `/v1/responses` | `application/json` | **`1 MiB` (`1,048,576 B`)** (`image_url`/inline 이미지 미포함 시 파서 후단 재검증, HTTP 헤더 상한은 멀티모달 겸용 라우트에 한해 아래 `12 MiB` 적용) |
   | 멀티모달(비전·OCR·오디오) | 이미지 포함 `POST /v1/chat/completions` · `/v1/messages`, `POST /v1beta/models/*:generateContent`, `POST /v1/vision/ocr`, `POST /v1/audio/{transcriptions,evaluate}` | `application/json` (또는 오디오 한정 `multipart/form-data`) | **`12 MiB` (`12,582,912 B`)** |

2. **Stage 7 이미지·멀티모달 페이로드 심층 검증 (OOM 및 파서 취약점 차단)**:
   - **원격 이미지 URL 페치 영구 금지 (`SSRF` 원천 차단)**: `image_url.url` 필드에 `http://` 또는 `https://` 외부/내부 URL이 들어오면 게이트웨이가 대신 다운로드하지 않고 즉시 **`400 Bad Request` (`error.code = "remote_image_url_forbidden"`)**로 거부한다. 오직 인라인 `data:image/< subtype >;base64,<DATA>`만 허용한다.
   - **허용 이미지 포맷 화이트리스트**: `image/png`, `image/jpeg`, `image/webp` 3종만 허용한다. `image/svg+xml`(XML 엔티티 확장·스크립트), `image/gif`(다중 프레임 메모리 폭증), `image/tiff`는 즉시 `415 Unsupported Media Type`으로 거부한다.
   - **수량·바이트·해상도 하드 캡 (픽셀 디코딩 전 헤더 파싱)**:
     - 요청 1건당 최대 첨부 이미지 수: **`4장`** (`MAX_IMAGES_PER_REQUEST = 4`)
     - 단일 이미지 Base64 길이 상한: **`5,592,408 B`** → Base64 디코딩 직후 원본 바이너리 상한 **`4 MiB` (`4,194,304 B`)**
     - 전체 첨부 이미지 디코딩 합산 상한: **`8 MiB` (`8,388,608 B`)**
     - **매직 바이트 및 해상도 헤더 선검사 (`inspect_image_header_safe`)**: 전체 픽셀 버퍼를 할당하기 **전에** PNG `IHDR`(오프셋 `16..24`), JPEG `SOF0/SOF2` 마커, WebP `VP8 /VP8L/VP8X` 헤더에서 `(width, height)`를 먼저 읽어 `width == 0 || height == 0 || width > 4096 || height > 4096 || (width as u64 * height as u64) > 12_582_912` (`12 MP`, RGBA 기준 최대 `48 MiB` 픽셀 버퍼)이면 디코더 진입 전에 즉시 **`413 Payload Too Large` (`error.code = "image_dimensions_exceeded"`)**로 차단한다(10KB짜리 `65535x65535` PNG 압축 폭탄에 의한 `16 GiB` RAM OOM 100% 방어).

### 4.4 GPU 추론 큐 제어 및 `429 Retry-After` 규격

1. **연결 워커 풀과 GPU 추론 큐의 물리적 분리**:
   - HTTP 소켓 워커 상한 `MAX_HTTP_CONNECTIONS = 32`: `/healthz`, `/readyz`, `/v1/runtime/status`, 토큰 폐기 등 경량 제어 요청은 추론 큐가 가득 차 있어도 블로킹 없이 즉시 처리되어야 하므로, 제어 라우트용으로 최소 `8`개 연결 슬롯을 예약한다(`MAX_INFER_CONNECTIONS = 24`).
   - GPU 추론 스케줄러 (`InferenceAdmissionQueue`):
     - `MAX_ACTIVE_LLM_SLOTS = 1` (RTX 4070 SUPER 12GB 단일 카드 기준 기본 동시 실행 1건; NOVA L3 비전 `POST /v1/infer`는 별도 TensorRT 우선 스트림으로 격리)
     - `MAX_LLM_QUEUE_DEPTH = 4` (대기열 최대 4건; 총 인플라이트 `1 active + 4 queued = 5건`)
     - `QUEUE_WAIT_TIMEOUT_SECS = 45` (큐 진입 후 45초 내 실행 슬롯을 얻지 못하면 `503 queue_wait_timeout` 반환)
2. **큐 초과 및 자원 선점 시 `429 Too Many Requests` 응답 규격**:
   - Stage 6에서 `queued >= MAX_LLM_QUEUE_DEPTH`이거나, `Auraji` 강화학습이 배타적 VRAM 임대(`POST /v1/runtime/lease`, `priority = "exclusive_train"`)를 보유 중이거나, GPU 온도가 `>= 83°C` 서킷 브레이커 상태이면 **바디를 읽지 않고** 즉시 `429`를 반환한다.
   - **동적 `Retry-After` 초(정수) 산출식**:
     - 큐 포화(`queue_full`): `retry_after_s = ceil(((queued + 1) as f64 * ewma_infer_duration_ms) / 1000.0).clamp(2.0, 60.0) as u64` (초기 `ewma_infer_duration_ms = 4000.0`, α=`0.2` 지수이동평균 갱신)
     - 배타적 VRAM 임대 중(`vram_leased`): `retry_after_s = remaining_lease_secs.clamp(5, 300)`
     - 온도 스로틀(`thermal_throttle`): `retry_after_s = 15`
   - **HTTP 응답 와이어 포맷**:
     ```http
     HTTP/1.1 429 Too Many Requests
     Content-Type: application/json; charset=utf-8
     Retry-After: 8
     X-Saebyeok-Queue-Depth: 4
     X-Saebyeok-Queue-Cap: 4
     Cache-Control: no-store
     Connection: close

     {"error":{"code":"queue_full","category":"capacity","retryable":true,"retry_after_s":8,"queue_depth":4,"queue_cap":4,"message":"GPU inference queue is full (4/4); retry after 8s"}}
     ```
3. **중복 제출 방지 (`Idempotency-Key`)**:
   - 노트북 네트워크 순단 후 재시도 시 동일 생성 요청이 큐에 중복 적재되는 것을 막기 위해(`02_astra2_env.md` §3.5 반영), 클라이언트가 `Idempotency-Key: <16..64 ASCII>` 헤더를 보내면 인메모리 링(`TTL = 300 s`, 최대 `256` 엔트리, `(token_id, idempotency_key)` 복합 키)을 조회해:
     - 동일 키가 현재 `active` 또는 `queued` 상태이면 새 GPU 작업을 만들지 않고 **`409 Conflict` (`error.code = "duplicate_inflight_request"`, `job_id` 포함)**를 반환한다.

---

## 5. 상태 프로브 분리(`/healthz` vs `/readyz`) 및 SSE · 즉시 GPU 취소

### 5.1 `GET /healthz` — 무블로킹 생존 확인 & `?n=<nonce>` HMAC 정체 증명

1. **설계 목적**: (1) `systemd` / 노트북 `saebyeok doctor`가 게이트웨이 이벤트 루프 생존 여부를 `< 1 ms` 내에 확인하고, (2) 로컬 `127.0.0.1:8081` 또는 SSH 포워딩 포트(`127.0.0.1:18081`)를 다른 악성/오류 프로세스가 선점(Port Hijacking)하지 않았음을 암호학적으로 증명한다(`Beot` `proxy.py:132-167` 계승).
2. **키 관리**:
   - 데몬 전용 증명 키: `/var/lib/saebyeok/auth/health_hmac.key` (`0600`, `32 B` `/dev/urandom` 원시 키 또는 64자 hex). 노트북 `saebyeok doctor` 초기 페어링 시 이 키(또는 기기별 파생 검증 키)를 노트북 로컬 볼트에 등록한다.
3. **요청·응답 계약 (GPU/디스크/IPC I/O `0`회 보장)**:
   - **Case A (`GET /healthz` — 쿼리 없음)**:
     - 응답 `200 OK`: `{"status":"alive","service":"saebyeok-gateway","proto_version":1}`
   - **Case B (`GET /healthz?n=<NONCE>` — 챌린지 증명)**:
     - `<NONCE>` 검증: 길이 `32..=64` 바이트의 순수 ASCII hex(`0-9`, `a-f`, `A-F`)만 허용. 위반 또는 다른 쿼리 키 포함 시 **`400 Bad Request`** (`{"error":{"code":"invalid_nonce"}}`).
     - 도메인 분리 `HMAC-SHA256` 계산 (`daehan_gate::crypto::hmac_sha256` 사용):
       ```rust
       // 프리이미지: b"saebyeok-healthz-v1:" || nonce_lower_ascii.as_bytes()
       let mut msg = Vec::with_capacity(20 + nonce_lower.len());
       msg.extend_from_slice(b"saebyeok-healthz-v1:");
       msg.extend_from_slice(nonce_lower.as_bytes());
       let proof_hex = daehan_gate::crypto::to_hex(
           &daehan_gate::crypto::hmac_sha256(&state.health_hmac_key, &msg),
       );
       ```
     - 응답 `200 OK`:
       ```json
       {
         "status": "alive",
         "service": "saebyeok-gateway",
         "proto_version": 1,
         "nonce": "<ECHOED_LOWERCASE_NONCE>",
         "proof": "<64_LOWERCASE_HEX_HMAC_SHA256>"
       }
       ```

### 5.2 `GET /readyz` — 하드웨어 · 모델 · 큐 · 게이트 종합 준비 프로브

1. **인증 및 비차단 수집 원칙**:
   - 모델 ID, VRAM 사용량, 온도, 임대 주체 등 운영 텔레메트리를 포함하므로 **`Scope::Infer` 또는 `Scope::Admin` Bearer 토큰 인증이 필수**다(미인증 시 `401`).
   - 프로브 호출이 추론 스레드를 방해하거나 NVML 락에 묶이지 않도록, **E코어(`16..23`)에 핀닝된 백그라운드 텔레메트리 수집 스레드(`1 Hz` 주기)**가 NVML(`libnvidia-ml.so.1` 또는 `saebyeokd` 공유메모리 헤더), `daehan-gated` `PingStatus`, 큐 원자 카운터를 읽어 갱신한 `Arc<RwLock<TelemetrySnapshot>>` 스냅샷을 `< 1 ms`에 읽어 응답한다(스냅샷 갱신 시각이 `> 5 s` 지연되면 `stale_telemetry`로 판정해 Fail-Closed `503` 반환!).
2. **`200 OK` vs `503 Service Unavailable` 결정 규칙**:
   - 아래 6개 조건이 **모두 참(`true`)일 때만 HTTP `200 OK` (`"ready": true`)**를 반환하고, 하나라도 거짓이면 **HTTP `503 Service Unavailable` (`"ready": false`)**와 첫 번째 차단 사유(`reason`)를 반환한다:
     1. `telemetry_age_ms <= 5000` (모니터 스레드 생존; 위반 시 `reason = "stale_telemetry"`)
     2. `!funnel_lockdown` (`tailscale funnel` 미감지; 위반 시 `reason = "funnel_detected_lockdown"`)
     3. `gate_connected == true && !gate_latched_fault` (`daehan-gated` 정상; 위반 시 `reason = "gate_unreachable"`)
     4. `vram_lease_exclusive == false` (배타적 외부 학습 임대 없음; 위반 시 `reason = "vram_leased"`)
     5. `model_state == ModelState::Ready` (`Unloaded`/`Loading`/`Swapping`/`Fault` 아님; 위반 시 `reason = "model_loading"` 또는 `"model_unloaded"`)
     6. `gpu_temp_c < 83 && vram_free_mib >= 512 && queue_queued < queue_capacity` (온도 히스테리시스: `>= 83°C` 진입 시 트립, `<= 78°C` 하강 시 해제; 위반 시 `"thermal_throttle"` / `"vram_low"` / `"queue_full"`)
3. **`/readyz` 응답 JSON 스키마**:
   ```json
   {
     "ready": true,
     "reason": "ok",
     "model": {
       "id": "qwen4-35b-a3b-fp8",
       "state": "ready",
       "load_progress_pct": 100,
       "backend": "native_daehan"
     },
     "vram": {
       "total_mib": 12288,
       "used_mib": 8420,
       "free_mib": 3868,
       "min_headroom_mib": 512,
       "exclusive_lease_holder": null,
       "lease_remaining_s": 0
     },
     "thermal": {
       "gpu_temp_c": 62,
       "warn_c": 75,
       "trip_c": 83,
       "recover_c": 78,
       "throttled": false
     },
     "queue": {
       "active": 0,
       "queued": 0,
       "capacity": 4,
       "ewma_ttft_ms": 135,
       "ewma_infer_ms": 3420
     },
     "gate": {
       "connected": true,
       "latched_fault": false,
       "rollbacks_total": 0
     }
   }
   ```

### 5.3 SSE Keepalive 및 클라이언트 단절 시 즉시 GPU 생성 취소 (`< 50 ms` SLA)

1. **현행 문제(`openai_server.rs:963-1038`)**: 단일 스레드에서 `backend.infer_stream(&infer_req, &mut stream_cb)`가 블로킹으로 돌며 토큰이 생성될 때만 소켓에 `write_all`을 시도한다. 따라서 16K~32K 컨텍스트 Prefill 구간(`2~20 s`)이나 큐 대기 중에는 (a) keepalive 미송신으로 `tailscale serve` 또는 클라이언트 유휴 타임아웃이 발생하고, (b) 노트북 사용자가 생성 취소(`Ctrl+C` / 탭 닫기)로 TCP 연결을 끊어도 Prefill 전체가 끝날 때까지 GPU가 헛돌며 VRAM과 전력을 낭비한다.
2. **이중 루프(Socket Watcher + Engine Worker) 스트리밍 아키텍처**:
   - 요청당 `cancel_flag = Arc::new(AtomicBool::new(false))`와 유계 채널 `std::sync::mpsc::sync_channel::<StreamFrame>(32)`을 생성한다.
   - **SSE 응답 초기 헤더**:
     ```http
     HTTP/1.1 200 OK
     Content-Type: text/event-stream; charset=utf-8
     Cache-Control: no-cache, no-transform
     X-Accel-Buffering: no
     Connection: close
     ```
   - **소켓 전담 감시·송신 루프 (`250 ms` 틱)**:
     1. `stream.set_read_timeout(Some(Duration::from_millis(1)))` 또는 `nonblocking` 전환 후 매 `250 ms` 틱마다 `1 B` `peek`/`read`를 점검한다: HTTP/1.1 요청 바디 수신이 이미 끝났으므로:
        - `Ok(0)` (피어 TCP `FIN` 수신 = 클라이언트 연결 종료),
        - `Err(e)` (`ConnectionReset` / `BrokenPipe` 등, `WouldBlock`/`TimedOut` 제외),
        - `Ok(n > 0)` (비정상 파이프라이닝 바이트 유입 — 프로토콜 위반)
        중 하나라도 감지되면 **즉시 `cancel_flag.store(true, Ordering::Release)`를 기록하고 업스트림 취소 훅(`CancelHook::abort_now()`)을 호출**한다!
     2. 매 틱마다 토큰 저장소의 폐기 상태(`is_token_revoked(principal.token_id)`)와 전역 `shutdown_flag`를 확인해 참이면 즉시 동일하게 `cancel_flag`를 발화한다.
     3. 마지막 바이트 송신 후 **`15 s` (`SSE_KEEPALIVE_SECS = 15`)**가 경과하면 `: keepalive\n\n` SSE 주석 프레임을 `write_all` + `flush`한다(큐 대기 중에는 `: queue_pos=2\n\n` 주석 부가). 쓰기 실패 시 즉시 `cancel_flag`를 발화한다.
3. **백엔드별 `< 50 ms` 즉시 GPU 생성 취소 전파 명세**:
   - **백엔드 A — `NativeDaehanBackend` (`SharedIpcRing` `4 MiB` `MAP_SHARED`, `crates/daehand/src/ipc_ring.rs`)**:
     - 기존 청크 ACK 시점 취소(`StreamClientAction::Cancel` → `pack_state_epoch(next_ep, SlotState::Free, 1)`, `ipc_ring.rs:631, 1172`)는 유지하되, **무토큰 Prefill 구간 취소**를 위해 요청 슬롯 헤더의 예약 오프셋(`SLOT_OFF_CANCEL_EPOCH`, `AtomicU64`)에 현재 `req_epoch`를 비동기로 즉시 기록한다.
     - `saebyeokd` 추론 워커는 (i) Prefill 청크 루프(매 `256` 토큰 배치 경계, RTX 4070 SUPER 기준 `< 25 ms`) 및 (ii) Decode 매 토큰 `libcuda.so.1` PTX 커널 / P코어 `AVX2` VQ-LUT 디스패치 직전에 `req_slot.cancel_epoch.load(Ordering::Acquire) == req_epoch`를 확인한다.
     - 일치 즉시 현재 생성을 `BackendFinishReason::Cancelled`로 종료하고, 할당된 임시 KV 페이지와 `64 MiB` 탄력 VRAM 아레나 슬롯을 해제한 뒤 `daemon_recycle_req_slot(slot_idx, req_epoch)`(`ipc_ring.rs:1297`)로 슬롯을 `Free` 상태로 복귀시킨다.
   - **백엔드 B — 로컬 자식 프로세스 엔진 (`llama-server`, `127.0.0.1:<INTERNAL_PORT>`)**:
     - `CancelHook::abort_now()`가 해당 추론 슬롯의 루프백 업스트림 `TcpStream` 핸들에 대해 즉시 `upstream_sock.shutdown(std::net::Shutdown::Both)`를 호출한다. `llama-server`는 클라이언트 소켓 `FIN/RST`를 감지해 활성 슬롯의 다음 배치 스텝에서 생성을 중단하고 KV 슬롯을 유휴 풀로 반환한다.
4. **종료 코드 투명성**:
   - 서버 측 사유(VRAM 긴급 Evict 선점, 온도 `83°C` 트립, 토큰 실시간 폐기, 최대 생성 시간 초과)로 스트림이 중단되고 소켓이 아직 열려 있는 경우, `data: [DONE]`만 보내 정상 완료로 오인하게 만드는 대신 반드시 구조화된 종료 이벤트를 먼저 송신한다:
     ```text
     event: saebyeok.abort
     data: {"error":{"code":"evicted_for_vram_lease","retryable":true,"completion_tokens":142}}

     data: [DONE]
     ```

---

## 6. 장애 투명성 · 클라우드 자동 우회 금지 · 절전 방지 · `daehan-gated` Fail-Closed

### 6.1 클라우드 자동 우회 영구 금지 (코드 + 커널 2계층 봉쇄) 및 오류 분류표

1. **코드 계층 제거 (`Zero Cloud Code`)**:
   - `crates/daehanctl/src/openai_server.rs:48-50, 65-67, 432-447`의 `DaemonBackendMode::ExternalOpenAi`, `openai_endpoint`, `openai_api_key_env`, `ExternalOpenAiBackend` 연결 분기를 **완전 삭제**한다.
   - 대체 로컬 엔진 어댑터(`LocalLlamaServerBackend`)는 업스트림 주소 타입으로 원시 URL 문자열을 받지 않고 `LocalEngineEndpoint::LoopbackIpv4 { port: u16 }` 또는 `LocalEngineEndpoint::UnixSocket(PathBuf)` 닫힌 열거형만 받도록 타입 수준에서 외부 호스트 지정을 불가능하게 만든다.
   - 노트북 측 CLI(`saebyeokctl`) 및 MCP 어댑터(`saebyeok mcp`) 역시 `새벽` 연결 실패·타임아웃·`503`·`429` 수신 시 `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `GEMINI_API_KEY` 환경변수를 읽거나 클라우드 엔드포인트로 재전송하는 폴백 분기를 **단 1줄도 두지 않는다**.
2. **커널 계층 봉쇄 (`systemd` `cgroup/ebpf` 네트워크 격리)**:
   - `saebyeok-gateway.service`, `saebyeokd.service`, `daehan-gated.service` 유닛 파일에 모두 아래 커널 네트워크 필터를 강제 적용한다:
     ```ini
     IPAddressDeny=any
     IPAddressAllow=127.0.0.1/32
     ```
   - Linux 커널이 cgroup 내 모든 소켓의 비-루프백 `connect()`/`sendto()` 시스템콜을 `EPERM`으로 차단하므로, 의존성이나 설정 오타가 발생해도 사용자 프롬프트·코드·이미지가 외부 인터넷이나 클라우드 API로 전송될 확률은 **물리적으로 `0%`**다. (`tailscaled`와 `sshd`는 별도 시스템 서비스로 동작해 루프백 `127.0.0.1:8081`로만 트래픽을 전달하므로 원격 접속은 정상 작동한다.)
3. **결정론적 장애 투명성 매트릭스 (클라이언트 UX 분리 표시용)**:

   | HTTP 코드 | `error.code` | `retryable` | 발생 원인 및 클라이언트(`saebyeok doctor` / Orca) 표시 지침 |
   | :---: | :--- | :---: | :--- |
   | `401` | `auth_missing` / `auth_invalid` / `token_revoked` | `false` | 토큰 누락·불일치·폐기됨 → 토큰 재발급 안내 (재시도 금지) |
   | `403` | `insufficient_scope` / `origin_not_allowed` / `gate_policy_rejected` | `false` | 권한(`Infer` vs `Admin`)·출처·`daehan-gated` 정책 위반 |
   | `411` | `length_required` | `false` | `Transfer-Encoding` 사용 거부 → `Content-Length` 명시 필요 |
   | `413` | `payload_too_large` / `image_dimensions_exceeded` | `false` | 바디 또는 이미지 크기·해상도 상한 초과 |
   | `421` | `invalid_host` | `false` | `Host` 헤더 허용 목록 불일치 |
   | `429` | `queue_full` / `vram_leased` / `thermal_throttle` / `auth_rate_limited` | `true` | `Retry-After` 초 대기 후 선택적 재시도 (클라우드 우회 금지) |
   | `503` | `model_unloaded` / `model_loading` | `true` | 모델 미적재 또는 적재 중 (`load_progress_pct` 표시) |
   | `503` | `engine_oom_restarting` / `engine_unreachable` | `true` | `saebyeokd` / `llama-server` 재기동 중 (OOM 회수 포함) |
   | `503` | `gate_fail_closed` / `funnel_detected_lockdown` | `false` | `daehan-gated` 단절/롤백 실패 또는 Funnel 감지 안전 잠금 |

### 6.2 `systemd-inhibit` 절전 방지 및 3-데몬 OOM 생존 계층

1. **작업 중 절전 방지 (`systemd-inhibit` 통합 계약)**:
   - Ubuntu 데스크톱이 GUI 로그인 세션 또는 무인 유휴 상태일 때 `systemd-logind` 자동 절전(`suspend` / `idle`)으로 진입하면 Tailscale 세션과 CUDA 컨텍스트가 동결·파괴된다.
   - **서비스 레벨 래핑 (원격 대기 상시 가용 모드 — 기본값)**:
     - `saebyeok-gateway.service`의 `ExecStart`를 셸 호출 없이 `/usr/bin/systemd-inhibit` 절대 경로 직접 실행으로 구성한다:
       ```ini
       ExecStart=/usr/bin/systemd-inhibit \
         --what=sleep:idle:handle-lid-switch \
         --who=saebyeok-gateway \
         --why="SAEBYEOK remote inference gateway and VRAM lease active" \
         --mode=block \
         /usr/local/bin/saebyeok-gateway --config /etc/saebyeok/gateway.toml
       ```
   - **동적 작업 레벨 가드 (`ActiveJobInhibitGuard` — 전력 절약 온디맨드 모드 선택 시)**:
     - 평상시 유휴 절전을 허용하고 Wake-on-LAN으로 깨우는 운영 모드를 선택할 경우(`inhibit_mode = "on_active_work"`), `active_infer_count > 0 || model_loading || active_vram_lease || wal_tx_open` 조건이 참이 되는 순간 `Command::new("/usr/bin/systemd-inhibit").args(["--what=sleep:idle", "--who=saebyeok-job", "--why=Active GPU job", "--mode=block", "/usr/bin/cat"])` 자식 프로세스를 `stdin` 파이프 연결 상태로 스폰해 Inhibit FD를 유지하고, 모든 활성 작업 종료 후 `60 s` 유예 시간(`cooldown`)이 지나면 `stdin` 파이프를 닫아(`EOF` → `0` orphan PID, RAII `Drop` 보장) 절전 잠금을 깨끗이 해제한다.
2. **3-데몬 `systemd` 유닛 및 OOM 우선순위 불변식 (`systemd_contract.rs` 확장)**:
   - `crates/daehand/src/systemd_contract.rs:92-104`(`validate_dual_daemon_oom_priority`)를 3-데몬 엄격 부등식 검증으로 확장한다:
     $$\text{OOMScoreAdjust}(\texttt{daehan-gated}) = -200 \;<\; \text{OOMScoreAdjust}(\texttt{saebyeok-gateway}) = +100 \;<\; \text{OOMScoreAdjust}(\texttt{saebyeokd}) = +300$$
   - **이유**: 12GB VRAM / 31GiB RAM 한계 부근에서 커널 OOM Killer가 발동할 때 (1) 무거운 가중치·KV 버퍼를 쥔 `saebyeokd`(`+300`)가 가장 먼저 종료되어 메모리를 즉시 회수하고, (2) `saebyeok-gateway`(`+100`)는 살아남아 원격 노트북에 연결 끊김 대신 명확한 `503 engine_oom_restarting`을 반환하며 `saebyeokd` 재기동을 감독하고, (3) 트랜잭션 WAL 롤백 데몬인 `daehan-gated`(`-200`)는 최후까지 살아남아 미완료 파일 변이를 `< 240 ms` 내에 원상 복구한다.
   - **서비스 하드닝 공통 지시어 (`saebyeok-gateway.service`)**:
     ```ini
     [Unit]
     Description=SAEBYEOK Remote Security Inference Gateway (127.0.0.1:8081)
     Requires=daehan-gated.service
     After=network-online.target tailscaled.service daehan-gated.service
     StartLimitBurst=5
     StartLimitIntervalSec=60

     [Service]
     Type=notify
     User=saebyeok
     Group=saebyeok
     CPUAffinity=16-23
     OOMScoreAdjust=100
     TimeoutStartSec=30s
     WatchdogSec=15s
     Restart=on-failure
     RestartSec=2s
     LimitNOFILE=65536
     RuntimeDirectory=saebyeok-gateway
     RuntimeDirectoryMode=0700
     StateDirectory=saebyeok
     StateDirectoryMode=0700
     NoNewPrivileges=yes
     PrivateTmp=yes
     ProtectSystem=strict
     ProtectHome=yes
     RestrictAddressFamilies=AF_UNIX AF_INET
     IPAddressDeny=any
     IPAddressAllow=127.0.0.1/32
     ```
     *(주: `CPUAffinity=16-23`으로 HTTP 파싱·TLS 역프록시 I/O·SSE keepalive·텔레메트리 스레드를 `i7-13700K` E코어에 격리하여 P코어 `0,2,4,6,8,10,12,14`의 `AVX2` 추론 지터를 `0`으로 유지한다.)*

### 6.3 `daehan-gated` Fail-Closed 연동 프로토콜 (줄단위 결속)

`crates/daehan-gate` (`daehan-gated.rs`, `channel.rs`, `ipc_server.rs`, `taint.rs`, `journal.rs`)의 Ring-3 격리 보증을 원격 게이트웨이와 빈틈없이 결합하기 위해 다음 6개 규칙을 강제한다.

1. **`Best-Effort` 완전 폐기 및 기동 시 핸드셰이크 (`solace_bridge.rs:483-553` 교정)**:
   - 게이트웨이 기동 시 `gate_agent_sock`(기본 `/run/daehan-gate/agent.sock`)이 반드시 존재해야 하며, `GateSocketClient::connect_agent(&sock, Duration::from_millis(500))`로 `GateRpcRequest::PingStatus`(`DHG1` 매직 + `CRC32C` 프레임, `ipc_server.rs:38-51, 103`) 왕복 검증에 성공한 뒤에만 `127.0.0.1:8081` 리스너를 열고 `sd_notify_state("READY=1")`을 송신한다.
   - 프로덕션 바이너리/유닛에서 `--sim` 또는 `prefer_sim: true` 플래그가 전달되면 기동을 즉시 거부한다(단위 시험 격리용 `--dev-sim-ephemeral`과 분리).
2. **물리 소켓 분리 엄수 (`channel.rs:6-17, 32-65`)**:
   - `saebyeok-gateway` 서비스 계정(`saebyeok`)은 오직 `/run/daehan-gate/agent.sock` (`ChannelKind::AgentSock`)에만 소켓 접근 ACL을 가진다.
   - `/run/daehan-gate/approve.sock` (`ChannelKind::ApproveSock`, `0600`)은 로컬 콘솔 운영자 계정(`saebyeokctl gate-approve`) 전용으로 물리 분리한다. 원격 HTTP API에는 `approve.sock`을 대리 호출하는 라우트를 **절대 만들지 않는다**(원격 토큰 탈취자가 스스로 `Tier 2`/`Tier 3` 승인을 완결하는 경로 원천 봉쇄).
3. **원격 세션 무조건 `TaintTag::Tainted` 진입 (`taint.rs:72`)**:
   - `saebyeok-gateway`를 통해 들어온 모든 HTTP/MCP/에이전트 요청은 외부 네트워크 입력을 포함하므로 세션 생성 시점에 **단조 오염 격자(`Clean -> Tainted`)의 `TaintTag::Tainted` (`TaintSource::RemoteGateway`)로 즉시 고정**된다.
   - 따라서 원격 요청 중 부작용이 없는 순수 텍스트/비전/임베딩 추론(`Tier 0`)은 즉시 수행되지만, 파일 변이(`FileMutationOp`), 닫힌 명령 실행(`SafeExecSpec`), 또는 `#[cfg(feature = "desktop-motor")]` 활성 시 GUI 모터 조작(`GuiMotorSpec`) 등 `Tier 2`/`Tier 3` 액션이 요청되면 `daehan-gated`가 자동으로 실행을 보류하고 `GateOutcome::PendingApproval(PendingApproval { challenge_nonce, action_sha256, expires_mono_ms, .. })`를 반환한다. 게이트웨이는 이를 `409 Conflict` (`error.code = "local_operator_approval_required"`, `challenge_nonce` 표시)로 응답하며 로컬 운영자가 `approve.sock`에서 `HMAC-SHA256` 서명 승인하기 전까지 **단 1건도 실행되지 않는다**.
4. **`desktop-motor` 기본 비활성화 (`Cargo` Feature Gate)**:
   - 기본 헤드리스 빌드(`default = []`)에서는 `VirtWayland`/`SharedPrimary`/`evdev` 모터 라우트(`/v1/solace/actuate` 등)가 컴파일 타임에 제외되거나 고정 `501 Not Implemented` (`error.code = "desktop_motor_disabled"`)를 반환한다.
5. **런타임 RPC 오류 = 100% 실행 차단 (Strict Fail-Closed)**:
   - 부작용 수반 요청 처리 중 `daehan-gated`에 대한 `GateSocketClient` 연결 실패, `500 ms` 응답 타임아웃, `DHG1` `CRC32C` 프레임 무결성 불일치, `GateError::{PermissionDenied, InvalidCfg, BidiOrControlChar, ConfinementViolation, NoSpace, QuotaExceeded, JournalError}` 중 어느 하나라도 발생하면 **절대 로컬 인메모리 실행으로 우회하지 않고** 즉시 작업을 중단한 뒤 `503` (`gate_fail_closed`) 또는 `403` (`gate_policy_rejected`)을 반환한다.
6. **`< 240 ms` 원자적 롤백 & `LatchedFault` 안전 잠금**:
   - 게이트 통과 후 실행 단계에서 사후 검증 실패(`exit_code != 0` 등) 또는 클라이언트 스트림 단절 취소 발생 시 즉시 `GateRpcRequest::EvaluateAndRollback`을 호출하여 **`< 240 ms`(`ATOMIC_ROLLBACK_SLA_MS`) 이내**에 임시 자식 프로세스 트리와 `TxJournal` WAL Pre-image(SHA-256 패리티 검증 포함)를 원상 복구한다.
   - 만약 `EvaluateAndRollback` 응답이 실패하거나 Pre-image SHA-256 불일치가 보고되면, 게이트웨이는 즉시 `gate_latched_fault = true`를 원자적으로 래치하여 로컬 운영자가 상태를 점검·해제하기 전까지 모든 변이·도구 요청을 `503`으로 잠근다.

---

## 7. 감사 로깅 · 가정과 한계 · M2 검증 오라클 (DoD)

### 7.1 프롬프트 무저장 & 무비밀 감사 로깅 (`Zero-Secret Audit Log`)

- **기본 프롬프트·응답 본문 무저장**: 개인 코드·문서 보호를 위해 프롬프트 원문, 첨부 이미지 바이트, 모델 출력 본문은 디스크 로그에 기록하지 않는다.
- **구조화 감사 이벤트 레코드** (`/var/log/saebyeok/gateway-audit.jsonl`, `0600`):
  - 기록 항목: `ts_unix_ms`, `req_id`, `token_id` (`8hex` 공개 ID만, 토큰 원문/전체 해시 금지), `device_label`, `scope`, `method`, `path`, `status_code`, `error_code`, `queue_wait_ms`, `ttft_ms`, `total_ms`, `prompt_tokens`, `completion_tokens`, `cancelled_by_client`, `gate_tx_id`.
  - **오류 메시지 스크러빙**: 내부 예외 문자열을 로그나 HTTP 오류 JSON으로 내보내기 전에 `sbk_[a-z]+_[0-9a-f]{8}_[0-9a-f]{64}`, `Bearer [^\s"]+`, 이메일 패턴(`[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+`)을 정적 스캐너로 마스킹(`[REDACTED]`)한다.

### 7.2 설계 가정 및 한계 (Assumptions & Limitations)

1. **가정 (Assumptions)**:
   - 데스크톱 `새벽`과 Windows 노트북 모두 동일 본인 소유의 Tailnet에 가입되어 있으며 `tailscaled 1.106.6+` 데몬이 정상 구동 중이다.
   - 데스크톱 커널(Ubuntu 24.04+, Linux `6.8+`)이 `systemd` `cgroup v2` BPF `IPAddressDeny`/`IPAddressAllow`, `Landlock` ABI, `openat2`를 지원한다.
   - `BlackBuddle/DAEHAN` 소스가 M0 단계에서 `/home/young/orca/projects/saebyeok`에 반입되어 `daehan-gate`의 순수 Rust `crypto`/`channel`/`ipc_server` 모듈을 그대로 링크할 수 있다.
2. **한계 (Limitations)**:
   - **동일 OS 계정 내 로컬 프로세스 위협**: 데스크톱의 동일 UNIX 사용자(`young` 또는 `saebyeok`과 같은 UID)로 실행되는 악성 로컬 프로세스는 파일시스템 권한을 공유할 수 있다(`04_opus2_arch.md` §2.3과 동일). 이를 완화하기 위해 `saebyeok-gateway`와 `daehan-gated`는 전용 시스템 계정 분리 배포를 권장한다.
   - **Prefill 취소 입도**: CUDA PTX 단일 행렬곱 커널 실행 도중에는 GPU 하드웨어 선점 대신 청크 배치 경계(`256` 토큰 단위)에서 취소 플래그를 검사하므로, 극단적 대형 배치에서는 취소 지연이 수 밀리초~최대 `50 ms` 발생할 수 있다(단일 거대 프롬프트 일괄 실행을 금지하고 `256` 토큰 청크 Prefill을 강제해 `< 50 ms` SLA를 달성한다).
   - **Wake-on-LAN 하드웨어 미확인**: 데스크톱 메인보드 BIOS/NIC의 WoL 지원 여부는 아직 실기 미확인(`[미확인]`)이므로, 기본 운영은 `systemd-inhibit`로 활성/대기 중 자동 절전 진입 자체를 차단하는 방식을 정본으로 삼는다.

### 7.3 M2 완료 기준 및 결정론적 검증 오라클 (DoD)

M2 게이트웨이 구현 완료 시 아래 10개 자동화 통합 시험(`cargo test --release` + `e2_remote_gateway_security`)이 **100% 통과(실패 `0`건)**해야 한다:

1. **비-루프백 바인딩 차단**: `--bind 0.0.0.0:8081`, `--bind 192.168.0.10:8081`, `--bind 100.64.0.1:8081`, `--bind 127.0.0.1:8080` 기동 시 모두 종료 코드 `!= 0`으로 즉시 거부되는가?
2. **외부 포트 노출 `0`개**: `ss -tulpn` 검사 시 게이트웨이 PID가 오직 `127.0.0.1:8081` 소켓 1개만 리스닝하고 외부 인터페이스 리스닝이 `0`개인가?
3. **`0-Byte Pre-Auth` 증명**: 미인증(`401`), 잘못된 `Host`(`421`), 잘못된 `Origin`(`403`), `Transfer-Encoding: chunked`(`411`), 초과 `Content-Length`(`413`) 요청에 `10 MiB` 페이로드를 뒤따라 보낼 때, 서버가 바디 스트림을 `0 B` 읽고 응답 직후 연결을 닫는가(단위 시험 커스텀 `Read` 카운터 `bytes_read_from_body == 0` 검증)?
4. **권한 분리 & 즉시 폐기**: `Scope::Infer` 토큰으로 `POST /v1/models/unload` 또는 `POST /v1/runtime/evict` 호출 시 `403`이 반환되고, `Scope::Admin` 토큰으로 `POST /v1/chat/completions` 호출 시 `403`이 반환되며, 토큰 폐기 후 `<= 250 ms` 내에 진행 중인 SSE 스트림이 종료되고 재호출 시 `401`이 반환되는가?
5. **이미지 압축 폭탄 차단**: `12 KB` 크기의 조작된 `16384x16384` PNG 헤더 Base64 전송 시 픽셀 메모리 할당 전에 `413 image_dimensions_exceeded`로 즉시 거부되는가?
6. **큐 초과 `429 Retry-After`**: 동시 `1 active + 4 queued` 점유 상태에서 6번째 추론 요청 전송 시 바디 읽기 전 `429 Too Many Requests`와 정수 `Retry-After` 헤더(`>= 2`)가 반환되는가?
7. **`/healthz` HMAC vs `/readyz` 분리**: `GET /healthz?n=0123456789abcdef0123456789abcdef`가 올바른 `HMAC-SHA256` `proof`를 `< 5 ms`에 반환하고, 모델 언로드 또는 VRAM 배타 임대 중 `/healthz`는 `200`, `/readyz`는 `503`(`reason` 일치)을 반환하는가?
8. **SSE Keepalive & `< 50 ms` 단절 취소**: 느린 스트리밍 백엔드에서 `15 s` 유휴 시 `: keepalive` 프레임이 수신되고, 클라이언트가 TCP 소켓을 `close()`한 시점부터 백엔드 `cancel_flag == true` 도달 및 IPC 슬롯 `Free` 회수까지 경과 시간이 `< 50 ms`인가?
9. **클라우드 우회 `0%` 보장**: 백엔드 강제 종료 상태에서 요청 시 `503 engine_unreachable`만 반환하고 외부 DNS/TCP 송신 시도가 `0`건이며 `systemd` `IPAddressDeny=any` 하에서 정상 구동되는가?
10. **`daehan-gated` Fail-Closed**: `daehan-gated` 프로세스를 중지(`agent.sock` 응답 불가)한 상태에서 부작용/도구 경로 호출 시 Best-effort 통과 `0`건, `100%` `503 gate_fail_closed`로 차단되는가?
