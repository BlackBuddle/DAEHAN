# 새벽(SAEBYEOK) 상세 스펙 02 — Agent CLI · MCP · Orca 직결(OpenCode2/Pi/ACP) · Doctor 진단

> **문서 위치**: `/home/young/orca/projects/saebyeok/docs/specs/02_AGENT_CLI_MCP_ACP.md`
> **상위 정본**: [`PLAN.md`](../../PLAN.md) · [`docs/결정_기록.md`](../결정_기록.md) · [`docs/함정_기록.md`](../함정_기록.md)
> **대상 크레이트**: `crates/saebyeokctl` (바이너리 `saebyeokctl`, 심볼릭 별칭 `saebyeok` · `sb`) 및 `crates/saebyeok-gateway` (`/mcp` Streamable HTTP 엔드포인트)
> **대상 환경**: Ubuntu 24.04+ Linux 전용 · `NVIDIA RTX 4070 SUPER 12GB` · `Intel Core i7-13700K` (P코어 `0..15`, E코어 `16..23`, `AVX2`) · `31GiB RAM`

---

## 0. 결론 · 근거 · 가정 · 한계

### 0.1 핵심 설계 결론

1. **단일 Pure-Rust 제어 바이너리(`saebyeokctl` / 심볼릭 링크 `saebyeok`) 통합**:
   - `saebyeok agent`, `saebyeok mcp`, `saebyeokctl connect`(`saebyeok connect` 동일 동작), `saebyeok acp`, `saebyeok doctor` 5개 인터페이스를 단일 정적 바이너리로 통합한다.
   - 모든 CLI/브로커 프로세스는 시작 직후 `sched_setaffinity`로 **E코어(`16..23`)**에 고정하여 `saebyeokd` 추론 엔진이 독점하는 **P코어 물리 코어(`0,2,4,6,8,10,12,14`)**의 `AVX2` VQ-LUT 연산 및 GPU 커널 스케줄링을 간섭하지 않는다.
2. **무수정 생태계 편입(`saebyeok agent`) + Fail-Closed Linux 커널 샌드박스**:
   - `Beot`(`beot-agent` / `review_run.py`), `clew`(`clew-evolve` `deep_cli.rs`), `Auraji`(`auraji-agent` 5중 예산 집행기)가 요구하는 서브프로세스 플래그(`-p`, `--output-format text|json|stream-json`, `--json-schema`, `--output-schema`, `--mcp-config`, `--strict-mcp-config`, `--sandbox read-only`)를 100% 수용한다.
   - `Auraji VER2`의 Linux 실행 블로커였던 비특권 네임스페이스(`CLONE_NEWUSER|NEWNS|NEWPID|NEWIPC|NEWNET`) + `Landlock` + `seccomp-bpf` + `cgroup v2`(`MemoryMax=2G`, `PidsMax=256`) 격리를 실구현하며, 격리 불가 시 비격리 폴백 없이 즉시 실패(`exit 77`, Fail-Closed)한다.
3. **256 KiB 하드 프레이밍 가드 기반 로컬 MCP 서버(`saebyeok mcp`)**:
   - 1차 `stdio` NDJSON 및 2차 Streamable HTTP(`127.0.0.1:8081/mcp`, `Host`/`Origin` 엄격 검증 + 인증 전 바디 읽기 금지)를 지원한다.
   - JSON 파서 진입 전 원시 바이트 단계에서 **`262,144 B` (256 KiB)** 초과 프레임을 영구 차단(`poisoned = true`)하고, `saebyeok_summarize`, `saebyeok_review_local`, `saebyeok_korean_polish`, `saebyeok_vision_ocr`, `saebyeok_embed_query` 5종 도구를 노출한다.
4. **2단계 Orca UI 로컬 에이전트 선택 연동 (`connect` → `acp`)**:
   - **1단계(M2)**: `saebyeokctl connect`가 `~/.config/opencode/opencode.json`(`opencode2`) 및 `~/.pi/agent/models.json`(`pi`)에 로컬 `saebyeok` 프로바이더(`http://127.0.0.1:8081/v1`)를 미리보기(`--dry-run`) 후 원자적 병합(`--apply`)으로 등록하여 Orca UI 모델 선택기에 즉시 노출한다.
   - **2단계(M4)**: `saebyeok acp`가 Agent Client Protocol(stdio JSON-RPC 2.0)을 직접 구현해 IDE/Orca와 세션 생명주기, 실시간 스트리밍(`session/update`), 사람 승인 게이트(`session/request_permission`), `< 50 ms` GPU 생성 즉시 취소(`session/cancel`)를 직결한다.
5. **1줄 요약 + 결정론적 12-프로브 진단(`saebyeok doctor`)**:
   - 데스크톱과 원격 노트북 양쪽에서 단일 명령으로 포트 충돌(`8080` vs `8081`), `0.0.0.0`/Funnel 노출 여부, HMAC 헬스체크, VRAM/Lease 상태, `chrony` 시계 오차(`< 10 ms`), 커널 샌드박스, `/usr/bin/orca` 스크린리더 충돌 여부를 3초 이내에 판정한다.

### 0.2 설계 근거 (`E1` 코드 · 아키텍처 감사 매핑)

| 설계 결정 | 직접 근거 (`docs/design_input/reports/06`, `07`, `PLAN.md`) |
| :--- | :--- |
| SDK가 아닌 CLI 서브프로세스 + JSON Schema 하네스 우선 제공 | 7개 핵심 저장소에서 로컬 LLM/OpenAI SDK 직접 import는 `0건`이며, `Beot`·`clew`·`Auraji` 3종 모두 격리 CLI 스폰 + MCP + `--json-schema`/`stream-json` 구조를 사용함 (`07` §0.1, §1.2) |
| 게이트웨이 포트 `127.0.0.1:8081` 및 Unix 소켓 병행 | 기존 `omx-digital-twin.service`가 `127.0.0.1:8080`을 점유 중이므로 `8081`로 분리 확정 (`PLAN.md` §2.2, `함정_기록.md`); 동일 호스트 IPC는 `/run/user/$UID/saebyeok.sock`으로 TCP 오버헤드 제거 |
| JSON 파싱 전 `256 KiB` 프레임 차단 & AGY `8,800 B` 응답 캡 | `Auraji` `ver2/crates/auraji-mcp/src/framing.rs:11-128` (`MAX_MCP_FRAME_BYTES = 256 KiB`, 초과 시 `poisoned = true`), `Beot` `protocol.rs:10-14`, `clew-sh` `main.rs:137,168` (`8,800 B` / `16,384 B` 출력 캡) |
| `total_cost_usd: 0.0` 단조 불변식 & 5중 예산 집행기 | `Auraji` `ver2/crates/auraji-agent/src/budget/enforcer.rs:43-405` 및 `stream_usage.rs:33-209`가 무인 실행 시 비용·턴 제어 미지원 어댑터(`UnattendedBudgetControlUnsupported`)와 비용 역전(`ConflictingCostReport`)을 거부함 |
| bare `orca` 호출 영구 금지 (`ORCA_CLI_COMMAND` → `orca-ide`) | Linux에서 `/usr/bin/orca`는 GNOME 스크린 리더이므로 단독 호출 시 에이전트 자동화가 멈춤 (`06` §1.1, `함정_기록.md`) |
| 클라우드 자동 폴백 전면 금지 & VRAM Lease 명시 오류 반환 | `Auraji` RL 학습(`tasks/*/train.py`) 또는 Gazebo가 12GB VRAM을 임대 중일 때 민감 코드·과제가 외부 클라우드로 유출되지 않도록 명시적 `VRAM_LEASED` 상태만 반환 (`00_README_SUMMARY.md` §4.2, `06` §3.1) |

### 0.3 명시적 가정 (Assumptions)

1. **커널 및 OS 기능**: 대상 데스크톱은 Ubuntu 24.04 LTS 이상(Linux 커널 `>= 6.8`)으로 `Landlock ABI >= v3`, `seccomp-bpf`, `cgroup v2` unified hierarchy(`/sys/fs/cgroup/user.slice`), `AF_UNIX` `SO_PEERCRED`를 기본 제공한다.
2. **추론 백엔드 결합**: `saebyeokctl` 자체에는 모델 가중치나 CUDA 컨텍스트를 적재하지 않으며, 모든 추론·임베딩·비전 연산은 로컬 `saebyeokd` / `saebyeok-gateway`(`unix:///run/user/$UID/saebyeok.sock` 우선, 폴백 `http://127.0.0.1:8081`)에 위임한다.
3. **사전 설치 에이전트 환경**: 1단계 Orca UI 연동 대상인 `opencode2`(`~/.config/opencode/opencode.json`) 또는 `pi`(`~/.pi/agent/models.json`) 중 최소 1종이 사용자 계정에 설치되어 있거나 설치될 예정이다(미설치 시 `saebyeokctl connect`는 빈 디렉터리를 임의 생성하지 않고 `SKIPPED_NOT_INSTALLED`로 보고한다).
4. **원격 노트북 연결 경로**: 원격 Windows/Linux 노트북에서 `saebyeok doctor --role laptop` 또는 HTTP MCP를 호출할 때는 `tailscale serve` HTTPS 역프록시(또는 비상용 `ssh -L 8081:127.0.0.1:8081`) 단일 경로만 사용한다.

### 0.4 한계 및 비목표 (Limitations & Non-Goals)

1. **12GB VRAM 물리 한계**: `RTX 4070 SUPER 12GB`에서 `14B Q4_K_M` 리뷰 모델(`~9.5 GiB`)과 `Auraji` SAC 강화학습(`3~8 GiB`) 또는 고정밀 VLM은 동시 GPU 상주가 불가능하다. 임대(Lease) 중 GPU 전용 도구(`saebyeok_review_local`) 호출은 대기열 타임아웃 후 `75`(`EX_TEMPFAIL` / `VRAM_LEASED`)로 즉시 실패하며 CPU 추론으로 무리하게 `14B`를 돌리지 않는다(단, `fast_cpu` OCR과 CPU 임베딩은 무중단 동작).
2. **256 KiB MCP 인라인 이미지 한계**: MCP 프레임 상한(`262,144 B`) 불변식 때문에 고해상도 슬라이드 원본 PNG(수 MiB)를 Base64로 `saebyeok_vision_ocr`에 인라인 전송할 수 없다. 고해상도 이미지는 반드시 로컬 파일 경로(`image_path`) 또는 POSIX 공유메모리 식별자(`shm_name`)로 전달해야 하며, `image_base64`는 `<= 180 KiB`(디코딩 전 문자열 길이 `184,320 B`) 크롭 영역에만 허용한다.
3. **Ubuntu 24.04 AppArmor `userns` 기본 정책**: Ubuntu 24.04는 `kernel.apparmor_restrict_unprivileged_userns=1`이 기본값이므로, `/etc/apparmor.d/saebyeokctl` 프로필(`userns,`)이 배포되기 전에는 `--sandbox`가 Fail-Closed(`exit 77`)로 차단된다. 이를 우회하기 위해 샌드박스를 자동 해제하는 코드는 절대 넣지 않으며, 패키지 설치 스크립트와 `saebyeok doctor`가 AppArmor 프로필 상태를 명시적으로 검증한다.
4. **비목표**: Windows/macOS 포팅, 다중 사용자 계정 격리(`Beot` 영역), 클라우드 LLM 프록시 라우팅, `/cmd_vel*` ROS 2 제어 토픽 발행은 영구 비목표다.

---

## 1. 크레이트 모듈 구조 및 줄 단위 책임 경계 (`crates/saebyeokctl`)

단방향 의존성 규칙(**`L0 schema/scrubber` → `L1 ipc/sandbox/framing` → `L2 subcommands` → `L3 bin main`**)을 강제하며 역방향 참조를 `cargo xtask layers`로 차단한다. 각 파일은 단일 책임만 가지며 파일당 최대 450줄을 넘기지 않는다.

```text
crates/saebyeokctl/
├── Cargo.toml                        # Linux 전용 의존성 (libc, nix/rustix 허용 시 또는 daehan-gate syscall 직결)
└── src/
    ├── main.rs                       # [L3, ~110줄] E코어(16..23) 핀닝, argv[0](`saebyeok`|`sb`|`saebyeokctl`) 디스패치, 종료 코드 매핑
    ├── contract/                     # [L0] 순수 스키마 · 검증기 · 스크러버 (I/O 없음)
    │   ├── mod.rs                    # [~40줄] 공개 타입 재수출
    │   ├── cli_args.rs               # [~260줄] agent/mcp/connect/acp/doctor 플래그 파서 및 정규식 검증(MODEL_ID_RE)
    │   ├── json_schema_guard.rs      # [~220줄] JSON Schema Draft 2020-12/Draft-07 정적 검증 및 GBNF 변환 요청 페이로드 조립
    │   ├── scrubber.rs               # [~240줄] 256B 슬라이딩 윈도우 비밀값·이메일 마스킹(StreamScrubber) 및 <untrusted_data> 래퍼
    │   └── zero_secret.rs            # [~160줄] .mcp.json / opencode.json / models.json 평문 토큰·이메일 혼입 정적 차단기
    ├── runtime/                      # [L1] 로컬 IPC · 샌드박스 · 프레이밍 · 예산 미터
    │   ├── gateway_client.rs         # [~320줄] Unix 소켓(/run/user/$UID/saebyeok.sock) 1순위 + HTTP(127.0.0.1:8081) SSE 스트림 클라이언트
    │   ├── budget_meter.rs           # [~230줄] 5중 예산 집행기(4MiB/8MiB OutputMeter, 턴<=64, 벽시계 타이머, 단조 0.0 USD 원장)
    │   ├── framing_256k.rs           # [~190줄] BoundedFrameReader(262,144B 파싱 전 차단 + poisoned 래치) 및 UTF-8 안전 응답 절단기
    │   ├── linux_sandbox.rs          # [~420줄] CLONE_NEWUSER|NEWNS|NEWPID|NEWIPC|NEWNET + pivot_root(ro) + cgroup v2 + Landlock + seccomp-bpf
    │   └── orca_resolver.rs          # [~130줄] ORCA_CLI_COMMAND -> shim -> orca-ide 탐색 및 /usr/bin/orca 스크린리더 차단기
    └── commands/                     # [L2] 5대 서브커맨드 구현체
        ├── agent_cmd.rs              # [~390줄] `saebyeok agent` 루프, MCP 클라이언트 브리지, text|json|stream-json 출력기
        ├── mcp_cmd.rs                # [~360줄] `saebyeok mcp` stdio 루프 & `saebyeok-gateway` 공용 HTTP /mcp 핸들러 진입점
        ├── mcp_tools.rs              # [~440줄] 5대 MCP 도구(summarize, review_local, korean_polish, vision_ocr, embed_query) 실행기
        ├── connect_cmd.rs            # [~340줄] `saebyeokctl connect` opencode2/pi/codex/clew 미리보기·백업·원자적 병합·복원
        ├── acp_cmd.rs                # [~430줄] `saebyeok acp` stdio JSON-RPC 2.0 상태머신, session/cancel GPU 즉시 취소, permission 게이트
        └── doctor_cmd.rs             # [~410줄] `saebyeok doctor` D01~D12 결정론적 프로브, 1줄 요약 렌더러, --json 리포터
```

---

## 2. `saebyeok agent` CLI — 서브프로세스 에이전트 하네스 규격

### 2.1 명령줄 인터페이스 및 플래그 완전 명세

```text
saebyeok agent [OPTIONS] [PROMPT]
# 동일 별칭: saebyeokctl agent [OPTIONS] [PROMPT] | sb agent [OPTIONS] [PROMPT]
```

| 분류 | 플래그 | 인자 형식 · 기본값 | 동작 및 호환성 계약 (`Beot` · `clew` · `Auraji`) |
| :--- | :--- | :--- | :--- |
| **프롬프트 입력** | `-p, --prompt <TEXT>` | UTF-8 문자열 | 비대화형 단발 실행 모드 활성화 (`claude -p`, `agy -p` 호환). `[PROMPT]` 위치 인자와 동시 지정 시 `-p` 뒤에 줄바꿈으로 결합 |
| **표준입력 파이프** | `-` (위치 인자) 또는 파이프 `stdin` | 최대 `4,194,304 B` (`4 MiB`) | `codex exec -` 및 `clew evolve` `stdin` 주입 호환. `4 MiB` 초과 시 추론 호출 전 즉시 종료 코드 `65` 반환 |
| **출력 형식** | `--output-format <FMT>` | `text` (기본) \| `json` \| `stream-json` | `text`: 최종 응답 본문만 `stdout` 출력<br>`json`: 단일 결과 봉투 JSON 출력 (`Beot` 호환)<br>`stream-json`: 실시간 NDJSON 이벤트 스트림 출력 (`Auraji` 호환) |
| **최종 메시지 파일** | `-o, --output-last-message <PATH>` | 로컬 파일 경로 | `codex exec -o last.txt` 호환. 최종 어시스턴트 응답 문자열(또는 스키마 JSON)을 `0600` 권한으로 원자적 기록 |
| **인라인 스키마** | `--json-schema <INLINE_JSON>` | JSON Schema 문자열 (`<= 64 KiB`) | `claude`/`agy --json-schema` 호환. `saebyeokd` GBNF/FSM 문법 제약 디코더로 직결해 스키마 위반 토큰 생성을 원천 차단 |
| **파일 스키마** | `--output-schema <FILE>` | JSON Schema 파일 경로 (`<= 64 KiB`) | `codex exec --output-schema` 호환. `--json-schema`와 동시 지정 시 종료 코드 `2` 오류 |
| **모델 선택** | `-m, --model <MODEL>` | 기본 `fast` (`^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$`) | 슬롯 별칭(`fast`→7~9B 상주, `deep`\|`review`→12~14B 리뷰, `vision`→VLM) 또는 등록 모델 ID. 정규식 불일치 시 옵션 인젝션 방어를 위해 즉시 종료 코드 `2` |
| **추론 노력 수준** | `--effort <LEVEL>` | `low` \| `medium` (기본) \| `high` \| `xhigh` | 추론 예산(`thinking_budget_tokens`) 매핑: `low=0`, `medium=1024`, `high=4096`, `xhigh=8192`. `--json-schema` + `low` 조합 시 사고 토큰 생략으로 JSON 절단 방지 |
| **시스템 프롬프트** | `--append-system-prompt <TEXT>` | UTF-8 문자열 (`<= 32 KiB`) | 기본 시스템 프롬프트(한국어 응답 및 `clew` 안전 경계) 뒤에 추가 지침 결합 (`Beot` `agent.py:145` 호환) |
| **MCP 설정** | `--mcp-config <PATH>` | `.mcp.json` 파일 경로 | 하위 MCP 서버 정의 로드. 로드 전 `validate_zero_secret_config()`로 평문 비밀값 존재 시 즉시 거부(`exit 78`) |
| **엄격한 MCP 격리** | `--strict-mcp-config` | 플래그 (기본 `false`) | 활성화 시 사용자 전역/프로젝트 자동 탐색 `.mcp.json`을 100% 무시하고 `--mcp-config`에 지정된 서버만 연결 (`--mcp-config` 미지정 시 외부 MCP `0개` 보장) |
| **내장 도구 제한** | `--tools <CSV>` | 기본 `"Read,Glob,Grep"` (`""` 허용) | `--tools ""` 지정 시 내장 파일/셸 도구를 전부 비활성화 (`Auraji` `_run_claude` 및 `clew` `deep_cli.rs` 호환). 쓰기 도구(`Edit,Write,Bash`)는 `--sandbox workspace-write` 이상에서만 허용 |
| **도구 화이트리스트** | `--allowedTools <LIST>` | 쉼표/공백 구분 패턴 목록 | `mcp__<srv>__<tool>` (`claude` 표기) 및 `mcp(<srv>/*)` (`agy` 표기), 내장 도구명(`Read`, `Glob`, `Grep`)을 단일 정규화 매처로 수용 |
| **도구 블랙리스트** | `--disallowedTools <LIST>` | 쉼표/공백 구분 패턴 목록 | 화이트리스트보다 우선 적용(Deny-Overrides-Allow). 매칭된 도구는 모델 프롬프트 스키마 노출 자체를 제거하고 강제 호출 시 즉시 `isolation_failed` 처리 |
| **샌드박스 모드** | `-s, --sandbox [MODE]` | `read-only` (플래그 단독 시 기본) \| `workspace-write` \| `strict-isolated` | §2.2 Linux 커널 네임스페이스 + Landlock + seccomp-bpf + cgroup v2 격리 적용. `strict-isolated`는 `cwd`마저 빈 `tmpfs`로 마운트 (`Auraji` 복기 전용) |
| **권한·호환 플래그** | `--mode <plan\|accept-edits>`, `--permission-mode <dontAsk\|plan>`, `--restricted`, `--disable-slash-commands`, `--setting-sources <SRC>`, `--no-session-persistence`, `--ephemeral`, `--verbose` | 상위 하네스 호환 플래그 | `--mode plan`, `--restricted`는 자동으로 `--sandbox read-only`로 승격. `--no-session-persistence` / `--ephemeral`은 세션 JSONL 디스크 기록을 생략(메모리 내 실행 후 폐기) |
| **실행 예산 상한** | `--max-turns <N>`<br>`--max-tokens <N>`<br>`--max-budget-usd <USD>`<br>`--print-timeout <DUR>` | 기본 `16` (상한 `64`)<br>기본 `8192` (상한 `32768`)<br>기본 `0.0` (`>= 0.0` 실수)<br>기본 `600s` (상한 `1800s`, `10m`·`30m` 파싱) | `Auraji` 5중 예산 집행기 호환. 로컬 추론 비용은 항상 `0.0` USD이나, `--max-budget-usd < 0.0` 입력은 종료 코드 `2`로 거부하여 무인 예산 가드 계약을 준수 |

> **`Beot` `review_support()` 호환 불변식**: `saebyeok agent --help` 표준출력에는 반드시 `--output-format`, `--json-schema`, `--output-schema`, `--strict-mcp-config`, `--sandbox`, `--restricted`, `--permission-mode`, `--no-session-persistence`, `--ephemeral`, `--max-turns`, `--max-budget-usd`, `--print-timeout` 12개 플래그 문자열이 축약 없이 포함되어야 한다 (`Beot` `review_run.py:280-296` 사전 기능 파서 통과 보장).

### 2.2 Linux 커널 네이티브 샌드박스 및 스트림 스크러버 규격

`Auraji VER2`의 `unix.rs:84-103` Fail-Closed 블로커를 해소하기 위해 `linux_sandbox.rs`는 도구 실행 워커 및 하위 MCP 프로세스를 다음 6계층 커널 격리 안에 가둔다.

1. **cgroup v2 슬라이스 선할당**:
   - D-Bus `org.freedesktop.systemd1` (또는 `/sys/fs/cgroup/user.slice/user-$UID.slice/` 하위 systemd 사용자 위임 cgroup 디렉터리)에 일회성 스코프 `saebyeok-agent-<ulid>.scope`를 생성하고 워커 PID를 등록한다.
   - 하드 상한: `memory.max = 2147483648` (`2 GiB`), `memory.swap.max = 0`, `pids.max = 256`, `cpuset.cpus = 16-23` (E코어 전용).
2. **비특권 네임스페이스 분리 (`unshare`)**:
   - `unshare(CLONE_NEWUSER | CLONE_NEWNS | CLONE_NEWPID | CLONE_NEWIPC | CLONE_NEWNET)` 호출 후 `/proc/self/setgroups`에 `"deny"`, `uid_map` / `gid_map`에 현재 `$UID` / `$GID` 단일 1:1 매핑을 기록한다.
   - **네트워크 물리 차단 (`CLONE_NEWNET`)**: 새 네트워크 네임스페이스 내부에는 `lo` 인터페이스조차 `IFF_UP`하지 않는다. 모든 `AF_INET` / `AF_INET6` `connect()`는 커널에서 즉시 `ENETUNREACH`를 반환한다.
3. **최소 루트 파일시스템 (`pivot_root` + Read-Only Bind Mount)**:
   - 새 마운트 네임스페이스(`MS_PRIVATE | MS_REC`) 위에 `tmpfs`(`size=64M,mode=0755,nosuid,nodev`)를 새 루트로 삼고 다음 경로만 선택적으로 바인드 마운트한다:
     - 시스템 실행 전용(`MS_BIND | MS_RDONLY | MS_NOSUID | MS_NODEV`): `/usr`, `/bin`, `/sbin`, `/lib`, `/lib64`, `/etc/ld.so.cache`, `/etc/localtime`.
     - 작업 워크스페이스(`cwd`):
       - `--sandbox read-only`: `cwd`를 `MS_BIND | MS_RDONLY | MS_NOSUID | MS_NODEV`로 마운트 (쓰기 시도 시 커널 `EROFS` 반환).
       - `--sandbox workspace-write`: `cwd`는 `rw` 마운트하되 `cwd/.git/hooks`, `cwd/.git/config`, `cwd/.mcp.json`, `cwd/.env*`는 `ro` 또는 빈 파일 오버레이로 변조 차단(`WriteFence`).
       - `--sandbox strict-isolated`: 호스트 `cwd`를 아예 마운트하지 않고 빈 `/work`(`tmpfs`, `16 MiB`)만 제공.
     - **원천 미마운트(물리적 접근 불가 `ENOENT`)**: `/home/*` 전체(`cwd` 외 상위 홈 경로), `/mnt/*`, `/media/*`, `~/.ssh`, `~/.gnupg`, `~/.config/orca`, `~/.claude`, `~/.codex`, `~/.gemini`, `/proc/kcore`, `/sys`, `/dev`(단, `/dev/null`, `/dev/zero`, `/dev/urandom`만 바인드).
   - **유일한 IPC 채널**: 추론 게이트웨이 통신은 샌드박스 부모 프로세스(네임스페이스 외부, E코어)만이 `/run/user/$UID/saebyeok.sock`과 통신하며, 샌드박스 내부 도구 러너와는 `socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC)` FD 1쌍으로만 메시지를 주고받는다 (`O_CLOEXEC` 및 `close_range(3, ~0U, 0)` 강제).
4. **Landlock ABI v3+ 및 `PR_SET_NO_NEW_PRIVS`**:
   - `prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)` 설정 후 `daehan-gate`의 Landlock 규칙셋을 중첩 적용해 심볼릭 링크 탈출 및 허용 경로 외 `LANDLOCK_ACCESS_FS_READ_FILE` / `WRITE_FILE` / `EXECUTE`를 이중 차단한다.
5. **`seccomp-bpf` 위험 시스템콜 필터**:
   - `ptrace`, `process_vm_readv`, `process_vm_writev`, `mount`, `umount2`, `pivot_root`(초기화 완료 후), `bpf`, `perf_event_open`, `kexec_load`, `userfaultfd`, `keyctl`, `add_key`, `request_key`, `io_uring_setup`(커널 공격면 축소) 호출 시 `SECCOMP_RET_ERRNO(EPERM)` 반환.
6. **Fail-Closed 불변식 및 256B 슬라이딩 시크릿 스크러버**:
   - 위 1~5단계 중 어느 하나라도 실패하면 **절대 격리 없이 명령을 실행하지 않고** `SandboxError::IsolationUnavailable`을 기록한 뒤 종료 코드 **`77`**로 즉시 종료한다.
   - 모든 `stdout` / `stderr` / 도구 결과 스트림은 `StreamScrubber`(256바이트 lookbehind 링버퍼)를 통과해 청크 경계에 걸친 Bearer/API 키 패턴, PEM 개인키 블록, 이메일 주소 정규식을 `<REDACTED>`로 실시간 치환한 뒤에만 외부로 방출된다.

### 2.3 출력 와이어 스키마 (`json` · `stream-json`) 및 종료 코드

#### (1) `--output-format json` 스키마 (`Beot` `claude_cli.py` · `review_run.py` · `wisp` 호환)

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://saebyeok.local/schemas/agent-json-output.v1.json",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "type",
    "subtype",
    "is_error",
    "session_id",
    "result",
    "structured_output",
    "num_turns",
    "duration_ms",
    "duration_api_ms",
    "total_cost_usd",
    "model",
    "usage"
  ],
  "properties": {
    "type": { "const": "result" },
    "subtype": {
      "type": "string",
      "enum": [
        "success",
        "error_max_turns",
        "error_timeout",
        "error_output_limit",
        "error_schema_validation",
        "error_sandbox_unavailable",
        "error_isolation_violation",
        "error_vram_leased",
        "error_gateway_unreachable"
      ]
    },
    "is_error": { "type": "boolean" },
    "session_id": { "type": "string", "pattern": "^sb_sess_[0-9A-HJKMNP-TV-Z]{26}$" },
    "result": {
      "type": "string",
      "description": "일반 텍스트 응답 또는 --json-schema/--output-schema 충족 직렬화 JSON 문자열"
    },
    "structured_output": {
      "type": ["object", "array", "null"],
      "description": "--json-schema 또는 --output-schema 지정 시 파싱 검증된 JSON 값, 미지정 시 null"
    },
    "num_turns": { "type": "integer", "minimum": 0, "maximum": 64 },
    "duration_ms": { "type": "integer", "minimum": 0 },
    "duration_api_ms": { "type": "integer", "minimum": 0 },
    "total_cost_usd": { "type": "number", "const": 0.0 },
    "model": { "type": "string" },
    "usage": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "input_tokens",
        "output_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
        "tokens_per_sec"
      ],
      "properties": {
        "input_tokens": { "type": "integer", "minimum": 0 },
        "output_tokens": { "type": "integer", "minimum": 0 },
        "cache_creation_input_tokens": { "type": "integer", "minimum": 0 },
        "cache_read_input_tokens": { "type": "integer", "minimum": 0 },
        "tokens_per_sec": { "type": "number", "minimum": 0.0 }
      }
    },
    "error_detail": {
      "type": ["object", "null"],
      "additionalProperties": false,
      "properties": {
        "code": { "type": "string" },
        "message": { "type": "string" },
        "retry_after_secs": { "type": ["integer", "null"], "minimum": 0 },
        "lease_holder": { "type": ["string", "null"] }
      }
    }
  }
}
```

#### (2) `--output-format stream-json` NDJSON 이벤트 시퀀스 (`Auraji` `stream_usage.rs` 호환)

모든 줄은 개행(`\n`)으로 끝나는 단일 JSON 객체이며, 다음 4종 이벤트 순서를 엄격히 지킨다:

```jsonl
{"type":"system","subtype":"init","session_id":"sb_sess_01JGF7K2P9Q4R8T6V1W3X5Y7Z9","model":"saebyeok-fast","sandbox":"read-only","mcp_servers":["auraji"],"tools":["mcp__auraji__list_loops","mcp__auraji__submit_review"]}
{"type":"step_update","turn":1,"phase":"tool_use","tool_call_id":"call_01","tool_name":"mcp__auraji__list_loops","input":{},"cost_usd":0.0,"usage":{"input_tokens":412,"output_tokens":28,"cache_read_input_tokens":320}}
{"type":"step_update","turn":1,"phase":"tool_result","tool_call_id":"call_01","tool_name":"mcp__auraji__list_loops","is_error":false,"output_bytes":684,"cost_usd":0.0}
{"type":"assistant","turn":2,"delta":"복기 제출을 완료했습니다.","cost_usd":0.0}
{"type":"result","subtype":"success","is_error":false,"session_id":"sb_sess_01JGF7K2P9Q4R8T6V1W3X5Y7Z9","result":"복기 제출을 완료했습니다.","structured_output":null,"num_turns":2,"duration_ms":1840,"duration_api_ms":1710,"total_cost_usd":0.0,"model":"saebyeok-fast","usage":{"input_tokens":980,"output_tokens":64,"cache_creation_input_tokens":92,"cache_read_input_tokens":640,"tokens_per_sec":46.2}}
```

- **단조 비용 불변식**: 모든 `step_update` 및 `assistant` 이벤트의 `cost_usd`는 정확히 `0.0`이고 최종 `result.total_cost_usd`도 `0.0`이므로 `Auraji` `stream_usage.rs:33-209`의 `step_sum == total_cost_usd` 검사를 오차 없이 통과한다.
- **도구 격리 감사 불변식**: `step_update.tool_name`은 항상 정규화된 `mcp__<server>__<tool>` 또는 내장 도구 이름을 그대로 기록하며, `--allowedTools` 외 도구는 추론 엔진의 GBNF 함수 호출 문법 자체에서 제외되므로 허용 외 도구 호출 건수는 항상 `0`이다.

#### (3) 종료 코드 (Exit Code) 계약

| 종료 코드 | 상수명 | 발생 조건 |
| :---: | :--- | :--- |
| `0` | `EX_OK` | 정상 완료 (`is_error == false`, 스키마 검증 통과) |
| `2` | `EX_USAGE` | 잘못된 플래그, `MODEL_ID_RE` 위반, 유효하지 않은 JSON Schema 파일/문자열, 음수 예산 |
| `65` | `EX_DATAERR` | 프롬프트 또는 `stdin` 입력이 `4 MiB` 상한 초과 |
| `69` | `EX_UNAVAILABLE` | `saebyeokd` / `saebyeok-gateway` 소켓 및 루프백 포트 모두 응답 없음 |
| `74` | `EX_IOERR` | 실시간 `OutputMeter` 상한 초과(단일 스트림 `4 MiB` 또는 합산 `8 MiB`)로 강제 절단 |
| `75` | `EX_TEMPFAIL` | GPU VRAM이 외부 작업(`Auraji` RL 학습, L3 비전 등)에 의해 독점 임대(Lease) 중 (`error_detail.retry_after_secs` 동반) |
| `77` | `EX_NOPERM` | Linux 커널 샌드박스 초기화 실패(Fail-Closed) 또는 허용 외 도구 실행 시도 감지(`isolation_violation`) |
| `78` | `EX_CONFIG` | `--mcp-config` 내 평문 비밀 토큰/이메일 검출(`zero_secret` 위반) 또는 하위 MCP 서버 기동 실패 |
| `124` | `EX_TIMEOUT` | `--print-timeout` 벽시계 시간 초과 (프로세스 그룹 전체 `SIGKILL` 정리 완료 후 반환) |
| `125` | `EX_MAX_TURNS` | `--max-turns` 상한 도달 후에도 최종 답변 미종결 |

### 2.4 기존 3대 플랫폼 서브프로세스 어댑터 직결 매핑

```text
# 1) Beot 격리 코드 리뷰어 (Beot review_run.py / crates/beot-agent/src/review.rs)
saebyeok agent -p "<REVIEW_BRIEF>" \
  --model review --effort high \
  --restricted --tools "Read,Glob,Grep" \
  --permission-mode dontAsk --strict-mcp-config --no-session-persistence \
  --sandbox read-only --print-timeout 10m \
  --output-format json --json-schema '<REVIEW_SCHEMA_JSON>'

# 2) clew 규칙 진화 압축 리뷰 (wisp crates/clew-evolve/src/deep_cli.rs)
saebyeok agent -p - \
  --model fast --effort low \
  --tools "" --setting-sources "" --strict-mcp-config --no-session-persistence \
  --sandbox strict-isolated --print-timeout 60s \
  --output-format json --json-schema '<PROPOSAL_REVIEW_SCHEMA_JSON>'

# 3) Auraji 무인 강화학습 복기 에이전트 (Auraji auraji/agent.py & ver2/auraji-agent)
saebyeok agent -p "<LOOP_REVIEW_PROMPT>" \
  --model review --effort high \
  --mcp-config /tmp/auraji_iter/mcp.json --strict-mcp-config \
  --tools "" --allowedTools "mcp__auraji__list_loops,mcp__auraji__get_episode,mcp__auraji__submit_review" \
  --permission-mode dontAsk --disable-slash-commands --no-session-persistence \
  --sandbox strict-isolated --max-turns 16 --max-budget-usd 0.0 --print-timeout 600s \
  --output-format stream-json
```

---

## 3. `saebyeok mcp` — 로컬 MCP 서버 (stdio 1차 + Streamable HTTP 2차)

### 3.1 트랜스포트 · 256 KiB 프레이밍 가드 · 보안 계약

#### (1) 1차 트랜스포트: `saebyeok mcp` (기본 `--transport stdio`)
- **프로토콜**: JSON-RPC 2.0 over `stdio` NDJSON, MCP 프로토콜 버전 `"2025-03-26"` (`"2024-11-05"` 하위 호환).
- **256 KiB 하드 프레이밍 차단 (`BoundedFrameReader`)**:
  - 상수: `pub const MAX_MCP_FRAME_BYTES: usize = 262_144;` (`256 KiB`).
  - `stdin`에서 `BufRead` 슬라이스를 읽을 때 줄바꿈(`\n`)이 나타나기 전에 누적 바이트가 `262,144`를 `1 B`라도 초과(`>= 262_145`)하면, **`serde_json` 파서를 절대 호출하지 않고** 즉시 내부 래치를 `self.poisoned = true`로 영구 전환한다.
  - 오염(`poisoned`) 직후 해당 줄의 잔여 바이트를 버퍼 재할당 없이 드레인하며 단일 오류 응답 `{"jsonrpc":"2.0","id":null,"error":{"code":-32600,"message":"frame_too_large: exceeds 262144 bytes; stream poisoned"}}` 1줄을 `stdout`에 플러시한 뒤 프로세스를 종료 코드 `74`로 즉시 종료한다.
- **클라이언트 적응형 출력 캡**:
  - `initialize` 핸드셰이크의 `params.clientInfo.name`이 `"antigravity"` 또는 `"agy"`를 포함하면 기본 도구 텍스트 상한을 **`8,800 B`**, 그 외(`"claude-code"`, `"codex"`, `"orca"` 등)는 **`16,384 B`**로 자동 설정한다.
  - 호출자가 도구 인자 `max_output_bytes`를 지정하더라도 최대 `65,536 B`로 클램프하며, 직렬화된 전체 JSON-RPC 응답 줄은 항상 `<= 262,144 B`를 만족한다(초과분은 UTF-8 `is_char_boundary` 기준 안전 절단).
- **로컬 무토큰 인증**: `stdio` 모드는 에이전트의 자식 프로세스로 스폰되어 `/run/user/$UID/saebyeok.sock`에 연결되며, `saebyeokd`가 커널 `SO_PEERCRED`로 호출자 `uid == daemon_uid`를 검증하므로 `.mcp.json`에 어떠한 토큰이나 환경변수 비밀값도 둘 필요가 없다.

#### (2) 2차 트랜스포트: Streamable HTTP (`POST /mcp`, `DELETE /mcp`)
`saebyeok-gateway`(`127.0.0.1:8081/mcp`) 내장 라우트 또는 `saebyeok mcp --transport http --bind 127.0.0.1:8081`로 구동되며, **인증 및 헤더 검증 완료 전 요청 바디(`Body`) 읽기를 엄격히 금지**한다.

1. **바인딩 제한**: 소켓 바인딩 주소가 `IpAddr::V4(127, 0, 0, 1)` 또는 `IpAddr::V6(::1)`이 아니면 기동을 즉시 거부한다(`0.0.0.0` 영구 금지; 원격 노트북 접속은 `tailscale serve` HTTPS 역프록시만 허용).
2. **`Host` 헤더 검증**: `127.0.0.1:8081`, `localhost:8081`, 또는 서버 설정에 핀 고정된 단일 Tailnet FQDN과 정확히 일치하지 않으면 바디 읽기 전 **`421 Misdirected Request`** 반환.
3. **`Origin` 헤더 검증 (DNS Rebinding / 브라우저 CSRF 차단)**:
   - HTTP 요청에 `Origin` 헤더가 존재하면, 허용된 로컬 대시보드 출처(`http://127.0.0.1:8081`)가 아닌 모든 출처에 대해 바디 읽기 전 즉시 **`403 Forbidden`** 반환 (`Origin` 헤더가 없는 순수 CLI/에이전트 MCP 클라이언트만 허용).
4. **프레임 크기 선검증**:
   - `Content-Length` 필수(`Transfer-Encoding: chunked` 단독 전송 시 `411 Length Required`), `Content-Length > 262_144`이면 바디 읽기 전 즉시 **`413 Payload Too Large`** 반환. 실제 `http_body_util::Limited` 리더도 `262,144 B` 하드 캡을 이중 적용한다.
5. **원격 Bearer 토큰 인증**:
   - `Tailscale-User-Login` / `X-Forwarded-For` 헤더가 존재하거나 명시적 `--require-auth` 모드인 경우, `Authorization: Bearer <TOKEN>` 헤더를 추출해 SHA-256 해시를 상수시간(`subtle::ConstantTimeEq`) 비교하고 `mcp:call` 권한 스코프가 없으면 바디 파싱 전 **`401 Unauthorized`** (또는 스코프 부족 시 `403`) 반환.

### 3.2 노출 도구 5종 완전 스키마 및 정적 가드 규격

> **5종 도구 공통 입출력 방어 불변식**:
> 1. **비밀 파일 읽기 차단(`secret_path_guard`)**: 입력 경로(`path`, `repo_root`, `target_paths`, `image_path`, `corpus_paths`)는 `openat` + `O_NOFOLLOW`로 열며, 파일명/경로가 `.env`, `.env.*`, `*secret*`, `*token*`, `*key*`, `*credential*`, `auth.json`, `mcp_config.json`, `*.pem`, `id_rsa*`, `id_ed25519*`, `~/.ssh/*`, `~/.gnupg/*`에 매칭되면 LLM에 전달하지 않고 즉시 `isError: true` (`"ERR_SECRET_PATH_BLOCKED"`)를 반환한다.
> 2. **비신뢰 데이터 격리(`as_data`)**: 파일에서 읽거나 인자로 받은 원문 텍스트는 LLM 프롬프트 주입 시 항상 `<untrusted_data source="...">...</untrusted_data>`로 감싸 내부 지시문 실행을 무력화한다.
> 3. **출력 스크러빙**: 반환 직전 모든 문자열 필드에 `StreamScrubber`를 적용해 비밀값 및 이메일 패턴을 `<REDACTED>`로 치환한다.

---

#### 도구 ① `saebyeok_summarize` — 대용량 로컬 파일·로그 슬라이스 한국어 요약

- **용도**: 300줄 이상 로컬 소스·빌드 로그·세션 트랜스크립트의 한국어 핵심 요약 (`파일:줄` 근거 필수, 클라우드 `summarizer` 토큰 소모 `0`화).
- **실행 슬롯**: `fast` (7~9B 상주 슬롯, `effort: low`, Constrained JSON).

**Input Schema (`tools/list` 노출 정본)**:
```json
{
  "type": "object",
  "additionalProperties": false,
  "properties": {
    "path": {
      "type": "string",
      "minLength": 1,
      "maxLength": 4096,
      "description": "요약할 로컬 텍스트 파일의 절대 또는 워크스페이스 상대 경로 (text와 택일)"
    },
    "start_line": { "type": "integer", "minimum": 1, "default": 1 },
    "end_line": { "type": "integer", "minimum": 1, "maximum": 50000 },
    "text": {
      "type": "string",
      "minLength": 1,
      "maxLength": 196608,
      "description": "직접 전달할 원문 슬라이스 (path 미지정 시 사용, 최대 192KiB)"
    },
    "focus": {
      "type": "string",
      "maxLength": 512,
      "description": "집중해서 추출할 질문 또는 관점 (예: 오류 원인, 공개 API 목록)"
    },
    "max_bullets": { "type": "integer", "minimum": 1, "maximum": 15, "default": 7 },
    "max_output_bytes": { "type": "integer", "minimum": 1024, "maximum": 65536 }
  },
  "oneOf": [
    { "required": ["path"] },
    { "required": ["text"] }
  ]
}
```

**Output `structuredContent` Schema**:
```json
{
  "type": "object",
  "additionalProperties": false,
  "required": ["summary_ko", "key_points", "source_span", "truncated_input", "model_used"],
  "properties": {
    "summary_ko": { "type": "string", "description": "결론 우선 1~3문장 한국어 요약" },
    "key_points": {
      "type": "array",
      "maxItems": 15,
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["claim_ko", "evidence_ref"],
        "properties": {
          "claim_ko": { "type": "string" },
          "evidence_ref": { "type": "string", "description": "파일명:시작줄-끝줄 또는 inline:L시작-L끝" }
        }
      }
    },
    "source_span": {
      "type": "object",
      "additionalProperties": false,
      "required": ["source", "start_line", "end_line", "read_bytes"],
      "properties": {
        "source": { "type": "string" },
        "start_line": { "type": "integer" },
        "end_line": { "type": "integer" },
        "read_bytes": { "type": "integer" }
      }
    },
    "truncated_input": { "type": "boolean" },
    "model_used": { "type": "string" }
  }
}
```

---

#### 도구 ② `saebyeok_review_local` — 민감 코드·수업 과제·설정 로컬 독립 리뷰

- **용도**: 외부 API 전송이 금지된 수업 과제·로컬 실험·보안 설정 diff에 대한 로컬 교차 리뷰 (`reviewer != implementer`, `Beot` `REVIEW_SCHEMA` 상위 호환).
- **실행 슬롯**: `review` (12~14B 코딩 슬롯, `effort: high`, Constrained JSON).

**Input Schema**:
```json
{
  "type": "object",
  "additionalProperties": false,
  "required": ["repo_root"],
  "properties": {
    "repo_root": { "type": "string", "minLength": 1, "maxLength": 4096 },
    "git_range": {
      "type": "string",
      "pattern": "^[A-Za-z0-9._/~^-]{1,128}$",
      "description": "검사할 Git 범위 (예: HEAD~1..HEAD, staged, working-tree)"
    },
    "target_paths": {
      "type": "array",
      "maxItems": 32,
      "items": { "type": "string", "minLength": 1, "maxLength": 1024 }
    },
    "diff_text": {
      "type": "string",
      "maxLength": 163840,
      "description": "직접 주입할 unified diff (최대 160KiB)"
    },
    "focus": {
      "type": "array",
      "maxItems": 6,
      "items": {
        "type": "string",
        "enum": ["bug", "security", "concurrency", "resource_bound", "linux_compat", "style"]
      },
      "default": ["bug", "security", "resource_bound"]
    },
    "max_output_bytes": { "type": "integer", "minimum": 2048, "maximum": 65536 }
  }
}
```

**Output `structuredContent` Schema**:
```json
{
  "type": "object",
  "additionalProperties": false,
  "required": ["verdict", "conclusion", "files_read", "findings", "checks", "risks", "model_used"],
  "properties": {
    "verdict": { "type": "string", "enum": ["pass", "reject", "opinion"] },
    "conclusion": { "type": "string", "maxLength": 4000 },
    "files_read": { "type": "array", "items": { "type": "string" } },
    "findings": {
      "type": "array",
      "maxItems": 50,
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["severity", "category", "file", "line_start", "line_end", "issue_ko", "fix_ko"],
        "properties": {
          "severity": { "type": "string", "enum": ["critical", "high", "medium", "low"] },
          "category": { "type": "string" },
          "file": { "type": "string" },
          "line_start": { "type": "integer", "minimum": 1 },
          "line_end": { "type": "integer", "minimum": 1 },
          "issue_ko": { "type": "string" },
          "fix_ko": { "type": "string" }
        }
      }
    },
    "checks": { "type": "array", "items": { "type": "string" } },
    "risks": { "type": "array", "items": { "type": "string" } },
    "model_used": { "type": "string" }
  }
}
```

---

#### 도구 ③ `saebyeok_korean_polish` — 한국어 공문서·기술문서·500자 초안 윤문

- **용도**: `hwpx`/`gongmun-style`(개조식 공문서), `academic_ieee`(학술 보고서), `threads_500`(500자 하드 게이트 SNS 초안), `plain_technical` 문체 변환 및 AI 번역투 제거(`humanizer-ko` 26개 금지 패턴 정적+추론 이중 필터).
- **결정론적 글자 수 가드**: `style == "threads_500"`(자동 `max_chars = 500`) 또는 `max_chars`가 지정된 경우, Rust 코드가 `polished_text.chars().count()`(유니코드 스칼라 기준, 공백·줄바꿈 포함)를 직접 계측해 초과 시 1회 압축 재생성을 요청하고 최종 통과 여부를 `within_char_gate` 불리언으로 정직하게 반환한다(`Threads_auto/scripts/check_draft.py:19-37` 호환).

**Input Schema**:
```json
{
  "type": "object",
  "additionalProperties": false,
  "required": ["text"],
  "properties": {
    "text": { "type": "string", "minLength": 1, "maxLength": 65536 },
    "style": {
      "type": "string",
      "enum": ["plain_technical", "gongmun", "threads_500", "academic_ieee"],
      "default": "plain_technical"
    },
    "max_chars": { "type": "integer", "minimum": 20, "maximum": 65536 },
    "preserve_terms": {
      "type": "array",
      "maxItems": 64,
      "items": { "type": "string", "minLength": 1, "maxLength": 128 },
      "description": "번역하거나 변형하지 않고 원형 그대로 보존할 고유명사·코드 식별자 목록"
    }
  }
}
```

**Output `structuredContent` Schema**:
```json
{
  "type": "object",
  "additionalProperties": false,
  "required": ["polished_text", "char_count", "within_char_gate", "removed_ai_patterns", "preserved_all_terms"],
  "properties": {
    "polished_text": { "type": "string" },
    "char_count": { "type": "integer", "minimum": 0 },
    "within_char_gate": { "type": "boolean" },
    "removed_ai_patterns": { "type": "array", "items": { "type": "string" } },
    "preserved_all_terms": { "type": "boolean" }
  }
}
```

---

#### 도구 ④ `saebyeok_vision_ocr` — 로컬 슬라이드·문서 OCR 및 구조화 Markdown 추출

- **용도**: Linux로 이식될 `slide-capture` 및 강의 노트 파이프라인에서 Windows 전용 `Windows.Media.Ocr`를 대체한다 (`07` §3.2.B.4).
- **2단 자원 전략**:
  - `mode: "fast_cpu"` (기본): `i7-13700K` CPU ONNX(`PaddleOCR-v4` 한/영)로 구동되어 **GPU VRAM을 `0 MiB` 소비**한다. `Auraji` 강화학습이나 `NOVA` L3 비전이 GPU를 100% 점유 중일 때도 무중단 동작한다.
  - `mode: "lecture_markdown"`: 수식(`$...$`, `$$...$$`), 표, 코드블록 복원이 필요한 슬라이드에 대해 `vision` VLM 슬롯을 호출한다(VRAM Lease 점유 중일 때 `fallback_on_lease: true`이면 자동으로 `fast_cpu`로 폴백하고 `engine_used: "paddleocr_cpu_fallback"`을 기록).
- **256 KiB 프레임 보호**: 고해상도 이미지는 `image_path`(로컬 파일 경로)로 전달한다. `image_base64`는 `maxLength: 184320`(`180 KiB`) 이하의 크롭 영역에만 허용한다.

**Input Schema**:
```json
{
  "type": "object",
  "additionalProperties": false,
  "properties": {
    "image_path": {
      "type": "string",
      "minLength": 1,
      "maxLength": 4096,
      "description": "로컬 PNG/JPEG/WEBP 이미지 파일 경로 (고해상도 슬라이드 권장 입력)"
    },
    "image_base64": {
      "type": "string",
      "minLength": 16,
      "maxLength": 184320,
      "description": "256KiB MCP 프레임 상한 보호를 위해 180KiB 이하 Base64 크롭 이미지만 허용"
    },
    "mode": {
      "type": "string",
      "enum": ["fast_cpu", "lecture_markdown"],
      "default": "fast_cpu"
    },
    "lang_hint": {
      "type": "string",
      "enum": ["ko+en", "ko", "en"],
      "default": "ko+en"
    },
    "roi": {
      "type": "object",
      "additionalProperties": false,
      "required": ["x", "y", "width", "height"],
      "properties": {
        "x": { "type": "integer", "minimum": 0 },
        "y": { "type": "integer", "minimum": 0 },
        "width": { "type": "integer", "minimum": 1, "maximum": 16384 },
        "height": { "type": "integer", "minimum": 1, "maximum": 16384 }
      }
    },
    "fallback_on_lease": { "type": "boolean", "default": true }
  },
  "oneOf": [
    { "required": ["image_path"] },
    { "required": ["image_base64"] }
  ]
}
```

**Output `structuredContent` Schema**:
```json
{
  "type": "object",
  "additionalProperties": false,
  "required": ["markdown", "plain_text", "blocks", "engine_used", "latency_ms"],
  "properties": {
    "markdown": { "type": "string" },
    "plain_text": { "type": "string" },
    "blocks": {
      "type": "array",
      "maxItems": 256,
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["kind", "text", "bbox_px", "confidence"],
        "properties": {
          "kind": { "type": "string", "enum": ["heading", "paragraph", "list", "math", "code", "table"] },
          "text": { "type": "string" },
          "bbox_px": {
            "type": "array",
            "minItems": 4,
            "maxItems": 4,
            "items": { "type": "integer", "minimum": 0 },
            "description": "[x, y, width, height]"
          },
          "confidence": { "type": "number", "minimum": 0.0, "maximum": 1.0 }
        }
      }
    },
    "engine_used": {
      "type": "string",
      "enum": ["paddleocr_cpu", "vlm_gpu", "paddleocr_cpu_fallback"]
    },
    "latency_ms": { "type": "integer", "minimum": 0 }
  }
}
```

---

#### 도구 ⑤ `saebyeok_embed_query` — 로컬 볼트·교재 하이브리드 시맨틱 검색

- **용도**: Obsidian 세컨드 브레인(`vault/_index.md`, `wiki/`) 및 `study-site`(NOVA·STM32 학습 코퍼스)에 대한 로컬 시맨틱 + 어휘(BM25/토큰 랭킹) 하이브리드 검색.
- **자원 전략**: 다국어 경량 임베딩 인코더는 `i7-13700K` CPU(`AVX2`)에서 상주 구동되어 GPU VRAM을 점유하지 않으며, 대상 폴더의 벡터 캐시(`~/.cache/saebyeok/embed_idx/<sha256>.sqlite`)가 아직 없으면 `clew-vault/src/search.rs` 방식의 즉시 어휘 스캔(`lexical_fallback`)으로 무지연 응답한다.

**Input Schema**:
```json
{
  "type": "object",
  "additionalProperties": false,
  "required": ["query", "corpus_paths"],
  "properties": {
    "query": { "type": "string", "minLength": 1, "maxLength": 2048 },
    "corpus_paths": {
      "type": "array",
      "minItems": 1,
      "maxItems": 16,
      "items": { "type": "string", "minLength": 1, "maxLength": 4096 }
    },
    "top_k": { "type": "integer", "minimum": 1, "maximum": 20, "default": 5 },
    "mode": {
      "type": "string",
      "enum": ["hybrid", "dense", "lexical_only"],
      "default": "hybrid"
    },
    "glob_filter": { "type": "string", "maxLength": 256, "default": "**/*.md" }
  }
}
```

**Output `structuredContent` Schema**:
```json
{
  "type": "object",
  "additionalProperties": false,
  "required": ["hits", "mode_executed", "indexed_files_scanned", "latency_ms"],
  "properties": {
    "hits": {
      "type": "array",
      "maxItems": 20,
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["path", "title", "line_start", "line_end", "score", "snippet"],
        "properties": {
          "path": { "type": "string" },
          "title": { "type": "string" },
          "line_start": { "type": "integer", "minimum": 1 },
          "line_end": { "type": "integer", "minimum": 1 },
          "score": { "type": "number" },
          "dense_score": { "type": ["number", "null"] },
          "lexical_score": { "type": ["number", "null"] },
          "snippet": { "type": "string", "maxLength": 600 }
        }
      }
    },
    "mode_executed": { "type": "string", "enum": ["hybrid", "dense", "lexical_only", "lexical_fallback"] },
    "indexed_files_scanned": { "type": "integer", "minimum": 0 },
    "latency_ms": { "type": "integer", "minimum": 0 }
  }
}
```

### 3.3 `clew mcp` 제로-시크릿 카탈로그 등록 규격

```json
{
  "mcpServers": {
    "saebyeok": {
      "command": "saebyeok",
      "args": ["mcp", "--transport", "stdio"],
      "env": {}
    }
  }
}
```

`~/.codex/config.toml` 등록 블록:
```toml
[mcp_servers.saebyeok]
command = "saebyeok"
args = ["mcp", "--transport", "stdio"]
```

---

## 4. Orca UI 로컬 에이전트 선택 연동 (1단계 `connect` · 2단계 `acp`)

### 4.1 1단계 (M2): `saebyeokctl connect` — `opencode2` · `pi` 로컬 프로바이더 자동 등록

Orca UI의 에이전트/모델 선택 드롭다운과 `orca-ide agent launch`에서 클라우드 에이전트를 고르듯 로컬 `새벽`을 즉시 선택할 수 있도록, 호스트에 설치된 `opencode2`(OpenCode) 및 `pi`(Pi Coding Agent) 설정 파일에 `saebyeok` 프로바이더 블록을 안전하게 자동 등록한다.

#### (1) 명령줄 인터페이스 및 Preview-First 원자적 병합 규약

```text
saebyeokctl connect [OPTIONS]
# 동일 별칭: saebyeok connect [OPTIONS]
```

| 플래그 | 기본값 | 설명 |
| :--- | :--- | :--- |
| `--target <TARGETS>` | `opencode2,pi` | 쉼표 구분 대상 목록: `opencode2`, `pi`, `codex`, `clew`, 또는 `all` |
| `--endpoint <URL>` | `http://127.0.0.1:8081/v1` | 등록할 OpenAI 호환 로컬 게이트웨이 Base URL (`0.0.0.0` 또는 평문 외부 IP 지정 시 즉시 거부 `exit 2`) |
| `--dry-run` | 기본 활성 (`--apply` 미지정 시) | 실제 파일을 수정하지 않고 병합 예정 unified diff 및 검증 결과만 출력 |
| `--apply` | `false` | 백업 생성 후 원자적 파일 교체 실행 |
| `--disconnect` | `false` | 기존 설정에서 `"saebyeok"` 프로바이더 키만 깨끗이 제거(타 프로바이더·주석 100% 보존) |
| `--json` | `false` | 대상별 적용 상태(`applied`, `preview`, `skipped_not_installed`, `unchanged`) JSON 출력 |

**파일 수정 5단계 안전 절차**:
1. **설치 확인**: 대상 에이전트 바이너리 또는 상위 설정 폴더(`~/.config/opencode`, `~/.pi/agent`)가 없으면 임의 폴더를 생성하지 않고 `skipped_not_installed`로 건너뛴다.
2. **심볼릭 링크 및 권한 감사**: `O_NOFOLLOW`로 기존 파일을 읽고 소유자 `uid == geteuid()`를 확인한다.
3. **동적 모델 카탈로그 동기화**: `saebyeok-gateway`의 `GET /v1/models`가 응답하면 실제 등록된 모델 슬롯과 컨텍스트 크기를 반영하고, 데몬이 꺼져 있으면 정적 3슬롯(`saebyeok-fast`, `saebyeok-deep`, `saebyeok-vision`) 기본 카탈로그를 주입한다.
4. **제로-시크릿 주입 & AST 보존 병합**:
   - JSONC(`opencode.json`의 주석 포함 가능)는 `jsonc-parser` CST 편집으로 기존 주석과 다른 `provider` 항목을 그대로 유지한 채 `provider.saebyeok` 서브트리만 교체한다.
   - `apiKey` 필드에는 **절대 실제 토큰 문자열을 쓰지 않고** 환경변수 참조 표현식(`OpenCode`: `"{env:SAEBYEOK_API_KEY}"`, `Pi`: `"$SAEBYEOK_API_KEY"`)만 기록하며, 작성 직전 `validate_zero_secret_config()`를 통과해야 한다.
5. **백업 및 원자적 교체**: 기존 파일이 있으면 `<path>.saebyeok.bak`(`0600`)으로 복사 후, 동일 디렉터리 내 임시 파일 `.<filename>.tmp.<pid>`(`0600`)에 쓰고 `fsync()` → `rename()`으로 원자적 교체한다.

#### (2) 타깃 1 — `opencode2` (`~/.config/opencode/opencode.json`) 주입 스키마

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "saebyeok": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "새벽 (SAEBYEOK Local RTX 4070S)",
      "options": {
        "baseURL": "http://127.0.0.1:8081/v1",
        "apiKey": "{env:SAEBYEOK_API_KEY}"
      },
      "models": {
        "saebyeok-fast": {
          "name": "새벽 Fast (7B-9B Local)",
          "attachment": false,
          "reasoning": true,
          "tool_call": true,
          "limit": {
            "context": 32768,
            "output": 8192
          }
        },
        "saebyeok-deep": {
          "name": "새벽 Deep Review (14B Local)",
          "attachment": false,
          "reasoning": true,
          "tool_call": true,
          "limit": {
            "context": 16384,
            "output": 8192
          }
        },
        "saebyeok-vision": {
          "name": "새벽 Vision/OCR (VL Local)",
          "attachment": true,
          "reasoning": false,
          "tool_call": true,
          "limit": {
            "context": 16384,
            "output": 4096
          }
        }
      }
    }
  }
}
```

#### (3) 타깃 2 — `pi` (`~/.pi/agent/models.json`) 주입 스키마

```json
{
  "$schema": "https://pi.dev/schemas/models.schema.json",
  "providers": {
    "saebyeok": {
      "name": "새벽 (SAEBYEOK Local RTX 4070S)",
      "baseUrl": "http://127.0.0.1:8081/v1",
      "api": "openai-completions",
      "apiKey": "$SAEBYEOK_API_KEY",
      "discoverModels": true,
      "models": [
        {
          "id": "saebyeok-fast",
          "name": "새벽 Fast (7B-9B Local)",
          "reasoning": true,
          "input": ["text"],
          "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
          "contextWindow": 32768,
          "maxTokens": 8192
        },
        {
          "id": "saebyeok-deep",
          "name": "새벽 Deep Review (14B Local)",
          "reasoning": true,
          "input": ["text"],
          "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
          "contextWindow": 16384,
          "maxTokens": 8192
        },
        {
          "id": "saebyeok-vision",
          "name": "새벽 Vision/OCR (VL Local)",
          "reasoning": false,
          "input": ["text", "image"],
          "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
          "contextWindow": 16384,
          "maxTokens": 4096
        }
      ]
    }
  }
}
```

#### (4) 보조 타깃 — `codex` (`~/.codex/config.toml`) 선택 등록 스키마

`--target codex` 또는 `--target all` 지정 시 `toml_edit`으로 기존 설정을 보존하고 아래 섹션만 갱신한다:
```toml
[model_providers.saebyeok]
name = "SAEBYEOK Local"
base_url = "http://127.0.0.1:8081/v1"
env_key = "SAEBYEOK_API_KEY"
wire_api = "chat"
```

#### (5) Orca CLI 및 UI 실행 확인 절차 (`orca-ide` 충돌 방어 준수)

```bash
ORCA_BIN="${ORCA_CLI_COMMAND:-orca-ide}"
saebyeokctl connect --target opencode2,pi --apply
"$ORCA_BIN" agent models
"$ORCA_BIN" agent launch --agent opencode2 --model saebyeok/saebyeok-fast --effort medium
```

---

### 4.2 2단계 (M4): `saebyeok acp` — Agent Client Protocol (stdio JSON-RPC 2.0) 확장 스펙

`opencode2` / `pi` 중계 없이 Orca(및 ACP 호환 에디터)가 `saebyeok acp`를 네이티브 로컬 에이전트 서브프로세스로 직접 구동하기 위한 양방향 JSON-RPC 2.0 규격이다.

#### (1) 트랜스포트 · 세션 저장소 · 프레이밍
- **실행 명령**: `saebyeok acp [--default-model saebyeok-fast] [--sandbox workspace-write]`
- **프레이밍**: `stdin` / `stdout` 개행 구분(`\n`) 단일 라인 UTF-8 JSON-RPC 2.0 (`stderr`는 구조화 진단 로그 전용). 최대 입력 라인 크기 `1,048,576 B` (`1 MiB`, 에디터 열린 파일 컨텍스트 블록 수용; 초과 시 `-32600` 반환).
- **로컬 트랜스크립트 호환**: 세션별 대화를 `~/.local/share/saebyeok/sessions/<sessionId>.jsonl`(`0600`)에 append-only로 기록하여 `session/load` 복원, `Token Pulse`(실시간 TPS·캐시 히트율), `Hive` 뷰어, `clew evolve` 오프라인 스캔과 직결한다.

#### (2) ACP 메서드 · 알림 시퀀스 및 와이어 스키마

```text
[Orca / ACP Client]                                       [saebyeok acp]                         [saebyeokd (GPU)]
        │──── 1. Request:  initialize ─────────────────────────▶│                                       │
        │◀───    Response: { protocolVersion: 1, ... } ─────────│                                       │
        │──── 2. Request:  session/new { cwd, mcpServers } ────▶│ (Landlock + 세션 JSONL 초기화)        │
        │◀───    Response: { sessionId, modes, models } ────────│                                       │
        │──── 3. Request:  session/prompt { sessionId, ... } ──▶│──── Unix Socket Stream Request ──────▶│
        │◀─── 4. Notify:   session/update (agent_thought_chunk) │◀─── thinking token delta ─────────────│
        │◀───    Notify:   session/update (tool_call: pending) ─│                                       │
        │◀─── 5. Reverse Req: session/request_permission ───────│ (Edit/Write/Bash 등 비-읽기 전용 시)  │
        │────    Response: { outcome: { outcome: "selected", optionId: "allow_once" } } ───────────────▶│
        │◀───    Notify:   session/update (tool_call_update) ───│ (커널 샌드박스 내 실행 + 스크러빙)    │
        │◀───    Notify:   session/update (agent_message_chunk) │◀─── content token delta ──────────────│
        │──── (선택) Notify: session/cancel { sessionId } ─────▶│──── Drop/Abort Stream (< 50 ms) ─────▶│
        │◀─── 6. Response: { stopReason: "end_turn"|"cancelled" }│                                       │
```

1. **`initialize` (Client → Agent Request)**:
   - 요청 `params`: `{"protocolVersion": 1, "clientCapabilities": {"fs": {"readTextFile": true, "writeTextFile": true}, "terminal": true}, "clientInfo": {"name": "orca", "version": "1.0"}}`
   - 응답 `result`:
     ```json
     {
       "protocolVersion": 1,
       "agentCapabilities": {
         "loadSession": true,
         "promptCapabilities": { "image": true, "audio": false, "embeddedContext": true },
         "mcpCapabilities": { "http": true, "sse": false }
       },
       "agentInfo": {
         "name": "saebyeok",
         "title": "새벽 (SAEBYEOK Local RTX 4070S)",
         "version": "0.1.0"
       },
       "authMethods": []
     }
     ```
2. **`session/new` & `session/load` (Client → Agent Request)**:
   - `session/new` `params`: `{"cwd": "/abs/workspace", "mcpServers": [{"name": "clew-sh", "command": "clew-sh", "args": ["mcp"], "env": []}]}`
   - `mcpServers`의 `env` 배열도 `validate_zero_secret_config()`를 통과해야 하며, `cwd`가 존재하지 않거나 비밀 디렉터리(`~/.ssh` 등)이면 `-32602` 거부.
   - 응답 `result`:
     ```json
     {
       "sessionId": "sb_acp_01JGF8M4N2P6Q8R0S2T4V6W8X0",
       "modes": {
         "currentModeId": "code",
         "availableModes": [
           { "id": "plan", "name": "Plan (Read-Only Sandbox)" },
           { "id": "code", "name": "Code (Human-Gated Write)" }
         ]
       },
       "models": {
         "currentModelId": "saebyeok-fast",
         "availableModels": [
           { "modelId": "saebyeok-fast", "name": "새벽 Fast (7B-9B)" },
           { "modelId": "saebyeok-deep", "name": "새벽 Deep Review (14B)" },
           { "modelId": "saebyeok-vision", "name": "새벽 Vision/OCR (VL)" }
         ]
       }
     }
     ```
3. **`session/set_mode` & `session/set_model` (Client → Agent Request)**:
   - `plan` 모드 전환 시 세션 내 모든 쓰기·셸 도구가 비활성화되고 커널 샌드박스가 `read-only`로 잠긴다.
   - **세션 중 모델 고정 보호**: 이미 1턴 이상 대화가 진행된 `sessionId`에서 `session/set_model`이 호출되면 `force: true`가 없는 한 `-32004` (`"model_switch_locked: KV prefix cache preservation policy; start a new session"`)를 반환해 12GB VRAM 슬롯 스왑 스래싱과 KV 캐시 무효화를 방지한다(`06` §1.3 모델 고정 규칙 반영).
4. **`session/prompt` (Client → Agent Request) & `session/update` (Agent → Client Notification)**:
   - `prompt` 배열 블록 타입 지원: `{"type": "text", "text": "..."}`, `{"type": "resource", "resource": {"uri": "file:///...", "text": "..."}}`, `{"type": "resource_link", "uri": "file:///..."}`, `{"type": "image", "mimeType": "image/png", "data": "..."}` (`<= 768 KiB`).
   - 스트리밍 알림 `session/update`의 `update.sessionUpdate` 변형:
     - `"agent_thought_chunk"`: 추론(`thinking`) 토큰 실시간 청크
     - `"agent_message_chunk"`: 한국어 응답 텍스트 실시간 청크(`StreamScrubber` 통과분)
     - `"plan"`: `entries: [{"content": "...", "priority": "high|medium|low", "status": "pending|in_progress|completed"}]`
     - `"tool_call"` / `"tool_call_update"`: `toolCallId`, `title`, `kind`(`"read"|"edit"|"delete"|"move"|"search"|"execute"|"think"|"other"`), `status`(`"pending"|"in_progress"|"completed"|"failed"`), `locations: [{"path": "...", "line": 42}]`
   - 턴 완료 응답 `result`:
     ```json
     {
       "stopReason": "end_turn",
       "usage": {
         "inputTokens": 1520,
         "outputTokens": 384,
         "cachedReadTokens": 1280,
         "tokensPerSec": 51.4
       }
     }
     ```
     (`stopReason` 열거값: `"end_turn" | "max_tokens" | "max_turn_requests" | "refusal" | "cancelled"`).
5. **`session/request_permission` (Agent → Client Reverse Request — Human Gate 불변식)**:
   - `kind`가 `"edit"`, `"delete"`, `"move"`, `"execute"`인 도구는 실행 전 **반드시** 클라이언트에 `session/request_permission`을 발송해야 한다(`"read"`, `"search"`만 `code` 모드에서 무승인 허용).
   - 요청 `params`:
     ```json
     {
       "sessionId": "sb_acp_01JGF8M4N2P6Q8R0S2T4V6W8X0",
       "toolCall": {
         "toolCallId": "tc_04",
         "title": "Edit src/lib.rs (lines 40-52)",
         "kind": "edit",
         "status": "pending",
         "locations": [{ "path": "/abs/workspace/src/lib.rs", "line": 40 }]
       },
       "options": [
         { "optionId": "allow_once", "name": "이번 1회 허용", "kind": "allow_once" },
         { "optionId": "reject_once", "name": "거절", "kind": "reject_once" }
       ]
     }
     ```
   - 비가역 명령(삭제·덮어쓰기·Git 커밋 등)에는 `"allow_always"` 옵션을 아예 제시하지 않아 **"승인 1번은 그 일 1번에만 쓴다"**는 사용자 전역 규칙을 프로토콜 수준에서 강제한다.
   - 응답이 `"reject_once"`이거나 `"cancelled"`이면 도구를 절대 실행하지 않고 `tool_call_update`(`status: "failed"`)를 보낸 뒤 모델에 거절 사실을 반환한다.
6. **`session/cancel` (Client → Agent Notification — `< 50 ms` GPU 생성 즉시 중단)**:
   - 수신 즉시 해당 `sessionId`의 `CancellationToken`을 발화하고 `saebyeokd` Unix 소켓 스트림을 닫아(`shutdown(SHUT_RDWR)`), **`50 ms` 이내에 GPU 디코딩 슬롯을 해제**한 뒤 진행 중인 `session/prompt`에 `{"stopReason": "cancelled"}` 응답을 반환한다.
7. **에디터 파일 버퍼 위임 (`fs/read_text_file`, `fs/write_text_file`)**:
   - 클라이언트가 `initialize`에서 `clientCapabilities.fs.readTextFile: true`를 광고하면 미저장 에디터 버퍼 반영을 위해 `fs/read_text_file` 역요청을 우선 호출하고, 미지원 클라이언트(또는 ACP v2 경량 클라이언트)에서는 로컬 Landlock 샌드박스 파일 I/O로 자동 처리한다(단, 비밀 경로 `secret_path_guard`는 양쪽 경로 모두에서 선검증 차단).

#### (3) ACP 확장 JSON-RPC 오류 코드 계약

| 코드 | 상수명 | 의미 및 `error.data` 필수 필드 |
| :---: | :--- | :--- |
| `-32001` | `VRAM_LEASED_BY_EXTERNAL` | 외부 프로세스(`Auraji` RL 학습 등)가 GPU VRAM 임대 중 (`{"holder": "auraji-sac-train", "retry_after_secs": 540}`) |
| `-32002` | `SANDBOX_ISOLATION_UNAVAILABLE` | Linux 커널 네임스페이스/Landlock 격리 불가로 Fail-Closed 거부 (`{"remediation": "saebyeok doctor --verbose"}`) |
| `-32003` | `SECRET_POLICY_VIOLATION` | 비밀 경로 접근 또는 MCP 설정 내 평문 비밀값 검출 (`{"rule": "zero_secret"}`) |
| `-32004` | `MODEL_SWITCH_LOCKED` | 활성 대화 세션 도중 모델 교체 요청 거부 (`{"current_model": "...", "requested_model": "..."}`) |
| `-32005` | `GATEWAY_UNREACHABLE` | `saebyeokd` 데몬 비기동 또는 응답 타임아웃 (`{"socket": "/run/user/.../saebyeok.sock"}`) |

---

## 5. `saebyeok doctor` — 데스크톱 & 원격 노트북 결정론적 진단 CLI

### 5.1 명령줄 인터페이스 및 1줄 요약 출력 규격

```text
saebyeok doctor [--role auto|desktop|laptop] [--remote <HTTPS_URL>] [--timeout-ms 3000] [--verbose] [--json]
```

- **기본 출력 불변식 (One-Line Summary)**: `--verbose`와 `--json`을 모두 생략하면 **반드시 개행 `\n` 1개로 끝나는 단일 줄(최대 `240자`)**만 `stdout`에 출력하여 SSH 원격 점검, 노트북 터미널 배너, 자동화 사전 가드에서 즉시 읽을 수 있게 한다.
  - 데스크톱 정상 예시:
    ```text
    OK saebyeok doctor [desktop] | gw=127.0.0.1:8081(0.8ms,hmac:ok) | ready=saebyeok-fast | vram=6380/12288MiB(49C,lease:none) | cpu=P8/E8(avx2) | chrony=+0.9ms | sandbox=ok | orca=orca-ide(opencode2:ok,pi:ok) | checks=12/12
    ```
  - 원격 노트북 임대 경고 예시 (`exit 10`):
    ```text
    WARN saebyeok doctor [laptop] | gw=https://saebyeok-box.ts.net(13.4ms,auth:infer) | ready=leased(holder:auraji-sac,ttl:480s) | vram=9120/12288MiB(67C) | funnel=off | checks=11/12 [D04:W_VRAM_LEASED]
    ```
  - 보안 위반 차단 예시 (`exit 20`):
    ```text
    FAIL saebyeok doctor [desktop] | gw=0.0.0.0:8081(EXPOSED!) | checks=10/12 [D01:E_PUBLIC_BIND_FORBIDDEN,D08:E_USERNS_RESTRICTED]
    ```

### 5.2 12대 결정론적 진단 프로브 (`D01` ~ `D12`) 명세

| ID | 프로브 이름 | 적용 역할 | 결정론적 검사 로직 및 합격 기준 | 실패/경고 판정 코드 |
| :---: | :--- | :---: | :--- | :--- |
| **`D01`** | `gateway_bind_and_port` | `desktop` | `/proc/net/tcp`, `/proc/net/tcp6` 및 `/run/user/$UID/saebyeok.sock` 스캔. `127.0.0.1:8081` 리스닝 확인, `8080`(`omx-digital-twin`) 무간섭 확인. **`0.0.0.0:8081` 또는 `:::8081` 바인딩 발견 시 즉시 `FAIL`** | `FAIL: E_PUBLIC_BIND_FORBIDDEN` \| `E_GATEWAY_DOWN` |
| **`D02`** | `health_hmac_proof` | 공통 | 무작위 16바이트(32 hex) 논스 생성 후 `GET /healthz?n=<nonce>` 호출(`<= 500 ms` 로컬 / `<= 2500 ms` 원격). 서버 응답 `{"saebyeok":1,"proof":...}` 스키마 및 로컬 시크릿 보유 시 `HMAC-SHA256` 일치 검증(타 프로세스 포트 오점유 식별) | `FAIL: E_HEALTH_SPOOF_OR_TIMEOUT` |
| **`D03`** | `ready_and_model_pin` | 공통 | `GET /readyz` 조회: 엔진 워커 생존, 로드된 슬롯 가중치의 `SHA-256` 매니페스트 핀 일치, GBNF 문법 컴파일러 준비 여부 확인 | `WARN: W_MODEL_UNLOADED` \| `FAIL: E_HASH_MISMATCH` |
| **`D04`** | `gpu_vram_and_lease` | 공통 | `GET /v1/runtime/status` (및 데스크톱 `libnvidia-ml.so.1` 교차 대조): `RTX 4070 SUPER` 총량(`~12288 MiB`), 가용 여유, 온도(`< 83°C`), 활성 Lease 조회. Lease 활성 시 `WARN`(`exit 10`), 온도 `>= 87°C` 또는 ECC/Xid 오류 시 `FAIL` | `WARN: W_VRAM_LEASED` \| `FAIL: E_GPU_UNHEALTHY` |
| **`D05`** | `cpu_simd_slab_disk` | `desktop` | `/proc/cpuinfo` `avx2` 플래그 및 P코어(`0,2,4,6,8,10,12,14`)/E코어(`16..23`) 토폴로지 확인, `saebyeokd` 추론 스레드 친화도 마스크 검증, `DHSLAB02` HugePage/mmap 및 `/`·모델 파티션 여유 디스크 `>= 10 GiB` 확인 | `WARN: W_HUGEPAGE_FALLBACK` \| `FAIL: E_DISK_LOW` |
| **`D06`** | `chrony_clock_sync` | `desktop` | `chronyc -c tracking` 실행(미설치 시 `FAIL`): Stratum `<= 4` 및 RMS/System time offset 절대값 **`< 10.0 ms`** 검증 (`saebyeok-heartbeat` 10Hz ESTOP 방지 불변식) | `WARN: W_CLOCK_DRIFT_5_10MS` \| `FAIL: E_CHRONY_UNSYNCED` |
| **`D07`** | `ros_heartbeat_isolation` | `desktop` | `saebyeokd`의 `/proc/<pid>/maps`에 `librcl` / `rclpy` 미적재(`0건`) 확인. `saebyeok-heartbeat.service` 활성 시 최근 지터 `< 50 ms` 및 `saebyeok-*` 프로세스의 `/cmd_vel*` 발행자 `0건` 확인 | `FAIL: E_ROS_ISOLATION_BREACH` |
| **`D08`** | `kernel_sandbox_selftest` | `desktop` | 실제 자식 프로브를 포크해 `unshare(CLONE_NEWUSER|CLONE_NEWNET)` + `Landlock` + `seccomp-bpf` + `cgroup v2` 생성 후 `AF_INET` 소켓이 `ENETUNREACH`로 막히고 `0`으로 종료되는지 `50 ms` 내 실측 | `FAIL: E_USERNS_RESTRICTED` \| `E_SANDBOX_FAIL` |
| **`D09`** | `zero_secret_and_perms` | 공통 | `~/.config/saebyeok`(모드 `0700`), 설정/세션 파일(`0600`), 소유자 `uid == geteuid()` 감사 + `.mcp.json`, `opencode.json`, `models.json`, `~/.codex/config.toml` 내 평문 비밀 토큰·이메일 `0건` 스캔 | `FAIL: E_PLAINTEXT_SECRET_FOUND` \| `E_INSECURE_PERMS` |
| **`D10`** | `orca_and_providers` | 공통 | `orca_resolver`로 `ORCA_CLI_COMMAND` / `orca-ide` 확인(`which orca`가 `/usr/bin/orca` 스크린리더를 가리키고 shim이 없으면 `WARN` 안내). `opencode2` 및 `pi` 설정 파일 내 `saebyeok` 프로바이더 스키마 유효성 확인 | `WARN: W_ORCA_SCREENREADER_SHADOW` \| `W_PROVIDER_NOT_CONNECTED` |
| **`D11`** | `mcp_stdio_roundtrip` | `desktop` | `saebyeok mcp --transport stdio` 인프로세스 파이프로 `initialize` → `tools/list`(5종 도구 일치) → `ping` 왕복(`< 20 ms`) 및 `262,144 B` 프레이밍 가드 상수 활성 검증 | `FAIL: E_MCP_HANDSHAKE_FAILED` |
| **`D12`** | `tailscale_remote_guard` | `laptop` (데스크톱은 TS 활성 시) | `tailscale status --json` 및 `tailscale funnel status` 확인: Tailnet(`100.64.0.0/10`) 온라인 여부, **`Tailscale Funnel` 공개 노출 `0건` 강제(활성 시 즉시 `FAIL`)**, 원격 `HTTPS` TLS 1.2+ 인증서 및 Bearer 토큰 스코프(`infer`/`admin`) 확인 | `FAIL: E_FUNNEL_FORBIDDEN` \| `E_REMOTE_AUTH_FAILED` |

### 5.3 `saebyeok doctor --json` 출력 JSON Schema 및 종료 코드

- **종료 코드**:
  - `0`: 모든 활성 프로브 `pass` (또는 `skip`만 포함)
  - `10`: `fail`은 `0건`이나 `warn`이 `1건` 이상 존재 (예: VRAM Lease 점유 중, 프로바이더 미연결)
  - `20`: `fail`이 `1건` 이상 존재 (보안 위반, 데몬 다운, 시계 동기화 이탈, 샌드박스 불가)

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://saebyeok.local/schemas/doctor-report.v1.json",
  "type": "object",
  "additionalProperties": false,
  "required": ["status", "exit_code", "role", "timestamp_utc", "summary_line", "gateway", "vram", "checks"],
  "properties": {
    "status": { "type": "string", "enum": ["ok", "warn", "fail"] },
    "exit_code": { "type": "integer", "enum": [0, 10, 20] },
    "role": { "type": "string", "enum": ["desktop", "laptop"] },
    "timestamp_utc": { "type": "string", "format": "date-time" },
    "summary_line": { "type": "string", "maxLength": 240 },
    "gateway": {
      "type": "object",
      "additionalProperties": false,
      "required": ["endpoint", "reachable", "latency_ms", "hmac_verified"],
      "properties": {
        "endpoint": { "type": "string" },
        "reachable": { "type": "boolean" },
        "latency_ms": { "type": ["number", "null"] },
        "hmac_verified": { "type": "boolean" }
      }
    },
    "vram": {
      "type": ["object", "null"],
      "additionalProperties": false,
      "required": ["total_mib", "used_mib", "temp_c", "active_lease"],
      "properties": {
        "total_mib": { "type": "integer" },
        "used_mib": { "type": "integer" },
        "temp_c": { "type": "integer" },
        "active_lease": {
          "type": ["object", "null"],
          "additionalProperties": false,
          "required": ["holder", "need_mib", "ttl_secs"],
          "properties": {
            "holder": { "type": "string" },
            "need_mib": { "type": "integer" },
            "ttl_secs": { "type": "integer" }
          }
        }
      }
    },
    "checks": {
      "type": "array",
      "minItems": 12,
      "maxItems": 12,
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["id", "name", "verdict", "code", "latency_ms", "detail_ko", "remediation"],
        "properties": {
          "id": { "type": "string", "pattern": "^D(0[1-9]|1[0-2])$" },
          "name": { "type": "string" },
          "verdict": { "type": "string", "enum": ["pass", "warn", "fail", "skip"] },
          "code": { "type": "string" },
          "latency_ms": { "type": "number", "minimum": 0.0 },
          "detail_ko": { "type": "string" },
          "remediation": { "type": ["string", "null"] }
        }
      }
    }
  }
}
```

---

## 6. 테스트 매트릭스 및 결정론적 검증 게이트 (Anvil / DoD)

모든 테스트는 실제 외부 인터넷 없이 결정론적 로컬 목(Mock Unix Socket Gateway) 및 실기기 스모크(`#[ignore = "requires_saebyeokd_e3"]` 분리)로 구성하며 `cargo test -p saebyeokctl --release`에서 **100% 통과(`0 fail`)**해야 한다.

### 6.1 단위 · 통합 · 보안 테스트 케이스 명세 (총 34개 필수 게이트)

#### A. `saebyeok agent` 호환성 및 5중 예산 게이트 (`tests/agent_cli_contract.rs`)
1. `test_agent_help_contains_beot_required_flags`: `saebyeok agent --help` 출력에 `Beot` `review_support()`가 검사하는 12개 필수 플래그 문자열이 모두 존재하는지 검증.
2. `test_agent_model_id_regex_blocks_option_injection`: `--model "--allow-unsafe"` 또는 공백/개행 포함 모델 ID 입력 시 게이트웨이 요청 전 `exit 2`로 차단.
3. `test_agent_json_schema_beot_review_roundtrip`: `Beot` `REVIEW_SCHEMA`(`verdict: pass|reject|opinion`, `additionalProperties: false`)를 `--json-schema`로 전달했을 때 `stdout`이 단일 유효 JSON이고 `result` 및 `structured_output`이 스키마를 100% 통과하며 `total_cost_usd == 0.0`임을 검증.
4. `test_agent_output_schema_file_codex_compat`: `--output-schema schema.json -o last.txt -`로 `stdin` 프롬프트 주입 시 `last.txt`(`0600`)에 스키마 일치 JSON이 원자적으로 기록됨을 검증.
5. `test_agent_stream_json_auraji_monotonic_zero_cost`: `--output-format stream-json` 출력의 모든 NDJSON 줄을 파싱하여 `system(init) -> step_update* -> result` 순서, 모든 `cost_usd == 0.0`, `total_cost_usd == 0.0`, 허용 도구 외 `tool_name` `0건` 검증.
6. `test_agent_strict_mcp_config_ignores_ambient_mcp_json`: 작업 폴더에 `.mcp.json`이 존재해도 `--strict-mcp-config`(인자 없음) 실행 시 외부 MCP 서버가 `0개` 마운트됨을 검증.
7. `test_agent_output_meter_hard_cuts_at_4mib`: 목 게이트웨이가 `5 MiB` 무한 스트림을 흘릴 때 `OutputMeter`가 정확히 `4 MiB` 시점에 스트림을 끊고 `exit 74`로 종료하는지 검증.
8. `test_agent_vram_leased_returns_exit_75_no_cloud_fallback`: 게이트웨이가 `423 Locked` / `VRAM_LEASED`(`holder: "auraji-sac-train"`)를 반환할 때 외부 네트워크 시도 `0건` 및 `exit 75` + `subtype: "error_vram_leased"` 반환 검증.

#### B. Linux 커널 샌드박스 & 시크릿 스크러버 게이트 (`tests/linux_sandbox_security.rs`)
9. `test_sandbox_read_only_blocks_workspace_write_erofs`: `--sandbox read-only` 내부에서 워크스페이스 파일 생성/수정 시도 시 커널 `EROFS`로 실패하는지 검증.
10. `test_sandbox_unmounts_ssh_and_dotenv_enoent`: 호스트에 임시 픽스처 시크릿 폴더와 `.env`를 만든 뒤 샌드박스 내부에서 열람 시도 시 `ENOENT`(미마운트) 또는 `ERR_SECRET_PATH_BLOCKED`가 반환되는지 검증.
11. `test_sandbox_clone_newnet_blocks_loopback_and_internet`: 샌드박스 내부 프로세스가 `127.0.0.1:8081` TCP 및 외부 IP `connect()`를 시도할 때 모두 `ENETUNREACH`로 차단되고 오직 부모 `SEQPACKET` FD만 열려 있는지 검증.
12. `test_sandbox_fail_closed_when_userns_disabled`: 네임스페이스 초기화 실패 주입(Mock syscall `EPERM`) 시 비격리 명령이 절대 실행되지 않고 `exit 77`로 즉시 중단되는지 검증.
13. `test_sandbox_strips_ld_preload_and_bash_env`: 부모 환경에 `LD_PRELOAD=/tmp/evil.so`, `BASH_ENV=/tmp/rc`를 설정하고 스폰했을 때 자식 환경에서 완전히 제거되었는지 검증.
14. `test_stream_scrubber_cross_256b_chunk_boundary`: 비밀 토큰과 이메일 문자열이 정확히 스트리밍 청크 경계(예: 절반은 청크 1 끝, 절반은 청크 2 시작)에 걸쳐 들어올 때 `StreamScrubber`가 누수 없이 `<REDACTED>`로 치환하는지 검증.

#### C. `saebyeok mcp` 256 KiB 프레이밍 · 5대 도구 · HTTP 방어 게이트 (`tests/mcp_server_contract.rs`)
15. `test_mcp_frame_262144_accepted_262145_poisons_before_json_parse`: 개행 포함 `262,144 B` 유효 요청은 정상 응답하고, 개행 없는 `262,145 B` 바이트 열 주입 시 JSON 디시리얼라이저 카운터 `0회` 호출 상태에서 즉시 `-32600`(`stream poisoned`) 반환 후 스트림이 닫히는지 검증.
16. `test_mcp_client_adaptive_byte_cap_utf8_safe`: `clientInfo.name = "antigravity"`일 때 다중바이트 한글 응답이 `8,800 B` 이하의 유효한 UTF-8 경계에서 깨짐 없이 절단되고, `"codex"`일 때 `16,384 B` 캡이 적용되는지 검증.
17. `test_mcp_zero_secret_rejects_plaintext_token_in_config`: `.mcp.json`의 `env` 또는 `args`에 토큰 패턴이 들어 있을 때 `exit 78`로 기동을 거부하는지 검증.
18. `test_mcp_http_rejects_bad_host_421_and_browser_origin_403_before_body`: `POST /mcp`에 잘못된 `Host` 전송 시 `421`, 외부 `Origin` 헤더 전송 시 바디 스트림 `poll_frame()` `0회` 상태에서 즉시 `403`, `Content-Length: 262145` 전송 시 `413`, 비인가 원격 요청 시 `401` 반환 검증.
19. `test_mcp_tools_list_and_5_tools_schema_validation`: `tools/list`가 정확히 5종 도구를 반환하고, 각 도구 호출 결과(`structuredContent`)가 §3.2의 JSON Schema를 100% 통과하는지 검증:
    - `saebyeok_summarize`: 줄 범위 슬라이싱 및 `파일:줄` `evidence_ref` 포함 확인.
    - `saebyeok_review_local`: `.env` 타깃 포함 시 `ERR_SECRET_PATH_BLOCKED` 거부 및 정상 diff에 대한 `verdict` 반환 확인.
    - `saebyeok_korean_polish`: `style: "threads_500"`에 620자 초안 입력 시 `char_count <= 500` 및 `within_char_gate == true` 결정론적 검증.
    - `saebyeok_vision_ocr`: `184,321 B` `image_base64` 입력 거부 및 로컬 PNG `image_path` `fast_cpu` 모드 `0 MiB VRAM` 추출 검증.
    - `saebyeok_embed_query`: 인덱스 미존재 폴더에서 `mode_executed == "lexical_fallback"` 무지연 검색 및 스니펫 반환 검증.

#### D. Orca 연동 (`connect` · `acp`) 게이트 (`tests/orca_connect_and_acp.rs`)
20. `test_connect_dry_run_does_not_touch_filesystem`: `saebyeokctl connect` (`--apply` 없음) 실행 시 `opencode.json` 및 `models.json`의 `mtime`과 바이트 해시가 불변이고 diff만 출력되는지 검증.
21. `test_connect_opencode2_preserves_jsonc_comments_and_other_providers`: 주석(`//`)과 기존 커스텀 프로바이더가 있는 `opencode.json`에 `--apply` 후 주석·타 프로바이더가 보존되고 `provider.saebyeok`만 주입되며 `.saebyeok.bak`(`0600`)이 생성되고 `--disconnect --apply` 후 원상 복구되는지 검증.
22. `test_connect_pi_atomic_merge_and_zero_secret`: `~/.pi/agent/models.json` 병합 후 `apiKey`가 `"$SAEBYEOK_API_KEY"` 환경변수 참조이고 평문 비밀값이 `0건`임을 검증.
23. `test_orca_resolver_blocks_usr_bin_orca_screen_reader`: 가짜 `/usr/bin/orca`(GNOME 스크린 리더 헤더 모사)만 `PATH`에 있을 때 이를 실행하지 않고 `ScreenReaderShadowDetected` 경고를 반환하며 `orca-ide`를 우선 선택하는지 검증.
24. `test_acp_lifecycle_and_cancel_stops_gpu_stream_under_50ms`: `initialize -> session/new -> session/prompt` 스트리밍 도중 `session/cancel` 알림 전송 시 `50 ms` 이내에 백엔드 소켓이 닫히고 `{"stopReason": "cancelled"}` 응답이 도착하는지 검증.
25. `test_acp_write_tool_enforces_request_permission_gate`: `code` 모드에서 파일 수정 도구 호출 시 `session/request_permission` 역요청 없이 파일이 절대 변경되지 않으며, 클라이언트가 `reject_once` 응답 시 대상 파일 해시가 불변인지 검증.
26. `test_acp_rejects_mid_session_model_switch`: 1턴 완료된 세션에서 `session/set_model` 호출 시 `-32004`(`MODEL_SWITCH_LOCKED`) 반환 검증.

#### E. `saebyeok doctor` 결정론적 프로브 게이트 (`tests/doctor_probes.rs`)
27. `test_doctor_default_output_is_strictly_single_line`: `OK` / `WARN` / `FAIL` 모든 상태에서 기본 `saebyeok doctor` `stdout`이 정확히 1줄(`<= 240자`, 개행 1개)인지 검증.
28. `test_doctor_fails_exit_20_on_wildcard_bind_or_tailscale_funnel`: `0.0.0.0:8081` 바인딩 또는 Tailscale Funnel 활성 픽스처 주입 시 `exit 20` 및 `D01:E_PUBLIC_BIND_FORBIDDEN` / `D12:E_FUNNEL_FORBIDDEN` 반환 검증.
29. `test_doctor_warns_exit_10_when_vram_leased`: `auraji-sac-train` Lease 활성 상태에서 `exit 10` 및 `D04:W_VRAM_LEASED` 반환 검증.
30. `test_doctor_fails_exit_20_when_chrony_offset_exceeds_10ms`: `chronyc` 오프셋 `+14.2 ms` 픽스처에서 `D06:E_CHRONY_UNSYNCED`(`exit 20`) 반환 검증.

### 6.2 마일스톤별 실행 검증 명령 및 숫자 기반 완료 기준 (DoD)

```bash
# 1) 정적 계층 · 린트 · 타입 · 비밀값 0건 게이트
cargo xtask layers && \
cargo clippy -p saebyeokctl --all-targets -- -D warnings && \
cargo test -p saebyeokctl --release

# 2) 문서 및 설정 내 비밀값 · 이메일 혼입 0건 정적 스캔 (종료 코드 0 및 매치 0줄 필수)
! rg -n -e '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}' \
        -e '(sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)' \
        docs/specs/02_AGENT_CLI_MCP_ACP.md crates/saebyeokctl/

# 3) M2 실기기(E3) Orca 직결 및 진단 스모크
saebyeokctl connect --target opencode2,pi --apply && \
saebyeok doctor && \
"${ORCA_CLI_COMMAND:-orca-ide}" agent models | rg 'saebyeok/'
```

| 검증 항목 | 목표 수치 (합격선) |
| :--- | :--- |
| `saebyeokctl` E코어 핀닝 위반 스레드 수 | **`0개`** (모든 워커 `AllowedCPUs ⊆ {16..23}`) |
| `--json-schema` (`Beot` `REVIEW_SCHEMA` 등 4대 스키마) 파싱 실패율 | **`0.0%`** (골드셋 50건 전수 유효 JSON) |
| MCP `>= 262,145 B` 비정상 프레임 주입 시 JSON 파서 호출 횟수 | **`0회`** (바이트 리더 단계 100% 선차단 + `poisoned`) |
| 샌드박스 내부 외부 네트워크 소켓 연결 및 비밀 경로 접근 성공 건수 | **`0건`** (커널 `ENETUNREACH` / `ENOENT` / Fail-Closed `exit 77`) |
| `acp` `session/cancel` 수신 후 GPU 스트림 중단 지연 | **`< 50 ms`** (p99 기준) |
| `saebyeok doctor` 12개 프로브 총 실행 시간 (로컬 데스크톱) | **`< 500 ms`** (원격 노트북 `< 3,000 ms`) |
| 스펙·코드·주입 설정 파일 내 평문 비밀값 및 이메일 검출 건수 | **`0건`** |
