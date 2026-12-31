# Carbon-2 전수 조사 보고서: 개발 워크플로·스킬·규칙·자동화·MCP 생태계 분석

> **목적**: Ubuntu Linux 데스크톱(RTX 4070 SUPER 12GB, i7-13700K, 31GB RAM)에서 BlackBuddle/DAEHAN을 개조해 Linux 전용 로컬 AI 런타임 **'새벽(SAEBYEOK)'**을 리빌딩하기 위한 설계 입력 자료 수집
> **조사 방식**: 완전 읽기 전용(`E1` 파일 대조 / `E2` 읽기 전용 CLI 실행), 비밀 파일·민감 설정값·이메일 접근 및 기록 전면 배제

---

## 0. 핵심 결론 (Executive Summary)

1. **멀티 에이전트 + 단일 하네스 통합 구조**: 사용자는 **Orca**를 상위 워크스페이스·오케스트레이션 호스트로 두고, **Antigravity**(기본 총괄·설계·조사·UI), **Codex**(구현·교차 코드 리뷰·테스트), **Claude Code**(설계 독립 검토·교차 리뷰·요약) 3종 에이전트를 **`clew`(구 `wisp`, v2.0.0 Rust 바이너리)** 하나로 동기화해 운용한다.
2. **토큰·컨텍스트 경제학의 극대화**: 상시 스킬은 코어 7~11개만 켜고 나머지 94개 공용 스킬은 16개 도메인 모드(`clew mode`)와 절 단위 슬라이싱(`clew skill --toc/--section`)으로 온디맨드 주입한다. 셸/검색은 초저지연 인프로세스 MCP 서버 **`clew-sh`**(`run_batch`, 기본 출력 캡 8.8KB~16KB)가 전담하며, 300줄 이상 자료 읽기는 읽기 전용 경량 서브에이전트(**`summarizer`**)로 격리한다.
3. **결정론적 가드 + 사람 승인 경계(Human Gate)**: 모든 자동화 파이프라인(`Threads_auto`, `slide-capture` + Sidecar, `vault` 세컨드 브레인, `Beot`, `Auraji`)은 **① 파일시스템(Markdown/JSONL) 상태 버스 → ② 무토큰(Zero-Token) 정적 가드 선검증 → ③ AI 초안/복기/제안 → ④ 사람 전용 승인 게이트(`결재:` / `--publish` / 비밀번호 세션 / `clew approve`)**의 동일 아키텍처를 따른다.
4. **Python 프로토타입 → Pure-Rust 런타임 수렴**: `clew v2`, `clew-sh`, `Beot v4`, `Auraji v2`, `slide-capture` 모두 핵심 인프라를 무의존성·저지연·크로스플랫폼 **Rust 바이너리**로 구축하거나 재설계 중이다.
5. **'새벽(SAEBYEOK)'의 최적 포지셔닝**: RTX 4070 SUPER **12GB VRAM** 제약상 프론티어 총괄 모델을 대체하는 용도가 아니라, 기존 워크플로의 **Tier-0 로컬 추론·요약·문서(한국어/HWPX)·OCR·민감 코드(수업 과제/로컬 데이터) 전용 엔진**으로 결합해야 한다. 이를 위해 **OpenAI Responses/Chat 호환 API(엄격한 JSON Schema 툴콜링)**, **Anthropic `/v1/messages` 호환 프록시(`summarizer` 무비용화)**, **양방향 MCP(서버 노출 + `clew-sh`/`codebase-memory-mcp` 클라이언트 호출)**, **Gazebo/RL 공존을 위한 동적 VRAM 언로드(Slot Eviction) API**가 필수다.

---

## 1. 반복 사용하는 CLI · MCP 서버 · 스킬/모드 · 멀티에이전트 협업 패턴

### 1.1 핵심 CLI 및 훅(Hook) 실행 계층

| 도구 / 바이너리 | 확인 근거 | 핵심 역할 및 반복 사용 패턴 | Linux('새벽') 이식 시 핵심 주의점 |
|---|---|---|---|
| **`orca`** (`orca-ide`) | `E2` `orca --help`, `orca skills get orca-cli`, `orca skills get orchestration` | 워크트리(`worktree create/list/ps`), 에이전트 생명주기(`agent launch/list/read/send/wait`), 감독형 워커(`orchestration worker-start/send/reply/worker-read`), 플러그인(`plugin`), 크론 자동화(`automations`), 원격 호스트(`host`: `jetson`, `nova-train`, `zemma-tc`) 관리. 동일 계열 `madang`(`madang-ide`) 스킬도 공존 | Linux에서 bare `orca` 실행 시 **GNOME 스크린 리더(`/usr/bin/orca`)가 실행되는 치명적 충돌**이 있음. 반드시 `ORCA_CLI_COMMAND` 환경 변수 우선 → 폴백 `orca-ide` 규칙 준수 |
| **`clew`** (`v2.0.0`) | `E1` `~/.clew/profile/profile.json`, `E2` `clew --help`, `clew mode`, `clew status` | `claude`·`codex`·`antigravity` 3종 에이전트의 전역 지시 파일 내 Managed Block(`<!-- BEGIN CLEW -->`~`<!-- END CLEW -->`) 관리, 94개 스킬 풀 라우팅(`mode`, `skill`), `.mcp.json` 배포(`mcp`), 에이전트 간 인계(`relay`), 승인형 규칙 진화(`evolve`), 보안·규칙 감사(`doctor`, `lens`, `rules`, `shield`, `probe`, `weekly`) | 이미 `DotoriLab/clew`에서 `clew-linux-x64` 단일 바이너리 배포 구조를 갖춤. `새벽`을 제4의 에이전트 타겟 또는 로컬 백엔드로 등록 가능 |
| **`clew-sh`** (`fastsh`) | `E1` `mcp/clew-sh/instructions.md`, `E2` `clew-sh --help`, `clew-sh stats` | 인프로세스 POSIX 명령 실행기 및 stdio MCP 서버. `rg`, `fd`, `outline`, `slice`, `awk`, `jq`, `sed`, `diff`, `fetch` 내장. `run_batch`로 최대 32개 병렬/DAG(`id`/`after`) 실행 및 출력 바이트 상한(AGY 8,800B / Claude·Codex 16,384B) 강제. `clew-guard`로 비밀 파일 읽기 및 30초 이상 포그라운드 `sleep` 원천 차단 | 에이전트들이 `python -c`나 무거운 셸 호출 대신 `clew-sh`의 `run_batch`를 기본 셸로 호출하도록 전역 규칙화되어 있음 |
| **`clew-hook` & `orca-agent-hook`** | `E1` `~/.claude/settings.json`, `~/.codex/hooks.json`, `~/.gemini/config/hooks.json` | 3종 에이전트 모두에 이중 훅 체인이 걸려 있음: ① `orca-agent-hook`(세션 상태·대시보드·결재 신호 수집), ② `clew-hook <agent> <session_start\|turn_start\|pre_tool\|turn_end>`(턴 시작 규칙 리마인더, 위험 명령/비밀 가드, 세션 길이 경고, 진화 신호 수집), ③ Claude 전용 `korean-reply-guard.mjs`(영문 위주 답변 Stop 차단 후 한국어 재작성 강제) 및 컴팩트 직후 `HANDOFF` 자동 읽기 훅 | `새벽`이 에이전트 루프를 직접 돌거나 Claude/Codex 백엔드로 동작할 때 훅의 JSON 입출력(`{"decision":"block","reason":"..."}`)과 충돌하지 않아야 함 |

### 1.2 MCP 서버 생태계

`orca mcp list` 조회 결과(`E2`), Orca 호스트 자체에는 MCP 서버를 등록하지 않고 **에이전트별 설정 파일(`~/.codex/config.toml`, Antigravity `mcp/` 등)과 프로젝트 `.mcp.json` 카탈로그(`clew mcp apply`)**를 통해 stdio/HTTP MCP를 직접 연결한다.

1. **`clew-sh` (상시 핵심 · stdio MCP)**:
   - 도구(Lazy 로딩): `run`, `run_batch`, `session`.
   - 특징: 고아 파이프 행(orphan-pipe hang) 방지, 반복 빌드/테스트 출력 폴딩(`compact: true`), `clew-guard:secret-read` 내장(실제 조사 중 `mcp_config.json` 접근을 자동 차단함을 `E2`로 확인).
2. **`codebase-memory-mcp` (상시 핵심 · stdio MCP)**:
   - 바이너리: `~/.clew/bin/codebase-memory-mcp.exe` (`E1` `~/.codex/config.toml`, `mcp/codebase-memory-mcp/instructions.md`).
   - 도구(Lazy 로딩 16종): `index_repository`, `search_graph`, `trace_path`, `get_code_snippet`, `get_file_outline`, `query_graph`(Cypher), `get_architecture`, `detect_changes`, `search_code`, `manage_adr` 등.
   - 특징: AST/호출 그래프 기반 구조 탐색 및 diff 영향 범위(`detect_changes`) 분석, `auto_watch` 자동 증분 인덱싱.
3. **`Beot` (자체 개발 · 멀티 에이전트 팀 협업 MCP 서버)**:
   - 근거: `E1` `vault/project/Beot-src.md`, `vault/wiki/MCP-서버-입구-워커-보안-방어-체크리스트.md`.
   - 특징: Pure-Rust(`v4.0.4`) 기반 `/mcp`, `mcp-bridge`, rustls HTTPS/SSE 지원. 외부/타 팀원 입력은 `as_data()` 출처 태깅 + `mask()` 토큰 마스킹 후 에이전트에 전달하고, `main` 병합은 에이전트 토큰이 아닌 **사람 비밀번호 로그인 세션**만 통과시킨다.
4. **`Auraji` (자체 개발 · 강화학습 자동 복기 MCP 서버)**:
   - 근거: `E1` `vault/project/Auraji-main.md`, `vault/wiki/시뮬레이터-독립-코어-MCP-복기-재학습-폐루프.md`.
   - 특징: Gazebo/ROS2 시뮬레이터와 독립된 코어가 학습 지표·실패 궤적을 stdio MCP(`auraji-mcp`)로 노출하면, 에이전트가 1회 복기 후 보상 가중치를 제안하고 정적 가드가 범위 위반 여부를 판정해 무인 재학습 폐루프를 구동한다.

### 1.3 스킬·모드 아키텍처 및 모델/토큰 운용 규칙

- **코어 상시 스킬 (컨텍스트 최소화를 위해 7~11개만 활성)**:
  - `spec`: 2개 이상 파일 수정 전 5항목(목표, 비목표, 수정 범위, 실패 조건·경계, 검증 명령 + `BLUEPRINT.md` 오라클) 10~20줄 합의.
  - `anvil`: 실패 테스트 선확인(Red) → 최소 수정(Green) → 회귀·성능 실측(Refactor). 추측 수정 및 빈 예외 삼킴 금지.
  - `maestro`: 멀티 에이전트 총괄 표준 운영 절차(과분할 방지, 멈춤 15분 판정, 경량 모델 2회 연속 실패 시 상위 모델 에스컬레이션, `prepared` 계획과 `observed` 실행 증거 분리).
  - `orchestration` / `orca-cli` / `orca-computer-use`: Orca 워크트리·워커·내장 브라우저·백그라운드 GUI 제어.
  - `handoff`: 실행 출력이 확인된 완료만 적는 `HANDOFF.md`(컴팩트 직전엔 `HANDOFF.compact.md`) 작성 + 기술 삽질은 `docs/함정_기록.md`에 append-only 원본 누적.
  - `ship`: 커밋/배포 전 7단계(원격 `git fetch`, 파급 범위, 비밀값/절대경로 세척, 테스트/린트/기동, `결정_기록.md`, 문서, `ROADMAP.md`) 실측 점검.
  - `evolve`: 사용자가 `/evolve`를 명시 입력했을 때만 `clew evolve --prepare`로 규칙 진화 제안 생성.
  - `governor`: 실물 하드웨어(Serial, ROS2, CAN) 연결 시에만 활성화되는 폐루프 PID 오토튜너(`try/finally` `STOP` 강제 보장, 폭주·발진·스톨 즉시 자동 중단).
- **16개 온디맨드 도메인 모드 (`~/.clew/skills/` 공용 풀 94개)**:
  - `core`(7), `ui`(13: `frontend-design`, `clash` 등), `motion`(9), `brand`(8: `stageshow`, `anatomy` 등), **`hwpx`(11: `hwpx-core`, `hwpx-gongmun`, `gongmun-style`, `hwpx-edit`, `hwpx-table`, `hwpx-security`, `hwpx-from-image` 등 — `~/.claude/settings.json`에 `hwpx-docs@blackbuddle` 플러그인 키도 존재)**, `office`(9: `folio`, `tone`, `docx`, `pdf`, `pptx`, `xlsx`), `ponytail`(7: `ponytail-review/audit/debt`), `egm`(10: `egm-review`, `egm-drift-report` 등 다중 에이전트 아키텍처 심사), `qa`(4: `improve`, `comb`, `qa-guard`), `obsidian`(8: `recall`, `defuddle`, `obsidian-cli` 등), `research`(5: `assay`, `stem`), `security`(`sec-audit`), `backend`(`backend-db`, `stack-craft`), `mobile`(`mobile-app`), `infra`(`infra-ops`), `hw`(`wire`, `anatomy`).
- **모델 계층화 및 노력 수준(`Effort Level`) 규칙 (`노력수준_모델운용.md`, `하이쿠_요약_시스템.md`)**:
  - 세션 중 모델 변경 금지(전체 대화 재전송으로 인한 캐시 깨짐·토큰 낭비 방지). 기본 모델을 고정하고 작업 전 노력 수준(`낮음/low`=문서·커밋, `보통/medium`=일반 구현·시험, `높음/high`=설계·리뷰·2회 실패 디버깅, `xhigh`=별도 상위 모델 세션 숙의)과 1줄 이유를 선언.
  - 설치된 모델 카탈로그(`E2` `orca agent models`): Claude(`Opus/Sonnet 5.5~5.6`, `Haiku 5.5`, Fable은 전역 규칙으로 사용 금지), Codex(`gpt-6.1-sol` 기본, `gpt-6.3-astra` 등), Antigravity(`gemini-4-neon` 기본, `gemini-4-carbon`, `gemini-helium`, `gemini-4-hydrogen`, `Orchestrator`).
  - **릴레이 에이전트 4종 (`claude-config`)**: `summarizer`(Haiku / `low`, 읽기 전용, 300줄+ 자료 요약 전용, 답변 첫 줄 `📋 summarizer 사용` 의무화), `relay-design`(`high`), `relay-build`(`medium`, Codex에서는 `apply_patch` 강제 및 400자 이내 한국어 증거 보고), `relay-review`(`high`, 읽기 전용 결함 보고).

### 1.4 멀티에이전트 협업 패턴 (`collaboration.md` + `통합_작업방식.md`)

```text
[사용자] ──(결재: / 알림: / 확인: 신호 기반 승인)──▶ [총괄 세션: 기본 Antigravity Neon (대체 Claude)]
                                                         │
          ┌──────────────────────────────────────────────┼──────────────────────────────────────────────┐
          ▼                                              ▼                                              ▼
[내장 읽기 전용 하위 에이전트]                 [Orca 워커 1 (별도 Git Worktree)]              [Orca 워커 2 (구현자 외 다른 세션)]
- 자료 조사 · 긴 파일 요약 (summarizer)        - 구현·수정 (Antigravity → Codex → Claude)     - 독립 교차 리뷰 (Claude 또는 Codex)
- 동일 에이전트 설계/문서 검토                 - 트랙별 단일 파일 소유권 (1 File = 1 Owner)   - 구현자 자기평가 배제, diff+지시서만 전달
- 탭 생성 없음, 파일 수정 권한 없음            - 계약 변경은 docs/requests/ 요청서로만 제안   - 리뷰 전용(수정 권한 없음)
```

- **불신 기반 직접 검증 원칙**: 총괄은 워커의 "완료" 보고를 절대 그대로 믿지 않고 커밋 해시·변경 파일(`git show --stat`), 테스트 통과 수 및 종료 코드 0(`E2`), 실제 파일 내용(`E1`)/실화면(`E3`), 비밀값·이메일 혼입 여부를 직접 재검증한다.
- **정본 1개 원칙 (1 Fact = 1 Place)**: 대화 컨텍스트 대신 파일이 기억을 담당한다. 우선순위는 **사용자 최신 결정(`docs/결정_기록.md`) > 설계 문서(`PLAN.md`) > 코드 · `ROADMAP.md` · `HANDOFF.md`** 순이며, 기술 삽질은 `docs/함정_기록.md`에 누적한다.
- **동시성 및 공유 장비 슬롯 제어**: 평시 동시 워커 기본 3~5개(파일 비경합·결재 대기 ≤2 조건), 부재/야간 무인 진행(시간·범위·제외 사항 명시 승인 시에만 활성) 중에는 최대 3개 상한. **학습 PC 등 공유 하드웨어를 쓰는 워커는 장비 슬롯 수로 엄격히 제한**한다.

---

## 2. 자동화 파이프라인의 공통 아키텍처 분석

### 2.1 조사 대상 4대 파이프라인 구조 대조

| 파이프라인 | 언어 / 스택 | 입력 (Source) | 처리 및 정적 가드 (Process & Guard) | 출력 및 사람 경계 (Sink & Human Gate) |
|---|---|---|---|---|
| **`Threads_auto`** (`D:\02_Work\Threads_auto`) | Python + PowerShell + Chrome Headless + Markdown | GitHub 저장소 `README.md`, 실제 커밋 로그, 릴리즈 노트 (추측 금지) | ① 에이전트가 `tone_guide.md`(담백한 해요체) + `humanizer-ko`(26개 AI 문체 제거)로 `drafts/*.md` 작성(`<!-- post: N -->` 구분)<br>② `render_beot_visuals.py`가 HTML/CSS 카드를 Chrome `--headless=new` 2x PNG로 렌더링<br>③ `check_draft.py`가 포스트당 **500자 하드 게이트** 검사 | Base64 UTF-8 클립보드 복사(`--copy N`) 및 `published/` 원자적 이동(`--publish`). **`.env`/API 토큰 에이전트 접근 금지, 최종 발행·소통은 사람 직접 수행** |
| **`slide-capture` + Sidecars** (`D:\02_Work\slide-capture`, `~/.gemini/config/sidecars/`) | Rust (`eframe`/`egui` + `windows` v0.58 + `crossbeam-channel`) + Antigravity Cron Sidecar | 강의 창 실시간 프레임(WGC / PrintWindow 폴백) 및 Padlet 강의 보드 | ① 캡처 워커가 200~2000ms 클램프 폴링 + ROI/마스크 시그니처 상태머신(`SlideDetector`)으로 중복·검은 화면 필터링(`bounded(1)` 프리뷰)<br>② `OcrWorker`(`bounded(32)` 큐)가 백그라운드 WinRT OCR 인덱싱<br>③ 무의존성 자체 PDF 1.4 라이터(`slides.pdf`) 및 `slides.md` 출력 | 매일 18:00 `daily-slide-study` 및 09/13/17시 `padlet-lecture-sync` 사이드카가 `agentapi new-conversation`으로 빈/중복 캡처를 `_excluded`로 격리하고 초보자용 한국어 `study_note.md` / `study_summary.md` 생성 |
| **`orca 관리` (`vault` + `custom-plugins` + `automations`)** (`D:\04_Keep\orca 관리`) | Markdown(YAML) + TypeScript(Orca `trusted-worker` 플러그인) + 11개 Antigravity Cron | `inbox/` 무마찰 메모 + `orca repo/worktree list --json` 외부 프로젝트 Git 메타데이터 | ① **외부 저장소 완전 Read-Only** 증분 스캔(`last_synced_commit` 기준) → 프로젝트당 단일 파일 `project/<이름>.md` 갱신<br>② **Strict Wiki Gate**: 완료·발행된 `output/`(`harvested: false`)만 `/harvest`로 `wiki/`에 원자적 정제<br>③ 플러그인 3종: `my-token-pulse`(실시간 토큰/TPS·80% 한도 경고), `hive`(Swarm/Subagent JSONL 벌집 시각화), `beacon`(원격 Linux SSH GPU/RAM 모니터) | 파일 이동·병합·위키 생성은 **제안 후 승인(Proposal-First)** + `_index.md` 동기화 + `_log.md` append-only 기록. 매일 22:00 `/harvest` 대화형 자동화 등 11개 스케줄 가동 |
| **`clew` (`wisp`) & `Auraji` & `Beot`** | Python → **Pure-Rust 다중 크레이트(VER2)** + 슬림 UI | 에이전트 트랜스크립트, 볼트 교훈, RL 학습 에피소드, 팀원 브랜치 제출(`sha`) | ① L0 순수 도메인/스키마 크레이트(`modes.json` / `auraji-schema` SSOT)와 어댑터 분리<br>② 에이전트 실행 전후 정적 보안 가드(`clew-guard`, `safety_policy`, `untrusted.mask()`, 5단 예산/샌드박스, Jaccard 0.6 중복 제거) | 규칙 진화(`clew approve`), 가지치기 승인(`approve-prune`), 코드 병합(사람 비밀번호 세션) 모두 **사람 최종 승인 게이트**를 통과해야만 상태 반영 |

### 2.2 공통 아키텍처 7대 설계 불변식 (Design Invariants)

'새벽(SAEBYEOK)' 런타임은 사용자의 아래 7가지 아키텍처 습관과 결이 맞아야 이질감 없이 흡수된다.

1. **File-as-State & Index-First**: 무거운 외부 DB 서버 대신 로컬 파일시스템(YAML Frontmatter Markdown, HTML 주석 마커, JSONL, 단일 스냅샷 SQLite WAL)을 상태 버스로 삼고, 탐색 시 `_index.md` 또는 `--toc` 목차를 먼저 읽어 I/O와 컨텍스트 낭비를 막는다.
2. **Zero-Token Deterministic Guard First**: 형식 검증(글자 수, 한/영 비율, 스키마, 범위 상한)과 보안 차단(비밀 파일 접근, `sed -i`/강제 푸시 차단, 토큰 마스킹)은 LLM에게 맡기지 않고 **0토큰 정적 코드/훅**에서 선제 차단한다.
3. **Single-Writer & Read-Only Observer**: 모든 파일·저장소는 한 시점에 단일 작성자만 가지며, 모니터링·수확·요약 파이프라인(`vault /harvest`, `hive`, `token-pulse`, `summarizer`)은 대상에 대해 엄격한 읽기 전용을 지킨다.
4. **Bounded Resource & Backpressure**: `bounded(1)` 프레임 드롭 채널, `bounded(32)` OCR 큐, 64개 LRU 썸네일 캐시, 4MB 트랜스크립트 tail 읽기(`korean-reply-guard.mjs`), 8,800B `clew-sh` 출력 상한처럼 **메모리·VRAM·컨텍스트 폭주를 막는 하드 캡**을 모든 경계에 둔다.
5. **Human-in-the-Loop Commit Gate**: AI는 초안·분석·패치·제안까지만 수행하고, 비가역 행위(발행, 병합, 삭제, 전역 규칙 변경)는 반드시 명시적 사람 승인 신호 뒤에만 실행한다.
6. **Contract-Driven Core / Adapter Split**: 코어 엔진에 특정 앱·시뮬레이터·클라우드 종속 로직을 섞지 않고 명시적 스키마 계약으로 분리한다.
7. **Linux 이식 병목 지점 명확화**: 현재 자동화 중 Windows 종속성이 남아 있는 지점은 ① `slide-capture`의 `windows` 크레이트(WGC, PrintWindow, WinRT `Windows.Media.Ocr`), ② `Threads_auto/scripts/check_draft.py`의 `powershell Set-Clipboard`, ③ 일부 훅의 `cmd.exe`/`powershell.exe` 래퍼다. `clew` 본체와 `orca-ide`는 이미 Linux 바이너리 및 가이드를 보유하고 있다.

---

## 3. '새벽(SAEBYEOK)' 런타임 결합을 위한 필수 인터페이스 설계 제언

대상 하드웨어(**Ubuntu Linux, RTX 4070 SUPER 12GB VRAM, i7-13700K 24스레드, 31GB RAM**)와 기존 워크플로를 결합하기 위해 '새벽'이 제공해야 할 6대 인터페이스 명세다.

### 3.1 표준 추론 API 계층 (Codex · Claude Code · 스크립트 직결)

1. **OpenAI 호환 API (`/v1/chat/completions`, `/v1/responses`, `/v1/models`, `/v1/embeddings`)**:
   - **Codex CLI 직결**: `~/.codex/config.toml`에 커스텀 `model_providers`로 등록해 `orca agent launch --agent codex --model <saebyeok-model>` 또는 로컬 코드 리뷰(`/codex:adversarial-review`의 로컬 대체 — `검토_선택표.md`에서 외부 전송이 금지된 **수업 과제·민감 코드 교차 검토용**)로 즉시 투입할 수 있어야 한다.
   - **`reasoning_effort` 매핑**: 사용자의 핵심 워크플로인 노력 수준(`low` / `medium` / `high`) 및 Codex `model_reasoning_effort` 필드를 수용해 추론 토큰 예산(thinking budget) 또는 경량/중량 어댑터 라우팅으로 매핑한다.
   - **엄격한 구조화 툴콜링 (Constrained Tool Calling)**: `tools` / `tool_choice` 및 `response_format`(`json_schema`) 요청 시 문법 제약 디코딩(Grammar/FSM constrained decoding)을 적용해 깨진 JSON을 절대 내보내지 않아야 한다(3회 실패 시 작업 중단 규칙 보호).
   - **스트리밍 `usage`·TPS 메타데이터**: `Token Pulse` 등 관제 도구가 입력/출력/캐시 토큰 수와 실시간 TPS를 집계할 수 있도록 SSE 청크 말미에 표준 `usage` 객체를 정확히 반환한다.
2. **Anthropic Messages 호환 엔드포인트 (`/v1/messages`) — 내장 또는 경량 브리지**:
   - **전역 `summarizer` 무비용화**: 사용자가 300줄 이상 로그·파일·검색 결과를 읽을 때마다 호출하는 `summarizer`(읽기 전용 Haiku 서브에이전트)와 11개의 일일/야간 정기 점검 프롬프트 중 단순 취합 작업을 로컬 RTX 4070 SUPER로 돌릴 수 있도록 `/v1/messages` 호환 계층을 제공하면 클라우드 주간 한도(80% 경고선) 소모를 대폭 줄일 수 있다.

### 3.2 양방향 MCP 인터페이스 (클라우드 에이전트와의 하이브리드 협업)

사용자는 Antigravity Neon·Claude Opus/Sonnet·Codex Sol/Astra를 메인 총괄·설계·구현에 계속 사용할 것이므로, **클라우드 에이전트가 필요할 때만 '새벽'을 로컬 GPU 도구로 부르는 구조**가 가장 자연스럽다.

1. **'새벽' as MCP Server (`saebyeok mcp` — stdio 및 로컬 HTTP/SSE)**:
   - `clew mcp print/apply`로 3종 에이전트(`.mcp.json` / `~/.codex/config.toml` / Antigravity `mcp/`)에 한 번에 등록 가능한 표준 MCP 서버 모드를 제공한다.
   - 권장 노출 도구(Lazy 로딩 친화적 간결한 스키마, 출력 바이트 상한 기본 8,800B 준수):
     - `saebyeok_summarize`: 대용량 로컬 로그·문서·트랜스크립트 슬라이스 한국어 핵심 요약 (`파일:줄` 근거 포함).
     - `saebyeok_review_local`: 외부 API 전송이 금지된 코드/과제/설정에 대한 로컬 독립 코드·보안 리뷰 (`reviewer != implementer` 충족).
     - `saebyeok_korean_polish` / `saebyeok_hwpx_assist`: BlackBuddle/DAEHAN 계보의 강점을 살린 한국어 공문서(`hwpx`·`gongmun-style`) 초안 생성 및 `humanizer-ko` 규칙 기반 AI 번역투 윤문.
     - `saebyeok_vision_ocr`: Linux로 이식될 `slide-capture` 및 강의 자료 파이프라인을 위한 로컬 슬라이드 이미지/문서 OCR·구조화 Markdown 추출(WinRT `Windows.Media.Ocr` 대체).
     - `saebyeok_embed_query`: `vault`(세컨드 브레인) `_index.md` 및 `wiki/` 로컬 시맨틱/하이브리드 검색 보조.
2. **'새벽' as MCP Client (자율 워커 모드 시)**:
   - '새벽'이 단독 에이전트/워커로 실행될 때, 사용자가 표준으로 강제하는 **`clew-sh` (`clew-sh mcp`)**와 **`codebase-memory-mcp`**를 stdio MCP 클라이언트로 직접 연결해 `run_batch`와 코드 그래프 조회를 수행할 수 있어야 한다.

### 3.3 Orca · `clew` · Linux 데스크톱 통합 인터페이스

1. **Linux CLI & 훅 규약 호환**:
   - Orca 호출이 필요한 모든 내장 스크립트/가이드는 `ORCA_CLI_COMMAND` 환경 변수를 최우선 참조하고, 미설정 시 Linux에서는 반드시 `orca-ide`를 호출하도록 고정한다(`orca` 단독 호출 절대 금지).
   - `clew` Managed Block(`<!-- BEGIN CLEW -->`), 프로젝트 루트 SSOT 문서(`HANDOFF.md`, `ROADMAP.md`, `PLAN.md`, `docs/결정_기록.md`, `docs/함정_기록.md`), 그리고 한국어 응답 강제 및 결재 태그(`결재:`, `알림:`, `확인:`) 규칙을 시스템 프롬프트 프리셋(`clew` 프로필 연동)으로 기본 지원한다.
   - 세션 트랜스크립트를 로컬 JSONL로 기록해 `Hive`(에이전트 토폴로지/트랜스크립트 뷰어), `Token Pulse`(TPS/사용량 추적), `clew evolve`(오프라인 `transcript_scan` 규칙 진화), `korean-reply-guard`와 호환되게 한다.
2. **12GB VRAM 공유 장비 슬롯 & 동적 메모리 관리 인터페이스 (핵심!)**:
   - RTX 4070 SUPER(12GB VRAM)는 로컬 LLM(7B~14B 양자화 기준 6~10GB VRAM)과 사용자의 로보틱스 작업(**Gazebo 시뮬레이션, ROS2 Nav2, `Auraji` 강화학습**)이 직접 경합하는 공유 장비다(`collaboration.md`의 "공유 장비 슬롯 제한" 대상).
   - 필수 런타임 제어 API / CLI:
     - `saebyeok status --json` 및 `GET /v1/runtime/status`: 현재 로드된 모델, 실시간 VRAM 점유량(MB), KV 캐시 크기, 활성 슬롯 수, GPU 온도/사용률 노출 (`local.beacon` 및 `Auraji` 감독 루프가 즉시 조회 가능).
     - **유휴 자동 언로드(Keep-Alive TTL)** 및 **즉시 VRAM 비우기(`saebyeok unload` / `POST /v1/runtime/unload`)**: 강화학습(`Auraji`)이나 Gazebo 기동 전 한 줄 명령으로 VRAM을 0MB로 반환하고, 필요 시 i7-13700K(24스레드) + 31GB RAM 기반 CPU/하이브리드 경량 폴백 모드로 전환할 수 있어야 한다.
     - **VRAM 하드 캡(`--max-vram-mb`) 및 Bounded Request Queue**: 동시 워커(최대 3~5개)가 동시에 로컬 추론을 호출해도 OOM으로 데스크톱/시뮬레이터가 죽지 않도록 단일/제한된 추론 큐와 KV 캐시 상한을 강제한다.

### 3.4 보안 및 가드레일 인터페이스 (Zero-Trust 계승)

- **네트워크 격리**: 기본 바인딩을 `127.0.0.1`(또는 Unix Domain Socket)로 고정하고, 외부 노출 옵션은 명시적 플래그와 토큰 인증 없이는 열리지 않게 한다.
- **내장 Secret & Untrusted Scrubber**: `clew-guard` 및 `Beot`의 `untrusted.py` 패턴을 계승해 ① `.env`, `*secret*`, `*token*`, `*key*`, `*credential*`, `auth.json`, `*.pem` 경로 접근을 런타임 차원에서 거부하고, ② 외부 입력(웹/문서/타 세션 데이터) 주입 시 출처 경계 태그(`as_data`)와 토큰·이메일 마스킹(`mask`)을 적용한다.

---

## 4. 확인한 것 vs 확인하지 못한 것 (증거 경계)

### 4.1 직접 확인한 것 (`E1` 파일 읽기 / `E2` 읽기 전용 CLI 종료 코드 0)

- **전역 협업·규칙·하네스 (`E1`, `E2`)**:
  - `C:\Users\이용빈\.agents\collaboration.md` 및 `~/.agents/skills/*` (`collaboration`, `madang-cli`, `maestro`, `orca-cli`, `orca-computer-use`, `orchestration`, `anvil`, `evolve`, `handoff`, `ship`, `spec` 목록 및 본문)
  - `C:\Users\이용빈\.clew\` 디렉터리 구조, `mode.json`, `profile/profile.json`, `runtime.json`/`app/2.0.0/manifest.json` 키 스키마, 94개 공용 스킬 디렉터리 목록, `clew --help`, `clew status`, `clew mode`, `clew mcp --help`, `clew skill --help`, `clew relay --help`, `clew-sh --help`, `clew-sh stats`
  - `C:\Users\이용빈\.claude\CLAUDE.md` 전문 및 `settings.json`의 비민감 최상위 키·플러그인 활성화 맵·`hooks`(16개 이벤트 및 `orca-agent-hook.exe` / `clew-hook.exe` / `reminder.txt` / `read-handoff-after-compact.ps1` 연결 구조)
  - `C:\Users\이용빈\.gemini\config\GEMINI.md`, `hooks.json`, `sidecars/daily-slide-study/sidecar.json`, `sidecars/padlet-lecture-sync/sidecar.json`, `skills/{anvil,spec,ship,handoff,evolve,governor,maestro,orchestration,orca-cli}/SKILL.md`
  - `C:\Users\이용빈\.codex\AGENTS.md`, `rules/clew.rules`, `hooks.json`, `config.toml`의 비민감 구조(기본 모델 `gpt-6.1-sol`, `model_reasoning_effort = "medium"`, `[mcp_servers.clew-sh]`, `[mcp_servers.codebase-memory-mcp]`, 활성 플러그인 및 워크스페이스 구조)
  - 현재 세션 등록 MCP 스키마(`mcp/clew-sh/{instructions.md,run.json,run_batch.json}`, `mcp/codebase-memory-mcp/instructions.md`) 및 `orca mcp list`, `orca --help`, `orca agent installed`, `orca agent models`, `orca plugin list`, `orca automations list`, `orca host list`, `orca environment list`
- **프로젝트 및 자동화 파이프라인 (`E1`)**:
  - `D:\04_Keep\orca 관리`: `HANDOFF.md`, `HANDOFF.compact.md`, `docs/결정_기록.md`, `docs/함정_기록.md`, `docs/PC교체_최종_계획_길B.md`, `custom-plugins/{my-antigravity-swarm-hive,my-remote-activity-monitor,my-token-pulse}/orca-plugin.json`, `vault/{CLAUDE.md,ROLES.md}`, `vault/wiki/{_index.md,시뮬레이터-독립-코어-MCP-복기-재학습-폐루프.md,MCP-서버-입구-워커-보안-방어-체크리스트.md,계약-기반-병렬-개발.md,관리-구간-기반-사용자-설정-보존-패턴.md}`, `vault/project/{wisp.md,Beot-src.md,Auraji-main.md,Project_Nova.md,옵시디언-캡처-및-주간-하베스트-루틴.md}`, `vault/output/2026-12-13-clew-v1.3.3-릴리즈.md`
  - `D:\02_Work\claude-config`: `README.md`, `claude/plugins/README.md`, `claude/hooks/korean-reply-guard.mjs`, `codex/agents/{relay-build.toml,summarizer.toml}`, `docs/{통합_작업방식.md,노력수준_모델운용.md,하이쿠_요약_시스템.md,검토_선택표.md}` 및 전체 트리 구조
  - `D:\02_Work\slide-capture`: `Cargo.toml`, `src/{main.rs,worker.rs,organizer.rs,ocr.rs}`, `src/session/export.rs` 및 전체 트리 구조
  - `D:\02_Work\Threads_auto`: `CLAUDE.md`, `config/tone_guide.md`, `scripts/{check_draft.py,render_beot_visuals.py}` 및 전체 트리 구조

### 4.2 확인하지 못한 것 (`미확인` — 보안 제약 준수 또는 조사 범위 외)

- **비밀값 보호 규칙에 따라 의도적으로 읽지 않은 파일**:
  - `~/.claude/settings.json` 내 `env` 객체의 실제 값 및 `~/.claude.json`, `.credentials.json`
  - `~/.codex/auth.json`, `cap_sid`, `installation_id`, 세션 SQLite/히스토리 원문
  - `~/.gemini/config/mcp_config.json` (`clew-guard:secret-read`가 비밀 가능 파일로 보호 중임을 확인하고 즉시 건너뜀)
  - 모든 조사 폴더 내 `.env`, `.env.*`, `*secret*`, `*token*`, `*key*`, `*.pem` 등 민감 파일 일체
- **지정된 조사 경로 외 외부 프로젝트의 실제 소스 코드**:
  - `D:\02_Work\wisp`(`clew` 소스 본체), `D:\02_Work\Beot-src`, `D:\03_Project_Nova\Auraji-main`은 `D:\04_Keep\orca 관리\vault\project\*.md`의 동기화 문서로 아키텍처와 커밋 이력을 확인했으나, 조사 대상 목록 외 경로이므로 해당 저장소 코드 자체는 직접 열지 않음.
  - 개조 원본인 **BlackBuddle/DAEHAN** 저장소 자체의 내부 코드와 모델 가중치 포맷(GGUF/Safetensors/vLLM/llama.cpp 여부), 그리고 타겟 Ubuntu Linux 머신(`jetson`, `nova-train`, `zemma-tc` 또는 신규 Linux 데스크톱)의 실제 드라이버/CUDA/Wayland 환경은 다른 조사 트랙 범위이므로 본 조사에서는 미확인(`~/.claude/settings.json`에 `"hwpx-docs@blackbuddle": false` 플러그인 식별자가 존재하는 것만 `E1`으로 확인).
