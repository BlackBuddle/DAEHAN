# Carbon-Deep-1 정밀 코드 조사 보고서: AI · 에이전트 · 네트워크 · OS 의존성 및 '새벽(SAEBYEOK)' 설계 입력

- **조사 일시**: 2026-12-30
- **조사 역할**: Carbon-Deep-1 (읽기 전용 줄단위 코드 정밀 조사)
- **목표 하드웨어/OS**: Ubuntu Linux Desktop · NVIDIA RTX 4070 SUPER (12GB VRAM) · Intel i7-13700K · 31GB RAM
- **조사 대상 7개 저장소**:
  1. `D:\02_Work\Beot-src` (Python v1~v3.0.x + Rust Workspace v4.0.4 + Cloudflare Worker + Web UI)
  2. `D:\02_Work\wisp` (Rust Workspace `clew`/`clew-hook`/`clew-*` + `tools/clew-sh` + `tools/clew-ui` + `packs/*`)
  3. `D:\02_Work\Threads_auto` (반자동 SNS 초안 검증·카드 렌더링 스크립트 + Meta/Cloudinary API 연동 문서)
  4. `D:\02_Work\Sky_Farm` (`Overland: Sky Farm` 배포/소개 저장소 — 정적 웹 데모 및 릴리스 안내)
  5. `D:\02_Work\slide-capture` (Rust `eframe`/`egui` + Win32/WinRT 강의 슬라이드 백그라운드 캡처·내장 OCR·PDF/MD 도구)
  6. `D:\01_Study\OPIC` (`필(筆) OPIc` React 19 + TypeScript + Vite 무서버 PWA — 실시간 Web Audio DSP + Gemini 2.5 Flash 오디오 채점)
  7. `D:\03_Project_Nova\Auraji-main` (Python v1.20.0 RL 자율 튜닝 루프·브리지·뷰어 + PyTorch/SB3/ROS 2 과제 팩 + `naru` 앱 + `ver2/` Rust Workspace 18개 크레이트)

---

## 0. 핵심 결론 요약 (Executive Architectural Findings)

1. **LLM 호출 아키텍처의 실체 — "SDK 직접 호출 1종 vs CLI 에이전트 서브프로세스 + MCP 브로커 3종"**:
   - 7개 저장소 전체에서 외부 LLM REST API를 애플리케이션 코드가 직접 호출하는 곳은 **`OPIC`의 Gemini 2.5 Flash 네이티브 오디오 멀티모달 호출 1곳뿐**이다 (`D:\01_Study\OPIC\app\src\services\geminiEvaluator.ts:388-552`).
   - `openai`, `anthropic` 공식 SDK나 `ollama`, `llama.cpp`, `vLLM`, 로컬 임베딩/벡터 DB를 직접 import·호출하는 코드는 **7개 저장소 전체에 0건**이다.
   - 대신 핵심 플랫폼 3종(**`Beot-src`, `wisp`, `Auraji-main`**)은 모두 **외부 에이전트 CLI(`claude`, `codex`, `agy`, `gemini`, `opencode`)를 격리된 하위 프로세스로 스폰**하고, **전용 MCP 서버(stdio 또는 Streamable HTTP)로 도구를 주입**하며, **`--output-format json|stream-json` 및 `--json-schema`/`--output-schema`로 구조화 출력을 회수·감사**하는 아키텍처를 공유한다.
   - 따라서 **'새벽(SAEBYEOK)'**은 단순 OpenAI 호환 HTTP 서버에 그치지 않고, ① **Constrained JSON Schema 디코딩을 지원하는 로컬 추론 HTTP API(OpenAI/Anthropic/Gemini 호환)**와 ② **`claude -p` / `codex exec` 호환 플래그(`-p`, `--output-format json|stream-json`, `--json-schema`, `--mcp-config`, `--max-turns`, `--sandbox`)를 수용하는 로컬 에이전트 CLI 하네스(`saebyeok agent`)**를 동시에 제공해야 기존 생태계 코드가 최소 수정으로 즉시 로컬 구동된다.
2. **Linux 전환 시 즉시 작동을 멈추는 5대 하드 블로커(Hard Blockers)**:
   - **`Auraji-main` VER2 샌드박스 Fail-Closed 차단**: `D:\03_Project_Nova\Auraji-main\ver2\crates\auraji-agent\src\sandbox\unix.rs:84-103`의 `run_unix_sandbox()`가 `namespaces_supported: false`로 하드코딩되어 비-Windows에서 **100% 실행 거부(`SandboxError::IsolationUnavailable`)**한다.
   - **`wisp`의 `clew-sh` MCP 서버 Linux 컴파일 불가**: `D:\02_Work\wisp\tools\clew-sh\Cargo.toml:36-47` 및 `src\runner_win.rs:7,15-50`이 `#[cfg(windows)]` 없이 `windows-sys`(`CreateProcessW`, `JobObjects`, `IOCP`, `NamedPipe`)에 직접 결합되어 Linux에서 빌드되지 않는다.
   - **`Beot-src` DPAPI 비-Windows 평문 퇴화(보안 취약)**: `D:\02_Work\Beot-src\crates\beot-platform\src\dpapi.rs:163-184`의 `seal_base64()`/`unseal_base64()`가 비-Windows에서 암호화 없이 **평문 Base64**로 저장한다.
   - **`Auraji-main` VER2 데스크톱 단일 인스턴스 잠금 무력화 및 `naru` Win32 전용**: `ver2/crates/auraji-desktop/src/single_instance.rs:79-115`의 비-Windows 폴백이 프로세스 내 `BTreeSet`만 검사하여 프로세스 간 중복 실행을 막지 못하며, 기존 `naru/Cargo.toml:15-28`은 Win32 전용이다.
   - **`slide-capture` 전체 캡처·OCR 파이프라인 Win32/WinRT 전용**: `D:\02_Work\slide-capture\Cargo.toml:21-49`, `src\capture\wgc.rs:1-25`, `src\ocr.rs:5-9`가 D3D11/WGC/GDI `PrintWindow`/WinRT `Windows.Media.Ocr` 및 `C:\Windows\Fonts\malgun.ttf`(`src\app.rs:1351-1378`)에 고정되어 있다.
3. **RTX 4070 SUPER (12GB VRAM) 자원 조율 필수성**:
   - `Auraji-main`의 9개 강화학습 과제 팩(`tasks/*/train.py`)이 PyTorch + Stable-Baselines3 SAC 학습 시 `torch.cuda.get_device_properties(i).total_memory` 최대 GPU를 자동 점유한다 (`D:\03_Project_Nova\Auraji-main\tasks\devastator_clear\train.py:100-103`). 단일 12GB GPU 데스크톱에서 RL 학습과 로컬 LLM(7B~14B 양자화 모델, 5.5~9.5GB VRAM)이 동시에 뜨면 즉시 CUDA OOM이 발생하므로, **'새벽' 런타임에 VRAM Lease / Model Evict(언로드·CPU 오프로딩) 제어 API**가 반드시 포함되어야 한다.

---

## 1. 실제 LLM · AI · 멀티모달 · RL 호출 코드 전수 추적 (항목 1)

### 1.1 프로젝트별 AI/LLM/모델 호출 전수 매트릭스

| 저장소 | 호출 방식 | 대상 모델 / 엔진 / CLI | 스트리밍 방식 | 툴콜링 / 스키마 강제 | 핵심 근거 (`파일경로:줄번호`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **OPIC** | 브라우저 `fetch` REST 직통 + 수동 브리지 + 로컬 Web Audio/TTS | Google Gemini (`gemini-2.5-flash`), Gemini Ultra 앱 수동 JSON 브리지, Web Audio DSP, Web Speech `speechSynthesis` | 비스트리밍 단건 JSON (`generateContent`, 35초 타임아웃) | `responseMimeType: 'application/json'`, 프롬프트 JSON 스키마 + 클라이언트 파서/하드게이트 | `D:\01_Study\OPIC\app\src\services\geminiEvaluator.ts:388-552`, `audioEngine.ts:70-521` |
| **Beot-src** | 서브프로세스 CLI 스폰 (Python `beot/agent.py` & Rust `beot-agent`) | `agy`, `claude` (`sonnet`, `opus`), `codex` (`gpt-*`, `o1/o3/o4`, `codex-*`), `gemini`, `opencode` | 비스트리밍 파일 캡처(`stdout.json` / `-o last.txt`), UI/CI는 SSE | MCP 36개 도구(`beot-mcp`), 리뷰 시 `--json-schema` / `--output-schema` (`REVIEW_SCHEMA`) | `D:\02_Work\Beot-src\beot\agent.py:128-150`, `beot\review_run.py:21-29,224-253`, `crates\beot-agent\src\adapters_builtin.rs:33-233` |
| **wisp** | 서브프로세스 경량 CLI 스폰 (`clew evolve --deep/--review`) + 에이전트 훅/스킬 | `claude` (`--model haiku`), `codex` (`exec --sandbox read-only -`), 스킬 내 Whisper 언급(`graphify`) | 비스트리밍 파이프 캡처 (`--output-format text`, 60초 타임아웃, 4MiB 상한) | `clew-sh` MCP 3개 도구(`rmcp` + `schemars`), `extract_llm_json_object` 코드펜스/중괄호 파서 | `D:\02_Work\wisp\crates\clew-evolve\src\deep_cli.rs:41-181`, `tools\clew-sh\src\main.rs:128-206` |
| **Auraji-main** | 서브프로세스 격리 CLI 스폰 (`auraji/agent.py` & `ver2/auraji-agent`) + PyTorch/SB3 RL | `claude` (`-p --output-format stream-json`), `agy` (`-p --output-format stream-json`), `script`, PyTorch + SB3 `SAC` | **NDJSON 실시간 스트림** (`stream-json` → 파일/파이프 라인 파싱 및 실시간 바이트 계측) | 전용 stdio MCP 11개 도구(`mcp__auraji__*`, `jsonschema` 입출력 검증 + 1회 제출 락) | `D:\03_Project_Nova\Auraji-main\auraji\agent.py:214-451,579-630`, `auraji\mcp\server.py:23-140`, `ver2\crates\auraji-agent\src\budget\enforcer.rs:138-405` |
| **slide-capture** | WinRT 로컬 내장 OCR 엔진 스레드 워커 | `windows::Media::Ocr::OcrEngine` (사용자 프로필 언어팩 기반) | 비동기 WinRT `RecognizeAsync` → `crossbeam_channel` (`bounded(32)`) | 해당 없음 (추출 텍스트를 `manifest.json`의 `ocr_text`에 저장) | `D:\02_Work\slide-capture\src\ocr.rs:6-143` |
| **Threads_auto** | 코드 내 AI API 호출 없음 (에이전트 세션이 스킬로 초안 작성) | `CLAUDE.md`에서 `humanizer-ko` 스킬 지침 참조 | 해당 없음 | 해당 없음 (`check_draft.py`는 500자 길이 검증만 수행) | `D:\02_Work\Threads_auto\CLAUDE.md:3-18`, `scripts\check_draft.py:19-37` |
| **Sky_Farm** | AI/LLM 호출 코드 없음 | 정적 SVG/DOM 농장 데모 (`docs/island.js`), 본 게임 소스는 미포함 | 해당 없음 | 해당 없음 | `D:\02_Work\Sky_Farm\README.md:214-224`, `docs\island.js:1-134` |

---

### 1.2 저장소별 줄단위(Line-by-Line) AI/LLM 호출 상세 분석

#### (1) `D:\01_Study\OPIC` — 유일한 클라우드 멀티모달 LLM REST 직통 호출 + 로컬 오디오 DSP/TTS
- **연결 사전 테스트 엔드포인트**:
  - `D:\01_Study\OPIC\app\src\services\geminiEvaluator.ts:388-412` — `GET https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash`, 인증 헤더 `'x-goog-api-key': apiKey.trim()`(URL 쿼리스트링 노출 차단), `AbortController` 12,000ms 타임아웃.
- **네이티브 오디오 멀티모달 채점 호출**:
  - `D:\01_Study\OPIC\app\src\services\geminiEvaluator.ts:420-552` — `evaluateWithGemini()`가 녹음 `Blob`(`audio/mp4` 또는 `audio/webm`)을 Base64로 인코딩해 `POST https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent` 호출(`498-531행`).
  - **페이로드 및 생성 파라미터** (`506-529행`):
    - `systemInstruction.parts[0].text`: ACTFL OPIc 채점관 시스템 프롬프트
    - `contents[0].parts`: `[ { text: userPrompt }, { inlineData: { mimeType: cleanMime, data: base64Audio } } ]` (STT 중간 단계 없이 원음 직통 입력)
    - `generationConfig`: `temperature: 0.1`, `maxOutputTokens: 4096`, `thinkingConfig: { thinkingBudget: 0 }` (추론 토큰으로 인한 JSON 절단 방지), `responseMimeType: 'application/json'`, 타임아웃 35,000ms(`495행`).
- **관용적 JSON 복구 파서 및 결정론적 하드 게이트**:
  - `D:\01_Study\OPIC\app\src\services\geminiEvaluator.ts:291-383` — `parseGeminiEvaluationJson()`이 코드펜스(` ```json `), 스마트 따옴표(`\u201C\u201D`), 후행 쉼표(`, }`)를 정규화한 뒤 `sentence_feedback`(최대 5개), `srs_cards`(최대 3개), `three_tier_rewrite`, `task_metrics`를 추출.
  - `D:\01_Study\OPIC\app\src\services\geminiEvaluator.ts:28-115` — `applyHardGate()`가 LLM 판정 등급(`raw.grade`) 위에 클라이언트 DSP 지표(`durationSec < 25`→IM1, `<50`→IM3, `<70`→IH, `pause3sCount >= 2` 또는 `maxPauseSec >= 5.0`→IM2)와 과제별 수치(`tense_consistency_pct`, `questions_asked_count` 등)로 등급 상한을 강제 캡핑.
- **일일 호출 예산 캡 & 오프라인 폴백 & 무료 브리지**:
  - `D:\01_Study\OPIC\app\src\components\StudioView.tsx:177-182` — 5초 미만 녹음 시 API 차감 없이 긴급 구출 루프 진입.
  - `D:\01_Study\OPIC\app\src\components\StudioView.tsx:197-240` — 백그라운드 전환 인터럽트, 오프라인, 또는 `settings.todayCalls >= settings.dailyCap`(기본 일 25회, `db.ts:34`) 도달 시 `buildOfflineDspEvaluation()`(`geminiEvaluator.ts:135-179`)으로 즉시 로컬 저장.
  - `D:\01_Study\OPIC\app\src\components\ReviewView.tsx:172-254` — API 키 없이 Gemini 앱에 프롬프트+음원을 공유하고 JSON 응답을 붙여넣는 `gemini-ultra-bridge` 모드.
- **클라이언트 TTS 및 실시간 Web Audio DSP**:
  - `D:\01_Study\OPIC\app\src\services\audioEngine.ts:43-154` — 브라우저 `window.speechSynthesis` 기반 영어 문장 분할 재생 및 추정 발화 시간(`Math.max(4000, len * 115)`) 워치독 타이머.
  - `D:\01_Study\OPIC\app\src\services\audioEngine.ts:173-521` — `HalfDuplexRecorder`: `AudioContext` + `AnalyserNode`(`fftSize = 1024`, `300행`), 최초 0.5초 배경 소음 p20 캘리브레이션(`354-361행`), 140ms 간격 음절 피크 카운팅 기반 실시간 WPM 추정(`371-374, 405행`), 최대 녹음 시간 180초 하드캡(`212, 340-346행`).

#### (2) `D:\02_Work\Beot-src` — 멀티 에이전트 CLI 오케스트레이션 · 격리 리뷰 · 비용 원장
- **지원 에이전트 CLI 및 실행 명령 조립**:
  - Python 헬퍼(`D:\02_Work\Beot-src\beot\agent.py:71,128-150`): `AGENTS = ("agy", "claude", "codex")`
    - `agy`: `[exe, "-p", prompt + brief, "--output-format", "json", "--mode", "accept-edits", "--sandbox", "--print-timeout", "30m"]` (`141-143행`)
    - `claude`: `[exe, "-p", text, "--append-system-prompt", unattended, "--setting-sources", "user", "--mcp-config", mcp, "--allowedTools", ..., "--disallowedTools", ...]` (`144-147행`)
    - `codex`: `[exe, "exec", "--sandbox", "workspace-write", *codex_args(inv), "-o", str(last), text]` (`148행`)
  - Rust VER2 어댑터(`D:\02_Work\Beot-src\crates\beot-agent\src\adapter.rs:15-31`, `adapters_builtin.rs:33-233`): 5종 CLI 기본 우선순위 `agy → claude → codex → gemini → opencode` 지원 (`AgyAdapter`, `ClaudeAdapter`, `CodexAdapter`, `GeminiAdapter`, `OpenCodeAdapter`).
  - Antigravity 읽기 전용 Q&A 브리지(`D:\02_Work\Beot-src\crates\beot-agent\src\agy_qa.rs:38-71`): `agy --mode plan --sandbox -p` 강제 검사(`enforce_read_only`), `MAX_REPLY_CHARS = 4_000`, 응답 비밀 마스킹(`mask_secrets`).
- **무인 1차/최종 코드 리뷰 및 JSON Schema 구조화 출력**:
  - 모델 카탈로그 탐색(`D:\02_Work\Beot-src\beot\review_catalog.py:11-17,95-164`): Claude(`sonnet`, `opus`, `FINAL_MODEL = "opus"`, `FINAL_EFFORT = "xhigh"`, `REVIEW_EFFORTS = ("medium", "high", "xhigh")`) 및 `codex debug models` JSON 파싱(`visibility == "list"` 및 `supported_reasoning_levels` 추출, `MODEL_ID_RE = ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$` 옵션 인젝션 차단).
  - 읽기 전용 격리 리뷰 명령(`D:\02_Work\Beot-src\beot\review_run.py:21-29,224-253`):
    - `REVIEW_SCHEMA`: `{"type": "object", "required": ["verdict", "conclusion", "files_read", "checks", "risks", "look"], "properties": {"verdict": {"enum": ["pass", "reject", "opinion"]}, ...}, "additionalProperties": false}` (`21-25행`).
    - `claude`: `--restricted --tools Read,Glob,Grep --permission-mode dontAsk --strict-mcp-config --no-session-persistence --output-format json --json-schema <REVIEW_SCHEMA>` (`235-240행`).
    - `agy`: `--mode plan --sandbox --disable-slash-commands --output-format json --json-schema <REVIEW_SCHEMA> --print-timeout 10m` (`241-246행`).
    - `codex`: `exec -s read-only -c web_search="disabled" --disable shell_tool ... --ignore-user-config --ignore-rules --ephemeral --output-schema schema.json -o last.txt -` (`247-252행`).
    - CLI 업그레이드 시 플래그 누락 방어를 위해 실행 전 `--help` 및 `codex features list`를 파싱해 필수 제한 옵션 존재를 검증(`review_support()`, `280-296행`).
  - Rust VER2 격리 리뷰어(`D:\02_Work\Beot-src\crates\beot-agent\src\review.rs:47-134`): `.git` 디렉터리를 제거한 클린 트리(`export_clean_tree`)와 임시 격리 `HOME`에서 읽기 전용 실행 후 `{"verdict":"approve|request_changes|comment","summary":"...","issues":[...]}` 파싱(`MAX_SUMMARY_CHARS = 4_000`, `MAX_ISSUES = 50`).
- **CI 설정 초안 AI 보조 생성**:
  - `D:\02_Work\Beot-src\beot\ci_ai_init.py:809-855` — `invoke_local_ai_cli()`가 로컬 `claude -p --tools "" --no-session-persistence --output-format text` 또는 `codex exec -s read-only --ephemeral -`로 `.beot/checks.toml` 초안을 생성하고, 실패/미설치 시 결정론적 호스트 프로파일 초안으로 자동 폴백(`782-807행`).
- **비용·예산·쿼터 관리**:
  - `D:\02_Work\Beot-src\beot\claude_cli.py:11,21-41` — `claude -p` 호출에 `--max-budget-usd <run_usd>` 및 `--output-format json`을 자동 삽입하고 응답 JSON의 `total_cost_usd`, `result`, `subtype`, `is_error`를 파싱.
  - `D:\02_Work\Beot-src\beot\cost_ledger.py:12-88` — `~/Beot/.agent/.cost-claude.json`(월간 결제일 기준 USD 누적 원장) 및 `.runs-claude.json`(일일 API 키 실행 횟수 원장) 원자적 잠금 갱신.
  - `D:\02_Work\Beot-src\beot\agent.py:45-51,751-752` — 태스크당 `MAX_RUN = 1800s`, Q&A `ASK_RUN = 300s`, 일일 기본 `DAY_MAX = 10`(상한 `200`), 쿼터 초과 시 Claude(`resets 3:50pm (Asia/Tokyo)`)·Codex(`try again at ...`) 정규식 파싱 후 자동 대기.

#### (3) `D:\02_Work\wisp` — 에이전트 규칙/훅/스킬 관리(`clew`) · 경량 LLM 교차 리뷰 · 토큰 계측
- **경량 로컬 CLI 호출 (`clew evolve --deep` / `--review`)**:
  - `D:\02_Work\wisp\crates\clew-evolve\src\deep_cli.rs:11-12,41-128` — `DEEP_CLI_TIMEOUT_SECS = 60`, `DEEP_CLI_MAX_OUTPUT_BYTES = 4 MiB`.
  - `cwd` 배제 절대 경로 탐색(`resolve_in_path_with_cwd`)으로 1순위 `claude`(`-p --model haiku --tools "" --setting-sources "" --no-session-persistence --output-format text`, `46-63행`), 2순위 `codex`(`exec --sandbox read-only -`, `65-75행`)를 선택해 `stdin`으로 프롬프트를 주입하고 `LD_PRELOAD` 등 위험 환경변수를 제거(`89-96행`).
  - **외부 LLM 전송 전 Tier 2 사람 승인 강제**: `D:\02_Work\wisp\crates\clew-evolve\src\deep.rs:58-70` (`require_tier2_for("external_send", approval)`), `review_rewrite.rs:70-153` (`evolve --review`는 `{"verdict":"approve|compress|reject","overlap":...,"risk":...,"reason":...,"compressed_text":...}` JSON 스키마로 40토큰 초과 규칙을 35토큰 이하 1줄 영문 규칙으로 압축 제안).
- **컨텍스트·토큰 예산 계측 및 실측 세션 스캐너**:
  - `D:\02_Work\wisp\apps\clew\src\commands\cost_cmd.rs:397-404` & `crates\clew-rules\src\turn_cost.rs:19-20,122-142` — 관리 블록 턴당 토큰 근사치(`ASCII 4자 = 1토큰, 비ASCII 1자 = 1토큰`, `tiktoken cl100k_base` 대비 한국어 ~20% 과소추정 명시) 계산, `WARN_BYTES = 18_000` 경고 및 Antigravity `GEMINI.md` 하드 상한 `FILE_LIMIT = 24_000` 초과 감지.
  - `D:\02_Work\wisp\crates\clew-observe\src\cost_actual_scan.rs:19-103,328-338` — 실제 세션 트랜스크립트(`~/.claude/projects`, `~/.codex/sessions`, `~/.gemini/sessions|tmp`) JSON/JSONL을 스캔해 3대 공급자 토큰 포맷을 모두 통합 추출:
    - Anthropic: `input_tokens` + `cache_creation_input_tokens` + `cache_read_input_tokens` (`32-55행`)
    - OpenAI/Codex: `input_tokens` 및 `cached_input_tokens` / `input_tokens_details.cached_tokens` (`56-72행`)
    - Google Gemini/AGY: `promptTokenCount`(`prompt_token_count`) 및 `cachedContentTokenCount`(`cached_content_token_count`) (`74-96행`)
  - `D:\02_Work\wisp\apps\clew-hook\src\token_gate.rs:5-6,51-65` — `PreToolUse` 훅에서 포그라운드 `sleep >= 30.0s` 차단 및 `orca worker-start --model fable` 등 금지 모델(`DENY_MODELS = &["fable"]`) 스폰 차단.
  - `D:\02_Work\wisp\tools\clew-sh\src\main.rs:137,168` — MCP 도구 응답 바이트 캡(Antigravity 클라이언트 감지 시 기본 `8,800B`, Claude/Codex `16,384B`)으로 컨텍스트 폭주 원천 억제.
- **임베딩 없는 로컬 볼트 검색 및 스킬 참조**:
  - `D:\02_Work\wisp\crates\clew-vault\src\search.rs:1-4,282-383` — V6-05/V6-09 설계 결정으로 SQLite/임베딩 벡터 DB를 쓰지 않고 순수 Rust 직접 스캔 + 제목/본문/경로 구문·토큰 우선순위 랭킹 및 40자 반경 스니펫 생성.
  - `D:\02_Work\wisp\packs\graphify\references\transcribe.md:27-52` — 비디오 코퍼스 존재 시에만 외부 Python `graphify.transcribe.transcribe_all`(Whisper 기본 `base` 모델, `GRAPHIFY_WHISPER_MODEL`, `GRAPHIFY_WHISPER_PROMPT`)을 호출하는 스킬 안내 문서(저장소 내 직접 Whisper 바이너리/의존성 없음).

#### (4) `D:\03_Project_Nova\Auraji-main` — 강화학습(PyTorch/SB3) + 격리 AI 복기 에이전트 + 5중 예산 샌드박스
- **Python v1 에이전트 무인 호출 (`claude`, `antigravity`, `script`)**:
  - `D:\03_Project_Nova\Auraji-main\auraji\agent.py:48,214-252` — `_run_claude()`가 임시 빈 폴더(`tmp/work`)에서 `claude -p --mcp-config tmp/mcp.json --strict-mcp-config --setting-sources project --disable-slash-commands --tools "" --allowedTools "mcp__auraji__list_loops ..." --permission-mode dontAsk --output-format stream-json --verbose --model <model> --max-turns <max_turns> --max-budget-usd <usd> --no-session-persistence`(`442-450행`)를 스폰하고 `CLAUDE_CODE_DISABLE_CLAUDE_MDS=1`(`459행`)로 전역 `CLAUDE.md`를 차단.
  - `D:\03_Project_Nova\Auraji-main\auraji\agent.py:230-238,264-294` — `claude_config_source == "orca"`일 때 `orca account list --json`을 호출해 활성 Claude 계정 `CLAUDE_CONFIG_DIR`을 동적 주입하고 출력에서 이메일·경로를 `_scrub()`으로 마스킹(`466-484행`).
  - `D:\03_Project_Nova\Auraji-main\auraji\agent.py:346-435` — `_run_antigravity()`가 임시 `HOME`(`USERPROFILE=HOME=tmp/home`, `AGY_CLI_DISABLE_AUTO_UPDATE=true`) 아래 `.gemini/config/mcp_config.json`, custom agent `auraji-review.md`(`tools: []`, `inheritMcp: true`, `commandExecutionPolicy: off`), `permissions`(`allow: ["mcp(auraji/*)"]`, `deny: ["command(*)", "read_file(*)", "write_file(*)", ...]`)를 생성하고 `agy -p ... --agent auraji-review --model <model> --output-format stream-json --disable-slash-commands`로 호출. 허용 외 도구가 `step_update`에 1개라도 찍히면 즉시 `isolation_failed` 판정(`410-414행`).
  - `D:\03_Project_Nova\Auraji-main\auraji\loop\state.py:18` — 한쪽 에이전트가 쿼터/로그인 실패 시 `OTHER_AGENT = {"claude": "antigravity", "antigravity": "claude"}`로 자동 페일오버.
- **Rust VER2 `auraji-agent` 5중 예산 집행기 및 슬라이딩 시크릿 스크러버**:
  - `D:\03_Project_Nova\Auraji-main\ver2\crates\auraji-agent\src\lib.rs:3-32` & `budget\enforcer.rs:43-405` — 단일 스트림 `4 MiB` / 합산 `8 MiB` 실시간 `OutputMeter`, 벽시계 `<= 600초`, 추론 턴 `<= 16턴`, MCP 프레임 `<= 256 KiB`, 호출당·슬롯·일일 USD 원장을 사전(`check_preflight_with_turns`)·실행 중·사후(`apply_post_run_from_stream`) 3단계로 강제. 무인 모드(`UnattendedBound`)에서 비용·턴 제어를 지원하지 않는 어댑터는 실행 전 즉시 거부(`UnattendedBudgetControlUnsupported`, `162-168행`).
  - `D:\03_Project_Nova\Auraji-main\ver2\crates\auraji-agent\src\budget\stream_usage.rs:33-209` — JSON 스트림에서 `total_cost_usd`와 단계별 `cost_usd` 합계가 불일치하거나 감소하면 과소계상을 막기 위해 `max(total_usd, step_sum)`을 원장에 선반영한 뒤 `ConflictingCostReport` 오류를 발생시킴.
- **강화학습(PyTorch + Gymnasium + Stable-Baselines3 SAC) 및 순수 NumPy 정책 추출**:
  - `D:\03_Project_Nova\Auraji-main\tasks\devastator_clear\train.py:16-24,100-103` (및 `devastator_depth`, `devastator_goal`, `devastator_map`, `devastator_real`, `devastator_slam`, `nova_env`, `nova_goal`, `tb3_goal` 동일 패턴): `torch.cuda.device_count()`를 조회해 `total_memory`가 가장 큰 `cuda:<idx>` 디바이스에서 SB3 `SAC` 학습 수행.
  - `D:\03_Project_Nova\Auraji-main\scripts\export_sac_numpy.py:514-518,652-690` — 학습된 SB3/PyTorch SAC 모델을 순수 NumPy 가중치(`.npz` + SHA-256 메타데이터)로 변환해 로봇/관제 측에서 PyTorch 없이 추론·검증 수행.

#### (5) `D:\02_Work\slide-capture` — WinRT 로컬 OCR 워커
- `D:\02_Work\slide-capture\src\ocr.rs:6-9,30-62,84-143` — 전용 백그라운드 스레드에서 `RoInitialize(RO_INIT_MULTITHREADED)` 후 `OcrEngine::TryCreateFromUserProfileLanguages()`(폴백: `AvailableRecognizerLanguages().GetAt(0)`)로 엔진을 초기화하고, `bounded::<Option<OcrJob>>(32)` 큐로 폭주를 방어하며 RGBA 이미지를 `SoftwareBitmap`으로 복사해 `RecognizeAsync(&bitmap)?.get()?.Text()`로 텍스트를 추출, `manifest.json`의 `ocr_text` 필드에 기록(`src/session/store.rs:146-157`).

---

## 2. 네트워크 · 원격 호출 · 프로토콜 · 인증 · 헬스체크 정밀 추적 (항목 2)

### 2.1 프로토콜 및 트랜스포트 전수 요약

- **gRPC 사용 여부**: 7개 저장소 전체에서 gRPC(`tonic`, `prost`, `.proto`, `grpcio`) 사용 **0건** 확인 (`rg` 전수 검색 완료). 모든 RPC는 **JSON-RPC 2.0(MCP stdio / Streamable HTTP / SSH stdio)**, **HTTP REST**, **SSE(`text/event-stream`)**, **WebSocket(RFC 6455 & Foxglove WS v1)**, **32B 헤더 이진 스트림(`auraji.stream/1`)**으로 구현되어 있다.

### 2.2 MCP (Model Context Protocol) 아키텍처 4종 비교

| 구현체 | 트랜스포트 | 프레이밍 / 크기 상한 | 인증 · 권한 분리 · 인젝션 방어 | 근거 (`파일경로:줄번호`) |
| :--- | :--- | :--- | :--- | :--- |
| **Beot Python MCP + `beot proxy`** | Streamable HTTP (`POST /mcp`, FastMCP `stateless_http=True`) + 로컬 루프백 프록시(`127.0.0.1:47811`, 포터블 `47812`) | 프록시 요청 본문 `MAX_BODY = 10 MiB` (`Transfer-Encoding` 거부 `411`), 모바일 브리핑 `sc_brief`는 `<= 64 KiB` 및 5개 JSON-RPC 메서드·단일 도구(`assistant_brief`)만 허용 | 에이전트 설정(`.mcp.json` 등)에는 프록시 키(`bp_...`)만 두고 실제 방 토큰은 프록시가 `%LOCALAPPDATA%\Beot` 스토어에서 읽어 `Authorization: Bearer`로 주입; `Host == 127.0.0.1:47811` & `Origin is None` 강제 | `D:\02_Work\Beot-src\beot\proxy.py:20-28,67-130`, `beot\server_core.py:157-159,1245-1350` |
| **Beot Rust VER2 `beot-mcp`** | 로컬 stdio NDJSON 브리지(`StdioBridge`) ↔ 순수 Rust HTTP/1.1 + `rustls` HTTPS(`HttpMcpTransport`) 또는 인프로세스 | stdio 라인 `MAX_STDIO_LINE_BYTES = 256 KiB`, HTTP 요청 `1 MiB`(`sc_brief` `64 KiB`), HTTP 응답 `<= 2 MiB`, 타임아웃 `15s`, 프로토콜 버전 `"2025-03-26"` | `.mcp.json` 내 평문 토큰(`bp_`, `sc_`, `Bearer ` 등) 검출 시 즉시 거부(`validate_zero_secret_config`); `KeyStore` 시드로 단기 감쇠 Ed25519 Capability(`ActionSet::DECIDE` 제거) 서명 발급; `task_approve` 등 `HumanOnly` 툴 로컬 선차단; 평문 `http://`는 루프백만 허용 | `D:\02_Work\Beot-src\crates\beot-mcp\src\protocol.rs:10-14,173-189,255-329`, `bridge.rs:31,84-91,182-227,328-360`, `http_transport.rs:25-28,65-95,151-189`, `bins\beot\src\cmd_mcp.rs:112-149` |
| **wisp `clew-sh` MCP** | stdio (`rmcp 3.12` `transport-io`) | 도구 출력 기본 캡: AGY `8,800B` / Claude·Codex `16,384B` (`max_output_bytes`), 파이프 캡처 상한 `16 MiB` | `clew_guard`가 비밀 파일 읽기 및 `>=30s` 포그라운드 슬립 차단; `WriteFence`(`Enforce` 기본)가 `--root` 및 `--allow-write` 밖 파일 변조 차단; 웹 `fetch`는 기본적으로 루프백/사설망 SSRF 차단(`--allow-loopback` 옵션 분리) | `D:\02_Work\wisp\tools\clew-sh\src\main.rs:82-102,128-206`, `runner_win.rs:62`, `web.rs:58-140`, `crates\clew-mcp\src\catalog.rs:195-272` |
| **Auraji Python & VER2 `auraji-mcp`** | stdio (`mcp==2.3.0` `MCPServer.run("stdio")` / VER2 순수 Rust NDJSON 브로커) | VER2 `FrameReader`: JSON 파서 진입 전 바이트 단계에서 **`MAX_MCP_FRAME_BYTES = 256 KiB` 초과 시 즉시 영구 차단(`poisoned = true`)** | 환경변수(`AURAJI_LOOP_ID`, `AURAJI_ITERATION`, `AURAJI_NONCE`)로 제출을 해당 반복에 바인딩하고 제출 도구(`submit_review`, `submit_proposal`, `submit_metric_suggestion`)는 **프로세스당 각 1회만 허용**; 모든 자유 문자열 `<data>...</data>` 격리 및 `jsonschema` 입출력 양방향 검증 | `D:\03_Project_Nova\Auraji-main\auraji\mcp\server.py:23-63,138-140`, `auraji\mcp\tools.py:16-58`, `ver2\crates\auraji-mcp\src\framing.rs:11-128` |

---

### 2.3 HTTP/REST · SSE · WebSocket · 이진 스트리밍 · 원격 터널/Tailscale/SSH 상세

#### (1) `Beot-src` 네트워크 · 터널 · SSE · WebPush · 커넥터
- **로컬 바인딩 및 Cloudflare Tunnel + Gateway Worker**:
  - 로컬 서버 포트 범위 `8780..=8799` (`D:\02_Work\Beot-src\worker\index.js:46`), `ROOM_TUNNEL=1`일 때 서버 바인딩을 `127.0.0.1`/`::1`/`localhost`로 강제하고(`beot/server_core.py:211-215`), uvicorn `proxy_headers`를 꺼서 `X-Forwarded-For` 스푸핑을 막은 뒤 루프백 연결에서만 `cf-connecting-ip`(`REAL_IP_HEADER`)를 신뢰(`beot/server_cli.py:260-271`, `beot/server_core.py:85,178-205`).
  - `tailscale-user-login` 또는 `cf-connecting-ip` 헤더가 붙은 루프백 요청은 원격 요청으로 분류하여 로컬 잠금 면제에서 제외(`beot/server_core.py:196-200`), 레거시 pre-M3 IP/Tailscale 멤버 바인딩(`ROOM_BIND_IP`, `ROOM_REQUIRE_TS`)이 남아 있으면 기동을 중단하고 `clear-binds`를 안내(`beot/server_core.py:218-225`).
  - Gateway Cloudflare Worker(`worker/index.js:30-80`)가 Cloudflare API(`https://api.cloudflare.com/client/v4`)로 `cfd_tunnel`과 프록시 CNAME DNS(`r-<10hex>.<DOMAIN>`)를 동적 생성·정리하며, 터널 바디 상한 `100 MiB`에 맞춰 Git 스마트 HTTP 푸시 팩 상한을 `95 MiB`로 제한(`beot/local_client.py:17`, `beot/server_git.py:61`, `crates/beot-server/src/router.rs:28`).
- **SSE (Server-Sent Events) 및 Long-Polling, WebSocket 차단**:
  - Python 서버(`D:\02_Work\Beot-src\beot\server.py:385-545`):
    - 에이전트/트레이 롱폴링 `GET /api/events/wait`: `WAIT_MAX = 25s`(Cloudflare 100s 타임아웃 회피), 멤버당 동시 3개(`WAIT_PER_MEMBER = 3`), 트레이 전용 1개(`WAIT_PER_TRAY = 1`).
    - UI 실시간 스트림 `GET /api/ui/events` (`text/event-stream`): `UI_SSE_KEEPALIVE = 15.0s` (`: ping\n\n`), `UI_SSE_MAX_LIFE = 55.0s` 도달 시 `event: reconnect` 송신 후 클린 재연결 유도, 이벤트 전달 시마다 토큰 재인증(즉시 권한 회수 반영, `485-492행`).
    - CI 실시간 로그 SSE `GET /api/ui/ci/stream/{run_id}` (`beot/server_core.py:1200-1239`).
    - **WebSocket 전면 거부**: `beot/server.py:866-867`에서 `scope["type"] == "websocket"` 수신 시 인증 전 즉시 `websocket.close` (`code: 1008`) 반환.
  - Rust VER2 Axum 서버(`D:\02_Work\Beot-src\crates\beot-server\src\router.rs:88-115`, `sse.rs:25-141`, `strangler.rs:21-24,81-94`):
    - `tokio::sync::broadcast` 기반 **Zero-DB-Query SSE 브로드캐스터**(`DEFAULT_SSE_BUFFER = 512`, `Last-Event-ID` 링버퍼 리플레이 및 지연 시 `event: resync` 발행, `sc_brief` 토큰 구독 차단).
    - 모든 응답에 `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `STRICT_CSP`(`default-src 'none'; script-src 'self'...`) 자동 부착.
- **헬스체크 구조**:
  - `beot proxy`: `GET http://127.0.0.1:47811/health?n=<32hex_nonce>` → `{"beot_proxy": 1, "proof": HMAC_SHA256(proxy_secret, nonce)}`로 포트 하이재킹/타 프로세스 점유를 암호학적으로 식별(`beot/proxy.py:50-51,132-167`).
  - `beot-supervisor` 터널 모니터: 루프백 전용 `TcpHealthProbe`로 `cloudflared --metrics 127.0.0.1:<port>`의 `GET /ready` HTTP 200을 5초 주기로 점검하고 벽시계 점프 감지 시 OS 절전 복귀(`WakeFromSleep`)로 판정해 즉시 터널 재기동(`crates/beot-supervisor/src/tunnel.rs:51-147`, `probe.rs:14-66`).
  - Rust 서버: `GET /health` (`crates/beot-server/src/router.rs:98`).
- **외부 웹훅 · Web Push · GitHub/Notion 연동**:
  - `beot/webpush.py:42-50,82-95` & `crates/beot-notify/src/vapid.rs`, `webpush.rs`: RFC 8291(`aes128gcm`) + RFC 8292(`VAPID ES256`), 공식 푸시 도메인 화이트리스트(`fcm.googleapis.com`, `web.push.apple.com`, `updates.push.services.mozilla.com`, `*.notify.windows.com`, `*.push.apple.com`) 및 사설 IP DNS 리바인딩 차단.
  - `beot/notify_connectors.py:4-6,81-97,234-250` & `crates/beot-notify/src/connectors.rs:186-376`: Slack(`https://hooks.slack.com/services/...`), Discord(`https://discord.com/api/webhooks/...`), Telegram(`https://api.telegram.org/bot<tok>/sendMessage`), TLS SMTP(CRLF 헤더 인젝션 방어).
  - `beot/github_client.py:28` (`https://api.github.com`), `beot/join.py:1723-1733` (Notion HTTP MCP `https://mcp.notion.com/mcp`).

#### (2) `Auraji-main` 네트워크 · Tailscale · SSH 작업기 · Foxglove WS · 이진 스트림
- **루프백 + Tailscale(`100.64.0.0/10`) 전용 바인딩 및 TLS 강제**:
  - Python 관제/뷰어 공통(`D:\03_Project_Nova\Auraji-main\auraji\webbase\serve.py:16-18,74-127`): `0.0.0.0` 및 일반 LAN 사설 IP 바인딩을 전면 거부하고 **`127.0.0.1`, `localhost`, 또는 Tailscale CGNAT `100.64.0.0/10`만 허용**. 비-루프백 바인딩 시 16자 이상 토큰 + TLS 1.2+(`--tls-cert`, `--tls-key`) 필수.
  - 인증·쓰로틀링·CORS(`auraji/webbase/handler.py:25-39,145-200,261-299`): `Authorization: Bearer <token>` 상수시간 `hmac.compare_digest` (`full` 관리 토큰 vs `view` 읽기 전용 토큰 분리), 비-루프백 IP당 60초 내 10회 실패 시 300초간 `429` 차단(`AuthThrottle`), `POST` 요청은 동일 `Origin` + `Content-Type: application/json` 필수(교차 출처 CORS 허용 헤더 미발급), 엄격한 `CSP`(`default-src 'none'`).
  - Rust `naru` 및 VER2 `auraji-desktop`(`D:\03_Project_Nova\Auraji-main\ver2\crates\auraji-desktop\src\navigation.rs:23-58,100-170`): 원격 대상은 DNS 호스트명을 전면 금지하고 숫자 IP 중 루프백 또는 `100.64.0.0/10`만 허용(`parse_allowed_target_ip`), 내장 웹뷰 탐색기는 단일 동적 루프백 출처(`http://127.0.0.1:<bound_port>`) 외 외부 URL을 100% 차단.
- **VER2 `auraji-server` HTTP + RFC 6455 WebSocket 매 프레임 세션 재검증**:
  - `D:\03_Project_Nova\Auraji-main\ver2\crates\auraji-server\src\routes.rs:10-33,50-275` — `ops|watch|unified` 모드별 라우트 분리:
    - 인증 교환: `POST /api/auth/exchange` (`X-Auraji-Exchange-Code` + `X-Auraji-Session-Binding` 헤더로 1회용 코드를 소비해 `Scope::Pilot` 등 세션 토큰 발급, `navigation.rs:231-265`).
    - 관제/뷰어/조종 REST: `GET /api/ops/health` (`/api/ops/status`), `/api/ops/loops`, `POST /api/ops/loops/{id}/control`, `GET /api/view/status`, `POST /api/pilot/{login,lease,renew,drive,goal,stop,halt,release,emergency_release}`.
    - WebSocket 3종(`ver2/crates/auraji-server/src/ws.rs:99-360`): `/ws/events`(`Scope::View+` 읽기 전용 이벤트), `/ws/stream`(`Scope::View+` `RelayHub` 제로카피 이진 프레임 스트림), `/ws/pilot`(`Scope::Pilot` 조종 채널). **모든 프레임 송수신·하트비트마다 `subtle::ConstantTimeEq` 기반 세션 만료·회수·권한을 실시간 재검증**(`revalidate_or_close`, `338-354행`)하며 읽기 전용 WS에 텍스트/바이너리 제어 프레임이 오면 즉시 `1008 Policy Violation`으로 닫는다(`326-333행`).
- **원격 학습 PC SSH 작업기 프로토콜**:
  - Python `SshWorker`(`D:\03_Project_Nova\Auraji-main\auraji\worker\ssh.py:21-94`): `ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ForwardAgent=no -p <port> <user>@<host> "python3 -"`로 `auraji/worker/helper.py` 소스와 JSON 요청을 `stdin`에 파이프 주입해 원격 `tmux` 세션으로 강화학습을 분리 실행하고 `RESULT_MARK` JSON 및 `TAR_MARK` tar 바이트 스트림으로 산출물을 회수.
  - Rust VER2 `auraji-worker`(`D:\03_Project_Nova\Auraji-main\ver2\crates\auraji-worker\src\ssh_cmd.rs:170-265`): `-F none -T -o StrictHostKeyChecking=yes -o UserKnownHostsFile=<pinned> -o BatchMode=yes -o ForwardAgent=no -o ForwardX11=no -o PermitLocalCommand=no -o ClearAllForwardings=yes -o IdentitiesOnly=yes -o ProxyCommand=none -- <user>@<host> ~/auraji_ws/bin/auraji-worker rpc-stdio`로 고정 원격 바이너리와 양방향 stdio RPC 및 안전한 tar 청크 풀(`pull/`) 수행.
- **로봇 게이트웨이 Foxglove WebSocket v1 + 루프백 이진 스트림(`auraji.stream/1`)**:
  - `D:\03_Project_Nova\Auraji-main\auraji_bridge\gateway_http.py:18-27,134-182` & `gateway_source.py:37-44,142-233` — 로봇 게이트웨이에 `POST /api/v1/login`으로 토큰을 받아 `/ws/bridge`(서브프로토콜 `foxglove.websocket.v1`, `WS_MAX_SIZE_BYTES = 8 MiB`, 리다이렉트·프록시 비활성, 비-루프백 `https://`/`wss://` 강제)에 연결해 ROS 2 CDR 이진 프레임을 수신·디코딩(`foxglove_ws.py:14-56,178-227`).
  - `D:\03_Project_Nova\Auraji-main\auraji_bridge\serve.py:22-35,244-332` — 변환된 `auraji.stream/1`(32바이트 헤더 + 페이로드, `fixed`/`light`/`heavy` 슬롯 정책)을 루프백 전용 `GET http://127.0.0.1:<port>/stream`(`HTTP/1.0`, `Authorization: Bearer <16+자 토큰>`, `Content-Type: application/octet-stream`, `TCP_NODELAY`)으로 뷰어(`auraji/viewer/app.py:219-250`) 및 레코더에 중계.
  - 조종 릴레이(`auraji/pilot/routes.py:21-38,104-200`): `X-Robot-Token` 및 단조 증가 명령 세대 헤더 `X-Cmd-Gen`으로 구세대 이동 명령을 `409 superseded` 처리하고 데드맨 스위치 해제 실패 시 긴급 `stop` 전송.
- **헬스체크 및 텔레그램 양방향 관제**:
  - `naru/src/health.rs:10-14,104-120` — 관제 서버 `GET /api/supervisor`, 뷰어 서버 `GET /api/watch`(2초 타임아웃, `Date` 헤더 기반 1초 시계 오차 검사) + `naru/src/remote.rs:16-28` R5 무바이트 10초 주기 TCP 생존 확인(`check_tcp_reachable`: 토큰·HTTP 미전송).
  - `auraji/notify.py:42` & `auraji/telegram.py:22-30,77-150` — `https://api.telegram.org`로 승인 대기·오류 알림 송신(`sendMessage`) 및 `getUpdates`(`POLL_SEC = 30` 롱폴링)로 `/status`, `/approve`, `/reject`, `/stop`, `/mode` 명령과 인라인 콜백 버튼 수신(단일 허용 사용자 ID + 채팅방 ID 화이트리스트 + 600초 신선도 검증).

#### (3) 기타 저장소 네트워크 패턴
- **`wisp`**:
  - `tools/clew-sh/src/web.rs:15-40,58-155` — `reqwest 0.13`(`native-tls`, `http2`, `gzip/brotli/deflate`) + `htmd` HTML→Markdown 변환 내장 `fetch` 명령(기본 연결 타임아웃 3s, 전체 8s, 텍스트 본문 2MiB, 바이너리 저장 50MiB, ETag 디스크/메모리 캐시, SSRF Strict/LoopbackOnly 분리, Mihomo/Clash Fake-IP `198.18.0.0/15` 감지).
  - `packs/assay/scripts/collect.py:23-50,108-117` — 학술 메타데이터 수집용 HTTPS 전용 호스트 화이트리스트(`api.crossref.org`, `api.openalex.org`, `export.arxiv.org`, `arxiv.org`, `gitlab.com`) 및 교차 호스트 리다이렉트 차단.
  - `install.sh:81,182-194` — `https://github.com/DotoriLab/clew/releases`에서 OS/아키텍처별 `clew-{macos|linux}-{x86_64|aarch64}.tar.gz` 다운로드 후 SHA-256 검증.
- **`OPIC`**:
  - `D:\01_Study\OPIC\app\vercel.json:13-16` — 정적 호스팅 CSP `connect-src 'self' https://generativelanguage.googleapis.com https://cdn.jsdelivr.net`; `vite.config.ts:48-65` Workbox 폰트 캐시 외 자체 백엔드 서버 없음(Zero-Server PWA).
- **`Threads_auto`**:
  - 실행 코드(`scripts/*.py`)에는 네트워크 호출이 전혀 없으며, `docs/meta-api-setup-guide.md:83-85,118-131`에 추후 방식 A 확장용 Meta Threads Graph API(`https://graph.threads.net/v1.0`), Instagram Graph API(`https://graph.facebook.com/v22.0`), Cloudinary 임시 이미지 업로드 설계만 문서화되어 있음.
- **`slide-capture` / `Sky_Farm`**:
  - `slide-capture`: 네트워크 크레이트 및 원격 호출 **0건**(완전 오프라인 로컬 앱).
  - `Sky_Farm`: 이 저장소의 `docs/island.js`는 네트워크 호출 **0건**이며, `README.md:208-211`에 본 게임(`Overland.exe`, 별도 비공개 코드베이스)이 Open-Meteo 날씨 조회와 GitHub Releases 자동 업데이트 확인만 수행한다고 기술됨.


---

## 3. Windows 전용 의존성 vs Linux 호환성 · '새벽(SAEBYEOK)' 필수 API 스펙 · 제거 가능 레거시 (항목 3)

### 3.1 하드코딩된 Windows 전용 의존성 vs Linux 호환성 정밀 대조

#### A. 즉시 빌드·실행을 가로막거나 보안을 약화시키는 Windows 결합 지점

| 심각도 | 저장소 / 모듈 | Windows 전용 결합 내용 | 비-Windows(Linux) 현재 동작 | 필수 Linux 대체 방안 | 근거 (`파일경로:줄번호`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **HARD BLOCKER** | **Auraji VER2** `auraji-agent` 샌드박스 | Windows Restricted Token + Job Object 기반 에이전트 격리만 실구현 | `run_unix_sandbox()`가 `namespaces_supported: false` 하드코딩으로 **100% `Err(SandboxError::IsolationUnavailable)` 반환(Fail-Closed)** | `unix.rs:14-82` 명세대로 비특권 `user`+`mount`+`pid`+`ipc`+`net` 네임스페이스(`unshare`/`bwrap`) + systemd user `cgroup v2`(2GiB/`pids.max`) + `PR_SET_NO_NEW_PRIVS` + `seccomp-bpf` 실구현 | `D:\03_Project_Nova\Auraji-main\ver2\crates\auraji-agent\src\sandbox\unix.rs:14-103` |
| **HARD BLOCKER** | **wisp** `tools/clew-sh` MCP 서버 | `Cargo.toml`에 `#[cfg(windows)]` 없이 `windows-sys = "0.61"` 직접 의존; `runner_win.rs`가 `std::os::windows::ffi`, `CreateProcessW`, `JobObjects`, `IOCP`, `NamedPipe`, `C:\Windows\System32\cmd.exe /d /s /c` 직접 호출 | **Linux에서 컴파일 자체 불가** (`std::os::windows` 및 Win32 심볼 미존재) | `[target.'cfg(windows)'.dependencies]` 분리 후 `runner_unix.rs`(`tokio::process` / `bash --noprofile --norc -c` + `pre_exec(setpgid)` + `killpg` + `epoll` 파이프 리더) 신설 | `D:\02_Work\wisp\tools\clew-sh\Cargo.toml:36-47`, `src\runner_win.rs:7,15-120,1004,1073`, `src\web.rs:226-260` |
| **SECURITY DEGRADATION** | **Beot VER2** `beot-platform::dpapi` & Python `webpush.py` | Win32 `CryptProtectData` / `CryptUnprotectData`로 로컬 시크릿·VAPID 키 암호화 | `dpapi.rs:146-160`은 `UnsupportedPlatform`을 반환하나, **`seal_base64()`/`unseal_base64()`(`163-184행`)가 암호화 없이 평문 Base64(`plaintext.to_vec()`)로 저장!** Python `webpush.py:252-257`도 `dpapi: False` 평문 폴백 | Linux Secret Service D-Bus(`org.freedesktop.secrets` / `libsecret`) 또는 Linux Kernel Keyring(`keyctl`) + `0600` `age`/ChaCha20-Poly1305 마스터키 볼트로 대체 | `D:\02_Work\Beot-src\crates\beot-platform\src\dpapi.rs:18-184`, `beot\webpush.py:252-257` |
| **BUG / DEGRADED** | **Auraji VER2** `auraji-desktop` & **`naru/`** | `single_instance.rs`가 Win32 `CreateMutexW`(`Local\auraji-desktop-single-instance-v2`) 사용; `naru`는 `windows-sys` JobObject/WebView2/`%APPDATA%` 전용 | `single_instance.rs:79-115`의 비-Windows 폴백이 프로세스 내부 `static BTreeSet`만 검사해 **프로세스 간 중복 실행 방지 불가**; `naru`는 Linux 빌드 불가 | Linux에서 `$XDG_RUNTIME_DIR/auraji-desktop.lock` `flock(LOCK_EX\|LOCK_NB)` 또는 추상 Unix 도메인 소켓 바인딩으로 교체하고 `naru`를 `ver2/auraji-desktop`으로 완전 대체 | `D:\03_Project_Nova\Auraji-main\ver2\crates\auraji-desktop\src\single_instance.rs:25-115`, `src\main.rs:114`, `naru\Cargo.toml:15-28`, `naru\src\job.rs:16-146`, `naru\src\local_settings.rs:112-117` |
| **DEGRADED** | **wisp** `clew-platform` (`os_auth.rs`, `dialog.rs`) | Win32 `CredUIPromptForWindowsCredentialsW` + `LogonUserW` OS 재인증 및 `MessageBoxW` 네이티브 승인 창 | 비-Windows에서 `AuthOutcome::Unavailable`(`os_auth.rs:371-374`) 및 `DialogOutcome::Unavailable`(`dialog.rs:351-354`) 반환 (단, `DISPLAY`/`WAYLAND_DISPLAY` 감지는 `dialog.rs:77-112`에 이미 구현됨) | Tier 2 승인용 Linux `pkexec`/`polkit` 에이전트 인증 및 `zenity`/`yad` 또는 GTK4/Wayland 네이티브 승인 다이얼로그 연결 | `D:\02_Work\wisp\crates\clew-platform\src\os_auth.rs:133-374`, `src\dialog.rs:77-112,285-354` |
| **DEGRADED** | **Beot VER2** `beot-platform` (`win_env.rs`, `power.rs`) & Python v1~v3 | `HKCU\Environment`, `HKCU\...\Run` 자동시작, `GetSystemPowerStatus`, Python `winreg`/`MessageBoxW`/JobObject/WebView2 레지스트리 GUID/Inno Setup | `win_env.rs:51-108`은 `0600` `user_env.json`으로 정상 폴백하나 `set_windows_autostart`(`115-125행`)는 `UnsupportedPlatform`, `power.rs:64-70`은 `PowerSource::Unknown` 반환 | 자동시작은 `systemd --user` 유닛(`~/.config/systemd/user/*.service`) 또는 `~/.config/autostart/*.desktop`, 전원은 `/sys/class/power_supply/*/online` 읽기로 대체 (데스크톱은 상시 AC) | `D:\02_Work\Beot-src\crates\beot-platform\src\win_env.rs:42-135,246-281`, `src\power.rs:34-70`, `beot\start.py:507-565,1009-1203`, `tools\build_ver2.py:275` |
| **WINDOWS-ONLY APP** | **slide-capture** 전체 캡처·창제어·OCR·폰트 | `windows = "0.58"` + `embed-manifest`; D3D11 + `Windows.Graphics.Capture`(`wgc.rs`), GDI `PrintWindow`(`print_window.rs`), `SetWindowPos` Z-order 하단 숨김(`soft_hide.rs`), `EnumWindows`/`DwmGetWindowAttribute`(`window_list.rs`), WinRT `Windows.Media.Ocr`(`ocr.rs`), 하드코딩 폰트 `C:\Windows\Fonts\malgun.ttf`(`app.rs`) | **Linux 빌드 불가** (단, `egui`/`eframe`, `arboard`, `rfd`, `dirs`, `trash`, `tray-icon` 및 pHash/히스토그램 슬라이드 전환 감지기 `detector/*`, PDF/MD 내보내기 `session/*`은 100% OS 중립) | Ubuntu Wayland/X11 `xdg-desktop-portal` ScreenCast + PipeWire(`ashpd` + `pipewire`) 프레임 캡처, Noto Sans CJK KR(`/usr/share/fonts/...` / `fontconfig`) 탐색, **OCR은 '새벽' 로컬 Vision/OCR API로 이관** | `D:\02_Work\slide-capture\Cargo.toml:21-49`, `build.rs:1-7`, `src\capture\wgc.rs:1-252`, `src\capture\print_window.rs:1-96`, `src\capture\soft_hide.rs:1-84`, `src\capture\window_list.rs:1-174`, `src\ocr.rs:1-163`, `src\app.rs:1351-1378` |
| **MINOR SCRIPT** | **Threads_auto** 보조 스크립트 2종 | `check_draft.py`가 `powershell -NoProfile -Command "... Set-Clipboard"` 호출; `render_beot_visuals.py`가 `C:\Program Files\Google\Chrome\Application\chrome.exe` 및 `E:\작업물_모음\...` 경로 하드코딩 | Linux에서 클립보드 복사 실패(`FileNotFoundError`) 및 크롬 바이너리 미발견 | `wl-copy`(Wayland) / `xclip -selection clipboard`(X11) 분기 및 `/usr/bin/google-chrome` / `chromium` 환경변수화 | `D:\02_Work\Threads_auto\scripts\check_draft.py:42-53`, `scripts\render_beot_visuals.py:9-12`, `CLAUDE.md:9` |

#### B. 이미 Linux 네이티브 호환성이 확보된 코드 자산 (그대로 재사용 가능)
- **`Beot-src` VER2 Rust 코어**:
  - `crates/beot-platform/Cargo.toml:20-21`이 `windows-sys`를 `[target.'cfg(windows)'.dependencies]`로 정확히 격리.
  - `crates/beot-platform/src/paths.rs:79-90`이 Linux `XDG_DATA_HOME`(폴백 `~/.local/share/beot`)을 지원.
  - `crates/beot-sandbox/src/unix_pgid.rs:1-180`에 POSIX `pre_exec(setpgid(0, 0))` + `kill(-pgid, SIGKILL)` 프로세스 그룹 격리 러너가 이미 완성되어 있음.
  - `crates/beot-desktop/src/window.rs:404-415` 및 `headless.rs:14-20`에 `#[cfg(target_os = "linux")]` GTK `default_vbox()` + `WebViewBuilderExtUnix::build_gtk(vbox)` 코드가 이미 작성되어 있음(Ubuntu `libwebkit2gtk-4.1-dev`만 설치하면 작동).
  - `crates/beot-server`, `crates/beot-mcp`, `crates/beot-crypto`, `crates/beot-db`는 순수 Rust(`tokio` + `axum` + `rustls` + `rusqlite` bundled)로 OpenSSL/Win32 의존성이 전혀 없음.
- **`wisp` (`clew` 코어 및 UI)**:
  - `install.sh:1-285`(`clew-linux-x86_64.tar.gz`), `crates/clew-kernel/src/paths.rs:10-24,80-108`(XDG 경로), `crates/clew-platform/src/acl.rs:1-10`(POSIX `0700`/`0600`), `crates/clew-agents/src/adapter.rs:92-129,221-245`(Linux 에이전트 설정 경로), `tools/clew-ui/Cargo.toml:28-35` 및 `src/main.rs:51-62`(`#[cfg(windows)]` 가드 완비).
- **`Auraji-main` (ROS 2 / RL / 스토어 / 원격 워커)**:
  - ROS 2(`rclpy`), Gazebo(`gz`), `rtabmap` 브리지(`auraji_bridge/ros_source.py:271-301`, `tasks/*/env.py`)는 본래 Ubuntu Linux가 1순위 네이티브 환경이며, 데스크톱을 Ubuntu로 전환하면 원격 SSH 우회 없이 로컬 GPU(RTX 4070 SUPER)에서 직접 시뮬레이션+SAC 학습이 가능해진다.
  - `ver2/crates/auraji-store/src/fs_io/acl.rs:32-55,78-107`에 Unix `geteuid()` + `0o700`/`0o600` 소유자·권한 감사(`audit_unix_owner_and_mode`)가 완성되어 있고, `ver2/crates/auraji-worker/src/pull/fs_open_unix_sys.rs:19-135`에 Linux `x86_64`/`aarch64` 원시 `openat` + `O_NOFOLLOW` 심볼릭 링크 방어 시스템콜까지 직접 구현되어 있다.
- **`OPIC` & `Sky_Farm` 웹 데모**:
  - 브라우저 표준 Web API(React 19, IndexedDB, Web Audio API, MediaRecorder, Web Speech API)만 사용하므로 Linux Chromium/Firefox에서 무수정 동작한다 (`D:\01_Study\OPIC\app\package.json:1-26`).

---

### 3.2 Linux 로컬 AI 런타임 '새벽(SAEBYEOK)' 필수 대체·지원 API 스펙 (RTX 4070 SUPER 12GB 맞춤)

#### A. 하드웨어 자원 예산 설계 (RTX 4070 SUPER 12GB VRAM · i7-13700K 16C/24T · 31GB RAM)
- **실가용 VRAM 예산**: Ubuntu Wayland/Xorg 컴포지터 + 브라우저/WebView2GTK 웹뷰 상주분 약 `1.0 ~ 1.5 GiB`를 제외하면 **새벽 데몬(`saebyeokd`)이 제어할 수 있는 안전 상한은 약 `10.5 GiB`**.
- **동시 상주 불가 제약과 슬롯 스왑 원칙**:
  - 주력 코딩/리뷰 LLM `14B Q4_K_M` (KV 캐시 16K~32K `q8_0` 포함 약 `9.2 ~ 10.2 GiB`) 또는 고속 에이전트/규칙 압축용 `7B~8B Q5_K_M` (`5.8 ~ 6.8 GiB`)
  - 음성 STT `faster-whisper large-v3-turbo` (`INT8`/`FP16`, 약 `1.6 ~ 2.2 GiB`) + 경량 Neural TTS (`Kokoro-82M` / `Piper`, `< 0.5 GiB` 또는 i7-13700K CPU 추론)
  - 슬라이드 비전/수식 OCR (`Qwen2.5-VL-3B/7B` 또는 `PaddleOCR`/`Got-OCR2.0`, `1.5 ~ 5.5 GiB`)
  - `Auraji-main` PyTorch + SB3 `SAC` 강화학습 + Gazebo 렌더링 (`3.0 ~ 8.0 GiB`)
  - 위 워크로드들을 동시에 VRAM에 올려둘 수 없으므로, `saebyeokd`는 **단일 통합 추론·오케스트레이션 데몬(`unix:///run/user/$UID/saebyeok.sock` 및 루프백 `http://127.0.0.1:47900`)**으로 기동하되 **On-Demand 모델 슬롯 스왑 + 유휴 TTL 자동 언로드 + 명시적 VRAM Lease/Evict API**(31GB 시스템 RAM `mlock`/페이지 캐시 웜 스왑 활용)를 내장해야 한다.

#### B. '새벽(SAEBYEOK)'이 반드시 제공해야 할 6대 API 및 인터페이스 명세

##### 1) 멀티 프로토콜 로컬 추론 HTTP API (OpenAI + Anthropic + Gemini 호환 레이어)
기존 코드 수정량을 최소화하고 표준 에이전트 도구를 수용하기 위해 단일 로컬 백엔드(`llama.cpp` server / `vLLM` 엔진 래핑) 위에 3종 호환 엔드포인트를 노출한다.
- **엔드포인트**:
  - `POST /v1/chat/completions` & `GET /v1/models` & `POST /v1/embeddings` (OpenAI / `codex` / 범용 로컬 SDK 호환)
  - `POST /v1/messages` (Anthropic Messages API / `claude` `ANTHROPIC_BASE_URL` 호환)
  - `POST /v1beta/models/{model}:generateContent` & `GET /v1beta/models/{model}` (**`OPIC` `geminiEvaluator.ts:389,499`의 베이스 URL만 `http://127.0.0.1:47900`으로 바꾸면 무수정 로컬 구동 가능**, `x-goog-api-key` 로컬 토큰 검증 지원)
- **필수 기능 계약**:
  - **Grammar-Constrained JSON Schema 출력 강제**: `response_format: { type: "json_schema", json_schema: ... }`, Anthropic tool-forced JSON, Gemini `responseMimeType: "application/json"` 요청을 GBNF/llguidance 문법 제약 디코딩으로 직결하여 다음 4개 스키마가 100% 파싱 실패 없이 생성되어야 함:
    1. `Beot` `REVIEW_SCHEMA` (`verdict: pass|reject|opinion`, `conclusion`, `files_read`, `checks`, `risks`, `look` — `beot/review_run.py:21-25`) 및 VER2 `ReviewVerdict` (`crates/beot-agent/src/review.rs:25-39`)
    2. `wisp` `evolve --deep` 제안 배열 및 `evolve --review` `ProposalReview` (`verdict: approve|compress|reject`, `overlap`, `risk`, `reason`, `compressed_text` — `crates/clew-evolve/src/review_rewrite.rs:17-25`)
    3. `OPIC` `AiEvaluation` (`grade`, `holistic_feedback`, `sentence_feedback`, `three_tier_rewrite`, `srs_cards`, `task_metrics` — `geminiEvaluator.ts:452-491`)
    4. `Auraji` MCP 11개 도구 JSON Schema 입출력 (`auraji/mcp/schemas.py`, `ver2/crates/auraji-mcp`)
  - **SSE 스트리밍 및 툴콜링**: `stream: true` (`text/event-stream`), `tools` / `tool_choice` 병렬·순차 함수 호출 지원.
  - **정확한 토큰·캐시 사용량(`usage`) 반환**: `wisp`의 `cost_actual_scan.rs:19-96`이 집계하는 `input_tokens`, `cache_read_input_tokens`(`llama.cpp` KV prompt cache hit 토큰 매핑), `output_tokens` 및 `promptTokenCount` / `cachedContentTokenCount`를 응답마다 정확히 채워 반환.

##### 2) 로컬 에이전트 CLI 하네스 (`saebyeok agent` / 심볼릭 별칭 `sb`)
`Beot-src`(`beot-agent`), `wisp`(`clew-evolve`), `Auraji-main`(`auraji-agent`) 3개 플랫폼이 모두 CLI 서브프로세스 어댑터 구조이므로, 각 저장소에 `SaebyeokAdapter` 1개만 추가(또는 `PATH` shim 연결)하면 즉시 작동하도록 아래 CLI 계약을 표준 지원해야 한다.
- **필수 호환 플래그**:
  - 프롬프트 입력: `-p <prompt>` 및 `stdin` 파이프(`-`)
  - 모델·추론 강도: `--model <slot|alias>` (`fast`→7B/8B, `deep`/`review`→14B, `vision`→VL), `--effort low|medium|high|xhigh` (추론 토큰 예산/샘플링 매핑)
  - 출력 포맷: `--output-format text | json | stream-json` (`Auraji` `stream_usage.rs:33-209`가 요구하는 NDJSON `step_update`/`result` 이벤트 및 `total_cost_usd: 0.0`, `num_turns`, `usage` 필드 준수) 및 `-o <last_message_file>`
  - 스키마 강제: `--json-schema <inline_json>` 및 `--output-schema <schema_file>`
  - MCP 및 도구 격리: `--mcp-config <path>`, `--strict-mcp-config`, `--tools <csv|"">`, `--allowedTools <list>`, `--disallowedTools <list>`, `--no-session-persistence`, `--ephemeral`
  - 실행 예산·샌드박스: `--max-turns <N>`, `--max-budget-usd <F>` / `--max-tokens <N>`, `--print-timeout <dur>`, `--sandbox read-only | workspace-write`
- **내장 Linux 커널 샌드박스 (`Auraji` `ver2/crates/auraji-agent/src/sandbox/unix.rs:14-82` 계약 완전 충족)**:
  - 비특권 `CLONE_NEWUSER | CLONE_NEWNS | CLONE_NEWPID | CLONE_NEWIPC | CLONE_NEWNET` 격리 (`loopback` 외 외부 네트워크 완전 차단, `saebyeokd` 추론 소켓과 허용된 MCP stdio 파이프만 연결)
  - `/mnt/*`, 프로젝트 `data/`, `~/.ssh`, `~/.gnupg`, 브라우저 프로필 마운트 원천 제외 및 읽기 전용 바인드 마운트(`--sandbox read-only`)
  - systemd user `cgroup v2` 슬라이스(`MemoryMax=2G`, `PidsMax=256`) + `prctl(PR_SET_NO_NEW_PRIVS, 1)` + `seccomp-bpf` 위험 시스템콜 차단
  - `Auraji` `StreamScrubber` 방식의 256B 슬라이딩 윈도우 시크릿 실시간 마스킹 내장

##### 3) 멀티모달 오디오 · 음성 평가 · TTS API (`OPIC` 및 `wisp/graphify` 대체)
- **엔드포인트**:
  - `POST /v1/audio/transcriptions` (OpenAI Whisper 호환 — `faster-whisper large-v3-turbo`, 단어 타임스탬프 `verbose_json` 지원; `wisp` `graphify` 음성 전사 즉시 대체)
  - `POST /v1/audio/speech` (로컬 Neural TTS `Kokoro-82M` / `Piper` — `OPIC` `audioEngine.ts:70-154`의 기계적인 브라우저 `speechSynthesis`를 자연스러운 원어민 영어 음성으로 대체 가능)
  - `POST /v1beta/models/saebyeok-audio:generateContent` (또는 `POST /v1/audio/evaluate`): `OPIC` `geminiEvaluator.ts:498-531`의 `{ inlineData: { mimeType: "audio/webm", data: base64Audio } }` 페이로드를 그대로 받아 내부에서 **`faster-whisper`(단어별 타임스탬프·신뢰도·발화 휴지 추출) → 로컬 14B LLM(ACTFL 루브릭 + Constrained JSON `AiEvaluation` 생성)** 2단계 파이프라인으로 처리하여 Gemini 클라우드 의존성과 일 25회 쿼터 제한(`StudioView.tsx:222`)을 완전히 제거.

##### 4) 로컬 비전 & 슬라이드 OCR API (`slide-capture` WinRT OCR 대체)
- **엔드포인트**: `POST /v1/vision/ocr` (입력: PNG/RGBA 프레임 또는 Unix 공유메모리 FD, 언어 힌트 `ko+en`, 모드 `fast | lecture_markdown`)
- **역할**: `slide-capture/src/ocr.rs:84-143`의 Windows 전용 `Windows.Media.Ocr`를 대체하며, 단순 평문 추출뿐 아니라 강의 슬라이드의 한국어·영문·수식(`LaTeX`)·코드블록을 구조화 Markdown으로 추출해 `manifest.json`의 `ocr_text` 품질을 대폭 격상한다(평상시 i7-13700K CPU ONNX `PaddleOCR-v4`로 0 VRAM 구동, 고정밀 요청 시에만 `Qwen2.5-VL` 슬롯 로드).

##### 5) 통합 POSIX 셸/MCP 브로커 & Linux 시크릿 볼트
- **POSIX `clew-sh` + Zero-Secret MCP 게이트웨이**:
  - `wisp/tools/clew-sh`의 `run` / `run_batch` / `session` 3개 도구를 Linux 네이티브(`bash`/`sh` + `setpgid` 프로세스 그룹 + `epoll` 비동기 파이프 + `WriteFence` + `clew_guard` + AGY 8,800B 출력 캡)로 제공.
  - `Beot` `StdioBridge`(`crates/beot-mcp/src/bridge.rs:31,182-227`) 및 `Auraji` `FrameReader`(`ver2/crates/auraji-mcp/src/framing.rs:11-128`)의 **256 KiB 하드 프레이밍 차단 + `.mcp.json` 제로-시크릿 검증 + Ed25519 단기 감쇠 Capability 주입**을 기본 브로커 규격으로 채택.
- **Linux 네이티브 시크릿 볼트 & Tier 2 사람 승인**:
  - `Beot` `dpapi.rs:163-184`의 평문 Base64 폴백을 제거하고 `org.freedesktop.secrets`(`libsecret`) + `age`/ChaCha20-Poly1305 암호화 볼트 제공.
  - `wisp` `clew-platform`(`os_auth.rs`, `dialog.rs`)의 비-Windows `Unavailable`을 대체하는 Linux `polkit` 인증 + Wayland/GTK4 승인 프롬프트 브리지 제공.

##### 6) GPU VRAM Lease(임대) · 모델 Evict · 암호화 헬스체크 API
- **엔드포인트**:
  - `GET /v1/runtime/vram` — 현재 GPU 총량/가용량(NVML 기준), 로드된 모델 슬롯, 활성 임대 목록 조회.
  - `POST /v1/runtime/lease` (`{"holder": "auraji-sac-train", "need_mib": 7168, "ttl_secs": 900, "priority": "exclusive_train"}`) — `Auraji` 강화학습(`tasks/*/train.py`) 시작 전 호출하면 `saebyeokd`가 VRAM 상주 LLM 가중치를 즉시 언로드(또는 31GB 시스템 RAM으로 오프로드)하고 학습 완료(`POST /v1/runtime/release`) 후 복기 에이전트(`auraji-agent`) 턴이 시작될 때 다시 LLM을 GPU로 적재하여 **12GB 단일 카드에서 RL 학습 ↔ AI 복기 루프가 무충돌 교대 실행**되게 함.
  - `POST /v1/runtime/evict` — 수동/긴급 VRAM 즉시 비우기.
  - `GET /health?n=<32hex_nonce>` (`Beot` `proxy.py:132-167` 호환 HMAC-SHA256 응답 증명) 및 `GET /ready` (`beot-supervisor` `probe.rs:14-66` 호환 HTTP 200 준비 상태).

---

### 3.3 제거 가능한 레거시 기능 및 코드 목록

Linux 전용 로컬 런타임 **'새벽(SAEBYEOK)'** 체제로 리빌딩할 때 과감히 제거하여 유지보수 면적과 공격 표면을 줄일 수 있는 레거시 항목은 다음과 같다.

1. **Python → Rust 과도기 이중 구현체 및 Strangler 프록시 계층**:
   - `Beot-src`: Python v1~v3 전체 런타임(`D:\02_Work\Beot-src\beot\*.py`, PyInstaller 패키징 `build_exe.py`, Win32 런처 `launcher\src\main.rs`) 및 Rust 서버 내 Python 역프록시 비교 계층인 `StranglerMode::{ShadowCompare, ProxyLegacy}` (`D:\02_Work\Beot-src\crates\beot-server\src\strangler.rs:15-120`) — VER2 Rust 크레이트(`beot-*`) 단일 스택으로 일원화 가능.
   - `Auraji-main`: Python v1 관제/뷰어/워커(`D:\03_Project_Nova\Auraji-main\auraji\*.py`) 및 Win32 전용 `naru\` 앱 전체(`D:\03_Project_Nova\Auraji-main\naru\*`) — `ver2/` 18개 Rust 크레이트의 `unix.rs` 샌드박스와 `single_instance.rs` 파일 락만 완성하면 Python은 ROS 2 / PyTorch 학습 과제 스크립트(`tasks/*`, `auraji_bridge/*`)만 남기고 관제 계층 전체를 Rust `ver2/`로 일원화 가능.
   - `wisp`: 초기 M0 프로토타입 스크립트(`D:\02_Work\wisp\m0\b\c2\gdip.py` Windows GDI+, `m0\b\c4\send_state.py`) 및 Python 예외 문자열 에뮬레이터(`crates\clew-kernel\src\py_err.rs`), 구 인덱스 파일명 호환 상수(`LEGACY_INDEX_FILENAMES`, `crates\clew-vault\src\incremental.rs:18`).
2. **Windows `cmd.exe` · Win32 · 레지스트리 · 설치기 전용 우회 코드**:
   - `wisp`: `cmd.exe` 8,191자 명령줄 제한 우회 및 `%VAR%` 환경변수 확장 무력화 파서(`tools\clew-sh\src\runner_win.rs`, `crates\clew-security\src\cmd_line.rs`, `lex_cmd.rs`, `lex_cmd_Scan.rs`), WinINet `HKCU\...\Internet Settings` 프록시 리더(`tools\clew-sh\src\web.rs:226-260`), `winresource` 빌드 스크립트(`tools\clew-ui\build.rs`).
   - `Beot-src`: Windows 레지스트리 환경변수·자동시작(`crates\beot-platform\src\win_env.rs`의 `powershell.exe`/레지스트리 분기), DPAPI(`dpapi.rs`), WebView2 레지스트리 GUID 탐색(`beot\start.py:1009-1203`), Inno Setup `ISCC.exe` 패키저(`tools\build_ver2.py:275`).
3. **클라우드 유료 API 쿼터·과금 회피용 우회 계층 (로컬 추론 전환 시 불필요)**:
   - `OPIC`: 일 25회 API 하드캡(`StudioView.tsx:222`, `db.ts:34`) 및 API 키가 없을 때 수동으로 프롬프트를 복사·붙여넣기하던 `gemini-ultra-bridge` UI(`ReviewView.tsx:172-254`) — 로컬 `saebyeokd` 연결 시 무제한 즉시 채점으로 단순화 가능(결정론적 `applyHardGate`와 `buildOfflineDspEvaluation`은 채점 신뢰도를 위해 유지 권장).
   - `Beot-src` & `Auraji-main`: 외부 구독 쿼터 리셋 시각 정규식 대기 루프(`resets 3:50pm (Asia/Tokyo)` 등 `beot/agent.py:751-752`), Orca 다중 Claude 계정 스위칭(`auraji/agent.py:264-294`), 구형 모델 별칭 `CLAUDE_LEGACY` (`beot/review_catalog.py:14`). (단, VER2 `auraji-agent`의 턴·시간·출력 바이트 예산 집행기는 로컬 LLM 무한 루프 방지를 위해 **토큰/시간 예산 집행기로 유지**하는 것이 바람직함).
4. **폐기된 구 버전 아카이브 및 마이그레이션 잔재**:
   - `Beot-src`: pre-M3 IP/Tailscale 멤버 DB 바인딩 컬럼 및 마이그레이션 차단 코드(`beot/room.py:519-528`, `beot/server_core.py:218-225`).
   - `Auraji-main`: `archive/auraji-nobi` 및 `archive/auraji-replay` 구 아카이브 폴더 (`README.md:179`).

---

## 4. 확인한 것(E1 정밀 검증) vs 확인하지 못한 것(미열람 · 외부 · 미실행) 구분

### 4.1 확인한 것 (`E1` 직접 파일 읽기 및 줄번호 검증 완료)
- 7개 대상 디렉터리 전체의 파일 트리(`fd`) 및 Git 저장소 상태 점검 완료 (`Beot-src`, `wisp`, `Sky_Farm`, `Auraji-main`은 Git 저장소; `Threads_auto`, `slide-capture`, `OPIC`은 비-Git 로컬 디렉터리임을 확인).
- 7개 저장소 전체에서 LLM/AI/오디오/비전/OCR/강화학습 호출부, 프롬프트·JSON Schema 강제 구조, CLI 서브프로세스 플래그, 토큰·비용·시간 예산 계측 로직 전수 정규식 검색(`rg`) 및 75개 이상 핵심 소스 파일 줄단위(`파일경로:줄번호`) 직접 열람 완료.
- HTTP/REST, SSE, WebSocket(RFC 6455 & Foxglove WS v1), 이진 스트림(`auraji.stream/1`), MCP 4종(stdio NDJSON & Streamable HTTP), Cloudflare Tunnel/Worker, Tailscale CGNAT 바인딩, SSH 원격 워커, 인증·세션 재검증·CSP·헬스체크 구조 전수 줄번호 확인 완료 (gRPC 사용 `0건` 전수 확인 포함).
- Windows 전용 의존성(`windows-sys`, `windows`, Win32 JobObject/DPAPI/CredUI/WGC/PrintWindow/WinRT OCR/레지스트리/`cmd.exe`/`powershell.exe`)과 Linux 호환 구현(`#[cfg(unix)]`, `#[cfg(target_os = "linux")]`, XDG, `setpgid`, `geteuid`, `openat` `O_NOFOLLOW`, GTK WebView, fail-closed `unix.rs` 샌드박스) 줄단위 대조 완료.

### 4.2 확인하지 못한 것 (제약 준수 미열람 · 저장소 외부 · 정적 조사 한계)
1. **보안 제약 준수로 인해 의도적으로 열람하지 않은 파일 (`미열람 — 보안 규칙 준수`)**:
   - 지시된 비밀값 보호 규칙(`.env`, `.env.*`, `*secret*`, `*token*`, `*key*`, `*credential*`, `*.pem`, `id_rsa*`, `.mcp-auth` 절대 열람 금지)에 따라 환경변수 파일과 인증서/키는 물론, **파일명에 `secret`, `token`, `key`가 포함된 소스 코드 파일도 직접 열지 않았다**:
     - `Beot-src`: `beot/secret_store.py`, `beot/key_mode.py`, `crates/beot-platform/src/keystore.rs`, `crates/beot-platform/src/secret.rs`, `crates/beot-agent/src/secret_scan.rs`, `tools/ui_check/windows_keys.js`
     - `wisp`: `crates/clew-contracts/src/secrets.rs`, `crates/clew-kernel/src/tokens.rs`, `crates/clew-mcp/src/secret_check.rs`, `crates/clew-security/src/secret_*.rs` (단, `apps/clew-hook/src/token_gate.rs`는 시크릿이 아닌 CLI 토큰 절약 훅임을 확인하고 열람함)
     - `Auraji-main`: `naru/src/token.rs`, `ver2/crates/auraji-agent/src/sandbox/secret.rs`, `ver2/crates/auraji-agent/src/sandbox/win_token.rs`, `ver2/crates/auraji-notify/src/secret*.rs`, `ver2/crates/auraji-bridge/src/drive_keyframes.rs`
     - `slide-capture`: `src/hotkey.rs`
   - 위 모듈들의 외부 공개 시그니처와 동작 역할은 이를 호출하는 상위 파일(`lib.rs`, `dpapi.rs`, `bridge.rs`, `enforcer.rs`, `app.rs`, `remote.rs` 등)에서 교차 확인(`E1`)하였으나, 해당 파일 내부의 세부 줄번호는 본 보고서에서 추정 기재하지 않았다.
2. **대상 경로 외부에 존재하는 별도 코드베이스 (`미포함 — 외부 저장소`)**:
   - **`Sky_Farm` 본 게임 및 플러그인 킷 소스 코드**: `D:\02_Work\Sky_Farm`은 공개 소개 페이지(`README.md`, `LICENSE`, `docs/island.js`) 전용 저장소이며, `README.md:36,214-216`에 언급된 Godot 4.7(.NET C# / GDScript) 본 게임(`Overland.exe`)과 Python+PySide6 플러그인 킷 소스는 이 경로에 포함되어 있지 않아 조사 대상 외(`미확인`)이다.
   - **`BlackBuddle/DAEHAN` (및 비공개 `BlackBuddle/Nobi`) 원본 저장소**: 개조 모체로 언급된 `DAEHAN` 자체는 Carbon-Deep-1에 배정된 7개 디렉터리 목록에 포함되지 않아 본 조사에서는 7개 소비자·연동 생태계가 요구하는 런타임 계약 측면에서 역산 설계하였다.
3. **Ubuntu Linux 실기기 크로스 컴파일 및 런타임 구동 (`미확인 — 읽기 전용 정적 조사`)**:
   - 읽기 전용 제약에 따라 빌드 산출물을 생성하는 `cargo check --target x86_64-unknown-linux-gnu`나 실제 서브프로세스 기동 테스트(`E2`/`E3`)는 수행하지 않았으며, 모든 Linux 호환/불호환 판정은 `Cargo.toml` 타깃 조건과 `#[cfg(...)]` 소스 코드에 근거한 정적 검증(`E1`) 결과이다.
