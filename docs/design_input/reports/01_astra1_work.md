# 새벽 설계 입력 조사 — D:\02_Work 및 사용자 홈의 Beot

2026-12-30 기준. **첫 연동은 Clew의 읽기 전용 분석 CLI를 권장한다.** 같은 추론 엔진을 Beot 검토 작업에 연결할 때 JSON 스키마 검증을 추가한다. 저장소 수정과 도구 실행을 맡는 에이전트 기능은 별도 단계로 둔다.

## 확인한 범위

E1은 문서와 코드 정적 확인, E2는 로컬 Git 조회다. 아래 경로는 별도 표시가 없으면 D:\02_Work 기준이다. 날짜는 2026년의 현재 HEAD 커밋 날짜다. 조사일 포함 7일 이내는 활발, 8~30일은 최근, 그 이전은 간격으로 표시했다. 분기별 활동을 구분하기 위한 조사 기준이며 유지보수 종료를 뜻하지 않는다. 원격 조회는 하지 않았다.

|대상과 역할|언어·구조 및 근거 파일|로컬 브랜치 · 날짜 · 해시 · 활동|
|---|---|---|
|Beot-src 프로젝트 협업·작업 배정|Rust 워크스페이스와 Python 구현 공존. Axum 서버, MCP, 에이전트 실행기. Cargo.toml, crates/beot-server/src/router.rs, beot/agent.py|main · 12-28 · ed6efc6c · 활발|
|Beot-pub 협업 서버 릴리스|Python, SQLite, Streamable HTTP MCP, JS 워커. beot/server.py 1·20행, beot/review_run.py 239행, worker/index.js|release/v3.0.8 · 12-16 · c61d404 · 최근|
|Beot-hotfix-addr 협업 서버 수정 분기|Python, SQLite, MCP, Orca 훅. beot/server.py 1·20행, beot/orca_hook.py, beot/review_run.py 243행|Dawnilove/hotfix-addr-review2 · 12-11 · eef42ef5 · 최근|
|Beot-ver2-canary Windows 휴대용 시험 배포본|app/README_VER2.txt 1~6행에 로컬 서버 실행법. app/beot.exe, desktop/webview, room/room.db 존재. 구현 언어 미확인|루트 Git 없음. room/repo.git만 main · 12-20 · f252b7b · 최근. 방 이력을 앱 개발일로 해석하지 않음|
|wisp 현재 Clew 규칙 관리·에이전트 보조 도구|Rust CLI와 훅, 승인 후 규칙 반영. README.ko.md 11행, apps/clew, apps/clew-hook, crates/clew-evolve/src/deep_cli.rs|main · 12-30 · 773288b · 활발|
|wisp-public Clew 배포·설정 도구|Python 3.11+ 표준 라이브러리 CLI, 훅·스킬·MCP 설정 관리. README.ko.md 31·55행, clew/core/evolve_deep.py 65행|main · 12-16 · fd7cf9d · 최근|
|wisp-repo WISP 지시 파일·팩 설치|Python 3.11+ CLI, 에이전트별 어댑터. README.md 7·15행, wisp/__main__.py, wisp/adapters|main · 12-09 · 579b454 · 최근|
|Threads_auto 게시 초안 작성 보조|Python. 글감 추출·윤문 후 길이 검증. CLAUDE.md 첫 단락, scripts/check_draft.py 1·18행. 사용자 직접 소통|루트 Git 없음 · 판정 보류|
|Portfolio 포트폴리오 정적 웹·내보내기|HTML/CSS/JS, Node 계열 빌드·Notion 연동 도구. PLAN.md, site/index.html, src/js, tools/build.js, tools/export-notion.js|master · 12-13 · cf5f529 · 최근|
|Sky_Farm 데스크톱 농장 게임 배포·안내|README.md 17·227행에 Windows, Godot 4.7 .NET, GDScript와 C# 명시. 루트에 docs와 images. 게임 구현 검증은 제외|main · 12-09 · bb0db4b · 최근|
|slide-capture 강의 슬라이드 캡처|Rust, egui/eframe, Windows 화면 캡처·OCR 의존성. Cargo.toml의 설명과 Windows 기능 목록|루트 Git 없음 · 판정 보류|
|physical-ai-log 블로그·이력 웹|TypeScript, Next.js, Notion CMS. README.md, package.json, tsconfig.json, src/apis/notion-client|main · 12-12 · 8e56265 · 최근|
|claude-config 여러 코딩 에이전트 환경 설치|PowerShell 설치 스크립트와 설정·문서. README.md 첫 단락, setup.ps1, claude, codex, antigravity, orca|main · 12-01 · 95cdf52 · 최근|
|C:\Users\이용빈\Beot 사용자 워크스페이스|.agent/hooks와 app 존재. Project_Nova/AGENTS.md 1행에 Beot MCP 작업 수신, 벗/계획서.md 16행에 DDS 번호·시뮬레이션 계획. Markdown 협업 문서 중심. 실제 구현 언어 미확인|홈 Beot 루트 Git 없음. Project_Nova만 main · 11-18 · 2bbd314 · 간격|

## 코드에서 확인한 호출 경계

1. **프로세스 호출**. wisp/crates/clew-evolve/src/deep_cli.rs 48~128행은 Claude와 Codex를 탐색하고 프롬프트를 표준 입력으로 전달한다. 제한 시간을 설정하고 표준 출력을 수집한다. Python 계열 wisp-public/clew/core/evolve_deep.py 65행에도 출력 형식 옵션이 있다. Beot-src/crates/beot-agent/src/adapters_builtin.rs 1~54행은 다섯 CLI를 명시하며 일반 작업과 읽기 전용 검토에 다른 실행 프로필을 쓴다.
2. **구조화된 결과**. Beot-pub와 Beot-hotfix-addr의 review_run.py는 JSON 출력과 JSON 스키마를 함께 요청한다. Beot-src/beot/review_run.py 27행에도 같은 옵션이 있다. 반면 beot/ci_ai_init.py 815행은 도구를 끄고 텍스트를 받는다. 같은 제품군의 분기들은 하나의 연동 사례로 센다.
3. **업무 도구와 이벤트**. Beot-src/crates/beot-mcp/src/bridge.rs 1행은 로컬 stdio/pipe JSON-RPC 브리지다. protocol.rs 97행과 handler.rs 27행은 tools/list와 tools/call을 다룬다. crates/beot-server/src/sse.rs 1~2행은 사용자별 이벤트 필터링, 재연결과 재동기화를 설명한다. 이 근거만으로 모델 출력 스트리밍이나 모델 자체 도구 선택이 이미 구현됐다고 볼 수 없다.
4. **외부 연동**. 웹 프로젝트의 Notion 연동과 에이전트 CLI 호출은 서로 다른 작업이다. 조사한 주요 실행 경로에서 특정 모델 HTTP API나 기존 로컬 추론 서버에 직접 의존하는 증거는 확보하지 못했다. CLI 내부의 실제 추론 위치는 미확인이다.

## 새벽에 권장하는 구현 순서

|순서|제안과 근거|인수 확인 방법|
|---|---|---|
|1. 로컬 단건 추론|Linux에서 새벽 전용 CLI 어댑터를 추가한다. UTF-8 표준 입력, 텍스트 또는 단일 JSON 표준 출력, 표준 오류로 진단 분리, 실패 종료 코드와 취소를 지원한다. Clew의 기존 프로세스 호출과 맞춘다. 외부 모델 전송은 기본 해제한다.|Clew 분석에서 한국어 긴 입력, 빈 입력, 시간 초과를 시험한다. 실패 시 자동으로 외부 CLI에 원문을 넘기지 않는지 확인한다.|
|2. 읽기 전용 검토|Beot 검토 스키마를 어댑터가 검증한다. 도구 비활성화와 실행 권한을 호스트가 강제한다. 생성된 문장만으로 접근 권한을 부여하지 않는다.|잘린 JSON, 필수 필드 누락, 비정상 종료를 성공으로 처리하지 않는지 확인한다. Threads의 500자 제한도 기존 검사기로 판정한다.|
|3. 상주 추론과 자원 관리|제공 사양인 RTX 4070 SUPER 12GB와 RAM 31GB에서 단일 모델·동시 생성 1개로 측정을 시작한다. 대기열과 취소를 두고 모델 가중치, 문맥 캐시, 실행 여유분을 함께 측정한다. 반복 로딩 비용이 크면 CLI 뒤에 로컬 소켓 기반 상주 프로세스를 둔다.|짧은 윤문과 긴 코드 검토별로 첫 출력 지연, 처리량, 최대 VRAM·RAM, 취소 후 회수량을 측정한다. 수치 확보 전 모델 크기와 문맥 상한은 확정하지 않는다.|
|4. 선택적 에이전트 연동|자율 작업이 필요해지면 도구명과 인수를 구조화해 호스트에 반환한다. 호스트가 허용 목록·스키마·승인을 확인하고 기존 Beot MCP를 호출한다. 대화형 화면 수요가 생기면 생성 스트림을 별도로 지원한다.|미등록 도구, 잘못된 인수와 사람 전용 작업을 거절하고 취소 후 중복 실행이 없는지 시험한다.|

초기 범위에서 제외할 항목은 Windows 트레이·화면 캡처·OCR, 게임 엔진, CMS 동기화, SNS 발행, Git 방 서버와 협업 이벤트 재구현이다. 각 앱에 이미 담당 경계가 있다. 공개 추론 서버, 모든 공급자 API 호환, 분산 GPU 실행, 멀티모달 모델도 이번 조사에서 선행 요구를 확인하지 못했다.

## 미확인과 제약

- 대상 루트 전체를 열거하고 대표 문서와 호출부를 선별했다. 모든 소스 행, 과거 브랜치, 미커밋 변경과 원격 최신 여부는 조사하지 않았다. Git은 각 저장소에서 git log -1 --format='%cs %h %D'로 확인했다.
- 비밀 파일, 사용자 프로필 내용, 방 DB와 실행 파일 내부는 열지 않았다. 첫 홈 경로 검색에서 rg가 물결표를 확장하지 못해 “지정된 경로를 찾을 수 없습니다. (os error 3)”가 발생했다. HOME 절대 경로로 재조회해 해소했다. 남은 접근 차단은 없다.
- BlackBuddle/DAEHAN 자체와 Ubuntu 실기는 조사 대상 밖이다. 호환성, 모델 품질, 처리 성능은 미확인이다. 읽기 전용 조사로 린터·타입 검사·테스트는 실행하지 않았다.
- 다음 검토에서는 Clew 분석 결과 형식과 Beot 검토 스키마를 적법한 합성 입력으로 각각 대조해 첫 어댑터의 성공·오류 규약을 확정한다.
