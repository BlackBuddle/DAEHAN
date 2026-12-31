# 새벽(SAEBYEOK) 리빌딩 설계 입력 패키지 (2026-12-30)

- **조사 대상**: Windows 개발 노트북 전체 프로젝트 폴더 및 개발 환경 (완전 읽기 전용 전수 조사)
- **타깃 환경**: Ubuntu Linux 데스크톱 (`RTX 4070 SUPER 12GB`, `i7-13700K`, `31GB RAM`) — `BlackBuddle/DAEHAN` 개조 기반 Linux 전용 로컬 AI 런타임 **'새벽(SAEBYEOK)'**
- **조사 수행**: 8기 병렬 에이전트 (`Astra` 2기 + `Opus 5.6` 2기 + `Carbon` 2기 + 줄단위 정밀 조사 `Carbon` 2기)
- **보안 검증**: 비밀값·API 키·토큰·이메일 주소 0건 포함 (`E2` 정규식 스캔 통과)

> **사전 확인 필수**: 이 노트북 로컬 전체에서 `BlackBuddle/DAEHAN` 원본 저장소 클론은 발견되지 않았습니다(`E2`). 대신 `Project NOVA` 본선에 **`daehan-4070s`(RTX 4070 SUPER 12GB) L3 엣지 추론 서버/클라이언트 클린룸 구현체**가 이미 존재해 이를 핵심 설계 근거로 삼았습니다.

---

## 패키지 구성

| 파일 | 내용 |
|---|---|
| `00_README_SUMMARY.md` | 본 종합 설계 입력 요약서 (1~4장 + 코드 부채 + 미결정 항목) |
| `reports/01_astra1_work.md` | `D:\02_Work` 전체(`Beot-*`, `wisp*`, `Threads_auto`, `Portfolio` 등) 조사 |
| `reports/02_astra2_env.md` | Windows 개발 런타임·CLI·MCP·Tailscale/SSH 원격 접속 구조 조사 |
| `reports/03_opus1_robotics.md` | ROS 2·로보틱스·임베디드(`NOVA`, `Auraji`, `PRIMM`, `STM32` 등) 조사 |
| `reports/04_opus2_arch.md` | 학습/웹/문서, 개발 철학, '새벽' 아키텍처 및 단계별 합격선(M0~M5) 제안 |
| `reports/05_carbon1_inventory.md` | 34개 프로젝트 매니페스트·Git 최근 커밋·활성도 전수 표 |
| `reports/06_carbon2_workflow.md` | `Orca`·`clew`(94개 스킬)·MCP·자동화 파이프라인 7대 불변식 분석 |
| `reports/07_carbon_deep1_ai_code.md` | **줄단위 정밀 감사 1**: AI·에이전트·네트워크·OS 의존성 (`파일:줄번호` 근거) |
| `reports/08_carbon_deep2_robotics_code.md` | **줄단위 정밀 감사 2**: ROS 2·안전 게이트·임베디드·L3 비전·12GB VRAM (`파일:줄번호` 근거) |

---

## 1. 결론 먼저: 주력 작업 유형과 핵심 기술 스택

### 주력 작업 유형 (4대 축)
1. **멀티 에이전트 인프라·도구 개발**: `Orca` + `clew`(구 `wisp`) + `Beot` + `Auraji`를 중심으로 규칙·훅·MCP 브로커·팀 협업 서버·자율 강화학습(RL) 복기 루프를 직접 구축·운영합니다.
2. **Physical AI · 자율주행 로보틱스 (`Project NOVA`)**: ROS 2 Jazzy(30패키지), Raspberry Pi 5(L2) + Arduino Uno R3(L1) 실기, `daehan-4070s`(L3) 오프로딩, RL 정책 ONNX 배포 및 3D 관제(`Auraji`)를 운영합니다.
3. **임베디드·제어 학습 및 디지털 트윈**: STM32F411RE(HAL/FreeRTOS/DMA/PID), 듀얼 MCU 엘리베이터 HIL 트윈(`Project_PRIMM`), 1,400쪽 규모 교재 조판·오프라인 학습 웹앱(`Nova 교재`, `study-site`)을 제작합니다.
4. **무서버 정적 웹·개인 자동화**: OPIc 독학 PWA(`OPIC`), 포트폴리오·블로그(`Portfolio`, `physical-ai-log`), 슬라이드 자동 캡처·OCR(`slide-capture`), SNS 초안 파이프라인(`Threads_auto`)을 운영합니다.

### 핵심 기술 스택
- **핵심 서버·CLI·도구**: **Rust(2024)**로 빠르게 수렴 중(`clew`, `Beot v4`, `Auraji ver2/naru`, `slide-capture` — `axum`, `tokio`, `rusqlite`, `rmcp`, `tao/wry`).
- **로보틱스·ML·자동화**: **Python 3.12**(`uv`/`pixi`), **ROS 2 Jazzy**(`rmw_cyclonedds_cpp`, `zenoh-bridge-ros2dds`, `foxglove_bridge`), PyTorch/SB3/ONNX Runtime, C++17, C(STM32 HAL/Arduino).
- **프론트엔드·관제**: TypeScript, React 18/19, Vite 5/6, Three.js, Vanilla JS 무서버 PWA(Vercel).
- **현재 로컬 LLM 사용 실태 (`E1` 줄단위 확인)**: 7개 주요 AI/에이전트 저장소 중 외부 LLM REST 직통 호출은 `OPIC`(Gemini 2.5 Flash 오디오 채점) 1곳뿐이며, `ollama`/`vllm`/`llama.cpp` 직접 호출 코드는 **0건**입니다. 핵심 도구들은 모두 **격리된 CLI 에이전트 서브프로세스 + MCP 브로커 + JSON Schema 구조화 출력** 방식을 씁니다.

---

## 2. 프로젝트 목록표 (전수 34개 항목, 2026-12-30 기준)

> 활성 판별 기준: `2026-11-30 ~ 2026-12-30` 내 Git 커밋 또는 문서 갱신 = **활성**, 이전/빈 폴더 = **보관·휴면**.

| 프로젝트명 (경로) | 주력 언어 · 프레임워크 | 도메인 | 현재 활성 여부 |
|---|---|---|---|
| `wisp` (`D:\02_Work\wisp`) | Rust 2024 (`clew`, `clew-hook`, `clew-sh` `rmcp`, `clew-ui`) | 에이전트 · CLI · MCP | **활성** (12-30) |
| `Auraji-main` (`D:\03_Project_Nova\Auraji-main`) | Python 3.12(`mcp`, `mcap`, PyTorch/SB3), Rust `ver2`/PyO3, Vite/TS | 에이전트 · RL 관제 · 3D 트윈 | **활성** (12-29) |
| `NOVA 본선 정본` (`D:\벗 서버\팀방\files\work`) | ROS 2 Jazzy(30pkg), Python, C++17, React 18, PlatformIO, `edge_server` | ROS 2 · 자율주행 · L3 Edge AI | **활성** (12-28) |
| `Beot-src` (`D:\02_Work\Beot-src`) | Rust 2024(17 crates, `axum`, `rusqlite`, `wry`/WebKitGTK), Python | 에이전트 · 팀 협업 서버 · MCP | **활성** (12-28) |
| `NOVA 운영·설계 허브` (`D:\벗 서버\Project_Nova`) | Markdown, Python, YAML, Docker Compose, ONNX 정책 번들 | ROS 2 · 아키텍처 · 배포 | **활성** (문서 12-29) |
| `orca 관리` (`D:\04_Keep\orca 관리`) | TypeScript(Orca 커스텀 플러그인 5종), Markdown(Obsidian `vault`) | 에이전트 · 플러그인 · 지식관리 | **활성** (12-23) |
| `ROS 이전 도구` (`D:\01_Study\ROS`) | C#(.NET WinForms), PowerShell, Bash (`OrcaLinuxMigration`) | 인프라 · Ubuntu 듀얼부팅 자동화 | **활성** (12-22~23) |
| `주간 보고` (`D:\03_Project_Nova\주간 보고`) | Python, PowerShell, Markdown | 문서 · 보고 자동화 | **활성** (파일 12-29) |
| `Beot-ver2-canary` (`D:\02_Work\Beot-ver2-canary`) | Rust 바이너리, PWA JS, SQLite | 에이전트 · 카나리 검증 | **활성** (12-20) |
| `Project_PRIMM` + `Elevator_Twin` (`D:\01_Study\Project_PRIMM`) | C(Dual-STM32F411RE), Python(Dual-RPi WS/TCP), Three.js, Vanilla JS | 임베디드 · 디지털트윈 · 교육 | **활성** (12-17~28) |
| `STM32_Source` (`D:\01_Study\STM32_Source`) | C(STM32CubeIDE HAL, FreeRTOS, PID, 60+ 예제) | 임베디드 · 제어 | **활성** (12-17) |
| `OPIC` (`D:\01_Study\OPIC\app`) | TypeScript, React 19, Vite 6, PWA, Gemini REST(오디오) | 웹 · 교육 · 음성 AI | **활성** (12-16) |
| `study-site` (`D:\01_Study\study-site`) | 정적 HTML/CSS/JS, Vercel | 웹 · 교육 허브 | **활성** (12-16) |
| `Nova 교재` (`D:\Nova 교재`) | Python(조판·PPTX·PDF), Markdown, Vanilla JS 학습앱 | 교육 · 출판 자동화 | **활성** (12-16) |
| `Beot-pub` (`D:\02_Work\Beot-pub`) | Python, Rust 런처, Cloudflare Worker (`release/v3.0.8`) | 에이전트 · 협업 서버(공개판) | **활성** (12-16) |
| `wisp-public` (`D:\02_Work\wisp-public`) | Python 3.11+, Rust(`clew-sh`/`clew-ui`) | 에이전트 · 자동화(공개판) | **활성** (12-16) |
| `Sever-work` (`D:\벗 서버\Sever-work`) | ROS 2 Jazzy(28pkg), Python, C++, React 18 | ROS 2 · 통합 검수본 | **활성** (12-14) |
| `Portfolio` (`D:\02_Work\Portfolio`) | Node.js 커스텀 정적 빌더, HTML/CSS/JS, Notion 연동 | 웹 · 포트폴리오 | **활성** (12-13) |
| `physical-ai-log` (`D:\02_Work\physical-ai-log`) | TypeScript, Next.js 13, Notion CMS, Docker | 웹 · 기술 블로그 | **활성** (12-12) |
| `Beot-hotfix-addr` (`D:\02_Work\Beot-hotfix-addr`) | Python, Rust 런처 | 에이전트 · 핫픽스 분기 | **활성** (12-11) |
| `Sky_Farm` (`D:\02_Work\Sky_Farm`) | HTML/CSS/JS(GitHub Pages), Godot 4.7 .NET(배포 안내) | 웹 · 데스크톱 게임 배포 | **활성** (12-09) |
| `wisp-repo` (`D:\02_Work\wisp-repo`) | Python, TypeScript (`clew` 개명 전 구판) | 에이전트 · 자동화(레거시) | **활성** (12-09) |
| `Threads_auto` (`D:\02_Work\Threads_auto`) | Python(`check_draft.py` 500자 게이트), Markdown | 자동화 · SNS 초안 | **활성** (12-08~12) |
| `Project_Nova (Beot)` (`D:\03_Project_Nova\Project_Nova`) | ROS 2 Jazzy(27pkg) + 태스크 워크트리 34개 | ROS 2 · 팀 작업 워크스페이스 | **활성** (12-07~14) |
| `claude-config` (`D:\02_Work\claude-config`) | PowerShell, Markdown, TS/Python | 에이전트 · 환경 부트스트랩 | **활성** (12-01) |
| `slide-capture` (`D:\02_Work\slide-capture`) | Rust(`eframe`/`egui`, WinRT WGC/`Media.Ocr`) | 자동화 · 슬라이드 캡처·OCR | 비-Git (12-22) |
| `백업_공유` (`D:\벗 서버\백업_공유`) | Python(`backup.py`) | 자동화 · 백업 | 비-Git (12-11) |
| `05_Docs` (`D:\05_Docs`) | Python(`sync_active.py`), PowerShell, 백업 보관 | 보관소 · 개인 스크립트 | 비-Git (12-11) |
| `CRAFTANYTHING` (`D:\04_Keep\CRAFTANYTHING`) | Python 3.12(`build123d`, `mujoco`, `PyQt6`, `mcp 2.3`) | 에이전트 · 3D CAD · MCP | **보관/휴면** (11-23) |
| `Beot (홈)` (`C:\Users\이용빈\Beot\Project_Nova`) | Markdown, 초기 Beot 체크아웃 | 에이전트 · 협업 문서 | **보관/휴면** (11-18) |
| `altro-cpp` (`C:\Users\이용빈\altro-cpp`) | C++14, CMake, Eigen3 (외부 오픈소스 클론) | 로보틱스 · 최적제어 | **보관/휴면** (2021-09) |
| `Project_Nova-agent.moved-1211` / `DeepRacer` / `nova_ws` | 빈 Git / `.idea`만 존재 / 빈 `out` 폴더 | 보관 · 빈 스켈레톤 | **보관/휴면** |

---

## 3. 개발 취향 · 아키텍처 패턴 · 워크플로 특징

### 아키텍처 철학 (4개 핵심 프로젝트 공통)
1. **본체-과제 무관성 & 단방향 계층**: `Auraji` 본체는 로봇/ROS 이름을 모르고 JSON Schema로만 결합하며, `Beot`/`clew`는 `xtask`로 단방향 계층 위반을 CI에서 차단합니다.
2. **에이전트는 제안만, 실행은 사람 승인 + 결정론적 가드**: `NOVA`의 `/cmd_vel` 단독 발행자는 `nova_safety_gate`뿐이며, `nova_ai_gate`는 `HMAC-SHA256` 바인딩 + 60초 TTL + 2단계 사람 승인을 강제합니다. `OPIC`도 LLM 점수에 결정론적 규칙 상한(`applyHardGate`)을 겁니다.
3. **Zero-Token 정적 가드 & 엄격한 자원 상한**: `clew-sh` 출력 캡(8.8~16KB), `Beot`/`Auraji` MCP 256KiB 프레임 상한, `Auraji` 5중 예산 집행기(스트림/시간/턴/프레임/USD), `Threads_auto` 500자 사전 검사처럼 LLM 호출 전후에 결정론적 게이트를 둡니다.
4. **Python 프로토타입 → Pure-Rust 단일 바이너리 수렴**: 코어 서버·CLI·브로커는 Rust로 재작성하고, PyTorch/SB3/`rclpy`가 필요한 ML·ROS 구간만 Python으로 남깁니다.

### 도구·네트워크·워크플로 습관
- **로컬 런타임(Windows 노트북)**: Python 3.12(`uv`, `pixi`), Node 26(`pnpm`), Rust 1.99, Tailscale 1.106(실행 중), OpenSSH 9.5, WSL 2.5(배포판 0개), Docker/ROS2/Ollama 미설치. SSH 호스트 별칭 3개(`jetson`, `zemma-tc`, `nova-train`).
- **멀티 에이전트 생태계**: `Orca`(Linux에서는 `orca-ide` 필수 — `/usr/bin/orca` 충돌) + `clew`(94개 스킬, 16개 모드, `clew-sh`·`codebase-memory-mcp`) + 11개 크론 자동화 + `PLAN`/`ROADMAP`/`HANDOFF`/`결정_기록`/`함정_기록` 5종 문서 체계 + `E1`/`E2`/`E3` 증거 등급.
- **보안·통신 습관**: `0.0.0.0` 바인딩 거부(루프백 또는 Tailscale `100.64.0.0/10` + TLS 1.2+), 토큰 해시 저장·1회 표시, `Host`/`Origin` 엄격 검증, gRPC 미사용(REST/SSE/WebSocket/MCP stdio·HTTP/Zenoh mTLS/Foxglove WS v1).

---

## 4. '새벽(SAEBYEOK)' 설계 반영 제안 (Ubuntu Linux, RTX 4070 SUPER 12GB, i7-13700K, 31GB RAM)

### 4.1 반드시 지원해야 할 인터페이스 & VRAM 전략

> **권장 코어 구조**: ROS 비의존 헤드리스 Rust 게이트웨이(`saebyeokd`) + 기성 추론 엔진(`llama-server` 자식 프로세스 감독) + 독립 프로세스 어댑터(NOVA Edge 비전 / 읽기 전용 ROS 2 / 10 Hz 하트비트)

1. **OpenAI 호환 API + Constrained JSON Schema (필수 P0)**
   - `/v1/chat/completions`(SSE, `tools`, `response_format` GBNF/llguidance 문법 제약 강제), `/v1/models`, `/v1/embeddings` + `reasoning_effort`(`low`/`medium`/`high`) 매핑 + `usage`/TPS 반환(`Token Pulse` 호환).
   - 선택 어댑터: Anthropic `/v1/messages`(전역 `summarizer`·정기 점검 오프로딩), Gemini `:generateContent`(`OPIC` URL 교체만으로 로컬 오디오 채점 연동).
   - **로컬 에이전트 CLI 하네스(`saebyeok agent`)**: `Beot`/`clew`/`Auraji`가 기존 서브프로세스 어댑터로 바로 호출할 수 있게 `-p`, `--output-format json|stream-json`, `--json-schema`, `--strict-mcp-config`, `--sandbox read-only` 규격 지원.
2. **MCP 인터페이스 (필수 P0)**
   - **MCP Server (`saebyeok mcp`)**: `clew mcp apply` 호환 stdio(1차) + Streamable HTTP(2차, Origin 검증 필수)로 `saebyeok_summarize`, `saebyeok_review_local`, `saebyeok_korean_polish`, `saebyeok_vision_ocr`(Linux `slide-capture` WinRT OCR 대체), `saebyeok_embed_query` 노출.
   - **MCP Client**: 단독 워커 구동 시 `clew-sh`·`codebase-memory-mcp`·`Auraji` MCP(도구 11개) 호출.
3. **NOVA L3 Edge & 읽기 전용 ROS 2 브리지 (필수 P0~P1, 본체와 프로세스 분리)**
   - **L3 고속 비전(`POST /v1/infer`)**: `NOVA`의 `daehan-4070s` 자리에 직결(왕복 `<= 80 ms`, 결과 수명 `300 ms`, 모델 SHA-256 핀 고정, Apache-2.0 `rfdetr_nano` TensorRT FP16 1차 후보).
     - **사전 수정 필수(줄단위 발견)**: 로봇 클라이언트(`edge_protocol.py`: `frame_seq`, `capture_stamp_s`, `class_id`, `footprint`, `bbox_px`)와 서버(`edge_server/app.py`: `seq`, `frame_stamp_ns`, `label`, `footprint_xy`)의 **JSON 필드가 불일치**하며, `edge_server/app.py`에 mTLS/Bearer 인증 미들웨어가 누락되어 있습니다. 로봇 클라이언트 규격으로 통일해야 합니다.
   - **L4 AI 채팅 접점**: `nova_gateway/web/ai_bridge.py`의 `_planner_fn` 연결 + `nova_ai_gate` 2단계 사람 승인 준수.
   - **[최중요 안전 불변식] 10 Hz `/ai_gate/heartbeat` 프로세스 분리**: `gate_watchdog`은 하트비트 **300 ms** 지연 시 `gate_lock`, **450 ms**에 영구 ESTOP 래치를 겁니다. GPU 추론과 하트비트 데몬을 반드시 분리하고 `chrony` 시계 오차를 `< 10 ms`로 유지하세요.
   - **읽기 전용 ROS 2 어댑터**: 본체(`saebyeokd`)에 `rclpy`를 넣지 말고 별도 프로세스로 `ROS_DOMAIN_ID=96` + `rmw_cyclonedds_cpp` + `LOCALHOST` 합류(`/nova_real/*` 구독만, `/cmd_vel*` 발행 영구 금지).
4. **워크로드 비중 제안 & 12GB VRAM 파티셔닝**
   - **권장 용도 비중**: 코딩·툴콜링·리뷰 **50%** (Tier-0 요약·로컬 리뷰·JSON 추출·민감 코드) / 비전(L3 고속 검출 + 비동기 VLM·OCR) **25%** / 임베딩·한국어 RAG(교재·STM32) **15%** / 오디오·음성(`OPIC` Whisper/TTS) **10%**.
   - **RTX 4070 SUPER 12GB 예산 (실측 전 추정치)**:
     - Ubuntu+관제 WebGL(`0.9~1.2 GB`) + 상주 TensorRT FP16 L3 검출기(`0.4~0.7 GB`) + **단일 7~9B(또는 VLM 겸용) Q4_K_M(`5.5~6.8 GB`, KV `Q8_0`)** = **총 `7.1~8.7 GB`** (여유 `3.3~4.9 GB`). 12~14B 코딩 모델은 동시성 1 슬롯 교체 전용.
     - 임베딩·PaddleOCR·Whisper/TTS는 `i7-13700K`(24스레드) + `31GB RAM` CPU 오프로딩 활용.
     - **GPU VRAM Lease / Evict API (`/v1/runtime/{status,lease,release,unload}`)**: `Auraji` RL 학습이나 Gazebo 시뮬레이터 기동 시 즉시 VRAM을 반환하고, 비전 요청에 LLM보다 높은 우선순위를 부여.

### 4.2 노트북(Windows) → 데스크톱(Ubuntu) 원격 호출 시 필요한 기능
- **접속 경로 1개 고정 (추천: 루프백 바인딩 + `tailscale serve` HTTPS, 비상용 SSH 터널 `ssh -L`)**: `Tailscale Funnel` 및 공유기 인바운드 포트포워딩 금지.
- **이중 인증 & 요청 방어**: Tailscale 신원 헤더 + 기기별 Bearer 토큰(해시 저장·1회 표시·개별 폐기, 추론/관리 권한 분리) + `Host`/`Origin` 정확 일치 + **인증 전 본문 읽기 금지** + 본문/이미지 크기 상한.
- **상태 분리 & 스트리밍 제어**: `/healthz`(생존 + `?n=<nonce>` HMAC) vs `/readyz`(모델 적재·VRAM·온도·큐 길이), SSE keepalive + 클라이언트 단절 시 GPU 생성 즉시 취소 + 대기열 상한 초과 시 `429 Retry-After`.
- **장애 투명성 & 비-자동 폴백**: 오프라인/OOM 시 명확한 오류 분류만 반환하고 **절대 클라우드 API로 원문을 자동 우회 전송하지 않음**.
- **장기 작업·전원·운영**: 작업 ID 재조회·중복 방지 키, Wake-on-LAN / 작업 중 절전 방지(`systemd-inhibit`), `systemd` 자동 재시작(엔진 단독 재시작 분리), 노트북용 1줄 진단 CLI(`saebyeok doctor`).

### 4.3 데스크톱(Linux 전용)에 불필요해 과감히 빼도 되는 기능
- **OS/플랫폼 레거시**: Windows/macOS 분기, 트레이 아이콘, 레지스트리, Defender 예외, DirectML/Metal/ROCm 백엔드, `clew-sh`식 Windows POSIX 에뮬레이션, WinRT WGC/OCR.
- **GUI·웹뷰·중복 플랫폼**: 네이티브 데스크톱 GUI/WebView(상태 웹 1페이지로 충분), 다중 사용자/팀 권한/Git 방 서버(`Beot` 영역), 멀티 에이전트 오케스트레이터(`Orca`/`clew` 영역), RL 학습/Gazebo/Isaac Sim(`Auraji`/`nova-testbed` 영역), 3D 관제 콘솔(`Auraji`/`NOVA` 영역).
- **하드웨어·안전 범위 밖**: 다중 GPU/분산 추론, 자체 추론 커널/양자화 구현, `/cmd_vel` 발행·자체 SLAM/Nav2·100Hz/25Hz 제어 루프·비압축 PointCloud2 수신, 공개 인터넷 터널(Funnel), 모델 상점/자동 업데이트/원격 텔레메트리.

---

## 5. 함께 발견된 Linux 전환 코드 부채 (줄단위 감사 결과)

1. `D:\03_Project_Nova\Auraji-main\ver2\crates\auraji-agent\src\sandbox\unix.rs:84-103`: `namespaces_supported: false` 하드코딩으로 Linux 실행 시 Fail-Closed 차단.
2. `D:\02_Work\wisp\tools\clew-sh\Cargo.toml:36-47` & `runner_win.rs`: `#[cfg(windows)]` 없이 `windows-sys`에 직결되어 Linux 빌드 불가.
3. `D:\02_Work\Beot-src\crates\beot-platform\src\dpapi.rs:163-184`: 비-Windows 환경에서 `seal_base64()` 평문 저장 폴백(보안 취약점 → Linux `libsecret`/`age` 볼트 필요).

---

## 6. M0 착수 전 확정 필요 항목

1. `BlackBuddle/DAEHAN` 원본 저장소 위치·언어·라이선스 확인
2. `daehan-4070s`와 본 Ubuntu 데스크톱 동일 장비 여부 확인 (Auraji 학습 PC `3060+3090`과 구분)
3. NOVA `/v1/infer` 계약 정본 확정 (추천: 로봇 클라이언트 `edge_protocol.py` 기준) 및 `edge_server/app.py` 인증 추가 담당 지정
4. 데스크톱 실기에서 RTX 4070 SUPER 12GB VRAM·속도·툴콜 골드셋 실측 (`E3`)
