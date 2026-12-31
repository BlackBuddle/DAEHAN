# Carbon-1 전수 조사 보고서: 전체 프로젝트 메타데이터 · Git 활성도 · 의존성 매니페스트 인벤토리

- **조사 일시**: 2026-12-30 (KST)
- **조사 역할**: Carbon-1 (읽기 전용 전수 조사)
- **조사 목적**: Ubuntu Linux 데스크톱(`RTX 4070 SUPER 12GB`, `i7-13700K`, `31GB RAM`)에서 `BlackBuddle/DAEHAN`을 개조해 Linux 전용 로컬 AI 런타임 **'새벽(SAEBYEOK)'**을 리빌딩하기 위한 로컬 자산·의존성·플랫폼 결합도 설계 입력 자료 수집
- **활성 판별 기준**: `2026-12-30` 기준 최근 1개월 이내(`2026-11-30 ~ 2026-12-30`) 커밋 존재 = **활성**, `2026-11-29` 이전 또는 빈 저장소 = **보관/휴면** (`비-Git` 폴더는 별도 표기)
- **보안·무결성 준수**: 조사 대상 10개 루트 내 파일 생성·수정·삭제 `0건`(`E2`). `.env*`, `*secret*`, `*token*`, `*key*`(`vapid_keys.json` 등), `*credential*`, `*.pem`, `id_rsa*`, `.mcp-auth`, `.mcp.json`, `room.identity`, `profile.json` 등 민감 파일 열람 `0건`, 보고서 내 비밀번호·토큰·API 키·이메일 주소 기재 `0건`.

---

## 1. 핵심 요약 (Executive Summary)

1. **전수 스캔 규모 (`E2`)**: 지정된 10개 대상 루트 하위에서 **총 32개 프로젝트/작업 단위**(독립 Git 작업 저장소 **24개** + 카나리 베어 Git 저장소 **1개** + 워크트리 군 **2곳**[총 51개 워크트리] + 비-Git 프로젝트/폴더 **8개**)를 전수 식별했다.
2. **Git 활성도 분포 (`E2`)**:
   - **활성 Git 저장소 (20개 + 베어 1개)**: `wisp`(`2026-12-30`), `Auraji-main`(`2026-12-29`), `팀방/files/work`(`2026-12-28`), `Beot-src`(`2026-12-28`), `orca 관리`(`2026-12-23`), `Beot-ver2-canary/room/repo.git`(`2026-12-20`), `주간 보고`(`2026-12-17`), `study-site`(`2026-12-16`), `Beot-pub`(`2026-12-16`), `OPIC/app`(`2026-12-16`), `wisp-public`(`2026-12-16`), `Nova 교재`(`2026-12-16`), `Sever-work`(`2026-12-14`), `Portfolio`(`2026-12-13`), `벗 서버/Project_Nova`(`2026-12-12`, 미추적/작업 문서는 `12-29`까지 갱신), `physical-ai-log`(`2026-12-12`), `Beot-hotfix-addr`(`2026-12-11`), `Sky_Farm`(`2026-12-09`), `wisp-repo`(`2026-12-09`), `03_Project_Nova/.../Project_Nova`(`2026-12-07`, 하위 태스크 워크트리는 `12-14`), `claude-config`(`2026-12-01`).
   - **보관/휴면 Git 저장소 (4개)**: `CRAFTANYTHING`(`2026-11-23`), `C:/Users/이용빈/Beot/Project_Nova`(`2026-11-18`), `altro-cpp`(`2021-09-15`), `Project_Nova-agent.moved-1211`(커밋 없는 빈 `master`).
3. **`BlackBuddle/DAEHAN` 및 '새벽(SAEBYEOK)' 직접 연관 자산 확인 (`E1`, `E2`)**:
   - 로컬 10개 경로 내에 `BlackBuddle/DAEHAN` 원본 저장소 자체의 로컬 클론 폴더는 **존재하지 않음**(`fd` 전수 검색 확인).
   - 대신 `D:\벗 서버\팀방\files\work`(Project NOVA 최신 본선) 및 `D:\벗 서버\Project_Nova\docs` 내에 **`daehan-4070s` (`RTX 4070 SUPER 12GB`) 타깃 L3 엣지 추론 서버·클라이언트·L4 승인 게이트 클린룸 구현체**가 존재한다:
     - `edge_server/app.py`: `daehan-4070s`용 Apache-2.0/MIT 클린룸 L3 비안전 추론 서비스(EWMA RTT 250ms·온도 75°C 서킷 브레이커, 스키마 경계 검증).
     - `docker/edge/compose.edge.yaml`: `RTX 4070 SUPER 12GB` 전용 격리 컨테이너(`non-root 1000:1000`, `read_only: true`, `cap_drop: ALL`, NVIDIA GPU 예약, `edge_zenoh_net` 내부 브리지, `:8090/healthz`).
     - `nova_edge` & `nova_ai_gate`: L3 GPU 오프로딩 클라이언트(mTLS/Bearer, JPEG q50/`zlib` 150KB 예산, `chronyc` 시계 오프셋 감시, L2 폴백 가드) 및 L4 AI 명령 HMAC-SHA256 2단계 사람 승인 게이트.
     - `Auraji-main/docs/관제/단계/DV3/DV3_새벽칸_준비.md`: Linux `tmux` + `/proc/locks`(`flock`) 기반 무인 야간/새벽 GPU 학습 슬롯 스케줄러(`dv3_dawn.sh`).
4. **Linux 이식성 핵심 발견 (`E1`)**:
   - `Beot-src` v4.0.4는 `2026-12-28` 커밋에서 이미 **Linux POSIX 환경 저장소, 헤드리스 브라우저 허브, Linux WebKitGTK 지원, Ubuntu CI**가 반영되었다.
   - 반면 Rust 워크스페이스 중 **`wisp/tools/clew-sh`**(`windows-sys 0.61`, `runner_win.rs`), **`Auraji-main/naru`**(`windows-sys 0.101`), **`Auraji-main/ver2`**(`windows-sys 0.61`), **`slide-capture`**(`windows 0.58` Direct3D11/WinRT OCR)는 Windows 전용 시스템 크레이트 결합이 존재하므로 Linux 전용 '새벽' 런타임에 통합/재사용할 경우 조건부 컴파일(`cfg(unix)`) 또는 POSIX 러너 분리가 필요하다.

---

## 2. 전체 프로젝트 통합 인벤토리 마크다운 표 (주력 언어 · 프레임워크 · 도메인 · 매니페스트 · 활성도)

| # | 루트 경로 | 프로젝트 폴더 | Git 여부 / 상태 | 최근 커밋 일시 (브랜치) | 주력 언어 | 핵심 프레임워크 · 런타임 · 라이브러리 | 도메인 | 확인된 매니페스트 파일 |
|---:|---|---|---|---|---|---|---|---|
| 1 | `D:\01_Study` | `OPIC` (`OPIC/app`) | Git / **활성** | `2026-12-16` (`main`) | TypeScript, HTML/CSS | React 19, Vite 6.1, `vite-plugin-pwa`, `idb`, `jszip`, Vercel | 웹 · 교육 (OPIc 무서버 학습 PWA) | `app/package.json`, `app/vercel.json`, `app/tsconfig.json`, `app/vite.config.ts` |
| 2 | `D:\01_Study` | `Project_PRIMM` (통합: `STM32_StepBench`, `Embedded_Review_Plan`) | 비-Git (최근 작업 `2026-12`) | 해당 없음 | JavaScript, Python, C, HTML/CSS | Vanilla JS, Python 로컬 서버(`serve.py`), STM32 HAL 헤더 스텁, Obsidian 노트 | 교육 · 임베디드 (PRIMM 기반 STM32 단계별 실습 벤치) | `HANDOFF.md` (별도 패키지 매니페스트 없는 무의존성 구조) |
| 3 | `D:\01_Study` | `Project_PRIMM/미니프로젝트/Elevator_Twin_Project` | 비-Git | 해당 없음 | C, Python, JavaScript | STM32 듀얼 MCU(`M1`/`M2`) UART 펌웨어, RPi Python WebSocket/센서융합 허브, Three.js 3D 웹 트윈 | 임베디드 · 디지털트윈 · 웹 | `README.md`, `fw_bin/build_all.ps1` |
| 4 | `D:\01_Study` | `ROS` (`OrcaLinuxMigration`, `OrcaBackup`, `UbuntuDualBootSetup`) | 비-Git (`HANDOFF` `2026-12-22`) | 해당 없음 | Bash, PowerShell, C# | `rsync`, `robocopy`, .NET WinForms (`SystemInspector`, `DualBootConfigurator`) | 자동화 · 인프라 (Windows→Ubuntu 24.04 듀얼부팅 및 Orca/Claude 이전) | `OrcaLinuxMigration/README.md`, `UbuntuDualBootSetup/README.md`, `app.manifest`, `HANDOFF.compact.md` |
| 5 | `D:\01_Study` | `STM32_Source` (`Ver.Dawni`, `Ver.pro` 등 60+ 예제) | 비-Git | 해당 없음 | C | STM32 HAL, STM32CubeIDE, STM32CubeMX, CMake(일부 예제) | 임베디드 · 제어 (GPIO/EXTI/UART/I2C/PWM/ADC/초음파/모터/엔코더/PID/FSM) | 60+개 `.cproject` · `*.ioc`, `17_BTN_EXTINT/CMakeLists.txt`, `_교수님_원본/README.md` |
| 6 | `D:\01_Study` | `study-site` | Git / **활성** | `2026-12-16` (`main`) | HTML, CSS, JavaScript | 정적 웹 포털(`nova-app`, `nova-book`, `nova-guide`, `stm32`), Vercel | 웹 · 교육 (NOVA 교재/학습앱 · STM32 배선 통합 사이트) | `vercel.json` |
| 7 | `D:\02_Work` | `Beot-src` (v4.0.4 본선) | Git / **활성** (+워크트리 17개) | `2026-12-28` (`main`) | Rust (2024), Python, JavaScript | Rust 17 크레이트(`axum 0.8`, `tokio 1.44`, `rusqlite 0.35`, `rustls 0.23`, `tao 0.37`/`wry 0.57` WebView2·WebKitGTK, `ed25519-dalek`, `aes-gcm`), Python(`mcp 1.30`, `uvicorn 0.54`, `cryptography 50.0`) | 에이전트 · 협업 서버 · 데스크톱 (멀티 에이전트 팀 룸·Git·CI·MCP 서버, Linux 지원 포함) | 루트 `Cargo.toml`, `bins/beot/Cargo.toml`, `crates/beot-*/Cargo.toml`(17개), `launcher/Cargo.toml`, `xtask/Cargo.toml`, `requirements.txt`, `README.md`, `CLAUDE.md`, `AGENTS.md` |
| 8 | `D:\02_Work` | `Beot-pub` (v3.0.8 공개본) | Git / **활성** | `2026-12-16` (`release/v3.0.8`) | Python, Rust, JavaScript | Python(`mcp`, `cryptography`, `uvicorn`, `pystray`), Rust 런처(`tao`/`wry`), Cloudflare Worker(`worker/`) | 에이전트 · 협업 서버 (공개 배포 저장소) | `requirements.txt`, `launcher/Cargo.toml`, `README.md` |
| 9 | `D:\02_Work` | `Beot-hotfix-addr` | Git / **활성** (핫픽스 분기) | `2026-12-11` (`Dawnilove/hotfix-addr-review2`) | Python, Rust, JavaScript | `Beot` v3 계열 Python 서버 + Rust 런처 | 에이전트 · 협업 서버 (재연결 역할 검증 핫픽스본) | `requirements.txt`, `launcher/Cargo.toml`, `README.md`, `CLAUDE.md` |
| 10 | `D:\02_Work` | `Beot-ver2-canary` | 비-Git 루트 (내부 베어 Git **활성**) | `2026-12-20` (`room/repo.git` `main`) | Rust 바이너리, JavaScript | 빌드된 `beot.exe` + PWA UI(`manifest.json`, `sw.js`) + SQLite(`room.db`) | 에이전트 · 협업 서버 (카나리 런타임 검증 환경) | `app/ui/manifest.json`, `app/README_VER2.txt` |
| 11 | `D:\02_Work` | `wisp` (`clew` 네이티브 Rust 본체) | Git / **활성** | `2026-12-30` (`main`) | Rust (1.88), Markdown | Rust 워크스페이스(`apps/clew`, `apps/clew-hook`, 16개 `crates/clew-*`, `tools/clew-sh` [`rmcp 3.12`, `tokio`, `deno_task_shell`, `grep-*`], `tools/clew-ui` [`tao`/`wry`], `xtask`) | 에이전트 · 자동화 · MCP (Claude/Codex/AGY 통합 규칙·스킬·훅 관리기 및 고속 셸 MCP) | 루트 `Cargo.toml`, `apps/*/Cargo.toml`, `crates/clew-*/Cargo.toml`(16개), `tools/clew-sh/Cargo.toml`, `tools/clew-ui/Cargo.toml`, `rust-toolchain.toml`, `README.md` |
| 12 | `D:\02_Work` | `wisp-public` (`DotoriLab/clew` v1.3.3) | Git / **활성** | `2026-12-16` (`main`) | Python (3.11+), Rust, HTML/JS | Python 표준 라이브러리 기반 CLI(`setuptools`), Rust(`clew-sh`, `clew-ui`), 정적 소개 사이트(`site/`) | 에이전트 · 자동화 (공개 릴리스 저장소) | `pyproject.toml`, `tools/clew-sh/Cargo.toml`, `tools/clew-ui/Cargo.toml`, `README.md`, `README.ko.md` |
| 13 | `D:\02_Work` | `wisp-repo` (구 `wisp` 레거시) | Git / **활성** (개명 전 구판) | `2026-12-09` (`main`) | Python, TypeScript | Python 훅/어댑터, Orca 플러그인 팩(`agent-band`, `agent-guard`) | 에이전트 · 자동화 (`clew` 개명 이전 저장소) | `README.md`, `README.en.md`, `packs/manifest.json`, `packs/*/orca-plugin.json` |
| 14 | `D:\02_Work` | `claude-config` | Git / **활성** | `2026-12-01` (`main`) | PowerShell, Markdown, TS/Python | `setup.ps1`, 에이전트별 규칙/훅(`claude`, `codex`, `antigravity`, `orca`), 백업 플러그인(`egm`, `ponytail`, `frontend-design`) | 에이전트 · 자동화 (멀티 에이전트 개인 환경 부트스트랩) | `README.md`, `claude/CLAUDE.md`, `codex/AGENTS.md`, `antigravity/AGENTS.md`, `claude/skills/stageshow/package.json` |
| 15 | `D:\02_Work` | `Portfolio` | Git / **활성** | `2026-12-13` (`master`) | JavaScript, HTML/CSS | Node.js 커스텀 정적 빌더/감사기(`tools/build.js`, `check.js`), Notion 연동 스크립트, Vercel | 웹 · 문서 (기술 포트폴리오 및 노트필기형 학습 블로그) | `vercel.json`, `PLAN.md`, `HANDOFF.md` |
| 16 | `D:\02_Work` | `physical-ai-log` | Git / **활성** | `2026-12-12` (`main`) | TypeScript | Next.js 13.4, React 18.2, `@tanstack/react-query`, `@emotion/styled`, `notion-client`, `react-notion-x`, `mermaid`, Docker(`node:18-bookworm`) | 웹 (Notion 기반 Physical AI 기술 블로그) | `package.json`, `Dockerfile`, `Makefile`, `tsconfig.json`, `vercel.json`, `README.md` |
| 17 | `D:\02_Work` | `Sky_Farm` | Git / **활성** | `2026-12-09` (`main`) | HTML, CSS, JavaScript | GitHub Pages 정적 소개 사이트 (`Overland: Sky Farm` v1.2.0 Windows DirectX12 데스크톱 게임 배포 허브) | 웹 · 데스크톱 게임 배포 | `README.md`, `LICENSE` |
| 18 | `D:\02_Work` | `Threads_auto` | 비-Git (초안 `2026-12-08`) | 해당 없음 | Python, Markdown | `scripts/check_draft.py`(500자 검증·파싱), `render_beot_visuals.py` | 자동화 · 문서 (Threads SNS 공유 반자동 초안 파이프라인) | `CLAUDE.md` |
| 19 | `D:\02_Work` | `slide-capture` | 비-Git | 해당 없음 | Rust (2021) | `eframe`/`egui 0.29`, `windows 0.58` (Direct3D11, WinRT `Graphics.Capture`, `Media.Ocr`), `image 0.25`, `tray-icon` | 자동화 · 데스크톱 유틸리티 (Windows 백그라운드 강의 슬라이드 자동 캡처·OCR) | `Cargo.toml`, `build.rs` |
| 20 | `D:\03_Project_Nova` | `Auraji-main` (v1.20.0 + `ver2` + `naru`) | Git / **활성** | `2026-12-29` (`main`) | Python (3.12 / 3.10), Rust (2024), TypeScript | Python 본체(`mcp 2.3.0`, `jsonschema`, `mcap 1.3.1`, `websockets`, `mcap-ros2-support`), RL 과제팩 10종(`torch 2.15.0`, `stable-baselines3 2.9.2`, `gymnasium 1.4.0`), Rust `ver2` 17 크레이트+PyO3(`pyo3 0.30`), `naru`(`tao 0.38`/`wry 0.58`), UI(`TypeScript 5.8`, `Vite 6.3`) | 에이전트 · ROS · 강화학습 관제 · 3D 디지털트윈 (자율 RL 복기·제안·재학습 MCP 루프 및 3D 복셀 관제) | `pyproject.toml`, `tasks/*/requirements.txt`(10개), `probes/agent/requirements.lock.txt`, `naru/Cargo.toml`, `ver2/Cargo.toml` + 하위 20개 `Cargo.toml`, `ver2/bindings/auraji-expr-py/pyproject.toml`, `ver2/ui/package.json`, `README.md`, `CLAUDE.md` |
| 21 | `D:\03_Project_Nova` | `Project_Nova` (`beot/data/Beot/Project_Nova` + `tasks/*` 34개) | Git / **활성** (태스크 워크트리 `12-14`) | 본체 `2026-12-07` (`main`) / 워크트리 `2026-12-14` | Python, C++, TypeScript, Arduino C++ | ROS 2 Jazzy 패키지 27종(`ament_cmake`/`ament_python`), React 18 + Vite 5(`nova_ui`), PlatformIO(`uno`), Docker Compose, 포터블 Beot 앱(`beot/app`) | ROS · 자율주행 · 임베디드 (팀원 `Dawni` 작업용 Beot 워크스페이스 및 34개 기능 워크트리) | 27개 `package.xml` + `CMakeLists.txt`/`setup.py`, `docker/docker-compose.yml`, 3개 `Dockerfile`, `platformio.ini`, `nova_ui/package.json`, `requirements-evaluation.txt`, `CLAUDE.md` |
| 22 | `D:\03_Project_Nova` | `Project_Nova/.../Project_Nova-agent.moved-1211` | Git / **보관/휴면** | 커밋 없음 (`master` unborn) | 해당 없음 | 초기화된 빈 Git 백업 폴더 | 보관/백업 | 없음 |
| 23 | `D:\03_Project_Nova` | `주간 보고` | Git / **활성** | `2026-12-17` (`main`, 파일 `12-29`까지 존재) | Python, PowerShell, Markdown | 일일 아우라지 로그 병합 및 주간 보고서 HTML/PDF 생성 스크립트(`merge_daily.py`, `render_weekly_folio.py`, `make_pdf.ps1`) | 문서 · 자동화 (1~8주차 팀 주간/일일 보고 자동화) | 별도 의존성 매니페스트 없음 (`tools/*.py`, `tools/*.ps1`) |
| 24 | `D:\04_Keep` | `CRAFTANYTHING` | Git / **보관/휴면** | `2026-11-23` (`main`) | Python (3.12+) | `build123d >=0.13`, `mujoco >=3.2`, `PyQt6 6.12.1`, `PyQt6-WebEngine`, `mcp >=2.3,<3`, `pyyaml`, `filelock` | 에이전트 · CAD · 로보틱스 (대화·사진 기반 3D CAD 및 URDF/STL/STEP/도면 생성 MCP 앱) | `pyproject.toml`, `README.md`, `CLAUDE.md`, `PLAN.md`, `ROADMAP.md` |
| 25 | `D:\04_Keep` | `orca 관리` (`custom-plugins` + `vault`) | Git / **활성** | `2026-12-23` (`master`) | TypeScript, Markdown | Orca 커스텀 플러그인 5종(`my-account-failover`, `my-antigravity-swarm-hive`, `my-remote-activity-monitor`, `my-snippets`, `my-token-pulse`), Obsidian 세컨드 브레인(`vault/`), PC/저장소 이관 문서 | 에이전트 · 플러그인 · 지식관리 | `custom-plugins/*/orca-plugin.json`(5개), `tsconfig.json`, `custom-plugins/*/README.md`, `vault/CLAUDE.md`, `vault/AGENTS.md`, `HANDOFF.md` |
| 26 | `D:\벗 서버` | `Project_Nova` (방장 운영·설계·배포 허브) | Git / **활성** | `2026-12-12` (`master`, 문서 `12-29` 갱신) | Markdown, Python, YAML | NOVA v2.1 마스터 설계·12인 감사·야망 숙의 보고서(`12-29`), 학습 PC/엣지 Compose 아카이브(`nvcr.io/nvidia/pytorch:24.10-py3`, `osrf/ros:jazzy-desktop-full`), Pi 5 필드 킷(`tar.gz`) 및 ONNX 정책 번들 | ROS · 아키텍처 · 거버넌스 · 배포 | `CLAUDE.md`, `HANDOFF.md`, 아카이브 내 `docker-compose.train-pc.yml`, `compose.edge.yaml` |
| 27 | `D:\벗 서버` | `Sever-work` | Git / **활성** | `2026-12-14` (`main`) | Python, C++, TypeScript, Arduino C++ | ROS 2 Jazzy 패키지 28종, `nova_ui`(React 18/Vite 5), PlatformIO(`uno`), Docker Compose | ROS · 자율주행 · 임베디드 (방장 `Sever` 통합 검수용 체크아웃) | 28개 `package.xml` + `CMakeLists.txt`/`setup.py`, `PORT_MANIFEST.yaml`, `docker/docker-compose.yml`, 3개 `Dockerfile`, `platformio.ini`, `nova_ui/package.json`, `CLAUDE.md` |
| 28 | `D:\벗 서버` | `팀방` 및 `팀방/files/work` (NOVA 본선 정본) | Git / **활성** (`팀방` 루트는 서버 런타임 DB) | `2026-12-28` (`main`) | Python, C++, TypeScript, Arduino C++, Bash | **ROS 2 Jazzy 패키지 30종**(Nav2, SLAM Toolbox, `ros2_control`, `nova_ai_gate` L4 승인게이트, `nova_edge` L3 오프로딩 포함), `edge_server`(`daehan-4070s` 클린룸 추론 서버), `onnxruntime 1.23.2`, `ai-edge-litert 2.1.0`, `nova_ui`(React 18/Vite 5/Vitest), PlatformIO(`uno`/AVR), Docker & Linux `systemd` 유닛 4종 | ROS · 자율주행 · L3 엣지 AI · 임베디드 (Project NOVA 최신 정본 저장소 및 Beot 팀방 서버) | 30개 `package.xml` + `CMakeLists.txt`(14개)/`setup.py`(16개), `docker/docker-compose.yml`, `docker/edge/compose.edge.yaml`, 3개 `Dockerfile`, `deploy/systemd/*.service`, `platformio.ini`, `nova_ui/package.json`, `requirements-evaluation.txt`, `CLAUDE.md` |
| 29 | `D:\벗 서버` | `백업_공유` | 비-Git | 해당 없음 | Python | `backup.py` 기반 서버 문서·상태 스냅샷 백업 폴더(`최신/`) | 자동화 · 백업 | 없음 |
| 30 | `D:\Nova 교재` | `D:\Nova 교재` (루트 저장소) | Git / **활성** | `2026-12-16` (`master`) | Markdown, Python, HTML/CSS/JS | 조판(`markdown-it-py`, `mdit-py-plugins`, `latex2mathml`, `pymupdf`), 발표(`python-pptx`, `reportlab`), 검수/부록 도구(`PyYAML`), 정적 웹 학습앱(`작업/학습앱`) | 교육 · 문서 · 출판 자동화 (Project NOVA 교재 원고 1,471개·조판·발표·학습앱) | `CLAUDE.md`, `PLAN.md`, `ROADMAP.md`, `HANDOFF.md`, `발표/requirements.txt`, `작업/도구/requirements.txt`, `작업/조판/requirements.txt`, 하위 `README.md` 3개 |
| 31 | `C:\Users\이용빈\PycharmProjects` | `DeepRacer` | 비-Git / **보관/휴면** | 해당 없음 | 없음 (빈 폴더) | `.idea/` PyCharm 프로젝트 설정 파일만 존재 (소스·매니페스트 `0개`) | 강화학습 (빈 IDE 스켈레톤) | 없음 |
| 32 | `C:\Users\이용빈\Beot` | `Project_Nova` (+ `app/` 상태 폴더) | Git / **보관/휴면** | `2026-11-18` (`main`) | Markdown | 초기 Beot 7인 역할·계획서(`벗/*.md`) 체크아웃 및 Beot 클라이언트 상태 | 에이전트 · 협업 문서 (초기 체크아웃) | `CLAUDE.md`, `AGENTS.md` |
| 33 | `C:\Users\이용빈\nova_ws` | `nova_ws` (`out/base_bench`) | 비-Git / **보관/휴면** | 해당 없음 | 없음 (빈 폴더) | `out/base_bench` 빈 디렉토리만 존재 (소스·매니페스트 `0개`) | ROS · 벤치마크 (빈 출력 폴더) | 없음 |
| 34 | `C:\Users\이용빈\altro-cpp` | `altro-cpp` (`AltroCpp` v0.3.4) | Git / **보관/휴면** | `2021-09-15` (`master`) | C++14 | CMake 3.12+, `Eigen3 3.3`, `fmt 6.1.2`, `GoogleTest` (iLQR + Augmented Lagrangian 궤적 최적화 라이브러리) | 로보틱스 · 최적제어 (외부 오픈소스 클론) | 루트 `CMakeLists.txt` + 하위 19개 `CMakeLists.txt`, `README.md` |

---

## 3. Git 저장소별 최근 커밋 원문 요약 (`git log -1 --format="%ci | %D | %s"`)

> 기준일: `2026-12-30` — `2026-11-30` 이후 커밋 = **활성**, 이전 또는 커밋 없음 = **보관/휴면** (`E2`).

| # | Git 저장소 경로 | 최근 커밋 일시 | 브랜치 / 태그 (`%D`) | 최근 커밋 메시지 요약 (`%s`) | 활성 판별 |
|---:|---|---|---|---|---|
| 1 | `D:/02_Work/wisp` | `2026-12-30 11:08:08 +0900` | `HEAD -> main, origin/main, origin/HEAD` | `fix(tests): clear ambient PIPX_HOME in isolated slot installer tests` | **활성** |
| 2 | `D:/03_Project_Nova/Auraji-main` | `2026-12-29 16:07:28 +0900` | `HEAD -> main, origin/main, origin/HEAD` | `feat(twin,bridge): RGB 3D voxel accumulator with EDL, extruded SLAM walls, 3 map presets, and .color.ply sidecar` | **활성** |
| 3 | `D:/벗 서버/팀방/files/work` | `2026-12-28 23:27:10 +0900` | `HEAD -> main, origin/main, origin/HEAD` | `fix(nav_bt,base_hw): add initial DDS grace in CheckLocalizationHealth and CMD_BENCH_DRIVE unit test` | **활성** |
| 4 | `D:/02_Work/Beot-src` | `2026-12-28 09:29:09 +0900` | `HEAD -> main, origin/main, origin/HEAD` | `feat(linux): add POSIX env store, headless browser hub, Linux WebKitGTK support, and ubuntu CI` | **활성** |
| 5 | `D:/04_Keep/orca 관리` | `2026-12-23 22:04:02 +0900` | `HEAD -> master` | `harvest(2026-12-23): sync 7 Orca projects and register Beot v4.0.4 release` | **활성** |
| 6 | `D:/02_Work/Beot-ver2-canary/room/repo.git` *(베어)* | `2026-12-20 00:27:48 +0900` | `HEAD -> main` | `Delete file: e3_probe.txt` | **활성** |
| 7 | `D:/03_Project_Nova/주간 보고` | `2026-12-17 09:23:34 +0900` | `HEAD -> main` | `docs: 06주차 12/15~12/16 일일보고 병합본 및 아우라지 원본 추가` | **활성** |
| 8 | `D:/01_Study/study-site` | `2026-12-16 11:49:18 +0900` | `HEAD -> main, origin/main` | `style: 첫 화면 호버·색상·2단 테마 스위치·모바일 디테일 정돈` | **활성** |
| 9 | `D:/02_Work/Beot-pub` | `2026-12-16 01:22:26 +0900` | `HEAD -> release/v3.0.8, origin/release/v3.0.8` | `docs: publish v3.0.8 release notes and download links` | **활성** |
| 10 | `D:/01_Study/OPIC/app` | `2026-12-16 01:21:42 +0900` | `HEAD -> main, origin/main` | `feat: initial 필(筆) OPIc zero-server PWA with Vercel config` | **활성** |
| 11 | `D:/02_Work/wisp-public` | `2026-12-16 01:16:13 +0900` | `HEAD -> main, origin/main, origin/HEAD` | `fix(clew-ui): expand codex cache plugins and update L2 architecture panel` | **활성** |
| 12 | `D:/Nova 교재` | `2026-12-16 00:42:24 +0900` | `HEAD -> master, tag: archive/textbook-pre-v2.1-76764a5` | `학습앱: 페이블·카본 E2E 분해 검사 결함 11건(높음) 및 접근성·대비·반응형 개선 반영` | **활성** |
| 13 | `D:/벗 서버/Sever-work` | `2026-12-14 14:35:07 +0900` | `HEAD -> main` | `병합: [계획 변경] audit3-pc(#237) 범위에 models/perception/MODEL_CARD.yaml, docs/benchmarks/...` | **활성** |
| 14 | `D:/02_Work/Portfolio` | `2026-12-13 16:46:57 +0900` | `HEAD -> master, origin/master, origin/HEAD` | `fix(blog): 노트필기형 학습 기록 양식 적용 및 한자·시간 스탬프·내부 메모 필터·감사 게이트 강화` | **활성** |
| 15 | `D:/벗 서버/Project_Nova` | `2026-12-12 23:15:56 +0900` | `HEAD -> master, Dawnilove/cl-v21-*` | `문서: 교재 폴더를 개인용 폴더로 이동해 저장소에서 삭제` *(작업 트리에 `12-29` 보고서 존재)* | **활성** |
| 16 | `D:/02_Work/physical-ai-log` | `2026-12-12 00:03:33 +0900` | `HEAD -> main, origin/main` | `Add static portfolio link to navbar and contact card` | **활성** |
| 17 | `D:/02_Work/Beot-hotfix-addr` | `2026-12-11 20:38:49 +0900` | `HEAD -> Dawnilove/hotfix-addr-review2` | `고침: 다시 잇기에서 owner 역할은 받지 않음` | **활성** *(구 v3 핫픽스)* |
| 18 | `D:/02_Work/Sky_Farm` | `2026-12-09 13:42:30 +0900` | `HEAD -> main, origin/main, origin/HEAD` | `docs: README 상단을 실제 게임 화면(hero.png)으로 복원` | **활성** |
| 19 | `D:/02_Work/wisp-repo` | `2026-12-09 00:39:34 +0900` | `HEAD -> main, origin/main, origin/HEAD` | `docs: update repository links for DotoriLab organization` | **활성** *(구 명칭 레거시)* |
| 20 | `D:/03_Project_Nova/Project_Nova/beot/data/Beot/Project_Nova` | `2026-12-07 12:24:27 +0900` | `HEAD -> main` | `인계 문서: 계획 변경 225 결과를 아우라지에 알리는 일과 추가 정정 기록` *(하위 `tasks/*` 34개 워크트리는 `2026-12-14`까지 커밋 존재)* | **활성** |
| 21 | `D:/02_Work/claude-config` | `2026-12-01 12:40:28 +0900` | `HEAD -> main, origin/main, origin/HEAD` | `claude: add keybindings, Orca theme, and scheduled tasks` | **활성** |
| 22 | `D:/04_Keep/CRAFTANYTHING` | `2026-11-23 21:54:24 +0900` | `HEAD -> main, origin/main` | `fix: ponytail-review(ec87679) 1~3 — 보낸 사진 115만 화소 이하 + 크기 글, 탭 다시 열어도 옮긴 점 유지, 그림 밖 점 거절` | **보관/휴면** |
| 23 | `C:/Users/이용빈/Beot/Project_Nova` | `2026-11-18 19:39:38 +0900` | `HEAD -> main, origin/main, origin/HEAD` | `파일 올림: 벗/계획서.md` | **보관/휴면** |
| 24 | `C:/Users/이용빈/altro-cpp` | `2021-09-15 19:39:46 +0000` | `HEAD -> master, origin/master, origin/HEAD` | `Pull request #51: Build updates for GitHub` | **보관/휴면** |
| 25 | `D:/03_Project_Nova/Project_Nova/beot/data/Project_Nova-agent.moved-1211` | 커밋 없음 (`exit 128`) | `master` (unborn) | `your current branch 'master' does not have any commits yet` | **보관/휴면** |

> **부수 워크트리·임시 저장소 제외 내역 (`E2`)**:
> - `D:/02_Work/Beot-src/.claude/worktrees/` 하위 워크트리 17개(`cleanup`, `wf_04d27d6b-*`, `wf_1802e7f6-*`, `wf_59f597ce-*`) 및 `.test-tmp/` 하위 자동 시험 생성 임시 Git 폴더 수백 개는 `Beot-src` 본선의 파생물이므로 중복 집계에서 제외했다.
> - `D:/03_Project_Nova/Project_Nova/beot/data/Beot/tasks/` 하위 태스크 워크트리 34개는 샘플 실측(`327-wp4-fix-22c-roles`: `2026-12-14 16:26`, `plan-field-ops-1215`: `2026-12-14 21:52`)으로 활성 범위를 확인한 뒤 상위 항목(#20)에 통합 기재했다.

---

## 4. '새벽(SAEBYEOK)' Linux 로컬 AI 런타임 리빌딩을 위한 주요 매니페스트 · 기술 스택 심층 분석

데스크톱 타깃 사양(**Ubuntu Linux, RTX 4070 SUPER 12GB, i7-13700K, 31GB RAM**)에서 `BlackBuddle/DAEHAN`을 개조해 **'새벽(SAEBYEOK)'**을 리빌딩할 때 직접 결합·재사용되거나 포트/의존성 충돌 가능성이 있는 핵심 자산 5종의 매니페스트 분석 결과다(`E1`).

### 4.1 Project NOVA L3/L4 엣지 AI 및 ROS 2 런타임 (`D:\벗 서버\팀방\files\work`)
- **역할 및 `DAEHAN` 연관성**: 문서(`00_NOVA_v2_불변_팩트시트.md`)와 코드(`edge_server/app.py`, `docker/edge/compose.edge.yaml`)에서 **`daehan-4070s` (`NVIDIA RTX 4070 SUPER 12GB`)** 호스트가 L3 비안전 추론 오프로딩 서버로 명시되어 있다.
- **핵심 매니페스트 및 사양**:
  - `docker/edge/compose.edge.yaml`: 이미지 `nova-edge-server:cleanroom`, `user: "1000:1000"`, `read_only: true`, `cap_drop: [ALL]`, `no-new-privileges:true`, `/tmp` `256m` `noexec`, NVIDIA GPU 1개 예약, 내부 브리지 `edge_zenoh_net`, 헬스체크 `127.0.0.1:8090/healthz`, 환경변수 `NOVA_EDGE_MODEL_SHA256`(64자 SHA-256 핀 고정) 및 `NOVA_EDGE_ZENOH_CONFIG`.
  - `edge_server/app.py`: 순수 표준 라이브러리 기반 클린룸 L3 추론 게이트웨이(`MAX_INFER_BODY_BYTES = 2 MiB`, `MAX_OBJECTS = 32`, `MAX_STAMP_AGE_MS = 300 ms`, EWMA RTT `250 ms` · Pi 온도 `75°C` 서킷 브레이커). 속도/안전 토픽(`/cmd_vel`) 발행 영구 금지 불변식 적용.
  - `nova_edge/package.xml` (`ament_python`): `rclpy`, `nova_msgs`, `numpy`, `pil`, `yaml`. JPEG q50 / `zlib` 150KB 업링크 버킷, mTLS/Bearer 강제, `chronyc tracking` 시계 오프셋 감시(`<=10 ms`), 단절 시 즉시 `OFFLINE_L2_FALLBACK` 전환.
  - `nova_ai_gate/package.xml` (`ament_python`): L4 AI 명령 승인 게이트(HMAC-SHA256 바인딩, 2단계 사람 승인, 목표 좌표 가드, 하트비트).
  - `models/perception/requirements-evaluation.txt`: `onnxruntime==1.23.2`, `ai-edge-litert==2.1.0`, `flatbuffers==25.9.23`.
  - `deploy/systemd/`: Ubuntu 네이티브 `systemd` 서비스 유닛 4종(`nova-robot-native.service`, `nova-robot-stack.service`, `nova-station-native.service`, `nova-zenoh-bridge.service`).
  - `D:\벗 서버\Project_Nova\docs\_archive\...\_현실물리시뮬및학습PC\docker-compose.train-pc.yml`: Ubuntu 24.04 GPU 학습 컨테이너(`nvcr.io/nvidia/pytorch:24.10-py3`, `stable-baselines3`, `gymnasium`, `onnx`, `onnxruntime`) 및 Gazebo Harmonic(`osrf/ros:jazzy-desktop-full`).

### 4.2 Auraji — 강화학습 자율 복기 · 3D 관제 · 무인 새벽 슬롯 감독기 (`D:\03_Project_Nova\Auraji-main`)
- **핵심 매니페스트**:
  - 루트 `pyproject.toml` (`auraji 1.20.0`, Python `>=3.12`): `mcp==2.3.0`(2.x `MCPServer` API), `jsonschema>=4.18`, `mcap==1.3.1`; 옵션 `tools`(`numpy==2.5.4`), `bridge`(`websockets==15.0.1`, `mcap-ros2-support==0.5.7`).
  - `tasks/*/requirements.txt` (ROS 2 Jazzy 학습 PC Python 3.10 `--system-site-packages` venv): `torch==2.15.0`, `stable-baselines3==2.9.2`, `gymnasium==1.4.0`, `numpy<2`, `setuptools<80`, `cffi`.
  - `ver2/Cargo.toml` (Rust `2024`, `rust-version = "1.85"`): 17개 크레이트(`auraji-agent`, `auraji-bridge`, `auraji-loop`, `auraji-mcp`, `auraji-server`, `auraji-supervisor`, `auraji-worker` 등) + `pyo3 = "0.30.1"` 바인딩(`auraji-expr-py`) + `ver2/ui/package.json`(`typescript ^5.8.3`, `vite ^6.3.5`).
  - `naru/Cargo.toml` (Rust `2024`): `tao 0.38.0`, `wry 0.58.2`, `rustls 0.23.48`, `windows-sys 0.101.0`.
- **포트 및 Linux 이식 주의점**:
  - 기본 로컬 포트: `auraji web` = **`8770`**, `auraji watch` = **`8766`**.
  - Linux 운영 자산: `auraji supervise` 시간 슬롯 감독기 및 `dv3_dawn.sh`(`tmux` + `/proc/locks` inode `flock` 비간섭 슬롯 감시, VRAM/CPU 과부하 방지를 위한 야간 4슬롯·주간 1슬롯 제한)가 이미 Linux 기준으로 검증되어 있어 `RTX 4070 SUPER 12GB` + `31GB RAM` 환경의 로컬 AI 작업 스케줄러 설계에 참고 가능하다.
  - 단, `naru/Cargo.toml`과 `ver2/Cargo.toml`의 `windows-sys` 의존성은 Ubuntu 네이티브 빌드 시 `#[cfg(windows)]` 격리 여부를 점검해야 한다.

### 4.3 Beot v4.0.4 — 멀티 에이전트 룸 · MCP · 샌드박스 서버 (`D:\02_Work\Beot-src`)
- **핵심 매니페스트**:
  - 루트 `Cargo.toml` (Rust `2024`, `rust-version = "1.85"`, `unsafe_code = "forbid"`): 17개 계층형 크레이트(`beot-domain`, `beot-authz`, `beot-cap`, `beot-store` [`rusqlite 0.35` bundled], `beot-git`, `beot-platform`, `beot-sandbox`, `beot-room`, `beot-ci-engine`, `beot-agent`, `beot-supervisor`, `beot-server` [`axum 0.8`, `tokio 1.44`, `rustls 0.23`], `beot-mcp`, `beot-desktop` [`tao =0.37.2`, `wry =0.57.2`]).
  - `requirements.txt` (레거시/보조 Python 스택): `mcp==1.30.0`, `cryptography==50.0.2`, `uvicorn==0.54.0`, `pystray==0.19.5`, `pillow==13.0.0`.
- **포트 및 Linux 준비 상태**:
  - 기본 포트 대역: **`8765`**, 멀티 룸 **`8780 ~ 8799`**.
  - `2026-12-28` 커밋(`feat(linux): add POSIX env store, headless browser hub, Linux WebKitGTK support, and ubuntu CI`)을 통해 **Ubuntu Linux 지원이 이미 본선에 통합**되었다.

### 4.4 Clew (`wisp`) — 멀티 에이전트 규칙/스킬 커널 및 고속 셸 MCP (`D:\02_Work\wisp`)
- **핵심 매니페스트**:
  - 루트 `Cargo.toml` (`rust-version = "1.88"`): 16개 `clew-*` 크레이트(`clew-security`, `clew-consent`, `clew-mcp`, `clew-vault`, `clew-observe` 등) + `apps/clew`, `apps/clew-hook`, `tools/clew-sh`, `tools/clew-ui`.
  - `tools/clew-sh/Cargo.toml`: `rmcp 3.12`, `deno_task_shell 0.33`, `grep-*`, `ignore`, `tokio 1`, `reqwest 0.13`, `windows-sys 0.61`.
- **Linux 이식 주의점**:
  - 본체 설치 스크립트 `install.sh`는 존재하나, `tools/clew-sh`는 설명(`Customized lean Windows command runner & MCP server`)과 소스(`src/runner_win.rs`, 무조건적 `windows-sys` 의존성)가 Windows 전용으로 작성되어 있어 Ubuntu에서 사용하려면 POSIX 프로세스 그룹/러너 포팅이 필요하다.

### 4.5 Ubuntu 듀얼부팅 · 에이전트 상태 이관 도구 (`D:\01_Study\ROS\OrcaLinuxMigration`)
- `2_리눅스_가져오기.sh` 및 `HANDOFF.compact.md`(`2026-12-22`)에 Windows NTFS 파티션의 Orca/Claude 데이터를 Ubuntu 24.04로 안전하게(`umask 077`, Junction 700개 제외, 대용량 세션 DB 14GB 제외 시 실측 `1.77GB + 0.77GB`, DPAPI 암호화 파일 제외) 이관하는 스크립트가 준비되어 있다.

---

## 5. 확인한 것 vs 확인하지 못한 것 구분

### 5.1 확인한 것 (`E1` 직접 파일 열람 / `E2` 명령 실행 종료코드 0)
- **`E2` (디렉토리 및 매니페스트 전수 탐색)**: 지정된 10개 대상 경로 전체에 대해 숨김·무시 파일 포함(`fd -HI`) 탐색을 완료하여 `.git` 저장소 25개(작업 24 + 베어 1, 임시 `.test-tmp`/하위 워크트리 분리 집계)와 모든 매니페스트(`package.json`, `pyproject.toml`, `requirements*.txt`, `Cargo.toml`, `CMakeLists.txt`, `package.xml`, `platformio.ini`, `Dockerfile`, `docker-compose*.yml`, `compose*.yaml`, `setup.py`, `vercel.json`, `.cproject`, `*.ioc`, `orca-plugin.json`, `README.md`, `CLAUDE.md`) 위치를 누락 없이 확인했다.
- **`E2` (Git 최근 커밋·브랜치·활성도 실측)**: 식별된 모든 Git 저장소에서 `git -C <dir> log -1 --format="%ci | %D | %s"`를 실행해 커밋 시각·브랜치·메시지를 실측하고 `2026-12-30` 기준 최근 1개월 활성/휴면을 판별했다.
- **`E1` (핵심 매니페스트 및 아키텍처 문서 정독)**: `Beot-src`, `wisp`, `wisp-public`, `Auraji-main`(`pyproject.toml`, `ver2`, `naru`, `ui`, `tasks`), `CRAFTANYTHING`, `OPIC/app`, `physical-ai-log`, `slide-capture`, `altro-cpp`, `Nova 교재`, `Project_Nova`(`팀방/files/work`의 Docker, PlatformIO, ROS 2 `package.xml`, `edge_server/app.py`, `compose.edge.yaml`, 불변 팩트시트) 원문을 직접 읽어 언어·프레임워크·버전·포트·하드웨어 제약을 대조했다.

### 5.2 확인하지 못한 것 (`미확인` 및 제약에 따른 의도적 제외)
- **`BlackBuddle/DAEHAN` 원본 저장소 내부 매니페스트 (`미확인`)**: 로컬 10개 조사 대상 경로 안에 `BlackBuddle/DAEHAN`이라는 이름의 디렉토리나 로컬 클론이 존재하지 않음을 확인했다(`E2`). 따라서 원격 GitHub(`BlackBuddle/DAEHAN`) 또는 별도 Linux 파티션/외부 드라이브에 있을 원본 `DAEHAN` 코드베이스의 내부 매니페스트(예: LLM/VLM 서빙 엔진 `vLLM`·`llama.cpp`·`Ollama` 사용 여부, VRAM 할당량 등)는 본 로컬 Windows 경로 스캔만으로는 확인할 수 없다.
- **조사 범위 밖 외부 경로 (`미확인`)**: 문서(`A1_전략_규모_아키텍처.md`, `PC교체_폴더통폐합_및_그룹계획_최종.md`)에 언급된 범위 외 경로(`D:/OrcaData/workspaces/work/ro-v21-*`, 구글 드라이브 보관 아카이브, 듀얼부팅 Ubuntu ext4 파티션 내부 `~/auraji_ws` 등)는 지시된 10개 조사 대상 밖이므로 접근하지 않았다.
- **민감·인증 파일 내용 (`보안 제약에 따른 미열람`)**: `D:/벗 서버/팀방/vapid_keys.json`, `D:/벗 서버/팀방/room.identity`, `C:/Users/이용빈/Beot/app/profile.json`, `C:/Users/이용빈/Beot/Project_Nova/.mcp.json`, `.claude/settings.local.json` 및 SQLite 런타임 DB(`room.db`)는 비밀값·개인정보 보호 원칙에 따라 파일 존재만 확인하고 내용은 일절 읽지 않았다.
- **Ubuntu Linux 실장비 빌드·구동 여부 (`미확인`)**: 본 조사는 Windows 호스트 상의 정적·메타데이터 읽기 전용 스캔이므로, `Beot-src`·`wisp`·`Auraji-main/ver2`·`edge_server`의 실제 Ubuntu 24.04 + `RTX 4070 SUPER 12GB` 컨테이너/네이티브 빌드 및 GPU 바인딩 동작(`E3`)은 Linux 환경에서 별도 검증이 필요하다.
